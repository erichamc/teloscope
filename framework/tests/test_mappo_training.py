# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import types

import numpy as np
import jax
import jax.numpy as jnp
import optax
import pytest
from flax import traverse_util
from flax.core import freeze, unfreeze
from flax.training.train_state import TrainState

from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.loggers import WandbLogger, should_log_direct_wandb_metrics
from biomarl.train.mappo import (
    MAPPOConfig,
    TypeBuffers,
    _apply_optimizer_step,
    _actor_critic_param_labels,
    build_runner,
    train as mappo_train,
    train_multi_seed,
)
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.analysis.policy_probe import prepare_env_and_adapters
from biomarl.config.schemas import (
    ExperimentCfg,
    WorldCfg,
    AgentTypeCfg,
    PhysicsCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ObservablesCfg,
    ActionsCfg,
    StaticActionsCfg,
    TypePerturbationsCfg,
    RewardsCfg,
    RewardsTermCfg,
)
from biomarl.utils.network import save_params
from biomarl.utils.io import (
    GLOBAL_TRAIN_STATE_KEY,
    create_training_artifact,
    load_training_artifact,
)

from ._config_utils import load_experiment_cfg


def _small_generic_policy(env: BioMAREnv, type_name: str) -> GenericPolicy:
    ts = env.type_static[type_name]
    dims = dict(ts.action_dims)
    move_dim = dims.get("vel", 0)
    return GenericPolicy(
        dims=dims,
        tf_dim=ts.tf_dim,
        rec_dim=ts.R,
        move_dim=move_dim,
        spatial_dim=ts.D,
        vmax=float(ts.vmax),
        tf_update_alpha=float(getattr(ts, "tf_update_alpha", 0.0)),
        policy_hidden=(16, 16),
        value_hidden=(32, 32),
    )


def _assert_tree_finite(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        arr = np.array(leaf)
        assert np.all(np.isfinite(arr)), "Found non-finite values in parameter tree"


def _assert_tree_allclose(tree_a, tree_b):
    leaves_a = jax.tree_util.tree_leaves(tree_a)
    leaves_b = jax.tree_util.tree_leaves(tree_b)
    assert len(leaves_a) == len(leaves_b)
    for a_leaf, b_leaf in zip(leaves_a, leaves_b):
        np.testing.assert_allclose(np.asarray(a_leaf), np.asarray(b_leaf))


def _flatten_params(tree):
    return traverse_util.flatten_dict(unfreeze(tree), keep_empty_nodes=False)


def _actor_param_keys(flat):
    return {
        key
        for key in flat
        if key and key[0] not in {"value_fn", "global_value_fn"}
    }


def _value_param_keys(flat):
    return {key for key in flat if key and key[0] == "value_fn"}


def _global_value_param_keys(flat):
    return {key for key in flat if key and key[0] == "global_value_fn"}


def _assert_actor_params_allclose(actual, expected):
    actual_flat = _flatten_params(actual)
    expected_flat = _flatten_params(expected)
    assert _actor_param_keys(actual_flat) == _actor_param_keys(expected_flat)
    for key in sorted(_actor_param_keys(expected_flat)):
        np.testing.assert_allclose(np.asarray(actual_flat[key]), np.asarray(expected_flat[key]))


def _normalized_sigmoid_progress(frac, midpoint=0.5, steepness=10.0):
    frac = jnp.asarray(frac, dtype=jnp.float32)
    midpoint_value = jnp.asarray(midpoint, dtype=jnp.float32)
    steepness_value = jnp.asarray(steepness, dtype=jnp.float32)
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    start_raw = jax.nn.sigmoid(steepness_value * (zero - midpoint_value))
    end_raw = jax.nn.sigmoid(steepness_value * (one - midpoint_value))
    current_raw = jax.nn.sigmoid(steepness_value * (frac - midpoint_value))
    return (current_raw - start_raw) / (end_raw - start_raw)


def _cosine_progress(frac):
    frac = jnp.asarray(frac, dtype=jnp.float32)
    return 0.5 - 0.5 * jnp.cos(jnp.asarray(jnp.pi, dtype=jnp.float32) * frac)


def _schedule_values(start, end, progress_values):
    start_arr = np.asarray(start, dtype=np.float32)
    end_arr = np.asarray(end, dtype=np.float32)
    progress_arr = np.asarray(progress_values, dtype=np.float32)
    return start_arr + (end_arr - start_arr) * progress_arr


def test_apply_optimizer_step_scales_adam_update_with_external_lr():
    state = TrainState.create(
        apply_fn=lambda variables, value: variables["params"]["weight"] * value,
        params={"weight": jnp.asarray(1.0, dtype=jnp.float32)},
        tx=optax.scale_by_adam(),
    )

    updated = _apply_optimizer_step(
        state,
        grads={"weight": jnp.asarray(2.0, dtype=jnp.float32)},
        learning_rate=jnp.asarray(0.1, dtype=jnp.float32),
    )

    assert int(updated.step) == 1
    np.testing.assert_allclose(
        np.asarray(updated.params["weight"]),
        np.asarray(0.9, dtype=np.float32),
        rtol=1e-6,
        atol=1e-7,
    )


def test_global_critic_hidden_config_controls_network_shape():
    env, exp_cfg = _build_minimal_env_with_terms()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        global_critic_hidden=(17, 11),
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
    )

    runner = build_runner(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(0),
    )
    global_params = _flatten_params(runner.initial_state[4].params)
    kernel_shapes = {
        tuple(param.shape)
        for key, param in global_params.items()
        if key[-1] == "kernel"
    }

    assert (17, 11) in kernel_shapes
    assert (11, 1) in kernel_shapes


def test_agent_global_and_individual_critics_have_independent_clip_groups():
    params = freeze(
        {
            "actor": {"w": jnp.asarray([0.0], dtype=jnp.float32)},
            "value_fn": {"w": jnp.asarray([0.0], dtype=jnp.float32)},
            "global_value_fn": {"w": jnp.asarray([0.0], dtype=jnp.float32)},
        }
    )
    labels, has_individual, has_global = _actor_critic_param_labels(params)
    assert has_individual is True
    assert has_global is True
    tx = optax.multi_transform(
        {
            "actor": optax.identity(),
            "critic_individual": optax.clip_by_global_norm(1.0),
            "critic_global_agent": optax.clip_by_global_norm(1.0),
        },
        labels,
    )
    grads = freeze(
        {
            "actor": {"w": jnp.asarray([0.0], dtype=jnp.float32)},
            "value_fn": {"w": jnp.asarray([3.0], dtype=jnp.float32)},
            "global_value_fn": {"w": jnp.asarray([400.0], dtype=jnp.float32)},
        }
    )
    updates, _ = tx.update(grads, tx.init(params), params)

    np.testing.assert_allclose(np.asarray(updates["value_fn"]["w"]), [1.0])
    np.testing.assert_allclose(
        np.asarray(updates["global_value_fn"]["w"]), [1.0]
    )


@pytest.mark.parametrize(
    ("actor_advantage_mode", "wg"),
    [("split_loss", 0.0), ("fused", 1.0)],
)
def test_agent_conditioned_global_credit_one_update_smoke(
    actor_advantage_mode,
    wg,
):
    env, exp_cfg = _build_minimal_env_with_terms()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=2,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        use_two_stream_rewards=True,
        global_credit_mode="agent_conditioned",
        global_return_gamma=1.0,
        agent_global_critic_hidden=(13, 7),
        actor_advantage_mode=actor_advantage_mode,
        wG=wg,
        entropy_coef=0.0,
    )
    runner = build_runner(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(81),
    )
    assert runner.trainer_metadata["global_credit"]["return_gamma"] == pytest.approx(
        1.0
    )
    state_before = runner.initial_state[0]["A"]
    params_before = _flatten_params(state_before.params)
    assert _global_value_param_keys(params_before)
    assert state_before.global_value_norm_state is not None

    runner_state, metrics, _ = runner.run_steps(runner.initial_state, 1)
    state_after = runner_state[0]["A"]
    params_after = _flatten_params(state_after.params)
    assert state_after.global_value_norm_state is not None
    assert float(np.asarray(state_after.value_norm_state.debiasing_term)) != float(
        np.asarray(state_before.value_norm_state.debiasing_term)
    )
    assert float(
        np.asarray(state_after.global_value_norm_state.debiasing_term)
    ) != float(np.asarray(state_before.global_value_norm_state.debiasing_term))
    assert float(
        np.asarray(runner_state[4].value_norm_state.debiasing_term)
    ) != float(np.asarray(runner.initial_state[4].value_norm_state.debiasing_term))
    assert any(
        not np.array_equal(
            np.asarray(params_after[key]), np.asarray(params_before[key])
        )
        for key in _global_value_param_keys(params_before)
    )

    expected_metrics = {
        "value_loss_individual",
        "value_loss_global_agent",
        "explained_variance_individual",
        "explained_variance_global_agent",
        "advantage_individual_mean",
        "advantage_individual_std",
        "advantage_global_agent_raw_mean",
        "advantage_global_agent_raw_std",
        "advantage_global_agent_actor_mean",
        "advantage_global_agent_actor_std",
        "advantage_global_env_matched_raw_mean",
        "advantage_global_env_matched_raw_std",
        "advantage_global_env_matched_actor_mean",
        "advantage_global_env_matched_actor_std",
        "global_agent_value_mean",
        "global_return_target_mean",
        "value_loss_global_env",
        "explained_variance_global_env",
        "heldout_global_agent_td_mse",
        "heldout_global_env_td_mse",
        "heldout_global_agent_td_explained_variance",
        "heldout_global_env_td_explained_variance",
        "heldout_global_agent_mc_mse",
        "heldout_global_env_mc_mse",
    }
    assert expected_metrics <= set(metrics)
    assert "global_same_life_fraction" not in metrics
    assert "advantage_global_life_raw_mean" not in metrics
    assert "global_post_extinction_value_fraction" not in metrics
    for name in expected_metrics:
        assert np.all(np.isfinite(np.asarray(metrics[name]))), name
    if actor_advantage_mode == "split_loss":
        diagnostic_by_type, diagnostic_global = (
            runner.collect_diagnostic_rollout(runner_state)
        )
        assert diagnostic_by_type["A"].global_values is not None
        assert diagnostic_by_type["A"].global_values.shape == (
            cfg.horizon,
            cfg.num_envs,
            env.type_static["A"].N,
        )
        assert diagnostic_global.rewards.shape == (
            cfg.horizon,
            cfg.num_envs,
        )


@pytest.mark.parametrize(
    ("actor_advantage_mode", "wg"),
    [("split_loss", 0.0), ("fused", 1.0)],
)
def test_agent_life_gae_one_update_smoke(actor_advantage_mode, wg):
    env, exp_cfg = _build_minimal_env_with_terms()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=2,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        use_two_stream_rewards=True,
        global_credit_mode="agent_life_gae",
        global_return_gamma=0.9,
        agent_global_critic_hidden=(13, 7),
        actor_advantage_mode=actor_advantage_mode,
        wG=wg,
        entropy_coef=0.0,
    )
    runner = build_runner(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(814),
    )
    global_credit_metadata = runner.trainer_metadata["global_credit"]
    assert runner.trainer_metadata["objective_version"] == "agent_life_gae_v1"
    assert global_credit_metadata == {
        "mode": "agent_life_gae",
        "target": "life_safe_agent_td_lambda_return",
        "return_gamma": pytest.approx(0.9),
        "environment_global_critic_role": (
            "lambda_return_generator_and_post_death_bootstrap"
        ),
        "agent_global_critic_hidden_by_type": {"A": [13, 7]},
        "post_death_lane": "environment_global_critic",
        "environment_value_mask": "fixed_horizon_valid",
        "objective_version": "agent_life_gae_v1",
        "lambda": pytest.approx(cfg.lam),
    }
    state_before = runner.initial_state[0]["A"]
    params_before = _flatten_params(state_before.params)
    diagnostic_by_type, _ = runner.collect_diagnostic_rollout(
        runner.initial_state
    )
    trajectory = diagnostic_by_type["A"]
    assert trajectory.global_values is not None
    assert trajectory.global_value_last is not None
    assert trajectory.global_value_last.shape == (
        cfg.num_envs,
        env.type_static["A"].N,
    )

    runner_state, metrics, _ = runner.run_steps(runner.initial_state, 1)
    state_after = runner_state[0]["A"]
    params_after = _flatten_params(state_after.params)
    _assert_tree_finite(state_after.params)
    assert state_after.global_value_norm_state is not None
    assert float(np.asarray(state_after.value_norm_state.debiasing_term)) != float(
        np.asarray(state_before.value_norm_state.debiasing_term)
    )
    assert float(
        np.asarray(state_after.global_value_norm_state.debiasing_term)
    ) != float(np.asarray(state_before.global_value_norm_state.debiasing_term))
    for key_set in (
        _value_param_keys(params_before),
        _global_value_param_keys(params_before),
    ):
        assert key_set
        assert any(
            not np.array_equal(
                np.asarray(params_after[key]), np.asarray(params_before[key])
            )
            for key in key_set
        )

    expected_metrics = {
        "advantage_global_life_raw_mean",
        "advantage_global_life_raw_std",
        "advantage_global_life_actor_mean",
        "advantage_global_life_actor_std",
        "global_life_return_target_mean",
        "global_same_life_fraction",
        "global_env_fallback_fraction",
        "global_slot_reuse_fraction",
        "global_post_extinction_value_count",
        "global_post_extinction_value_fraction",
        "global_post_extinction_value_loss",
        "heldout_global_life_td_mse",
        "heldout_global_life_td_explained_variance",
        "heldout_global_life_mc_mse",
        "heldout_global_life_mc_explained_variance",
    }
    assert expected_metrics <= set(metrics)
    for name in expected_metrics:
        values = np.asarray(metrics[name])
        assert np.all(np.isfinite(values)), name
    assert np.all(np.asarray(metrics["global_same_life_fraction"]) >= 0.0)
    assert np.all(np.asarray(metrics["global_same_life_fraction"]) <= 1.0)


def test_agent_life_gae_trains_environment_lane_after_extinction():
    _, exp_cfg = _build_minimal_env_with_terms()
    exp_cfg.types["A"].init_count = 0
    env = BioMAREnv(exp_cfg)
    cfg = MAPPOConfig(
        horizon=3,
        minibatch_size=3,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        global_credit_mode="agent_life_gae",
        entropy_coef=0.0,
    )
    runner = build_runner(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(815),
    )
    global_norm_before = runner.initial_state[4].value_norm_state
    runner_state, metrics, _ = runner.run_steps(runner.initial_state, 1)
    global_norm_after = runner_state[4].value_norm_state

    assert float(np.asarray(global_norm_after.debiasing_term)) != float(
        np.asarray(global_norm_before.debiasing_term)
    )
    np.testing.assert_allclose(
        np.asarray(metrics["global_post_extinction_value_fraction"]),
        np.ones((1, 1, 1), dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(metrics["global_post_extinction_value_count"]),
        np.full((1, 1, 1), cfg.horizon, dtype=np.float32),
    )
    for name, values in metrics.items():
        assert np.all(np.isfinite(np.asarray(values))), name


def test_agent_conditioned_global_credit_rejects_non_generic_policy_before_jit():
    env, exp_cfg = _build_minimal_env_with_terms()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=lambda env, type_name: object(),
        global_credit_mode="agent_conditioned",
        donate_env_state=False,
        donate_trainstate=False,
    )

    with pytest.raises(ValueError, match="requires every trainable policy"):
        build_runner(
            env,
            exp_cfg,
            steps=1,
            config=cfg,
            rng_key=jax.random.PRNGKey(0),
        )


def test_agent_conditioned_artifact_round_trips_head_and_normalizer(tmp_path):
    env, exp_cfg = _build_minimal_env_with_terms()
    training_cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        global_credit_mode="agent_conditioned",
        agent_global_critic_hidden=(9,),
        entropy_coef=0.0,
    )
    outputs = mappo_train(
        env,
        exp_cfg,
        steps=1,
        config=training_cfg,
        rng_key=jax.random.PRNGKey(812),
    )
    saved_cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        global_credit_mode="agent_conditioned",
        agent_global_critic_hidden=(9,),
        entropy_coef=0.0,
    )
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=env,
        experiment_config=exp_cfg,
        training_config=saved_cfg,
        training_outputs=outputs,
        run_id="agent_global_roundtrip",
        extra_metadata={
            "policy": {
                "kind": "generic",
                "params": {
                    "policy_hidden": [16, 16],
                    "value_hidden": [32, 32],
                },
            }
        },
    )
    loaded = load_training_artifact(
        artifact.path,
        load_params=True,
        load_train_state=True,
    )

    assert loaded.training_config.global_credit_mode == "agent_conditioned"
    assert loaded.params_by_type is not None
    assert "global_value_fn" in loaded.params_by_type["A"]
    assert loaded.train_state_state_dict is not None
    assert "global_value_norm_state" in loaded.train_state_state_dict["A"]
    assert GLOBAL_TRAIN_STATE_KEY in loaded.train_state_state_dict
    assert loaded.metadata["trainer"]["global_credit"]["mode"] == (
        "agent_conditioned"
    )
    assert loaded.metadata["trainer"]["global_credit"][
        "agent_global_critic_hidden_by_type"
    ] == {"A": [9]}
    _, adapters, reconstructed_params, _, _ = prepare_env_and_adapters(loaded)
    assert tuple(adapters["A"]._policy.global_value_hidden) == (9,)
    assert "global_value_fn" in reconstructed_params["A"]


def test_compact_individual_artifact_resume_checks_profile_and_objective(
    tmp_path,
):
    env, exp_cfg = _build_minimal_env_with_terms()
    training_cfg = MAPPOConfig(
        horizon=2,
        minibatch_size=2,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        individual_critic_input_profile="compact_state",
        entropy_coef=0.0,
    )
    outputs = mappo_train(
        env,
        exp_cfg,
        steps=1,
        config=training_cfg,
        rng_key=jax.random.PRNGKey(815),
    )
    saved_cfg = MAPPOConfig(
        horizon=2,
        minibatch_size=2,
        epochs=1,
        num_envs=1,
        individual_critic_input_profile="compact_state",
        entropy_coef=0.0,
    )
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=env,
        experiment_config=exp_cfg,
        training_config=saved_cfg,
        training_outputs=outputs,
        run_id="compact_individual_resume",
        extra_metadata={
            "policy": {
                "kind": "generic",
                "params": {
                    "policy_hidden": [16, 16],
                    "value_hidden": [32, 32],
                },
            }
        },
    )
    loaded = load_training_artifact(
        artifact.path,
        load_params=True,
        load_train_state=True,
    )

    assert loaded.compatibility.reconstruct is True
    assert loaded.compatibility.resume is True
    individual = loaded.metadata["trainer"]["individual_critic"]
    assert individual["input_profile"] == "compact_state"
    assert individual["target"] == "individual_gae_return"
    assert individual["objective_version"] == "individual_gae_compact_state_v1"
    assert loaded.train_state_state_dict is not None

    metadata_path = artifact.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["trainer"]["individual_critic"]["input_profile"] = "existing"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    mismatched_profile = load_training_artifact(
        artifact.path,
        load_params=False,
    )
    assert mismatched_profile.compatibility.resume is False
    with pytest.raises(RuntimeError, match="input-profile"):
        mismatched_profile.require("resume")

    metadata["trainer"]["individual_critic"]["input_profile"] = (
        "compact_state"
    )
    metadata["trainer"]["individual_critic"]["objective_version"] = (
        "individual_gae_compact_state_corrupt"
    )
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    mismatched_objective = load_training_artifact(
        artifact.path,
        load_params=False,
    )
    assert mismatched_objective.compatibility.resume is False
    with pytest.raises(RuntimeError, match="objective"):
        mismatched_objective.require("resume")


@pytest.mark.parametrize(
    ("input_profile", "objective_version"),
    [
        ("existing", "agent_life_gae_v1"),
        ("compact_state", "agent_life_gae_compact_state_v1"),
    ],
)
def test_agent_life_gae_artifact_records_semantics_and_rejects_mode_mismatch(
    tmp_path,
    input_profile,
    objective_version,
):
    env, exp_cfg = _build_minimal_env_with_terms()
    training_cfg = MAPPOConfig(
        horizon=2,
        minibatch_size=2,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        global_credit_mode="agent_life_gae",
        agent_global_critic_input_profile=input_profile,
        global_return_gamma=0.9,
        agent_global_critic_hidden=(9,),
        entropy_coef=0.0,
    )
    outputs = mappo_train(
        env,
        exp_cfg,
        steps=1,
        config=training_cfg,
        rng_key=jax.random.PRNGKey(816),
    )
    saved_cfg = MAPPOConfig(
        horizon=2,
        minibatch_size=2,
        epochs=1,
        num_envs=1,
        global_credit_mode="agent_life_gae",
        agent_global_critic_input_profile=input_profile,
        global_return_gamma=0.9,
        agent_global_critic_hidden=(9,),
        entropy_coef=0.0,
    )
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=env,
        experiment_config=exp_cfg,
        training_config=saved_cfg,
        training_outputs=outputs,
        run_id=f"agent_life_gae_{input_profile}_roundtrip",
        extra_metadata={
            "policy": {
                "kind": "generic",
                "params": {
                    "policy_hidden": [16, 16],
                    "value_hidden": [32, 32],
                },
            }
        },
    )
    loaded = load_training_artifact(
        artifact.path,
        load_params=True,
        load_train_state=True,
    )

    assert loaded.training_config.global_credit_mode == "agent_life_gae"
    assert loaded.compatibility.resume is True
    global_credit = loaded.metadata["trainer"]["global_credit"]
    assert global_credit["target"] == "life_safe_agent_td_lambda_return"
    assert global_credit["post_death_lane"] == "environment_global_critic"
    assert global_credit["environment_value_mask"] == "fixed_horizon_valid"
    assert global_credit["objective_version"] == objective_version
    if input_profile == "compact_state":
        assert global_credit["agent_global_critic_input_profile"] == input_profile
        assert "agent_global_critic_features" in global_credit
    else:
        assert "agent_global_critic_input_profile" not in global_credit
    assert global_credit["lambda"] == pytest.approx(saved_cfg.lam)
    assert loaded.train_state_state_dict is not None
    assert "global_value_norm_state" in loaded.train_state_state_dict["A"]
    _, adapters, reconstructed_params, _, _ = prepare_env_and_adapters(loaded)
    assert tuple(adapters["A"]._policy.global_value_hidden) == (9,)
    assert "global_value_fn" in reconstructed_params["A"]

    metadata_path = artifact.path / "metadata.json"
    mismatched_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    mismatched_metadata["trainer"]["global_credit"]["mode"] = (
        "agent_conditioned"
    )
    metadata_path.write_text(
        json.dumps(mismatched_metadata),
        encoding="utf-8",
    )
    mismatched = load_training_artifact(artifact.path, load_params=False)
    assert mismatched.compatibility.reconstruct is True
    assert mismatched.compatibility.resume is False
    with pytest.raises(RuntimeError, match="global-credit mode mismatch"):
        mismatched.require("resume")

    mismatched_metadata["trainer"]["global_credit"]["mode"] = (
        "agent_life_gae"
    )
    mismatched_metadata["trainer"]["global_credit"].pop("objective_version")
    metadata_path.write_text(
        json.dumps(mismatched_metadata),
        encoding="utf-8",
    )
    missing_objective = load_training_artifact(
        artifact.path, load_params=False
    )
    assert missing_objective.compatibility.reconstruct is True
    assert missing_objective.compatibility.resume is False
    with pytest.raises(RuntimeError, match="objective metadata is missing"):
        missing_objective.require("resume")


def test_agent_conditioned_empty_alive_minibatch_stays_finite():
    _, exp_cfg = _build_minimal_env_with_terms()
    exp_cfg.types["A"].init_count = 0
    env = BioMAREnv(exp_cfg)
    cfg = MAPPOConfig(
        horizon=2,
        minibatch_size=2,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        global_credit_mode="agent_conditioned",
    )

    outputs = mappo_train(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(813),
    )

    for name, values in outputs["metrics_time_env"].items():
        assert np.all(np.isfinite(np.asarray(values))), name
    np.testing.assert_array_equal(
        np.asarray(outputs["metrics_time_env"]["value_loss_global_agent"]),
        np.zeros((1, 1, 1), dtype=np.float32),
    )


def _build_minimal_env_with_terms():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=3, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=True,
            death=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(
            terms={
                "energy": RewardsTermCfg(weight=0.1, types=["A"], scope="individual"),
                "proliferation": RewardsTermCfg(weight=1.0, target={"A": 2.0}, scope="global"),
            }
        ),
    )
    return BioMAREnv(exp_cfg), exp_cfg


def _build_policy_mutation_env():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["sA"], secreted=[], receptors=["rA"], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["sA"],
            surface_decay_channels=["sA"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
            mutations={
                "policy_mutation": {
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.2,
                    "scale_max": 0.2,
                }
            },
        ),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={"energy": RewardsTermCfg(weight=1.0, types=["A"], scope="individual")}),
    )
    return BioMAREnv(exp_cfg), exp_cfg


def _build_generic_tf_update_env():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=["rA"], tf_dim=2, tf_update_alpha=0.2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={"energy": RewardsTermCfg(weight=1.0, types=["A"], scope="individual")}),
    )
    return BioMAREnv(exp_cfg), exp_cfg


def _build_schedule_semantics_env():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["ligA"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["ligA"],
            surface_decay_channels=["ligA"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(
            terms={
                "survival": RewardsTermCfg(
                    weight=1.0,
                    types=["A"],
                    scope="individual",
                    weight_schedule={
                        "enabled": True,
                        "kind": "linear",
                        "start": 0.0,
                        "end": 1.0,
                        "steps": 2,
                    },
                )
            }
        ),
    )
    return BioMAREnv(exp_cfg), exp_cfg


def _build_two_type_alive_metric_env():
    def _type_cfg(name: str, init_count: int) -> AgentTypeCfg:
        return AgentTypeCfg(
            name=name,
            max_agents=3,
            init_count=init_count,
            physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
            biochem=BiochemChannelsCfg(surface=[], secreted=["secA"], receptors=[], tf_dim=2),
            contact=ContactCfg(radius=1.0, neighbor_limit=3, reducers=["mean"]),
            observables=ObservablesCfg(features=[]),
            actions=ActionsCfg(
                velocity=False,
                surface_prod_channels=[],
                surface_decay_channels=[],
                secreted_prod_channels=["secA"],
                secreted_decay_channels=["secA"],
                secreted_release_channels=["secA"],
                field_endocytosis_channels=[],
                receptor_prod_channels=[],
                receptor_decay_channels=[],
                proliferation=False,
                death=False,
                differentiate=False,
            ),
            perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
        )

    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={"secA": {"diffusion": 0.0, "decay": 0.0, "init": "zero"}}),
        types={
            "A": _type_cfg("A", 1),
            "B": _type_cfg("B", 2),
        },
        rewards=RewardsCfg(terms={"energy": RewardsTermCfg(weight=0.1, types=["A", "B"], scope="individual")}),
    )
    return BioMAREnv(exp_cfg), exp_cfg


def test_wandb_logger_uses_explicit_training_step(monkeypatch: pytest.MonkeyPatch):
    logged_calls = []
    finished = []

    class _FakeRun:
        dir = "/tmp/wandb/run-test/files"

        def define_metric(self, *_args, **_kwargs):
            return None

        def finish(self):
            finished.append(True)

    fake_run = _FakeRun()

    fake_wandb = types.SimpleNamespace(
        init=lambda **_kwargs: fake_run,
        log=lambda data, **kwargs: logged_calls.append((data, kwargs)),
        tensorboard=types.SimpleNamespace(patch=lambda **_kwargs: None),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    logger = WandbLogger(
        project="unit-test",
        entity=None,
        run_name=None,
        notes=None,
        tags=None,
        mode="offline",
        config=None,
        sync_tensorboard=False,
        tensorboard_log_dir=None,
    )

    logger.log_scalars(7, {"reward/mean": 1.25, "global_step": 7.0})
    logger.close()

    assert len(logged_calls) == 1
    payload, kwargs = logged_calls[0]
    assert kwargs["step"] == 7
    assert payload["global_step"] == 7.0
    assert payload["reward/mean"] == pytest.approx(1.25)
    assert finished == [True]


def test_direct_wandb_metrics_disabled_when_tensorboard_sync_is_active():
    wandb_logger = object()
    tb_logger = object()

    assert should_log_direct_wandb_metrics(wandb_logger, tb_logger, sync_tensorboard=False) is True
    assert should_log_direct_wandb_metrics(wandb_logger, tb_logger, sync_tensorboard=True) is False
    assert should_log_direct_wandb_metrics(wandb_logger, None, sync_tensorboard=True) is True
    assert should_log_direct_wandb_metrics(None, tb_logger, sync_tensorboard=True) is False


def _build_policy_init_env(
    *,
    init_params_path_a=None,
    init_params_type_a=None,
    init_params_path_b=None,
    include_extra_type=False,
):
    type_a = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        trainable=True,
        init_params_path=init_params_path_a,
        init_params_type=init_params_type_a,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["sA"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["sA"],
            surface_decay_channels=["sA"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    types = {"A": type_a}
    if init_params_path_b is not None:
        type_b = AgentTypeCfg(
            name="B",
            max_agents=2,
            init_count=2,
            trainable=False,
            init_params_path=init_params_path_b,
            physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
            biochem=BiochemChannelsCfg(surface=["sA"], secreted=[], receptors=[], tf_dim=2),
            contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean"]),
            observables=ObservablesCfg(features=[]),
            actions=ActionsCfg(
                velocity=False,
                surface_prod_channels=["sA"],
                surface_decay_channels=["sA"],
                secreted_prod_channels=[],
                secreted_decay_channels=[],
                secreted_release_channels=[],
                field_endocytosis_channels=[],
                receptor_prod_channels=[],
                receptor_decay_channels=[],
                proliferation=False,
                death=False,
            ),
            perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
        )
        types["B"] = type_b
    if include_extra_type:
        type_c = AgentTypeCfg(
            name="C",
            max_agents=1,
            init_count=1,
            trainable=False,
            physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
            biochem=BiochemChannelsCfg(
                surface=["sA"],
                secreted=[],
                receptors=[],
                tf_dim=2,
                tf_init_mode="random_by_type",
            ),
            contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean"]),
            observables=ObservablesCfg(features=[]),
            actions=ActionsCfg(
                velocity=False,
                surface_prod_channels=[],
                surface_decay_channels=[],
                secreted_prod_channels=[],
                secreted_decay_channels=[],
                secreted_release_channels=[],
                field_endocytosis_channels=[],
                receptor_prod_channels=[],
                receptor_decay_channels=[],
                proliferation=False,
                death=False,
            ),
            perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
        )
        types["C"] = type_c

    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types=types,
        rewards=RewardsCfg(terms={"energy": RewardsTermCfg(weight=1.0, types=["A"], scope="individual")}),
    )
    return BioMAREnv(exp_cfg), exp_cfg


def _policy_init_params(env: BioMAREnv, type_name: str):
    ts = env.type_static[type_name]
    pol = _small_generic_policy(env, type_name)
    obs0 = jnp.zeros((ts.N, len(ts.obs_spec)), dtype=jnp.float32)
    tf0 = jnp.zeros((ts.N, ts.tf_dim), dtype=jnp.float32)
    rec0 = jnp.zeros((ts.N, ts.R), dtype=jnp.float32)
    pop_dummy = (
        jnp.zeros((env.population_feature_dim,), dtype=jnp.float32)
        if hasattr(env, "population_feature_dim")
        else None
    )
    key = jax.random.PRNGKey(123)
    if pop_dummy is not None:
        variables = pol.init(key, obs0, tf0, rec0, population_vec=pop_dummy, rng=key)
    else:
        variables = pol.init(key, obs0, tf0, rec0, rng=key)
    return variables["params"]


def _mean_env_metrics(metrics_env):
    metrics_mean = {}
    for name, values in metrics_env.items():
        arr = np.array(values)
        if arr.ndim == 3:
            metrics_mean[name] = arr.mean(axis=1)
        else:
            metrics_mean[name] = arr
    return metrics_mean

def test_mappo_training_smoke():
    exp_cfg = load_experiment_cfg("proliferation.yaml")

    env = BioMAREnv(exp_cfg)

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=16,
        minibatch_size=128,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    steps = 2
    rng_key = jax.random.PRNGKey(0)
    result = mappo_train(env, exp_cfg, steps=steps, config=mappo_cfg, rng_key=rng_key)

    params_by_type = result["params_by_type"]
    assert set(params_by_type.keys()) == set(env.types)
    _assert_tree_finite(params_by_type)

    metrics_env = result["metrics_time_env"]
    assert metrics_env
    for name, series in metrics_env.items():
        arr = np.array(series)
        assert arr.shape[0] == steps
        assert np.all(np.isfinite(arr)), f"Env metric {name} contains non-finite values"

    metrics_mean = _mean_env_metrics(metrics_env)
    for name, series in metrics_mean.items():
        assert series.shape[0] == steps
        if series.ndim == 2:
            assert series.shape[1] == len(env.types)
        assert np.all(np.isfinite(series)), f"Metric {name} contains non-finite values"

    runner_state = result.get("runner_state")
    assert runner_state is not None
    _, env_state, _, _, _, _ = runner_state

    step_idx = np.array(env_state.step_idx)
    assert step_idx.shape[0] == mappo_cfg.num_envs
    assert np.all(step_idx >= steps)

    # Ensure stored population features stay finite after training run
    first_env_state = jax.tree_util.tree_map(lambda x: x[0], env_state)
    pop_vec = env.population_pack(first_env_state)
    assert np.all(np.isfinite(np.array(pop_vec)))


def test_mappo_policy_mutation_smoke_with_generic_policy():
    env, exp_cfg = _build_policy_mutation_env()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        entropy_coef=0.0,
    )

    result = mappo_train(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(21))

    assert set(result["params_by_type"].keys()) == {"A"}
    _assert_tree_finite(result["params_by_type"])


def test_mappo_generic_tf_update_smoke():
    env, exp_cfg = _build_generic_tf_update_env()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        entropy_coef=0.0,
    )

    result = mappo_train(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(31))

    assert set(result["params_by_type"].keys()) == {"A"}
    _assert_tree_finite(result["params_by_type"])


def test_mappo_generic_action_applicability_static_refractory_and_full_capacity_smoke():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=["sA"],
            secreted=[],
            receptors=[],
            tf_dim=1,
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["sA"],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation={
                "enabled": True,
                "min_division_time": 100.0,
                "min_division_time_unit": "hour",
            },
            death={
                "enabled": True,
                "min_death_time": 100.0,
                "min_death_time_unit": "hour",
            },
        ),
        static_actions=StaticActionsCfg(surface_prod={"sA": 0.25}),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
        ),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(
            terms={
                "energy": RewardsTermCfg(
                    weight=0.1,
                    types=["A"],
                    scope="individual",
                )
            }
        ),
    )
    env = BioMAREnv(exp_cfg)
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        entropy_coef=0.01,
    )

    result = mappo_train(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(32),
    )

    _assert_tree_finite(result["params_by_type"])
    for series in result["metrics_time_env"].values():
        assert np.all(np.isfinite(np.asarray(series)))


def test_type_buffers_store_only_packed_lifecycle_applicability():
    applicability_fields = {
        name
        for name in TypeBuffers.__dataclass_fields__
        if "applicability" in name or "score" in name
    }
    assert applicability_fields == {"lifecycle_score_bits"}


def test_mappo_policy_mutation_rejects_non_generic_policy():
    env, exp_cfg = _build_policy_mutation_env()
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=lambda env, type_name: object(),
        donate_env_state=False,
        donate_trainstate=False,
    )

    with pytest.raises(ValueError, match="policy_mutation"):
        build_runner(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(0))


def test_mappo_trainable_warm_start_from_params_dir(tmp_path):
    source_env, _ = _build_policy_init_env()
    params_a = _policy_init_params(source_env, "A")
    params_dir = tmp_path / "init_params"
    save_params({"A": params_a}, params_dir)

    env, exp_cfg = _build_policy_init_env(init_params_path_a=str(params_dir))
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        init_params_base_dir=str(tmp_path),
    )

    runner = build_runner(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(0))
    init_state = runner.initial_state[0]["A"]
    _assert_tree_allclose(init_state.params, params_a)


def test_mappo_trainable_warm_start_from_artifact_dir(tmp_path):
    source_env, source_exp = _build_policy_init_env()
    params_a = _policy_init_params(source_env, "A")

    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=source_env,
        experiment_config=source_exp,
        training_config=MAPPOConfig(policy_ctor=None),
        training_outputs={"params_by_type": {"A": params_a}, "metrics_time_env": {}},
        run_id="warm_start_source",
        save_train_state=False,
        save_npz_params=True,
    )

    env, exp_cfg = _build_policy_init_env(init_params_path_a=str(artifact.path))
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        init_params_base_dir=str(tmp_path),
    )

    runner = build_runner(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(0))
    init_state = runner.initial_state[0]["A"]
    _assert_tree_allclose(init_state.params, params_a)


def test_mappo_frozen_untrainable_policy_is_loaded_and_preserved(tmp_path):
    source_env, _ = _build_policy_init_env(init_params_path_b="placeholder")
    params_b = _policy_init_params(source_env, "B")
    params_dir = tmp_path / "frozen_params"
    save_params({"B": params_b}, params_dir)

    env, exp_cfg = _build_policy_init_env(init_params_path_b=str(params_dir))
    assert env.type_static["B"].policy_driven_when_untrainable

    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        init_params_base_dir=str(tmp_path),
    )
    result = mappo_train(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(11))

    assert set(result["params_by_type"].keys()) == {"A", "B"}
    assert set(result["train_state_by_type"].keys()) == {"A"}
    _assert_tree_allclose(result["params_by_type"]["B"], params_b)


def test_mappo_frozen_untrainable_policy_allows_value_shape_drift(tmp_path):
    source_env, _ = _build_policy_init_env(init_params_path_b="placeholder")
    params_b = _policy_init_params(source_env, "B")
    params_dir = tmp_path / "frozen_params"
    save_params({"B": params_b}, params_dir)

    env, exp_cfg = _build_policy_init_env(
        init_params_path_b=str(params_dir),
        include_extra_type=True,
    )
    assert env.population_feature_dim != source_env.population_feature_dim

    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        init_params_base_dir=str(tmp_path),
    )
    result = mappo_train(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(12))

    loaded_b = result["params_by_type"]["B"]
    _assert_actor_params_allclose(loaded_b, params_b)

    loaded_flat = _flatten_params(loaded_b)
    source_flat = _flatten_params(params_b)
    value_shape_drift = [
        key
        for key in sorted(_value_param_keys(loaded_flat) & _value_param_keys(source_flat))
        if np.asarray(loaded_flat[key]).shape != np.asarray(source_flat[key]).shape
    ]
    assert value_shape_drift


def test_mappo_frozen_untrainable_policy_rejects_actor_shape_mismatch(tmp_path):
    source_env, _ = _build_policy_init_env(init_params_path_b="placeholder")
    params_b = _policy_init_params(source_env, "B")
    flat = _flatten_params(params_b)
    actor_key = sorted(_actor_param_keys(flat))[0]
    flat[actor_key] = jnp.zeros((1,), dtype=jnp.asarray(flat[actor_key]).dtype)
    bad_params_b = freeze(traverse_util.unflatten_dict(flat))

    params_dir = tmp_path / "bad_frozen_params"
    save_params({"B": bad_params_b}, params_dir)

    env, exp_cfg = _build_policy_init_env(init_params_path_b=str(params_dir))
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        init_params_base_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match="actor shape mismatch"):
        build_runner(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(0))


def test_mappo_init_params_incompatible_tree_raises(tmp_path):
    params_dir = tmp_path / "bad_params"
    save_params({"A": {"bad": {"kernel": jnp.ones((1, 1), dtype=jnp.float32)}}}, params_dir)

    env, exp_cfg = _build_policy_init_env(init_params_path_a=str(params_dir))
    cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=4,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        init_params_base_dir=str(tmp_path),
    )
    with pytest.raises(ValueError):
        build_runner(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(0))


def test_mappo_entropy_coef_schedule_tapers():
    exp_cfg = load_experiment_cfg("proliferation.yaml")

    env = BioMAREnv(exp_cfg)

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.3,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=8,
        minibatch_size=64,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    steps = 3
    rng_key = jax.random.PRNGKey(17)
    result = mappo_train(env, exp_cfg, steps=steps, config=mappo_cfg, rng_key=rng_key)

    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    entropy_coeff_metrics = np.array(metrics_mean["entropy_coef"])
    assert entropy_coeff_metrics.shape == (steps, len(env.types))

    expected = np.linspace(mappo_cfg.entropy_coef, 0.0, num=steps, dtype=np.float32)
    for column in range(entropy_coeff_metrics.shape[1]):
        np.testing.assert_allclose(
            entropy_coeff_metrics[:, column],
            expected,
            rtol=1e-5,
            atol=1e-5,
        )


def test_mappo_entropy_coef_schedule_uses_cosine_curve():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.3,
        entropy_coef_schedule={
            "enabled": True,
            "kind": "cosine",
            "end": 0.0,
            "steps": 3,
        },
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=8,
        minibatch_size=64,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    steps = 4
    result = mappo_train(env, exp_cfg, steps=steps, config=mappo_cfg, rng_key=jax.random.PRNGKey(19))

    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    entropy_coeff_metrics = np.array(metrics_mean["entropy_coef"])
    assert entropy_coeff_metrics.shape == (steps, len(env.types))

    progress = np.array(
        [
            _cosine_progress(0.0),
            _cosine_progress(1.0 / 3.0),
            _cosine_progress(2.0 / 3.0),
            _cosine_progress(1.0),
        ],
        dtype=np.float32,
    )
    expected = _schedule_values(mappo_cfg.entropy_coef, 0.0, progress)
    for column in range(entropy_coeff_metrics.shape[1]):
        np.testing.assert_allclose(
            entropy_coeff_metrics[:, column],
            expected,
            rtol=1e-5,
            atol=1e-5,
        )

def test_mappo_multi_seed_returns_runner_states():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=32,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    rng_keys = jax.random.split(jax.random.PRNGKey(5), 2)
    result = train_multi_seed(env, exp_cfg, steps=1, config=mappo_cfg, rng_keys=rng_keys)

    assert "runner_state" in result
    assert "train_state_by_type" in result

    runner_state = result["runner_state"]
    assert isinstance(runner_state, tuple) and len(runner_state) == 6
    states_by_type, env_state_stack, _, keys_stack, _, update_count = runner_state

    assert set(states_by_type.keys()) == set(env.types)
    assert np.array(keys_stack).shape[0] == rng_keys.shape[0]

    for tname, state in states_by_type.items():
        step = np.array(state.step)
        assert step.shape[0] == rng_keys.shape[0]
        _assert_tree_finite(state.params)

    train_states = result["train_state_by_type"]
    assert set(train_states.keys()) == set(env.types)
    for tname in env.types:
        state = train_states[tname]
        assert np.array(state.step).shape[0] == rng_keys.shape[0]
        _assert_tree_finite(state.params)

    step_idx = np.array(env_state_stack.step_idx)
    assert step_idx.shape[0] == rng_keys.shape[0]
    assert np.array(update_count).shape[0] == rng_keys.shape[0]

def test_mappo_episode_reward_override():
    exp_cfg = load_experiment_cfg("proliferation.yaml")

    env = BioMAREnv(exp_cfg)
    seen_field_means = []

    def _episode_reward_override(traj_by_t, traj_global, env_state):
        del env_state
        assert all(buf.pop.ndim == 3 for buf in traj_by_t.values())

        def _apply(buf):
            return buf.replace(rewards=jnp.full_like(buf.rewards, 5.0))

        def _record_field_means(field_means):
            seen_field_means.append((field_means.shape, field_means.dtype))

        jax.debug.callback(_record_field_means, traj_global.field_means)
        traj_by_t = {t: _apply(buf) for t, buf in traj_by_t.items()}
        traj_global = traj_global.replace(
            rewards=jnp.full_like(traj_global.rewards, 7.0),
            reward_terms=jnp.full_like(traj_global.reward_terms, 7.0),
            episode_diagnostics={"terminal_outcome": jnp.full((1,), 0.75)},
        )
        return traj_by_t, traj_global

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=16,
        minibatch_size=128,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        episode_reward_fn=_episode_reward_override,
    )

    steps = 2
    rng_key = jax.random.PRNGKey(1)
    result = mappo_train(env, exp_cfg, steps=steps, config=mappo_cfg, rng_key=rng_key)

    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    reward_metrics = np.array(metrics_mean["reward"])
    assert reward_metrics.shape == (steps, len(env.types))
    assert np.allclose(reward_metrics, 5.0, atol=1e-6)
    global_reward_metrics = np.array(metrics_mean["global_reward"])
    assert global_reward_metrics.shape == (steps, len(env.types))
    assert np.allclose(global_reward_metrics, 7.0, atol=1e-6)
    np.testing.assert_allclose(
        metrics_mean["episode_diagnostic/terminal_outcome"], 0.75
    )
    assert seen_field_means
    expected_field_count = len(env.world_static.field_names)
    assert seen_field_means[0] == (
        (mappo_cfg.horizon, mappo_cfg.num_envs, expected_field_count),
        np.dtype("float32"),
    )


def test_mappo_logs_reward_term_metrics():
    env, exp_cfg = _build_minimal_env_with_terms()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=4,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        use_two_stream_rewards=True,
        wG=0.5,
    )

    result = mappo_train(env, exp_cfg, steps=1, config=mappo_cfg, rng_key=jax.random.PRNGKey(0))
    metrics_env = result["metrics_time_env"]

    assert "reward_term/energy" in metrics_env
    assert "global_reward_term/proliferation" in metrics_env

    for name in ("reward_term/energy", "global_reward_term/proliferation"):
        arr = np.array(metrics_env[name])
        assert np.all(np.isfinite(arr)), f"Metric {name} contains non-finite values"


def test_mappo_logs_alive_agents_per_type():
    env, exp_cfg = _build_two_type_alive_metric_env()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=4,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    result = mappo_train(env, exp_cfg, steps=1, config=mappo_cfg, rng_key=jax.random.PRNGKey(9))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    alive_metrics = np.array(metrics_mean["alive_agents"])

    assert alive_metrics.shape == (1, len(env.types))
    np.testing.assert_allclose(alive_metrics[0], np.array([1.0, 2.0], dtype=np.float32), atol=1e-5)
    assert not np.allclose(alive_metrics[0, 0], alive_metrics[0, 1])


def test_reward_weight_schedule_uses_training_step_index():
    env, exp_cfg = _build_schedule_semantics_env()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=4,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        use_two_stream_rewards=False,
    )

    result = mappo_train(env, exp_cfg, steps=2, config=mappo_cfg, rng_key=jax.random.PRNGKey(0))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    reward_metrics = np.array(metrics_mean["reward"])

    assert reward_metrics.shape == (2, len(env.types))
    np.testing.assert_allclose(reward_metrics[:, 0], np.array([0.5, 1.0], dtype=np.float32), atol=1e-5)


def test_reward_weight_schedule_continues_across_runner_chunks():
    env_full, exp_cfg_full = _build_schedule_semantics_env()
    env_chunked, exp_cfg_chunked = _build_schedule_semantics_env()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=4,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        use_two_stream_rewards=False,
    )

    rng_key = jax.random.PRNGKey(0)
    runner_full = build_runner(env_full, exp_cfg_full, steps=2, config=mappo_cfg, rng_key=rng_key)
    _runner_state_full, metrics_full, _ = runner_full.run_steps(runner_full.initial_state, 2)

    runner_chunked = build_runner(env_chunked, exp_cfg_chunked, steps=2, config=mappo_cfg, rng_key=rng_key)
    runner_state_chunked, metrics_chunk_1, _ = runner_chunked.run_steps(runner_chunked.initial_state, 1)
    runner_state_chunked, metrics_chunk_2, _ = runner_chunked.run_steps(runner_state_chunked, 1)

    reward_full = np.array(metrics_full["reward"])
    reward_chunked = np.concatenate(
        [np.array(metrics_chunk_1["reward"]), np.array(metrics_chunk_2["reward"])],
        axis=0,
    )

    np.testing.assert_allclose(reward_chunked, reward_full, atol=1e-5)
    assert int(np.array(runner_state_chunked[-1]).item()) == 2


def test_mappo_wg_sigmoid_schedule_uses_shared_curve():
    env, exp_cfg = _build_minimal_env_with_terms()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=4,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        use_two_stream_rewards=True,
        wG=0.0,
        wG_schedule={
            "enabled": True,
            "kind": "sigmoid",
            "start": 0.0,
            "end": 1.0,
            "steps": 4,
            "midpoint": 0.5,
            "steepness": 10.0,
        },
    )

    result = mappo_train(env, exp_cfg, steps=4, config=mappo_cfg, rng_key=jax.random.PRNGKey(5))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    wg_metrics = np.array(metrics_mean["wG"])[:, 0]
    expected = np.array(
        [
            _normalized_sigmoid_progress(0.25),
            _normalized_sigmoid_progress(0.5),
            _normalized_sigmoid_progress(0.75),
            _normalized_sigmoid_progress(1.0),
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(wg_metrics, expected, atol=1e-5)


def test_mappo_wg_cosine_schedule_uses_shared_curve():
    env, exp_cfg = _build_minimal_env_with_terms()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=4,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        use_two_stream_rewards=True,
        wG=0.0,
        wG_schedule={
            "enabled": True,
            "kind": "cosine",
            "start": 0.0,
            "end": 1.0,
            "steps": 4,
        },
    )

    result = mappo_train(env, exp_cfg, steps=4, config=mappo_cfg, rng_key=jax.random.PRNGKey(5))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    wg_metrics = np.array(metrics_mean["wG"])[:, 0]
    expected = np.array(
        [
            _cosine_progress(0.25),
            _cosine_progress(0.5),
            _cosine_progress(0.75),
            _cosine_progress(1.0),
        ],
        dtype=np.float32,
    )

    np.testing.assert_allclose(wg_metrics, expected, atol=1e-5)


def test_mappo_learning_rate_schedule_defaults_to_linear_decay():
    env, exp_cfg = _build_minimal_env_with_terms()

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=64,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    result = mappo_train(env, exp_cfg, steps=4, config=mappo_cfg, rng_key=jax.random.PRNGKey(23))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    lr_metrics = np.array(metrics_mean["lr"])[:, 0]
    expected = _schedule_values(
        mappo_cfg.learning_rate,
        mappo_cfg.learning_rate / 10.0,
        np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32),
    )

    np.testing.assert_allclose(lr_metrics, expected, rtol=1e-5, atol=1e-8)


def test_mappo_learning_rate_schedule_steps_are_ppo_updates():
    env, exp_cfg = _build_minimal_env_with_terms()
    final_lr = 6e-5
    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        learning_rate_schedule={
            "enabled": True,
            "kind": "linear",
            "end": final_lr,
            "steps": 4,
        },
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=3,
        epochs=2,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    result = mappo_train(env, exp_cfg, steps=4, config=mappo_cfg, rng_key=jax.random.PRNGKey(31))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    lr_metrics = np.array(metrics_mean["lr"])[:, 0]
    expected = _schedule_values(
        mappo_cfg.learning_rate,
        final_lr,
        np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32),
    )

    np.testing.assert_allclose(lr_metrics, expected, rtol=1e-5, atol=1e-8)


def test_mappo_learning_rate_schedule_ppo_clock_survives_early_kl_stops():
    env, exp_cfg = _build_minimal_env_with_terms()
    final_lr = 6e-5
    steps = 4
    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        learning_rate_schedule={
            "enabled": True,
            "kind": "linear",
            "end": final_lr,
            "steps": steps,
        },
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=3,
        epochs=2,
        target_kl=-1.0,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    result = mappo_train(
        env,
        exp_cfg,
        steps=steps,
        config=mappo_cfg,
        rng_key=jax.random.PRNGKey(31),
    )
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    lr_metrics = np.array(metrics_mean["lr"])[:, 0]
    expected = _schedule_values(
        mappo_cfg.learning_rate,
        final_lr,
        np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float32),
    )

    np.testing.assert_allclose(lr_metrics, expected, rtol=1e-5, atol=1e-8)
    assert np.all(np.array(metrics_mean["kl_stop"])[:, 0] > 0.0)
    actor_state = result["runner_state"][0]["A"]
    planned_optimizer_steps = (
        steps
        * mappo_cfg.epochs
        * max(
            1,
            (
                mappo_cfg.horizon
                * env.type_static["A"].N
                * mappo_cfg.num_envs
            )
            // mappo_cfg.minibatch_size,
        )
    )
    assert int(actor_state.step) == 0
    assert int(actor_state.step) < planned_optimizer_steps


def test_mappo_learning_rate_schedule_uses_cosine_curve():
    env, exp_cfg = _build_minimal_env_with_terms()
    final_lr = 7.5e-5
    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        learning_rate_schedule={
            "enabled": True,
            "kind": "cosine",
            "end": final_lr,
            "steps": 4,
        },
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=64,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    result = mappo_train(env, exp_cfg, steps=4, config=mappo_cfg, rng_key=jax.random.PRNGKey(29))
    metrics_mean = _mean_env_metrics(result["metrics_time_env"])
    lr_metrics = np.array(metrics_mean["lr"])[:, 0]
    expected = _schedule_values(
        mappo_cfg.learning_rate,
        final_lr,
        np.array(
            [
                _cosine_progress(0.25),
                _cosine_progress(0.5),
                _cosine_progress(0.75),
                _cosine_progress(1.0),
            ],
            dtype=np.float32,
        ),
    )

    np.testing.assert_allclose(lr_metrics, expected, rtol=1e-5, atol=1e-8)


def test_mappo_target_kl_early_stop_reduces_updates():
    base_kwargs = dict(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=8,
        minibatch_size=32,
        epochs=2,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )

    cfg_no_stop = MAPPOConfig(**base_kwargs)
    cfg_stop = MAPPOConfig(**base_kwargs, target_kl=1e-8)

    steps = 1

    exp_cfg_no_stop = load_experiment_cfg("proliferation.yaml")
    env_no_stop = BioMAREnv(exp_cfg_no_stop)
    rng_key = jax.random.PRNGKey(0)
    result_no_stop = mappo_train(env_no_stop, exp_cfg_no_stop, steps=steps, config=cfg_no_stop, rng_key=rng_key)

    exp_cfg_stop = load_experiment_cfg("proliferation.yaml")
    env_stop = BioMAREnv(exp_cfg_stop)
    rng_key = jax.random.PRNGKey(0)
    result_stop = mappo_train(env_stop, exp_cfg_stop, steps=steps, config=cfg_stop, rng_key=rng_key)

    metrics_mean_stop = _mean_env_metrics(result_stop["metrics_time_env"])
    kl_stop_metrics = np.array(metrics_mean_stop["kl_stop"])
    assert np.any(kl_stop_metrics > 0.0)

    no_stop_states = result_no_stop["runner_state"][0]
    stop_states = result_stop["runner_state"][0]
    for t_name in env_stop.types:
        assert int(no_stop_states[t_name].step) > int(stop_states[t_name].step)


def test_mappo_target_kl_rejects_exceeded_minibatch_and_masks_stopped_metrics():
    env, exp_cfg = _build_minimal_env_with_terms()
    cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=3,
        epochs=2,
        target_kl=-1.0,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
    )
    runner = build_runner(
        env,
        exp_cfg,
        steps=1,
        config=cfg,
        rng_key=jax.random.PRNGKey(41),
    )
    initial_actor_state = runner.initial_state[0]["A"]

    runner_state, metrics_env, _ = runner.run_steps(runner.initial_state, 1)
    final_actor_state = runner_state[0]["A"]
    metrics_mean = _mean_env_metrics(metrics_env)

    assert int(initial_actor_state.step) == 0
    assert int(final_actor_state.step) == 0
    _assert_tree_allclose(final_actor_state.params, initial_actor_state.params)
    _assert_tree_allclose(final_actor_state.opt_state, initial_actor_state.opt_state)
    np.testing.assert_allclose(
        np.asarray(metrics_mean["kl_stop"])[0, 0],
        1.0,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(metrics_mean["ppo_warning"])[0, 0],
        0.0,
        rtol=0.0,
        atol=0.0,
    )
