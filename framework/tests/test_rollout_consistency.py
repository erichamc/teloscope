# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import jax
import jax.numpy as jnp

from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.agents.policies.rollout import (
    build_batched_policy_sampler,
    build_rollout_ops,
    build_static_action_score_mask,
    execute_batched_policy_step,
)
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.analysis.adapters import GenericPolicyAdapter
from biomarl.analysis.capture import Tracer
from biomarl.analysis.types import TraceSpec
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core.action_scoring import LIFECYCLE_DEATH_BIT
from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.utils.trajectory import collect_snapshot, run_trajectory

from ._config_utils import load_experiment_cfg


def _build_env() -> BioMAREnv:
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    type_name = next(iter(exp_cfg.types))
    type_cfg = exp_cfg.types[type_name]
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    return BioMAREnv(exp_cfg)


def _policy_ctor():
    return build_policy_ctor(
        kind="generic",
        params={
            "policy_hidden": (32, 32),
            "value_hidden": (32, 32),
            "rec_activation_hidden": (32, 32),
        },
    )


def _init_policy_params(env: BioMAREnv, type_name: str, policy_ctor, seed: int = 0):
    ts = env.type_static[type_name]
    policy = policy_ctor(env, type_name)
    obs0 = jnp.zeros((ts.N, len(ts.obs_spec)), dtype=jnp.float32)
    tf0 = jnp.zeros((ts.N, ts.tf_dim), dtype=jnp.float32)
    rec0 = jnp.zeros((ts.N, ts.R), dtype=jnp.float32)
    pop0 = jnp.zeros((getattr(env, "population_feature_dim", 0),), dtype=jnp.float32)
    policy_mutation0 = None
    if bool(ts.has_policy_mutation):
        policy_mutation0 = PolicyMutationState(
            active=jnp.zeros((ts.N,), dtype=jnp.bool_),
            seed=jnp.zeros((ts.N,), dtype=jnp.int32),
            scale=jnp.zeros((ts.N,), dtype=jnp.float32),
        )
    key = jax.random.PRNGKey(seed)
    variables = policy.init(
        key,
        obs0,
        tf0,
        rec0,
        population_vec=pop0,
        policy_mutation=policy_mutation0,
        rng=key,
    )
    return policy, variables["params"]


def _shared_step_from_run_trajectory_rng(
    env: BioMAREnv,
    *,
    policy_ctor,
    params_by_type,
    rng: jax.Array,
):
    type_names = tuple(env.types)
    policy_types = tuple(t for t in type_names if t in params_by_type)
    action_dims = {t: int(sum(env.type_static[t].action_dims.values())) for t in type_names}

    key, reset_key = jax.random.split(rng)
    _, state = env.reset(reset_key)
    state_E = jax.tree_util.tree_map(lambda arr: arr[None, ...], state)
    rollout_ops = build_rollout_ops(env, all_types=type_names, sampled_types=policy_types)
    samplers = {}
    for type_name in policy_types:
        policy = policy_ctor(env, type_name)
        samplers[type_name] = build_batched_policy_sampler(
            policy.apply,
            use_policy_mutation=bool(env.type_static[type_name].has_policy_mutation),
            deterministic_birth_death=False,
        )
    keys_split = jax.random.split(key, len(policy_types) + 1)
    step_fn = jax.jit(
        lambda env_state_E: execute_batched_policy_step(
            env_state_E,
            ops=rollout_ops,
            types_all=type_names,
            sampled_types=policy_types,
            action_dims=action_dims,
            samplers=samplers,
            params_by_type=params_by_type,
            keys_by_type={t: keys_split[idx + 1][None, ...] for idx, t in enumerate(policy_types)},
            dtype=jnp.float32,
        )
    )
    step_out = step_fn(state_E)
    next_state = jax.tree_util.tree_map(lambda arr: arr[0], step_out["next_state"])
    return {
        "actions": {t: np.asarray(step_out["actions_pack"][t][0]) for t in type_names},
        "tf_post": {t: np.asarray(next_state.pops[t].biochem.tf) for t in type_names},
        "rec_act": {t: np.asarray(next_state.pops[t].biochem.rec_act) for t in type_names},
        "snapshot": collect_snapshot(env, next_state),
    }


def test_execute_batched_policy_step_emits_float32_field_means_and_low_precision_pop():
    env = _build_env()
    type_names = tuple(env.types)
    policy_types = ()
    action_dims = {t: int(sum(env.type_static[t].action_dims.values())) for t in type_names}

    _, reset_key = jax.random.split(jax.random.PRNGKey(123))
    _, state = env.reset(reset_key)
    state_E = jax.tree_util.tree_map(lambda arr: arr[None, ...], state)
    rollout_ops = build_rollout_ops(env, all_types=type_names, sampled_types=policy_types)

    step_out = execute_batched_policy_step(
        state_E,
        ops=rollout_ops,
        types_all=type_names,
        sampled_types=policy_types,
        action_dims=action_dims,
        samplers={},
        params_by_type={},
        keys_by_type={},
        dtype=jnp.float16,
    )

    assert step_out["pop_vec_env"].dtype == jnp.float16
    assert step_out["field_means_env"].dtype == jnp.float32
    assert step_out["field_means_env"].shape == (1, len(env.world_static.field_names))


def test_generic_rollout_log_prob_matches_immediate_reevaluation_with_lifecycle_bits():
    env = _build_env()
    type_name = env.types[0]
    type_names = tuple(env.types)
    policy_ctor = _policy_ctor()
    policy, params = _init_policy_params(env, type_name, policy_ctor, seed=19)
    ts = env.type_static[type_name]
    score_mask = build_static_action_score_mask(ts)
    _, state = env.reset(jax.random.PRNGKey(20))
    state_E = jax.tree_util.tree_map(lambda arr: arr[None, ...], state)
    rollout_ops = build_rollout_ops(
        env,
        all_types=type_names,
        sampled_types=(type_name,),
        lifecycle_score_types=(type_name,),
    )
    sampler = build_batched_policy_sampler(
        policy.apply,
        use_policy_mutation=bool(ts.has_policy_mutation),
        deterministic_birth_death=False,
        use_action_scoring=True,
        action_score_mask=score_mask,
    )
    sample_key = jax.random.PRNGKey(21)
    step_fn = jax.jit(
        lambda states: execute_batched_policy_step(
            states,
            ops=rollout_ops,
            types_all=type_names,
            sampled_types=(type_name,),
            action_dims={
                t: int(sum(env.type_static[t].action_dims.values()))
                for t in type_names
            },
            samplers={type_name: sampler},
            params_by_type={type_name: params},
            keys_by_type={type_name: sample_key[None, ...]},
            dtype=jnp.float32,
            action_scoring_types=(type_name,),
            lifecycle_score_types=(type_name,),
            default_lifecycle_score_bits={
                type_name: (
                    LIFECYCLE_DEATH_BIT
                    if (
                        ts.action_dims.get("p_die", 0) > 0
                        and ts.min_death_time <= 0.0
                        and not ts.has_lifecycle_mutation
                    )
                    else 0
                )
            },
        )
    )
    step_out = step_fn(state_E)
    sampled = step_out["sampled"][type_name]
    bits = sampled["lifecycle_score_bits"]
    assert bits.dtype == jnp.uint8
    assert bits.shape == sampled["logp"].shape

    reevaluation_kwargs = {}
    if ts.has_policy_mutation:
        reevaluation_kwargs["policy_mutation"] = jax.tree_util.tree_map(
            lambda arr: arr[0],
            sampled["policy_mutation"],
        )
    score_bits = bits[0]
    if (
        ts.action_dims.get("p_die", 0) > 0
        and ts.min_death_time <= 0.0
        and not ts.has_lifecycle_mutation
    ):
        score_bits = jnp.bitwise_or(
            score_bits,
            jnp.where(
                sampled["alive"][0],
                jnp.uint8(LIFECYCLE_DEATH_BIT),
                jnp.uint8(0),
            ),
        )
    _, reevaluated_logp, _ = policy.apply(
        {"params": params},
        sampled["obs"][0],
        sampled["tf"][0],
        sampled["rec"][0],
        sampled["pop"][0],
        sampled["actions"][0],
        rng=sample_key,
        action_score_mask=score_mask,
        lifecycle_score_bits=score_bits,
        method=GenericPolicy.value_entropy_and_log_prob,
        **reevaluation_kwargs,
    )
    reevaluated_logp = jnp.where(
        sampled["alive"][0],
        reevaluated_logp,
        jnp.zeros_like(reevaluated_logp),
    )
    np.testing.assert_allclose(
        np.asarray(reevaluated_logp),
        np.asarray(sampled["logp"][0]),
        rtol=2e-5,
        atol=2e-5,
    )


def _shared_step_from_tracer_rng(
    env: BioMAREnv,
    *,
    policy_ctor,
    params_by_type,
    rng: jax.Array,
):
    type_names = tuple(env.types)
    policy_types = tuple(t for t in type_names if t in params_by_type)
    action_dims = {t: int(sum(env.type_static[t].action_dims.values())) for t in type_names}

    rng, reset_key = jax.random.split(rng)
    rng, rollout_key = jax.random.split(rng)
    rollout_key, step_key = jax.random.split(rollout_key)
    reset_batched = jax.jit(jax.vmap(lambda key: env.reset(key)[1]))
    reset_keys = jax.random.split(reset_key, 1)
    state_E = reset_batched(reset_keys)
    rollout_ops = build_rollout_ops(env, all_types=type_names, sampled_types=policy_types)
    samplers = {}
    for type_name in policy_types:
        policy = policy_ctor(env, type_name)
        samplers[type_name] = build_batched_policy_sampler(
            policy.apply,
            use_policy_mutation=bool(env.type_static[type_name].has_policy_mutation),
            deterministic_birth_death=False,
        )
    keys_types = jax.random.split(step_key, len(policy_types) + 1)
    step_fn = jax.jit(
        lambda env_state_E: execute_batched_policy_step(
            env_state_E,
            ops=rollout_ops,
            types_all=type_names,
            sampled_types=policy_types,
            action_dims=action_dims,
            samplers=samplers,
            params_by_type=params_by_type,
            keys_by_type={
                t: jax.random.split(keys_types[idx + 1], 1)
                for idx, t in enumerate(policy_types)
            },
            dtype=jnp.float32,
        )
    )
    step_out = step_fn(state_E)
    next_state = jax.tree_util.tree_map(lambda arr: arr[0], step_out["next_state"])
    return {
        "actions": {t: np.asarray(step_out["actions_pack"][t][0]) for t in type_names},
        "tf_post": {t: np.asarray(next_state.pops[t].biochem.tf) for t in type_names},
        "rec_act": {t: np.asarray(next_state.pops[t].biochem.rec_act) for t in type_names},
    }


def _assert_snapshot_matches(snapshot_actual, snapshot_expected, type_name: str):
    for key in ("pos", "vel", "alive", "life_id", "clone_id", "parent_id", "division_elapsed", "death_elapsed"):
        np.testing.assert_allclose(
            np.asarray(snapshot_actual.populations[type_name][key]),
            np.asarray(snapshot_expected.populations[type_name][key]),
        )
    for key in ("surf", "sec", "rec", "rec_act", "tf"):
        np.testing.assert_allclose(
            np.asarray(snapshot_actual.biochem[type_name][key]),
            np.asarray(snapshot_expected.biochem[type_name][key]),
        )


def test_run_trajectory_one_step_matches_shared_rollout_core():
    env = _build_env()
    type_name = env.types[0]
    policy_ctor = _policy_ctor()
    _policy, params = _init_policy_params(env, type_name, policy_ctor, seed=7)
    rng = jax.random.PRNGKey(23)
    expected = _shared_step_from_run_trajectory_rng(
        env,
        policy_ctor=policy_ctor,
        params_by_type={type_name: params},
        rng=rng,
    )

    traj = run_trajectory(
        env,
        steps=1,
        policy_ctor=policy_ctor,
        policy_params={type_name: params},
        rng=rng,
    )

    np.testing.assert_allclose(traj.actions[0][type_name], expected["actions"][type_name])
    _assert_snapshot_matches(traj.snapshots[1], expected["snapshot"], type_name)


def test_tracer_one_step_matches_shared_rollout_core():
    env = _build_env()
    type_name = env.types[0]
    policy_ctor = _policy_ctor()
    policy, params = _init_policy_params(env, type_name, policy_ctor, seed=11)
    rng = jax.random.PRNGKey(37)
    expected = _shared_step_from_tracer_rng(
        env,
        policy_ctor=policy_ctor,
        params_by_type={type_name: params},
        rng=rng,
    )

    tracer = Tracer(
        {type_name: GenericPolicyAdapter(policy)},
        TraceSpec(tensors=["packed_action", "tf_post", "rec_act", "done"]),
    )
    dataset = tracer.rollout(
        env,
        params={type_name: params},
        rng=rng,
        episodes=1,
        max_steps=1,
        save_traces=False,
    )
    episode = dataset.episodes[0]

    np.testing.assert_allclose(
        episode.tensors[f"{type_name}/packed_action"][0],
        expected["actions"][type_name],
    )
    np.testing.assert_allclose(
        episode.tensors[f"{type_name}/tf_post"][0],
        expected["tf_post"][type_name],
    )
    np.testing.assert_allclose(
        episode.tensors[f"{type_name}/rec_act"][0],
        expected["rec_act"][type_name],
    )
