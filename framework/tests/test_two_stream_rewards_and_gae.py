# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.config.schemas import (
    ExperimentCfg,
    WorldCfg,
    AgentTypeCfg,
    PhysicsCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ObservablesCfg,
    ActionsCfg,
    TypePerturbationsCfg,
    RewardsCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.train.mappo import (
    MAPPOConfig,
    ValueNormState,
    _fuse_actor_advantages,
    _ppo_policy_loss_from_advantage,
    _resolved_global_return_gamma,
    _value_loss,
    _value_norm_update,
    build_agent_conditioned_global_targets,
    build_runner,
    compute_fixed_horizon_global_returns,
    compute_gae_global,
    compute_gae_individual,
    compute_life_safe_agent_gae,
    validate_mappo_config,
)


def _build_minimal_env_and_cfg():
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
    exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(exp), exp


_small_generic_policy = build_policy_ctor(kind="generic", params={"policy_hidden": (16, 16), "value_hidden": (32, 32)})


@pytest.mark.parametrize("mode", ["agent_conditioned", "agent_life_gae"])
def test_agent_global_mode_requires_a_resolved_global_reward_term(mode):
    _, exp_cfg = _build_minimal_env_and_cfg()
    with pytest.raises(ValueError, match="scope='global'"):
        validate_mappo_config(
            MAPPOConfig(global_credit_mode=mode),
            exp_cfg,
        )


def test_compute_gae_individual_terminates_on_death():
    rewards = jnp.array([[[1.0]], [[5.0]], [[5.0]]], dtype=jnp.float32)
    values = jnp.zeros_like(rewards)
    value_last = jnp.zeros((1, 1), dtype=jnp.float32)
    alive = jnp.array([[[1.0]], [[0.0]], [[0.0]]], dtype=jnp.float32)
    alive_last = jnp.array([[0.0]], dtype=jnp.float32)
    life_ids = jnp.array([[[0]], [[0]], [[0]]], dtype=jnp.int32)
    life_id_last = jnp.array([[0]], dtype=jnp.int32)
    done_env = jnp.zeros((3, 1), dtype=jnp.bool_)

    adv, _ = compute_gae_individual(
        rewards,
        values,
        value_last,
        alive,
        alive_last,
        life_ids,
        life_id_last,
        done_env,
        gamma=0.99,
        lam=0.95,
    )

    np.testing.assert_allclose(np.array(adv[0, 0, 0]), 1.0, rtol=1e-6, atol=1e-6)


def test_compute_gae_global_ignores_death():
    rewards = jnp.array([[1.0], [1.0], [1.0]], dtype=jnp.float32)
    values = jnp.zeros_like(rewards)
    value_last = jnp.zeros((1,), dtype=jnp.float32)
    done_env = jnp.zeros((3, 1), dtype=jnp.bool_)

    adv, _ = compute_gae_global(
        rewards,
        values,
        value_last,
        done_env,
        gamma=1.0,
        lam=1.0,
    )
    expected = np.array([[3.0], [2.0], [1.0]], dtype=np.float32)
    np.testing.assert_allclose(np.array(adv), expected, rtol=1e-6, atol=1e-6)


def test_global_return_gamma_override_preserves_individual_gamma():
    config = MAPPOConfig(gamma=0.99, global_return_gamma=1.0)

    assert config.gamma == pytest.approx(0.99)
    assert _resolved_global_return_gamma(config) == pytest.approx(1.0)
    assert _resolved_global_return_gamma(MAPPOConfig(gamma=0.87)) == pytest.approx(
        0.87
    )


def test_terminal_global_reward_is_uniform_with_unit_return_gamma():
    rewards = jnp.array([[0.0], [0.0], [2.0]], dtype=jnp.float32)
    values = jnp.zeros_like(rewards)
    done_env = jnp.array([[False], [False], [True]])

    _, td_returns = compute_gae_global(
        rewards,
        values,
        jnp.zeros((1,), dtype=jnp.float32),
        done_env,
        gamma=1.0,
        lam=1.0,
    )
    realized_returns = compute_fixed_horizon_global_returns(
        rewards,
        done_env,
        gamma=1.0,
    )

    expected = np.full((3, 1), 2.0, dtype=np.float32)
    np.testing.assert_allclose(np.asarray(td_returns), expected)
    np.testing.assert_allclose(np.asarray(realized_returns), expected)


def test_fixed_horizon_global_return_has_no_value_bootstrap():
    rewards = jnp.array([[1.0], [2.0], [4.0]], dtype=jnp.float32)
    done_env = jnp.array([[False], [False], [True]])

    returns = compute_fixed_horizon_global_returns(
        rewards,
        done_env,
        gamma=0.5,
    )

    np.testing.assert_allclose(
        np.asarray(returns),
        np.array([[3.0], [4.0], [4.0]], dtype=np.float32),
    )


def test_slot_reuse_truncates_individual_return_but_not_global_return():
    individual_rewards = jnp.array(
        [[[1.0]], [[5.0]], [[7.0]]], dtype=jnp.float32
    )
    individual_values = jnp.zeros_like(individual_rewards)
    alive = jnp.ones_like(individual_rewards)
    # Slot zero is immediately reused by a new biological life at t=1.
    life_ids = jnp.array([[[11]], [[12]], [[12]]], dtype=jnp.int32)
    done_env = jnp.array([[False], [False], [True]])
    adv_i, _ = compute_gae_individual(
        individual_rewards,
        individual_values,
        jnp.zeros((1, 1), dtype=jnp.float32),
        alive,
        jnp.ones((1, 1), dtype=jnp.float32),
        life_ids,
        jnp.array([[12]], dtype=jnp.int32),
        done_env,
        gamma=1.0,
        lam=1.0,
    )

    global_rewards = jnp.array([[1.0], [5.0], [7.0]], dtype=jnp.float32)
    adv_g, returns_g = compute_gae_global(
        global_rewards,
        jnp.zeros_like(global_rewards),
        jnp.zeros((1,), dtype=jnp.float32),
        done_env,
        gamma=1.0,
        lam=1.0,
    )

    np.testing.assert_allclose(np.asarray(adv_i[0, 0, 0]), 1.0)
    np.testing.assert_allclose(np.asarray(adv_g[0, 0]), 13.0)
    np.testing.assert_allclose(np.asarray(returns_g[0, 0]), 13.0)


def test_agent_global_target_never_recurses_through_reused_slot_payload():
    returns_g = jnp.array([[6.0], [5.0], [3.0]], dtype=jnp.float32)
    alive = jnp.array([[[True]], [[False]], [[True]]], dtype=jnp.bool_)
    values_a = jnp.zeros((3, 1, 1), dtype=jnp.float32)
    values_b = values_a.at[1:, 0, 0].set(jnp.array([1000.0, -500.0]))

    advantages_a, targets_a = build_agent_conditioned_global_targets(
        returns_g, values_a, alive
    )
    advantages_b, targets_b = build_agent_conditioned_global_targets(
        returns_g, values_b, alive
    )

    np.testing.assert_array_equal(np.asarray(targets_a), np.asarray(targets_b))
    np.testing.assert_allclose(
        np.asarray(advantages_a[0]), np.asarray(advantages_b[0])
    )
    np.testing.assert_array_equal(
        np.asarray(advantages_b[1]), np.zeros((1, 1), dtype=np.float32)
    )


def _explicit_life_keyed_gae_oracle(
    *,
    individual_rewards,
    individual_values,
    individual_value_last,
    alive,
    alive_last,
    life_ids,
    life_id_last,
    global_rewards,
    global_agent_values,
    global_agent_value_last,
    environment_values,
    environment_value_last,
    environment_advantages,
    done_env,
    individual_gamma,
    global_gamma,
    lam,
):
    """Tiny explicit-life oracle used only by estimator tests."""
    individual_rewards = np.asarray(individual_rewards, dtype=np.float32)
    individual_values = np.asarray(individual_values, dtype=np.float32)
    individual_value_last = np.asarray(individual_value_last, dtype=np.float32)
    alive = np.asarray(alive, dtype=bool)
    alive_last = np.asarray(alive_last, dtype=bool)
    life_ids = np.asarray(life_ids, dtype=np.int32)
    life_id_last = np.asarray(life_id_last, dtype=np.int32)
    global_rewards = np.asarray(global_rewards, dtype=np.float32)
    global_agent_values = np.asarray(global_agent_values, dtype=np.float32)
    global_agent_value_last = np.asarray(
        global_agent_value_last, dtype=np.float32
    )
    environment_values = np.asarray(environment_values, dtype=np.float32)
    environment_value_last = np.asarray(environment_value_last, dtype=np.float32)
    environment_advantages = np.asarray(
        environment_advantages, dtype=np.float32
    )
    done_env = np.asarray(done_env, dtype=bool)
    time_steps, env_count, slot_count = alive.shape
    individual_advantages = np.zeros_like(individual_values, dtype=np.float32)
    life_advantages = np.zeros_like(global_agent_values, dtype=np.float32)
    explicit_life_rows = {}

    for t in range(time_steps - 1, -1, -1):
        for e in range(env_count):
            environment_continues = not done_env[t, e]
            for n in range(slot_count):
                next_alive = (
                    alive[t + 1, e, n]
                    if t + 1 < time_steps
                    else alive_last[e, n]
                )
                next_life_id = (
                    life_ids[t + 1, e, n]
                    if t + 1 < time_steps
                    else life_id_last[e, n]
                )
                same_id = life_ids[t, e, n] == next_life_id
                individual_continues = (
                    environment_continues and next_alive and same_id
                )
                next_individual_value = (
                    individual_values[t + 1, e, n]
                    if t + 1 < time_steps
                    else individual_value_last[e, n]
                )
                next_individual_advantage = (
                    individual_advantages[t + 1, e, n]
                    if t + 1 < time_steps
                    else 0.0
                )
                individual_delta = (
                    individual_rewards[t, e, n]
                    + individual_gamma
                    * float(individual_continues)
                    * next_individual_value
                    - individual_values[t, e, n]
                )
                individual_advantages[t, e, n] = (
                    individual_delta
                    + individual_gamma
                    * lam
                    * float(individual_continues)
                    * next_individual_advantage
                )

                if not alive[t, e, n]:
                    continue
                life_key = (e, int(life_ids[t, e, n]))
                same_life = next_alive and same_id
                if same_life:
                    next_global_value = (
                        global_agent_values[t + 1, e, n]
                        if t + 1 < time_steps
                        else global_agent_value_last[e, n]
                    )
                    next_global_advantage = (
                        explicit_life_rows[(t + 1, *life_key)]
                        if t + 1 < time_steps
                        else 0.0
                    )
                else:
                    next_global_value = (
                        environment_values[t + 1, e]
                        if t + 1 < time_steps
                        else environment_value_last[e]
                    )
                    next_global_advantage = (
                        environment_advantages[t + 1, e]
                        if t + 1 < time_steps
                        else 0.0
                    )
                global_delta = (
                    global_rewards[t, e]
                    + global_gamma
                    * float(environment_continues)
                    * next_global_value
                    - global_agent_values[t, e, n]
                )
                life_advantages[t, e, n] = (
                    global_delta
                    + global_gamma
                    * lam
                    * float(environment_continues)
                    * next_global_advantage
                )
                explicit_life_rows[(t, *life_key)] = life_advantages[t, e, n]

    individual_returns = individual_advantages + individual_values
    life_returns = np.where(
        alive,
        life_advantages + global_agent_values,
        0.0,
    )
    return individual_advantages, individual_returns, life_advantages, life_returns


def _life_safe_inputs(*, lam=0.7):
    individual_rewards = jnp.array(
        [
            [[1.0, 0.0], [0.5, 0.0]],
            [[2.0, 3.0], [0.0, 1.0]],
            [[4.0, 1.0], [2.0, 0.0]],
            [[5.0, 2.0], [3.0, 4.0]],
        ],
        dtype=jnp.float32,
    )
    alive = jnp.array(
        [
            [[True, False], [True, True]],
            [[True, True], [True, True]],
            [[True, True], [True, False]],
            [[False, True], [True, False]],
        ]
    )
    # env0/slot0 survives twice then dies; env0/slot1 is born and persists.
    # env1/slot0 is reused by a newborn in one transition; env1/slot1 dies.
    life_ids = jnp.array(
        [
            [[10, -1], [20, 21]],
            [[10, 11], [22, 21]],
            [[10, 11], [22, 21]],
            [[10, 11], [22, 21]],
        ],
        dtype=jnp.int32,
    )
    done_env = jnp.array(
        [[False, False], [False, False], [False, False], [True, True]]
    )
    individual_values = jnp.arange(16, dtype=jnp.float32).reshape(4, 2, 2) / 10.0
    global_rewards = jnp.array(
        [[1.0, 0.5], [2.0, 1.0], [4.0, 2.0], [8.0, 3.0]],
        dtype=jnp.float32,
    )
    environment_values = jnp.array(
        [[0.2, -0.1], [0.4, 0.3], [0.5, 0.2], [0.1, 0.6]],
        dtype=jnp.float32,
    )
    environment_value_last = jnp.array([9.0, -9.0], dtype=jnp.float32)
    environment_advantages, _ = compute_gae_global(
        global_rewards,
        environment_values,
        environment_value_last,
        done_env,
        gamma=0.9,
        lam=lam,
    )
    return {
        "individual_rewards": individual_rewards,
        "individual_values": individual_values,
        "individual_value_last": jnp.array(
            [[0.9, 0.8], [0.7, 0.6]], dtype=jnp.float32
        ),
        "alive": alive,
        "alive_last": jnp.array([[False, True], [True, False]]),
        "life_ids": life_ids,
        "life_id_last": jnp.array([[10, 11], [22, 21]], dtype=jnp.int32),
        "global_rewards": global_rewards,
        "global_agent_values": jnp.array(
            [
                [[0.1, 99.0], [0.2, -0.3]],
                [[0.5, 0.6], [1000.0, 0.7]],
                [[0.8, 0.9], [-500.0, 2000.0]],
                [[3000.0, 1.0], [1.1, -1000.0]],
            ],
            dtype=jnp.float32,
        ),
        "global_agent_value_last": jnp.array(
            [[50.0, 1.2], [1.3, -50.0]], dtype=jnp.float32
        ),
        "environment_values": environment_values,
        "environment_value_last": environment_value_last,
        "environment_advantages_raw": environment_advantages,
        "done_env": done_env,
        "individual_gamma": 0.8,
        "global_gamma": 0.9,
        "lam": lam,
    }


def test_life_safe_agent_gae_matches_explicit_life_keyed_oracle():
    inputs = _life_safe_inputs(lam=0.73)

    actual = compute_life_safe_agent_gae(**inputs)
    expected = _explicit_life_keyed_gae_oracle(
        **{
            "environment_advantages": inputs["environment_advantages_raw"],
            **{
                key: value
                for key, value in inputs.items()
                if key != "environment_advantages_raw"
            },
        }
    )

    for actual_value, expected_value in zip(actual[:3], expected[:3]):
        np.testing.assert_allclose(
            np.asarray(actual_value),
            np.asarray(expected_value),
            rtol=2e-6,
            atol=2e-6,
        )
    np.testing.assert_allclose(
        np.asarray(actual[3][inputs["alive"]]),
        np.asarray(expected[3][inputs["alive"]]),
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(
            (actual[3] - inputs["global_agent_values"])[
                jnp.logical_not(inputs["alive"])
            ]
        ),
        np.zeros_like(
            np.asarray(actual[3][jnp.logical_not(inputs["alive"])])
        ),
    )
    diagnostics = actual[4]
    assert float(diagnostics["global_same_life_fraction"]) > 0.0
    assert float(diagnostics["global_env_fallback_fraction"]) > 0.0
    assert float(diagnostics["global_slot_reuse_fraction"]) > 0.0


@pytest.mark.parametrize("seed", range(5))
def test_life_safe_agent_gae_matches_oracle_on_random_lifecycle_traces(seed):
    rng = np.random.default_rng(seed)
    time_steps, env_count, slot_count = 6, 3, 4
    alive_extended = np.zeros(
        (time_steps + 1, env_count, slot_count), dtype=bool
    )
    life_ids_extended = np.zeros(
        (time_steps + 1, env_count, slot_count), dtype=np.int32
    )
    next_life_id = np.arange(env_count, dtype=np.int32) * 10_000 + 1
    for env_index in range(env_count):
        for slot_index in range(slot_count):
            life_ids_extended[0, env_index, slot_index] = next_life_id[
                env_index
            ]
            next_life_id[env_index] += 1
            alive_extended[0, env_index, slot_index] = rng.random() < 0.75

    for time_index in range(time_steps):
        for env_index in range(env_count):
            for slot_index in range(slot_count):
                alive_now = alive_extended[time_index, env_index, slot_index]
                life_id_now = life_ids_extended[
                    time_index, env_index, slot_index
                ]
                draw = rng.random()
                if alive_now and draw < 0.25:
                    # Death without immediate reuse.
                    alive_next = False
                    life_id_next = life_id_now
                elif alive_now and draw < 0.50:
                    # Death/differentiation followed by same-step slot reuse.
                    alive_next = True
                    life_id_next = next_life_id[env_index]
                    next_life_id[env_index] += 1
                elif not alive_now and draw < 0.35:
                    # Birth into a previously empty slot.
                    alive_next = True
                    life_id_next = next_life_id[env_index]
                    next_life_id[env_index] += 1
                else:
                    alive_next = alive_now
                    life_id_next = life_id_now
                alive_extended[
                    time_index + 1, env_index, slot_index
                ] = alive_next
                life_ids_extended[
                    time_index + 1, env_index, slot_index
                ] = life_id_next

    slot_shape = (time_steps, env_count, slot_count)
    env_shape = (time_steps, env_count)
    individual_rewards = rng.normal(size=slot_shape).astype(np.float32)
    individual_values = rng.normal(size=slot_shape).astype(np.float32)
    individual_value_last = rng.normal(
        size=(env_count, slot_count)
    ).astype(np.float32)
    global_rewards = rng.normal(size=env_shape).astype(np.float32)
    global_agent_values = rng.normal(size=slot_shape).astype(np.float32)
    global_agent_value_last = rng.normal(
        size=(env_count, slot_count)
    ).astype(np.float32)
    environment_values = rng.normal(size=env_shape).astype(np.float32)
    environment_value_last = rng.normal(size=(env_count,)).astype(np.float32)
    done_env = np.zeros(env_shape, dtype=bool)
    done_env[-1] = True
    individual_gamma, global_gamma, lam = 0.87, 0.91, 0.63
    environment_advantages, _ = compute_gae_global(
        jnp.asarray(global_rewards),
        jnp.asarray(environment_values),
        jnp.asarray(environment_value_last),
        jnp.asarray(done_env),
        global_gamma,
        lam,
    )
    inputs = {
        "individual_rewards": jnp.asarray(individual_rewards),
        "individual_values": jnp.asarray(individual_values),
        "individual_value_last": jnp.asarray(individual_value_last),
        "alive": jnp.asarray(alive_extended[:-1]),
        "alive_last": jnp.asarray(alive_extended[-1]),
        "life_ids": jnp.asarray(life_ids_extended[:-1]),
        "life_id_last": jnp.asarray(life_ids_extended[-1]),
        "global_rewards": jnp.asarray(global_rewards),
        "global_agent_values": jnp.asarray(global_agent_values),
        "global_agent_value_last": jnp.asarray(global_agent_value_last),
        "environment_values": jnp.asarray(environment_values),
        "environment_value_last": jnp.asarray(environment_value_last),
        "environment_advantages_raw": environment_advantages,
        "done_env": jnp.asarray(done_env),
        "individual_gamma": individual_gamma,
        "global_gamma": global_gamma,
        "lam": lam,
    }

    actual = compute_life_safe_agent_gae(**inputs)
    expected = _explicit_life_keyed_gae_oracle(
        **{
            **{
                key: value
                for key, value in inputs.items()
                if key != "environment_advantages_raw"
            },
            "environment_advantages": environment_advantages,
        }
    )
    expected = expected[:4]
    for actual_value, expected_value in zip(actual[:3], expected[:3]):
        np.testing.assert_allclose(
            np.asarray(actual_value),
            np.asarray(expected_value),
            rtol=3e-5,
            atol=3e-5,
        )
    living = inputs["alive"]
    np.testing.assert_allclose(
        np.asarray(actual[3][living]),
        np.asarray(expected[3][living]),
        rtol=3e-5,
        atol=3e-5,
    )


def test_life_safe_agent_gae_slot_reuse_uses_environment_fallback():
    inputs = _life_safe_inputs(lam=0.4)
    baseline = compute_life_safe_agent_gae(**inputs)[2:4]
    perturbed_values = inputs["global_agent_values"].at[1:, 1, 0].set(
        jnp.array([12345.0, -9876.0, 4567.0], dtype=jnp.float32)
    )
    perturbed = compute_life_safe_agent_gae(
        **{**inputs, "global_agent_values": perturbed_values}
    )[2:4]

    # env1/slot0 life 20 dies as newborn life 22 reuses the slot at t=1.
    for baseline_value, perturbed_value in zip(baseline, perturbed):
        np.testing.assert_allclose(
            np.asarray(baseline_value[0, 1, 0]),
            np.asarray(perturbed_value[0, 1, 0]),
            rtol=1e-6,
            atol=1e-6,
        )


def test_life_safe_agent_gae_lambda_one_equals_realized_global_return():
    inputs = _life_safe_inputs(lam=1.0)
    _, _, life_advantages, life_returns, _ = compute_life_safe_agent_gae(**inputs)
    realized = compute_fixed_horizon_global_returns(
        inputs["global_rewards"],
        inputs["done_env"],
        inputs["global_gamma"],
    )
    expected_returns = jnp.broadcast_to(
        realized[:, :, None], inputs["global_agent_values"].shape
    )
    np.testing.assert_allclose(
        np.asarray(life_returns[inputs["alive"]]),
        np.asarray(expected_returns[inputs["alive"]]),
        rtol=1e-5,
        atol=3e-5,
    )
    np.testing.assert_allclose(
        np.asarray(life_advantages[inputs["alive"]]),
        np.asarray(
            (expected_returns - inputs["global_agent_values"])[inputs["alive"]]
        ),
        rtol=1e-5,
        atol=3e-5,
    )


def test_life_safe_agent_gae_lambda_zero_selects_live_or_environment_value():
    inputs = _life_safe_inputs(lam=0.0)
    _, _, advantages, _, _ = compute_life_safe_agent_gae(**inputs)

    # env0/slot0 life 10 survives t0->t1.
    expected_survival = 1.0 + 0.9 * 0.5 - 0.1
    # env1/slot0 life 20 dies t0->t1; the later newborn must not be used.
    expected_reuse = 0.5 + 0.9 * 0.3 - 0.2
    np.testing.assert_allclose(advantages[0, 0, 0], expected_survival)
    np.testing.assert_allclose(advantages[0, 1, 0], expected_reuse)


def test_life_safe_agent_gae_no_death_reduces_to_ordinary_agent_gae():
    time_steps, env_count, slots = 4, 2, 3
    global_rewards = jnp.arange(8, dtype=jnp.float32).reshape(4, 2) / 5.0
    global_values = jnp.arange(24, dtype=jnp.float32).reshape(4, 2, 3) / 7.0
    alive = jnp.ones((time_steps, env_count, slots), dtype=jnp.bool_)
    life_ids = jnp.broadcast_to(
        jnp.arange(env_count * slots, dtype=jnp.int32).reshape(1, env_count, slots),
        alive.shape,
    )
    done_env = jnp.array(
        [[False, False], [False, False], [False, False], [True, True]]
    )
    global_value_last = jnp.zeros((env_count, slots), dtype=jnp.float32)
    environment_values = jnp.zeros((time_steps, env_count), dtype=jnp.float32)
    environment_advantages, _ = compute_gae_global(
        global_rewards,
        environment_values,
        jnp.zeros((env_count,), dtype=jnp.float32),
        done_env,
        gamma=0.91,
        lam=0.64,
    )
    _, _, life_advantages, life_returns, _ = compute_life_safe_agent_gae(
        jnp.zeros_like(global_values),
        jnp.zeros_like(global_values),
        jnp.zeros_like(global_value_last),
        alive,
        jnp.ones_like(global_value_last, dtype=jnp.bool_),
        life_ids,
        life_ids[-1],
        global_rewards,
        global_values,
        global_value_last,
        environment_values,
        jnp.zeros((env_count,), dtype=jnp.float32),
        environment_advantages,
        done_env,
        0.8,
        0.91,
        0.64,
    )
    ordinary_advantages, ordinary_returns = compute_gae_individual(
        jnp.broadcast_to(global_rewards[:, :, None], global_values.shape),
        global_values,
        global_value_last,
        alive,
        jnp.ones_like(global_value_last, dtype=jnp.bool_),
        life_ids,
        life_ids[-1],
        done_env,
        gamma=0.91,
        lam=0.64,
    )
    np.testing.assert_allclose(life_advantages, ordinary_advantages, rtol=2e-6)
    np.testing.assert_allclose(life_returns, ordinary_returns, rtol=2e-6)


def test_life_safe_agent_gae_targets_are_stopped_and_scan_has_no_dynamic_lanes():
    inputs = _life_safe_inputs(lam=0.5)

    def objective(global_values):
        outputs = compute_life_safe_agent_gae(
            **{**inputs, "global_agent_values": global_values}
        )
        return jnp.sum(outputs[2]) + jnp.sum(outputs[3])

    gradients = jax.grad(objective)(inputs["global_agent_values"])
    np.testing.assert_array_equal(
        np.asarray(gradients),
        np.zeros_like(np.asarray(gradients)),
    )
    jaxpr = str(
        jax.make_jaxpr(
            lambda values: compute_life_safe_agent_gae(
                **{**inputs, "global_agent_values": values}
            )[:4]
        )(inputs["global_agent_values"])
    ).lower()
    assert "scan" in jaxpr
    # Match primitive spellings, not gather metadata such as
    # ``indices_are_sorted`` or ``unique_indices`` introduced by slicing.
    assert " sort[" not in jaxpr
    assert " unique[" not in jaxpr


def test_dead_agent_global_samples_do_not_change_normalizer_or_value_loss():
    mask = jnp.array([1.0, 0.0], dtype=jnp.float32)
    targets_a = jnp.array([2.0, 1000.0], dtype=jnp.float32)
    targets_b = jnp.array([2.0, -5000.0], dtype=jnp.float32)
    state = ValueNormState.create()
    updated_a = _value_norm_update(
        state,
        targets_a,
        mask,
        beta=0.9,
        per_element_update=False,
    )
    updated_b = _value_norm_update(
        state,
        targets_b,
        mask,
        beta=0.9,
        per_element_update=False,
    )

    for left, right in zip(
        jax.tree_util.tree_leaves(updated_a),
        jax.tree_util.tree_leaves(updated_b),
    ):
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))

    values_pred = jnp.array([1.0, 123.0], dtype=jnp.float32)
    values_old = jnp.zeros_like(values_pred)
    loss_a = _value_loss(values_pred, values_old, targets_a, mask, 0.2)
    loss_b = _value_loss(values_pred, values_old, targets_b, mask, 0.2)
    np.testing.assert_array_equal(np.asarray(loss_a), np.asarray(loss_b))


def test_global_advantage_broadcast_respects_mask():
    adv_g = jnp.array([[2.0]], dtype=jnp.float32)
    mask = jnp.array([[[1.0, 0.0]]], dtype=jnp.float32)
    adv_g_bcast = jnp.broadcast_to(adv_g[:, :, None], mask.shape)
    masked_mean = jnp.sum(mask * adv_g_bcast) / (jnp.sum(mask) + 1e-8)
    np.testing.assert_allclose(np.array(masked_mean), 2.0, rtol=1e-6, atol=1e-6)


def test_fused_actor_advantage_matches_weighted_raw_streams_without_normalization():
    adv_i = jnp.array(
        [
            [[1.0, -2.0]],
            [[3.0, 4.0]],
        ],
        dtype=jnp.float32,
    )
    adv_g = jnp.array([[10.0], [-6.0]], dtype=jnp.float32)
    alive = jnp.ones_like(adv_i)
    wG = jnp.asarray(0.25, dtype=jnp.float32)

    fused = _fuse_actor_advantages(
        adv_i,
        adv_g,
        alive,
        wG,
        normalize=False,
        mask_alive=True,
    )

    expected = (1.0 - float(wG)) * adv_i + float(wG) * jnp.broadcast_to(
        adv_g[:, :, None],
        adv_i.shape,
    )
    np.testing.assert_allclose(np.array(fused), np.array(expected), rtol=1e-6, atol=1e-6)


def test_fused_actor_advantage_normalization_masks_dead_agents():
    adv_i = jnp.array(
        [
            [[1.0, 100.0]],
            [[3.0, 100.0]],
        ],
        dtype=jnp.float32,
    )
    adv_g = jnp.zeros((2, 1), dtype=jnp.float32)
    alive = jnp.array(
        [
            [[1.0, 0.0]],
            [[1.0, 0.0]],
        ],
        dtype=jnp.float32,
    )

    fused = _fuse_actor_advantages(
        adv_i,
        adv_g,
        alive,
        jnp.asarray(0.0, dtype=jnp.float32),
        normalize=True,
        mask_alive=True,
    )

    np.testing.assert_allclose(
        np.array(fused[:, :, 0]),
        np.array([[-1.0], [1.0]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_fused_actor_policy_loss_uses_single_ppo_surrogate():
    ratio = jnp.array([1.3, 0.7, 1.1], dtype=jnp.float32)
    clipped = jnp.clip(ratio, 0.8, 1.2)
    adv_actor = jnp.array([2.0, -1.0, 0.5], dtype=jnp.float32)
    mask = jnp.ones_like(ratio)

    loss = _ppo_policy_loss_from_advantage(ratio, clipped, adv_actor, mask)
    expected = -jnp.mean(jnp.minimum(ratio * adv_actor, clipped * adv_actor))

    np.testing.assert_allclose(np.array(loss), np.array(expected), rtol=1e-6, atol=1e-6)


def test_split_actor_policy_loss_preserves_weighted_stream_behavior():
    ratio = jnp.array([1.3, 0.7, 1.1], dtype=jnp.float32)
    clipped = jnp.clip(ratio, 0.8, 1.2)
    adv_i = jnp.array([2.0, -1.0, 0.5], dtype=jnp.float32)
    adv_g = jnp.array([-1.0, 2.0, 1.5], dtype=jnp.float32)
    mask = jnp.ones_like(ratio)
    wG = jnp.asarray(0.4, dtype=jnp.float32)

    loss_i = _ppo_policy_loss_from_advantage(ratio, clipped, adv_i, mask)
    loss_g = _ppo_policy_loss_from_advantage(ratio, clipped, adv_g, mask)
    split_loss = (1.0 - wG) * loss_i + wG * loss_g

    surr_i = jnp.minimum(ratio * adv_i, clipped * adv_i)
    surr_g = jnp.minimum(ratio * adv_g, clipped * adv_g)
    expected = (1.0 - wG) * (-jnp.mean(surr_i)) + wG * (-jnp.mean(surr_g))

    np.testing.assert_allclose(np.array(split_loss), np.array(expected), rtol=1e-6, atol=1e-6)


def test_value_norm_updates_independent_of_wg():
    def _run_one(wg):
        env, exp_cfg = _build_minimal_env_and_cfg()
        cfg = MAPPOConfig(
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
            wG=wg,
            actor_advantage_mode="fused",
        )
        runner = build_runner(env, exp_cfg, steps=1, config=cfg, rng_key=jax.random.PRNGKey(0))
        init_state = runner.initial_state
        type_state0 = init_state[0]["A"].value_norm_state.debiasing_term
        global_state0 = init_state[4].value_norm_state.debiasing_term
        runner_state_out, _, _ = runner.run_steps(init_state, 1)
        type_state1 = runner_state_out[0]["A"].value_norm_state.debiasing_term
        global_state1 = runner_state_out[4].value_norm_state.debiasing_term
        return (
            float(np.asarray(type_state0)),
            float(np.asarray(type_state1)),
            float(np.asarray(global_state0)),
            float(np.asarray(global_state1)),
        )

    for wg in (0.0, 1.0):
        t0, t1, g0, g1 = _run_one(wg)
        assert t1 != t0
        assert g1 != g0
