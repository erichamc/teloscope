# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import pytest
from types import SimpleNamespace

from biomarl.config.schemas import RewardsTermCfg
from biomarl.rewards.compose import compose_rewards, compose_global_reward
from biomarl.rewards.terms.agent_reward.population import homeostatic_population_reward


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


def test_homeostasis_off_state_prefers_zero():
    threshold = 5.0
    target = 12.0
    counts = jnp.array([0.0, 1.0, 4.0])

    rewards = homeostatic_population_reward(counts, threshold, target)

    assert rewards[0] > rewards[1] > rewards[2]


def test_homeostasis_on_state_prefers_target():
    threshold = 5.0
    target = 12.0
    counts = jnp.array([6.0, target, 20.0])

    rewards = homeostatic_population_reward(counts, threshold, target)

    assert rewards[1] > rewards[0]
    assert rewards[1] > rewards[2]


def test_compose_rewards_homeostasis_term():
    term = RewardsTermCfg(weight=2.0, threshold=3.0, target={"A": 6.0}, scope="individual")
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001", "A:00002"]},
        "alive": {"A": jnp.array([True, True, False])},
    }
    types = ["A"]
    agents = signals["agent_names"]["A"]

    rewards, _term_rewards = compose_rewards({"homeostasis": term}, signals, types, agents)

    expected = 2.0 * homeostatic_population_reward(jnp.array(2.0), 3.0, 6.0)
    for agent in agents:
        assert jnp.allclose(rewards[agent], expected)


def test_compose_global_reward_population_correlation_placeholder_zero():
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A", "B"])

    reward, term_rewards = compose_global_reward({"population_correlation": term}, {}, ["A", "B"], [])

    assert float(reward) == pytest.approx(0.0)
    assert float(term_rewards["population_correlation"]) == pytest.approx(0.0)


def test_compose_rewards_respects_burn_in_steps():
    term = RewardsTermCfg(weight=1.0, threshold=2.0, target={"A": 4.0}, scope="individual")
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, True])},
    }
    agents = signals["agent_names"]["A"]
    base_rewards, _term_rewards = compose_rewards({"homeostasis": term}, signals, ["A"], agents)

    burn_in_value, _term_rewards = compose_rewards(
        {"homeostasis": term},
        signals,
        ["A"],
        agents,
        burn_in_step_idx=jnp.array(1, dtype=jnp.int32),
        burn_in_steps=3,
    )
    for agent in agents:
        assert jnp.allclose(burn_in_value[agent], 0.0)

    post_burn_in, _term_rewards = compose_rewards(
        {"homeostasis": term},
        signals,
        ["A"],
        agents,
        burn_in_step_idx=jnp.array(3, dtype=jnp.int32),
        burn_in_steps=3,
    )
    for agent in agents:
        assert jnp.allclose(post_burn_in[agent], base_rewards[agent])


def test_compose_rewards_supports_per_term_burn_in_steps():
    homeostasis = RewardsTermCfg(
        weight=1.0,
        threshold=2.0,
        target={"A": 4.0},
        scope="individual",
    )
    field = RewardsTermCfg(
        weight=1.0,
        field="secA",
        types=["A"],
        scope="individual",
        burn_in_steps=3,
    )
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("secA",),
        "field_values": {"A": jnp.array([[2.0], [3.0]])},
    }
    agents = signals["agent_names"]["A"]

    homeostasis_only, _term_rewards = compose_rewards(
        {"homeostasis": homeostasis},
        signals,
        ["A"],
        agents,
        burn_in_step_idx=jnp.array(1, dtype=jnp.int32),
    )
    pre_burn_in, pre_term_rewards = compose_rewards(
        {"homeostasis": homeostasis, "field_secA": field},
        signals,
        ["A"],
        agents,
        burn_in_step_idx=jnp.array(1, dtype=jnp.int32),
    )
    post_burn_in, post_term_rewards = compose_rewards(
        {"homeostasis": homeostasis, "field_secA": field},
        signals,
        ["A"],
        agents,
        burn_in_step_idx=jnp.array(3, dtype=jnp.int32),
    )

    assert jnp.allclose(pre_burn_in["A:00000"], homeostasis_only["A:00000"])
    assert jnp.allclose(pre_term_rewards["field_secA"]["A:00000"], 0.0)
    assert post_burn_in["A:00000"] > pre_burn_in["A:00000"]
    assert post_term_rewards["field_secA"]["A:00000"] > 0.0


def test_compose_rewards_applies_linear_weight_schedule():
    term = RewardsTermCfg(
        weight=1.0,
        field="secA",
        types=["A"],
        scope="individual",
        weight_schedule={"enabled": True, "kind": "linear", "start": 0.0, "end": 1.0, "steps": 10},
    )
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("secA",),
        "field_values": {"A": jnp.array([[2.0], [3.0]])},
    }
    agents = signals["agent_names"]["A"]

    rewards_start, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(0, dtype=jnp.int32)
    )
    rewards_mid, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(5, dtype=jnp.int32)
    )
    rewards_end, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(10, dtype=jnp.int32)
    )

    assert jnp.allclose(rewards_start["A:00000"], 0.0)
    assert jnp.allclose(rewards_mid["A:00000"], 1.0)
    assert jnp.allclose(rewards_end["A:00000"], 2.0)
    assert jnp.allclose(rewards_start["A:00001"], 0.0)
    assert jnp.allclose(rewards_mid["A:00001"], 0.0)
    assert jnp.allclose(rewards_end["A:00001"], 0.0)


def test_compose_rewards_applies_sigmoid_weight_schedule():
    term = RewardsTermCfg(
        weight=1.0,
        field="secA",
        types=["A"],
        scope="individual",
        weight_schedule={
            "enabled": True,
            "kind": "sigmoid",
            "start": 0.0,
            "end": 1.0,
            "steps": 8,
            "midpoint": 0.5,
            "steepness": 10.0,
        },
    )
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("secA",),
        "field_values": {"A": jnp.array([[2.0], [3.0]])},
    }
    agents = signals["agent_names"]["A"]

    rewards_early, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(2, dtype=jnp.int32)
    )
    rewards_mid, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(4, dtype=jnp.int32)
    )
    rewards_end, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(8, dtype=jnp.int32)
    )

    expected_early = 2.0 * _normalized_sigmoid_progress(0.25)
    expected_mid = 2.0 * _normalized_sigmoid_progress(0.5)

    assert jnp.allclose(rewards_early["A:00000"], expected_early)
    assert jnp.allclose(rewards_mid["A:00000"], expected_mid)
    assert jnp.allclose(rewards_end["A:00000"], 2.0)
    assert rewards_early["A:00000"] < 0.5
    assert rewards_mid["A:00000"] < 1.1
    assert jnp.allclose(rewards_early["A:00001"], 0.0)
    assert jnp.allclose(rewards_mid["A:00001"], 0.0)
    assert jnp.allclose(rewards_end["A:00001"], 0.0)


def test_compose_rewards_applies_cosine_weight_schedule():
    term = RewardsTermCfg(
        weight=1.0,
        field="secA",
        types=["A"],
        scope="individual",
        weight_schedule={"enabled": True, "kind": "cosine", "start": 0.0, "end": 1.0, "steps": 8},
    )
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("secA",),
        "field_values": {"A": jnp.array([[2.0], [3.0]])},
    }
    agents = signals["agent_names"]["A"]

    rewards_early, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(2, dtype=jnp.int32)
    )
    rewards_mid, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(4, dtype=jnp.int32)
    )
    rewards_end, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], agents, schedule_step_idx=jnp.array(8, dtype=jnp.int32)
    )

    expected_early = 2.0 * _cosine_progress(0.25)
    expected_mid = 2.0 * _cosine_progress(0.5)

    assert jnp.allclose(rewards_early["A:00000"], expected_early)
    assert jnp.allclose(rewards_mid["A:00000"], expected_mid)
    assert jnp.allclose(rewards_end["A:00000"], 2.0)
    assert jnp.allclose(rewards_early["A:00001"], 0.0)
    assert jnp.allclose(rewards_mid["A:00001"], 0.0)
    assert jnp.allclose(rewards_end["A:00001"], 0.0)


def test_compose_rewards_sigmoid_weight_schedule_defaults_steepness():
    term = RewardsTermCfg(
        weight=1.0,
        field="secA",
        types=["A"],
        scope="individual",
        weight_schedule={
            "enabled": True,
            "kind": "sigmoid",
            "start": 0.0,
            "end": 1.0,
            "steps": 8,
            "midpoint": 0.5,
        },
    )
    signals = {
        "agent_names": {"A": ["A:00000"]},
        "alive": {"A": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True])},
        "field_names": ("secA",),
        "field_values": {"A": jnp.array([[2.0]])},
    }

    rewards, _term_rewards = compose_rewards(
        {"field_secA": term},
        signals,
        ["A"],
        signals["agent_names"]["A"],
        schedule_step_idx=jnp.array(4, dtype=jnp.int32),
    )

    expected = 2.0 * _normalized_sigmoid_progress(0.5, steepness=3.0)
    assert jnp.allclose(rewards["A:00000"], expected)


def test_compose_rewards_weight_schedule_uses_start_when_step_missing():
    term = RewardsTermCfg(
        weight=1.0,
        field="secA",
        types=["A"],
        scope="individual",
        weight_schedule={"enabled": True, "kind": "linear", "start": 0.25, "end": 1.0, "steps": 10},
    )
    signals = {
        "agent_names": {"A": ["A:00000"]},
        "alive": {"A": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True])},
        "field_names": ("secA",),
        "field_values": {"A": jnp.array([[4.0]])},
    }
    rewards, _term_rewards = compose_rewards({"field_secA": term}, signals, ["A"], signals["agent_names"]["A"])
    assert jnp.allclose(rewards["A:00000"], 1.0)


def test_reward_weight_schedule_cfg_rejects_nonpositive_sigmoid_steepness():
    with pytest.raises(ValueError, match="steepness must be > 0"):
        RewardsTermCfg(
            weight=1.0,
            field="secA",
            types=["A"],
            scope="individual",
            weight_schedule={
                "enabled": True,
                "kind": "sigmoid",
                "start": 0.0,
                "end": 1.0,
                "steps": 10,
                "steepness": 0.0,
            },
        )


def test_compose_rewards_field_term():
    term = RewardsTermCfg(weight=0.5, field="secA", types=["A"], scope="individual")
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("secA", "secB"),
        "field_values": {"A": jnp.array([[2.0, 1.0], [3.0, 4.0]])},
    }
    rewards, _term_rewards = compose_rewards(
        {"field_secA": term}, signals, ["A"], signals["agent_names"]["A"]
    )

    assert jnp.allclose(rewards["A:00000"], 1.0)
    assert jnp.allclose(rewards["A:00001"], 0.0)


def test_compose_global_reward_field_exponential_term():
    term = RewardsTermCfg(
        weight=5.0,
        scope="global",
        field="deviation",
        target=0.0,
        permissivity=0.5,
        types=["A"],
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("deviation",),
        "field_values": {"A": jnp.array([[0.0], [1.0]])},
    }

    reward, _term_rewards = compose_global_reward(
        {"field_exponential": term}, signals, ["A"], agent_names
    )

    assert jnp.allclose(reward, 5.0)


def test_compose_global_reward_field_exponential_full_aggregation_uses_spatial_mean():
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        field="deviation",
        field_aggregation="full",
        target=0.0,
        permissivity=0.5,
        types=["A"],
    )
    signals = {
        "field_names": ("deviation",),
        "fields": jnp.array([[[0.0, 0.0], [1.0, 1.0]]], dtype=jnp.float32),
        # Full aggregation must ignore alive-agent samples, even when they are perfect.
        "field_values": {"A": jnp.zeros((2, 1), dtype=jnp.float32)},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
    }

    reward, term_rewards = compose_global_reward(
        {"field_exponential": term},
        signals,
        ["A"],
        ("A:00000", "A:00001"),
    )

    expected = 2.0 * jnp.exp(-jnp.mean(jnp.abs(signals["fields"][0])) / 0.5)
    mean_of_exponentials = 2.0 * jnp.mean(jnp.exp(-jnp.abs(signals["fields"][0]) / 0.5))
    assert jnp.allclose(reward, expected)
    assert jnp.allclose(term_rewards["field_exponential"], expected)
    assert not jnp.allclose(reward, mean_of_exponentials)


def test_compose_global_reward_supports_per_term_burn_in_steps():
    field_term = RewardsTermCfg(
        weight=5.0,
        scope="global",
        field="deviation",
        target=0.0,
        permissivity=0.5,
        types=["A"],
        burn_in_steps=3,
    )
    proximity_term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        types=["A"],
        target_type="target",
        radius=1.0,
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names, "target": ("target:00000",)},
        "alive": {
            "A": jnp.array([True, False]),
            "target": jnp.array([True]),
        },
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("deviation",),
        "field_values": {"A": jnp.array([[0.0], [1.0]])},
        "pos": {
            "A": jnp.array([[0.0, 0.0], [10.0, 0.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
    }

    proximity_only, _term_rewards = compose_global_reward(
        {"global_proximity": proximity_term},
        signals,
        ["A", "target"],
        agent_names,
        burn_in_step_idx=jnp.array(1, dtype=jnp.int32),
    )
    pre_burn_in, pre_term_rewards = compose_global_reward(
        {"field_exponential": field_term, "global_proximity": proximity_term},
        signals,
        ["A", "target"],
        agent_names,
        burn_in_step_idx=jnp.array(1, dtype=jnp.int32),
    )
    post_burn_in, post_term_rewards = compose_global_reward(
        {"field_exponential": field_term, "global_proximity": proximity_term},
        signals,
        ["A", "target"],
        agent_names,
        burn_in_step_idx=jnp.array(3, dtype=jnp.int32),
    )

    assert jnp.allclose(pre_burn_in, proximity_only)
    assert jnp.allclose(pre_term_rewards["field_exponential"], 0.0)
    assert post_burn_in > pre_burn_in
    assert post_term_rewards["field_exponential"] > 0.0


def test_compose_rewards_field_exponential_term_individual():
    term = RewardsTermCfg(
        weight=2.0,
        scope="individual",
        field="deviation",
        target=0.0,
        permissivity=0.5,
        types=["A"],
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, False])},
        "field_names": ("deviation",),
        "field_values": {"A": jnp.array([[0.25], [1.0]])},
    }

    rewards, _term_rewards = compose_rewards(
        {"field_exponential": term}, signals, ["A"], agent_names
    )

    assert jnp.allclose(rewards["A:00000"], 2.0 * jnp.exp(-0.5))
    assert jnp.allclose(rewards["A:00001"], 0.0)


def test_named_field_exponential_terms_can_fill_both_reward_streams():
    terms = {
        "field_exponential_individual": RewardsTermCfg(
            weight=1.0,
            scope="individual",
            field="deviation",
            target=0.0,
            permissivity=0.5,
            types=["A"],
        ),
        "field_exponential_global": RewardsTermCfg(
            weight=2.0,
            scope="global",
            field="deviation",
            target=0.0,
            permissivity=0.5,
            types=["A"],
        ),
    }
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        "field_names": ("deviation",),
        "field_values": {"A": jnp.array([[0.0], [0.5]])},
    }

    individual, individual_terms = compose_rewards(
        terms,
        signals,
        ["A"],
        agent_names,
    )
    global_reward, global_terms = compose_global_reward(
        terms,
        signals,
        ["A"],
        agent_names,
    )

    assert jnp.allclose(individual["A:00000"], 1.0)
    assert jnp.allclose(individual["A:00001"], jnp.exp(-1.0))
    assert jnp.allclose(
        global_reward,
        2.0 * (1.0 + jnp.exp(-1.0)) / 2.0,
    )
    assert jnp.allclose(
        individual_terms["field_exponential_global"]["A:00000"],
        0.0,
    )
    assert jnp.allclose(
        global_terms["field_exponential_individual"],
        0.0,
    )


def test_individual_field_exponential_requires_permissivity():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        field="deviation",
        types=["A"],
    )
    agent_names = ("A:00000",)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True])},
        "field_names": ("deviation",),
        "field_values": {"A": jnp.array([[0.2]])},
    }

    with pytest.raises(ValueError, match="requires permissivity"):
        compose_rewards({"field_exponential": term}, signals, ["A"], agent_names)


def test_global_field_exponential_requires_permissivity():
    term = RewardsTermCfg(weight=1.0, scope="global", field="deviation", types=["A"])
    agent_names = ("A:00000",)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True])},
        "field_names": ("deviation",),
        "field_values": {"A": jnp.array([[0.2]])},
    }

    with pytest.raises(ValueError, match="requires permissivity"):
        compose_global_reward({"field_exponential": term}, signals, ["A"], agent_names)


def test_compose_global_reward_applies_linear_weight_schedule():
    term = RewardsTermCfg(
        weight=1.0,
        target_type="A",
        scope="global",
        weight_schedule={"enabled": True, "kind": "linear", "start": 0.0, "end": 2.0, "steps": 4},
    )
    agent_names = ("A:00000", "A:00001", "A:00002")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, True, False])},
        "alive_prev": {"A": jnp.array([True, True, False])},
    }

    reward_mid, _term_rewards = compose_global_reward(
        {"elimination_fraction": term},
        signals,
        ["A"],
        agent_names,
        schedule_step_idx=jnp.array(2, dtype=jnp.int32),
    )
    reward_end, _term_rewards = compose_global_reward(
        {"elimination_fraction": term},
        signals,
        ["A"],
        agent_names,
        schedule_step_idx=jnp.array(4, dtype=jnp.int32),
    )

    assert jnp.allclose(reward_mid, 1.0 / 3.0)
    assert jnp.allclose(reward_end, 2.0 / 3.0)


def test_proliferation_global_reward_scalar():
    term = RewardsTermCfg(weight=2.0, target={"A": 3.0}, scope="global")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
    }

    reward, _term_rewards = compose_global_reward(
        {"proliferation": term}, signals, ["A"], agent_names
    )

    count = jnp.sum(alive)
    diff = jnp.abs(count - jnp.asarray(3.0, dtype=jnp.float32))
    expected = term.weight * jnp.exp(-diff / jnp.float32(2.0))

    assert reward.shape == ()
    assert jnp.allclose(reward, expected)


def test_proliferation_global_reward_uses_permissivity():
    term = RewardsTermCfg(weight=2.0, target={"A": 3.0}, permissivity={"A": 4.0}, scope="global")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
    }

    reward, _term_rewards = compose_global_reward(
        {"proliferation": term}, signals, ["A"], agent_names
    )

    count = jnp.sum(alive)
    diff = jnp.abs(count - jnp.asarray(3.0, dtype=jnp.float32))
    expected = term.weight * jnp.exp(-diff / jnp.float32(4.0))

    assert reward.shape == ()
    assert jnp.allclose(reward, expected)


@pytest.mark.parametrize(
    ("live_count", "expected"),
    (
        (74, 0.0),
        (75, 1.0),
        (100, 1.0),
        (125, 1.0),
        (126, 0.0),
    ),
)
def test_population_band_reward_has_inclusive_binary_boundaries(
    live_count,
    expected,
):
    capacity = 150
    alive = jnp.arange(capacity) < live_count
    term = RewardsTermCfg(
        weight=1.0,
        target={"A": 100.0},
        permissivity={"A": 25.0},
        types=["A"],
        scope="global",
    )
    signals = {"alive": {"A": alive}}

    reward, term_rewards = compose_global_reward(
        {"population_band": term},
        signals,
        ["A"],
        (),
    )

    assert float(reward) == pytest.approx(expected)
    assert float(term_rewards["population_band"]) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("live_count", "expected"),
    (
        (0, -2.0),
        (22, -2.0 / 23.0),
        (23, 0.0),
        (29, 0.0),
        (35, 0.0),
        (36, -2.0 / 23.0),
        (48, -26.0 / 23.0),
    ),
)
def test_population_damage_hinge_penalizes_only_excess_outside_band(
    live_count,
    expected,
):
    alive = jnp.arange(48) < live_count
    term = RewardsTermCfg(
        weight=2.0,
        target={"A": 29.0},
        threshold=6.0,
        capacity=23.0,
        types=["A"],
        scope="global",
    )
    signals = {"alive": {"A": alive}}

    reward, term_rewards = compose_global_reward(
        {"population_damage_hinge": term},
        signals,
        ["A"],
        (),
    )

    assert float(reward) == pytest.approx(expected)
    assert float(term_rewards["population_damage_hinge"]) == pytest.approx(expected)


def test_challenge_reward_combines_b_burden_and_a_damage_hinge_exactly():
    signals = {
        "alive": {
            "A": jnp.arange(48) < 8,
            "B": jnp.arange(48) < 24,
        }
    }
    terms = {
        "target_alive_penalty": RewardsTermCfg(
            weight=1.0,
            target_type="B",
            scope="global",
        ),
        "population_damage_hinge": RewardsTermCfg(
            weight=2.0,
            target={"A": 29.0},
            threshold=6.0,
            capacity=23.0,
            types=["A"],
            scope="global",
        ),
    }

    reward, term_rewards = compose_global_reward(terms, signals, ["A", "B"], ())

    assert float(term_rewards["target_alive_penalty"]) == pytest.approx(-0.5)
    assert float(term_rewards["population_damage_hinge"]) == pytest.approx(-30.0 / 23.0)
    assert float(reward) == pytest.approx(-0.5 - 30.0 / 23.0)


def test_variable_population_size_uses_initial_field_value():
    term = RewardsTermCfg(weight=2.0, scope="global", field="target")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
        "field_names": ("target",),
        "initial_field_values": jnp.array([3.6], dtype=jnp.float32),  # rounds to 4
        "fields": jnp.array([0.0], dtype=jnp.float32),
    }

    reward, _term_rewards = compose_global_reward(
        {"variable_population_size": term},
        signals,
        ["A"],
        agent_names,
    )

    target = jnp.asarray(4.0, dtype=jnp.float32)
    diff = jnp.abs(jnp.sum(alive) - target)
    expected = term.weight * jnp.exp(-diff / jnp.float32(2.0))
    assert jnp.allclose(reward, expected)


def test_variable_population_size_uses_initial_not_current_field():
    term = RewardsTermCfg(weight=1.0, scope="global", field="target")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    base_signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
        "field_names": ("target",),
        "initial_field_values": jnp.array([3.6], dtype=jnp.float32),
    }

    reward_1, _term_rewards = compose_global_reward(
        {"variable_population_size": term},
        {**base_signals, "fields": jnp.array([0.0], dtype=jnp.float32)},
        ["A"],
        agent_names,
    )
    reward_2, _term_rewards = compose_global_reward(
        {"variable_population_size": term},
        {**base_signals, "fields": jnp.array([99.0], dtype=jnp.float32)},
        ["A"],
        agent_names,
    )
    assert jnp.allclose(reward_1, reward_2)


def test_variable_population_size_rounds_and_clamps_negative_target():
    term = RewardsTermCfg(weight=1.0, scope="global", field="target")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
        "field_names": ("target",),
        "initial_field_values": jnp.array([-2.6], dtype=jnp.float32),  # rounds to -3 -> clamped to 0
    }

    reward, _term_rewards = compose_global_reward(
        {"variable_population_size": term},
        signals,
        ["A"],
        agent_names,
    )
    diff = jnp.abs(jnp.sum(alive) - jnp.asarray(0.0, dtype=jnp.float32))
    expected = term.weight * jnp.exp(-diff / jnp.float32(2.0))
    assert jnp.allclose(reward, expected)


def test_variable_population_size_errors_on_unknown_field():
    term = RewardsTermCfg(weight=1.0, scope="global", field="missing")
    signals = {
        "agent_names": {"A": ("A:00000",)},
        "alive": {"A": jnp.array([1.0], dtype=jnp.float32)},
        "alive_prev": {"A": jnp.array([1.0], dtype=jnp.float32)},
        "field_names": ("target",),
        "initial_field_values": jnp.array([4.0], dtype=jnp.float32),
    }
    with pytest.raises(ValueError, match="Unknown variable_population_size field"):
        compose_global_reward({"variable_population_size": term}, signals, ["A"], ("A:00000",))


def test_dynamic_population_size_uses_current_field_value():
    term = RewardsTermCfg(weight=2.0, scope="global", field="drug")
    agent_names = (
        "A:00000",
        "A:00001",
        "A:00002",
        "A:00003",
        "A:00004",
        "A:00005",
    )
    alive = jnp.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
        "field_names": ("drug",),
        "initial_field_values": jnp.array([99.0], dtype=jnp.float32),
        "fields": jnp.array([3.6], dtype=jnp.float32),  # rounds to 4
    }

    reward, _term_rewards = compose_global_reward(
        {"dynamic_population_size": term},
        signals,
        ["A"],
        agent_names,
    )

    target = jnp.asarray(4.0, dtype=jnp.float32)
    diff = jnp.abs(jnp.sum(alive) - target)
    expected = 2 * (term.weight * jnp.exp(-diff / jnp.float32(2.0))) - 1
    assert jnp.allclose(reward, expected)


def test_dynamic_population_size_uses_current_not_initial_field():
    term = RewardsTermCfg(weight=1.0, scope="global", field="drug")
    agent_names = (
        "A:00000",
        "A:00001",
        "A:00002",
        "A:00003",
        "A:00004",
        "A:00005",
    )
    alive = jnp.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    current_fields = jnp.array([3.6], dtype=jnp.float32)

    reward_1, _term_rewards = compose_global_reward(
        {"dynamic_population_size": term},
        {
            "agent_names": {"A": agent_names},
            "alive": {"A": alive},
            "alive_prev": {"A": alive},
            "field_names": ("drug",),
            "initial_field_values": jnp.array([0.0], dtype=jnp.float32),
            "fields": current_fields,
        },
        ["A"],
        agent_names,
    )
    reward_2, _term_rewards = compose_global_reward(
        {"dynamic_population_size": term},
        {
            "agent_names": {"A": agent_names},
            "alive": {"A": alive},
            "alive_prev": {"A": alive},
            "field_names": ("drug",),
            "initial_field_values": jnp.array([99.0], dtype=jnp.float32),
            "fields": current_fields,
        },
        ["A"],
        agent_names,
    )
    assert jnp.allclose(reward_1, reward_2)


def test_dynamic_population_size_clamps_negative_target():
    term = RewardsTermCfg(weight=1.0, scope="global", field="drug")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
        "field_names": ("drug",),
        "fields": jnp.array([-2.6], dtype=jnp.float32),  # rounds to -3 -> clamped to 0
    }

    reward, _term_rewards = compose_global_reward(
        {"dynamic_population_size": term},
        signals,
        ["A"],
        agent_names,
    )

    diff = jnp.abs(jnp.sum(alive) - jnp.asarray(0.0, dtype=jnp.float32))
    expected = 2 * (term.weight * jnp.exp(-diff / jnp.float32(2.0))) - 1
    assert jnp.allclose(reward, expected)


def test_dynamic_population_size_clamps_target_to_capacity():
    term = RewardsTermCfg(weight=1.0, scope="global", field="drug")
    agent_names = ("A:00000", "A:00001")
    alive = jnp.array([1.0, 1.0], dtype=jnp.float32)
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive},
        "alive_prev": {"A": alive},
        "field_names": ("drug",),
        "fields": jnp.array([99.0], dtype=jnp.float32),  # clamps to capacity 2
    }

    reward, _term_rewards = compose_global_reward(
        {"dynamic_population_size": term},
        signals,
        ["A"],
        agent_names,
    )

    assert jnp.allclose(reward, jnp.asarray(1.0, dtype=jnp.float32))


def test_global_ratio_term_rewards_mean_alive_neighbor_ratio():
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        target=0.5,
        permissivity=0.2,
        types=["A"],
        state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
        state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, True])},
        "secreted_names": {"A": ("secA", "secB")},
        "biochem": {
            "A": SimpleNamespace(
                surf=jnp.zeros((2, 0), dtype=jnp.float32),
                sec=jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32),
                rec=jnp.zeros((2, 0), dtype=jnp.float32),
            )
        },
        "neighbors_prev_idx": {"A": jnp.array([[1], [0]], dtype=jnp.int32)},
        "neighbors_prev_mask": {"A": jnp.array([[True], [True]])},
    }

    reward, _term_rewards = compose_global_reward({"global_ratio": term}, signals, ["A"], agent_names)

    p = jnp.exp(1.0) / (jnp.exp(1.0) + jnp.exp(0.0))
    q = 1.0 - p
    expected_ratio = (p * q) + (q * p)
    expected_reward = term.weight * jnp.exp(-jnp.abs(expected_ratio - 0.5) / 0.2)
    assert jnp.allclose(reward, expected_reward, atol=1e-6)


def test_global_ratio_term_applies_beta_scaled_softmax():
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        target=0.0,
        permissivity=0.2,
        beta=4.0,
        types=["A"],
        state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
        state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, True])},
        "secreted_names": {"A": ("secA", "secB")},
        "biochem": {
            "A": SimpleNamespace(
                surf=jnp.zeros((2, 0), dtype=jnp.float32),
                sec=jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32),
                rec=jnp.zeros((2, 0), dtype=jnp.float32),
            )
        },
        "neighbors_prev_idx": {"A": jnp.array([[1], [0]], dtype=jnp.int32)},
        "neighbors_prev_mask": {"A": jnp.array([[True], [True]])},
    }

    reward, _term_rewards = compose_global_reward({"global_ratio": term}, signals, ["A"], agent_names)

    p = jnp.exp(4.0) / (jnp.exp(4.0) + jnp.exp(0.0))
    q = 1.0 - p
    expected_ratio = (p * q) + (q * p)
    expected_reward = term.weight * jnp.exp(-jnp.abs(expected_ratio - 0.0) / 0.2)
    assert jnp.allclose(reward, expected_reward, atol=1e-6)


def test_global_ratio_term_falls_back_to_all_to_all_without_prev_neighbors():
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        target=0.5,
        permissivity=0.2,
        types=["A"],
        state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
        state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, True])},
        "secreted_names": {"A": ("secA", "secB")},
        "biochem": {
            "A": SimpleNamespace(
                surf=jnp.zeros((2, 0), dtype=jnp.float32),
                sec=jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32),
                rec=jnp.zeros((2, 0), dtype=jnp.float32),
            )
        },
    }

    reward, _term_rewards = compose_global_reward({"global_ratio": term}, signals, ["A"], agent_names)

    p = jnp.exp(1.0) / (jnp.exp(1.0) + jnp.exp(0.0))
    q = 1.0 - p
    expected_ratio = (p * q) + (q * p)
    expected_reward = term.weight * jnp.exp(-jnp.abs(expected_ratio - 0.5) / 0.2)
    assert jnp.allclose(reward, expected_reward, atol=1e-6)


def test_neighbor_state_ratio_falls_back_to_all_to_all_without_prev_neighbors():
    term = RewardsTermCfg(
        weight=2.0,
        target=0.5,
        permissivity=0.2,
        types=["A"],
        scope="individual",
        state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
        state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
    )
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        "secreted_names": {"A": ("secA", "secB")},
        "biochem": {
            "A": SimpleNamespace(
                surf=jnp.zeros((2, 0), dtype=jnp.float32),
                sec=jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32),
                rec=jnp.zeros((2, 0), dtype=jnp.float32),
            )
        },
    }

    rewards, _term_rewards = compose_rewards({"neighbor_state_ratio": term}, signals, ["A"], agent_names)

    p = jnp.exp(1.0) / (jnp.exp(1.0) + jnp.exp(0.0))
    q = 1.0 - p
    expected_ratio = (p * q) + (q * p)
    expected_reward = term.weight * jnp.exp(-jnp.abs(expected_ratio - 0.5) / 0.2)
    assert jnp.allclose(rewards["A:00000"], expected_reward, atol=1e-6)
    assert jnp.allclose(rewards["A:00001"], expected_reward, atol=1e-6)


def test_neighbor_elimination_credit_falls_back_to_all_to_all_without_prev_neighbors():
    term = RewardsTermCfg(weight=1.5, target_type="A", types=["A"], scope="individual")
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, True])},
        "death_global": jnp.array([False, True]),
        "type_slices": {"A": (0, 2)},
    }

    rewards, _term_rewards = compose_rewards(
        {"neighbor_elimination_credit": term},
        signals,
        ["A"],
        agent_names,
    )

    assert jnp.allclose(rewards["A:00000"], 1.5)
    assert jnp.allclose(rewards["A:00001"], 0.0)


def test_neighbor_damage_penalty_falls_back_to_all_to_all_without_prev_neighbors():
    term = RewardsTermCfg(weight=1.5, target_type="A", types=["A"], scope="individual")
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "alive": {"A": jnp.array([True, False])},
        "alive_prev": {"A": jnp.array([True, True])},
        "death_global": jnp.array([False, True]),
        "type_slices": {"A": (0, 2)},
    }

    rewards, _term_rewards = compose_rewards(
        {"neighbor_damage_penalty": term},
        signals,
        ["A"],
        agent_names,
    )

    assert jnp.allclose(rewards["A:00000"], -1.5)
    assert jnp.allclose(rewards["A:00001"], 0.0)


def test_count_ratio_term_exact_target_returns_full_weight():
    term = RewardsTermCfg(
        weight=2.5,
        scope="global",
        target=0.5,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True, True], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward({"count_ratio": term}, signals, ["A", "B"], [])
    assert float(reward) == pytest.approx(2.5)


def test_count_ratio_term_allows_named_global_aliases():
    terms = {
        "count_ratio_ab": RewardsTermCfg(
            weight=1.0,
            scope="global",
            target=0.5,
            permissivity=0.2,
            numerator_types=["A"],
            denominator_types=["A", "B"],
        ),
        "count_ratio_c": RewardsTermCfg(
            weight=1.0,
            scope="global",
            target=1.0 / 3.0,
            permissivity=0.2,
            numerator_types=["C"],
            denominator_types=["A", "C"],
        ),
    }
    signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True, True], dtype=bool),
            "C": jnp.array([True], dtype=bool),
        }
    }

    reward, term_rewards = compose_global_reward(terms, signals, ["A", "B", "C"], [])

    assert float(term_rewards["count_ratio_ab"]) == pytest.approx(1.0)
    assert float(term_rewards["count_ratio_c"]) == pytest.approx(1.0)
    assert float(reward) == pytest.approx(2.0)


def test_count_ratio_term_matches_formula_and_mixed_type_aggregation():
    term = RewardsTermCfg(
        weight=1.5,
        scope="global",
        target=0.5,
        permissivity=0.25,
        numerator_types=["A", "C"],
        denominator_types=["A", "B", "C"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, False], dtype=bool),
            "B": jnp.array([True, True], dtype=bool),
            "C": jnp.array([True], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward({"count_ratio": term}, signals, ["A", "B", "C"], [])

    observed_ratio = 2.0 / 4.0
    expected = 1.5 * jnp.exp(-jnp.abs(jnp.asarray(observed_ratio) - 0.5) / 0.25)
    assert float(reward) == pytest.approx(float(expected))


def test_count_ratio_term_uses_configured_permissivity():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        target=0.5,
        permissivity=0.5,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True], dtype=bool),
            "B": jnp.array([True, True, True], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward({"count_ratio": term}, signals, ["A", "B"], [])

    observed_ratio = 1.0 / 4.0
    expected = jnp.exp(-jnp.abs(jnp.asarray(observed_ratio) - 0.5) / 0.5)
    assert float(reward) == pytest.approx(float(expected))


def test_count_ratio_term_returns_zero_with_empty_denominator():
    term = RewardsTermCfg(
        weight=3.0,
        scope="global",
        target=0.5,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([False, False], dtype=bool),
            "B": jnp.array([False], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward({"count_ratio": term}, signals, ["A", "B"], [])
    assert float(reward) == pytest.approx(0.0)


def test_count_ratio_individual_term_distributes_ratio_reward_to_denominator_types():
    term = RewardsTermCfg(
        weight=2.5,
        scope="individual",
        target=0.5,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
            "C": ["C:00000"],
        },
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True, True], dtype=bool),
            "C": jnp.array([True], dtype=bool),
        },
    }
    agents = [*signals["agent_names"]["A"], *signals["agent_names"]["B"], *signals["agent_names"]["C"]]

    rewards, term_rewards = compose_rewards(
        {"count_ratio": term},
        signals,
        ["A", "B", "C"],
        agents,
    )

    for agent in [*signals["agent_names"]["A"], *signals["agent_names"]["B"]]:
        assert float(rewards[agent]) == pytest.approx(2.5)
        assert float(term_rewards["count_ratio"][agent]) == pytest.approx(2.5)
    assert float(rewards["C:00000"]) == pytest.approx(0.0)


def test_count_ratio_individual_term_respects_target_types_and_aliases():
    terms = {
        "count_ratio_a": RewardsTermCfg(
            weight=1.0,
            scope="individual",
            target=0.25,
            permissivity=0.5,
            numerator_types=["A"],
            denominator_types=["A", "B"],
            types=["A"],
        )
    }
    signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000", "B:00001", "B:00002"],
        },
        "alive": {
            "A": jnp.array([True], dtype=bool),
            "B": jnp.array([True, True, True], dtype=bool),
        },
    }
    agents = [*signals["agent_names"]["A"], *signals["agent_names"]["B"]]

    rewards, term_rewards = compose_rewards(terms, signals, ["A", "B"], agents)

    assert float(rewards["A:00000"]) == pytest.approx(1.0)
    assert float(term_rewards["count_ratio_a"]["A:00000"]) == pytest.approx(1.0)
    for agent in signals["agent_names"]["B"]:
        assert float(rewards[agent]) == pytest.approx(0.0)


def test_count_ratio_individual_term_returns_zero_with_empty_denominator():
    term = RewardsTermCfg(
        weight=3.0,
        scope="individual",
        target=0.5,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000"],
        },
        "alive": {
            "A": jnp.array([False, False], dtype=bool),
            "B": jnp.array([False], dtype=bool),
        },
    }
    agents = [*signals["agent_names"]["A"], *signals["agent_names"]["B"]]

    rewards, _term_rewards = compose_rewards({"count_ratio": term}, signals, ["A", "B"], agents)

    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(0.0)


def test_capacity_count_ratio_term_exact_target_returns_full_weight():
    term = RewardsTermCfg(
        weight=2.5,
        scope="global",
        target=0.5,
        capacity=3.0,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward({"capacity_count_ratio": term}, signals, ["A", "B"], [])
    assert float(reward) == pytest.approx(2.5)


def test_capacity_count_ratio_term_matches_formula_and_mixed_type_aggregation():
    term = RewardsTermCfg(
        weight=1.5,
        scope="global",
        target=0.5,
        capacity=5.0,
        permissivity=0.25,
        numerator_types=["A", "C"],
        denominator_types=["A", "B", "C"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, False], dtype=bool),
            "B": jnp.array([True], dtype=bool),
            "C": jnp.array([True, True], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward(
        {"capacity_count_ratio": term},
        signals,
        ["A", "B", "C"],
        [],
    )

    numerator_alive = 3.0
    complement_alive = 1.0
    observed_ratio = numerator_alive / (numerator_alive + 5.0 - complement_alive)
    expected = 1.5 * jnp.exp(-jnp.abs(jnp.asarray(observed_ratio) - 0.5) / 0.25)
    assert float(reward) == pytest.approx(float(expected))


def test_capacity_count_ratio_term_returns_zero_with_nonpositive_effective_denominator():
    term = RewardsTermCfg(
        weight=3.0,
        scope="global",
        target=0.5,
        capacity=3.0,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True], dtype=bool),
            "B": jnp.array([True, True, True, True], dtype=bool),
        }
    }

    reward, _term_rewards = compose_global_reward({"capacity_count_ratio": term}, signals, ["A", "B"], [])
    assert float(reward) == pytest.approx(0.0)


def test_variable_capacity_count_ratio_term_uses_current_field_value():
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        field="target_ratio",
        capacity=5.0,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True], dtype=bool),
        },
        "field_names": ("target_ratio",),
        "fields": jnp.array([0.5], dtype=jnp.float32),
    }

    reward, _term_rewards = compose_global_reward(
        {"variable_capacity_count_ratio": term},
        signals,
        ["A", "B"],
        [],
    )

    numerator_alive = 2.0
    complement_alive = 1.0
    observed_ratio = numerator_alive / (numerator_alive + 5.0 - complement_alive)
    expected = 2.0 * jnp.exp(-jnp.abs(jnp.asarray(observed_ratio) - 0.5) / 0.2)
    assert float(reward) == pytest.approx(float(expected))


def test_variable_capacity_count_ratio_term_tracks_current_field():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        field="target_ratio",
        capacity=5.0,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    base_signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True], dtype=bool),
        },
        "field_names": ("target_ratio",),
    }

    reward_1, _term_rewards = compose_global_reward(
        {"variable_capacity_count_ratio": term},
        {**base_signals, "fields": jnp.array([0.0], dtype=jnp.float32)},
        ["A", "B"],
        [],
    )
    reward_2, _term_rewards = compose_global_reward(
        {"variable_capacity_count_ratio": term},
        {**base_signals, "fields": jnp.array([0.4], dtype=jnp.float32)},
        ["A", "B"],
        [],
    )

    assert float(reward_1) < float(reward_2)


def test_variable_capacity_count_ratio_term_clamps_target_and_errors_on_unknown_field():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        field="target_ratio",
        capacity=4.0,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([True], dtype=bool),
        },
        "field_names": ("target_ratio",),
        "fields": jnp.array([1.6], dtype=jnp.float32),
    }

    reward, _term_rewards = compose_global_reward(
        {"variable_capacity_count_ratio": term},
        signals,
        ["A", "B"],
        [],
    )
    numerator_alive = 2.0
    complement_alive = 1.0
    observed_ratio = numerator_alive / (numerator_alive + 4.0 - complement_alive)
    expected = jnp.exp(-jnp.abs(jnp.asarray(observed_ratio) - 1.0) / 0.2)
    assert float(reward) == pytest.approx(float(expected))

    bad_term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        field="missing",
        capacity=4.0,
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    with pytest.raises(ValueError, match="Unknown variable_capacity_count_ratio field"):
        compose_global_reward(
            {"variable_capacity_count_ratio": bad_term},
            signals,
            ["A", "B"],
            [],
        )


def test_variable_count_ratio_term_uses_current_field_value():
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        field="target_ratio",
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True], dtype=bool),
            "B": jnp.array([True, True, True], dtype=bool),
        },
        "field_names": ("target_ratio",),
        "fields": jnp.array([0.9], dtype=jnp.float32),
    }

    reward, _term_rewards = compose_global_reward(
        {"variable_count_ratio": term},
        signals,
        ["A", "B"],
        [],
    )

    observed_ratio = 1.0 / 4.0
    expected = 2.0 * jnp.exp(-jnp.abs(jnp.asarray(observed_ratio) - 0.9) / 0.2)
    assert float(reward) == pytest.approx(float(expected))


def test_variable_count_ratio_term_tracks_current_field():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        field="target_ratio",
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    base_signals = {
        "alive": {
            "A": jnp.array([True], dtype=bool),
            "B": jnp.array([True, True, True], dtype=bool),
        },
        "field_names": ("target_ratio",),
    }

    reward_1, _term_rewards = compose_global_reward(
        {"variable_count_ratio": term},
        {**base_signals, "fields": jnp.array([0.0], dtype=jnp.float32)},
        ["A", "B"],
        [],
    )
    reward_2, _term_rewards = compose_global_reward(
        {"variable_count_ratio": term},
        {**base_signals, "fields": jnp.array([0.4], dtype=jnp.float32)},
        ["A", "B"],
        [],
    )

    assert float(reward_1) < float(reward_2)


def test_variable_count_ratio_term_clamps_target_and_errors_on_unknown_field():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        field="target_ratio",
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    signals = {
        "alive": {
            "A": jnp.array([True, True], dtype=bool),
            "B": jnp.array([], dtype=bool),
        },
        "field_names": ("target_ratio",),
        "fields": jnp.array([1.6], dtype=jnp.float32),
    }

    reward, _term_rewards = compose_global_reward(
        {"variable_count_ratio": term},
        signals,
        ["A", "B"],
        [],
    )
    assert float(reward) == pytest.approx(1.0)

    bad_term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        field="missing",
        permissivity=0.2,
        numerator_types=["A"],
        denominator_types=["A", "B"],
    )
    with pytest.raises(ValueError, match="Unknown variable_count_ratio field"):
        compose_global_reward(
            {"variable_count_ratio": bad_term},
            signals,
            ["A", "B"],
            [],
        )


def test_clonal_diversity_term_handles_monoclonal_unique_and_cross_type_cases():
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A", "B"])

    mono_signals = {
        "alive": {"A": jnp.array([True, True, True], dtype=bool), "B": jnp.array([], dtype=bool)},
        "clone_id": {"A": jnp.array([7, 7, 7], dtype=jnp.int32), "B": jnp.array([], dtype=jnp.int32)},
    }
    reward_mono, _ = compose_global_reward({"clonal_diversity": term}, mono_signals, ["A", "B"], [])
    assert float(reward_mono) == pytest.approx(1.0 / 3.0)

    unique_signals = {
        "alive": {"A": jnp.array([True, True], dtype=bool), "B": jnp.array([True], dtype=bool)},
        "clone_id": {"A": jnp.array([1, 2], dtype=jnp.int32), "B": jnp.array([3], dtype=jnp.int32)},
    }
    reward_unique, _ = compose_global_reward({"clonal_diversity": term}, unique_signals, ["A", "B"], [])
    assert float(reward_unique) == pytest.approx(1.0)

    cross_type_signals = {
        "alive": {"A": jnp.array([True, True], dtype=bool), "B": jnp.array([True], dtype=bool)},
        "clone_id": {"A": jnp.array([11, 12], dtype=jnp.int32), "B": jnp.array([11], dtype=jnp.int32)},
    }
    reward_cross_type, _ = compose_global_reward({"clonal_diversity": term}, cross_type_signals, ["A", "B"], [])
    assert float(reward_cross_type) == pytest.approx(2.0 / 3.0)


def test_clonal_diversity_term_returns_zero_for_empty_population():
    term = RewardsTermCfg(weight=2.0, scope="global", types=["A"])
    signals = {
        "alive": {"A": jnp.array([False, False], dtype=bool)},
        "clone_id": {"A": jnp.array([-1, -1], dtype=jnp.int32)},
    }

    reward, _ = compose_global_reward({"clonal_diversity": term}, signals, ["A"], [])
    assert float(reward) == pytest.approx(0.0)


def test_clonal_entropy_term_returns_one_for_uniform_clone_distribution():
    term = RewardsTermCfg(weight=1.25, scope="global", types=["A"])
    signals = {
        "alive": {"A": jnp.array([True, True, True, True], dtype=bool)},
        "clone_id": {"A": jnp.array([1, 1, 2, 2], dtype=jnp.int32)},
    }

    reward, _ = compose_global_reward({"clonal_entropy": term}, signals, ["A"], [])
    assert float(reward) == pytest.approx(1.25)


def test_clonal_entropy_term_matches_normalized_entropy_formula():
    term = RewardsTermCfg(weight=2.0, scope="global", types=["A"])
    signals = {
        "alive": {"A": jnp.array([True, True, True, True], dtype=bool)},
        "clone_id": {"A": jnp.array([1, 1, 1, 2], dtype=jnp.int32)},
    }

    reward, _ = compose_global_reward({"clonal_entropy": term}, signals, ["A"], [])

    probs = jnp.asarray([0.75, 0.25], dtype=jnp.float32)
    entropy = -jnp.sum(probs * jnp.log(probs))
    expected = 2.0 * entropy / jnp.log(jnp.asarray(2.0, dtype=jnp.float32))
    assert float(reward) == pytest.approx(float(expected))


def test_clonal_entropy_term_returns_zero_for_empty_or_single_clone_population():
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])

    empty_signals = {
        "alive": {"A": jnp.array([False, False], dtype=bool)},
        "clone_id": {"A": jnp.array([-1, -1], dtype=jnp.int32)},
    }
    empty_reward, _ = compose_global_reward({"clonal_entropy": term}, empty_signals, ["A"], [])
    assert float(empty_reward) == pytest.approx(0.0)

    single_clone_signals = {
        "alive": {"A": jnp.array([True, True, True], dtype=bool)},
        "clone_id": {"A": jnp.array([4, 4, 4], dtype=jnp.int32)},
    }
    single_reward, _ = compose_global_reward({"clonal_entropy": term}, single_clone_signals, ["A"], [])
    assert float(single_reward) == pytest.approx(0.0)


def test_zero_bistable_control_threshold_switch():
    agent_names = tuple(f"A:{i:05d}" for i in range(5))
    zero_term = RewardsTermCfg(weight=1.0, target={"A": 12.0}, threshold={"A": 4.0}, scope="global")

    def _expected_bonus(count, _capacity, target):
        diff = jnp.abs(count - target)
        return zero_term.weight * jnp.exp(-diff / jnp.float32(2.0))

    # Case 1: previous count below threshold -> effective target 1.0
    alive_low = jnp.array([True, True, False, False, False])
    signals_low = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive_low.astype(jnp.float32)},
        "alive_prev": {"A": alive_low.astype(jnp.float32)},
        "initial_alive": {"A": alive_low.astype(jnp.float32)},
    }
    reward_zero, _term_rewards = compose_global_reward(
        {"zero_bistable_control": zero_term}, signals_low, ["A"], agent_names
    )
    capacity = jnp.asarray(alive_low.shape[0], dtype=jnp.float32)
    count = jnp.sum(alive_low)
    expected_low = _expected_bonus(count, capacity, jnp.asarray(1.0, dtype=jnp.float32))
    assert jnp.allclose(reward_zero, expected_low)

    # Case 2: previous count above threshold -> effective target from config (12)
    alive_high = jnp.array([True, True, True, True, True])
    signals_high = {
        "agent_names": {"A": agent_names},
        "alive": {"A": alive_high.astype(jnp.float32)},
        "alive_prev": {"A": alive_high.astype(jnp.float32)},
        "initial_alive": {"A": alive_high.astype(jnp.float32)},
    }
    reward_zero_high, _term_rewards = compose_global_reward(
        {"zero_bistable_control": zero_term}, signals_high, ["A"], agent_names
    )
    capacity_high = jnp.asarray(alive_high.shape[0], dtype=jnp.float32)
    count_high = jnp.sum(alive_high)
    expected_high = _expected_bonus(count_high, capacity_high, jnp.asarray(12.0, dtype=jnp.float32))
    assert jnp.allclose(reward_zero_high, expected_high)


def test_neighbor_elimination_credit_rewards_adjacent_immune_cells():
    term = RewardsTermCfg(weight=2.0, target_type="B", types=["C"], scope="individual")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([False]),
            "C": jnp.array([True, True]),
        },
        "type_slices": {"A": (0, 1), "B": (1, 2), "C": (2, 4)},
        # Global death mask across A (idx 0), B (idx 1), C (idx 2-3).
        # Only the target (B) dies this step.
        "death_global": jnp.array([False, True, False, False]),
        # Prev-alive neighbor lists for each C agent (global indices).
        "neighbors_prev_idx": {
            "C": jnp.array([[1, 0], [0, 0]], dtype=jnp.int32),
        },
        "neighbors_prev_mask": {
            "C": jnp.array([[True, False], [False, False]]),
        },
    }

    rewards, _term_rewards = compose_rewards(
        {"neighbor_elimination_credit": term},
        signals,
        ["A", "B", "C"],
        agent_names_c,
    )

    assert float(rewards["C:00000"]) == pytest.approx(2.0)
    assert float(rewards["C:00001"]) == pytest.approx(0.0)


def test_neighbor_damage_penalty_only_applies_to_alive_immune_cells():
    term = RewardsTermCfg(weight=1.5, target_type="A", types=["C"], scope="individual")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            "A": jnp.array([False]),
            "B": jnp.array([True]),
            "C": jnp.array([True, False]),
        },
        "type_slices": {"A": (0, 1), "B": (1, 2), "C": (2, 4)},
        # Only the bystander (A) dies this step.
        "death_global": jnp.array([True, False, False, False]),
        "neighbors_prev_idx": {
            "C": jnp.array([[0, 1], [0, 1]], dtype=jnp.int32),
        },
        "neighbors_prev_mask": {
            "C": jnp.array([[True, False], [True, False]]),
        },
    }

    rewards, _term_rewards = compose_rewards(
        {"neighbor_damage_penalty": term},
        signals,
        ["A", "B", "C"],
        agent_names_c,
    )

    assert float(rewards["C:00000"]) == pytest.approx(-1.5)
    assert float(rewards["C:00001"]) == pytest.approx(0.0)


def test_elimination_deaths_team_reward_uses_deaths_this_step():
    term = RewardsTermCfg(weight=3.0, target_type="B", types=["C"], scope="individual")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            "B": jnp.array([True, True, True, True]),
            "C": jnp.array([True, False]),
        },
        # Two B agents died this step out of capacity 4 -> deaths/capacity = 0.5
        "death_by_type": {"B": jnp.array([True, False, True, False])},
    }

    rewards, _term_rewards = compose_rewards(
        {"elimination_deaths": term},
        signals,
        ["B", "C"],
        agent_names_c,
    )

    # Reward per alive C agent: weight * (deaths / capacity) = 3.0 * 0.5 = 1.5
    assert float(rewards["C:00000"]) == pytest.approx(1.5)
    assert float(rewards["C:00001"]) == pytest.approx(0.0)


def test_damage_deaths_team_penalty_uses_bystander_deaths_this_step():
    term = RewardsTermCfg(weight=2.0, target_type="A", types=["C"], scope="individual")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            "A": jnp.array([True, True, True]),
            "C": jnp.array([True, True]),
        },
        # One A agent died this step out of capacity 3 -> deaths/capacity = 1/3
        "death_by_type": {"A": jnp.array([False, True, False])},
    }

    rewards, _term_rewards = compose_rewards(
        {"damage_deaths": term},
        signals,
        ["A", "C"],
        agent_names_c,
    )

    expected = -2.0 * (1.0 / 3.0)
    assert float(rewards["C:00000"]) == pytest.approx(expected)
    assert float(rewards["C:00001"]) == pytest.approx(expected)


def test_target_capacity_penalty_triggers_when_target_is_full_capacity_penalty():
    term = RewardsTermCfg(weight=50.0, target_type="B", types=["C"], scope="global")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            # B is at full capacity: all slots alive.
            "B": jnp.array([True, True, True]),
            "C": jnp.array([True, False]),
        },
    }

    reward, _term_rewards = compose_global_reward(
        {"target_capacity_penalty": term},
        signals,
        ["B", "C"],
        agent_names_c,
    )

    assert float(reward) == pytest.approx(-50.0)


def test_target_capacity_penalty_zero_when_target_not_full_capacity_penalty():
    term = RewardsTermCfg(weight=50.0, target_type="B", types=["C"], scope="global")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            # B is not full: one empty slot.
            "B": jnp.array([True, False, True]),
            "C": jnp.array([True, True]),
        },
    }

    reward, _term_rewards = compose_global_reward(
        {"target_capacity_penalty": term},
        signals,
        ["B", "C"],
        agent_names_c,
    )

    assert float(reward) == pytest.approx(0.0)


def test_boundary_term_penalizes_min_boundary():
    terms = {
        "boundary": RewardsTermCfg(weight=1.0, scope="global", target_type="A", boundary_condition="min"),
    }
    signals = {
        "agent_names": {"A": ("A:00000", "A:00001")},
        "alive": {"A": jnp.array([False, False], dtype=jnp.bool_)},
    }

    reward, term_rewards = compose_global_reward(terms, signals, ["A"], [])

    assert float(reward) == pytest.approx(-1.0)
    assert float(term_rewards["boundary"]) == pytest.approx(-1.0)


def test_boundary_term_penalizes_max_boundary():
    terms = {
        "boundary": RewardsTermCfg(weight=2.0, scope="global", target_type="A", boundary_condition="max"),
    }
    signals = {
        "agent_names": {"A": ("A:00000", "A:00001")},
        "alive": {"A": jnp.array([True, True], dtype=jnp.bool_)},
    }

    reward, term_rewards = compose_global_reward(terms, signals, ["A"], [])

    assert float(reward) == pytest.approx(-2.0)
    assert float(term_rewards["boundary"]) == pytest.approx(-2.0)


def test_boundary_term_penalizes_either_boundary_but_not_interior():
    term = RewardsTermCfg(weight=3.0, scope="global", target_type="A", boundary_condition="either")
    edge_signals = {
        "agent_names": {"A": ("A:00000", "A:00001")},
        "alive": {"A": jnp.array([False, False], dtype=jnp.bool_)},
    }
    interior_signals = {
        "agent_names": {"A": ("A:00000", "A:00001", "A:00002")},
        "alive": {"A": jnp.array([True, False, False], dtype=jnp.bool_)},
    }

    reward_edge, _ = compose_global_reward({"boundary": term}, edge_signals, ["A"], [])
    reward_interior, _ = compose_global_reward({"boundary": term}, interior_signals, ["A"], [])

    assert float(reward_edge) == pytest.approx(-3.0)
    assert float(reward_interior) == pytest.approx(0.0)


def test_boundary_term_sums_hits_across_types():
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A", "B"], boundary_condition="either")
    signals = {
        "agent_names": {"A": ("A:00000", "A:00001"), "B": ("B:00000", "B:00001")},
        "alive": {
            "A": jnp.array([False, False], dtype=jnp.bool_),
            "B": jnp.array([True, True], dtype=jnp.bool_),
        },
    }

    reward, term_rewards = compose_global_reward({"boundary": term}, signals, ["A", "B"], [])

    assert float(reward) == pytest.approx(-2.0)
    assert float(term_rewards["boundary"]) == pytest.approx(-2.0)


def test_lifecycle_mutant_death_bonus_counts_only_mutant_deaths():
    term = RewardsTermCfg(weight=0.02, scope="global", types=["A"])
    signals = {
        "alive": {"A": jnp.array([False, False, True, True])},
        "death_by_type": {"A": jnp.array([True, True, False, False])},
        "lifecycle_mutant_prev": {
            "A": jnp.array([True, False, True, False]),
        },
    }

    reward, term_rewards = compose_global_reward(
        {"lifecycle_mutant_death_bonus": term},
        signals,
        ["A"],
        [],
    )

    assert float(reward) == pytest.approx(0.02)
    assert float(term_rewards["lifecycle_mutant_death_bonus"]) == pytest.approx(
        0.02
    )


@pytest.mark.parametrize(
    ("alive", "mutant", "expected"),
    (
        ([True, True, True, True], [False, False, False, False], 0.2),
        ([True, True, True, True], [False, False, True, True], 0.0),
        ([True, True, True, True], [True, True, True, True], -0.2),
        ([False, False, False, False], [False, False, False, False], -0.2),
    ),
)
def test_wildtype_purity_is_centered_and_extinction_is_negative(
    alive,
    mutant,
    expected,
):
    term = RewardsTermCfg(weight=0.2, scope="global", types=["A"])
    signals = {
        "alive": {"A": jnp.asarray(alive, dtype=jnp.bool_)},
        "lifecycle_mutant": {
            "A": jnp.asarray(mutant, dtype=jnp.bool_),
        },
    }

    reward, term_rewards = compose_global_reward(
        {"wildtype_purity": term},
        signals,
        ["A"],
        [],
    )

    assert float(reward) == pytest.approx(expected)
    assert float(term_rewards["wildtype_purity"]) == pytest.approx(expected)


def test_boundary_individual_term_penalizes_agents_of_boundary_type():
    term = RewardsTermCfg(weight=2.0, scope="individual", types=["A", "B"], boundary_condition="either")
    signals = {
        "agent_names": {
            "A": ("A:00000", "A:00001"),
            "B": ("B:00000", "B:00001"),
        },
        "alive": {
            "A": jnp.array([False, False], dtype=jnp.bool_),
            "B": jnp.array([True, False], dtype=jnp.bool_),
        },
    }
    agents = [*signals["agent_names"]["A"], *signals["agent_names"]["B"]]

    rewards, term_rewards = compose_rewards({"boundary": term}, signals, ["A", "B"], agents)

    for agent in signals["agent_names"]["A"]:
        assert float(rewards[agent]) == pytest.approx(-2.0)
        assert float(term_rewards["boundary"][agent]) == pytest.approx(-2.0)
    for agent in signals["agent_names"]["B"]:
        assert float(rewards[agent]) == pytest.approx(0.0)
        assert float(term_rewards["boundary"][agent]) == pytest.approx(0.0)


def test_boundary_individual_term_respects_min_max_and_target_type_fallback():
    min_term = RewardsTermCfg(weight=1.0, scope="individual", target_type="A", boundary_condition="min")
    max_term = RewardsTermCfg(weight=1.5, scope="individual", target_type="A", boundary_condition="max")
    signals = {
        "agent_names": {"A": ("A:00000", "A:00001")},
        "alive": {"A": jnp.array([True, True], dtype=jnp.bool_)},
    }

    min_rewards, _ = compose_rewards({"boundary": min_term}, signals, ["A"], signals["agent_names"]["A"])
    max_rewards, _ = compose_rewards({"boundary": max_term}, signals, ["A"], signals["agent_names"]["A"])

    for agent in signals["agent_names"]["A"]:
        assert float(min_rewards[agent]) == pytest.approx(0.0)
        assert float(max_rewards[agent]) == pytest.approx(-1.5)


def test_boundary_individual_alias_can_coexist_with_global_boundary():
    terms = {
        "boundary": RewardsTermCfg(weight=1.0, scope="global", types=["A"], boundary_condition="either"),
        "boundary_individual": RewardsTermCfg(
            weight=2.0,
            scope="individual",
            types=["A"],
            boundary_condition="either",
        ),
    }
    signals = {
        "agent_names": {"A": ("A:00000", "A:00001")},
        "alive": {"A": jnp.array([True, True], dtype=jnp.bool_)},
    }

    rewards, term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])
    global_reward, global_term_rewards = compose_global_reward(terms, signals, ["A"], [])

    assert float(global_reward) == pytest.approx(-1.0)
    assert float(global_term_rewards["boundary"]) == pytest.approx(-1.0)
    for agent in signals["agent_names"]["A"]:
        assert float(rewards[agent]) == pytest.approx(-2.0)
        assert float(term_rewards["boundary_individual"][agent]) == pytest.approx(-2.0)
        assert float(term_rewards["boundary"][agent]) == pytest.approx(0.0)


def test_compose_rewards_skips_global_boundary_in_individual_path():
    terms = {
        "boundary": RewardsTermCfg(weight=1.0, scope="global", target_type="A", boundary_condition="either"),
    }
    signals = {
        "agent_names": {"A": ("A:00000", "A:00001")},
        "alive": {"A": jnp.array([False, False], dtype=jnp.bool_)},
    }

    rewards, term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])

    assert float(rewards["A:00000"]) == pytest.approx(0.0)
    assert float(rewards["A:00001"]) == pytest.approx(0.0)
    assert float(term_rewards["boundary"]["A:00000"]) == pytest.approx(0.0)
    assert float(term_rewards["boundary"]["A:00001"]) == pytest.approx(0.0)


def test_bystander_clearance_penalty_triggers_when_bystander_extinct_clearance_penalty():
    term = RewardsTermCfg(weight=75.0, target_type="A", types=["C"], scope="global")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            # A is extinct: no alive bystanders.
            "A": jnp.array([False, False, False]),
            "C": jnp.array([True, False]),
        },
    }

    reward, _term_rewards = compose_global_reward(
        {"bystander_clearance_penalty": term},
        signals,
        ["A", "C"],
        agent_names_c,
    )

    assert float(reward) == pytest.approx(-75.0)


def test_bystander_clearance_penalty_zero_when_bystander_alive_clearance_penalty():
    term = RewardsTermCfg(weight=75.0, target_type="A", types=["C"], scope="global")
    agent_names_c = ("C:00000", "C:00001")
    signals = {
        "agent_names": {"C": agent_names_c},
        "alive": {
            # A still has alive agents.
            "A": jnp.array([True, False, False]),
            "C": jnp.array([True, True]),
        },
    }

    reward, _term_rewards = compose_global_reward(
        {"bystander_clearance_penalty": term},
        signals,
        ["A", "C"],
        agent_names_c,
    )

    assert float(reward) == pytest.approx(0.0)


def test_local_density_include_self_controls_self_contribution():
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {"A": jnp.array([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term_with_self = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )
    term_without_self = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=False,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )

    rewards_with_self, _term_rewards = compose_rewards(
        {"local_density": term_with_self},
        signals,
        ["A"],
        list(agent_names),
    )
    rewards_without_self, _term_rewards = compose_rewards(
        {"local_density": term_without_self},
        signals,
        ["A"],
        list(agent_names),
    )

    assert float(rewards_with_self["A:00000"]) == pytest.approx(1.0, rel=1e-3, abs=1e-3)
    assert float(rewards_with_self["A:00000"]) > float(rewards_without_self["A:00000"])
    assert float(rewards_with_self["A:00001"]) > float(rewards_without_self["A:00001"])


def test_local_density_defaults_include_self_true():
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {"A": jnp.array([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term_default = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )
    term_with_self = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )
    term_without_self = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=False,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )

    rewards_default, _term_rewards = compose_rewards(
        {"local_density": term_default},
        signals,
        ["A"],
        list(agent_names),
    )
    rewards_with_self, _term_rewards = compose_rewards(
        {"local_density": term_with_self},
        signals,
        ["A"],
        list(agent_names),
    )
    rewards_without_self, _term_rewards = compose_rewards(
        {"local_density": term_without_self},
        signals,
        ["A"],
        list(agent_names),
    )

    assert float(rewards_default["A:00000"]) == pytest.approx(
        float(rewards_with_self["A:00000"]), rel=1e-3, abs=1e-3
    )
    assert float(rewards_default["A:00001"]) == pytest.approx(
        float(rewards_with_self["A:00001"]), rel=1e-3, abs=1e-3
    )
    assert float(rewards_default["A:00000"]) > float(rewards_without_self["A:00000"])
    assert float(rewards_default["A:00001"]) > float(rewards_without_self["A:00001"])


def test_local_density_scales_positions_by_world_size():
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {"A": jnp.array([[2.5, 7.5], [2.5, 17.5]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        "world_dim": 2,
        "world_grid": (2, 4),
        "world_size": (10.0, 20.0),
    }
    term = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0 / 25.0,
        permissivity=0.01,
    )

    rewards, _term_rewards = compose_rewards(
        {"local_density": term},
        signals,
        ["A"],
        list(agent_names),
    )

    assert float(rewards["A:00000"]) == pytest.approx(1.0, rel=1e-3, abs=1e-3)
    assert float(rewards["A:00001"]) == pytest.approx(1.0, rel=1e-3, abs=1e-3)


def test_global_local_density_matches_mean_alive_local_density_rewards():
    agent_names = ("A:00000", "A:00001", "A:00002")
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {"A": jnp.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([True, True, False])},
        "alive_prev": {"A": jnp.array([True, True, False])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    local_term = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )
    global_term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A"],
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )

    local_rewards, _term_rewards = compose_rewards(
        {"local_density": local_term},
        signals,
        ["A"],
        list(agent_names),
    )
    global_reward, _term_rewards = compose_global_reward(
        {"global_local_density": global_term},
        signals,
        ["A"],
        list(agent_names),
    )

    per_agent = jnp.asarray([local_rewards[name] for name in agent_names], dtype=jnp.float32)
    alive_mask = jnp.asarray(signals["alive"]["A"], dtype=jnp.float32)
    expected = jnp.sum(per_agent * alive_mask) / jnp.maximum(
        jnp.sum(alive_mask), jnp.asarray(1.0, dtype=jnp.float32)
    )

    assert jnp.allclose(global_reward, expected, atol=1e-6)


def test_global_local_density_returns_zero_with_no_alive_agents():
    agent_names = ("A:00000", "A:00001")
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {"A": jnp.array([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([False, False])},
        "alive_prev": {"A": jnp.array([False, False])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A"],
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )

    reward, _term_rewards = compose_global_reward(
        {"global_local_density": term},
        signals,
        ["A"],
        list(agent_names),
    )

    assert float(reward) == pytest.approx(0.0)


def test_global_spatial_density_deviation_scores_every_grid_cell():
    agent_names = ("A:00000",)
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {"A": jnp.array([[0.25, 0.25]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([True])},
        "world_dim": 2,
        "world_grid": (2, 2),
        "world_size": (2.0, 2.0),
    }
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        types=["A"],
        source_types=["A"],
        kernel="gaussian",
        radius=1e-6,
        target=1.0,
    )

    reward, term_rewards = compose_global_reward(
        {"global_spatial_density_deviation": term},
        signals,
        ["A"],
        list(agent_names),
    )

    # Density is [1, 0; 0, 0], so the full-grid mean absolute error is 0.75.
    assert float(reward) == pytest.approx(-1.5, abs=1e-6)
    assert float(term_rewards["global_spatial_density_deviation"]) == pytest.approx(
        -1.5,
        abs=1e-6,
    )


def test_global_spatial_density_deviation_uses_physical_cell_area():
    agent_names = tuple(f"A:{index:05d}" for index in range(4))
    signals = {
        "agent_names": {"A": agent_names},
        "pos": {
            "A": jnp.array(
                [[0.5, 0.5], [0.5, 2.5], [2.5, 0.5], [2.5, 2.5]],
                dtype=jnp.float32,
            )
        },
        "alive": {"A": jnp.ones((4,), dtype=jnp.bool_)},
        "world_dim": 2,
        "world_grid": (2, 2),
        "world_size": (4.0, 4.0),
    }
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A"],
        source_types=["A"],
        radius=1e-6,
        target=0.25,
    )

    reward, _term_rewards = compose_global_reward(
        {"global_spatial_density_deviation": term},
        signals,
        ["A"],
        list(agent_names),
    )

    assert float(reward) == pytest.approx(0.0, abs=1e-6)


def test_global_spatial_density_deviation_combines_source_types():
    signals = {
        "agent_names": {"A": ("A:00000",), "B": ("B:00000",)},
        "pos": {
            "A": jnp.array([[0.25]], dtype=jnp.float32),
            "B": jnp.array([[1.25]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
        },
        "world_dim": 1,
        "world_grid": (2,),
        "world_size": (2.0,),
    }
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A", "B"],
        source_types=["A", "B"],
        radius=1e-6,
        target=1.0,
    )

    reward, _term_rewards = compose_global_reward(
        {"global_spatial_density_deviation": term},
        signals,
        ["A", "B"],
        ["A:00000", "B:00000"],
    )

    assert float(reward) == pytest.approx(0.0, abs=1e-6)


def test_global_spatial_density_deviation_penalizes_empty_environment_and_jits():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A"],
        source_types=["A"],
        radius=1e-6,
        target=0.25,
    )
    positions = jnp.array([[0.25, 0.25], [1.25, 1.25]], dtype=jnp.float32)

    @jax.jit
    def reward_for_alive(alive):
        signals = {
            "agent_names": {"A": ("A:00000", "A:00001")},
            "pos": {"A": positions},
            "alive": {"A": alive},
            "world_dim": 2,
            "world_grid": (2, 2),
            "world_size": (2.0, 2.0),
        }
        reward, _term_rewards = compose_global_reward(
            {"global_spatial_density_deviation": term},
            signals,
            ["A"],
            ["A:00000", "A:00001"],
        )
        return reward

    reward = reward_for_alive(jnp.array([False, False]))

    assert float(reward) == pytest.approx(-0.25, abs=1e-6)


def test_local_density_ratio_matches_smoothed_ab_fraction():
    agent_names = ("A:00000", "B:00000")
    signals = {
        "agent_names": {"A": ("A:00000",), "B": ("B:00000",)},
        "pos": {
            "A": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
            "B": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
        },
        "alive": {"A": jnp.array([True]), "B": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True]), "B": jnp.array([True])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B"],
        numerator_types=["A"],
        denominator_types=["A", "B"],
        include_self=True,
        radius=1e-6,
        target=0.5,
        permissivity=0.1,
    )

    rewards, _term_rewards = compose_rewards(
        {"local_density_ratio": term},
        signals,
        ["A", "B"],
        list(agent_names),
    )

    assert float(rewards["A:00000"]) == pytest.approx(1.0, rel=1e-3, abs=1e-3)
    assert float(rewards["B:00000"]) == pytest.approx(1.0, rel=1e-3, abs=1e-3)


def test_local_density_ratio_can_reward_c_without_counting_c_in_ratio():
    agent_names = ("C:00000",)
    signals = {
        "agent_names": {"A": ("A:00000",), "B": ("B:00000",), "C": ("C:00000",)},
        "pos": {
            "A": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
            "B": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
            "C": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
        },
        "alive": {"A": jnp.array([True]), "B": jnp.array([True]), "C": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True]), "B": jnp.array([True]), "C": jnp.array([True])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term = RewardsTermCfg(
        weight=2.0,
        scope="individual",
        types=["C"],
        numerator_types=["A"],
        denominator_types=["A", "B"],
        include_self=True,
        radius=1e-6,
        target=0.5,
        permissivity=0.1,
    )

    rewards, _term_rewards = compose_rewards(
        {"local_density_ratio": term},
        signals,
        ["A", "B", "C"],
        list(agent_names),
    )

    assert float(rewards["C:00000"]) == pytest.approx(2.0, rel=1e-3, abs=1e-3)


def test_global_local_density_ratio_matches_mean_alive_local_ratio_rewards():
    agent_names = ("A:00000", "B:00000", "C:00000")
    signals = {
        "agent_names": {"A": ("A:00000",), "B": ("B:00000",), "C": ("C:00000",)},
        "pos": {
            "A": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
            "B": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
            "C": jnp.array([[0.5, 0.5]], dtype=jnp.float32),
        },
        "alive": {"A": jnp.array([True]), "B": jnp.array([True]), "C": jnp.array([True])},
        "alive_prev": {"A": jnp.array([True]), "B": jnp.array([True]), "C": jnp.array([True])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    local_term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "C"],
        numerator_types=["A"],
        denominator_types=["A", "B"],
        include_self=True,
        radius=1e-6,
        target=0.5,
        permissivity=0.1,
    )
    global_term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A", "C"],
        numerator_types=["A"],
        denominator_types=["A", "B"],
        include_self=True,
        radius=1e-6,
        target=0.5,
        permissivity=0.1,
    )

    local_rewards, _term_rewards = compose_rewards(
        {"local_density_ratio": local_term},
        signals,
        ["A", "B", "C"],
        list(agent_names),
    )
    global_reward, _term_rewards = compose_global_reward(
        {"global_local_density_ratio": global_term},
        signals,
        ["A", "B", "C"],
        list(agent_names),
    )

    expected = (local_rewards["A:00000"] + local_rewards["C:00000"]) / 2.0
    assert float(global_reward) == pytest.approx(float(expected), rel=1e-6, abs=1e-6)


def test_global_proximity_averages_alive_actor_proximity_to_target():
    signals = {
        "agent_names": {"NC": ("NC:00000", "NC:00001"), "target": ("target:00000",)},
        "pos": {
            "NC": jnp.array([[0.0, 0.0], [10.0, 0.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([True, True]),
            "target": jnp.array([True]),
        },
    }
    term = RewardsTermCfg(
        weight=2.0,
        scope="global",
        types=["NC"],
        target_type="target",
        radius=1.0,
    )

    reward, term_rewards = compose_global_reward(
        {"global_proximity": term},
        signals,
        ["NC", "target"],
        [],
    )

    expected = 2.0 * (1.0 + jnp.exp(jnp.asarray(-10.0, dtype=jnp.float32))) / 2.0
    assert float(reward) == pytest.approx(float(expected), rel=1e-6)
    assert float(term_rewards["global_proximity"]) == pytest.approx(float(expected), rel=1e-6)


def test_individual_proximity_can_use_periodic_world_distance():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["NC"],
        target_type="target",
        radius=2.0,
        periodic=True,
    )
    signals = {
        "agent_names": {"NC": ("NC:00000",), "target": ("target:00000",)},
        "pos": {
            "NC": jnp.array([[31.0, 31.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([True]),
            "target": jnp.array([True]),
        },
        "world_size": (32.0, 32.0),
    }

    rewards, term_rewards = compose_rewards(
        {"proximity": term},
        signals,
        ["NC", "target"],
        ["NC:00000"],
    )

    expected = jnp.exp(-jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float32)) / jnp.asarray(2.0, dtype=jnp.float32))
    assert float(rewards["NC:00000"]) == pytest.approx(float(expected), rel=1e-6)
    assert float(term_rewards["proximity"]["NC:00000"]) == pytest.approx(float(expected), rel=1e-6)


def test_homotypic_aggregation_rewards_same_type_closeness_and_heterotypic_separation():
    term = RewardsTermCfg(
        weight=2.0,
        scope="individual",
        types=["A", "B"],
        radius=2.0,
        heterotypic_weight=0.5,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0], [6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, True]),
        },
    }
    agents = signals["agent_names"]["A"] + signals["agent_names"]["B"]

    rewards, term_rewards = compose_rewards({"homotypic_aggregation": term}, signals, ["A", "B"], agents)

    a0_same = jnp.exp(jnp.asarray(-1.0 / 2.0, dtype=jnp.float32))
    a0_diff = 0.5 * (
        jnp.exp(jnp.asarray(-5.0 / 2.0, dtype=jnp.float32))
        + jnp.exp(jnp.asarray(-6.0 / 2.0, dtype=jnp.float32))
    )
    expected_a0 = 2.0 * (a0_same - 0.5 * a0_diff)
    assert float(rewards["A:00000"]) == pytest.approx(float(expected_a0), rel=1e-6)
    assert float(term_rewards["homotypic_aggregation"]["A:00000"]) == pytest.approx(float(expected_a0), rel=1e-6)
    assert rewards["A:00000"] > 0.0
    assert rewards["B:00001"] > 0.0


def test_homotypic_aggregation_treats_contact_distance_as_zero_when_cell_radius_available():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B"],
        radius=2.0,
        heterotypic_weight=0.0,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0], [0.75, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0], [6.5, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, True]),
        },
        "cell_radius": {
            "A": jnp.array([0.5, 0.5], dtype=jnp.float32),
            "B": jnp.array([0.5, 0.5], dtype=jnp.float32),
        },
    }
    agents = signals["agent_names"]["A"] + signals["agent_names"]["B"]

    rewards, term_rewards = compose_rewards({"homotypic_aggregation": term}, signals, ["A", "B"], agents)

    assert float(rewards["A:00000"]) == pytest.approx(1.0, rel=1e-6)
    assert float(term_rewards["homotypic_aggregation"]["A:00000"]) == pytest.approx(1.0, rel=1e-6)


def test_homotypic_aggregation_uses_excess_distance_beyond_contact_dead_zone():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B"],
        radius=2.0,
        heterotypic_weight=0.0,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0], [1.5, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0], [6.5, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, True]),
        },
        "cell_radius": {
            "A": jnp.array([0.5, 0.5], dtype=jnp.float32),
            "B": jnp.array([0.5, 0.5], dtype=jnp.float32),
        },
    }
    agents = signals["agent_names"]["A"] + signals["agent_names"]["B"]

    rewards, _term_rewards = compose_rewards({"homotypic_aggregation": term}, signals, ["A", "B"], agents)

    expected = jnp.exp(jnp.asarray(-0.5 / 2.0, dtype=jnp.float32))
    assert float(rewards["A:00000"]) == pytest.approx(float(expected), rel=1e-6)


def test_homotypic_aggregation_scores_sorted_layout_above_mixed_layout():
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A", "B"], radius=2.0)
    sorted_signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0], [6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, True]),
        },
    }
    mixed_signals = {
        **sorted_signals,
        "pos": {
            "A": jnp.array([[0.0, 0.0], [5.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[1.0, 0.0], [6.0, 0.0]], dtype=jnp.float32),
        },
    }
    agents = sorted_signals["agent_names"]["A"] + sorted_signals["agent_names"]["B"]

    sorted_rewards, _ = compose_rewards({"homotypic_aggregation": term}, sorted_signals, ["A", "B"], agents)
    mixed_rewards, _ = compose_rewards({"homotypic_aggregation": term}, mixed_signals, ["A", "B"], agents)
    sorted_total = sum(float(sorted_rewards[agent]) for agent in agents)
    mixed_total = sum(float(mixed_rewards[agent]) for agent in agents)

    assert sorted_total > mixed_total


def test_directional_drift_penalizes_coherent_type_motion_but_not_balanced_motion():
    term = RewardsTermCfg(weight=2.0, scope="individual", types=["A", "B"])
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, True]),
        },
        "vel": {
            "A": jnp.zeros((2, 2), dtype=jnp.float32),
            "B": jnp.zeros((2, 2), dtype=jnp.float32),
        },
        "active_vel": {
            "A": jnp.array([[1.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[1.0, 0.0], [-1.0, 0.0]], dtype=jnp.float32),
        },
    }
    agents = signals["agent_names"]["A"] + signals["agent_names"]["B"]

    rewards, term_rewards = compose_rewards({"directional_drift": term}, signals, ["A", "B"], agents)

    assert float(rewards["A:00000"]) == pytest.approx(-2.0)
    assert float(rewards["A:00001"]) == pytest.approx(-2.0)
    assert float(term_rewards["directional_drift"]["A:00000"]) == pytest.approx(-2.0)
    assert float(rewards["B:00000"]) == pytest.approx(0.0)
    assert float(rewards["B:00001"]) == pytest.approx(0.0)


def test_directional_drift_masks_dead_agents_in_type_mean_and_output():
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, False])},
        "vel": {"A": jnp.zeros((2, 2), dtype=jnp.float32)},
        "active_vel": {"A": jnp.array([[0.5, 0.0], [-0.5, 0.0]], dtype=jnp.float32)},
    }
    agents = signals["agent_names"]["A"]

    rewards, _term_rewards = compose_rewards({"directional_drift": term}, signals, ["A"], agents)

    assert float(rewards["A:00000"]) == pytest.approx(-0.25)
    assert float(rewards["A:00001"]) == pytest.approx(0.0)


def test_global_homotypic_aggregation_matches_alive_mean_of_individual_scores():
    individual_term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B"],
        radius=2.0,
        heterotypic_weight=0.5,
    )
    global_term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A", "B"],
        radius=2.0,
        heterotypic_weight=0.5,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0], [6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, False]),
        },
    }
    agents = signals["agent_names"]["A"] + signals["agent_names"]["B"]

    individual_rewards, _ = compose_rewards(
        {"homotypic_aggregation": individual_term},
        signals,
        ["A", "B"],
        agents,
    )
    global_reward, global_term_rewards = compose_global_reward(
        {"global_homotypic_aggregation": global_term},
        signals,
        ["A", "B"],
        agents,
    )

    expected = (
        individual_rewards["A:00000"]
        + individual_rewards["A:00001"]
        + individual_rewards["B:00000"]
    ) / 3.0
    assert float(global_reward) == pytest.approx(float(expected), rel=1e-6)
    assert float(global_term_rewards["global_homotypic_aggregation"]) == pytest.approx(
        float(expected),
        rel=1e-6,
    )


def test_global_homotypic_aggregation_scores_sorted_layout_above_mixed_layout():
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A", "B"], radius=2.0)
    sorted_signals = {
        "agent_names": {
            "A": ["A:00000", "A:00001"],
            "B": ["B:00000", "B:00001"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0], [6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True, True]),
            "B": jnp.array([True, True]),
        },
    }
    mixed_signals = {
        **sorted_signals,
        "pos": {
            "A": jnp.array([[0.0, 0.0], [5.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[1.0, 0.0], [6.0, 0.0]], dtype=jnp.float32),
        },
    }

    sorted_reward, _ = compose_global_reward(
        {"global_homotypic_aggregation": term},
        sorted_signals,
        ["A", "B"],
        [],
    )
    mixed_reward, _ = compose_global_reward(
        {"global_homotypic_aggregation": term},
        mixed_signals,
        ["A", "B"],
        [],
    )

    assert sorted_reward > mixed_reward


def test_paired_aggregation_rewards_compatible_pairs_and_incompatible_separation():
    term = RewardsTermCfg(
        weight=2.0,
        scope="individual",
        types=["A", "B", "C", "D"],
        compatible_pairs=[["A", "C"], ["B", "D"]],
        same_radius=2.0,
        different_radius=2.0,
        heterotypic_weight=0.5,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000"],
            "C": ["C:00000"],
            "D": ["D:00000"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0]], dtype=jnp.float32),
            "D": jnp.array([[6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
            "C": jnp.array([True]),
            "D": jnp.array([True]),
        },
    }
    agents = (
        signals["agent_names"]["A"]
        + signals["agent_names"]["B"]
        + signals["agent_names"]["C"]
        + signals["agent_names"]["D"]
    )

    rewards, term_rewards = compose_rewards(
        {"paired_aggregation": term},
        signals,
        ["A", "B", "C", "D"],
        agents,
    )

    a_positive = jnp.exp(jnp.asarray(-1.0 / 2.0, dtype=jnp.float32))
    a_negative = 0.5 * (
        jnp.exp(jnp.asarray(-5.0 / 2.0, dtype=jnp.float32))
        + jnp.exp(jnp.asarray(-6.0 / 2.0, dtype=jnp.float32))
    )
    expected_a = 2.0 * (a_positive - 0.5 * a_negative)
    assert float(rewards["A:00000"]) == pytest.approx(float(expected_a), rel=1e-6)
    assert float(term_rewards["paired_aggregation"]["A:00000"]) == pytest.approx(float(expected_a), rel=1e-6)
    assert rewards["A:00000"] > 0.0
    assert rewards["B:00000"] > 0.0


def test_paired_aggregation_allows_unpaired_distractor_as_incompatible_type():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B", "C"],
        compatible_pairs=[["A", "B"]],
        allow_unpaired_types=True,
        same_radius=2.0,
        different_radius=2.0,
        heterotypic_weight=1.0,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000"],
            "C": ["C:00000"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[0.5, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
            "C": jnp.array([True]),
        },
    }
    agents = (
        signals["agent_names"]["A"]
        + signals["agent_names"]["B"]
        + signals["agent_names"]["C"]
    )

    rewards, _ = compose_rewards(
        {"paired_aggregation": term},
        signals,
        ["A", "B", "C"],
        agents,
    )

    positive_a = jnp.exp(jnp.asarray(-1.0 / 2.0, dtype=jnp.float32))
    negative_a = jnp.exp(jnp.asarray(-0.5 / 2.0, dtype=jnp.float32))
    expected_a = positive_a - negative_a
    expected_c = -negative_a
    assert float(rewards["A:00000"]) == pytest.approx(float(expected_a), rel=1e-6)
    assert float(rewards["C:00000"]) == pytest.approx(float(expected_c), rel=1e-6)
    assert rewards["C:00000"] < 0.0


def test_paired_aggregation_applies_heterotypic_weight_schedule():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B", "C", "D"],
        compatible_pairs=[["A", "C"], ["B", "D"]],
        same_radius=2.0,
        different_radius=2.0,
        heterotypic_weight=0.5,
        heterotypic_weight_schedule={
            "enabled": True,
            "kind": "linear",
            "start": 0.0,
            "end": 0.5,
            "steps": 10,
        },
    )
    signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000"],
            "C": ["C:00000"],
            "D": ["D:00000"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0]], dtype=jnp.float32),
            "D": jnp.array([[6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
            "C": jnp.array([True]),
            "D": jnp.array([True]),
        },
    }
    agents = (
        signals["agent_names"]["A"]
        + signals["agent_names"]["B"]
        + signals["agent_names"]["C"]
        + signals["agent_names"]["D"]
    )

    rewards_start, _ = compose_rewards(
        {"paired_aggregation": term},
        signals,
        ["A", "B", "C", "D"],
        agents,
        schedule_step_idx=jnp.array(0, dtype=jnp.int32),
    )
    rewards_mid, _ = compose_rewards(
        {"paired_aggregation": term},
        signals,
        ["A", "B", "C", "D"],
        agents,
        schedule_step_idx=jnp.array(5, dtype=jnp.int32),
    )
    rewards_end, _ = compose_rewards(
        {"paired_aggregation": term},
        signals,
        ["A", "B", "C", "D"],
        agents,
        schedule_step_idx=jnp.array(10, dtype=jnp.int32),
    )

    positive = jnp.exp(jnp.asarray(-1.0 / 2.0, dtype=jnp.float32))
    negative = 0.5 * (
        jnp.exp(jnp.asarray(-5.0 / 2.0, dtype=jnp.float32))
        + jnp.exp(jnp.asarray(-6.0 / 2.0, dtype=jnp.float32))
    )
    assert float(rewards_start["A:00000"]) == pytest.approx(float(positive), rel=1e-6)
    assert float(rewards_mid["A:00000"]) == pytest.approx(float(positive - 0.25 * negative), rel=1e-6)
    assert float(rewards_end["A:00000"]) == pytest.approx(float(positive - 0.5 * negative), rel=1e-6)

    def scheduled_a_reward(step):
        rewards, _ = compose_rewards(
            {"paired_aggregation": term},
            signals,
            ["A", "B", "C", "D"],
            agents,
            schedule_step_idx=step,
        )
        return rewards["A:00000"]

    jit_mid = jax.jit(scheduled_a_reward)(jnp.array(5, dtype=jnp.int32))
    assert float(jit_mid) == pytest.approx(float(positive - 0.25 * negative), rel=1e-6)


def test_paired_aggregation_scores_pair_sorted_layout_above_cross_mixed_layout():
    term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B", "C", "D"],
        compatible_pairs=[["A", "C"], ["B", "D"]],
        radius=2.0,
    )
    sorted_signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000"],
            "C": ["C:00000"],
            "D": ["D:00000"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0]], dtype=jnp.float32),
            "D": jnp.array([[6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
            "C": jnp.array([True]),
            "D": jnp.array([True]),
        },
    }
    mixed_signals = {
        **sorted_signals,
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[5.0, 0.0]], dtype=jnp.float32),
            "D": jnp.array([[6.0, 0.0]], dtype=jnp.float32),
        },
    }
    agents = (
        sorted_signals["agent_names"]["A"]
        + sorted_signals["agent_names"]["B"]
        + sorted_signals["agent_names"]["C"]
        + sorted_signals["agent_names"]["D"]
    )

    sorted_rewards, _ = compose_rewards(
        {"paired_aggregation": term},
        sorted_signals,
        ["A", "B", "C", "D"],
        agents,
    )
    mixed_rewards, _ = compose_rewards(
        {"paired_aggregation": term},
        mixed_signals,
        ["A", "B", "C", "D"],
        agents,
    )

    assert sum(float(sorted_rewards[agent]) for agent in agents) > sum(
        float(mixed_rewards[agent]) for agent in agents
    )


def test_global_paired_aggregation_matches_alive_mean_of_individual_scores():
    individual_term = RewardsTermCfg(
        weight=1.0,
        scope="individual",
        types=["A", "B", "C", "D"],
        compatible_pairs=[["A", "C"], ["B", "D"]],
        radius=2.0,
        heterotypic_weight=0.5,
    )
    global_term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A", "B", "C", "D"],
        compatible_pairs=[["A", "C"], ["B", "D"]],
        radius=2.0,
        heterotypic_weight=0.5,
    )
    signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000"],
            "C": ["C:00000"],
            "D": ["D:00000"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0]], dtype=jnp.float32),
            "D": jnp.array([[6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
            "C": jnp.array([True]),
            "D": jnp.array([False]),
        },
    }
    agents = (
        signals["agent_names"]["A"]
        + signals["agent_names"]["B"]
        + signals["agent_names"]["C"]
        + signals["agent_names"]["D"]
    )

    individual_rewards, _ = compose_rewards(
        {"paired_aggregation": individual_term},
        signals,
        ["A", "B", "C", "D"],
        agents,
    )
    global_reward, global_term_rewards = compose_global_reward(
        {"global_paired_aggregation": global_term},
        signals,
        ["A", "B", "C", "D"],
        agents,
    )

    expected = (
        individual_rewards["A:00000"]
        + individual_rewards["B:00000"]
        + individual_rewards["C:00000"]
    ) / 3.0
    assert float(global_reward) == pytest.approx(float(expected), rel=1e-6)
    assert float(global_term_rewards["global_paired_aggregation"]) == pytest.approx(
        float(expected),
        rel=1e-6,
    )


def test_global_paired_aggregation_applies_heterotypic_weight_schedule():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A", "B", "C", "D"],
        compatible_pairs=[["A", "C"], ["B", "D"]],
        radius=2.0,
        heterotypic_weight=0.5,
        heterotypic_weight_schedule={
            "enabled": True,
            "kind": "linear",
            "start": 0.0,
            "end": 0.5,
            "steps": 10,
        },
    )
    signals = {
        "agent_names": {
            "A": ["A:00000"],
            "B": ["B:00000"],
            "C": ["C:00000"],
            "D": ["D:00000"],
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "C": jnp.array([[1.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[5.0, 0.0]], dtype=jnp.float32),
            "D": jnp.array([[6.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
            "C": jnp.array([True]),
            "D": jnp.array([True]),
        },
    }

    reward_start, _ = compose_global_reward(
        {"global_paired_aggregation": term},
        signals,
        ["A", "B", "C", "D"],
        [],
        schedule_step_idx=jnp.array(0, dtype=jnp.int32),
    )
    reward_end, _ = compose_global_reward(
        {"global_paired_aggregation": term},
        signals,
        ["A", "B", "C", "D"],
        [],
        schedule_step_idx=jnp.array(10, dtype=jnp.int32),
    )

    assert reward_start > reward_end

    jit_reward_end = jax.jit(
        lambda step: compose_global_reward(
            {"global_paired_aggregation": term},
            signals,
            ["A", "B", "C", "D"],
            [],
            schedule_step_idx=step,
        )[0]
    )(jnp.array(10, dtype=jnp.int32))
    assert float(jit_reward_end) == pytest.approx(float(reward_end), rel=1e-6)


def test_global_proximity_masks_dead_actors_and_targets():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["NC"],
        target_type="target",
        radius=1.0,
    )
    no_actor_signals = {
        "agent_names": {"NC": ("NC:00000",), "target": ("target:00000",)},
        "pos": {
            "NC": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([False]),
            "target": jnp.array([True]),
        },
    }
    no_target_signals = {
        "agent_names": {"NC": ("NC:00000",), "target": ("target:00000",)},
        "pos": {
            "NC": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([True]),
            "target": jnp.array([False]),
        },
    }

    no_actor_reward, _ = compose_global_reward(
        {"global_proximity": term},
        no_actor_signals,
        ["NC", "target"],
        [],
    )
    no_target_reward, _ = compose_global_reward(
        {"global_proximity": term},
        no_target_signals,
        ["NC", "target"],
        [],
    )

    assert float(no_actor_reward) == pytest.approx(0.0)
    assert float(no_target_reward) == pytest.approx(0.0)


def test_global_proximity_can_use_periodic_world_distance():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["NC"],
        target_type="target",
        radius=2.0,
        periodic=True,
    )
    signals = {
        "agent_names": {"NC": ("NC:00000",), "target": ("target:00000",)},
        "pos": {
            "NC": jnp.array([[31.0, 31.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([True]),
            "target": jnp.array([True]),
        },
        "world_size": (32.0, 32.0),
    }

    reward, term_rewards = compose_global_reward(
        {"global_proximity": term},
        signals,
        ["NC", "target"],
        [],
    )

    expected = jnp.exp(-jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float32)) / jnp.asarray(2.0, dtype=jnp.float32))
    assert float(reward) == pytest.approx(float(expected), rel=1e-6)
    assert float(term_rewards["global_proximity"]) == pytest.approx(float(expected), rel=1e-6)


def test_global_fraction_near_target_rewards_pack_arrival_threshold():
    term = RewardsTermCfg(
        weight=3.0,
        scope="global",
        types=["NC"],
        target_type="target",
        radius=1.0,
        target=0.75,
        permissivity=0.05,
    )
    signals_many_near = {
        "agent_names": {
            "NC": ("NC:00000", "NC:00001", "NC:00002", "NC:00003"),
            "target": ("target:00000",),
        },
        "pos": {
            "NC": jnp.array(
                [[0.0, 0.0], [0.5, 0.0], [0.0, 0.75], [10.0, 0.0]],
                dtype=jnp.float32,
            ),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([True, True, True, True]),
            "target": jnp.array([True]),
        },
    }
    signals_few_near = {
        **signals_many_near,
        "pos": {
            "NC": jnp.array(
                [[0.0, 0.0], [10.0, 0.0], [11.0, 0.0], [12.0, 0.0]],
                dtype=jnp.float32,
            ),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
    }

    reward_many, term_rewards = compose_global_reward(
        {"global_fraction_near_target": term},
        signals_many_near,
        ["NC", "target"],
        [],
    )
    reward_few, _ = compose_global_reward(
        {"global_fraction_near_target": term},
        signals_few_near,
        ["NC", "target"],
        [],
    )

    assert float(reward_many) > 1.0
    assert float(reward_few) < 0.1
    assert float(term_rewards["global_fraction_near_target"]) == pytest.approx(float(reward_many))


def test_global_fraction_near_target_can_use_periodic_world_distance():
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["NC"],
        target_type="target",
        radius=2.0,
        target=0.5,
        permissivity=0.05,
        periodic=True,
    )
    signals = {
        "agent_names": {"NC": ("NC:00000", "NC:00001"), "target": ("target:00000",)},
        "pos": {
            "NC": jnp.array([[31.0, 31.0], [16.0, 16.0]], dtype=jnp.float32),
            "target": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "NC": jnp.array([True, True]),
            "target": jnp.array([True]),
        },
        "world_size": (32.0, 32.0),
    }

    reward, _ = compose_global_reward(
        {"global_fraction_near_target": term},
        signals,
        ["NC", "target"],
        [],
    )

    assert float(reward) > 0.45


def test_local_density_source_types_filter_density_contributors():
    signals = {
        "agent_names": {
            "A": ("A:00000",),
            "B": ("B:00000",),
        },
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
        },
        "alive_prev": {
            "A": jnp.array([True]),
            "B": jnp.array([True]),
        },
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term_from_b = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["B"],
        include_self=False,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )
    term_from_a = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=False,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )

    rewards_from_b, _term_rewards = compose_rewards(
        {"local_density": term_from_b},
        signals,
        ["A", "B"],
        ["A:00000"],
    )
    rewards_from_a, _term_rewards = compose_rewards(
        {"local_density": term_from_a},
        signals,
        ["A", "B"],
        ["A:00000"],
    )

    assert float(rewards_from_b["A:00000"]) == pytest.approx(1.0, rel=1e-3, abs=1e-3)
    assert float(rewards_from_b["A:00000"]) > float(rewards_from_a["A:00000"])


def test_local_density_masks_dead_agents():
    signals = {
        "agent_names": {"A": ("A:00000",)},
        "pos": {"A": jnp.array([[0.0, 0.0]], dtype=jnp.float32)},
        "alive": {"A": jnp.array([False])},
        "alive_prev": {"A": jnp.array([False])},
        "world_dim": 2,
        "world_grid": (4, 4),
        "world_size": (4.0, 4.0),
    }
    term = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=True,
        radius=1e-6,
        target=1.0,
        permissivity=0.1,
    )

    rewards, _term_rewards = compose_rewards(
        {"local_density": term},
        signals,
        ["A"],
        ["A:00000"],
    )

    assert float(rewards["A:00000"]) == pytest.approx(0.0)


def test_local_density_jit_compatible():
    term = RewardsTermCfg(
        weight=1.0,
        types=["A"],
        scope="individual",
        source_types=["A"],
        include_self=False,
        radius=2.0,
        target=0.1,
        permissivity=0.1,
    )
    agents = ("A:00000", "A:00001")
    base_signals = {
        "agent_names": {"A": agents},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        "world_dim": 2,
        "world_grid": (24, 24),
        "world_size": (24.0, 24.0),
    }

    @jax.jit
    def _compute_rewards(pos):
        signals = dict(base_signals)
        signals["pos"] = {"A": pos}
        rewards, _term_rewards = compose_rewards(
            {"local_density": term},
            signals,
            ["A"],
            list(agents),
        )
        return jnp.stack([rewards[agent] for agent in agents])

    out = _compute_rewards(jnp.array([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float32))
    assert out.shape == (2,)
    assert jnp.all(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# proliferation_rate reward tests
# ---------------------------------------------------------------------------

def _proliferation_rate_signals(
    birth_parent_A,
    alive_A,
    birth_parent_B=None,
    alive_B=None,
    alive_prev_A=None,
    alive_prev_B=None,
):
    sig = {
        "agent_names": {"A": [f"A:{i:05d}" for i in range(len(alive_A))]},
        "alive": {"A": jnp.array(alive_A, dtype=jnp.bool_)},
        "birth_parent": {"A": jnp.array(birth_parent_A, dtype=jnp.bool_)},
    }
    if alive_prev_A is not None:
        sig["alive_prev"] = {"A": jnp.array(alive_prev_A, dtype=jnp.bool_)}
    if alive_B is not None:
        sig["agent_names"]["B"] = [f"B:{i:05d}" for i in range(len(alive_B))]
        sig["alive"]["B"] = jnp.array(alive_B, dtype=jnp.bool_)
        sig["birth_parent"]["B"] = jnp.array(birth_parent_B, dtype=jnp.bool_)
        if alive_prev_B is not None:
            if "alive_prev" not in sig:
                sig["alive_prev"] = {}
            sig["alive_prev"]["B"] = jnp.array(alive_prev_B, dtype=jnp.bool_)
    return sig


def _death_rate_signals(
    death_A,
    alive_A,
    death_B=None,
    alive_B=None,
    alive_prev_A=None,
    alive_prev_B=None,
):
    sig = {
        "agent_names": {"A": [f"A:{i:05d}" for i in range(len(alive_A))]},
        "alive": {"A": jnp.array(alive_A, dtype=jnp.bool_)},
        "death_by_type": {"A": jnp.array(death_A, dtype=jnp.bool_)},
    }
    if alive_prev_A is not None:
        sig["alive_prev"] = {"A": jnp.array(alive_prev_A, dtype=jnp.bool_)}
    if alive_B is not None:
        sig["agent_names"]["B"] = [f"B:{i:05d}" for i in range(len(alive_B))]
        sig["alive"]["B"] = jnp.array(alive_B, dtype=jnp.bool_)
        sig["death_by_type"]["B"] = jnp.array(death_B, dtype=jnp.bool_)
        if alive_prev_B is not None:
            if "alive_prev" not in sig:
                sig["alive_prev"] = {}
            sig["alive_prev"]["B"] = jnp.array(alive_prev_B, dtype=jnp.bool_)
    return sig


def test_agent_proliferation_rate_basic():
    """Each alive agent gets weight * (1 proliferator / 3 alive)."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False, False],
        alive_A=[True, True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A"], agents)
    expected = 1.0 / 3.0
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(expected)


def test_agent_proliferation_rate_uses_alive_prev_parent_population():
    """Parents alive during the step share the reward even if one dies by the end."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False],
        alive_A=[False, True],
        alive_prev_A=[True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A"], agents)
    assert float(rewards["A:00000"]) == pytest.approx(0.5)
    assert float(rewards["A:00001"]) == pytest.approx(0.5)


def test_agent_proliferation_rate_newborns_do_not_dilute_denominator():
    """Newborns present only in post-step alive are excluded from the parent denominator."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False, False],
        alive_A=[True, True, True],
        alive_prev_A=[True, True, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A"], agents)
    assert float(rewards["A:00000"]) == pytest.approx(0.5)
    assert float(rewards["A:00001"]) == pytest.approx(0.5)
    assert float(rewards["A:00002"]) == pytest.approx(0.0)


def test_agent_proliferation_rate_no_parent_population_returns_zero():
    """When no parent agents were alive during the step the reward is 0."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[False, False],
        alive_A=[True, True],
        alive_prev_A=[False, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A"], agents)
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(0.0)


def test_agent_proliferation_rate_weight_scales():
    """Weight multiplier is applied correctly."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False],
        alive_A=[True, True],
    )
    term = RewardsTermCfg(weight=2.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A"], agents)
    expected = 2.0 * 0.5
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(expected)


def test_agent_proliferation_rate_multi_type():
    """Ratio pools across all selected types."""
    # 1 of 4 parent agents proliferated
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False],
        alive_A=[True, True],
        birth_parent_B=[False, False],
        alive_B=[True, True],
        alive_prev_A=[True, True],
        alive_prev_B=[True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A", "B"])
    agents_A = signals["agent_names"]["A"]
    agents_B = signals["agent_names"]["B"]
    all_agents = agents_A + agents_B
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A", "B"], all_agents)
    expected = 1.0 / 4.0
    for agent in all_agents:
        assert float(rewards[agent]) == pytest.approx(expected)


def test_agent_proliferation_rate_missing_birth_parent_signal():
    """When birth_parent signal is absent the rate is 0."""
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
        # no "birth_parent" key
    }
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"proliferation_rate": term}, signals, ["A"], agents)
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(0.0)


def test_global_proliferation_rate_basic():
    """Global term returns (proliferators / parent_population) * weight."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False, False],
        alive_A=[True, True, True],
        alive_prev_A=[True, True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"proliferation_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(1.0 / 3.0)


def test_global_proliferation_rate_weight():
    """Global term weight is applied."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, True],
        alive_A=[True, True],
        alive_prev_A=[True, True],
    )
    term = RewardsTermCfg(weight=-0.1, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"proliferation_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(-0.1)


def test_global_proliferation_rate_no_parent_population_returns_zero():
    """Global term returns 0 when no parent agents were alive during the step."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[False, False],
        alive_A=[True, True],
        alive_prev_A=[False, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"proliferation_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(0.0)


def test_global_proliferation_rate_multi_type():
    """Global term pools proliferators across types."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False],
        alive_A=[True, True],
        birth_parent_B=[False, False],
        alive_B=[True, True],
        alive_prev_A=[True, True],
        alive_prev_B=[True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A", "B"])
    reward, _ = compose_global_reward(
        {"proliferation_rate": term}, signals, ["A", "B"], []
    )
    assert float(reward) == pytest.approx(0.25)


def test_global_proliferation_rate_newborns_do_not_dilute_denominator():
    """Global term excludes newborn-only agents from the denominator."""
    signals = _proliferation_rate_signals(
        birth_parent_A=[True, False, False],
        alive_A=[True, True, True],
        alive_prev_A=[True, True, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"proliferation_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# death_rate reward tests
# ---------------------------------------------------------------------------

def test_agent_death_rate_basic():
    """Each parent agent gets weight * (1 death / 3 alive)."""
    signals = _death_rate_signals(
        death_A=[True, False, False],
        alive_A=[False, True, True],
        alive_prev_A=[True, True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A"], agents)
    expected = 1.0 / 3.0
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(expected)


def test_agent_death_rate_uses_alive_prev_parent_population():
    """Parents alive during the step share the reward even if one dies by the end."""
    signals = _death_rate_signals(
        death_A=[True, False],
        alive_A=[False, True],
        alive_prev_A=[True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A"], agents)
    assert float(rewards["A:00000"]) == pytest.approx(0.5)
    assert float(rewards["A:00001"]) == pytest.approx(0.5)


def test_agent_death_rate_newborns_do_not_dilute_denominator():
    """Newborns present only in post-step alive are excluded from the parent denominator."""
    signals = _death_rate_signals(
        death_A=[True, False, False],
        alive_A=[False, True, True],
        alive_prev_A=[True, True, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A"], agents)
    assert float(rewards["A:00000"]) == pytest.approx(0.5)
    assert float(rewards["A:00001"]) == pytest.approx(0.5)
    assert float(rewards["A:00002"]) == pytest.approx(0.0)


def test_agent_death_rate_no_parent_population_returns_zero():
    """When no parent agents were alive during the step the reward is 0."""
    signals = _death_rate_signals(
        death_A=[False, False],
        alive_A=[True, True],
        alive_prev_A=[False, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A"], agents)
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(0.0)


def test_agent_death_rate_weight_scales():
    """Weight multiplier is applied correctly."""
    signals = _death_rate_signals(
        death_A=[True, False],
        alive_A=[False, True],
        alive_prev_A=[True, True],
    )
    term = RewardsTermCfg(weight=2.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A"], agents)
    expected = 2.0 * 0.5
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(expected)


def test_agent_death_rate_multi_type():
    """Ratio pools across all selected types."""
    signals = _death_rate_signals(
        death_A=[True, False],
        alive_A=[False, True],
        death_B=[False, False],
        alive_B=[True, True],
        alive_prev_A=[True, True],
        alive_prev_B=[True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A", "B"])
    agents_A = signals["agent_names"]["A"]
    agents_B = signals["agent_names"]["B"]
    all_agents = agents_A + agents_B
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A", "B"], all_agents)
    expected = 1.0 / 4.0
    for agent in all_agents:
        assert float(rewards[agent]) == pytest.approx(expected)


def test_agent_death_rate_missing_death_signal():
    """When death_by_type signal is absent the rate is 0."""
    signals = {
        "agent_names": {"A": ["A:00000", "A:00001"]},
        "alive": {"A": jnp.array([True, True])},
        "alive_prev": {"A": jnp.array([True, True])},
    }
    term = RewardsTermCfg(weight=1.0, scope="individual", types=["A"])
    agents = signals["agent_names"]["A"]
    rewards, _ = compose_rewards({"death_rate": term}, signals, ["A"], agents)
    for agent in agents:
        assert float(rewards[agent]) == pytest.approx(0.0)


def test_global_death_rate_basic():
    """Global term returns (deaths / parent_population) * weight."""
    signals = _death_rate_signals(
        death_A=[True, False, False],
        alive_A=[False, True, True],
        alive_prev_A=[True, True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"death_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(1.0 / 3.0)


def test_global_death_rate_weight():
    """Global term weight is applied."""
    signals = _death_rate_signals(
        death_A=[True, True],
        alive_A=[False, False],
        alive_prev_A=[True, True],
    )
    term = RewardsTermCfg(weight=-0.1, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"death_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(-0.1)


def test_global_death_rate_no_parent_population_returns_zero():
    """Global term returns 0 when no parent agents were alive during the step."""
    signals = _death_rate_signals(
        death_A=[False, False],
        alive_A=[True, True],
        alive_prev_A=[False, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"death_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(0.0)


def test_global_death_rate_multi_type():
    """Global term pools deaths across types."""
    signals = _death_rate_signals(
        death_A=[True, False],
        alive_A=[False, True],
        death_B=[False, False],
        alive_B=[True, True],
        alive_prev_A=[True, True],
        alive_prev_B=[True, True],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A", "B"])
    reward, _ = compose_global_reward(
        {"death_rate": term}, signals, ["A", "B"], []
    )
    assert float(reward) == pytest.approx(0.25)


def test_global_death_rate_newborns_do_not_dilute_denominator():
    """Global term excludes newborn-only agents from the denominator."""
    signals = _death_rate_signals(
        death_A=[True, False, False],
        alive_A=[False, True, True],
        alive_prev_A=[True, True, False],
    )
    term = RewardsTermCfg(weight=1.0, scope="global", types=["A"])
    reward, _ = compose_global_reward(
        {"death_rate": term}, signals, ["A"], []
    )
    assert float(reward) == pytest.approx(0.5)


def test_global_endocytosis_overuse_penalizes_max_field_excess():
    signals = {
        "alive": {"A": jnp.array([True, True], dtype=jnp.bool_)},
        "alive_prev": {"A": jnp.array([True, True], dtype=jnp.bool_)},
        "field_names": ("secA", "secB"),
        "endocytosis_rates": {
            "A": jnp.array(
                [
                    [0.20, 0.10],
                    [0.25, 0.05],
                ],
                dtype=jnp.float32,
            )
        },
    }
    term = RewardsTermCfg(weight=2.0, scope="global", types=["A"], threshold=0.4, beta=0.1)

    reward, term_rewards = compose_global_reward({"endocytosis_overuse": term}, signals, ["A"], [])

    excess = jnp.asarray(0.45 - 0.4, dtype=jnp.float32)
    penalty = jnp.asarray(0.1, dtype=jnp.float32) * (
        jax.nn.softplus(excess / jnp.asarray(0.1, dtype=jnp.float32))
        - jnp.log(jnp.asarray(2.0, dtype=jnp.float32))
    )
    expected = -2.0 * penalty

    assert float(reward) == pytest.approx(float(expected))
    assert float(term_rewards["endocytosis_overuse"]) == pytest.approx(float(expected))


def test_global_endocytosis_overuse_can_target_specific_field():
    signals = {
        "alive": {"A": jnp.array([True, True], dtype=jnp.bool_)},
        "alive_prev": {"A": jnp.array([True, False], dtype=jnp.bool_)},
        "field_names": ("secA", "secB"),
        "endocytosis_rates": {
            "A": jnp.array(
                [
                    [0.20, 0.10],
                    [0.25, 0.30],
                ],
                dtype=jnp.float32,
            )
        },
    }
    term = RewardsTermCfg(
        weight=1.0,
        scope="global",
        types=["A"],
        field="secB",
        threshold=0.15,
        beta=0.05,
    )

    reward, _ = compose_global_reward({"endocytosis_overuse": term}, signals, ["A"], [])

    assert float(reward) == pytest.approx(0.0)
