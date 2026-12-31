# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import jax.numpy as jnp
import pytest
from types import SimpleNamespace

from biomarl.rewards.compose import (
    compose_global_reward,
    compose_reward_packs,
    compose_rewards,
)
from biomarl.config.schemas import RewardsTermCfg


def _base_signals():
    signals = {
        "agent_names": {"A": ["A:0"], "B": ["B:0", "B:1"]},
        "pos": {
            "A": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            "B": jnp.array([[0.0, 0.0], [5.0, 0.0]], dtype=jnp.float32),
        },
        "vel": {
            "A": jnp.zeros((1, 2), dtype=jnp.float32),
            "B": jnp.zeros((2, 2), dtype=jnp.float32),
        },
        "grad": {
            "A": jnp.zeros((1, 2), dtype=jnp.float32),
            "B": jnp.zeros((2, 2), dtype=jnp.float32),
        },
        "contact_count": {
            "A": jnp.zeros((1,), dtype=jnp.float32),
            "B": jnp.zeros((2,), dtype=jnp.float32),
        },
        "alive": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
        "alive_prev": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
        "initial_alive": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
        "birth_parent": {
            "A": jnp.zeros((1,), dtype=jnp.float32),
            "B": jnp.zeros((2,), dtype=jnp.float32),
        },
        "self_destruct": {
            "A": jnp.zeros((1,), dtype=jnp.float32),
            "B": jnp.zeros((2,), dtype=jnp.float32),
        },
        "biochem": {
            "A": SimpleNamespace(
                surf=jnp.zeros((1, 0), dtype=jnp.float32),
                sec=jnp.zeros((1, 0), dtype=jnp.float32),
                rec=jnp.zeros((1, 0), dtype=jnp.float32),
            ),
            "B": SimpleNamespace(
                surf=jnp.zeros((2, 0), dtype=jnp.float32),
                sec=jnp.zeros((2, 0), dtype=jnp.float32),
                rec=jnp.zeros((2, 0), dtype=jnp.float32),
            ),
        },
        "field_efflux": {
            "A": jnp.zeros((1, 0), dtype=jnp.float32),
            "B": jnp.zeros((2, 0), dtype=jnp.float32),
        },
        "field_values": {
            "A": jnp.zeros((1, 0), dtype=jnp.float32),
            "B": jnp.zeros((2, 0), dtype=jnp.float32),
        },
        "production_rates": {
            "A": jnp.zeros((1,), dtype=jnp.float32),
            "B": jnp.zeros((2,), dtype=jnp.float32),
        },
        "secreted_production_rates": {
            "A": jnp.zeros((1, 0), dtype=jnp.float32),
            "B": jnp.zeros((2, 0), dtype=jnp.float32),
        },
        "field_names": (),
        "surface_names": {"A": (), "B": ()},
        "secreted_names": {"A": (), "B": ()},
        "receptor_names": {"A": (), "B": ()},
    }
    return signals


def test_secreted_production_target_selects_post_machinery_channels():
    terms = {
        "secreted_production_target": RewardsTermCfg(
            weight=2.0,
            species=["sec_red", "sec_green", "sec_blue"],
            target=8.0,
            types=["A"],
            scope="individual",
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1", "A:2"]
    signals["alive_prev"]["A"] = jnp.array([1, 1, 0], dtype=bool)
    signals["secreted_names"]["A"] = (
        "secA",
        "sec_red",
        "sec_green",
        "sec_blue",
    )
    signals["secreted_production_rates"]["A"] = jnp.asarray(
        [
            [100.0, 4.0, 2.0, 0.0],
            [100.0, 8.0, 8.0, 8.0],
            [100.0, 8.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )

    rewards, term_rewards = compose_rewards(
        terms,
        signals,
        ["A"],
        signals["agent_names"]["A"],
    )

    assert float(rewards["A:0"]) == pytest.approx(1.5)
    assert float(rewards["A:1"]) == pytest.approx(2.0)
    assert float(rewards["A:2"]) == pytest.approx(0.0)
    assert float(term_rewards["secreted_production_target"]["A:0"]) == pytest.approx(
        1.5
    )


def test_proximity_rewards_nearby_agents_more():
    terms = {
        "proximity": RewardsTermCfg(
            weight=1.0,
            target_type="A",
            radius=2.0,
            types=["B"],
            scope="individual",
        )
    }
    signals = _base_signals()
    rewards, _term_rewards = compose_rewards(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])

    near_reward = float(rewards["B:0"])
    far_reward = float(rewards["B:1"])

    assert near_reward > far_reward
    assert near_reward == pytest.approx(1.0, rel=1e-6)
    assert far_reward == pytest.approx(float(np.exp(-2.5)), rel=1e-6)
    assert np.isclose(float(rewards["A:0"]), 0.0)


def test_compose_reward_packs_matches_public_agent_dictionaries():
    terms = {
        "energy": RewardsTermCfg(weight=0.25, types=["A", "B"], scope="individual"),
        "proximity": RewardsTermCfg(
            weight=1.0,
            target_type="A",
            radius=2.0,
            types=["B"],
            scope="individual",
        ),
    }
    signals = _base_signals()
    signals["vel"]["B"] = jnp.array(
        [[2.0, 0.0], [0.0, 3.0]],
        dtype=jnp.float32,
    )
    agent_order = ["A:0", "B:0", "B:1"]

    rewards, term_rewards = compose_rewards(
        terms,
        signals,
        ["A", "B"],
        agent_order,
    )
    reward_packs, term_packs = compose_reward_packs(
        terms,
        signals,
        ["A", "B"],
    )

    for type_name in ("A", "B"):
        names = signals["agent_names"][type_name]
        expected_rewards = np.asarray([rewards[name] for name in names])
        expected_terms = np.asarray(
            [
                [term_rewards[term_name][name] for term_name in sorted(terms)]
                for name in names
            ]
        )
        np.testing.assert_allclose(np.asarray(reward_packs[type_name]), expected_rewards)
        np.testing.assert_allclose(np.asarray(term_packs[type_name]), expected_terms)


def test_expression_target_term_matches_formula():
    terms = {
        "expression_target": RewardsTermCfg(
            weight=2.0,
            species="ligA",
            target=0.5,
            sensitivity=0.25,
            types=["A"],
            scope="individual",
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1"]
    signals["pos"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 0], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 0], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 0], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.array([[0.5], [0.0]], dtype=jnp.float32),
        sec=jnp.zeros((2, 0), dtype=jnp.float32),
        rec=jnp.zeros((2, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((2, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((2, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["surface_names"]["A"] = ("ligA",)

    rewards, _term_rewards = compose_rewards(terms, signals, ["A"], ["A:0", "A:1"])

    assert np.isclose(float(rewards["A:0"]), 2.0)
    assert np.isclose(float(rewards["A:1"]), 0.0)


def test_compose_rewards_requires_explicit_scope():
    terms = {"energy": RewardsTermCfg(weight=1.0, types=["B"])}
    signals = _base_signals()

    with pytest.raises(ValueError, match="reward term 'energy' scope must be provided"):
        compose_rewards(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])


def test_global_expression_target_term_averages_alive_receptor_rewards():
    terms = {
        "expression_target": RewardsTermCfg(
            weight=2.0,
            species="recA",
            species_group="receptor",
            target=0.5,
            sensitivity=0.25,
            types=["A"],
            scope="global",
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1", "A:2"]
    signals["pos"]["A"] = jnp.zeros((3, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((3, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((3, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 1, 0], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 1, 0], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 1, 0], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((3, 0), dtype=jnp.float32),
        sec=jnp.zeros((3, 0), dtype=jnp.float32),
        rec=jnp.array([[0.5], [0.75], [0.0]], dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((3, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((3, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["receptor_names"]["A"] = ("recA",)

    reward, term_rewards = compose_global_reward(terms, signals, ["A"], ["A:0", "A:1", "A:2"])

    expected = (2.0 + (2.0 * np.exp(-1.0))) / 2.0
    assert np.isclose(float(reward), expected)
    assert np.isclose(float(term_rewards["expression_target"]), expected)


def test_global_energy_averages_alive_movement_costs():
    terms = {
        "energy": RewardsTermCfg(weight=0.5, types=["B"], scope="global")
    }
    signals = _base_signals()
    signals["vel"]["B"] = jnp.array([[2.0, 0.0], [0.0, 3.0]], dtype=jnp.float32)
    signals["alive"]["B"] = jnp.array([1, 0], dtype=bool)
    signals["alive_prev"]["B"] = jnp.array([1, 0], dtype=bool)

    reward, term_rewards = compose_global_reward(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])

    expected = 0.5 * -4.0
    assert np.isclose(float(reward), expected)
    assert np.isclose(float(term_rewards["energy"]), expected)


def test_global_energy_prefers_active_velocity_over_net_velocity():
    terms = {
        "energy": RewardsTermCfg(weight=0.5, types=["B"], scope="global")
    }
    signals = _base_signals()
    signals["vel"]["B"] = jnp.array([[9.0, 0.0], [0.0, 9.0]], dtype=jnp.float32)
    signals["active_vel"] = {
        "B": jnp.array([[2.0, 0.0], [0.0, 3.0]], dtype=jnp.float32)
    }
    signals["alive"]["B"] = jnp.array([1, 0], dtype=bool)
    signals["alive_prev"]["B"] = jnp.array([1, 0], dtype=bool)

    reward, term_rewards = compose_global_reward(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])

    expected = 0.5 * -4.0
    assert np.isclose(float(reward), expected)
    assert np.isclose(float(term_rewards["energy"]), expected)


def test_elimination_fraction_scales_with_target_deaths():
    terms = {
        "elimination_fraction": RewardsTermCfg(weight=1.0, target_type="A", types=["B"], scope="global")
    }
    signals = _base_signals()
    # One of three targets survives -> fraction = (3 - 2) / 3 = 1/3
    signals["alive"]["A"] = jnp.array([1, 1, 0], dtype=bool)
    signals["alive_prev"]["A"] = signals["alive"]["A"]
    signals["initial_alive"]["A"] = signals["alive"]["A"]
    signals["agent_names"]["A"] = ["A:0", "A:1", "A:2"]
    signals["pos"]["A"] = jnp.zeros((3, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((3, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((3, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["birth_parent"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((3, 0), dtype=jnp.float32),
        sec=jnp.zeros((3, 0), dtype=jnp.float32),
        rec=jnp.zeros((3, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((3, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((3, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((3,), dtype=jnp.float32)

    reward, _term_rewards = compose_global_reward(
        terms, signals, ["A", "B"], ["A:0", "A:1", "A:2", "B:0", "B:1"]
    )
    expected = (3 - 2) / 3

    assert np.isclose(float(reward), expected)


def test_compose_rewards_term_sum_matches_total():
    terms = {
        "proximity": RewardsTermCfg(weight=1.0, target_type="A", radius=2.0, types=["B"], scope="individual"),
        "energy": RewardsTermCfg(weight=0.5, types=["B"], scope="individual"),
    }
    signals = _base_signals()
    rewards, term_rewards = compose_rewards(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])

    for agent_name, total in rewards.items():
        term_sum = 0.0
        for per_term in term_rewards.values():
            term_sum = term_sum + float(per_term[agent_name])
        assert np.isclose(float(total), term_sum)


def test_combined_rewards_averages_components():
    terms = {
        "energy": RewardsTermCfg(weight=1.0, scope="individual"),
        "combined_rewards": RewardsTermCfg(
            weight=2.0,
            types=["A"],
            scope="individual",
            terms=[
                {"term": "energy", "types": ["A"]},
                {"term": "energy", "types": ["B"]},
            ],
        ),
    }
    signals = _base_signals()
    signals["vel"]["A"] = jnp.array([[1.0, 0.0]], dtype=jnp.float32)
    signals["vel"]["B"] = jnp.array([[2.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)

    _rewards, term_rewards = compose_rewards(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])

    combined = term_rewards["combined_rewards"]
    assert np.isclose(float(combined["A:0"]), -6.0)
    assert np.isclose(float(combined["B:0"]), 0.0)
    assert np.isclose(float(combined["B:1"]), 0.0)


def test_compose_global_term_sum_matches_total():
    terms = {
        "elimination_fraction": RewardsTermCfg(weight=1.0, target_type="A", types=["B"], scope="global"),
        "damage_penalty": RewardsTermCfg(weight=0.5, target_type="A", types=["B"], scope="global"),
    }
    signals = _base_signals()
    reward, term_rewards = compose_global_reward(terms, signals, ["A", "B"], ["A:0", "B:0", "B:1"])

    term_sum = 0.0
    for value in term_rewards.values():
        term_sum = term_sum + float(value)
    assert np.isclose(float(reward), term_sum)


def test_proliferation_source_types_uses_aggregated_count_and_is_split_invariant():
    terms = {
        "proliferation": RewardsTermCfg(
            weight=1.0,
            scope="global",
            types=["A"],
            source_types=["A", "B"],
            target={"A": 12},
        )
    }

    signals_split_1 = {
        "alive": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
        "alive_prev": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
    }
    signals_split_2 = {
        "alive": {
            "A": jnp.array([1, 1], dtype=bool),
            "B": jnp.array([1], dtype=bool),
        },
        "alive_prev": {
            "A": jnp.array([1, 1], dtype=bool),
            "B": jnp.array([1], dtype=bool),
        },
    }

    reward_1, _ = compose_global_reward(terms, signals_split_1, ["A", "B"], [])
    reward_2, _ = compose_global_reward(terms, signals_split_2, ["A", "B"], [])

    expected = np.exp(-0.5 * abs(3.0 - 12.0))
    assert np.isclose(float(reward_1), expected)
    assert np.isclose(float(reward_2), expected)


def test_proliferation_without_source_types_keeps_per_type_behavior():
    terms = {
        "proliferation": RewardsTermCfg(
            weight=1.0,
            scope="global",
            types=["A"],
            target={"A": 2},
        )
    }
    signals = {
        "alive": {
            "A": jnp.array([1, 1], dtype=bool),
            "B": jnp.array([1, 1, 1, 1], dtype=bool),
        },
        "alive_prev": {
            "A": jnp.array([1, 1], dtype=bool),
            "B": jnp.array([1, 1, 1, 1], dtype=bool),
        },
    }

    reward, _ = compose_global_reward(terms, signals, ["A", "B"], [])

    # Legacy semantics: only A contributes when source_types is absent.
    expected = np.exp(-0.5 * abs(2.0 - 2.0))
    assert np.isclose(float(reward), expected)


def test_proliferation_uses_configured_permissivity():
    terms = {
        "proliferation": RewardsTermCfg(
            weight=1.5,
            scope="global",
            types=["A"],
            source_types=["A", "B"],
            target={"A": 12.0},
            permissivity={"A": 4.0},
        )
    }
    signals = {
        "alive": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
        "alive_prev": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
    }

    reward, _ = compose_global_reward(terms, signals, ["A", "B"], [])

    expected = 1.5 * np.exp(-abs(3.0 - 12.0) / 4.0)
    assert np.isclose(float(reward), expected)


def test_proliferation_default_permissivity_matches_legacy_sharpness():
    terms = {
        "proliferation": RewardsTermCfg(
            weight=1.0,
            scope="global",
            types=["A"],
            source_types=["A", "B"],
            target={"A": 12.0},
        )
    }
    signals = {
        "alive": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
        "alive_prev": {
            "A": jnp.array([1], dtype=bool),
            "B": jnp.array([1, 1], dtype=bool),
        },
    }

    reward, _ = compose_global_reward(terms, signals, ["A", "B"], [])

    expected = np.exp(-0.5 * abs(3.0 - 12.0))
    assert np.isclose(float(reward), expected)


def test_state_commitment_reward_clips_high_expression():
    terms = {
        "state_commitment": RewardsTermCfg(
            weight=1.0,
            types=["A"],
            scope="individual",
            state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
            state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1", "A:2", "A:3"]
    signals["pos"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((4, 0), dtype=jnp.float32),
        sec=jnp.array(
            [
                [3.0, 0.0],
                [1.2, 0.0],
                [0.0, 0.0],
                [1.0, 1.0],
            ],
            dtype=jnp.float32,
        ),
        rec=jnp.zeros((4, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((4, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((4, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["secreted_names"]["A"] = ("secA", "secB")

    rewards, _term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])

    assert np.isclose(float(rewards["A:0"]), 1.0)
    assert np.isclose(float(rewards["A:1"]), 1.0)
    assert np.isclose(float(rewards["A:2"]), 0.0)
    assert np.isclose(float(rewards["A:3"]), 0.0)


def test_xor_reward_penalizes_coexpression_overlap():
    terms = {
        "xor": RewardsTermCfg(
            weight=2.0,
            types=["A"],
            scope="individual",
            state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
            state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1", "A:2", "A:3"]
    signals["pos"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 1, 1, 0], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((4, 0), dtype=jnp.float32),
        sec=jnp.array(
            [
                [1.0, 0.0],  # overlap=0.0
                [0.5, 0.5],  # overlap=0.25
                [2.0, 2.0],  # overlap=4.0
                [1.0, 1.0],  # overlap=1.0 but masked by alive_prev=0
            ],
            dtype=jnp.float32,
        ),
        rec=jnp.zeros((4, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((4, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((4, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["secreted_names"]["A"] = ("secA", "secB")

    rewards, _term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])

    assert np.isclose(float(rewards["A:0"]), 0.0)
    assert np.isclose(float(rewards["A:1"]), -0.5)
    assert np.isclose(float(rewards["A:2"]), -8.0)
    assert np.isclose(float(rewards["A:3"]), 0.0)


def test_state_activation_rewards_either_state_presence():
    terms = {
        "state_activation": RewardsTermCfg(
            weight=2.0,
            types=["A"],
            scope="individual",
            state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
            state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1", "A:2", "A:3"]
    signals["pos"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((4, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 1, 1, 0], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 1, 1, 1], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((4, 0), dtype=jnp.float32),
        sec=jnp.array(
            [
                [0.0, 0.0],  # max activation = 0.0
                [0.5, 0.2],  # max activation = 0.5
                [2.0, 0.1],  # clipped max activation = 1.0
                [0.8, 1.2],  # max activation = 1.0 but masked by alive_prev=0
            ],
            dtype=jnp.float32,
        ),
        rec=jnp.zeros((4, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((4, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((4, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((4,), dtype=jnp.float32)
    signals["secreted_names"]["A"] = ("secA", "secB")

    rewards, _term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])

    assert np.isclose(float(rewards["A:0"]), 0.0)
    assert np.isclose(float(rewards["A:1"]), 1.0)
    assert np.isclose(float(rewards["A:2"]), 2.0)
    assert np.isclose(float(rewards["A:3"]), 0.0)


def test_neighbor_state_ratio_uses_soft_responsibility_similarity():
    terms = {
        "neighbor_state_ratio": RewardsTermCfg(
            weight=1.0,
            target=0.0,
            permissivity=0.2,
            types=["A"],
            scope="individual",
            state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
            state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1"]
    signals["pos"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 1], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 1], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 1], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((2, 0), dtype=jnp.float32),
        sec=jnp.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=jnp.float32,
        ),
        rec=jnp.zeros((2, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((2, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((2, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["secreted_names"]["A"] = ("secA", "secB")

    rewards, _term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])

    p = np.exp(1.0) / (np.exp(1.0) + np.exp(0.0))
    q = 1.0 - p
    similarity = (p * q) + (q * p)
    expected = np.exp(-similarity / 0.2)

    assert np.isclose(float(rewards["A:0"]), expected, atol=1e-6)
    assert np.isclose(float(rewards["A:1"]), expected, atol=1e-6)
    assert float(rewards["A:0"]) < 0.5


def test_neighbor_state_ratio_applies_beta_scaled_softmax():
    terms = {
        "neighbor_state_ratio": RewardsTermCfg(
            weight=1.0,
            target=0.0,
            permissivity=0.2,
            beta=4.0,
            types=["A"],
            scope="individual",
            state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
            state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
        )
    }
    signals = _base_signals()
    signals["agent_names"]["A"] = ["A:0", "A:1"]
    signals["pos"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["vel"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["grad"]["A"] = jnp.zeros((2, 2), dtype=jnp.float32)
    signals["contact_count"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["alive"]["A"] = jnp.array([1, 1], dtype=bool)
    signals["alive_prev"]["A"] = jnp.array([1, 1], dtype=bool)
    signals["initial_alive"]["A"] = jnp.array([1, 1], dtype=bool)
    signals["birth_parent"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["self_destruct"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["biochem"]["A"] = SimpleNamespace(
        surf=jnp.zeros((2, 0), dtype=jnp.float32),
        sec=jnp.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=jnp.float32,
        ),
        rec=jnp.zeros((2, 0), dtype=jnp.float32),
    )
    signals["field_efflux"]["A"] = jnp.zeros((2, 0), dtype=jnp.float32)
    signals["field_values"]["A"] = jnp.zeros((2, 0), dtype=jnp.float32)
    signals["production_rates"]["A"] = jnp.zeros((2,), dtype=jnp.float32)
    signals["secreted_names"]["A"] = ("secA", "secB")

    rewards, _term_rewards = compose_rewards(terms, signals, ["A"], signals["agent_names"]["A"])

    p = np.exp(4.0) / (np.exp(4.0) + np.exp(0.0))
    q = 1.0 - p
    similarity = (p * q) + (q * p)
    expected = np.exp(-similarity / 0.2)

    assert np.isclose(float(rewards["A:0"]), expected, atol=1e-6)
    assert np.isclose(float(rewards["A:1"]), expected, atol=1e-6)
