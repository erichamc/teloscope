# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from biomarl.config.experiments import load_experiment
from biomarl.rewards import builtin_reward_registry
from biomarl.rewards.episode import build_episode_reward_fn
from teloscope_positional_domains.exogenous import (
    transient_linear_gradient,
)
from teloscope_positional_domains.persistence import (
    secreted_release_action_index,
)
from teloscope_positional_domains.rewards import (
    TASK_KIND_THREE_ZONE_FLAG,
    ThreeZoneFlagParams,
    _three_zone_components,
    reward_provider,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/positional_domains_three_zone_flag_simple_persistent.yaml"
PACKAGED = ROOT / "src/teloscope_positional_domains/conf/experiment/teloscope/positional_domains_three_zone_flag_simple_persistent.yaml"


def _loaded(path=SOURCE):
    registry = builtin_reward_registry.extend(reward_provider())
    return load_experiment(path, reward_registry=registry)


def test_three_zone_config_is_packaged_and_has_transient_cue():
    loaded = _loaded()
    assert asdict(loaded.config) == asdict(_loaded(PACKAGED).config)
    assert set(loaded.config.types) == {"Tissue"}
    tissue = loaded.config.types["Tissue"]
    assert tissue.max_agents == tissue.min_initial == tissue.max_initial == 91
    assert tissue.actions.secreted_release_channels == ["secA", "secB", "secC"]
    assert loaded.config.exogenous.functions[0].name == "transient_linear_gradient"
    assert loaded.config.exogenous.functions[0].params["cue_steps"] == 64
    assert "persistence_acquisition_score" not in SOURCE.read_text()
    assert [
        secreted_release_action_index(loaded.config, "Tissue", name)
        for name in ("secA", "secB", "secC")
    ] == [10, 11, 12]


def test_transient_gradient_is_present_through_step_63_and_zero_at_64():
    cfg = SimpleNamespace(params={"axis": 1, "amplitude": 1.0, "cue_steps": 64, "high_at_min": True})
    call = lambda step: transient_linear_gradient(
        jnp.asarray(step),
        jnp.zeros((0, 8, 8)),
        None,
        cfg,
        world_static=None,
        spatial_shape=(8, 8),
        dtype=jnp.float32,
    )
    at_start = np.asarray(jax.jit(call)(0))
    at_last_cue = np.asarray(jax.jit(call)(63))
    after_cue = np.asarray(jax.jit(call)(64))
    assert at_start[0, 0] > at_start[0, -1]
    np.testing.assert_allclose(at_last_cue, at_start)
    np.testing.assert_array_equal(after_cue, np.zeros((8, 8), dtype=np.float32))


def test_direct_one_hot_reward_rejects_all_low_and_wrong_channel_zones():
    params = ThreeZoneFlagParams()
    term = SimpleNamespace(params=params, weight=1.0)
    positions = jnp.asarray(
        [[5.0, 2.2], [5.0, 2.8], [5.0, 3.6], [5.0, 4.0], [5.0, 5.2], [5.0, 5.8]],
        dtype=jnp.float32,
    )
    zones = jnp.asarray([0, 0, 1, 1, 2, 2])
    target = jax.nn.one_hot(zones, 3, dtype=jnp.float32)

    def score(activity):
        efflux = jnp.zeros((6, 4), dtype=jnp.float32).at[:, :3].set(0.5 * activity)
        signals = {
            "field_names": ("secA", "secB", "secC", "secD"),
            "field_efflux": {"Tissue": efflux},
            "alive": {"Tissue": jnp.ones((6,), dtype=jnp.float32)},
            "pos": {"Tissue": positions},
        }
        return float(_three_zone_components(term, signals)["score"])

    assert score(target) > 0.999
    assert score(jnp.zeros_like(target)) < 0.04
    assert score(target[:, jnp.asarray([1, 2, 0])]) < 0.002


@struct.dataclass
class _TypeBuffers:
    actions: jnp.ndarray
    alive: jnp.ndarray
    rewards: jnp.ndarray
    reward_terms: jnp.ndarray


@struct.dataclass
class _GlobalBuffers:
    rewards: jnp.ndarray
    reward_terms: jnp.ndarray
    done_env: jnp.ndarray


def test_episode_hook_applies_joint_three_channel_change_cost():
    loaded = _loaded()
    definition = next(
        item for item in reward_provider().definitions
        if item.kind == TASK_KIND_THREE_ZONE_FLAG
    )
    assert definition.semantic_version == "4"
    hook = build_episode_reward_fn(loaded.config, reward_registry=loaded.reward_registry)
    assert hook is not None

    first = jnp.asarray([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]], dtype=jnp.float32)
    changed = first.at[0, 0].set(0.1)
    activity = jnp.stack([first, first, changed, changed])[:, None, :, :]
    actions = jnp.zeros((4, 1, 2, 13), dtype=jnp.float32)
    actions = actions.at[..., 10].set(activity[..., 0])
    actions = actions.at[..., 11].set(activity[..., 1])
    actions = actions.at[..., 12].set(activity[..., 2])
    individual = jnp.ones((4, 1, 2), dtype=jnp.float32)
    cells = _TypeBuffers(
        actions=actions,
        alive=jnp.ones((4, 1, 2), dtype=jnp.bool_),
        rewards=individual,
        reward_terms=individual[..., None],
    )
    global_reward = jnp.ones((4, 1), dtype=jnp.float32)
    global_buffers = _GlobalBuffers(
        rewards=global_reward,
        reward_terms=global_reward[..., None],
        done_env=jnp.zeros((4, 1), dtype=jnp.bool_),
    )
    updated_by_type, updated_global = hook({"Tissue": cells}, global_buffers, None)
    np.testing.assert_allclose(
        np.asarray(updated_global.rewards[:, 0]),
        np.asarray([1.0, 1.0, np.exp(-2.0 / 6.0), 1.0]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(updated_by_type["Tissue"].rewards[:, 0, 0]),
        np.asarray([1.0, 1.0, np.exp(-2.0 / 3.0), 1.0]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(updated_by_type["Tissue"].rewards[:, 0, 1]),
        np.ones(4),
        rtol=1e-6,
    )
