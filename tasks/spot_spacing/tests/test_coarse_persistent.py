# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from biomarl.rewards.episode import build_episode_reward_fn
from teloscope_spot_spacing.persistence import (
    persistent_binary_pattern_reward,
    secreted_release_action_index,
)
from teloscope_spot_spacing.rewards import TASK_KIND_PERSISTENT, reward_provider

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/spot_spacing_coarse_persistent.yaml"
PACKAGED = ROOT / "src/teloscope_spot_spacing/conf/experiment/teloscope/spot_spacing_coarse_persistent.yaml"

def _loaded(path=SOURCE):
    registry = builtin_reward_registry.extend(reward_provider())
    return load_experiment(path, reward_registry=registry)

def test_coarse_config_preserves_footprint_and_controlled_overlap():
    loaded = _loaded()
    assert asdict(loaded.config) == asdict(_loaded(PACKAGED).config)
    cell = loaded.config.types["A"]
    assert cell.max_agents == cell.min_initial == cell.max_initial == 127
    assert cell.initial_placement.radius_max == 3.078
    assert cell.physics.cell_radius == 0.27

    env = BioMAREnv(loaded.config, reward_registry=loaded.reward_registry)
    _, state = env.reset(jax.random.PRNGKey(0))
    pos = np.asarray(state.pops["A"].pos)
    assert pos.shape[0] == 127
    delta = pos[:, None, :] - pos[None, :, :]
    delta -= 10.0 * np.round(delta / 10.0)
    distance = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(distance, np.inf)
    expected_pitch = 1.9 * cell.physics.cell_radius
    assert abs(float(distance.min()) - expected_pitch) < 2.0e-5
    center = np.asarray(cell.initial_placement.center)
    radius = np.linalg.norm(pos - center[None, :], axis=-1)
    assert abs(float(radius.max()) - 3.078) < 2.0e-4

def test_persistent_reward_switch_penalty_recovery_and_episode_reset():
    raw = jnp.asarray([[0.04], [0.80], [0.70], [0.75], [0.65], [0.60]], jnp.float32)
    pattern_a = jnp.asarray([0.9, 0.1, 0.9], jnp.float32)
    pattern_b = jnp.asarray([0.1, 0.9, 0.1], jnp.float32)
    activity = jnp.stack([pattern_a, pattern_a, pattern_a, pattern_b, pattern_b, pattern_a])[:, None, :]
    alive = jnp.ones_like(activity, dtype=jnp.bool_)
    done = jnp.asarray([[False], [False], [False], [False], [True], [False]])

    reward, allowed = jax.jit(
        lambda r, a, m, d: persistent_binary_pattern_reward(
            r,
            a,
            m,
            d,
            acquisition_score=0.05,
            activity_threshold=0.5,
        )
    )(raw, activity, alive, done)
    np.testing.assert_allclose(
        np.asarray(reward[:, 0]),
        np.asarray([0.04, 0.80, 0.70, 0.0, 0.65, 0.60]),
        atol=1.0e-6,
    )
    np.testing.assert_array_equal(
        np.asarray(allowed[:, 0]),
        np.asarray([True, True, True, False, True, True]),
    )

def test_v3_reward_builds_episode_hook_and_resolves_release_action():
    loaded = _loaded()
    provider = reward_provider()
    definition = next(item for item in provider.definitions if item.kind == TASK_KIND_PERSISTENT)
    assert definition.episode_builder is not None and definition.minimum_horizon == 2
    action_index = secreted_release_action_index(loaded.config, "A", "secA")
    assert action_index == 12
    assert build_episode_reward_fn(
        loaded.config,
        reward_registry=loaded.reward_registry,
    ) is not None
