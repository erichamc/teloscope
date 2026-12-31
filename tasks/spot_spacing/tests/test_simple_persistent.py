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
from biomarl.rewards import builtin_reward_registry
from biomarl.rewards.episode import build_episode_reward_fn
from teloscope_spot_spacing.persistence import (
    secreted_release_action_index,
    temporally_consistent_pattern_reward,
)
from teloscope_spot_spacing.rewards import TASK_KIND_TEMPORAL, reward_provider


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "configs/spot_spacing_simple_persistent.yaml"
PACKAGED = ROOT / "src/teloscope_spot_spacing/conf/experiment/teloscope/spot_spacing_simple_persistent.yaml"


def _loaded(path=SOURCE):
    registry = builtin_reward_registry.extend(reward_provider())
    return load_experiment(path, reward_registry=registry)


def test_simple_config_is_packaged_and_uses_v4_without_acquisition_gate():
    loaded = _loaded()
    assert asdict(loaded.config) == asdict(_loaded(PACKAGED).config)
    source_text = SOURCE.read_text()
    assert "_v4" in source_text
    assert "temporal_change_cost: 2.0" in source_text
    assert "persistence_acquisition_score" not in source_text
    definition = next(item for item in reward_provider().definitions if item.kind == TASK_KIND_TEMPORAL)
    assert definition.semantic_version == "4"
    assert definition.episode_builder is not None
    assert secreted_release_action_index(loaded.config, "A", "secA") == 12
    assert build_episode_reward_fn(loaded.config, reward_registry=loaded.reward_registry) is not None


def test_temporal_reward_only_penalizes_change_from_previous_frame():
    raw = jnp.ones((4, 1), dtype=jnp.float32)
    first = jnp.asarray([0.9, 0.1, 0.9, 0.1], dtype=jnp.float32)
    changed = jnp.asarray([0.1, 0.9, 0.9, 0.1], dtype=jnp.float32)
    activity = jnp.stack([first, first, changed, first])[:, None, :]
    alive = jnp.ones_like(activity, dtype=jnp.bool_)
    done = jnp.asarray([[False], [False], [True], [False]])
    reward, multiplier, _ = jax.jit(
        lambda r, a, m, d: temporally_consistent_pattern_reward(
            r,
            a,
            m,
            d,
            activity_threshold=0.5,
            temporal_change_cost=2.0,
        )
    )(raw, activity, alive, done)
    expected = np.asarray([1.0, 1.0, np.exp(-1.0), 1.0])
    np.testing.assert_allclose(np.asarray(reward[:, 0]), expected, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(multiplier[:, 0]), expected, rtol=1e-6)
