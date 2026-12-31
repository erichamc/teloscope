# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Trainer-neutral post-rollout payloads consumed by episode reward builders.

Episode hooks intentionally depend on this structural contract rather than on a
trainer implementation.  MAPPO's buffers satisfy the same contract.

Hooks may populate ``global_buffer.episode_diagnostics`` with unweighted
measurements shaped [env]. Keys must be static across updates for JAX tracing.
Trainers publish them under ``episode_diagnostic/`` without feeding them into
rewards or advantages. Missing measurements may be NaN and should be accompanied
by a separate validity diagnostic so failed rollouts cannot look like zero scores.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

import jax.numpy as jnp
from flax import struct


@runtime_checkable
class EpisodeTypeBuffer(Protocol):
    alive_count: jnp.ndarray

    def replace(self, **updates: Any) -> "EpisodeTypeBuffer": ...


@runtime_checkable
class EpisodeGlobalBuffer(Protocol):
    rewards: jnp.ndarray
    reward_terms: jnp.ndarray
    field_means: jnp.ndarray
    field_means_last: jnp.ndarray
    # Post-rollout, unweighted outcome measurements, each shaped [env].
    # These never participate in rewards, advantages, or optimization.
    episode_diagnostics: Mapping[str, jnp.ndarray]

    def replace(self, **updates: Any) -> "EpisodeGlobalBuffer": ...


EpisodeTypeBuffers = Mapping[str, EpisodeTypeBuffer]


@struct.dataclass
class GlobalBuffers:
    """Rollout buffers for env-level rewards/values (time-major with env batching)."""
    pop: jnp.ndarray        # [T, E, P] env-level features
    field_means: jnp.ndarray  # [T, E, F] float32 world-field means before transition
    values: jnp.ndarray     # [T, E]
    rewards: jnp.ndarray    # [T, E]
    reward_terms: jnp.ndarray  # [T, E, G]
    done_env: jnp.ndarray   # [T, E] episode boundary after transition at t
    alive_any: jnp.ndarray  # [T, E] any agent alive at time t
    value_last: jnp.ndarray # [E]
    field_means_last: jnp.ndarray  # [E, F] float32 world-field means at bootstrap time
    episode_diagnostics: Mapping[str, jnp.ndarray] = struct.field(default_factory=dict)  # each [E]


# Archived survey scorers construct this reward payload from recorded actions.
GRPOGlobalBuffers = GlobalBuffers


__all__ = [
    "GlobalBuffers",
    "GRPOGlobalBuffers",
    "EpisodeGlobalBuffer",
    "EpisodeTypeBuffer",
    "EpisodeTypeBuffers",
]
