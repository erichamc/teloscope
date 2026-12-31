# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Trainer-neutral post-rollout payloads consumed by episode reward builders.

Episode hooks intentionally depend on this structural contract rather than on a
trainer implementation.  MAPPO's historical buffers satisfy the same contract;
GRPO uses the concrete dataclasses below and adds decision-applicability data.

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

from biomarl.envs.core.perturbations import PolicyMutationState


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
class GRPOTypeBuffers:
    """One trainable type's fixed-horizon actor trajectory, time-major."""

    obs: jnp.ndarray
    tf: jnp.ndarray
    rec: jnp.ndarray
    pop: jnp.ndarray
    policy_mutation: PolicyMutationState
    actions: jnp.ndarray
    logp: jnp.ndarray
    entropy: jnp.ndarray
    lifecycle_score_bits: jnp.ndarray
    values: jnp.ndarray
    rewards: jnp.ndarray
    reward_terms: jnp.ndarray
    alive: jnp.ndarray
    alive_count: jnp.ndarray
    terminals: jnp.ndarray
    life_id: jnp.ndarray
    value_last: jnp.ndarray
    alive_last: jnp.ndarray
    life_id_last: jnp.ndarray
    decision_mask: jnp.ndarray
    active_scoreable_coordinates: jnp.ndarray


@struct.dataclass
class GRPOGlobalBuffers:
    """Environment-level fixed-horizon reward payload, time-major."""

    pop: jnp.ndarray
    field_means: jnp.ndarray
    values: jnp.ndarray
    rewards: jnp.ndarray
    reward_terms: jnp.ndarray
    done_env: jnp.ndarray
    alive_any: jnp.ndarray
    value_last: jnp.ndarray
    field_means_last: jnp.ndarray
    episode_diagnostics: Mapping[str, jnp.ndarray] = struct.field(default_factory=dict)


__all__ = [
    "EpisodeGlobalBuffer",
    "EpisodeTypeBuffer",
    "EpisodeTypeBuffers",
    "GRPOGlobalBuffers",
    "GRPOTypeBuffers",
]
