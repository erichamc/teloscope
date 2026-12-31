# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Episode-level temporal-consistency helpers for spatial patterns."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def secreted_release_action_index(
    experiment: Any,
    type_name: str,
    field_name: str,
) -> int:
    """Return the packed policy-action index for one secreted release channel."""
    actions = experiment.types[type_name].actions
    release_channels = tuple(actions.secreted_release_channels)
    if field_name not in release_channels:
        raise ValueError(
            f"{type_name!r} has no secreted release action for {field_name!r}"
        )
    return (
        len(actions.surface_prod_channels)
        + len(actions.surface_decay_channels)
        + len(actions.secreted_prod_channels)
        + len(actions.secreted_decay_channels)
        + release_channels.index(field_name)
    )


def persistent_binary_pattern_reward(
    snapshot_reward: jnp.ndarray,
    activity: jnp.ndarray,
    alive: jnp.ndarray,
    done_env: jnp.ndarray,
    *,
    acquisition_score: float,
    activity_threshold: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Gate a dense snapshot score after a good binary pattern is acquired.

    Before acquisition the dense score is unchanged. The first frame at or
    above acquisition_score establishes the reference high/low assignment.
    Later frames with that assignment retain their dense reward. A changed
    assignment earns zero; if it is also a qualifying pattern it becomes the
    new reference and can earn reward on its next stable frame. Nonqualifying
    changed frames do not erase the last good reference.
    """
    snapshot_reward = jnp.asarray(snapshot_reward, dtype=jnp.float32)
    activity = jnp.asarray(activity, dtype=jnp.float32)
    alive = jnp.asarray(alive, dtype=jnp.bool_)
    done_env = jnp.asarray(done_env, dtype=jnp.bool_)
    labels = activity >= jnp.asarray(activity_threshold, dtype=jnp.float32)
    env_count = snapshot_reward.shape[1]
    agent_count = activity.shape[2]

    acquired0 = jnp.zeros((env_count,), dtype=jnp.bool_)
    reference0 = jnp.zeros((env_count, agent_count), dtype=jnp.bool_)

    def _step(carry, inputs):
        acquired, reference = carry
        raw_reward, current_labels, current_alive, terminal = inputs
        same_reference = acquired & jnp.all(
            (~current_alive) | (current_labels == reference),
            axis=-1,
        )
        allowed = (~acquired) | same_reference
        reward = jnp.where(
            allowed,
            raw_reward,
            jnp.asarray(0.0, dtype=jnp.float32),
        )

        qualifies = raw_reward >= jnp.asarray(
            acquisition_score,
            dtype=jnp.float32,
        )
        reference = jnp.where(
            qualifies[:, None],
            current_labels,
            reference,
        )
        acquired = acquired | qualifies

        acquired_next = jnp.where(terminal, False, acquired)
        reference_next = jnp.where(terminal[:, None], False, reference)
        return (acquired_next, reference_next), (reward, allowed)

    _, (reward, allowed) = jax.lax.scan(
        _step,
        (acquired0, reference0),
        (snapshot_reward, labels, alive, done_env),
    )
    return reward, allowed


def temporally_consistent_pattern_reward(
    snapshot_reward: jnp.ndarray,
    activity: jnp.ndarray,
    alive: jnp.ndarray,
    done_env: jnp.ndarray,
    *,
    activity_threshold: float,
    temporal_change_cost: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Discount a snapshot score by high/low changes since the prior frame.

    ``activity`` may contain one or several channels in ``[T, E, N, C]``;
    a single-channel ``[T, E, N]`` input is accepted for convenience. Episode
    starts have multiplier one, so no state is carried across rollouts.
    """
    snapshot_reward = jnp.asarray(snapshot_reward, dtype=jnp.float32)
    activity = jnp.asarray(activity, dtype=jnp.float32)
    alive = jnp.asarray(alive, dtype=jnp.bool_)
    done_env = jnp.asarray(done_env, dtype=jnp.bool_)
    if activity.ndim == alive.ndim:
        activity = activity[..., None]

    labels = activity >= jnp.asarray(activity_threshold, dtype=jnp.float32)
    previous_labels = jnp.concatenate((labels[:1], labels[:-1]), axis=0)
    previous_alive = jnp.concatenate((alive[:1], alive[:-1]), axis=0)
    continuation = jnp.concatenate(
        (jnp.zeros_like(done_env[:1]), ~done_env[:-1]),
        axis=0,
    )
    comparable = alive & previous_alive
    changed = (labels != previous_labels) & comparable[..., None]

    channel_count = jnp.asarray(activity.shape[-1], dtype=jnp.float32)
    comparable_count = jnp.sum(comparable, axis=-1).astype(jnp.float32)
    changed_count = jnp.sum(changed, axis=(-2, -1)).astype(jnp.float32)
    denominator = jnp.maximum(comparable_count * channel_count, 1.0)
    change_fraction = jnp.where(
        continuation,
        changed_count / denominator,
        jnp.asarray(0.0, dtype=jnp.float32),
    )
    cost = jnp.asarray(temporal_change_cost, dtype=jnp.float32)
    multiplier = jnp.exp(-cost * change_fraction)

    per_agent_change = jnp.mean(changed.astype(jnp.float32), axis=-1)
    per_agent_multiplier = jnp.where(
        continuation[..., None] & comparable,
        jnp.exp(-cost * per_agent_change),
        jnp.asarray(1.0, dtype=jnp.float32),
    )
    return snapshot_reward * multiplier, multiplier, per_agent_multiplier


def temporally_penalized_pattern_reward(
    snapshot_reward: jnp.ndarray,
    activity: jnp.ndarray,
    alive: jnp.ndarray,
    done_env: jnp.ndarray,
    *,
    activity_threshold: float,
    temporal_change_cost: float,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Subtract a nonnegative cost for realized high/low pattern changes."""
    snapshot_reward = jnp.asarray(snapshot_reward, dtype=jnp.float32)
    activity = jnp.asarray(activity, dtype=jnp.float32)
    alive = jnp.asarray(alive, dtype=jnp.bool_)
    done_env = jnp.asarray(done_env, dtype=jnp.bool_)
    if activity.ndim == alive.ndim:
        activity = activity[..., None]

    labels = activity >= jnp.asarray(activity_threshold, dtype=jnp.float32)
    previous_labels = jnp.concatenate((labels[:1], labels[:-1]), axis=0)
    previous_alive = jnp.concatenate((alive[:1], alive[:-1]), axis=0)
    continuation = jnp.concatenate(
        (jnp.zeros_like(done_env[:1]), ~done_env[:-1]), axis=0
    )
    comparable = alive & previous_alive
    changed = (labels != previous_labels) & comparable[..., None]
    denominator = jnp.maximum(
        jnp.sum(comparable, axis=-1).astype(jnp.float32)
        * jnp.asarray(activity.shape[-1], dtype=jnp.float32),
        1.0,
    )
    change_fraction = jnp.where(
        continuation,
        jnp.sum(changed, axis=(-2, -1)).astype(jnp.float32) / denominator,
        0.0,
    )
    cost = jnp.asarray(temporal_change_cost, dtype=jnp.float32)
    per_agent_change = jnp.mean(changed.astype(jnp.float32), axis=-1)
    per_agent_penalty = jnp.where(
        continuation[..., None] & comparable,
        cost * per_agent_change,
        0.0,
    )
    penalty = cost * change_fraction
    return snapshot_reward - penalty, penalty, per_agent_penalty


__all__ = [
    "persistent_binary_pattern_reward",
    "secreted_release_action_index",
    "temporally_consistent_pattern_reward",
    "temporally_penalized_pattern_reward",
]
