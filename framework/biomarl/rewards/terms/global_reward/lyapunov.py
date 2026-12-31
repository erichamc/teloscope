# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp


def lyapunov_population_term(term, signals, types):
    """Placeholder populated by the post-rollout Lyapunov episode reward hook."""
    del term, signals, types
    return jnp.asarray(0.0, dtype=jnp.float32)


def _term_float(term: Any, name: str, default: float) -> float:
    value = getattr(term, name, None)
    if value is None and isinstance(term, Mapping):
        value = term.get(name)
    return default if value is None else float(value)


def _term_int(term: Any, name: str, default: int) -> int:
    value = getattr(term, name, None)
    if value is None and isinstance(term, Mapping):
        value = term.get(name)
    return default if value is None else int(value)


def _term_str(term: Any, name: str, default: str) -> str:
    value = getattr(term, name, None)
    if value is None and isinstance(term, Mapping):
        value = term.get(name)
    return default if value is None else str(value)


def _term_strs(term: Any, name: str, default: Sequence[str]) -> tuple[str, ...]:
    value = getattr(term, name, None)
    if value is None and isinstance(term, Mapping):
        value = term.get(name)
    if value is None:
        return tuple(default)
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value)


def _selected_trainable_types(exp_cfg: Any, term: Any) -> tuple[str, ...]:
    configured = _term_strs(term, "types", ())
    if configured:
        return configured
    types_cfg = getattr(exp_cfg, "types", {}) or {}
    return tuple(
        str(name)
        for name, type_cfg in types_cfg.items()
        if bool(getattr(type_cfg, "trainable", True))
    )


def _normalize_total_live_counts(
    counts: jnp.ndarray,
    *,
    eps: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    counts = counts.astype(jnp.float32)
    total = jnp.sum(counts, axis=-1, keepdims=True)
    has_live = total[..., 0] > jnp.asarray(eps, dtype=jnp.float32)
    safe_total = jnp.maximum(total, jnp.asarray(eps, dtype=jnp.float32))
    normalized = counts / safe_total
    normalized = jnp.where(has_live[..., None], normalized, jnp.zeros_like(normalized))
    return normalized, has_live


def _window_lyapunov_estimate(
    window_values: jnp.ndarray,
    window_valid: jnp.ndarray,
    *,
    embedding_dim: int,
    delay: int,
    prediction_horizon: int,
    theiler_window: int,
    top_k: int,
    eps: float,
) -> jnp.ndarray:
    values = window_values.astype(jnp.float32)
    valid = window_valid.astype(jnp.bool_)
    window = int(values.shape[0])
    embed_count = window - (int(embedding_dim) - 1) * int(delay)
    anchor_count = embed_count - int(prediction_horizon)

    embedded_parts = [
        values[offset * int(delay) : offset * int(delay) + embed_count]
        for offset in range(int(embedding_dim))
    ]
    embedded = jnp.concatenate(embedded_parts, axis=-1)

    embedded_valid_parts = [
        valid[offset * int(delay) : offset * int(delay) + embed_count]
        for offset in range(int(embedding_dim))
    ]
    embedded_valid = embedded_valid_parts[0]
    for part in embedded_valid_parts[1:]:
        embedded_valid = embedded_valid & part

    start = embedded[:anchor_count]
    future = embedded[int(prediction_horizon) : int(prediction_horizon) + anchor_count]
    anchor_valid = (
        embedded_valid[:anchor_count]
        & embedded_valid[int(prediction_horizon) : int(prediction_horizon) + anchor_count]
    )

    delta0 = start[:, None, :] - start[None, :, :]
    delta1 = future[:, None, :] - future[None, :, :]
    dist0 = jnp.sqrt(jnp.sum(jnp.square(delta0), axis=-1))
    dist1 = jnp.sqrt(jnp.sum(jnp.square(delta1), axis=-1))

    idx = jnp.arange(anchor_count, dtype=jnp.int32)
    temporal_distance = jnp.abs(idx[:, None] - idx[None, :])
    pair_valid = (
        anchor_valid[:, None]
        & anchor_valid[None, :]
        & (temporal_distance > int(theiler_window))
    )
    large = jnp.asarray(1.0e20, dtype=jnp.float32)
    dist0_masked = jnp.where(pair_valid, dist0, large)
    nearest_idx = jnp.argmin(dist0_masked, axis=1)
    row_idx = jnp.arange(anchor_count, dtype=jnp.int32)
    has_neighbor = jnp.any(pair_valid, axis=1)

    nearest_dist0 = dist0[row_idx, nearest_idx]
    nearest_dist1 = dist1[row_idx, nearest_idx]
    local = jnp.log(
        (nearest_dist1 + jnp.asarray(eps, dtype=jnp.float32))
        / (nearest_dist0 + jnp.asarray(eps, dtype=jnp.float32))
    ) / jnp.asarray(float(prediction_horizon), dtype=jnp.float32)
    local = jnp.where(has_neighbor, local, -large)
    any_neighbor = jnp.any(has_neighbor)

    if int(top_k) <= 1:
        estimate = jnp.max(local)
    else:
        k = min(int(top_k), int(anchor_count))
        top_values, _ = jax.lax.top_k(local, k)
        valid_top = top_values > -large * jnp.asarray(0.5, dtype=jnp.float32)
        denom = jnp.maximum(jnp.sum(valid_top.astype(jnp.float32)), jnp.asarray(1.0, dtype=jnp.float32))
        estimate = jnp.sum(jnp.where(valid_top, top_values, 0.0)) / denom

    return jnp.where(any_neighbor, estimate, jnp.asarray(0.0, dtype=jnp.float32))


def estimate_rolling_lyapunov(
    counts: jnp.ndarray,
    *,
    window: int,
    embedding_dim: int = 2,
    delay: int = 1,
    prediction_horizon: int = 1,
    theiler_window: int = 1,
    top_k: int = 1,
    normalization: str = "total_live",
    eps: float = 1.0e-6,
) -> jnp.ndarray:
    """Estimate dense rolling finite-time Lyapunov values from count trajectories.

    Args:
        counts: Array with shape ``[T, E, K]``.

    Returns:
        Array with shape ``[T, E]``. Early steps with insufficient valid history are 0.
    """
    if normalization != "total_live":
        raise ValueError("lyapunov_population currently supports normalization='total_live'")

    counts = jnp.asarray(counts, dtype=jnp.float32)
    normalized, valid = _normalize_total_live_counts(counts, eps=float(eps))
    t_count = counts.shape[0]
    if t_count == 0:
        return jnp.zeros(counts.shape[:2], dtype=jnp.float32)

    pre_values = jnp.zeros((int(window) - 1, counts.shape[1], counts.shape[2]), dtype=jnp.float32)
    pre_valid = jnp.zeros((int(window) - 1, counts.shape[1]), dtype=jnp.bool_)
    padded_values = jnp.concatenate([pre_values, normalized], axis=0)
    padded_valid = jnp.concatenate([pre_valid, valid], axis=0)
    indices = jnp.arange(t_count, dtype=jnp.int32)[:, None] + jnp.arange(int(window), dtype=jnp.int32)[None, :]
    windows = padded_values[indices]
    valid_windows = padded_valid[indices]
    windows = jnp.swapaxes(windows, 1, 2)
    valid_windows = jnp.swapaxes(valid_windows, 1, 2)

    def _estimate_env(window_values, window_valid):
        return _window_lyapunov_estimate(
            window_values,
            window_valid,
            embedding_dim=int(embedding_dim),
            delay=int(delay),
            prediction_horizon=int(prediction_horizon),
            theiler_window=int(theiler_window),
            top_k=int(top_k),
            eps=float(eps),
        )

    return jax.vmap(jax.vmap(_estimate_env, in_axes=(0, 0)), in_axes=(0, 0))(windows, valid_windows)


def _objective_reward(
    lambdas: jnp.ndarray,
    *,
    objective: str,
    weight: float,
    target: float,
    permissivity: float,
    lambda_clip: float,
) -> jnp.ndarray:
    clipped = jnp.clip(
        lambdas.astype(jnp.float32),
        -jnp.asarray(lambda_clip, dtype=jnp.float32),
        jnp.asarray(lambda_clip, dtype=jnp.float32),
    )
    weight_value = jnp.asarray(weight, dtype=jnp.float32)
    if objective == "steady":
        scale = jnp.maximum(jnp.asarray(permissivity, dtype=jnp.float32), jnp.asarray(1.0e-6, dtype=jnp.float32))
        target_value = jnp.asarray(target, dtype=jnp.float32)
        return weight_value * jnp.exp(-jnp.abs(clipped - target_value) / scale)
    if objective == "divergent":
        return weight_value * clipped
    if objective == "convergent":
        return -weight_value * clipped
    raise ValueError(f"Unsupported lyapunov_population objective {objective!r}")


def make_lyapunov_population_episode_reward(
    *,
    selected_types: Sequence[str],
    weight: float = 1.0,
    objective: str = "steady",
    target: float = 0.0,
    permissivity: float = 0.1,
    window: int = 64,
    embedding_dim: int = 2,
    delay: int = 1,
    prediction_horizon: int = 1,
    theiler_window: int = 1,
    top_k: int = 1,
    normalization: str = "total_live",
    lambda_clip: float = 10.0,
    eps: float = 1.0e-6,
    term_index: int = 0,
    burn_in_steps: int = 0,
):
    selected_types = tuple(str(type_name) for type_name in selected_types)
    objective = str(objective)
    normalization = str(normalization)
    burn_in_steps_i = int(burn_in_steps or 0)

    def _episode_reward(traj_by_t, traj_global, env_state):
        del env_state
        counts = jnp.stack(
            [
                jnp.asarray(traj_by_t[type_name].alive_count, dtype=jnp.float32)
                for type_name in selected_types
            ],
            axis=-1,
        )
        lambdas = estimate_rolling_lyapunov(
            counts,
            window=int(window),
            embedding_dim=int(embedding_dim),
            delay=int(delay),
            prediction_horizon=int(prediction_horizon),
            theiler_window=int(theiler_window),
            top_k=int(top_k),
            normalization=normalization,
            eps=float(eps),
        )
        reward = _objective_reward(
            lambdas,
            objective=objective,
            weight=float(weight),
            target=float(target),
            permissivity=float(permissivity),
            lambda_clip=float(lambda_clip),
        )
        if burn_in_steps_i > 0:
            keep = jnp.arange(reward.shape[0], dtype=jnp.int32)[:, None] >= jnp.asarray(
                burn_in_steps_i,
                dtype=jnp.int32,
            )
            reward = jnp.where(keep, reward, jnp.asarray(0.0, dtype=jnp.float32))

        reward_terms = traj_global.reward_terms.astype(jnp.float32)
        if reward_terms.shape[-1] > 0:
            reward_terms = reward_terms.at[..., int(term_index)].set(reward)
        traj_global = traj_global.replace(
            rewards=traj_global.rewards.astype(jnp.float32) + reward,
            reward_terms=reward_terms,
        )
        return traj_by_t, traj_global

    return _episode_reward


def build_lyapunov_population_episode_reward_from_config(
    exp_cfg: Any,
    term_name: str,
    term: Any,
    term_index: int,
):
    if term_name != "lyapunov_population":
        return None
    rewards_cfg = getattr(exp_cfg, "rewards", None)
    default_burn_in_steps = int(getattr(rewards_cfg, "burn_in_steps", 0) or 0)
    objective = _term_str(term, "objective", "steady")
    return make_lyapunov_population_episode_reward(
        selected_types=_selected_trainable_types(exp_cfg, term),
        weight=_term_float(term, "weight", 1.0),
        objective=objective,
        target=_term_float(term, "target", 0.0),
        permissivity=_term_float(term, "permissivity", 0.1),
        window=_term_int(term, "window", 64),
        embedding_dim=_term_int(term, "embedding_dim", 2),
        delay=_term_int(term, "delay", 1),
        prediction_horizon=_term_int(term, "prediction_horizon", 1),
        theiler_window=_term_int(term, "theiler_window", 1),
        top_k=_term_int(term, "top_k", 1),
        normalization=_term_str(term, "normalization", "total_live"),
        lambda_clip=_term_float(term, "lambda_clip", 10.0),
        eps=_term_float(term, "eps", 1.0e-6),
        term_index=int(term_index),
        burn_in_steps=_term_int(term, "burn_in_steps", default_burn_in_steps),
    )
