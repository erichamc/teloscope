# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

import jax
import jax.numpy as jnp


_PAIR_SEPARATORS = (":", "/", "|", ",")


def population_correlation_term(term, signals, types):
    """Placeholder populated by the post-rollout population-correlation hook."""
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


def _term_value(term: Any, name: str, default: Any = None) -> Any:
    value = getattr(term, name, None)
    if value is None and isinstance(term, Mapping):
        value = term.get(name)
    return default if value is None else value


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


def _normalize_counts(
    counts: jnp.ndarray,
    *,
    normalization: str,
    eps: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    counts = counts.astype(jnp.float32)
    if normalization == "none":
        valid = jnp.ones(counts.shape[:2], dtype=jnp.bool_)
        return counts, valid
    if normalization == "total_live":
        total = jnp.sum(counts, axis=-1, keepdims=True)
        has_live = total[..., 0] > jnp.asarray(eps, dtype=jnp.float32)
        safe_total = jnp.maximum(total, jnp.asarray(eps, dtype=jnp.float32))
        normalized = counts / safe_total
        normalized = jnp.where(has_live[..., None], normalized, jnp.zeros_like(normalized))
        return normalized, has_live
    raise ValueError("population_correlation supports normalization='none' or 'total_live'")


def _split_pair_key(key: Any) -> tuple[str, str]:
    if isinstance(key, (tuple, list)) and len(key) == 2:
        return str(key[0]), str(key[1])
    key_s = str(key)
    for separator in _PAIR_SEPARATORS:
        if separator in key_s:
            left, right = key_s.split(separator, 1)
            return left.strip(), right.strip()
    raise ValueError(f"Pair target key {key!r} must use one of ':', '/', '|', or ','")


def _resolve_pair_targets(
    selected_types: Sequence[str],
    target: Any = None,
    pair_targets: Any = None,
) -> tuple[tuple[tuple[str, str], ...], tuple[float, ...]]:
    selected_types = tuple(str(type_name) for type_name in selected_types)
    selected_set = set(selected_types)
    if pair_targets is None and isinstance(target, Mapping):
        pair_targets = target

    if pair_targets is None:
        target_value = 0.0 if target is None else float(target)
        pairs = tuple(combinations(selected_types, 2))
        if not pairs:
            raise ValueError("population_correlation requires at least one selected type pair")
        return pairs, tuple(target_value for _ in pairs)

    if not isinstance(pair_targets, Mapping):
        raise ValueError("population_correlation pair_targets must be a mapping")

    pairs_by_key: dict[tuple[str, str], tuple[tuple[str, str], float]] = {}
    for raw_pair, raw_target in pair_targets.items():
        left, right = _split_pair_key(raw_pair)
        if left == right:
            raise ValueError("population_correlation pair_targets cannot pair a type with itself")
        unknown = [type_name for type_name in (left, right) if type_name not in selected_set]
        if unknown:
            raise ValueError(
                "population_correlation pair_targets must reference selected types"
            )
        canonical = tuple(sorted((left, right)))
        if canonical in pairs_by_key:
            raise ValueError("population_correlation pair_targets contains duplicate unordered pairs")
        pairs_by_key[canonical] = ((left, right), float(raw_target))

    pairs = tuple(pair_target[0] for pair_target in pairs_by_key.values())
    targets = tuple(pair_target[1] for pair_target in pairs_by_key.values())
    if not pairs:
        raise ValueError("population_correlation pair_targets must include at least one pair")
    return pairs, targets


def _pair_indices(
    selected_types: Sequence[str],
    pairs: Sequence[tuple[str, str]],
) -> tuple[tuple[int, int], ...]:
    type_to_index = {str(type_name): idx for idx, type_name in enumerate(selected_types)}
    return tuple((type_to_index[left], type_to_index[right]) for left, right in pairs)


def _window_population_correlations(
    window_values: jnp.ndarray,
    window_valid: jnp.ndarray,
    *,
    pair_indices: jnp.ndarray,
    eps: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    values = window_values.astype(jnp.float32)
    valid = window_valid.astype(jnp.bool_)
    left = pair_indices[:, 0]
    right = pair_indices[:, 1]
    x = values[:, left]
    y = values[:, right]
    x_centered = x - jnp.mean(x, axis=0, keepdims=True)
    y_centered = y - jnp.mean(y, axis=0, keepdims=True)
    var_x = jnp.mean(jnp.square(x_centered), axis=0)
    var_y = jnp.mean(jnp.square(y_centered), axis=0)
    cov = jnp.mean(x_centered * y_centered, axis=0)
    denom = jnp.sqrt(jnp.maximum(var_x * var_y, jnp.asarray(eps, dtype=jnp.float32)))
    correlations = jnp.clip(cov / denom, -1.0, 1.0)
    pair_valid = (
        jnp.all(valid)
        & (var_x > jnp.asarray(eps, dtype=jnp.float32))
        & (var_y > jnp.asarray(eps, dtype=jnp.float32))
    )
    correlations = jnp.where(pair_valid, correlations, jnp.zeros_like(correlations))
    return correlations, pair_valid


def _rolling_population_correlations_and_valid(
    counts: jnp.ndarray,
    *,
    window: int,
    pair_indices: Sequence[tuple[int, int]],
    normalization: str = "none",
    eps: float = 1.0e-6,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    counts = jnp.asarray(counts, dtype=jnp.float32)
    values, valid = _normalize_counts(counts, normalization=normalization, eps=float(eps))
    t_count = counts.shape[0]
    pair_indices_arr = jnp.asarray(pair_indices, dtype=jnp.int32)
    pair_count = int(pair_indices_arr.shape[0])
    if t_count == 0:
        return (
            jnp.zeros((0, counts.shape[1], pair_count), dtype=jnp.float32),
            jnp.zeros((0, counts.shape[1], pair_count), dtype=jnp.bool_),
        )

    pre_values = jnp.zeros((int(window) - 1, counts.shape[1], counts.shape[2]), dtype=jnp.float32)
    pre_valid = jnp.zeros((int(window) - 1, counts.shape[1]), dtype=jnp.bool_)
    padded_values = jnp.concatenate([pre_values, values], axis=0)
    padded_valid = jnp.concatenate([pre_valid, valid], axis=0)
    indices = jnp.arange(t_count, dtype=jnp.int32)[:, None] + jnp.arange(int(window), dtype=jnp.int32)[None, :]
    windows = padded_values[indices]
    valid_windows = padded_valid[indices]
    windows = jnp.swapaxes(windows, 1, 2)
    valid_windows = jnp.swapaxes(valid_windows, 1, 2)

    def _estimate_env(window_values, window_valid):
        return _window_population_correlations(
            window_values,
            window_valid,
            pair_indices=pair_indices_arr,
            eps=float(eps),
        )

    return jax.vmap(jax.vmap(_estimate_env, in_axes=(0, 0)), in_axes=(0, 0))(windows, valid_windows)


def estimate_rolling_population_correlations(
    counts: jnp.ndarray,
    *,
    window: int,
    pair_indices: Sequence[tuple[int, int]],
    normalization: str = "none",
    eps: float = 1.0e-6,
) -> jnp.ndarray:
    """Estimate rolling pairwise Pearson correlations from population counts.

    Args:
        counts: Array with shape ``[T, E, K]``.
        pair_indices: Sequence of ``(left, right)`` selected-type column indices.

    Returns:
        Array with shape ``[T, E, P]``. Insufficient or undefined windows are 0.
    """
    correlations, _valid = _rolling_population_correlations_and_valid(
        counts,
        window=int(window),
        pair_indices=pair_indices,
        normalization=normalization,
        eps=float(eps),
    )
    return correlations


def _population_correlation_reward(
    correlations: jnp.ndarray,
    valid: jnp.ndarray,
    *,
    targets: Sequence[float],
    weight: float,
    permissivity: float,
) -> jnp.ndarray:
    target_values = jnp.asarray(targets, dtype=jnp.float32)
    scale = jnp.maximum(jnp.asarray(permissivity, dtype=jnp.float32), jnp.asarray(1.0e-6, dtype=jnp.float32))
    proximity = jnp.exp(-jnp.abs(correlations.astype(jnp.float32) - target_values) / scale)
    proximity = jnp.where(valid, proximity, jnp.asarray(0.0, dtype=jnp.float32))
    pair_count = jnp.asarray(max(len(tuple(targets)), 1), dtype=jnp.float32)
    return jnp.asarray(weight, dtype=jnp.float32) * jnp.sum(proximity, axis=-1) / pair_count


def make_population_correlation_episode_reward(
    *,
    selected_types: Sequence[str],
    pair_targets: Mapping[Any, float] | None = None,
    target: Any = None,
    weight: float = 1.0,
    permissivity: float = 0.1,
    window: int = 32,
    normalization: str = "none",
    eps: float = 1.0e-6,
    term_index: int = 0,
    burn_in_steps: int = 0,
):
    selected_types = tuple(str(type_name) for type_name in selected_types)
    pairs, targets = _resolve_pair_targets(selected_types, target=target, pair_targets=pair_targets)
    pair_indices = _pair_indices(selected_types, pairs)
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
        correlations, valid = _rolling_population_correlations_and_valid(
            counts,
            window=int(window),
            pair_indices=pair_indices,
            normalization=normalization,
            eps=float(eps),
        )
        reward = _population_correlation_reward(
            correlations,
            valid,
            targets=targets,
            weight=float(weight),
            permissivity=float(permissivity),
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


def build_population_correlation_episode_reward_from_config(
    exp_cfg: Any,
    term_name: str,
    term: Any,
    term_index: int,
):
    if term_name != "population_correlation":
        return None
    rewards_cfg = getattr(exp_cfg, "rewards", None)
    default_burn_in_steps = int(getattr(rewards_cfg, "burn_in_steps", 0) or 0)
    return make_population_correlation_episode_reward(
        selected_types=_selected_trainable_types(exp_cfg, term),
        pair_targets=_term_value(term, "pair_targets", None),
        target=_term_value(term, "target", None),
        weight=_term_float(term, "weight", 1.0),
        permissivity=_term_float(term, "permissivity", 0.1),
        window=_term_int(term, "window", 32),
        normalization=_term_str(term, "normalization", "none"),
        eps=_term_float(term, "eps", 1.0e-6),
        term_index=int(term_index),
        burn_in_steps=_term_int(term, "burn_in_steps", default_burn_in_steps),
    )
