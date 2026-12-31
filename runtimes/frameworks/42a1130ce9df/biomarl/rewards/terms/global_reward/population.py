# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

import jax
import jax.numpy as jnp

from ..agent_reward.interaction import (
    _all_to_all_same_responsibility,
    _density_map_for_types,
    _grid_over_size,
    _normalize_type_names,
    _resolve_world_geometry,
    _state_beta,
    _state_levels,
    _state_responsibility_from_levels,
    local_density_term,
    local_density_ratio_term,
    proximity_kernel_reward,
)
from ..common import resolve_mapping, term_types, term_weight


def _term_list_attr(term, name: str) -> list[str]:
    value = getattr(term, name, None)
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _scalar_term_value(term, name: str, *, required: bool = True, default=None) -> float:
    value = getattr(term, name, default)
    if value is None:
        if required:
            raise ValueError(f"{name} must be provided")
        return default
    if isinstance(value, Mapping):
        raise ValueError(f"{name} must be a numeric scalar")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric scalar") from exc


def _sum_alive_counts(alive_signals, selected_types, *, reward_name: str, role: str):
    total_alive = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in selected_types:
        if type_name not in alive_signals:
            raise KeyError(f"{reward_name} reward requires alive signals for {role} type '{type_name}'")
        total_alive = total_alive + jnp.sum(jnp.asarray(alive_signals[type_name], dtype=jnp.float32))
    return total_alive


def _count_ratio_alive_counts(term, signals, *, reward_name: str):
    numerator_types = _term_list_attr(term, "numerator_types")
    denominator_types = _term_list_attr(term, "denominator_types")
    if not numerator_types:
        raise ValueError(f"{reward_name} reward requires numerator_types")
    if not denominator_types:
        raise ValueError(f"{reward_name} reward requires denominator_types")

    alive_signals = signals.get("alive", {})
    numerator_alive = _sum_alive_counts(
        alive_signals,
        numerator_types,
        reward_name=reward_name,
        role="numerator",
    )
    denominator_alive = _sum_alive_counts(
        alive_signals,
        denominator_types,
        reward_name=reward_name,
        role="denominator",
    )
    return numerator_alive, denominator_alive


def _variable_ratio_target_from_current_field(term, signals, *, reward_name: str):
    numerator_types = _term_list_attr(term, "numerator_types")
    denominator_types = _term_list_attr(term, "denominator_types")
    if not numerator_types:
        raise ValueError(f"{reward_name} reward requires numerator_types")
    if not denominator_types:
        raise ValueError(f"{reward_name} reward requires denominator_types")

    field_cfg = getattr(term, "field", None)
    if field_cfg is None:
        raise ValueError(f"{reward_name} reward requires field")
    field_names = list(signals.get("field_names", ()))
    if not field_names:
        raise ValueError(f"{reward_name} reward requires field_names signal")
    current_values = signals.get("fields")
    if current_values is None:
        raise ValueError(f"{reward_name} reward requires fields signal")
    current_values = jnp.asarray(current_values, dtype=jnp.float32)

    selected_types = list(dict.fromkeys([*numerator_types, *denominator_types]))
    resolved_field_names = [
        resolve_mapping(field_cfg, type_name, default=None)
        for type_name in selected_types
    ]
    if any(field_name is None for field_name in resolved_field_names):
        missing_type = next(
            type_name
            for type_name, field_name in zip(selected_types, resolved_field_names)
            if field_name is None
        )
        raise ValueError(f"{reward_name} reward requires field for type '{missing_type}'")
    unique_field_names = list(dict.fromkeys(str(field_name) for field_name in resolved_field_names))
    if len(unique_field_names) != 1:
        raise ValueError(f"{reward_name} reward requires one shared field across selected types")
    field_name = unique_field_names[0]
    if field_name not in field_names:
        raise ValueError(f"Unknown {reward_name} field '{field_name}'")
    field_idx = field_names.index(field_name)
    if field_idx >= current_values.shape[0]:
        raise ValueError(
            f"{reward_name} reward received inconsistent fields signal length"
        )
    field_value = current_values[field_idx]
    if field_value.ndim > 0:
        field_value = jnp.mean(field_value)
    return jnp.clip(field_value, 0.0, 1.0)


def _selected_clone_counts(signals, selected_types):
    clone_signals = signals.get("clone_id", {})
    alive_signals = signals.get("alive", {})
    clone_parts = []
    alive_parts = []
    for type_name in selected_types:
        clone_ids = clone_signals.get(type_name)
        if clone_ids is None:
            raise KeyError(f"clone-based reward requires clone_id signals for type '{type_name}'")
        alive = alive_signals.get(type_name)
        if alive is None:
            raise KeyError(f"clone-based reward requires alive signals for type '{type_name}'")
        clone_parts.append(jnp.asarray(clone_ids, dtype=jnp.int32))
        alive_parts.append(jnp.asarray(alive, dtype=jnp.bool_))

    if not clone_parts:
        empty = jnp.zeros((0,), dtype=jnp.float32)
        return jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32), empty

    clone_all = jnp.concatenate(clone_parts, axis=0)
    alive_all = jnp.concatenate(alive_parts, axis=0)
    live_count = jnp.sum(alive_all.astype(jnp.float32))
    masked = jnp.where(alive_all, clone_all, jnp.asarray(-1, dtype=jnp.int32))
    sorted_ids = jnp.sort(masked)
    valid = sorted_ids >= 0
    first = jnp.array([True], dtype=jnp.bool_)
    transitions = sorted_ids[1:] != sorted_ids[:-1]
    is_new = valid & jnp.concatenate([first, transitions], axis=0)
    unique_count = jnp.sum(is_new.astype(jnp.float32))
    group_ids = jnp.cumsum(is_new.astype(jnp.int32)) - 1
    group_ids = jnp.where(valid, group_ids, 0)
    counts = jax.ops.segment_sum(
        valid.astype(jnp.float32),
        group_ids,
        num_segments=sorted_ids.shape[0],
    )
    return live_count, unique_count, counts


def _population_event_rate(signals, selected_types, event_signal_name):
    total_events = jnp.asarray(0.0, dtype=jnp.float32)
    total_parent_alive = jnp.asarray(0.0, dtype=jnp.float32)
    for t in selected_types:
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        parent_alive = jnp.asarray(alive_prev, dtype=jnp.float32)
        event_signal = signals.get(event_signal_name, {}).get(t)
        if event_signal is None:
            events = jnp.zeros_like(parent_alive)
        else:
            events = jnp.asarray(event_signal, dtype=jnp.float32)
        total_events = total_events + jnp.sum(events * parent_alive)
        total_parent_alive = total_parent_alive + jnp.sum(parent_alive)
    safe_alive = jnp.maximum(total_parent_alive, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(total_parent_alive > 0, dtype=jnp.float32)
    return (total_events / safe_alive) * has_alive


def elimination_fraction_reward(target_alive):
    """Fraction of eliminated targets: (N_max - alive) / N_max."""
    capacity = target_alive.shape[0]
    if capacity == 0:
        return jnp.array(0.0, dtype=jnp.float32)
    alive_count = jnp.sum(target_alive.astype(jnp.float32))
    denom = jnp.asarray(capacity, dtype=jnp.float32)
    safe_denom = jnp.maximum(denom, jnp.array(1.0, dtype=jnp.float32))
    return (denom - alive_count) / safe_denom


def global_ratio_term(term, signals, types):
    weight = term_weight(term)
    selected_types = term_types(term, types)

    target_cfg = getattr(term, "target", None)
    if isinstance(target_cfg, Mapping):
        target_values = [resolve_mapping(target_cfg, t, default=None) for t in selected_types]
        target_values = [float(v) for v in target_values if v is not None]
        target = sum(target_values) / len(target_values) if target_values else None
    else:
        target = target_cfg
    if target is None:
        raise ValueError("global_ratio reward requires target ratio")

    permissivity_cfg = getattr(term, "permissivity", None)
    if permissivity_cfg is None:
        permissivity_cfg = getattr(term, "sensitivity", None)
    if isinstance(permissivity_cfg, Mapping):
        permissivity_values = [resolve_mapping(permissivity_cfg, t, default=None) for t in selected_types]
        permissivity_values = [float(v) for v in permissivity_values if v is not None]
        permissivity = sum(permissivity_values) / len(permissivity_values) if permissivity_values else 1.0
    else:
        permissivity = permissivity_cfg
    if permissivity is None:
        permissivity = 1.0
    permissivity = max(float(permissivity), 1e-6)

    responsibility_by_type = {}
    alive_by_type = {}
    offsets = {}
    responsibility_parts = []
    alive_parts = []
    offset = 0

    for t in types:
        levels = _state_levels(signals, t, term, require=False)
        if levels is None:
            count = signals["alive"][t].shape[0]
            responsibility = jnp.zeros((count, 2), dtype=jnp.float32)
        else:
            a_level, b_level = levels
            beta = _state_beta(term, t)
            responsibility = _state_responsibility_from_levels(
                jnp.asarray(a_level, dtype=jnp.float32),
                jnp.asarray(b_level, dtype=jnp.float32),
                beta=beta,
            )
        responsibility_by_type[t] = responsibility
        alive = jnp.asarray(signals["alive"][t], dtype=jnp.bool_)
        alive_by_type[t] = alive
        offsets[t] = offset
        offset += responsibility.shape[0]
        responsibility_parts.append(responsibility)
        alive_parts.append(alive)

    responsibility_global = (
        jnp.concatenate(responsibility_parts, axis=0)
        if responsibility_parts
        else jnp.zeros((0, 2), dtype=jnp.float32)
    )
    alive_global = jnp.concatenate(alive_parts, axis=0) if alive_parts else jnp.zeros((0,), dtype=jnp.bool_)

    ratio_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for t in selected_types:
        levels = _state_levels(signals, t, term, require=True)
        if levels is None:
            continue
        responsibility = responsibility_by_type[t]
        idx = signals.get("neighbors_prev_idx", {}).get(t)
        mask = signals.get("neighbors_prev_mask", {}).get(t)
        if idx is None or mask is None or idx.shape[1] == 0:
            start = offsets[t]
            self_indices = start + jnp.arange(responsibility.shape[0], dtype=jnp.int32)
            same, total = _all_to_all_same_responsibility(
                responsibility,
                responsibility_global,
                alive_global,
                self_indices,
            )
        else:
            neighbor_responsibility = responsibility_global[idx]
            mask_f = jnp.asarray(mask, dtype=jnp.float32)
            same = jnp.sum(responsibility[:, None, :] * neighbor_responsibility, axis=-1) * mask_f
            total = jnp.sum(mask_f, axis=1)

        same_sum = same if same.ndim == 1 else jnp.sum(same, axis=1)
        safe_total = jnp.maximum(total, jnp.asarray(1.0, dtype=jnp.float32))
        ratio = (same_sum / safe_total) * jnp.asarray(total > 0, dtype=jnp.float32)
        alive = alive_by_type[t].astype(jnp.float32)
        ratio_sum = ratio_sum + jnp.sum(ratio * alive)
        alive_count = alive_count + jnp.sum(alive)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0, dtype=jnp.float32)
    mean_ratio = (ratio_sum / safe_alive_count) * has_alive
    target = jnp.asarray(float(target), dtype=jnp.float32)
    permissivity = jnp.asarray(permissivity, dtype=jnp.float32)
    return weight * jnp.exp(-jnp.abs(mean_ratio - target) / permissivity) * has_alive


def count_ratio_term(term, signals, _types):
    weight = term_weight(term)
    numerator_alive, denominator_alive = _count_ratio_alive_counts(
        term,
        signals,
        reward_name="count_ratio",
    )

    target = jnp.asarray(_scalar_term_value(term, "target"), dtype=jnp.float32)
    permissivity = jnp.asarray(_scalar_term_value(term, "permissivity"), dtype=jnp.float32)
    has_denominator = jnp.asarray(denominator_alive > 0.0, dtype=jnp.float32)
    safe_denominator = jnp.maximum(denominator_alive, jnp.asarray(1.0, dtype=jnp.float32))
    observed_ratio = numerator_alive / safe_denominator
    reward = weight * jnp.exp(-jnp.abs(observed_ratio - target) / permissivity)
    return reward * has_denominator


def variable_count_ratio_term(term, signals, _types):
    weight = term_weight(term)
    target = _variable_ratio_target_from_current_field(
        term,
        signals,
        reward_name="variable_count_ratio",
    )

    numerator_alive, denominator_alive = _count_ratio_alive_counts(
        term,
        signals,
        reward_name="variable_count_ratio",
    )

    permissivity = jnp.asarray(_scalar_term_value(term, "permissivity"), dtype=jnp.float32)
    has_denominator = jnp.asarray(denominator_alive > 0.0, dtype=jnp.float32)
    safe_denominator = jnp.maximum(denominator_alive, jnp.asarray(1.0, dtype=jnp.float32))
    observed_ratio = numerator_alive / safe_denominator
    reward = weight * jnp.exp(-jnp.abs(observed_ratio - target) / permissivity)
    return reward * has_denominator


def capacity_count_ratio_term(term, signals, _types):
    weight = term_weight(term)
    numerator_alive, denominator_alive = _count_ratio_alive_counts(
        term,
        signals,
        reward_name="capacity_count_ratio",
    )

    target = jnp.asarray(_scalar_term_value(term, "target"), dtype=jnp.float32)
    capacity = jnp.asarray(_scalar_term_value(term, "capacity"), dtype=jnp.float32)
    permissivity = jnp.asarray(_scalar_term_value(term, "permissivity"), dtype=jnp.float32)
    complement_alive = denominator_alive - numerator_alive
    effective_denominator = numerator_alive + capacity - complement_alive
    has_effective_denominator = jnp.asarray(effective_denominator > 0.0, dtype=jnp.float32)
    safe_denominator = jnp.maximum(effective_denominator, jnp.asarray(1.0, dtype=jnp.float32))
    observed_ratio = numerator_alive / safe_denominator
    reward = weight * jnp.exp(-jnp.abs(observed_ratio - target) / permissivity)
    return reward * has_effective_denominator


def variable_capacity_count_ratio_term(term, signals, _types):
    weight = term_weight(term)
    target = _variable_ratio_target_from_current_field(
        term,
        signals,
        reward_name="variable_capacity_count_ratio",
    )
    numerator_alive, denominator_alive = _count_ratio_alive_counts(
        term,
        signals,
        reward_name="variable_capacity_count_ratio",
    )

    capacity = jnp.asarray(_scalar_term_value(term, "capacity"), dtype=jnp.float32)
    permissivity = jnp.asarray(_scalar_term_value(term, "permissivity"), dtype=jnp.float32)
    complement_alive = denominator_alive - numerator_alive
    effective_denominator = numerator_alive + capacity - complement_alive
    has_effective_denominator = jnp.asarray(effective_denominator > 0.0, dtype=jnp.float32)
    safe_denominator = jnp.maximum(effective_denominator, jnp.asarray(1.0, dtype=jnp.float32))
    observed_ratio = numerator_alive / safe_denominator
    reward = weight * jnp.exp(-jnp.abs(observed_ratio - target) / permissivity)
    return reward * has_effective_denominator


def clonal_diversity_term(term, signals, types):
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    live_count, unique_count, _counts = _selected_clone_counts(signals, selected_types)
    has_live = jnp.asarray(live_count > 0.0, dtype=jnp.float32)
    safe_live = jnp.maximum(live_count, jnp.asarray(1.0, dtype=jnp.float32))
    return weight * (unique_count / safe_live) * has_live


def clonal_entropy_term(term, signals, types):
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    live_count, unique_count, counts = _selected_clone_counts(signals, selected_types)
    has_live = jnp.asarray(live_count > 0.0, dtype=jnp.float32)
    multi_clone = jnp.asarray(unique_count > 1.0, dtype=jnp.float32)
    safe_live = jnp.maximum(live_count, jnp.asarray(1.0, dtype=jnp.float32))
    probs = counts / safe_live
    probs_safe = jnp.maximum(probs, jnp.asarray(1e-12, dtype=jnp.float32))
    entropy = -jnp.sum(jnp.where(counts > 0.0, probs * jnp.log(probs_safe), 0.0))
    normalizer = jnp.log(jnp.maximum(unique_count, jnp.asarray(2.0, dtype=jnp.float32)))
    normalized_entropy = entropy / normalizer
    return weight * normalized_entropy * has_live * multi_clone


def global_local_density_term(term, signals, types):
    selected_types = list(term_types(term, types))
    if not selected_types:
        return jnp.asarray(0.0, dtype=jnp.float32)

    outputs = local_density_term(term, signals, types)
    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for target_type, (_, per_agent_rewards) in zip(selected_types, outputs):
        reward_sum = reward_sum + jnp.sum(jnp.asarray(per_agent_rewards, dtype=jnp.float32))
        alive_mask = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
        alive_count = alive_count + jnp.sum(alive_mask)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    return (reward_sum / safe_alive_count)


def global_spatial_density_deviation_term(term, signals, types):
    """Return negative mean absolute density error over the complete grid."""
    weight = jnp.asarray(term_weight(term), dtype=jnp.float32)
    selected_types = list(term_types(term, types))
    source_types = _normalize_type_names(getattr(term, "source_types", None))
    if not source_types:
        source_types = selected_types
    if not source_types:
        raise ValueError(
            "global_spatial_density_deviation reward requires source_types"
        )

    for source_type in source_types:
        if source_type not in types:
            raise KeyError(
                "global_spatial_density_deviation reward includes unknown source "
                f"type '{source_type}'"
            )
        if source_type not in signals.get("pos", {}):
            raise KeyError(
                "global_spatial_density_deviation reward missing position signals "
                f"for source type '{source_type}'"
            )
        if source_type not in signals.get("alive", {}):
            raise KeyError(
                "global_spatial_density_deviation reward missing alive signals "
                f"for source type '{source_type}'"
            )

    kernel = getattr(term, "kernel", None)
    kernel_name = "gaussian" if kernel is None else str(kernel).lower()
    if kernel_name != "gaussian":
        raise ValueError(
            "global_spatial_density_deviation reward only supports gaussian "
            f"kernel, got '{kernel}'"
        )

    radius = _scalar_term_value(term, "radius")
    if radius <= 0.0:
        raise ValueError(
            "global_spatial_density_deviation reward radius must be > 0"
        )
    target = _scalar_term_value(term, "target")
    if target < 0.0:
        raise ValueError(
            "global_spatial_density_deviation reward target must be >= 0"
        )

    world_dim, world_grid, world_size = _resolve_world_geometry(signals)
    grid_over_size = _grid_over_size(world_grid, world_size, world_dim)
    smoothed_occupancy, _center_weight = _density_map_for_types(
        signals,
        source_types,
        radius=radius,
        world_dim=world_dim,
        world_grid=world_grid,
        world_size=world_size,
        grid_over_size=grid_over_size,
    )

    cell_measure = 1.0
    for axis in range(world_dim):
        cell_measure *= world_size[axis] / world_grid[axis]
    density_map = smoothed_occupancy / jnp.asarray(
        cell_measure,
        dtype=jnp.float32,
    )
    mean_absolute_deviation = jnp.mean(
        jnp.abs(density_map - jnp.asarray(target, dtype=jnp.float32))
    )
    return -weight * mean_absolute_deviation


def global_local_density_ratio_term(term, signals, types):
    selected_types = list(term_types(term, types))
    if not selected_types:
        denominator_types = _term_list_attr(term, "denominator_types")
        selected_types = denominator_types
    if not selected_types:
        return jnp.asarray(0.0, dtype=jnp.float32)

    outputs = local_density_ratio_term(term, signals, types)
    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for target_type, (_, per_agent_rewards) in zip(selected_types, outputs):
        reward_sum = reward_sum + jnp.sum(jnp.asarray(per_agent_rewards, dtype=jnp.float32))
        alive_mask = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
        alive_count = alive_count + jnp.sum(alive_mask)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    return (reward_sum / safe_alive_count) * has_alive


def global_proximity_term(term, signals, types):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("global_proximity reward requires target_type")
    if target_type not in signals.get("pos", {}):
        raise KeyError(f"global_proximity reward missing position signals for target_type '{target_type}'")
    if target_type not in signals.get("alive", {}):
        raise KeyError(f"global_proximity reward missing alive signals for target_type '{target_type}'")

    radius = float(getattr(term, "radius", None) or 1.0)
    target_pos = signals["pos"][target_type]
    target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.bool_)
    use_periodic = bool(getattr(term, "periodic", False))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        if len(world_size_tuple) < target_pos.shape[1]:
            raise KeyError("global_proximity periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[: target_pos.shape[1]], dtype=target_pos.dtype)
    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for type_name in term_types(term, types):
        if type_name not in signals.get("pos", {}):
            raise KeyError(f"global_proximity reward missing position signals for type '{type_name}'")
        if type_name not in signals.get("alive", {}):
            raise KeyError(f"global_proximity reward missing alive signals for type '{type_name}'")
        actor_pos = signals["pos"][type_name]
        actor_alive = jnp.asarray(signals["alive"][type_name], dtype=jnp.bool_)
        if use_periodic:
            per_agent = _periodic_proximity_kernel_reward(
                actor_pos,
                target_pos,
                actor_alive,
                target_alive,
                radius,
                world_size,
            )
        else:
            per_agent = proximity_kernel_reward(actor_pos, target_pos, actor_alive, target_alive, radius)
        alive_f = actor_alive.astype(jnp.float32)
        reward_sum = reward_sum + jnp.sum(per_agent * alive_f)
        alive_count = alive_count + jnp.sum(alive_f)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    return weight * (reward_sum / safe_alive_count) * has_alive


def global_fraction_near_target_term(term, signals, types):
    """Reward the fraction of selected live agents within a radius of any live target."""
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("global_fraction_near_target reward requires target_type")
    if target_type not in signals.get("pos", {}):
        raise KeyError(
            f"global_fraction_near_target reward missing position signals for target_type '{target_type}'"
        )
    if target_type not in signals.get("alive", {}):
        raise KeyError(
            f"global_fraction_near_target reward missing alive signals for target_type '{target_type}'"
        )

    radius = float(getattr(term, "radius", None) or 1.0)
    target_cfg = getattr(term, "target", None)
    threshold = float(target_cfg if target_cfg is not None else 0.75)
    permissivity_cfg = getattr(term, "permissivity", None)
    permissivity = float(permissivity_cfg if permissivity_cfg is not None else 0.05)
    radius = max(radius, 1e-6)
    permissivity = max(permissivity, 1e-6)
    target_pos = signals["pos"][target_type]
    target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.bool_)
    use_periodic = bool(getattr(term, "periodic", False))
    world_size = None
    if use_periodic:
        world_size_tuple = tuple(signals.get("world_size", ()))
        if len(world_size_tuple) < target_pos.shape[1]:
            raise KeyError("global_fraction_near_target periodic reward requires world_size signal")
        world_size = jnp.asarray(world_size_tuple[: target_pos.shape[1]], dtype=target_pos.dtype)

    near_count = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in term_types(term, types):
        if type_name not in signals.get("pos", {}):
            raise KeyError(
                f"global_fraction_near_target reward missing position signals for type '{type_name}'"
            )
        if type_name not in signals.get("alive", {}):
            raise KeyError(
                f"global_fraction_near_target reward missing alive signals for type '{type_name}'"
            )
        actor_pos = signals["pos"][type_name]
        actor_alive = jnp.asarray(signals["alive"][type_name], dtype=jnp.bool_)
        min_dist = _min_distance_to_live_target(
            actor_pos,
            target_pos,
            target_alive,
            use_periodic=use_periodic,
            world_size=world_size,
        )
        alive_f = actor_alive.astype(jnp.float32)
        near = jnp.asarray(min_dist <= radius, dtype=jnp.float32) * alive_f
        near_count = near_count + jnp.sum(near)
        alive_count = alive_count + jnp.sum(alive_f)

    safe_alive_count = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0.0, dtype=jnp.float32)
    fraction = (near_count / safe_alive_count) * has_alive

    threshold_value = jnp.asarray(threshold, dtype=jnp.float32)
    permissivity_value = jnp.asarray(permissivity, dtype=jnp.float32)
    zero = jnp.asarray(0.0, dtype=jnp.float32)
    one = jnp.asarray(1.0, dtype=jnp.float32)
    raw = jax.nn.sigmoid((fraction - threshold_value) / permissivity_value)
    start = jax.nn.sigmoid((zero - threshold_value) / permissivity_value)
    end = jax.nn.sigmoid((one - threshold_value) / permissivity_value)
    normalizer = jnp.maximum(end - start, jnp.asarray(1e-6, dtype=jnp.float32))
    normalized = (raw - start) / normalizer
    return weight * jnp.clip(normalized, 0.0, 1.0) * has_alive


def _min_distance_to_live_target(actor_pos, target_pos, target_alive, *, use_periodic, world_size):
    if actor_pos.shape[1] == 0 or target_pos.shape[0] == 0:
        return jnp.full((actor_pos.shape[0],), jnp.inf, dtype=jnp.float32)
    diffs = actor_pos[:, None, :] - target_pos[None, :, :]
    if use_periodic:
        size = jnp.asarray(world_size, dtype=actor_pos.dtype)
        safe_size = jnp.maximum(size, jnp.asarray(1e-6, dtype=actor_pos.dtype))
        diffs = jnp.mod(diffs + 0.5 * safe_size, safe_size) - 0.5 * safe_size
    dist2 = jnp.sum(diffs * diffs, axis=-1)
    eps2 = jnp.asarray(1e-12, dtype=actor_pos.dtype)
    dist = jnp.where(dist2 > 0.0, jnp.sqrt(jnp.maximum(dist2, eps2)), 0.0)
    masked = jnp.where(target_alive[None, :], dist, jnp.asarray(jnp.inf, dtype=dist.dtype))
    return jnp.min(masked, axis=1).astype(jnp.float32)


def _periodic_proximity_kernel_reward(actor_pos, target_pos, actor_alive, target_alive, radius, world_size):
    """Exponential-distance proximity reward using minimum-image periodic distances."""
    if actor_pos.shape[1] == 0 or target_pos.shape[0] == 0:
        return jnp.zeros((actor_pos.shape[0],), dtype=jnp.float32)
    radius_safe = jnp.asarray(max(float(radius), 1e-6), dtype=actor_pos.dtype)
    size = jnp.asarray(world_size, dtype=actor_pos.dtype)
    safe_size = jnp.maximum(size, jnp.asarray(1e-6, dtype=actor_pos.dtype))
    diffs = actor_pos[:, None, :] - target_pos[None, :, :]
    diffs = jnp.mod(diffs + 0.5 * safe_size, safe_size) - 0.5 * safe_size
    dist2 = jnp.sum(diffs * diffs, axis=-1)
    eps2 = jnp.asarray(1e-12, dtype=actor_pos.dtype)
    dist = jnp.where(dist2 > 0.0, jnp.sqrt(jnp.maximum(dist2, eps2)), 0.0)
    kernel = jnp.exp(-dist / radius_safe)
    mask = (actor_alive[:, None] & target_alive[None, :]).astype(kernel.dtype)
    kernel = kernel * mask
    reward = jnp.max(kernel, axis=1)
    return reward.astype(jnp.float32)


def field_exponential_term(term, signals, types):
    weight = term_weight(term)
    field_cfg = getattr(term, "field", None)
    if field_cfg is None:
        raise ValueError("field_exponential reward requires field")
    permissivity_cfg = getattr(term, "permissivity", None)
    if permissivity_cfg is None:
        raise ValueError("field_exponential reward requires permissivity")
    target_cfg = getattr(term, "target", None)

    field_names = list(signals.get("field_names", ()))
    if not field_names:
        raise ValueError("field_exponential reward requires field_names signal")
    if getattr(term, "field_aggregation", None) == "full":
        fields = signals.get("fields")
        if fields is None:
            raise ValueError("full field_exponential reward requires fields signal")
        fields = jnp.asarray(fields, dtype=jnp.float32)
        per_type_rewards = []
        for t in term_types(term, types):
            field_name = resolve_mapping(field_cfg, t, default=None)
            if field_name is None:
                continue
            if field_name not in field_names:
                raise ValueError(f"Unknown field_exponential field '{field_name}' for type '{t}'")
            field_idx = field_names.index(field_name)
            if field_idx >= fields.shape[0]:
                continue
            permissivity = resolve_mapping(permissivity_cfg, t, default=None)
            if permissivity is None:
                raise ValueError(f"field_exponential reward requires permissivity for type '{t}'")
            permissivity = jnp.maximum(
                jnp.asarray(permissivity, dtype=jnp.float32),
                jnp.asarray(1e-6, dtype=jnp.float32),
            )
            target = jnp.asarray(resolve_mapping(target_cfg, t, default=0.0), dtype=jnp.float32)
            mean_error = jnp.mean(jnp.abs(fields[field_idx] - target))
            per_type_rewards.append(jnp.exp(-mean_error / permissivity))
        if not per_type_rewards:
            return jnp.asarray(0.0, dtype=jnp.float32)
        return weight * jnp.mean(jnp.stack(per_type_rewards))

    field_samples = signals.get("field_values", {})

    reward_sum = jnp.asarray(0.0, dtype=jnp.float32)
    alive_count = jnp.asarray(0.0, dtype=jnp.float32)

    for t in term_types(term, types):
        field_name = resolve_mapping(field_cfg, t, default=None)
        if field_name is None:
            continue
        if field_name not in field_names:
            raise ValueError(f"Unknown field_exponential field '{field_name}' for type '{t}'")
        samples_for_type = field_samples.get(t)
        if samples_for_type is None or samples_for_type.shape[1] == 0:
            continue
        field_idx = field_names.index(field_name)
        if field_idx >= samples_for_type.shape[1]:
            continue

        permissivity = resolve_mapping(permissivity_cfg, t, default=None)
        if permissivity is None:
            raise ValueError(f"field_exponential reward requires permissivity for type '{t}'")
        permissivity = jnp.maximum(
            jnp.asarray(permissivity, dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        target = jnp.asarray(resolve_mapping(target_cfg, t, default=0.0), dtype=jnp.float32)

        field_vals = jnp.asarray(samples_for_type[:, field_idx], dtype=jnp.float32)
        alive = signals.get("alive_prev", {}).get(t)
        if alive is None:
            alive = signals["alive"][t]
        alive = jnp.asarray(alive, dtype=jnp.float32)
        per_agent = jnp.exp(-jnp.abs(field_vals - target) / permissivity) * alive
        reward_sum = reward_sum + jnp.sum(per_agent)
        alive_count = alive_count + jnp.sum(alive)

    safe_alive = jnp.maximum(alive_count, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(alive_count > 0, dtype=jnp.float32)
    return weight * (reward_sum / safe_alive) * has_alive


def _population_target_override_from_field(
    term,
    signals,
    types,
    *,
    reward_name: str,
    value_signal_name: str,
    clamp_to_capacity: bool,
):
    field_cfg = getattr(term, "field", None)
    if field_cfg is None:
        raise ValueError(f"{reward_name} reward requires field")
    field_names = list(signals.get("field_names", ()))
    if not field_names:
        raise ValueError(f"{reward_name} reward requires field_names signal")
    values = signals.get(value_signal_name)
    if values is None:
        raise ValueError(f"{reward_name} reward requires {value_signal_name} signal")
    values = jnp.asarray(values, dtype=jnp.float32)

    raw_source_types = getattr(term, "source_types", None)
    if raw_source_types is None:
        source_types_cfg = None
    elif isinstance(raw_source_types, str):
        source_types_cfg = [raw_source_types]
    else:
        source_types_cfg = list(raw_source_types)

    target_override = {}
    alive_signals = signals.get("alive", {})
    for t in term_types(term, types):
        field_name = resolve_mapping(field_cfg, t, default=None)
        if field_name is None:
            raise ValueError(f"{reward_name} reward requires field for type '{t}'")
        if field_name not in field_names:
            raise ValueError(f"Unknown {reward_name} field '{field_name}' for type '{t}'")
        field_idx = field_names.index(field_name)
        if field_idx >= values.shape[0]:
            raise ValueError(
                f"{reward_name} reward received inconsistent {value_signal_name} signal length"
            )

        field_value = values[field_idx]
        if field_value.ndim > 0:
            field_value = jnp.mean(field_value)
        target_value = jnp.maximum(
            jnp.rint(field_value),
            jnp.asarray(0.0, dtype=jnp.float32),
        )

        if clamp_to_capacity:
            source_types = [t] if not source_types_cfg else list(dict.fromkeys(source_types_cfg))
            capacity = jnp.asarray(0.0, dtype=jnp.float32)
            for source_type in source_types:
                alive = alive_signals.get(source_type)
                if alive is None:
                    raise KeyError(
                        f"{reward_name} reward source_types includes unknown type '{source_type}'"
                    )
                capacity = capacity + jnp.asarray(jnp.asarray(alive).shape[0], dtype=jnp.float32)
            target_value = jnp.minimum(target_value, capacity)

        target_override[t] = target_value

    return target_override


def proliferation_term(term, signals, types):
    return _proliferation_core(term, signals, types, zero_bistable=False)


def population_band_term(term, signals, types):
    """Reward populations whose live count lies within a target band.

    ``target`` is the center of the band and ``permissivity`` is its absolute
    half-width. Both endpoints are inclusive. The returned value is binary per
    selected type: ``weight`` inside the band and zero outside it.
    """
    weight = term_weight(term)
    target_cfg = getattr(term, "target", None)
    half_width_cfg = getattr(term, "permissivity", None)
    if half_width_cfg is None:
        raise ValueError("population_band reward requires permissivity")

    total = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in term_types(term, types):
        target_value = resolve_mapping(target_cfg, type_name, default=None)
        if target_value is None:
            raise ValueError(
                f"population_band reward requires target for type '{type_name}'"
            )
        half_width_value = resolve_mapping(
            half_width_cfg,
            type_name,
            default=None,
        )
        if half_width_value is None:
            raise ValueError(
                f"population_band reward requires permissivity for type '{type_name}'"
            )
        if type_name not in signals.get("alive", {}):
            raise KeyError(
                f"population_band reward requires alive signals for type '{type_name}'"
            )

        live_count = jnp.sum(
            jnp.asarray(signals["alive"][type_name], dtype=jnp.float32)
        )
        target = jnp.asarray(target_value, dtype=jnp.float32)
        half_width = jnp.maximum(
            jnp.asarray(half_width_value, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        in_band = jnp.abs(live_count - target) <= half_width
        total = total + weight * jnp.asarray(in_band, dtype=jnp.float32)
    return total


def variable_population_size_term(term, signals, types):
    target_override = _population_target_override_from_field(
        term,
        signals,
        types,
        reward_name="variable_population_size",
        value_signal_name="initial_field_values",
        clamp_to_capacity=False,
    )

    return _proliferation_core(
        term,
        signals,
        types,
        zero_bistable=False,
        target_override=target_override,
        term_name="variable_population_size",
    )


def dynamic_population_size_term(term, signals, types):
    target_override = _population_target_override_from_field(
        term,
        signals,
        types,
        reward_name="dynamic_population_size",
        value_signal_name="fields",
        clamp_to_capacity=True,
    )

    return _proliferation_core(
        term,
        signals,
        types,
        zero_bistable=False,
        target_override=target_override,
        term_name="dynamic_population_size",
    )


def zero_bistable_control_term(term, signals, types):
    return _proliferation_core(term, signals, types, zero_bistable=True)


def _proliferation_core(
    term,
    signals,
    types,
    *,
    zero_bistable: bool,
    target_override: Mapping[str, jnp.ndarray] | None = None,
    term_name: str = "proliferation",
):
    weight = term_weight(term)
    permissivity_cfg = getattr(term, "permissivity", None)
    if permissivity_cfg is None:
        permissivity_cfg = getattr(term, "sensitivity", None)
    initial_alive_signals = signals.get("initial_alive", {})
    threshold_cfg = getattr(term, "threshold", None) if zero_bistable else None
    raw_source_types = getattr(term, "source_types", None)
    if raw_source_types is None:
        source_types_cfg = None
    elif isinstance(raw_source_types, str):
        source_types_cfg = [raw_source_types]
    else:
        source_types_cfg = list(raw_source_types)
    total = jnp.asarray(0.0, dtype=jnp.float32)
    for t in term_types(term, types):
        permissivity_val = resolve_mapping(permissivity_cfg, t, default=None)
        # Backward compatibility with the previous fixed exp_sharpness=0.5:
        # exp(-0.5 * diff) == exp(-diff / 2.0)
        if permissivity_val is None:
            permissivity_val = 2.0
        permissivity = jnp.maximum(
            jnp.asarray(permissivity_val, dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        source_types = [t] if not source_types_cfg else list(dict.fromkeys(source_types_cfg))
        for source_type in source_types:
            if source_type not in signals.get("alive", {}):
                raise KeyError(
                    f"{term_name} reward source_types includes unknown type '{source_type}'"
                )

        alive_now_parts = [
            jnp.asarray(signals["alive"][source_type], dtype=jnp.float32)
            for source_type in source_types
        ]
        alive_now = jnp.concatenate(alive_now_parts, axis=0)

        def _get_signal(key, default):
            mapping = signals.get(key)
            if isinstance(mapping, Mapping) and t in mapping:
                return jnp.asarray(mapping[t], dtype=jnp.float32)
            return jnp.asarray(default, dtype=jnp.float32)

        if not source_types_cfg:
            alive_prev = _get_signal("alive_prev", alive_now)
        else:
            alive_prev_parts = []
            for source_type, alive_now_part in zip(source_types, alive_now_parts):
                mapping = signals.get("alive_prev")
                if isinstance(mapping, Mapping) and source_type in mapping:
                    alive_prev_parts.append(jnp.asarray(mapping[source_type], dtype=jnp.float32))
                else:
                    alive_prev_parts.append(alive_now_part)
            alive_prev = jnp.concatenate(alive_prev_parts, axis=0)

        count_prev = alive_prev.sum()
        count = alive_now.sum()
        if target_override is not None and t in target_override:
            target = jnp.asarray(target_override[t], dtype=jnp.float32)
        else:
            target_cfg = getattr(term, "target", None)
            target_val = resolve_mapping(target_cfg, t)
            if target_val is None:
                raise ValueError(f"Missing {term_name} target for type '{t}'")
            target = jnp.asarray(target_val, dtype=jnp.float32)
        bistable_boundary = 0.0
        if zero_bistable:
            threshold_val = resolve_mapping(threshold_cfg, t)
            if threshold_val is None:
                raise ValueError(f"Missing zero bistable control threshold for type '{t}'")
            initial_alive = None
            if isinstance(initial_alive_signals, Mapping):
                initial_alive = initial_alive_signals.get(t)
            if initial_alive is None:
                raise ValueError(f"Missing initial alive mask for type '{t}' in zero bistable control reward")
            initial_alive = jnp.asarray(initial_alive, dtype=jnp.float32)
            initial_count = count_prev
            threshold = jnp.asarray(threshold_val, dtype=jnp.float32)
            target = jnp.where(initial_count <= threshold, jnp.asarray(1.0, dtype=jnp.float32), target)
            bistable_boundary = jnp.where(
                jnp.logical_and((target < threshold), (count > threshold)), -20.0, 0.0
            )
            bistable_boundary = jnp.where(
                jnp.logical_and((target > threshold), (count < threshold)), -20.0, bistable_boundary
            )
        diff = jnp.abs(count - target)
        raw_bonus = weight * jnp.exp(-diff / permissivity)
        if term_name == "dynamic_population_size":
            exp_bonus = 2 * raw_bonus - 1
        else:
            exp_bonus = raw_bonus
        exp_bonus = exp_bonus + bistable_boundary
        total = total + exp_bonus
    return total


def proliferation_rate_term(term, signals, types):
    """Global scalar reward equal to the fraction of parent agents that proliferated.

    The value is: (number of agents that proliferated or differentiated)
                  / (total number of parent agents alive during the step across
                     all selected types).
    """
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    return weight * _population_event_rate(signals, selected_types, "birth_parent")


def death_rate_term(term, signals, types):
    """Global scalar reward equal to the fraction of parent agents that died."""
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    return weight * _population_event_rate(signals, selected_types, "death_by_type")


def lifecycle_mutant_death_bonus_term(term, signals, types):
    """Fixed global bonus for each lifecycle-mutant death this step."""
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    death_signals = signals.get("death_by_type", {})
    mutant_prev_signals = signals.get("lifecycle_mutant_prev", {})
    total_mutant_deaths = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in selected_types:
        deaths = death_signals.get(type_name)
        mutant_prev = mutant_prev_signals.get(type_name)
        if deaths is None:
            raise KeyError(
                "lifecycle_mutant_death_bonus reward requires death_by_type "
                f"signals for type '{type_name}'"
            )
        if mutant_prev is None:
            raise KeyError(
                "lifecycle_mutant_death_bonus reward requires "
                f"lifecycle_mutant_prev signals for type '{type_name}'"
            )
        total_mutant_deaths = total_mutant_deaths + jnp.sum(
            jnp.asarray(deaths, dtype=jnp.bool_)
            & jnp.asarray(mutant_prev, dtype=jnp.bool_)
        )
    return weight * total_mutant_deaths


def wildtype_purity_term(term, signals, types):
    """Centered live wild-type fraction; extinction and mutant-only are negative."""
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    alive_signals = signals.get("alive", {})
    mutant_signals = signals.get("lifecycle_mutant", {})
    total_alive = jnp.asarray(0.0, dtype=jnp.float32)
    total_wildtype = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in selected_types:
        alive = alive_signals.get(type_name)
        mutant = mutant_signals.get(type_name)
        if alive is None:
            raise KeyError(
                f"wildtype_purity reward requires alive signals for type '{type_name}'"
            )
        if mutant is None:
            raise KeyError(
                "wildtype_purity reward requires lifecycle_mutant signals "
                f"for type '{type_name}'"
            )
        alive = jnp.asarray(alive, dtype=jnp.bool_)
        mutant = jnp.asarray(mutant, dtype=jnp.bool_)
        total_alive = total_alive + jnp.sum(alive)
        total_wildtype = total_wildtype + jnp.sum(alive & ~mutant)

    safe_alive = jnp.maximum(total_alive, jnp.asarray(1.0, dtype=jnp.float32))
    purity = jnp.where(total_alive > 0.0, total_wildtype / safe_alive, 0.0)
    return weight * (2.0 * purity - 1.0)


def production_cost_term(term, signals, types):
    """Global scalar reward equal to the mean per-agent production rate across alive agents.

    The value is: -weight * (total production across all selected types)
                  / (total number of alive agents across all selected types).
    """
    weight = term_weight(term)
    prod_signals = signals.get("production_rates", {})

    total_production = jnp.asarray(0.0, dtype=jnp.float32)
    total_alive = jnp.asarray(0.0, dtype=jnp.float32)
    for t in term_types(term, types):
        if t not in prod_signals:
            continue
        rates = jnp.asarray(prod_signals[t], dtype=jnp.float32)
        if rates.ndim == 0:
            continue
        alive_prev = jnp.asarray(signals["alive_prev"][t], dtype=jnp.float32)
        total_production = total_production + jnp.sum(rates * alive_prev)
        total_alive = total_alive + jnp.sum(alive_prev)

    safe_alive = jnp.maximum(total_alive, jnp.asarray(1.0, dtype=jnp.float32))
    return -weight * (total_production / safe_alive)


def endocytosis_overuse_term(term, signals, types):
    """Penalize unsafe aggregate endocytosis pressure on any single field.

    The monitored quantity is the summed endocytosis-rate usage per world field
    across the selected types during the current step. The penalty is zero below
    `threshold` and then rises smoothly via a softplus-shaped excess penalty.
    """
    weight = term_weight(term)
    threshold = jnp.asarray(_scalar_term_value(term, "threshold"), dtype=jnp.float32)
    beta = jnp.asarray(_scalar_term_value(term, "beta", required=False, default=0.1), dtype=jnp.float32)
    beta = jnp.maximum(beta, jnp.asarray(1e-6, dtype=jnp.float32))
    field_name = getattr(term, "field", None)
    endo_signals = signals.get("endocytosis_rates", {})

    total_by_field = None
    for t in term_types(term, types):
        rates = endo_signals.get(t)
        if rates is None:
            continue
        rates = jnp.asarray(rates, dtype=jnp.float32)
        if rates.ndim != 2 or rates.shape[1] == 0:
            continue
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        alive_prev = jnp.asarray(alive_prev, dtype=jnp.float32)[:, None]
        type_total = jnp.sum(rates * alive_prev, axis=0)
        if total_by_field is None:
            total_by_field = jnp.zeros_like(type_total)
        total_by_field = total_by_field + type_total

    if total_by_field is None or total_by_field.shape[0] == 0:
        return jnp.asarray(0.0, dtype=jnp.float32)

    if field_name:
        field_names = tuple(signals.get("field_names", ()))
        if field_name not in field_names:
            raise ValueError(f"endocytosis_overuse reward requires known field '{field_name}'")
        field_idx = field_names.index(field_name)
        monitored = total_by_field[field_idx]
    else:
        monitored = jnp.max(total_by_field)

    excess = jnp.maximum(monitored - threshold, jnp.asarray(0.0, dtype=jnp.float32))
    penalty = beta * (
        jax.nn.softplus(excess / beta)
        - jnp.asarray(jnp.log(2.0), dtype=jnp.float32)
    )
    return -weight * penalty


def elimination_fraction_term(term, signals, _types):
    return _elimination_fraction_core(term, signals, sign=1.0, name="elimination_fraction")


def damage_penalty_term(term, signals, _types):
    return _elimination_fraction_core(term, signals, sign=-1.0, name="damage_penalty")


def population_damage_hinge_term(term, signals, types):
    """Penalize only population-count deviation beyond an inclusive safe band.

    ``target`` is the band center, ``threshold`` is its absolute half-width,
    and ``capacity`` is the positive normalization constant.  For each selected
    type the contribution is

    ``-weight * max(abs(live_count - target) - threshold, 0) / capacity``.
    """
    weight = term_weight(term)
    target_cfg = getattr(term, "target", None)
    threshold = _scalar_term_value(term, "threshold")
    normalization = _scalar_term_value(term, "capacity")
    if threshold < 0.0:
        raise ValueError("population_damage_hinge threshold must be >= 0")
    if normalization <= 0.0:
        raise ValueError("population_damage_hinge capacity must be > 0")

    total = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in term_types(term, types):
        target_value = resolve_mapping(target_cfg, type_name, default=None)
        if target_value is None:
            raise ValueError(
                f"population_damage_hinge reward requires target for type '{type_name}'"
            )
        if type_name not in signals.get("alive", {}):
            raise KeyError(
                "population_damage_hinge reward requires alive signals for "
                f"type '{type_name}'"
            )
        live_count = jnp.sum(
            jnp.asarray(signals["alive"][type_name], dtype=jnp.float32)
        )
        deviation = jnp.abs(
            live_count - jnp.asarray(target_value, dtype=jnp.float32)
        )
        excess = jnp.maximum(
            deviation - jnp.asarray(threshold, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        total = total - weight * excess / jnp.asarray(
            normalization,
            dtype=jnp.float32,
        )
    return total


def _elimination_fraction_core(term, signals, *, sign: float, name: str):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError(f"{name} reward requires target_type")
    if target_type not in signals.get("alive", {}):
        raise KeyError(f"{name} reward requires alive signals for target_type '{target_type}'")
    fraction = elimination_fraction_reward(
        jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
    )
    return sign * weight * fraction


def target_alive_penalty_term(term, signals, _types):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("target_alive_penalty reward requires target_type")
    if target_type not in signals.get("alive", {}):
        raise KeyError(f"target_alive_penalty reward requires alive signals for target_type '{target_type}'")
    target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
    capacity = target_alive.shape[0]
    denom = jnp.maximum(jnp.asarray(capacity, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32))
    alive_fraction = jnp.sum(target_alive) / denom
    return -weight * alive_fraction


def target_capacity_penalty_term(term, signals, _types):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("target_capacity_penalty reward requires target_type")
    if target_type not in signals.get("alive", {}):
        raise KeyError(f"target_capacity_penalty reward requires alive signals for target_type '{target_type}'")
    target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
    capacity = target_alive.shape[0]
    alive_count = jnp.sum(target_alive)
    capacity_val = jnp.asarray(capacity, dtype=target_alive.dtype)
    at_capacity = jnp.logical_and(capacity_val > 0, alive_count >= capacity_val)
    at_capacity_val = jnp.asarray(at_capacity, dtype=target_alive.dtype)
    return -weight * at_capacity_val


def boundary_term(term, signals, _types):
    weight = term_weight(term)
    condition = getattr(term, "boundary_condition", None) or "either"
    if condition not in {"min", "max", "either"}:
        raise ValueError("boundary reward boundary_condition must be one of 'min', 'max', or 'either'")

    selected_types = list(term_types(term, _types))
    if not selected_types:
        target_type = getattr(term, "target_type", None)
        if target_type is None:
            raise ValueError("boundary reward requires types or target_type")
        selected_types = [target_type]

    total_hits = jnp.asarray(0.0, dtype=jnp.float32)
    for target_type in selected_types:
        if target_type not in signals.get("alive", {}):
            raise KeyError(f"boundary reward requires alive signals for target type '{target_type}'")
        target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
        capacity = target_alive.shape[0]
        alive_count = jnp.sum(target_alive)
        capacity_val = jnp.asarray(capacity, dtype=target_alive.dtype)
        at_min = jnp.logical_and(capacity_val > 0, alive_count <= 0.0)
        at_max = jnp.logical_and(capacity_val > 0, alive_count >= capacity_val)

        if condition == "min":
            hit = at_min
        elif condition == "max":
            hit = at_max
        else:
            hit = jnp.logical_or(at_min, at_max)
        total_hits = total_hits + jnp.asarray(hit, dtype=target_alive.dtype)

    return -weight * total_hits


def bystander_clearance_penalty_term(term, signals, _types):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError("bystander_clearance_penalty reward requires target_type")
    if target_type not in signals.get("alive", {}):
        raise KeyError(f"bystander_clearance_penalty reward requires alive signals for target_type '{target_type}'")
    target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
    capacity = target_alive.shape[0]
    alive_count = jnp.sum(target_alive)
    capacity_val = jnp.asarray(capacity, dtype=target_alive.dtype)
    extinct = jnp.logical_and(capacity_val > 0, alive_count <= 0.0)
    extinct_val = jnp.asarray(extinct, dtype=target_alive.dtype)
    return -weight * extinct_val
