# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, Tuple, List, Any, Optional
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import math
import warnings
import jax, jax.numpy as jnp
import jax.nn as jnn
import jax.lax as lax
import flax.struct as struct
from ..core.state import EnvState, PopulationState, AgentBiochem, FreeList, StepCache
from ..core.action_scoring import (
    LIFECYCLE_BIRTH_BIT,
    LIFECYCLE_DEATH_BIT,
    LIFECYCLE_DIFFERENTIATE_BIT,
    set_lifecycle_score_bit,
)
from ..core.perturbations import (
    MutationState,
    init_mutation_state,
    apply_action_scale_mutations,
    apply_channel_mutations,
    apply_one_hot_channel_mutations,
    apply_lifecycle_mutations,
    apply_policy_mutation,
    enforce_pinning,
    focal_overlap_mask,
    sample_focal_center,
)
from ..core.neighbors import NeighborGeometry, build_neighbor_geometry, build_neighbor_list_cache
from ..core.contacts import reduce_neighbors
from ..core.fields import (
    central_grad_2d,
    diffuse_decay_1d,
    diffuse_decay_2d,
    implicit_lod_coefficients_1d,
    implicit_lod_coefficients_2d,
    implicit_lod_decay_1d_with_coefficients,
    implicit_lod_decay_2d_with_coefficients,
    spectral_neumann_coefficients_1d,
    spectral_neumann_coefficients_2d,
    spectral_neumann_decay_1d_with_coefficients,
    spectral_neumann_decay_2d_with_coefficients,
    spectral_wrap_decay_1d_with_kernel,
    spectral_wrap_decay_2d_with_kernel,
    spectral_wrap_kernel_1d,
    spectral_wrap_kernel_2d,
)
from ..core.biochem_update import update_surface, update_secreted_internal, update_receptors
from ..core.exogenous import (
    compute_surface_density,
    compute_surface_occupancy,
    gaussian_blur_circular,
    gaussian_kernel1d,
    resolve_exogenous_functions,
)
from ..core.surface_mechanics import surface_mechanics_pair_strengths
from ...rewards.compose import (
    compose_global_reward,
    compose_reward_packs,
    reward_packs_to_agent_dicts,
)
from ...rewards.registry import (
    RewardRegistry,
    builtin_reward_registry,
    resolve_reward_registry,
)
from ...config.schemas import ExperimentCfg
from ...utils.biophysics import (
    base_rate_cap_from_policy_params,
    default_cell_radius_from_config,
    resolve_biophysical_constraints,
    type_caps_from_resolved_metadata,
)
from ...utils.lifecycle import (
    duration_in_unit,
    refractory_mask,
)
from ...utils.validate import resolve_differentiate_child_names, validate_experiment
from .execution_plan import build_step_execution_plan
from .population_features import PopulationFeatureLayout, PopulationSharedFeatureLayout
from .reward_signals import analyze_reward_signal_usage

_BIOCHEM_DTYPE = jnp.float32
_POPULATION_DTYPE = jnp.float32
_SPATIAL_DTYPE = jnp.float32
_RECEPTOR_INIT_EPS = jnp.float32(1.0)
# Small random receptor baseline to avoid zero-gradient starts.
_RECEPTOR_INIT_JITTER = jnp.float32(0.1)
_ACTION_SCALE_HEADS = (
    "surface_prod",
    "surface_decay",
    "secreted_prod",
    "secreted_decay",
    "secreted_release",
    "receptor_prod",
    "receptor_decay",
    "field_endocytosis",
)
_ACTION_SCALE_FIELD_PAIRS = tuple(
    (f"{head}_mask", f"{head}_val")
    for head in _ACTION_SCALE_HEADS
)
_ACTION_SCALE_HEAD_SALTS = {
    head: idx + 101
    for idx, head in enumerate(_ACTION_SCALE_HEADS)
}


def _focal_event_group_id(name: str) -> tuple[int, int]:
    """Stable identity independent of Python hash randomization and other groups."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big"), int.from_bytes(digest[4:8], "big")


def _focal_event_group_key(key, group_id: tuple[int, int]):
    for word in group_id:
        key = jax.random.fold_in(key, word)
    return key


def _sample_pinned_lifecycle_event(
    action: jnp.ndarray,
    lifecycle_mask: jnp.ndarray,
    key: jnp.ndarray,
) -> jnp.ndarray:
    """Sample pinned lifecycle probabilities without resampling policy actions."""
    pinned_probability = jnp.clip(action.astype(jnp.float32), 0.0, 1.0)
    pinned_event = (
        jax.random.uniform(key, action.shape, dtype=jnp.float32)
        < pinned_probability
    )
    return jnp.where(
        lifecycle_mask.astype(jnp.bool_),
        pinned_event,
        action > 0.5,
    )


def _maximally_spaced_tf_means(state_count: int, tf_dim: int) -> jnp.ndarray:
    """Return centered TF means with pairwise distances as equal as geometry allows.

    A regular simplex gives exact equidistance when ``K <= tf_dim + 1``.
    Otherwise a deterministic real-Fourier projection provides a symmetric
    approximation. The centered geometry is uniformly scaled so its nearest
    boundary clearance equals half its nearest pairwise distance, maximizing
    the radius of equal non-overlapping neighborhoods for the chosen shape.
    """
    state_count = int(state_count)
    tf_dim = int(tf_dim)
    if state_count <= 0:
        raise ValueError(f"state_count must be > 0, got {state_count}")
    if tf_dim <= 0:
        return jnp.zeros((state_count, 0), dtype=jnp.float32)
    if state_count == 1:
        return jnp.full((1, tf_dim), 0.5, dtype=jnp.float32)

    if state_count <= tf_dim + 1:
        simplex_dim = state_count - 1
        radius_scale = math.sqrt(state_count / simplex_dim)
        simplex = []
        for row_idx in range(state_count):
            row = []
            for col_idx in range(simplex_dim):
                denom = math.sqrt((col_idx + 1) * (col_idx + 2))
                if row_idx <= col_idx:
                    value = 1.0 / denom
                elif row_idx == col_idx + 1:
                    value = -(col_idx + 1) / denom
                else:
                    value = 0.0
                row.append(radius_scale * value)
            simplex.append(row)

        # A truncated orthonormal DCT basis embeds the simplex across every TF
        # dimension while preserving all pairwise distances.
        basis = []
        for dim_idx in range(tf_dim):
            row = []
            for basis_idx in range(simplex_dim):
                if basis_idx == 0:
                    value = 1.0 / math.sqrt(tf_dim)
                else:
                    value = math.sqrt(2.0 / tf_dim) * math.cos(
                        math.pi * (dim_idx + 0.5) * basis_idx / tf_dim
                    )
                row.append(value)
            basis.append(row)
        raw = [
            [
                sum(
                    simplex[state_idx][axis_idx] * basis[dim_idx][axis_idx]
                    for axis_idx in range(simplex_dim)
                )
                for dim_idx in range(tf_dim)
            ]
            for state_idx in range(state_count)
        ]
    elif tf_dim == 1:
        # More than two points cannot be pairwise equidistant on a line.
        raw = [
            [-1.0 + 2.0 * state_idx / (state_count - 1)]
            for state_idx in range(state_count)
        ]
    else:
        # Real Fourier modes give a deterministic, centered, symmetric
        # projection when a regular simplex cannot fit in the TF dimension.
        columns = []
        for frequency in range(1, state_count // 2 + 1):
            if 2 * frequency == state_count:
                columns.append(
                    [
                        math.cos(2.0 * math.pi * frequency * state_idx / state_count)
                        / math.sqrt(state_count)
                        for state_idx in range(state_count)
                    ]
                )
            else:
                norm = math.sqrt(2.0 / state_count)
                columns.append(
                    [
                        norm * math.cos(2.0 * math.pi * frequency * state_idx / state_count)
                        for state_idx in range(state_count)
                    ]
                )
                columns.append(
                    [
                        norm * math.sin(2.0 * math.pi * frequency * state_idx / state_count)
                        for state_idx in range(state_count)
                    ]
                )
            if len(columns) >= tf_dim:
                break
        raw = [
            [columns[dim_idx][state_idx] for dim_idx in range(tf_dim)]
            for state_idx in range(state_count)
        ]

    max_abs_coordinate = max(abs(value) for row in raw for value in row)
    min_pairwise_distance = min(
        math.sqrt(
            sum(
                (raw[left_idx][dim_idx] - raw[right_idx][dim_idx]) ** 2
                for dim_idx in range(tf_dim)
            )
        )
        for left_idx in range(state_count)
        for right_idx in range(left_idx)
    )
    scale = 0.5 / (max_abs_coordinate + 0.5 * min_pairwise_distance)
    means = [
        [0.5 + scale * value for value in row]
        for row in raw
    ]
    return jnp.asarray(means, dtype=jnp.float32)


def _select_numeric_param(val, type_name: str):
    """Return a float value for the given reward parameter and type, or 0.0."""
    if isinstance(val, Mapping):
        val = val.get(type_name, val.get("default"))
    if val is None:
        return 0.0
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def _reward_features_for_type(rewards_cfg, type_name: str):
    """Collect numeric reward parameters for a type as (names, values)."""
    if rewards_cfg is None or not getattr(rewards_cfg, "terms", None):
        return (), jnp.zeros((0,), dtype=_POPULATION_DTYPE)
    param_keys = ("weight", "target", "threshold", "radius", "birth_cost")
    names: List[str] = []
    values: List[float] = []
    for term_name in sorted(rewards_cfg.terms.keys()):
        term = rewards_cfg.terms[term_name]
        for key in param_keys:
            raw = getattr(term, key, None)
            if raw is None and isinstance(term, Mapping):
                raw = term.get(key)
            names.append(f"reward:{term_name}:{key}")
            values.append(_select_numeric_param(raw, type_name))
    return tuple(names), jnp.array(values, dtype=_POPULATION_DTYPE)


def _true_indices(mask: jnp.ndarray, size: int, *, fill_value: int = 0) -> jnp.ndarray:
    """Return true indices padded to a fixed static length."""
    if size == 0:
        return jnp.zeros((0,), dtype=jnp.int32)
    return jnp.nonzero(mask, size=size, fill_value=fill_value)[0].astype(jnp.int32)


def _freelist_take_slots(
    stack: jnp.ndarray,
    top: jnp.ndarray,
    take: jnp.ndarray,
    invalid: int,
    *,
    out_size: Optional[int] = None,
) -> jnp.ndarray:
    """Return a padded list of slots taken from the freelist tail."""
    stack_len = stack.shape[0]
    size = stack_len if out_size is None else out_size
    if size == 0:
        return jnp.zeros((0,), dtype=jnp.int32)
    if stack_len == 0:
        return jnp.full((size,), jnp.asarray(invalid, dtype=jnp.int32), dtype=jnp.int32)
    rel = jnp.arange(size, dtype=jnp.int32)
    start = jnp.asarray(top, dtype=jnp.int32) - jnp.asarray(take, dtype=jnp.int32)
    pos = jnp.clip(start + rel, 0, stack_len - 1)
    slots = jnp.take(stack, pos, mode="clip")
    invalid_idx = jnp.asarray(invalid, dtype=slots.dtype)
    return jnp.where(rel < take, slots, invalid_idx)


def _freelist_append_indices(stack: jnp.ndarray, top: jnp.ndarray, indices: jnp.ndarray, count: jnp.ndarray) -> jnp.ndarray:
    """Append padded indices onto the freelist tail."""
    stack_len = stack.shape[0]
    if stack_len == 0:
        return stack
    rel = jnp.arange(stack_len, dtype=jnp.int32)
    write_pos = jnp.where(rel < count, jnp.asarray(top, dtype=jnp.int32) + rel, stack_len)
    return stack.at[write_pos].set(indices, mode="drop")


def _scatter_rows(base: jnp.ndarray, row_indices: jnp.ndarray, row_values: jnp.ndarray) -> jnp.ndarray:
    """Row-wise scatter update that drops out-of-bounds sentinel indices."""
    if base.ndim == 0 or base.shape[0] == 0:
        return base
    values = jnp.asarray(row_values, dtype=base.dtype)
    return base.at[row_indices].set(values, mode="drop")


def _map_action_scale_state(action_scale, mask_fn, value_fn):
    updates = {}
    for mask_field, value_field in _ACTION_SCALE_FIELD_PAIRS:
        updates[mask_field] = mask_fn(getattr(action_scale, mask_field))
        updates[value_field] = value_fn(getattr(action_scale, value_field))
    return action_scale.replace(**updates)


def _copy_action_scale_rows(action_scale, row_indices: jnp.ndarray, source_indices: jnp.ndarray):
    updates = {}
    for mask_field, value_field in _ACTION_SCALE_FIELD_PAIRS:
        mask = getattr(action_scale, mask_field)
        value = getattr(action_scale, value_field)
        updates[mask_field] = _scatter_rows(mask, row_indices, mask[source_indices])
        updates[value_field] = _scatter_rows(value, row_indices, value[source_indices])
    return action_scale.replace(**updates)


def _reset_action_scale_rows(action_scale, row_indices: jnp.ndarray):
    updates = {}
    row_count = row_indices.shape[0]
    for mask_field, value_field in _ACTION_SCALE_FIELD_PAIRS:
        mask = getattr(action_scale, mask_field)
        value = getattr(action_scale, value_field)
        updates[mask_field] = _scatter_rows(
            mask,
            row_indices,
            jnp.zeros((row_count, mask.shape[1]), dtype=mask.dtype),
        )
        updates[value_field] = _scatter_rows(
            value,
            row_indices,
            jnp.zeros((row_count, value.shape[1]), dtype=value.dtype),
        )
    return action_scale.replace(**updates)


def _compact_indices(values: jnp.ndarray, valid_mask: jnp.ndarray, *, fill_value: int = 0) -> jnp.ndarray:
    """Compact valid entries into a fixed-length prefix."""
    size = values.shape[0]
    if size == 0:
        return jnp.zeros((0,), dtype=jnp.int32)
    rank = jnp.cumsum(valid_mask.astype(jnp.int32)) - 1
    dest = jnp.where(valid_mask, rank, size)
    base = jnp.full((size,), jnp.asarray(fill_value, dtype=values.dtype), dtype=values.dtype)
    return base.at[dest].set(values, mode="drop")


def _append_prefix_indices(base: jnp.ndarray, prefix_count: jnp.ndarray, indices: jnp.ndarray, count: jnp.ndarray) -> jnp.ndarray:
    """Append padded indices after an occupied prefix."""
    size = base.shape[0]
    write_len = indices.shape[0]
    if size == 0 or write_len == 0:
        return base
    rel = jnp.arange(write_len, dtype=jnp.int32)
    dest = jnp.where(rel < count, jnp.asarray(prefix_count, dtype=jnp.int32) + rel, size)
    return base.at[dest].set(indices, mode="drop")


def _build_birth_channel_copy_map(parent_names: tuple[str, ...], child_names: tuple[str, ...]) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return child->parent channel indices plus the parent-channel split mask."""
    parent_lookup = {name: idx for idx, name in enumerate(parent_names)}
    child_to_parent = tuple(parent_lookup.get(name, -1) for name in child_names)
    matched_parent = frozenset(idx for idx in child_to_parent if idx >= 0)
    parent_split_mask = tuple(idx in matched_parent for idx in range(len(parent_names)))
    return (
        jnp.asarray(child_to_parent, dtype=jnp.int32),
        jnp.asarray(parent_split_mask, dtype=jnp.bool_),
    )


def _copy_split_same_type_channel(
    values: jnp.ndarray,
    parent_idx_safe: jnp.ndarray,
    realized_parent_idx: jnp.ndarray,
    child_slots: jnp.ndarray,
) -> jnp.ndarray:
    """Split one same-type channel matrix across parent and child births."""
    if values.ndim != 2 or values.shape[1] == 0:
        return values
    half_rows = values[parent_idx_safe] * jnp.asarray(0.5, dtype=values.dtype)
    return values.at[realized_parent_idx].set(half_rows, mode="drop").at[child_slots].set(half_rows, mode="drop")


def _split_birth_channel_rows(
    parent_values: jnp.ndarray,
    parent_row_indices: jnp.ndarray,
    child_to_parent_idx: jnp.ndarray,
    parent_split_mask: jnp.ndarray,
    default_child_rows: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute split parent rows plus child rows for a birth event batch."""
    event_len = parent_row_indices.shape[0]
    parent_dim = parent_values.shape[1]
    if parent_values.shape[0] == 0:
        empty_parent = jnp.zeros((event_len, parent_dim), dtype=parent_values.dtype)
        return empty_parent, default_child_rows

    safe_parent_rows = jnp.clip(parent_row_indices, 0, jnp.maximum(parent_values.shape[0] - 1, 0))
    selected_parent_rows = parent_values[safe_parent_rows]
    half = jnp.asarray(0.5, dtype=parent_values.dtype)
    split_parent_rows = jnp.where(
        parent_split_mask[None, :],
        selected_parent_rows * half,
        selected_parent_rows,
    )

    child_dim = default_child_rows.shape[1]
    if child_dim == 0 or parent_dim == 0:
        return split_parent_rows, default_child_rows

    safe_child_to_parent = jnp.clip(child_to_parent_idx, 0, jnp.maximum(parent_dim - 1, 0))
    copied_child_rows = jnp.take(selected_parent_rows, safe_child_to_parent, axis=1)
    copied_child_rows = (copied_child_rows * half).astype(default_child_rows.dtype)
    child_rows = jnp.where(child_to_parent_idx[None, :] >= 0, copied_child_rows, default_child_rows)
    return split_parent_rows, child_rows


def _remove_dead_from_alive_metadata(
    alive_idx: jnp.ndarray,
    alive_count: jnp.ndarray,
    die_mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Remove dead slots from the packed alive-index prefix."""
    size = alive_idx.shape[0]
    if size == 0:
        return alive_idx, jnp.asarray(0, dtype=jnp.int32)
    rel = jnp.arange(size, dtype=jnp.int32)
    prefix_mask = rel < alive_count
    safe_slots = jnp.clip(alive_idx, 0, jnp.maximum(size - 1, 0))
    keep_mask = prefix_mask & ~die_mask[safe_slots]
    next_alive_idx = _compact_indices(alive_idx, keep_mask, fill_value=0)
    next_alive_count = jnp.sum(keep_mask.astype(jnp.int32))
    return next_alive_idx, next_alive_count


def _select_live_parent_slots(
    alive_idx: jnp.ndarray,
    alive_count: jnp.ndarray,
    parent_mask: jnp.ndarray,
    *,
    invalid: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compact parent slots from the packed alive-index prefix."""
    size = alive_idx.shape[0]
    if size == 0:
        return alive_idx, jnp.asarray(0, dtype=jnp.int32)
    rel = jnp.arange(size, dtype=jnp.int32)
    valid_mask = (rel < alive_count) & parent_mask
    parent_idx = _compact_indices(alive_idx, valid_mask, fill_value=invalid)
    parent_count = jnp.sum(valid_mask.astype(jnp.int32))
    return parent_idx, parent_count


def _contact_reduce_0d(
    channel_vals: jnp.ndarray,
    all_alive: jnp.ndarray,
    *,
    start: int,
    count: int,
    reducer: str,
    quantile: float = 0.5,
) -> jnp.ndarray:
    """Exact 0D all-to-all contact reduction over all other alive agents."""
    if count <= 0:
        return jnp.zeros((0,), dtype=channel_vals.dtype)

    total_agents = channel_vals.shape[0]
    self_idx = start + jnp.arange(count, dtype=jnp.int32)
    self_alive = all_alive[self_idx]
    alive_f = all_alive.astype(channel_vals.dtype)
    total_alive = jnp.sum(all_alive.astype(jnp.int32))
    others_count_i = total_alive - self_alive.astype(jnp.int32)
    others_count = others_count_i.astype(channel_vals.dtype)

    if reducer == "count":
        return jnp.where(self_alive, others_count, jnp.zeros_like(others_count))

    total = jnp.sum(channel_vals * alive_f)
    self_vals = channel_vals[self_idx]
    summed = total - jnp.where(self_alive, self_vals, jnp.zeros_like(self_vals))
    if reducer == "sum":
        return jnp.where(self_alive, summed, jnp.zeros_like(summed))
    if reducer == "mean":
        safe = jnp.maximum(others_count, jnp.asarray(1.0, dtype=channel_vals.dtype))
        mean = summed / safe
        return jnp.where(others_count_i > 0, mean, jnp.zeros_like(mean))
    if reducer == "max":
        if total_agents <= 1:
            return jnp.zeros((count,), dtype=channel_vals.dtype)
        masked = jnp.where(all_alive, channel_vals, jnp.asarray(-jnp.inf, dtype=channel_vals.dtype))
        top_vals, top_idx = lax.top_k(masked, 2)
        top1_val = top_vals[0]
        top1_idx = top_idx[0]
        top2_val = top_vals[1]
        use_top1 = (~self_alive) | (self_idx != top1_idx)
        result = jnp.where(use_top1, top1_val, top2_val)
        result = jnp.where(others_count_i > 0, result, jnp.zeros_like(result))
        result = jnp.where(jnp.isfinite(result), result, jnp.zeros_like(result))
        return result.astype(channel_vals.dtype)
    if reducer == "quantile":
        all_idx = jnp.arange(total_agents, dtype=jnp.int32)
        other_mask = all_alive[None, :] & (all_idx[None, :] != self_idx[:, None]) & self_alive[:, None]
        gathered = jnp.where(other_mask, channel_vals[None, :], jnp.asarray(jnp.inf, dtype=channel_vals.dtype))
        gathered = jnp.sort(gathered, axis=1)
        q = int(quantile * (gathered.shape[1] - 1))
        result = gathered[:, q]
        result = jnp.where(jnp.isfinite(result), result, jnp.zeros_like(result))
        return result.astype(channel_vals.dtype)
    raise ValueError(f"unknown reducer {reducer}")


def _surface_exposure_0d(
    values_all: jnp.ndarray,
    all_alive: jnp.ndarray,
    *,
    start: int,
    count: int,
) -> jnp.ndarray:
    """Exact 0D all-to-all surface exposure over all other alive agents."""
    if count <= 0:
        return jnp.zeros((0, values_all.shape[1]), dtype=values_all.dtype)
    self_idx = start + jnp.arange(count, dtype=jnp.int32)
    self_alive = all_alive[self_idx]
    alive_f = all_alive.astype(values_all.dtype)[:, None]
    totals = jnp.sum(values_all * alive_f, axis=0)
    self_vals = values_all[self_idx]
    exposure = totals[None, :] - jnp.where(self_alive[:, None], self_vals, jnp.zeros_like(self_vals))
    return jnp.where(self_alive[:, None], exposure, jnp.zeros_like(exposure))


def _geometry_weighted_exposure_sum_and_weight(
    cache: StepCache,
    values_all: jnp.ndarray,
    *,
    start: int,
    count: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return weighted neighbor sums and total weights for batched channels."""
    if count <= 0:
        width = values_all.shape[1] if values_all.ndim == 2 else 1
        return (
            jnp.zeros((0, width), dtype=values_all.dtype),
            jnp.zeros((0, 1), dtype=values_all.dtype),
        )
    idx = cache.geometry_idx
    mask = cache.geometry_mask
    weight = cache.geometry_weight
    if idx is None or mask is None or weight is None or idx.shape[1] == 0:
        width = values_all.shape[1] if values_all.ndim == 2 else 1
        return (
            jnp.zeros((count, width), dtype=values_all.dtype),
            jnp.zeros((count, 1), dtype=values_all.dtype),
        )
    values = values_all if values_all.ndim == 2 else values_all[:, None]
    idx_t = idx[start : start + count]
    mask_t = mask[start : start + count]
    weight_t = jnp.where(mask_t, weight[start : start + count], 0.0).astype(values.dtype)
    gathered = values[idx_t]
    numerator = jnp.sum(weight_t[..., None] * gathered, axis=1)
    denominator = jnp.sum(weight_t, axis=1, keepdims=True)
    return numerator, denominator


def _geometry_weighted_exposure(
    cache: StepCache,
    values_all: jnp.ndarray,
    *,
    start: int,
    count: int,
    normalize: bool = True,
    eps: float = 1e-6,
) -> jnp.ndarray:
    """Adhesion-weighted neighbor exposure over the shared geometry cache."""
    numerator, denominator = _geometry_weighted_exposure_sum_and_weight(
        cache,
        values_all,
        start=start,
        count=count,
    )
    if not normalize:
        return numerator
    denominator = jnp.maximum(
        denominator,
        jnp.asarray(eps, dtype=numerator.dtype),
    )
    return numerator / denominator


def _geometry_weighted_direction(
    cache: StepCache,
    values_all: jnp.ndarray,
    *,
    start: int,
    count: int,
    eps: float = 1e-6,
) -> jnp.ndarray:
    """Adhesion-weighted directional contact features over the shared geometry cache."""
    if count <= 0:
        width = values_all.shape[1] if values_all.ndim == 2 else 1
        dim = 0 if cache.geometry_dx is None else cache.geometry_dx.shape[-1]
        return jnp.zeros((0, width, dim), dtype=values_all.dtype)
    idx = cache.geometry_idx
    mask = cache.geometry_mask
    weight = cache.geometry_weight
    dx = cache.geometry_dx
    d = cache.geometry_d
    if (
        idx is None
        or mask is None
        or weight is None
        or dx is None
        or d is None
        or idx.shape[1] == 0
    ):
        width = values_all.shape[1] if values_all.ndim == 2 else 1
        dim = 0 if dx is None else dx.shape[-1]
        return jnp.zeros((count, width, dim), dtype=values_all.dtype)
    values = values_all if values_all.ndim == 2 else values_all[:, None]
    idx_t = idx[start : start + count]
    mask_t = mask[start : start + count]
    weight_t = jnp.where(mask_t, weight[start : start + count], 0.0).astype(values.dtype)
    dx_t = dx[start : start + count].astype(values.dtype)
    d_t = d[start : start + count].astype(values.dtype)
    gathered = values[idx_t]
    ligand_weight = weight_t[..., None] * gathered
    safe_d = jnp.maximum(d_t[..., None], jnp.asarray(eps, dtype=values.dtype))
    unit = dx_t / safe_d
    numerator = jnp.einsum("nkc,nkd->ncd", ligand_weight, unit)
    denom = jnp.sum(ligand_weight, axis=1)[..., None]
    denom = jnp.maximum(denom, jnp.asarray(eps, dtype=values.dtype))
    return numerator / denom


def _field_totals(fields: jnp.ndarray, voxel_measure: float = 1.0) -> jnp.ndarray:
    """Return per-field physical amounts over the spatial grid."""
    if fields.ndim <= 1:
        return fields.astype(fields.dtype)
    axes = tuple(range(1, fields.ndim))
    measure = jnp.asarray(voxel_measure, dtype=fields.dtype)
    return (jnp.sum(fields, axis=axes) * measure).astype(fields.dtype)


def _field_means(fields: jnp.ndarray) -> jnp.ndarray:
    """Return per-field spatial means; in 0D this is the field value."""
    if fields.ndim <= 1:
        return fields.astype(fields.dtype)
    axes = tuple(range(1, fields.ndim))
    return jnp.mean(fields, axis=axes).astype(fields.dtype)


def _sample_receptor_init(key, n_agents: int, n_receptors: int) -> jnp.ndarray:
    """Draw small positive receptor concentrations with per-agent variation."""
    if n_receptors == 0:
        return jnp.zeros((n_agents, 0), dtype=_BIOCHEM_DTYPE)
    base = jnp.full((n_agents, n_receptors), _RECEPTOR_INIT_EPS, dtype=_BIOCHEM_DTYPE)
    noise = jax.random.uniform(
        key,
        (n_agents, n_receptors),
        minval=-_RECEPTOR_INIT_JITTER,
        maxval=_RECEPTOR_INIT_JITTER,
        dtype=_BIOCHEM_DTYPE,
    )
    return jnp.clip(base + noise, min=jnp.float32(1e-6))


def _mutation_value_bounds(values: jnp.ndarray, candidate_idx: jnp.ndarray, alive_mask: jnp.ndarray, nonneg: bool):
    """Compute per-channel lower/upper bounds for mutation sampling."""
    if candidate_idx.shape[0] == 0:
        zeros = jnp.zeros((0,), values.dtype)
        return zeros, zeros
    sub = values[:, candidate_idx]
    live = alive_mask[:, None]
    sub_alive = jnp.where(live, sub, jnp.asarray(-jnp.inf, dtype=values.dtype))
    vmax = jnp.max(sub_alive, axis=0)
    vmax = jnp.where(jnp.isfinite(vmax), vmax, jnp.array(1.0, values.dtype))
    if nonneg:
        vmin = jnp.zeros_like(vmax)
    else:
        sub_alive_min = jnp.where(live, sub, jnp.asarray(jnp.inf, dtype=values.dtype))
        vmin = jnp.min(sub_alive_min, axis=0)
        vmin = jnp.where(jnp.isfinite(vmin), vmin, jnp.zeros_like(vmin))
    vmax = jnp.maximum(vmax, vmin + jnp.array(1e-6, values.dtype))
    return vmin, vmax


def _mutation_sampler(
    mode: str,
    values: jnp.ndarray,
    candidate_idx: jnp.ndarray,
    alive_mask: jnp.ndarray,
    nonneg: bool,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
):
    """Build a value sampler for the requested mutation mode."""
    if mode == "knockout":
        dtype = values.dtype
        def sampler(key, shape):
            del key
            return jnp.zeros(shape, dtype=dtype)
        return sampler

    if mode not in ("sampled", "lower quintile", "upper quintile"):
        raise ValueError(f"Unsupported mutation mode '{mode}'")

    vmin, vmax = _mutation_value_bounds(values, candidate_idx, alive_mask, nonneg)
    if min_value is not None:
        vmin = jnp.full_like(vmin, jnp.asarray(float(min_value), dtype=vmin.dtype))
    if max_value is not None:
        vmax = jnp.full_like(vmax, jnp.asarray(float(max_value), dtype=vmax.dtype))
    span = vmax - vmin
    quintile = span * jnp.asarray(0.2, dtype=vmin.dtype)
    if mode == "lower quintile":
        low = vmin
        high = jnp.minimum(vmin + quintile, vmax)
    elif mode == "upper quintile":
        high = vmax
        low = jnp.maximum(vmax - quintile, vmin)
    else:  # "sampled"
        low, high = vmin, vmax
    epsilon = jnp.asarray(1e-6, dtype=values.dtype)
    high = jnp.maximum(high, low + epsilon)

    def sampler(key, shape):
        u = jax.random.uniform(key, shape, dtype=values.dtype)
        return low[None, :] + (high[None, :] - low[None, :]) * u

    return sampler


def _apply_configured_channel_mutations(
    rng,
    values,
    mask,
    pinned_vals,
    candidate_idx,
    per_step_prob,
    per_agent_prob,
    mode,
    alive_mask,
    nonneg,
    *,
    active_value=1.0,
    eligible_agents=None,
    allow_remutation=False,
    min_value=None,
    max_value=None,
):
    if mode == "one_hot":
        return apply_one_hot_channel_mutations(
            rng,
            values,
            mask,
            pinned_vals,
            candidate_idx,
            per_step_prob,
            per_agent_prob,
            active_value=active_value,
            eligible_agents=eligible_agents,
            allow_remutation=allow_remutation,
        )
    sampler = _mutation_sampler(
        mode,
        values,
        candidate_idx,
        alive_mask,
        nonneg,
        min_value=min_value,
        max_value=max_value,
    )
    return apply_channel_mutations(
        rng,
        values,
        mask,
        pinned_vals,
        candidate_idx,
        per_step_prob,
        per_agent_prob,
        sampler,
        eligible_agents=eligible_agents,
        allow_remutation=allow_remutation,
    )


def _observation_mutation_sampler(mode: str, scales: jnp.ndarray, candidate_idx: jnp.ndarray, dtype) -> Any:
    """Build a sampler for clone-fixed observation mutation deltas."""
    if mode == "gaussian":
        sigma = scales[candidate_idx].astype(jnp.float32) * jnp.asarray(0.5, dtype=jnp.float32)

        def sampler(key, shape):
            noise = jax.random.normal(key, shape, dtype=jnp.float32)
            return (noise * sigma[None, :]).astype(dtype)

        return sampler

    if mode == "lognormal":
        gain_std = scales[candidate_idx].astype(jnp.float32) * jnp.asarray(0.5, dtype=jnp.float32)
        log_var = jnp.log1p(jnp.square(gain_std))
        log_std = jnp.sqrt(log_var)

        def sampler(key, shape):
            noise = jax.random.normal(key, shape, dtype=jnp.float32)
            # Subtract half the log variance so E[gain] = 1, and retain the
            # existing persistent gain-minus-one representation for inheritance.
            return jnp.expm1(noise * log_std[None, :] - 0.5 * log_var[None, :]).astype(dtype)

        return sampler

    if mode == "scale":
        delta = scales[candidate_idx].astype(jnp.float32) - jnp.asarray(1.0, dtype=jnp.float32)

        def sampler(key, shape):
            del key
            return jnp.broadcast_to(delta[None, :], shape).astype(dtype)

        return sampler

    raise ValueError(f"Unsupported observation mutation mode '{mode}'")


def _apply_environment_noise(fields: jnp.ndarray, environment_noise_scale: jnp.ndarray, key: jnp.ndarray) -> jnp.ndarray:
    """Apply mean-preserving clipped Gaussian multiplicative noise per field."""
    if fields.shape[0] == 0:
        return fields
    scale = environment_noise_scale.astype(jnp.float32)
    broadcast_shape = (scale.shape[0],) + (1,) * (fields.ndim - 1)
    sigma_1d = scale * jnp.asarray(0.5, dtype=jnp.float32)
    sigma = sigma_1d.reshape(broadcast_shape)
    noise = jax.random.normal(key, fields.shape, dtype=jnp.float32) * sigma
    alpha = 1.0 / jnp.maximum(sigma_1d, jnp.asarray(1e-6, dtype=jnp.float32))
    cdf = 0.5 * (1.0 + lax.erf(alpha / jnp.sqrt(jnp.asarray(2.0, dtype=jnp.float32))))
    pdf = jnp.asarray(0.3989422804014327, dtype=jnp.float32) * jnp.exp(-0.5 * alpha * alpha)
    normalizer = cdf + sigma_1d * pdf
    normalizer = jnp.where(sigma_1d > 0.0, normalizer, 1.0).reshape(broadcast_shape)
    factor = jnp.maximum(1.0 + noise, 0.0) / normalizer
    noisy = fields.astype(jnp.float32) * factor
    return noisy.astype(fields.dtype)


def _apply_spatial_field_noise(fields: jnp.ndarray, spatial_noise_factor: jnp.ndarray) -> jnp.ndarray:
    """Apply the reset-sampled spatial multiplier to the visible field state."""
    if fields.shape[0] == 0:
        return fields
    return (fields.astype(jnp.float32) * spatial_noise_factor.astype(jnp.float32)).astype(fields.dtype)


def _remove_spatial_field_noise(fields: jnp.ndarray, spatial_noise_factor: jnp.ndarray) -> jnp.ndarray:
    """Recover the base field before reapplying persistent spatial noise."""
    if fields.shape[0] == 0:
        return fields
    safe_factor = jnp.maximum(
        spatial_noise_factor.astype(jnp.float32),
        jnp.asarray(1e-6, dtype=jnp.float32),
    )
    return (fields.astype(jnp.float32) / safe_factor).astype(fields.dtype)


def _sum_positive_width(values: jnp.ndarray) -> jnp.ndarray:
    if values.shape[1] == 0:
        return jnp.zeros((values.shape[0],), dtype=jnp.float32)
    return jnp.sum(jnp.clip(values.astype(jnp.float32), 0.0, jnp.inf), axis=1)


def _machinery_soft_scale(total: jnp.ndarray, capacity: float, sharpness: float) -> jnp.ndarray:
    total_f = jnp.clip(total.astype(jnp.float32), 0.0, jnp.inf)
    cap = jnp.maximum(jnp.asarray(capacity, dtype=jnp.float32), jnp.asarray(1e-12, dtype=jnp.float32))
    h = jnp.maximum(jnp.asarray(sharpness, dtype=jnp.float32), jnp.asarray(1e-6, dtype=jnp.float32))
    load = total_f / cap
    return jnp.power(1.0 + jnp.power(load, h), -1.0 / h)


def _apply_rate_group_machinery(
    rates: jnp.ndarray,
    *,
    capacity: float,
    sharpness: float,
    extra_rate: Optional[jnp.ndarray] = None,
    scope_mask: Optional[jnp.ndarray] = None,
    interference_strength: float = 0.0,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    rates_f = jnp.clip(rates.astype(jnp.float32), 0.0, jnp.inf)
    if scope_mask is None:
        scope_mask = jnp.ones((rates.shape[1],), dtype=jnp.bool_)
    scope_mask = scope_mask.astype(jnp.bool_)
    scoped = jnp.where(scope_mask[None, :], rates_f, 0.0)

    if float(interference_strength) > 0.0 and rates.shape[1] > 0:
        scoped_total = _sum_positive_width(scoped)
        scoped_sq = jnp.sum(scoped * scoped, axis=1)
        interference_eps = jnp.asarray(1e-6, dtype=jnp.float32)
        eps_sq = interference_eps * interference_eps
        share_sq_sum = (scoped_sq + eps_sq) / (
            scoped_total * scoped_total + eps_sq
        )
        diversity = jnp.power(
            share_sq_sum,
            jnp.asarray(float(interference_strength), dtype=jnp.float32),
        )
        scoped = scoped * diversity[:, None]

    total = _sum_positive_width(scoped)
    extra = (
        jnp.zeros_like(total)
        if extra_rate is None
        else jnp.clip(extra_rate.astype(jnp.float32), 0.0, jnp.inf)
    )
    scale = _machinery_soft_scale(total + extra, capacity, sharpness)
    scoped_eff = scoped * scale[:, None]
    rates_eff = jnp.where(scope_mask[None, :], scoped_eff, rates_f).astype(rates.dtype)
    extra_eff = extra * scale
    return rates_eff, extra_eff


def _apply_production_machinery(
    surf_prod: jnp.ndarray,
    sec_prod: jnp.ndarray,
    rec_prod: jnp.ndarray,
    *,
    capacity: float,
    sharpness: float,
    interference_strength: float,
    surface_scope_mask: Optional[jnp.ndarray] = None,
    secreted_scope_mask: Optional[jnp.ndarray] = None,
    receptor_scope_mask: Optional[jnp.ndarray] = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    surf_f = jnp.clip(surf_prod.astype(jnp.float32), 0.0, jnp.inf)
    sec_f = jnp.clip(sec_prod.astype(jnp.float32), 0.0, jnp.inf)
    rec_f = jnp.clip(rec_prod.astype(jnp.float32), 0.0, jnp.inf)

    if surface_scope_mask is None:
        surface_scope_mask = jnp.ones((surf_prod.shape[1],), dtype=jnp.bool_)
    if secreted_scope_mask is None:
        secreted_scope_mask = jnp.ones((sec_prod.shape[1],), dtype=jnp.bool_)
    if receptor_scope_mask is None:
        receptor_scope_mask = jnp.ones((rec_prod.shape[1],), dtype=jnp.bool_)
    surface_scope_mask = surface_scope_mask.astype(jnp.bool_)
    secreted_scope_mask = secreted_scope_mask.astype(jnp.bool_)
    receptor_scope_mask = receptor_scope_mask.astype(jnp.bool_)

    surf_scoped = jnp.where(surface_scope_mask[None, :], surf_f, 0.0)
    sec_scoped = jnp.where(secreted_scope_mask[None, :], sec_f, 0.0)
    rec_scoped = jnp.where(receptor_scope_mask[None, :], rec_f, 0.0)

    if float(interference_strength) > 0.0 and (surf_prod.shape[1] + sec_prod.shape[1]) > 0:
        ligand_total = _sum_positive_width(surf_scoped) + _sum_positive_width(sec_scoped)
        ligand_sq = (
            (
                jnp.sum(surf_scoped * surf_scoped, axis=1)
                if surf_scoped.shape[1] > 0
                else jnp.zeros((surf_scoped.shape[0],), dtype=jnp.float32)
            )
            + (
                jnp.sum(sec_scoped * sec_scoped, axis=1)
                if sec_scoped.shape[1] > 0
                else jnp.zeros((sec_scoped.shape[0],), dtype=jnp.float32)
            )
        )
        interference_eps = jnp.asarray(1e-6, dtype=jnp.float32)
        eps_sq = interference_eps * interference_eps
        share_sq_sum = (ligand_sq + eps_sq) / (
            ligand_total * ligand_total + eps_sq
        )
        diversity = jnp.power(share_sq_sum, jnp.asarray(float(interference_strength), dtype=jnp.float32))
        surf_scoped = surf_scoped * diversity[:, None]
        sec_scoped = sec_scoped * diversity[:, None]

    total = (
        (
            jnp.sum(surf_scoped, axis=1)
            if surf_scoped.shape[1] > 0
            else jnp.zeros((surf_scoped.shape[0],), dtype=jnp.float32)
        )
        + (
            jnp.sum(sec_scoped, axis=1)
            if sec_scoped.shape[1] > 0
            else jnp.zeros((sec_scoped.shape[0],), dtype=jnp.float32)
        )
        + (
            jnp.sum(rec_scoped, axis=1)
            if rec_scoped.shape[1] > 0
            else jnp.zeros((rec_scoped.shape[0],), dtype=jnp.float32)
        )
    )
    scale = _machinery_soft_scale(total, capacity, sharpness)
    surf_eff = jnp.where(
        surface_scope_mask[None, :],
        surf_scoped * scale[:, None],
        surf_f,
    ).astype(surf_prod.dtype)
    sec_eff = jnp.where(
        secreted_scope_mask[None, :],
        sec_scoped * scale[:, None],
        sec_f,
    ).astype(sec_prod.dtype)
    rec_eff = jnp.where(
        receptor_scope_mask[None, :],
        rec_scoped * scale[:, None],
        rec_f,
    ).astype(rec_prod.dtype)
    cap = jnp.maximum(jnp.asarray(capacity, dtype=jnp.float32), jnp.asarray(1e-12, dtype=jnp.float32))
    stress = jnp.clip((total * scale) / cap, 0.0, 1.0)
    return surf_eff, sec_eff, rec_eff, stress


@struct.dataclass
class TypeStatic:
    name: str
    N: int
    D: int
    obs_dim: int
    tf_dim: int
    tf_init_mode: str
    tf_init_field: Optional[str]
    tf_init_state_count: int
    tf_init_state_std: float
    tf_update_alpha: float
    L: int
    P: int
    R: int
    trainable: bool
    policy_driven_when_untrainable: bool
    vmax: float
    cell_radius: float
    step_duration: float
    stationary: bool
    velocity_requires_contact: bool
    contact_radius: float
    neighbor_limit: int
    secreted_release_fidx: jnp.ndarray
    secreted_release_full_fidx: jnp.ndarray
    field_endocytosis_fidx: jnp.ndarray
    surf_prod_idx: jnp.ndarray
    surf_decay_idx: jnp.ndarray
    sec_prod_idx: jnp.ndarray
    sec_decay_idx: jnp.ndarray
    sec_release_idx: jnp.ndarray
    rec_prod_idx: jnp.ndarray
    rec_decay_idx: jnp.ndarray
    obs_spec: tuple
    source_spec: tuple
    so2_layout: Any
    sensing_noise_scale: jnp.ndarray
    has_sensing_noise: bool
    action_dims: Dict[str, int]
    differentiate_enabled: bool
    differentiate_stem: bool
    differentiate_child_types: tuple
    differentiate_child_indices: jnp.ndarray
    differentiate_self_local_idx: int
    static_differentiate: jnp.ndarray
    static_differentiate_mask: bool
    static_surf_prod: jnp.ndarray
    static_surf_decay: jnp.ndarray
    static_sec_prod: jnp.ndarray
    static_sec_decay: jnp.ndarray
    static_sec_release: jnp.ndarray
    static_field_endocytosis: jnp.ndarray
    static_rec_prod: jnp.ndarray
    static_rec_decay: jnp.ndarray
    static_surf_prod_mask: jnp.ndarray
    static_surf_decay_mask: jnp.ndarray
    static_sec_prod_mask: jnp.ndarray
    static_sec_decay_mask: jnp.ndarray
    static_sec_release_mask: jnp.ndarray
    static_field_endocytosis_mask: jnp.ndarray
    static_rec_prod_mask: jnp.ndarray
    static_rec_decay_mask: jnp.ndarray
    random_move_scale: float
    # lifecycle params
    min_division_time: float
    min_death_time: float
    death_prob: float
    prolif_prob: float
    production_cap: float
    decay_cap: float
    secreted_release_cap: float
    endocytosis_cap: float
    velocity_cap: float
    machinery_production_enabled: bool
    machinery_secretion_enabled: bool
    machinery_endocytosis_enabled: bool
    machinery_production_capacity: float
    machinery_secretion_capacity: float
    machinery_endocytosis_capacity: float
    machinery_production_sharpness: float
    machinery_secretion_sharpness: float
    machinery_endocytosis_sharpness: float
    machinery_production_interference_strength: float
    machinery_secretion_interference_strength: float
    machinery_production_surface_scope_mask: jnp.ndarray
    machinery_production_secreted_scope_mask: jnp.ndarray
    machinery_production_receptor_scope_mask: jnp.ndarray
    machinery_secretion_scope_mask: jnp.ndarray
    machinery_endocytosis_scope_mask: jnp.ndarray
    machinery_stress_surface_idx: int
    machinery_stress_secreted_idx: int
    machinery_stress_release_rate: float
    machinery_stress_release_fidx: jnp.ndarray
    # perturbation params
    spawn_prob: float
    spawn_count: int
    pulse_enabled: bool
    pulse_delta_min: int
    pulse_delta_max: int
    pulse_interval_min: int
    pulse_interval_max: int
    pulse_min_alive: int
    pulse_max_alive: int
    pulse_repeat: bool
    pulse_step_windows: Tuple[Tuple[int, int], ...]
    pulse_kind: str
    pulse_x: float
    pulse_y: float
    pulse_x_range: Optional[Tuple[float, float]]
    pulse_y_range: Optional[Tuple[float, float]]
    pulse_radius: float
    pulse_width: float
    pulse_height: float
    pulse_angle_degrees: float
    # susceptibility params
    sus_surface_idx: jnp.ndarray
    sus_surface_mid: jnp.ndarray
    sus_surface_steep: jnp.ndarray
    sus_surface_normalize: jnp.ndarray
    sus_field_idx: jnp.ndarray
    sus_field_mid: jnp.ndarray
    sus_field_steep: jnp.ndarray
    # mutation candidate indices and probabilities (per group)
    mut_apply_at_initialization: bool
    mut_surf_idx: jnp.ndarray
    mut_surf_p_agent: float
    mut_surf_p_step: float
    mut_surf_initialization_p_agent: float
    mut_surf_initialization_p_step: float
    mut_surf_mode: str
    mut_surf_active_value: float
    mut_surf_timing: str
    mut_surf_prolif_only: bool
    mut_surf_allow_remutation: bool
    mut_surf_has_bounds: bool
    mut_surf_min_value: float
    mut_surf_max_value: float
    mut_sec_idx: jnp.ndarray
    mut_sec_p_agent: float
    mut_sec_p_step: float
    mut_sec_initialization_p_agent: float
    mut_sec_initialization_p_step: float
    mut_sec_mode: str
    mut_sec_active_value: float
    mut_sec_timing: str
    mut_sec_prolif_only: bool
    mut_sec_allow_remutation: bool
    mut_sec_has_bounds: bool
    mut_sec_min_value: float
    mut_sec_max_value: float
    mut_rec_idx: jnp.ndarray
    mut_rec_p_agent: float
    mut_rec_p_step: float
    mut_rec_initialization_p_agent: float
    mut_rec_initialization_p_step: float
    mut_rec_mode: str
    mut_rec_active_value: float
    mut_rec_timing: str
    mut_rec_prolif_only: bool
    mut_rec_allow_remutation: bool
    mut_rec_has_bounds: bool
    mut_rec_min_value: float
    mut_rec_max_value: float
    mut_tf_idx: jnp.ndarray
    mut_tf_p_agent: float
    mut_tf_p_step: float
    mut_tf_initialization_p_agent: float
    mut_tf_initialization_p_step: float
    mut_tf_mode: str
    mut_tf_active_value: float
    mut_tf_timing: str
    mut_tf_prolif_only: bool
    mut_tf_allow_remutation: bool
    mut_tf_has_bounds: bool
    mut_tf_min_value: float
    mut_tf_max_value: float
    initialized_ko_pairs: tuple
    mut_obs_idx: jnp.ndarray
    mut_obs_mode: str
    mut_obs_scale: jnp.ndarray
    mut_obs_p_agent: float
    mut_obs_p_step: float
    mut_obs_initialization_p_agent: float
    mut_obs_initialization_p_step: float
    mut_obs_timing: str
    mut_obs_prolif_only: bool
    mut_obs_allow_remutation: bool
    has_observation_mutation: bool
    mut_policy_p_agent: float
    mut_policy_p_step: float
    mut_policy_initialization_p_agent: float
    mut_policy_initialization_p_step: float
    mut_policy_timing: str
    mut_policy_prolif_only: bool
    mut_policy_allow_remutation: bool
    mut_policy_scale_min: float
    mut_policy_scale_max: float
    mut_lifecycle_idx: jnp.ndarray
    mut_lifecycle_vals: jnp.ndarray
    mut_lifecycle_p_agent: float
    mut_lifecycle_p_step: float
    mut_lifecycle_initialization_p_agent: float
    mut_lifecycle_initialization_p_step: float
    mut_lifecycle_timing: str
    mut_lifecycle_prolif_only: bool
    mut_lifecycle_allow_remutation: bool
    mut_action_scale_heads: tuple
    mut_action_scale_idx: Dict[str, jnp.ndarray]
    mut_action_scale_std: float
    mut_action_scale_p_agent: float
    mut_action_scale_p_step: float
    mut_action_scale_initialization_p_agent: float
    mut_action_scale_initialization_p_step: float
    mut_action_scale_timing: str
    mut_action_scale_prolif_only: bool
    mut_action_scale_allow_remutation: bool

    @property
    def dt(self) -> float:
        return self.step_duration
    has_policy_mutation: bool
    has_lifecycle_mutation: bool
    has_action_scale_mutation: bool

@struct.dataclass
class WorldStatic:
    dim: int
    size: tuple
    grid: tuple
    grid_over_size: jnp.ndarray
    grid_spacing: float
    voxel_measure: float
    diffusion: jnp.ndarray  # configured physical world-units^2 / time
    diffusion_internal: jnp.ndarray  # grid-index coefficient D / h^2
    decay: jnp.ndarray
    field_names: tuple
    environment_noise_scale: jnp.ndarray
    has_environment_noise: bool
    spatial_noise_scale: jnp.ndarray
    spatial_noise_kernel_size: jnp.ndarray
    has_spatial_noise: bool
    field_perturb_scale_view: jnp.ndarray
    field_perturb_loss_factor: jnp.ndarray
    has_field_perturbation: bool
    field_perturb_interval_min: int
    field_perturb_interval_max: int


def _cache_has_mechanics_geometry(env, cache: Optional[StepCache]) -> bool:
    """Return whether a cache has the products needed for mechanics forces."""
    if cache is None or not getattr(env, "_mechanics_geometry_needed", False):
        return False
    if (
        cache.geometry_idx is None
        or cache.geometry_mask is None
        or cache.geometry_dx is None
        or cache.geometry_d is None
    ):
        return False
    if getattr(env, "_mechanics_weight_needed", False) and cache.geometry_weight is None:
        return False
    if getattr(env, "_mechanics_overlap_needed", False) and cache.geometry_overlap is None:
        return False
    return True


@dataclass(frozen=True)
class ExogenousSpec:
    name: str
    input_idx: jnp.ndarray
    output_idx: jnp.ndarray
    mode: str
    ligand_idx: jnp.ndarray
    fn: Any
    cfg: Any

def _stack_world_fields(world_cfg):
    field_names = tuple(world_cfg.fields.keys())
    F = len(field_names)
    dim = world_cfg.dim
    field_dtype = jnp.float32
    if dim == 2:
        H, W = world_cfg.grid
        fields = jnp.zeros((F, H, W), field_dtype)
    elif dim == 1:
        W = world_cfg.grid[0]
        fields = jnp.zeros((F, W), field_dtype)
    else:
        fields = jnp.zeros((F,), field_dtype)
    diff = jnp.array([world_cfg.fields[n].diffusion for n in field_names], field_dtype) if F > 0 else jnp.zeros((0,), field_dtype)
    dec = jnp.array([world_cfg.fields[n].decay for n in field_names], field_dtype) if F > 0 else jnp.zeros((0,), field_dtype)
    init_modes = tuple(world_cfg.fields[n].init for n in field_names)
    environment_noise_scale = (
        jnp.array(
            [
                (
                    world_cfg.fields[n].environment_noise.scale
                    if world_cfg.fields[n].environment_noise is not None
                    else 0.0
                )
                for n in field_names
            ],
            field_dtype,
        )
        if F > 0
        else jnp.zeros((0,), field_dtype)
    )
    has_environment_noise = bool(any(float(scale) > 0.0 for scale in environment_noise_scale.tolist())) if F > 0 else False
    spatial_noise_scale = (
        jnp.array(
            [
                (
                    world_cfg.fields[n].spatial_noise.scale
                    if world_cfg.fields[n].spatial_noise is not None
                    else 0.0
                )
                for n in field_names
            ],
            field_dtype,
        )
        if F > 0
        else jnp.zeros((0,), field_dtype)
    )
    spatial_noise_kernel_size = (
        jnp.array(
            [
                (
                    world_cfg.fields[n].spatial_noise.kernel_size
                    if world_cfg.fields[n].spatial_noise is not None
                    else 1.0
                )
                for n in field_names
            ],
            jnp.float32,
        )
        if F > 0
        else jnp.zeros((0,), jnp.float32)
    )
    has_spatial_noise = bool(any(float(scale) > 0.0 for scale in spatial_noise_scale.tolist())) if F > 0 else False
    field_perturb_cfg = getattr(world_cfg, "field_perturbation", None)
    if field_perturb_cfg is not None and bool(getattr(field_perturb_cfg, "enabled", False)):
        scale_1d = (
            jnp.array(
                [float(field_perturb_cfg.field_scales.get(n, 1.0)) for n in field_names],
                field_dtype,
            )
            if F > 0
            else jnp.zeros((0,), field_dtype)
        )
        loss_factor = (jnp.asarray(1.0, dtype=field_dtype) - scale_1d).astype(field_dtype)
        has_field_perturbation = bool(
            F > 0 and bool(field_perturb_cfg.field_scales) and jnp.any(loss_factor > 0).item()
        )
        if dim == 2:
            field_perturb_scale_view = scale_1d[:, None, None]
        elif dim == 1:
            field_perturb_scale_view = scale_1d[:, None]
        else:
            field_perturb_scale_view = scale_1d
        field_perturb_loss_factor = loss_factor
        field_perturb_interval_min = int(field_perturb_cfg.interval_steps.min)
        field_perturb_interval_max = int(field_perturb_cfg.interval_steps.max)
    else:
        if dim == 2:
            field_perturb_scale_view = jnp.ones((F, 1, 1), field_dtype) if F > 0 else jnp.zeros((0, 1, 1), field_dtype)
        elif dim == 1:
            field_perturb_scale_view = jnp.ones((F, 1), field_dtype) if F > 0 else jnp.zeros((0, 1), field_dtype)
        else:
            field_perturb_scale_view = jnp.ones((F,), field_dtype) if F > 0 else jnp.zeros((0,), field_dtype)
        field_perturb_loss_factor = jnp.zeros((F,), field_dtype)
        has_field_perturbation = False
        field_perturb_interval_min = 1
        field_perturb_interval_max = 1
    return (
        fields,
        diff,
        dec,
        field_names,
        init_modes,
        environment_noise_scale,
        has_environment_noise,
        spatial_noise_scale,
        spatial_noise_kernel_size,
        has_spatial_noise,
        field_perturb_scale_view,
        field_perturb_loss_factor,
        has_field_perturbation,
        field_perturb_interval_min,
        field_perturb_interval_max,
    )


def _linear_grid_stencil(coordinate, grid_count, grid_over_size, boundary):
    """Return cell-centered linear interpolation indices and weights."""
    grid_coordinate = coordinate * grid_over_size - jnp.asarray(0.5, dtype=coordinate.dtype)
    if boundary == "wrap":
        lower_unwrapped = jnp.floor(grid_coordinate).astype(jnp.int32)
        fraction = grid_coordinate - lower_unwrapped.astype(grid_coordinate.dtype)
        lower = lower_unwrapped % grid_count
        upper = (lower_unwrapped + 1) % grid_count
    else:
        grid_coordinate = jnp.clip(grid_coordinate, 0.0, float(grid_count - 1))
        lower = jnp.floor(grid_coordinate).astype(jnp.int32)
        upper = jnp.minimum(lower + 1, grid_count - 1)
        fraction = grid_coordinate - lower.astype(grid_coordinate.dtype)
    return lower, upper, 1.0 - fraction, fraction


def _world_pos_to_grid_stencil(pos, world_grid, grid_over_size, boundary="wrap"):
    """Map positions to a mass-conserving cell-centered interpolation stencil."""
    pos_arr = jnp.asarray(pos)
    if pos_arr.ndim != 2 or pos_arr.shape[1] == 0:
        raise ValueError("Expected positions with shape [N, D] for grid lookup.")

    grid = tuple(int(g) for g in world_grid)
    scale = jnp.asarray(grid_over_size[: pos_arr.shape[1]], dtype=pos_arr.dtype)
    if pos_arr.shape[1] == 2 and len(grid) >= 2:
        y0, y1, wy0, wy1 = _linear_grid_stencil(
            pos_arr[:, 0], grid[0], scale[0], boundary
        )
        x0, x1, wx0, wx1 = _linear_grid_stencil(
            pos_arr[:, 1], grid[1], scale[1], boundary
        )
        iy = jnp.stack([y0, y0, y1, y1], axis=1)
        ix = jnp.stack([x0, x1, x0, x1], axis=1)
        weights = jnp.stack(
            [wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1],
            axis=1,
        )
        return (iy, ix), weights

    if pos_arr.shape[1] == 1 and len(grid) >= 1:
        x0, x1, wx0, wx1 = _linear_grid_stencil(
            pos_arr[:, 0], grid[0], scale[0], boundary
        )
        return (jnp.stack([x0, x1], axis=1),), jnp.stack([wx0, wx1], axis=1)

    raise ValueError("Unsupported world/grid dimensionality for field interpolation.")


def _bound_world_positions(pos, world_size, boundary):
    """Apply the configured world boundary to continuous positions."""
    if boundary == "wrap":
        return jnp.mod(pos, world_size)
    return jnp.clip(pos, 0.0, world_size)


def _cell_wall_bounds(cell_radius, world_size, dtype):
    """Per-cell center bounds; collapse an infeasible runtime axis to its midpoint."""
    radius = jnp.asarray(cell_radius, dtype=dtype)[..., None]
    lower = jnp.minimum(radius, world_size * 0.5)
    return lower, world_size - lower


def _advance_cell_positions(pos, vel, cell_radius, world_size, boundary, dt):
    """Advance overdamped cells against hard or specular radius-aware walls."""
    if boundary == "wrap":
        return jnp.mod(pos + vel * dt, world_size), vel
    lower, upper = _cell_wall_bounds(cell_radius, world_size, pos.dtype)
    # Repair externally edited/legacy positions before integrating inward motion.
    proposed = jnp.clip(pos, lower, upper) + vel * dt
    if boundary == "clamp":
        outward = ((proposed <= lower) & (vel < 0)) | ((proposed >= upper) & (vel > 0))
        return jnp.clip(proposed, lower, upper), jnp.where(outward | (upper <= lower), 0.0, vel)

    width = upper - lower
    safe_width = jnp.where(width > 0, width, 1.0)
    phase = jnp.mod(proposed - lower, 2.0 * safe_width)
    reflected = lower + jnp.minimum(phase, 2.0 * safe_width - phase)
    reflected_vel = jnp.where(phase < safe_width, vel, -vel)
    # At exact impacts the outgoing velocity must point into the domain.
    reflected_vel = jnp.where(phase == 0, jnp.abs(vel), reflected_vel)
    reflected_vel = jnp.where(phase == safe_width, -jnp.abs(vel), reflected_vel)
    return (
        jnp.where(width > 0, jnp.clip(reflected, lower, upper), lower),
        jnp.where(width > 0, reflected_vel, 0.0),
    )


def _sample_all_fields_for_type(fields, ts: TypeStatic, pop: PopulationState, world_grid, grid_over_size, boundary="wrap"):
    """Sample every field channel at agent positions once; returns [N, F]."""
    F = fields.shape[0]
    if F == 0:
        return jnp.zeros((ts.N, 0), dtype=fields.dtype)
    if ts.D == 2 and pop.pos.shape[1] == 2:
        (iy, ix), weights = _world_pos_to_grid_stencil(
            pop.pos, world_grid, grid_over_size, boundary=boundary
        )
        sampled = jnp.sum(fields[:, iy, ix] * weights[None, :, :], axis=-1)  # [F,N]
        return sampled.transpose(1, 0)  # [N,F]
    if ts.D == 1 and pop.pos.shape[1] == 1:
        (ix,), weights = _world_pos_to_grid_stencil(
            pop.pos, world_grid, grid_over_size, boundary=boundary
        )
        sampled = jnp.sum(fields[:, ix] * weights[None, :, :], axis=-1)  # [F,N]
        return sampled.transpose(1, 0)
    # dim==0 or no spatial dims
    return jnp.broadcast_to(fields, (ts.N, F)).astype(fields.dtype)


def _stack_all_agent_pos_alive(env, state):
    """Concatenate positions and alive masks for all types using a fixed ordering."""
    pos_parts = []
    alive_parts = []
    for t in env.types:
        pop = state.pops[t]
        pos_parts.append(pop.pos)
        alive_parts.append(pop.alive.astype(jnp.bool_))
    if pos_parts:
        pos_all = jnp.concatenate(pos_parts, axis=0)
    else:
        pos_all = jnp.zeros((0, env.world_dim), dtype=jnp.float32)
    alive_all = jnp.concatenate(alive_parts, axis=0) if alive_parts else jnp.zeros((0,), dtype=jnp.bool_)
    return pos_all, alive_all


def _stack_all_agent_cell_radius(env, state):
    """Concatenate per-agent radii for all types using the global type ordering."""
    parts = [state.pops[t].cell_radius for t in env.types]
    if not parts:
        return jnp.zeros((0,), dtype=jnp.float32)
    return jnp.concatenate(parts, axis=0)


def _stack_surface_channel(env, state, channel_name: str):
    """Concatenate one exogenous density source across the fixed type ordering.

    Ordinary names select surface channels. ``mutation:<type>:lifecycle`` is a
    virtual source whose value is one for alive agents carrying any lifecycle
    mutation and zero for every other slot. Treating the mutation indicator as
    a density source lets the existing mass-preserving spatial deposition and
    smoothing path construct local mutant-density fields.
    """
    mutation_source = None
    source_parts = channel_name.split(":")
    if len(source_parts) == 3 and source_parts[0] == "mutation":
        mutation_source = (source_parts[1], source_parts[2])

    parts = []
    dtype = None
    for t in env.types:
        pop = state.pops[t]
        ts = env.type_static[t]
        dtype = dtype or pop.biochem.surf.dtype
        if mutation_source is not None:
            source_type, mutation_kind = mutation_source
            if t == source_type and mutation_kind == "lifecycle":
                vals = jnp.any(pop.mutation.lifecycle_mask, axis=1).astype(
                    pop.biochem.surf.dtype
                )
            else:
                vals = jnp.zeros((ts.N,), dtype=pop.biochem.surf.dtype)
        else:
            names = env.cfg.types[t].biochem.surface
            if channel_name in names:
                idx = names.index(channel_name)
                vals = pop.biochem.surf[:, idx]
            else:
                vals = jnp.zeros((ts.N,), dtype=pop.biochem.surf.dtype)
        parts.append(vals)
    if not parts:
        return jnp.zeros((0,), dtype=jnp.float16)
    return jnp.concatenate(parts, axis=0)


def _surface_mechanics_affinity_matrix(cfg, molecules: Tuple[str, ...], attr: str) -> jnp.ndarray:
    """Build a dense molecule affinity matrix aligned to `molecules`."""
    matrix_cfg = getattr(cfg, attr, {}) or {}
    rows = []
    for src in molecules:
        row_cfg = matrix_cfg.get(src, {})
        if isinstance(row_cfg, Mapping):
            rows.append([float(row_cfg.get(dst, 0.0)) for dst in molecules])
        else:
            values = list(row_cfg)
            rows.append([float(v) for v in values])
    if not rows:
        return jnp.zeros((0, 0), dtype=jnp.float32)
    return jnp.asarray(rows, dtype=jnp.float32)


def _surface_mechanics_indices_by_type(exp: ExperimentCfg, types: List[str], molecules: Tuple[str, ...]):
    """Precompute per-type surface-channel indices for configured mechanics molecules."""
    out = {}
    for t in types:
        surface_to_idx = {name: i for i, name in enumerate(exp.types[t].biochem.surface)}
        out[t] = jnp.asarray(
            [surface_to_idx.get(name, -1) for name in molecules],
            dtype=jnp.int32,
        )
    return out


def _stack_surface_channels_by_indices(env, pops, idx_by_type) -> jnp.ndarray:
    """Concatenate configured surface channels across all types; missing channels become zero."""
    molecule_count = len(getattr(env, "_surface_mechanics_molecules", ()))
    if molecule_count == 0:
        return jnp.zeros((env._total_agents, 0), dtype=jnp.float16)
    parts = []
    for t in env.types:
        pop = pops[t]
        ts = env.type_static[t]
        idx = idx_by_type[t]
        if pop.biochem.surf.shape[1] == 0:
            vals = jnp.zeros((ts.N, molecule_count), dtype=pop.biochem.surf.dtype)
        else:
            safe_idx = jnp.maximum(idx, 0)
            gathered = pop.biochem.surf[:, safe_idx]
            vals = jnp.where(idx[None, :] >= 0, gathered, 0.0)
        parts.append(vals)
    if not parts:
        return jnp.zeros((0, molecule_count), dtype=jnp.float16)
    return jnp.concatenate(parts, axis=0)


def _alive_indices_0d(all_alive: jnp.ndarray) -> jnp.ndarray:
    """Return global alive indices in ascending order, padded with a sentinel."""
    total_agents = all_alive.shape[0]
    sentinel = jnp.asarray(total_agents, dtype=jnp.int32)
    all_idx = jnp.arange(total_agents, dtype=jnp.int32)
    return jnp.sort(jnp.where(all_alive, all_idx, sentinel))


def _neighbors_alive_0d_from_sorted(
    all_alive: jnp.ndarray,
    alive_sorted: jnp.ndarray,
    *,
    start: int,
    count: int,
    neighbor_limit: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """0D neighbor selection using a shared sorted alive-index buffer."""
    total_agents = all_alive.shape[0]
    if count <= 0 or neighbor_limit <= 0 or total_agents <= 1:
        return (
            jnp.zeros((count, 0), dtype=jnp.int32),
            jnp.zeros((count, 0), dtype=bool),
        )

    k = min(int(neighbor_limit), int(total_agents) - 1)
    if k <= 0:
        return (
            jnp.zeros((count, 0), dtype=jnp.int32),
            jnp.zeros((count, 0), dtype=bool),
        )

    prefix_len = k + 1
    prefix = alive_sorted[:prefix_len]
    prefix_valid = prefix < total_agents
    self_idx = start + jnp.arange(count, dtype=jnp.int32)
    self_alive = all_alive[self_idx]

    is_self = prefix[None, :] == self_idx[:, None]
    self_in_prefix = jnp.any(is_self, axis=1)
    drop_pos = jnp.argmax(is_self.astype(jnp.int32), axis=1)

    neighbor_pos = jnp.broadcast_to(
        jnp.arange(k, dtype=jnp.int32)[None, :],
        (count, k),
    )
    shift = self_in_prefix[:, None] & (neighbor_pos >= drop_pos[:, None])
    gather_pos = neighbor_pos + shift.astype(jnp.int32)

    prefix_broadcast = jnp.broadcast_to(prefix[None, :], (count, prefix_len))
    valid_broadcast = jnp.broadcast_to(prefix_valid[None, :], (count, prefix_len))
    selected = jnp.take_along_axis(prefix_broadcast, gather_pos, axis=1)
    mask = jnp.take_along_axis(valid_broadcast, gather_pos, axis=1)
    mask = mask & self_alive[:, None]
    selected = jnp.where(mask, selected, 0)
    return selected.astype(jnp.int32), mask


def _neighbors_alive_0d(
    all_alive: jnp.ndarray,
    *,
    start: int,
    count: int,
    neighbor_limit: int,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """0D neighbor selection: all other alive agents, bounded by neighbor_limit."""
    alive_sorted = _alive_indices_0d(all_alive)
    return _neighbors_alive_0d_from_sorted(
        all_alive,
        alive_sorted,
        start=start,
        count=count,
        neighbor_limit=neighbor_limit,
    )


def _cached_neighbor_rows(env, cache: StepCache, type_name: str):
    """Return a type's spatial neighbor rows without duplicating geometry buffers."""
    ts = env.type_static[type_name]
    if (
        cache.geometry_idx is not None
        and cache.geometry_mask is not None
        and env._type_neighbor_cache_needed.get(type_name, False)
    ):
        start, stop = env._type_slices[type_name]
        return cache.geometry_idx[start:stop], cache.geometry_mask[start:stop]
    return (
        cache.neighbors_idx.get(
            type_name,
            jnp.zeros((ts.N, 0), dtype=jnp.int32),
        ),
        cache.neighbors_mask.get(
            type_name,
            jnp.zeros((ts.N, 0), dtype=jnp.bool_),
        ),
    )


def _build_step_cache(
    env,
    state: EnvState,
    *,
    include_mechanics: bool = False,
    geometry_source: Optional[StepCache] = None,
    trust_geometry_source: bool = False,
):
    """Compute per-step reusable data: field samples, neighbors, gradients."""
    ws = env.world_static
    fields = state.fields
    grad_needed = bool(getattr(env, "_cache_grad_needed", False))
    if grad_needed:
        dFy_all, dFx_all = central_grad_2d(
            fields,
            boundary=env.cfg.world.boundary,
            spacing=ws.grid_spacing,
        )
    else:
        dFy_all = dFx_all = None

    geometry = None
    pos_all = alive_all = cell_radius_all = None
    post_geometry_needed = bool(any(getattr(env, "_type_neighbor_cache_needed", {}).values()))
    mechanics_geometry_needed = bool(
        (include_mechanics or getattr(env, "_post_geometry_include_mechanics", False))
        and getattr(env, "_mechanics_geometry_needed", False)
    )
    if (
        env._geometry_cache is not None
        and (post_geometry_needed or mechanics_geometry_needed)
    ):
        include_weight = bool(
            getattr(env, "_post_geometry_weight_needed", False)
            or (mechanics_geometry_needed and getattr(env, "_mechanics_weight_needed", False))
        )
        include_direction = bool(
            getattr(env, "_post_geometry_direction_needed", False)
            or (mechanics_geometry_needed and getattr(env, "_mechanics_direction_needed", False))
        )
        include_overlap = bool(
            mechanics_geometry_needed and getattr(env, "_mechanics_overlap_needed", False)
        )
        if geometry_source is not None and geometry_source.geometry_idx is not None:
            cached_geometry = NeighborGeometry(
                idx=geometry_source.geometry_idx,
                mask=geometry_source.geometry_mask,
                dx=geometry_source.geometry_dx,
                d=geometry_source.geometry_d,
                overlap=geometry_source.geometry_overlap,
                weight=geometry_source.geometry_weight,
                did_buffer_overflow=geometry_source.geometry_overflow,
            )
            if trust_geometry_source:
                geometry = cached_geometry
            else:
                pos_all, alive_all = _stack_all_agent_pos_alive(env, state)
                cell_radius_all = _stack_all_agent_cell_radius(env, state)
                geometry = build_neighbor_geometry(
                    pos_all,
                    alive_all,
                    cell_radius_all,
                    env._adhesion_pad,
                    env._geometry_cache,
                    include_weight=include_weight,
                    include_direction=include_direction,
                    include_overlap=include_overlap,
                    boundary=env.cfg.world.boundary,
                )
        else:
            pos_all, alive_all = _stack_all_agent_pos_alive(env, state)
            cell_radius_all = _stack_all_agent_cell_radius(env, state)
            geometry = build_neighbor_geometry(
                pos_all,
                alive_all,
                cell_radius_all,
                env._adhesion_pad,
                env._geometry_cache,
                include_weight=include_weight,
                include_direction=include_direction,
                include_overlap=include_overlap,
                boundary=env.cfg.world.boundary,
            )
    field_samples = {}
    neighbors_idx = {}
    neighbors_mask = {}
    for t in env.types:
        ts = env.type_static[t]
        pop = state.pops[t]
        if env._type_field_sample_needed.get(t, False):
            field_samples[t] = _sample_all_fields_for_type(
                fields,
                ts,
                pop,
                env.cfg.world.grid,
                env.world_static.grid_over_size,
                boundary=env.cfg.world.boundary,
            )
        else:
            field_samples[t] = jnp.zeros((ts.N, 0), dtype=fields.dtype)
        neighbors_idx[t] = jnp.zeros((ts.N, 0), dtype=jnp.int32)
        neighbors_mask[t] = jnp.zeros((ts.N, 0), dtype=bool)
    return StepCache(
        field_samples=field_samples,
        neighbors_idx=neighbors_idx,
        neighbors_mask=neighbors_mask,
        grad_dFy=dFy_all,
        grad_dFx=dFx_all,
        geometry_idx=None if geometry is None else geometry.idx,
        geometry_mask=None if geometry is None else geometry.mask,
        geometry_dx=None if geometry is None else geometry.dx,
        geometry_d=None if geometry is None else geometry.d,
        geometry_overlap=None if geometry is None else geometry.overlap,
        geometry_weight=None if geometry is None else geometry.weight,
        geometry_overflow=None if geometry is None else geometry.did_buffer_overflow,
        all_pos=pos_all if include_mechanics else None,
        all_alive=alive_all if include_mechanics else None,
        all_cell_radius=cell_radius_all if include_mechanics else None,
    )


def _physical_contact_mask(env, state: EnvState, cache: StepCache, type_name: str):
    """Any other living cell touching this cell, excluding the adhesion shell."""
    if cache.geometry_idx is None:
        return jnp.zeros((env.type_static[type_name].N,), dtype=jnp.bool_)
    start, stop = env._type_slices[type_name]
    idx = cache.geometry_idx[start:stop]
    radii = _stack_all_agent_cell_radius(env, state)
    touching = cache.geometry_d[start:stop] <= radii[start:stop, None] + radii[idx]
    # Shared geometry already excludes self and dead cells, across all types.
    return jnp.any(cache.geometry_mask[start:stop] & touching, axis=1)


class BioMAREnv:
    def __init__(
        self,
        exp: ExperimentCfg,
        *,
        policy_params: Optional[Mapping[str, Any]] = None,
        resolved_biophysics: Optional[Mapping[str, Any]] = None,
        reward_registry: Optional[RewardRegistry] = None,
    ):
        effective_reward_registry = resolve_reward_registry(
            getattr(exp, "rewards", None),
            reward_registry=reward_registry or builtin_reward_registry,
        )
        exp = validate_experiment(exp, reward_registry=effective_reward_registry)
        self.reward_registry = effective_reward_registry
        self.cfg = exp
        self.step_duration = float(exp.time.step_duration)
        self.step_unit = str(exp.time.step_unit)
        self._adhesion_pad = float(exp.biophysics.adhesion_pad)
        self._k_repulsion = float(exp.biophysics.k_repulsion)
        self._k_adhesion = float(exp.biophysics.k_adhesion)
        self._default_rate_cap = base_rate_cap_from_policy_params(policy_params)
        self.biophysical_resolution = (
            dict(resolved_biophysics)
            if resolved_biophysics is not None
            else resolve_biophysical_constraints(exp, policy_params)
        )
        self._has_global_reward_terms = False
        try:
            terms = getattr(getattr(exp, "rewards", None), "terms", None)
            if isinstance(terms, dict) and terms:
                self._has_global_reward_terms = any(
                    getattr(term, "scope", None) == "global" for term in terms.values()
                )
        except Exception:
            self._has_global_reward_terms = False
        self.world_dim = exp.world.dim
        (
            fields,
            diff,
            dec,
            field_names,
            init_modes,
            environment_noise_scale,
            has_environment_noise,
            spatial_noise_scale,
            spatial_noise_kernel_size,
            has_spatial_noise,
            field_perturb_scale_view,
            field_perturb_loss_factor,
            has_field_perturbation,
            field_perturb_interval_min,
            field_perturb_interval_max,
        ) = _stack_world_fields(exp.world)
        world_size = tuple(exp.world.size[:max(1, self.world_dim)])
        world_grid = tuple(exp.world.grid)
        grid_over_size = jnp.asarray(world_grid[:max(1, self.world_dim)], dtype=jnp.float32) / jnp.maximum(
            jnp.asarray(world_size, dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        if self.world_dim > 0:
            grid_spacing = float(world_size[0]) / float(world_grid[0])
            voxel_measure = grid_spacing ** self.world_dim
            diffusion_internal = diff / jnp.asarray(grid_spacing * grid_spacing, dtype=diff.dtype)
        else:
            grid_spacing = 1.0
            voxel_measure = 1.0
            diffusion_internal = diff
        self.world_static = WorldStatic(dim=self.world_dim,
                                        size=world_size,
                                        grid=world_grid,
                                        grid_over_size=grid_over_size,
                                        grid_spacing=grid_spacing,
                                        voxel_measure=voxel_measure,
                                        diffusion=diff,
                                        diffusion_internal=diffusion_internal,
                                        decay=dec,
                                        field_names=field_names,
                                        environment_noise_scale=environment_noise_scale,
                                        has_environment_noise=has_environment_noise,
                                        spatial_noise_scale=spatial_noise_scale,
                                        spatial_noise_kernel_size=spatial_noise_kernel_size,
                                        has_spatial_noise=has_spatial_noise,
                                        field_perturb_scale_view=field_perturb_scale_view,
                                        field_perturb_loss_factor=field_perturb_loss_factor,
                                        has_field_perturbation=has_field_perturbation,
                                        field_perturb_interval_min=field_perturb_interval_min,
                                        field_perturb_interval_max=field_perturb_interval_max)
        self.biophysical_resolution["field_grid"] = {
            "semantics_version": 2,
            "grid_spacing_world": float(grid_spacing),
            "voxel_measure_world": float(voxel_measure),
            "diffusion_config_units": f"world_unit^2/{self.step_unit}",
            "field_value_units": "physical_amount/world_measure",
            "field_efflux_decay_units": "physical_amount",
            "scatter_gather": "cell_centered_cloud_in_cell",
        }
        self._world_field_decay_diffusion_needed = bool(
            fields.shape[0] > 0
            and (
                bool(jnp.any(diff.astype(jnp.float32) != 0.0))
                or bool(jnp.any(dec.astype(jnp.float32) != 0.0))
            )
        )
        self._field_spatial_noise_scales = tuple(float(v) for v in spatial_noise_scale.tolist())
        self._field_spatial_noise_kernel_sizes = tuple(float(v) for v in spatial_noise_kernel_size.tolist())
        self.types = list(exp.types.keys())
        pulse_groups = {
            t: cfg.perturbations.transient_population_pulse.event_group
            for t, cfg in exp.types.items()
            if cfg.perturbations.transient_population_pulse is not None
            and cfg.perturbations.transient_population_pulse.enabled
            and cfg.perturbations.transient_population_pulse.event_group is not None
        }
        group_ids = {name: _focal_event_group_id(name) for name in set(pulse_groups.values())}
        self._pulse_group_ids = {t: group_ids[name] for t, name in pulse_groups.items()}
        self._type_index = {t: i for i, t in enumerate(self.types)}
        self._type_count = len(self.types)
        self.type_static: Dict[str, TypeStatic] = {}
        self.agents: List[str] = []
        self._agent_names_by_type: Dict[str, Tuple[str, ...]] = {}
        self._pop_agent_feat_len: Dict[str, int] = {}
        self._population_feature_layout: Dict[str, PopulationFeatureLayout] = {}
        self._population_shared_feature_layout: Optional[PopulationSharedFeatureLayout] = None
        self._geometry_cache = None
        self._reward_feature_names: Dict[str, Tuple[str, ...]] = {}
        self._reward_feature_values: Dict[str, jnp.ndarray] = {}
        self._birth_internal_channel_maps: Dict[Tuple[str, str], Dict[str, jnp.ndarray]] = {}
        field_name_to_idx = {n: i for i, n in enumerate(field_names)}
        type_name_to_idx = {n: i for i, n in enumerate(self.types)}
        for t in self.types:
            cfg_t = exp.types[t]
            N = cfg_t.max_agents
            D = self.world_dim
            layout = cfg_t.observables.so2_layout(D)
            obs_spec = layout.names if layout else tuple(cfg_t.observables.features)
            obs_dim = len(obs_spec)
            surface_to_idx = {n: i for i, n in enumerate(cfg_t.biochem.surface)}
            secreted_to_idx = {n: i for i, n in enumerate(cfg_t.biochem.secreted)}
            receptor_to_idx = {n: i for i, n in enumerate(cfg_t.biochem.receptors)}
            sensing_noise_cfg = getattr(cfg_t.perturbations, "sensing_noise", None)
            sensing_noise_scale = jnp.array(
                [
                    float(sensing_noise_cfg.feature_scales.get(feature, 0.0))
                    if sensing_noise_cfg is not None
                    else 0.0
                    for feature in obs_spec
                ],
                jnp.float16,
            ) if obs_dim > 0 else jnp.zeros((0,), jnp.float16)
            has_sensing_noise = bool(
                any(float(scale) > 0.0 for scale in sensing_noise_scale.tolist())
            ) if obs_dim > 0 else False
            secreted_release_names = tuple(cfg_t.actions.secreted_release_channels)
            if secreted_release_names:
                secreted_release_fidx = jnp.array([field_name_to_idx.get(n, -1) for n in secreted_release_names], jnp.int32)
            else:
                secreted_release_fidx = jnp.zeros((0,), jnp.int32)
            field_endocytosis_names = tuple(cfg_t.actions.field_endocytosis_channels)
            if field_endocytosis_names:
                field_endocytosis_fidx = jnp.array([field_name_to_idx.get(n, -1) for n in field_endocytosis_names], jnp.int32)
            else:
                field_endocytosis_fidx = jnp.zeros((0,), jnp.int32)
            # mutation candidate indices per group
            mut = cfg_t.perturbations.mutations if hasattr(cfg_t, 'perturbations') and cfg_t.perturbations is not None else None
            mut_apply_at_initialization = bool(
                getattr(mut, "apply_at_initialization", False)
            ) if mut else False

            def mutation_probabilities(group):
                if group is None:
                    return 0.0, 0.0, 0.0, 0.0
                per_agent = float(getattr(group, "per_agent_prob", 0.0))
                per_step = float(getattr(group, "per_step_prob", 0.0))
                initialization_per_agent = getattr(
                    group,
                    "initialization_per_agent_prob",
                    None,
                )
                initialization_per_step = getattr(
                    group,
                    "initialization_per_step_prob",
                    None,
                )
                return (
                    per_agent,
                    per_step,
                    (
                        per_agent
                        if initialization_per_agent is None
                        else float(initialization_per_agent)
                    ),
                    (
                        per_step
                        if initialization_per_step is None
                        else float(initialization_per_step)
                    ),
                )

            def idxs(names_all: List[str], group):
                if group is None or not group.channels:
                    return (
                        jnp.zeros((0,), jnp.int32),
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        "sampled",
                        1.0,
                        "during",
                        False,
                        False,
                        False,
                        0.0,
                        0.0,
                    )
                name_to_idx_map = {n: i for i, n in enumerate(names_all)}
                arr = jnp.array(
                    [
                        name_to_idx_map.get(n, -1)
                        for n in group.channels
                        if n in name_to_idx_map
                    ],
                    jnp.int32,
                )
                arr = arr[arr >= 0]
                (
                    per_agent,
                    per_step,
                    initialization_per_agent,
                    initialization_per_step,
                ) = mutation_probabilities(group)
                mode = getattr(group, "mode", "sampled")
                active_value = float(getattr(group, "active_value", 1.0))
                timing = getattr(group, "timing", "during")
                prolif_only = getattr(group, "proliferation_only", False)
                allow_remutation = getattr(group, "allow_remutation", False)
                min_value = getattr(group, "min_value", None)
                max_value = getattr(group, "max_value", None)
                has_bounds = (min_value is not None) and (max_value is not None)
                min_value_f = float(min_value) if min_value is not None else 0.0
                max_value_f = float(max_value) if max_value is not None else 0.0
                return (
                    arr,
                    per_agent,
                    per_step,
                    initialization_per_agent,
                    initialization_per_step,
                    mode,
                    active_value,
                    timing,
                    bool(prolif_only),
                    bool(allow_remutation),
                    bool(has_bounds),
                    min_value_f,
                    max_value_f,
                )
            (
                surf_idx,
                surf_pa,
                surf_ps,
                surf_initialization_pa,
                surf_initialization_ps,
                surf_mode,
                surf_active_value,
                surf_timing,
                surf_prolif,
                surf_allow_remutation,
                surf_has_bounds,
                surf_min_value,
                surf_max_value,
            ) = idxs(cfg_t.biochem.surface, mut.surface if mut else None)
            (
                sec_idx,
                sec_pa,
                sec_ps,
                sec_initialization_pa,
                sec_initialization_ps,
                sec_mode,
                sec_active_value,
                sec_timing,
                sec_prolif,
                sec_allow_remutation,
                sec_has_bounds,
                sec_min_value,
                sec_max_value,
            ) = idxs(cfg_t.biochem.secreted, mut.secreted if mut else None)
            (
                rec_idx,
                rec_pa,
                rec_ps,
                rec_initialization_pa,
                rec_initialization_ps,
                rec_mode,
                rec_active_value,
                rec_timing,
                rec_prolif,
                rec_allow_remutation,
                rec_has_bounds,
                rec_min_value,
                rec_max_value,
            ) = idxs(cfg_t.biochem.receptors, mut.receptors if mut else None)
            (
                tf_idx,
                tf_pa,
                tf_ps,
                tf_initialization_pa,
                tf_initialization_ps,
                tf_mode,
                tf_active_value,
                tf_timing,
                tf_prolif,
                tf_allow_remutation,
                tf_has_bounds,
                tf_min_value,
                tf_max_value,
            ) = idxs([f"TF{i}" for i in range(cfg_t.biochem.tf_dim)], mut.tf if mut else None)
            obs_mut_cfg = mut.observations if mut else None
            obs_mut_mode = getattr(obs_mut_cfg, "mode", "gaussian") if obs_mut_cfg is not None else "gaussian"
            obs_mut_scale = jnp.array(
                [
                    float(obs_mut_cfg.feature_scales.get(feature, 0.0))
                    if obs_mut_cfg is not None
                    else 0.0
                    for feature in obs_spec
                ],
                jnp.float16,
            ) if obs_dim > 0 else jnp.zeros((0,), jnp.float16)
            obs_mut_feature_keys = set(obs_mut_cfg.feature_scales.keys()) if obs_mut_cfg is not None else set()
            obs_mut_idx = (
                jnp.asarray(
                    [
                        i
                        for i, feature in enumerate(obs_spec)
                        if (
                            float(obs_mut_scale[i]) > 0.0
                            if obs_mut_mode in ("gaussian", "lognormal")
                            else feature in obs_mut_feature_keys
                        )
                    ],
                    jnp.int32,
                )
                if obs_dim > 0
                else jnp.zeros((0,), jnp.int32)
            )
            (
                obs_mut_p_agent,
                obs_mut_p_step,
                obs_mut_initialization_p_agent,
                obs_mut_initialization_p_step,
            ) = mutation_probabilities(obs_mut_cfg)
            obs_mut_timing = getattr(obs_mut_cfg, "timing", "during") if obs_mut_cfg is not None else "during"
            obs_mut_prolif = bool(getattr(obs_mut_cfg, "proliferation_only", False)) if obs_mut_cfg is not None else False
            obs_mut_allow_remutation = bool(getattr(obs_mut_cfg, "allow_remutation", False)) if obs_mut_cfg is not None else False
            has_observation_mutation = bool(obs_mut_idx.shape[0] > 0)
            policy_mut_cfg = mut.policy_mutation if mut else None
            (
                mut_policy_p_agent,
                mut_policy_p_step,
                mut_policy_initialization_p_agent,
                mut_policy_initialization_p_step,
            ) = mutation_probabilities(policy_mut_cfg)
            mut_policy_timing = getattr(policy_mut_cfg, "timing", "during") if policy_mut_cfg is not None else "during"
            mut_policy_prolif_only = bool(getattr(policy_mut_cfg, "proliferation_only", False)) if policy_mut_cfg is not None else False
            mut_policy_allow_remutation = bool(getattr(policy_mut_cfg, "allow_remutation", False)) if policy_mut_cfg is not None else False
            mut_policy_scale_min = float(getattr(policy_mut_cfg, "scale_min", 0.0)) if policy_mut_cfg is not None else 0.0
            mut_policy_scale_max = float(getattr(policy_mut_cfg, "scale_max", 0.0)) if policy_mut_cfg is not None else 0.0
            has_policy_mutation = policy_mut_cfg is not None
            lifecycle_mut_cfg = mut.lifecycle if mut else None
            lifecycle_idx_parts = []
            lifecycle_vals = jnp.zeros((2,), jnp.float16)
            if lifecycle_mut_cfg is not None and getattr(lifecycle_mut_cfg, "p_birth", None) is not None:
                lifecycle_idx_parts.append(0)
                lifecycle_vals = lifecycle_vals.at[0].set(float(lifecycle_mut_cfg.p_birth))
            if lifecycle_mut_cfg is not None and getattr(lifecycle_mut_cfg, "p_die", None) is not None:
                lifecycle_idx_parts.append(1)
                lifecycle_vals = lifecycle_vals.at[1].set(float(lifecycle_mut_cfg.p_die))
            mut_lifecycle_idx = (
                jnp.asarray(lifecycle_idx_parts, jnp.int32)
                if lifecycle_idx_parts
                else jnp.zeros((0,), jnp.int32)
            )
            (
                mut_lifecycle_p_agent,
                mut_lifecycle_p_step,
                mut_lifecycle_initialization_p_agent,
                mut_lifecycle_initialization_p_step,
            ) = mutation_probabilities(lifecycle_mut_cfg)
            mut_lifecycle_timing = getattr(lifecycle_mut_cfg, "timing", "during") if lifecycle_mut_cfg is not None else "during"
            mut_lifecycle_prolif_only = bool(getattr(lifecycle_mut_cfg, "proliferation_only", False)) if lifecycle_mut_cfg is not None else False
            mut_lifecycle_allow_remutation = bool(getattr(lifecycle_mut_cfg, "allow_remutation", False)) if lifecycle_mut_cfg is not None else False
            has_lifecycle_mutation = bool(lifecycle_mut_cfg is not None and mut_lifecycle_idx.shape[0] > 0)
            action_scale_cfg = mut.action_scale if mut else None

            def _action_scale_idx(head, mapper):
                if action_scale_cfg is None:
                    return jnp.zeros((0,), jnp.int32)
                targets = getattr(action_scale_cfg, "targets", {}).get(head, ())
                if not targets:
                    return jnp.zeros((0,), jnp.int32)
                arr = jnp.array([mapper.get(n, -1) for n in targets], jnp.int32)
                return arr[arr >= 0]

            field_endocytosis_to_local_idx = {
                n: i for i, n in enumerate(cfg_t.actions.field_endocytosis_channels)
            }
            mut_action_scale_idx = {
                "surface_prod": _action_scale_idx("surface_prod", surface_to_idx),
                "surface_decay": _action_scale_idx("surface_decay", surface_to_idx),
                "secreted_prod": _action_scale_idx("secreted_prod", secreted_to_idx),
                "secreted_decay": _action_scale_idx("secreted_decay", secreted_to_idx),
                "secreted_release": _action_scale_idx("secreted_release", secreted_to_idx),
                "receptor_prod": _action_scale_idx("receptor_prod", receptor_to_idx),
                "receptor_decay": _action_scale_idx("receptor_decay", receptor_to_idx),
                "field_endocytosis": _action_scale_idx("field_endocytosis", field_endocytosis_to_local_idx),
            }
            mut_action_scale_std = float(getattr(action_scale_cfg, "std", 0.0)) if action_scale_cfg is not None else 0.0
            (
                mut_action_scale_p_agent,
                mut_action_scale_p_step,
                mut_action_scale_initialization_p_agent,
                mut_action_scale_initialization_p_step,
            ) = mutation_probabilities(action_scale_cfg)
            mut_action_scale_timing = getattr(action_scale_cfg, "timing", "during") if action_scale_cfg is not None else "during"
            mut_action_scale_prolif_only = bool(getattr(action_scale_cfg, "proliferation_only", False)) if action_scale_cfg is not None else False
            mut_action_scale_allow_remutation = bool(getattr(action_scale_cfg, "allow_remutation", False)) if action_scale_cfg is not None else False
            has_action_scale_mutation = bool(
                action_scale_cfg is not None
                and any(idx.shape[0] > 0 for idx in mut_action_scale_idx.values())
            )
            mut_action_scale_heads = tuple(
                head for head in _ACTION_SCALE_HEADS if mut_action_scale_idx[head].shape[0] > 0
            )
            spawn_cfg = getattr(cfg_t.perturbations, "spontaneous_births", None) if hasattr(cfg_t, "perturbations") else None
            spawn_prob = float(getattr(spawn_cfg, "probability", 0.0)) if spawn_cfg is not None else 0.0
            spawn_count = int(getattr(spawn_cfg, "count", 0)) if spawn_cfg is not None else 0
            pulse_cfg = getattr(cfg_t.perturbations, "transient_population_pulse", None) if hasattr(cfg_t, "perturbations") else None
            if pulse_cfg is not None and bool(getattr(pulse_cfg, "enabled", False)):
                pulse_enabled = True
                pulse_delta_min = int(pulse_cfg.delta.min)
                pulse_delta_max = int(pulse_cfg.delta.max)
                pulse_interval_min = int(pulse_cfg.interval_steps.min)
                pulse_interval_max = int(pulse_cfg.interval_steps.max)
                pulse_repeat = bool(getattr(pulse_cfg, "repeat", True))
                clamp_cfg = getattr(pulse_cfg, "clamp_after", None)
                if clamp_cfg is not None:
                    pulse_min_alive = int(clamp_cfg.min_alive)
                    pulse_max_alive = int(clamp_cfg.max_alive)
                else:
                    pulse_min_alive = 0
                    pulse_max_alive = int(N)
            else:
                pulse_enabled = False
                pulse_delta_min = 0
                pulse_delta_max = 0
                pulse_interval_min = 1
                pulse_interval_max = 1
                pulse_min_alive = 0
                pulse_max_alive = int(N)
                pulse_repeat = True
            sus_cfg = getattr(cfg_t, "susceptibility", None)
            if sus_cfg and sus_cfg.surface:
                sus_surface_idx = jnp.array([surface_to_idx.get(n, -1) for n in sus_cfg.surface.keys()], jnp.int32)
                sus_surface_mid = jnp.array([v.midpoint for v in sus_cfg.surface.values()], jnp.float16)
                sus_surface_steep = jnp.array([v.steepness for v in sus_cfg.surface.values()], jnp.float16)
                sus_surface_normalize = jnp.array([getattr(v, "reducer", "mean") != "sum" for v in sus_cfg.surface.values()], jnp.bool_)
            else:
                sus_surface_idx = jnp.zeros((0,), jnp.int32)
                sus_surface_mid = jnp.zeros((0,), jnp.float16)
                sus_surface_steep = jnp.zeros((0,), jnp.float16)
                sus_surface_normalize = jnp.zeros((0,), jnp.bool_)
            if sus_cfg and sus_cfg.field:
                sus_field_idx = jnp.array([field_name_to_idx.get(n, -1) for n in sus_cfg.field.keys()], jnp.int32)
                sus_field_mid = jnp.array([v.midpoint for v in sus_cfg.field.values()], jnp.float16)
                sus_field_steep = jnp.array([v.steepness for v in sus_cfg.field.values()], jnp.float16)
            else:
                sus_field_idx = jnp.zeros((0,), jnp.int32)
                sus_field_mid = jnp.zeros((0,), jnp.float16)
                sus_field_steep = jnp.zeros((0,), jnp.float16)
            sa_cfg = cfg_t.static_actions
            def _static_arr(chan_list, values):
                if not chan_list:
                    return jnp.zeros((0,), jnp.float16), jnp.zeros((0,), jnp.bool_)
                vals = []
                mask = []
                for n in chan_list:
                    has_val = n in values
                    mask.append(has_val)
                    vals.append(float(values[n]) if has_val else 0.0)
                return jnp.array(vals, jnp.float16), jnp.array(mask, jnp.bool_)
            def _idx_arr(mapper, chan_list):
                if not chan_list:
                    return jnp.zeros((0,), jnp.int32)
                arr = jnp.array([mapper.get(n, -1) for n in chan_list], jnp.int32)
                return arr[arr >= 0]
            differentiate_child_types = ()
            differentiate_child_indices = jnp.zeros((0,), jnp.int32)
            differentiate_self_local_idx = 0
            if bool(cfg_t.actions.differentiate) and self._type_count > 1:
                differentiate_child_types = resolve_differentiate_child_names(t, cfg_t.actions)
                differentiate_child_indices = jnp.array(
                    [type_name_to_idx[name] for name in differentiate_child_types],
                    jnp.int32,
                )
                differentiate_self_local_idx = int(differentiate_child_types.index(t))

            def _static_differentiate(values):
                child_count = len(differentiate_child_types)
                if not values or child_count == 0:
                    return jnp.zeros((child_count,), jnp.float16), False
                probs = jnp.zeros((child_count,), jnp.float16)
                for idx, type_name in enumerate(differentiate_child_types):
                    if type_name in values:
                        probs = probs.at[idx].set(float(values[type_name]))
                total = jnp.sum(probs)
                probs = jnp.where(total > 0, probs / total, probs)
                return probs.astype(jnp.float16), True
            static_surf_prod, static_surf_prod_mask = _static_arr(cfg_t.actions.surface_prod_channels, sa_cfg.surface_prod)
            static_surf_decay, static_surf_decay_mask = _static_arr(cfg_t.actions.surface_decay_channels, sa_cfg.surface_decay)
            static_sec_prod, static_sec_prod_mask = _static_arr(cfg_t.actions.secreted_prod_channels, sa_cfg.secreted_prod)
            static_sec_decay, static_sec_decay_mask = _static_arr(cfg_t.actions.secreted_decay_channels, sa_cfg.secreted_decay)
            static_sec_release, static_sec_release_mask = _static_arr(cfg_t.actions.secreted_release_channels, sa_cfg.secreted_release)
            static_field_endocytosis, static_field_endocytosis_mask = _static_arr(cfg_t.actions.field_endocytosis_channels, sa_cfg.field_endocytosis)
            static_rec_prod, static_rec_prod_mask = _static_arr(cfg_t.actions.receptor_prod_channels, sa_cfg.receptor_prod)
            static_rec_decay, static_rec_decay_mask = _static_arr(cfg_t.actions.receptor_decay_channels, sa_cfg.receptor_decay)
            static_differentiate, static_differentiate_mask = _static_differentiate(sa_cfg.differentiate)
            surf_prod_idx = _idx_arr(surface_to_idx, cfg_t.actions.surface_prod_channels)
            surf_decay_idx = _idx_arr(surface_to_idx, cfg_t.actions.surface_decay_channels)
            sec_prod_idx = _idx_arr(secreted_to_idx, cfg_t.actions.secreted_prod_channels)
            sec_decay_idx = _idx_arr(secreted_to_idx, cfg_t.actions.secreted_decay_channels)
            sec_release_idx = _idx_arr(secreted_to_idx, cfg_t.actions.secreted_release_channels)
            rec_prod_idx = _idx_arr(receptor_to_idx, cfg_t.actions.receptor_prod_channels)
            rec_decay_idx = _idx_arr(receptor_to_idx, cfg_t.actions.receptor_decay_channels)

            differentiate_dim = len(differentiate_child_types)

            def _full_static(total_len, idx_arr, vals, mask):
                if total_len == 0:
                    return jnp.zeros((0,), jnp.float16), jnp.zeros((0,), jnp.bool_)
                base_vals = jnp.zeros((total_len,), jnp.float16)
                base_mask = jnp.zeros((total_len,), jnp.bool_)
                if idx_arr.shape[0] > 0:
                    base_vals = base_vals.at[idx_arr].set(vals)
                    base_mask = base_mask.at[idx_arr].set(mask)
                return base_vals, base_mask

            static_surf_prod, static_surf_prod_mask = _full_static(len(cfg_t.biochem.surface), surf_prod_idx, static_surf_prod, static_surf_prod_mask)
            static_surf_decay, static_surf_decay_mask = _full_static(len(cfg_t.biochem.surface), surf_decay_idx, static_surf_decay, static_surf_decay_mask)
            static_sec_prod, static_sec_prod_mask = _full_static(len(cfg_t.biochem.secreted), sec_prod_idx, static_sec_prod, static_sec_prod_mask)
            static_sec_decay, static_sec_decay_mask = _full_static(len(cfg_t.biochem.secreted), sec_decay_idx, static_sec_decay, static_sec_decay_mask)
            static_sec_release, static_sec_release_mask = _full_static(len(cfg_t.biochem.secreted), sec_release_idx, static_sec_release, static_sec_release_mask)
            static_rec_prod, static_rec_prod_mask = _full_static(len(cfg_t.biochem.receptors), rec_prod_idx, static_rec_prod, static_rec_prod_mask)
            static_rec_decay, static_rec_decay_mask = _full_static(len(cfg_t.biochem.receptors), rec_decay_idx, static_rec_decay, static_rec_decay_mask)
            secreted_release_full_fidx = jnp.full((len(cfg_t.biochem.secreted),), -1, jnp.int32)
            if sec_release_idx.shape[0] > 0:
                secreted_release_full_fidx = secreted_release_full_fidx.at[sec_release_idx].set(secreted_release_fidx)
            random_move_scale = float(sa_cfg.random_move_scale)
            reward_feat_names, reward_feat_vals = _reward_features_for_type(exp.rewards, t)
            self._reward_feature_names[t] = reward_feat_names
            self._reward_feature_values[t] = reward_feat_vals
            min_division_time = duration_in_unit(
                cfg_t.actions.proliferation.min_division_time,
                cfg_t.actions.proliferation.min_division_time_unit,
                self.step_unit,
            )
            min_death_time = duration_in_unit(
                cfg_t.actions.death.min_death_time,
                cfg_t.actions.death.min_death_time_unit,
                self.step_unit,
            )
            resolved_caps = type_caps_from_resolved_metadata(
                t,
                resolved_metadata=self.biophysical_resolution,
                default_rate_cap=self._default_rate_cap,
                default_velocity_cap=float(cfg_t.physics.vmax),
                default_cell_radius=default_cell_radius_from_config(cfg_t, world_dim=D),
            )
            if (
                D > 0
                and exp.world.boundary != "wrap"
                and not cfg_t.physics.stationary
                and any(2.0 * float(resolved_caps.cell_radius) > size for size in exp.world.size[:D])
            ):
                raise ValueError(f"[{t}] mobile cell_radius diameter must fit every non-wrap world dimension")
            machinery_cfg = getattr(exp.biophysics, "machinery", None)
            prod_machinery_cfg = getattr(machinery_cfg, "production", None) if machinery_cfg is not None else None
            sec_machinery_cfg = getattr(machinery_cfg, "secretion", None) if machinery_cfg is not None else None
            endo_machinery_cfg = getattr(machinery_cfg, "endocytosis", None) if machinery_cfg is not None else None

            def _machinery_capacity(group_cfg, fallback: float) -> float:
                if group_cfg is None:
                    return float(fallback)
                per_type_capacity = getattr(group_cfg, "per_type_capacity", {}) or {}
                if t in per_type_capacity:
                    return float(per_type_capacity[t])
                capacity = getattr(group_cfg, "capacity", None)
                return float(fallback if capacity is None else capacity)

            def _machinery_scope_mask(group_cfg, channel_names) -> jnp.ndarray:
                configured_channels = (
                    None if group_cfg is None else getattr(group_cfg, "channels", None)
                )
                if configured_channels is None:
                    return jnp.ones((len(channel_names),), dtype=jnp.bool_)
                selected = set(str(channel) for channel in configured_channels)
                return jnp.asarray(
                    [str(channel) in selected for channel in channel_names],
                    dtype=jnp.bool_,
                )

            machinery_production_surface_scope_mask = _machinery_scope_mask(
                prod_machinery_cfg,
                cfg_t.biochem.surface,
            )
            machinery_production_secreted_scope_mask = _machinery_scope_mask(
                prod_machinery_cfg,
                cfg_t.biochem.secreted,
            )
            machinery_production_receptor_scope_mask = _machinery_scope_mask(
                prod_machinery_cfg,
                cfg_t.biochem.receptors,
            )
            machinery_secretion_scope_mask = _machinery_scope_mask(
                sec_machinery_cfg,
                cfg_t.biochem.secreted,
            )
            machinery_endocytosis_scope_mask = _machinery_scope_mask(
                endo_machinery_cfg,
                cfg_t.actions.field_endocytosis_channels,
            )

            machinery_production_enabled = bool(
                prod_machinery_cfg is not None
                and getattr(prod_machinery_cfg, "enabled", False)
                and (
                    any(
                        channel in set(cfg_t.actions.surface_prod_channels)
                        for channel, selected in zip(
                            cfg_t.biochem.surface,
                            machinery_production_surface_scope_mask.tolist(),
                        )
                        if selected
                    )
                    or any(
                        channel in set(cfg_t.actions.secreted_prod_channels)
                        for channel, selected in zip(
                            cfg_t.biochem.secreted,
                            machinery_production_secreted_scope_mask.tolist(),
                        )
                        if selected
                    )
                    or any(
                        channel in set(cfg_t.actions.receptor_prod_channels)
                        for channel, selected in zip(
                            cfg_t.biochem.receptors,
                            machinery_production_receptor_scope_mask.tolist(),
                        )
                        if selected
                    )
                )
            )
            machinery_secretion_enabled = bool(
                sec_machinery_cfg is not None
                and getattr(sec_machinery_cfg, "enabled", False)
                and any(
                    channel in set(cfg_t.actions.secreted_release_channels)
                    for channel, selected in zip(
                        cfg_t.biochem.secreted,
                        machinery_secretion_scope_mask.tolist(),
                    )
                    if selected
                )
            )
            machinery_endocytosis_enabled = bool(
                endo_machinery_cfg is not None
                and getattr(endo_machinery_cfg, "enabled", False)
                and bool(jnp.any(machinery_endocytosis_scope_mask))
            )
            machinery_production_capacity = _machinery_capacity(prod_machinery_cfg, resolved_caps.production_cap)
            machinery_secretion_capacity = _machinery_capacity(sec_machinery_cfg, resolved_caps.secreted_release_cap)
            machinery_endocytosis_capacity = _machinery_capacity(endo_machinery_cfg, resolved_caps.endocytosis_cap)
            machinery_production_sharpness = float(getattr(prod_machinery_cfg, "sharpness", 4.0)) if prod_machinery_cfg is not None else 4.0
            machinery_secretion_sharpness = float(getattr(sec_machinery_cfg, "sharpness", 4.0)) if sec_machinery_cfg is not None else 4.0
            machinery_endocytosis_sharpness = float(getattr(endo_machinery_cfg, "sharpness", 4.0)) if endo_machinery_cfg is not None else 4.0
            machinery_production_interference_strength = (
                float(getattr(prod_machinery_cfg, "interference_strength", 0.0))
                if prod_machinery_cfg is not None
                else 0.0
            )
            machinery_secretion_interference_strength = (
                float(getattr(sec_machinery_cfg, "interference_strength", 0.0))
                if sec_machinery_cfg is not None
                else 0.0
            )
            machinery_stress_surface_idx = -1
            machinery_stress_secreted_idx = -1
            machinery_stress_release_rate = 0.0
            machinery_stress_release_fidx = jnp.zeros((0,), jnp.int32)
            stress_cfg = (getattr(machinery_cfg, "stress", {}) or {}).get(t) if machinery_cfg is not None else None
            if stress_cfg is not None:
                stress_family = str(getattr(stress_cfg, "family", "surface"))
                stress_channel = str(getattr(stress_cfg, "channel", ""))
                if stress_family == "surface":
                    machinery_stress_surface_idx = int(surface_to_idx.get(stress_channel, -1))
                elif stress_family == "secreted":
                    machinery_stress_secreted_idx = int(secreted_to_idx.get(stress_channel, -1))
                    machinery_stress_release_rate = float(getattr(stress_cfg, "release_rate", 0.0))
                    stress_field = getattr(stress_cfg, "field", None) or stress_channel
                    stress_fidx = int(field_name_to_idx.get(stress_field, -1))
                    if machinery_stress_release_rate > 0.0 and stress_fidx >= 0:
                        machinery_stress_release_fidx = jnp.array([stress_fidx], jnp.int32)
            ts = TypeStatic(
                name=t, N=N, D=D, obs_dim=obs_dim, tf_dim=cfg_t.biochem.tf_dim, tf_init_mode=cfg_t.biochem.tf_init_mode,
                tf_init_field=getattr(cfg_t.biochem, "tf_init_field", None),
                tf_init_state_count=int(getattr(cfg_t.biochem, "tf_init_state_count", None) or 0),
                tf_init_state_std=float(getattr(cfg_t.biochem, "tf_init_state_std", None) or 0.0),
                tf_update_alpha=float(cfg_t.biochem.tf_update_alpha),
                L=len(cfg_t.biochem.surface), P=len(cfg_t.biochem.secreted), R=len(cfg_t.biochem.receptors),
                trainable=bool(cfg_t.trainable),
                policy_driven_when_untrainable=(not bool(cfg_t.trainable) and bool(cfg_t.init_params_path)),
                vmax=float(resolved_caps.velocity_cap), cell_radius=float(resolved_caps.cell_radius), step_duration=self.step_duration, stationary=cfg_t.physics.stationary,
                velocity_requires_contact=bool(cfg_t.actions.velocity_requires_contact),
                contact_radius=cfg_t.contact.radius, neighbor_limit=cfg_t.contact.neighbor_limit,
                secreted_release_fidx=secreted_release_fidx,
                secreted_release_full_fidx=secreted_release_full_fidx,
                field_endocytosis_fidx=field_endocytosis_fidx,
                surf_prod_idx=surf_prod_idx,
                surf_decay_idx=surf_decay_idx,
                sec_prod_idx=sec_prod_idx,
                sec_decay_idx=sec_decay_idx,
                sec_release_idx=sec_release_idx,
                rec_prod_idx=rec_prod_idx,
                rec_decay_idx=rec_decay_idx,
                obs_spec=obs_spec,
                source_spec=layout.sources if layout else obs_spec,
                so2_layout=layout,
                sensing_noise_scale=sensing_noise_scale,
                has_sensing_noise=has_sensing_noise,
                action_dims={
                    "vel": (0 if cfg_t.physics.stationary or not cfg_t.actions.velocity else D),
                    "surf_prod": len(cfg_t.actions.surface_prod_channels),
                    "surf_decay": len(cfg_t.actions.surface_decay_channels),
                    "sec_prod": len(cfg_t.actions.secreted_prod_channels),
                    "sec_decay": len(cfg_t.actions.secreted_decay_channels),
                    "sec_release": len(cfg_t.actions.secreted_release_channels),
                    "field_endocytosis": len(cfg_t.actions.field_endocytosis_channels),
                    "rec_prod": len(cfg_t.actions.receptor_prod_channels),
                    "rec_decay": len(cfg_t.actions.receptor_decay_channels),
                    "tf_dt": (cfg_t.biochem.tf_dim if float(cfg_t.biochem.tf_update_alpha) > 0.0 else 0),
                    "tf_sigma": (1 if float(cfg_t.biochem.tf_update_alpha) > 0.0 else 0),
                    "p_birth": 1 if cfg_t.actions.proliferation.enabled else 0,
                    "p_differentiate": differentiate_dim,
                    "p_die": 1 if cfg_t.actions.death.enabled else 0,
                },
                differentiate_enabled=bool(cfg_t.actions.differentiate) and differentiate_dim > 0,
                differentiate_stem=bool(cfg_t.actions.stem),
                differentiate_child_types=tuple(differentiate_child_types),
                differentiate_child_indices=differentiate_child_indices,
                differentiate_self_local_idx=int(differentiate_self_local_idx),
                static_differentiate=static_differentiate,
                static_differentiate_mask=bool(static_differentiate_mask),
                static_surf_prod=static_surf_prod,
                static_surf_decay=static_surf_decay,
                static_sec_prod=static_sec_prod,
                static_sec_decay=static_sec_decay,
                static_sec_release=static_sec_release,
                static_field_endocytosis=static_field_endocytosis,
                static_rec_prod=static_rec_prod,
                static_rec_decay=static_rec_decay,
                static_surf_prod_mask=static_surf_prod_mask,
                static_surf_decay_mask=static_surf_decay_mask,
                static_sec_prod_mask=static_sec_prod_mask,
                static_sec_decay_mask=static_sec_decay_mask,
                static_sec_release_mask=static_sec_release_mask,
                static_field_endocytosis_mask=static_field_endocytosis_mask,
                static_rec_prod_mask=static_rec_prod_mask,
                static_rec_decay_mask=static_rec_decay_mask,
                random_move_scale=random_move_scale,
                min_division_time=float(min_division_time),
                min_death_time=float(min_death_time),
                death_prob=float(cfg_t.perturbations.death_prob) if hasattr(cfg_t, 'perturbations') else 0.0,
                prolif_prob=float(cfg_t.perturbations.proliferation_prob) if hasattr(cfg_t, 'perturbations') else 0.0,
                production_cap=float(resolved_caps.production_cap),
                decay_cap=float(resolved_caps.decay_cap),
                secreted_release_cap=float(resolved_caps.secreted_release_cap),
                endocytosis_cap=float(resolved_caps.endocytosis_cap),
                velocity_cap=float(resolved_caps.velocity_cap),
                machinery_production_enabled=machinery_production_enabled,
                machinery_secretion_enabled=machinery_secretion_enabled,
                machinery_endocytosis_enabled=machinery_endocytosis_enabled,
                machinery_production_capacity=float(machinery_production_capacity),
                machinery_secretion_capacity=float(machinery_secretion_capacity),
                machinery_endocytosis_capacity=float(machinery_endocytosis_capacity),
                machinery_production_sharpness=float(machinery_production_sharpness),
                machinery_secretion_sharpness=float(machinery_secretion_sharpness),
                machinery_endocytosis_sharpness=float(machinery_endocytosis_sharpness),
                machinery_production_interference_strength=float(machinery_production_interference_strength),
                machinery_secretion_interference_strength=float(machinery_secretion_interference_strength),
                machinery_production_surface_scope_mask=machinery_production_surface_scope_mask,
                machinery_production_secreted_scope_mask=machinery_production_secreted_scope_mask,
                machinery_production_receptor_scope_mask=machinery_production_receptor_scope_mask,
                machinery_secretion_scope_mask=machinery_secretion_scope_mask,
                machinery_endocytosis_scope_mask=machinery_endocytosis_scope_mask,
                machinery_stress_surface_idx=int(machinery_stress_surface_idx),
                machinery_stress_secreted_idx=int(machinery_stress_secreted_idx),
                machinery_stress_release_rate=float(machinery_stress_release_rate),
                machinery_stress_release_fidx=machinery_stress_release_fidx,
                spawn_prob=spawn_prob,
                spawn_count=spawn_count,
                pulse_enabled=pulse_enabled,
                pulse_delta_min=pulse_delta_min,
                pulse_delta_max=pulse_delta_max,
                pulse_interval_min=pulse_interval_min,
                pulse_interval_max=pulse_interval_max,
                pulse_min_alive=pulse_min_alive,
                pulse_max_alive=pulse_max_alive,
                pulse_repeat=pulse_repeat,
                pulse_step_windows=tuple((int(w.min), int(w.max)) for w in pulse_cfg.step_windows) if pulse_enabled else (),
                pulse_kind=pulse_cfg.kind if pulse_enabled else "size",
                pulse_x=float(pulse_cfg.x or 0.0) if pulse_enabled else 0.0,
                pulse_y=float(pulse_cfg.y or 0.0) if pulse_enabled else 0.0,
                pulse_x_range=(float(pulse_cfg.x_range.min), float(pulse_cfg.x_range.max))
                if pulse_enabled and pulse_cfg.x_range is not None else None,
                pulse_y_range=(float(pulse_cfg.y_range.min), float(pulse_cfg.y_range.max))
                if pulse_enabled and pulse_cfg.y_range is not None else None,
                pulse_radius=float(pulse_cfg.radius or 0.0) if pulse_enabled else 0.0,
                pulse_width=float(pulse_cfg.width or 0.0) if pulse_enabled else 0.0,
                pulse_height=float(pulse_cfg.height or 0.0) if pulse_enabled else 0.0,
                pulse_angle_degrees=float(pulse_cfg.angle_degrees) if pulse_enabled else 0.0,
                sus_surface_idx=sus_surface_idx,
                sus_surface_mid=sus_surface_mid,
                sus_surface_steep=sus_surface_steep,
                sus_surface_normalize=sus_surface_normalize,
                sus_field_idx=sus_field_idx,
                sus_field_mid=sus_field_mid,
                sus_field_steep=sus_field_steep,
                mut_apply_at_initialization=mut_apply_at_initialization,
                mut_surf_idx=surf_idx,
                mut_surf_p_agent=surf_pa,
                mut_surf_p_step=surf_ps,
                mut_surf_initialization_p_agent=surf_initialization_pa,
                mut_surf_initialization_p_step=surf_initialization_ps,
                mut_surf_mode=surf_mode,
                mut_surf_active_value=surf_active_value,
                mut_surf_timing=surf_timing,
                mut_surf_prolif_only=surf_prolif,
                mut_surf_allow_remutation=surf_allow_remutation,
                mut_surf_has_bounds=surf_has_bounds,
                mut_surf_min_value=surf_min_value,
                mut_surf_max_value=surf_max_value,
                mut_sec_idx=sec_idx,
                mut_sec_p_agent=sec_pa,
                mut_sec_p_step=sec_ps,
                mut_sec_initialization_p_agent=sec_initialization_pa,
                mut_sec_initialization_p_step=sec_initialization_ps,
                mut_sec_mode=sec_mode,
                mut_sec_active_value=sec_active_value,
                mut_sec_timing=sec_timing,
                mut_sec_prolif_only=sec_prolif,
                mut_sec_allow_remutation=sec_allow_remutation,
                mut_sec_has_bounds=sec_has_bounds,
                mut_sec_min_value=sec_min_value,
                mut_sec_max_value=sec_max_value,
                mut_rec_idx=rec_idx,
                mut_rec_p_agent=rec_pa,
                mut_rec_p_step=rec_ps,
                mut_rec_initialization_p_agent=rec_initialization_pa,
                mut_rec_initialization_p_step=rec_initialization_ps,
                mut_rec_mode=rec_mode,
                mut_rec_active_value=rec_active_value,
                mut_rec_timing=rec_timing,
                mut_rec_prolif_only=rec_prolif,
                mut_rec_allow_remutation=rec_allow_remutation,
                mut_rec_has_bounds=rec_has_bounds,
                mut_rec_min_value=rec_min_value,
                mut_rec_max_value=rec_max_value,
                mut_tf_idx=tf_idx,
                mut_tf_p_agent=tf_pa,
                mut_tf_p_step=tf_ps,
                mut_tf_initialization_p_agent=tf_initialization_pa,
                mut_tf_initialization_p_step=tf_initialization_ps,
                mut_tf_mode=tf_mode,
                mut_tf_active_value=tf_active_value,
                mut_tf_timing=tf_timing,
                mut_tf_prolif_only=tf_prolif,
                mut_tf_allow_remutation=tf_allow_remutation,
                mut_tf_has_bounds=tf_has_bounds,
                mut_tf_min_value=tf_min_value,
                mut_tf_max_value=tf_max_value,
                initialized_ko_pairs=tuple(
                    (obs_spec.index(target), obs_spec.index(source))
                    for target, source in (obs_mut_cfg.initialized_ko_pairs.items() if obs_mut_cfg else ())
                ),
                mut_obs_idx=obs_mut_idx,
                mut_obs_mode=obs_mut_mode,
                mut_obs_scale=obs_mut_scale,
                mut_obs_p_agent=obs_mut_p_agent,
                mut_obs_p_step=obs_mut_p_step,
                mut_obs_initialization_p_agent=obs_mut_initialization_p_agent,
                mut_obs_initialization_p_step=obs_mut_initialization_p_step,
                mut_obs_timing=obs_mut_timing,
                mut_obs_prolif_only=obs_mut_prolif,
                mut_obs_allow_remutation=obs_mut_allow_remutation,
                has_observation_mutation=has_observation_mutation,
                mut_policy_p_agent=mut_policy_p_agent,
                mut_policy_p_step=mut_policy_p_step,
                mut_policy_initialization_p_agent=mut_policy_initialization_p_agent,
                mut_policy_initialization_p_step=mut_policy_initialization_p_step,
                mut_policy_timing=mut_policy_timing,
                mut_policy_prolif_only=mut_policy_prolif_only,
                mut_policy_allow_remutation=mut_policy_allow_remutation,
                mut_policy_scale_min=mut_policy_scale_min,
                mut_policy_scale_max=mut_policy_scale_max,
                mut_lifecycle_idx=mut_lifecycle_idx,
                mut_lifecycle_vals=lifecycle_vals,
                mut_lifecycle_p_agent=mut_lifecycle_p_agent,
                mut_lifecycle_p_step=mut_lifecycle_p_step,
                mut_lifecycle_initialization_p_agent=mut_lifecycle_initialization_p_agent,
                mut_lifecycle_initialization_p_step=mut_lifecycle_initialization_p_step,
                mut_lifecycle_timing=mut_lifecycle_timing,
                mut_lifecycle_prolif_only=mut_lifecycle_prolif_only,
                mut_lifecycle_allow_remutation=mut_lifecycle_allow_remutation,
                mut_action_scale_heads=mut_action_scale_heads,
                mut_action_scale_idx=mut_action_scale_idx,
                mut_action_scale_std=mut_action_scale_std,
                mut_action_scale_p_agent=mut_action_scale_p_agent,
                mut_action_scale_p_step=mut_action_scale_p_step,
                mut_action_scale_initialization_p_agent=mut_action_scale_initialization_p_agent,
                mut_action_scale_initialization_p_step=mut_action_scale_initialization_p_step,
                mut_action_scale_timing=mut_action_scale_timing,
                mut_action_scale_prolif_only=mut_action_scale_prolif_only,
                mut_action_scale_allow_remutation=mut_action_scale_allow_remutation,
                has_policy_mutation=has_policy_mutation,
                has_lifecycle_mutation=has_lifecycle_mutation,
                has_action_scale_mutation=has_action_scale_mutation,
            )
            self.type_static[t] = ts
            agent_names = tuple(f"{t}:{i:05d}" for i in range(N))
            self._agent_names_by_type[t] = agent_names
            self.agents.extend(agent_names)
            # rec_act stored with shape [N, R]
            # Feature columns per agent cover kinematics, biochemistry, and mutation metadata.
            dim_pos = D if D > 0 else 0
            dim_vel = dim_pos
            reward_feat_len = len(reward_feat_names)
            base_feat_len = (
                1  # alive flag
                + dim_pos
                + dim_vel
                + ts.L
                + ts.P
                + ts.R
                + ts.R
                + ts.tf_dim
            )
            # Mutation component contributes both boolean masks and pinned replacement values.
            mut_feat_len = 2 * (ts.L + ts.P + ts.R + ts.tf_dim)  # masks + pinned values
            feature_sequence = [
                ("alive", 1),
                ("pos", dim_pos),
                ("vel", dim_vel),
                ("surf", ts.L),
                ("sec", ts.P),
                ("rec", ts.R),
                ("rec_act", ts.R),
                ("tf", ts.tf_dim),
                ("mut_surf_mask", ts.L),
                ("mut_surf_val", ts.L),
                ("mut_sec_mask", ts.P),
                ("mut_sec_val", ts.P),
                ("mut_rec_mask", ts.R),
                ("mut_rec_val", ts.R),
                ("mut_tf_mask", ts.tf_dim),
                ("mut_tf_val", ts.tf_dim),
            ]
            for name in reward_feat_names:
                feature_sequence.append((name, 1))
            feature_entries: List[Tuple[str, int, int]] = []
            start = 1  # population vector index after alive count
            for name, width in feature_sequence:
                if width <= 0:
                    continue
                feature_entries.append((name, start, start + width))
                start += width
            feat_len = start - 1
            if feat_len != base_feat_len + mut_feat_len + reward_feat_len:
                raise ValueError(
                    f"Population feature length mismatch for type '{t}': "
                    f"computed {feat_len}, expected {base_feat_len + mut_feat_len + reward_feat_len}."
                )
            self._pop_agent_feat_len[t] = feat_len
            initial_count_index = 1 + 2 * feat_len  # after count + mean + var
            self._population_feature_layout[t] = PopulationFeatureLayout(
                count_index=0,
                mean_block=(1, 1 + feat_len),
                var_block=(1 + feat_len, 1 + 2 * feat_len),
                initial_count_index=initial_count_index,
                features=tuple(feature_entries),
                feat_len=feat_len,
            )
        for parent_type in self.types:
            parent_bio_cfg = exp.types[parent_type].biochem
            for child_type in self.types:
                child_bio_cfg = exp.types[child_type].biochem
                surf_child_to_parent, surf_parent_split_mask = _build_birth_channel_copy_map(
                    tuple(parent_bio_cfg.surface),
                    tuple(child_bio_cfg.surface),
                )
                sec_child_to_parent, sec_parent_split_mask = _build_birth_channel_copy_map(
                    tuple(parent_bio_cfg.secreted),
                    tuple(child_bio_cfg.secreted),
                )
                rec_child_to_parent, rec_parent_split_mask = _build_birth_channel_copy_map(
                    tuple(parent_bio_cfg.receptors),
                    tuple(child_bio_cfg.receptors),
                )
                self._birth_internal_channel_maps[(parent_type, child_type)] = {
                    "surf_child_to_parent": surf_child_to_parent,
                    "surf_parent_split_mask": surf_parent_split_mask,
                    "surf_has_overlap": bool(jnp.any(surf_parent_split_mask)),
                    "surf_identity_layout": bool(
                        len(parent_bio_cfg.surface) == len(child_bio_cfg.surface)
                        and all(a == b for a, b in zip(parent_bio_cfg.surface, child_bio_cfg.surface))
                    ),
                    "sec_child_to_parent": sec_child_to_parent,
                    "sec_parent_split_mask": sec_parent_split_mask,
                    "sec_has_overlap": bool(jnp.any(sec_parent_split_mask)),
                    "sec_identity_layout": bool(
                        len(parent_bio_cfg.secreted) == len(child_bio_cfg.secreted)
                        and all(a == b for a, b in zip(parent_bio_cfg.secreted, child_bio_cfg.secreted))
                    ),
                    "rec_child_to_parent": rec_child_to_parent,
                    "rec_parent_split_mask": rec_parent_split_mask,
                    "rec_has_overlap": bool(jnp.any(rec_parent_split_mask)),
                    "rec_identity_layout": bool(
                        len(parent_bio_cfg.receptors) == len(child_bio_cfg.receptors)
                        and all(a == b for a, b in zip(parent_bio_cfg.receptors, child_bio_cfg.receptors))
                    ),
                    "needs_internal_split": bool(
                        jnp.any(surf_parent_split_mask)
                        or jnp.any(sec_parent_split_mask)
                        or jnp.any(rec_parent_split_mask)
                    ),
                }
        self._init_fields = fields
        self._field_init_modes = init_modes
        self._field_init_cfgs = tuple(exp.world.fields[name] for name in field_names)
        self._field_solver_method = getattr(getattr(exp.world, "field_solver", None), "method", "explicit")
        field_solver_cfg = getattr(exp.world, "field_solver", None)
        substep_duration_cfg = getattr(field_solver_cfg, "substep_duration", None)
        self._field_substeps_configured = substep_duration_cfg is not None
        if self._field_substeps_configured:
            substep_unit = getattr(field_solver_cfg, "substep_unit", self.step_unit)
            field_substep_duration = duration_in_unit(
                float(substep_duration_cfg),
                str(substep_unit),
                self.step_unit,
            )
            ratio = float(self.step_duration) / float(field_substep_duration)
            self._field_substeps = int(round(ratio))
            self._field_substep_duration = float(field_substep_duration)
        else:
            self._field_substeps = 1
            self._field_substep_duration = self.step_duration
        self._field_solver_dt = self._field_substep_duration
        if (
            self._field_solver_method == "explicit"
            and self.world_static.dim > 0
            and len(field_names) > 0
        ):
            cfl_limit = 1.0 / (2.0 * float(self.world_static.dim))
            cfl_values = tuple(
                float(value) * self._field_solver_dt
                for value in self.world_static.diffusion_internal.tolist()
            )
            unstable = tuple(
                (name, value)
                for name, value in zip(field_names, cfl_values)
                if value > cfl_limit
            )
            if unstable:
                details = ", ".join(
                    f"{name}: D*dt/h^2={value:.6g}"
                    for name, value in unstable
                )
                warnings.warn(
                    "Explicit field diffusion exceeds the discrete CFL stability "
                    f"limit D*dt/h^2 <= {cfl_limit:.6g} for {self.world_static.dim}D "
                    f"({details}). Configure field_solver.substep_duration or use "
                    "a stable spectral/implicit solver.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        self._field_solver_precomputed = self._precompute_field_solver(fields.shape)
        self._field_substep_secreted_types = tuple(
            t for t in self.types if self.type_static[t].P > 0
        )
        self._field_substep_endocytosis_types = tuple(
            t
            for t in self.types
            if self.type_static[t].field_endocytosis_fidx.shape[0] > 0 and len(field_names) > 0
        )
        self._field_substep_active_types = tuple(
            t
            for t in self.types
            if t in self._field_substep_secreted_types or t in self._field_substep_endocytosis_types
        )
        self._field_substep_active_type_set = frozenset(self._field_substep_active_types)
        self._tf_proportional_init: Dict[str, Tuple[int, float]] = {}
        for t in self.types:
            ts = self.type_static[t]
            if ts.tf_init_mode != "proportional":
                continue
            if ts.tf_init_field is None:
                raise ValueError(f"Missing tf_init_field for proportional TF init on type '{t}'.")
            self._tf_proportional_init[t] = (
                int(field_name_to_idx[ts.tf_init_field]),
                float(exp.world.fields[ts.tf_init_field].init_max),
            )
        # Reset-time TF templates used by orthogonal and random-by-type modes.
        tf_dims = {self.type_static[t].tf_dim for t in self.types}
        if len(tf_dims) != 1:
            raise ValueError("All agent types must share the same tf_dim to initialize tf vectors.")
        shared_tf_dim = next(iter(tf_dims))
        orthogonal_types = [t for t in self.types if self.type_static[t].tf_init_mode == "orthogonal_by_type"]
        if shared_tf_dim < len(orthogonal_types):
            raise ValueError(
                f"tf_dim ({shared_tf_dim}) must be >= number of orthogonal TF-init types ({len(orthogonal_types)})"
            )
        basis = jnp.eye(shared_tf_dim, dtype=_BIOCHEM_DTYPE)
        self._type_tf_init = {
            t: jnp.zeros((shared_tf_dim,), dtype=_BIOCHEM_DTYPE)
            for t in self.types
        }
        for i, t in enumerate(orthogonal_types):
            self._type_tf_init[t] = basis[i]
        self._tf_state_means = {
            t: (
                _maximally_spaced_tf_means(
                    self.type_static[t].tf_init_state_count,
                    self.type_static[t].tf_dim,
                )
                if self.type_static[t].tf_init_mode == "maximally_spaced_by_agent"
                else jnp.zeros((0, self.type_static[t].tf_dim), dtype=jnp.float32)
            )
            for t in self.types
        }
        # Population feature vector now stores (per type): [count] + mean(features) + var(features)
        # plus an appended initial_alive_count scalar, followed by a shared field-summary tail.
        # Dimension per type = 2 + 2*feat_len_t
        base_population_dim = int(sum((2 + 2 * self._pop_agent_feat_len[t]) for t in self.types))
        shared_entries: List[Tuple[str, int, int]] = []
        shared_start = base_population_dim
        shared_cursor = shared_start
        for field_name in self.world_static.field_names:
            for prefix in ("field_mean", "field_efflux", "field_decay"):
                shared_entries.append((f"{prefix}:{field_name}", shared_cursor, shared_cursor + 1))
                shared_cursor += 1
        if shared_entries:
            self._population_shared_feature_layout = PopulationSharedFeatureLayout(
                start_index=shared_start,
                stop_index=shared_cursor,
                features=tuple(shared_entries),
            )
        self.population_feature_dim = int(shared_cursor)

        # Global indexing for cross-type neighbor queries
        offset = 0
        self._type_slices: Dict[str, Tuple[int, int]] = {}
        for t in self.types:
            ts = self.type_static[t]
            start, stop = offset, offset + ts.N
            self._type_slices[t] = (start, stop)
            offset = stop
        self._total_agents = offset
        surface_mechanics_cfg = getattr(exp.biophysics, "surface_mechanics", None)
        if surface_mechanics_cfg is not None and bool(surface_mechanics_cfg.enabled):
            self._surface_mechanics_molecules = tuple(surface_mechanics_cfg.molecules)
        else:
            self._surface_mechanics_molecules = ()
        self._surface_mechanics_adhesion_affinity = _surface_mechanics_affinity_matrix(
            surface_mechanics_cfg,
            self._surface_mechanics_molecules,
            "adhesion_affinity",
        )
        self._surface_mechanics_repulsion_affinity = _surface_mechanics_affinity_matrix(
            surface_mechanics_cfg,
            self._surface_mechanics_molecules,
            "repulsion_affinity",
        )
        self._surface_mechanics_indices = _surface_mechanics_indices_by_type(
            exp,
            self.types,
            self._surface_mechanics_molecules,
        )
        self._surface_mechanics_adhesion_scale = (
            1.0 if surface_mechanics_cfg is None else float(surface_mechanics_cfg.adhesion_scale)
        )
        self._surface_mechanics_repulsion_scale = (
            1.0 if surface_mechanics_cfg is None else float(surface_mechanics_cfg.repulsion_scale)
        )
        self._surface_mechanics_max_pair_strength = (
            None if surface_mechanics_cfg is None else surface_mechanics_cfg.max_pair_strength
        )
        surface_mechanics_limited_to_zero = (
            self._surface_mechanics_max_pair_strength is not None
            and float(self._surface_mechanics_max_pair_strength) <= 0.0
        )
        self._surface_mechanics_adhesion_enabled = bool(
            self._surface_mechanics_molecules
            and self._surface_mechanics_adhesion_scale != 0.0
            and not surface_mechanics_limited_to_zero
            and bool(jnp.any(self._surface_mechanics_adhesion_affinity != 0.0).item())
        )
        self._surface_mechanics_repulsion_enabled = bool(
            self._surface_mechanics_molecules
            and self._surface_mechanics_repulsion_scale != 0.0
            and not surface_mechanics_limited_to_zero
            and bool(jnp.any(self._surface_mechanics_repulsion_affinity != 0.0).item())
        )
        self._surface_mechanics_enabled = bool(
            self._surface_mechanics_adhesion_enabled
            or self._surface_mechanics_repulsion_enabled
        )
        reward_usage = analyze_reward_signal_usage(
            exp.rewards,
            self.types,
            reward_registry=self.reward_registry,
        )
        self._reward_signal_usage = reward_usage
        self._type_reward_field_values_needed = dict(reward_usage.field_values)
        self._type_reward_grad_needed = dict(reward_usage.grad)
        self._type_reward_contact_count_needed = dict(reward_usage.contact_count)
        self._type_reward_prev_neighbor_needed = dict(reward_usage.prev_neighbors)
        self._reward_signal_needs_field_values = any(reward_usage.field_values.values())
        self._reward_signal_needs_grad = any(reward_usage.grad.values())
        self._reward_signal_needs_contact_count = any(reward_usage.contact_count.values())
        self._reward_signal_needs_prev_neighbors = any(reward_usage.prev_neighbors.values())

        self._type_obs_field_needed: Dict[str, bool] = {}
        self._type_obs_grad_needed: Dict[str, bool] = {}
        self._type_obs_contact_needed: Dict[str, bool] = {}
        self._type_field_sample_needed: Dict[str, bool] = {}
        self._type_neighbor_cache_needed: Dict[str, bool] = {}
        self._type_neighbor_weight_needed: Dict[str, bool] = {}
        self._type_neighbor_direction_needed: Dict[str, bool] = {}
        self._type_obs_batched_weighted_names: Dict[str, Tuple[str, ...]] = {}
        self._type_obs_batched_direction_names: Dict[str, Tuple[str, ...]] = {}
        self._mechanics_geometry_needed = bool(
            self.world_dim > 0
            and self._total_agents > 0
            and (
                self._k_repulsion != 0.0
                or self._k_adhesion != 0.0
                or self._surface_mechanics_enabled
            )
        )
        self._contact_forces_by_agent = jnp.concatenate([
            jnp.full((self.type_static[t].N,), exp.types[t].physics.contact_forces, dtype=jnp.bool_)
            for t in self.types
        ]) if self.types else jnp.zeros((0,), dtype=jnp.bool_)
        self._has_contact_force_exclusions = any(
            not exp.types[t].physics.contact_forces for t in self.types
        )
        self._mechanics_weight_needed = bool(
            self._mechanics_geometry_needed
            and (
                self._k_adhesion != 0.0
                or self._surface_mechanics_adhesion_enabled
            )
        )
        self._mechanics_direction_needed = bool(self._mechanics_geometry_needed)
        self._mechanics_overlap_needed = bool(
            self._mechanics_geometry_needed
            and (
                self._k_repulsion != 0.0
                or self._surface_mechanics_repulsion_enabled
            )
        )
        # Retained for compatibility with existing tests/callers; 0D now always uses all-to-all semantics.
        self._type_0d_neighbor_cache_needed: Dict[str, bool] = {}
        for t in self.types:
            ts = self.type_static[t]
            obs_spec = ts.source_spec
            obs_field = any(feature.startswith("field:") for feature in obs_spec)
            obs_grad = any(feature.startswith("grad:") for feature in obs_spec)
            obs_contact = any(
                feature.startswith("contact:") or feature.startswith("contactdir:")
                for feature in obs_spec
            )
            obs_contact_weight = False
            obs_contact_direction = False
            weighted_names = []
            direction_names = []
            for feature in obs_spec:
                if feature.startswith("contactdir:"):
                    obs_contact_direction = True
                    obs_contact_weight = True
                    parts = feature.split(":")
                    if len(parts) == 3:
                        direction_names.append(parts[1])
                elif feature.startswith("contact:"):
                    parts = feature.split(":")
                    reducer = parts[2] if len(parts) > 2 else ""
                    if reducer in {"mean", "sum"}:
                        obs_contact_weight = True
                        if len(parts) > 1:
                            weighted_names.append(parts[1])
            unique_weighted_names = tuple(dict.fromkeys(weighted_names))
            unique_direction_names = tuple(dict.fromkeys(direction_names))
            self._type_obs_batched_weighted_names[t] = (
                unique_weighted_names if len(unique_weighted_names) > 1 else ()
            )
            self._type_obs_batched_direction_names[t] = (
                unique_direction_names if ts.so2_layout or len(unique_direction_names) > 1 else ()
            )
            sus_field = bool(ts.sus_field_idx.shape[0] > 0)
            sus_surface = bool(ts.sus_surface_idx.shape[0] > 0)
            movement_contact = bool(
                ts.velocity_requires_contact and ts.action_dims["vel"] > 0
            )
            self._type_obs_field_needed[t] = obs_field
            self._type_obs_grad_needed[t] = obs_grad
            self._type_obs_contact_needed[t] = obs_contact
            self._type_field_sample_needed[t] = bool(
                fields.shape[0] > 0
                and (obs_field or sus_field or reward_usage.field_values.get(t, False))
            )
            self._type_neighbor_cache_needed[t] = bool(
                ts.D > 0
                and (
                    obs_contact
                    or movement_contact
                    or sus_surface
                    or reward_usage.contact_count.get(t, False)
                    or reward_usage.prev_neighbors.get(t, False)
                )
            )
            self._type_neighbor_weight_needed[t] = bool(
                ts.D > 0
                and self._type_neighbor_cache_needed[t]
                and (obs_contact_weight or sus_surface)
            )
            self._type_neighbor_direction_needed[t] = bool(
                ts.D > 0
                and self._type_neighbor_cache_needed[t]
                and (obs_contact_direction or movement_contact)
            )
            self._type_0d_neighbor_cache_needed[t] = False

        self._post_geometry_weight_needed = any(self._type_neighbor_weight_needed.values())
        self._post_geometry_direction_needed = any(self._type_neighbor_direction_needed.values())
        self._post_geometry_include_mechanics = bool(
            self._mechanics_geometry_needed
            and (
                self._post_geometry_weight_needed
                or self._post_geometry_direction_needed
            )
        )
        self._geometry_cache_needed = bool(
            self.world_dim > 0
            and self._total_agents > 0
            and (
                self._mechanics_geometry_needed
                or any(self._type_neighbor_cache_needed.values())
            )
        )
        step_plan = build_step_execution_plan(self.types, self.type_static)
        self._step_execution_plan = step_plan
        self._policy_birth_types = step_plan.policy_birth_types
        self._policy_death_types = step_plan.policy_death_types
        self._policy_replacement_differentiation_types = (
            step_plan.policy_replacement_differentiation_types
        )
        self._policy_lifecycle_rng_types = step_plan.policy_lifecycle_rng_types
        self._lifecycle_mutation_rng_types = step_plan.lifecycle_mutation_rng_types
        self._policy_birth_type_set = step_plan.policy_birth_type_set
        self._policy_death_type_set = step_plan.policy_death_type_set
        self._policy_replacement_differentiation_type_set = (
            step_plan.policy_replacement_differentiation_type_set
        )
        self._policy_lifecycle_rng_type_set = step_plan.policy_lifecycle_rng_type_set
        self._lifecycle_mutation_rng_type_set = (
            step_plan.lifecycle_mutation_rng_type_set
        )
        self._perturbation_birth_types = step_plan.perturbation_birth_types
        self._perturbation_birth_type_set = step_plan.perturbation_birth_type_set
        self._type_susceptibility_needed = step_plan.type_susceptibility_needed
        self._type_step_mutations_needed = step_plan.type_step_mutations_needed
        self._has_step_perturbations = step_plan.has_step_perturbations
        geometry_positions_static = bool(
            not self._mechanics_geometry_needed
            and all(
                ts.stationary
                or (
                    ts.random_move_scale <= 0.0
                    and (
                        ts.action_dims["vel"] == 0
                        or ts.velocity_cap <= 0.0
                    )
                )
                for ts in self.type_static.values()
            )
        )
        geometry_membership_static = bool(
            not self._policy_birth_types
            and not self._policy_death_types
            and not self._policy_replacement_differentiation_types
            and not any(self._type_susceptibility_needed.values())
            and all(
                ts.death_prob <= 0.0
                and ts.prolif_prob <= 0.0
                and not (ts.spawn_prob > 0.0 and ts.spawn_count > 0)
                and not ts.pulse_enabled
                for ts in self.type_static.values()
            )
        )
        self._geometry_cache_reusable = bool(
            self._geometry_cache_needed
            and not self._mechanics_geometry_needed
            and geometry_positions_static
            and geometry_membership_static
        )

        self._cache_grad_needed = bool(
            self.world_static.dim == 2
            and fields.shape[0] > 0
            and (
                any(self._type_obs_grad_needed.values())
                or any(reward_usage.grad.values())
            )
        )

        if self._geometry_cache_needed:
            max_cell_radius = max(float(ts.cell_radius) for ts in self.type_static.values())
            max_interaction_range = 2.0 * max_cell_radius + self._adhesion_pad
            self._geometry_cache = build_neighbor_list_cache(
                max_agents=self._total_agents,
                dim=self.world_dim,
                size=self.world_static.size,
                radius=max_interaction_range,
                neighbor_limit=self._total_agents,
                dtype=jnp.float32,
            )

        # Exogenous function setup
        self._exo_specs: List[ExogenousSpec] = []
        self._exo_enabled = False
        self._exo_surface_needed = False
        self._exo_surface_ligands: List[str] = []
        self._exo_surface_targets: List[Optional[float]] = []
        self._exo_surface_cfg = getattr(exp, "exogenous", None)
        self._exogenous_functions = resolve_exogenous_functions(self._exo_surface_cfg)
        self._exo_kernel_y = None
        self._exo_kernel_x = None

        if self._exo_surface_cfg and getattr(self._exo_surface_cfg, "functions", None):
            self._exo_enabled = True
            # Raw means and per-cell deviations of the same ligand need
            # separate channels: the nonlinear transform precedes deposition.
            surface_sources: List[Tuple[str, Optional[float]]] = []
            for fn_cfg in self._exo_surface_cfg.functions:
                target = fn_cfg.params.get("absolute_deviation_target")
                target = None if target is None else float(target)
                for lig in fn_cfg.surface_ligands:
                    source = (lig, target)
                    if source not in surface_sources:
                        surface_sources.append(source)
            self._exo_surface_ligands = [name for name, _ in surface_sources]
            self._exo_surface_targets = [target for _, target in surface_sources]
            ligand_index = {source: i for i, source in enumerate(surface_sources)}

            for fn_cfg in self._exo_surface_cfg.functions:
                input_idx = jnp.array(
                    [field_name_to_idx.get(n, -1) for n in fn_cfg.input_fields],
                    dtype=jnp.int32,
                )
                output_fields = (
                    list(fn_cfg.output_fields)
                    if getattr(fn_cfg, "output_fields", None)
                    else ([fn_cfg.output_field] if fn_cfg.output_field else [])
                )
                output_idx = jnp.array(
                    [field_name_to_idx.get(n, -1) for n in output_fields],
                    dtype=jnp.int32,
                )
                target = fn_cfg.params.get("absolute_deviation_target")
                target = None if target is None else float(target)
                ligand_idx = jnp.array(
                    [ligand_index[(n, target)] for n in fn_cfg.surface_ligands],
                    dtype=jnp.int32,
                )
                definition = self._exogenous_functions.get(fn_cfg.name)
                fn = None if definition is None else definition.function
                spec = ExogenousSpec(
                    name=fn_cfg.name,
                    input_idx=input_idx,
                    output_idx=output_idx,
                    mode=fn_cfg.mode,
                    ligand_idx=ligand_idx,
                    fn=fn,
                    cfg=fn_cfg,
                )
                self._exo_specs.append(spec)
                if ligand_idx.shape[0] > 0:
                    self._exo_surface_needed = True

            # Precompute Gaussian kernels for surface density
            if self._exo_surface_needed and self.world_dim > 0:
                sigma_scale = float(self._exo_surface_cfg.surface_density.gaussian_sigma_scale)
                normalize_kernel = bool(self._exo_surface_cfg.surface_density.normalize_kernel)
                max_radius = 0.0
                for ts in self.type_static.values():
                    max_radius = max(max_radius, float(ts.cell_radius))
                sigma_world = max_radius * sigma_scale
                if self.world_dim == 2:
                    cell_y = self.world_static.size[0] / self.world_static.grid[0]
                    cell_x = self.world_static.size[1] / self.world_static.grid[1]
                    sigma_y = sigma_world / cell_y if cell_y > 0 else 0.0
                    sigma_x = sigma_world / cell_x if cell_x > 0 else 0.0
                    self._exo_kernel_y = gaussian_kernel1d(
                        sigma_y,
                        normalize=normalize_kernel,
                        dtype=jnp.float16,
                    )
                    self._exo_kernel_x = gaussian_kernel1d(
                        sigma_x,
                        normalize=normalize_kernel,
                        dtype=jnp.float16,
                    )
                elif self.world_dim == 1:
                    cell_x = self.world_static.size[0] / self.world_static.grid[0]
                    sigma_x = sigma_world / cell_x if cell_x > 0 else 0.0
                    self._exo_kernel_y = gaussian_kernel1d(
                        sigma_x,
                        normalize=normalize_kernel,
                        dtype=jnp.float16,
                    )
                    self._exo_kernel_x = None

    def _build_type_tf_templates(self, reset_key: jnp.ndarray) -> Dict[str, jnp.ndarray]:
        """Build reset-time TF templates for each type."""
        template_seed = jax.random.fold_in(reset_key, 0x5446)
        template_keys = jax.random.split(template_seed, max(1, len(self.types)))
        templates: Dict[str, jnp.ndarray] = {}
        for idx, t in enumerate(self.types):
            ts = self.type_static[t]
            mode = ts.tf_init_mode
            if ts.tf_dim <= 0:
                templates[t] = jnp.zeros((0,), dtype=_BIOCHEM_DTYPE)
            elif mode == "orthogonal_by_type":
                templates[t] = self._type_tf_init[t].astype(_BIOCHEM_DTYPE)
            elif mode == "random_by_type":
                templates[t] = jax.random.uniform(
                    template_keys[idx],
                    (ts.tf_dim,),
                    minval=0.0,
                    maxval=1.0,
                    dtype=_BIOCHEM_DTYPE,
                )
            elif mode == "random_by_agent":
                templates[t] = jnp.zeros((ts.tf_dim,), dtype=_BIOCHEM_DTYPE)
            elif mode == "maximally_spaced_by_agent":
                templates[t] = jnp.zeros((ts.tf_dim,), dtype=_BIOCHEM_DTYPE)
            elif mode == "proportional":
                templates[t] = jnp.zeros((ts.tf_dim,), dtype=_BIOCHEM_DTYPE)
            else:
                raise ValueError(f"Unsupported tf_init_mode '{mode}' for type '{t}'")
        return templates

    def _proportional_tf_template(self, ts: TypeStatic, initial_field_values: jnp.ndarray) -> jnp.ndarray:
        """Build the broadcast TF template from the configured reset-time source field."""
        if ts.tf_dim <= 0:
            return jnp.zeros((0,), dtype=_BIOCHEM_DTYPE)
        field_idx, init_max = self._tf_proportional_init[ts.name]
        value = initial_field_values[field_idx].astype(jnp.float32)
        denom = jnp.asarray(float(init_max), dtype=jnp.float32)
        normalized = jnp.clip(value / denom, 0.0, 1.0).astype(_BIOCHEM_DTYPE)
        return jnp.full((ts.tf_dim,), normalized, dtype=_BIOCHEM_DTYPE)

    def _apply_proportional_tf_init(
        self,
        pops: Dict[str, PopulationState],
        tf_type_init: Dict[str, jnp.ndarray],
        initial_field_values: jnp.ndarray,
    ) -> Tuple[Dict[str, PopulationState], Dict[str, jnp.ndarray]]:
        """Apply proportional TF templates to populations that requested that mode."""
        pops_out = dict(pops)
        tf_type_init_out = dict(tf_type_init)
        for t in self.types:
            ts = self.type_static[t]
            if ts.tf_init_mode != "proportional":
                continue
            template = self._proportional_tf_template(ts, initial_field_values)
            tf_type_init_out[t] = template
            pop = pops_out[t]
            tf = jnp.broadcast_to(template, (ts.N, ts.tf_dim)).astype(pop.biochem.tf.dtype)
            pop = pop.replace(biochem=pop.biochem.replace(tf=tf))
            pops_out[t] = self._zero_dead_population(pop)
        return pops_out, tf_type_init_out

    def _sample_maximally_spaced_tf(
        self,
        key: jnp.ndarray,
        ts: TypeStatic,
        sample_count: int,
    ) -> jnp.ndarray:
        """Sample a balanced, equal-weight Gaussian mixture of spaced TF states."""
        sample_count = int(sample_count)
        if ts.tf_dim <= 0:
            return jnp.zeros((sample_count, 0), dtype=_BIOCHEM_DTYPE)

        order_key, noise_key = jax.random.split(key)
        state_order = jax.random.permutation(
            order_key,
            jnp.arange(ts.tf_init_state_count, dtype=jnp.int32),
        )
        state_ids = jnp.take(
            state_order,
            jnp.mod(jnp.arange(sample_count, dtype=jnp.int32), ts.tf_init_state_count),
            axis=0,
        )
        selected_means = jnp.take(self._tf_state_means[ts.name], state_ids, axis=0)
        noise = jax.random.normal(
            noise_key,
            (sample_count, ts.tf_dim),
            dtype=jnp.float32,
        )
        samples = selected_means + jnp.asarray(ts.tf_init_state_std, dtype=jnp.float32) * noise
        return jnp.clip(samples, 0.0, 1.0).astype(_BIOCHEM_DTYPE)

    def _sample_tf_from_init_mode(
        self,
        key: jnp.ndarray,
        ts: TypeStatic,
        tf_template: jnp.ndarray,
        sample_count: int,
    ) -> jnp.ndarray:
        """Sample TF values using one type's reset initialization semantics."""
        sample_count = int(sample_count)
        if ts.tf_dim <= 0:
            return jnp.zeros((sample_count, 0), dtype=_BIOCHEM_DTYPE)
        if ts.tf_init_mode == "random_by_agent":
            return jax.random.uniform(
                key,
                (sample_count, ts.tf_dim),
                minval=0.0,
                maxval=1.0,
                dtype=_BIOCHEM_DTYPE,
            )
        if ts.tf_init_mode == "maximally_spaced_by_agent":
            return self._sample_maximally_spaced_tf(key, ts, sample_count)
        return jnp.broadcast_to(tf_template, (sample_count, ts.tf_dim)).astype(_BIOCHEM_DTYPE)

    def _sample_initial_tf(self, key: jnp.ndarray, ts: TypeStatic, tf_template: jnp.ndarray) -> jnp.ndarray:
        """Sample TF values for a full type population at reset."""
        return self._sample_tf_from_init_mode(key, ts, tf_template, ts.N)

    def _placement_count_vector(self, initial_count: jnp.ndarray, placements) -> jnp.ndarray:
        if not placements:
            return jnp.zeros((0,), dtype=jnp.int32)
        if all(getattr(placement, "fraction", None) is None for placement in placements):
            fraction_values = [1.0 / float(len(placements)) for _ in placements]
        else:
            fraction_values = [float(getattr(placement, "fraction")) for placement in placements]

        fractions = jnp.asarray(fraction_values, dtype=jnp.float32)
        initial_count = jnp.asarray(initial_count, dtype=jnp.int32)
        raw_counts = fractions * initial_count.astype(jnp.float32)
        counts = jnp.floor(raw_counts).astype(jnp.int32)
        remainder = initial_count - jnp.sum(counts)
        tie_break = jnp.linspace(1e-6, 0.0, counts.shape[0], dtype=jnp.float32)
        priorities = (raw_counts - counts.astype(jnp.float32)) + tie_break
        ranks = jnp.argsort(jnp.argsort(-priorities))
        return counts + (ranks < remainder).astype(jnp.int32)

    def _equal_box_positions_for_ranks(
        self,
        ranks: jnp.ndarray,
        count: jnp.ndarray,
        low_values,
        high_values,
        *,
        dim: int,
    ) -> jnp.ndarray:
        low = jnp.asarray(low_values, dtype=jnp.float32)
        high = jnp.asarray(high_values, dtype=jnp.float32)
        span = high - low
        safe_count = jnp.maximum(jnp.asarray(count, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32))

        if dim == 1:
            frac = (ranks.astype(jnp.float32) + 0.5) / safe_count.astype(jnp.float32)
            return (low[None, :] + frac[:, None] * span[None, :]).astype(jnp.float32)

        span0 = float(high_values[0] - low_values[0])
        span1 = float(high_values[1] - low_values[1])
        eps = 1e-8
        if abs(span0) <= eps and abs(span1) <= eps:
            center = 0.5 * (low + high)
            return jnp.broadcast_to(center[None, :], (ranks.shape[0], dim)).astype(jnp.float32)
        if abs(span1) <= eps:
            n0 = safe_count
            n1 = jnp.asarray(1, dtype=jnp.int32)
        elif abs(span0) <= eps:
            n0 = jnp.asarray(1, dtype=jnp.int32)
            n1 = safe_count
        else:
            ratio = jnp.asarray(max(span0 / span1, eps), dtype=jnp.float32)
            proposed_n0 = jnp.ceil(jnp.sqrt(safe_count.astype(jnp.float32) * ratio)).astype(jnp.int32)
            n0 = jnp.clip(proposed_n0, jnp.asarray(1, dtype=jnp.int32), safe_count)
            n1 = jnp.ceil(safe_count.astype(jnp.float32) / n0.astype(jnp.float32)).astype(jnp.int32)
            n1 = jnp.maximum(n1, jnp.asarray(1, dtype=jnp.int32))

        row = ranks // n1
        col = ranks - row * n1
        coord0 = low[0] + (row.astype(jnp.float32) + 0.5) * span[0] / n0.astype(jnp.float32)
        coord1 = low[1] + (col.astype(jnp.float32) + 0.5) * span[1] / n1.astype(jnp.float32)
        return jnp.stack([coord0, coord1], axis=-1).astype(jnp.float32)

    def _equal_annulus_positions_for_ranks(
        self,
        ranks: jnp.ndarray,
        count: jnp.ndarray,
        placement,
        world_size: jnp.ndarray,
    ) -> jnp.ndarray:
        center_raw = getattr(placement, "center", None)
        if center_raw is None:
            center = 0.5 * world_size
        else:
            center = jnp.asarray(center_raw, dtype=jnp.float32)
        radius_min = jnp.asarray(getattr(placement, "radius_min"), dtype=jnp.float32)
        radius_max = jnp.asarray(getattr(placement, "radius_max"), dtype=jnp.float32)
        radius = 0.5 * (radius_min + radius_max)
        safe_count = jnp.maximum(jnp.asarray(count, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32))
        theta = 2.0 * jnp.pi * ranks.astype(jnp.float32) / safe_count.astype(jnp.float32)
        offsets = jnp.stack([jnp.sin(theta), jnp.cos(theta)], axis=-1) * radius
        return jnp.mod(center[None, :] + offsets, world_size[None, :]).astype(jnp.float32)

    def _hex_annulus_positions_for_ranks(
        self,
        key: jnp.ndarray,
        ranks: jnp.ndarray,
        placement,
        world_size: jnp.ndarray,
    ) -> jnp.ndarray:
        """Return a compact hexagonal disk with an episode-random orientation.

        Slots are ordered from the center outward. Consequently a reset count
        below capacity still occupies a compact prefix, while complete centered
        hexagonal numbers (1, 7, 19, 37, ...) form exact closed shells. The
        random rigid rotation prevents the lattice from supplying a fixed x/y
        direction to otherwise isotropic tasks.
        """

        capacity = int(ranks.shape[0])
        shell = 0
        while 1 + 3 * shell * (shell + 1) < capacity:
            shell += 1
        axial = [
            (q, r)
            for q in range(-shell, shell + 1)
            for r in range(-shell, shell + 1)
            if max(abs(q), abs(r), abs(q + r)) <= shell
        ]
        axial.sort(
            key=lambda qr: (
                max(abs(qr[0]), abs(qr[1]), abs(qr[0] + qr[1])),
                math.atan2(math.sqrt(3.0) * 0.5 * qr[1], qr[0] + 0.5 * qr[1]),
            )
        )
        axial = axial[:capacity]
        base = jnp.asarray(
            [
                (float(q) + 0.5 * float(r), math.sqrt(3.0) * 0.5 * float(r))
                for q, r in axial
            ],
            dtype=jnp.float32,
        )
        base_radius = jnp.sqrt(jnp.sum(jnp.square(base), axis=-1))
        outer_radius = jnp.maximum(jnp.max(base_radius), jnp.asarray(1.0, dtype=jnp.float32))
        requested_radius = jnp.asarray(getattr(placement, "radius_max"), dtype=jnp.float32)
        base = base * (requested_radius / outer_radius)

        theta = jax.random.uniform(
            key,
            (),
            minval=0.0,
            maxval=2.0 * jnp.pi,
            dtype=jnp.float32,
        )
        rotation = jnp.asarray(
            [[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]],
            dtype=jnp.float32,
        )
        offsets = base @ rotation.T
        center_raw = getattr(placement, "center", None)
        center = (
            0.5 * world_size
            if center_raw is None
            else jnp.asarray(center_raw, dtype=jnp.float32)
        )
        return jnp.mod(center[None, :] + offsets, world_size[None, :]).astype(jnp.float32)

    def _sample_initial_positions_for_placement(
        self,
        key: jnp.ndarray,
        ts: TypeStatic,
        placement,
        world_size: jnp.ndarray,
        ranks: jnp.ndarray,
        placement_count: jnp.ndarray,
    ) -> jnp.ndarray:
        mode = getattr(placement, "mode", "uniform")
        spacing = getattr(placement, "spacing", "random")
        if mode == "point":
            point = jnp.asarray(getattr(placement, "point"), dtype=jnp.float32)
            return jnp.broadcast_to(point[None, :], (ts.N, ts.D)).astype(jnp.float32)
        if mode == "box":
            low_values = list(getattr(placement, "min"))
            high_values = list(getattr(placement, "max"))
            if spacing == "equal":
                return self._equal_box_positions_for_ranks(
                    ranks,
                    placement_count,
                    low_values,
                    high_values,
                    dim=ts.D,
                )
            low = jnp.asarray(low_values, dtype=jnp.float32)
            high = jnp.asarray(high_values, dtype=jnp.float32)
            return jax.random.uniform(
                key,
                (ts.N, ts.D),
                minval=low,
                maxval=high,
                dtype=jnp.float32,
            )
        if mode == "annulus":
            if spacing == "hex":
                return self._hex_annulus_positions_for_ranks(
                    key,
                    ranks,
                    placement,
                    world_size,
                )
            if spacing == "equal":
                return self._equal_annulus_positions_for_ranks(
                    ranks,
                    placement_count,
                    placement,
                    world_size,
                )
            angle_key, radius_key = jax.random.split(key)
            center_raw = getattr(placement, "center", None)
            if center_raw is None:
                center = 0.5 * world_size
            else:
                center = jnp.asarray(center_raw, dtype=jnp.float32)
            radius_min = jnp.asarray(getattr(placement, "radius_min"), dtype=jnp.float32)
            radius_max = jnp.asarray(getattr(placement, "radius_max"), dtype=jnp.float32)
            theta = jax.random.uniform(
                angle_key,
                (ts.N,),
                minval=0.0,
                maxval=2.0 * jnp.pi,
                dtype=jnp.float32,
            )
            radial_u = jax.random.uniform(
                radius_key,
                (ts.N,),
                minval=0.0,
                maxval=1.0,
                dtype=jnp.float32,
            )
            radius = jnp.sqrt(
                radius_min * radius_min + radial_u * (radius_max * radius_max - radius_min * radius_min)
            )
            offsets = jnp.stack([jnp.sin(theta), jnp.cos(theta)], axis=-1) * radius[:, None]
            return jnp.mod(center[None, :] + offsets, world_size[None, :]).astype(jnp.float32)
        low, high = 0.0, world_size
        if not ts.stationary and self.cfg.world.boundary != "wrap":
            low, high = _cell_wall_bounds(ts.cell_radius, world_size, jnp.float32)
        return jax.random.uniform(
            key,
            (ts.N, ts.D),
            minval=low,
            maxval=high,
            dtype=jnp.float32,
        )

    def _sample_initial_positions(self, key: jnp.ndarray, ts: TypeStatic, cfg_t, initial_count: jnp.ndarray) -> jnp.ndarray:
        if ts.D == 0:
            return jnp.zeros((ts.N, 0), dtype=_SPATIAL_DTYPE)
        placement = getattr(cfg_t, "initial_placement", None)
        world_size = jnp.asarray(self.world_static.size[:ts.D], dtype=jnp.float32)
        ranks = jnp.arange(ts.N, dtype=jnp.int32)
        placements = getattr(placement, "placements", None)
        if placements is not None:
            counts = self._placement_count_vector(initial_count, placements)
            keys = jax.random.split(key, len(placements))
            positions = jnp.zeros((ts.N, ts.D), dtype=jnp.float32)
            start = jnp.asarray(0, dtype=jnp.int32)
            for idx, subplacement in enumerate(placements):
                count = counts[idx]
                local_ranks = jnp.maximum(ranks - start, jnp.asarray(0, dtype=jnp.int32))
                candidate = self._sample_initial_positions_for_placement(
                    keys[idx],
                    ts,
                    subplacement,
                    world_size,
                    local_ranks,
                    count,
                )
                in_region = (ranks >= start) & (ranks < (start + count))
                positions = jnp.where(in_region[:, None], candidate, positions)
                start = start + count
            return positions.astype(jnp.float32)

        return self._sample_initial_positions_for_placement(
            key,
            ts,
            placement,
            world_size,
            ranks,
            jnp.asarray(initial_count, dtype=jnp.int32),
        )

    def _configured_initial_symmetry_axes(self) -> tuple[int, ...]:
        symmetry = getattr(self.cfg.world, "symmetry", None)
        if symmetry is None or self.world_static.dim <= 0:
            return ()
        if symmetry == "all":
            return tuple(range(self.world_static.dim))
        if symmetry == "x":
            return (min(1, self.world_static.dim - 1),)
        if symmetry == "y" and self.world_static.dim >= 2:
            return (0,)
        return ()

    def _sample_initial_symmetry(self, rng: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        axes = self._configured_initial_symmetry_axes()
        flip_mask = jnp.zeros((self.world_static.dim,), dtype=jnp.bool_)
        if not axes:
            return rng, flip_mask
        rng, symmetry_key = jax.random.split(rng)
        draws = jax.random.bernoulli(symmetry_key, shape=(len(axes),))
        for draw_idx, axis in enumerate(axes):
            flip_mask = flip_mask.at[axis].set(draws[draw_idx])
        return rng, flip_mask

    def _maybe_apply_initial_symmetry(self, pos: jnp.ndarray, flip_mask: jnp.ndarray) -> jnp.ndarray:
        if self.world_static.dim == 0 or pos.shape[1] == 0:
            return pos
        world_size = jnp.asarray(self.world_static.size[: pos.shape[1]], dtype=pos.dtype)
        mirrored = world_size[None, :] - pos
        active_mask = jnp.asarray(flip_mask[: pos.shape[1]], dtype=jnp.bool_)
        return jnp.where(active_mask[None, :], mirrored, pos)

    def enable_agent_critic_contact_geometry(self, focal_types) -> None:
        """Monotonically enable shared direction geometry for compact critics.

        This changes cache products only. It reuses the ordinary physical
        interaction radius and neighbor construction, so it cannot change
        contact membership, mechanics, observations, or transitions. Callers
        must invoke it before the first reset/JIT trace.
        """

        requested = frozenset(str(name) for name in focal_types)
        unknown = sorted(requested - set(self.types))
        if unknown:
            raise KeyError(f"Unknown compact critic focal types: {unknown}.")
        previous = frozenset(
            getattr(self, "_agent_critic_contact_geometry_types", ())
        )
        combined = previous | requested
        if combined == previous:
            return

        before_post_geometry = bool(any(self._type_neighbor_cache_needed.values()))
        before_direction = bool(self._post_geometry_direction_needed)
        before_cache = self._geometry_cache

        for type_name in combined:
            if self.world_dim <= 0:
                continue
            self._type_neighbor_cache_needed[type_name] = True
            self._type_neighbor_direction_needed[type_name] = True
        self._post_geometry_weight_needed = any(
            self._type_neighbor_weight_needed.values()
        )
        self._post_geometry_direction_needed = any(
            self._type_neighbor_direction_needed.values()
        )
        self._post_geometry_include_mechanics = bool(
            self._mechanics_geometry_needed
            and (
                self._post_geometry_weight_needed
                or self._post_geometry_direction_needed
            )
        )
        self._geometry_cache_needed = bool(
            self.world_dim > 0
            and self._total_agents > 0
            and (
                self._mechanics_geometry_needed
                or any(self._type_neighbor_cache_needed.values())
            )
        )
        if self._geometry_cache_needed and self._geometry_cache is None:
            max_cell_radius = max(
                float(ts.cell_radius) for ts in self.type_static.values()
            )
            max_interaction_range = 2.0 * max_cell_radius + self._adhesion_pad
            self._geometry_cache = build_neighbor_list_cache(
                max_agents=self._total_agents,
                dim=self.world_dim,
                size=self.world_static.size,
                radius=max_interaction_range,
                neighbor_limit=self._total_agents,
                dtype=jnp.float32,
            )

        geometry_positions_static = bool(
            not self._mechanics_geometry_needed
            and all(
                ts.stationary
                or (
                    ts.random_move_scale <= 0.0
                    and (
                        ts.action_dims["vel"] == 0
                        or ts.velocity_cap <= 0.0
                    )
                )
                for ts in self.type_static.values()
            )
        )
        geometry_membership_static = bool(
            not self._policy_birth_types
            and not self._policy_death_types
            and not self._policy_replacement_differentiation_types
            and not any(self._type_susceptibility_needed.values())
            and all(
                ts.death_prob <= 0.0
                and ts.prolif_prob <= 0.0
                and not (ts.spawn_prob > 0.0 and ts.spawn_count > 0)
                and not ts.pulse_enabled
                for ts in self.type_static.values()
            )
        )
        self._geometry_cache_reusable = bool(
            self._geometry_cache_needed
            and not self._mechanics_geometry_needed
            and geometry_positions_static
            and geometry_membership_static
        )

        def _post_cache_bytes(cache, has_geometry, has_direction):
            if cache is None or not has_geometry:
                return 0
            pairs = int(self._total_agents) * int(cache.max_neighbors)
            total = pairs * (
                int(jnp.dtype(jnp.int32).itemsize)
                + int(jnp.dtype(jnp.bool_).itemsize)
            )
            if has_direction:
                total += pairs * (self.world_dim + 1) * int(
                    jnp.dtype(jnp.float32).itemsize
                )
            return int(total)

        after_post_geometry = bool(any(self._type_neighbor_cache_needed.values()))
        after_direction = bool(self._post_geometry_direction_needed)
        before_bytes = _post_cache_bytes(
            before_cache,
            before_post_geometry,
            before_direction,
        )
        after_bytes = _post_cache_bytes(
            self._geometry_cache,
            after_post_geometry,
            after_direction,
        )
        prior_delta = int(
            getattr(self, "_agent_critic_geometry_cache_delta_bytes", 0)
        )
        self._agent_critic_geometry_cache_delta_bytes = prior_delta + max(
            after_bytes - before_bytes,
            0,
        )
        self._agent_critic_contact_geometry_types = tuple(
            name for name in self.types if name in combined
        )

    def agent_critic_feature_spec(self, type_name: str):
        """Return compact-critic metadata without adding adapter policy logic."""

        from .critic_features import build_agent_critic_feature_spec

        return build_agent_critic_feature_spec(self, type_name)

    def agent_critic_feature_packer(
        self,
        type_name: str,
        *,
        storage_dtype=jnp.float32,
    ):
        """Return the pure compact-critic packer for one focal type."""

        from .critic_features import build_agent_critic_feature_packer

        spec = self.agent_critic_feature_spec(type_name)
        return build_agent_critic_feature_packer(self, spec, storage_dtype)

    def reset(self, key):
        import jax
        pops = {}
        freelist = {}
        initial_alive = {}
        pulse_next_step = {}
        field_perturb_next_step = jnp.asarray(2147483647, dtype=jnp.int32)
        rng = key
        tf_type_init = self._build_type_tf_templates(key)
        defer_initial_mutations = bool(self._tf_proportional_init)
        next_life_id = jnp.asarray(0, dtype=jnp.int32)
        next_clone_id = jnp.asarray(0, dtype=jnp.int32)
        rng, initial_symmetry = self._sample_initial_symmetry(rng)
        for t in self.types:
            ts = self.type_static[t]
            cfg_t = self.cfg.types[t]
            rng, count_key = jax.random.split(rng)
            if cfg_t.min_initial is not None and cfg_t.max_initial is not None:
                min_initial = int(cfg_t.min_initial)
                max_initial = int(cfg_t.max_initial)
            elif cfg_t.init_count is not None:
                min_initial = max_initial = int(cfg_t.init_count)
            else:
                min_initial = 0
                max_initial = int(ts.N)
            if min_initial == max_initial:
                initial_count = jnp.asarray(min_initial, dtype=jnp.int32)
            else:
                initial_count = jax.random.randint(
                    count_key,
                    (),
                    minval=min_initial,
                    maxval=max_initial + 1,
                    dtype=jnp.int32,
                )
            if ts.D == 0:
                pos = jnp.zeros((ts.N, 0), dtype=_SPATIAL_DTYPE)
                vel = jnp.zeros((ts.N, 0), dtype=_SPATIAL_DTYPE)
            else:
                rng, k1 = jax.random.split(rng)
                pos = self._sample_initial_positions(k1, ts, cfg_t, initial_count)
                pos = self._maybe_apply_initial_symmetry(pos, initial_symmetry)
                if not ts.stationary and self.cfg.world.boundary != "wrap":
                    size = jnp.asarray(self.world_static.size[:ts.D], dtype=pos.dtype)
                    lower, upper = _cell_wall_bounds(ts.cell_radius, size, pos.dtype)
                    pos = jnp.clip(pos, lower, upper)
                vel = jnp.zeros((ts.N, ts.D), dtype=_SPATIAL_DTYPE)
            alive = (jnp.arange(ts.N, dtype=jnp.int32) < initial_count)
            alive_rank = jnp.cumsum(alive.astype(jnp.int32)) - 1
            alive_count = jnp.sum(alive.astype(jnp.int32))
            alive_idx = jnp.arange(ts.N, dtype=jnp.int32)
            sentinel = jnp.asarray(-1, dtype=jnp.int32)
            life_id = jnp.where(alive, next_life_id + alive_rank, sentinel)
            clone_id = jnp.where(alive, next_clone_id + alive_rank, sentinel)
            parent_id = jnp.full((ts.N,), -1, dtype=jnp.int32)
            if ts.min_division_time > 0.0:
                rng, division_key = jax.random.split(rng)
                division_elapsed_live = jax.random.uniform(
                    division_key,
                    (ts.N,),
                    minval=jnp.asarray(0.0, dtype=jnp.float32),
                    maxval=jnp.asarray(ts.min_division_time, dtype=jnp.float32),
                    dtype=jnp.float32,
                )
            else:
                division_elapsed_live = jnp.zeros((ts.N,), dtype=jnp.float32)
            division_elapsed = jnp.where(alive, division_elapsed_live, jnp.asarray(0.0, dtype=jnp.float32))
            if ts.min_death_time > 0.0:
                rng, death_key = jax.random.split(rng)
                death_elapsed_live = jax.random.uniform(
                    death_key,
                    (ts.N,),
                    minval=jnp.asarray(0.0, dtype=jnp.float32),
                    maxval=jnp.asarray(ts.min_death_time, dtype=jnp.float32),
                    dtype=jnp.float32,
                )
            else:
                death_elapsed_live = jnp.zeros((ts.N,), dtype=jnp.float32)
            death_elapsed = jnp.where(alive, death_elapsed_live, jnp.asarray(0.0, dtype=jnp.float32))
            next_life_id = next_life_id + alive_count
            next_clone_id = next_clone_id + alive_count
            if ts.R > 0:
                rng, rec_key = jax.random.split(rng)
                rec_init = _sample_receptor_init(rec_key, ts.N, ts.R)
            else:
                rec_init = jnp.zeros((ts.N, ts.R), dtype=_BIOCHEM_DTYPE)
            rng, tf_key = jax.random.split(rng)
            biochem = AgentBiochem(
                surf=jnp.zeros((ts.N, ts.L), dtype=_BIOCHEM_DTYPE),
                sec=jnp.zeros((ts.N, ts.P), dtype=_BIOCHEM_DTYPE),
                rec=rec_init,
                rec_act=jnp.zeros((ts.N, ts.R), dtype=_BIOCHEM_DTYPE),
                tf=self._sample_initial_tf(tf_key, ts, tf_type_init[t]),
            )
            mut_dtype = biochem.surf.dtype  # Keep mutation buffers aligned with biochemical tensor dtype
            mut = init_mutation_state(
                ts.N,
                ts.L,
                ts.P,
                ts.R,
                ts.tf_dim,
                ts.obs_dim,
                {
                    "surface_prod": ts.L if "surface_prod" in ts.mut_action_scale_heads else 0,
                    "surface_decay": ts.L if "surface_decay" in ts.mut_action_scale_heads else 0,
                    "secreted_prod": ts.P if "secreted_prod" in ts.mut_action_scale_heads else 0,
                    "secreted_decay": ts.P if "secreted_decay" in ts.mut_action_scale_heads else 0,
                    "secreted_release": ts.P if "secreted_release" in ts.mut_action_scale_heads else 0,
                    "receptor_prod": ts.R if "receptor_prod" in ts.mut_action_scale_heads else 0,
                    "receptor_decay": ts.R if "receptor_decay" in ts.mut_action_scale_heads else 0,
                    "field_endocytosis": (
                        ts.field_endocytosis_fidx.shape[0]
                        if "field_endocytosis" in ts.mut_action_scale_heads
                        else 0
                    ),
                },
                dtype=mut_dtype,
            )
            pop = PopulationState(
                pos=pos,
                vel=vel,
                cell_radius=jnp.full(
                    (ts.N,),
                    ts.cell_radius,
                    dtype=_SPATIAL_DTYPE,
                ),
                alive=alive,
                alive_count=alive_count,
                alive_idx=alive_idx,
                life_id=life_id,
                clone_id=clone_id,
                parent_id=parent_id,
                division_elapsed=division_elapsed,
                death_elapsed=death_elapsed,
                biochem=biochem,
                mutation=mut,
            )
            pop = self._zero_dead_population(pop)
            if not defer_initial_mutations:
                rng, pop = self._apply_initial_mutations(rng, pop, ts)
                pop = self._zero_dead_population(pop)
            pops[t] = pop
            idx = jnp.arange(ts.N, dtype=jnp.int32)
            double_idx = jnp.concatenate([idx, idx], axis=0)
            stack = lax.dynamic_slice(double_idx, (initial_count,), (ts.N,))
            top = jnp.asarray(ts.N, dtype=jnp.int32) - initial_count
            freelist[t]=FreeList(stack=stack, top=top)
            initial_alive[t] = pop.alive
            pulse_cfg = getattr(getattr(cfg_t, "perturbations", None), "transient_population_pulse", None)
            if pulse_cfg is not None and bool(getattr(pulse_cfg, "enabled", False)):
                rng, k_pulse = jax.random.split(rng)
                if t in self._pulse_group_ids:
                    k_pulse = _focal_event_group_key(key, self._pulse_group_ids[t])
                interval = jax.random.randint(
                    k_pulse,
                    (),
                    minval=ts.pulse_step_windows[0][0] if ts.pulse_step_windows else int(pulse_cfg.interval_steps.min),
                    maxval=(ts.pulse_step_windows[0][1] if ts.pulse_step_windows else int(pulse_cfg.interval_steps.max)) + 1,
                    dtype=jnp.int32,
                )
                pulse_next_step[t] = interval
            else:
                pulse_next_step[t] = jnp.asarray(2147483647, dtype=jnp.int32)
        if self.world_static.has_field_perturbation:
            rng, k_field_perturb = jax.random.split(rng)
            field_perturb_next_step = jax.random.randint(
                k_field_perturb,
                (),
                minval=int(self.world_static.field_perturb_interval_min),
                maxval=int(self.world_static.field_perturb_interval_max) + 1,
                dtype=jnp.int32,
            )
        field_key = None
        needs_field_rng = any(
            mode == "random" or (cfg.init_min is not None and cfg.init_max is not None)
            for mode, cfg in zip(self._field_init_modes, self._field_init_cfgs)
        )
        if needs_field_rng:
            rng, field_key = jax.random.split(rng)
        fields = self._init_world_fields(pops, field_key)
        prev_alive = {t: pops[t].alive for t in self.types}
        prev_lifecycle_mutant = {
            t: jnp.any(pops[t].mutation.lifecycle_mask, axis=1)
            for t in self.types
        }
        prev_neighbors_idx = {}
        prev_neighbors_mask = {}
        birth_parent = {t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types}
        differentiate_parent = {t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types}
        self_destruct = {t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types}
        field_count = len(self.world_static.field_names)
        field_efflux = {}
        production_rates = {}
        secreted_production_rates = {}
        endocytosis_rates = {}
        active_vel = {}
        for t in self.types:
            ts = self.type_static[t]
            cache_t = self._geometry_cache
            if (
                cache_t is None
                or ts.D == 0
                or not self._type_reward_prev_neighbor_needed.get(t, False)
            ):
                neighbor_slots = 0
            else:
                neighbor_slots = int(cache_t.max_neighbors)
            prev_neighbors_idx[t] = jnp.zeros((ts.N, neighbor_slots), dtype=jnp.int32)
            prev_neighbors_mask[t] = jnp.zeros((ts.N, neighbor_slots), dtype=bool)
            shape = (ts.N, field_count) if field_count > 0 else (ts.N, 0)
            field_efflux[t] = jnp.zeros(shape, dtype=fields.dtype)
            production_rates[t] = jnp.zeros((ts.N,), dtype=fields.dtype)
            secreted_production_rates[t] = jnp.zeros(
                (ts.N, ts.P),
                dtype=fields.dtype,
            )
            endocytosis_rates[t] = jnp.zeros(shape, dtype=fields.dtype)
            active_vel[t] = jnp.zeros((ts.N, ts.D), dtype=pops[t].vel.dtype)
        rng, state_rng = jax.random.split(rng)
        state = EnvState(
            fields=fields,
            field_spatial_noise_factor=jnp.ones_like(fields),
            initial_field_values=jnp.zeros((field_count,), dtype=fields.dtype),
            field_decay=jnp.zeros((field_count,), dtype=fields.dtype),
            pops=pops,
            active_vel=active_vel,
            freelist=freelist,
            initial_alive=initial_alive,
            step_idx=jnp.array(0, jnp.int32),
            prev_alive=prev_alive,
            prev_lifecycle_mutant=prev_lifecycle_mutant,
            prev_neighbors_idx=prev_neighbors_idx,
            prev_neighbors_mask=prev_neighbors_mask,
            birth_parent=birth_parent,
            differentiate_parent=differentiate_parent,
            self_destruct=self_destruct,
            field_efflux=field_efflux,
            production_rates=production_rates,
            secreted_production_rates=secreted_production_rates,
            endocytosis_rates=endocytosis_rates,
            pulse_next_step=pulse_next_step,
            field_perturb_next_step=field_perturb_next_step,
            tf_type_init=tf_type_init,
            next_life_id=next_life_id,
            next_clone_id=next_clone_id,
            exo_key=state_rng,
            rng_key=state_rng,
            cache=None,
        )
        state = self._apply_exogenous(state)
        if self.world_static.has_environment_noise:
            env_noise_key, next_rng = jax.random.split(state.rng_key)
            state = state.replace(
                fields=_apply_environment_noise(
                    state.fields,
                    self.world_static.environment_noise_scale,
                    env_noise_key,
                ),
                rng_key=next_rng,
            )
        if self.world_static.has_spatial_noise:
            spatial_noise_key, next_rng = jax.random.split(state.rng_key)
            field_spatial_noise_factor = self._sample_field_spatial_noise_factor(
                spatial_noise_key,
                state.fields,
            )
            state = state.replace(
                fields=_apply_spatial_field_noise(state.fields, field_spatial_noise_factor),
                field_spatial_noise_factor=field_spatial_noise_factor,
                rng_key=next_rng,
            )
        state = state.replace(
            initial_field_values=self._extract_initial_field_values(state.fields)
        )
        if defer_initial_mutations:
            pops_next, tf_type_init_next = self._apply_proportional_tf_init(
                state.pops,
                state.tf_type_init,
                state.initial_field_values,
            )
            rng = state.rng_key
            for t in self.types:
                rng, pop = self._apply_initial_mutations(rng, pops_next[t], self.type_static[t])
                pops_next[t] = self._zero_dead_population(pop)
            rng, final_state_rng = jax.random.split(rng)
            state = state.replace(
                pops=pops_next,
                tf_type_init=tf_type_init_next,
                rng_key=final_state_rng,
            )
        cache0 = _build_step_cache(self, state)
        if self._reward_signal_needs_prev_neighbors:
            initial_prev_neighbors_idx = {}
            initial_prev_neighbors_mask = {}
            for t in self.types:
                if self._type_reward_prev_neighbor_needed.get(t, False):
                    idx_t, mask_t = _cached_neighbor_rows(self, cache0, t)
                    initial_prev_neighbors_idx[t] = idx_t
                    initial_prev_neighbors_mask[t] = mask_t
                else:
                    initial_prev_neighbors_idx[t] = state.prev_neighbors_idx[t]
                    initial_prev_neighbors_mask[t] = state.prev_neighbors_mask[t]
            state = state.replace(
                cache=cache0,
                prev_neighbors_idx=initial_prev_neighbors_idx,
                prev_neighbors_mask=initial_prev_neighbors_mask,
            )
        else:
            state = state.replace(cache=cache0)
        obs = self.observe_dict(state)
        return obs, state

    def rebuild_step_cache(self, state: EnvState) -> EnvState:
        """Recompute derived step data after externally editing environment state.

        Normal transitions maintain the cache, and ``step_core`` rebuilds
        reusable geometry before applying the next transition.  Analysis code
        that replaces state leaves and then observes or evaluates that edited
        state immediately should call this method first so all derived field and
        geometry values reflect the edit.
        """
        return state.replace(cache=_build_step_cache(self, state))

    def _init_world_fields(self, pops: Dict[str, PopulationState], rng_key):
        """Build the initial world field tensor using configured init modes."""
        base = self._init_fields
        if base.shape[0] == 0:
            return base
        dtype = base.dtype
        suffix_shape = base.shape[1:]
        alive_counts = [
            jnp.sum(pop.alive.astype(dtype))
            for pop in pops.values()
        ]
        if alive_counts:
            total_alive = jnp.add.reduce(jnp.stack(alive_counts, axis=0))
        else:
            total_alive = jnp.array(0, dtype=dtype)
        max_agents_total = sum(self.type_static[name].N for name in pops.keys())
        max_agents_total_arr = jnp.array(max_agents_total, dtype=dtype)
        if max_agents_total > 0:
            proportional_value = (
                (total_alive / max_agents_total_arr)
                * jnp.array(4.0, dtype=dtype)
            )
        else:
            proportional_value = jnp.array(0, dtype=dtype)
        need_random = any(
            mode == "random" or (cfg.init_min is not None and cfg.init_max is not None)
            for mode, cfg in zip(self._field_init_modes, self._field_init_cfgs)
        )
        if need_random:
            if rng_key is None:
                raise ValueError("Random field initialization requires a PRNG key.")
            keys = jax.random.split(rng_key, len(self._field_init_modes))
        else:
            keys = [None] * len(self._field_init_modes)
        per_field = []
        for idx, (mode, field_cfg) in enumerate(zip(self._field_init_modes, self._field_init_cfgs)):
            init_min = field_cfg.init_min
            init_max = field_cfg.init_max
            has_range = init_min is not None and init_max is not None
            if has_range:
                if keys[idx] is None:
                    raise ValueError("Ranged field initialization requires a PRNG key.")
                if field_cfg.init_integer:
                    min_int = int(round(float(init_min)))
                    max_int = int(round(float(init_max)))
                    if min_int == max_int:
                        sampled = jnp.asarray(min_int, dtype=dtype)
                    else:
                        sampled = jax.random.randint(
                            keys[idx],
                            (),
                            minval=min_int,
                            maxval=max_int + 1,
                            dtype=jnp.int32,
                        ).astype(dtype)
                else:
                    if float(init_min) == float(init_max):
                        sampled = jnp.asarray(float(init_min), dtype=dtype)
                    else:
                        sampled = jax.random.uniform(
                            keys[idx],
                            (),
                            minval=jnp.asarray(float(init_min), dtype=dtype),
                            maxval=jnp.asarray(float(init_max), dtype=dtype),
                            dtype=dtype,
                        )
                arr = jnp.full(suffix_shape, sampled, dtype=dtype)
            elif mode == "zero":
                arr = jnp.zeros(suffix_shape, dtype=dtype)
            elif mode == "one":
                arr = jnp.ones(suffix_shape, dtype=dtype)
            elif mode == "random":
                if keys[idx] is None:
                    raise ValueError("Random field initialization requires a PRNG key.")
                arr = jax.random.uniform(keys[idx], shape=suffix_shape, dtype=dtype)
            elif mode == "proportional":
                arr = jnp.full(suffix_shape, proportional_value, dtype=dtype)
            else:
                raise ValueError(f"Unsupported world field init mode '{mode}'.")
            per_field.append(arr)
        if not per_field:
            return base
        if suffix_shape:
            return jnp.stack(per_field, axis=0)
        return jnp.stack(per_field)

    def _sample_field_spatial_noise_factor(self, key, fields: jnp.ndarray) -> jnp.ndarray:
        """Sample one smoothed multiplicative noise tensor for the episode."""
        if fields.shape[0] == 0 or self.world_static.dim == 0:
            return jnp.ones_like(fields)
        keys = jax.random.split(key, fields.shape[0])
        noise_factors = []
        suffix_shape = fields.shape[1:]
        for idx, scale in enumerate(self._field_spatial_noise_scales):
            if scale <= 0.0:
                noise_factors.append(jnp.ones(suffix_shape, dtype=fields.dtype))
                continue

            white = jax.random.normal(keys[idx], suffix_shape, dtype=jnp.float32)
            kernel_size = int(round(self._field_spatial_noise_kernel_sizes[idx]))
            kernel_sigma = 0.0 if kernel_size <= 1 else float(kernel_size - 1) / 6.0
            kernel = gaussian_kernel1d(
                kernel_sigma,
                dtype=jnp.float32,
            )
            if self.world_static.dim == 2:
                smoothed = gaussian_blur_circular(white[None, :, :], kernel, kernel)[0]
            else:
                smoothed = gaussian_blur_circular(white[None, :], kernel)[0]
            centered = smoothed - jnp.mean(smoothed)
            rms = jnp.sqrt(jnp.mean(centered * centered))
            safe_rms = jnp.maximum(rms, jnp.asarray(1e-6, dtype=jnp.float32))
            normalized = jnp.where(
                rms > jnp.asarray(1e-6, dtype=jnp.float32),
                centered / safe_rms,
                jnp.zeros_like(centered),
            )
            factor = 1.0 + normalized * jnp.asarray(scale, dtype=jnp.float32)
            factor = jnp.maximum(factor, jnp.asarray(1e-6, dtype=jnp.float32))
            factor = factor / jnp.maximum(jnp.mean(factor), jnp.asarray(1e-6, dtype=jnp.float32))
            noise_factors.append(factor.astype(fields.dtype))
        return jnp.stack(noise_factors, axis=0)

    def _extract_initial_field_values(self, fields, tol: float = 1e-6):
        """Extract one scalar value per field from reset fields.

        Non-uniform fields are assigned 0.0 so reward terms can assume uniform-intent semantics.
        """
        if fields.shape[0] == 0:
            return jnp.zeros((0,), dtype=fields.dtype)
        flat = fields.reshape((fields.shape[0], -1)).astype(jnp.float32)
        first = flat[:, 0]
        max_dev = jnp.max(jnp.abs(flat - first[:, None]), axis=1)
        uniform = max_dev <= jnp.asarray(tol, dtype=jnp.float32)
        values = jnp.where(uniform, first, jnp.zeros_like(first))
        return values.astype(fields.dtype)

    # --------- Observation pack (JAX-friendly) ----------
    def _observe_pack(self, state, *, steering_axes_only=False):
        # Per-type array obs of shape [N, obs_dim] (dict of types)
        obs = {}
        ws = self.world_static
        grid = tuple(self.cfg.world.grid)

        cache: StepCache = state.cache if state.cache is not None else _build_step_cache(self, state)
        dFy_all = cache.grad_dFy
        dFx_all = cache.grad_dFx
        all_alive = cache.all_alive if cache is not None else None
        needs_0d_contact = bool(
            ws.dim == 0
            and any(self._type_obs_contact_needed.values())
        )
        if needs_0d_contact and all_alive is None:
            _, all_alive = _stack_all_agent_pos_alive(self, state)
        surface_cache: Dict[str, jnp.ndarray] = {}

        for t in self.types:
            ts = self.type_static[t]
            pop = state.pops[t]
            N = ts.N

            layout = ts.so2_layout
            if steering_axes_only and not (layout and ts.action_dims["vel"]):
                continue
            feats = []
            grad_features_present = self._type_obs_grad_needed.get(t, False)

            grad_stencil = None
            if ws.dim == 2 and pop.pos.shape[1] == 2 and grad_features_present:
                grad_stencil = _world_pos_to_grid_stencil(
                    pop.pos,
                    grid,
                    ws.grid_over_size,
                    boundary=self.cfg.world.boundary,
                )

            need_neighbors = (
                self._type_neighbor_cache_needed.get(t, False)
            )
            if need_neighbors:
                idx, m = _cached_neighbor_rows(self, cache, t)
            else:
                idx = m = None
            start, stop = self._type_slices[t]

            batched_contact: Dict[Tuple[str, str], jnp.ndarray] = {}
            batched_direction: Dict[str, jnp.ndarray] = {}
            if ws.dim > 0 and idx is not None:
                weighted_names = self._type_obs_batched_weighted_names[t]
                if weighted_names:
                    weighted_values = []
                    for name in weighted_names:
                        values = surface_cache.get(name)
                        if values is None:
                            values = _stack_surface_channel(self, state, name)
                            surface_cache[name] = values
                        weighted_values.append(values)
                    values_all = jnp.stack(weighted_values, axis=-1)
                    exposure_sum, exposure_weight = _geometry_weighted_exposure_sum_and_weight(
                        cache,
                        values_all,
                        start=int(start),
                        count=N,
                    )
                    exposure_mean = exposure_sum / jnp.maximum(
                        exposure_weight,
                        jnp.asarray(1e-6, dtype=exposure_sum.dtype),
                    )
                    for channel, name in enumerate(weighted_names):
                        batched_contact[(name, "sum")] = exposure_sum[:, channel]
                        batched_contact[(name, "mean")] = exposure_mean[:, channel]

                direction_names = self._type_obs_batched_direction_names[t]
                if direction_names:
                    direction_values = []
                    for name in direction_names:
                        values = surface_cache.get(name)
                        if values is None:
                            values = _stack_surface_channel(self, state, name)
                            surface_cache[name] = values
                        direction_values.append(values)
                    direction_all = _geometry_weighted_direction(
                        cache,
                        jnp.stack(direction_values, axis=-1),
                        start=int(start),
                        count=N,
                    )
                    for channel, name in enumerate(direction_names):
                        batched_direction[name] = direction_all[:, channel, :]

            gradients = {}
            if layout and grad_stencil is not None:
                names = tuple(v.split(":")[1] for v in layout.vectors if v.startswith("grad:"))
                indices = jnp.asarray([ws.field_names.index(name) for name in names], dtype=jnp.int32)
                (iy, ix), weights = grad_stencil
                # Gather only selected channels in one stencil application per component.
                def sample_grid(grid):
                    values = grid[indices[:, None, None], iy[None, :, :], ix[None, :, :]]
                    return jnp.sum(values * weights[None, :, :], axis=-1)
                gx, gy = sample_grid(dFx_all), sample_grid(dFy_all)
                for i, name in enumerate(names):
                    gradients[f"grad:{name}:x"] = gx[i]
                    gradients[f"grad:{name}:y"] = gy[i]

            for f in ts.source_spec:
                if f.startswith("field:"):
                    parts = f.split(":")
                    chan = parts[1] if len(parts) > 1 else ""
                    field_vals = None
                    if chan in ws.field_names:
                        fi = ws.field_names.index(chan)
                        samples = cache.field_samples.get(t, None)
                        if samples is not None and samples.shape[1] > fi:
                            field_vals = samples[:, fi]
                    if field_vals is None:
                        field_vals = jnp.zeros((N,), state.fields.dtype)
                    else:
                        field_vals = field_vals.astype(state.fields.dtype)
                    feats.append(field_vals)

                elif f.startswith("grad:"):
                    # grad:<chan>:<axis>
                    _, chan, axis = f.split(":")
                    if f in gradients:
                        feats.append(gradients[f])
                    elif grad_stencil is not None and (dFx_all is not None) and chan in ws.field_names:
                        fi = ws.field_names.index(chan)
                        dFy, dFx = dFy_all[fi], dFx_all[fi]
                        (iy, ix), weights = grad_stencil
                        grad_grid = dFx if axis == "x" else dFy
                        feats.append(jnp.sum(grad_grid[iy, ix] * weights, axis=-1))
                    else:
                        feats.append(jnp.zeros((N,), state.fields.dtype))

                elif f.startswith("contact:"):
                    # contact:<surface_name>:<reducer>
                    _, name, reducer = f.split(":")
                    channel_vals = surface_cache.get(name)
                    if channel_vals is None:
                        channel_vals = _stack_surface_channel(self, state, name)
                        surface_cache[name] = channel_vals
                    if ws.dim == 0 and ts.contact_radius > 0:
                        red = _contact_reduce_0d(
                            channel_vals,
                            all_alive,
                            start=int(start),
                            count=N,
                            reducer=reducer,
                        )
                        feats.append(red.astype(pop.biochem.surf.dtype))
                    elif idx is not None:
                        if (name, reducer) in batched_contact:
                            red = batched_contact[(name, reducer)]
                        elif reducer in {"mean", "sum"}:
                            red = _geometry_weighted_exposure(
                                cache,
                                channel_vals,
                                start=int(start),
                                count=N,
                                normalize=(reducer == "mean"),
                            ).squeeze(-1)
                        elif reducer == "count":
                            red = m.sum(axis=1).astype(pop.biochem.surf.dtype)
                        else:
                            values = channel_vals[:, None]
                            red = reduce_neighbors(values, idx, m, reducer=reducer).squeeze(-1)
                        feats.append(red.astype(pop.biochem.surf.dtype))
                    else:
                        feats.append(jnp.zeros((N,), pop.biochem.surf.dtype))

                elif f.startswith("contactdir:"):
                    # contactdir:<surface_name>:<axis>
                    parts = f.split(":")
                    if len(parts) == 3:
                        _, name, axis = parts
                        if idx is not None and ts.D > 0:
                            dir_vec = batched_direction.get(name)
                            if dir_vec is None:
                                channel_vals = surface_cache.get(name)
                                if channel_vals is None:
                                    channel_vals = _stack_surface_channel(self, state, name)
                                    surface_cache[name] = channel_vals
                                dir_vec = _geometry_weighted_direction(
                                    cache,
                                    channel_vals,
                                    start=int(start),
                                    count=N,
                                ).squeeze(1)
                            if axis == "x" and ts.D >= 2:
                                feats.append(dir_vec[:, 1])
                            elif axis == "y" and ts.D >= 2:
                                feats.append(dir_vec[:, 0])
                            elif axis == "x" and ts.D == 1:
                                feats.append(dir_vec[:, 0])
                            else:
                                feats.append(jnp.zeros((N,), pop.pos.dtype))
                        else:
                            feats.append(jnp.zeros((N,), pop.pos.dtype))
                    else:
                        feats.append(jnp.zeros((N,), pop.pos.dtype))

                elif f.startswith("self:vel:"):
                    axis = f.split(":")[-1]
                    if ts.D == 0:
                        feats.append(jnp.zeros((N,), pop.vel.dtype))
                    else:
                        feats.append(pop.vel[:, 1] if axis == "x" and ts.D >= 2 else pop.vel[:, 0])
                elif f.startswith("population:count"):
                    feats.append(jnp.ones((N,), jnp.float16)*pop.alive.sum())
                else:
                    feats.append(jnp.zeros((N,), jnp.float16))
            obs_t = jnp.stack(feats, axis=1) if feats else jnp.zeros((ts.N, 0), jnp.float16)
            if obs_t.ndim >= 1:
                mask = pop.alive.astype(obs_t.dtype)
                for _ in range(obs_t.ndim - 1):
                    mask = mask[..., None]
                obs_t = obs_t * mask
            perturbed = ts.has_sensing_noise or ts.has_observation_mutation
            if layout:
                from teloscope_survey_102_proliferative_rod_growth import so2
                scalars, vectors = layout.split_sources(obs_t.astype(jnp.float32))
            if perturbed:
                # In SO(2), apply a single gain to both components of each cue.
                obs_work = jnp.ones((N, ts.obs_dim), jnp.float32) if layout else obs_t.astype(jnp.float32)
                clamp_mask = jnp.zeros_like(obs_work, dtype=jnp.bool_)
                if ts.has_sensing_noise and ts.obs_dim > 0:
                    noise_key = jax.random.fold_in(
                        state.rng_key,
                        jnp.asarray(state.step_idx, dtype=jnp.uint32),
                    )
                    noise_key = jax.random.fold_in(
                        noise_key,
                        jnp.asarray(self._type_index[t] + 1, dtype=jnp.uint32),
                    )
                    sigma = ts.sensing_noise_scale.astype(jnp.float32)[None, :] * jnp.asarray(0.5, dtype=jnp.float32)
                    sensing_delta = jax.random.normal(noise_key, obs_work.shape, dtype=jnp.float32) * sigma
                    sensing_mask = ts.sensing_noise_scale[None, :] > 0
                    obs_work = jnp.where(sensing_mask, obs_work * (1.0 + sensing_delta), obs_work)
                    clamp_mask = clamp_mask | sensing_mask
                if ts.has_observation_mutation and ts.obs_dim > 0:
                    obs_mut_mask = pop.mutation.obs_mask
                    obs_mut_delta = pop.mutation.obs_val.astype(jnp.float32)
                    obs_work = jnp.where(obs_mut_mask, obs_work * (1.0 + obs_mut_delta), obs_work)
                    # Positive lognormal gains preserve signed features. Keep
                    # legacy clipping for the other modes and sensing noise.
                    if ts.mut_obs_mode != "lognormal":
                        clamp_mask = clamp_mask | obs_mut_mask
                obs_work = jnp.where(clamp_mask, jnp.maximum(obs_work, 0.0), obs_work)
                if layout:
                    s, k = len(layout.scalars), len(layout.vectors)
                    scalars = scalars * obs_work[:, :s]
                    vectors = vectors * obs_work[:, s:s + k, None]
                else:
                    obs_t = obs_work.astype(obs_t.dtype)
            if steering_axes_only:
                obs[t] = so2.world_axis(vectors)
                continue
            if layout:
                obs_t = so2.encode(scalars, vectors)
                if perturbed:
                    obs_t = obs_t.at[:, s + k:].multiply(obs_work[:, s + k:])
            obs[t] = obs_t
        return obs

    def observe_dict(self, state):
        # Rebuild step cache to reflect any external mutations (e.g., updated fields)
        obs_pack = self._observe_pack(state.replace(cache=None))
        obs={}
        for t in self.types:
            for i in range(self.type_static[t].N):
                obs[f"{t}:{i:05d}"] = jnp.where(state.pops[t].alive[i], obs_pack[t][i], 0.0)
        return obs
    
    def _population_pack_with_field_means(self, state):
        """Aggregate population-level statistics plus shared field summaries.

        For each type t we build feature matrix agent_feat[t] with columns:
            [alive_flag, pos (D), vel (D), surf (L), sec (P), rec (R), rec_act (R), tf (tf_dim),
             mut_surf_mask (L), mut_surf_val (L), mut_sec_mask (P), mut_sec_val (P),
             mut_rec_mask (R), mut_rec_val (R), mut_tf_mask (tf_dim), mut_tf_val (tf_dim),
             reward:<term>:<param> (1 per numeric reward param)]
        We then compute over ALIVE agents only:
            count_alive (scalar), mean(feature_dims), var(feature_dims)
        and concatenate these blocks for all types into a single flat vector, followed by
        shared world-field summaries:
            field_mean:<field>, field_efflux:<field>, field_decay:<field>
        Shape per type: 2 + 2*feat_len_t  (feat_len_t includes the alive flag column).
        """
        parts = []
        field_count = state.fields.shape[0] if state.fields.ndim > 0 else 0
        field_means_f32 = (
            _field_means(state.fields).astype(jnp.float32)
            if field_count > 0
            else jnp.zeros((0,), dtype=jnp.float32)
        )
        for t in self.types:
            ts = self.type_static[t]
            pop = state.pops[t]
            alive_flag = pop.alive.astype(_POPULATION_DTYPE)  # [N]
            reward_vals = self._reward_feature_values.get(t, None)
            blocks = [
                alive_flag[:, None],
                pop.pos.astype(_POPULATION_DTYPE)
                if ts.D > 0
                else jnp.zeros((ts.N, 0), _POPULATION_DTYPE),
                pop.vel.astype(_POPULATION_DTYPE)
                if ts.D > 0
                else jnp.zeros((ts.N, 0), _POPULATION_DTYPE),
                pop.biochem.surf.astype(_POPULATION_DTYPE),
                pop.biochem.sec.astype(_POPULATION_DTYPE),
                pop.biochem.rec.astype(_POPULATION_DTYPE),
                pop.biochem.rec_act.astype(_POPULATION_DTYPE),
                pop.biochem.tf.astype(_POPULATION_DTYPE),
                pop.mutation.surf_mask.astype(_POPULATION_DTYPE),
                pop.mutation.surf_val.astype(_POPULATION_DTYPE),
                pop.mutation.sec_mask.astype(_POPULATION_DTYPE),
                pop.mutation.sec_val.astype(_POPULATION_DTYPE),
                pop.mutation.rec_mask.astype(_POPULATION_DTYPE),
                pop.mutation.rec_val.astype(_POPULATION_DTYPE),
                pop.mutation.tf_mask.astype(_POPULATION_DTYPE),
                pop.mutation.tf_val.astype(_POPULATION_DTYPE),
            ]
            if reward_vals is not None and reward_vals.shape[0] > 0:
                blocks.append(
                    jnp.broadcast_to(
                        reward_vals.astype(_POPULATION_DTYPE)[None, :],
                        (ts.N, reward_vals.shape[0]),
                    )
                )
            feat = (
                jnp.concatenate(blocks, axis=1)
                if blocks
                else jnp.zeros((ts.N, 0), dtype=_POPULATION_DTYPE)
            )
            weights = alive_flag[:, None]
            n_alive = jnp.sum(alive_flag)
            safe = jnp.maximum(n_alive, jnp.float32(1.0))
            sumx = jnp.sum(feat * weights, axis=0)
            mean_feat = sumx / safe
            centered = jnp.where(
                pop.alive[:, None],
                feat - mean_feat[None, :],
                jnp.zeros_like(feat),
            )
            var_feat = jnp.sum(jnp.square(centered), axis=0) / safe
            var_feat = jnp.maximum(var_feat, jnp.float32(0.0))
            initial_alive_mask = state.initial_alive[t]
            initial_count = jnp.sum(initial_alive_mask.astype(_POPULATION_DTYPE))
            parts.append(
                jnp.concatenate(
                    [
                        jnp.array([n_alive], _POPULATION_DTYPE),
                        mean_feat,
                        var_feat,
                        jnp.array([initial_count], _POPULATION_DTYPE),
                    ]
                )
            )
        if field_count > 0:
            field_dtype = state.fields.dtype
            field_means = field_means_f32.astype(_POPULATION_DTYPE)
            total_efflux = jnp.zeros((field_count,), dtype=field_dtype)
            for t in self.types:
                efflux = state.field_efflux.get(t)
                if efflux is not None and efflux.shape[1] == field_count:
                    total_efflux = total_efflux + jnp.sum(efflux.astype(field_dtype), axis=0)
            shared_parts = []
            field_decay = state.field_decay.astype(_POPULATION_DTYPE)
            total_efflux = total_efflux.astype(_POPULATION_DTYPE)
            for field_idx in range(field_count):
                shared_parts.extend(
                    [
                        field_means[field_idx:field_idx + 1],
                        total_efflux[field_idx:field_idx + 1],
                        field_decay[field_idx:field_idx + 1],
                    ]
                )
            shared_tail = (
                jnp.concatenate(shared_parts)
                if shared_parts
                else jnp.zeros((0,), dtype=_POPULATION_DTYPE)
            )
            parts.append(shared_tail)
        if not parts:
            return jnp.zeros((0,), _POPULATION_DTYPE), field_means_f32
        return jnp.concatenate(parts, axis=0).astype(_POPULATION_DTYPE), field_means_f32

    def population_pack(self, state):
        pop_vec, _field_means = self._population_pack_with_field_means(state)
        return pop_vec

    def population_pack_with_field_means(self, state):
        """Return the population pack plus float32 world-field means."""
        return self._population_pack_with_field_means(state)

    def population_feature_layout(self, type_name: str) -> PopulationFeatureLayout:
        """Return the layout metadata for the requested type's population vector."""
        layout = self._population_feature_layout.get(type_name)
        if layout is None:
            raise KeyError(f"Unknown agent type '{type_name}'")
        return layout

    def biophysical_resolution_metadata(self) -> Dict[str, Any]:
        return dict(self.biophysical_resolution)

    def population_shared_feature_layout(self) -> Optional[PopulationSharedFeatureLayout]:
        """Return absolute layout metadata for the shared field-summary tail."""
        return self._population_shared_feature_layout

    def _apply_action_scale_mutation_groups(
        self,
        rng,
        action_scale,
        ts: TypeStatic,
        eligible_agents=None,
        *,
        per_agent_prob=None,
        per_step_prob=None,
    ):
        if per_agent_prob is None:
            per_agent_prob = ts.mut_action_scale_p_agent
        if per_step_prob is None:
            per_step_prob = ts.mut_action_scale_p_step
        updates = {}
        agent_hits = jnp.zeros((ts.N,), dtype=jnp.bool_)
        for head in ts.mut_action_scale_heads:
            mask_field = f"{head}_mask"
            value_field = f"{head}_val"
            next_mask, next_val, hits = apply_action_scale_mutations(
                jax.random.fold_in(rng, jnp.asarray(_ACTION_SCALE_HEAD_SALTS[head], dtype=jnp.uint32)),
                getattr(action_scale, mask_field),
                getattr(action_scale, value_field),
                ts.mut_action_scale_idx[head],
                std=ts.mut_action_scale_std,
                per_step_prob=per_step_prob,
                per_agent_prob=per_agent_prob,
                eligible_agents=eligible_agents,
                allow_remutation=ts.mut_action_scale_allow_remutation,
            )
            updates[mask_field] = next_mask
            updates[value_field] = next_val
            agent_hits = agent_hits | jnp.any(hits, axis=1)
        return action_scale.replace(**updates), agent_hits

    def _apply_initial_mutations(self, rng, pop: PopulationState, ts: TypeStatic):
        """Apply initialization-phase mutations based on configured timing."""
        alive_mask = pop.alive.astype(jnp.bool_)
        if alive_mask.ndim == 0 or pop.alive.shape[0] == 0:
            return rng, pop

        def initial_mutation_eligibility(timing: str, prolif_only: bool):
            if timing == "initialized":
                eligible = (
                    jnp.zeros_like(alive_mask, dtype=jnp.bool_)
                    if prolif_only
                    else alive_mask
                )
                return True, eligible
            if timing == "growth" and ts.mut_apply_at_initialization:
                return True, alive_mask
            return False, None

        def mutate(
            values,
            mask,
            pinned,
            idx,
            p_step,
            p_agent,
            mode,
            active_value,
            timing,
            nonneg,
            prolif_only,
            allow_remutation,
            has_bounds,
            min_value,
            max_value,
        ):
            nonlocal rng
            should_apply, eligible = initial_mutation_eligibility(timing, prolif_only)
            if idx.shape[0] == 0 or not should_apply or (p_agent <= 0 and p_step <= 0):
                return values, mask, pinned
            rng, key = jax.random.split(rng)
            v_new, m_mask, m_val, _ = _apply_configured_channel_mutations(
                key,
                values,
                mask,
                pinned,
                idx,
                p_step,
                p_agent,
                mode,
                alive_mask,
                nonneg,
                active_value=active_value,
                eligible_agents=eligible,
                allow_remutation=allow_remutation,
                min_value=(float(min_value) if has_bounds else None),
                max_value=(float(max_value) if has_bounds else None),
            )
            return v_new, m_mask, m_val

        surf, surf_mask, surf_val = mutate(pop.biochem.surf, pop.mutation.surf_mask, pop.mutation.surf_val,
                                           ts.mut_surf_idx, ts.mut_surf_initialization_p_step, ts.mut_surf_initialization_p_agent,
                                           ts.mut_surf_mode, ts.mut_surf_active_value, ts.mut_surf_timing, True, ts.mut_surf_prolif_only, ts.mut_surf_allow_remutation,
                                           ts.mut_surf_has_bounds, ts.mut_surf_min_value, ts.mut_surf_max_value)
        sec, sec_mask, sec_val = mutate(pop.biochem.sec, pop.mutation.sec_mask, pop.mutation.sec_val,
                                        ts.mut_sec_idx, ts.mut_sec_initialization_p_step, ts.mut_sec_initialization_p_agent,
                                        ts.mut_sec_mode, ts.mut_sec_active_value, ts.mut_sec_timing, True, ts.mut_sec_prolif_only, ts.mut_sec_allow_remutation,
                                        ts.mut_sec_has_bounds, ts.mut_sec_min_value, ts.mut_sec_max_value)
        rec, rec_mask, rec_val = mutate(pop.biochem.rec, pop.mutation.rec_mask, pop.mutation.rec_val,
                                        ts.mut_rec_idx, ts.mut_rec_initialization_p_step, ts.mut_rec_initialization_p_agent,
                                        ts.mut_rec_mode, ts.mut_rec_active_value, ts.mut_rec_timing, True, ts.mut_rec_prolif_only, ts.mut_rec_allow_remutation,
                                        ts.mut_rec_has_bounds, ts.mut_rec_min_value, ts.mut_rec_max_value)
        tf, tf_mask, tf_val = mutate(pop.biochem.tf, pop.mutation.tf_mask, pop.mutation.tf_val,
                                     ts.mut_tf_idx, ts.mut_tf_initialization_p_step, ts.mut_tf_initialization_p_agent,
                                     ts.mut_tf_mode, ts.mut_tf_active_value, ts.mut_tf_timing, False, ts.mut_tf_prolif_only, ts.mut_tf_allow_remutation,
                                     ts.mut_tf_has_bounds, ts.mut_tf_min_value, ts.mut_tf_max_value)
        obs_val = pop.mutation.obs_val
        obs_mask = pop.mutation.obs_mask
        obs_should_apply, obs_eligible = initial_mutation_eligibility(
            ts.mut_obs_timing,
            ts.mut_obs_prolif_only,
        )
        if ts.mut_obs_idx.shape[0] > 0 and obs_should_apply and (
            ts.mut_obs_initialization_p_agent > 0
            or ts.mut_obs_initialization_p_step > 0
        ):
            rng, key = jax.random.split(rng)
            sampler = _observation_mutation_sampler(ts.mut_obs_mode, ts.mut_obs_scale, ts.mut_obs_idx, obs_val.dtype)
            obs_val, obs_mask, _, _ = apply_channel_mutations(
                key,
                obs_val,
                obs_mask,
                obs_val,
                ts.mut_obs_idx,
                ts.mut_obs_initialization_p_step,
                ts.mut_obs_initialization_p_agent,
                sampler,
                eligible_agents=obs_eligible,
                allow_remutation=ts.mut_obs_allow_remutation,
            )
            # A receptor KO removes both measurements of its ligand. Same-type
            # daughters inherit these buffers through the ordinary birth path.
            for target, source in ts.initialized_ko_pairs:
                obs_mask = obs_mask.at[:, target].set(obs_mask[:, source])
                obs_val = obs_val.at[:, target].set(obs_val[:, source])
        policy_mutation = pop.mutation.policy
        policy_should_apply, policy_eligible = initial_mutation_eligibility(
            ts.mut_policy_timing,
            ts.mut_policy_prolif_only,
        )
        if ts.has_policy_mutation and policy_should_apply and (
            ts.mut_policy_initialization_p_agent > 0
            or ts.mut_policy_initialization_p_step > 0
        ):
            rng, key = jax.random.split(rng)
            policy_mutation, _ = apply_policy_mutation(
                key,
                policy_mutation,
                per_step_prob=ts.mut_policy_initialization_p_step,
                per_agent_prob=ts.mut_policy_initialization_p_agent,
                scale_min=ts.mut_policy_scale_min,
                scale_max=ts.mut_policy_scale_max,
                eligible_agents=policy_eligible,
                allow_remutation=ts.mut_policy_allow_remutation,
            )

        lifecycle_mask = pop.mutation.lifecycle_mask
        lifecycle_val = pop.mutation.lifecycle_val
        lifecycle_should_apply, lifecycle_eligible = initial_mutation_eligibility(
            ts.mut_lifecycle_timing,
            ts.mut_lifecycle_prolif_only,
        )
        if ts.has_lifecycle_mutation and lifecycle_should_apply and (
            ts.mut_lifecycle_initialization_p_agent > 0
            or ts.mut_lifecycle_initialization_p_step > 0
        ):
            rng, key = jax.random.split(rng)
            lifecycle_mask, lifecycle_val, _ = apply_lifecycle_mutations(
                key,
                lifecycle_mask,
                lifecycle_val,
                ts.mut_lifecycle_idx,
                ts.mut_lifecycle_vals,
                ts.mut_lifecycle_initialization_p_step,
                ts.mut_lifecycle_initialization_p_agent,
                eligible_agents=lifecycle_eligible,
                allow_remutation=ts.mut_lifecycle_allow_remutation,
            )

        action_scale = pop.mutation.action_scale
        action_scale_should_apply, action_scale_eligible = initial_mutation_eligibility(
            ts.mut_action_scale_timing,
            ts.mut_action_scale_prolif_only,
        )
        if ts.has_action_scale_mutation and action_scale_should_apply and (
            ts.mut_action_scale_initialization_p_agent > 0
            or ts.mut_action_scale_initialization_p_step > 0
        ):
            rng, key = jax.random.split(rng)
            action_scale, _ = self._apply_action_scale_mutation_groups(
                key,
                action_scale,
                ts,
                eligible_agents=action_scale_eligible,
                per_agent_prob=ts.mut_action_scale_initialization_p_agent,
                per_step_prob=ts.mut_action_scale_initialization_p_step,
            )

        biochem = pop.biochem.replace(surf=surf, sec=sec, rec=rec, tf=tf)
        mutation = pop.mutation.replace(
            surf_mask=surf_mask, surf_val=surf_val,
            sec_mask=sec_mask, sec_val=sec_val,
            rec_mask=rec_mask, rec_val=rec_val,
            tf_mask=tf_mask, tf_val=tf_val,
            obs_mask=obs_mask, obs_val=obs_val,
            lifecycle_mask=lifecycle_mask, lifecycle_val=lifecycle_val,
            policy=policy_mutation,
            action_scale=action_scale,
        )
        pop = pop.replace(biochem=biochem, mutation=mutation)
        return rng, pop

    def _zero_dead_population(self, pop: PopulationState) -> PopulationState:
        """Return a population state where every dead agent's data is zeroed."""
        alive = pop.alive.astype(jnp.bool_)
        if alive.ndim == 0 or pop.alive.shape[0] == 0:
            return pop

        def _broadcast_mask(arr):
            mask = alive
            for _ in range(max(arr.ndim - 1, 0)):
                mask = mask[..., None]
            return mask

        def _mask_numeric(arr):
            if arr.ndim == 0:
                return arr
            mask = _broadcast_mask(arr).astype(arr.dtype)
            return arr * mask

        def _mask_bool(arr):
            if arr.ndim == 0:
                return arr
            mask = _broadcast_mask(arr)
            return jnp.logical_and(arr, mask)

        biochem = pop.biochem.replace(
            surf=_mask_numeric(pop.biochem.surf),
            sec=_mask_numeric(pop.biochem.sec),
            rec=_mask_numeric(pop.biochem.rec),
            rec_act=_mask_numeric(pop.biochem.rec_act),
            tf=_mask_numeric(pop.biochem.tf),
        )
        policy = pop.mutation.policy.replace(
            active=_mask_bool(pop.mutation.policy.active),
            seed=_mask_numeric(pop.mutation.policy.seed),
            scale=_mask_numeric(pop.mutation.policy.scale),
        )
        action_scale = _map_action_scale_state(
            pop.mutation.action_scale,
            _mask_bool,
            _mask_numeric,
        )
        mutation = pop.mutation.replace(
            surf_mask=_mask_bool(pop.mutation.surf_mask),
            surf_val=_mask_numeric(pop.mutation.surf_val),
            sec_mask=_mask_bool(pop.mutation.sec_mask),
            sec_val=_mask_numeric(pop.mutation.sec_val),
            rec_mask=_mask_bool(pop.mutation.rec_mask),
            rec_val=_mask_numeric(pop.mutation.rec_val),
            tf_mask=_mask_bool(pop.mutation.tf_mask),
            tf_val=_mask_numeric(pop.mutation.tf_val),
            obs_mask=_mask_bool(pop.mutation.obs_mask),
            obs_val=_mask_numeric(pop.mutation.obs_val),
            lifecycle_mask=_mask_bool(pop.mutation.lifecycle_mask),
            lifecycle_val=_mask_numeric(pop.mutation.lifecycle_val),
            policy=policy,
            action_scale=action_scale,
        )

        pos = _mask_numeric(pop.pos)
        vel = _mask_numeric(pop.vel)
        division_elapsed = _mask_numeric(pop.division_elapsed)
        death_elapsed = _mask_numeric(pop.death_elapsed)
        return pop.replace(
            pos=pos,
            vel=vel,
            division_elapsed=division_elapsed,
            death_elapsed=death_elapsed,
            biochem=biochem,
            mutation=mutation,
        )

    def _zero_population_slots(self, pop: PopulationState, slot_indices: jnp.ndarray) -> PopulationState:
        """Zero only the requested slot rows, dropping out-of-bounds sentinels."""
        if pop.alive.ndim == 0 or pop.alive.shape[0] == 0:
            return pop

        def _zero_numeric(arr):
            if arr.ndim == 0 or arr.shape[0] == 0:
                return arr
            return arr.at[slot_indices].set(0, mode="drop")

        def _zero_bool(arr):
            if arr.ndim == 0 or arr.shape[0] == 0:
                return arr
            return arr.at[slot_indices].set(False, mode="drop")

        biochem = pop.biochem.replace(
            surf=_zero_numeric(pop.biochem.surf),
            sec=_zero_numeric(pop.biochem.sec),
            rec=_zero_numeric(pop.biochem.rec),
            rec_act=_zero_numeric(pop.biochem.rec_act),
            tf=_zero_numeric(pop.biochem.tf),
        )
        policy = pop.mutation.policy.replace(
            active=_zero_bool(pop.mutation.policy.active),
            seed=_zero_numeric(pop.mutation.policy.seed),
            scale=_zero_numeric(pop.mutation.policy.scale),
        )
        action_scale = _map_action_scale_state(
            pop.mutation.action_scale,
            _zero_bool,
            _zero_numeric,
        )
        mutation = pop.mutation.replace(
            surf_mask=_zero_bool(pop.mutation.surf_mask),
            surf_val=_zero_numeric(pop.mutation.surf_val),
            sec_mask=_zero_bool(pop.mutation.sec_mask),
            sec_val=_zero_numeric(pop.mutation.sec_val),
            rec_mask=_zero_bool(pop.mutation.rec_mask),
            rec_val=_zero_numeric(pop.mutation.rec_val),
            tf_mask=_zero_bool(pop.mutation.tf_mask),
            tf_val=_zero_numeric(pop.mutation.tf_val),
            obs_mask=_zero_bool(pop.mutation.obs_mask),
            obs_val=_zero_numeric(pop.mutation.obs_val),
            lifecycle_mask=_zero_bool(pop.mutation.lifecycle_mask),
            lifecycle_val=_zero_numeric(pop.mutation.lifecycle_val),
            policy=policy,
            action_scale=action_scale,
        )

        return pop.replace(
            pos=_zero_numeric(pop.pos),
            vel=_zero_numeric(pop.vel),
            division_elapsed=_zero_numeric(pop.division_elapsed),
            death_elapsed=_zero_numeric(pop.death_elapsed),
            biochem=biochem,
            mutation=mutation,
        )

    def _remove_population_slots(
        self,
        pop: PopulationState,
        fl: FreeList,
        remove_mask: jnp.ndarray,
    ) -> tuple[PopulationState, FreeList, jnp.ndarray]:
        """Recycle selected alive slots into the freelist and zero their payload."""
        slot_dim = pop.alive.shape[0]
        remove_mask = jnp.asarray(remove_mask, dtype=jnp.bool_)
        num_dead = jnp.sum(remove_mask.astype(jnp.int32))
        dead_idx = _true_indices(remove_mask, fl.stack.shape[0], fill_value=slot_dim)
        new_stack = _freelist_append_indices(fl.stack, fl.top, dead_idx, num_dead)
        fl = fl.replace(stack=new_stack, top=fl.top + num_dead)
        alive = jnp.where(remove_mask, False, pop.alive)
        alive_idx, alive_count = _remove_dead_from_alive_metadata(
            pop.alive_idx,
            pop.alive_count,
            remove_mask,
        )
        pop = pop.replace(
            alive=alive,
            alive_count=alive_count,
            alive_idx=alive_idx,
            life_id=pop.life_id,
        )
        pop = self._zero_population_slots(pop, dead_idx)
        return pop, fl, dead_idx

    def _realize_births_from_indices(
        self,
        pop: PopulationState,
        fl: FreeList,
        parent_idx: jnp.ndarray,
        parent_count: jnp.ndarray,
        rng: jnp.ndarray,
        next_life_id: jnp.ndarray,
    ):
        """Vectorised slot recycling for agent births."""
        stack = fl.stack
        stack_len = stack.shape[0]
        event_len = parent_idx.shape[0]
        slot_dim = pop.alive.shape[0]
        if stack_len == 0 or slot_dim == 0:
            return pop, fl, jnp.full_like(parent_idx, slot_dim), next_life_id

        available = fl.top
        take = jnp.minimum(available, jnp.asarray(parent_count, dtype=jnp.int32))
        start = available - take
        child_slots = _freelist_take_slots(stack, available, take, slot_dim, out_size=event_len)
        parent_idx_safe = jnp.clip(parent_idx, 0, jnp.maximum(slot_dim - 1, 0))
        life_rank = jnp.arange(event_len, dtype=jnp.int32)
        realized_parent_idx = jnp.where(life_rank < take, parent_idx, slot_dim)

        alive = pop.alive.at[child_slots].set(True, mode="drop")
        alive_idx = _append_prefix_indices(pop.alive_idx, pop.alive_count, child_slots, take)
        alive_count = pop.alive_count + take
        life_id = pop.life_id.at[child_slots].set(
            (next_life_id + life_rank).astype(pop.life_id.dtype),
            mode="drop",
        )
        clone_id = pop.clone_id.at[child_slots].set(pop.clone_id[parent_idx_safe], mode="drop")
        parent_id = pop.parent_id.at[child_slots].set(pop.life_id[parent_idx_safe], mode="drop")

        pos = _scatter_rows(pop.pos, child_slots, pop.pos[parent_idx_safe])
        if pop.pos.ndim == 2 and pop.pos.shape[1] > 0:
            dir_raw = jax.random.normal(rng, shape=(event_len, pop.pos.shape[1]), dtype=pop.pos.dtype)
            norms = jnp.linalg.norm(dir_raw, axis=1, keepdims=True)
            fallback_dir = jnp.zeros_like(dir_raw).at[:, 0].set(1.0)
            unit_dir = jnp.where(norms > 0, dir_raw / jnp.where(norms > 0, norms, 1.0), fallback_dir)
            spawn_distance = pop.cell_radius[parent_idx_safe].astype(pop.pos.dtype)
            child_pos = pop.pos[parent_idx_safe] + unit_dir * spawn_distance[:, None]
            world_size = jnp.asarray(self.world_static.size[: pop.pos.shape[1]], dtype=pop.pos.dtype)
            child_pos = _bound_world_positions(child_pos, world_size, self.cfg.world.boundary)
            pos = _scatter_rows(pos, child_slots, child_pos)
        vel = _scatter_rows(pop.vel, child_slots, pop.vel[parent_idx_safe])
        division_elapsed = pop.division_elapsed.at[child_slots].set(0.0, mode="drop")
        death_elapsed = pop.death_elapsed.at[child_slots].set(0.0, mode="drop")

        bio = pop.biochem
        if bio.surf.shape[1] > 0 or bio.sec.shape[1] > 0 or bio.rec.shape[1] > 0:
            surf = _copy_split_same_type_channel(bio.surf, parent_idx_safe, realized_parent_idx, child_slots)
            sec = _copy_split_same_type_channel(bio.sec, parent_idx_safe, realized_parent_idx, child_slots)
            rec = _copy_split_same_type_channel(bio.rec, parent_idx_safe, realized_parent_idx, child_slots)
        else:
            surf = bio.surf
            sec = bio.sec
            rec = bio.rec
        rec_act = _scatter_rows(bio.rec_act, child_slots, bio.rec_act[parent_idx_safe])
        tf = _scatter_rows(bio.tf, child_slots, bio.tf[parent_idx_safe])

        mutation = pop.mutation
        surf_mask = _scatter_rows(mutation.surf_mask, child_slots, mutation.surf_mask[parent_idx_safe])
        surf_val = _scatter_rows(mutation.surf_val, child_slots, mutation.surf_val[parent_idx_safe])
        sec_mask = _scatter_rows(mutation.sec_mask, child_slots, mutation.sec_mask[parent_idx_safe])
        sec_val = _scatter_rows(mutation.sec_val, child_slots, mutation.sec_val[parent_idx_safe])
        rec_mask = _scatter_rows(mutation.rec_mask, child_slots, mutation.rec_mask[parent_idx_safe])
        rec_val = _scatter_rows(mutation.rec_val, child_slots, mutation.rec_val[parent_idx_safe])
        tf_mask = _scatter_rows(mutation.tf_mask, child_slots, mutation.tf_mask[parent_idx_safe])
        tf_val = _scatter_rows(mutation.tf_val, child_slots, mutation.tf_val[parent_idx_safe])
        obs_mask = _scatter_rows(mutation.obs_mask, child_slots, mutation.obs_mask[parent_idx_safe])
        obs_val = _scatter_rows(mutation.obs_val, child_slots, mutation.obs_val[parent_idx_safe])
        lifecycle_mask = _scatter_rows(mutation.lifecycle_mask, child_slots, mutation.lifecycle_mask[parent_idx_safe])
        lifecycle_val = _scatter_rows(mutation.lifecycle_val, child_slots, mutation.lifecycle_val[parent_idx_safe])
        policy = mutation.policy.replace(
            active=mutation.policy.active.at[child_slots].set(mutation.policy.active[parent_idx_safe], mode="drop"),
            seed=mutation.policy.seed.at[child_slots].set(mutation.policy.seed[parent_idx_safe], mode="drop"),
            scale=mutation.policy.scale.at[child_slots].set(mutation.policy.scale[parent_idx_safe], mode="drop"),
        )
        action_scale = _copy_action_scale_rows(mutation.action_scale, child_slots, parent_idx_safe)

        pop_next = pop.replace(
            alive=alive,
            alive_count=alive_count,
            alive_idx=alive_idx,
            life_id=life_id,
            clone_id=clone_id,
            parent_id=parent_id,
            pos=pos,
            vel=vel,
            division_elapsed=division_elapsed,
            death_elapsed=death_elapsed,
            biochem=bio.replace(
                surf=surf,
                sec=sec,
                rec=rec,
                rec_act=rec_act,
                tf=tf,
            ),
            mutation=mutation.replace(
                surf_mask=surf_mask,
                surf_val=surf_val,
                sec_mask=sec_mask,
                sec_val=sec_val,
                rec_mask=rec_mask,
                rec_val=rec_val,
                tf_mask=tf_mask,
                tf_val=tf_val,
                obs_mask=obs_mask,
                obs_val=obs_val,
                lifecycle_mask=lifecycle_mask,
                lifecycle_val=lifecycle_val,
                policy=policy,
                action_scale=action_scale,
            ),
        )

        freelist_next = fl.replace(top=start)
        next_life_id = next_life_id + take
        return pop_next, freelist_next, realized_parent_idx, next_life_id

    def _normalize_differentiate_probs(self, probs: jnp.ndarray, ts_parent: TypeStatic) -> jnp.ndarray:
        """Normalize local per-agent differentiation probabilities; fallback to self-type when invalid."""
        if probs.ndim == 1:
            probs = probs[None, :]
        if probs.shape[1] == 0:
            return probs
        probs = jnp.clip(probs, 0.0, jnp.inf)
        totals = jnp.sum(probs, axis=-1, keepdims=True)
        fallback = jax.nn.one_hot(ts_parent.differentiate_self_local_idx, probs.shape[-1], dtype=probs.dtype)
        return jnp.where(totals > 0, probs / totals, fallback)

    def _realize_cross_type_births_from_indices(
        self,
        pop_child: PopulationState,
        fl_child: FreeList,
        pop_parent: PopulationState,
        parent_idx: jnp.ndarray,
        parent_count: jnp.ndarray,
        rng: jnp.ndarray,
        next_life_id: jnp.ndarray,
        *,
        child_type: str,
        tf_type_init: jnp.ndarray,
        inherit_parent_position: bool = False,
    ):
        """Materialize births into a different agent type (initialize child state from type defaults)."""
        stack = fl_child.stack
        stack_len = stack.shape[0]
        event_len = parent_idx.shape[0]
        slot_dim = pop_child.alive.shape[0]
        if stack_len == 0 or slot_dim == 0:
            return pop_child, fl_child, jnp.full_like(parent_idx, pop_parent.alive.shape[0]), next_life_id

        available = fl_child.top
        take = jnp.minimum(available, jnp.asarray(parent_count, dtype=jnp.int32))
        start = available - take
        child_slots = _freelist_take_slots(stack, available, take, slot_dim, out_size=event_len)
        parent_idx_safe = jnp.clip(parent_idx, 0, jnp.maximum(pop_parent.alive.shape[0] - 1, 0))
        life_rank = jnp.arange(event_len, dtype=jnp.int32)
        realized_parent_idx = jnp.where(life_rank < take, parent_idx, pop_parent.alive.shape[0])

        alive = pop_child.alive.at[child_slots].set(True, mode="drop")
        alive_idx = _append_prefix_indices(pop_child.alive_idx, pop_child.alive_count, child_slots, take)
        alive_count = pop_child.alive_count + take
        life_id = pop_child.life_id.at[child_slots].set(
            (next_life_id + life_rank).astype(pop_child.life_id.dtype),
            mode="drop",
        )
        clone_id = pop_child.clone_id.at[child_slots].set(pop_parent.clone_id[parent_idx_safe], mode="drop")
        parent_id = pop_child.parent_id.at[child_slots].set(pop_parent.life_id[parent_idx_safe], mode="drop")

        rng_dir, rng_rec, rng_tf = jax.random.split(rng, 3)
        pos = _scatter_rows(pop_child.pos, child_slots, pop_parent.pos[parent_idx_safe])
        if (
            not inherit_parent_position
            and pop_child.pos.ndim == 2
            and pop_child.pos.shape[1] > 0
        ):
            dir_raw = jax.random.normal(rng_dir, shape=(event_len, pop_child.pos.shape[1]), dtype=pop_child.pos.dtype)
            norms = jnp.linalg.norm(dir_raw, axis=1, keepdims=True)
            fallback_dir = jnp.zeros_like(dir_raw).at[:, 0].set(1.0)
            unit_dir = jnp.where(norms > 0, dir_raw / jnp.where(norms > 0, norms, 1.0), fallback_dir)
            spawn_distance = pop_parent.cell_radius[parent_idx_safe].astype(pop_child.pos.dtype)
            child_pos = pop_parent.pos[parent_idx_safe] + unit_dir * spawn_distance[:, None]
            world_size = jnp.asarray(self.world_static.size[: pop_child.pos.shape[1]], dtype=pop_child.pos.dtype)
            child_pos = _bound_world_positions(child_pos, world_size, self.cfg.world.boundary)
            pos = _scatter_rows(pos, child_slots, child_pos)
        vel = _scatter_rows(pop_child.vel, child_slots, pop_parent.vel[parent_idx_safe])
        division_elapsed = pop_child.division_elapsed.at[child_slots].set(0.0, mode="drop")
        death_elapsed = pop_child.death_elapsed.at[child_slots].set(0.0, mode="drop")

        bio = pop_child.biochem
        surf = _scatter_rows(bio.surf, child_slots, jnp.zeros((event_len, bio.surf.shape[1]), dtype=bio.surf.dtype))
        sec = _scatter_rows(bio.sec, child_slots, jnp.zeros((event_len, bio.sec.shape[1]), dtype=bio.sec.dtype))
        if bio.rec.ndim == 2 and bio.rec.shape[1] > 0:
            rec_init = _sample_receptor_init(rng_rec, event_len, bio.rec.shape[1]).astype(bio.rec.dtype)
            rec = _scatter_rows(bio.rec, child_slots, rec_init)
        else:
            rec = bio.rec
        rec_act = _scatter_rows(bio.rec_act, child_slots, jnp.zeros((event_len, bio.rec_act.shape[1]), dtype=bio.rec_act.dtype))
        if bio.tf.ndim == 2 and bio.tf.shape[1] > 0:
            ts_child = self.type_static[child_type]
            tf_init = self._sample_tf_from_init_mode(
                rng_tf,
                ts_child,
                tf_type_init,
                event_len,
            ).astype(bio.tf.dtype)
            tf = _scatter_rows(bio.tf, child_slots, tf_init)
        else:
            tf = bio.tf

        mut = pop_child.mutation
        surf_mask = _scatter_rows(mut.surf_mask, child_slots, jnp.zeros((event_len, mut.surf_mask.shape[1]), dtype=mut.surf_mask.dtype))
        surf_val = _scatter_rows(mut.surf_val, child_slots, jnp.zeros((event_len, mut.surf_val.shape[1]), dtype=mut.surf_val.dtype))
        sec_mask = _scatter_rows(mut.sec_mask, child_slots, jnp.zeros((event_len, mut.sec_mask.shape[1]), dtype=mut.sec_mask.dtype))
        sec_val = _scatter_rows(mut.sec_val, child_slots, jnp.zeros((event_len, mut.sec_val.shape[1]), dtype=mut.sec_val.dtype))
        rec_mask = _scatter_rows(mut.rec_mask, child_slots, jnp.zeros((event_len, mut.rec_mask.shape[1]), dtype=mut.rec_mask.dtype))
        rec_val = _scatter_rows(mut.rec_val, child_slots, jnp.zeros((event_len, mut.rec_val.shape[1]), dtype=mut.rec_val.dtype))
        tf_mask = _scatter_rows(mut.tf_mask, child_slots, jnp.zeros((event_len, mut.tf_mask.shape[1]), dtype=mut.tf_mask.dtype))
        tf_val = _scatter_rows(mut.tf_val, child_slots, jnp.zeros((event_len, mut.tf_val.shape[1]), dtype=mut.tf_val.dtype))
        obs_mask = _scatter_rows(mut.obs_mask, child_slots, jnp.zeros((event_len, mut.obs_mask.shape[1]), dtype=mut.obs_mask.dtype))
        obs_val = _scatter_rows(mut.obs_val, child_slots, jnp.zeros((event_len, mut.obs_val.shape[1]), dtype=mut.obs_val.dtype))
        lifecycle_mask = _scatter_rows(mut.lifecycle_mask, child_slots, jnp.zeros((event_len, mut.lifecycle_mask.shape[1]), dtype=mut.lifecycle_mask.dtype))
        lifecycle_val = _scatter_rows(mut.lifecycle_val, child_slots, jnp.zeros((event_len, mut.lifecycle_val.shape[1]), dtype=mut.lifecycle_val.dtype))
        policy = mut.policy.replace(
            active=mut.policy.active.at[child_slots].set(False, mode="drop"),
            seed=mut.policy.seed.at[child_slots].set(0, mode="drop"),
            scale=mut.policy.scale.at[child_slots].set(0.0, mode="drop"),
        )
        action_scale = _reset_action_scale_rows(mut.action_scale, child_slots)

        pop_next = pop_child.replace(
            alive=alive,
            alive_count=alive_count,
            alive_idx=alive_idx,
            life_id=life_id,
            clone_id=clone_id,
            parent_id=parent_id,
            pos=pos,
            vel=vel,
            division_elapsed=division_elapsed,
            death_elapsed=death_elapsed,
            biochem=bio.replace(
                surf=surf,
                sec=sec,
                rec=rec,
                rec_act=rec_act,
                tf=tf,
            ),
            mutation=mut.replace(
                surf_mask=surf_mask,
                surf_val=surf_val,
                sec_mask=sec_mask,
                sec_val=sec_val,
                rec_mask=rec_mask,
                rec_val=rec_val,
                tf_mask=tf_mask,
                tf_val=tf_val,
                obs_mask=obs_mask,
                obs_val=obs_val,
                lifecycle_mask=lifecycle_mask,
                lifecycle_val=lifecycle_val,
                policy=policy,
                action_scale=action_scale,
            ),
        )

        freelist_next = fl_child.replace(top=start)
        next_life_id = next_life_id + take
        return pop_next, freelist_next, realized_parent_idx, next_life_id

    def _realize_cross_type_births_with_parent_split_from_indices(
        self,
        pop_child: PopulationState,
        fl_child: FreeList,
        pop_parent: PopulationState,
        parent_idx: jnp.ndarray,
        parent_count: jnp.ndarray,
        rng: jnp.ndarray,
        next_life_id: jnp.ndarray,
        *,
        parent_type: str,
        child_type: str,
        tf_type_init: jnp.ndarray,
    ):
        """Materialize cross-type births while splitting overlapping parent internal channels."""
        stack = fl_child.stack
        stack_len = stack.shape[0]
        event_len = parent_idx.shape[0]
        slot_dim = pop_child.alive.shape[0]
        if stack_len == 0 or slot_dim == 0:
            return pop_child, fl_child, pop_parent, jnp.full_like(parent_idx, pop_parent.alive.shape[0]), next_life_id

        available = fl_child.top
        take = jnp.minimum(available, jnp.asarray(parent_count, dtype=jnp.int32))
        start = available - take
        child_slots = _freelist_take_slots(stack, available, take, slot_dim, out_size=event_len)
        parent_idx_safe = jnp.clip(parent_idx, 0, jnp.maximum(pop_parent.alive.shape[0] - 1, 0))
        life_rank = jnp.arange(event_len, dtype=jnp.int32)
        realized_parent_idx = jnp.where(life_rank < take, parent_idx, pop_parent.alive.shape[0])

        alive = pop_child.alive.at[child_slots].set(True, mode="drop")
        alive_idx = _append_prefix_indices(pop_child.alive_idx, pop_child.alive_count, child_slots, take)
        alive_count = pop_child.alive_count + take
        life_id = pop_child.life_id.at[child_slots].set(
            (next_life_id + life_rank).astype(pop_child.life_id.dtype),
            mode="drop",
        )
        clone_id = pop_child.clone_id.at[child_slots].set(pop_parent.clone_id[parent_idx_safe], mode="drop")
        parent_id = pop_child.parent_id.at[child_slots].set(pop_parent.life_id[parent_idx_safe], mode="drop")

        rng_dir, rng_rec, rng_tf = jax.random.split(rng, 3)
        pos = _scatter_rows(pop_child.pos, child_slots, pop_parent.pos[parent_idx_safe])
        if pop_child.pos.ndim == 2 and pop_child.pos.shape[1] > 0:
            dir_raw = jax.random.normal(rng_dir, shape=(event_len, pop_child.pos.shape[1]), dtype=pop_child.pos.dtype)
            norms = jnp.linalg.norm(dir_raw, axis=1, keepdims=True)
            fallback_dir = jnp.zeros_like(dir_raw).at[:, 0].set(1.0)
            unit_dir = jnp.where(norms > 0, dir_raw / jnp.where(norms > 0, norms, 1.0), fallback_dir)
            spawn_distance = pop_parent.cell_radius[parent_idx_safe].astype(pop_child.pos.dtype)
            child_pos = pop_parent.pos[parent_idx_safe] + unit_dir * spawn_distance[:, None]
            world_size = jnp.asarray(self.world_static.size[: pop_child.pos.shape[1]], dtype=pop_child.pos.dtype)
            child_pos = _bound_world_positions(child_pos, world_size, self.cfg.world.boundary)
            pos = _scatter_rows(pos, child_slots, child_pos)
        vel = _scatter_rows(pop_child.vel, child_slots, pop_parent.vel[parent_idx_safe])
        division_elapsed = pop_child.division_elapsed.at[child_slots].set(0.0, mode="drop")
        death_elapsed = pop_child.death_elapsed.at[child_slots].set(0.0, mode="drop")

        channel_map = self._birth_internal_channel_maps[(parent_type, child_type)]
        parent_bio = pop_parent.biochem
        child_bio = pop_child.biochem

        if channel_map["surf_has_overlap"]:
            if channel_map["surf_identity_layout"]:
                surf_half_rows = parent_bio.surf[parent_idx_safe] * jnp.asarray(0.5, dtype=parent_bio.surf.dtype)
                parent_surf = _scatter_rows(parent_bio.surf, realized_parent_idx, surf_half_rows)
                surf = _scatter_rows(child_bio.surf, child_slots, surf_half_rows.astype(child_bio.surf.dtype))
            else:
                child_surf_rows = jnp.zeros((event_len, child_bio.surf.shape[1]), dtype=child_bio.surf.dtype)
                parent_surf_rows, child_surf_rows = _split_birth_channel_rows(
                    parent_bio.surf,
                    realized_parent_idx,
                    channel_map["surf_child_to_parent"],
                    channel_map["surf_parent_split_mask"],
                    child_surf_rows,
                )
                parent_surf = _scatter_rows(parent_bio.surf, realized_parent_idx, parent_surf_rows)
                surf = _scatter_rows(child_bio.surf, child_slots, child_surf_rows)
        else:
            parent_surf = parent_bio.surf
            surf = _scatter_rows(child_bio.surf, child_slots, jnp.zeros((event_len, child_bio.surf.shape[1]), dtype=child_bio.surf.dtype))

        if channel_map["sec_has_overlap"]:
            if channel_map["sec_identity_layout"]:
                sec_half_rows = parent_bio.sec[parent_idx_safe] * jnp.asarray(0.5, dtype=parent_bio.sec.dtype)
                parent_sec = _scatter_rows(parent_bio.sec, realized_parent_idx, sec_half_rows)
                sec = _scatter_rows(child_bio.sec, child_slots, sec_half_rows.astype(child_bio.sec.dtype))
            else:
                child_sec_rows = jnp.zeros((event_len, child_bio.sec.shape[1]), dtype=child_bio.sec.dtype)
                parent_sec_rows, child_sec_rows = _split_birth_channel_rows(
                    parent_bio.sec,
                    realized_parent_idx,
                    channel_map["sec_child_to_parent"],
                    channel_map["sec_parent_split_mask"],
                    child_sec_rows,
                )
                parent_sec = _scatter_rows(parent_bio.sec, realized_parent_idx, parent_sec_rows)
                sec = _scatter_rows(child_bio.sec, child_slots, child_sec_rows)
        else:
            parent_sec = parent_bio.sec
            sec = _scatter_rows(child_bio.sec, child_slots, jnp.zeros((event_len, child_bio.sec.shape[1]), dtype=child_bio.sec.dtype))

        if channel_map["rec_has_overlap"]:
            if channel_map["rec_identity_layout"]:
                rec_half_rows = parent_bio.rec[parent_idx_safe] * jnp.asarray(0.5, dtype=parent_bio.rec.dtype)
                parent_rec = _scatter_rows(parent_bio.rec, realized_parent_idx, rec_half_rows)
                rec = _scatter_rows(child_bio.rec, child_slots, rec_half_rows.astype(child_bio.rec.dtype))
            else:
                if child_bio.rec.ndim == 2 and child_bio.rec.shape[1] > 0:
                    child_rec_rows = _sample_receptor_init(rng_rec, event_len, child_bio.rec.shape[1]).astype(child_bio.rec.dtype)
                else:
                    child_rec_rows = jnp.zeros((event_len, child_bio.rec.shape[1]), dtype=child_bio.rec.dtype)
                parent_rec_rows, child_rec_rows = _split_birth_channel_rows(
                    parent_bio.rec,
                    realized_parent_idx,
                    channel_map["rec_child_to_parent"],
                    channel_map["rec_parent_split_mask"],
                    child_rec_rows,
                )
                parent_rec = _scatter_rows(parent_bio.rec, realized_parent_idx, parent_rec_rows)
                rec = _scatter_rows(child_bio.rec, child_slots, child_rec_rows)
        else:
            parent_rec = parent_bio.rec
            if child_bio.rec.ndim == 2 and child_bio.rec.shape[1] > 0:
                rec_init = _sample_receptor_init(rng_rec, event_len, child_bio.rec.shape[1]).astype(child_bio.rec.dtype)
                rec = _scatter_rows(child_bio.rec, child_slots, rec_init)
            else:
                rec = child_bio.rec

        rec_act = _scatter_rows(child_bio.rec_act, child_slots, jnp.zeros((event_len, child_bio.rec_act.shape[1]), dtype=child_bio.rec_act.dtype))
        if child_bio.tf.ndim == 2 and child_bio.tf.shape[1] > 0:
            ts_child = self.type_static[child_type]
            tf_init = self._sample_tf_from_init_mode(
                rng_tf,
                ts_child,
                tf_type_init,
                event_len,
            ).astype(child_bio.tf.dtype)
            tf = _scatter_rows(child_bio.tf, child_slots, tf_init)
        else:
            tf = child_bio.tf

        mut = pop_child.mutation
        surf_mask = _scatter_rows(mut.surf_mask, child_slots, jnp.zeros((event_len, mut.surf_mask.shape[1]), dtype=mut.surf_mask.dtype))
        surf_val = _scatter_rows(mut.surf_val, child_slots, jnp.zeros((event_len, mut.surf_val.shape[1]), dtype=mut.surf_val.dtype))
        sec_mask = _scatter_rows(mut.sec_mask, child_slots, jnp.zeros((event_len, mut.sec_mask.shape[1]), dtype=mut.sec_mask.dtype))
        sec_val = _scatter_rows(mut.sec_val, child_slots, jnp.zeros((event_len, mut.sec_val.shape[1]), dtype=mut.sec_val.dtype))
        rec_mask = _scatter_rows(mut.rec_mask, child_slots, jnp.zeros((event_len, mut.rec_mask.shape[1]), dtype=mut.rec_mask.dtype))
        rec_val = _scatter_rows(mut.rec_val, child_slots, jnp.zeros((event_len, mut.rec_val.shape[1]), dtype=mut.rec_val.dtype))
        tf_mask = _scatter_rows(mut.tf_mask, child_slots, jnp.zeros((event_len, mut.tf_mask.shape[1]), dtype=mut.tf_mask.dtype))
        tf_val = _scatter_rows(mut.tf_val, child_slots, jnp.zeros((event_len, mut.tf_val.shape[1]), dtype=mut.tf_val.dtype))
        obs_mask = _scatter_rows(mut.obs_mask, child_slots, jnp.zeros((event_len, mut.obs_mask.shape[1]), dtype=mut.obs_mask.dtype))
        obs_val = _scatter_rows(mut.obs_val, child_slots, jnp.zeros((event_len, mut.obs_val.shape[1]), dtype=mut.obs_val.dtype))
        lifecycle_mask = _scatter_rows(mut.lifecycle_mask, child_slots, jnp.zeros((event_len, mut.lifecycle_mask.shape[1]), dtype=mut.lifecycle_mask.dtype))
        lifecycle_val = _scatter_rows(mut.lifecycle_val, child_slots, jnp.zeros((event_len, mut.lifecycle_val.shape[1]), dtype=mut.lifecycle_val.dtype))
        policy = mut.policy.replace(
            active=mut.policy.active.at[child_slots].set(False, mode="drop"),
            seed=mut.policy.seed.at[child_slots].set(0, mode="drop"),
            scale=mut.policy.scale.at[child_slots].set(0.0, mode="drop"),
        )
        action_scale = _reset_action_scale_rows(mut.action_scale, child_slots)

        pop_next = pop_child.replace(
            alive=alive,
            alive_count=alive_count,
            alive_idx=alive_idx,
            life_id=life_id,
            clone_id=clone_id,
            parent_id=parent_id,
            pos=pos,
            vel=vel,
            division_elapsed=division_elapsed,
            death_elapsed=death_elapsed,
            biochem=child_bio.replace(
                surf=surf,
                sec=sec,
                rec=rec,
                rec_act=rec_act,
                tf=tf,
            ),
            mutation=mut.replace(
                surf_mask=surf_mask,
                surf_val=surf_val,
                sec_mask=sec_mask,
                sec_val=sec_val,
                rec_mask=rec_mask,
                rec_val=rec_val,
                tf_mask=tf_mask,
                tf_val=tf_val,
                obs_mask=obs_mask,
                obs_val=obs_val,
                lifecycle_mask=lifecycle_mask,
                lifecycle_val=lifecycle_val,
                policy=policy,
                action_scale=action_scale,
            ),
        )
        pop_parent_next = pop_parent.replace(
            biochem=parent_bio.replace(
                surf=parent_surf,
                sec=parent_sec,
                rec=parent_rec,
            )
        )

        freelist_next = fl_child.replace(top=start)
        next_life_id = next_life_id + take
        return pop_next, freelist_next, pop_parent_next, realized_parent_idx, next_life_id

    def _apply_differentiation_births(
        self,
        pops: Dict[str, PopulationState],
        freelist: Dict[str, FreeList],
        parent_idx_by_type: Dict[str, jnp.ndarray],
        parent_count_by_type: Dict[str, jnp.ndarray],
        probs_by_parent: Dict[str, Optional[jnp.ndarray]],
        rng_by_parent: Dict[str, jnp.ndarray],
        next_life_id: jnp.ndarray,
        *,
        tf_type_init: Dict[str, jnp.ndarray],
        parent_types: Optional[Tuple[str, ...]] = None,
    ):
        """Apply births across types, optionally using stem-mode differentiation probabilities."""
        birth_parent_events = {
            t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types
        }
        active_parent_types = self.types if parent_types is None else parent_types
        for parent_type in active_parent_types:
            parent_idx = self._type_index[parent_type]
            parent_slots = parent_idx_by_type.get(parent_type)
            parent_count = parent_count_by_type.get(parent_type)
            if parent_slots is None or parent_count is None:
                continue
            ts_parent = self.type_static[parent_type]
            parent_pop_snapshot = pops[parent_type]
            parent_key = rng_by_parent.get(parent_type)
            if parent_key is None:
                parent_key = jax.random.PRNGKey(0)
            keys = jax.random.split(parent_key, len(self.types) + 1)
            sample_key = keys[0]
            child_keys = keys[1:]
            parent_count = jnp.asarray(parent_count, dtype=jnp.int32)
            rel = jnp.arange(parent_slots.shape[0], dtype=jnp.int32)
            valid_parent = rel < parent_count
            parent_idx_safe = jnp.clip(parent_slots, 0, jnp.maximum(parent_pop_snapshot.alive.shape[0] - 1, 0))

            if not (ts_parent.differentiate_enabled and ts_parent.differentiate_stem):
                pop_child, fl_child, realized_parent_idx, next_life_id = self._realize_births_from_indices(
                    pops[parent_type],
                    freelist[parent_type],
                    parent_slots,
                    parent_count,
                    child_keys[parent_idx],
                    next_life_id,
                )
                realized_any = jnp.zeros_like(parent_pop_snapshot.alive, dtype=jnp.bool_)
                realized_any = realized_any.at[realized_parent_idx].set(True, mode="drop")
                pops[parent_type] = pop_child.replace(
                    division_elapsed=jnp.where(
                        realized_any,
                        jnp.zeros_like(pop_child.division_elapsed),
                        pop_child.division_elapsed,
                    )
                )
                freelist[parent_type] = fl_child
                birth_parent_events[parent_type] = realized_any
                continue

            probs_raw = probs_by_parent.get(parent_type)
            if probs_raw is None or probs_raw.shape[1] == 0:
                probs_raw = jnp.zeros(
                    (parent_pop_snapshot.alive.shape[0], ts_parent.differentiate_child_indices.shape[0]),
                    dtype=jnp.float16,
                )
            probs = self._normalize_differentiate_probs(probs_raw[parent_idx_safe], ts_parent)
            logits = jnp.log(jnp.clip(probs, 1e-12, 1.0))
            target_local_idx = jax.random.categorical(sample_key, logits, axis=-1).astype(jnp.int32)
            target_idx = jnp.take(ts_parent.differentiate_child_indices, target_local_idx, axis=0)

            realized_any = jnp.zeros_like(parent_pop_snapshot.alive, dtype=jnp.bool_)
            for child_type in ts_parent.differentiate_child_types:
                child_idx = self._type_index[child_type]
                child_parent_mask = valid_parent & (target_idx == child_idx)
                child_parent_idx = _compact_indices(
                    parent_slots,
                    child_parent_mask,
                    fill_value=parent_pop_snapshot.alive.shape[0],
                )
                child_parent_count = jnp.sum(child_parent_mask.astype(jnp.int32))
                if child_idx == parent_idx:
                    pop_child, fl_child, realized_parent_idx, next_life_id = self._realize_births_from_indices(
                        pops[parent_type],
                        freelist[parent_type],
                        child_parent_idx,
                        child_parent_count,
                        child_keys[child_idx],
                        next_life_id,
                    )
                    pops[parent_type] = pop_child
                    freelist[parent_type] = fl_child
                    parent_pop_snapshot = pop_child
                else:
                    channel_map = self._birth_internal_channel_maps[(parent_type, child_type)]
                    if channel_map["needs_internal_split"]:
                        pop_child, fl_child, pop_parent_updated, realized_parent_idx, next_life_id = self._realize_cross_type_births_with_parent_split_from_indices(
                            pops[child_type],
                            freelist[child_type],
                            parent_pop_snapshot,
                            child_parent_idx,
                            child_parent_count,
                            child_keys[child_idx],
                            next_life_id,
                            parent_type=parent_type,
                            child_type=child_type,
                            tf_type_init=tf_type_init[child_type],
                        )
                        pops[parent_type] = pop_parent_updated
                        parent_pop_snapshot = pop_parent_updated
                    else:
                        pop_child, fl_child, realized_parent_idx, next_life_id = self._realize_cross_type_births_from_indices(
                            pops[child_type],
                            freelist[child_type],
                            parent_pop_snapshot,
                            child_parent_idx,
                            child_parent_count,
                            child_keys[child_idx],
                            next_life_id,
                            child_type=child_type,
                            tf_type_init=tf_type_init[child_type],
                        )
                    pops[child_type] = pop_child
                    freelist[child_type] = fl_child
                realized_any = realized_any.at[realized_parent_idx].set(True, mode="drop")

            birth_parent_events[parent_type] = realized_any
            pops[parent_type] = pops[parent_type].replace(
                division_elapsed=jnp.where(
                    realized_any,
                    jnp.zeros_like(pops[parent_type].division_elapsed),
                    pops[parent_type].division_elapsed,
                )
            )

        return pops, freelist, birth_parent_events, next_life_id

    def _apply_replacement_differentiation(
        self,
        pops: Dict[str, PopulationState],
        freelist: Dict[str, FreeList],
        candidate_parent_mask_by_type: Dict[str, jnp.ndarray],
        probs_by_parent: Dict[str, Optional[jnp.ndarray]],
        rng_by_parent: Dict[str, jnp.ndarray],
        next_life_id: jnp.ndarray,
        *,
        tf_type_init: Dict[str, jnp.ndarray],
    ):
        """Apply non-stem differentiation as source replacement into a target type."""
        differentiate_parent_events = {
            t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types
        }
        for parent_type in self._policy_replacement_differentiation_types:
            parent_idx = self._type_index[parent_type]
            ts_parent = self.type_static[parent_type]
            parent_pop_snapshot = pops[parent_type]
            if parent_pop_snapshot.alive.shape[0] == 0:
                continue

            candidate_mask = candidate_parent_mask_by_type.get(parent_type)
            if candidate_mask is None:
                candidate_mask = jnp.zeros_like(parent_pop_snapshot.alive, dtype=jnp.bool_)
            candidate_mask = jnp.asarray(candidate_mask, dtype=jnp.bool_) & parent_pop_snapshot.alive
            parent_key = rng_by_parent.get(parent_type)
            if parent_key is None:
                parent_key = jax.random.PRNGKey(0)
            keys = jax.random.split(parent_key, len(self.types) + 1)
            sample_key = keys[0]
            child_keys = keys[1:]

            probs_raw = probs_by_parent.get(parent_type)
            if probs_raw is None or probs_raw.shape[1] == 0:
                probs_raw = jnp.zeros(
                    (parent_pop_snapshot.alive.shape[0], ts_parent.differentiate_child_indices.shape[0]),
                    dtype=jnp.float16,
                )
            probs = self._normalize_differentiate_probs(probs_raw, ts_parent)
            logits = jnp.log(jnp.clip(probs, 1e-12, 1.0))
            target_local_idx = jax.random.categorical(sample_key, logits, axis=-1).astype(jnp.int32)
            target_idx = jnp.take(ts_parent.differentiate_child_indices, target_local_idx, axis=0)
            active_mask = candidate_mask & (target_idx != parent_idx)

            realized_any = jnp.zeros_like(parent_pop_snapshot.alive, dtype=jnp.bool_)
            parent_slots_all = jnp.arange(parent_pop_snapshot.alive.shape[0], dtype=jnp.int32)
            for child_type in ts_parent.differentiate_child_types:
                child_idx = self._type_index[child_type]
                if child_idx == parent_idx:
                    continue
                child_parent_mask = active_mask & (target_idx == child_idx)
                child_parent_idx = _compact_indices(
                    parent_slots_all,
                    child_parent_mask,
                    fill_value=parent_pop_snapshot.alive.shape[0],
                )
                child_parent_count = jnp.sum(child_parent_mask.astype(jnp.int32))
                pop_child, fl_child, realized_parent_idx, next_life_id = self._realize_cross_type_births_from_indices(
                    pops[child_type],
                    freelist[child_type],
                    parent_pop_snapshot,
                    child_parent_idx,
                    child_parent_count,
                    child_keys[child_idx],
                    next_life_id,
                    child_type=child_type,
                    tf_type_init=tf_type_init[child_type],
                    inherit_parent_position=True,
                )
                pops[child_type] = pop_child
                freelist[child_type] = fl_child
                realized_any = realized_any.at[realized_parent_idx].set(True, mode="drop")

            pop_parent, fl_parent, _ = self._remove_population_slots(
                pops[parent_type],
                freelist[parent_type],
                realized_any,
            )
            pops[parent_type] = pop_parent
            freelist[parent_type] = fl_parent
            differentiate_parent_events[parent_type] = realized_any

        return pops, freelist, differentiate_parent_events, next_life_id

    def _realize_spawns(
        self,
        pop: PopulationState,
        fl: FreeList,
        count: jnp.ndarray,
        rng: jnp.ndarray,
        ts: TypeStatic,
        tf_type_init: jnp.ndarray,
        next_life_id: jnp.ndarray,
        next_clone_id: jnp.ndarray,
    ):
        """Materialize spontaneous births for empty slots without parent cloning.

        Returns the updated population, freelist, spawned mask, and updated life/clone counters.
        """
        count = jnp.asarray(count, dtype=jnp.int32)
        available = fl.top
        take = jnp.minimum(available, count)
        empty_mask = jnp.zeros_like(pop.alive, dtype=jnp.bool_)

        def _spawn_body(_):
            stack = fl.stack
            stack_len = stack.shape[0]
            start = available - take
            child_slots = _freelist_take_slots(stack, available, take, pop.alive.shape[0])
            spawn_mask = jnp.zeros_like(pop.alive, dtype=jnp.bool_).at[child_slots].set(True, mode="drop")
            spawn_count_realized = take
            spawn_rank = jnp.arange(stack_len, dtype=jnp.int32)

            alive = pop.alive.at[child_slots].set(True, mode="drop")
            alive_idx = _append_prefix_indices(pop.alive_idx, pop.alive_count, child_slots, take)
            alive_count = pop.alive_count + take
            fresh_life_id = next_life_id + spawn_rank
            fresh_clone_id = next_clone_id + spawn_rank
            sentinel = jnp.asarray(-1, dtype=pop.parent_id.dtype)
            life_id = pop.life_id.at[child_slots].set(fresh_life_id.astype(pop.life_id.dtype), mode="drop")
            clone_id = pop.clone_id.at[child_slots].set(fresh_clone_id.astype(pop.clone_id.dtype), mode="drop")
            parent_id = pop.parent_id.at[child_slots].set(sentinel, mode="drop")

            rng_pos, rng_rec, rng_tf = jax.random.split(rng, 3)
            pos = pop.pos
            if pos.ndim == 2 and pos.shape[1] > 0:
                bounds = jnp.asarray(self.world_static.size[:pos.shape[1]], dtype=pos.dtype)
                low, high = 0.0, bounds
                if not ts.stationary and self.cfg.world.boundary != "wrap":
                    radii = pop.cell_radius[jnp.minimum(child_slots, pop.alive.shape[0] - 1)]
                    low, high = _cell_wall_bounds(radii, bounds, pos.dtype)
                rand_pos = jax.random.uniform(rng_pos, (stack_len, pos.shape[1]), minval=low, maxval=high, dtype=pos.dtype)
                pos = _scatter_rows(pos, child_slots, rand_pos)
            vel = _scatter_rows(pop.vel, child_slots, jnp.zeros((stack_len, pop.vel.shape[1]), dtype=pop.vel.dtype))
            division_elapsed = pop.division_elapsed.at[child_slots].set(0.0, mode="drop")
            death_elapsed = pop.death_elapsed.at[child_slots].set(0.0, mode="drop")

            bio = pop.biochem
            surf = _scatter_rows(bio.surf, child_slots, jnp.zeros((stack_len, bio.surf.shape[1]), dtype=bio.surf.dtype))
            sec = _scatter_rows(bio.sec, child_slots, jnp.zeros((stack_len, bio.sec.shape[1]), dtype=bio.sec.dtype))
            if bio.rec.ndim == 2 and bio.rec.shape[1] > 0:
                rec_init = _sample_receptor_init(rng_rec, stack_len, bio.rec.shape[1]).astype(bio.rec.dtype)
                rec = _scatter_rows(bio.rec, child_slots, rec_init)
            else:
                rec = bio.rec
            rec_act = _scatter_rows(bio.rec_act, child_slots, jnp.zeros((stack_len, bio.rec_act.shape[1]), dtype=bio.rec_act.dtype))
            if bio.tf.ndim == 2 and bio.tf.shape[1] > 0:
                tf_spawn = self._sample_tf_from_init_mode(
                    rng_tf,
                    ts,
                    tf_type_init,
                    stack_len,
                ).astype(bio.tf.dtype)
                tf = _scatter_rows(bio.tf, child_slots, tf_spawn)
            else:
                tf = bio.tf

            mut = pop.mutation
            surf_mask = _scatter_rows(mut.surf_mask, child_slots, jnp.zeros((stack_len, mut.surf_mask.shape[1]), dtype=mut.surf_mask.dtype))
            surf_val = _scatter_rows(mut.surf_val, child_slots, jnp.zeros((stack_len, mut.surf_val.shape[1]), dtype=mut.surf_val.dtype))
            sec_mask = _scatter_rows(mut.sec_mask, child_slots, jnp.zeros((stack_len, mut.sec_mask.shape[1]), dtype=mut.sec_mask.dtype))
            sec_val = _scatter_rows(mut.sec_val, child_slots, jnp.zeros((stack_len, mut.sec_val.shape[1]), dtype=mut.sec_val.dtype))
            rec_mask = _scatter_rows(mut.rec_mask, child_slots, jnp.zeros((stack_len, mut.rec_mask.shape[1]), dtype=mut.rec_mask.dtype))
            rec_val = _scatter_rows(mut.rec_val, child_slots, jnp.zeros((stack_len, mut.rec_val.shape[1]), dtype=mut.rec_val.dtype))
            tf_mask = _scatter_rows(mut.tf_mask, child_slots, jnp.zeros((stack_len, mut.tf_mask.shape[1]), dtype=mut.tf_mask.dtype))
            tf_val = _scatter_rows(mut.tf_val, child_slots, jnp.zeros((stack_len, mut.tf_val.shape[1]), dtype=mut.tf_val.dtype))
            obs_mask = _scatter_rows(mut.obs_mask, child_slots, jnp.zeros((stack_len, mut.obs_mask.shape[1]), dtype=mut.obs_mask.dtype))
            obs_val = _scatter_rows(mut.obs_val, child_slots, jnp.zeros((stack_len, mut.obs_val.shape[1]), dtype=mut.obs_val.dtype))
            lifecycle_mask = _scatter_rows(mut.lifecycle_mask, child_slots, jnp.zeros((stack_len, mut.lifecycle_mask.shape[1]), dtype=mut.lifecycle_mask.dtype))
            lifecycle_val = _scatter_rows(mut.lifecycle_val, child_slots, jnp.zeros((stack_len, mut.lifecycle_val.shape[1]), dtype=mut.lifecycle_val.dtype))
            policy = mut.policy.replace(
                active=mut.policy.active.at[child_slots].set(False, mode="drop"),
                seed=mut.policy.seed.at[child_slots].set(0, mode="drop"),
                scale=mut.policy.scale.at[child_slots].set(0.0, mode="drop"),
            )
            action_scale = _reset_action_scale_rows(mut.action_scale, child_slots)

            pop_next = pop.replace(
                alive=alive,
                alive_count=alive_count,
                alive_idx=alive_idx,
                life_id=life_id,
                clone_id=clone_id,
                parent_id=parent_id,
                pos=pos,
                vel=vel,
                division_elapsed=division_elapsed,
                death_elapsed=death_elapsed,
                biochem=bio.replace(
                    surf=surf,
                    sec=sec,
                    rec=rec,
                    rec_act=rec_act,
                    tf=tf,
                ),
                mutation=mut.replace(
                    surf_mask=surf_mask,
                    surf_val=surf_val,
                    sec_mask=sec_mask,
                    sec_val=sec_val,
                    rec_mask=rec_mask,
                    rec_val=rec_val,
                    tf_mask=tf_mask,
                    tf_val=tf_val,
                    obs_mask=obs_mask,
                    obs_val=obs_val,
                    lifecycle_mask=lifecycle_mask,
                    lifecycle_val=lifecycle_val,
                    policy=policy,
                    action_scale=action_scale,
                ),
            )

            freelist_next = fl.replace(top=start)
            next_life_id_out = next_life_id + spawn_count_realized
            next_clone_id_out = next_clone_id + spawn_count_realized
            return pop_next, freelist_next, spawn_mask, next_life_id_out, next_clone_id_out

        return lax.cond(
            take > 0,
            _spawn_body,
            lambda _: (pop, fl, empty_mask, next_life_id, next_clone_id),
            operand=None,
        )

    def _deposit_outflux(self, fields, fidx_arr, pos, efflux_alive):
        """Deposit physical secreted amounts as grid concentrations.

        Spatial deposition uses a cell-centered cloud-in-cell stencil. Its
        weights sum to one, and division by voxel measure converts each
        physical amount into concentration while conserving integrated mass.

        fields: [F, H, W] | [F, W] | [F]
        fidx_arr: [P] (field index per secreted channel, -1 for 'none')
        pos: [N, D]
        efflux_alive: [N, P] (per-step deposited amount after alive masking)
        """
        ws = self.world_static
        P = fidx_arr.shape[0]
        if P == 0:
            return fields

        valid = fidx_arr >= 0  # [P]
        fidx = jnp.where(valid, fidx_arr, 0).astype(jnp.int32)
        eff = jnp.where(valid[None, :], efflux_alive, 0.0)  # zero out invalid channels

        N = eff.shape[0]

        if ws.dim == 2:
            H, W = self.cfg.world.grid
            (iy, ix), weights = _world_pos_to_grid_stencil(
                pos,
                self.cfg.world.grid,
                ws.grid_over_size,
                boundary=self.cfg.world.boundary,
            )
            channel_stride = H * W
            flat_idx = (
                fidx[None, :, None] * channel_stride
                + iy[:, None, :] * W
                + ix[:, None, :]
            ).reshape(-1)
            measure = jnp.asarray(ws.voxel_measure, dtype=fields.dtype)
            v = (eff[:, :, None] * weights[:, None, :] / measure).reshape(-1)
            fields_flat = fields.reshape(-1)
            fields_flat = fields_flat.at[flat_idx].add(v)
            return fields_flat.reshape(fields.shape)

        elif ws.dim == 1:
            W = self.cfg.world.grid[0]
            (ix,), weights = _world_pos_to_grid_stencil(
                pos,
                self.cfg.world.grid,
                ws.grid_over_size,
                boundary=self.cfg.world.boundary,
            )
            flat_idx = (
                fidx[None, :, None] * W
                + ix[:, None, :]
            ).reshape(-1)
            measure = jnp.asarray(ws.voxel_measure, dtype=fields.dtype)
            v = (eff[:, :, None] * weights[:, None, :] / measure).reshape(-1)
            fields_flat = fields.reshape(-1)
            fields_flat = fields_flat.at[flat_idx].add(v)
            return fields_flat.reshape(fields.shape)

        else:  # 0D
            # Sum over agents, add per field channel
            v = eff.sum(axis=0)  # [P]
            return fields.at[fidx].add(v)

    def _sample_field_values(self, fields, fidx_arr, pos):
        """Interpolate per-agent concentrations for the provided fields."""
        ws = self.world_static
        P = fidx_arr.shape[0]
        N = pos.shape[0]
        if P == 0 or N == 0:
            return jnp.zeros((N, P), fields.dtype)
        valid = fidx_arr >= 0
        fidx = jnp.where(valid, fidx_arr, 0).astype(jnp.int32)
        if ws.dim == 2:
            (iy, ix), weights = _world_pos_to_grid_stencil(
                pos,
                self.cfg.world.grid,
                ws.grid_over_size,
                boundary=self.cfg.world.boundary,
            )
            v = jnp.sum(
                fields[fidx[None, :, None], iy[:, None, :], ix[:, None, :]]
                * weights[:, None, :],
                axis=-1,
            )
        elif ws.dim == 1:
            (ix,), weights = _world_pos_to_grid_stencil(
                pos,
                self.cfg.world.grid,
                ws.grid_over_size,
                boundary=self.cfg.world.boundary,
            )
            v = jnp.sum(
                fields[fidx[None, :, None], ix[:, None, :]] * weights[:, None, :],
                axis=-1,
            )
        else:
            v = jnp.broadcast_to(fields[fidx], (N, P))
        return jnp.where(valid[None, :], v, 0.0)

    def _apply_endocytosis_with_decay(self, fields, fidx_arr, pos, uptake_alive_dt):
        """Apply physical uptake demand and return removed amount per field."""
        ws = self.world_static
        P = fidx_arr.shape[0]
        if P == 0:
            return fields, jnp.zeros((fields.shape[0],), dtype=fields.dtype)
        valid = fidx_arr >= 0
        fidx = jnp.where(valid, fidx_arr, 0).astype(jnp.int32)
        eff = jnp.where(valid[None, :], uptake_alive_dt, 0.0)
        N = eff.shape[0]
        if ws.dim == 2:
            H, W = self.cfg.world.grid
            (iy, ix), weights = _world_pos_to_grid_stencil(
                pos,
                self.cfg.world.grid,
                ws.grid_over_size,
                boundary=self.cfg.world.boundary,
            )
            channel_stride = H * W
            flat_idx = (
                fidx[None, :, None] * channel_stride
                + iy[:, None, :] * W
                + ix[:, None, :]
            ).reshape(-1)
            v = (eff[:, :, None] * weights[:, None, :]).reshape(-1)
            fields_flat = fields.reshape(-1)
            demand_flat = jnp.zeros_like(fields_flat).at[flat_idx].add(v)
            measure = jnp.asarray(ws.voxel_measure, dtype=fields.dtype)
            available_flat = jnp.maximum(fields_flat, 0.0) * measure
            removed_flat = jnp.minimum(jnp.maximum(demand_flat, 0.0), available_flat)
            fields_next = (
                jnp.maximum(fields_flat - removed_flat / measure, 0.0)
                .reshape(fields.shape)
                .astype(fields.dtype)
            )
            removed = removed_flat.reshape(fields.shape).sum(axis=(1, 2)).astype(fields.dtype)
        elif ws.dim == 1:
            W = self.cfg.world.grid[0]
            (ix,), weights = _world_pos_to_grid_stencil(
                pos,
                self.cfg.world.grid,
                ws.grid_over_size,
                boundary=self.cfg.world.boundary,
            )
            flat_idx = (
                fidx[None, :, None] * W
                + ix[:, None, :]
            ).reshape(-1)
            v = (eff[:, :, None] * weights[:, None, :]).reshape(-1)
            fields_flat = fields.reshape(-1)
            demand_flat = jnp.zeros_like(fields_flat).at[flat_idx].add(v)
            measure = jnp.asarray(ws.voxel_measure, dtype=fields.dtype)
            available_flat = jnp.maximum(fields_flat, 0.0) * measure
            removed_flat = jnp.minimum(jnp.maximum(demand_flat, 0.0), available_flat)
            fields_next = (
                jnp.maximum(fields_flat - removed_flat / measure, 0.0)
                .reshape(fields.shape)
                .astype(fields.dtype)
            )
            removed = removed_flat.reshape(fields.shape).sum(axis=1).astype(fields.dtype)
        else:
            demand = eff.sum(axis=0)
            demand_by_field = jnp.zeros((fields.shape[0],), dtype=fields.dtype).at[fidx].add(
                demand.astype(fields.dtype)
            )
            removed = jnp.minimum(jnp.maximum(demand_by_field, 0.0), jnp.maximum(fields, 0.0))
            fields_next = jnp.maximum(fields - removed, 0.0).astype(fields.dtype)
        return fields_next, removed

    def _apply_endocytosis(self, fields, fidx_arr, pos, uptake_alive_dt):
        """Subtract uptake demand from fields, clamping at zero."""
        fields_next, _ = self._apply_endocytosis_with_decay(
            fields,
            fidx_arr,
            pos,
            uptake_alive_dt,
        )
        return fields_next

    def _prepare_type_step_inputs(
        self,
        t: str,
        ts: TypeStatic,
        pop: PopulationState,
        actions_pack,
        *,
        move_key: Optional[jnp.ndarray] = None,
    ) -> Dict[str, jnp.ndarray]:
        """Decode, align, and clamp action heads for a single type."""
        total_action_dim = sum(ts.action_dims.values())
        A = actions_pack[t] if t in actions_pack else jnp.zeros((ts.N, total_action_dim), dtype=jnp.float16)
        if A.shape[1] > 0:
            A = A * pop.alive.astype(A.dtype)[:, None]

        ofs = 0

        def take(width: int) -> jnp.ndarray:
            nonlocal ofs
            if width <= 0:
                return jnp.zeros((ts.N, 0), dtype=jnp.float16)
            head = A[:, ofs : ofs + width]
            ofs += width
            return head

        surf_prod = take(ts.action_dims["surf_prod"])
        surf_decay = take(ts.action_dims["surf_decay"])
        sec_prod = take(ts.action_dims["sec_prod"])
        sec_decay = take(ts.action_dims["sec_decay"])
        sec_release = take(ts.action_dims["sec_release"])
        rec_prod = take(ts.action_dims["rec_prod"])
        rec_decay = take(ts.action_dims["rec_decay"])
        field_endocytosis = take(ts.action_dims["field_endocytosis"])
        tf_dt = take(ts.action_dims.get("tf_dt", 0))
        tf_sigma = take(ts.action_dims.get("tf_sigma", 0))
        p_birth = take(ts.action_dims["p_birth"]).squeeze(-1) if ts.action_dims["p_birth"] else jnp.zeros((ts.N,), dtype=jnp.float16)
        p_differentiate = take(ts.action_dims["p_differentiate"]) if ts.action_dims.get("p_differentiate", 0) else jnp.zeros((ts.N, 0), dtype=jnp.float16)
        p_die = take(ts.action_dims["p_die"]).squeeze(-1) if ts.action_dims["p_die"] else jnp.zeros((ts.N,), dtype=jnp.float16)
        move = take(ts.action_dims["vel"])

        if not ts.trainable and not ts.policy_driven_when_untrainable:
            surf_prod = jnp.zeros((ts.N, ts.L), dtype=jnp.float16) if ts.L > 0 else jnp.zeros((ts.N, 0), dtype=jnp.float16)
            surf_decay = jnp.zeros((ts.N, ts.L), dtype=jnp.float16) if ts.L > 0 else jnp.zeros((ts.N, 0), dtype=jnp.float16)
            sec_prod = jnp.zeros((ts.N, ts.P), dtype=jnp.float16) if ts.P > 0 else jnp.zeros((ts.N, 0), dtype=jnp.float16)
            sec_decay = jnp.zeros((ts.N, ts.P), dtype=jnp.float16) if ts.P > 0 else jnp.zeros((ts.N, 0), dtype=jnp.float16)
            sec_release = jnp.zeros((ts.N, ts.P), dtype=jnp.float16) if ts.P > 0 else jnp.zeros((ts.N, 0), dtype=jnp.float16)
            field_endocytosis = jnp.zeros_like(field_endocytosis)
            rec_prod = jnp.zeros_like(rec_prod)
            rec_decay = jnp.zeros_like(rec_decay)
            tf_dt = jnp.zeros_like(tf_dt)
            tf_sigma = jnp.zeros_like(tf_sigma)
            p_birth = jnp.zeros_like(p_birth)
            p_differentiate = jnp.zeros_like(p_differentiate)
            p_die = jnp.zeros_like(p_die)
            move = jnp.zeros((ts.N, ts.D), dtype=jnp.float16) if ts.D > 0 else jnp.zeros((ts.N, 0), dtype=jnp.float16)

        lifecycle_mask = pop.mutation.lifecycle_mask
        lifecycle_val = pop.mutation.lifecycle_val
        if ts.action_dims["p_birth"] > 0:
            p_birth = jnp.where(
                lifecycle_mask[:, 0],
                lifecycle_val[:, 0].astype(p_birth.dtype),
                p_birth,
            )
        if ts.action_dims["p_die"] > 0:
            p_die = jnp.where(
                lifecycle_mask[:, 1],
                lifecycle_val[:, 1].astype(p_die.dtype),
                p_die,
            )

        def _align_channels(head, idx_arr, total_len):
            if total_len == 0:
                return jnp.zeros((ts.N, 0), dtype=head.dtype)
            if head.shape[1] == total_len:
                return head
            if idx_arr.shape[0] == head.shape[1] and head.shape[1] > 0:
                base = jnp.zeros((ts.N, total_len), dtype=head.dtype)
                return base.at[:, idx_arr].set(head)
            return jnp.zeros((ts.N, total_len), dtype=head.dtype)

        def _apply_static(head, static_vals, static_mask):
            if static_mask.shape[0] == 0:
                return head
            return jnp.where(static_mask[None, :], static_vals[None, :].astype(head.dtype), head)

        surf_prod = _apply_static(_align_channels(surf_prod, ts.surf_prod_idx, ts.L), ts.static_surf_prod, ts.static_surf_prod_mask)
        surf_decay = _apply_static(_align_channels(surf_decay, ts.surf_decay_idx, ts.L), ts.static_surf_decay, ts.static_surf_decay_mask)
        sec_prod = _apply_static(_align_channels(sec_prod, ts.sec_prod_idx, ts.P), ts.static_sec_prod, ts.static_sec_prod_mask)
        sec_decay = _apply_static(_align_channels(sec_decay, ts.sec_decay_idx, ts.P), ts.static_sec_decay, ts.static_sec_decay_mask)
        sec_release = _apply_static(_align_channels(sec_release, ts.sec_release_idx, ts.P), ts.static_sec_release, ts.static_sec_release_mask)
        field_endocytosis = _apply_static(field_endocytosis, ts.static_field_endocytosis, ts.static_field_endocytosis_mask)
        rec_prod = _apply_static(_align_channels(rec_prod, ts.rec_prod_idx, ts.R), ts.static_rec_prod, ts.static_rec_prod_mask)
        rec_decay = _apply_static(_align_channels(rec_decay, ts.rec_decay_idx, ts.R), ts.static_rec_decay, ts.static_rec_decay_mask)

        if ts.has_action_scale_mutation:
            def _apply_action_scale(head, mask, scale_vals):
                if mask.shape[1] == 0:
                    return head
                scale = jnp.where(
                    mask,
                    scale_vals.astype(head.dtype),
                    jnp.asarray(1.0, dtype=head.dtype),
                )
                return head * scale

            action_scale = pop.mutation.action_scale
            if ts.mut_action_scale_idx["surface_prod"].shape[0] > 0:
                surf_prod = _apply_action_scale(surf_prod, action_scale.surface_prod_mask, action_scale.surface_prod_val)
            if ts.mut_action_scale_idx["surface_decay"].shape[0] > 0:
                surf_decay = _apply_action_scale(surf_decay, action_scale.surface_decay_mask, action_scale.surface_decay_val)
            if ts.mut_action_scale_idx["secreted_prod"].shape[0] > 0:
                sec_prod = _apply_action_scale(sec_prod, action_scale.secreted_prod_mask, action_scale.secreted_prod_val)
            if ts.mut_action_scale_idx["secreted_decay"].shape[0] > 0:
                sec_decay = _apply_action_scale(sec_decay, action_scale.secreted_decay_mask, action_scale.secreted_decay_val)
            if ts.mut_action_scale_idx["secreted_release"].shape[0] > 0:
                sec_release = _apply_action_scale(sec_release, action_scale.secreted_release_mask, action_scale.secreted_release_val)
            if ts.mut_action_scale_idx["field_endocytosis"].shape[0] > 0:
                field_endocytosis = _apply_action_scale(
                    field_endocytosis,
                    action_scale.field_endocytosis_mask,
                    action_scale.field_endocytosis_val,
                )
            if ts.mut_action_scale_idx["receptor_prod"].shape[0] > 0:
                rec_prod = _apply_action_scale(rec_prod, action_scale.receptor_prod_mask, action_scale.receptor_prod_val)
            if ts.mut_action_scale_idx["receptor_decay"].shape[0] > 0:
                rec_decay = _apply_action_scale(rec_decay, action_scale.receptor_decay_mask, action_scale.receptor_decay_val)

        surf_prod = jnp.clip(surf_prod, 0.0, jnp.asarray(ts.production_cap, dtype=surf_prod.dtype))
        sec_prod = jnp.clip(sec_prod, 0.0, jnp.asarray(ts.production_cap, dtype=sec_prod.dtype))
        rec_prod = jnp.clip(rec_prod, 0.0, jnp.asarray(ts.production_cap, dtype=rec_prod.dtype))
        surf_decay = jnp.clip(surf_decay, 0.0, jnp.asarray(ts.decay_cap, dtype=surf_decay.dtype))
        sec_decay = jnp.clip(sec_decay, 0.0, jnp.asarray(ts.decay_cap, dtype=sec_decay.dtype))
        rec_decay = jnp.clip(rec_decay, 0.0, jnp.asarray(ts.decay_cap, dtype=rec_decay.dtype))
        sec_release = jnp.clip(sec_release, 0.0, jnp.asarray(ts.secreted_release_cap, dtype=sec_release.dtype))
        field_endocytosis = jnp.clip(field_endocytosis, 0.0, jnp.asarray(ts.endocytosis_cap, dtype=field_endocytosis.dtype))
        has_stress_reporter = ts.machinery_stress_surface_idx >= 0 or ts.machinery_stress_secreted_idx >= 0
        has_stress_release = (
            ts.machinery_stress_release_rate > 0.0 and ts.machinery_stress_release_fidx.shape[0] > 0
        )
        production_stress = None

        if ts.machinery_production_enabled:
            surf_prod, sec_prod, rec_prod, production_stress = _apply_production_machinery(
                surf_prod,
                sec_prod,
                rec_prod,
                capacity=ts.machinery_production_capacity,
                sharpness=ts.machinery_production_sharpness,
                interference_strength=ts.machinery_production_interference_strength,
                surface_scope_mask=ts.machinery_production_surface_scope_mask,
                secreted_scope_mask=ts.machinery_production_secreted_scope_mask,
                receptor_scope_mask=ts.machinery_production_receptor_scope_mask,
            )
        elif has_stress_reporter or has_stress_release:
            production_capacity = max(float(ts.machinery_production_capacity), _RATE_EPS)
            production_total = (
                _sum_positive_width(surf_prod)
                + _sum_positive_width(sec_prod)
                + _sum_positive_width(rec_prod)
            )
            production_stress = jnp.clip(
                production_total.astype(jnp.float32) / jnp.asarray(production_capacity, dtype=jnp.float32),
                0.0,
                1.0,
            )

        stress_release_rate = None
        if has_stress_release:
            stress_release_raw = jnp.full(
                (ts.N,),
                jnp.asarray(ts.machinery_stress_release_rate, dtype=sec_release.dtype),
                dtype=sec_release.dtype,
            )
            if ts.machinery_secretion_enabled:
                sec_release, stress_release_rate = _apply_rate_group_machinery(
                    sec_release,
                    capacity=ts.machinery_secretion_capacity,
                    sharpness=ts.machinery_secretion_sharpness,
                    extra_rate=stress_release_raw,
                    scope_mask=ts.machinery_secretion_scope_mask,
                    interference_strength=ts.machinery_secretion_interference_strength,
                )
            else:
                stress_release_rate = stress_release_raw.astype(jnp.float32)
        elif ts.machinery_secretion_enabled:
            sec_release, stress_release_rate = _apply_rate_group_machinery(
                sec_release,
                capacity=ts.machinery_secretion_capacity,
                sharpness=ts.machinery_secretion_sharpness,
                scope_mask=ts.machinery_secretion_scope_mask,
                interference_strength=ts.machinery_secretion_interference_strength,
            )

        if ts.machinery_endocytosis_enabled:
            field_endocytosis, _ = _apply_rate_group_machinery(
                field_endocytosis,
                capacity=ts.machinery_endocytosis_capacity,
                sharpness=ts.machinery_endocytosis_sharpness,
                scope_mask=ts.machinery_endocytosis_scope_mask,
            )

        if ts.differentiate_enabled and ts.static_differentiate_mask and ts.static_differentiate.shape[0] > 0:
            p_differentiate = jnp.broadcast_to(
                ts.static_differentiate[None, :].astype(p_differentiate.dtype),
                (ts.N, ts.static_differentiate.shape[0]),
            )

        if ts.D > 0:
            if not ts.stationary and move.shape[1] > 0:
                if ts.random_move_scale > 0.0 and move_key is not None:
                    scale = jnp.asarray(ts.random_move_scale * ts.vmax, dtype=pop.vel.dtype)
                    active_vel = jax.random.uniform(
                        move_key,
                        shape=move.shape,
                        minval=-scale,
                        maxval=scale,
                        dtype=pop.vel.dtype,
                    )
                else:
                    active_vel = move.astype(pop.vel.dtype)
                max_speed = jnp.maximum(jnp.asarray(ts.vmax, dtype=jnp.float32), 0.0)
                if ts.so2_layout:
                    speed = jnp.linalg.norm(active_vel.astype(jnp.float32), axis=-1, keepdims=True)
                    active_vel = active_vel * jnp.minimum(1.0, max_speed / jnp.where(speed > 0, speed, 1.0))
                else:
                    active_vel = jnp.clip(active_vel.astype(jnp.float32), -max_speed, max_speed).astype(pop.vel.dtype)
                active_vel = jnp.where(pop.alive[:, None], active_vel, 0.0)
            else:
                active_vel = jnp.zeros((ts.N, ts.D), dtype=pop.vel.dtype)
        else:
            active_vel = jnp.zeros((ts.N, 0), dtype=pop.vel.dtype)

        prepared = {
            "surf_prod": surf_prod,
            "surf_decay": surf_decay,
            "sec_prod": sec_prod,
            "sec_decay": sec_decay,
            "sec_release": sec_release,
            "rec_prod": rec_prod,
            "rec_decay": rec_decay,
            "field_endocytosis": field_endocytosis,
            "tf_dt": tf_dt,
            "tf_sigma": tf_sigma,
            "p_birth": p_birth,
            "p_differentiate": p_differentiate,
            "p_die": p_die,
            "active_vel": active_vel,
        }
        if has_stress_reporter or has_stress_release:
            prepared["production_stress"] = production_stress
        if has_stress_release:
            prepared["stress_release_rate"] = stress_release_rate
        return prepared

    def _confine_mobile_positions(self, pops):
        """Project lifecycle placements into the legal center domain before caching."""
        if self.world_dim == 0 or self.cfg.world.boundary == "wrap":
            return pops
        out = dict(pops)
        for t in self.types:
            if self.type_static[t].stationary:
                continue
            pop = pops[t]
            size = jnp.asarray(self.world_static.size[:self.world_dim], dtype=pop.pos.dtype)
            lower, upper = _cell_wall_bounds(pop.cell_radius, size, pop.pos.dtype)
            out[t] = pop.replace(pos=jnp.where(pop.alive[:, None], jnp.clip(pop.pos, lower, upper), pop.pos))
        return out

    def _apply_mechanics_step(
        self,
        pops: Dict[str, PopulationState],
        active_vel_by_type: Dict[str, jnp.ndarray],
        cache: StepCache,
        *,
        eps: float = 1e-6,
    ) -> Dict[str, PopulationState]:
        """Apply one global overdamped mechanics step from the shared geometry cache."""
        if self.world_dim == 0 or self._total_agents == 0:
            out = {}
            for t in self.types:
                pop = pops[t]
                out[t] = pop.replace(vel=active_vel_by_type[t].astype(pop.vel.dtype))
            return out

        if not self._mechanics_geometry_needed:
            out = {}
            for t in self.types:
                ts = self.type_static[t]
                pop = pops[t]
                net_vel = active_vel_by_type[t].astype(pop.pos.dtype)
                movable = pop.alive.astype(jnp.bool_) & ~jnp.asarray(ts.stationary, dtype=jnp.bool_)
                net_vel = jnp.where(movable[:, None], net_vel, 0.0)
                world_size = jnp.asarray(self.world_static.size[: ts.D], dtype=pop.pos.dtype)
                bounded_pos, net_vel = _advance_cell_positions(
                    pop.pos, net_vel, pop.cell_radius, world_size,
                    self.cfg.world.boundary, jnp.asarray(self.step_duration, dtype=pop.pos.dtype),
                )
                next_pos = jnp.where(
                    movable[:, None],
                    bounded_pos,
                    pop.pos,
                )
                out[t] = pop.replace(
                    pos=next_pos.astype(pop.pos.dtype),
                    vel=net_vel.astype(pop.vel.dtype),
                )
            return out

        if cache.all_pos is not None and cache.all_alive is not None:
            pos_all = cache.all_pos
            alive_all = cache.all_alive
        else:
            pos_parts = [pops[t].pos for t in self.types]
            alive_parts = [pops[t].alive for t in self.types]
            pos_all = jnp.concatenate(pos_parts, axis=0) if pos_parts else jnp.zeros((0, self.world_dim), dtype=jnp.float32)
            alive_all = jnp.concatenate(alive_parts, axis=0) if alive_parts else jnp.zeros((0,), dtype=jnp.bool_)
        vel_parts = [active_vel_by_type[t] for t in self.types]
        stationary_parts = [
            jnp.full((self.type_static[t].N,), self.type_static[t].stationary, dtype=jnp.bool_)
            for t in self.types
        ]
        vel_all = jnp.concatenate(vel_parts, axis=0) if vel_parts else jnp.zeros((0, self.world_dim), dtype=jnp.float32)
        stationary_all = jnp.concatenate(stationary_parts, axis=0) if stationary_parts else jnp.zeros((0,), dtype=jnp.bool_)
        force_all = jnp.zeros_like(vel_all, dtype=pos_all.dtype)

        if (
            cache.geometry_idx is not None
            and cache.geometry_mask is not None
            and cache.geometry_dx is not None
            and cache.geometry_d is not None
            and (not self._mechanics_overlap_needed or cache.geometry_overlap is not None)
            and (not self._mechanics_weight_needed or cache.geometry_weight is not None)
            and cache.geometry_idx.shape[1] > 0
        ):
            safe_d = jnp.maximum(cache.geometry_d.astype(pos_all.dtype), jnp.asarray(eps, dtype=pos_all.dtype))
            unit = cache.geometry_dx.astype(pos_all.dtype) / safe_d[..., None]
            baseline_pair_strength = jnp.zeros_like(cache.geometry_d, dtype=pos_all.dtype)
            if self._k_adhesion != 0.0:
                baseline_pair_strength = baseline_pair_strength + (
                    jnp.asarray(self._k_adhesion, dtype=pos_all.dtype)
                    * cache.geometry_weight.astype(pos_all.dtype)
                )
            if self._k_repulsion != 0.0:
                baseline_pair_strength = baseline_pair_strength - (
                    jnp.asarray(self._k_repulsion, dtype=pos_all.dtype)
                    * cache.geometry_overlap.astype(pos_all.dtype)
                )
            pair_strength = baseline_pair_strength
            if self._surface_mechanics_enabled:
                surface = _stack_surface_channels_by_indices(
                    self,
                    pops,
                    self._surface_mechanics_indices,
                ).astype(pos_all.dtype)
                molecule_strength = surface_mechanics_pair_strengths(
                    surface,
                    cache.geometry_idx,
                    cache.geometry_mask,
                    self._surface_mechanics_adhesion_affinity.astype(pos_all.dtype),
                    self._surface_mechanics_repulsion_affinity.astype(pos_all.dtype),
                    adhesion_scale=self._surface_mechanics_adhesion_scale,
                    repulsion_scale=self._surface_mechanics_repulsion_scale,
                    max_pair_strength=self._surface_mechanics_max_pair_strength,
                )
                if self._surface_mechanics_adhesion_enabled:
                    pair_strength = pair_strength + (
                        molecule_strength.adhesion.astype(pos_all.dtype)
                        * cache.geometry_weight.astype(pos_all.dtype)
                    )
                if self._surface_mechanics_repulsion_enabled:
                    pair_strength = pair_strength - (
                        molecule_strength.repulsion.astype(pos_all.dtype)
                        * cache.geometry_overlap.astype(pos_all.dtype)
                    )
            if self._k_repulsion != 0.0 and cache.geometry_overlap is not None:
                physical_contact = cache.geometry_overlap.astype(pos_all.dtype) > 0.0
                valid_physical_contact = cache.geometry_mask & physical_contact
                pair_strength = jnp.where(
                    valid_physical_contact,
                    jnp.minimum(pair_strength, baseline_pair_strength),
                    pair_strength,
                )
                active_pair_projection = jnp.sum(
                    vel_all.astype(pos_all.dtype)[:, None, :] * unit,
                    axis=-1,
                )
                inward_active = jnp.where(
                    valid_physical_contact & (active_pair_projection > 0.0),
                    active_pair_projection,
                    0.0,
                )
                pair_strength = pair_strength - inward_active
            pair_force = pair_strength[..., None] * unit
            force_mask = cache.geometry_mask
            if self._has_contact_force_exclusions:
                # Mask only mechanics, not shared geometry used by contact sensing.
                force_mask = (
                    force_mask
                    & self._contact_forces_by_agent[:, None]
                    & self._contact_forces_by_agent[cache.geometry_idx]
                )
            pair_force = jnp.where(force_mask[..., None], pair_force, 0.0)
            force_all = jnp.sum(pair_force, axis=1)

        net_vel_all = (
            vel_all.astype(pos_all.dtype)
            + force_all
        ).astype(pos_all.dtype)
        movable = alive_all.astype(jnp.bool_) & ~stationary_all
        net_vel_all = jnp.where(movable[:, None], net_vel_all, 0.0)
        world_size = jnp.asarray(self.world_static.size[: self.world_dim], dtype=pos_all.dtype)
        radius_all = jnp.concatenate([pops[t].cell_radius for t in self.types], axis=0)
        bounded_pos_all, net_vel_all = _advance_cell_positions(
            pos_all, net_vel_all, radius_all, world_size,
            self.cfg.world.boundary, jnp.asarray(self.step_duration, dtype=pos_all.dtype),
        )
        next_pos_all = jnp.where(
            movable[:, None],
            bounded_pos_all,
            pos_all,
        )

        out = {}
        for t in self.types:
            start, stop = self._type_slices[t]
            pop = pops[t]
            out[t] = pop.replace(
                pos=next_pos_all[start:stop].astype(pop.pos.dtype),
                vel=net_vel_all[start:stop].astype(pop.vel.dtype),
            )
        return out

    def _susceptibility_prob(self, ts: TypeStatic, fields, pop: PopulationState, state, cache: StepCache = None):
        """Compute combined susceptibility death probability per agent across all neighbor types."""
        dtype = fields.dtype if hasattr(fields, "dtype") else jnp.float16
        if ts.sus_field_idx.shape[0] == 0 and ts.sus_surface_idx.shape[0] == 0:
            return jnp.zeros((ts.N,), dtype=dtype)
        cache = cache if cache is not None else _build_step_cache(self, state)
        probs = []
        all_alive = None
        # Field-driven susceptibility
        if ts.sus_field_idx.shape[0] > 0:
            if cache is not None and ts.name in cache.field_samples:
                samples_all = cache.field_samples[ts.name]
                samples = samples_all[:, ts.sus_field_idx]
            else:
                pos_for_fields = pop.pos if ts.D > 0 else jnp.zeros((ts.N, max(ts.D, 1)), dtype=pop.pos.dtype)
                samples = self._sample_field_values(fields, ts.sus_field_idx, pos_for_fields)
            logits = ts.sus_field_steep[None, :] * (samples - ts.sus_field_mid[None, :])
            probs.append(jnn.sigmoid(logits))
        # Surface-driven susceptibility (neighbor summed)
        if ts.sus_surface_idx.shape[0] > 0:
            surface_names = self.cfg.types[ts.name].biochem.surface
            sus_idx = tuple(map(int, ts.sus_surface_idx.tolist()))
            channel_names = [surface_names[i] for i in sus_idx] if sus_idx else []
            channel_vecs = [_stack_surface_channel(self, state, nm) for nm in channel_names]
            if not channel_vecs:
                probs.append(jnp.zeros((ts.N, ts.sus_surface_idx.shape[0]), dtype=dtype))
            else:
                values_all = jnp.stack(channel_vecs, axis=-1)  # [Total, C]
                if ts.D == 0 and ts.contact_radius > 0:
                    all_alive = cache.all_alive if cache is not None else None
                    if all_alive is None:
                        _, all_alive = _stack_all_agent_pos_alive(self, state)
                    start, _stop = self._type_slices[ts.name]
                    exposure = _surface_exposure_0d(
                        values_all,
                        all_alive,
                        start=int(start),
                        count=ts.N,
                    )
                else:
                    start, _stop = self._type_slices[ts.name]
                    exposure_mean = _geometry_weighted_exposure(
                        cache,
                        values_all,
                        start=int(start),
                        count=ts.N,
                    ).astype(dtype)
                    exposure_sum = _geometry_weighted_exposure(
                        cache,
                        values_all,
                        start=int(start),
                        count=ts.N,
                        normalize=False,
                    ).astype(dtype)
                    exposure = jnp.where(
                        ts.sus_surface_normalize[None, :],
                        exposure_mean,
                        exposure_sum,
                    )
                logits = ts.sus_surface_steep[None, :] * (exposure - ts.sus_surface_mid[None, :])
                probs.append(jnn.sigmoid(logits))
        if not probs:
            return jnp.zeros((ts.N,), dtype=dtype)
        if len(probs) > 1:
            all_probs = jnp.concatenate(probs, axis=1)
        else:
            all_probs = probs[0]
        combined = 1.0 - jnp.prod(1.0 - all_probs, axis=1)
        return combined.astype(dtype)

    def _precompute_field_solver(self, field_shape):
        method = getattr(self, "_field_solver_method", "explicit")
        ws = self.world_static
        if method == "explicit" or ws.dim == 0 or field_shape[0] == 0:
            return None

        dt = self._field_solver_dt
        decay_scale = jnp.exp(-ws.decay.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32))
        if method == "spectral_wrap":
            if ws.dim == 2:
                payload = spectral_wrap_kernel_2d(field_shape, ws.diffusion_internal, ws.decay, dt)
            elif ws.dim == 1:
                payload = spectral_wrap_kernel_1d(field_shape, ws.diffusion_internal, ws.decay, dt)
            else:
                return None
            return payload, decay_scale
        if method == "implicit_lod":
            if ws.dim == 2:
                payload = implicit_lod_coefficients_2d(field_shape, ws.diffusion_internal, ws.decay, dt)
            elif ws.dim == 1:
                payload = implicit_lod_coefficients_1d(field_shape, ws.diffusion_internal, ws.decay, dt)
            else:
                return None
            return payload, decay_scale
        if method == "spectral_neumann":
            if ws.dim == 2:
                payload = spectral_neumann_coefficients_2d(field_shape, ws.diffusion_internal, ws.decay, dt)
            elif ws.dim == 1:
                payload = spectral_neumann_coefficients_1d(field_shape, ws.diffusion_internal, ws.decay, dt)
            else:
                return None
            return payload, decay_scale
        return None

    def _use_precomputed_field_solver(self, dt):
        if self._field_solver_precomputed is None:
            return False
        try:
            return float(dt) == float(self._field_solver_dt)
        except (TypeError, ValueError):
            return False

    # --------- Functional world step ---------
    def _world_step_with_decay(self, fields, dt):
        """Advance world fields and return the basal-decay mass lost per field."""
        ws = self.world_static
        if fields.shape[0] == 0:
            return fields, jnp.zeros((0,), dtype=fields.dtype)
        if not getattr(self, "_world_field_decay_diffusion_needed", True):
            return fields, jnp.zeros((fields.shape[0],), dtype=fields.dtype)
        boundary = self.cfg.world.boundary
        solver_method = getattr(self, "_field_solver_method", None)
        if solver_method is None:
            solver_method = getattr(getattr(self.cfg.world, "field_solver", None), "method", "explicit")
        if solver_method != "explicit":
            precomputed = self._field_solver_precomputed if self._use_precomputed_field_solver(dt) else None
            if precomputed is not None:
                payload, decay_scale32 = precomputed
                decay_scale = decay_scale32.astype(fields.dtype)
                if ws.dim == 2 and solver_method == "spectral_wrap":
                    fields_next = spectral_wrap_decay_2d_with_kernel(fields, payload)
                elif ws.dim == 1 and solver_method == "spectral_wrap":
                    fields_next = spectral_wrap_decay_1d_with_kernel(fields, payload)
                elif ws.dim == 2 and solver_method == "implicit_lod":
                    fields_next = implicit_lod_decay_2d_with_coefficients(fields, payload)
                elif ws.dim == 1 and solver_method == "implicit_lod":
                    fields_next = implicit_lod_decay_1d_with_coefficients(fields, payload)
                elif ws.dim == 2 and solver_method == "spectral_neumann":
                    fields_next = spectral_neumann_decay_2d_with_coefficients(fields, payload)
                elif ws.dim == 1 and solver_method == "spectral_neumann":
                    fields_next = spectral_neumann_decay_1d_with_coefficients(fields, payload)
                else:
                    fields_next = jnp.clip(fields * decay_scale, 0.0, jnp.inf).astype(fields.dtype)
            elif ws.dim == 2:
                decay_scale = jnp.exp(-ws.decay * dt).astype(fields.dtype)
                fields_next = diffuse_decay_2d(
                    fields,
                    ws.diffusion_internal,
                    ws.decay,
                    dt,
                    boundary=boundary,
                    method=solver_method,
                )
            elif ws.dim == 1:
                decay_scale = jnp.exp(-ws.decay * dt).astype(fields.dtype)
                fields_next = diffuse_decay_1d(
                    fields,
                    ws.diffusion_internal,
                    ws.decay,
                    dt,
                    boundary=boundary,
                    method=solver_method,
                )
            else:
                decay_scale = jnp.exp(-ws.decay * dt).astype(fields.dtype)
                fields_next = jnp.clip(fields * decay_scale, 0.0, jnp.inf).astype(fields.dtype)
            basal_decay = _field_totals(
                jnp.clip(fields, 0.0, jnp.inf),
                ws.voxel_measure,
            ) * (1.0 - decay_scale)
            return fields_next, basal_decay.astype(fields.dtype)

        decay_scale = jnp.exp(-ws.decay * dt).astype(fields.dtype)
        if ws.dim == 2:
            if boundary == "wrap":
                up = jnp.roll(fields, -1, axis=1)
                down = jnp.roll(fields, 1, axis=1)
                left = jnp.roll(fields, 1, axis=2)
                right = jnp.roll(fields, -1, axis=2)
            else:
                padded = jnp.pad(fields, ((0, 0), (1, 1), (1, 1)), mode="edge")
                up = padded[:, 2:, 1:-1]
                down = padded[:, :-2, 1:-1]
                left = padded[:, 1:-1, :-2]
                right = padded[:, 1:-1, 2:]
            lap = up + down + left + right - 4.0 * fields
            diffused = fields + dt * (ws.diffusion_internal[:, None, None] * lap)
            fields_next = jnp.clip(diffused * decay_scale[:, None, None], 0.0, jnp.inf).astype(fields.dtype)
        elif ws.dim == 1:
            if boundary == "wrap":
                left = jnp.roll(fields, 1, axis=1)
                right = jnp.roll(fields, -1, axis=1)
            else:
                padded = jnp.pad(fields, ((0, 0), (1, 1)), mode="edge")
                left = padded[:, :-2]
                right = padded[:, 2:]
            lap = left + right - 2.0 * fields
            diffused = fields + dt * (ws.diffusion_internal[:, None] * lap)
            fields_next = jnp.clip(diffused * decay_scale[:, None], 0.0, jnp.inf).astype(fields.dtype)
        else:
            diffused = fields
            fields_next = jnp.clip(diffused * decay_scale, 0.0, jnp.inf).astype(fields.dtype)
        basal_decay = jnp.maximum(
            _field_totals(jnp.clip(diffused, 0.0, jnp.inf), ws.voxel_measure)
            - _field_totals(fields_next, ws.voxel_measure),
            0.0,
        )
        return fields_next, basal_decay.astype(fields.dtype)

    def _world_step(self, fields, dt):
        fields_next, _ = self._world_step_with_decay(fields, dt)
        return fields_next

    def _compute_exogenous_surface_density(self, state: EnvState):
        if (
            self._exo_surface_needed
            and self._exo_surface_cfg.surface_density.enabled
            and self._exo_surface_ligands
        ):
            pos_all, alive_all = _stack_all_agent_pos_alive(self, state)
            ligand_vals = []
            for name, target in zip(self._exo_surface_ligands, self._exo_surface_targets):
                values = _stack_surface_channel(self, state, name)
                if target is not None:
                    values = jnp.abs(values - jnp.asarray(target, dtype=values.dtype))
                ligand_vals.append(values)
            if ligand_vals:
                ligand_vals = jnp.stack(ligand_vals, axis=1)
            else:
                ligand_vals = jnp.zeros((pos_all.shape[0], 0), dtype=jnp.float16)
            return compute_surface_density(
                pos_all,
                alive_all,
                ligand_vals,
                world_dim=self.world_static.dim,
                grid=self.world_static.grid,
                size=self.world_static.size,
                kernel_y=self._exo_kernel_y,
                kernel_x=self._exo_kernel_x,
                normalize_by_occupancy=bool(
                    self._exo_surface_cfg.surface_density.normalize_by_occupancy
                ),
                normalize_by_voxel_measure=not bool(
                    self._exo_surface_cfg.surface_density.normalize_by_occupancy
                ),
                grid_over_size=self.world_static.grid_over_size,
            )
        return None

    def _compute_exogenous_surface_occupancy(self, state: EnvState):
        if (
            self._exo_surface_needed
            and self._exo_surface_cfg.surface_density.enabled
            and self._exo_surface_ligands
        ):
            pos_all, alive_all = _stack_all_agent_pos_alive(self, state)
            return compute_surface_occupancy(
                pos_all,
                alive_all,
                world_dim=self.world_static.dim,
                grid=self.world_static.grid,
                size=self.world_static.size,
                kernel_y=None,
                kernel_x=None,
                grid_over_size=self.world_static.grid_over_size,
                dtype=jnp.float16,
            )
        return None

    def _apply_exogenous_to_fields(
        self,
        fields,
        *,
        step_idx,
        exo_key,
        surface_density,
        surface_occupancy,
        step_duration,
        step_unit,
    ):
        if not self._exo_enabled:
            return fields
        spatial_shape = fields.shape[1:]
        for spec_idx, spec in enumerate(self._exo_specs):
            if spec.fn is None:
                continue
            if spec.input_idx.shape[0] > 0:
                inputs = jnp.take(fields, spec.input_idx, axis=0)
            else:
                inputs = jnp.zeros((0,) + spatial_shape, dtype=fields.dtype)

            if surface_density is not None and spec.ligand_idx.shape[0] > 0:
                surf = jnp.take(surface_density, spec.ligand_idx, axis=0)
            elif spec.ligand_idx.shape[0] > 0:
                surf = jnp.zeros((spec.ligand_idx.shape[0],) + spatial_shape, dtype=fields.dtype)
            else:
                surf = None

            out = spec.fn(
                step_idx,
                inputs,
                surf,
                spec.cfg,
                exogenous_key=jax.random.fold_in(exo_key, spec_idx),
                surface_occupancy=surface_occupancy,
                world_static=self.world_static,
                spatial_shape=spatial_shape,
                dtype=fields.dtype,
                step_duration=step_duration,
                step_unit=step_unit,
            )
            out = out.astype(fields.dtype)
            output_count = spec.output_idx.shape[0]
            expected_shape = (output_count,) + spatial_shape
            if output_count == 1 and out.shape == spatial_shape:
                out = out[None, ...]
            if out.shape != expected_shape:
                raise ValueError(
                    f"exogenous function '{spec.name}' returned shape {out.shape}, expected {expected_shape}"
                )
            if spec.mode == "add":
                fields = fields.at[spec.output_idx].add(out)
            else:
                fields = fields.at[spec.output_idx].set(out)
        return fields

    def _apply_exogenous(self, state: EnvState) -> EnvState:
        if not self._exo_enabled:
            return state
        fields = self._apply_exogenous_to_fields(
            state.fields,
            step_idx=state.step_idx,
            exo_key=state.exo_key,
            surface_density=self._compute_exogenous_surface_density(state),
            surface_occupancy=self._compute_exogenous_surface_occupancy(state),
            step_duration=self._field_substep_duration
            if self._field_substeps_configured
            else self.step_duration,
            step_unit=self.step_unit,
        )
        return state.replace(fields=fields)

    def _run_field_substeps(
        self,
        fields,
        state: EnvState,
        substep_data: Dict[str, Dict[str, jnp.ndarray]],
        surface_density,
        surface_occupancy,
    ):
        """Advance field-coupled dynamics at the configured field substep dt."""
        field_count = len(self.world_static.field_names)
        field_dtype = fields.dtype
        sub_dt = jnp.asarray(self._field_substep_duration, dtype=field_dtype)
        substep_count = int(self._field_substeps)
        substep_count_f = jnp.asarray(float(substep_count), dtype=jnp.float32)
        sec_by_type = {
            t: substep_data[t]["sec"].astype(state.pops[t].biochem.sec.dtype)
            for t in self._field_substep_secreted_types
        }
        efflux_accum = {
            t: jnp.zeros((self.type_static[t].N, field_count), dtype=field_dtype)
            if field_count > 0
            else jnp.zeros((self.type_static[t].N, 0), dtype=field_dtype)
            for t in self._field_substep_secreted_types
        }
        decay_accum = jnp.zeros((field_count,), dtype=field_dtype)

        def body(substep_idx, carry):
            fields_i, sec_i, efflux_i, decay_i = carry
            sec_out = dict(sec_i)
            efflux_out = dict(efflux_i)
            if self._exo_enabled:
                step_time = (
                    jnp.asarray(state.step_idx, dtype=jnp.float32)
                    + jnp.asarray(substep_idx, dtype=jnp.float32) / substep_count_f
                )
                fields_i = self._apply_exogenous_to_fields(
                    fields_i,
                    step_idx=step_time,
                    exo_key=state.exo_key,
                    surface_density=surface_density,
                    surface_occupancy=surface_occupancy,
                    step_duration=self._field_substep_duration,
                    step_unit=self.step_unit,
                )

            for t in self._field_substep_secreted_types:
                ts = self.type_static[t]
                data = substep_data[t]
                sec_cur = sec_i[t]
                sec_next, released_amount = update_secreted_internal(
                    sec_cur,
                    data["sec_prod"],
                    data["sec_decay"],
                    data["sec_release"],
                    sub_dt,
                )
                sec_next = jnp.where(data["alive"][:, None], sec_next, sec_cur)
                sec_next = enforce_pinning(
                    sec_next,
                    data["sec_mut_mask"],
                    data["sec_mut_val"],
                ).astype(sec_cur.dtype)
                sec_out[t] = sec_next
                if released_amount.shape[1] > 0 and field_count > 0:
                    efflux_alive = (
                        released_amount.astype(field_dtype)
                        * data["alive"][:, None].astype(field_dtype)
                    ).clip(0.0, jnp.inf)
                    fields_i = self._deposit_outflux(
                        fields_i,
                        ts.secreted_release_full_fidx,
                        data["pos"],
                        efflux_alive,
                    )
                    fidx = ts.secreted_release_full_fidx
                    valid = jnp.logical_and(fidx >= 0, fidx < field_count)
                    fidx_safe = jnp.where(valid, fidx, 0)
                    eff_valid = jnp.where(valid[None, :], efflux_alive, 0.0)
                    efflux_out[t] = efflux_out[t].at[:, fidx_safe].add(eff_valid)
                if ts.machinery_stress_release_fidx.shape[0] > 0 and field_count > 0:
                    stress_amount = (
                        data["production_stress"][:, None].astype(field_dtype)
                        * data["stress_release_rate"].astype(field_dtype)
                        * sub_dt
                        * data["alive"][:, None].astype(field_dtype)
                    ).clip(0.0, jnp.inf)
                    fields_i = self._deposit_outflux(
                        fields_i,
                        ts.machinery_stress_release_fidx,
                        data["pos"],
                        stress_amount,
                    )
                    fidx = ts.machinery_stress_release_fidx
                    valid = jnp.logical_and(fidx >= 0, fidx < field_count)
                    fidx_safe = jnp.where(valid, fidx, 0)
                    stress_valid = jnp.where(valid[None, :], stress_amount, 0.0)
                    efflux_out[t] = efflux_out[t].at[:, fidx_safe].add(stress_valid)

            for t in self._field_substep_endocytosis_types:
                ts = self.type_static[t]
                data = substep_data[t]
                samples = self._sample_field_values(
                    fields_i,
                    ts.field_endocytosis_fidx,
                    data["pos"],
                )
                uptake_dt = (
                    data["field_endocytosis"]
                    * samples
                    * (sub_dt * data["alive"][:, None].astype(field_dtype))
                )
                fields_i, removed = self._apply_endocytosis_with_decay(
                    fields_i,
                    ts.field_endocytosis_fidx,
                    data["pos"],
                    uptake_dt,
                )
                decay_i = decay_i + removed.astype(field_dtype)

            if self._world_field_decay_diffusion_needed:
                fields_i, basal_decay = self._world_step_with_decay(fields_i, dt=sub_dt)
                decay_i = decay_i + basal_decay.astype(field_dtype)
            return fields_i, sec_out, efflux_out, decay_i

        return lax.fori_loop(
            0,
            substep_count,
            body,
            (fields, sec_by_type, efflux_accum, decay_accum),
        )

    # --------- JIT-able core step (no dicts, pure functional) ---------
    def step_core(self, state, actions_pack, internal_pack=None):
        """Step externally supplied state, rebuilding reusable derived geometry."""
        return self._step_core_impl(
            state,
            actions_pack,
            internal_pack,
            trust_geometry_cache=False,
        )

    def step_core_trusted(self, state, actions_pack, internal_pack=None):
        """Fast path for state chained directly from reset or a prior env step.

        Call ``rebuild_step_cache`` before using this method with externally
        edited positions, alive masks, cell radii, or field-dependent state.
        """
        return self._step_core_impl(
            state,
            actions_pack,
            internal_pack,
            trust_geometry_cache=True,
        )

    def step_core_trusted_with_lifecycle_scores(
        self,
        state,
        actions_pack,
        internal_pack=None,
        *,
        score_types: Tuple[str, ...],
    ):
        """Training-only fast path returning compact state-dependent score bits."""
        return self._step_core_impl(
            state,
            actions_pack,
            internal_pack,
            trust_geometry_cache=True,
            lifecycle_score_types=score_types,
        )

    def _step_core_impl(
        self,
        state,
        actions_pack,
        internal_pack=None,
        *,
        trust_geometry_cache: bool,
        lifecycle_score_types: Tuple[str, ...] = (),
    ):
        # actions_pack: dict type -> [N, ActDim]
    # internal_pack (optional): dict type -> {"tf_next": [N,K], "rec_act": [N,R]}
        any_rand_move = any(
            (not self.type_static[t].stationary)
            and (self.type_static[t].D > 0)
            and (self.type_static[t].random_move_scale > 0.0)
            for t in self.types
        )
        any_tf_update_noise = any(
            (self.type_static[t].tf_update_alpha > 0.0) and (self.type_static[t].tf_dim > 0)
            for t in self.types
        )
        move_keys = None
        tf_noise_keys = None
        birth_keys = None
        lifecycle_mutation_keys = None
        key_for_perturb = state.rng_key
        if any_rand_move:
            key_for_moves, key_for_perturb = jax.random.split(state.rng_key)
            move_keys = jax.random.split(key_for_moves, len(self.types))
        if any_tf_update_noise:
            key_for_tf_noise, key_for_perturb = jax.random.split(key_for_perturb)
            tf_noise_keys = jax.random.split(key_for_tf_noise, len(self.types))
        key_for_births, key_for_perturb = jax.random.split(key_for_perturb)
        if self._policy_lifecycle_rng_types:
            birth_keys = jax.random.split(key_for_births, len(self.types))
        if self._lifecycle_mutation_rng_types:
            key_for_lifecycle_mutations, key_for_perturb = jax.random.split(
                key_for_perturb
            )
            lifecycle_mutation_keys = jax.random.split(
                key_for_lifecycle_mutations,
                len(self.types),
            )
        if self._mechanics_geometry_needed:
            if _cache_has_mechanics_geometry(self, state.cache):
                cache_prev: StepCache = state.cache
            else:
                cache_prev: StepCache = _build_step_cache(self, state, include_mechanics=True)
        else:
            if state.cache is None:
                cache_prev: StepCache = _build_step_cache(self, state)
            elif self._geometry_cache_reusable and not trust_geometry_cache:
                cache_prev = _build_step_cache(
                    self,
                    state,
                    geometry_source=state.cache,
                )
            else:
                cache_prev = state.cache
        if self._reward_signal_needs_prev_neighbors:
            prev_neighbors_idx = {}
            prev_neighbors_mask = {}
            for t in self.types:
                if self._type_reward_prev_neighbor_needed.get(t, False):
                    idx_t, mask_t = _cached_neighbor_rows(self, cache_prev, t)
                    prev_neighbors_idx[t] = idx_t
                    prev_neighbors_mask[t] = mask_t
                else:
                    prev_neighbors_idx[t] = state.prev_neighbors_idx[t]
                    prev_neighbors_mask[t] = state.prev_neighbors_mask[t]
        else:
            prev_neighbors_idx = state.prev_neighbors_idx
            prev_neighbors_mask = state.prev_neighbors_mask
        lifecycle_score_type_set = frozenset(lifecycle_score_types)
        lifecycle_score_bits = {
            t: jnp.zeros_like(state.pops[t].alive, dtype=jnp.uint8)
            for t in lifecycle_score_types
        }
        pops = {t: state.pops[t] for t in self.types}
        freelist_updates = {}
        prepared_inputs = {}
        active_vel_by_type = {}
        fields = state.fields
        if self.world_static.has_spatial_noise:
            fields = _remove_spatial_field_noise(fields, state.field_spatial_noise_factor)
        field_count = len(self.world_static.field_names)
        field_dtype = fields.dtype
        prev_alive_events = {}
        prev_lifecycle_mutant_events = {}
        birth_parent_events = {}
        differentiate_parent_events = {}
        self_destruct_events = {}
        field_efflux_events = {}
        production_rate_events = {}
        secreted_production_rate_events = {}
        endocytosis_rate_events = {}
        field_decay_events = jnp.zeros((field_count,), dtype=field_dtype)
        steering_axes = {}
        if any(ts.so2_layout and ts.action_dims["vel"] for ts in self.type_static.values()):
            steering_axes = self._observe_pack(state.replace(cache=cache_prev), steering_axes_only=True)
        field_substep_data = {}
        alive_before_births = {}
        birth_parent_idx_by_type = {}
        birth_parent_count_by_type = {}
        replacement_candidate_mask_by_type = {}
        birth_type_probs = {}
        differentiate_type_probs = {}
        birth_keys_by_parent = {}
        birth_action_by_type = {}
        lifecycle_birth_event_by_type = {}
        next_life_id = state.next_life_id
        for type_idx, t in enumerate(self.types):
            ts = self.type_static[t]
            pop = pops[t]
            move_key = move_keys[type_idx] if move_keys is not None else None
            prepared = self._prepare_type_step_inputs(t, ts, pop, actions_pack, move_key=move_key)
            if ts.velocity_requires_contact and ts.action_dims["vel"] > 0:
                in_contact = _physical_contact_mask(self, state, cache_prev, t)
                prepared["active_vel"] = jnp.where(
                    in_contact[:, None], prepared["active_vel"], 0.0
                )
            if t in steering_axes:
                from teloscope_survey_102_proliferative_rod_growth.so2 import world_velocity_yx
                prepared["active_vel"] = world_velocity_yx(prepared["active_vel"], steering_axes[t])
            prepared_inputs[t] = prepared
            active_vel_by_type[t] = prepared["active_vel"]

        pops = self._apply_mechanics_step(pops, active_vel_by_type, cache_prev)

        for type_idx, t in enumerate(self.types):
            ts = self.type_static[t]
            pop = pops[t]
            alive_prev = state.pops[t].alive
            fl = state.freelist[t]
            prepared = prepared_inputs[t]
            surf_prod = prepared["surf_prod"]
            surf_decay = prepared["surf_decay"]
            sec_prod = prepared["sec_prod"]
            sec_decay = prepared["sec_decay"]
            sec_release = prepared["sec_release"]
            rec_prod = prepared["rec_prod"]
            rec_decay = prepared["rec_decay"]
            field_endocytosis = prepared["field_endocytosis"]
            tf_dt = prepared["tf_dt"]
            tf_sigma = prepared["tf_sigma"]
            p_birth = prepared["p_birth"]
            p_differentiate = prepared["p_differentiate"]
            p_die = prepared["p_die"]

            efflux_by_field = jnp.zeros((ts.N, field_count), field_dtype) if field_count > 0 else jnp.zeros((ts.N, 0), field_dtype)
            endocytosis_by_field = jnp.zeros((ts.N, field_count), field_dtype) if field_count > 0 else jnp.zeros((ts.N, 0), field_dtype)
            prod_sum = jnp.zeros((ts.N,), dtype=field_dtype)
            if surf_prod.shape[1] > 0:
                prod_sum = prod_sum + jnp.sum(jnp.clip(surf_prod.astype(field_dtype), 0.0, jnp.inf), axis=1)
            if sec_prod.shape[1] > 0:
                prod_sum = prod_sum + jnp.sum(jnp.clip(sec_prod.astype(field_dtype), 0.0, jnp.inf), axis=1)
            if rec_prod.shape[1] > 0:
                prod_sum = prod_sum + jnp.sum(jnp.clip(rec_prod.astype(field_dtype), 0.0, jnp.inf), axis=1)
            prod_sum = prod_sum * pop.alive.astype(field_dtype)

            if ts.L > 0:
                sp = surf_prod if surf_prod.shape[1] == ts.L else jnp.zeros((ts.N, ts.L), dtype=jnp.float16)
                sd = surf_decay if surf_decay.shape[1] == ts.L else jnp.full((ts.N, ts.L), 0.1, dtype=jnp.float16)
                surf_next = update_surface(pop.biochem.surf, sp, sd, ts.step_duration)
                surf_next = jnp.where(pop.alive[:, None], surf_next, pop.biochem.surf)
                surf_next = enforce_pinning(surf_next, pop.mutation.surf_mask, pop.mutation.surf_val)
                if ts.machinery_stress_surface_idx >= 0:
                    production_stress = prepared["production_stress"]
                    surf_next = surf_next.at[:, ts.machinery_stress_surface_idx].set(
                        production_stress.astype(surf_next.dtype)
                    )
                surf_next = surf_next.astype(pop.biochem.surf.dtype)
            else:
                surf_next = pop.biochem.surf

            sec_prod_full = jnp.zeros((ts.N, ts.P), dtype=jnp.float16)
            sec_decay_full = jnp.zeros((ts.N, ts.P), dtype=jnp.float16)
            sec_release_full = jnp.zeros((ts.N, ts.P), dtype=jnp.float16)
            if ts.P > 0:
                sec_prod_full = sec_prod if sec_prod.shape[1] == ts.P else sec_prod_full
                sec_decay_full = sec_decay if sec_decay.shape[1] == ts.P else jnp.full((ts.N, ts.P), 0.1, dtype=jnp.float16)
                sec_release_full = sec_release if sec_release.shape[1] == ts.P else sec_release_full
                sec_release_full = jnp.clip(sec_release_full, 0.0, jnp.inf)
                sec_for_update = pop.biochem.sec
                if ts.machinery_stress_secreted_idx >= 0:
                    production_stress = prepared["production_stress"]
                    sec_for_update = sec_for_update.at[:, ts.machinery_stress_secreted_idx].set(
                        production_stress.astype(sec_for_update.dtype)
                    )
                if self._field_substeps_configured:
                    sec_next = sec_for_update
                else:
                    sec_next, released_amount = update_secreted_internal(
                        sec_for_update,
                        sec_prod_full,
                        sec_decay_full,
                        sec_release_full,
                        ts.step_duration,
                    )
                    sec_next = jnp.where(pop.alive[:, None], sec_next, sec_for_update)
                    sec_next = enforce_pinning(sec_next, pop.mutation.sec_mask, pop.mutation.sec_val)
                    if ts.machinery_stress_secreted_idx >= 0:
                        production_stress = prepared["production_stress"]
                        sec_next = sec_next.at[:, ts.machinery_stress_secreted_idx].set(
                            production_stress.astype(sec_next.dtype)
                        )
                    sec_next = sec_next.astype(pop.biochem.sec.dtype)

                    if released_amount.shape[1] > 0 and self.world_static.field_names:
                        released_amount = released_amount.astype(field_dtype)
                        efflux_alive = (released_amount * pop.alive[:, None]).clip(0.0, jnp.inf).astype(field_dtype)
                        fields = self._deposit_outflux(
                            fields,
                            ts.secreted_release_full_fidx,
                            pop.pos if ts.D > 0 else jnp.zeros((ts.N, max(ts.D, 1)), dtype=jnp.float16),
                            efflux_alive,
                        )
                        if field_count > 0:
                            fidx = ts.secreted_release_full_fidx
                            valid = jnp.logical_and(fidx >= 0, fidx < field_count)
                            fidx_safe = jnp.where(valid, fidx, 0)
                            eff_valid = jnp.where(valid[None, :], efflux_alive, 0.0)
                            efflux_by_field = efflux_by_field.at[:, fidx_safe].add(eff_valid)
                    if ts.machinery_stress_release_fidx.shape[0] > 0 and self.world_static.field_names:
                        production_stress = prepared["production_stress"]
                        stress_release_rate = prepared["stress_release_rate"]
                        stress_amount = (
                            production_stress[:, None].astype(field_dtype)
                            * stress_release_rate[:, None].astype(field_dtype)
                            * jnp.asarray(ts.step_duration, dtype=field_dtype)
                            * pop.alive[:, None].astype(field_dtype)
                        ).clip(0.0, jnp.inf)
                        fields = self._deposit_outflux(
                            fields,
                            ts.machinery_stress_release_fidx,
                            pop.pos if ts.D > 0 else jnp.zeros((ts.N, max(ts.D, 1)), dtype=jnp.float16),
                            stress_amount,
                        )
                        fidx = ts.machinery_stress_release_fidx
                        valid = jnp.logical_and(fidx >= 0, fidx < field_count)
                        fidx_safe = jnp.where(valid, fidx, 0)
                        stress_valid = jnp.where(valid[None, :], stress_amount, 0.0)
                        efflux_by_field = efflux_by_field.at[:, fidx_safe].add(stress_valid)
            else:
                sec_next = pop.biochem.sec

            endo_rates = jnp.zeros((ts.N, ts.field_endocytosis_fidx.shape[0]), dtype=jnp.float16)
            if ts.field_endocytosis_fidx.shape[0] > 0 and self.world_static.field_names:
                F_endo = ts.field_endocytosis_fidx.shape[0]
                endo_rates = field_endocytosis if field_endocytosis.shape[1] == F_endo else jnp.zeros((ts.N, F_endo), dtype=jnp.float16)
                endo_rates_alive = endo_rates * pop.alive[:, None].astype(endo_rates.dtype)
                pos_for_fields = pop.pos if ts.D > 0 else jnp.zeros((ts.N, max(ts.D, 1)), dtype=jnp.float16)
                if field_count > 0:
                    fidx = ts.field_endocytosis_fidx
                    valid = jnp.logical_and(fidx >= 0, fidx < field_count)
                    fidx_safe = jnp.where(valid, fidx, 0)
                    endo_valid = jnp.where(valid[None, :], endo_rates_alive.astype(field_dtype), 0.0)
                    endocytosis_by_field = endocytosis_by_field.at[:, fidx_safe].add(endo_valid)
                    if not self._field_substeps_configured:
                        samples = self._sample_field_values(fields, ts.field_endocytosis_fidx, pos_for_fields)
                        alive_mask = pop.alive[:, None].astype(fields.dtype)
                        uptake_dt = endo_rates * samples * (ts.step_duration * alive_mask)
                        fields, removed = self._apply_endocytosis_with_decay(
                            fields,
                            ts.field_endocytosis_fidx,
                            pos_for_fields,
                            uptake_dt,
                        )
                        field_decay_events = field_decay_events + removed.astype(field_dtype)

            if self._field_substeps_configured and t in self._field_substep_active_type_set:
                field_substep_data[t] = {
                    "sec": sec_for_update if ts.P > 0 else pop.biochem.sec,
                    "sec_prod": sec_prod_full,
                    "sec_decay": sec_decay_full,
                    "sec_release": sec_release_full,
                    "sec_mut_mask": pop.mutation.sec_mask,
                    "sec_mut_val": pop.mutation.sec_val,
                    "field_endocytosis": endo_rates,
                    "pos": pop.pos if ts.D > 0 else jnp.zeros((ts.N, max(ts.D, 1)), dtype=jnp.float16),
                    "alive": pop.alive.astype(jnp.bool_),
                }
                if ts.machinery_stress_release_fidx.shape[0] > 0:
                    field_substep_data[t]["production_stress"] = prepared["production_stress"]
                    field_substep_data[t]["stress_release_rate"] = prepared["stress_release_rate"][:, None].astype(
                        jnp.float32
                    )

            if ts.R > 0:
                rp = rec_prod if rec_prod.shape[1] == ts.R else jnp.zeros((ts.N, ts.R), dtype=jnp.float16)
                rd = rec_decay if rec_decay.shape[1] == ts.R else jnp.full((ts.N, ts.R), 0.1, dtype=jnp.float16)
                rec_next = update_receptors(pop.biochem.rec, rp, rd, ts.step_duration)
                rec_next = jnp.where(pop.alive[:, None], rec_next, pop.biochem.rec)
                rec_next = enforce_pinning(rec_next, pop.mutation.rec_mask, pop.mutation.rec_val)
                rec_next = rec_next.astype(pop.biochem.rec.dtype)
            else:
                rec_next = pop.biochem.rec

            if internal_pack is not None and t in internal_pack:
                rec_act = internal_pack[t].get("rec_act", pop.biochem.rec_act)
                if rec_act.ndim == 3:
                    rec_act = rec_act.mean(axis=-1)
                rec_act = jnp.where(pop.alive[:, None], rec_act, pop.biochem.rec_act)
            else:
                rec_act = pop.biochem.rec_act

            if ts.tf_update_alpha > 0.0 and ts.tf_dim > 0:
                tf_dt_step = tf_dt.astype(pop.biochem.tf.dtype) if tf_dt.shape[1] == ts.tf_dim else jnp.zeros((ts.N, ts.tf_dim), dtype=pop.biochem.tf.dtype)
                tf_sigma_step = tf_sigma.astype(pop.biochem.tf.dtype) if tf_sigma.shape[1] == 1 else jnp.zeros((ts.N, 1), dtype=pop.biochem.tf.dtype)
                alpha = jnp.asarray(ts.tf_update_alpha, dtype=pop.biochem.tf.dtype)
                tf_dt_step = jnp.clip(tf_dt_step, -alpha, alpha)
                tf_sigma_step = jnp.clip(tf_sigma_step, 0.0, alpha)
                tf_noise_shape = (ts.N, ts.tf_dim)
                if tf_noise_keys is None:
                    tf_noise = jnp.zeros(tf_noise_shape, dtype=pop.biochem.tf.dtype)
                else:
                    live_sigma = jnp.logical_and(pop.alive, tf_sigma_step[:, 0] > 0.0)
                    tf_noise = jax.lax.cond(
                        jnp.any(live_sigma),
                        lambda _: jax.random.normal(
                            tf_noise_keys[type_idx],
                            tf_noise_shape,
                            dtype=pop.biochem.tf.dtype,
                        ),
                        lambda _: jnp.zeros(tf_noise_shape, dtype=pop.biochem.tf.dtype),
                        operand=None,
                    )
                tf_candidate = jnp.clip(pop.biochem.tf + tf_dt_step + tf_sigma_step * tf_noise, 0.0, 1.0)
                tf_next = jnp.where(pop.alive[:, None], tf_candidate, pop.biochem.tf)
            elif internal_pack is not None and t in internal_pack:
                tf_next = internal_pack[t].get("tf_next", pop.biochem.tf)
                if tf_next is None or tf_next.shape != pop.biochem.tf.shape:
                    tf_next = pop.biochem.tf
                tf_next = jnp.where(pop.alive[:, None], tf_next, pop.biochem.tf)
            else:
                tf_next = pop.biochem.tf

            if ts.tf_dim > 0:
                tf_next = enforce_pinning(tf_next, pop.mutation.tf_mask, pop.mutation.tf_val)
            tf_next = tf_next.astype(pop.biochem.tf.dtype)
            rec_act = rec_act.astype(pop.biochem.rec_act.dtype)

            if t in self._lifecycle_mutation_rng_type_set:
                lifecycle_birth_key, lifecycle_death_key = jax.random.split(
                    lifecycle_mutation_keys[type_idx]
                )
                if ts.action_dims["p_birth"] > 0:
                    lifecycle_birth_event_by_type[t] = _sample_pinned_lifecycle_event(
                        p_birth,
                        pop.mutation.lifecycle_mask[:, 0],
                        lifecycle_birth_key,
                    )
                if ts.action_dims["p_die"] > 0:
                    death_event_decision = _sample_pinned_lifecycle_event(
                        p_die,
                        pop.mutation.lifecycle_mask[:, 1],
                        lifecycle_death_key,
                    )

            alive = pop.alive
            prev_lifecycle_mutant_events[t] = jnp.any(
                pop.mutation.lifecycle_mask,
                axis=1,
            )
            if t in self._policy_death_type_set:
                death_active = refractory_mask(
                    pop.death_elapsed,
                    jnp.asarray(ts.min_death_time, dtype=pop.death_elapsed.dtype),
                )
                if (
                    t in lifecycle_score_type_set
                    and (
                        ts.min_death_time > 0.0
                        or ts.has_lifecycle_mutation
                    )
                ):
                    death_score_active = (
                        death_active
                        & alive
                        & ~pop.mutation.lifecycle_mask[:, 1]
                    )
                    lifecycle_score_bits[t] = set_lifecycle_score_bit(
                        lifecycle_score_bits[t],
                        death_score_active,
                        LIFECYCLE_DEATH_BIT,
                    )
                if t in self._lifecycle_mutation_rng_type_set:
                    die_mask = death_active & alive & death_event_decision
                else:
                    die_mask = death_active & alive & (p_die > 0.5)
                pop_tmp, fl, dead_idx = self._remove_population_slots(pop, fl, die_mask)
            else:
                die_mask = jnp.zeros_like(alive, dtype=jnp.bool_)
                pop_tmp = pop
            prev_alive_events[t] = alive_prev
            self_destruct_events[t] = die_mask

            bio_next = pop.biochem.replace(
                surf=surf_next,
                sec=sec_next,
                rec=rec_next,
                rec_act=rec_act,
                tf=tf_next,
            )
            pop = pop_tmp.replace(
                division_elapsed=pop_tmp.division_elapsed,
                death_elapsed=pop_tmp.death_elapsed,
                biochem=bio_next,
            )
            if t in self._policy_death_type_set:
                pop = self._zero_population_slots(pop, dead_idx)
            alive_before_births[t] = pop.alive.astype(jnp.bool_)
            birth_action_by_type[t] = p_birth.astype(jnp.float32)
            if t in self._policy_birth_type_set:
                birth_type_probs[t] = (
                    p_differentiate
                    if ts.differentiate_enabled and ts.differentiate_stem
                    else None
                )
            if t in self._policy_replacement_differentiation_type_set:
                differentiate_type_probs[t] = p_differentiate
            if t in self._policy_lifecycle_rng_type_set:
                k_birth_event, _ = jax.random.split(birth_keys[type_idx])
                birth_keys_by_parent[t] = k_birth_event

            field_efflux_events[t] = efflux_by_field
            production_rate_events[t] = prod_sum.astype(field_dtype)
            secreted_production_rate_events[t] = (
                sec_prod.astype(field_dtype)
                * pop.alive[:, None].astype(field_dtype)
            )
            endocytosis_rate_events[t] = endocytosis_by_field
            pops[t] = pop
            freelist_updates[t] = fl
        if self._field_substeps_configured:
            surface_density = (
                self._compute_exogenous_surface_density(state.replace(pops=pops))
                if self._exo_enabled and self._exo_surface_needed
                else None
            )
            surface_occupancy = (
                self._compute_exogenous_surface_occupancy(state.replace(pops=pops))
                if self._exo_enabled and self._exo_surface_needed
                else None
            )
            fields, sec_by_type, field_efflux_updates, field_decay_events = self._run_field_substeps(
                fields,
                state,
                field_substep_data,
                surface_density,
                surface_occupancy,
            )
            for t, efflux_by_field in field_efflux_updates.items():
                field_efflux_events[t] = efflux_by_field
            for t in self._field_substep_secreted_types:
                ts = self.type_static[t]
                pop = pops[t]
                sec_next = sec_by_type[t].astype(pop.biochem.sec.dtype)
                if ts.machinery_stress_secreted_idx >= 0:
                    sec_next = sec_next.at[:, ts.machinery_stress_secreted_idx].set(
                        prepared_inputs[t]["production_stress"].astype(sec_next.dtype)
                    )
                bio = pop.biochem.replace(sec=sec_next)
                pops[t] = pop.replace(biochem=bio)
        for t in self._policy_birth_types:
            ts = self.type_static[t]
            pop = pops[t]
            fl = freelist_updates[t]
            birth_action = birth_action_by_type[t]
            if ts.differentiate_enabled and ts.differentiate_stem:
                has_capacity = jnp.asarray(fl.top > 0, dtype=jnp.bool_)
                for child_type in ts.differentiate_child_types:
                    if child_type != t:
                        has_capacity = has_capacity | jnp.asarray(
                            freelist_updates[child_type].top > 0,
                            dtype=jnp.bool_,
                        )
                capacity_mask = jnp.broadcast_to(has_capacity, pop.alive.shape)
            else:
                capacity_mask = jnp.broadcast_to(
                    jnp.asarray(fl.top > 0, dtype=jnp.bool_),
                    pop.alive.shape,
                )
            birth_active = refractory_mask(
                pop.division_elapsed,
                jnp.asarray(ts.min_division_time, dtype=pop.division_elapsed.dtype),
            )
            if t in self._lifecycle_mutation_rng_type_set:
                policy_birth_event = (
                    birth_active
                    & pop.alive
                    & lifecycle_birth_event_by_type[t]
                )
            else:
                policy_birth_event = birth_active & pop.alive & (birth_action > 0.5)
            safe_alive_slots = jnp.clip(pop.alive_idx, 0, jnp.maximum(ts.N - 1, 0))
            birth_event = capacity_mask & policy_birth_event
            if t in lifecycle_score_type_set:
                birth_score_active = (
                    capacity_mask
                    & birth_active
                    & pop.alive
                    & ~pop.mutation.lifecycle_mask[:, 0]
                )
                lifecycle_score_bits[t] = set_lifecycle_score_bit(
                    lifecycle_score_bits[t],
                    birth_score_active,
                    LIFECYCLE_BIRTH_BIT,
                )
                if ts.differentiate_enabled and ts.differentiate_stem:
                    lifecycle_score_bits[t] = set_lifecycle_score_bit(
                        lifecycle_score_bits[t],
                        birth_event,
                        LIFECYCLE_DIFFERENTIATE_BIT,
                    )
            birth_mask_prefix = birth_event[safe_alive_slots]
            parent_idx, parent_count = _select_live_parent_slots(
                pop.alive_idx,
                pop.alive_count,
                birth_mask_prefix,
                invalid=ts.N,
            )
            birth_parent_idx_by_type[t] = parent_idx
            birth_parent_count_by_type[t] = parent_count
            if t in self._policy_replacement_differentiation_type_set:
                rel = jnp.arange(parent_idx.shape[0], dtype=jnp.int32)
                birth_parent_valid = rel < parent_count
                birth_selected_mask = jnp.zeros_like(pop.alive, dtype=jnp.bool_).at[parent_idx].set(
                    birth_parent_valid,
                    mode="drop",
                )
                replacement_candidate_mask_by_type[t] = pop.alive & ~birth_selected_mask
        for t in self._policy_replacement_differentiation_types:
            if t not in self._policy_birth_type_set:
                replacement_candidate_mask_by_type[t] = pops[t].alive

        birth_parent_events = {
            t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types
        }
        if self._policy_birth_types:
            pops, freelist_updates, birth_parent_events, next_life_id = self._apply_differentiation_births(
                pops,
                freelist_updates,
                birth_parent_idx_by_type,
                birth_parent_count_by_type,
                birth_type_probs,
                birth_keys_by_parent,
                next_life_id,
                tf_type_init=state.tf_type_init,
                parent_types=self._policy_birth_types,
            )
        for t in self._policy_replacement_differentiation_types:
            if t not in lifecycle_score_type_set:
                continue
            has_nonself_capacity = jnp.asarray(False, dtype=jnp.bool_)
            for child_type in self.type_static[t].differentiate_child_types:
                if child_type != t:
                    has_nonself_capacity = has_nonself_capacity | jnp.asarray(
                        freelist_updates[child_type].top > 0,
                        dtype=jnp.bool_,
                    )
            candidate_mask = replacement_candidate_mask_by_type[t] & pops[t].alive
            differentiate_score_active = candidate_mask & has_nonself_capacity
            lifecycle_score_bits[t] = set_lifecycle_score_bit(
                lifecycle_score_bits[t],
                differentiate_score_active,
                LIFECYCLE_DIFFERENTIATE_BIT,
            )
        differentiate_parent_events = {
            t: jnp.zeros_like(pops[t].alive, dtype=jnp.bool_) for t in self.types
        }
        if self._policy_replacement_differentiation_types:
            pops, freelist_updates, differentiate_parent_events, next_life_id = self._apply_replacement_differentiation(
                pops,
                freelist_updates,
                replacement_candidate_mask_by_type,
                differentiate_type_probs,
                birth_keys_by_parent,
                next_life_id,
                tf_type_init=state.tf_type_init,
            )
        growth_newborn_masks = {}
        for t in self.types:
            pop = pops[t]
            step_duration = jnp.asarray(self.type_static[t].step_duration, dtype=pop.death_elapsed.dtype)
            newborn_mask = pop.alive.astype(jnp.bool_) & ~alive_before_births[t]
            growth_newborn_masks[t] = newborn_mask
            division_elapsed = jnp.where(
                pop.alive,
                pop.division_elapsed + step_duration,
                pop.division_elapsed,
            )
            death_elapsed = jnp.where(
                pop.alive,
                pop.death_elapsed + step_duration,
                pop.death_elapsed,
            )
            division_elapsed = jnp.where(birth_parent_events[t], 0.0, division_elapsed)
            division_elapsed = jnp.where(newborn_mask, 0.0, division_elapsed)
            death_elapsed = jnp.where(newborn_mask, 0.0, death_elapsed)
            pops[t] = pop.replace(
                division_elapsed=division_elapsed.astype(pop.division_elapsed.dtype),
                death_elapsed=death_elapsed.astype(pop.death_elapsed.dtype),
            )
        state = state.replace(
            pops=self._confine_mobile_positions(pops),
            freelist=freelist_updates,
            prev_alive=prev_alive_events,
            prev_lifecycle_mutant=prev_lifecycle_mutant_events,
            prev_neighbors_idx=prev_neighbors_idx,
            prev_neighbors_mask=prev_neighbors_mask,
            birth_parent=birth_parent_events,
            differentiate_parent=differentiate_parent_events,
            self_destruct=self_destruct_events,
            field_efflux=field_efflux_events,
            production_rates=production_rate_events,
            secreted_production_rates=secreted_production_rate_events,
            endocytosis_rates=endocytosis_rate_events,
            active_vel=active_vel_by_type,
            field_decay=field_decay_events,
            next_life_id=next_life_id,
            cache=None,
        )
        # world step (functional)
        if self._field_substeps_configured:
            basal_decay_events = jnp.zeros((field_count,), dtype=field_dtype)
        else:
            fields, basal_decay_events = self._world_step_with_decay(fields, dt=self.step_duration)
        # assemble intermediate state (before perturbations)
        state_mid = state.replace(
            fields=fields,
            field_decay=(field_decay_events + basal_decay_events.astype(field_dtype)).astype(field_dtype),
            rng_key=key_for_perturb,
        )
        # apply stochastic perturbations with per-env RNG carried in the state
        state_after = self._apply_perturbations(
            state_mid.rng_key,
            state_mid,
            growth_newborn_masks=growth_newborn_masks,
        )
        # increment step index and rebuild cache for reuse in observation/reward paths
        state_next = state_after.replace(step_idx=state_after.step_idx+1, cache=None)
        if not self._field_substeps_configured:
            state_next = self._apply_exogenous(state_next)
        state_next = self._apply_field_perturbation(
            state_next.rng_key,
            state_next,
            schedule_step_idx=state_after.step_idx,
        )
        if self.world_static.has_environment_noise:
            env_noise_key, next_rng = jax.random.split(state_next.rng_key)
            state_next = state_next.replace(
                fields=_apply_environment_noise(
                    state_next.fields,
                    self.world_static.environment_noise_scale,
                    env_noise_key,
                ),
                rng_key=next_rng,
            )
        if self.world_static.has_spatial_noise:
            state_next = state_next.replace(
                fields=_apply_spatial_field_noise(
                    state_next.fields,
                    state_next.field_spatial_noise_factor,
                )
            )
        geometry_source = cache_prev if self._geometry_cache_reusable else None
        if not trust_geometry_cache and self.cfg.world.boundary != "wrap":
            # External positions can require wall projection even with zero
            # commanded velocity; their pre-step geometry is then stale.
            geometry_source = None
        state_next = state_next.replace(
            cache=_build_step_cache(
                self,
                state_next,
                geometry_source=geometry_source,
                trust_geometry_source=geometry_source is not None,
            )
        )
        if lifecycle_score_types:
            return state_next, lifecycle_score_bits
        return state_next

    def _apply_field_perturbation(self, key, state, *, schedule_step_idx):
        """Apply scheduled multiplicative field reductions after exogenous updates."""
        ws = self.world_static
        if not ws.has_field_perturbation:
            return state

        key_fire, key_next = jax.random.split(key)
        next_step_t = state.field_perturb_next_step
        schedule_step = jnp.asarray(schedule_step_idx, dtype=jnp.int32)
        fire = schedule_step == next_step_t

        def _fire(_):
            interval = jax.random.randint(
                key_fire,
                (),
                minval=int(ws.field_perturb_interval_min),
                maxval=int(ws.field_perturb_interval_max) + 1,
                dtype=jnp.int32,
            )
            fields = state.fields
            scaled_fields = (fields * ws.field_perturb_scale_view).astype(fields.dtype)
            totals_before = _field_totals(fields, ws.voxel_measure)
            perturb_loss = (
                jnp.maximum(totals_before, jnp.asarray(0.0, dtype=totals_before.dtype))
                * ws.field_perturb_loss_factor
            ).astype(fields.dtype)
            return scaled_fields, perturb_loss, schedule_step + interval

        def _no_fire(_):
            return state.fields, jnp.zeros_like(state.field_decay), next_step_t

        fields_next, perturb_loss, next_step_new = lax.cond(
            fire,
            _fire,
            _no_fire,
            operand=None,
        )
        return state.replace(
            fields=fields_next,
            field_decay=(state.field_decay + perturb_loss).astype(state.field_decay.dtype),
            field_perturb_next_step=next_step_new,
            rng_key=key_next,
        )

    def _apply_perturbations(self, key, state, growth_newborn_masks=None):
        """Apply non-policy perturbations: stochastic deaths, stochastic proliferation, and mutations.
        All ops are vectorized and JIT-friendly.
        """
        if not self._has_step_perturbations:
            _key_unused, key_next = jax.random.split(key)
            return state.replace(rng_key=key_next)

        key_fold, key_next = jax.random.split(key)
        pops = dict(state.pops)
        freelist = dict(state.freelist)
        pulse_next_step = dict(state.pulse_next_step)
        next_life_id = state.next_life_id
        next_clone_id = state.next_clone_id
        step_i = jnp.asarray(state.step_idx, dtype=jnp.uint32)
        keys = jax.random.split(jax.random.fold_in(key_fold, step_i), len(self.types))
        cache: StepCache = state.cache if state.cache is not None else _build_step_cache(self, state)

        birth_parent_idx_by_type = {}
        birth_parent_count_by_type = {}
        birth_keys = {}
        birth_type_probs = {}
        alive_before_births = {}
        spawn_masks = {}
        mut_keys = {}
        pulse_keys = {}

        for t, kt in zip(self.types, keys):
            ts = self.type_static[t]
            pop = pops[t]
            fl = freelist[t]
            k_sus, k_die, k_spawn, k_birth, k_mut, k_pulse = jax.random.split(kt, 6)
            alive = pop.alive

            def _apply_deaths(die_mask, pop_state, fl_state):
                pop_state, fl_state, _ = self._remove_population_slots(pop_state, fl_state, die_mask)
                return pop_state, fl_state

            if self._type_susceptibility_needed[t]:
                sus_p = self._susceptibility_prob(ts, state.fields, pop, state, cache)
                u_sus = jax.random.uniform(k_sus, alive.shape)
                die_mask_sus = (u_sus < sus_p) & alive
                pop, fl = _apply_deaths(die_mask_sus, pop, fl)
                alive = pop.alive

            if ts.death_prob > 0.0:
                death_active = refractory_mask(
                    pop.death_elapsed,
                    jnp.asarray(ts.min_death_time, dtype=pop.death_elapsed.dtype),
                )
                u = jax.random.uniform(k_die, alive.shape)
                die_mask = (u < ts.death_prob) & alive & death_active
                pop, fl = _apply_deaths(die_mask, pop, fl)
                alive = pop.alive

            spawn_mask_zero = jnp.zeros_like(pop.alive, dtype=jnp.bool_)
            if ts.spawn_prob > 0.0 and ts.spawn_count > 0:
                k_spawn_gate, k_spawn_body = jax.random.split(k_spawn, 2)
                spawn_gate = jax.random.uniform(k_spawn_gate, ()) < ts.spawn_prob
                spawn_count = jnp.asarray(ts.spawn_count, dtype=jnp.int32)

                def spawn_branch(data):
                    return self._realize_spawns(
                        data[0],
                        data[1],
                        spawn_count,
                        k_spawn_body,
                        ts,
                        state.tf_type_init[t],
                        data[2],
                        data[3],
                    )

                def no_spawn_branch(data):
                    return data[0], data[1], spawn_mask_zero, data[2], data[3]

                pop, fl, spawn_mask, next_life_id, next_clone_id = lax.cond(
                    spawn_gate,
                    spawn_branch,
                    no_spawn_branch,
                    (pop, fl, next_life_id, next_clone_id),
                )
            else:
                spawn_mask = spawn_mask_zero

            alive_before_births[t] = pop.alive.astype(jnp.bool_)
            spawn_masks[t] = spawn_mask

            if t in self._perturbation_birth_type_set:
                birth_active = refractory_mask(
                    pop.division_elapsed,
                    jnp.asarray(ts.min_division_time, dtype=pop.division_elapsed.dtype),
                )
                u = jax.random.uniform(k_birth, pop.alive.shape)
                safe_alive_slots = jnp.clip(pop.alive_idx, 0, jnp.maximum(ts.N - 1, 0))
                birth_ready = pop.alive & birth_active
                birth_mask_prefix = (u[safe_alive_slots] < ts.prolif_prob) & birth_ready[safe_alive_slots]
                parent_idx, parent_count = _select_live_parent_slots(
                    pop.alive_idx,
                    pop.alive_count,
                    birth_mask_prefix,
                    invalid=ts.N,
                )
                birth_parent_idx_by_type[t] = parent_idx
                birth_parent_count_by_type[t] = parent_count
                birth_keys[t] = k_birth

                if ts.differentiate_enabled and ts.differentiate_stem and ts.static_differentiate_mask and ts.static_differentiate.shape[0] > 0:
                    birth_type_probs[t] = jnp.broadcast_to(
                        ts.static_differentiate[None, :], (ts.N, ts.static_differentiate.shape[0])
                    )
                else:
                    birth_type_probs[t] = None

            mut_keys[t] = k_mut
            pulse_keys[t] = k_pulse
            pops[t] = pop
            freelist[t] = fl

        if self._perturbation_birth_types:
            pops, freelist, _, next_life_id = self._apply_differentiation_births(
                pops,
                freelist,
                birth_parent_idx_by_type,
                birth_parent_count_by_type,
                birth_type_probs,
                birth_keys,
                next_life_id,
                tf_type_init=state.tf_type_init,
                parent_types=self._perturbation_birth_types,
            )

        prior_growth_newborn_masks = growth_newborn_masks or {}
        newborn_masks = {}
        for t in self.types:
            alive_after_births = pops[t].alive.astype(jnp.bool_)
            perturbation_newborn = alive_after_births & ~alive_before_births[t]
            prior_newborn = prior_growth_newborn_masks.get(t)
            if prior_newborn is None:
                prior_newborn = jnp.zeros_like(alive_after_births, dtype=jnp.bool_)
            else:
                prior_newborn = prior_newborn.astype(jnp.bool_) & alive_after_births
            spawned_newborn = spawn_masks[t].astype(jnp.bool_) & alive_after_births
            newborn_masks[t] = perturbation_newborn | prior_newborn | spawned_newborn

        for t in self.types:
            ts = self.type_static[t]
            pop = pops[t]
            fl = freelist[t]
            k_mut = mut_keys[t]
            k_pulse = pulse_keys[t]
            if t in self._pulse_group_ids:
                group_key = _focal_event_group_key(key_fold, self._pulse_group_ids[t])
                k_pulse = jax.random.fold_in(group_key, step_i)
            alive_after_births = pop.alive.astype(jnp.bool_)
            spawn_mask = spawn_masks[t]
            newborn_mask = newborn_masks[t]
            mutation_event_mask = jnp.zeros_like(pop.alive, dtype=jnp.bool_)

            alive_mask = alive_after_births & ~spawn_mask

            def _eligible_agents(timing: str, prolif_only: bool):
                if timing == "growth":
                    return newborn_mask
                if prolif_only:
                    return newborn_mask
                return None

            if ts.mut_surf_idx.shape[0] > 0 and ts.mut_surf_timing in ("during", "growth") and (ts.mut_surf_p_agent > 0 or ts.mut_surf_p_step > 0):
                v_new, m_mask, m_val, m_hits = _apply_configured_channel_mutations(
                    k_mut,
                    pop.biochem.surf,
                    pop.mutation.surf_mask,
                    pop.mutation.surf_val,
                    ts.mut_surf_idx,
                    ts.mut_surf_p_step,
                    ts.mut_surf_p_agent,
                    ts.mut_surf_mode,
                    alive_mask,
                    True,
                    active_value=ts.mut_surf_active_value,
                    eligible_agents=_eligible_agents(ts.mut_surf_timing, ts.mut_surf_prolif_only),
                    allow_remutation=ts.mut_surf_allow_remutation,
                    min_value=(ts.mut_surf_min_value if ts.mut_surf_has_bounds else None),
                    max_value=(ts.mut_surf_max_value if ts.mut_surf_has_bounds else None),
                )
                mutation_event_mask = mutation_event_mask | jnp.any(m_hits, axis=1)
                pop = pop.replace(biochem=pop.biochem.replace(surf=v_new),
                                  mutation=pop.mutation.replace(surf_mask=m_mask, surf_val=m_val))

            if ts.mut_sec_idx.shape[0] > 0 and ts.mut_sec_timing in ("during", "growth") and (ts.mut_sec_p_agent > 0 or ts.mut_sec_p_step > 0):
                v_new, m_mask, m_val, m_hits = _apply_configured_channel_mutations(
                    k_mut,
                    pop.biochem.sec,
                    pop.mutation.sec_mask,
                    pop.mutation.sec_val,
                    ts.mut_sec_idx,
                    ts.mut_sec_p_step,
                    ts.mut_sec_p_agent,
                    ts.mut_sec_mode,
                    alive_mask,
                    True,
                    active_value=ts.mut_sec_active_value,
                    eligible_agents=_eligible_agents(ts.mut_sec_timing, ts.mut_sec_prolif_only),
                    allow_remutation=ts.mut_sec_allow_remutation,
                    min_value=(ts.mut_sec_min_value if ts.mut_sec_has_bounds else None),
                    max_value=(ts.mut_sec_max_value if ts.mut_sec_has_bounds else None),
                )
                mutation_event_mask = mutation_event_mask | jnp.any(m_hits, axis=1)
                pop = pop.replace(biochem=pop.biochem.replace(sec=v_new),
                                  mutation=pop.mutation.replace(sec_mask=m_mask, sec_val=m_val))

            if ts.mut_rec_idx.shape[0] > 0 and ts.mut_rec_timing in ("during", "growth") and (ts.mut_rec_p_agent > 0 or ts.mut_rec_p_step > 0):
                v_new, m_mask, m_val, m_hits = _apply_configured_channel_mutations(
                    k_mut,
                    pop.biochem.rec,
                    pop.mutation.rec_mask,
                    pop.mutation.rec_val,
                    ts.mut_rec_idx,
                    ts.mut_rec_p_step,
                    ts.mut_rec_p_agent,
                    ts.mut_rec_mode,
                    alive_mask,
                    True,
                    active_value=ts.mut_rec_active_value,
                    eligible_agents=_eligible_agents(ts.mut_rec_timing, ts.mut_rec_prolif_only),
                    allow_remutation=ts.mut_rec_allow_remutation,
                    min_value=(ts.mut_rec_min_value if ts.mut_rec_has_bounds else None),
                    max_value=(ts.mut_rec_max_value if ts.mut_rec_has_bounds else None),
                )
                mutation_event_mask = mutation_event_mask | jnp.any(m_hits, axis=1)
                pop = pop.replace(biochem=pop.biochem.replace(rec=v_new),
                                  mutation=pop.mutation.replace(rec_mask=m_mask, rec_val=m_val))

            if ts.mut_tf_idx.shape[0] > 0 and ts.mut_tf_timing in ("during", "growth") and (ts.mut_tf_p_agent > 0 or ts.mut_tf_p_step > 0):
                v_new, m_mask, m_val, m_hits = _apply_configured_channel_mutations(
                    k_mut,
                    pop.biochem.tf,
                    pop.mutation.tf_mask,
                    pop.mutation.tf_val,
                    ts.mut_tf_idx,
                    ts.mut_tf_p_step,
                    ts.mut_tf_p_agent,
                    ts.mut_tf_mode,
                    alive_mask,
                    False,
                    active_value=ts.mut_tf_active_value,
                    eligible_agents=_eligible_agents(ts.mut_tf_timing, ts.mut_tf_prolif_only),
                    allow_remutation=ts.mut_tf_allow_remutation,
                    min_value=(ts.mut_tf_min_value if ts.mut_tf_has_bounds else None),
                    max_value=(ts.mut_tf_max_value if ts.mut_tf_has_bounds else None),
                )
                mutation_event_mask = mutation_event_mask | jnp.any(m_hits, axis=1)
                pop = pop.replace(biochem=pop.biochem.replace(tf=v_new),
                                  mutation=pop.mutation.replace(tf_mask=m_mask, tf_val=m_val))

            if ts.mut_obs_idx.shape[0] > 0 and ts.mut_obs_timing in ("during", "growth") and (ts.mut_obs_p_agent > 0 or ts.mut_obs_p_step > 0):
                sampler = _observation_mutation_sampler(ts.mut_obs_mode, ts.mut_obs_scale, ts.mut_obs_idx, pop.mutation.obs_val.dtype)
                v_new, m_mask, m_val, m_hits = apply_channel_mutations(
                    k_mut,
                    pop.mutation.obs_val,
                    pop.mutation.obs_mask,
                    pop.mutation.obs_val,
                    ts.mut_obs_idx,
                    ts.mut_obs_p_step,
                    ts.mut_obs_p_agent,
                    sampler,
                    eligible_agents=_eligible_agents(ts.mut_obs_timing, ts.mut_obs_prolif_only),
                    allow_remutation=ts.mut_obs_allow_remutation,
                )
                mutation_event_mask = mutation_event_mask | jnp.any(m_hits, axis=1)
                pop = pop.replace(
                    mutation=pop.mutation.replace(obs_mask=m_mask, obs_val=m_val)
                )

            if ts.has_policy_mutation and ts.mut_policy_timing in ("during", "growth") and (ts.mut_policy_p_agent > 0 or ts.mut_policy_p_step > 0):
                policy_mutation, policy_hits = apply_policy_mutation(
                    jax.random.fold_in(k_mut, jnp.asarray(17, dtype=jnp.uint32)),
                    pop.mutation.policy,
                    per_step_prob=ts.mut_policy_p_step,
                    per_agent_prob=ts.mut_policy_p_agent,
                    scale_min=ts.mut_policy_scale_min,
                    scale_max=ts.mut_policy_scale_max,
                    eligible_agents=_eligible_agents(ts.mut_policy_timing, ts.mut_policy_prolif_only),
                    allow_remutation=ts.mut_policy_allow_remutation,
                )
                mutation_event_mask = mutation_event_mask | policy_hits
                pop = pop.replace(
                    mutation=pop.mutation.replace(
                        policy=policy_mutation,
                    )
                )

            if ts.has_lifecycle_mutation and ts.mut_lifecycle_timing in ("during", "growth") and (ts.mut_lifecycle_p_agent > 0 or ts.mut_lifecycle_p_step > 0):
                lifecycle_mask, lifecycle_val, lifecycle_hits = apply_lifecycle_mutations(
                    jax.random.fold_in(k_mut, jnp.asarray(31, dtype=jnp.uint32)),
                    pop.mutation.lifecycle_mask,
                    pop.mutation.lifecycle_val,
                    ts.mut_lifecycle_idx,
                    ts.mut_lifecycle_vals,
                    ts.mut_lifecycle_p_step,
                    ts.mut_lifecycle_p_agent,
                    eligible_agents=_eligible_agents(ts.mut_lifecycle_timing, ts.mut_lifecycle_prolif_only),
                    allow_remutation=ts.mut_lifecycle_allow_remutation,
                )
                mutation_event_mask = mutation_event_mask | lifecycle_hits
                pop = pop.replace(
                    mutation=pop.mutation.replace(
                        lifecycle_mask=lifecycle_mask,
                        lifecycle_val=lifecycle_val,
                    )
                )

            if ts.has_action_scale_mutation and ts.mut_action_scale_timing in ("during", "growth") and (ts.mut_action_scale_p_agent > 0 or ts.mut_action_scale_p_step > 0):
                action_scale, action_scale_hits = self._apply_action_scale_mutation_groups(
                    jax.random.fold_in(k_mut, jnp.asarray(47, dtype=jnp.uint32)),
                    pop.mutation.action_scale,
                    ts,
                    eligible_agents=_eligible_agents(ts.mut_action_scale_timing, ts.mut_action_scale_prolif_only),
                )
                mutation_event_mask = mutation_event_mask | action_scale_hits
                pop = pop.replace(
                    mutation=pop.mutation.replace(
                        action_scale=action_scale,
                    )
                )

            if self._type_step_mutations_needed[t]:
                # Mutation events start a new clone lineage for affected living agents.
                mutation_event_mask = mutation_event_mask & pop.alive.astype(jnp.bool_)
                mutation_rank = jnp.cumsum(mutation_event_mask.astype(jnp.int32)) - 1
                fresh_clone_id = next_clone_id + mutation_rank
                clone_id = jnp.where(
                    mutation_event_mask,
                    fresh_clone_id.astype(pop.clone_id.dtype),
                    pop.clone_id,
                )
                pop = pop.replace(clone_id=clone_id)
                next_clone_id = next_clone_id + jnp.sum(mutation_event_mask.astype(jnp.int32))

            if ts.pulse_enabled:
                next_step_t = pulse_next_step[t]
                fire = jnp.asarray(state.step_idx, dtype=jnp.int32) == next_step_t

                def _kill_exact_k(pop_state: PopulationState, fl_state: FreeList, kill_k: jnp.ndarray, rng: jnp.ndarray):
                    kill_k = jnp.asarray(kill_k, dtype=jnp.int32)
                    alive_mask_local = pop_state.alive.astype(jnp.bool_)
                    alive_count_local = jnp.sum(alive_mask_local.astype(jnp.int32))
                    kill_k = jnp.minimum(kill_k, alive_count_local)

                    def _do_kill(_):
                        u = jax.random.uniform(rng, alive_mask_local.shape)
                        u = jnp.where(alive_mask_local, u, jnp.asarray(2.0, dtype=u.dtype))
                        order = jnp.argsort(u)
                        ranks = jnp.argsort(order)
                        kill_mask = (ranks < kill_k) & alive_mask_local
                        return _apply_deaths(kill_mask, pop_state, fl_state)

                    return lax.cond(kill_k > 0, _do_kill, lambda _: (pop_state, fl_state), operand=None)

                def _pulse_fire(data):
                    pop_state, fl_state, life_ctr, clone_ctr = data
                    k_delta, k_sel, k_spawn_pulse, k_intro_mut, k_interval = jax.random.split(
                        k_pulse,
                        5,
                    )
                    if ts.pulse_kind != "size":
                        pulse_x, pulse_y = ts.pulse_x, ts.pulse_y
                        if ts.pulse_x_range is not None or ts.pulse_y_range is not None:
                            pulse_x, pulse_y = sample_focal_center(
                                k_sel,
                                x=ts.pulse_x, y=ts.pulse_y,
                                x_range=ts.pulse_x_range, y_range=ts.pulse_y_range,
                            )
                        kill_mask = pop_state.alive & focal_overlap_mask(
                            pop_state.pos,
                            pop_state.cell_radius,
                            kind=ts.pulse_kind,
                            x=pulse_x,
                            y=pulse_y,
                            radius=ts.pulse_radius,
                            width=ts.pulse_width,
                            height=ts.pulse_height,
                            angle_degrees=ts.pulse_angle_degrees,
                        )
                        pop_state, fl_state = _apply_deaths(kill_mask, pop_state, fl_state)
                    else:
                        delta = jax.random.randint(
                            k_delta,
                            (),
                            minval=int(ts.pulse_delta_min),
                            maxval=int(ts.pulse_delta_max) + 1,
                            dtype=jnp.int32,
                        )

                        alive_mask_local = pop_state.alive.astype(jnp.bool_)
                        alive_count_local = jnp.sum(alive_mask_local.astype(jnp.int32))
                        min_alive = jnp.asarray(int(ts.pulse_min_alive), dtype=jnp.int32)
                        max_alive = jnp.asarray(int(ts.pulse_max_alive), dtype=jnp.int32)
                        max_alive = jnp.minimum(max_alive, jnp.asarray(ts.N, dtype=jnp.int32))
                        target = jnp.clip(alive_count_local + delta, min_alive, max_alive)

                        kill_k = alive_count_local - target
                        birth_k = target - alive_count_local

                        pop_state, fl_state = _kill_exact_k(pop_state, fl_state, kill_k, k_sel)
                        pop_state, fl_state, pulse_spawn_mask, life_ctr, clone_ctr = self._realize_spawns(
                            pop_state,
                            fl_state,
                            birth_k,
                            k_spawn_pulse,
                            ts,
                            state.tf_type_init[t],
                            life_ctr,
                            clone_ctr,
                        )

                        if ts.has_lifecycle_mutation and ts.mut_lifecycle_timing == "introduction":
                            lifecycle_mask, lifecycle_val, _ = apply_lifecycle_mutations(
                                k_intro_mut,
                                pop_state.mutation.lifecycle_mask,
                                pop_state.mutation.lifecycle_val,
                                ts.mut_lifecycle_idx,
                                ts.mut_lifecycle_vals,
                                ts.mut_lifecycle_p_step,
                                ts.mut_lifecycle_p_agent,
                                eligible_agents=pulse_spawn_mask,
                                allow_remutation=ts.mut_lifecycle_allow_remutation,
                            )
                            pop_state = pop_state.replace(
                                mutation=pop_state.mutation.replace(
                                    lifecycle_mask=lifecycle_mask,
                                    lifecycle_val=lifecycle_val,
                                )
                            )

                    if ts.pulse_step_windows:
                        windows = jnp.asarray(ts.pulse_step_windows, dtype=jnp.int32)
                        # Disjoint windows identify the next event without adding state.
                        next_index = jnp.sum(windows[:, 0] <= state.step_idx)
                        bounds = windows[jnp.minimum(next_index, windows.shape[0] - 1)]
                        sampled_step = jax.random.randint(
                            k_interval, (), minval=bounds[0], maxval=bounds[1] + 1,
                            dtype=jnp.int32,
                        )
                        next_step_new = jnp.where(
                            next_index < windows.shape[0], sampled_step,
                            jnp.asarray(2147483647, dtype=jnp.int32),
                        )
                    elif ts.pulse_repeat:
                        interval = jax.random.randint(
                            k_interval,
                            (),
                            minval=int(ts.pulse_interval_min),
                            maxval=int(ts.pulse_interval_max) + 1,
                            dtype=jnp.int32,
                        )
                        next_step_new = jnp.asarray(state.step_idx, dtype=jnp.int32) + interval
                    else:
                        next_step_new = jnp.asarray(2147483647, dtype=jnp.int32)
                    return pop_state, fl_state, life_ctr, clone_ctr, next_step_new

                def _pulse_no_fire(data):
                    pop_state, fl_state, life_ctr, clone_ctr = data
                    return pop_state, fl_state, life_ctr, clone_ctr, next_step_t

                pop, fl, next_life_id, next_clone_id, next_step_new = lax.cond(
                    fire,
                    _pulse_fire,
                    _pulse_no_fire,
                    (pop, fl, next_life_id, next_clone_id),
                )
                pulse_next_step[t] = next_step_new

            pops[t] = pop
            freelist[t] = fl

        state = state.replace(
            pops=self._confine_mobile_positions(pops),
            freelist=freelist,
            pulse_next_step=pulse_next_step,
            next_life_id=next_life_id,
            next_clone_id=next_clone_id,
            rng_key=key_next,
        )
        return state


    def _build_reward_signals(self, state):
        ws = self.world_static
        cache: StepCache = state.cache if state.cache is not None else _build_step_cache(self, state)
        need_field_values = self._reward_signal_needs_field_values
        need_grad = self._reward_signal_needs_grad
        need_contact_count = self._reward_signal_needs_contact_count
        need_prev_neighbors = self._reward_signal_needs_prev_neighbors
        sig = {
            "agent_names": {},
            "pos": {},
            "vel": {},
            "active_vel": {},
            "alive": {},
            "population_fractions": {},
            "cell_radius": {},
            "clone_id": {},
            "grad": {},
            "contact_count": {},
            "alive_prev": {},
            "lifecycle_mutant": {},
            "lifecycle_mutant_prev": {},
            "initial_alive": {},
            "birth_parent": {},
            "differentiate_parent": {},
            "self_destruct": {},
            "biochem": {},
            "field_efflux": {},
            "field_values": {},
            "production_rates": {},
            "secreted_production_rates": {},
            "endocytosis_rates": {},
            "death_by_type": {},
            "surface_names": {},
            "secreted_names": {},
            "receptor_names": {},
            "world_dim": self.world_static.dim,
            "world_grid": tuple(self.cfg.world.grid),
            "world_size": tuple(self.cfg.world.size[:max(1, self.world_static.dim)]),
            "world_grid_spacing": float(self.world_static.grid_spacing),
            "world_voxel_measure": float(self.world_static.voxel_measure),
            "world_boundary": self.cfg.world.boundary,
        }
        fields_arr = state.fields
        field_count = fields_arr.shape[0] if fields_arr.ndim > 0 else 0
        field_dtype = fields_arr.dtype if fields_arr.ndim > 0 else jnp.float16
        sig["fields"] = fields_arr
        sig["field_names"] = self.world_static.field_names
        sig["initial_field_values"] = state.initial_field_values
        sig["type_slices"] = self._type_slices
        # Reuse cached gradients/field samples when available to avoid redundant work on GPU.
        dFy_all = cache.grad_dFy if need_grad else None
        dFx_all = cache.grad_dFx if need_grad else None
        all_alive = None
        if need_contact_count and ws.dim == 0:
            all_alive = cache.all_alive if cache is not None else None
            if all_alive is None:
                _, all_alive = _stack_all_agent_pos_alive(self, state)
        sig["neighbors_prev_idx"] = state.prev_neighbors_idx if need_prev_neighbors else {}
        sig["neighbors_prev_mask"] = state.prev_neighbors_mask if need_prev_neighbors else {}

        death_parts = []
        total_alive_0d = jnp.sum(all_alive.astype(jnp.int32)) if all_alive is not None else None
        for t in self.types:
            pop = state.pops[t]; ts = self.type_static[t]
            cfg_t = self.cfg.types[t]
            sig["agent_names"][t] = self._agent_names_by_type[t]
            sig["pos"][t] = pop.pos
            sig["vel"][t] = (
                pop.vel
                if pop.vel.shape[1] > 0
                else jnp.zeros(
                    (ts.N, max(1, pop.pos.shape[1])),
                    dtype=_SPATIAL_DTYPE,
                )
            )
            active_vel = state.active_vel.get(t, None)
            sig["active_vel"][t] = active_vel if active_vel is not None and active_vel.shape[1] > 0 else sig["vel"][t]
            sig["alive"][t] = pop.alive
            sig["population_fractions"][t] = jnp.mean(pop.alive.astype(jnp.float32))
            sig["lifecycle_mutant"][t] = jnp.any(
                pop.mutation.lifecycle_mask,
                axis=1,
            )
            sig["lifecycle_mutant_prev"][t] = state.prev_lifecycle_mutant[t]
            sig["cell_radius"][t] = pop.cell_radius
            sig["clone_id"][t] = pop.clone_id
            sig["alive_prev"][t] = state.prev_alive[t]
            death_mask = jnp.asarray(state.prev_alive[t], dtype=jnp.bool_) & ~jnp.asarray(pop.alive, dtype=jnp.bool_)
            sig["death_by_type"][t] = death_mask
            death_parts.append(death_mask)
            sig["initial_alive"][t] = state.initial_alive[t]
            sig["birth_parent"][t] = state.birth_parent[t]
            sig["differentiate_parent"][t] = state.differentiate_parent[t]
            sig["self_destruct"][t] = state.self_destruct[t]
            sig["biochem"][t] = pop.biochem
            sig["surface_names"][t] = tuple(cfg_t.biochem.surface)
            sig["secreted_names"][t] = tuple(cfg_t.biochem.secreted)
            sig["receptor_names"][t] = tuple(cfg_t.biochem.receptors)
            sig["field_efflux"][t] = state.field_efflux[t]
            sig["production_rates"][t] = state.production_rates[t]
            sig["secreted_production_rates"][t] = (
                state.secreted_production_rates[t]
            )
            sig["endocytosis_rates"][t] = state.endocytosis_rates[t]
            if need_field_values and self._type_reward_field_values_needed.get(t, False) and field_count > 0:
                cached_samples = cache.field_samples.get(t, None)
                if cached_samples is not None and cached_samples.shape[1] == field_count:
                    samples = cached_samples
                else:
                    field_idx = jnp.arange(field_count, dtype=jnp.int32)
                    pos_for_fields = pop.pos if ts.D > 0 else jnp.zeros((ts.N, max(ts.D, 1)), dtype=pop.pos.dtype)
                    samples = self._sample_field_values(fields_arr, field_idx, pos_for_fields)
                sig["field_values"][t] = samples
            elif need_field_values:
                samples = jnp.zeros((ts.N, 0), dtype=field_dtype)
                sig["field_values"][t] = samples
            if need_grad and self._type_reward_grad_needed.get(t, False) and ws.dim == 2 and len(ws.field_names) > 0 and pop.pos.shape[1] == 2:
                if dFy_all is None or dFx_all is None:
                    dFy_all, dFx_all = central_grad_2d(
                        state.fields,
                        boundary=self.cfg.world.boundary,
                        spacing=ws.grid_spacing,
                    )
                (iy, ix), weights = _world_pos_to_grid_stencil(
                    pop.pos,
                    self.cfg.world.grid,
                    ws.grid_over_size,
                    boundary=self.cfg.world.boundary,
                )
                # use first field
                grad_y = jnp.sum(dFy_all[0, iy, ix] * weights, axis=-1)
                grad_x = jnp.sum(dFx_all[0, iy, ix] * weights, axis=-1)
                sig["grad"][t] = jnp.stack([grad_y, grad_x], axis=-1)
            elif need_grad:
                sig["grad"][t] = jnp.zeros((ts.N, max(1, pop.pos.shape[1])), dtype=jnp.float16)
            # contact counts
            if need_contact_count and self._type_reward_contact_count_needed.get(t, False):
                if ts.D == 0 and ts.contact_radius > 0:
                    self_alive = pop.alive.astype(jnp.int32)
                    cnt = jnp.maximum(total_alive_0d - self_alive, 0).astype(jnp.float16)
                else:
                    _idx, m = _cached_neighbor_rows(self, cache, t)
                    cnt = m.sum(axis=1).astype(jnp.float16)
                sig["contact_count"][t] = cnt
        sig["death_global"] = (
            jnp.concatenate(death_parts, axis=0)
            if death_parts
            else jnp.zeros((self._total_agents,), dtype=jnp.bool_)
        )
        return sig

    def _compute_rewards(self, state, schedule_step_idx: Optional[jnp.ndarray] = None):
        rewards, term_rewards = self._compute_reward_packs(
            state,
            schedule_step_idx=schedule_step_idx,
        )
        return reward_packs_to_agent_dicts(
            self.cfg.rewards.terms,
            self._agent_names_by_type,
            self.types,
            self.agents,
            rewards,
            term_rewards,
            reward_registry=self.reward_registry,
        )

    def _compute_reward_packs(
        self,
        state,
        schedule_step_idx: Optional[jnp.ndarray] = None,
    ):
        """Return individual rewards as dense per-type arrays for training."""
        sig = self._build_reward_signals(state)
        return compose_reward_packs(
            self.cfg.rewards.terms,
            sig,
            self.types,
            schedule_step_idx=schedule_step_idx,
            burn_in_step_idx=state.step_idx,
            burn_in_steps=self.cfg.rewards.burn_in_steps,
            reward_registry=self.reward_registry,
        )

    def _compute_global_reward(self, state, schedule_step_idx: Optional[jnp.ndarray] = None):
        if not self._has_global_reward_terms:
            return jnp.asarray(0.0, dtype=jnp.float32)
        sig = self._build_reward_signals(state)
        reward, _ = compose_global_reward(
            self.cfg.rewards.terms,
            sig,
            self.types,
            self.agents,
            schedule_step_idx=schedule_step_idx,
            burn_in_step_idx=state.step_idx,
            burn_in_steps=self.cfg.rewards.burn_in_steps,
            reward_registry=self.reward_registry,
        )
        return reward

    def _compute_reward_streams(self, state, schedule_step_idx: Optional[jnp.ndarray] = None):
        """Expose packed reward streams through the legacy agent dictionaries."""
        rewards, term_rewards, reward_global, global_term_rewards = (
            self._compute_reward_stream_packs(
                state,
                schedule_step_idx=schedule_step_idx,
            )
        )
        rewards, term_rewards = reward_packs_to_agent_dicts(
            self.cfg.rewards.terms,
            self._agent_names_by_type,
            self.types,
            self.agents,
            rewards,
            term_rewards,
            reward_registry=self.reward_registry,
        )
        return rewards, term_rewards, reward_global, global_term_rewards

    def _compute_reward_stream_packs(
        self,
        state,
        schedule_step_idx: Optional[jnp.ndarray] = None,
    ):
        """Return packed individual rewards and the scalar global stream."""
        sig = self._build_reward_signals(state)
        rewards, term_rewards = compose_reward_packs(
            self.cfg.rewards.terms,
            sig,
            self.types,
            schedule_step_idx=schedule_step_idx,
            burn_in_step_idx=state.step_idx,
            burn_in_steps=self.cfg.rewards.burn_in_steps,
            reward_registry=self.reward_registry,
        )
        if not self._has_global_reward_terms:
            return rewards, term_rewards, jnp.asarray(0.0, dtype=jnp.float32), {}
        reward_global, global_term_rewards = compose_global_reward(
            self.cfg.rewards.terms,
            sig,
            self.types,
            self.agents,
            schedule_step_idx=schedule_step_idx,
            burn_in_step_idx=state.step_idx,
            burn_in_steps=self.cfg.rewards.burn_in_steps,
            reward_registry=self.reward_registry,
        )
        return rewards, term_rewards, reward_global, global_term_rewards
