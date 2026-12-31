# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple, Optional

import jax.lax as lax
import jax.numpy as jnp


class NeighborGeometry(NamedTuple):
    idx: jnp.ndarray
    mask: jnp.ndarray
    dx: Optional[jnp.ndarray]
    d: Optional[jnp.ndarray]
    overlap: Optional[jnp.ndarray]
    weight: Optional[jnp.ndarray]
    did_buffer_overflow: jnp.ndarray


@dataclass(frozen=True)
class NeighborListCache:
    """Static geometry metadata for JIT-safe dense or binned rebuilds."""

    max_agents: int
    size: jnp.ndarray
    radius: float
    radius_sq: float
    neighbor_limit: int
    cell_size: jnp.ndarray
    cells_per_side: jnp.ndarray
    bin_strides: jnp.ndarray
    cell_count: int
    cell_capacity: int
    stencil_offsets: jnp.ndarray
    candidate_limit: int
    wrap_stencil_unique: bool
    use_dense: bool

    @property
    def max_neighbors(self) -> int:
        return int(self.max_agents if self.use_dense else self.candidate_limit)


def _bin_strides(cells_per_side: jnp.ndarray) -> jnp.ndarray:
    dim = int(cells_per_side.shape[0])
    if dim == 1:
        return jnp.array([1], dtype=jnp.int32)
    strides = []
    running = 1
    for width in reversed(tuple(int(v) for v in cells_per_side.tolist()[1:])):
        running *= width
    for axis in range(dim):
        stride = 1
        for nxt in range(axis + 1, dim):
            stride *= int(cells_per_side[nxt])
        strides.append(stride)
    return jnp.asarray(strides, dtype=jnp.int32)


def _stencil_offsets(dim: int) -> jnp.ndarray:
    if dim <= 0:
        return jnp.zeros((0, 0), dtype=jnp.int32)
    if dim not in (1, 2):
        raise ValueError(f"Unsupported spatial dimension for geometry cache: {dim}")
    return jnp.asarray(tuple(product((-1, 0, 1), repeat=dim)), dtype=jnp.int32)


def build_neighbor_list_cache(
    max_agents: int,
    dim: int,
    size,
    radius: float,
    neighbor_limit: int,
    dtype=jnp.float32,
    occupancy_multiplier: float = 4.0,
    min_cell_capacity: int = 9,
    extra_capacity: int = 4,
    dense_threshold: int = 128,
) -> Optional[NeighborListCache]:
    """Precompute metadata for exact-dense or fixed-capacity binned geometry.

    Dense all-pairs geometry is exact through the empirically selected 128-agent
    accelerator cutoff.  It is also selected above that cutoff whenever a binned
    stencil row would be at least as wide as the dense row.  Only genuinely
    narrower large cases use uniform bins to bound the working set.
    """
    if max_agents == 0 or dim == 0 or radius <= 0.0:
        return None
    if dim not in (1, 2):
        raise ValueError(f"Unsupported spatial dimension for geometry cache: {dim}")
    size_arr = jnp.asarray(size[:dim], dtype=dtype)
    radius_f = float(radius)
    cells_per_side = jnp.maximum(
        jnp.floor(size_arr / jnp.asarray(radius_f, dtype=dtype)).astype(jnp.int32),
        1,
    )
    cell_size = size_arr / cells_per_side.astype(dtype)
    cell_count = int(jnp.prod(cells_per_side).item())
    mean_occupancy = float(max_agents) / max(1.0, float(cell_count))
    cell_capacity = max(
        int(math.ceil(mean_occupancy * float(occupancy_multiplier))) + int(extra_capacity),
        int(min_cell_capacity),
    )
    stencil = _stencil_offsets(dim)
    candidate_limit = int(stencil.shape[0]) * int(cell_capacity)
    use_dense = bool(
        max_agents <= int(dense_threshold)
        or candidate_limit >= int(max_agents)
    )
    return NeighborListCache(
        max_agents=int(max_agents),
        size=size_arr,
        radius=radius_f,
        radius_sq=float(radius_f * radius_f),
        neighbor_limit=int(neighbor_limit),
        cell_size=cell_size,
        cells_per_side=cells_per_side,
        bin_strides=_bin_strides(cells_per_side),
        cell_count=cell_count,
        cell_capacity=int(cell_capacity),
        stencil_offsets=stencil,
        candidate_limit=int(candidate_limit),
        wrap_stencil_unique=bool(jnp.all(cells_per_side >= 3).item()),
        use_dense=use_dense,
    )


def _wrap_displacement(disp: jnp.ndarray, size: jnp.ndarray) -> jnp.ndarray:
    return (disp + 0.5 * size) % size - 0.5 * size


def pairwise_dists(pos, size, boundary="wrap"):
    """Kept for backward compatibility; returns *true* distance."""
    d2 = pairwise_sq_dists(pos, size, boundary)
    return jnp.sqrt(d2)


def pairwise_sq_dists(pos, size, boundary="wrap"):
    n_agents, dim = pos.shape
    if dim == 0:
        return jnp.full((n_agents, n_agents), jnp.inf, dtype=pos.dtype)
    diffs = pos[:, None, :] - pos[None, :, :]
    if boundary == "wrap":
        size_arr = jnp.asarray(size[:dim], dtype=pos.dtype)
        diffs = _wrap_displacement(diffs, size_arr)
    return jnp.sum(diffs * diffs, axis=-1)


def _build_dense_neighbor_geometry(
    pos: jnp.ndarray,
    alive: jnp.ndarray,
    cell_radius: jnp.ndarray,
    adhesion_pad: float,
    cache: NeighborListCache,
    *,
    include_weight: bool,
    include_direction: bool,
    include_overlap: bool,
    eps: float,
    boundary: str,
) -> NeighborGeometry:
    """Build exact all-pairs geometry for small populations."""
    n_agents = pos.shape[0]
    alive_mask = alive.astype(jnp.bool_)
    if boundary == "wrap":
        query_pos = jnp.mod(pos, cache.size[None, :]).astype(pos.dtype)
    else:
        query_pos = jnp.clip(pos, 0.0, cache.size[None, :]).astype(pos.dtype)

    idx = jnp.broadcast_to(
        jnp.arange(n_agents, dtype=jnp.int32)[None, :],
        (n_agents, n_agents),
    )
    disp = query_pos[None, :, :] - query_pos[:, None, :]
    if boundary == "wrap":
        disp = _wrap_displacement(disp, cache.size)
    radius_sum = cell_radius[:, None] + cell_radius[None, :]
    reach = radius_sum + jnp.asarray(float(adhesion_pad), dtype=disp.dtype)
    self_idx = jnp.arange(n_agents, dtype=jnp.int32)[:, None]
    pair_valid = alive_mask[:, None] & alive_mask[None, :] & (idx != self_idx)
    full_geometry = include_weight and include_direction and include_overlap

    if full_geometry:
        d = jnp.linalg.norm(disp, axis=-1)
        in_range = pair_valid & (d <= reach)
    elif include_weight or include_direction or include_overlap:
        d2 = jnp.sum(disp * disp, axis=-1)
        in_range = pair_valid & (d2 <= reach * reach)
        d = jnp.sqrt(jnp.maximum(d2, jnp.asarray(0.0, dtype=d2.dtype)))
    else:
        d2 = jnp.sum(disp * disp, axis=-1)
        in_range = pair_valid & (d2 <= reach * reach)
        d = None

    if include_weight:
        safe_reach = jnp.maximum(reach, jnp.asarray(eps, dtype=disp.dtype))
        weight = jnp.where(in_range, jnp.maximum(0.0, 1.0 - d / safe_reach), 0.0)
    else:
        weight = None
    if include_overlap:
        overlap = jnp.where(pair_valid, jnp.maximum(radius_sum - d, 0.0), 0.0)
    else:
        overlap = None
    if include_direction:
        d_out = jnp.where(pair_valid, d, jnp.asarray(jnp.inf, dtype=d.dtype))
        dx_out = jnp.where(pair_valid[..., None], disp, 0.0)
    elif include_overlap:
        d_out = jnp.where(pair_valid, d, jnp.asarray(jnp.inf, dtype=d.dtype))
        dx_out = None
    else:
        d_out = None
        dx_out = None

    return NeighborGeometry(
        idx=idx,
        mask=in_range,
        dx=None if dx_out is None else dx_out.astype(pos.dtype),
        d=None if d_out is None else d_out.astype(pos.dtype),
        overlap=None if overlap is None else overlap.astype(pos.dtype),
        weight=None if weight is None else weight.astype(pos.dtype),
        did_buffer_overflow=jnp.asarray(False),
    )


def build_neighbor_geometry(
    pos: jnp.ndarray,
    alive: jnp.ndarray,
    cell_radius: jnp.ndarray,
    adhesion_pad: float,
    cache: Optional[NeighborListCache],
    *,
    include_weight: bool = True,
    include_direction: bool = True,
    include_overlap: bool = True,
    eps: float = 1e-6,
    boundary: str = "wrap",
) -> NeighborGeometry:
    """Build a single-step candidate geometry using a uniform-bin local stencil."""
    n_agents, dim = pos.shape
    if cache is None or dim == 0 or n_agents == 0:
        zeros_idx = jnp.zeros((n_agents, 0), dtype=jnp.int32)
        zeros_mask = jnp.zeros((n_agents, 0), dtype=jnp.bool_)
        zeros_dx = jnp.zeros((n_agents, 0, dim), dtype=pos.dtype)
        zeros_d = jnp.zeros((n_agents, 0), dtype=pos.dtype)
        return NeighborGeometry(
            idx=zeros_idx,
            mask=zeros_mask,
            dx=zeros_dx if include_direction else None,
            d=zeros_d if (include_direction or include_overlap) else None,
            overlap=zeros_d if include_overlap else None,
            weight=zeros_d if include_weight else None,
            did_buffer_overflow=jnp.asarray(False),
        )
    if cache.use_dense:
        return _build_dense_neighbor_geometry(
            pos,
            alive,
            cell_radius,
            adhesion_pad,
            cache,
            include_weight=include_weight,
            include_direction=include_direction,
            include_overlap=include_overlap,
            eps=eps,
            boundary=boundary,
        )

    alive_mask = alive.astype(jnp.bool_)
    if boundary == "wrap":
        query_pos = jnp.mod(pos, cache.size[None, :]).astype(pos.dtype)
    else:
        query_pos = jnp.clip(pos, 0.0, cache.size[None, :]).astype(pos.dtype)
    bin_coords = jnp.floor(query_pos / cache.cell_size[None, :]).astype(jnp.int32)
    bin_coords = jnp.minimum(bin_coords, cache.cells_per_side[None, :] - 1)
    flat_bin = jnp.sum(bin_coords * cache.bin_strides[None, :], axis=-1)
    sentinel_bin = jnp.asarray(cache.cell_count, dtype=jnp.int32)
    flat_bin_alive = jnp.where(alive_mask, flat_bin, sentinel_bin)

    order = jnp.argsort(flat_bin_alive, stable=True)
    sorted_bins = flat_bin_alive[order]
    valid_sorted = sorted_bins < cache.cell_count
    rel = jnp.arange(n_agents, dtype=jnp.int32)
    change = jnp.concatenate(
        [
            jnp.array([True], dtype=jnp.bool_),
            sorted_bins[1:] != sorted_bins[:-1],
        ],
        axis=0,
    )
    segment_start = lax.associative_scan(jnp.maximum, jnp.where(change, rel, 0))
    slot_sorted = rel - segment_start
    did_buffer_overflow = jnp.any(valid_sorted & (slot_sorted >= cache.cell_capacity))

    flat_buffer_size = cache.cell_count * cache.cell_capacity + 1
    sentinel_slot = jnp.asarray(flat_buffer_size - 1, dtype=jnp.int32)
    safe_bins = jnp.clip(sorted_bins, 0, max(cache.cell_count - 1, 0))
    safe_slot = jnp.clip(slot_sorted, 0, cache.cell_capacity - 1)
    flat_slot = safe_bins * cache.cell_capacity + safe_slot
    flat_slot = jnp.where(
        valid_sorted & (slot_sorted < cache.cell_capacity),
        flat_slot,
        sentinel_slot,
    )
    flat_ids = jnp.full((flat_buffer_size,), n_agents, dtype=jnp.int32)
    flat_ids = flat_ids.at[flat_slot].set(order, mode="drop")
    cell_ids = flat_ids[:-1].reshape((cache.cell_count, cache.cell_capacity))

    raw_stencil_coords = bin_coords[:, None, :] + cache.stencil_offsets[None, :, :]
    if boundary == "wrap":
        stencil_coords = raw_stencil_coords % cache.cells_per_side[None, None, :]
        stencil_valid = jnp.ones(raw_stencil_coords.shape[:2], dtype=jnp.bool_)
    else:
        stencil_valid = jnp.all(
            (raw_stencil_coords >= 0)
            & (raw_stencil_coords < cache.cells_per_side[None, None, :]),
            axis=-1,
        )
        stencil_coords = jnp.clip(
            raw_stencil_coords,
            0,
            cache.cells_per_side[None, None, :] - 1,
        )
    stencil_flat = jnp.sum(stencil_coords * cache.bin_strides[None, None, :], axis=-1)
    stencil_flat = jnp.where(stencil_valid, stencil_flat, sentinel_bin)
    wrap_can_repeat_bins = boundary == "wrap" and not cache.wrap_stencil_unique
    if wrap_can_repeat_bins:
        stencil_size = int(cache.stencil_offsets.shape[0])
        prior = jnp.tril(jnp.ones((stencil_size, stencil_size), dtype=jnp.bool_), k=-1)
        repeated = stencil_flat[:, :, None] == stencil_flat[:, None, :]
        keep_bins = ~jnp.any(repeated & prior[None, :, :], axis=-1)
        stencil_flat = jnp.where(keep_bins, stencil_flat, sentinel_bin)

    safe_stencil = jnp.clip(stencil_flat, 0, max(cache.cell_count - 1, 0))
    candidate_idx = cell_ids[safe_stencil]
    candidate_valid = (stencil_flat < cache.cell_count)[..., None] & (candidate_idx < n_agents)
    candidate_idx = candidate_idx.reshape((n_agents, cache.candidate_limit))
    candidate_valid = candidate_valid.reshape((n_agents, cache.candidate_limit))

    safe_idx = jnp.where(candidate_valid, candidate_idx, 0)
    neighbor_pos = query_pos[safe_idx]
    disp = neighbor_pos - query_pos[:, None, :]
    if boundary == "wrap":
        disp = _wrap_displacement(disp, cache.size)
    radius_j = cell_radius[safe_idx]
    radius_sum = cell_radius[:, None] + radius_j
    reach = radius_sum + jnp.asarray(float(adhesion_pad), dtype=disp.dtype)
    self_idx = jnp.arange(n_agents, dtype=jnp.int32)[:, None]
    pair_valid = candidate_valid & alive_mask[:, None] & alive_mask[safe_idx] & (safe_idx != self_idx)
    full_geometry = include_weight and include_direction and include_overlap

    if full_geometry:
        d = jnp.linalg.norm(disp, axis=-1)
        in_range = pair_valid & (d <= reach)
    elif include_weight or include_direction or include_overlap:
        d2 = jnp.sum(disp * disp, axis=-1)
        in_range = pair_valid & (d2 <= reach * reach)
        d = jnp.sqrt(jnp.maximum(d2, jnp.asarray(0.0, dtype=d2.dtype)))
    else:
        d2 = jnp.sum(disp * disp, axis=-1)
        in_range = pair_valid & (d2 <= reach * reach)
        d = None

    if include_weight:
        safe_reach = jnp.maximum(reach, jnp.asarray(eps, dtype=disp.dtype))
        weight = jnp.where(in_range, jnp.maximum(0.0, 1.0 - d / safe_reach), 0.0)
    else:
        weight = None

    if include_overlap:
        overlap = jnp.where(pair_valid, jnp.maximum(radius_sum - d, 0.0), 0.0)
    else:
        overlap = None

    if include_direction:
        d_out = jnp.where(pair_valid, d, jnp.asarray(jnp.inf, dtype=d.dtype))
        dx_out = jnp.where(pair_valid[..., None], disp, 0.0)
    elif include_overlap:
        d_out = jnp.where(pair_valid, d, jnp.asarray(jnp.inf, dtype=d.dtype))
        dx_out = None
    else:
        d_out = None
        dx_out = None

    return NeighborGeometry(
        idx=safe_idx.astype(jnp.int32),
        mask=in_range,
        dx=None if dx_out is None else dx_out.astype(pos.dtype),
        d=None if d_out is None else d_out.astype(pos.dtype),
        overlap=None if overlap is None else overlap.astype(pos.dtype),
        weight=None if weight is None else weight.astype(pos.dtype),
        did_buffer_overflow=did_buffer_overflow,
    )


def neighbors_within(
    pos,
    radius,
    size,
    boundary="wrap",
    neighbor_limit=64,
    alive=None,
    cache: Optional[NeighborListCache] = None,
):
    """Return (idx, mask) of up to K neighbors within `radius`, nearest first."""
    n_agents, dim = pos.shape
    if neighbor_limit <= 0 or n_agents == 0 or dim == 0 or radius <= 0:
        return (
            jnp.zeros((n_agents, 0), dtype=jnp.int32),
            jnp.zeros((n_agents, 0), dtype=bool),
        )

    if cache is not None:
        alive_mask = alive if alive is not None else jnp.ones((n_agents,), dtype=jnp.bool_)
        geometry = build_neighbor_geometry(
            pos,
            alive_mask,
            jnp.zeros((n_agents,), dtype=pos.dtype),
            float(radius),
            cache,
            boundary=boundary,
        )
        k = min(int(neighbor_limit), int(geometry.idx.shape[1]))
        if k == 0:
            return (
                jnp.zeros((n_agents, 0), dtype=jnp.int32),
                jnp.zeros((n_agents, 0), dtype=bool),
            )
        score = jnp.where(geometry.mask, -geometry.d, -jnp.inf)
        vals, idx_in_bucket = lax.top_k(score, k)
        sel_mask = vals > -jnp.inf
        idx_selected = jnp.take_along_axis(geometry.idx, idx_in_bucket, axis=1)
        idx_selected = jnp.where(sel_mask, idx_selected, 0)
        return idx_selected.astype(jnp.int32), sel_mask

    d2 = pairwise_sq_dists(pos, size, boundary)
    mask = (d2 > 0) & (d2 <= (radius * radius))
    if alive is not None:
        alive_mask = alive.astype(bool)
        mask = mask & alive_mask[:, None] & alive_mask[None, :]
    k = min(int(neighbor_limit), int(n_agents))
    score = jnp.where(mask, -d2, -jnp.inf)
    vals, idx = lax.top_k(score, k)
    sel_mask = vals > -jnp.inf
    idx = jnp.where(sel_mask, idx.astype(jnp.int32), 0)
    return idx, sel_mask
