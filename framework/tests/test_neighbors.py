# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp

from biomarl.envs.core.neighbors import (
    build_neighbor_geometry,
    build_neighbor_list_cache,
    neighbors_within,
)


def _sample_positions():
    return jnp.array(
        [
            [0.0, 0.0],
            [0.4, 0.0],
            [2.0, 0.0],
        ],
        dtype=jnp.float32,
    )


def test_neighbors_within_cache_matches_dense():
    pos = _sample_positions()
    size = (3.0, 3.0)
    cache = build_neighbor_list_cache(3, 2, size, radius=1.0, neighbor_limit=2)

    idx_cache, mask_cache = neighbors_within(pos, 1.0, size, "wrap", 2, cache=cache)
    idx_dense, mask_dense = neighbors_within(pos, 1.0, size, "wrap", 2, cache=None)

    assert jnp.array_equal(mask_cache, mask_dense)
    assert jnp.array_equal(idx_cache, idx_dense)


def test_neighbors_within_cache_matches_dense_for_clamp_boundary():
    pos = jnp.array(
        [
            [0.1, 0.0],
            [2.9, 0.0],
            [1.5, 0.0],
        ],
        dtype=jnp.float32,
    )
    size = (3.0, 3.0)
    cache = build_neighbor_list_cache(3, 2, size, radius=0.4, neighbor_limit=2)

    idx_cache, mask_cache = neighbors_within(pos, 0.4, size, "clamp", 2, cache=cache)
    idx_dense, mask_dense = neighbors_within(pos, 0.4, size, "clamp", 2, cache=None)

    assert jnp.array_equal(mask_cache, mask_dense)
    assert jnp.array_equal(idx_cache, idx_dense)
    assert not bool(mask_cache[0, 0])


def test_neighbors_within_cache_respects_alive_mask_and_jits():
    pos = _sample_positions()
    size = (3.0, 3.0)
    alive = jnp.array([True, False, True])
    cache = build_neighbor_list_cache(3, 2, size, radius=1.0, neighbor_limit=2)

    jit_fn = jax.jit(
        lambda p, a: neighbors_within(
            p, 1.0, size, "wrap", 2, alive=a, cache=cache
        )
    )
    idx, mask = jit_fn(pos, alive)

    expected_idx = jnp.array([[2, 0], [0, 0], [0, 0]], dtype=jnp.int32)
    expected_mask = jnp.array(
        [[True, False], [False, False], [True, False]], dtype=bool
    )

    assert jnp.array_equal(mask, expected_mask)
    assert jnp.array_equal(idx, expected_idx)


def test_small_cluster_uses_exact_dense_geometry_without_buffer_overflow():
    n_agents = 64
    idx = jnp.arange(n_agents, dtype=jnp.float32)
    pos = jnp.stack(
        [32.0 + jnp.floor(idx / 8.0) * 0.75, 32.0 + (idx % 8.0) * 0.75],
        axis=1,
    )
    alive = jnp.ones((n_agents,), dtype=jnp.bool_)
    radii = jnp.full((n_agents,), 0.5, dtype=jnp.float32)
    cache = build_neighbor_list_cache(
        n_agents,
        2,
        (64.0, 64.0),
        radius=2.0,
        neighbor_limit=n_agents,
    )

    geometry = jax.jit(
        lambda p: build_neighbor_geometry(
            p,
            alive,
            radii,
            1.0,
            cache,
            include_weight=True,
            include_direction=True,
            include_overlap=True,
        )
    )(pos)

    disp = pos[None, :, :] - pos[:, None, :]
    d2 = jnp.sum(disp * disp, axis=-1)
    expected_mask = (d2 > 0.0) & (d2 <= 4.0)

    assert cache.use_dense is True
    assert geometry.idx.shape == (n_agents, n_agents)
    assert not bool(geometry.did_buffer_overflow)
    assert jnp.array_equal(geometry.mask, expected_mask)


def test_fp32_cell_radius_preserves_near_threshold_neighbor_membership():
    pos = jnp.asarray([[0.0, 0.0], [0.8999, 0.0]], dtype=jnp.float32)
    alive = jnp.ones((2,), dtype=jnp.bool_)
    radii = jnp.full((2,), 0.4, dtype=jnp.float32)
    cache = build_neighbor_list_cache(
        2,
        2,
        (10.0, 10.0),
        radius=0.9,
        neighbor_limit=2,
    )

    geometry = build_neighbor_geometry(
        pos,
        alive,
        radii,
        0.1,
        cache,
        include_weight=True,
        include_direction=True,
        include_overlap=True,
    )

    assert bool(geometry.mask[0, 1])
    assert bool(geometry.mask[1, 0])
    assert geometry.d.dtype == jnp.float32
    assert geometry.weight.dtype == jnp.float32


def test_dense_geometry_cutoff_covers_128_agents():
    cache = build_neighbor_list_cache(
        128,
        2,
        (64.0, 64.0),
        radius=2.0,
        neighbor_limit=128,
    )

    assert cache.use_dense is True
    assert cache.max_neighbors == 128


def test_medium_cluster_fits_default_cell_buffer_without_overflow():
    n_agents = 256
    idx = jnp.arange(n_agents, dtype=jnp.float32)
    cols = 12
    pos = jnp.stack(
        [32.0 + jnp.floor(idx / cols) * 0.75, 32.0 + (idx % cols) * 0.75],
        axis=1,
    )
    cache = build_neighbor_list_cache(
        n_agents,
        2,
        (64.0, 64.0),
        radius=2.0,
        neighbor_limit=n_agents,
    )
    geometry = jax.jit(
        lambda p: build_neighbor_geometry(
            p,
            jnp.ones((n_agents,), dtype=jnp.bool_),
            jnp.full((n_agents,), 0.5, dtype=jnp.float32),
            1.0,
            cache,
            include_weight=False,
            include_direction=False,
            include_overlap=False,
        )
    )(pos)

    assert cache.use_dense is False
    assert cache.cell_capacity == 9
    assert not bool(geometry.did_buffer_overflow)


def test_large_dense_world_uses_bins_when_candidate_rows_are_smaller():
    cache = build_neighbor_list_cache(
        256,
        2,
        (64.0, 64.0),
        radius=2.0,
        neighbor_limit=256,
    )

    assert cache.use_dense is False
    assert cache.candidate_limit < cache.max_agents


def test_small_world_uses_exact_dense_geometry_when_bins_are_wider():
    n_agents = 120
    cache = build_neighbor_list_cache(
        n_agents,
        2,
        (2.5, 2.5),
        radius=0.55,
        neighbor_limit=n_agents,
    )

    assert cache.candidate_limit > cache.max_agents
    assert cache.use_dense is True
    assert cache.max_neighbors == n_agents


def test_dense_and_cell_geometry_match_neighbor_aggregates_without_overflow():
    n_agents = 256
    side = 16
    index = jnp.arange(n_agents, dtype=jnp.float32)
    pos = jnp.stack(
        [
            16.0 + jnp.floor(index / side) * 1.5,
            16.0 + jnp.mod(index, side) * 1.5,
        ],
        axis=1,
    )
    alive = jnp.mod(jnp.arange(n_agents), 11) != 0
    radii = jnp.full((n_agents,), 0.5, dtype=jnp.float32)
    dense_cache = build_neighbor_list_cache(
        n_agents,
        2,
        (64.0, 64.0),
        radius=2.0,
        neighbor_limit=n_agents,
        dense_threshold=n_agents,
    )
    cell_cache = build_neighbor_list_cache(
        n_agents,
        2,
        (64.0, 64.0),
        radius=2.0,
        neighbor_limit=n_agents,
        dense_threshold=0,
    )

    build = lambda cache: build_neighbor_geometry(
        pos,
        alive,
        radii,
        1.0,
        cache,
        include_weight=True,
        include_direction=True,
        include_overlap=True,
    )
    dense = build(dense_cache)
    cell = build(cell_cache)

    cell_weight = jnp.zeros((n_agents, n_agents), dtype=pos.dtype)
    cell_overlap = jnp.zeros((n_agents, n_agents), dtype=pos.dtype)
    row = jnp.arange(n_agents, dtype=jnp.int32)[:, None]
    cell_weight = cell_weight.at[row, cell.idx].add(
        jnp.where(cell.mask, cell.weight, 0.0)
    )
    cell_overlap = cell_overlap.at[row, cell.idx].add(
        jnp.where(cell.mask, cell.overlap, 0.0)
    )
    dense_weight = jnp.where(dense.mask, dense.weight, 0.0)
    dense_overlap = jnp.where(dense.mask, dense.overlap, 0.0)

    assert dense_cache.use_dense is True
    assert cell_cache.use_dense is False
    assert cell_cache.candidate_limit < n_agents
    assert not bool(cell.did_buffer_overflow)
    assert jnp.allclose(cell_weight, dense_weight)
    assert jnp.allclose(cell_overlap, dense_overlap)
