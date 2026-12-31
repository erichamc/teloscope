#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure the cost and semantic impact of capping observation neighbors.

Mechanics always consumes the complete geometry.  The capped variant selects
the nearest K rows only for contact observations, matching the natural meaning
of a distinct observation limit without silently truncating physical forces.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from biomarl.envs.core.neighbors import build_neighbor_geometry, build_neighbor_list_cache


@dataclass(frozen=True)
class ConsumerLimitCase:
    name: str
    agents: int
    world_size: float
    cell_radius: float
    adhesion_pad: float
    observation_limit: int
    channels: int
    layout: str
    spacing: float = 1.0


CASES = {
    case.name: case
    for case in (
        ConsumerLimitCase("canonical_pairagg_uniform", 32, 4.0, 0.35, 0.3, 16, 8, "uniform"),
        ConsumerLimitCase("canonical_pairagg_cluster", 32, 4.0, 0.35, 0.3, 16, 8, "cluster", 0.5),
        ConsumerLimitCase("size_control_120_uniform", 120, 10.0, 0.25, 0.05, 24, 3, "uniform"),
        ConsumerLimitCase("compressed_120_uniform", 120, 2.5, 0.25, 0.05, 24, 3, "uniform"),
        ConsumerLimitCase("future_binned_256_uniform", 256, 64.0, 1.0, 1.0, 32, 8, "uniform"),
        ConsumerLimitCase("future_binned_512_packed", 512, 64.0, 1.0, 1.0, 32, 8, "cluster", 2.0),
        ConsumerLimitCase("future_binned_512_birth_overlap", 512, 64.0, 1.0, 1.0, 32, 8, "cluster", 1.0),
    )
}


def _positions(case: ConsumerLimitCase) -> jnp.ndarray:
    if case.layout == "uniform":
        return jax.random.uniform(
            jax.random.PRNGKey(20260709),
            (case.agents, 2),
            minval=0.0,
            maxval=case.world_size,
            dtype=jnp.float32,
        )
    cols = int(np.ceil(np.sqrt(case.agents)))
    rows = int(np.ceil(case.agents / cols))
    index = jnp.arange(case.agents, dtype=jnp.float32)
    y = jnp.floor(index / cols)
    x = jnp.mod(index, cols)
    y = y - 0.5 * float(rows - 1)
    x = x - 0.5 * float(cols - 1)
    center = 0.5 * case.world_size
    return jnp.mod(
        center + case.spacing * jnp.stack([y, x], axis=1),
        case.world_size,
    )


def _block(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        method = getattr(leaf, "block_until_ready", None)
        if method is not None:
            method()


def _mechanics_and_observations(
    pos: jnp.ndarray,
    values: jnp.ndarray,
    *,
    cache,
    radii: jnp.ndarray,
    adhesion_pad: float,
    observation_limit: int | None,
):
    geometry = build_neighbor_geometry(
        pos,
        jnp.ones((pos.shape[0],), dtype=jnp.bool_),
        radii,
        adhesion_pad,
        cache,
        include_weight=True,
        include_direction=True,
        include_overlap=True,
    )
    safe_d = jnp.maximum(geometry.d, jnp.asarray(1e-6, dtype=pos.dtype))
    unit = geometry.dx / safe_d[..., None]
    force = jnp.sum(
        jnp.where(
            geometry.mask[..., None],
            -geometry.overlap[..., None] * unit,
            0.0,
        ),
        axis=1,
    )

    idx = geometry.idx
    mask = geometry.mask
    weight = geometry.weight
    dx = geometry.dx
    d = geometry.d
    if observation_limit is not None and observation_limit < idx.shape[1]:
        k = int(observation_limit)
        score = jnp.where(mask, -d, -jnp.inf)
        scores, slots = lax.top_k(score, k)
        mask = scores > -jnp.inf
        idx = jnp.take_along_axis(idx, slots, axis=1)
        weight = jnp.take_along_axis(weight, slots, axis=1)
        d = jnp.take_along_axis(d, slots, axis=1)
        dx = jnp.take_along_axis(dx, slots[..., None], axis=1)

    gathered = values[idx]
    masked_weight = jnp.where(mask, weight, 0.0).astype(values.dtype)
    denominator = jnp.maximum(
        jnp.sum(masked_weight, axis=1, keepdims=True),
        jnp.asarray(1e-6, dtype=values.dtype),
    )
    exposure = jnp.sum(masked_weight[..., None] * gathered, axis=1) / denominator
    direction_channels = min(4, values.shape[1])
    obs_unit = dx / jnp.maximum(d[..., None], jnp.asarray(1e-6, dtype=pos.dtype))
    directional = jnp.sum(
        masked_weight[..., None, None]
        * gathered[..., :direction_channels, None]
        * obs_unit[..., None, :],
        axis=1,
    ) / denominator[..., None]
    counts = jnp.sum(mask, axis=1)
    return force, exposure, directional, counts, geometry.did_buffer_overflow


def _time_compiled(compiled, args, *, warmup: int, batches: int, iterations: int):
    for _ in range(warmup):
        result = compiled(*args)
    _block(result)
    samples = []
    for _ in range(batches):
        started = time.perf_counter()
        for _ in range(iterations):
            result = compiled(*args)
        _block(result)
        samples.append((time.perf_counter() - started) * 1_000.0 / iterations)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "std_ms": statistics.pstdev(samples),
        "samples_ms": samples,
    }


def benchmark_case(case: ConsumerLimitCase, args: argparse.Namespace) -> dict[str, Any]:
    pos = _positions(case)
    values = jax.random.uniform(
        jax.random.PRNGKey(17),
        (case.agents, case.channels),
        dtype=jnp.float32,
    )
    radii = jnp.full((case.agents,), case.cell_radius, dtype=jnp.float32)
    reach = 2.0 * case.cell_radius + case.adhesion_pad
    cache = build_neighbor_list_cache(
        case.agents,
        2,
        (case.world_size, case.world_size),
        reach,
        case.agents,
    )
    fn_full = jax.jit(
        lambda p, v: _mechanics_and_observations(
            p,
            v,
            cache=cache,
            radii=radii,
            adhesion_pad=case.adhesion_pad,
            observation_limit=None,
        )
    )
    fn_capped = jax.jit(
        lambda p, v: _mechanics_and_observations(
            p,
            v,
            cache=cache,
            radii=radii,
            adhesion_pad=case.adhesion_pad,
            observation_limit=case.observation_limit,
        )
    )

    compile_times = {}
    compiled = {}
    for name, fn in (("full", fn_full), ("observation_capped", fn_capped)):
        started = time.perf_counter()
        lowered = fn.lower(pos, values)
        lower_ms = (time.perf_counter() - started) * 1_000.0
        started = time.perf_counter()
        compiled[name] = lowered.compile()
        compile_ms = (time.perf_counter() - started) * 1_000.0
        compile_times[name] = {"lower_ms": lower_ms, "compile_ms": compile_ms}

    full_output = compiled["full"](pos, values)
    capped_output = compiled["observation_capped"](pos, values)
    _block((full_output, capped_output))
    full_counts = np.asarray(full_output[3])
    exposure_full = np.asarray(full_output[1])
    exposure_capped = np.asarray(capped_output[1])
    force_difference = float(
        np.max(np.abs(np.asarray(full_output[0]) - np.asarray(capped_output[0])))
    )
    exposure_error = np.abs(exposure_full - exposure_capped)

    timings = {
        name: _time_compiled(
            executable,
            (pos, values),
            warmup=args.warmup,
            batches=args.batches,
            iterations=args.iterations,
        )
        for name, executable in compiled.items()
    }
    return {
        "case": asdict(case),
        "geometry": {
            "use_dense": cache.use_dense,
            "cell_capacity": cache.cell_capacity,
            "candidate_limit": cache.candidate_limit,
            "geometry_width": cache.max_neighbors,
            "did_buffer_overflow": bool(np.asarray(full_output[4])),
        },
        "contact_counts": {
            "mean": float(np.mean(full_counts)),
            "max": int(np.max(full_counts)),
            "p95": float(np.percentile(full_counts, 95)),
            "fraction_over_observation_limit": float(
                np.mean(full_counts > case.observation_limit)
            ),
        },
        "semantic_difference": {
            "force_max_abs": force_difference,
            "exposure_mean_abs": float(np.mean(exposure_error)),
            "exposure_max_abs": float(np.max(exposure_error)),
        },
        "compile": compile_times,
        "timing": timings,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", default="all")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batches", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    names = list(CASES) if args.cases == "all" else args.cases.split(",")
    unknown = sorted(set(names) - set(CASES))
    if unknown:
        raise ValueError(f"Unknown cases: {unknown}")
    payload = {
        "jax_backend": jax.default_backend(),
        "devices": [device.device_kind for device in jax.devices()],
        "results": [],
    }
    for name in names:
        print(f"CONSUMER_LIMIT_START case={name}", flush=True)
        result = benchmark_case(CASES[name], args)
        payload["results"].append(result)
        full_ms = result["timing"]["full"]["median_ms"]
        capped_ms = result["timing"]["observation_capped"]["median_ms"]
        print(
            f"CONSUMER_LIMIT_DONE case={name} full_ms={full_ms:.6f} "
            f"capped_ms={capped_ms:.6f}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
