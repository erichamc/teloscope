#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Benchmark matched BioMAREnv cases from an isolated source snapshot.

The caller selects the source snapshot through ``PYTHONPATH``.  This makes the
script useful for same-node A/B measurements without installing either source
tree or modifying the canonical checkout on a compute cluster.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import biomarl
from biomarl.perf import marl_env_regression as regression


def _cases() -> dict[str, regression.MarlEnvRegressionCase]:
    Case = regression.MarlEnvRegressionCase
    return {
        "fixed_population_0d": Case(
            name="fixed_population_0d",
            num_types=2,
            max_agents_per_type=128,
            init_alive_per_type=128,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            contact_radius=0.0,
            neighbor_limit=128,
        ),
        "turnover_4x512_0d": Case(
            name="turnover_4x512_0d",
            num_types=4,
            max_agents_per_type=512,
            init_alive_per_type=256,
            death_prob=0.3,
            proliferation_prob=0.3,
            enable_differentiate=True,
            contact_radius=0.0,
            neighbor_limit=512,
        ),
        "surface_susceptibility_4x512_0d": Case(
            name="surface_susceptibility_4x512_0d",
            num_types=4,
            max_agents_per_type=512,
            init_alive_per_type=256,
            death_prob=0.3,
            proliferation_prob=0.3,
            enable_differentiate=True,
            surface_channels=4,
            enable_surface_susceptibility=True,
            contact_radius=1.0,
            neighbor_limit=512,
        ),
        "static_contact_2x32_2d": Case(
            name="static_contact_2x32_2d",
            num_types=2,
            max_agents_per_type=32,
            init_alive_per_type=32,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=2.0,
            neighbor_limit=64,
            world_dim=2,
            world_size=64.0,
            grid_size=64,
            enable_contact_observables=True,
            runtime_layout="clustered",
        ),
        "dynamic_contact_2x32_2d": Case(
            name="dynamic_contact_2x32_2d",
            num_types=2,
            max_agents_per_type=32,
            init_alive_per_type=32,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=2.0,
            neighbor_limit=64,
            world_dim=2,
            world_size=64.0,
            grid_size=64,
            enable_contact_observables=True,
            adhesion_pad=1.0,
            k_repulsion=1.0,
            k_adhesion=0.1,
            runtime_layout="clustered",
        ),
        "static_contact_2x64_2d": Case(
            name="static_contact_2x64_2d",
            num_types=2,
            max_agents_per_type=64,
            init_alive_per_type=64,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=2.0,
            neighbor_limit=128,
            world_dim=2,
            world_size=64.0,
            grid_size=64,
            enable_contact_observables=True,
            runtime_layout="clustered",
        ),
        "dynamic_contact_2x64_2d": Case(
            name="dynamic_contact_2x64_2d",
            num_types=2,
            max_agents_per_type=64,
            init_alive_per_type=64,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=2.0,
            neighbor_limit=128,
            world_dim=2,
            world_size=64.0,
            grid_size=64,
            enable_contact_observables=True,
            adhesion_pad=1.0,
            k_repulsion=1.0,
            k_adhesion=0.1,
            runtime_layout="clustered",
        ),
        "binned_sparse_1x120_2d": Case(
            name="binned_sparse_1x120_2d",
            num_types=1,
            max_agents_per_type=120,
            init_alive_per_type=120,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=0.5,
            neighbor_limit=24,
            world_dim=2,
            world_size=10.0,
            grid_size=10,
            enable_contact_observables=True,
            adhesion_pad=0.05,
            k_repulsion=0.3,
            k_adhesion=0.1,
            runtime_layout="separated",
        ),
        "adaptive_dense_1x120_2d": Case(
            name="adaptive_dense_1x120_2d",
            num_types=1,
            max_agents_per_type=120,
            init_alive_per_type=120,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=0.5,
            neighbor_limit=24,
            world_dim=2,
            world_size=2.5,
            grid_size=10,
            enable_contact_observables=True,
            adhesion_pad=0.05,
            k_repulsion=0.3,
            k_adhesion=0.1,
            runtime_layout="clustered",
        ),
        "adaptive_dense_1x256_2d": Case(
            name="adaptive_dense_1x256_2d",
            num_types=1,
            max_agents_per_type=256,
            init_alive_per_type=256,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=1,
            contact_radius=0.5,
            neighbor_limit=32,
            world_dim=2,
            world_size=2.5,
            grid_size=10,
            enable_contact_observables=True,
            adhesion_pad=0.05,
            k_repulsion=0.3,
            k_adhesion=0.1,
            runtime_layout="clustered",
        ),
        "binned_sparse_2x128_2d": Case(
            name="binned_sparse_2x128_2d",
            num_types=2,
            max_agents_per_type=128,
            init_alive_per_type=128,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=4,
            contact_radius=2.0,
            neighbor_limit=32,
            world_dim=2,
            world_size=64.0,
            grid_size=64,
            enable_contact_observables=True,
            adhesion_pad=1.0,
            k_repulsion=1.0,
            k_adhesion=0.1,
            runtime_layout="clustered",
        ),
        "binned_sparse_2x256_2d": Case(
            name="binned_sparse_2x256_2d",
            num_types=2,
            max_agents_per_type=256,
            init_alive_per_type=256,
            death_prob=0.0,
            proliferation_prob=0.0,
            enable_differentiate=False,
            surface_channels=4,
            contact_radius=2.0,
            neighbor_limit=32,
            world_dim=2,
            world_size=64.0,
            grid_size=64,
            enable_contact_observables=True,
            adhesion_pad=1.0,
            k_repulsion=1.0,
            k_adhesion=0.1,
            runtime_layout="clustered",
        ),
    }


def _block_tree(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if block is not None:
            block()


def _prepare(case: regression.MarlEnvRegressionCase):
    env = regression.build_marl_env_regression_env(case)
    _, state = env.reset(jax.random.PRNGKey(case.seed))
    state = regression._configure_runtime_state(env, state, case)
    state = env.rebuild_step_cache(state)
    actions = regression._benchmark_actions(env, case)
    _block_tree((state, actions))
    return env, state, actions


def _memory_value(memory: Any, name: str) -> int:
    value = getattr(memory, name, 0)
    return int(value or 0)


def _cost_value(cost: dict[str, Any], *names: str) -> float:
    for name in names:
        if name in cost:
            return float(cost[name])
    return 0.0


def _alive_count(state: Any) -> int:
    return int(sum(np.asarray(pop.alive).sum() for pop in state.pops.values()))


def _benchmark_case(
    case: regression.MarlEnvRegressionCase,
    *,
    warmup_steps: int,
    latency_steps: int,
    batches: int,
    steps_per_batch: int,
) -> dict[str, Any]:
    env, initial_state, actions = _prepare(case)
    trusted_step = getattr(env, "step_core_trusted", env.step_core)
    step_fn = jax.jit(lambda state, act: trusted_step(state, act))

    started = time.perf_counter()
    lowered = step_fn.lower(initial_state, actions)
    lower_time_ms = (time.perf_counter() - started) * 1_000.0
    started = time.perf_counter()
    compiled = lowered.compile()
    compile_time_ms = (time.perf_counter() - started) * 1_000.0

    state = initial_state
    for _ in range(warmup_steps):
        state = compiled(state, actions)
    _block_tree(state)

    latency_samples_ms: list[float] = []
    for _ in range(latency_steps):
        started = time.perf_counter()
        next_state = compiled(initial_state, actions)
        _block_tree(next_state)
        latency_samples_ms.append((time.perf_counter() - started) * 1_000.0)

    throughput_samples_ms: list[float] = []
    final_state = initial_state
    for _ in range(batches):
        state = initial_state
        started = time.perf_counter()
        for _ in range(steps_per_batch):
            state = compiled(state, actions)
        _block_tree(state)
        throughput_samples_ms.append(
            (time.perf_counter() - started) * 1_000.0 / steps_per_batch
        )
        final_state = state

    cost = compiled.cost_analysis()
    memory = compiled.memory_analysis()
    return {
        "case": asdict(case),
        "lower_time_ms": lower_time_ms,
        "compile_time_ms": compile_time_ms,
        "blocked_step_time_ms": {
            "mean": statistics.fmean(latency_samples_ms),
            "median": statistics.median(latency_samples_ms),
            "std": statistics.pstdev(latency_samples_ms),
            "samples": latency_samples_ms,
        },
        "batched_step_time_ms": {
            "mean": statistics.fmean(throughput_samples_ms),
            "median": statistics.median(throughput_samples_ms),
            "std": statistics.pstdev(throughput_samples_ms),
            "samples": throughput_samples_ms,
            "steps_per_batch": steps_per_batch,
        },
        "compiled_cost": {
            "flops": _cost_value(cost, "flops"),
            "bytes_accessed": _cost_value(cost, "bytes accessed"),
            "transcendentals": _cost_value(cost, "transcendentals"),
            "temp_size_in_bytes": _memory_value(memory, "temp_size_in_bytes"),
            "argument_size_in_bytes": _memory_value(memory, "argument_size_in_bytes"),
            "output_size_in_bytes": _memory_value(memory, "output_size_in_bytes"),
        },
        "initial_alive_agents": _alive_count(initial_state),
        "final_alive_agents": _alive_count(final_state),
        "final_step_idx": int(np.asarray(final_state.step_idx)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", default="all")
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--latency-steps", type=int, default=20)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--steps-per-batch", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    available = _cases()
    names = list(available) if args.cases == "all" else args.cases.split(",")
    unknown = sorted(set(names) - set(available))
    if unknown:
        raise ValueError(f"Unknown benchmark cases: {unknown}")

    payload = {
        "variant": args.variant,
        "biomarl_source": str(Path(biomarl.__file__).resolve()),
        "jax_version": jax.__version__,
        "jax_backend": jax.default_backend(),
        "devices": [
            {"platform": device.platform, "kind": device.device_kind, "id": device.id}
            for device in jax.devices()
        ],
        "settings": {
            "warmup_steps": args.warmup_steps,
            "latency_steps": args.latency_steps,
            "batches": args.batches,
            "steps_per_batch": args.steps_per_batch,
        },
        "results": [],
    }
    for name in names:
        print(f"BENCHMARK_START variant={args.variant} case={name}", flush=True)
        result = _benchmark_case(
            available[name],
            warmup_steps=args.warmup_steps,
            latency_steps=args.latency_steps,
            batches=args.batches,
            steps_per_batch=args.steps_per_batch,
        )
        payload["results"].append(result)
        print(
            "BENCHMARK_DONE "
            f"variant={args.variant} case={name} "
            f"compile_ms={result['compile_time_ms']:.3f} "
            f"step_ms={result['batched_step_time_ms']['median']:.6f}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"BENCHMARK_OUTPUT {args.output}", flush=True)


if __name__ == "__main__":
    main()
