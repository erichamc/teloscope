#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from pathlib import Path

from biomarl.perf import (
    EnvBenchmarkConfig,
    TrainingBenchmarkConfig,
    run_performance_suite,
)


def _default_env_configs() -> list[EnvBenchmarkConfig]:
    combos: list[EnvBenchmarkConfig] = []
    seeds = 100
    agent_counts = (4, 8, 16, 32)
    type_counts = (1, 2, 4)
    for agents in agent_counts:
        for num_types in type_counts:
            combos.append(
                EnvBenchmarkConfig(
                    agents_per_type=agents,
                    num_types=num_types,
                    measure_steps=4,
                    warmup_steps=2,
                    seed=seeds,
                )
            )
            seeds += 1
    return combos


def _default_training_configs() -> list[TrainingBenchmarkConfig]:
    configs: list[TrainingBenchmarkConfig] = []
    seed = 200

    # Hidden-dimension sweep (policy parameters)
    configs.append(
        TrainingBenchmarkConfig(
            label="params",
            num_envs=2,
            steps=4,
            warmup_steps=1,
            agents_per_type=16,
            num_types=2,
            policy_hidden_dim=4,
            policy_hidden_dim_sweep=(4, 8, 16, 32, 64, 128),
            horizon=16,
            minibatch_size=32,
            epochs=1,
            seed=seed,
        )
    )
    seed += 1

    # Environment count sweep (hold other settings constant)
    for num_envs in (1, 2, 4):
        configs.append(
            TrainingBenchmarkConfig(
                label="envs",
                num_envs=num_envs,
                steps=4,
                warmup_steps=1,
                agents_per_type=16,
                num_types=2,
                policy_hidden_dim=32,
                horizon=16,
                minibatch_size=32,
                epochs=1,
                seed=seed,
            )
        )
        seed += 1

    # Total agents sweep (vary number of types)
    for num_types in (1, 2, 4):
        configs.append(
            TrainingBenchmarkConfig(
                label="agents_total",
                num_envs=2,
                steps=4,
                warmup_steps=1,
                agents_per_type=16,
                num_types=num_types,
                policy_hidden_dim=32,
                horizon=16,
                minibatch_size=32,
                epochs=1,
                seed=seed,
            )
        )
        seed += 1

    # Agents per type sweep
    for agents in (8, 16, 32):
        configs.append(
            TrainingBenchmarkConfig(
                label="agents_per_type",
                num_envs=2,
                steps=4,
                warmup_steps=1,
                agents_per_type=agents,
                num_types=2,
                policy_hidden_dim=32,
                horizon=16,
                minibatch_size=32,
                epochs=1,
                seed=seed,
            )
        )
        seed += 1

    return configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BioMARL performance benchmarks")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Directory to store benchmark artifacts (defaults to .perf_runs)",
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Optional explicit timestamp label for the run directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env_cfgs = _default_env_configs()
    train_cfgs = _default_training_configs()

    result = run_performance_suite(
        env_cfgs,
        train_cfgs,
        output_root=args.output_root,
        timestamp=args.timestamp,
    )

    output_dir = Path(result["output_dir"])
    print(f"Benchmark artifacts written to: {output_dir}")
    scaling = result.get("scaling", {})
    if scaling:
        if "env" in scaling:
            coeffs = scaling["env"].get("coefficients", [])
            print(f"Env step scaling coefficients: {coeffs}")
        if "training" in scaling:
            coeffs = scaling["training"].get("coefficients", [])
            print(f"Training scaling coefficients: {coeffs}")


if __name__ == "__main__":
    main()
