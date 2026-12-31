#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Run synchronized MAPPO global-credit estimator benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from biomarl.perf.global_credit import (
    GLOBAL_CREDIT_LIFECYCLES,
    GlobalCreditBenchmarkConfig,
    GlobalCreditTrainingBenchmarkConfig,
    benchmark_global_credit_estimators,
    benchmark_global_credit_training,
)


def _parse_csv_ints(value: str):
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def _write_result(result, output: str | None):
    payload = json.dumps(result, indent=2, sort_keys=True)
    if output is None:
        print(payload)
        return
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(payload + "\n", encoding="utf-8")
    print(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    micro = subparsers.add_parser("micro")
    micro.add_argument("--time-steps", type=int, required=True)
    micro.add_argument("--num-envs", type=int, required=True)
    micro.add_argument("--slots", type=int, required=True)
    micro.add_argument(
        "--lifecycle", choices=sorted(GLOBAL_CREDIT_LIFECYCLES), required=True
    )
    micro.add_argument("--warmup-calls", type=int, default=2)
    micro.add_argument("--measure-calls", type=int, default=7)
    micro.add_argument("--seed", type=int, default=0)
    micro.add_argument("--output")

    matrix = subparsers.add_parser("matrix")
    matrix.add_argument("--time-steps", default="128,256")
    matrix.add_argument("--num-envs", default="64,256")
    matrix.add_argument("--slots", default="24,64")
    matrix.add_argument(
        "--lifecycles",
        default="no_death,moderate_death,same_step_reuse",
    )
    matrix.add_argument("--warmup-calls", type=int, default=2)
    matrix.add_argument("--measure-calls", type=int, default=7)
    matrix.add_argument("--seed", type=int, default=0)
    matrix.add_argument("--output", required=True)

    trainer = subparsers.add_parser("trainer")
    trainer.add_argument("--horizon", type=int, default=32)
    trainer.add_argument("--num-envs", type=int, default=16)
    trainer.add_argument("--num-types", type=int, default=1)
    trainer.add_argument("--slots-per-type", type=int, default=8)
    trainer.add_argument("--hidden-dim", type=int, default=32)
    trainer.add_argument("--minibatch-size", type=int, default=1024)
    trainer.add_argument("--epochs", type=int, default=1)
    trainer.add_argument("--warmup-updates", type=int, default=2)
    trainer.add_argument("--measure-updates", type=int, default=7)
    trainer.add_argument("--seed", type=int, default=0)
    trainer.add_argument("--individual-gamma", type=float, default=0.95)
    trainer.add_argument("--global-gamma", type=float, default=0.95)
    trainer.add_argument("--lam", type=float, default=0.95)
    trainer.add_argument("--wg", type=float, default=0.5)
    trainer.add_argument(
        "--modes",
        default="env_shared,agent_conditioned,agent_life_gae",
    )
    trainer.add_argument(
        "--in-process",
        action="store_true",
        help=(
            "Run all modes in this process (faster but permits compile-cache "
            "order bias)."
        ),
    )
    trainer.add_argument("--output")
    args = parser.parse_args()

    if args.command == "micro":
        result = benchmark_global_credit_estimators(
            GlobalCreditBenchmarkConfig(
                time_steps=args.time_steps,
                num_envs=args.num_envs,
                slots=args.slots,
                lifecycle=args.lifecycle,
                warmup_calls=args.warmup_calls,
                measure_calls=args.measure_calls,
                seed=args.seed,
            )
        )
        _write_result(result, args.output)
        return

    if args.command == "trainer":
        modes = tuple(
            item.strip() for item in args.modes.split(",") if item.strip()
        )
        if len(modes) > 1 and not args.in_process:
            mode_results = []
            for mode in modes:
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "trainer",
                    "--horizon",
                    str(args.horizon),
                    "--num-envs",
                    str(args.num_envs),
                    "--num-types",
                    str(args.num_types),
                    "--slots-per-type",
                    str(args.slots_per_type),
                    "--hidden-dim",
                    str(args.hidden_dim),
                    "--minibatch-size",
                    str(args.minibatch_size),
                    "--epochs",
                    str(args.epochs),
                    "--warmup-updates",
                    str(args.warmup_updates),
                    "--measure-updates",
                    str(args.measure_updates),
                    "--seed",
                    str(args.seed),
                    "--individual-gamma",
                    str(args.individual_gamma),
                    "--global-gamma",
                    str(args.global_gamma),
                    "--lam",
                    str(args.lam),
                    "--wg",
                    str(args.wg),
                    "--modes",
                    mode,
                    "--in-process",
                ]
                completed = subprocess.run(
                    command,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                mode_results.append(json.loads(completed.stdout))
            combined_entries = [
                entry
                for result in mode_results
                for entry in result["results"]
            ]
            by_mode = {entry["mode"]: entry for entry in combined_entries}
            ratios = {}
            if "agent_conditioned" in by_mode and "agent_life_gae" in by_mode:
                conditioned = by_mode["agent_conditioned"]
                life = by_mode["agent_life_gae"]
                ratios = {
                    "life_over_agent_conditioned_steady_update": (
                        life["steady_update_median_s"]
                        / max(conditioned["steady_update_median_s"], 1e-12)
                    ),
                    "life_over_agent_conditioned_compile_plus_first": (
                        life["compile_plus_first_update_s"]
                        / max(conditioned["compile_plus_first_update_s"], 1e-12)
                    ),
                    "life_over_agent_conditioned_parameter_and_optimizer_bytes": (
                        life["parameter_and_optimizer_bytes"]
                        / max(conditioned["parameter_and_optimizer_bytes"], 1)
                    ),
                    "life_minus_agent_conditioned_global_reward_mean": (
                        life["measured_training_metrics"]["global_reward"][
                            "mean"
                        ]
                        - conditioned["measured_training_metrics"][
                            "global_reward"
                        ]["mean"]
                    ),
                    "life_minus_agent_conditioned_heldout_agent_mc_mse_mean": (
                        life["measured_training_metrics"][
                            "heldout_global_agent_mc_mse"
                        ]["mean"]
                        - conditioned["measured_training_metrics"][
                            "heldout_global_agent_mc_mse"
                        ]["mean"]
                    ),
                }
            combined = {
                "config": {
                    **mode_results[0]["config"],
                    "modes": list(modes),
                },
                "backend": mode_results[0]["backend"],
                "devices": mode_results[0]["devices"],
                "process_isolated_modes": True,
                "results": combined_entries,
                "ratios": ratios,
                "estimator_tensor_bytes_per_type": mode_results[0][
                    "estimator_tensor_bytes_per_type"
                ],
            }
            _write_result(combined, args.output)
            return
        result = benchmark_global_credit_training(
            GlobalCreditTrainingBenchmarkConfig(
                horizon=args.horizon,
                num_envs=args.num_envs,
                num_types=args.num_types,
                slots_per_type=args.slots_per_type,
                hidden_dim=args.hidden_dim,
                minibatch_size=args.minibatch_size,
                epochs=args.epochs,
                warmup_updates=args.warmup_updates,
                measure_updates=args.measure_updates,
                seed=args.seed,
                individual_gamma=args.individual_gamma,
                global_gamma=args.global_gamma,
                lam=args.lam,
                wG=args.wg,
                modes=modes,
            )
        )
        _write_result(result, args.output)
        return

    lifecycles = tuple(
        item.strip() for item in args.lifecycles.split(",") if item.strip()
    )
    results = []
    for time_steps in _parse_csv_ints(args.time_steps):
        for num_envs in _parse_csv_ints(args.num_envs):
            for slots in _parse_csv_ints(args.slots):
                for lifecycle in lifecycles:
                    results.append(
                        benchmark_global_credit_estimators(
                            GlobalCreditBenchmarkConfig(
                                time_steps=time_steps,
                                num_envs=num_envs,
                                slots=slots,
                                lifecycle=lifecycle,
                                warmup_calls=args.warmup_calls,
                                measure_calls=args.measure_calls,
                                seed=args.seed,
                            )
                        )
                    )
    _write_result({"results": results}, args.output)


if __name__ == "__main__":
    main()
