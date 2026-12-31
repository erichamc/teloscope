#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Benchmark MAPPO agent-global critic input profiles on a matched task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from biomarl.perf.agent_critic import (
    AgentCriticBenchmarkConfig,
    benchmark_agent_critic_profiles,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--minibatch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--measure-updates", type=int, default=5)
    parser.add_argument("--microbenchmark-warmup", type=int, default=3)
    parser.add_argument("--microbenchmark-calls", type=int, default=20)
    parser.add_argument("--predictive-train-envs", type=int, default=4)
    parser.add_argument("--predictive-heldout-envs", type=int, default=4)
    parser.add_argument("--predictive-steps", type=int, default=200)
    parser.add_argument("--predictive-repeats", type=int, default=3)
    parser.add_argument("--predictive-learning-rate", type=float, default=3e-3)
    parser.add_argument("--predictive-gamma", type=float, default=0.99)
    parser.add_argument("--predictive-lam", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = AgentCriticBenchmarkConfig(
        horizon=args.horizon,
        num_envs=args.num_envs,
        slots=args.slots,
        hidden_dim=args.hidden_dim,
        minibatch_size=args.minibatch_size,
        epochs=args.epochs,
        warmup_updates=args.warmup_updates,
        measure_updates=args.measure_updates,
        microbenchmark_warmup=args.microbenchmark_warmup,
        microbenchmark_calls=args.microbenchmark_calls,
        predictive_train_envs=args.predictive_train_envs,
        predictive_heldout_envs=args.predictive_heldout_envs,
        predictive_steps=args.predictive_steps,
        predictive_repeats=args.predictive_repeats,
        predictive_learning_rate=args.predictive_learning_rate,
        predictive_gamma=args.predictive_gamma,
        predictive_lam=args.predictive_lam,
        seed=args.seed,
    )
    payload = benchmark_agent_critic_profiles(config)
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
