# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Score a policy on the survey's matched worlds: the task score and every biological endpoint.

    uv run --locked --group paper python pages/tools/score.py synchronized_oscillation --out <dir>

writes <out>/<arm>.csv with one row per world (seed, score and the endpoints of the overview page) and
<out>/<arm>-<first seed>.npz with the hourly series of the first world. The symbolic arm is the policy named in
refined_replays.json, or --policy FILE. --arm neural scores the trained policy. Seeds 67201 to 67224 are the
survey's worlds.
"""
import argparse
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sim


def run(args):
    import jax
    import numpy as np
    endpoints = sim.module("page_endpoints", HERE / "endpoints.py")
    loaded = sim.load(args.case, args.policy)
    horizon = int(loaded.artifact.training_config.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    simulate = loaded.simulation.make_simulation(loaded.env, loaded.artifact, endpoints.study(args.case), "native",
                                                 None if args.arm == "neural" else loaded.symbolic, horizon)
    rows = []
    for seed in range(args.start, args.start + args.worlds):
        series = {k: np.asarray(v) for k, v in jax.device_get(simulate(seed)).items()}
        assert all(len(v) == horizon and np.isfinite(v).all() for v in series.values()), "Invalid hourly series"
        rows.append(dict(seed=seed, score=endpoints.objective(args.case, series), **endpoints.outcomes(args.case, series)))
        if seed == args.start:
            sim.save(args.out / f"{args.arm}-{seed}.npz", **series)
        print(sim.RUNS[args.case][0], args.arm, seed, f"{rows[-1]['score']:.4f}", flush=True)
    with (args.out / f"{args.arm}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("mean score", float(np.mean([r["score"] for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", type=sim.case_number, help="A task's name or number")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--arm", choices=("neural", "symbolic"), default="symbolic")
    parser.add_argument("--start", type=int, default=67201)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.worker:
        sys.exit(sim.start(args.case, __file__, sys.argv[1:]))
    run(args)


if __name__ == "__main__":
    main()
