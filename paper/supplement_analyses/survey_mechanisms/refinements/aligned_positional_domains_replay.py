# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Score a positional-domains policy as refinements/domain_concentration_replay.py scores domains.py.

    <runtime python> refinements/aligned_positional_domains_replay.py --arm symbolic --policy refinements/aligned_positional_domains.py \
        --start 67201 --worlds 24 --out <dir>
    <runtime python> refinements/aligned_positional_domains_replay.py --arm neural --start 79301 --worlds 12 --out <dir>

Run it with the interpreter named under "runtime" in the canonical selection record
(tasks/positional_domains/runs/).
It imports the registered replay for the checkpoint, the measurements and the interventions, so the hourly
series, the score and the two endpoints are computed exactly as for the registered policy. It writes

    <out>/<arm>-<condition>-<seed>.npz   the hourly series of every world (same keys as the registered replay)
    <out>/<arm>-<condition>.csv          one row per world: seed, score, and the two overview endpoints

The score is the mean hourly global reward over the 256-hour episode. The endpoints are those of
domain_evidence.py: the percentage of cells whose intended ligand is at least 0.5 and above the two others,
and the root-mean-square error of the three levels against the one-hot target, both over the final 128 h.
"""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import domain_concentration_replay as base

CORRECT = "Dominant intended concentration at or above 0.5 (%, final 128 h)"
ERROR = "Extracellular one-hot RMSE (field units, final 128 h)"


def load_policy(path):
    spec = importlib.util.spec_from_file_location("aligned_policy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=["neural", "symbolic"], default="symbolic")
    parser.add_argument("--policy", type=Path, help="Symbolic policy file. Default: the registered domains.py")
    parser.add_argument("--conditions", nargs="+", default=["native"])
    parser.add_argument("--start", type=int, default=67201)
    parser.add_argument("--worlds", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    artifact, env = base.reference()
    policy, digest = None, None
    if args.arm == "symbolic":
        path = (args.policy or HERE/"domains.py").resolve()
        policy, digest = load_policy(path), hashlib.sha256(path.read_bytes()).hexdigest()
    args.out.mkdir(exist_ok=True, parents=True)
    hooks = SimpleNamespace(measure=base.measure, intervene=base.intervene, transform=base.transform)
    for condition in args.conditions:
        simulate, hooked, step = base.worker.make_simulation(env, artifact, hooks, condition, policy, 256, False)
        assert hooked and step == 1024
        rows = []
        for seed in range(args.start, args.start + args.worlds):
            raw, _ = jax.device_get(simulate(seed))
            series = {k: np.asarray(v) for k, v in raw.items()}
            assert all(len(v) == 256 and np.isfinite(v).all() for v in series.values()), "Invalid hourly series"
            np.savez_compressed(args.out/f"{args.arm}-{condition}-{seed}.npz", **series)
            rows.append({"seed": seed, "score": float(series["global_reward"].mean(dtype=float)),
                         CORRECT: float(series["correct"][128:].mean(dtype=float)*100),
                         ERROR: float(np.sqrt(series["mse"][128:].mean(dtype=float)))})
            print(args.arm, condition, seed, f"{rows[-1]['score']:.4f}", flush=True)
        with (args.out/f"{args.arm}-{condition}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(args.arm, condition, "mean score", float(np.mean([r["score"] for r in rows])),
              "policy sha256", digest, flush=True)


if __name__ == "__main__":
    main()
