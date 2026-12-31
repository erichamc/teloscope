# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay Traveling waves with the diffusion of D changed (pages/tools/sim.py keeps the medium fixed).

    python pages/analysis/run_traveling_waves.py --arm neural symbolic --diffusion-D 0.05 0.1 0.3 0.4 --seeds 67201 67202

writes <out>/<arm>-diffD_<value>-<seed>.npz with the series of study_traveling_waves.measure. The policies, the cell
layout and every other coefficient are those of the task. --policy FILE runs another symbolic policy, as in
pages/tools/sim.py.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import sim


def run(args):
    import jax
    import numpy as np
    loaded = sim.load("108", args.policy)
    artifact, experiment = loaded.artifact, loaded.artifact.experiment_config
    hooks = SimpleNamespace(measure=sim.module("page_study", HERE / "study_traveling_waves.py").measure)
    horizon = int(artifact.training_config.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    for value in args.diffusion_D:
        fields = dict(experiment.world.fields)
        fields["secD"] = replace(fields["secD"], diffusion=float(value))
        env = loaded.simulation.environment(artifact, replace(experiment, world=replace(experiment.world, fields=fields)))
        for arm in args.arm:
            paths = {seed: args.out / f"{arm}-diffD_{value:g}-{seed}.npz" for seed in args.seeds}
            paths = {seed: path for seed, path in paths.items() if not path.is_file()}
            if not paths:
                continue
            simulate = loaded.simulation.make_simulation(env, artifact, hooks, "native",
                                                         None if arm == "neural" else loaded.symbolic, horizon)
            for seed, path in paths.items():
                sim.save(path, **{k: np.asarray(v) for k, v in jax.device_get(simulate(seed)).items()})
                print("traveling_waves", arm, f"diffD_{value:g}", seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", nargs="+", choices=("neural", "symbolic"), default=["neural", "symbolic"])
    parser.add_argument("--diffusion-D", nargs="+", type=float, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[67201])
    parser.add_argument("--policy", type=Path, help="Another symbolic policy file, used for the symbolic arm")
    parser.add_argument("--out", type=Path, default=sim.REPLAYS / "108")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
    else:
        sys.exit(sim.start("108", __file__, sys.argv[1:]))


if __name__ == "__main__":
    main()
