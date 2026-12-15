# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay Traveling waves with one field coefficient of the medium changed (pages/tools/sim.py keeps the medium fixed).

    python pages/analysis/run_108.py --arm neural symbolic --diffusion-D 0.05 0.1 0.3 0.4 --seeds 67201 67202 --out <raw>

writes <out>/<arm>-diffD_<value>-<seed>.npz with the series of study_traveling_waves.measure. The policies, the cell
layout and every other coefficient are those of the archived task. The same change was made in the audit
(resolution/108/transport.py) for the neural policy. --policy FILE runs a candidate symbolic policy in place
of the registered one, as in pages/tools/sim.py.
"""
import argparse
from dataclasses import replace
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def tool():
    spec = importlib.util.spec_from_file_location("page_sim", HERE.parent / "tools/sim.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    import jax
    import numpy as np
    sim = tool()
    sys.path.insert(0, str(sim.GUIDE))
    from run_trials import module
    loaded = sim.load("108", args.policy)
    study = module("page_study", HERE / "study_traveling_waves.py")
    hooks = SimpleNamespace(measure=study.measure)
    artifact = loaded.artifact
    extra = artifact.metadata["extra"]
    horizon = int(artifact.training_config.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    for value in args.diffusion_D:
        experiment = artifact.experiment_config
        fields = dict(experiment.world.fields)
        fields["secD"] = replace(fields["secD"], diffusion=float(value))
        env = loaded.worker.BioMAREnv(replace(experiment, world=replace(experiment.world, fields=fields)),
                                      policy_params=extra["policy"]["params"],
                                      resolved_biophysics=extra["biophysics"]["resolved"])
        for arm in args.arm:
            candidate = None if arm == "neural" else loaded.symbolic
            simulate, _, _ = loaded.worker.make_simulation(env, artifact, hooks, "native", candidate, horizon, False)
            for seed in args.seeds:
                raw, _ = jax.device_get(simulate(seed))
                np.savez_compressed(args.out / f"{arm}-diffD_{value:g}-{seed}.npz",
                                    **{k: np.asarray(v) for k, v in raw.items()})
                print("108", arm, f"diffD_{value:g}", seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", nargs="+", choices=("neural", "symbolic"), default=["neural", "symbolic"])
    parser.add_argument("--diffusion-D", nargs="+", type=float, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[67201])
    parser.add_argument("--policy", type=Path, help="A candidate symbolic policy file, used for the symbolic arm")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
        return
    rt = tool().runtime("108")
    env = dict(os.environ, PYTHONPATH=rt["pythonpath"], PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1",
               JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    argv = [str(Path(a).resolve()) if flag in ("--out", "--policy") else a for flag, a in zip([None, *sys.argv[1:]], sys.argv[1:])]
    os.execve(rt["python"], [rt["python"], str(Path(__file__).resolve()), *argv, "--worker"], env)


if __name__ == "__main__":
    main()
