# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Phase transplant for Synchronized oscillation: set the two halves of the sheet four hours apart and follow their lag.

    python pages/analysis/run_105.py --arm neural symbolic --seeds 33321 33322 33323 33324 --out <raw>
    python pages/analysis/run_105.py --arm neural symbolic --seeds 33321 33322 33323 33324 --wall --out <raw>

At hour 72 the two halves of each recipient sheet receive the extracellular fields and the stores of hours
64 and 68 of one archived episode of the trained policy (the audit's transplant, resolution/105, with the
observation cache rebuilt). Each world is run with both assignments of the two donor hours. --wall reflects D at
the midline, which leaves diffusion and decay within each half unchanged. One seam per process, because
the audit module patches the field solver when it is imported. pages/tools/sim.py cannot do this: it keeps
the medium fixed. Writes <out>/<arm>-transplant_<shared|blocked>_<forward|reversed>-<seed>.npz with the
hourly A release of each half ("half0", "half1") and of the sheet. --policy FILE runs a candidate symbolic
policy in place of the registered one.
"""
import argparse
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
    import jax.numpy as jnp
    import numpy as np
    sim = tool()
    sys.path.insert(0, str(sim.GUIDE))
    from run_trials import module
    loaded = sim.load("105", args.policy)
    # The audit module reads the seam from the command line when it is imported.
    argv, sys.argv = sys.argv, [sys.argv[0], "--conditions", "split4_" + ("Dwall" if args.wall else "open")]
    transplant = module("phase_transplant", sim.AUDIT / "resolution/105/confirmation.py")
    sys.argv = argv
    with np.load(transplant.phase.TRACE) as z:
        transplant.phase.SNAPSHOTS = {name: jnp.asarray(z[key][[64, 68]]) for name, key in
                                      (("positions", "populations/A/pos"), ("surface", "biochem/A/surf"),
                                       ("stored", "biochem/A/sec"), ("fields", "fields"))}

    def measure(env, state, nxt, obs, actions):
        first = state.pops["A"].pos[:, 0] < 5.
        q = nxt.field_efflux["A"][:, 0]
        return {"efflux_A": q.mean(), "half0": jnp.mean(q, where=first), "half1": jnp.mean(q, where=~first),
                "sensed_D": obs["A"][:, 15].mean()}

    hooks = SimpleNamespace(transform=transplant.transform, measure=measure)
    horizon = int(loaded.artifact.training_config.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    seam = "blocked" if args.wall else "shared"
    for arm in args.arm:
        candidate = None if arm == "neural" else loaded.symbolic
        for order, condition in (("forward", "split4_open"), ("reversed", "reversed4_open")):
            simulate, _, _ = loaded.worker.make_simulation(loaded.env, loaded.artifact, hooks, condition, candidate,
                                                           horizon, False)
            for seed in args.seeds:
                raw, _ = jax.device_get(simulate(seed))
                np.savez_compressed(args.out / f"{arm}-transplant_{seam}_{order}-{seed}.npz",
                                    **{k: np.asarray(v) for k, v in raw.items()})
                print("105", arm, seam, order, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", nargs="+", choices=("neural", "symbolic"), default=["neural", "symbolic"])
    parser.add_argument("--policy", type=Path, help="A candidate symbolic policy file, used for the symbolic arm")
    parser.add_argument("--wall", action="store_true", help="Reflect D at the midline")
    parser.add_argument("--seeds", nargs="+", type=int, default=[33321, 33322, 33323, 33324])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
        return
    rt = tool().runtime("105")
    env = dict(os.environ, PYTHONPATH=rt["pythonpath"], PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1",
               JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    argv = [str(Path(a).resolve()) if flag in ("--out", "--policy") else a
            for flag, a in zip([None, *sys.argv[1:]], sys.argv[1:])]
    os.execve(rt["python"], [rt["python"], str(Path(__file__).resolve()), *argv, "--worker"], env)


if __name__ == "__main__":
    main()
