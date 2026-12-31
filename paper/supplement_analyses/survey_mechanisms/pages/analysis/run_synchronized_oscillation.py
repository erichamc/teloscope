# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Phase transplant for Synchronized oscillation: set the two halves of the sheet four hours apart and follow their lag.

    python pages/analysis/run_synchronized_oscillation.py --arm neural symbolic --seeds 33321 33322 33323 33324
    python pages/analysis/run_synchronized_oscillation.py --arm neural symbolic --seeds 33321 33322 33323 33324 --wall

At hour 72 the two halves of each recipient sheet receive the extracellular fields, stores and surface markers of hours
64 and 68 of one recorded episode of the trained policy. A recipient cell takes them from the donor cell nearest to its
own position. Each world is run with both assignments of the two donor hours. --wall reflects D at the midline, which
leaves diffusion and decay within each half unchanged. pages/tools/sim.py cannot do this, because it keeps the medium
fixed. Writes <out>/<arm>-transplant_<shared|blocked>_<forward|reversed>-<seed>.npz with the hourly A release of each
half ("half0", "half1") and of the sheet. --policy FILE runs another symbolic policy.
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import sim

HOUR, DONORS = 72, [64, 68]


def reflect_D():
    """Reflect D at the midline: each half diffuses in a sheet made of itself and its mirror image."""
    import jax.numpy as jnp
    from biomarl.envs.adapter.marl_env import BioMAREnv
    whole = BioMAREnv._world_step_with_decay

    def halves(self, fields, dt):
        stepped, decay = whole(self, fields, dt)
        first, second = jnp.split(fields, 2, axis=1)
        first = whole(self, jnp.concatenate([first, first[:, ::-1]], axis=1), dt)[0][3, :first.shape[1]]
        second = whole(self, jnp.concatenate([second[:, ::-1], second], axis=1), dt)[0][3, second.shape[1]:]
        return stepped.at[3].set(jnp.concatenate([first, second], axis=0)), decay

    BioMAREnv._world_step_with_decay = halves


def run(args):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.envs.adapter.marl_env import _build_step_cache
    loaded = sim.load("105", args.policy)
    episode = sim.recorded_inputs(loaded)
    donor = {k: jnp.asarray(episode[k][DONORS]) for k in ("populations/A/pos", "biochem/A/surf", "biochem/A/sec", "fields")}
    if args.wall:
        reflect_D()

    def transform(env, state, time, condition):
        def transplant(s):
            pop = s.pops["A"]
            half = (pop.pos[:, 0] >= 5).astype(jnp.int32)
            rows = jnp.arange(s.fields.shape[1]) >= s.fields.shape[1]//2
            if condition == "reversed":
                half, rows = 1 - half, ~rows
            nearest = jnp.argmin(jnp.sum((donor["populations/A/pos"][half] - pop.pos[:, None])**2, axis=-1), axis=1)
            stores = pop.biochem.replace(surf=donor["biochem/A/surf"][half, nearest], sec=donor["biochem/A/sec"][half, nearest])
            fields = jnp.where(rows[None, :, None], donor["fields"][1], donor["fields"][0])
            s = s.replace(fields=fields, pops={**s.pops, "A": pop.replace(biochem=stores)}, cache=None)
            return s.replace(cache=_build_step_cache(env, s))

        return jax.lax.cond(time == HOUR, transplant, lambda s: s, state)

    def measure(env, state, nxt, obs, actions):
        first = state.pops["A"].pos[:, 0] < 5.
        q = nxt.field_efflux["A"][:, 0]
        return {"efflux_A": q.mean(), "half0": jnp.mean(q, where=first), "half1": jnp.mean(q, where=~first),
                "sensed_D": obs["A"][:, 15].mean()}

    hooks = SimpleNamespace(transform=transform, measure=measure)
    horizon = int(loaded.artifact.training_config.horizon)
    args.out.mkdir(parents=True, exist_ok=True)
    seam = "blocked" if args.wall else "shared"
    for arm in args.arm:
        for order in ("forward", "reversed"):
            paths = {seed: args.out / f"{arm}-transplant_{seam}_{order}-{seed}.npz" for seed in args.seeds}
            paths = {seed: path for seed, path in paths.items() if not path.is_file()}
            if not paths:
                continue
            simulate = loaded.simulation.make_simulation(loaded.env, loaded.artifact, hooks, order,
                                                         None if arm == "neural" else loaded.symbolic, horizon)
            for seed, path in paths.items():
                sim.save(path, **{k: np.asarray(v) for k, v in jax.device_get(simulate(seed)).items()})
                print("synchronized_oscillation", arm, seam, order, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", nargs="+", choices=("neural", "symbolic"), default=["neural", "symbolic"])
    parser.add_argument("--policy", type=Path, help="Another symbolic policy file, used for the symbolic arm")
    parser.add_argument("--wall", action="store_true", help="Reflect D at the midline")
    parser.add_argument("--seeds", nargs="+", type=int, default=[33321, 33322, 33323, 33324])
    parser.add_argument("--out", type=Path, default=sim.REPLAYS / "105")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        run(args)
    else:
        sys.exit(sim.start("105", __file__, sys.argv[1:]))


if __name__ == "__main__":
    main()
