# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Localize the slope perturbation and interrupt the A relay in matched tissues."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

import domain_concentration_replay as replay


def simulator(env, artifact, candidate, condition):
    dims = env.type_static["Tissue"].action_dims
    order = replay.worker.RATE_ORDER
    release_start = sum(dims.get(name, 0) for name in order[:order.index("sec_release")])
    assert dims["sec_release"] == 3 and release_start == 10

    def simulate(seed):
        _, reset_key = jax.random.split(jax.random.PRNGKey(seed))
        _, initial = env.reset(reset_key)
        x = initial.pops["Tissue"].pos[:, 1]
        zone = jnp.clip(jnp.floor((x - 2) * .75).astype(int), 0, 2)

        def intervene(cell_type, obs, tf, rec, key, action, _):
            affected = {"mask_middle": zone == 1, "mask_right": zone == 2}.get(condition, True)
            mask = (obs[:, 15] < .1) & affected
            altered = obs.at[:, 13].set(jnp.where(mask, 0., obs[:, 13]))
            return action(altered, tf, rec, key)

        def post_actions(env, state, obs, actions, rng, time, _):
            packed = actions["Tissue"]
            # A is the first of the three A/B/C release channels.
            shut = (zone == 1) & (time >= 64) & (condition != "mask_sham")
            return {"Tissue": packed.at[:, release_start].set(jnp.where(shut, 0., packed[:, release_start]))}

        study = SimpleNamespace(measure=replay.measure, intervene=intervene)
        if condition in ("mask_block_middle_A", "mask_sham"):
            study.post_actions = post_actions
        sim, hooked, step = replay.worker.make_simulation(env, artifact, study, condition, candidate, 256, False)
        assert hooked and step == 1024
        return sim(seed)[0]
    return jax.jit(simulate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("neural", "symbolic"), required=True)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--conditions", nargs="+", choices=("native","mask_all","mask_middle","mask_right","mask_block_middle_A","mask_sham"), required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--worlds", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    artifact, env = replay.reference()
    if args.arm == "symbolic":
        import domains
        candidate = replay.worker.load_module(args.candidate, "candidate_domains") if args.candidate else domains
    else:
        candidate = None
    args.out.mkdir(parents=True, exist_ok=True)
    for condition in args.conditions:
        simulate = simulator(env, artifact, candidate, condition)
        for seed in range(args.start, args.start + args.worlds):
            raw = jax.device_get(simulate(seed))
            np.savez_compressed(args.out/f"{args.arm}-{condition}-{seed}.npz", **raw)
        print(args.arm, condition, flush=True)


if __name__ == "__main__":
    main()
