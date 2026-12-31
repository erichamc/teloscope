# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure and classify the growth response of each cell type in the 252 policies of the constraint screen.

    uv run --locked --group paper python paper/supplement_analyses/s_ratio/screen_growth_responses.py

Each policy is placed in four cultures held at 16 A and 16 B cells (division and death requests suppressed,
unaltered sensing) for 128 hours with its own signalling. The actor's division and death probabilities are then
evaluated for every living cell while the sensed signals are rescaled from that culture's own level. The maps
are saved in cache/ and the class of each response in screen/growth_response_classes.csv.

Net growth is the hourly probability of requesting division minus that of requesting death. The reading
examined for each type is the type's own ligand (one ligand per type), the only ligand (one shared ligand), or
whichever of the two shared ligands lowers growth most.

This program is run on its own and is not part of `paper/build.py --measure`. One policy takes about ten
seconds, so the 252 policies take about 40 minutes with one process. The maps in cache/ take about 100 MB, and
policies whose map is already there are not measured again. Name policies to limit the run to them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screen"
RAW = HERE / "cache" / "growth_responses"
sys.path.insert(0, str(HERE.parent / "fig3_seed14_no_endocytosis"))
from replay import hours_per_step, in_framework, prepare
from screen_assay import policies

LEVELS = np.linspace(0, 2, 201).astype(np.float32)
WIDE = np.concatenate([[0], np.logspace(-2, 2.5, 181)]).astype(np.float32)  # includes 100 fold
REPS = 4
THRESHOLD = 0.1  # minimum rise and fall in net growth for a biphasic call


def measure(path):
    import jax
    import jax.numpy as jnp
    from receiver import birth_death, construct_scan, initialize
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.train.mappo import configure_generic_policy_for_mappo, generic_policy_params_for_training

    artifact, env, sampled, samplers, _ = prepare(path, {"sensing": {"clean_evaluation": True}})
    assert hours_per_step(env.cfg) == 1 and env.cfg.world.dim == 0
    grid = [dict(N=32, A=16, B=16, x=.5, rep=k) for k in range(REPS)]
    states = initialize(env, grid)
    scan = construct_scan(artifact, env, sampled, samplers, grid)
    fixed = np.zeros((2, len(env.world_static.field_names)), np.float32)
    states, (_, _, counts) = scan(states, 0, 128, 0, fixed)
    assert np.all(np.asarray(counts) == 16)
    meta = artifact.metadata["extra"]["policy"]
    ctor = build_policy_ctor(kind=meta["kind"],
                             params=generic_policy_params_for_training(artifact.training_config, meta["params"]))
    observations = jax.vmap(env._observe_pack)(states)
    out = dict(levels=LEVELS, wide_levels=WIDE)
    for t in "AB":
        ts = env.type_static[t]
        features = list(ts.obs_spec)
        assert features in (["field:secA:mean"], ["field:secA:mean", "field:secB:mean"]) and not ts.has_policy_mutation
        policy = configure_generic_policy_for_mappo(ctor(env, t), artifact.training_config)
        params = {"params": artifact.params_by_type[t]}
        alive = np.asarray(states.pops[t].alive).astype(bool)
        obs = np.asarray(observations[t], np.float32)
        base = obs[np.arange(REPS), alive.argmax(1)]
        assert np.max(np.abs(np.where(alive[..., None], obs - base[:, None], 0))) <= 1e-5
        tf = jnp.asarray(states.pops[t].biochem.tf, jnp.float32)
        rec = jnp.asarray(states.pops[t].biochem.rec, jnp.float32)
        weight = jnp.asarray(alive / alive.sum(1, keepdims=True) / REPS, jnp.float32)
        if len(features) == 2:
            fold = np.stack(np.meshgrid(LEVELS, LEVELS), -1).reshape(-1, 2)  # row = second signal
        else:
            fold = LEVELS[:, None]

        @jax.jit
        def response(fold):
            def cell(b, tf, rec):
                return policy.apply(params, fold * b, jnp.broadcast_to(tf, (len(fold), tf.shape[-1])),
                                    jnp.broadcast_to(rec, (len(fold), rec.shape[-1])), method=birth_death)
            def culture(b, tf, rec, w):
                return jnp.einsum("c,cgk->gk", w, jax.vmap(lambda x, y: cell(b, x, y))(tf, rec))
            return jax.vmap(culture)(jnp.asarray(base), tf, rec, weight).sum(0)

        bd = np.asarray(response(jnp.asarray(fold)))
        native = np.asarray(policy.apply(params, jnp.asarray(obs.reshape(-1, len(features))),
                                         tf.reshape(-1, tf.shape[-1]), rec.reshape(-1, rec.shape[-1]),
                                         method=birth_death)).reshape(REPS, -1, 2)
        native = (native * np.asarray(weight)[..., None]).sum((0, 1))
        one = bd.reshape((201,) * len(features) + (2,))[(100,) * len(features)]
        np.testing.assert_allclose(one, native, atol=2e-5)
        out[f"bd_{t}"] = bd.reshape((201,) * len(features) + (2,)).astype(np.float32)
        out[f"base_{t}"] = base
        # One reading at a time over a wide range, the others at the culture's level.
        wide = np.ones((len(features), len(WIDE), len(features)), np.float32)
        for j in range(len(features)):
            wide[j, :, j] = WIDE
        out[f"wide_{t}"] = np.asarray(response(jnp.asarray(wide.reshape(-1, len(features))))).reshape(
            len(features), len(WIDE), 2)
        tfs = np.asarray(tf)[alive]
        out[f"tf_sd_{t}"] = tfs.std(0)
    return out


def replay(raw, names):
    raw.mkdir(parents=True, exist_ok=True)
    runs = policies()
    for policy in names:
        target = raw / f"{policy}.npz"
        if target.exists():
            continue
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **measure(runs[policy]))
        temporary.replace(target)
        print("done", policy, flush=True)


def shape(g):
    peak = int(np.argmax(g))
    rise, fall = g[peak] - g[0], g[peak] - g[peak:].min()
    if rise >= THRESHOLD and fall >= THRESHOLD:
        return "biphasic", peak
    return ("falling" if fall >= THRESHOLD else "rising" if rise >= THRESHOLD else "flat"), peak


def describe(raw, policy, cell):
    with np.load(raw / f"{policy}.npz") as d:
        wide, bd = d[f"wide_{cell}"], d[f"bd_{cell}"]
    net, grid = wide[..., 0] - wide[..., 1], bd[..., 0] - bd[..., 1]
    arch = policy.split("-")[1]
    if arch == "shared1":
        own = 0
    elif arch == "shared2":
        own = int(np.argmax(net[:, 0] - net[:, 141]))  # 141: 2 fold
    else:
        own = "AB".index(cell)
    kind, _ = shape(net[own])
    grows = max(grid.max(), net.max()) >= THRESHOLD
    if not grows:
        return "never divides"
    if kind == "biphasic":
        return "biphasic" if float(net[own, 0]) < THRESHOLD else "leaky biphasic"
    if kind == "falling":
        return "monotonic falling"
    return kind


def classify(raw, out, names):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "growth_response_classes.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["policy", "response"])
        for policy in sorted(names):
            for cell in "AB":
                writer.writerow([policy, describe(raw, policy, cell)])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policies", nargs="*", help="Policy names, as in the table (default: all 252).")
    parser.add_argument("--out", type=Path, default=SCREEN, help="Folder for growth_response_classes.csv.")
    parser.add_argument("--cache", type=Path, default=RAW, help="Folder for the response maps.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of processes.")
    parser.add_argument("--replay", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    raw = args.cache.resolve()
    if args.replay:
        return replay(raw, args.policies)
    names = args.policies or sorted(policies())
    unknown = set(names) - set(policies())
    if unknown:
        sys.exit(f"Unknown policies: {sorted(unknown)}")
    parts = [part for part in (names[i::args.jobs] for i in range(args.jobs)) if part]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda part: in_framework(__file__, [*part, "--cache", raw]), parts))
    classify(raw, args.out.resolve(), names)


if __name__ == "__main__":
    main()
