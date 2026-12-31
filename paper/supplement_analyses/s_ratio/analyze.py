# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the policies trained without mutation for the recovery, lineage and tuning assays of Extended Data Fig. 3.

    uv run --locked --group paper python paper/supplement_analyses/s_ratio/analyze.py

The recovery assay is run for training seeds 14 and 15, the lineage and tuning assays for seed 14. Each assay
uses eight cultures per condition and writes <assay>_<training seed>.npz. Name one assay to run it alone.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fig3_seed14_no_endocytosis"
sys.path.insert(0, str(SOURCE))
from replay import REGISTRY, checkpoint, hours_per_step, in_framework, prepare, remove_random

SEEDS = tuple(range(32800, 32808))
FOLDS = (0.25, 0.5, 1.0, 2.0, 4.0)
PULSES = ((12, 0), (0, 12), (-12, 0), (0, -12))
ASSAYS = (("recovery", 14), ("recovery", 15), ("lineage", 14), ("tuning", 14))


def policy_row(seed):
    with REGISTRY.open() as stream:
        (row,) = (
            r
            for r in csv.DictReader(stream)
            if r["condition"] == "distinct2-clean-e0-t0" and r["seed"] == str(seed)
        )
    return row


def cases_for(stage):
    # Each row specifies initial counts, A/B source multipliers and one pulse.
    if stage == "recovery":
        arms = [(a, b, 1, 1, 0, 0) for a, b in ((6, 26), (13, 19), (19, 13), (26, 6))]
        arms += [(n, n, 1, 1, da, db) for n in (8, 24) for da, db in PULSES]
    elif stage == "tuning":
        arms = [(12, 12, 1, f, 0, 0) for f in FOLDS]
        arms += [(a, b, f, 1, 0, 0) for f in (0.5, 2) for a, b in ((4, 12), (12, 4), (8, 24), (24, 8))]
    else:
        arms = [(16, 16, 1, 1, 0, 0)]
    return np.array([(*arm, seed) for arm in arms for seed in SEEDS])


def collect(stage, training_seed, out=HERE):
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step

    row = policy_row(training_seed)
    checkpoint_path, _ = checkpoint("clean", training_seed)
    sensor = "field:secB:mean"
    mutation = {
        "mode": "scale",
        "timing": "initialized",
        "feature_scales": {sensor: 0.0},
        "per_agent_prob": 1.0,
        "per_step_prob": 1.0,
        "allow_remutation": False,
    }
    config = {"observation_mutations": {"A": mutation}} if stage == "lineage" else None
    art, env, sampled, samplers, _ = prepare(checkpoint_path, {"sensing": {"clean_evaluation": True}}, config)
    assert hours_per_step(env.cfg) == 1 and list(env.world_static.field_names)[:2] == ["secA", "secB"]
    assert all(
        env.type_static[t].N == 32 and not env.cfg.types[t].actions.field_endocytosis_channels
        for t in "AB"
    )
    assert all(env.cfg.types[t].max_initial == 0 for t in env.types if t not in "AB")
    ops = build_rollout_ops(env, all_types=env.types, sampled_types=sampled)
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in env.types}
    sensor_id = env.type_static["A"].obs_spec.index(sensor)
    world_keys = jax.vmap(jax.random.PRNGKey)(jnp.array(SEEDS))
    fold = jax.vmap(jax.random.fold_in, in_axes=(0, None))

    def unmark(state):
        pop = state.pops["A"]
        mut = pop.mutation.replace(
            obs_mask=jnp.zeros_like(pop.mutation.obs_mask), obs_val=jnp.zeros_like(pop.mutation.obs_val)
        )
        return env.rebuild_step_cache(state.replace(pops={**state.pops, "A": pop.replace(mutation=mut)}))

    def reset(keys, a, b):
        # The eight cultures of one condition start from the same counts.
        for t, n in zip("AB", (a, b)):
            env.cfg.types[t].init_count = None
            env.cfg.types[t].min_initial = env.cfg.types[t].max_initial = int(n)

        def one(key):
            state = env.reset(key)[1]
            return unmark(state) if stage == "lineage" else state

        return jax.jit(jax.vmap(one))(keys)

    @jax.jit
    @jax.vmap
    def alter(state, key, delta):
        if stage == "lineage":
            p = state.pops["A"]
            i = jnp.argmax(jnp.where(p.alive, jax.random.uniform(key, p.alive.shape), -1.0))
            mutation = p.mutation.replace(
                obs_mask=p.mutation.obs_mask.at[i, sensor_id].set(True),
                obs_val=p.mutation.obs_val.at[i, sensor_id].set(-1.0),
            )
            state = state.replace(pops={**state.pops, "A": p.replace(mutation=mutation)})
        else:
            keys = jax.random.split(key, 4)
            for i, t in enumerate("AB"):
                n = state.pops[t].alive_count
                d = jnp.where(delta[i] == 0, 0, jnp.clip(n + delta[i], 1, 32) - n)
                state = remove_random(env, state, t, jnp.maximum(-d, 0), keys[2 * i])
                pop, fl, _, life, clone = env._realize_spawns(
                    state.pops[t],
                    state.freelist[t],
                    jnp.maximum(d, 0),
                    keys[2 * i + 1],
                    env.type_static[t],
                    state.tf_type_init[t],
                    state.next_life_id,
                    state.next_clone_id,
                )
                state = state.replace(
                    pops={**state.pops, t: pop},
                    freelist={**state.freelist, t: fl},
                    next_life_id=life,
                    next_clone_id=clone,
                )
        return env.rebuild_step_cache(state)

    def read(state):
        a = state.pops["A"]
        counts = [a.alive_count, state.pops["B"].alive_count]
        if stage == "lineage":
            counts.append((a.alive & a.mutation.obs_mask[..., sensor_id]).sum(-1))
        return jnp.stack(counts, axis=-1)

    @partial(jax.jit, static_argnums=(3,))
    def scan(state, gains, start, hours):
        def step(st, h):
            nxt = execute_batched_policy_step(
                st,
                ops=ops,
                types_all=env.types,
                sampled_types=sampled,
                action_dims=dims,
                samplers=samplers,
                params_by_type=art.params_by_type,
                keys_by_type={t: fold(fold(world_keys, 100 + i), h) for i, t in enumerate(sampled)},
                dtype=jnp.float32,
            )["next_state"]
            if stage == "tuning":
                # Each field has a single producer and the policy has no uptake action.
                # Use actual efflux and the one-hour retention of both fields.
                efflux = jnp.stack(
                    [nxt.field_efflux[t][..., i].astype(jnp.float32).sum(1) for i, t in enumerate("AB")],
                    axis=-1,
                )
                reference = jnp.exp(-1.0) * (st.fields[:, :2] + efflux)
                residual = jnp.max(jnp.abs(reference - nxt.fields[:, :2]))
                fields = nxt.fields.at[:, :2].add(jnp.exp(-1.0) * (gains - 1) * efflux)
                nxt = jax.vmap(env.rebuild_step_cache)(nxt.replace(fields=fields))
            else:
                residual = 0.0
            return nxt, (read(nxt), residual)

        return jax.lax.scan(step, state, start + jnp.arange(hours))

    cases = cases_for(stage)
    histories = []
    for chunk in np.split(cases, len(cases) // len(SEEDS)):
        (a,), (b,) = set(chunk[:, 0]), set(chunk[:, 1])
        state = reset(fold(world_keys, 1), a, b)
        initial = np.asarray(read(state))
        np.testing.assert_array_equal(initial[:, :2], chunk[:, :2])
        gains = jnp.float32(chunk[:, 2:4])
        hours = 120 if stage == "tuning" else 168
        warm, (pre, residual) = scan(state, gains, 0, hours)
        assert float(jnp.max(residual)) < 2e-5, "Unexpected field sources, sinks or decay"
        series = [initial[None], np.asarray(pre)]
        if stage != "tuning":
            changed = alter(warm, fold(world_keys, 3), jnp.int32(chunk[:, 4:6]))
            after = np.asarray(read(changed))
            if stage == "lineage":
                assert np.all(np.asarray(pre)[..., 2] == 0) and np.all(after[:, 2] == 1)
            else:
                target = np.where(chunk[:, 4:6] == 0, pre[-1], np.clip(pre[-1] + chunk[:, 4:6], 1, 32))
                np.testing.assert_array_equal(after, target)
            _, (post, _) = scan(changed, gains, hours, 512 if stage == "lineage" else 168)
            series.extend([after[None], np.asarray(post)])
        histories.append(np.concatenate(series))
    series = np.concatenate(histories, axis=1)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{stage}_{training_seed}.npz"
    np.savez_compressed(
        path,
        cases=cases,
        counts=series.astype("int16"),
        run_id=row["run_id"],
        framework_digest=row["framework_digest"],
    )
    print(path.name, series.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "stage", choices=("recovery", "lineage", "tuning", "all"), default="all", nargs="?"
    )
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for the saved counts.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of processes.")
    parser.add_argument("--replay", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay:
        collect(args.stage, args.replay, args.out)
    else:
        assays = [assay for assay in ASSAYS if args.stage in ("all", assay[0])]
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda assay: in_framework(
                __file__, [assay[1], assay[0], "--out", args.out.resolve()]), assays))
