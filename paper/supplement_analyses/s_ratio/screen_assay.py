# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay every policy of the constraint screen without and with sensing mutants, and score ratio maintenance.

    uv run --locked --group paper python paper/supplement_analyses/s_ratio/screen_assay.py

Each of the 252 policies runs in eight cultures of 16 A and 16 B cells for 1,536 h, once with unaltered sensing
and once for each of 15 sensing conditions of screen/protocol.json. The hourly counts are saved in cache/, and
the last 1,024 h are scored. screen/measurements.csv holds the fraction of cultures with unaltered sensing
that maintained the ratio, and screen/sensing_episodes.csv the outcome of every culture of the sensing
conditions. Name policies to limit the run to them.

This program is run on its own and is not part of `paper/build.py --measure`. One policy takes about three
minutes of one process, so the 252 policies take about 12 hours of processor time (about three hours with
--jobs 4). Policies whose counts are already in cache/ are not replayed again.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SCREEN = HERE / "screen"
RAW = HERE / "cache" / "screen_assay"
sys.path.insert(0, str(HERE.parent / "fig3_seed14_no_endocytosis"))
from replay import TASK, TYPES, hours_per_step, in_framework, prepare

ARCHITECTURES = ("shared1", "shared2", "distinct2")
SENSING = ("clean", "a-ko", "a-high", "a-noise", "ab-ko", "ab-high", "ab-noise")
SHAM = "initial-a16-b16"


def policies():
    """The run folder of each screen policy, in the order of the experimental design."""
    import yaml
    found = {}
    for record in (TASK / "runs").glob("*/run.yaml"):
        m = re.fullmatch(r"population-ratio-(.+)-p100-seed(\d+)-\d+-\d+-[0-9a-f]+",
                         yaml.safe_load(record.read_text())["source_run"])
        policy = f"constraints-{m.group(1)}-seed{m.group(2)}"
        assert policy not in found
        found[policy] = record.parent
    design = [f"constraints-{a}-{s}-e{e}-t{t}-seed{seed}" for a in ARCHITECTURES for s in SENSING
              for e in (0, 1) for t in (0, 1) for seed in (13, 14, 15)]
    assert set(design) == set(found) and len(design) == 252
    return {policy: found[policy] for policy in design}


def saved_order(path, column, names):
    """Keep the row order of a saved table, so that a repeated measurement can be compared line by line."""
    if not path.is_file():
        return list(names)
    with path.open() as stream:
        order = list(dict.fromkeys(row[column] for row in csv.DictReader(stream)))
    return [name for name in order if name in names] + [name for name in names if name not in order]


def steps(hours, dt):
    n = round(hours / dt)
    if n < 1 or not np.isclose(n * dt, hours):
        raise ValueError(f"{hours} hours must be a positive multiple of step duration {dt}")
    return n


def cases(p, features):
    """The culture with unaltered sensing and the sensing conditions, each from 16 A and 16 B cells."""
    a = int(np.floor(p["reference_total"] * p["target_ratio"] + 0.5))
    initial = [a, p["reference_total"] - a]
    assert f"initial-a{initial[0]}-b{initial[1]}" == SHAM
    result = {SHAM: {"id": SHAM, "initial": initial}}
    s = p["sensing"]
    def sensing_case(kind, affected, fraction, scale, neutral=None):
        level = f"sd{scale / 2:g}" if kind == "gain" else f"f{fraction:g}"
        key = f"sensing-initial-{kind}-{affected}-{level}"
        result[key] = {"id": key, "initial": initial, "neutral": neutral,
            "observation_mutations": {t: {
                "mode": "lognormal" if kind == "gain" else "scale",
                "feature_scales": {f: scale for f in features},
                "timing": "initialized", "per_agent_prob": fraction,
                "per_step_prob": 1.0, "allow_remutation": False,
            } for t in ("A", "B") if t in affected}}
        return key
    for fraction in s["mutant_fractions"]:
        for affected in ("A", "B", "AB"):
            neutral = sensing_case("neutral", affected, fraction, 1.0)
            sensing_case("knockout", affected, fraction, 0.0, neutral)
            sensing_case("high-gain", affected, fraction, s["high_gain"], neutral)
    for affected in s["gain_affected_types"]:
        neutral = sensing_case("neutral", affected, 1.0, 1.0)
        for sd in s["gain_sds"]:
            sensing_case("gain", affected, 1.0, 2 * sd, neutral)
    return list(result.values())


def collect(artifact, env, sampled, samplers, p, initial):
    """Hourly counts of the cultures of one condition, from the reset to the last hour."""
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step
    from biomarl.envs.adapter.marl_env import BioMAREnv
    length = steps(p["warmup_hours"] + p["maintenance_hours"], hours_per_step(env.cfg))
    ops = build_rollout_ops(env, all_types=env.types, sampled_types=sampled)
    action_dims = {t: int(sum(env.type_static[t].action_dims.values())) for t in env.types}
    seeds = jnp.array(p["seeds"], jnp.uint32)

    def read(states):
        return jnp.stack([states.pops[t].alive_count for t in TYPES], axis=-1)

    def step(states, idx):
        keys_by_type = {
            t: jax.vmap(lambda s: jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(s), 100 + i), idx))(seeds)
            for i, t in enumerate(sampled)
        }
        nxt = execute_batched_policy_step(
            states, ops=ops, types_all=env.types, sampled_types=sampled,
            action_dims=action_dims, samplers=samplers, params_by_type=artifact.params_by_type,
            keys_by_type=keys_by_type, dtype=jnp.float32,
        )["next_state"]
        return nxt, read(nxt)

    # Native reset at the requested counts preserves count-dependent TF,
    # field and mutation initialization, not just marginal cell sampling.
    cfg = copy.deepcopy(env.cfg)
    for t, n in zip(TYPES, initial):
        cfg.types[t].init_count = None
        cfg.types[t].min_initial = cfg.types[t].max_initial = n
    meta = artifact.metadata.get("extra", {})
    reset_env = BioMAREnv(cfg, policy_params=meta.get("policy", {}).get("params", {}),
        resolved_biophysics=meta.get("biophysics", {}).get("resolved"))
    states = jax.jit(jax.vmap(lambda seed: reset_env.reset(
        jax.random.fold_in(jax.random.PRNGKey(seed), 1))[1]))(seeds)
    _, counts = jax.jit(lambda s: jax.lax.scan(step, s, jnp.arange(length)))(states)
    return np.concatenate([np.asarray(read(states))[None], np.asarray(counts)])


def replay(raw, names):
    """Write the hourly counts of every condition for the named policies."""
    p = json.loads((SCREEN / "protocol.json").read_text())
    assert p["sensing"]["clean_evaluation"]
    raw.mkdir(parents=True, exist_ok=True)
    runs = policies()
    for policy in names:
        target = raw / f"{policy}.npz"
        if target.exists():
            continue
        prepared = prepare(runs[policy], p)
        assert hours_per_step(prepared[1].cfg) == 1  # the windows of the protocol are scored as hourly rows
        features = list(prepared[1].cfg.types["A"].observables.features)
        assert features == p["sensing"]["features"][:len(features)]
        assert features == list(prepared[1].cfg.types["B"].observables.features)
        selected = cases(p, features)
        counts = []
        for case in selected:
            if "observation_mutations" in case:
                prepared = prepare(runs[policy], p, case)
            counts.append(collect(*prepared[:4], p, case["initial"]))
        temporary = target.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, counts=np.stack(counts).astype(np.int16),
                            cases=np.array([case["id"] for case in selected]),
                            neutral=np.array([case.get("neutral") or "" for case in selected]),
                            seeds=np.array(p["seeds"]))
        temporary.replace(target)
        print("done", policy, flush=True)


def maintenance(counts, p):
    """Score one culture over the maintenance window, which follows the warm-up."""
    counts = counts[p["warmup_hours"]:]
    assert len(counts) == p["maintenance_hours"] + 1
    total = counts.sum(axis=-1)
    r = np.divide(counts[..., 0], total, out=np.full(total.shape, np.nan), where=total > 0)
    coexists = np.all(counts > 0, axis=1)
    in_band = (np.abs(r - p["target_ratio"]) <= p["ratio_tolerance"]) & coexists
    extinction = bool(np.any(~coexists))
    return (bool(not extinction and float(np.mean(in_band[:-1])) >= p["maintenance_occupancy"]),
            float(np.mean(total[:-1])))


def tables(raw, out, names):
    p = json.loads((SCREEN / "protocol.json").read_text())
    measured, episodes = {}, {}
    for policy in names:
        with np.load(raw / f"{policy}.npz") as data:
            assert list(data["seeds"]) == p["seeds"]
            rows = []
            for case, neutral, counts in zip(data["cases"], data["neutral"], data["counts"]):
                outcomes = [maintenance(counts[:, e].astype(int), p) for e in range(len(p["seeds"]))]
                if case == SHAM:
                    measured[policy] = float(np.mean([success for success, _ in outcomes]))
                else:
                    rows += [dict(policy=policy, seed=seed, case_id=str(case), neutral_case_id=str(neutral),
                                  maintenance_success=success, mean_total=total)
                             for seed, (success, total) in zip(p["seeds"], outcomes)]
            episodes[policy] = rows
    out.mkdir(parents=True, exist_ok=True)
    with (out / "measurements.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["architecture", "training_sensing", "endocytosis", "tf_dynamics", "seed", "condition",
                         "policy_id", "maintenance_success"])
        for policy in saved_order(SCREEN / "measurements.csv", "policy_id", names):
            condition, seed = policy.removeprefix("constraints-").rsplit("-seed", 1)
            architecture, rest = condition.split("-", 1)
            sensing, e, t = rest.rsplit("-", 2)
            writer.writerow([architecture, sensing, e == "e1", t == "t1", seed, condition, policy, measured[policy]])
    with (out / "sensing_episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["policy", "seed", "case_id", "neutral_case_id",
                                                    "maintenance_success", "mean_total"])
        writer.writeheader()
        for policy in saved_order(SCREEN / "sensing_episodes.csv", "policy", names):
            writer.writerows(episodes[policy])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policies", nargs="*", help="Policy names, as in the tables (default: all 252).")
    parser.add_argument("--out", type=Path, default=SCREEN, help="Folder for the two tables.")
    parser.add_argument("--cache", type=Path, default=RAW, help="Folder for the hourly counts.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of processes.")
    parser.add_argument("--replay", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    raw = args.cache.resolve()
    if args.replay:
        return replay(raw, args.policies)
    names = args.policies or list(policies())
    unknown = set(names) - set(policies())
    if unknown:
        sys.exit(f"Unknown policies: {sorted(unknown)}")
    parts = [part for part in (names[i::args.jobs] for i in range(args.jobs)) if part]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda part: in_framework(__file__, [*part, "--cache", raw]), parts))
    tables(raw, args.out.resolve(), names)


if __name__ == "__main__":
    main()
