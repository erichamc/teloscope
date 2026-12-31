# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Run Figure 1 sweeps with production-sized MAPPO updates."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import jax
import numpy as np

from benchmark import Case, INPUT, experiment, metadata
from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import MAPPOConfig, build_runner


REFERENCE = Case(envs=128)
HORIZON = 512
EPOCHS = 4
MINIBATCH = 8192
SEEDS = (101, 211, 307)
UPDATES = 2
SWEEPS = {
    "types": (1, 2, 4, 8),
    "founders": (8, 16, 32, 64, 128, 256, 512),
    "envs": (1, 4, 16, 64, 128, 256),
    "refractory_hours": (64, 32, 16, 8, 4, 2),
}


def cases():
    ordered = list(dict.fromkeys(replace(REFERENCE, **{axis: level})
                                 for axis, levels in SWEEPS.items() for level in levels))
    random.Random(3741).shuffle(ordered)
    return ordered


def train_case(source, case):
    exp = experiment(source["experiment"], case)
    exp.rewards.burn_in_steps = source["experiment"]["rewards"]["burn_in_steps"]
    policy = source["policy"]
    env = BioMAREnv(exp, policy_params=policy["params"])
    cfg = MAPPOConfig(**source["training"], num_envs=case.envs, horizon=HORIZON,
                      epochs=EPOCHS, minibatch_size=MINIBATCH,
                      policy_compute_dtype="fp16", policy_dot_precision="default",
                      target_kl=None, donate_env_state=True, donate_trainstate=True,
                      learning_rate_schedule={"enabled": True, "kind": "linear"},
                      entropy_coef_schedule={"enabled": True, "kind": "linear", "end": 0.0},
                      policy_ctor=build_policy_ctor(policy))
    runner = build_runner(env, exp, steps=512, config=cfg, rng_key=jax.random.PRNGKey(101))
    # Warm the compiled update once. Every measured block then starts from the
    # same initial weights with a different rollout and optimizer shuffle key.
    jax.block_until_ready(runner.run_steps(runner.initial_state, 1))
    records = []
    for seed in SEEDS:
        types, initial_env, obs, _, critic, count = runner.initial_state
        state = (types, initial_env, obs, jax.random.PRNGKey(seed), critic, count)
        previous_actor = {name: int(st.step) for name, st in types.items()}
        previous_critic = int(critic.step)
        for update in range(1, UPDATES + 1):
            jax.block_until_ready(state)
            start = time.perf_counter()
            state, metrics, _ = jax.block_until_ready(runner.run_steps(state, 1))
            elapsed = time.perf_counter() - start
            assert int(state[5]) == update and state[5].device == jax.devices()[0]
            final = state[1]
            assert np.all(np.asarray(final.step_idx) == HORIZON)
            live = sum(np.asarray(pop.alive).sum(axis=1) for pop in final.pops.values())
            founders = sum(np.asarray(mask).sum(axis=1) for mask in final.initial_alive.values())
            issued = np.asarray(final.next_life_id)
            births, deaths = issued - founders, issued - live
            assert np.all(founders == case.founders) and min(births.min(), deaths.min()) >= 0
            acted = (np.asarray(metrics["alive_agents"], dtype=np.float64).sum() * HORIZON
                     + (founders - live).sum())
            assert acted == round(acted) and acted > 0
            assert np.isfinite(np.asarray(metrics["total_loss"])).all()
            assert np.isfinite(np.asarray(metrics["total_loss_global"])).all()
            actor_total = {name: int(st.step) for name, st in state[0].items()}
            actor_steps = {name: value - previous_actor[name] for name, value in actor_total.items()}
            global_steps = int(state[4].step) - previous_critic
            worlds = HORIZON * case.envs
            expected = {t: EPOCHS * max(1, worlds * spec.max_agents // MINIBATCH)
                        for t, spec in exp.types.items()}
            if actor_steps != expected or global_steps != EPOCHS * max(1, worlds // MINIBATCH):
                raise ValueError(f"Optimizer work differed in {case}: {actor_steps}, {global_steps}")
            previous_actor, previous_critic = actor_total, int(state[4].step)
            records.append(dict(seed=seed, update=update, seconds=elapsed, world_steps=worlds,
                                acting_cell_steps=int(acted), births=int(births.sum()),
                                deaths=int(deaths.sum()), final_alive=int(live.sum()),
                                actor_minibatches=actor_steps, critic_minibatches=global_steps))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "gpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(INPUT.read_bytes())
    meta = metadata(args.backend)
    meta["sweep_driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = dict(metadata=meta, horizon=HORIZON, epochs=EPOCHS, minibatch=MINIBATCH, cases=[])
    if args.output.exists():
        result = json.loads(args.output.read_text())
        for key in meta.keys() - {"job"}:
            if meta[key] != result["metadata"][key]:
                raise ValueError(f"Cannot resume with different {key}")
    finished = {Case(**row["case"]) for row in result["cases"]}
    for case in cases():
        if case in finished:
            continue
        print(case, flush=True)
        samples = train_case(source, case)
        print(f"  median {np.median([s['seconds'] for s in samples]):.3f} s/update", flush=True)
        result["cases"].append(dict(case=asdict(case), job=meta["job"], samples=samples))
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2) + "\n")
        tmp.replace(args.output)
        jax.clear_caches()
        gc.collect()


if __name__ == "__main__":
    main()
