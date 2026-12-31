# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the population size assays of Extended Data Fig. 2 from the trained policies.

    training     Four untrained policies, and the training-checkpoints run after each saved update, from 6, 10, 14
                 and 18 founders at each target.
    robustness   The trained policy from 0 to 24 founders, and at targets from 2 to 18 cells.
    pulses       The trained policy with and without a population pulse at hour 64, in paired cultures.

    uv run --locked --group paper python paper/supplement_analyses/s_sizecontrol/replay.py [--out DIR]

The three parts are replayed in parallel, each in its own process, in the framework of the trained run. Two parts of
size_assays.npz need files that the repository does not hold, and are carried over from the saved file: the
replays after 64, 128 and 256 updates, and the training reward of the four naive seeds.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2] / "tasks/population_size/runs"
# Label of the framework revision with which the saved assays were first measured.
REV = "sha256:8e6413cd27ea931c2f253eac36d9a3f082fd55f5926baf25ded753941138d49e"
RUN = "5omqa0uf"
NAIVE = ("3c3qu818", "b3z3a41l", "7hfenhkv", "78b9hxbn")
UPDATES = (0, 4, 8, 20, 64, 128, 256, 512)
TARGETS = (4, 8, 12, 16)
SEED = 1129
BATCH = 48
PARTS = ("training", "robustness", "pulses")
RANDOM_SEEDS = (101, 102, 103, 104)


def public_run(source):
    """The folder of a trained run, given the name it was trained under, or None if the repository lacks it."""
    import yaml
    for record in sorted(RUNS.glob("*/run.yaml")):
        if yaml.safe_load(record.read_text())["source_run"].split()[0] == source:
            return record.parent
    return None


def measure(part, cache):
    """Replay one part of the assays. Runs in the framework of the run, in its own process."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import orbax.checkpoint as ocp
    from biomarl.agents.policies.rollout import (
        build_batched_policy_sampler, build_rollout_ops, execute_batched_policy_step,
    )
    from biomarl.analysis.policy_probe import _patch_params_for_adapter, load_artifact, prepare_env_and_adapters
    from biomarl.envs.adapter.marl_env import _build_step_cache

    root = public_run(RUN)
    artifact = load_artifact(root)
    env, adapters, params, dims, meta = prepare_env_and_adapters(artifact)
    ts = env.type_static["A"]
    assert (env.cfg.types["A"].min_initial, env.cfg.types["A"].max_initial) == (6, 18)
    assert ts.N == 24 and tuple(env.world_static.field_names) == ("secA", "target")
    assert env.cfg.world.fields["target"].decay == 0 and env.cfg.time.step_duration == 1
    assert ts.pulse_delta_min == -10 and ts.pulse_delta_max == 10
    env.cfg.types["A"].min_initial, env.cfg.types["A"].max_initial = 0, 24

    # Select reset keys by their initial count. All other reset variables, including
    # intracellular states, ligand and division clocks, come from the native reset.
    key_pool = jax.random.split(jax.random.PRNGKey(SEED), 16384)
    def nfounders(key):
        return env.reset(key)[1].pops["A"].alive.sum()
    founders = np.asarray(jax.jit(jax.vmap(nfounders))(key_pool))
    by_start = {n: key_pool[np.where(founders == n)[0]] for n in range(25)}
    field_idx = env.world_static.field_names.index("target")

    def initialize(key, target, pulse):
        _, state = env.reset(key)
        fields = state.fields.at[field_idx].set(target)
        state = state.replace(fields=fields, initial_field_values=env._extract_initial_field_values(fields),
                              pulse_next_step={"A": pulse}, cache=None)
        return state.replace(cache=_build_step_cache(env, state))

    ops = build_rollout_ops(env)
    samplers = {"A": build_batched_policy_sampler(adapters["A"]._policy.apply,
                                                   use_policy_mutation=False,
                                                   deterministic_birth_death=False)}
    groups = {"A": sum(dims["A"][0].values())}
    @jax.jit
    def simulate(params, keys, target, pulse, action_keys):
        state = jax.vmap(initialize)(keys, target, pulse)
        def advance(carry, _):
            state, rngs = carry
            pair = jax.vmap(jax.random.split)(rngs)
            nxt = execute_batched_policy_step(
                state, ops=ops, types_all=("A",), sampled_types=("A",),
                action_dims=groups, samplers=samplers, params_by_type=params,
                keys_by_type={"A": pair[:, 1]}, dtype=jnp.float32)["next_state"]
            return (nxt, pair[:, 0]), nxt.pops["A"].alive.sum(axis=1)
        _, counts = jax.lax.scan(advance, (state, action_keys), None, length=160)
        return jnp.concatenate([state.pops["A"].alive.sum(axis=1)[:,None], counts.T], axis=1)

    def run(parameters, cases, *, pulse=10000):
        # Each case specifies target, founder count and replicate index. Reusing
        # the same case across interventions pairs both reset and policy randomness.
        cases = np.array(cases)
        parts = []
        for start in range(0,len(cases),BATCH):
            batch = cases[start:start+BATCH]
            count = len(batch)
            batch = np.vstack([batch, np.repeat(batch[-1:], BATCH-count, axis=0)])
            keys = jnp.stack([by_start[int(n)][int(rep)] for _,n,rep in batch])
            actions = jax.vmap(lambda k: jax.random.fold_in(k, 701))(keys)
            values = np.asarray(simulate(parameters, keys, jnp.asarray(batch[:,0], dtype=jnp.float32),
                                         jnp.full(BATCH,pulse,dtype=jnp.int32),actions))
            assert np.all(values[:,0] == batch[:,1])
            parts.append(values[:count].astype(np.uint8))
        return np.vstack(parts)

    def untrained(seed):
        """A policy before its first update, initialized from a training seed."""
        rng, reset_key = jax.random.split(jax.random.PRNGKey(seed))
        _, state = env.reset(reset_key)
        rng, init_key = jax.random.split(rng)
        rng, call_key = jax.random.split(rng)
        pop = state.pops["A"]
        variables = adapters["A"]._policy.init(
            init_key, jnp.asarray(env._observe_pack(state)["A"]), jnp.asarray(pop.biochem.tf),
            jnp.asarray(pop.biochem.rec), population_vec=jnp.asarray(env.population_pack(state)), rng=call_key)
        return {"A": _patch_params_for_adapter(variables["params"], ts, "generic")}

    arrays = {}
    if part == "training":
        starts = [6, 10, 14, 18]
        cases = [(t,n,i) for t in TARGETS for n in starts for i in range(3)]
        arrays["cases"] = cases
        arrays["untrained"] = np.stack([run(untrained(seed), cases) for seed in RANDOM_SEEDS])
        print("Measured untrained policies",flush=True)
        for step in UPDATES:
            folder = root / "checkpoints" / f"step_{step:08}"
            if step == 0:
                weights = untrained(artifact.training_config.seed)
            elif folder.is_dir():
                state = ocp.PyTreeCheckpointer().restore(str(folder))
                weights = {"A": _patch_params_for_adapter(state["A"]["params"], ts, "generic",
                                                          policy_params=meta.get("params") or {})}
            else:
                continue
            arrays[f"checkpoint_{step}"] = run(weights,cases)
            print("Measured update",step,flush=True)
    if part == "robustness":
        robustness = [(t,n,i) for t in TARGETS for n in range(25) for i in range(6)]
        arrays["founder_cases"], arrays["founder_counts"] = robustness,run(params,robustness)
        sweep = [(t,12,i) for t in np.arange(2,18.25,.5) for i in range(12)]
        arrays["sweep_cases"], arrays["sweep_counts"] = sweep,run(params,sweep)
        print("Measured founder and cue sweeps",flush=True)
    if part == "pulses":
        pulse_cases = [(12,12,i) for i in range(384)]
        paired = run(params,pulse_cases,pulse=64)
        controls = run(params,pulse_cases)
        # At step index 64, the no-pulse twin has identical non-pulse events.
        delta = paired[:,65].astype(int) - controls[:,65].astype(int)
        assert np.array_equal(paired[:,:65],controls[:,:65]) and set(delta) == set(range(-10,11))
        arrays.update(pulse_counts=paired, pulse_control=controls, pulse_delta=delta)
    np.savez(cache / f"size_{part}.npz", **arrays)


def main(argv):
    if argv[:1] == ["--measure"]:
        return measure(argv[1], Path(argv[2]))
    import numpy as np
    from biomarl.release_runtime import in_runtime

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for size_assays.npz (default: this folder)")
    parser.add_argument("--jobs", type=int, default=4, help="Number of parts to replay at once")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    def replay(part):
        done = in_runtime(public_run(RUN), [Path(__file__).resolve(), "--measure", part, cache],
                          environment={"JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"The replay of the {part} assays failed")

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(replay, PARTS))

    with np.load(HERE / "size_assays.npz") as file:
        saved = {key: file[key] for key in file.files}
    training, robustness, pulses = (np.load(cache / f"size_{part}.npz") for part in PARTS)
    arrays = {"run":RUN, "revision":REV, "seed":SEED, "targets":TARGETS, "cases":training["cases"],
              "updates":UPDATES, "random_seeds":RANDOM_SEEDS, "naive_runs":NAIVE}
    for name in (*NAIVE, RUN):
        root = public_run(name)
        metrics = root / "metrics/metrics_time_env.npz" if root else None
        if metrics is None or not metrics.is_file():
            # The repository holds no training record of this run.
            arrays["reward_"+name] = saved["reward_"+name]
            continue
        with np.load(metrics) as file:
            values = file["global_reward"]
            assert values.shape == (512,128,1) and np.isfinite(values).all()
            arrays["reward_"+name] = values.mean(axis=(1,2),dtype=float)
    arrays["untrained"] = training["untrained"]
    # The repository holds the policy after 4, 8, 20 and 512 updates. The others are kept as saved.
    arrays["checkpoints"] = np.stack([
        training[f"checkpoint_{step}"] if f"checkpoint_{step}" in training.files else saved["checkpoints"][i]
        for i, step in enumerate(UPDATES)])
    arrays.update({key: robustness[key] for key in robustness.files})
    arrays.update({key: pulses[key] for key in pulses.files})
    np.savez_compressed(out / "size_assays.npz", **arrays)
    print(f"Wrote {out / 'size_assays.npz'}")


if __name__ == "__main__":
    main(sys.argv[1:])
