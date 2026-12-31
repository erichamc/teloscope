# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the policy trained without mutation from every pair of A and B counts, and save the count dynamics.

    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/replay.py

Each of 32 replicates runs 1,024 cultures for 48 h, sets each culture to one of the 1,024 count pairs and runs it
for 48 h more. The replicates are saved in cache/ and binned into measurements/D_count_dynamics.npz.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import csv
from functools import partial
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks/population_ratio"
CACHE = HERE / "measurements"
RAW = HERE / "cache"
REGISTRY = CACHE / "terminal_runs.csv"
TYPES = ("A", "B")
REPLICATES = 32


def checkpoint(condition, seed=14):
    """The published run of one training condition and seed, and the framework version that trained it."""
    import yaml
    with REGISTRY.open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["seed"] == str(seed)
                and r["condition"] == f"distinct2-{condition}-e0-t0"]
    runs = {record.parent for record in (TASK / "runs").glob("*/run.yaml")
            if yaml.safe_load(record.read_text())["source_run"] == row["run_id"]}
    path, = runs
    record = yaml.safe_load((path / "run.yaml").read_text())
    assert record["training_identity"]["framework_source_digest"] == row["framework_digest"]
    return path, row["framework_digest"].split(":")[1]


def in_framework(script, arguments, condition="clean"):
    """Run a replay script in a new process with the framework and task of the published run."""
    from biomarl.release_runtime import in_runtime
    done = in_runtime(checkpoint(condition)[0], [script, "--replay", *map(str, arguments)],
                      environment={"JAX_PLATFORMS": "cpu"})
    if done.returncode:
        sys.exit(done.returncode)


def hours_per_step(cfg):
    factors = {"second": 1 / 3600, "minute": 1 / 60, "hour": 1, "day": 24}
    unit = str(cfg.time.step_unit).lower().rstrip("s")
    if unit not in factors:
        raise ValueError(f"Unsupported physical time unit: {unit}")
    return float(cfg.time.step_duration) * factors[unit]


def prepare(artifact_path, p=None, case=None):
    """Load a trained policy with its environment and stochastic samplers, for a closed well-mixed A/B culture."""
    from biomarl.config.schemas import ObservationMutationCfg
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.agents.policies.rollout import build_batched_policy_sampler
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.train.mappo import configure_generic_policy_for_mappo, generic_policy_params_for_training
    from biomarl.utils.io import load_training_artifact

    artifact = load_training_artifact(artifact_path, compatibility_level="replay", allow_framework_mismatch=True)
    if not artifact.compatibility.replay:
        raise ValueError(f"Replay compatibility failed: {artifact.compatibility.reasons}")
    cfg = copy.deepcopy(artifact.experiment_config)
    if cfg.world.dim != 0 or not all(t in cfg.types for t in TYPES):
        raise ValueError("The replay supports zero-dimensional A/B cultures")
    changes = []
    for t, tc in cfg.types.items():
        if p and p.get("sensing", {}).get("clean_evaluation"):
            if tc.perturbations.sensing_noise is not None or tc.perturbations.mutations.observations is not None:
                changes.append(f"Reset saved sensing noise/mutations for common evaluation: {t}")
            tc.perturbations.sensing_noise = None
            tc.perturbations.mutations.observations = None
            if case and t in case.get("observation_mutations", {}):
                settings = case["observation_mutations"][t]
                missing = set(settings["feature_scales"]) - set(tc.observables.features)
                if missing:
                    raise ValueError(f"Missing sensing features for {t}: {sorted(missing)}")
                tc.perturbations.mutations.observations = ObservationMutationCfg(**settings)
                changes.append(f"Native observation mutation for {t}: {settings}")
        if t not in TYPES and (tc.min_initial or tc.max_initial or tc.init_count):
            raise ValueError(f"Active additional type {t} is outside the replay")
        if t in TYPES and tc.actions.differentiate:
            raise ValueError("Differentiation requires a different lineage/event protocol")
        if tc.perturbations.proliferation_prob != 0 or tc.perturbations.spontaneous_births is not None:
            raise ValueError("Basal proliferation/immigration requires an extended event collector")
        if tc.perturbations.transient_population_pulse.enabled:
            changes.append(f"Disable scheduled population pulse for {t}")
        tc.perturbations.transient_population_pulse.enabled = False
        if t not in TYPES:
            tc.init_count = None
            tc.min_initial = tc.max_initial = 0
    policy_meta = artifact.metadata.get("extra", {}).get("policy", {})
    params = dict(policy_meta.get("params", {}))
    if str(getattr(artifact.training_config, "algorithm", "mappo")).lower() == "mappo":
        params = generic_policy_params_for_training(artifact.training_config, params)
    env = BioMAREnv(cfg, policy_params=params,
                    resolved_biophysics=artifact.metadata.get("extra", {}).get("biophysics", {}).get("resolved"))
    if any(env.type_static[t].N <= 0 for t in TYPES):
        raise ValueError("Both types need positive capacity")
    ctor = build_policy_ctor(kind=policy_meta.get("kind", "generic"), params=params)
    sampled = tuple(t for t in env.types if t in (artifact.params_by_type or {}))
    if any(env.type_static[t].trainable and t not in sampled for t in env.types):
        raise ValueError("Missing saved parameters for a trainable type")
    samplers = {}
    for t in sampled:
        policy = ctor(env, t)
        if not isinstance(policy, GenericPolicy):
            raise ValueError("The replay supports GenericPolicy artifacts")
        if str(getattr(artifact.training_config, "algorithm", "mappo")).lower() == "mappo":
            policy = configure_generic_policy_for_mappo(policy, artifact.training_config)
        samplers[t] = build_batched_policy_sampler(
            policy.apply, use_policy_mutation=bool(env.type_static[t].has_policy_mutation),
            deterministic_birth_death=False, actor_only_method=GenericPolicy.actor_sample,
        )
    # actor_sample uses saved actor arrays directly, without critic-shape patches.
    return artifact, env, sampled, samplers, changes


def remove_random(env, state, t, count, key):
    import jax
    import jax.numpy as jnp
    pop, fl = state.pops[t], state.freelist[t]
    priorities = jnp.where(pop.alive, jax.random.uniform(key, pop.alive.shape), 2.0)
    order = jnp.argsort(priorities)
    ranks = jnp.argsort(order)
    mask = pop.alive & (ranks < count)
    pop, fl, dead = env._remove_population_slots(pop, fl, mask)
    pop = env._zero_population_slots(pop, dead)
    return state.replace(pops={**state.pops, t: pop}, freelist={**state.freelist, t: fl})


def replay(raw, replicates, batch=64):
    """Write lattice_XX.npz for the named replicates."""
    path, _ = checkpoint("clean")
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step

    art, env, sampled, samplers, _ = prepare(path, {"sensing": {"clean_evaluation": True}})
    assert hours_per_step(env.cfg) == 1 and all(env.type_static[t].N == 32 for t in "AB")
    field_ids = np.array([env.world_static.field_names.index("sec" + t) for t in "AB"])
    assert all(not env.cfg.types[t].actions.field_endocytosis_channels for t in "AB")
    ops = build_rollout_ops(env, all_types=env.types, sampled_types=sampled)
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in env.types}

    def read(state):
        counts = jnp.stack([state.pops[t].alive_count for t in "AB"], axis=-1)
        fields = state.fields.reshape((counts.shape[0], len(env.world_static.field_names)))[:, field_ids]
        return counts, fields

    @jax.jit
    @jax.vmap
    def set_counts(state, target, key):
        keys = jax.random.split(key, 4)
        for i, t in enumerate("AB"):
            delta = target[i] - state.pops[t].alive_count
            state = remove_random(env, state, t, jnp.maximum(-delta, 0), keys[2*i])
            pop, fl, _, life, clone = env._realize_spawns(
                state.pops[t], state.freelist[t], jnp.maximum(delta, 0), keys[2*i+1],
                env.type_static[t], state.tf_type_init[t], state.next_life_id, state.next_clone_id)
            state = state.replace(pops={**state.pops, t: pop}, freelist={**state.freelist, t: fl},
                                  next_life_id=life, next_clone_id=clone)
        return env.rebuild_step_cache(state)

    @partial(jax.jit, static_argnums=(3,))
    def scan(states, keys, start, hours):
        def step(states, h):
            actor_keys = {t: jax.vmap(lambda k: jax.random.fold_in(k, h * len(sampled) + i))(keys)
                          for i, t in enumerate(sampled)}
            nxt = execute_batched_policy_step(
                states, ops=ops, types_all=env.types, sampled_types=sampled, action_dims=dims,
                samplers=samplers, params_by_type=art.params_by_type, keys_by_type=actor_keys,
                dtype=jnp.float32)["next_state"]
            return nxt, read(nxt)
        return jax.lax.scan(step, states, start + jnp.arange(hours))

    reset = jax.jit(jax.vmap(lambda k: env.reset(k)[1]))
    def keys(ids, stream):
        return jax.vmap(lambda n: jax.random.fold_in(jax.random.PRNGKey(n), stream))(jnp.asarray(ids))

    def segment(state, ids, start, hours):
        nxt, (counts, fields) = scan(state, keys(ids, 2), start, hours)
        c0, f0 = read(state)
        return nxt, (np.concatenate((c0[None], counts)), np.concatenate((f0[None], fields)))

    raw.mkdir(parents=True, exist_ok=True)
    # All 1,024 exact count targets in each replicate. Separate pre/post histories
    # keep the experimentally imposed count jump out of the measured vector field.
    targets = np.stack(np.meshgrid(np.arange(1,33),np.arange(1,33), indexing="ij"),-1).reshape(-1,2)
    assert len(targets) % batch == 0
    for rep in replicates:
        out = raw / f"lattice_{rep:02d}.npz"
        if out.exists():
            continue
        segments = [[],[],[],[]]
        for b in range(0,len(targets),batch):
            target = targets[b:b+batch]
            ids = np.arange(b,b+batch) + 1023 + rep*len(targets)
            before, pre = segment(reset(keys(ids,1)), ids, 0, 48)
            after = set_counts(before, target, keys(ids,3))
            _, post = segment(after, ids, 48, 48)
            np.testing.assert_array_equal(post[0][0], target)
            for parts, arr in zip(segments, (*pre,*post)):
                parts.append(arr)
        temporary = out.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **dict(zip(("pre_counts","pre_fields","post_counts","post_fields"),
                                                  [np.concatenate(s,axis=1) for s in segments])))
        temporary.replace(out)
        print("Completed lattice replicate", rep+1, flush=True)


def bin_segment(values, edges, sums):
    points, deltas = values[:-1].reshape(-1,2), np.diff(values,axis=0).reshape(-1,2)
    for i, weights in enumerate((None,deltas[:,0],deltas[:,1])):
        sums[i] += np.histogram2d(*points.T,bins=edges,weights=weights)[0]


def count_dynamics(raw, out):
    """Bin the hourly counts of every replicate: visits to each count pair and the mean change over one hour."""
    files = sorted(raw.glob("lattice_[0-9][0-9].npz"))
    assert len(files) == REPLICATES
    extent = np.zeros(2)
    ends = (np.arange(.5,33),np.arange(.5,33))
    sums = np.zeros((3,32,32))
    for f in files:
        with np.load(f) as data:
            for phase in ("pre","post"):
                extent = np.maximum(extent,data[phase+"_fields"].max(axis=(0,1)))
                bin_segment(data[phase+"_counts"],ends,sums)
    count,dx,dy = sums
    mean = np.divide([dx,dy],count,out=np.zeros((2,32,32)),where=count>0)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"D_count_dynamics.npz",support=count,mean_delta=mean,edges=ends,field_max=extent)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=CACHE, help="Folder for D_count_dynamics.npz.")
    parser.add_argument("--cache", type=Path, default=RAW, help="Folder for the replicates.")
    parser.add_argument("--jobs", type=int, default=4, help="Number of processes.")
    parser.add_argument("--replay", nargs="+", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    raw = args.cache.resolve()
    if args.replay:
        return replay(raw, args.replay)
    parts = [list(range(REPLICATES))[i::args.jobs] for i in range(args.jobs)]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda part: in_framework(__file__, [*part, "--cache", raw]), parts))
    count_dynamics(raw, args.out.resolve())


if __name__ == "__main__":
    main()
