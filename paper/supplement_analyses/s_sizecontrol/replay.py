# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay population-size assays in the archived Figure 1L runtime."""
from pathlib import Path
from importlib.util import find_spec
import hashlib
from io import BytesIO
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "sha256:8e6413cd27ea931c2f253eac36d9a3f082fd55f5926baf25ded753941138d49e"
RUN = "5omqa0uf"
NAIVE = ("3c3qu818", "b3z3a41l", "7hfenhkv", "78b9hxbn")
UPDATES = (0, 4, 8, 20, 64, 128, 256, 512)
TARGETS = (4, 8, 12, 16)
SEED = 1129
BATCH = 48


def archived_revision(repo):
    """Identify the original checkout without publishing its private commit ID."""
    revisions = subprocess.check_output(["git", "-C", repo, "rev-list", "--all"])
    for revision in revisions.splitlines():
        if "sha256:" + hashlib.sha256(revision).hexdigest() == REV:
            return revision.decode("ascii")
    raise RuntimeError("Recollection requires the original history. Use the bundled assays to draw the figure.")


def artifact_root(repo, run):
    root, = (repo / "wandb").glob(f"run-*-{run}/files/artifacts/*")
    return root


def collect(repo):
    import jax
    import jax.numpy as jnp
    import run_summary as rs
    from biomarl.agents.policies.rollout import build_batched_policy_sampler
    from biomarl.envs.adapter.marl_env import _build_step_cache

    root = artifact_root(repo, RUN)
    artifact = rs._load_artifact_for_row({"artifact_root": str(root)})
    env, adapters, params, dims, meta, _ = rs._prepare_env_and_adapters(artifact)
    assert (env.cfg.types["A"].min_initial, env.cfg.types["A"].max_initial) == (6, 18)
    assert env.type_static["A"].N == 24 and tuple(env.world_static.field_names) == ("secA", "target")
    assert env.cfg.world.fields["target"].decay == 0 and env.cfg.time.step_duration == 1
    assert env.type_static["A"].pulse_delta_min == -10 and env.type_static["A"].pulse_delta_max == 10
    env.cfg.types["A"].min_initial, env.cfg.types["A"].max_initial = 0, 24

    # Select reset keys by their initial count. All other reset variables, including
    # intracellular states, ligand and division clocks, come from the native reset.
    rootkey = jax.random.PRNGKey(SEED)
    key_pool = jax.random.split(rootkey, 16384)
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

    ops = rs.build_rollout_ops(env)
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
            nxt = rs.execute_batched_policy_step(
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

    starts = [6, 10, 14, 18]
    cases = [(t,n,i) for t in TARGETS for n in starts for i in range(3)]
    arrays = {"run":RUN, "revision":REV, "seed":SEED, "targets":TARGETS, "cases":cases, "updates":UPDATES,
              "random_seeds":(101,102,103,104), "naive_runs":NAIVE}
    rs.ROOT = repo
    for name in (*NAIVE, RUN):
        path = artifact_root(repo,name)
        with np.load(path / "metrics/metrics_time_env.npz") as file:
            values = file["global_reward"]
            assert values.shape == (512,128,1) and np.isfinite(values).all()
            arrays["reward_"+name] = values.mean(axis=(1,2),dtype=float)
    untrained = []
    for seed in arrays["random_seeds"]:
        weights = rs._initialize_random_policy_params(env,adapters,meta["kind"],seed=seed)
        untrained.append(run(weights,cases))
    arrays["untrained"] = np.stack(untrained)
    print("Measured untrained policies",flush=True)

    checkpoint_curves = []
    for step in UPDATES:
        if step == 0:
            seed = artifact.training_config.seed
            weights = rs._initialize_random_policy_params(env,adapters,meta["kind"],seed=seed)
        else:
            state = rs.ocp.PyTreeCheckpointer().restore(str(root/"checkpoints"/f"step_{step:08}"))
            assert "params" in state["A"]
            weights = rs._checkpoint_params_for_rollout(env,params,state,meta["kind"],meta.get("params"))
        checkpoint_curves.append(run(weights,cases))
        print("Measured update",step,flush=True)
    arrays["checkpoints"] = np.stack(checkpoint_curves)
    robustness = [(t,n,i) for t in TARGETS for n in range(25) for i in range(6)]
    arrays["founder_cases"], arrays["founder_counts"] = robustness,run(params,robustness)
    sweep = [(t,12,i) for t in np.arange(2,18.25,.5) for i in range(12)]
    arrays["sweep_cases"], arrays["sweep_counts"] = sweep,run(params,sweep)
    print("Measured founder and cue sweeps",flush=True)

    pulse_cases = [(12,12,i) for i in range(384)]
    paired = run(params,pulse_cases,pulse=64)
    controls = run(params,pulse_cases)
    # At step index 64, the no-pulse twin has identical non-pulse events.
    delta = paired[:,65].astype(int) - controls[:,65].astype(int)
    assert np.array_equal(paired[:,:65],controls[:,:65]) and set(delta) == set(range(-10,11))
    arrays.update(pulse_counts=paired, pulse_control=controls, pulse_delta=delta)
    np.savez_compressed(HERE / "size_assays.npz", **arrays)


if __name__ == "__main__":
    repo = Path(find_spec("biomarl").origin).resolve().parents[1]
    scripts = "scripts/experiments/population_size"
    with TemporaryDirectory(prefix="supp-size-") as temp:
        source = Path(temp)
        data = subprocess.check_output(["git","-C",repo,"archive",archived_revision(repo),"biomarl","configs",scripts+"/run_summary.py"])
        with tarfile.open(fileobj=BytesIO(data)) as archive:
            archive.extractall(source, filter="data")
        sys.path[:0] = [str(source),str(source/scripts)]
        collect(repo)
