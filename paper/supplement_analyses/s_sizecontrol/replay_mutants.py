# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the eight April checkpoints with the Figure 2 runtime."""
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from replay import REV, NAIVE, archived_revision, artifact_root

HERE = Path(__file__).resolve().parent
MUTANT = ("5ylf259i", "b7esydl8", "xx43dxoq", "iy43f8it")
CULTURES, HOURS = 48, 198


def collect(repo):
    import generate_figures as gf
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_batched_policy_sampler

    rs = gf.rs
    def settings(cfg):
        gf._pin_symbolic_target_field(cfg)
        gf._set_observation_ko_mutant_prob(cfg, 0.1)

    curves, counts = [], []
    for run in (*NAIVE, *MUTANT):
        root = artifact_root(repo, run)
        art = rs._load_artifact_for_row({"artifact_root": str(root)})
        env, adapters, params, dims, meta, _ = rs._prepare_env_and_adapters(art, exp_cfg_override=settings)
        ts = env.type_static["A"]
        assert env.step_duration == 1 and env.step_unit == "hour" and ts.N == 24
        assert ts.mut_obs_timing == "initialized" and ts.mut_obs_p_agent == 0.1
        assert tuple(ts.mut_obs_idx) == (0,) and ts.mut_obs_scale[0] == 0
        assert env.cfg.rewards.terms["proliferation"].target["A"] == 12
        ops = rs.build_rollout_ops(env)
        sampler = build_batched_policy_sampler(adapters["A"]._policy.apply,
                                               use_policy_mutation=False, deterministic_birth_death=False)
        def census(state):
            pop = state.pops["A"]
            return jnp.stack((pop.alive.sum(axis=-1),
                              (pop.alive & pop.mutation.obs_mask[...,0]).sum(axis=-1)), axis=-1)

        def advance(carry, _):
            state, key = carry
            key, action_key = jax.random.split(key)
            step = rs.execute_batched_policy_step(
                state, ops=ops, types_all=("A",), sampled_types=("A",),
                action_dims={"A": sum(dims["A"][0].values())}, samplers={"A": sampler},
                params_by_type=params, keys_by_type={"A": jax.random.split(action_key, CULTURES)},
                dtype=jnp.float32)
            cell = step["sampled"]["A"]
            pop = state.pops["A"]
            # For the input sweep, collect intact-cell contexts in eight prespecified worlds.
            intact = pop.alive & ~pop.mutation.obs_mask[...,0]
            samples = dict(alive_mask=intact[:8], obs=cell["obs"][:8],
                           rec_conc=cell["rec"][:8], tf_pre=cell["tf"][:8],
                           population_pack=cell["pop"][:8],
                           division_elapsed=pop.division_elapsed[:8,...,None],
                           death_elapsed=pop.death_elapsed[:8,...,None])
            return (step["next_state"], key), (census(step["next_state"]), samples)

        key, action_key = jax.random.split(jax.random.PRNGKey(1129))
        states = jax.jit(jax.vmap(lambda k: env.reset(k)[1]))(jax.random.split(key, CULTURES))
        _, (history, context) = jax.lax.scan(advance, (states, action_key), None, length=HOURS)
        history = np.concatenate([np.asarray(census(states))[None], np.asarray(history)])
        assert np.all(history[...,1] <= history[...,0]) and history[0,:,1].sum() > 0
        counts.append(history.astype(np.uint8))
        context = jax.tree_util.tree_map(np.asarray,context)
        spec = tuple(env.cfg.types["A"].observables.features)
        assert spec[0] == "field:secA:mean"
        if run in NAIVE:
            assert spec[1] == "field:target:mean"
            assert np.all(context["obs"][...,1][context["alive_mask"]] == 12)
        else:
            assert len(spec) == 1
        profiles = rs._compute_policy_line_profiles_at_rec_median(
            adapters["A"], params["A"], ts, *dims["A"], meta, context, np.array([0,4]),
            population_dim=env.population_feature_dim, obs_points=401)
        profiles = rs._extract_birth_death_components(rs._append_cytokine_flux_profile(profiles))
        keys = ("p_birth", "p_die", "cytokine_flux", "delta")
        xs = rs._profile_parts(profiles[keys[0]])[0]
        ys = np.stack([rs._profile_parts(profiles[k])[1] for k in keys])
        np.testing.assert_allclose(ys[0]-ys[1], ys[3], atol=1e-6)
        assert np.isfinite(ys).all()
        curves.append(ys)
        print(run, history[-1].mean(axis=0), flush=True)

    np.savez_compressed(HERE / "mutant_assays.npz", revision=REV, runs=(*NAIVE,*MUTANT),
                        cytokine=xs, keys=keys, responses=curves, counts=counts, seed=1129)


if __name__ == "__main__":
    repo = Path(find_spec("biomarl").origin).resolve().parents[1]
    scripts = Path("scripts/experiments/population_size")
    with TemporaryDirectory(prefix="size-mutants-") as temp:
        source = Path(temp)
        package = subprocess.check_output(["git","-C",repo,"archive",archived_revision(repo),"biomarl","configs",
                                           scripts/"run_summary.py",scripts/"generate_figures.py"])
        with tarfile.open(fileobj=BytesIO(package)) as archive:
            archive.extractall(source, filter="data")
        sys.path[:0] = [str(source),str(source/scripts)]
        collect(repo)
