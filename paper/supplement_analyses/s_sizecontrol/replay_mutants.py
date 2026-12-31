# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the naive and the sensing-mutant-trained policies in cultures with sensing mutants.

Each policy is replayed in 48 cultures for 198 hours at a target of 12 cells, with a tenth of the founders unable to
sense the cytokine. The program saves the cells and the mutant cells of every culture, and the responses of intact
cells along the sensed cytokine (Extended Data Fig. 2).

    uv run --locked --group paper python paper/supplement_analyses/s_sizecontrol/replay_mutants.py [--out DIR]

The repository holds one of the four training seeds of each condition. The assays of the other six runs are carried
over from the saved file. Each run is replayed in its own process, in the framework that it needs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from replay import REV, NAIVE, public_run

HERE = Path(__file__).resolve().parent
FIGURE2 = HERE.parents[1] / "main_figures/figure2"
MUTANT = ("5ylf259i", "b7esydl8", "xx43dxoq", "iy43f8it")
CULTURES, HOURS = 48, 198
KEYS = ("p_birth", "p_die", "cytokine_flux", "delta")


def measure(run, cache):
    """Replay one policy. Runs in the framework of the run, in its own process."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.agents.policies.rollout import (
        build_batched_policy_sampler, build_rollout_ops, execute_batched_policy_step,
    )
    from biomarl.analysis.policy_probe import load_artifact, prepare_env_and_adapters
    sys.path.insert(0, str(FIGURE2))
    import population_size_profiles as analysis

    def settings(cfg):
        analysis._pin_symbolic_target_field(cfg)
        analysis._set_observation_ko_mutant_prob(cfg, 0.1)

    env, adapters, params, dims, meta = prepare_env_and_adapters(load_artifact(public_run(run)),
                                                                 exp_cfg_override=settings)
    ts = env.type_static["A"]
    assert env.step_duration == 1 and env.step_unit == "hour" and ts.N == 24
    assert ts.mut_obs_timing == "initialized" and ts.mut_obs_p_agent == 0.1
    assert tuple(ts.mut_obs_idx) == (0,) and ts.mut_obs_scale[0] == 0
    assert env.cfg.rewards.terms["proliferation"].target["A"] == 12
    ops = build_rollout_ops(env)
    sampler = build_batched_policy_sampler(adapters["A"]._policy.apply,
                                           use_policy_mutation=False, deterministic_birth_death=False)
    def census(state):
        pop = state.pops["A"]
        return jnp.stack((pop.alive.sum(axis=-1),
                          (pop.alive & pop.mutation.obs_mask[...,0]).sum(axis=-1)), axis=-1)

    def advance(carry, _):
        state, key = carry
        key, action_key = jax.random.split(key)
        step = execute_batched_policy_step(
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
    context = jax.tree_util.tree_map(np.asarray,context)
    spec = tuple(env.cfg.types["A"].observables.features)
    assert spec[0] == "field:secA:mean"
    if run in NAIVE:
        assert spec[1] == "field:target:mean"
        assert np.all(context["obs"][...,1][context["alive_mask"]] == 12)
    else:
        assert len(spec) == 1
    profiles = analysis._compute_policy_line_profiles_at_rec_median(
        adapters["A"], params["A"], ts, *dims["A"], meta, context, np.array([0,4]),
        population_dim=env.population_feature_dim, obs_points=401)
    profiles = analysis._extract_birth_death_components(analysis._append_cytokine_flux_profile(profiles))
    xs = analysis._profile_parts(profiles[KEYS[0]])[0]
    ys = np.stack([analysis._profile_parts(profiles[k])[1] for k in KEYS])
    np.testing.assert_allclose(ys[0]-ys[1], ys[3], atol=1e-6)
    assert np.isfinite(ys).all()
    print(run, history[-1].mean(axis=0), flush=True)
    np.savez(cache / f"mutants_{run}.npz", cytokine=xs, responses=ys, counts=history.astype(np.uint8))


def main(argv):
    if argv[:1] == ["--measure"]:
        return measure(argv[1], Path(argv[2]))
    import numpy as np
    from biomarl.release_runtime import in_runtime

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for mutant_assays.npz (default: this folder)")
    parser.add_argument("--jobs", type=int, default=4, help="Number of runs to replay at once")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    runs = (*NAIVE, *MUTANT)
    held = [run for run in runs if public_run(run) is not None]

    def replay(run):
        done = in_runtime(public_run(run), [Path(__file__).resolve(), "--measure", run, cache],
                          environment={"JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"The replay of run {run} failed")

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(replay, held))

    with np.load(HERE / "mutant_assays.npz") as file:
        saved = {key: file[key] for key in file.files}
    curves, counts = [], []
    for i, run in enumerate(runs):
        if run in held:
            part = np.load(cache / f"mutants_{run}.npz")
            xs = part["cytokine"]
            curves.append(part["responses"])
            counts.append(part["counts"])
        else:
            # The repository does not hold this training seed.
            curves.append(saved["responses"][i])
            counts.append(saved["counts"][i])
    np.savez_compressed(out / "mutant_assays.npz", revision=REV, runs=runs,
                        cytokine=xs, keys=KEYS, responses=curves, counts=counts, seed=1129)
    print(f"Wrote {out / 'mutant_assays.npz'}")


if __name__ == "__main__":
    main(sys.argv[1:])
