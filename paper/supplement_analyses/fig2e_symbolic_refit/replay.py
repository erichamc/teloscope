# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the published symbolic policy of population size control beside the trained policy.

The coefficients of [fit.json](fit.json) are the published fit and are read as saved. This program evaluates the
trained actor on the held-out cytokine grid, then simulates eight cultures for 350 hours at each scale k of the
proliferation and death midpoints, once with the symbolic policy and once with the trained policy as a control.

    uv run --locked --group paper python paper/supplement_analyses/fig2e_symbolic_refit/replay.py [--out DIR]

The scales are replayed in parallel, each in its own process, in the framework of the trained run.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "tasks/population_size/runs/naive"
SCALES = (1, 5, 10, 14, 18)
EPISODES = 8
HOURS = 350
SEED = 1


def configure(cfg):
    field = cfg.world.fields["target"]
    field.init_min = field.init_max = 12
    cfg.types["A"].max_agents = 256


def model(pars, scale):
    """One fitted head as an expression of the cytokine x, with its midpoints multiplied by the scale."""
    import numpy as np
    from biomarl.analysis.types import SymbolicModel

    expr = str(float(pars[0]))
    for gain, midpoint, slope in np.asarray(pars[1:]).reshape(-1, 3):
        expr += f" + ({gain!s})*sigmoid(({slope!s})*(log(maximum(x,1e-12))-({np.log(midpoint*scale)!s})))"
    return SymbolicModel(expression=expr, params={"expression_sanitized": expr,
                         "sanitized_feature_names": ["x"], "raw_feature_names": ["obs[0]"]}, score=None)


def cell_counts(env, act, params):
    """Cells alive after each hourly transition in every culture, for a policy given as a function of a culture."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step

    ops = build_rollout_ops(env, all_types=("A",), sampled_types=("A",))

    def sample(params, obs, tf, rec, pop, policy_mutation, keys):
        def culture(key, obs, tf, rec, pop, policy_mutation):
            out = act(params, obs, tf, rec, pop, key, policy_mutation)
            zeros = jnp.zeros((obs.shape[0], 1), dtype=obs.dtype)
            cid = out.get("cid", {})
            return {"actions": out["packed_action"], "values": zeros, "logp": zeros, "entropy": zeros,
                    "tf_next": jnp.asarray(cid.get("tf_post", tf)),
                    "rec_act": jnp.asarray(cid.get("rec_act", jnp.zeros_like(rec)))}
        return jax.vmap(culture)(keys, obs, tf, rec, pop, policy_mutation)

    rng, reset_key = jax.random.split(jax.random.PRNGKey(SEED))
    state = jax.jit(jax.vmap(lambda key: env.reset(key)[1]))(jax.random.split(reset_key, EPISODES))
    _, rollout_key = jax.random.split(rng)

    def advance(carry, _):
        state, key = carry
        _, step_key = jax.random.split(key)
        next_key, policy_key = jax.random.split(step_key)
        step = execute_batched_policy_step(
            state, ops=ops, types_all=("A",), sampled_types=("A",),
            action_dims={"A": int(sum(env.type_static["A"].action_dims.values()))}, samplers={"A": sample},
            params_by_type=params, keys_by_type={"A": jax.random.split(policy_key, EPISODES)}, dtype=jnp.float32)
        return (step["next_state"], next_key), step["next_state"].pops["A"].alive.sum(axis=-1)

    _, counts = jax.jit(lambda state, key: jax.lax.scan(advance, (state, key), None, length=HOURS))(state, rollout_key)
    return np.asarray(counts, dtype=np.int64).T


def measure(scale, out):
    """Replay one scale, and for the first also evaluate the actor on the held-out grid. Runs in its own process."""
    import jax
    import numpy as np
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.analysis.policy_probe import load_artifact, prepare_env_and_adapters
    from biomarl.analysis.symbolic import (
        PolicyProfile, SymbolicPolicyAdapter, SymbolicPolicyResult, _build_action_slices, _evaluate_policy_profiles,
    )

    fit = json.loads((HERE / "fit.json").read_text())
    assert fit["target"] == 12
    env, adapters, params, dims_meta, meta = prepare_env_and_adapters(load_artifact(RUN), exp_cfg_override=configure)
    dims, move_dim = dims_meta["A"]
    ts = env.type_static["A"]
    assert env.step_unit == "hour" and env.step_duration == 1
    assert (ts.N, ts.pulse_max_alive) == (256, 24)

    def probe(x, seed):
        """The actor's mean outputs along the cytokine axis, with every other input as in one founder cell."""
        _, state = env.reset(jax.random.PRNGKey(seed))
        pop = state.pops["A"]
        idx = np.flatnonzero(np.asarray(pop.alive))[0]
        def repeat(row):
            return np.repeat(np.asarray(row)[None, :], len(x), axis=0)
        obs = repeat(env._observe_pack(state)["A"][idx])
        assert obs[0, 1] == 12
        obs[:, 0] = x
        return _evaluate_policy_profiles(adapters["A"], params["A"], ts, dims, move_dim, meta,
            obs, repeat(pop.biochem.tf[idx]), repeat(pop.biochem.rec[idx]), repeat(env.population_pack(state)))

    grid = np.unique(np.r_[np.linspace(0, 4, 513), np.geomspace(4, 64, 129)])
    validate = (grid[1:] + grid[:-1]) / 2
    arrays = {}
    if scale == SCALES[0]:
        arrays = dict(probe_grid=grid, validation_grid=validate,
                      **{"actor_" + key: value for key, value in probe(validate, 31).items()})

    responses = probe(grid, 11)
    profiles = {key: PolicyProfile(key, grid, responses[key], model(pars, scale if key.startswith("p_") else 1))
                for key, pars in fit["parameters"].items()}
    symbolic = SymbolicPolicyAdapter.from_symbolic_result(
        SymbolicPolicyResult(RUN, "A", profiles, {}), dims=dims, move_dim=move_dim, rec_dim=ts.R,
        spatial_dim=ts.D, feature_names=["obs[0]"])

    def symbolic_policy(params, obs, tf, rec, pop, key, policy_mutation):
        return symbolic.sample_actions(params, obs, tf, rec, population_vec=pop, rng=key)

    def trained_policy(params, obs, tf, rec, pop, key, policy_mutation):
        """The trained actor, with proliferation and death read at the cytokine divided by the scale."""
        policy = adapters["A"]._policy
        def sample(cues):
            return policy.apply({"params": params}, cues, tf, rec, population_vec=pop,
                                policy_mutation=policy_mutation, rng=key, method=GenericPolicy.actor_sample)
        action, extra = sample(obs)
        if scale != 1:
            shifted, _ = sample(obs.at[:, 0].divide(scale))
            for name in ("p_birth", "p_die"):
                sl = _build_action_slices(dims, move_dim)[name]
                action = action.at[:, sl].set(shifted[:, sl])
        return {"packed_action": action, "cid": {"tf_post": extra.get("tf_next", tf), "rec_act": extra["rec_act"]}}

    np.savez(out / f"scale_{scale}.npz", symbolic=cell_counts(env, symbolic_policy, params),
             learned=cell_counts(env, trained_policy, params), **arrays)


def main(argv):
    if argv[:1] == ["--measure"]:
        return measure(int(argv[1]), Path(argv[2]))
    import numpy as np
    from biomarl.release_runtime import in_runtime

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for replays.npz (default: this folder)")
    parser.add_argument("--jobs", type=int, default=4, help="Number of scales to replay at once")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    def replay(scale):
        done = in_runtime(RUN, [Path(__file__).resolve(), "--measure", scale, cache],
                          environment={"JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"The replay at scale {scale} failed")

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(replay, SCALES))
    parts = [np.load(cache / f"scale_{scale}.npz") for scale in SCALES]
    np.savez_compressed(out / "replays.npz", hours=np.arange(1, HOURS + 1), scales=SCALES,
                        symbolic=[part["symbolic"] for part in parts], learned=[part["learned"] for part in parts],
                        **{key: parts[0][key] for key in parts[0].files if key not in ("symbolic", "learned")})
    print(f"Wrote {out / 'replays.npz'}")


if __name__ == "__main__":
    main(sys.argv[1:])
