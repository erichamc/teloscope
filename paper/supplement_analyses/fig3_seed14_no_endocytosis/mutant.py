# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay both policies after one living A cell loses its reading of its own signal.

    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/mutant.py
    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/mutant.py --off-diagonal small
    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/mutant.py --off-diagonal large

Without an option, eight cultures of 16 A and 16 B cells run for 168 h before the loss and 512 h after it.
With --off-diagonal, the cultures start at A:B = 3:5 and one A cell loses its reading at hour zero.
"""
import argparse
from pathlib import Path

import numpy as np
from replay import CACHE, checkpoint, in_framework, prepare


OFF_DIAGONAL_STARTS = {"small": (6, 10), "medium": (12, 20), "large": (18, 30)}


def main(size=None, out=CACHE):
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step

    seeds = jnp.arange(1000, 1008, dtype=jnp.uint32)
    initial = OFF_DIAGONAL_STARTS[size] if size else (16, 16)
    induction_hour = 0 if size else 168
    case = {"observation_mutations": {"A": {"mode": "scale", "timing": "initialized",
            "feature_scales": {"field:secA:mean": 0.}, "per_agent_prob": 1.,
            "per_step_prob": 1., "allow_remutation": False}}}
    out.mkdir(parents=True, exist_ok=True)
    for condition in ("clean", "ab-ko"):
        path, _ = checkpoint(condition)
        art, env, sampled, samplers, _ = prepare(path, {"sensing": {"clean_evaluation": True}}, case)
        for t, count in zip("AB", initial):
            env.cfg.types[t].init_count = None
            env.cfg.types[t].min_initial = env.cfg.types[t].max_initial = count
        assert env.type_static["A"].has_observation_mutation
        assert env.type_static["A"].obs_spec.index("field:secA:mean") == 0
        def clear(state):
            a = state.pops["A"]
            m = a.mutation.replace(obs_mask=jnp.zeros_like(a.mutation.obs_mask),
                                   obs_val=jnp.zeros_like(a.mutation.obs_val))
            return env.rebuild_step_cache(state.replace(pops={**state.pops, "A": a.replace(mutation=m)}))

        @jax.vmap
        def induce(state, seed):
            a = state.pops["A"]
            score = jax.random.uniform(jax.random.fold_in(jax.random.PRNGKey(seed), 42), a.alive.shape)
            i = jnp.argmax(jnp.where(a.alive,score,-1.))
            m = a.mutation.replace(obs_mask=a.mutation.obs_mask.at[i,0].set(True),
                                   obs_val=a.mutation.obs_val.at[i,0].set(-1.))
            return env.rebuild_step_cache(state.replace(pops={**state.pops, "A": a.replace(mutation=m)}))

        states = jax.jit(jax.vmap(lambda s: clear(env.reset(jax.random.PRNGKey(s))[1])))(seeds)
        ops = build_rollout_ops(env, all_types=env.types, sampled_types=sampled)
        dims = {t: sum(env.type_static[t].action_dims.values()) for t in env.types}
        def read(st):
            a = st.pops["A"]
            return jnp.stack((a.alive_count,st.pops["B"].alive_count,
                              (a.alive & a.mutation.obs_mask[...,0]).sum(-1)),axis=-1)
        def step(st, h):
            keys = {t: jax.vmap(lambda s: jax.random.fold_in(jax.random.PRNGKey(s), 20000+h*len(sampled)+i))(seeds)
                    for i,t in enumerate(sampled)}
            nxt = execute_batched_policy_step(st, ops=ops, types_all=env.types, sampled_types=sampled,
                        action_dims=dims, samplers=samplers, params_by_type=art.params_by_type,
                        keys_by_type=keys, dtype=jnp.float32)["next_state"]
            return nxt, read(nxt)

        run = jax.jit(lambda st,h: jax.lax.scan(step,st,h))
        history = []
        if induction_hour:
            warm, pre = run(states, jnp.arange(induction_hour))
            assert not np.any(np.asarray(pre)[...,2])
            history.extend([read(states)[None], pre[:-1]])
        else:
            warm = states
        pert = induce(warm, seeds)
        np.testing.assert_array_equal(read(pert)[:,2], np.ones(len(seeds)))
        _, post = run(pert, jnp.arange(induction_hour, induction_hour + 512))
        series = np.concatenate([*history, read(pert)[None], post])
        assert series.shape == (induction_hour + 513, 8, 3)
        assert np.all(series[0, :, :2] == initial)
        suffix = f"_initial_KO_{size}" if size else ""
        np.savez_compressed(out / f"mutant_{condition}{suffix}.npz", series=series,
                            seeds=np.array(seeds), initial=initial, induction_hour=induction_hour)
        print(condition, series[-1].tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--off-diagonal", choices=OFF_DIAGONAL_STARTS,
                        help="Start at A:B = 3:5 and induce the mutation at hour zero.")
    parser.add_argument("--out", type=Path, default=CACHE, help="Folder for the saved series.")
    parser.add_argument("--replay", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay:
        main(args.off_diagonal, args.out)
    else:
        in_framework(__file__, ["--out", args.out.resolve()]
                     + (["--off-diagonal", args.off_diagonal] if args.off_diagonal else []))
