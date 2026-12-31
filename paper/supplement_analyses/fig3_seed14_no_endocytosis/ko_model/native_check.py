# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the policy trained with loss of own-signal sensing while the A signal released per cell is scaled.

    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/ko_model/native_check.py

Six cultures run for 120 h from each of four starting compositions at each of five multipliers of A secretion,
without sensing mutations. The hourly counts and signal concentrations are saved in tuning_learned.npz. The
symbolic policy of model.py is not changed or fitted here.
"""
import argparse
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import checkpoint, in_framework, prepare

TYPES = ("A", "B")


def run(out=HERE):
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step
    path, _ = checkpoint("ab-ko")
    art, env, sampled, samplers, _ = prepare(path, {"sensing": {"clean_evaluation":True}})
    assert all(env.cfg.types[t].max_initial == 0 for t in env.types if t not in TYPES)
    ops = build_rollout_ops(env, all_types=env.types, sampled_types=sampled)
    dims = {t: sum(env.type_static[t].action_dims.values()) for t in env.types}
    starts = [(12,12),(16,16),(8,24),(24,8)]
    arms = [(a,b,fold) for a,b in starts for fold in [.25,.5,1.,2.,4.]]
    seeds = list(range(26320,26326))
    duration = 120
    cases = [[a,b,f,s] for a,b,f in arms for s in seeds]
    a,b,f,s = np.array(cases).T
    keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(s, jnp.uint32))
    fold_in = jax.vmap(jax.random.fold_in, in_axes=(0,None))
    # The cultures of one starting composition are reset together, in the order of the cases.
    groups = []
    for start in starts:
        chosen = np.flatnonzero((a == start[0]) & (b == start[1]))
        assert np.all(np.diff(chosen) == 1) and chosen[0] == sum(len(g.fields) for g in groups)
        for t, n in zip(TYPES, start):
            env.cfg.types[t].init_count = None
            env.cfg.types[t].min_initial = env.cfg.types[t].max_initial = n
        groups.append(jax.jit(jax.vmap(lambda k:env.reset(k)[1]))(fold_in(keys,1)[chosen]))
    initial = jax.tree.map(lambda *x: jnp.concatenate(x), *groups)
    for i,t in enumerate(TYPES):
        np.testing.assert_array_equal(initial.pops[t].alive_count, (a,b)[i])
    def step(curr,h):
        src = execute_batched_policy_step(curr,ops=ops,types_all=env.types,sampled_types=sampled,action_dims=dims,
                      samplers=samplers,params_by_type=art.params_by_type,
                      keys_by_type={t:fold_in(fold_in(keys,100+i),h) for i,t in enumerate(sampled)},dtype=jnp.float32)
        nxt=src["next_state"]
        data={}
        # With no uptake, world decay follows deposition. Scale only fresh A efflux.
        efflux=nxt.field_efflux["A"][...,0].astype(jnp.float32).sum(1)
        nxt=nxt.replace(fields=nxt.fields.at[:,0].add(jnp.exp(-1.)*(f-1)*efflux))
        nxt=jax.vmap(env.rebuild_step_cache)(nxt)
        data["fields"]=curr.fields[:,:2]
        for t in TYPES:
            pop=curr.pops[t]
            data["count"+t]=pop.alive_count
            marked=jnp.any(pop.mutation.obs_mask,axis=-1)
            data["marked"+t]=jnp.sum(marked & pop.alive,axis=1)
        return nxt,data
    final,data=jax.jit(lambda st:jax.lax.scan(step,st,jnp.arange(duration)))(initial)
    result={k:np.asarray(v) for k,v in data.items()}
    for t in TYPES:
        result["final"+t]=np.array(final.pops[t].alive_count)
        result["final_marked"+t]=np.asarray((jnp.any(final.pops[t].mutation.obs_mask,-1)&final.pops[t].alive).sum(1))
    result["cases"]=cases
    assert np.isfinite(result["fields"]).all()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"tuning_learned.npz",**result)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out",type=Path,default=HERE,help="Folder for tuning_learned.npz.")
    p.add_argument("--replay",action="store_true",help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.replay:
        run(args.out)
    else:
        in_framework(__file__,["--out",args.out.resolve()],"ab-ko")
