# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the policy trained without mutation while the A signal released per cell is scaled.

    uv run --locked --group paper python paper/supplement_analyses/fig3_seed14_no_endocytosis/clean_model/validate.py

Six cultures of 12 A and 12 B cells run for 120 h at each of five multipliers of A secretion. The counts, signal
concentrations and reward are saved in source_learned.npz. The symbolic policy of model.py is not changed or
fitted here.
"""
import argparse
import copy
import sys
from pathlib import Path
import numpy as np
from model import HERE, RETENTION, FOLDS

sys.path.insert(0, str(HERE.parent))
from replay import checkpoint, in_framework, prepare


def run(out=HERE):
    path, _ = checkpoint("clean")
    art, checked, sampled, learned, _ = prepare(path,{"sensing":{"clean_evaluation":True}})
    validate(art, checked, sampled, learned, out)


def validate(art, checked, sampled, learned, out):
    import jax
    import jax.numpy as jnp
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step
    from biomarl.rewards.episode import build_episode_reward_fn
    from biomarl.train.mappo import generic_policy_params_for_training
    cfg=copy.deepcopy(checked.cfg)
    for t in "AB":
        cfg.types[t].init_count=None
        cfg.types[t].min_initial=cfg.types[t].max_initial=12
    params=generic_policy_params_for_training(art.training_config,art.metadata["extra"]["policy"]["params"])
    env=BioMAREnv(cfg,policy_params=params,resolved_biophysics=art.metadata["extra"]["biophysics"]["resolved"])
    assert build_episode_reward_fn(cfg,reward_registry=env.reward_registry) is None
    ops=build_rollout_ops(env,all_types=env.types,sampled_types=sampled)
    dims={t:sum(env.type_static[t].action_dims.values()) for t in env.types}
    folds=FOLDS
    n=6
    seed_base=26310
    seeds=np.tile(np.arange(seed_base,seed_base+n),len(folds))
    gains=jnp.array(np.repeat(folds,n),dtype=jnp.float32)
    roots=jax.vmap(jax.random.PRNGKey)(seeds)
    fold=jax.vmap(jax.random.fold_in,in_axes=(0,None))
    init=jax.jit(jax.vmap(lambda k:env.reset(k)[1]))(fold(roots,1))
    assert list(env.world_static.field_names)[:2]==["secA","secB"]
    reward=jax.vmap(lambda s:env._compute_global_reward(s,jnp.int32(1023)))
    def step(s,i):
        keys={t:fold(fold(roots,100+j),i) for j,t in enumerate(sampled)}
        nxt=execute_batched_policy_step(s,ops=ops,types_all=env.types,sampled_types=sampled,
            action_dims=dims,samplers=learned,params_by_type=art.params_by_type,keys_by_type=keys,
            dtype=jnp.float32)["next_state"]
        counts=jnp.stack([nxt.pops[t].alive_count for t in "AB"],axis=-1)
        # Amplify only the contribution secreted during this hour. No uptake or other source.
        old=s.fields[:,0]*RETENTION
        amended=nxt.fields.at[:,0].add((gains-1.)*(nxt.fields[:,0]-old))
        nxt=jax.vmap(env.rebuild_step_cache)(nxt.replace(fields=amended))
        founders=jnp.stack([nxt.pops[t].life_id[:,0] for t in "AB"],axis=-1)
        ids=jnp.stack([jnp.where(nxt.pops[t].alive[:,0],founders[:,j],-1) for j,t in enumerate("AB")],axis=-1)
        return nxt,(counts,nxt.fields[:,:2],ids,reward(nxt))
    hours=120
    fn=jax.jit(lambda initial:jax.lax.scan(step,initial,jnp.arange(hours))[1])
    counts,fields,ids,rewards=map(np.asarray,fn(init))
    total=counts.sum(-1)
    frac=np.divide(counts[...,0],total,out=np.full(total.shape,np.nan),where=total!=0)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"source_learned.npz",counts=counts,fields=fields,focal_life_id=ids,
                        reward=rewards,qA_fold=np.repeat(folds,n),seed=seeds)
    error=np.where(total>0,abs(frac-.5),.5)
    print("source learned fraction among surviving cultures",
          np.nanmean(frac[-32:].reshape(32,len(folds),n),axis=(0,2)),
          "late abs error including extinctions",error[-32:].mean(),
          "reward",rewards.mean(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out",type=Path,default=HERE,help="Folder for source_learned.npz.")
    parser.add_argument("--replay",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.replay:
        run(args.out)
    else:
        in_framework(__file__,["--out",args.out.resolve()])
