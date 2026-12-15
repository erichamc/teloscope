# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Verified native comparison of the clean model and learned policy on fresh culture seeds."""
import copy
import sys
import shutil
import tempfile
from pathlib import Path
import numpy as np
from model import HERE, PER_CELL, RETENTION, FOLDS, local_rule

TASK = HERE.parents[3] / "experiments/population_ratio"
sys.path.insert(0, str(HERE.parent))
from replay import checkpoint


def run():
    path, digest = checkpoint("clean")
    stored = TASK/".biomarl-workspace/ratio-runtimes"/digest
    with tempfile.TemporaryDirectory() as td:
        temp = Path(td)
        excluded = {"viz/styleguide_README.md", "analysis/planning_analysis_module_spec.md",
                    "train/symbolic_proposals/README.md"}
        def ignore(folder, names):
            return [n for n in names if n == "__pycache__" or
                    str((Path(folder)/n).relative_to(stored/"biomarl")) in excluded]
        shutil.copytree(stored/"biomarl",temp/"biomarl",ignore=ignore)
        shutil.copy(stored/"pyproject.toml",temp/"pyproject.toml")
        sys.path[:0] = [str(temp),str(TASK/"src"),str(TASK/"launches/ratio-field-controllers-20261114/bundle")]
        from biomarl.workspace import runtime_source_digest
        assert runtime_source_digest(temp) == "sha256:"+digest
        from collect import prepare
        art, checked, sampled, learned, _ = prepare(path,"verified-runtime",{"sensing":{"clean_evaluation":True}})
        if "--knockout" in sys.argv:
            knockout = dict(mode="scale", feature_scales={"field:secA:mean":0., "field:secB:mean":0.},
                timing="initialized", per_agent_prob=.1, per_step_prob=1., allow_remutation=False)
            art, checked, sampled, learned, _ = prepare(path, "verified-runtime",
                {"sensing":{"clean_evaluation":True}}, {"observation_mutations":dict.fromkeys(("A","B"),knockout)})
            validate(art, checked, sampled, learned, False, knockout=True)
        else:
            for training in (False, True):
                validate(art, checked, sampled, learned, training)


def validate(art, checked, sampled, learned, training, knockout=False):
    import jax
    import jax.numpy as jnp
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.agents.policies.rollout import build_rollout_ops, execute_batched_policy_step
    from biomarl.agents.policies.biopolicy import _canonical_action_slices
    from biomarl.rewards.episode import build_episode_reward_fn
    from collect import generic_policy_params_for_training
    cfg=copy.deepcopy(art.experiment_config if training else checked.cfg)
    if not training:
        for t in "AB":
            cfg.types[t].init_count=None
            cfg.types[t].min_initial=cfg.types[t].max_initial=16 if knockout else 12
    params=generic_policy_params_for_training(art.training_config,art.metadata["extra"]["policy"]["params"])
    env=BioMAREnv(cfg,policy_params=params,resolved_biophysics=art.metadata["extra"]["biophysics"]["resolved"])
    assert build_episode_reward_fn(cfg,reward_registry=env.reward_registry) is None
    ops=build_rollout_ops(env,all_types=env.types,sampled_types=sampled)
    dims={t:sum(env.type_static[t].action_dims.values()) for t in env.types}
    folds=np.array([1.]) if training or knockout else FOLDS
    fresh="--fresh" in sys.argv
    n=12 if fresh else 6
    seed_base=26320 if fresh else 26310
    seeds=np.tile(np.arange(seed_base,seed_base+n),len(folds))
    gains=jnp.array(np.repeat(folds,n),dtype=jnp.float32)
    roots=jax.vmap(jax.random.PRNGKey)(seeds)
    fold=jax.vmap(jax.random.fold_in,in_axes=(0,None))
    init=jax.jit(jax.vmap(lambda k:env.reset(k)[1]))(fold(roots,1))
    assert list(env.world_static.field_names)[:2]==["secA","secB"]
    analytic={}
    for cell in sampled:
        slices=_canonical_action_slices(dict(env.type_static[cell].action_dims),0)
        def sample(_params,obs,tf,rec,_pop,_mut,keys,*,cell=cell,slices=slices):
            act=jnp.zeros(obs.shape[:2]+(dims[cell],),jnp.float32)
            if cell in ("A","B"):
                birth,death=local_rule(jnp,obs,cell)
                if "--separate-threshold" in sys.argv:
                    a, b = obs[...,0]/PER_CELL[0], obs[...,1]/PER_CELL[1]
                    d = (b-a if cell=="A" else a-b) / jnp.maximum(a+b,1.e-8)
                    birth = jnp.clip(1.5*(d-.10),0.,1.)
                pair=jax.vmap(lambda k:jax.random.split(k,2))(keys)
                draw=jax.vmap(lambda k,p:jax.random.bernoulli(k,p))
                act=act.at[...,slices["p_birth"]].set(draw(pair[:,0],birth)[...,None])
                act=act.at[...,slices["p_die"]].set(draw(pair[:,1],death)[...,None])
                flux=PER_CELL["AB".index(cell)]*(1.-RETENTION)/RETENTION
                act=act.at[...,slices["sec_release"]].set(flux/(1.-flux))
            return dict(actions=act,tf_next=tf,rec_act=jnp.zeros_like(rec))
        analytic[cell]=sample
    reward=jax.vmap(lambda s:env._compute_global_reward(s,jnp.int32(1023)))
    for controller,samplers in [("learned",learned),("model",analytic)]:
        if "--separate-threshold" in sys.argv and controller=="learned" and not fresh:
            continue
        def step(s,i):
            keys={t:fold(fold(roots,100+j),i) for j,t in enumerate(sampled)}
            nxt=execute_batched_policy_step(s,ops=ops,types_all=env.types,sampled_types=sampled,
                action_dims=dims,samplers=samplers,params_by_type=art.params_by_type,keys_by_type=keys,
                dtype=jnp.float32)["next_state"]
            counts=jnp.stack([nxt.pops[t].alive_count for t in "AB"],axis=-1)
            if not training and not knockout:
                # Amplify only the contribution secreted during this hour. No uptake or other source.
                old=s.fields[:,0]*RETENTION
                amended=nxt.fields.at[:,0].add((gains-1.)*(nxt.fields[:,0]-old))
                nxt=jax.vmap(env.rebuild_step_cache)(nxt.replace(fields=amended))
            founders=jnp.stack([nxt.pops[t].life_id[:,0] for t in "AB"],axis=-1)
            ids=jnp.stack([jnp.where(nxt.pops[t].alive[:,0],founders[:,j],-1) for j,t in enumerate("AB")],axis=-1)
            marks=jnp.stack([jnp.sum(nxt.pops[t].alive & nxt.pops[t].mutation.obs_mask.any(-1),axis=-1)
                             for t in "AB"],axis=-1)
            return nxt,(counts,nxt.fields[:,:2],ids,reward(nxt),marks)
        hours=1536 if knockout else (512 if training else 120)
        fn=jax.jit(lambda initial:jax.lax.scan(step,initial,jnp.arange(hours))[1])
        counts,fields,ids,rewards,marks=map(np.asarray,fn(init))
        total=counts.sum(-1)
        frac=np.divide(counts[...,0],total,out=np.full(total.shape,np.nan),where=total!=0)
        status="knockout" if knockout else ("training" if training else "source")
        if "--separate-threshold" in sys.argv and controller=="model":
            controller="delayed_birth"
        if fresh:
            status += "_fresh"
        np.savez_compressed(HERE/f"{status}_{controller}.npz",counts=counts,fields=fields,focal_life_id=ids,
                            reward=rewards,marked_counts=marks,qA_fold=np.repeat(folds,n),seed=seeds)
        error=np.where(total>0,abs(frac-.5),.5)
        print(status,controller,"fraction among surviving cultures",
              np.nanmean(frac[-32:].reshape(32,len(folds),n),axis=(0,2)),
              "late abs error including extinctions",error[-128 if training else -32:].mean(),
              "reward",rewards.mean(),flush=True)


if __name__=="__main__":
    run()
