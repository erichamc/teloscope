# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired death probabilities on elevated, attached cells from native rollouts."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import load_training_artifact
from biomarl.viz.animate import _policy_ctor_from_metadata

from policy import death_probability
from replay import HERE, MANIFEST, build
from shape_test import branches

HOURS = (96, 112, 128, 144)
SEEDS = range(2000, 2032)
DEST = HERE / "evidence" / "feedback-survival-response.json"


def death_readout():
    manifest = json.loads(MANIFEST.read_text())
    saved = load_training_artifact(Path(manifest["artifact"]), load_params=True,
                                  load_train_state=False, compatibility_level="replay")
    saved.require("replay")
    meta = saved.metadata["extra"]
    env = BioMAREnv(saved.experiment_config, policy_params=meta["policy"]["params"],
                    resolved_biophysics=meta["biophysics"]["resolved"])
    module = _policy_ctor_from_metadata(saved)(env, "A")
    _, initial = env.reset(jax.random.PRNGKey(0))
    inner = initial.pops["A"].biochem
    assert inner.rec.shape[-1] == 0
    ts = env.type_static["A"]
    assert ts.action_dims["tf_dt"] == ts.action_dims["tf_sigma"] == 0
    fixed_tf = inner.tf[0]
    assert np.all(np.asarray(inner.tf)[np.asarray(initial.pops["A"].alive)] == np.asarray(fixed_tf))
    weights = {"params":saved.params_by_type["A"]}
    assert not saved.training_config.deterministic_birth_death
    mask = jnp.arange(14) == 11

    @jax.jit
    def read(obs):
        empty = jnp.zeros((len(obs),0), dtype=obs.dtype)
        tf = jnp.broadcast_to(fixed_tf,(len(obs),len(fixed_tf)))
        def prob(value):
            act = jnp.zeros((len(obs),14),dtype=obs.dtype).at[:,11].set(value)
            logp = module.apply(weights, obs, tf, empty, act,
                                method=module.log_prob, action_score_mask=mask)
            return jnp.exp(logp)
        return jnp.stack((prob(0.),prob(1.),death_probability(obs)),axis=-1)
    @jax.jit
    def sample_native(obs,key):
        tf = jnp.broadcast_to(fixed_tf,(len(obs),len(fixed_tf)))
        rec = jnp.zeros((len(obs),0), dtype=obs.dtype)
        actions,_ = module.apply(weights,obs,tf,rec,rng=key,method=GenericPolicy.actor_sample)
        return actions
    return read,sample_native


def native_sample(sample_native):
    run = build("reference",True)
    sample = []
    for seed in SEEDS:
        r = run(seed,"native",0,256)
        # Check the fixed growing-cell type inputs against every sampled native
        # death and division at the chosen hours, with exactly the replay keys.
        key,_ = jax.random.split(jax.random.PRNGKey(seed))
        for t in range(max(HOURS)+1):
            key,actor_key,_=jax.random.split(key,3)
            if t in HOURS:
                live=r["prev"][t]
                replayed=np.asarray(sample_native(r["obs"][t], actor_key))
                np.testing.assert_array_equal(replayed[live,10:12],r["action"][t,live,10:12])
        cells=[]
        count={"n":0,"ready":0,"ready_surviving_request":0,"births":0,
               "natural_deaths":0}
        for t in HOURS:
            blocks = branches(r,t)
            if not blocks:
                continue
            i = np.concatenate(blocks)
            # Preserve the observed angle when changing the broad gradient's length.
            i=i[r["obs"][t,i,3]>0.]
            if not len(i):
                continue
            cells.append(r["obs"][t,i])
            ready = r["age"][t,i]>=21
            request = r["action"][t,i,10]>.5
            dead = r["death"][t,i]
            birth = r["birth"][t,i]
            assert not np.any(birth & (~ready | ~request | dead))
            count["n"]+=len(i)
            count["ready"]+=int(ready.sum())
            count["ready_surviving_request"]+=int((ready&request&~dead).sum())
            count["births"]+=int(birth.sum())
            count["natural_deaths"]+=int(dead.sum())
        sample.append((seed,np.concatenate(cells) if cells else np.empty((0,6),np.float32),count))
    return sample


def main():
    read,sample_native=death_readout()
    sample=native_sample(sample_native)
    allobs=np.concatenate([obs for _,obs,_ in sample])
    # The central 90% sets the displayed short range. Report both quartile
    # lengths of the broad gradient in the native cell population.
    short=np.linspace(*np.quantile(allobs[:,0],[.05,.95]),25)
    lengths=np.quantile(allobs[:,3],[.25,.75])
    def compare(obs):
        # Fixed batch size across conditions and seeds keeps compilation bounded.
        obs=np.pad(obs,((0,256-len(obs)),(0,0)),mode="edge")
        sampled=np.asarray(read(obs))
        np.testing.assert_allclose(sampled[:,0]+sampled[:,1],1.,atol=2e-6)
        return sampled[:,1:]
    cases=[]
    for seed,obs,counts in sample:
        curves=np.zeros((2, len(lengths),len(short)))
        actual=np.zeros(2)
        for at in range(0,len(obs),256):
            block=obs[at:at+256]
            actual+=compare(block)[:len(block)].sum(axis=0,dtype=float)
            for g, length in enumerate(lengths):
                changed=block.copy()
                # Dot and signed cross product scale with the broad vector.
                changed[:,3:6] *= (length/block[:,3])[:,None]
                for j,a in enumerate(short):
                    changed[:,0]=a
                    curves[:,g,j]+=compare(changed)[:len(block)].sum(axis=0,dtype=float)
        cases.append(dict(seed=seed, counts=counts, native_expected=actual.tolist(), risk_sums=curves.tolist()))
    counts=np.array([r["counts"]["n"] for r in cases])
    values=np.array([r["risk_sums"] for r in cases])
    mean=values.sum(0)/counts.sum()
    rng=np.random.default_rng(8791)
    indices=rng.integers(0,len(cases),(5000,len(cases)))
    sample_means=values[indices].sum(1)/counts[indices].sum(1)[:,None,None,None]
    ci=np.quantile(sample_means,[.025,.975],axis=0)
    broad_difference=mean[:,1]-mean[:,0]
    broad_ci=np.quantile(sample_means[:,:,1]-sample_means[:,:,0],[.025,.975],axis=0)
    DEST.write_text(json.dumps(dict(
        hours=HOURS, short_levels=short.tolist(), long_gradient_lengths=lengths.tolist(),
        actors=["learned","symbolic"], counts={k:sum(x["counts"][k] for x in cases) for k in cases[0]["counts"]},
        mean=mean.tolist(), ci=ci.tolist(), broad_difference=broad_difference.tolist(),
        broad_difference_ci=broad_ci.tolist(), seeds=cases),indent=1)+"\n")
    print(DEST, int(counts.sum()), lengths, short[[0,-1]], mean[:,:,[0,12,24]], flush=True)


if __name__=="__main__":
    main()
