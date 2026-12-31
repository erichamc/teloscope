# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Local scarcity response with an own-signal veto and an age-structured population closure."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
FIELD_AT_16 = np.array([7.5117326, 7.306764])
DECAY = np.exp(-1.)
FLUX = FIELD_AT_16 * np.expm1(1.) / 16
CLOCK = 22
CAPACITY = 32
FOLDS = np.array([.25, .5, 1., 2., 4.])


def requests(xp, concentration, index, *, block_blind_division=True):
    """Hourly Bernoulli request probabilities using two perceived extracellular ligands."""
    u = concentration[..., index] / FIELD_AT_16[index]
    v = concentration[..., 1-index] / FIELD_AT_16[1-index]
    deficit = (v-u) / xp.maximum(v+u, 1e-7)
    gate = xp.minimum(1., 4*u) if block_blind_division else 1.
    birth = gate * xp.minimum(1., 2*xp.maximum(deficit-.04, 0.))
    death = xp.minimum((.4, .3)[index], .7*xp.maximum(-deficit-.04, 0.))
    if index == 1:
        death = death*xp.minimum(1., 4*v)
    return birth, death


def model_samplers(env, sampled, *, block_blind_division=True):
    """Drop-in local rule; the native simulator applies perception, clocks and capacity."""
    import jax
    import jax.numpy as jnp
    from biomarl.agents.policies.biopolicy import _canonical_action_slices
    samplers = {}
    for t in sampled:
        static = env.type_static[t]
        width = sum(static.action_dims.values())
        sl = _canonical_action_slices(dict(static.action_dims), 0)
        def sample(params, obs, tf, rec, population, mutation, keys, *, kind=t, width=width, sl=sl):
            actions = jnp.zeros((*obs.shape[:2],width),jnp.float32)
            if kind in ("A","B"):
                index = ("A","B").index(kind)
                birth,death = requests(jnp, obs, index, block_blind_division=block_blind_division)
                dk = jax.vmap(lambda k: jax.random.split(k,2))(keys)
                draw = jax.vmap(jax.random.bernoulli)
                for i,(head,prob) in enumerate((("p_birth",birth),("p_die",death))):
                    actions = actions.at[...,sl[head]].set(draw(dk[:,i],prob)[...,None])
                flux = FLUX[index]
                actions = actions.at[...,sl["sec_release"]].set(flux/(1.-flux))
            return dict(actions=actions,tf_next=tf,rec_act=jnp.zeros_like(rec))
        samplers[t]=sample
    return samplers


def collect(fold):
    # Age classes 0..21 and mature. Resets sample initial elapsed division time U[0,22).
    init = np.stack(np.meshgrid(np.arange(1,33),np.arange(1,33),indexing="ij"),axis=-1)
    ages = np.zeros((*init.shape,CLOCK+1))
    ages[...,:CLOCK]=init[...,None]/CLOCK
    signal = np.zeros(init.shape)
    support = np.zeros((32,32),np.int64)
    q = FLUX*np.array([fold,1.])
    for hour in range(120):
        counts = ages.sum(-1)
        bins = np.floor(counts+.5).astype(int)
        keep = ((bins>=1)&(bins<=32)).all(-1)
        np.add.at(support,(bins[...,0][keep]-1,bins[...,1][keep]-1),1)
        birth,death = (np.stack(x,-1) for x in zip(*(requests(np,signal,t) for t in (0,1))))
        # Each dividing cell survives and enters age 0 with its newborn.
        # Age-independent deaths act before eligible survivors' divisions.
        survivors=ages*(1.-death[...,None])
        daughters=np.minimum(survivors[...,-1]*birth,np.maximum(CAPACITY-survivors.sum(-1),0.))
        following=np.zeros_like(ages)
        following[...,0]=2*daughters
        following[...,1:CLOCK]=survivors[...,:CLOCK-1]
        following[...,-1]=survivors[...,-2:].sum(-1)-daughters
        np.testing.assert_allclose(following.sum(-1),survivors.sum(-1)+daughters,atol=1e-12)
        ages=following
        signal = DECAY*(signal+q*counts)
    end=ages.sum(-1)
    return support,end[...,0]/end.sum(-1),end


def main():
    snapshots=[collect(k) for k in FOLDS]
    support,frac,end=(np.stack(x) for x in zip(*snapshots))
    assert np.all((end>=0)&(end<=32.000001)) and np.isfinite(frac).all()
    np.savez_compressed(HERE/"tuning.npz",qA_fold=FOLDS,support=support,final_fraction=frac,
                       mean_final_fraction=frac.mean((1,2)),final_counts=end,
                       occupancy_outside_positive_bins=120*1024-support.sum((1,2)))
    print(frac.mean((1,2)),support.sum((1,2)))


if __name__ == "__main__":
    main()
