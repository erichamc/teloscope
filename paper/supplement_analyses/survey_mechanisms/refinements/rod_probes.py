# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Perturb local A/B gradient geometry at one fate head in an established rod."""
from itertools import combinations

import jax
import jax.numpy as jnp

PAIRS = tuple(combinations(range(6),2))


def alter(obs, mode, birth):
    if mode == "sham":
        return obs
    if mode == "balance":
        # Reduce the two contact direction vectors to one quarter of their magnitude.
        # Totals and chemical gradients are held fixed at this decision.
        scales = (.25, .25, 1., 1., 1., 1.)
        products = [scales[i]*scales[j] for i,j in PAIRS]
        return obs * jnp.asarray([1.]*6 + list(scales) + products + products, dtype=obs.dtype)
    # In the frame of rising A, B has components (A·B, A×B)/|A|.
    # Impose a nonpositive parallel component at birth or perpendicular component at death.
    col = 21 if birth else 36
    if mode == "pair":
        return obs.at[:, col].set(-jnp.abs(obs[:, col]))
    norm = obs[:,8]
    def in_a_frame(i):
        if i == 2:
            return norm, jnp.zeros_like(norm)
        k = PAIRS.index(tuple(sorted((2,i))))
        return obs[:,12+k]/jnp.maximum(norm,1e-6), (1 if i>2 else -1)*obs[:,27+k]/jnp.maximum(norm,1e-6)
    bx,by = in_a_frame(3)
    bx,by = (-jnp.abs(bx),by) if birth else (bx,-jnp.abs(by))
    changed = obs
    for k,(i,j) in enumerate(PAIRS):
        if 3 in (i,j):
            x,y = in_a_frame(j if i==3 else i)
            changed = changed.at[:,12+k].set(x*bx+y*by)
            changed = changed.at[:,27+k].set((1 if i==3 else -1)*(bx*y-by*x))
    return jnp.where(((norm>1e-6)&(obs[:,col]>0))[:,None], changed, obs)


def install(study, worker, env, artifact, controller, condition):
    _, mode, fate = condition.split("_")
    birth = fate == "birth"
    head = 16 if birth else 17
    if controller is None:
        train = artifact.training_config
        config = artifact.metadata["extra"]["policy"]
        ctor = worker.build_policy_ctor(kind=config["kind"], params=worker.generic_policy_params_for_training(train,config["params"]))
        actor = worker.configure_generic_policy_for_mappo(ctor(env,"A"),train)
        def commands(obs, pop, key):
            return actor.apply({"params":artifact.params_by_type["A"]}, obs, pop.biochem.tf, pop.biochem.rec,
                               rng=key,method=worker.GenericPolicy.actor_sample,
                               deterministic_birth_death=train.deterministic_birth_death)[0][:,head]
    else:
        def commands(obs, pop, key):
            return controller.actions("A",obs,pop.biochem.tf,pop.biochem.rec,key)["p_birth" if birth else "p_die"][:,0]

    def post(env,state,obs,actions,key,time,condition):
        def perturb(packet):
            pop = state.pops["A"]
            sensed = obs["A"]
            if mode in ("shuffleA", "shuffleLevelA"):
                # Permute one scalar among cells of the same graph degree in this world.
                distance2 = jnp.square(pop.pos[:,None,:] - pop.pos[None,:,:]).sum(-1)
                degree = ((distance2 <= .55**2) & pop.alive[None,:]).sum(1) - 1
                valid = pop.alive & (sensed[:,8] > 1.e-7)
                group = jnp.where(valid, degree, len(degree)+1)
                recipients = jnp.argsort(group, stable=True)
                donors = jnp.lexsort((jax.random.uniform(jax.random.fold_in(key, 103), group.shape), group))
                donor = donors[jnp.argsort(recipients)]
                if mode == "shuffleLevelA":
                    changed = sensed.at[:,2].set(sensed[donor,2])
                else:
                    scale = sensed[donor,8] / jnp.maximum(sensed[:,8], 1.e-7)
                    cols = jnp.array([off+k for off in (12,27) for k,pair in enumerate(PAIRS) if 2 in pair])
                    changed = sensed.at[:,8].set(sensed[donor,8]).at[:,cols].multiply(scale[:,None])
                changed = jnp.where(valid[:,None], changed, sensed)
            else:
                changed = alter(sensed,mode,birth)
            value = commands(changed,pop,key)
            return packet.at[:,head].set(value.astype(packet.dtype))
        return {"A":jax.lax.cond(time>=160,perturb,lambda packet:packet,actions["A"])}
    study.post_actions = post
