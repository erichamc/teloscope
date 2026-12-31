# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Closed-loop feedback cuts in the archived tissue. Commands use native axis order."""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from confirm import dominance
from policy import death_probability
from replay import HERE, build

NAMES = ("permute_A_source", "permute_D_source", "permute_division", "permute_death",
         "keep_A_death_quartiles", "keep_hazard_death_quartiles", "permute_A_for_A_source",
         "permute_gradients_for_A_source", "permute_A_for_death", "keep_D_death_quartiles",
         "mean_A_for_A_source", "half_local_A_for_A_source")


def permute_within(labels, noise):
    """Choose a bijection within every label, including the unused-slot label."""
    rows = jnp.argsort(labels, stable=True)
    donors = jnp.argsort(labels+noise, stable=True)
    return jnp.zeros_like(rows).at[rows].set(donors)


def quartiles(value, live):
    by_value = jnp.argsort(jnp.where(live,value,jnp.inf), stable=True)
    rank = jnp.zeros_like(by_value).at[by_value].set(jnp.arange(len(value)))
    return jnp.where(live, 4*rank//jnp.maximum(live.sum(),1), 4)


def intervene(index, action, obs, choose, live, key):
    """Permute only the named chemical information or output among living cells."""
    noise = .9*jax.random.uniform(jax.random.fold_in(key, 422), live.shape)
    all_donors = permute_within((~live).astype(int),noise)
    is_arm = lambda name: index == NAMES.index(name)
    for name, channels in (("permute_A_source",(4,6,8)), ("permute_D_source",(5,7,9)),
                           ("permute_division",(10,)), ("permute_death",(11,))):
        ch = jnp.array(channels)
        action = action.at[...,ch].set(jnp.where(is_arm(name),action[:,all_donors][:,:,ch],action[...,ch]))
    # Two kinds of cue disconnection test which inputs to the short-source
    # decision matter. A joint gradient tuple is always physically consistent.
    obs2 = obs.at[...,0].set(jnp.where(is_arm("permute_A_for_A_source") | is_arm("permute_A_for_death"),
                                       obs[:,all_donors,0], obs[...,0]))
    obs2 = obs2.at[...,2:6].set(jnp.where(is_arm("permute_gradients_for_A_source"),
                                          obs[:,all_donors,2:6], obs[...,2:6]))
    mean_a = jnp.sum(jnp.where(live,obs[0,:,0],0.))/jnp.maximum(live.sum(),1)
    obs2 = obs2.at[...,0].set(jnp.where(is_arm("mean_A_for_A_source"), mean_a,
        jnp.where(is_arm("half_local_A_for_A_source"), .5*(mean_a+obs[...,0]), obs2[...,0])))
    changed = choose(obs2)
    ch = jnp.array([4,6,8])
    interrupt_source = (is_arm("permute_A_for_A_source") | is_arm("permute_gradients_for_A_source")
                        | is_arm("mean_A_for_A_source") | is_arm("half_local_A_for_A_source"))
    action = action.at[...,ch].set(jnp.where(interrupt_source,changed[...,ch],action[...,ch]))
    action = action.at[...,11].set(jnp.where(is_arm("permute_A_for_death"),changed[...,11],action[...,11]))
    risk = death_probability(obs[0])
    for name, value in (("keep_A_death_quartiles",obs[0,:,0]), ("keep_D_death_quartiles",obs[0,:,1]),
                        ("keep_hazard_death_quartiles",risk)):
        donors = permute_within(quartiles(value,live),noise)
        action = action.at[...,11].set(jnp.where(is_arm(name),action[:,donors,11],action[...,11]))
    return action


def metrics(r):
    ids = r["prev"]
    pop = r["alive"].sum(axis=1)
    h = r["height"]
    high = (9.75-r["before"][:,:,0] > 1.25)
    ages = r["age"] >= 21
    early = slice(48,112)
    death = r["death"]
    alive = ids[early]
    fates = lambda mask: float(death[early][mask].mean()) if mask.any() else None
    ans = dict(score=float(r["reward"].mean(dtype=float)),peak=float(h.max()),
               reach3=int(h.max()>=3),fraction_half=float(np.mean(h>=4.05)),
               final_n=int(pop[-1]), final_height=float(h[-1]), min_late_n=int(pop[128:].min()),
               ever_full=float(np.mean(pop>=128)),early_deaths=int(death[early].sum()),
               early_low_death=fates(alive & ~high[early]),early_high_death=fates(alive & high[early]),
               death_rate=float(death.sum()/ids.sum()), birth_rate=float(r["births"].sum()/ids.sum()),
               qA=float(r["flux"][:,:,0][ids].mean()),qD=float(r["flux"][:,:,1][ids].mean()),
               missed_ready=int((ids & ages & ~death & (r["action"][:,:,10]>.5) & ~r["birth"].astype(bool)).sum()))
    ans["late_share"]=float(np.mean([dominance(r["pos"][t,r["alive"][t]]) for t in range(192,256,8)]))
    return ans


def experiment(actor, seeds, names, out):
    run = build(actor, True, action_intervention=intervene, intervention_names=NAMES)
    rows = []
    for seed in seeds:
        results = {}
        for name in names:
            r = run(seed, name, 0, 256)
            results[name] = metrics(r)
        rows.append(dict(seed=seed, arms=results))
        print(actor,seed, ' '.join(f'{k}={v["score"]:.3f}' for k,v in results.items()),flush=True)
    (HERE/"evidence"/out).write_text(json.dumps(rows,indent=1)+"\n")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("actor", choices=["reference","symbolic"])
    ap.add_argument("start",type=int)
    ap.add_argument("count",type=int)
    ap.add_argument("output")
    ap.add_argument("names",nargs="+",choices=["native","no_death",*NAMES])
    opts=ap.parse_args()
    experiment(opts.actor,range(opts.start,opts.start+opts.count),opts.names,opts.output)
