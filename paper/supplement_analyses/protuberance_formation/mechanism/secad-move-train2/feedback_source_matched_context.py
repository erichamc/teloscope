# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Fresh paired cross-controller removal of broad information from the shortfall response.

Primary endpoint is 256-hour tall occupancy. Measure the zero-strength effect in
each controller and the paired difference of those effects (candidate minus
checkpoint). Quarter strength is a second dose; reward is secondary. Also test
removing the candidate's explicit broad term globally. A common reset pairs the
initial tissue across agents, while comparisons after reset are autonomous.
"""
import json
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS
from feedback_source_interaction import replace_response
from feedback_source_mixture import controller
from feedback_summary import estimate
from illustrated_rollouts import OUT, metrics
from replay import build

SEEDS = tuple(range(2080,2112))
DOSES = {"zero_broad":0., "quarter_broad":.25}
GLOBAL = "global_L_off"
MODES = ("reference","regulated")
OUTPUT = OUT/"matched-context.json"


def make_run(mode):
    names = (*DOSES, GLOBAL) if mode=="regulated" else tuple(DOSES)
    ch = jnp.array(CHANNELS)
    no_l = controller("no_broad")

    def intervene(index, action, obs, choose, live, key):
        # Exactly the existing additive response intervention, for both agents.
        is_context = (index==0) | (index==1)
        gain = jnp.where(index==1,.25,0.)
        altered = replace_response(jnp.where(is_context,1,-1), action, obs, choose, live,
                                   key, log_odds=False, weak_gain=gain)
        if mode=="regulated":
            # Command selection only. All other actions and randomness stay
            # native to the full candidate. The L term is removed in every cell.
            raw = no_l(obs[0],key,"A")[None,...,ch]
            altered=altered.at[...,ch].set(jnp.where(index==2,raw,altered[...,ch]))
        return altered

    options=dict(action_intervention=intervene,intervention_names=names)
    if mode=="reference":
        return build("reference",True,**options)
    with patch("policy.actions",controller("regulated")):
        return build("symbolic",True,**options)


def initial(r):
    return {k:r[k][0].copy() for k in ("before","prev","life","store","age","surf","obs","base_obs")}


def snapshot_fork(base,changed,arm):
    t=96
    for k in ("before","prev","life","store","age"):
        np.testing.assert_array_equal(changed[k][:t+1],base[k][:t+1])
    live=base["prev"][t]
    a=base["obs"][t,:,0]
    poor=live & (a<a[live].mean())
    other=[i for i in range(14) if i not in CHANNELS]
    np.testing.assert_array_equal(changed["action"][t][:,other],base["action"][t][:,other])
    if arm!=GLOBAL:
        np.testing.assert_array_equal(changed["action"][t,live&~poor],base["action"][t,live&~poor])
    else:
        np.testing.assert_array_equal(changed["action"][t,:,6],base["action"][t,:,6])
    delta=changed["flux"][t,poor,0]-base["flux"][t,poor,0]
    return dict(n=int(poor.sum()),delta_flux_sum=float(delta.sum(dtype=float)))


def episode(r):
    result=metrics(r,0)
    result["reach3"]=int(result["peak"]>=3.)
    live=r["prev"]
    hourly_pop=r["alive"].sum(1)
    # Q is the physical deposit from the entire 1-h store update; the live
    # mask refers to cells present when the secretion decision was taken.
    hourly=dict(height=r["height"],reward=r["reward"],population=hourly_pop,
                tall=(r["height"]>=4.05).astype(float),
                short_deposit=(r["flux"][:,:,0]*live).sum(1)/np.maximum(1,live.sum(1)))
    assert all(len(v)==256 for v in hourly.values())
    result["mean_population"]=float(hourly_pop.mean())
    result["mean_short_deposit"]=float(hourly["short_deposit"].mean(dtype=float))
    np.testing.assert_allclose(result["tall"],hourly["tall"].mean(),atol=1.e-9)
    np.testing.assert_allclose(result["score"],hourly["reward"].mean(dtype=float),atol=1.e-9)
    return result,hourly


def estimates(rows):
    by_mode,difference,global_compare={},{},{}
    for mode in MODES:
        arms=list(rows[0][mode])
        keys=rows[0][mode]["native"]["whole"].keys()
        per_mode={}
        for arm in arms:
            info={}
            for k in keys:
                val=np.asarray([s[mode][arm]["whole"][k] for s in rows])
                baseline=np.asarray([s[mode]["native"]["whole"][k] for s in rows])
                info[k]=dict(value=estimate(val),delta_vs_native=estimate(val-baseline))
            if arm!="native":
                f=[s[mode][arm]["fork_at_96"] for s in rows]
                info["poor_flux_delta_at_96"]=estimate([x["delta_flux_sum"] for x in f],[x["n"] for x in f])
            per_mode[arm]=info
        by_mode[mode]=per_mode
    for arm in DOSES:
        comparison={}
        explicit={}
        for k in keys:
            x=np.array([[s[m][arm]["whole"][k]-s[m]["native"]["whole"][k] for m in MODES] for s in rows])
            comparison[k]=estimate(x[:,1]-x[:,0])
            explicit[k]=estimate([s["regulated"][arm]["whole"][k]-s["regulated"][GLOBAL]["whole"][k]
                                  for s in rows])
        difference[arm]=comparison
        global_compare[arm]=explicit
    return by_mode,difference,global_compare


def main():
    rows=[{"seed":s} for s in SEEDS]
    native_initials={}
    hour_means={}
    for mode in MODES:
        arms=("native",*DOSES,GLOBAL) if mode=="regulated" else ("native",*DOSES)
        simulate=make_run(mode)
        sums={arm:{} for arm in arms}
        for row in rows:
            seed=row["seed"]
            base=simulate(seed,"native",0,256)
            state=initial(base)
            if mode=="reference":
                native_initials[seed]=state
            else:
                for k,v in state.items():
                    np.testing.assert_array_equal(v,native_initials[seed][k])
            outcome={}
            for arm in arms:
                r=base if arm=="native" else simulate(seed,arm,0,256)
                for k,v in initial(r).items():
                    np.testing.assert_array_equal(v,state[k])
                whole,hourly=episode(r)
                info=dict(whole=whole)
                if arm!="native":
                    fork=simulate(seed,arm,96,97)
                    info["fork_at_96"]=snapshot_fork(base,fork,arm)
                for key,value in hourly.items():
                    sums[arm].setdefault(key,np.zeros(256,dtype=float))
                    sums[arm][key]+=value
                outcome[arm]=info
            row[mode]=outcome
        hour_means[mode]={arm:{k:np.round(v/len(rows),7).tolist() for k,v in record.items()}
                          for arm,record in sums.items()}
        print(mode,"complete",flush=True)
    summary,difference,global_compare=estimates(rows)
    data=dict(seeds=list(SEEDS),hours=256,threshold=4.05,shortfall_reference="mean over living growing cells",
              long_gradient_strength=DOSES,raw_control_transform=True,
              difference_convention="(cut minus native) in regulated minus (cut minus native) in reference",
              interval="95% percentile bootstrap of 32 whole shared seed blocks",
              summary=summary,paired_difference_of_changes=difference,
              candidate_specific_cut_minus_global_L_off=global_compare,hourly_cohort_means=hour_means,episodes=rows)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(data,indent=1)+"\n")


if __name__=="__main__":
    main()
