# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Verify matched finite responses and whole-episode consequences of the gradient mixture."""
import argparse
import json
from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from confirm import CENTERS
from feedback_source_curves import (DELTA_A, FRACTIONS, HOUR, LONG_SCALES, SHORT_SCALES,
                                   conditions, extract, probe, summarize)
from feedback_source_discovery import CHANNELS
from feedback_source_mixture import MODES, controller
from feedback_summary import estimate
from illustrated_rollouts import FRAMES, OUT, frames, metrics
from policy import actions as published
from replay import HERE, build

SEEDS=tuple(range(2048,2080))


def mean_reading(index,action,obs,choose,live,key):
    del key
    a=obs[...,0]
    mean=jnp.sum(jnp.where(live,a,0.))/jnp.maximum(live.sum(),1)
    ch=jnp.array(CHANNELS)
    changed=choose(obs.at[...,0].set(mean))
    return action.at[...,ch].set(jnp.where(index==0,changed[...,ch],action[...,ch]))


@partial(jax.jit,static_argnames=("mode",))
def counterfactual(obs,mode):
    decide=controller(mode)
    inputs=conditions(obs)
    readouts=jax.vmap(lambda z: decide(z[0],jax.random.PRNGKey(0),"A")[:,jnp.array(CHANNELS)])(inputs)
    return jnp.moveaxis(readouts,0,1)


def local():
    sim=build("reference",True,fate_probe=probe)
    rows=[]
    for seed in SEEDS:
        r=sim(seed,"native",0,256)
        obs=r["obs"][HOUR]
        live=r["prev"][HOUR]
        np.testing.assert_array_equal(np.any(obs!=0.,axis=-1),live)
        store=r["store"][HOUR,:,0]
        row={"seed":seed}
        row["reference"]=extract(r["probe"][HOUR],obs,live,store,r["flux"][HOUR,:,0])
        for mode in MODES:
            values=np.asarray(counterfactual(obs[None],mode))
            row[mode]=extract(values,obs,live,store,None)
        # Compare full native action arrays, including unaffected heads.
        test_key=jax.random.PRNGKey(seed)
        original=np.asarray(published(obs,test_key,"A"))
        np.testing.assert_array_equal(np.asarray(controller("published")(obs,test_key,"A")),original)
        revised=np.asarray(controller("regulated")(obs,test_key,"A"))
        np.testing.assert_array_equal(np.delete(revised,[4,8],axis=1),np.delete(original,[4,8],axis=1))
        assert ((revised[:,[4,8]]>=0)&(revised[:,[4,8]]<=1)).all()
        rows.append(row)
        print("matched",seed,flush=True)
    summaries={}
    for name in ("reference",*MODES):
        c={}
        c["dose"]=summarize(rows,name,"dose_sum","n_dose")
        c["shortage"]=summarize(rows,name,"shortage_sum","n_shortage")
        for label,measure,idx,first,last,count in (
            ("dose_full_minus_quarter","dose_sum",DELTA_A.index(1.),0,1,"n_dose"),
            ("quarter_long_minus_original","shortage_sum",len(FRACTIONS)-1,LONG_SCALES.index(.25),
             LONG_SCALES.index(1.),"n_shortage")):
            values=[np.asarray(r[name][measure]) for r in rows]
            c[label]=estimate([v[first,idx]-v[last,idx] for v in values],[r[name][count] for r in rows])
        summaries[name]=c
    result=dict(seeds=list(SEEDS),hour=HOUR,counts={k:sum(r["reference"][k] for r in rows)
                for k in ("n_dose","n_shortage")},delta_a=DELTA_A,short_scales=SHORT_SCALES,
                long_scales=LONG_SCALES,fraction_of_natural_shortage=FRACTIONS,summary=summaries,episodes=rows)
    (OUT/"mixture-local.json").write_text(json.dumps(result,indent=1)+"\n")


def make_run(mode):
    options=dict(action_intervention=mean_reading,intervention_names=("source_at_living_mean",))
    if mode=="reference":
        return build("reference",True,**options)
    with patch("policy.actions",controller(mode)):
        return build("symbolic",True,**options)


def rollouts():
    stats={seed:{} for seed in SEEDS}
    bank={seed:{} for seed in SEEDS}
    for mode in ("reference",*MODES):
        sim=make_run(mode)
        arms=(("native",mode),)
        if mode in ("regulated","published","reference"):
            arms+=(("source_at_living_mean",mode+"_mean"),)
        for seed in SEEDS:
            for intervention,name in arms:
                r=sim(seed,intervention,0,256)
                summary=metrics(r,0)
                summary["reach3"]=int(summary["peak"]>=3.)
                stats[seed][name]=summary
                if name in (*MODES,"regulated_mean","reference"):
                    timeline=[0., *[round(float(x),3) for x in r["height"][3::4]]]
                    label="native" if name=="regulated" else name
                    bank[seed][label]=dict(frames=frames(r),height=timeline)
        print("completed",mode,flush=True)
    result={}
    for arm in stats[SEEDS[0]]:
        result[arm]={}
        for k in stats[SEEDS[0]][arm]:
            result[arm][k]=estimate([stats[seed][arm][k] for seed in SEEDS])
    contrasts={}
    for left,right in (("regulated","no_broad"),("regulated","no_short"),
                       ("regulated","published"),("regulated","reference"),
                       ("regulated_mean","regulated"),("published_mean","published"),
                       ("reference_mean","reference")):
        contrasts[left+"_minus_"+right]={k:estimate([stats[s][left][k]-stats[s][right][k] for s in SEEDS])
                                        for k in result[left]}
    (OUT/"mixture.json").write_text(json.dumps(dict(seeds=stats,summary=result,contrasts=contrasts),indent=1)+"\n")
    data=dict(hours=FRAMES,base_x=CENTERS.tolist(),seeds=bank)
    (OUT/"mixture-frames.js").write_text("window.budReplays ??= {};\nwindow.budReplays.mixture="+
                                       json.dumps(data,separators=(",",":"))+";\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement",choices=("local","rollouts"))
    choice=parser.parse_args().measurement
    OUT.mkdir(parents=True,exist_ok=True)
    (local if choice=="local" else rollouts)()
