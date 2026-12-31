# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Localize the effect of over-reading short signal in poor cells, spatially and in time."""
import argparse
import json

import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS
from feedback_tests import metrics
from replay import HERE, build

NAMES = ("poor_any", "poor_weak", "poor_strong")
WINDOWS = {"all": (0,256), "init": (0,48), "growth": (48,96), "late": (96,256)}


def intervene(index, action, obs, choose, live, key):
    a = obs[..., 0]
    mean = jnp.sum(a * live) / jnp.maximum(1,live.sum())
    weak = obs[...,4] < 9.
    replace = (index==0) | ((index==1)&weak) | ((index==2)&~weak)
    changed = choose(obs.at[...,0].set(jnp.maximum(mean,a)))
    ch = jnp.array(CHANNELS)
    return action.at[...,ch].set(jnp.where(replace[...,None],changed[...,ch],action[...,ch]))


def run(start,end,out,small):
    replay=build("reference",True,action_intervention=intervene,intervention_names=NAMES)
    records=[]
    for seed in range(start,end+1):
        row = dict(seed=seed)
        base = replay(seed,"native",0,256)
        row["native"] = metrics(base)
        for cond in NAMES:
            for name,window in WINDOWS.items():
                if name!="all" and (cond!="poor_any" or small):
                    continue
                r = replay(seed,cond,*window)
                z = metrics(r)
                z["early_high_pop"]=[int(np.count_nonzero(r["prev"][h] & (9.75-r["before"][h,:,0]>1.25))) for h in (24,48,72,96,120)]
                row[cond+"/"+name]=z
        records.append(row)
        print(seed, [round(v["fraction_half"],2) for v in row.values() if isinstance(v,dict)],flush=True)
    (HERE/out).write_text(json.dumps(records,indent=1)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("start",type=int)
    ap.add_argument("end",type=int)
    ap.add_argument("output")
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    run(args.start,args.end,args.output,args.small)
