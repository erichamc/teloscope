# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Match direction reversals by count and transverse motor amplitude at each native state."""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from feedback_motion import metrics
from replay import HERE, build


NAMES = ("matched_long", "matched_short")
BIN_WIDTH = .01
N_BINS = 32


def cut(index, action, obs, choose, live, key):
    del choose
    q = action[0,:,-1]
    eligible = live & (jnp.abs(q)>1e-7)
    long = obs[0,:,3]>obs[0,:,2]
    bins = jnp.minimum((jnp.abs(q)/BIN_WIDTH).astype(int),N_BINS-1)
    labels = jnp.where(eligible,2*bins+long,2*N_BINS)
    counts = jnp.bincount(labels,length=2*N_BINS+1)
    quota = jnp.min(counts[:-1].reshape(N_BINS,2),axis=1)
    noise = .9*jax.random.uniform(jax.random.fold_in(key,1301),live.shape)
    order = jnp.argsort(labels+noise)
    rank = jnp.zeros_like(order).at[order].set(jnp.arange(len(order)))
    within = rank - (jnp.cumsum(counts)-counts)[labels]
    draw = eligible & (within<quota[bins])
    select = draw & (((index==0)&long) | ((index==1)&~long))
    return action.at[0,:,-1].set(jnp.where(select,-q,q))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",choices=("reference","symbolic"))
    p.add_argument("first",type=int,default=1600,nargs="?")
    p.add_argument("count",type=int,default=32,nargs="?")
    args=p.parse_args()
    run=build(args.actor,True,action_intervention=cut,intervention_names=NAMES)
    if args.actor=="reference":
        run(3,"native",128,256)
    rows=[]
    for seed in range(args.first,args.first+args.count):
        native=run(seed,"native",128,256)
        data={"native":metrics(native,128)}
        by_bin={}
        for name in NAMES:
            r=run(seed,name,128,256)
            np.testing.assert_array_equal(r["pos"][:128],native["pos"][:128])
            a=native["action"][128]
            b=r["action"][128]
            np.testing.assert_array_equal(a[:,:-1],b[:,:-1])
            np.testing.assert_array_equal(np.abs(a[:,-1]),np.abs(b[:,-1]))
            altered=a[:,-1]!=b[:,-1]
            dose=np.abs(a[altered,-1])
            by_bin[name]=np.bincount((dose/BIN_WIDTH).astype(int),minlength=N_BINS)
            data[name]=dict(**metrics(r,128),first_flipped=len(dose),
                           first_cut_amplitude=float(dose.sum()))
        np.testing.assert_array_equal(by_bin[NAMES[0]],by_bin[NAMES[1]])
        rows.append(dict(seed=seed,arms=data))
        print(seed,flush=True)
    out=HERE/f"feedback_motion_matched_{args.actor}_{args.first}.json"
    out.write_text(json.dumps(dict(actor=args.actor,start=128,rows=rows),indent=1)+'\n')
