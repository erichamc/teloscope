# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Matched finite responses of two short sources on hour-96 learned tissues."""
import json

import jax
import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS, flux
from feedback_summary import estimate
from policy import actions
from replay import HERE, build

HOUR = 96
DELTA_A = (0., .25, .5, .75, 1., 1.5, 2.)
FRACTIONS = (0., .25, .5, .75, 1.)
LONG_SCALES = (0., .25, .5, .75, 1.)
SHORT_SCALES = (1., .25)
DEST = HERE / "evidence/feedback-source-curves.json"


def conditions(obs):
    """One ordinary read, followed by the dose and the natural shortfall series."""
    v = [obs]
    a = obs[..., 0]
    # The archived sensor masks empty slots. Verified against the actual alive
    # mask at the hour used for every measurement.
    live = jnp.any(obs != 0., axis=-1)
    center = jnp.sum(a*live) / jnp.maximum(1, live.sum())
    for short in SHORT_SCALES:
        # Set a right angle consistently, retaining the original handedness.
        length = obs[..., 2]*short*obs[..., 3]
        geometry = obs.at[..., 2].multiply(short).at[..., 4].set(0.)
        geometry = geometry.at[..., 5].set(jnp.where(obs[..., 5]<0., -length, length))
        for step in DELTA_A:
            v.append(geometry.at[..., 0].add(step))
    for long in LONG_SCALES:
        geometry = obs.at[..., 3].multiply(long).at[..., 4:6].multiply(long)
        for f in FRACTIONS:
            v.append(geometry.at[..., 0].set(center+f*(a-center)))
    return jnp.stack(v)


def probe(obs, choose):
    # The checkpoint's sampler closure shares the exact recurrent/context
    # inputs and stochastic draw used in that living tissue's native action.
    measured = jax.lax.map(lambda v: choose(v)[..., jnp.array(CHANNELS)], conditions(obs))
    return jnp.moveaxis(measured, 0, -2)


@jax.jit
def symbolic(obs):
    all_obs = conditions(obs)
    measured = jax.vmap(lambda v: actions(v[0], jax.random.PRNGKey(0), "A")[:,jnp.array(CHANNELS)])(all_obs)
    return jnp.moveaxis(measured,0,1)


def extract(source, obs, live, s, actual_flux):
    q = flux(s[:,None],source)
    if actual_flux is not None:
        np.testing.assert_allclose(q[live,0],actual_flux[live],atol=5e-7)
    a=obs[:,0]
    poor=live & (a<a[live].mean())
    product=obs[:,2]*obs[:,3]
    dose_group=poor & (product>=9) & (product<144)
    first=1
    last=first+len(SHORT_SCALES)*len(DELTA_A)
    dose=q[dose_group,first:last].reshape(-1,len(SHORT_SCALES),len(DELTA_A))
    summed=(dose-dose[:,:,0:1]).sum(0,dtype=float)
    p=source[poor,last:,:].reshape(-1,len(LONG_SCALES),len(FRACTIONS),3)
    # Restore the mean-reading control at natural geometry before changing
    # how the shortage adjusts the three commands. This is the raw-control
    # implementation used in the whole-tissue intervention.
    anchor=p[:,-1:,0:1,:]
    control=np.clip(anchor+(p-p[:,:,0:1,:]),0.,1.)
    shortage_q=flux(s[poor,None,None],control)
    base=flux(s[poor],anchor[:,0,0])
    adjusted=shortage_q-base[:,None,None]
    # The intact-long, full-shortage endpoint is the actual observed source
    # on learned tissue. Rounding at the anchor gives float32 precision.
    np.testing.assert_allclose(shortage_q[:,-1,-1],q[poor,0],atol=1e-6)
    return dict(n_dose=int(dose_group.sum()),n_shortage=int(poor.sum()),
        dose_sum=summed.tolist(),shortage_sum=adjusted.sum(0,dtype=float).tolist())


def summarize(rows, name, measure, count):
    array=np.asarray([r[name][measure] for r in rows])
    n=[r[name][count] for r in rows]
    return np.asarray([estimate(array[:,i,j],n) for i in range(array.shape[1])
                       for j in range(array.shape[2])]).reshape(*array.shape[1:],3).tolist()


def main():
    replay=build("reference",True,fate_probe=probe)
    replay(3,"native",0,256)  # Archived mean reward and peak assertions.
    rows=[]
    for seed in range(2000,2032):
        r=replay(seed,"native",0,256)
        live=r["prev"][HOUR]
        obs=r["obs"][HOUR]
        np.testing.assert_array_equal(np.any(obs!=0.,axis=-1),live)
        s=r["store"][HOUR,:,0]
        row=dict(seed=seed)
        row["learned"]=extract(r["probe"][HOUR],obs,live,s,r["flux"][HOUR,:,0])
        row["symbolic"]=extract(np.asarray(symbolic(obs[None])),obs,live,s,None)
        rows.append(row)
        print(seed, row["learned"]["n_dose"],row["learned"]["n_shortage"],flush=True)
    estimates={}
    for name in ("learned","symbolic"):
        estimates[name]=dict(dose=summarize(rows,name,"dose_sum","n_dose"),
                             shortage=summarize(rows,name,"shortage_sum","n_shortage"))
    # Relevant paired differences, with entire episodes resampled.
    for name,expr,idx,left,right,count in (
        ("dose_full_minus_quarter","dose_sum",DELTA_A.index(1.),0,1,"n_dose"),
        ("shortage_quarter_minus_full","shortage_sum",len(FRACTIONS)-1,LONG_SCALES.index(.25),LONG_SCALES.index(1.),"n_shortage")
    ):
        for model in ("learned","symbolic"):
            for r in rows:
                a=np.asarray(r[model][expr])
                r[model][name]=float(a[left,idx]-a[right,idx])
            estimates[model][name]=estimate([r[model][name] for r in rows],[r[model][count] for r in rows])
    report=dict(hour=HOUR,delta_a=DELTA_A,short_scales=SHORT_SCALES,
        fraction_of_natural_shortage=FRACTIONS,long_scales=LONG_SCALES,episodes=rows,summary=estimates,
        counts={k:sum(r["learned"][k] for r in rows) for k in ("n_dose","n_shortage")})
    DEST.write_text(json.dumps(report,indent=1)+"\n")


if __name__=="__main__":
    main()
