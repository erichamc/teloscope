# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Controlled lateral motor responses in the same learned tissue neighborhoods."""
import json

import jax
import jax.numpy as jnp
import numpy as np

from replay import HERE, build


LEVELS = np.linspace(-2.4,2.4,17)


def sweep(obs, choose):
    d=obs[...,3]
    parallel=obs[...,4]/jnp.maximum(d,1e-8)

    def query(side):
        altered=obs.at[...,2].set(jnp.hypot(parallel,side))
        altered=altered.at[...,5].set(-d*side)
        return choose(altered)[...,-1]

    return jnp.moveaxis(jax.vmap(query)(jnp.asarray(LEVELS)) ,0,-1)


def responses(r):
    hours=np.arange(128,192,4)
    o=r["obs"][hours]
    a,d,dot,cross=o[...,2],o[...,3],o[...,4],o[...,5]
    parallel=dot/np.maximum(d,1e-8)
    # The original and EVERY perturbed gradient are weaker than grad D.
    # This preserves both the orientation of the coordinate frame and its sign.
    mask=(r["prev"][hours] & (((9.75-r["before"][hours,:,0])%10)>=1.25) &
          (np.linalg.norm(r["vel"][hours],axis=-1)>1e-7) &
          (a<d) & (np.hypot(parallel,LEVELS[-1])<d))
    n=int(mask.sum())
    if not n:
        return dict(n=0)
    learned=r["probe"][hours][mask].astype(float)
    compact=.09*LEVELS/np.maximum(1.5,np.hypot((parallel-d)[mask,None],LEVELS))
    actual=(-cross/np.maximum(d,1e-8))[mask]
    return dict(n=n, learned=learned.mean(axis=0).tolist(), compact=compact.mean(axis=0).tolist(),
                native_side_percentiles=np.percentile(actual,[5,50,95]).tolist())


def describe(rows):
    keep=[row for row in rows.values() if row["n"]]
    idx=np.random.default_rng(2268).integers(0,len(keep),(10000,len(keep)))
    stats={}
    for k in ("learned","compact"):
        v=np.asarray([row[k] for row in keep])
        stats[k]=dict(mean=v.mean(0).tolist(),ci=np.percentile(v[idx].mean(1),[2.5,97.5],axis=0).tolist())
    return dict(seeds=len(keep),cell_hours=sum(r["n"] for r in keep),**stats)


if __name__=="__main__":
    run=build("reference",True,fate_probe=sweep)
    run(3,"native",0,256)
    rows={}
    for seed in range(2000,2032):
        rows[seed]=responses(run(seed,"native",0,256))
        print(seed,rows[seed]["n"],flush=True)
    output=dict(levels=LEVELS.tolist(),rows=rows,summary=describe(rows))
    (HERE/"evidence/feedback_steer_response.json").write_text(json.dumps(output,indent=1)+"\n")
