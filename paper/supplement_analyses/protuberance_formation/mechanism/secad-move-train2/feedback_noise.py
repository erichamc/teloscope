# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Matched-mean stochastic short-signal synthesis in the original moving tissue."""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from feedback_tests import metrics
from replay import HERE, build

ARMS=tuple(f"{gain}_{level}" for gain in ("local","half","mean") for level in ("quiet","moderate","bursty"))


def intervene(index, action, obs, choose, live, key):
    # Negative index is the untouched replay. A perturbation changes only the
    # three short-source controls, then randomizes synthesis about its own mean.
    mode = jnp.maximum(index,0)//3
    intensity = jnp.take(jnp.array([0.,.5,1.]),jnp.maximum(index,0)%3)
    mean = (obs[0,:,0]*live).sum()/jnp.maximum(live.sum(),1)
    value=jnp.where(mode==2,mean,jnp.where(mode==1,.5*(obs[...,0]+mean),obs[...,0]))
    altered=choose(obs.at[...,0].set(value))
    ch = jnp.array([4,6,8])
    out=action.at[...,ch].set(jnp.where(mode>0,altered[...,ch],action[...,ch]))
    p=out[...,4]
    burst=jax.random.bernoulli(jax.random.fold_in(key,734),p)
    out=out.at[...,4].set(jnp.where(intensity>0, (1-intensity)*p + intensity*burst, p))
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("actor",choices=("reference","symbolic"))
    args=ap.parse_args()
    run=build(args.actor, True, action_intervention=intervene, intervention_names=ARMS)
    # Check that the inactive intervention and its zero-noise equivalent
    # recover the archived trajectory before interpreting divergent futures.
    check=run(3,"native",0,256)
    np.testing.assert_array_equal(check["before"],run(3,"local_quiet",0,256)["before"])
    rows=[]
    for seed in range(1568,1592):
        row={}
        for name in ARMS:
            r=run(seed,name,0,256)
            assert np.all((0 <= r["action"][:,:,4]) & (r["action"][:,:,4] <= 1))
            row[name]=metrics(r)
        rows.append(dict(seed=seed,arms=row))
    (HERE/"evidence"/f"feedback-noise-{args.actor}.json").write_text(json.dumps(rows,indent=1)+"\n")
