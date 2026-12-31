# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Instantaneous geometric sensitivity of real bud configurations to subcellular kicks."""
import json

import numpy as np
from scipy.sparse.csgraph import connected_components

from confirm import CENTERS,dx
from feedback_motion_contact import root_paths
from feedback_neck import geometry
from replay import HERE,build
from shape_test import branches

AMPLITUDES=(.005,.015,.03)


def measure(r,seed,t):
    b=max(branches(r,t),key=len,default=[])
    if not len(b):
        return None
    pos=r["before"][t]
    high=(9.75-pos[b,0])%10
    if high.max()<3: return None
    alive=r["prev"][t]
    ids=np.flatnonzero(alive)
    tip=np.isin(ids,b[high>=high.max()-.5])
    bottleneck,_=root_paths(pos,alive)
    margin=.55-float(bottleneck[ids[tip]].min())
    assert margin>=-1e-6
    # All source levels and living identities are fixed. Dip below the base
    # or crossing the periodic depth origin changes eligibility; at least one
    # original rooting cell must stay on the same side for the bound to apply.
    z=(9.75-pos[ids,0])%10
    base_ok=np.all(np.minimum(z,10-z)>.03)
    rng=np.random.default_rng([seed,t,79])
    angles=rng.uniform(0,2*np.pi,(64,len(ids)))
    kicks=np.stack([np.sin(angles),np.cos(angles)],axis=-1)
    results=[]
    for amp in AMPLITUDES:
        failures=0
        for offsets in kicks:
            new=pos[ids]+amp*offsets
            near,root,_=geometry(new)
            _,labels=connected_components(near,directed=False)
            failures+=int(not np.isin(labels[tip],labels[root]).any())
        if base_ok and margin>2*amp+1e-6:
            assert failures==0
        results.append(failures/len(kicks))
    return dict(hour=t,margin=margin,depth_order_preserved=bool(base_ok),failures=results)


if __name__=="__main__":
    run=build("reference",True)
    rows=[]
    for seed in range(1776,1808):
        r=run(seed,"native",0,256)
        frames=[measure(r,seed,t) for t in range(96,217,8)]
        rows.append(dict(seed=seed,frames=[v for v in frames if v]))
    (HERE/"evidence/feedback-jitter.json").write_text(json.dumps(rows,indent=1)+"\n")
