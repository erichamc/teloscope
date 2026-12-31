# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Account for transverse second-moment changes in the tracked middle section."""
import argparse
import json
import numpy as np
from shape_test import branches, choose
from confirm import CENTERS, dx, sector
from replay import HERE, build


def bud_balance(r,center,initial):
    # Exact variance identity measured about the preceding hour's centroid.
    tracked = initial
    terms = []
    for t in range(128,160):
        previous = set(r["life"][t,tracked].tolist())
        pool = branches(r,t+1)
        follow = max(pool,key=lambda b:len(previous.intersection(r["life"][t+1,b])),default=[])
        if not len(follow) or not previous.intersection(r["life"][t+1,follow]):
            break
        def slice_ids(t, bud):
            y,x=r["before"][t,bud].T
            keep=(9.75-y>=1.5)&(9.75-y<3.)
            slots=bud[keep]
            return {int(r["life"][t,i]):i for i in slots}
        old,new=slice_ids(t,tracked),slice_ids(t+1,follow)
        tracked=follow
        if min(len(old),len(new))<3: continue
        u={k:float(dx(r["before"][t,i,1],center)) for k,i in old.items()}
        v={k:float(dx(r["before"][t+1,i,1],center)) for k,i in new.items()}
        mean=np.mean(list(u.values())); var=np.var(list(u.values()))
        corr=lambda val:(val-mean)**2-var
        common=u.keys()&v.keys()
        surv=sum(corr(v[k])-corr(u[k]) for k in common)
        motor=2*sum((u[k]-mean)*r["vel"][t,old[k],1] for k in common)
        alive_before=set(r["life"][t,r["prev"][t]])
        alive_after=set(r["life"][t+1,r["prev"][t+1]])
        births=sum(corr(v[k]) for k in v.keys()-u.keys() if k not in alive_before)
        incoming=sum(corr(v[k]) for k in v.keys()-u.keys() if k in alive_before)
        deaths=-sum(corr(u[k]) for k in u.keys()-v.keys() if k not in alive_after)
        outgoing=-sum(corr(u[k]) for k in u.keys()-v.keys() if k in alive_after)
        recenter=-(np.mean(list(v.values()))-mean)**2
        total=np.var(list(v.values()))-var
        vals=np.array([surv,births,incoming,deaths,outgoing,motor])/len(v)
        np.testing.assert_allclose(sum(vals[:5])+recenter,total,atol=1e-7)
        terms.append([*vals,recenter,total])
    return np.mean(terms,axis=0).tolist() if terms else None


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("actor")
    args=ap.parse_args()
    run=build(args.actor,True,shape_challenge=True)
    rows=[]
    for seed in range(768,800):
        r=run(seed,"native",0,256)
        center=float(CENTERS[np.argmax([sector(r,128,c).sum() for c in CENTERS])])
        b=choose(r,128,center)
        if len(b) and (9.75-r['before'][128,b,0]).max()>=3:
            rows.append(dict(seed=seed,terms=bud_balance(r,center,b)))
    (HERE/'evidence/shape'/f'{args.actor}-balance.json').write_text(json.dumps(rows,indent=2)+'\n')
