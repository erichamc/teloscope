# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Test growth normal to the sheet and width regulation in matched established buds."""
import argparse
import json

import numpy as np
from scipy.sparse.csgraph import connected_components

from confirm import CENTERS, dx, sector
from replay import HERE, build, SHAPE_CONDITIONS


def branches(r, t):
    ids = np.flatnonzero(r["prev"][t])
    y, x = r["before"][t,ids].T
    z = (9.75-y) % 10
    near = dx(x[:,None],x)**2 + (z[:,None]-z)**2 <= .55**2
    roots = (z>0) & np.any(dx(x[:,None],CENTERS)**2+z[:,None]**2 <= .55**2,axis=1)
    _, labels = connected_components(near,directed=False)
    keep = np.flatnonzero((z>1.25) & np.isin(labels,labels[roots]))
    _, label = connected_components(near[keep][:,keep],directed=False)
    return [ids[keep[label==i]] for i in np.unique(label)]


def choose(r,t,center):
    buds=branches(r,t)
    return max(buds,key=lambda b:(np.sum(abs(dx(r["before"][t,b,1],center))<1.25),len(b)),default=[])


def band_geometry(r,t,b,center):
    y,x=r["before"][t,b].T
    z=9.75-y
    lateral=dx(x,center)
    widths=[]
    sides=[]
    for low in (1.5,2.,2.5):
        slots=np.flatnonzero((z>=low)&(z<low+.5))
        widths.append(float(np.ptp(lateral[slots]))+.5 if len(slots) else 0.)
        if len(slots)>=2:
            sides.extend(((b[slots[lateral[slots].argmin()]],-1),(b[slots[lateral[slots].argmax()]],1)))
    return dict(width=np.mean(widths),occupied=np.mean(np.array(widths)>0),
                height=float(z.max(initial=0.)),cells=len(b)),sides


def projections(r,t,slots,normals):
    if len(slots)==0: return []
    obs=r["obs"][t,slots]
    ga,gd,dot,cross=obs[:,2:].T
    scale=np.maximum(np.maximum(ga,gd),1e-8)
    zero=np.zeros(len(slots))
    ga_local=np.array([np.where(ga>=gd,ga,dot/scale),np.where(ga>=gd,zero,-cross/scale)]).T
    gd_local=np.array([np.where(ga>=gd,dot/scale,gd),np.where(ga>=gd,cross/scale,zero)]).T
    axis=r["axis_xy"][t,slots]
    perp=np.stack((-axis[:,1],axis[:,0]),axis=-1)
    projection=lambda local: ((local[:,:1]*axis+local[:,1:]*perp)*normals).sum(-1)
    move=(r["vel"][t,slots,::-1]*normals).sum(-1)
    return np.column_stack((move,projection(ga_local),-projection(gd_local),r["death"][t,slots])).tolist()


def follow(r, center, initial):
    ids=set(r["life"][128,initial].tolist())
    trace=[]
    tip,side=[],[]
    for t in range(128,161):
        scored=[(len(ids.intersection(r["life"][t,b].tolist())),b) for b in branches(r,t)]
        overlap,b=max(scored,key=lambda pair:pair[0],default=(0,[]))
        if not overlap: b=np.array([],int)
        ids=set(r["life"][t,b].tolist())
        g,flanks=band_geometry(r,t,b,center)
        trace.append(g)
        if len(b) and t<160:
            z=9.75-r["before"][t,b,0]
            tips=b[z>z.max()-.5]
            tip.extend(projections(r,t,tips,np.tile([0.,-1.],(len(tips),1))))
            side.extend(projections(r,t,[i for i,_ in flanks],np.array([[s,0.] for _,s in flanks])))
    return dict(initial=trace[0],late={k:np.mean([g[k] for g in trace[-8:]]) for k in trace[0]},
                tip=np.mean(tip,axis=0).tolist() if tip else None,
                sides=np.mean(side,axis=0).tolist() if side else None)


def experiment(actor,seeds):
    run=build(actor,True,shape_challenge=True)
    results=[]
    for seed in seeds:
        native=run(seed,"native",0,256)
        row=dict(seed=seed,early={})
        for name in ("native","no_vertical_motor","no_lateral_motor"):
            r=native if name=="native" else run(seed,name,48,96)
            np.testing.assert_array_equal(native["before"][:49],r["before"][:49])
            row["early"][name]=float(r["height"][79:96].mean())
            if name!="native":
                dim=0 if name=="no_vertical_motor" else 1
                assert abs(r["vel"][48:96,:,dim]).max()<1e-5
        center=float(CENTERS[np.argmax([sector(native,128,c).sum() for c in CENTERS])])
        initial=choose(native,128,center)
        if len(initial) and (9.75-native["before"][128,initial,0]).max()>=3:
            row['center']=center
            row['native']=follow(native,center,initial)
            for name in (*SHAPE_CONDITIONS,"no_birth","no_death"):
                r=run(seed,name,128,160,center)
                np.testing.assert_array_equal(native["before"][:129],r["before"][:129])
                if name.startswith("no_") and name.endswith("_motor"):
                    dim=0 if name=="no_vertical_motor" else 1
                    assert abs(r["vel"][128:160,:,dim]).max()<1e-5
                row[name]=follow(r,center,initial)
        results.append(row)
    return results


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("actor",choices=("reference","symbolic"))
    ap.add_argument("--seeds",type=int,nargs="+",required=True)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    (HERE/args.out).write_text(json.dumps(experiment(args.actor,args.seeds),indent=2)+"\n")
