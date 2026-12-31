# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Find and replay one self-propelled lateral follower with a contact-sensitive trajectory."""
import json

import jax.numpy as jnp
import numpy as np

from confirm import dx
from feedback_motion_contact import root_paths
from replay import HERE, build


def without_side(slot=None):
    def probe(obs,choose):
        motor=choose(obs)[...,-2:]
        long=obs[...,3]>obs[...,2]
        if slot is not None:
            long=long & (jnp.arange(motor.shape[1])==slot)[None,:]
        return motor.at[...,1].set(jnp.where(long,0.,motor[...,1]))
    return probe


def world(r,t):
    axis=r["axis_xy"][t]
    ortho=np.column_stack((-axis[:,1],axis[:,0]))
    g,d,dot,cross=r["obs"][t,:,2:].T
    # Used only where d>g. Convert (+x,+y) to (+x, away from base).
    vectors=[axis*d[:,None],
             (dot[:,None]*axis-cross[:,None]*ortho)/np.maximum(d[:,None],1e-8),
             axis*r["action"][t,:,-2,None],ortho*r["action"][t,:,-1,None]]
    return [v*np.array([1.,-1.]) for v in vectors]


def frame(r,t,center,field="before"):
    p=r[field][t]
    return np.column_stack((dx(p[:,1],center[1]),center[0]-p[:,0]))


def candidates(r):
    for t in range(128,192):
        p=r["before"][t]; z=(9.75-p[:,0])%10
        both=(r["prev"][t] & r["alive"][t] & r["probe_live"][t] &
              (r["life"][t]==r["life"][t+1]) & (r["life"][t]==r["probe_life"][t]) &
              ~r["birth"][t].astype(bool) & ~r["probe_birth"][t].astype(bool))
        paths,_=root_paths(p,r["prev"][t])
        d,a,vparallel,vside=world(r,t)
        for i in np.flatnonzero(both & (z>2.) & (paths<=.55) & (r["obs"][t,:,3]>r["obs"][t,:,2]) &
                                (np.linalg.norm(r["vel"][t],axis=-1)>.001) &
                                (np.linalg.norm(vside,axis=-1)>.04)):
            local=frame(r,t,p[i]); norm=np.linalg.norm(local,axis=-1)
            near=both & (local[:,1]>.10) & (np.abs(local[:,0])>.18) & (norm>.48) & (norm<=.55)
            for j in np.flatnonzero(near):
                to_neighbor=local[j]/norm[j]
                if (vside[i]@to_neighbor<.04 or a[i]@to_neighbor<=0 or vparallel[i,1]<=0):
                    continue
                native=frame(r,t,p[i],"pos"); no_side=frame(r,t,p[i],"probe_pos")
                intact=np.linalg.norm(native[j]-native[i])
                cut=np.linalg.norm(no_side[j]-no_side[i])
                if intact<.53 and cut>.555 and native[j,1]>local[j,1]+.008:
                    yield t,int(i),int(j)


def trace(r,t,i,j):
    p=r["before"][t,i]; lives=r["life"][t,[i,j]]
    hist=[]
    for k in range(t-4,t+2):
        if not (r["prev"][k,[i,j]].all() and np.array_equal(r["life"][k,[i,j]],lives)):
            continue
        points=frame(r,k,p)[[i,j]]
        hist.append(dict(hour=k,positions=points.tolist(),distance=float(np.linalg.norm(points[1]-points[0]))))
    d,a,parallel,side=world(r,t)
    pre=frame(r,t,p); post=frame(r,t,p,"pos"); cut=frame(r,t,p,"probe_pos")
    radius=lambda points:float(np.linalg.norm(points[i]-points[j]))
    # The only altered action is the follower's transverse command.
    change=r["action"][t,:,-2:]-r["probe"][t]
    np.testing.assert_array_equal(np.flatnonzero(np.linalg.norm(change,axis=-1)>1e-7),np.array([i]))
    if not(radius(post)<.53 and radius(cut)>.555 and len(hist)>=4):
        return None
    neighbors=np.flatnonzero(r["prev"][t] & (np.linalg.norm(pre,axis=-1)<1.2))
    return dict(hour=t,slots=[i,j],life_ids=lives.tolist(),follower_height=float((9.75-p[0])%10),
        follower_velocity=r["vel"][t,i].tolist(),long_gradient=d[i].tolist(),short_gradient=a[i].tolist(),
        axial_motor=parallel[i].tolist(),side_motor=side[i].tolist(),
        neighbors=[dict(id=int(r["life"][t,s]),position=pre[s].tolist()) for s in neighbors],
        pre=pre[[i,j]].tolist(),native=post[[i,j]].tolist(),cut=cut[[i,j]].tolist(),
        distance_pre=radius(pre),distance_native=radius(post),distance_cut=radius(cut),history=hist)


if __name__=="__main__":
    source=build("reference",True,shape_challenge=True,fate_probe=without_side(),probe_motion=True)
    source(3,"native",0,256)
    programs={}
    for seed in range(2000,2032):
        native=source(seed,"native",0,256)
        for t,i,j in candidates(native):
            if i not in programs:
                programs[i]=build("reference",True,shape_challenge=True,
                                  fate_probe=without_side(i),probe_motion=True)
            single=programs[i](seed,"native",0,256)
            np.testing.assert_array_equal(single["before"],native["before"])
            result=trace(single,t,i,j)
            if result is not None:
                print(seed,t,i,j,result["distance_pre"],result["distance_native"],result["distance_cut"])
                (HERE/"evidence/feedback_steer_neighborhood.json").write_text(
                    json.dumps(dict(seed=seed,**result),indent=1)+"\n")
                raise SystemExit(0)
    raise RuntimeError("No qualifying stable-ID contact fork in the declared cohort.")
