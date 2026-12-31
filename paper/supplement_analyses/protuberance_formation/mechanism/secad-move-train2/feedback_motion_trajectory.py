# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Inspect local steering in native episodes and print an illustrative neighboring pair."""
import argparse
import json

import numpy as np

from confirm import dx
from feedback_motion_contact import reflected, root_paths
from replay import HERE, build


def bearing_counts(r):
    # The oriented transverse component of both the weaker attractive cue
    # (long dominates) and weaker repulsive cue (short dominates) has sign -cross.
    sl = slice(128,192)
    _,_,ga,gd,_,cross = r["obs"][sl].transpose(2,0,1)
    tangent = r["action"][sl,:,-1]
    z = (9.75-r["before"][sl,:,0]) % 10
    valid = (r["prev"][sl] & (np.abs(tangent)>=.01) & (np.abs(cross)>.1*ga*gd)
             & (z >= 1.25))
    aligned = -cross*tangent > 0
    return {k:[int((valid&regime).sum()),int((valid&regime&aligned).sum())]
            for k,regime in (("long_dominant",gd>ga),("short_dominant",ga>=gd))}


def example(r):
    """First marginal path lost only in the fork in a preselected development episode."""
    for t in range(128,192,4):
        path, critical = root_paths(r["before"][t],r["prev"][t])
        normal,_ = root_paths(r["pos"][t],r["alive"][t])
        changed,_ = root_paths(r["probe_pos"][t],r["probe_live"][t])
        z = (9.75-r["before"][t,:,0])%10
        both = (r["prev"][t] & r["alive"][t] & r["probe_live"][t] &
                (r["life"][t]==r["life"][t+1]) & (r["life"][t]==r["probe_life"][t]) &
                ~r["birth"][t].astype(bool) & ~r["probe_birth"][t].astype(bool))
        select = both & (z>=3.) & (path>.52) & (path<=.55) & (normal<=.55) & (changed>.55)
        for cell in np.flatnonzero(select):
            i,j = critical[cell]
            if i<0 or not both[i] or not both[j]:
                continue
            def distance(p):
                y,x=p.T
                return float(np.hypot(dx(x[i],x[j]),((9.75-y[i])%10)-((9.75-y[j])%10)))
            if not distance(r["pos"][t])<=.55<distance(r["probe_pos"][t]):
                continue
            hist=[]
            for step in range(t-2,t+4):
                match = r["prev"][step] & (r["life"][step]==r["life"][t])
                if not match[[cell,i,j]].all():
                    continue
                hist.append(dict(hour=step,z=float((9.75-r["before"][step,cell,0])%10),
                    distance=distance(r["before"][step]), local_motor=r["action"][step,[i,j],-2:].tolist(),
                    gradients=r["obs"][step,[i,j],2:].tolist()))
            return dict(hour=t,focal=int(r["life"][t,cell]),focal_depth=float(z[cell]),
                pair=r["life"][t,[i,j]].tolist(),before_radius=float(path[cell]),
                native_radius=float(normal[cell]),mirrored_radius=float(changed[cell]),
                native_pair=distance(r["pos"][t]),mirrored_pair=distance(r["probe_pos"][t]),history=hist)
    return None


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",choices=("reference","symbolic"))
    args=p.parse_args()
    run=build(args.actor,True,fate_probe=reflected,probe_motion=True)
    detail=example(run(1592,"native",0,256))
    rows={seed:bearing_counts(run(seed,"native",0,256)) for seed in range(1600,1632)}
    (HERE/f"feedback_motion_trajectory_{args.actor}.json").write_text(
        json.dumps(dict(example_seed=1592,example=detail,bearings=rows),indent=1)+'\n')
