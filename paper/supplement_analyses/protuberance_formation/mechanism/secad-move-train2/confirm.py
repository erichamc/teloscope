# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Execute the frozen multiscale predictions. Use the artifact replay runtime."""
import argparse
import json
from pathlib import Path

import numpy as np
from policy import death_probability
from scipy.sparse.csgraph import connected_components

from replay import build, HERE

CENTERS = .25 + .5*np.arange(20)


def dx(x, center):
    return (x-center+5.) % 10. - 5.


def sector(r, t, center):
    y,x = r["before"][t].T
    return r["prev"][t] & (abs(dx(x,center)) < 1.25) & (9.75-y > 1.25)


def secondary(r):
    counts = np.array([sector(r,96,c).sum() for c in CENTERS])
    first = CENTERS[counts.argmax()]
    eligible = np.where(abs(dx(CENTERS,first)) >= 2.5,counts,-1)
    return float(CENTERS[eligible.argmax()]) if eligible.max() >= 3 else None


def dominance(pos):
    if len(pos) == 0:
        return 0.
    z = (9.75-pos[:,0]) % 10
    x = pos[:,1]
    base_dx = dx(x[:,None],CENTERS)
    near = dx(x[:,None],x)**2 + (z[:,None]-z)**2 <= .55**2
    roots = (z>0) & np.any(base_dx**2+z[:,None]**2 <= .55**2,axis=1)
    _, tissue = connected_components(near, directed=False)
    attached = np.isin(tissue,tissue[roots])
    surface = np.where(attached[:,None] & (abs(base_dx)<=.25*(1+1e-6)),z[:,None],0.).max(0)
    above = z > np.median(np.maximum(.5,surface)) + .5e-6
    if not np.any(above):
        return 0.
    _, buds = connected_components(near[above][:,above],directed=False)
    counts = np.bincount(buds[attached[above]])
    return float(counts.max(initial=0)/above.sum())


def frontier(r):
    bins = [[],[],[]]
    for t in range(24,189,4):
        y,x = r["before"][t].T
        z = 9.75-y
        for c in CENTERS:
            valid = r["prev"][t] & (abs(dx(x,c))<.5) & (z>0)
            if not valid.any():
                continue
            i = np.argmax(np.where(valid,z,-1.))
            group = 0 if z[i]<1.10 else 1 if 2.10<z[i]<4 else 2 if z[i]>=4 else None
            if group is not None:
                bins[group].append(-float(r["vel"][t,i,0]))
    return [float(np.mean(v)) if v else None for v in bins]


def renewal(r, hazard=death_probability):
    """Use current fields and age only for forecasts; IDs for scoring only."""
    bins = [[],[]]
    for t in range(48,129,16):
        mask = r["prev"][t]
        y,x = r["before"][t].T
        risk = np.asarray(hazard(r["obs"][t]))
        # Gate checks elapsed time before the slot is allowed to divide.
        tries = np.clip(8 - np.ceil(21.-r["age"][t]), 0, 8)
        expected = (1-risk)**8 * (2-.2**tries)
        for lo in np.arange(0,10.,1.25):
            select = mask & (x>=lo) & (x<lo+1.25) & (9.75-y>1.25)
            if select.sum()<3:
                continue
            prediction = expected[select].mean()-1.
            if abs(prediction)<=.10:
                continue
            ids = set(map(int,r["life"][t,select]))
            for s in range(t+1,t+9):
                lives = r["prev"][s]
                # Only newborns in this interval may inherit membership.
                new = lives & ~np.isin(r["life"][s],r["life"][s-1,r["prev"][s-1]])
                ids.update(int(child) for child,parent in zip(r["life"][s,new],r["parent"][s,new])
                           if int(parent) in ids)
            descendants = np.isin(r["life"][t+8,r["prev"][t+8]],list(ids)).sum()
            bins[int(prediction>0)].append([float(prediction), float(descendants/select.sum()-1.)])
    return [dict(cohorts=len(v), mean=np.mean(v,axis=0).tolist() if v else None) for v in bins]


def summary(r):
    return dict(score=float(r["reward"].mean(dtype=float)), peak=float(r["height"].max()),
                final=int(r["alive"][-1].sum()), births=int(r["births"].sum()),
                deaths=int(r["deaths"].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor",choices=("reference","symbolic"))
    parser.add_argument("--revision",choices=("first","second","symbolic"),default="symbolic")
    parser.add_argument("--seeds",type=int,nargs="+",default=list(range(512,544)))
    parser.add_argument("--out",type=Path,default=HERE/"evidence/final")
    args = parser.parse_args()
    from first_model.policy import death_probability as first_hazard
    from second_model.policy import death_probability as second_hazard
    hazard = {"first": first_hazard, "second": second_hazard, "symbolic": death_probability}[args.revision]
    direct = build(args.revision if args.actor == "symbolic" else "reference",full=True,local_challenge=True)
    args.out.mkdir(exist_ok=True,parents=True)
    rows = []
    for seed in args.seeds:
        r = direct(seed,"native",0,256)
        row = {"seed":seed,"native":summary(r),"frontier":frontier(r),"renewal":renewal(r,hazard)}
        row["dominance"] = float(np.mean([dominance(pos[alive]) for pos,alive in
                                        zip(r["pos"][-64:],r["alive"][-64:])]))
        c = secondary(r)
        if c is not None:
            protected = direct(seed,"protect_rival",96,128,c)
            np.testing.assert_array_equal(r["before"][:97],protected["before"][:97])
            row["rescue"] = dict(center=c, initial=int(sector(r,96,c).sum()),
                baseline=[int(sector(r,t,c).sum()) for t in (128,160,192)],
                protected=[int(sector(protected,t,c).sum()) for t in (128,160,192)])
        for name in ("no_A_secA","no_A_secD","no_move","no_death"):
            row[name] = summary(direct(seed,name,0,256))
        rows.append(row)
        print(args.actor,seed,row["native"],flush=True)
    (args.out/f"{args.actor}.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    main()
