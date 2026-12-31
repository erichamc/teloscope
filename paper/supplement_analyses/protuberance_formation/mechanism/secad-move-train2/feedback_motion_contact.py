# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""One-hour native-physics forks and load-bearing contacts in existing buds."""
import argparse
import json

import jax.numpy as jnp
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree

from confirm import CENTERS, dx
from replay import HERE, build


def reflected(obs, choose):
    return choose(obs)[..., -2:]*jnp.array([1., -1.])


def root_paths(pos, alive):
    """Minimum radius needed to connect each living cell to the base through other cells."""
    ids = np.flatnonzero(alive)
    z = (9.75-pos[ids,0]) % 10.
    x = pos[ids,1]
    n = len(ids)
    distances = np.zeros((n+1,n+1),float)
    distances[:n,:n] = np.hypot(dx(x[:,None],x), z[:,None]-z)
    root = np.where(z>0, np.hypot(dx(x[:,None],CENTERS), z[:,None]).min(1),100.)
    distances[n,:n] = root
    distances[:n,n] = root
    # Distinct, exactly coincident centers are legitimate zero-length links.
    distances[distances==0.] = 1e-7
    np.fill_diagonal(distances,0.)
    tree = minimum_spanning_tree(distances).toarray()
    tree += tree.T
    bottleneck = np.zeros_like(alive,dtype=float)
    critical = np.full((len(alive),2),-1,int)
    stack = [(n,-1,0.,(-1,-1))]
    while stack:
        node,prev,threshold,edge = stack.pop()
        if node<n:
            bottleneck[ids[node]] = threshold
            critical[ids[node]] = edge
        for neighbor in np.flatnonzero(tree[node]):
            if neighbor==prev:
                continue
            radius = tree[node,neighbor]
            changed = radius>threshold
            child_edge = (ids[node] if node<n else -1, ids[neighbor]) if changed else edge
            stack.append((neighbor,node,max(radius,threshold),child_edge))
    return bottleneck, critical


def record(r):
    rows = []
    examples = []
    for t in range(128,192,4):
        pos = r["before"][t]
        z = (9.75-pos[:,0])%10.
        path, edges = root_paths(pos,r["prev"][t])
        same = (r["prev"][t] & r["alive"][t] & r["probe_live"][t] &
                (r["life"][t]==r["life"][t+1]) & (r["life"][t]==r["probe_life"][t]) &
                ~r["birth"][t].astype(bool) & ~r["probe_birth"][t].astype(bool))
        eligible = same & (z>=3.) & (path<=.55)
        for radius_low,radius_high in ((0.,.52),(.52,.55)):
            selected = eligible & (path>radius_low) & (path<=radius_high)
            if not selected.any():
                continue
            pa,_ = root_paths(r["pos"][t],r["alive"][t])
            pb,_ = root_paths(r["probe_pos"][t],r["probe_live"][t])
            a,b = pa[selected],pb[selected]
            rows.append([radius_low,int(selected.sum()),float((a-b).sum()),
                         int((a<=.55).sum()),int((b<=.55).sum())])
        # Follow both ends of pre-existing limiting cell-cell links without
        # counting a shared bottleneck once per cell above it.
        for lo,hi in ((0.,.52),(.52,.55)):
            selected = eligible & (path>lo) & (path<=hi)
            pairs = set(map(tuple,edges[selected].tolist()))
            pairs = [(i,j) for i,j in pairs if i>=0 and same[i] and same[j]]
            if not pairs:
                continue
            i,j = np.asarray(pairs).T
            def gap(p):
                y,x = p.T
                return np.hypot(dx(x[i],x[j]),((9.75-y[i])%10)-((9.75-y[j])%10))
            a,b = gap(r["pos"][t]),gap(r["probe_pos"][t])
            examples.append([lo,len(i),float((a-b).sum()),int((a<=.55).sum()),int((b<=.55).sum())])
    return dict(high_cell_paths=rows, distinct_limiting_pairs=examples)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",choices=("symbolic","reference"))
    p.add_argument("first",type=int)
    p.add_argument("count",type=int)
    p.add_argument("output")
    a=p.parse_args()
    run=build(a.actor,True,fate_probe=reflected,probe_motion=True)
    rows={}
    for seed in range(a.first,a.first+a.count):
        rows[seed]=record(run(seed,"native",0,256))
        print(seed,flush=True)
    (HERE/a.output).write_text(json.dumps(rows,indent=1)+'\n')
