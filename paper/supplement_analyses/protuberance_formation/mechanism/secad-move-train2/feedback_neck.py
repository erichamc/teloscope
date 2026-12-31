# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Vertex cuts and short-horizon reliability of actual attached bud geometries."""
import argparse
import json

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, connected_components

from confirm import CENTERS, dx
from replay import HERE, build
from shape_test import branches


def geometry(pos):
    y,x=pos.T
    z=(9.75-y)%10
    near=dx(x[:,None],x)**2+(z[:,None]-z)**2 <= .55**2
    root=(z>0) & np.any(dx(x[:,None],CENTERS)**2 + z[:,None]**2 <= .55**2,axis=1)
    return near, root, z


def cut_size(near, root, tips, eligible):
    # Node splitting turns a minimum vertex cut into an integer maximum flow.
    n=len(root)
    cap=np.zeros((2*n+2,2*n+2),dtype=np.int32)
    idx=np.arange(n)
    big=n+1
    cap[idx,idx+n]=np.where(eligible,1,big)
    i,j=np.where(near & ~np.eye(n,dtype=bool))
    cap[i+n,j]=big
    cap[2*n,idx[root]]=big
    cap[idx[tips]+n,2*n+1]=big
    flow=maximum_flow(csr_matrix(cap),2*n,2*n+1).flow_value
    return int(flow) if flow<big else None


def cut_oracle(near, root, tips):
    # A Python integer holds the front of a breadth-first walk as a bit set.
    def bits(indices):
        return sum(1<<int(i) for i in indices)
    edges=[bits(np.flatnonzero(row)) for row in near]
    start=bits(np.flatnonzero(root))
    targets=bits(np.flatnonzero(tips))
    def broken(removed):
        seen=start
        front=start
        while front:
            if front & targets:
                return False
            neighbors=0
            while front:
                one=front & -front
                neighbors |= edges[one.bit_length()-1]
                front ^= one
            front=neighbors & ~seen & ~removed
            seen |= front
        return True
    return broken,bits


def snapshot(r,seed,t,conditioned=False):
    b=max(branches(r,t),key=len,default=[])
    if len(b)==0 or (9.75-r["before"][t,b,0]).max()<3:
        return None
    agents=np.flatnonzero(r["prev"][t])
    near,root,z=geometry(r["before"][t,agents])
    in_bud=np.isin(agents,b)
    tips=in_bud & (z>=z[in_bud].max()-.5)
    eligible=(z>=.75) & ~tips & ~root
    candidates=np.flatnonzero(eligible)
    k=cut_size(near,root,tips,eligible)
    broken,bits=cut_oracle(near,root,tips)
    assert not broken(0)
    death=r["death"][t,agents] & eligible
    n_deaths=int(death.sum())
    outcome=dict(hour=t, paths=k, candidate_cells=len(candidates), losses=n_deaths,
                 targeted=int(broken(bits(np.flatnonzero(death)))))
    if n_deaths < (k or (len(agents)+1)):
        assert outcome["targeted"]==0
    # Track any of the starting distal cells still alive and connected after
    # the actual full update; positions, divisions and deaths may all change.
    living=np.flatnonzero(r["prev"][t+1])
    nn,rr,_=geometry(r["before"][t+1,living])
    _,labels=connected_components(nn,directed=False)
    survivors=np.isin(r["life"][t+1,living],r["life"][t,agents[tips]])
    outcome["actual_disconnected"]=int(not np.any(np.isin(labels[survivors],labels[rr])))
    rng=np.random.default_rng([seed,t,449])
    repetitions=128
    counts=np.zeros(3,int)
    for _ in range(repetitions):
        u=rng.uniform(size=len(candidates))
        if n_deaths:
            sample=candidates[np.argpartition(u,n_deaths-1)[:n_deaths]]
            counts[0]+=broken(bits(sample))
        for j,p in enumerate((.05,.15),1):
            counts[j]+=broken(bits(candidates[u<p]))
    outcome.update(zip(("shuffled","independent_05","independent_15"),(counts/repetitions).tolist()))
    if conditioned:
        # Each quartile contains the same number of at-risk cells (up to
        # one). Permuting deaths within it preserves its current death count.
        a,d,_,gd,dot,_=r["obs"][t,agents].T
        h=32*d**4/((5+d)*(10000+d**4))
        score=(np.minimum(d,32)-np.sqrt(10)*gd+h*dot-5-9.5*a)/(1+.6*a)
        pivotal=np.array([broken(1<<int(i)) for i in candidates])
        assert bool(pivotal.any()) == (k==1)
        outcome["pivotal"]=int(pivotal.sum())
        outcome["pivotal_deaths"]=int(np.sum(pivotal & death[candidates]))
        from math import comb
        outcome["pivotal_random_hit"]=1.-comb(len(candidates)-pivotal.sum(),n_deaths)/comb(len(candidates),n_deaths)
        scores={"short_level":a, "long_level":d, "exposure":d-np.sqrt(10)*gd,
                "symbolic_risk":score, "depth":z, "degree":near.sum(1)-1}
        outcome["conditioned"]={}
        ties=rng.uniform(size=len(candidates))
        for label,value in scores.items():
            order=np.lexsort((ties,value[candidates]))
            groups=np.array_split(candidates[order],4)
            allocations=[int(death[g].sum()) for g in groups]
            cut=0
            for _ in range(repetitions):
                removed=0
                for g,n_die in zip(groups,allocations):
                    if n_die:
                        removed |= bits(rng.choice(g,n_die,replace=False))
                cut+=broken(removed)
            outcome["conditioned"][label]=cut/repetitions
    return outcome


def run_tests(actor,conditioned=False):
    run=build(actor,True)
    result=[]
    for seed in (range(1744,1776) if conditioned else range(1536,1568)):
        r=run(seed,"native",0,256)
        records=[snapshot(r,seed,t,conditioned) for t in range(96,217,8)]
        result.append(dict(seed=seed,frames=[row for row in records if row is not None]))
    (HERE/"evidence"/f"feedback-neck-{actor}{'-conditioned' if conditioned else ''}.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("actor",choices=("reference","symbolic"))
    ap.add_argument("--conditioned",action="store_true")
    args=ap.parse_args()
    run_tests(args.actor,args.conditioned)
