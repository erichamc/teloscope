# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired tests of local bud competition and physical adhesion in the saved checkpoint."""
import argparse
import json

import numpy as np

from confirm import CENTERS, dx
from replay import ADHESION_TESTS, HERE, PATCH_TESTS, build
from shape_test import branches


def center(r, t, ids):
    x = r["before"][t, ids, 1]
    return float(np.angle(np.exp(2j*np.pi*x/10).mean())*10/(2*np.pi) % 10)


def patches(r, t):
    return [b for b in branches(r, t) if len(b) >= 3]


def flanks(r, t, focal, candidates):
    distances = [dx(center(r, t, b), focal) for b in candidates if len(b) >= 3]
    return np.array([any(1.5 <= sign*d < 3.5 for d in distances) for sign in (-1, 1)])


def membership(r, t, focal):
    y,x = r["before"][t].T
    return r["prev"][t] & (abs(dx(x, focal)) < 1.25) & (9.75-y > 0)


def patch_outcome(r, start, focal, initial, eligible):
    seen = np.zeros(2, dtype=bool)
    entries = 0
    focal_ids = set(r["life"][start,initial].tolist())
    for t in range(start, start+32):
        groups = branches(r, t+1)
        # Follow the original bud across cell turnover or lateral drift.
        overlap = [len(focal_ids.intersection(r["life"][t+1,b].tolist())) for b in groups]
        if max(overlap, default=0):
            continued = groups.pop(int(np.argmax(overlap)))
            focal_ids = set(r["life"][t+1,continued].tolist())
        else:
            focal_ids = set()
        seen |= flanks(r, t+1, focal, groups)
        # Count boundary crossings by surviving cells from the external basal
        # sheet, independent of division and lateral shuffling inside the bud.
        y,x = r["before"][t].T
        external = (r["prev"][t] & (abs(dx(x,focal)) >= 1.25) &
                    (9.75-y > 0) & (9.75-y <= 1.25))
        arrivals = set(r["life"][t,external]) & set(r["life"][t+1,membership(r,t+1,focal)])
        entries += len(arrivals)
    return dict(eligible_flanks=int(eligible.sum()), new_patches=int((eligible & seen).sum()),
                sheet_entries=entries)


def movie_region_balance(r, start, stop):
    """Count all growing cells outside the two previously marked movie sectors."""
    def members(t):
        x = r["before"][t,:,1]
        between = (abs(dx(x,1.1)) >= 1.25) & (abs(dx(x,6.7)) >= 1.25)
        living = r["prev"][t]
        return set(r["life"][t,living]), set(r["life"][t,living & between])

    living, local = members(start)
    initial = len(local)
    births = deaths = entering = leaving = 0
    for t in range(start+1, stop+1):
        after, new_local = members(t)
        births += len(new_local - living)
        deaths += len(local - after)
        entering += len((new_local & living) - local)
        leaving += len((local & after) - new_local)
        living, local = after, new_local
    assert len(local) == initial + births - deaths + entering - leaving
    return dict(initial=initial, final=len(local), births=births, deaths=deaths,
                entering=entering, leaving=leaving)


def tissue_metrics(r, start, stop):
    root_counts, heights = [], []
    retained = pairs = following = 0
    for t in range(start,stop):
        active = r["prev"][t]
        y,x = r["before"][t].T
        z = (9.75-y) % 10
        root_counts.append(np.count_nonzero(active & (z > 0) &
            (np.min(dx(x[:,None],CENTERS)**2,axis=1) + z*z <= .55**2)))
        b = max(branches(r,t), key=len, default=[])
        heights.append(float(z[b].max()) if len(b) else 0.)
        if not len(b) or z[b].max()<3:
            continue
        for tip in b[z[b]>z[b].max()-.5]:
            if r["vel"][t,tip,0]>=0:
                continue
            dist = dx(x[b],x[tip])**2 + (z[b]-z[tip])**2
            behind = b[(z[b]<z[tip]) & (dist<=.55**2)]
            for n in behind:
                if not (r["prev"][t+1,[n,tip]].all() and
                        np.array_equal(r["life"][t+1,[n,tip]],r["life"][t,[n,tip]])):
                    continue
                pairs += 1
                following += int(r["vel"][t,n,0] < 0)
                p,q=r["before"][t+1,[tip,n]]
                retained += int(np.sum(dx(p,q)**2) <= .55**2)
    return dict(roots=float(np.mean(root_counts)),height=float(np.mean(heights)),
                pairs=pairs,retained=retained,following=following)


def run_tests(mode, seeds):
    run = build("reference", True, patch_tests=mode=="patch", adhesion_tests=mode=="adhesion")
    rows = []
    for seed in seeds:
        base = run(seed,"native",0,256)
        row = dict(seed=seed)
        if mode == "patch":
            if seed == 3:
                row["between_32_to_64"] = movie_region_balance(base,32,64)
                row["between_64_to_96"] = movie_region_balance(base,64,96)
                row["cluster_count_96"] = len(patches(base,96))
            row["cluster_count_64"] = len(patches(base,64))
            row["all_components_64"] = len(branches(base,64))
            entry = next(((t,b) for t in range(32,81) for b in
                          sorted(patches(base,t),key=len,reverse=True)),None)
            if entry:
                t,b=entry
                focal=center(base,t,b)
                eligible=~flanks(base,t,focal,patches(base,t))
                row.update(start=t,center=focal)
                for name in ("native", *PATCH_TESTS):
                    r=base if name=="native" else run(seed,name,t,t+32,focal)
                    np.testing.assert_array_equal(r["before"][:t+1],base["before"][:t+1])
                    if name == "no_patch_D":
                        yy,xx = r["before"][t].T
                        source = r["prev"][t] & (abs(dx(xx,focal))<1.25) & (9.75-yy>1.25)
                        assert np.all(r["action"][t,source,9] == 0)
                    if name == "no_patch_inflow":
                        yy,xx = r["before"][t].T
                        lateral = dx(xx,focal)
                        mask = (r["prev"][t] & (abs(lateral)>=1.25) & (abs(lateral)<3.5) &
                                (9.75-yy>0) & (9.75-yy<=1.25))
                        assert np.all(r["vel"][t,mask,1]*lateral[mask] >= -1e-6)
                    row[name]=patch_outcome(r,t,focal,b,eligible)
            no_birth=run(seed,"no_birth",0,96)
            assert no_birth["births"][:96].sum()==0
            row["no_birth_peak_96"]=float(no_birth["height"][:96].max())
            row["native_peak_96"]=float(base["height"][:96].max())
        else:
            # All runs count for the from-reset test. The acute test keeps
            # the native history through hour 128 and includes only tall buds.
            row["early"]={}
            row["late"]={}
            established=any((9.75-base["before"][128,b,0]).max()>=3 for b in branches(base,128))
            for name in ("native", *ADHESION_TESTS):
                r=base if name=="native" else run(seed,name,0,96)
                np.testing.assert_array_equal(r["before"][0],base["before"][0])
                row["early"][name]=tissue_metrics(r,80,96)
                if established:
                    r=base if name=="native" else run(seed,name,128,160)
                    np.testing.assert_array_equal(r["before"][:129],base["before"][:129])
                    row["late"][name]=tissue_metrics(r,152,160)
        rows.append(row)
        print(mode,seed,flush=True)
    (HERE/'evidence'/f'initiation-{mode}.json').write_text(json.dumps(rows,indent=1)+'\n')


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=['patch','adhesion'])
    run_tests(ap.parse_args().mode,[3,*range(1152,1184)])
