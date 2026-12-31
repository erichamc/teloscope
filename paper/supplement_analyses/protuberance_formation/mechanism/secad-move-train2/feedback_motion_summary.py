# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize pre-specified late motion cuts, reset controls and same-state physical forks.

The two-cue account predicts that reflecting the angle about the dominant gradient
hurts late attachment more than shuffling speeds, and that reflection while the
long cue dominates accounts for more loss than when the short cue dominates.
Short-only attraction should maintain established architecture more effectively
than it initiates it. In an unchanged pre-state, mirroring should loosen the
limiting contacts linking elevated cells to the base. Compare whole seeds, with
the 32-seed confirmation held apart from the eight-seed exploration.
"""
import json
import numpy as np

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def interval(values, indices):
    return np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()


def summarize(name):
    data=json.loads((ROOT/name).read_text())
    rows=[r["arms"] for r in data["rows"]]
    results={}
    for selection in ("all","initially_tall"):
        selected=rows if selection=="all" else [r for r in rows if
            r["native"]["initial_height"] is not None and r["native"]["initial_height"]>=4.05]
        if not selected:
            continue
        n=len(selected)
        idx=np.random.default_rng(505).integers(0,n,(20000,n))
        groups={}
        for k in rows[0]:
            out={}
            for metric in ("score","fraction_tall","reach3","peak","treatment_fraction_tall",
                           "early_height","early_fraction_tall","last_height","final_cells"):
                v=np.asarray([r[k][metric] for r in selected])
                a=np.asarray([r["native"][metric] for r in selected])
                out[metric]=dict(mean=float(v.mean()),delta=float((v-a).mean()),
                                 paired_ci=interval(v-a,idx))
            groups[k]=out
        # Matched differences among active comparators test the localized mechanism.
        contrasts={}
        for first,second in (("mirror_if_long","mirror_if_short"),("mirror_heading","random_heading"),
                             ("mirror_heading","swap_speed"),("short_only","long_only"),
                             ("matched_long","matched_short")):
            if first in groups and second in groups:
                d=np.asarray([r[first]["treatment_fraction_tall"]-r[second]["treatment_fraction_tall"]
                              for r in selected])
                contrasts[f"{first}_minus_{second}"]=[float(d.mean()),*interval(d,idx)]
        results[selection]=dict(n=n,arms=groups,tall_hour_contrasts=contrasts)
    return results


def contacts(name):
    data=json.loads((ROOT/name).read_text())
    n=len(data)
    idx=np.random.default_rng(506).integers(0,n,(20000,n))
    groups={}
    for kind in next(iter(data.values())):
        for lo in (0.,.52):
            per_seed=np.zeros((n,4))
            for i,v in enumerate(data.values()):
                for radius,count,delta,native,cut in v[kind]:
                    if radius==lo:
                        per_seed[i]+=[count,delta,native,cut]
            pooled=per_seed.sum(axis=0)
            sample=per_seed[idx].sum(axis=1)
            mask=sample[:,0]>0
            rate=sample[mask,1:]/sample[mask,:1]
            ci=lambda v:np.quantile(v,[.025,.975]).tolist()
            groups[f"{kind}_{lo}"]=dict(observations=int(pooled[0]),
                seeds_with_observations=int(np.sum(per_seed[:,0]>0)),
                native_retained=int(pooled[2]), mirrored_retained=int(pooled[3]),
                native_minus_mirror_radius=float(pooled[1]/pooled[0]), radius_ci=ci(rate[:,0]),
                retained_fraction_difference=float((pooled[2]-pooled[3])/pooled[0]),
                retained_difference_ci=ci(rate[:,1]-rate[:,2]))
    return groups


if __name__=="__main__":
    data={actor:dict(
        late=summarize("feedback_motion_late"+("" if actor=="reference" else "_symbolic")+".json"),
        reset=summarize("feedback_motion_reset_"+actor+".json"),
        matched=summarize("feedback_motion_matched_"+actor+"_1600.json"),
        contact=contacts("feedback_motion_contact_"+actor+".json"))
        for actor in ("reference","symbolic")}
    (ROOT/"feedback_motion_summary.json").write_text(json.dumps(data,indent=1)+'\n')
