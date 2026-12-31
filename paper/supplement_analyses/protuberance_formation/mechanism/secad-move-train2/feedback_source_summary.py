# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Seed-level paired estimates and pooled conditional flux with episode bootstrap."""
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
SEEDS=np.arange(1640,1672)
DRAW=np.random.default_rng(31082).integers(0,len(SEEDS),size=(20000,len(SEEDS)))
MEASURES=("score","reach3","fraction_half","qA","final_n")


def read(name):
    rows=json.loads((HERE/f"feedback_source_confirm_{name}.json").read_text())
    np.testing.assert_array_equal([r["seed"] for r in rows],SEEDS)
    return rows


def summary(values, weights=None):
    # For group flux sums, each denominator is the group's cell count in that seed.
    v=np.asarray(values,dtype=float)
    w=np.ones_like(v) if weights is None else np.asarray(weights,dtype=float)
    result = np.quantile(v[DRAW].sum(1)/w[DRAW].sum(1),[.025,.975])
    return [float(v.sum()/w.sum()), *result.tolist()]


def control_table(rows,channel):
    return {k:summary([r[channel][k] for r in rows]) for k in MEASURES}


def contrast(rows,left,right):
    return {k:summary([r[left][k]-r[right][k] for r in rows]) for k in MEASURES}


def matched(rows,group):
    cells=[r["matched"].get(group,{}) for r in rows]
    n=[c.get("n",0) for c in cells]
    return dict(n=sum(n),flux=summary([c.get("sum_flux",0.) for c in cells],n),
        diff=summary([c.get("sum_change",0.) for c in cells],n),
        head_diff={k:summary([c.get("per_head_sum",(0.,0.,0.))[i] for c in cells],n)
                   for i,k in enumerate(("synthesis","decay","release"))})


def run():
    out = {}
    for actor in ("reference","symbolic","revised","regions"):
        rows=read(actor)
        arms=[k for k in rows[0] if k!="seed"]
        out[actor]={k:control_table(rows,k) for k in arms}
        out[actor]["minus_native"]={k:contrast(rows,k,"native") for k in arms if k!="native"}
        if actor in ("reference","revised"):
            out[actor]["poor_minus_rich"]=contrast(rows,"source_raise_poor","source_lower_rich")
        if actor=="regions":
            out[actor]["growth_minus_init"]=contrast(rows,"poor_any/growth","poor_any/init")
            out[actor]["weak_minus_strong"]=contrast(rows,"poor_weak/all","poor_strong/all")
        else:
            transport=read("transport_"+actor)
            out[actor]["matched"]={g:matched(transport,g) for g in
                    ("poor/flat","poor/steep","rich/flat","rich/steep","poor/all","rich/all")}
            if actor=="reference":
                nb=[r["neighbor"] for r in transport if "neighbor" in r]
                eligible=[r for r in nb if abs(r["delta_q"])>1.e-6]
                out[actor]["neighbor"]=dict(n=len(nb),valid=len(eligible),
                    same_sign=sum(bool(r["delta_q"]*r["delta_neighbor"]>0.) for r in eligible),
                    mean_distance=float(np.mean([r["distance"] for r in eligible])),
                    mean_abs_nearest=float(np.mean([abs(r["delta_neighbor"]) for r in eligible])),
                    mean_abs_far=float(np.mean([r["far_abs"] for r in eligible])),
                    mean_abs_q=float(np.mean([abs(r["delta_q"]) for r in eligible])))
    revised=read("revised")
    frozen=read("symbolic")
    out["candidate_minus_historical"]={k:summary([a["native"][k]-b["native"][k]
                    for a,b in zip(revised,frozen,strict=True)]) for k in MEASURES}
    (HERE/"feedback_source_summary.json").write_text(json.dumps(out,indent=1)+"\n")
    return out


if __name__=="__main__":
    run()
