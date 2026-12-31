# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize seed-level measurements, retaining paired intervention contrasts."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
args = argparse.ArgumentParser(description=__doc__)
args.add_argument("--evidence",type=Path,default=HERE/"evidence/refinement")
folder = args.parse_args().evidence
rng = np.random.default_rng(102)

def estimate(values):
    a = np.array([x for x in values if x is not None],dtype=float)
    if not len(a):
        return None
    lo,hi = np.quantile(rng.choice(a,(10000,len(a)),replace=True).mean(1),[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),ci95=[float(lo),float(hi)],median=float(np.median(a)))

records = {}
data = {a:json.loads((folder/f"{a}.json").read_text()) for a in ("reference","symbolic")}
for actor,rows in data.items():
    entry = {}
    for test in ("native","no_A_secA","no_A_secD","no_move","no_death"):
        entry[test]={k:estimate([r[test][k] for r in rows]) for k in ("score","peak","final")}
    entry["height_successes"] = sum(r["native"]["peak"]>=3 for r in rows)
    entry["dominance"] = estimate([r["dominance"] for r in rows])
    entry["frontier"] = [estimate([r["frontier"][i] for r in rows]) for i in range(3)]
    entry["rescue"] = [estimate([r["rescue"]["protected"][i]-r["rescue"]["baseline"][i] for r in rows
                               if "rescue" in r]) for i in range(3)]
    entry["renewal"] = [[estimate([r["renewal"][i]["mean"][j] for r in rows if r["renewal"][i]["cohorts"]])
                         for j in range(2)] for i in range(2)]
    entry["renewal_contrast"] = estimate([r["renewal"][1]["mean"][1]-r["renewal"][0]["mean"][1]
        for r in rows if all(b["cohorts"] for b in r["renewal"])])
    records[actor] = entry
records["score_difference"] = estimate([s["native"]["score"]-r["native"]["score"] for r,s in
                                        zip(data["reference"],data["symbolic"],strict=True)])
for actor in data:
    source = folder/f"{actor}-fate.json"
    if not source.exists():
        continue
    paired = json.loads(source.read_text())
    contrasts = {}
    for test in ("boost_A_fate","halve_D_fate","halve_grad_D"):
        contrasts[test] = {}
        for region in ("all","slope_protects","alignment_dominates"):
            vals = np.array([r[test][region] for r in paired])
            contrasts[test][region] = dict(totals=vals.sum(0).tolist(),
                difference=estimate((vals[:,2]-vals[:,1]).tolist()))
    records[actor]["fate"] = contrasts
(folder/"summary.json").write_text(json.dumps(records,indent=2)+"\n")
for a in data:
    r=records[a]
    print(a)
    for k in ("native","no_A_secA","no_A_secD","no_move","no_death"):
        print(k, {v:round(e["mean"],4) for v,e in r[k].items()})
    for k in ("height_successes","dominance","frontier","rescue","renewal","renewal_contrast"):
        print(k,r[k])
print("paired score",records["score_difference"])
