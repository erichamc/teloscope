# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Seed-paired effects and episode-block uncertainty for the feedback experiments."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/"evidence"


def read(path):
    return json.loads(path.read_text())


def estimate(values, counts=None):
    """Ratio of sums; resample whole episodes, preserving missing eligible frames."""
    a=np.asarray(values,dtype=float)
    b=np.ones_like(a) if counts is None else np.asarray(counts,dtype=float)
    idx=np.random.default_rng(119).integers(len(a),size=(16000,len(a)))
    den=b[idx].sum(1)
    resampled=a[idx].sum(1)[den>0]/den[den>0]
    return [float(a.sum()/b.sum()),*np.quantile(resampled,[.025,.975]).tolist()]


def arm_summary(rows, baseline):
    keys=("score","peak","reach3","fraction_half","final_n","late_share","qA","qD","death_rate")
    result={}
    for name in rows[0]["arms"]:
        info={}
        for key in keys:
            present=np.array([v["arms"][name][key] for v in rows])
            ordinary=np.array([v["arms"][baseline][key] for v in rows])
            info[key]=dict(value=estimate(present),difference=estimate(present-ordinary))
        info["score_q10"]=float(np.quantile([v["arms"][name]["score"] for v in rows],.10))
        result[name]=info
    return result


def neck_summary(rows):
    report={}
    for level in ("all",1,2,3):
        selected=[[f for f in row["frames"] if level=="all" or f["paths"]==level] for row in rows]
        n=np.array([len(a) for a in selected])
        if not n.sum(): continue
        out=dict(frames=int(n.sum()), contributing_seeds=int((n>0).sum()))
        keys=("targeted","shuffled","independent_05","independent_15","actual_disconnected")
        def pool(fn):
            return estimate([sum(fn(v) for v in a) for a in selected],n)
        for key in keys:
            out[key]=pool(lambda v: v[key])
        out["native_minus_shuffled"]=pool(lambda v:v["targeted"]-v["shuffled"])
        sample=next(v for a in selected for v in a)
        if "conditioned" in sample:
            for key in sample["conditioned"]:
                out[key]=pool(lambda v:v["conditioned"][key])
            out["any_random_pivotal"]=pool(lambda v:v["pivotal_random_hit"])
        report[level]=out
    return report


def pulse_summary(rows):
    out={}
    for group in ("seen","hidden"):
        q=np.array([r[group]["release_per_cell"][0] for r in rows])
        field=np.array([r[group]["grid_excess"] for r in rows])
        out[group]=dict(first_release=estimate(q), eight_hour_absolute_exposure=estimate(abs(field[:,1:9]).sum(1)))
    for key, function in (("delta_first_release",lambda v:v["release_per_cell"][0]),
                          ("delta_grid_at_one",lambda v:v["grid_excess"][1]),
                          ("delta_grid_at_eight",lambda v:v["grid_excess"][8]),
                          ("delta_eight_hour_exposure",lambda v:sum(abs(x) for x in v["grid_excess"][1:9]))):
        out[key]=estimate([function(r["seen"])-function(r["hidden"]) for r in rows])
    return out


if __name__=="__main__":
    out={}
    for actor in ("reference","symbolic"):
        data={}
        data["task"]=arm_summary(read(EVIDENCE/f"feedback-{actor}.json"),"native")
        data["pulse"]=pulse_summary(read(EVIDENCE/f"feedback-pulse-{actor}.json"))
        data["neck"]=neck_summary(read(EVIDENCE/f"feedback-neck-{actor}.json"))
        noise=read(EVIDENCE/f"feedback-noise-{actor}.json")
        data["noise"]=arm_summary(noise,"local_quiet")
        for key in ("score","fraction_half"):
            def change(row,gain):
                return row["arms"][f"{gain}_bursty"][key]-row["arms"][f"{gain}_quiet"][key]
            data["noise"][f"interaction_{key}"]=estimate([change(r,"local")-change(r,"half") for r in noise])
        out[actor]=data
    out["neck_replication"]=neck_summary(read(EVIDENCE/"feedback-neck-reference-conditioned.json"))
    kicks=read(EVIDENCE/"feedback-jitter.json")
    sizes=[len(row["frames"]) for row in kicks]
    out["displacement"]=dict(frames=sum(sizes), contributing_seeds=sum(n>0 for n in sizes), amplitudes=[])
    for i,amp in enumerate((.005,.015,.03)):
        failures=[sum(f["failures"][i] for f in row["frames"]) for row in kicks]
        certified=sum(f["depth_order_preserved"] and f["margin"]>2*amp+1e-6
                      for row in kicks for f in row["frames"])
        out["displacement"]["amplitudes"].append(dict(world_units=amp, diameter_fraction=amp/.5,
                                                       certified_frames=certified, loss=estimate(failures,sizes)))
    out["risk_quartile_task"]=arm_summary(read(EVIDENCE/"feedback-conditioned-task.json"),"native")
    combined={}
    for convention, suffix in (("bounded",""), ("log_odds","-log-odds")):
        rows=[]
        for cohort in ("","-cross"):
            rows.extend(read(EVIDENCE/f"feedback-source-interaction{suffix}{cohort}.json")["episodes"])
        rows.sort(key=lambda r:r["seed"])
        assert [r["seed"] for r in rows]==list(range(1872,1936))
        combined[convention]=rows
    assert all(a["arms"]["native"]==b["arms"]["native"] for a,b in zip(*combined.values()))
    out["source_interaction"]={}
    for convention, rows in combined.items():
        result=arm_summary(rows,"native")
        for arm in result:
            result[arm]["at_boundary"]=estimate([r["arms"][arm]["at_boundary"] for r in rows])
        result["long_minus_short_occupancy"]=estimate(
            [r["arms"]["long_slope_response"]["fraction_half"]-r["arms"]["short_slope_response"]["fraction_half"]
             for r in rows])
        out["source_interaction"][convention]=result

    # Transport two development-cohort release responses at the same hour.
    # Class abundance is the only input drawn from confirmation tissues.
    dev=read(HERE/"feedback_source_dev_reference.json")
    validation=read(HERE/"feedback_source_confirm_transport_reference.json")
    out["short_source_forecast"]={}
    for cls in ("poor/flat","poor/steep"):
        cells=[r["matched"]["96"][cls] for r in dev]
        gain=sum(x["sum_change"] for x in cells)/sum(x["n"] for x in cells)
        held=[r["matched"][cls] for r in validation]
        out["short_source_forecast"][cls]=dict(development_per_cell=gain,
            held_cells=sum(x["n"] for x in held),predicted_total=gain*sum(x["n"] for x in held),
            observed_total=sum(x["sum_change"] for x in held))
    (EVIDENCE/"feedback-summary.json").write_text(json.dumps(out,indent=1)+"\n")
