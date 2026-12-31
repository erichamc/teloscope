# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize matched trajectories with replay seeds as the independent units."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def summary():
    def load(name):
        return json.loads((ROOT/f"feedback_fate{name}.json").read_text())
    base, part, source = [load(v) for v in ("", "_selective", "_patch")]
    seeds = [str(v) for v in range(1504,1536)]
    rows=[base[s]|part[s] for s in seeds]
    random=np.random.default_rng(764)
    index=random.integers(0, len(seeds), (20000,len(seeds)))
    def average(x):
        x=np.array(x)
        return [float(x.mean()),*np.quantile(x[index].mean(axis=1),[.025,.975]).tolist()]
    effects={}
    for arm in rows[0]:
        effect={}
        for name in ("mean_reward","peak","late_height","late_reward","n_end","hours_above_3","deaths_during_pulse","births_during_pulse"):
            v=np.array([r[arm][name] for r in rows])
            native=np.array([r["native"][name] for r in rows])
            effect[name] = dict(mean=float(v.mean()),paired_effect=average(v-native))
        effect["peak_at_least_3"]=sum(r[arm]["peak"]>=3 for r in rows)
        effect["late_mean_height_at_least_3"]=sum(r[arm]["late_height"]>=3 for r in rows)
        effect["final_population_full"]=sum(r[arm]["n_end"]==128 for r in rows)
        effects[arm]=effect
    first={}
    for arm in ("pulse_scalar","pulse_gradient"):
        first[arm]={}
        for k in rows[0][arm]["first_hour"]:
            counts=np.array([r[arm]["first_hour"][k] for r in rows])
            # Cluster bootstrap of the cell-weighted risk difference.
            pooled=counts.sum(axis=0)
            resampled=counts[index].sum(axis=1)
            diff=(resampled[:,2]-resampled[:,1])/resampled[:,0]
            first[arm][k]=dict(counts=pooled.tolist(),
                               risk_difference=[float((pooled[2]-pooled[1])/pooled[0]),
                               *np.quantile(diff,[.025,.975]).tolist()])
    patch={}
    for k in source[seeds[0]]["groups"]:
        groups = [source[s]["groups"][k] for s in seeds]
        n = sum(r["n"] for r in groups)
        patch[k]=dict(n=n, **{j:sum(r[j] for r in groups) for j in ("new_death","saved","baseline_death")},
                      **{j:sum(r[j] for r in groups)/n for j in ("delta_d","delta_slope","delta_dot")})
    paths = load("_paths")
    path_sums={}
    for arm,mode in (("pulse_scalar",1),("pulse_gradient",2)):
        data=[]
        for seed in seeds:
            def count(trajectory, decision):
                return sum(g["choices"][decision]
                           for hour in paths[seed][trajectory] for g in hour["classes"].values())
            data.append([count("native",0),count("native",mode),count(arm,mode),count(arm,0)])
        values = np.array(data)
        path_sums[arm] = {"native_baseline":average(values[:,0]),
                          "native_states_with_altered_choice":average(values[:,1]),
                          "altered_states_with_altered_choice":average(values[:,2]),
                          "altered_states_with_native_choice":average(values[:,3]),
                          "direct_on_native":average(values[:,1]-values[:,0]),
                          "state_effect_using_altered_choice":average(values[:,2]-values[:,1]),
                          "realized_total":average(values[:,2]-values[:,0])}
    cohorts=load("_cohorts")
    lineage={}
    for arm in ("pulse_scalar","pulse_gradient"):
        lineage[arm]={side:{
            group:np.mean([np.sum([hour[side][group] for hour in cohorts[seed][arm]],axis=0)
                           for seed in seeds],axis=0).tolist()
            for group in ("shared","exclusive","new")} for side in ("native","changed")}
    return dict(conditions=effects, first_hour_96=first, patch_97=patch,
                death_decomposition_96_112=path_sums, founder_partition_96_112=lineage)


if __name__=="__main__":
    (ROOT/"feedback_fate_summary.json").write_text(json.dumps(summary(),indent=1)+"\n")
