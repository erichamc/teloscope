# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the full episode and a discriminating intervention for each final law."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student
from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
COLORS = {"network":"#245c85", "survey":"#898b91", "refined":"#087b68"}
LABELS = {"network":"Neural", "survey":"Survey symbolic", "refined":"Refined symbolic"}
CASES = [
    ("009", "Axis selection", "Pole contrast (field units)", "onset_confirmation",
     "score", "Episode score", ["native","D_off_early","D_rescue8"], ["Intact","Early D block","D rescue"]),
    ("014", "Organizer election", "One-organizer niche-hours (%)", "first_confirmation",
     "repair_pct", "Crowded niches repaired in 1 h (%)", ["native","no_slope"], ["Intact","Hide D slope"]),
    ("108", "Traveling wave", "Native directed wave power", "first_confirmation",
     "period", "Period (h)", ["native","cut_Dg_P","cut_Dg_R","supply"], ["Intact","Synthesis\ncut","Export\ncut","60% A\nsupply"]),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    plotting.apply_style()
    with (HERE/"worlds.csv").open() as f:
        records = list(csv.DictReader(f))
    with (HERE/"axis_onset_worlds.csv").open() as f:
        records.extend(csv.DictReader(f))
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 5.5))
    fig.subplots_adjust(left=.075, right=.985, bottom=.105, top=.82, hspace=.56, wspace=.42)
    for column,(case,title,ylabel,folder,metric,units,conditions,labels) in enumerate(CASES):
        top, lower = axes[:,column]
        for arm,color in COLORS.items():
            traces = []
            for file in sorted((args.raw/folder).glob(f"{case}-{arm}-native-*.npz")):
                with np.load(file) as data:
                    if case == "009":
                        trace = data["pole_contrast"]
                    elif case == "014":
                        trace = 50*((data["ring_n0"]==1).astype(float)+(data["ring_n1"]==1))
                    else:
                        trace = 2*data["reward/global_traveling_wave"]
                traces.append(trace.reshape(24, 8).mean(1))
            n = 48 if case == "009" else 32
            if len(traces) != n:
                raise ValueError(f"Expected {n} matched worlds for {case}")
            time = np.arange(4.5,193,8)
            mean = np.mean(traces, axis=0)
            half = student.ppf(.975,n-1)*np.std(traces, axis=0, ddof=1)/np.sqrt(n)
            top.fill_between(time,mean-half,mean+half,color=color,alpha=.10,lw=0)
            top.plot(time,mean,color=color,ls="--" if arm=="survey" else "-",lw=1.8,label=LABELS[arm])
            if arm == "survey":
                continue
            cohort = "81101" if case=="009" else "79401"
            for i, cond in enumerate(conditions):
                values = [float(r[metric]) for r in records if r["case"]==case and r["arm"]==arm
                          and r["cohort"]==cohort and r["condition"]==cond and r[metric]]
                n = len(values)
                half = student.ppf(.975,n-1)*np.std(values,ddof=1)/np.sqrt(n)
                lower.errorbar(i + (-.09 if arm=="network" else .09),np.mean(values),yerr=half,
                               color=color,fmt="o",ms=5,capsize=3,lw=1.3)
        top.set(title=title, xlabel="Hour",ylabel=ylabel,xlim=(1,192),xticks=[1,48,96,144,192])
        top.set_ylim(bottom=0)
        lower.set(xticks=range(len(labels)),xticklabels=labels,xlim=(-.45,len(labels)-.55),ylabel=units)
        if case!="108":
            lower.set_ylim(bottom=0)
        for ax in (top,lower):
            plotting.conform_style(ax,font_size=9,major_tick_length=3)
        top.title.set_fontsize(12)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.965),
               ncol=3,frameon=False,fontsize=10)
    plotting.save_figure(fig,HERE/"behavior_comparison",dpi=170,transparent=False)


if __name__ == "__main__":
    main()
