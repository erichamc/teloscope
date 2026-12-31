# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Material flow and paired broad-cue dependence of four short-signal sources."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch
import numpy as np

from biomarl.viz import plotting
from feedback_source_transplant_figure import BODY, INK, MUTE, SOURCE, arrow, txt


HERE=Path(__file__).resolve().parent
DATA=HERE/"evidence/illustrated-feedback/source-channels.json"
GROUPS=("symbolic","learned_release","learned_supply","learned_both")
LABELS=("All three symbolic","Learned release only","Learned synthesis and decay only",
        "All three learned")


def flow(ax):
    ax.set(xlim=(0,625),ylim=(0,107),aspect="equal"); ax.axis("off")
    ax.add_patch(FancyBboxPatch((5,6),362,80,boxstyle="round,pad=1,rounding_size=31",
        facecolor="#eef4f4",edgecolor="#96b0ad",lw=1.1))
    txt(ax,25,70,"Growing cell",color=MUTE,fontsize=8.5)
    txt(ax,17,44,"Synthesis",color=SOURCE,weight="bold",fontsize=9.4)
    arrow(ax,(96,44),(119,44),SOURCE)
    txt(ax,191,46,"Short-signal store",color=INK,ha="center",weight="bold",fontsize=9.3)
    arrow(ax,(190,36),(190,23),SOURCE)
    txt(ax,190,15,"Intracellular decay",color=SOURCE,ha="center",fontsize=8.4)
    arrow(ax,(266,44),(408,44),SOURCE)
    txt(ax,328,61,"Release",ha="center",weight="bold",color=SOURCE,fontsize=9.4)
    # Released molecules enter extracellular space and can be sensed by a neighbor.
    for x,y,r in ((421,45,2.5),(429,56,1.7),(433,39,2.1),(442,47,2.2),
                  (448,57,1.5),(453,37,2.),(460,49,1.7),(473,45,1.3)):
        ax.add_patch(Circle((x,y),r,fc=SOURCE,ec="none"))
    ax.add_patch(Ellipse((522,46),81,65,fc="#e7eef4",ec="#96a6b8",lw=1.1))
    txt(ax,522,46,"Neighbor",ha="center",color=BODY,fontsize=8.8)


def verify(data):
    assert data["seeds"]==list(range(2208,2240)) and data["hours"]==256
    assert data["tall_threshold"]==4.05 and tuple(data["groups"])==GROUPS
    rng=np.random.default_rng(12171)
    draws=rng.integers(0,32,(20000,32))
    for g in GROUPS:
        paired=np.array([r["outcomes"][g+"_cut"]["tall"]-r["outcomes"][g+"_intact"]["tall"]
                         for r in data["episodes"]])
        rep=data["summary"]["tall"]["groups"][g]["cut_minus_intact"]
        np.testing.assert_allclose(paired.mean(),rep["mean"])
        np.testing.assert_allclose(np.percentile(paired[draws].mean(1),[2.5,97.5]),rep["ci95"])


def main():
    data=json.loads(DATA.read_text())
    verify(data)
    plotting.apply_style(dpi=145,base_font_size=9)
    fig=plt.figure(figsize=(6.55,4.06))
    fig.text(.026,.938,"A",color=INK,weight="bold",fontsize=12.6)
    fig.text(.074,.938,"How a growing cell supplies short signal",color=INK,weight="bold",fontsize=10.7)
    flow(fig.add_axes([.066,.591,.929,.321]))
    fig.text(.026,.540,"B",color=INK,weight="bold",fontsize=12.6)
    fig.text(.074,.540,"Sensitivity to the broad cue in symbolic tissue",color=INK,weight="bold",fontsize=10.7)
    fig.text(.074,.469,"The cut removes broad-gradient input to the shortfall response of all three controls.",
             color=MUTE,fontsize=8.55)
    ax=fig.add_axes([.427,.146,.511,.262])
    for i,g in enumerate(GROUPS):
        y=3-i
        estimate=data["summary"]["tall"]["groups"][g]["cut_minus_intact"]
        mean=100*estimate["mean"]; lo,hi=100*np.asarray(estimate["ci95"])
        ax.plot([lo,hi],[y,y],color=SOURCE,lw=1.6,solid_capstyle="round",zorder=2)
        ax.plot(mean,y,"o",ms=4.9,color=SOURCE,zorder=3)
    ax.axvline(0,ls="--",lw=.9,color="#a1b2a8",zorder=0)
    ax.set(yticks=range(4),yticklabels=LABELS[::-1],ylim=(-.47,3.47),xlim=(-23,12),
           xticks=[-20,-10,0,10],xlabel="Cut minus intact tall-bud time (percentage points)")
    plotting.conform_style(ax,font_size=8.8,color=INK,major_tick_length=3)
    ax.tick_params(axis="y",length=0,pad=8)
    ax.spines[["left","right","top"]].set_visible(False)
    ax.grid(False)
    plotting.save_figure(fig,HERE/"illustrations/feedback_source_channels",dpi=220,transparent=False)


if __name__=="__main__":
    main()
