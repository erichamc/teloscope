# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compare which source interventions retain their signs when a feedback gate is removed."""
import json

import matplotlib.pyplot as plt
import numpy as np

from biomarl.viz import plotting
from feedback_source_visuals import HERE, INK, LONG, SHORT, SYMBOL, save, tag


def mark(ax,y,data,color,marker,filled):
    mean,lo,hi=data
    ax.hlines(y,lo,hi,color=color,lw=1.5)
    ax.vlines((lo,hi),y-.065,y+.065,color=color,lw=.9)
    ax.plot(mean,y,marker,ms=5,mfc=color if filled else "white",mec=color,mew=1.15)


def main():
    study=json.loads((HERE/"evidence/illustrated-feedback/mixture-local.json").read_text())
    order=("reference","regulated","no_broad","no_short","published")
    labels=("Learned source","Both gates","Short gate only","Broad gate only","Published source")
    y=np.arange(len(order))[::-1]
    fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.25),sharey=True,
                           gridspec_kw={"width_ratios":[1.2,1.]})
    fig.subplots_adjust(left=.16,right=.96,top=.73,bottom=.20,wspace=.38)
    for ax in (a,b):
        plotting.conform_style(ax,color=INK,font_size=9,major_tick_length=3)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.grid(False)
        ax.axvline(0,color="#9caaa2",lw=.9,zorder=0)
        ax.set(yticks=y,yticklabels=labels,ylim=(-.45,4.55),xlabel="Change in short release per cell-hour")
        ax.tick_params(axis="y",length=0,pad=3)
    a.set(xlim=(-.032,.04),xticks=[-.03,-.015,0,.015,.03])
    b.set(xlim=(-.021,.012),xticks=[-.02,-.01,0,.01])
    tag(a,"A","Raising sensed short level by one")
    tag(b,"B","Weakening the broad gradient")
    fig.text(.16,.78,"●  Original short gradient       □  Quarter strength",fontsize=8.6,color=SHORT)
    fig.text(.67,.78,"Quarter strength minus original at the full shortfall",fontsize=8.3,color=LONG)
    # Position titles above the key for each set of estimates.
    for ax in (a,b):
        ax.title.set_y(1.)
        ax.set_title(ax.get_title(loc="left"),loc="left",y=1.21,fontsize=11.8,pad=0,
                     color=INK,weight="semibold")
    dose=study["delta_a"].index(1.)
    for pos,name in zip(y,order):
        r=study["summary"][name]
        mark(a,pos+.10,r["dose"][0][dose],SHORT,"o",True)
        mark(a,pos-.10,r["dose"][1][dose],SHORT,"s",False)
        mark(b,pos,r["quarter_long_minus_original"],LONG,"o",True)
    save(fig,"feedback_source_gate_test")


if __name__=="__main__":
    plotting.apply_style(base_font_size=10)
    plotting.set_plot_params(font_size=9,line_width=.75,dpi=200)
    main()
