# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the gap schematic and paired survival response in the feedback study."""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

from biomarl.viz import plotting
from build_card_illustrations import (
    ARRIVAL_SITE, DAUGHTER_SITE, GAP, INK, LONG, OUTLINE,
    PARENT_SITE, SHORT, SOFT, TRACK, stalk, stalk_xy,
)

HERE=Path(__file__).resolve().parent
ART=HERE / "illustrations"


def label(ax,x,y,value,*,size=10,weight="normal",color=INK,ha="left",va="center"):
    return ax.text(x,y,value,fontsize=size,fontweight=weight,color=color,
                   ha=ha,va=va,linespacing=1.27,zorder=10)


def connect(ax,points):
    ax.plot(*np.array(points[:-1]).T,color="#8d9e96",lw=1.15,zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1],arrowstyle="-|>",
                                 color="#8d9e96",lw=1.2,mutation_scale=10,zorder=1))


def callout(ax,x,y,site,words,color,align="left"):
    ax.plot([x,site[0]],[y,site[1]],lw=.8,color=color,zorder=7)
    label(ax,x,y-2,words,size=8.7,color=color,ha=align,va="bottom")


def panel(ax,x,y,letter,title):
    label(ax,x-15,y,letter,size=12,weight="bold",ha="right")
    label(ax,x,y,title,size=11.8,weight="bold")


def gap():
    fig,ax=plt.subplots(figsize=(9.3,4.55))
    ax.set_xlim(0,900); ax.set_ylim(430,0); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(left=.01,right=.99,bottom=.005,top=.995)
    # Every scene has identical positions and scale for cells unaffected by the
    # depicted events. Only the highlighted emitters' short fields are shown.
    step=21.5
    waiting=(-2.7,1.4)
    x0, y0 = 122, 219
    x1,x2,y1,y2=420,712,102,314
    panel(ax,48,137,"A","Initial gap (schematic)")
    stalk(ax,x0,y0,step,parent=True,neighbor=waiting,sources=(waiting,))
    sx,sy=stalk_xy(x0,y0,step,waiting)
    px,py=stalk_xy(x0,y0,step,PARENT_SITE)
    ax.plot([77,sx-3],[279,sy+8],color=SHORT,lw=.8,zorder=7)
    label(ax,80,290,"Short-signal source",size=8.7,color=SHORT,ha="center")
    ax.plot([173,px+1],[178,py-7],color=TRACK,lw=.8,zorder=7)
    label(ax,177,173,"Receiver",size=8.7,color=TRACK,ha="left")
    # Shared baseline forks into the two equally possible orderings.
    connect(ax,[(180,219),(238,219),(238,102),(344,102)])
    connect(ax,[(238,219),(238,314),(344,314)])
    panel(ax,327,22,"B","A source enters the gap")
    stalk(ax,x1,y1,step,missing=GAP-{ARRIVAL_SITE},neighbor=ARRIVAL_SITE,
          parent=True,sources=(ARRIVAL_SITE,))
    label(ax,x1,169,"Short signal reaches the receiver.",size=10,ha="center")
    connect(ax,[(483,y1),(533,y1),(602,y1)])
    panel(ax,610,22,"C","The receiver can divide")
    stalk(ax,x2,y1,step,missing=(),neighbor=ARRIVAL_SITE,parent=True,
          daughter=True,sources=(ARRIVAL_SITE,DAUGHTER_SITE))
    dx,dy=stalk_xy(x2,y1,step,DAUGHTER_SITE)
    callout(ax,637,76,(dx-4,dy-4),"Daughter",TRACK,align="center")
    label(ax,x2,169,"A surviving parent needs a ready 21 h clock",size=10,ha="center")
    label(ax,x2,187,"and a free place for its daughter.",size=10,ha="center")
    panel(ax,327,232,"D","The gap stays open")
    # The receiver itself also secreted short signal while alive.
    stalk(ax,x1,y2,step,neighbor=waiting,parent=True,sources=(waiting,PARENT_SITE),dying=(PARENT_SITE,))
    label(ax,x1,381,"Without an arrival, the receiver",size=10,ha="center")
    label(ax,x1,398,"may die and cease releasing signal.",size=10,ha="center")
    connect(ax,[(483,y2),(533,y2),(602,y2)])
    panel(ax,610,232,"E","A second cell loses support")
    newly_exposed=(.5,0)
    stalk(ax,x2,y2,step,missing=GAP|{PARENT_SITE},neighbor=waiting,
          sources=(waiting,),marked=(newly_exposed,))
    # A dotted outline marks where the original tracked receiver used to sit.
    fx,fy=stalk_xy(x2,y2,step,PARENT_SITE)
    ax.add_patch(Circle((fx,fy),.46*step,facecolor="none",edgecolor=LONG,
                        linestyle=(0,(2,2)),linewidth=1.1,zorder=5))
    label(ax,x2,381,"The exposed neighbor now has fewer",size=10,ha="center")
    label(ax,x2,398,"nearby sources. The gap can widen.",size=10,ha="center")
    # This panel consists entirely of illustrations, so conventional axes would
    # have no physical reading. The response curves use normal manuscript axes.
    plotting.save_figure(fig,ART/"feedback_survival_gap",dpi=240,transparent=False)


def response():
    results=json.loads((HERE/"evidence/feedback-survival-response.json").read_text())
    x=np.array(results["short_levels"]); lengths=results["long_gradient_lengths"]
    means=np.asarray(results["mean"]); lower,upper=np.asarray(results["ci"])
    fig,axes=plt.subplots(1,2,figsize=(7.4,2.9),sharey=True)
    fig.subplots_adjust(left=.105,right=.975,bottom=.24,top=.77,wspace=.27)
    colors=("#b57345","#4e352d")
    for k,(ax,name) in enumerate(zip(axes,("Learned policy","Symbolic policy"))):
        plotting.conform_style(ax,color=INK,font_size=9,major_tick_length=3)
        ax.grid(False); ax.set_xlim(x[0],x[-1]); ax.set_ylim(-.02,1.015)
        ax.set_yticks(np.arange(0,1.01,.25))
        ax.set_yticklabels(["0","0.25","0.5","0.75","1"])
        ax.set_xlabel("Short-signal concentration",fontsize=10.2,labelpad=7)
        ax.text(-.16 if k==0 else -.10,1.15,"AB"[k],transform=ax.transAxes,
                color=INK,fontsize=12,fontweight="bold")
        ax.text(.0,1.15,name,transform=ax.transAxes,color=INK,fontsize=12,fontweight="bold")
        for j,color in enumerate(colors):
            ax.fill_between(x,lower[k,j],upper[k,j],color=color,alpha=.15,linewidth=0)
            ax.plot(x,means[k,j],color=color,lw=1.9,ls=("-" if j==0 else (0,(4,2))),
                    label=f"{lengths[j]:.1f}",zorder=3)
    axes[0].set_ylabel("Hourly death probability",fontsize=10.2,labelpad=7)
    axes[1].legend(loc="upper right",title="Long-gradient strength",frameon=False,
                   fontsize=8.3,title_fontsize=8.3,handlelength=2.2,borderaxespad=.18,
                   labelcolor=INK)
    plotting.save_figure(fig,ART/"feedback_survival_response",dpi=260,transparent=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels",choices=["all","gap","response"],default="all",nargs="?")
    which=parser.parse_args().panels
    plotting.apply_style(dpi=240,base_font_size=10)
    plotting.set_plot_params(font_size=10,tick_label_size=8.8,major_tick_length=3,dpi=240)
    mpl.rcParams["axes.grid"]=False
    if which in ("all","gap"):
        gap()
    if which in ("all","response"):
        response()
