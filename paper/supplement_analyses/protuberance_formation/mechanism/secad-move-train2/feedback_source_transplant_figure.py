# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Illustrate homogeneous short-source transplants and the paired broad-cue cut."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

from biomarl.viz import plotting


HERE = Path(__file__).resolve().parent
OUT = HERE/"illustrations"
DATA = HERE/"evidence/illustrated-feedback/source-transplant.json"
INK, MUTE = "#203c36", "#526960"
SOURCE, BODY, CUT = "#137a70", "#3d567c", "#a54c2b"
PALE, STROKE = "#dce8ed", "#738c9d"


def line(ax,x,y,color,lw=1.15,**kwargs):
    ax.plot(x,y,color=color,lw=lw,**kwargs)


def txt(ax,x,y,s,**kwargs):
    spec=dict(color=INK,fontsize=9.2,va="center")
    spec.update(kwargs)
    return ax.text(x,y,s,**spec)


def arrow(ax,tail,head,color):
    ax.annotate("",head,tail,arrowprops=dict(arrowstyle="-|>",lw=1.6,color=color,
                                            shrinkA=0,shrinkB=0,mutation_scale=10))


def program_map():
    fig=plt.figure(figsize=(7.2,3.72))
    ax=fig.add_axes((.015,.035,.97,.93))
    ax.set(xlim=(0,710),ylim=(0,345),aspect="equal")
    ax.axis("off")
    txt(ax,2,330,"A",weight="bold",fontsize=13)
    txt(ax,30,330,"Every growing cell uses the same pair of rules",weight="bold",fontsize=11.2)
    # A single homogeneous cohort above the fixed basal row. The small glyph
    # represents the controlled short-signal store in every growing cell.
    for x in range(36,218,29):
        ax.add_patch(Circle((x,184),14.4,ec="#76857a",fc="#c5cfc6",lw=.85))
    for x,y in ((49,208),(78,208),(107,208),(136,208),(165,208),(194,208),
                (90,232),(119,232),(148,232),(105,256),(134,256),(121,280)):
        ax.add_patch(Circle((x,y),14.4,ec=STROKE,fc=PALE,lw=1.05))
        for a,b in ((-3,-2),(2,-1),(0,3)):
            ax.add_patch(Circle((x+a,y+b),1.65,ec="none",fc=SOURCE))
    txt(ax,117,155,"Basal cells",ha="center",color=MUTE,fontsize=8.6)
    line(ax,[150,177,261],[232,267,267],SOURCE)
    txt(ax,273,274,"Short-signal source",color=SOURCE,weight="bold",fontsize=10.3)
    txt(ax,273,251,"Synthesis, intracellular loss and release in growing cells")
    line(ax,[203,235,261],[212,211,211],BODY)
    line(ax,[212,235,235],[184,184,211],BODY)
    txt(ax,273,217,"Remaining controls",color=BODY,weight="bold",fontsize=10.3)
    txt(ax,273,194,"Other growing-cell decisions and all basal-cell decisions")
    txt(ax,273,166,"Either assignment can use the learned or symbolic rule.",color=MUTE,fontsize=8.6)
    txt(ax,2,125,"B",weight="bold",fontsize=13)
    txt(ax,30,125,"Test the broad cue in a cell sensing a shortfall",weight="bold",fontsize=11.2)
    txt(ax,31,83,"Short signal below\nthe growing-cell mean",fontsize=9.25)
    txt(ax,31,34,"Broad-signal gradient",color=CUT,fontsize=9.25)
    txt(ax,303,70,"Adjustment to the\nshort-signal source",ha="center",fontsize=9.5,weight="bold")
    txt(ax,506,70,"Synthesis, loss\nand release",ha="center",fontsize=9.25)
    arrow(ax,(197,81),(229,73),MUTE)
    arrow(ax,(191,34),(229,61),CUT)
    # Visually interrupt only the broad-gradient branch feeding the adjustment.
    line(ax,[204,217],[52,40],CUT,1.8)
    line(ax,[204,217],[40,52],CUT,1.8)
    arrow(ax,(380,70),(442,70),SOURCE)
    txt(ax,217,19,"Cut only this input",color=CUT,fontsize=8.5)
    plotting.save_figure(fig,OUT/"feedback_source_transplant_design",dpi=220,transparent=False)


def observations():
    data=json.loads(DATA.read_text())["summary"]["tall"]
    # Group rows by recipient. Within a recipient, compare the two donors.
    pairs=(("reference","reference"),("reference","regulated"),
           ("regulated","reference"),("regulated","regulated"))
    rows=[]
    for body,donor in pairs:
        native,cut=("native","zero_broad") if body==donor else ("swap","swap_zero")
        full=data["arms"][f"{body}_{native}"]
        altered=data["arms"][f"{body}_{cut}"]
        delta=data["contrasts"][f"{body}_body_{donor}_source_cut_minus_intact"]
        np.testing.assert_allclose(delta["mean"],altered["mean"]-full["mean"],atol=1e-8)
        rows.append((body,donor,full,altered,delta))
    return rows


def estimate(ax,data,y,c,marker,fill=True):
    lo,hi=100*np.asarray(data["ci95"])
    ax.plot([lo,hi],[y,y],color=c,lw=1.5,solid_capstyle="round")
    ax.plot(100*data["mean"],y,marker,ms=5.5,mfc=c if fill else "white",mec=c,mew=1.15)


def marker_key(fig,x,y,text,color,marker,fill):
    fig.add_artist(Line2D([x],[y],transform=fig.transFigure,marker=marker,ms=5,
                          mfc=color if fill else "white",mec=color,mew=1.15,ls="none"))
    fig.text(x+.014,y,text,va="center",fontsize=8.7,color=color)


def outcomes():
    rows=observations()
    fig=plt.figure(figsize=(8.15,3.37))
    ax=fig.add_axes([.291,.206,.343,.530])
    effect=fig.add_axes([.743,.206,.24,.530])
    ys=[3.47,2.50,1.22,.25]
    for plot in (ax,effect):
        plot.set(ylim=(-.10,3.83),yticks=[])
        plotting.conform_style(plot,font_size=8.8,color=INK,major_tick_length=3)
        plot.spines[["top","right","left"]].set_visible(False)
        plot.grid(False)
    ax.set(xlabel="Hours with a tall attached bud (%)")
    effect.set(xlabel="Change (percentage points)")
    effect.axvline(0,color="#a6b4ab",ls="--",lw=.9,zorder=0)
    # Both branches were paired from reset within each seed. Their mean
    # occupancy and the interval on the WITHIN-SEED change are distinct.
    for y,(body,donor,intact,cut,delta) in zip(ys,rows):
        yf=fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
        name={"reference":"Learned","regulated":"Symbolic"}
        fig.text(.027,yf,name[donor],color=SOURCE,fontsize=9.2,va="center")
        fig.text(.157,yf,name[body],color=BODY,fontsize=9.2,va="center")
        estimate(ax,intact,y+.12,SOURCE,"o")
        estimate(ax,cut,y-.12,CUT,"s",fill=False)
        estimate(effect,delta,y,INK,"o")
    for x,s,c in ((.027,"Short\nsource",SOURCE),(.157,"Remaining\ncontrols",BODY)):
        fig.text(x,.788,s,color=c,va="center",weight="bold",fontsize=9.4)
    fig.text(.266,.914,"A",weight="bold",fontsize=12.7,color=INK)
    fig.text(.291,.914,"Tall-bud occupancy",weight="bold",fontsize=10.5,color=INK)
    fig.text(.713,.914,"B",weight="bold",fontsize=12.7,color=INK)
    fig.text(.743,.914,"Effect of the cut",weight="bold",fontsize=10.5,color=INK)
    marker_key(fig,.303,.800,"Intact",SOURCE,"o",True)
    marker_key(fig,.396,.800,"Broad input cut",CUT,"s",False)
    fig.text(.743,.791,"Cut minus intact",color=MUTE,fontsize=8.7)
    upper=max(v["ci95"][1] for _,_,a,b,_ in rows for v in (a,b))*100
    ax.set_xlim(-1,np.ceil(upper/10)*10+1)
    ax.set_xticks(np.arange(0,upper+9,10))
    low=min(v["ci95"][0] for *_,v in rows)*100
    high=max(v["ci95"][1] for *_,v in rows)*100
    ends=(min(-10,np.floor(low/10)*10),max(10,np.ceil(high/10)*10))
    effect.set_xlim(ends[0]-1,ends[1]+1)
    effect.set_xticks(np.arange(np.ceil(ends[0]/20)*20,ends[1]+1,20))
    plotting.save_figure(fig,OUT/"feedback_source_transplant_outcomes",dpi=220,transparent=False)


if __name__=="__main__":
    plotting.apply_style(dpi=145,base_font_size=9.2)
    program_map()
    outcomes()
