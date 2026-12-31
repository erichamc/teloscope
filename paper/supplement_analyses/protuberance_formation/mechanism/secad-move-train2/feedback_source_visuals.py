# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the source neighbourhood and paired secretion functions from measured evidence."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

from biomarl.viz import plotting


HERE=Path(__file__).resolve().parent
FIG=HERE/"illustrations"
INK="#243b35"
MUTED="#586b64"
SHORT="#127a70"
LIGHT_SHORT="#64a99c"
LONG="#a74e27"
LIGHT_LONG="#d18c65"
SYMBOL="#525e7a"
LIGHT_SYMBOL="#919aae"


def tag(ax,letter,title):
    ax.set_title(f"{letter}   {title}",loc="left",pad=12,fontsize=12,weight="semibold",color=INK)


def axis_style(ax):
    plotting.conform_style(ax,color=INK,font_size=9,major_tick_length=3)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(False)
    ax.axhline(0,color="#b5c3bb",lw=.85,zorder=0)
    ax.tick_params(pad=4)
    ax.yaxis.labelpad=6
    ax.xaxis.labelpad=6


def save(fig,name):
    plotting.save_figure(fig,FIG/name,formats=("png","pdf"),dpi=230,transparent=False)


def callout(ax,point,where,label,col,side="left"):
    ax.annotate(label,xy=point,xytext=where,ha=side,va="bottom",fontsize=9,color=col,
        weight="semibold",linespacing=1.23,arrowprops=dict(arrowstyle="-",color=col,lw=.9,
        shrinkA=2,shrinkB=1,connectionstyle="arc3,rad=0.06"),zorder=8)


def neighbourhood():
    data=json.loads((HERE/"evidence/feedback-source-neighborhood.json").read_text())
    fig,(tissue,prof)=plt.subplots(1,2,figsize=(8.7,3.25),gridspec_kw={"width_ratios":[1.3,1]})
    fig.subplots_adjust(left=.03,right=.97,bottom=.14,top=.83,wspace=.20)
    # The tissue axis preserves equal distances and draws actual simulated disks.
    tissue.set(xlim=(-2.7,2.7),ylim=(-2.0,1.6),aspect="equal")
    tissue.axis("off")
    prof.axis("off")
    tag(tissue,"A","Short-range transfer in a living bud")
    tag(prof,"B","Equal short level, different slopes")
    xy=np.asarray(data["relative_position"])
    ids=np.asarray(data["id"])
    level=np.asarray(data["long_readings"])
    longmap=LinearSegmentedColormap.from_list("measured_long",["#fbf1e5","#f3d6b7","#d89568"])
    norm=Normalize(9,19,clip=True)
    order=np.argsort(xy[:,1])
    for i in order:
        if ids[i] in (data["sender"],data["receiver"]):
            continue
        tissue.add_patch(Circle(xy[i],.24,ec="#b9977e",fc=longmap(norm(level[i])),lw=.7,zorder=2))
    s=xy[ids==data["sender"]][0]
    r=xy[ids==data["receiver"]][0]
    # A one-screening-length outline marks the physics, independently of the
    # threshold used to identify the receiver. It is not a transport cutoff.
    tissue.add_patch(Circle(s,.316,fill=False,ec=SHORT,lw=1.1,ls=(0,(2,2)),zorder=3))
    for point,face,col in [(s,"#6cb9a8",SHORT),(r,"#f4fcf8",SHORT)]:
        tissue.add_patch(Circle(point,.24,ec=col,fc=face,lw=1.4,zorder=4))
        tissue.add_patch(Circle(point,.048,ec=col,fc=col,lw=.6,zorder=5))
    callout(tissue,(-.16,.00),(-1.17,1.05),"Sender\nless short release",SHORT,"right")
    callout(tissue,(r[0]+.07,r[1]+.1),(1.02,1.13),"Receiver\nlower short reading",SHORT)
    dx,dy=data["long_direction"]
    start=np.array([1.40,.48])
    end=start+.68*np.array([dx,dy])
    tissue.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,
                                      lw=1.9,color=LONG,zorder=6))
    tissue.text(1.64,.14,"Long\ngradient",color=LONG,va="center",fontsize=9)
    # Same unit and scale as the scene. The contrast against the small dotted
    # ring visualizes the tenfold difference without a hard cutoff for either cue.
    tissue.plot([-1.58,1.58],[-1.78,-1.78],color=LONG,lw=1.4)
    tissue.vlines([-1.58,1.58],-1.82,-1.73,color=LONG,lw=1.15)
    tissue.text(0,-1.91,"Long screening length · 3.16 units",color=LONG,ha="center",va="top",fontsize=8.5)
    # Cross sections illustrate decreased gradient strength at an identical
    # focal level. Only the signs written at the right are measured.
    prof.set(xlim=(-1.32,1.78),ylim=(-1.2,1.43))
    prof.annotate("",xy=(1.18,-.94),xytext=(-1.15,-.94),
                  arrowprops=dict(arrowstyle="-|>",color=MUTED,lw=.8,mutation_scale=7))
    prof.annotate("",xy=(-1.12,1.13),xytext=(-1.12,-.94),
                  arrowprops=dict(arrowstyle="-|>",color=MUTED,lw=.8,mutation_scale=7))
    prof.text(-1.20,.10,"Short concentration",rotation=90,ha="center",va="center",fontsize=9,color=MUTED)
    prof.text(.00,-1.10,"Position across the sender",ha="center",va="center",fontsize=9,color=MUTED)
    x=np.linspace(-.96,.91,201)
    center=.12
    for scale,col,ls in ((1.,SHORT,"-"),(.25,LIGHT_SHORT,"--")):
        prof.plot(x,center+.98*scale*x,color=col,lw=2.5,ls=ls)
    prof.plot([0,0],[-.94,center],ls=(0,(2,2)),color=MUTED,lw=.8)
    prof.plot(0,center,"o",mfc="white",mec=INK,ms=5.3,mew=1.2,zorder=5)
    prof.text(-.04,.76,"Same reading\nat the sender",ha="right",va="center",color=INK,fontsize=9)
    prof.annotate("",xy=(-.025,center+.055),xytext=(-.20,.55),
                  arrowprops=dict(arrowstyle="-",lw=.8,color=INK))
    prof.text(.96,1.02,"Steep",color=SHORT,va="center",fontsize=10,weight="semibold")
    prof.text(.96,.80,"Release rises",color=SHORT,va="center",fontsize=9)
    prof.text(.96,.33,"Shallow",color=SHORT,va="center",fontsize=10,weight="semibold")
    prof.text(.96,.11,"Release falls",color=SHORT,va="center",fontsize=9)
    save(fig,"feedback_source_neighborhood")


def curve(ax,x,values,color,ls="-",symbol="o"):
    mean,lo,hi=np.asarray(values).T
    ax.fill_between(x,lo,hi,facecolor=color,alpha=.16,zorder=1)
    ax.plot(x,mean,color=color,ls=ls,marker=symbol,ms=3.7,mew=.6,lw=1.7,
            markeredgecolor=color,clip_on=False,zorder=3)


def concentration(report):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.25,2.82),sharex=True,sharey=True)
    fig.subplots_adjust(left=.10,right=.96,bottom=.23,top=.81,wspace=.24)
    x=report["delta_a"]
    for model,ax,panel in (("learned",a,"A"),("symbolic",b,"B")):
        cur=report["summary"][model]["dose"]
        axis_style(ax)
        ax.set(xlim=(-.05,2.05),ylim=(-.060,.063),xticks=[0,.5,1,1.5,2],yticks=[-.05,-.025,0,.025,.05],
               xlabel="Increase in sensed short signal")
        tag(ax,panel,"Learned source" if model=="learned" else "Published symbolic source")
        if model=="learned":
            curve(ax,x,cur[0],SHORT)
            curve(ax,x,cur[1],LIGHT_SHORT,"--","s")
            ax.text(.87,.048,"Original short gradient",color=SHORT,fontsize=8.9)
            ax.text(.48,-.052,"Quarter-strength short gradient",color=SHORT,fontsize=8.9)
        else:
            np.testing.assert_array_equal(cur[0],cur[1])
            curve(ax,x,cur[0],SYMBOL)
            ax.text(.54,-.038,"Both short gradients",color=SYMBOL,fontsize=8.9)
    a.set_ylabel("Change in short release per cell-hour")
    save(fig,"feedback_source_concentration_curves")


def shortage(report):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.05,3.05),sharey=True)
    fig.subplots_adjust(left=.10,right=.96,bottom=.24,top=.81,wspace=.26)
    x=np.asarray(report["fraction_of_natural_shortage"])*100
    scale=np.asarray(report["long_scales"])*100
    for ax in (a,b):
        axis_style(ax)
        ax.set(xlim=(-2,102),ylim=(-.027,.028),xticks=[0,25,50,75,100],yticks=[-.02,-.01,0,.01,.02])
    for name,col,light in (("learned",SHORT,LIGHT_SHORT),("symbolic",SYMBOL,LIGHT_SYMBOL)):
        arr=np.asarray(report["summary"][name]["shortage"])
        curve(a,x,arr[-1],col)
        curve(a,x,arr[report["long_scales"].index(.25)],light,"--","s")
        curve(b,scale,arr[:,-1],col)
    a.set(xlabel="Fraction of each cell’s shortfall sensed (%)",ylabel="Change in short release per cell-hour")
    b.set(xlabel="Long-gradient strength retained (%)")
    tag(a,"A","Response as the shortfall grows")
    tag(b,"B","Response at the full shortfall")
    # Actor and line style are identified locally, with duplicate labels avoided.
    a.text(37,.0225,"Symbolic source",color=SYMBOL,fontsize=9,weight="semibold")
    a.text(62,-.024,"Learned source",color=SHORT,fontsize=9,weight="semibold")
    a.plot([4,12],[-.0195,-.0195],c=INK,lw=1.3)
    a.plot([4,12],[-.024,-.024],c=INK,lw=1.3,ls="--")
    a.text(15,-.0195,"Original long gradient",va="center",color=INK,fontsize=7)
    a.text(15,-.024,"Quarter strength",va="center",color=INK,fontsize=7)
    b.text(38,.0203,"Symbolic source",color=SYMBOL,fontsize=9,weight="semibold")
    b.text(28,-.023,"Learned source",color=SHORT,fontsize=9,weight="semibold")
    save(fig,"feedback_source_shortage_curves")


if __name__=="__main__":
    plotting.apply_style(base_font_size=10)
    plotting.set_plot_params(font_size=9,tick_label_size=8,line_width=.75,dpi=200)
    report=json.loads((HERE/"evidence/feedback-source-curves.json").read_text())
    neighbourhood()
    concentration(report)
    shortage(report)
