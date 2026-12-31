# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the measured follower fork and controlled lateral motor functions."""
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.patheffects as effects
import numpy as np

from biomarl.viz import plotting
from replay import HERE


INK="#203c36"
MUTED="#51685f"
SHORT="#137a70"
LONG="#ad552a"
TRACK="#3d567c"
PALE="#dbe5dd"
EDGE="#9cafa1"


def style(ax):
    plotting.conform_style(ax,font_size=9,color=INK,major_tick_length=3)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(False)


def write(ax,x,y,s,**kw):
    base=dict(fontsize=8.7,color=INK)
    base.update(kw)
    return ax.text(x,y,s,**base)


def arrow(ax,tail,head,color,width=2):
    obj=ax.annotate("",head,tail,arrowprops=dict(arrowstyle="-|>",color=color,
        mutation_scale=11,lw=width,shrinkA=0,shrinkB=0),zorder=10)
    obj.arrow_patch.set_path_effects([effects.Stroke(linewidth=width+2,foreground="white"),effects.Normal()])


def region(ax,d):
    live_f,live_j=d["life_ids"]
    for cell in sorted(d["neighbors"],key=lambda c:c["id"] in (live_f,live_j)):
        idx=cell["id"]; x,y=cell["position"]
        ec=TRACK if idx==live_f else SHORT if idx==live_j else EDGE
        fc="#dce6f2" if idx==live_f else "#bbdbd0" if idx==live_j else "#e9eeea"
        ax.add_patch(Circle((x,y),.25,fc=fc,ec=ec,lw=1.35 if idx in (live_f,live_j) else .65))
    for text,where,xy,color in (
        ("Follower",(-.80,.13),(-.22,.065),TRACK),
        ("Leading\nneighbor",(.63,.69),(.51,.53),SHORT),
    ):
        ax.annotate(text,xy,where,fontsize=8.8,color=color,fontweight="bold",ha="center",
                    va="center",zorder=11,
                    arrowprops=dict(arrowstyle="-",lw=.8,color=color,shrinkA=2,shrinkB=1),
                    path_effects=[effects.withStroke(linewidth=2.6,foreground="white")])
    long=-np.array(d["long_gradient"]); long/=np.linalg.norm(long)
    short=np.array(d["short_gradient"]); short*=.52/np.linalg.norm(short)
    side=short-(long@short)*long
    ax.plot([side[0],short[0]],[side[1],short[1]],ls=":",color=TRACK,lw=1.1,zorder=8)
    arrow(ax,(0,0),.52*long,LONG)
    arrow(ax,(0,0),short,SHORT)
    arrow(ax,(0,0),side,TRACK,1.6)
    write(ax,.66,.08,"Sideways\ncomponent",ha="center",va="center",color=TRACK,
          fontsize=8,weight="bold",zorder=12,
          path_effects=[effects.withStroke(linewidth=2.6,foreground="white")])
    for text,xy,color in (("Away from\nlong signal",(-.39,.64),LONG),
                          ("Toward\nshort signal",(.55,-.44),SHORT)):
        write(ax,*xy,text,color=color,ha="center",va="center",weight="bold",
              path_effects=[effects.withStroke(linewidth=2.6,foreground="white")],zorder=12)
    ax.plot([-.85,-.60],[-.57,-.57],lw=2,color=INK)
    write(ax,-.725,-.67,"0.25 units",ha="center",fontsize=8)
    ax.set(xlim=(-.97,.95),ylim=(-.76,.85),aspect="equal")
    ax.axis("off")


def movements(ax,d):
    start,end,cut=(np.array(d[k]) for k in ("pre","native","cut"))
    native=end[0]-start[0]
    removed=cut[0]-start[0]
    leading=end[1]-start[1]
    np.testing.assert_allclose(leading,cut[1]-start[1],atol=1e-7)
    ax.axhline(0,color="#c5cfc7",lw=.7)
    ax.axvline(0,color="#c5cfc7",lw=.7)
    for value,color in ((native,SHORT),(removed,LONG),(leading,MUTED)):
        arrow(ax,(0,0),value,color,1.65)
    ax.scatter([0],[0],s=14,color=INK,zorder=12)
    for label,axispos,pos,color in (
        ("Follower, intact",(.042,.128),native,SHORT),
        ("Leading neighbor",(-.025,.111),leading,MUTED),
        ("Follower,\nturn removed",(-.041,.051),removed,LONG),
    ):
        ax.annotate(label,pos,axispos,fontsize=8.2,color=color,ha="center",va="center",
                    arrowprops=dict(arrowstyle="-",color=color,lw=.65,shrinkB=3))
    ax.set(xlim=(-.072,.080),ylim=(-.006,.145),xticks=[-.05,0,.05],yticks=[0,.05,.10],
           xlabel="Lateral displacement",ylabel="Displacement away from base",aspect="equal")
    style(ax)


def spacing(ax,d):
    t=d["hour"]
    hist=[r for r in d["history"] if r["hour"]<=t]
    ax.axhline(.55,color="#78877c",lw=.95,ls="--")
    ax.plot([r["hour"] for r in hist],[r["distance"] for r in hist],"o-",color=INK,ms=4,lw=1.6)
    for k,label,color in (("native","Intact",SHORT),("cut","Turn removed",LONG)):
        value=d[f"distance_{k}"]
        ax.plot([t,t+1],[d["distance_pre"],value],"-",color=color,lw=2.1)
        ax.plot(t+1,value,"o",ms=5,color=color)
        write(ax,t+1.11,value,label+"  "+f"{value:.3f}",va="center",color=color,fontsize=8.6)
    write(ax,t-2,.553,"Connection limit  0.550",fontsize=8.3,va="bottom",color=MUTED)
    ax.set(xlim=(t-2.17,t+2.55),ylim=(.446,.613),xticks=list(range(t-2,t+2)),yticks=[.45,.50,.55,.60],
           xlabel="Hour",ylabel="Distance between cell centers")
    style(ax)


def neighborhood(d):
    fig=plt.figure(figsize=(11,3.55))
    gs=fig.add_gridspec(1,3,left=.053,right=.988,top=.83,bottom=.20,
                        wspace=.40,width_ratios=[1.09,1.,1.22])
    axes=[fig.add_subplot(g) for g in gs]
    region(axes[0],d); movements(axes[1],d); spacing(axes[2],d)
    for ix,(title,subtitle) in enumerate((
        ("The follower’s two cues",f"Seed {d['seed']}, hour {d['hour']}"),
        ("One hour of movement","Each arrow starts at its cell’s own origin"),
        ("The link between the cells","Only the follower’s sideways motor was removed"))):
        box=gs[ix].get_position(fig)
        fig.text(box.x0-.031,.93,"ABC"[ix],color=INK,weight="bold",fontsize=13)
        fig.text(box.x0,.93,title,color=INK,weight="bold",fontsize=10.5)
        fig.text(box.x0,.862,subtitle,color=MUTED,fontsize=8)
    plotting.save_figure(fig,HERE/"illustrations/feedback_steer_contact",dpi=220,transparent=False)


def response(d):
    fig,ax=plt.subplots(figsize=(6.0,3.25))
    fig.subplots_adjust(left=.154,right=.985,bottom=.24,top=.965)
    x=np.array(d["levels"])
    ax.axhline(0,color="#c5cfc7",lw=.75); ax.axvline(0,color="#c5cfc7",lw=.75)
    for key,color,ls in (("learned",SHORT,"-"),("compact",TRACK,"--")):
        a=d["summary"][key]; lo,hi=a["ci"]
        ax.fill_between(x,lo,hi,color=color,alpha=.16,lw=0)
        ax.plot(x,a["mean"],ls=ls,lw=2.1,color=color)
    for key,label,color,xy in (("learned","Learned",SHORT,(1.43,.085)),
                               ("compact","Symbolic",TRACK,(1.85,.029))):
        ix=12 if key=="learned" else 14
        ax.annotate(label,(x[ix],d["summary"][key]["mean"][ix]),xy,ha="center",va="center",
                    color=color,weight="bold",fontsize=9.5,
                    arrowprops=dict(arrowstyle="-",color=color,lw=.7))
    ax.set(xlim=(-2.54,2.54),ylim=(-.086,.094),xticks=[-2,-1,0,1,2],yticks=[-.08,-.04,0,.04,.08],
           xlabel="Short-signal gradient across the long gradient\n(concentration per world unit)",
           ylabel="Sideways motor command\n(world units per hour)")
    style(ax)
    plotting.save_figure(fig,HERE/"illustrations/feedback_steer_response",dpi=220,transparent=False)


if __name__=="__main__":
    plotting.apply_style(dpi=140,base_font_size=9)
    neighborhood(json.loads((HERE/"evidence/feedback_steer_neighborhood.json").read_text()))
    response(json.loads((HERE/"evidence/feedback_steer_response.json").read_text()))
