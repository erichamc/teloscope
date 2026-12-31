# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Tissue connectivity and chemical mode stability in the two model systems."""
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from biomarl.viz import plotting
from confirm import CENTERS, dx
from feedback_neck import cut_oracle, geometry
from replay import HERE, build
from shape_test import branches

TEAL, RUST, INK, PALE = "#176e68","#ad512e","#253c39","#d7e3dc"
DATA=HERE/"evidence"


def tissue(ax):
    # First eligible one-cell cut in the replication cohort; no outcome filter.
    rows=json.loads((DATA/"feedback-neck-reference-conditioned.json").read_text())
    seed,t=next((s["seed"],f["hour"]) for s in rows for f in s["frames"] if f["paths"]==1)
    r=build("reference",True)(seed,"native",0,256)
    ids=np.flatnonzero(r["prev"][t])
    pos=r["before"][t,ids]
    neighbors,root,height=geometry(pos)
    branch=max(branches(r,t),key=len)
    in_bud=np.isin(ids,branch)
    tip=in_bud & (height>=height[in_bud].max()-.5)
    eligible=(height>=.75) & ~root & ~tip
    broken,_=cut_oracle(neighbors,root,tip)
    piv=np.array([i for i in np.flatnonzero(eligible) if broken(1<<int(i))])
    center=np.angle(np.mean(np.exp(2j*np.pi*pos[in_bud,1]/10)))*10/(2*np.pi)
    x=dx(pos[:,1],center)
    for xx in dx(CENTERS,center):
        ax.add_patch(Circle((xx,0),.24,fc="#a9b9ad",ec="#85998d",lw=.65))
    for i,(xx,yy) in enumerate(zip(x,height)):
        face= TEAL if tip[i] else RUST if i in piv else PALE
        ax.add_patch(Circle((xx,yy),.247,fc=face,ec="#607b70",lw=.55))
    ax.set(xlim=(-4.99,4.99),ylim=(-.4,min(10,max(height)+.5)),aspect="equal")
    ax.axis("off")
    ax.text(.02,.97,f"Seed {seed}, hour {t}",transform=ax.transAxes,va="top",fontsize=8,color=INK)
    return seed,t


def dotplot(ax, data):
    labels=["Random","Same depth group","Same short-signal group","Same local risk group","Actual deaths"]
    keys=["shuffled","depth","short_level","symbolic_risk","targeted"]
    for y,k in enumerate(keys[::-1]):
        mean,lo,hi=np.array(data[k])*100
        col= TEAL if k in ("symbolic_risk","targeted") else "#637a70"
        ax.hlines(y,lo,hi,color=col,lw=1.8)
        ax.plot(mean,y,"o",color=col,ms=5)
    ax.set(yticks=range(5),yticklabels=labels[::-1],ylim=(-.5,4.5),xlim=(0,14),
           xticks=[0,4,8,12],xlabel="Snapshots disconnected (%)")


def commitments(ax, gm):
    data=gm["passive_receiver"]["near_onset"]
    for name,label,color,style in (("published","Published source",RUST,"-"),("full_gain","Regulated source",TEAL,"--")):
        values=[100*data[str(n)][name]["256"]["strips_with_committed_site"]/256 for n in (1,4,16,64)]
        ax.plot(range(4),values,marker="o",ls=style,c=color,lw=1.7,ms=4)
        if name=="published":
            ax.annotate(label,(.43,57),(.87,72),color=color,fontsize=8,arrowprops=dict(arrowstyle="-",color=color))
        else:
            ax.annotate(label,(.55,.6),(.34,14),color=color,fontsize=8,arrowprops=dict(arrowstyle="-",color=color))
    ax.set(xticks=range(4),xticklabels=["1","4","16","64"],xlim=(-.12,3.1),ylim=(-4,90),
           ylabel="Strips with a committed site (%)",xlabel="Independent emitters per site")


def mode_rates(ax,gm):
    gain=[0,.5,1]
    for key,label,color in (("near_onset","Stable strip",TEAL),("tip_window","Tip state",RUST)):
        rates=gm["regimes"][key]["linear"]
        vals=[rates[v]["two_edge_rate"] for v in ("published","half_gain","full_gain")]
        ax.plot(gain,vals,color=color,marker="o",lw=1.7,ms=4)
        offset = .009 if key == "near_onset" else .0055
        ax.text(.95,vals[-1]+offset,label,color=color,ha="right",fontsize=8,va="bottom")
    ax.axhline(0,color="#788a82",lw=.75,zorder=0)
    ax.set(xlim=(-.04,1.04),xticks=[0,.5,1],xticklabels=["None","Half","Full"],ylim=(-.035,.014),
           yticks=[-.03,-.02,-.01,0,.01],ylabel="Mode growth rate (per model time)",xlabel="Added secretion feedback gain")


def source_figure():
    factorial=json.loads((DATA/"feedback-source-strength.json").read_text())["summary"]
    study=json.loads((DATA/"feedback-summary.json").read_text())["source_interaction"]
    fig, axes=plt.subplots(1,2,figsize=(9.5,3.0))
    fig.subplots_adjust(left=.20,right=.97,bottom=.24,top=.77,wspace=.94)
    groups=["both_full","short_weak","long_weak","both_weak"]
    ax=axes[0]
    ax.axvline(0,color="#94a49e",lw=.7)
    def mark(ax,y,values,color,marker,scale=1):
        mean,lo,hi=np.array(values)*scale
        ax.hlines(y,lo,hi,color=color,lw=1.3)
        ax.plot(mean,y,marker=marker,color=color,ms=4,ls="none")
    for i,group in enumerate(groups):
        for angle,offset,color,marker in (("perpendicular",.12,TEAL,"o"),("parallel",-.12,RUST,"s")):
            mark(ax,3-i+offset,factorial[f"{group}_{angle}"],color,marker)
    ax.set(yticks=range(4),yticklabels=["Both weakened","Long weakened","Short weakened","Both intact"],
           xlim=(-.025,.056),xticks=[-.02,0,.02,.04],ylim=(-.45,3.5),xlabel="Change in release per cell-hour")
    ax=axes[1]
    for i,arm in enumerate(("native","short_slope_response","long_slope_response","no_local_response")):
        for key,offset,color,marker in (("bounded",.12,TEAL,"o"),("log_odds",-.12,RUST,"s")):
            mark(ax,3-i+offset,study[key][arm]["fraction_half"]["value"],color,marker,100)
    ax.set(yticks=range(4),yticklabels=["Ignore shortage","Long slope weaker","Short slope weaker","Ordinary response"],
           xlim=(0,50),xticks=[0,10,20,30,40,50],ylim=(-.45,3.5),xlabel="Time with a tall attached bud (%)")
    titles=("What switches a cell’s response?","Which response sustains a bud?")
    keys=(("Perpendicular","Parallel"),("Control units","Log odds"))
    for i,ax in enumerate(axes):
        plotting.conform_style(ax,font_size=8,color=INK,major_tick_length=3)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(False)
        pos=ax.get_position()
        fig.text(pos.x0-.05,.925,"AB"[i],fontsize=13,fontweight="bold",color=INK)
        fig.text(pos.x0,.925,titles[i],fontsize=10,fontweight="bold",color=INK)
        fig.text(pos.x0,.835,"● "+keys[i][0],fontsize=8,color=TEAL)
        fig.text(pos.x0+.13,.835,"■ "+keys[i][1],fontsize=8,color=RUST)
    plotting.save_figure(fig,HERE/"illustrations/feedback_secretion",dpi=190,transparent=False)


def main():
    plotting.apply_style(dpi=160,base_font_size=9)
    gm=json.loads((HERE/"feedback_meinhardt.json").read_text())
    data=json.loads((DATA/"feedback-summary.json").read_text())
    fig=plt.figure(figsize=(9.5,6.4))
    layout=fig.add_gridspec(2,2,left=.09,right=.97,bottom=.12,top=.91,wspace=.87,hspace=.84)
    axes=[fig.add_subplot(v) for v in layout]
    seed,t=tissue(axes[0])
    dotplot(axes[1],data["neck_replication"]["all"])
    commitments(axes[2],gm)
    mode_rates(axes[3],gm)
    titles=["One cell can hold a branch together","Which deaths break the same stalk?",
            "Noise can leave a lasting chemical mark","The same damping suppresses a tip mode"]
    for i,(ax,title) in enumerate(zip(axes,titles)):
        ax.grid(False)
        if i:
            plotting.conform_style(ax,font_size=8,color=INK,major_tick_length=3)
            ax.spines[["top","right"]].set_visible(False)
        pos=layout[i].get_position(fig)
        fig.text(pos.x0-.045,pos.y1+.045,"ABCD"[i],fontweight="bold",fontsize=13,color=INK)
        fig.text(pos.x0,pos.y1+.045,title,fontsize=10.2,fontweight="bold",color=INK)
    left=layout[0].get_position(fig)
    fig.text(left.x0,left.y0-.024,"● Distal cells",color=TEAL,fontsize=8)
    fig.text(left.x0+.095,left.y0-.024,"● Pivotal cells",color=RUST,fontsize=8)
    fig.text(left.x0+.198,left.y0-.024,"● Basal row",color="#74887b",fontsize=8)
    plotting.save_figure(fig,HERE/"illustrations/feedback_stability",dpi=190,transparent=False)
    source_figure()
    print("Measured anatomy:",seed,t)


if __name__=="__main__":
    main()
