# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired neighbor, population and height responses after the same hour-128 fork."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biomarl.viz import plotting
from feedback_source_transplant_figure import BODY, INK, MUTE, SOURCE


HERE=Path(__file__).resolve().parent
DATA=HERE/"evidence/illustrated-feedback/source-late-fork.json"


def measurements(data,name,hours):
    order=data["arms_and_contrasts"]
    series=np.array(data["all"]["timeseries"][name],dtype=float)[:,:hours]
    result=[]
    for rule in ("learned","augmented"):
        pair=series[order.index(rule+"_cut_minus_intact")]
        check=series[order.index(rule+"_cut"),:,0]-series[order.index(rule+"_intact"),:,0]
        np.testing.assert_allclose(pair[:,0],check,atol=2e-6,rtol=0.)
        assert np.isfinite(pair).all() and np.all(pair[:,1]<=pair[:,0]) and np.all(pair[:,0]<=pair[:,2])
        # Pre-intervention readings and states are identical in all four arms.
        result.append(np.vstack((np.zeros(3),pair)))
    return result


def draw(ax,data,name,hours,limits,yticks,ylabel):
    times=np.arange(hours+1)
    for samples,label,color,style in zip(measurements(data,name,hours),
            ("Learned","Symbolic"),(SOURCE,BODY),("-","--")):
        mean,lo,hi=samples.T
        ax.fill_between(times,lo,hi,color=color,alpha=.15,lw=0)
        ax.plot(times,mean,color=color,ls=style,lw=1.6,zorder=3)
        ax.annotate(label,(hours,mean[-1]),xytext=(3.5,0),textcoords="offset points",
                    ha="left",va="center",weight="bold",color=color,fontsize=8.1,zorder=4)
    ax.axhline(0,color="#a7b5ac",lw=.8,zorder=1)
    ax.set(xlim=(-.02*hours,hours*1.33),ylim=limits,
           xticks=[0,2,4,6,8] if hours==8 else [0,32,64,96,128],yticks=yticks,
           ylabel=ylabel,xlabel="Hours after intervention")
    plotting.conform_style(ax,font_size=8.6,color=INK,major_tick_length=3)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(False)


def main():
    d=json.loads(DATA.read_text())
    assert d["fork_hour"]==128 and d["seeds"]==list(range(2304,2336))
    assert d["time_axis"]==list(range(129,257)) and d["all"]["n"]==32
    counts=d["all"]["receiver_denominators"]["common_survivor_a"]["counts"][0][:8]
    nseeds=d["all"]["receiver_denominators"]["common_survivor_a"]["contributing_seeds"][0][:8]
    assert counts[0]==1140 and counts[-1]==862 and nseeds==[32]*8
    plotting.apply_style(dpi=145,base_font_size=9)
    fig=plt.figure(figsize=(10.7,3.94))
    gs=fig.add_gridspec(1,3,left=.070,right=.991,bottom=.218,top=.682,wspace=.42)
    panels=(("common_survivor_a",8,(-.34,.025),[0,-.1,-.2,-.3],
             "Difference in short signal\n(concentration units)","Short signal sensed by neighbors"),
            ("population",128,(-50,3),[0,-10,-20,-30,-40,-50],
             "Difference in living cells","Living growing cells"),
            ("height",128,(-3.55,3.55),[-3,-2,-1,0,1,2,3],
             "Difference in height\n(world units)","Attached protrusion height"))
    for i,(name,hours,limits,ticks,label,title) in enumerate(panels):
        ax=fig.add_subplot(gs[i]); draw(ax,d,name,hours,limits,ticks,label)
        pos=gs[i].get_position(fig)
        fig.text(pos.x0-.039,.746,"ABC"[i],fontsize=12.6,color=INK,weight="bold")
        fig.text(pos.x0,.746,title,fontsize=10.2,color=INK,weight="bold")
    fig.text(.031,.937,"The same learned tissue continues at hour 128 with either short-signal source",
             fontsize=10.8,color=INK,weight="bold")
    fig.text(.031,.865,"All other decisions use the learned policy. Each curve shows the effect of the broad-gradient cut during a shortfall (cut minus intact).",
             fontsize=8.8,color=MUTE)
    fig.text(.031,.023,"Neighbor readings use the same surviving cells across all four continuations at each hour (1,140 at 1 h and 862 at 8 h). Shading gives 95% paired bootstrap intervals across 32 tissues.",
             fontsize=8,color=MUTE)
    plotting.save_figure(fig,HERE/"illustrations/feedback_source_late_fork",dpi=220,transparent=False)


if __name__=="__main__":
    main()
