# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Regenerate S_environment from simulator measurements at final print size."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.ticker import FuncFormatter

from biomarl.viz import plotting, task_diagram as diagram
from layout import AXES, BEARING, PAGE, PANELS, ROWS, TITLE_HEIGHT, check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "main_figures"))
sys.path.insert(0, str(HERE.parent / "survey_mechanisms"))
from fig1_cell_ligands.draw import CHANNELS
from figure2.artwork import BLUE, PINK, MUTANT, NAIVE
from mechanism_grid import check_text

C1, VIOLET, GOLD = [channel[3] for channel in CHANNELS]
GROUP = "#626363"  # Group titles, as in Figures 1–3.
TITLES = {"A":"Environment settings", "B":"Cell-type constraints", "C":"Population pulses",
          "D":"Heritable changes in sensing", "E":"One timestep in a well-mixed world"}


def label(art, x, y, value, *, ha="center", color="black", **kw):
    return art.text(x, y, value, size=6, ha=ha, va="baseline", color=color, **kw)


def rect(bounds, x, y, w, h):
    l,t,r,b = bounds
    return [(x-l)/(r-l),(b-y-h)/(b-t),w/(r-l),h/(b-t)]


def axes(art, key, heading, xlabel, ylabel, *, xticks, yticks, xlim, ylim):
    name,x,y,w,h = AXES[key]
    ax = art.figure.add_axes(rect(art._page_bounds, PANELS[name][0]+x, PANELS[name][1]+TITLE_HEIGHT+y, w,h))
    plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks, xlabel=xlabel, ylabel=ylabel)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.grid(False)
    ax.patch.set_visible(False)
    ax.tick_params(width=.5, pad=1.7)
    ax.spines[["top","right"]].set_visible(False)
    for sp in ("left","bottom"):
        ax.spines[sp].set_linewidth(.5)
    ax.xaxis.label.set_verticalalignment("baseline")
    ax.xaxis.set_label_coords(x+w/2,73.2,transform=art.transData)
    label(art,x+w/2,12,heading)
    return ax


def environment(art, d):
    a=axes(art,"decay","Ligand decay","Time (hours)","Field level",xticks=[0,12,24],yticks=[0,1],xlim=(0,24),ylim=(0,1.05))
    for rate,levels,y in zip(d["rates"],d["levels"],[27,48,57],strict=True):
        color = np.array(to_rgb(C1))*(1-.85*rate)
        a.plot(levels,color=color,lw=.8)
        label(art,69,y,f"{rate:g}/h",ha="left",color=color)
    a=axes(art,"cue","External cue","Time (hours)","Cue level",xticks=[0,12,24],yticks=[0,1],xlim=(0,24),ylim=(0,1.05))
    t=np.arange(len(d["cue"]))
    a.plot(t,d["cue"],color=GOLD,lw=.85)


def populations(art,d):
    a=axes(art,"reset","Starting counts","Starting cells","Fraction of worlds",xticks=[1,4,5,8],yticks=[0,.3],xlim=(.3,8.7),ylim=(0,.35))
    g=axes(art,"growth","Every cell asks to divide","Time (hours)","Cells",xticks=[0,10,20],yticks=[0,12,18],xlim=(0,20),ylim=(0,20))
    for i,color in enumerate([BLUE,PINK]):
        typ = d["type_settings"][i]
        vals = np.asarray(d["resets"][i])
        xs,counts = np.unique(vals,return_counts=True)
        assert tuple(xs[[0,-1]])==(typ["min_initial"],typ["max_initial"])
        a.bar(xs,counts/len(vals),width=.78,color=color)
        label(art,22+45*(xs.mean()-.3)/8.4,22,f'Type {typ["name"]}',color=color)
        g.step(np.arange(len(d["growth"][i])),d["growth"][i],where="post",color=color,lw=.85)
        # Fields are the only biochemical inputs in this configuration.
        assert typ["observables"]["features"]==[("field:c1","field:cue")[i]]
        assert typ["actions"]["proliferation"]["enabled"] and typ["actions"]["death"]["enabled"]==bool(i)
        x=164
        y=14+i*31
        diagram.cell(art,(x+4,y-2.2),radius=3.4,fill=diagram.CELL_FILLS[typ["name"]])
        label(art,x+12,y,f'Type {typ["name"]}',ha="left",color=color)
        label(art,x,y+9,("Senses c$_{1}$  ·  can divide","Senses cue  ·  can divide or die")[i],ha="left")
        timer=typ["actions"]["proliferation"]["min_division_time"]
        label(art,x,y+17,f'Cell cycle ≥{timer+1:g} h  ·  at most {typ["max_agents"]} cells',ha="left")


def pulses(art,rows):
    ax=axes(art,"pulse","Imposed size changes","Time (hours)","Cells",xticks=[0,7,14],
            yticks=[2,5,11],xlim=(0,14),ylim=(0,12))
    for row,color,y in zip(rows,[BLUE,PINK],[27,44],strict=True):
        values=row["counts"]; pulse=row["pulse"]
        delta=pulse["delta"]["min"]; interval=pulse["interval_steps"]["min"]
        ax.step(np.arange(len(values)),values,where="post",color=color,lw=.85)
        label(art,79,y,f"{delta:+d} cells every {interval} h".replace("-","−"),ha="left",color=color)
        label(art,79,y+7.5,("up" if delta>0 else "down")+f" to {values[-1]} cells",ha="left")


def mutations(art,d):
    ax=axes(art,"gain","Sensing gain of a founder","True c$_{1}$","Sensed c$_{1}$",xticks=[0,1,2],yticks=[0,1,2],
            xlim=(0,2),ylim=(-.08,2.6))
    colors={"Intact":"#323638", "Blind":MUTANT, "Gaussian":NAIVE, "Lognormal":C1}
    for name,y,word in [("Gaussian",26,"Gaussian draw"),("Lognormal",35,"Lognormal draw"),("Intact",44,"Intact"),("Blind",55,"Knockout")]:  # the zero-gain series, saved as "Blind"
        ax.plot(d["true"],d["sensed"][name],lw=.75,color=colors[name])
        label(art,68,y,word,ha="left",color=colors[name])
    label(art,162,12,"Daughters inherit the gain")
    label(art,162,71,"Founder gain ½: every cell senses ½ × c$_{1}$")
    levels=[{0:162},{0:146,1:177},{0:137,2:155,1:170,3:185}]
    for i,(stage,points) in enumerate(zip(d["tree"],levels,strict=True)):
        assert set(points)==set(stage["life"])
        y=22+16*i
        if i:
            prev=levels[i-1]
            for life,pid in zip(stage["life"],stage["parent"],strict=True):
                parent=life if life in prev else pid
                art.plot([prev[parent],points[life]],[y-16,y],color=NAIVE,lw=.65,zorder=1)
        for x in points.values():
            diagram.cell(art,(x,y),radius=3.15,fill=NAIVE)
    ax=axes(art,"fraction","New knockout mutants","Time (hours)","Knockout fraction",xticks=[0,12,24],yticks=[0,1],
            xlim=(0,24),ylim=(0,1.05))
    fractions=np.asarray(d["fractions"])
    assert fractions.shape==(32,25)
    lo,hi=np.quantile(fractions,[.1,.9],axis=0)
    ax.fill_between(np.arange(25),lo,hi,color=NAIVE,alpha=.28,lw=0)
    ax.plot(fractions.mean(axis=0),color=NAIVE,lw=.9)
    label(art,278,20,f'{d["per_cell_probability"]:.0%} per cell per hour',color=NAIVE)


def timestep(art,d):
    # Columns are successive states of the world. Arrows between them are the simulator's operations.
    centers=[98,180,262,344,422]
    steps=["Make c$_{1}$","Release c$_{1}$","Divide","Timers, decay"]
    label(art,centers[0],7,"Start",color=GROUP)
    label(art,centers[-1],7,"Next start",color=GROUP)
    for step,a,b in zip(steps,centers[:-1],centers[1:],strict=True):
        label(art,(a+b)/2,7,step,style="italic")
        diagram.dart(art,(a+13,14.5),(b-13,14.5),head=3.7,lw=.6)
    labels=["Cells alive", "c$_{1}$ stored in parent", "Extracellular c$_{1}$", "Parent cycle timer (h)", "c$_{1}$ sensed by policy"]
    n=d["division_count"]; timer=d["starter_timer"]
    v=d["field0"]; s=d["store0"]
    stored=d["store"]; deposit=d["deposit_field"]; split=d["division_parent_store"]
    field=d["after_decay"]; end=d["next_timers"][0]
    assert d["release"]==deposit and d["division_parent_timer"]==end
    values=[[1,1,1,n,n], [s,stored,stored,split,split], [v,v,deposit,deposit,field],
            [timer,timer,timer,d["division_parent_timer"],end],
            [d["sensed"],None,None,None,d["next_sensed"][0]]]
    for i,(name,row) in enumerate(zip(labels,values,strict=True)):
        y=28+9.5*i
        label(art,1,y,name,ha="left")
        for x,val in zip(centers,row,strict=True):
            word="–" if val is None else f"{val:.3f}".rstrip("0").rstrip(".")
            label(art,x,y,word)
    label(art,1,79,"The policy senses c$_{1}$ as each step starts. Here it makes and releases c$_{1}$ at rate 1 and asks to divide, "
          "which the 1 h timer allows. Extracellular c$_{1}$ decays at 0.2 per hour.",ha="left",color=GROUP)


def render(names,bounds,data,stem,*,lettered=False):
    l,t,r,b=bounds
    fig=plt.figure(figsize=((r-l)/72,(b-t)/72),dpi=144)
    for name in names:
        x,y,right,foot=PANELS[name]
        center = ((x + right) / 2 - l) / (r - l)
        fig.text(center, 1-(y+6-t)/(b-t), TITLES[name], size=6, ha="center", va="baseline", color=GROUP)
        y += TITLE_HEIGHT
        art=fig.add_axes(rect(bounds,x,y,right-x,foot-y))
        art._page_bounds=bounds
        art.set(xlim=(0,right-x),ylim=(foot-y,0))
        art.axis("off")
        func,key={"A":(environment,"fields"),"B":(populations,"population"),"C":(pulses,"pulses"),
                  "D":(mutations,"mutants"),"E":(timestep,"trace")}[name]
        func(art,data[key])
    if lettered:
        for baseline,row in ROWS:
            for name in row:
                x=PANELS[name][0]
                fig.text((x-12*BEARING[name]/2048)/r,1-baseline/b,name,size=12,weight="bold",va="baseline")
    check_text(fig)
    plotting.save_figure(fig,stem,formats=("pdf","svg","png") if lettered else ("pdf",),
                         dpi=400,transparent=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate",action="store_true",help="rerun fixed-policy demonstrations first")
    args=parser.parse_args()
    check()
    import simulate
    if args.simulate:
        simulate.main()
    data=json.loads((HERE/"demonstrations.json").read_text())
    if data["source_sha256"] != simulate.source_hashes():
        raise ValueError("Simulator sources changed; regenerate the measurements with --simulate")
    diagram.apply_style()
    mpl.rcParams.update({"savefig.bbox":None,"svg.fonttype":"none","axes.grid":False,
                         "axes.labelsize":6,"axes.labelpad":1.5,"pdf.fonttype":42})
    for name,bounds in PANELS.items():
        render(name,bounds,data,HERE/"panels"/f"s_environment_{name}")
    render(PANELS,PAGE,data,HERE/"s_environment",lettered=True)


if __name__=="__main__":
    main()
