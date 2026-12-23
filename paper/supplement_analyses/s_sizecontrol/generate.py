# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose the size-control supplement and its unlettered panels at print size."""
import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

from biomarl.viz import plotting, task_diagram
from replay import HERE, RUN, REV, NAIVE, TARGETS, UPDATES

sys.path.insert(0, str(HERE.parents[1] / "main_figures" / "figure2"))
from population_size import TARGET
from artwork import NAIVE as NAIVE_COLOR
from symbolic import draw_circuit, draw_responses

# Upper-left origin. Top-left x,y and editable panel width, height (points).
PAGE = (532, 464)
PANELS = {
    "A": (3,16,262,93), "B": (269,16,260,93),
    "C": (3,129,200,93), "D": (207,129,199,93), "E": (410,129,119,93),
    "F": (3,238,356,100), "G": (363,238,166,100),
    "H": (3,354,338,108), "I": (345,354,184,108),
}
ROWS = ("AB","CDE","FG","HI")
LETTERS = "".join(ROWS)
BEARINGS = (52,161,92,156,165,156,85,148,133)
GROUP = "#626363"  # Group titles, as in Figures 1–3.
PLAIN = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))
SEEDS = ("#b3a3ba","#8f7596","#694b74","#392540")
OUTCOMES = (("#384756","Extinct"),("#9a78a7","Hit cap"),("#73af9a","Near"),("#d9d9d9","Other"))


def validate_layout():
    for row in ROWS:
        boxes = [PANELS[c] for c in row]
        assert len({(y,h) for _,y,_,h in boxes}) == 1
        assert all(a[0]+a[2] < b[0] for a,b in zip(boxes,boxes[1:]))
    for x,y,w,h in PANELS.values():
        assert x >= 0 and y >= 14 and x+w <= PAGE[0] and y+h <= PAGE[1]
    assert PAGE[0] <= 540 and PAGE[1] <= 648
    assert all(PANELS[a[0]][1]+PANELS[a[0]][3] < PANELS[b[0]][1]-11
               for a,b in zip(ROWS,ROWS[1:]))


def hit_times(counts, target):
    hit = counts == target
    return np.where(hit.any(axis=-1),hit.argmax(axis=-1),counts.shape[-1]-1)


class Panel:
    def __init__(self, fig, box, extent):
        self.fig = fig
        self.box = box
        self.extent = extent

    def rect(self, x, y, w, h):
        left,top,_,_ = self.box
        ox,oy,width,height = self.extent
        return ((left+x-ox)/width, 1-(top+y+h-oy)/height, w/width, h/height)

    def words(self, x, y, label, **kw):
        a,b,_,_ = self.rect(x,y,0,0)
        self.fig.text(a,b,label,fontsize=6,va="baseline",**kw)

    def title(self, label):
        self.words(self.box[2] / 2, 7, label, ha="center", color=GROUP)

    def axis(self,x,w,title,xlabel,ylabel):
        self.words(x+w/2,30,title,ha="center")
        ax = self.fig.add_axes(self.rect(x,36,w,35))
        ax.set(xlabel=xlabel,ylabel=ylabel)
        plotting.conform_style(ax)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(False)
        ax.patch.set_visible(False)
        ax.xaxis.set_label_coords(.5,-.45)
        ax.yaxis.set_major_formatter(PLAIN)
        return ax


def target_key(p, x):
    p.words(x,14,"Target")
    for i,(target,color) in enumerate(zip(TARGETS,TARGET)):
        p.words(x+22+i*12,14,str(target),color=color)


def checkpoint_axis(ax):
    ax.set_xscale("symlog",linthresh=4,base=2)
    ax.set(xlim=(-.5,540),xticks=[0,16,512],xticklabels=["0","16","512"])
    ax.xaxis.set_minor_locator(NullLocator())


def draw_a(p,d):
    p.title("Randomly initialized policies")
    ax=p.axis(28,84,"Target 12","Time (hours)","Cells")
    targets,starts,reps=d["cases"].T
    choice=(targets==12)&(starts==10)&(reps==0)
    for counts in d["untrained"]:
        trace=counts[choice][0].astype(int)
        kind=0 if trace[-1]==0 else 1 if (trace==24).any() else 3
        ax.plot(trace,color=OUTCOMES[kind][0] if kind<3 else "#8a8a8a",lw=.6)
    ax.axhline(12,color="black",ls="--",lw=.45)
    ax.set(xlim=(0,160),xticks=[0,80,160],ylim=(-1,25),yticks=[0,12,24])
    ax=p.axis(162,84,"Outcome by 160 h","Target (cells)","Simulations (%)")
    traces=d["untrained"].astype(int)
    extinct=traces[:,:,-1]==0
    cap=(traces==24).any(-1)
    near=(np.abs(traces[:,:,-16:]-targets[None,:,None])<=1).all(-1)
    assert not np.any((cap&extinct)|(near&(extinct|cap)))
    heights=np.zeros(4)
    for idx,values in enumerate((extinct,cap,near,~(extinct|cap|near))):
        percent=np.array([values[:,targets==t].mean()*100 for t in TARGETS])
        ax.bar(TARGETS,percent,width=2.8,bottom=heights,color=OUTCOMES[idx][0],linewidth=0)
        heights += percent
    ax.set(ylim=(0,100),yticks=[0,50,100],xticks=TARGETS)
    assert not near.any()
    # No culture stayed near its target, so the key lists the three outcomes that occur.
    for x,(color,label) in zip((176,201,226),[o for o in OUTCOMES if o[1]!="Near"]):
        p.words(x,18,label,color=color if label!="Other" else "#666666")


def draw_c(p,d):
    # Behavior of the saved checkpoints only.
    p.title("Size control as the Figure 1 policy trains")
    target_key(p,97)
    axes = [p.axis(x,84,title,"Training update",label) for x,title,label in [
        (30,"Distance to target","Error (cells)"),(166,"Extinct or at cap","Simulations (%)")]]
    y=d["checkpoints"][:,:,-1].astype(float)
    for t,color in zip(TARGETS,TARGET):
        chosen=y[:,d["cases"][:,0]==t]
        axes[0].plot(UPDATES,abs(chosen-t).mean(1),".-",color=color,lw=.65,ms=2)
        axes[1].plot(UPDATES,((chosen==0)|(chosen==24)).mean(1)*100,".-",color=color,lw=.65,ms=2)
    axes[0].set(ylim=(0,21),yticks=[0,10,20])
    axes[1].set(ylim=(-2,102),yticks=[0,50,100])
    for ax in axes:
        checkpoint_axis(ax)


def draw_d(p,d):
    p.title("Control across founder counts")
    target_key(p,117)
    ax=p.axis(27,56,"Final count","Starting cells","Cells at 160 h")
    delay=p.axis(129,56,"Time to reach target","Starting cells","Time (hours)")
    for target,color in zip(TARGETS,TARGET):
        cases=d["founder_cases"]
        curves=d["founder_counts"][cases[:,0]==target].reshape(25,6,161)
        ax.plot(range(25),curves[:,:,-1].mean(1),color=color,lw=.75)
        delay.plot(range(1,25),hit_times(curves,target).mean(1)[1:],color=color,lw=.75)  # An empty culture never hits.
    for axis in (ax,delay):
        axis.set(xlim=(0,24),xticks=[0,12,24])
    ax.set(ylim=(-1,20),yticks=[0,8,16])
    delay.set(ylim=(-4,164),yticks=[0,80,160])


def interval(values):
    # Uncertainty of the mean among independent culture starts.
    from scipy.stats import t
    values=np.asarray(values,dtype=float)
    mean=values.mean(axis=0)
    margin=t.ppf(.975,len(values)-1)*values.std(axis=0,ddof=1)/np.sqrt(len(values))
    return mean,mean-margin,mean+margin


def draw_e(p,d):
    p.title("Recovery after a pulse at target 12")
    ax=p.axis(26,50,"Largest pulses","Hours after pulse","Cells")
    delta=d["pulse_delta"]
    post=d["pulse_counts"][:,65:]
    for shift,color in [(-10,"#aa745f"),(10,"#515151")]:
        mu,lo,hi=interval(post[delta==shift])
        ax.fill_between(range(len(mu)),lo,hi,color=color,alpha=.22,lw=0)
        ax.plot(mu,color=color,lw=.8)
    ax.axhline(12,color="black",ls="--",lw=.5)
    ax.set(xlim=(0,95),xticks=[0,45,90],ylim=(0,24),yticks=[0,12,24])
    ax.text(14,19.5,"+10 cells",color="#515151",fontsize=6,va="center")
    ax.text(47,5.5,"−10 cells",color="#aa745f",fontsize=6,va="center")
    delay=p.axis(126,56,"Time to return to 12","Cells added or removed","Time (hours)")
    delays=hit_times(post,12)
    for shift in sorted(set(delta)-{0}):
        mu,lo,hi=interval(delays[delta==shift])
        delay.plot([shift,shift],[lo,hi],lw=.55,color=NAIVE_COLOR)
        delay.plot(shift,mu,".",ms=2.5,color=NAIVE_COLOR)
    delay.set(xlim=(-11,11),xticks=[-10,0,10],ylim=(0,70),yticks=[0,30,60])


def draw_f(p,d):
    p.title("Tuning the target signal")
    ax=p.axis(28,73,"Hours 129–160","Target signal","Mean cells")
    cues=d["sweep_cases"][:,0]
    x=np.unique(cues)
    points=np.array([interval(d["sweep_counts"][cues==cue,-32:].mean(1)) for cue in x])
    ax.axvspan(4,16,color="#efefef",lw=0)
    ax.plot([0,20],[0,20],":",color="black",lw=.55)
    ax.fill_between(x,points[:,1],points[:,2],color=NAIVE_COLOR,alpha=.25,lw=0)
    ax.plot(x,points[:,0],".-",color=NAIVE_COLOR,lw=.7,ms=2)
    ax.set(xlim=(2,18),xticks=[4,10,16],ylim=(0,20),yticks=[0,10,20])
    p.words(28+73/2,18,"Training range 4–16",color="#676767",ha="center")


DRAW=dict(zip("ABCDEFG",(draw_a,draw_c,draw_d,draw_e,draw_f,draw_circuit,draw_responses)))


def render(names,extent,stem,data,lettered):
    fig=plt.figure(figsize=(extent[2]/72,extent[3]/72))
    for name in names:
        box=PANELS[name]
        panel=Panel(fig,box,extent)
        if name in DRAW:
            DRAW[name](panel,data)
        else:
            from mutants import draw_g,draw_h
            panel.title("Sensing responses at target 12" if name=="H" else "Fate of sensing mutants")
            draw = draw_g if name=="H" else draw_h
            draw(fig,panel.rect(0,0,box[2],box[3]))
            for ax in fig.axes[-(4 if name=="H" else 2):]:
                ax.yaxis.set_major_formatter(PLAIN)
        if lettered:
            x,y,_,_=panel.rect(0,-4,0,0)
            fig.text(x-BEARINGS[ord(name)-65]*12/2048/extent[2],y,name,
                     fontsize=12,weight="bold",va="baseline")
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist in [*fig.texts,*(t for ax in fig.axes for t in
                                [ax.xaxis.label,ax.yaxis.label,*ax.texts,*ax.get_xticklabels(),*ax.get_yticklabels()])]:
        if artist.get_visible() and artist.get_text():
            bounds=artist.get_window_extent(renderer)
            if not fig.bbox.padded(1).contains(*bounds.min) or not fig.bbox.padded(1).contains(*bounds.max):
                raise ValueError(f"Text leaves {stem.name}: {artist.get_text()}")
    plotting.save_figure(fig,stem,formats=("pdf","png") if lettered else ("pdf",),dpi=400,transparent=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", default=LETTERS,help="A subset exports only those unlettered panels.")
    args=parser.parse_args()
    validate_layout()
    task_diagram.apply_style()
    mpl.rcParams.update({"axes.grid":False,"axes.labelpad":2,"axes.unicode_minus":True})
    with np.load(HERE/"size_assays.npz") as data:
        assert str(data["run"])==RUN and str(data["revision"])==REV
        assert np.array_equal(data["targets"],TARGETS) and np.array_equal(data["updates"],UPDATES)
        for name in args.panels:
            render(name,PANELS[name],HERE/"panels"/f"s_sizecontrol_{name}",data,False)
        if args.panels==LETTERS:
            render(args.panels,(0,0,*PAGE),HERE/"s_sizecontrol",data,True)


if __name__=="__main__":
    main()
