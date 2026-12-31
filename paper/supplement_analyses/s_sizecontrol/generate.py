# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose the size-control supplement and its unlettered panels at print size."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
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

# The checkpoint strips of A, and the replay that they plot.
STRIPS = HERE.parents[1] / "main_figures/figure1/population_size"
CHECKPOINTS = STRIPS / "training.npz"
spec = spec_from_file_location("figure1_population_layout", STRIPS / "figure1_layout.py")
figure1 = module_from_spec(spec)
spec.loader.exec_module(figure1)

# Upper-left origin. Top-left x,y and editable panel width, height (points).
PAGE = (540, 464)
PANELS = {
    "A": (11,16,122,93), "B": (137,16,198,93), "C": (339,16,198,93),
    "D": (11,129,200,93), "E": (215,129,199,93), "F": (418,129,119,93),
    "G": (11,242,356,100), "H": (371,242,166,100),
    "I": (11,354,184,108), "J": (199,354,338,108),
}
ROWS = ("ABC","DEF","GH","IJ")
LETTERS = "".join(ROWS)
# A letter stands left of its panel, on a line of its own above the panel's title. GUTTER runs from its left
# ink edge to the leftmost ink of the panel, given here in the panel's own coordinates and checked by the
# build. The first letters of the rows share the page's left edge.
LEFT, GUTTER = 4, 11
INK_LEFT = {"A":12, "B":8.1, "C":8.1, "D":8.1, "E":7.1, "F":9.1, "G":6.8, "H":6, "I":2.5, "J":2.5}
LETTER_X = {c: LEFT if c in "ADGI" else PANELS[c][0]+INK_LEFT[c]-GUTTER for c in LETTERS}
BEARINGS = (52,161,92,156,165,156,85,154,132,45)
GROUP = "#626363"  # Group titles, as in Figures 1–3.
PLAIN = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))
SEEDS = ("#b3a3ba","#8f7596","#694b74","#392540")
OUTCOMES = (("#384756","Extinct"),("#9a78a7","Hit cap"),("#73af9a","Near"),("#d9d9d9","Other"))


def validate_layout():
    for row in ROWS:
        boxes = [PANELS[c] for c in row]
        assert len({(y,h) for _,y,_,h in boxes}) == 1
        assert all(a[0]+a[2] < b[0] for a,b in zip(boxes,boxes[1:]))
    for name,(x,y,w,h) in PANELS.items():
        assert x >= 0 and y >= 14 and x+w <= PAGE[0] and y+h <= PAGE[1]
        assert x+INK_LEFT[name]-LETTER_X[name] >= 9  # The letter, at most 9 pt wide, clears the panel's ink.
    assert PAGE[0] <= 540 and PAGE[1] <= 648
    assert all(PANELS[a[0]][1]+PANELS[a[0]][3] < PANELS[b[0]][1]-11
               for a,b in zip(ROWS,ROWS[1:]))


def check_ink(fig,name):
    """Fail if a panel's leftmost ink is not where the layout table says, since its letter is placed from it."""
    pixels=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].min(axis=2)<200
    left=np.where(pixels.any(axis=0))[0][0]*72/fig.dpi
    if abs(left-INK_LEFT[name])>.5:
        raise ValueError(f"Ink of {name} starts at {left:.1f}, not {INK_LEFT[name]}")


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
    p.words(x,18,"Target")
    for i,(target,color) in enumerate(zip(TARGETS,TARGET)):
        p.words(x+22+i*12,18,str(target),color=color)


def checkpoint_axis(ax):
    ax.set_xscale("symlog",linthresh=4,base=2)
    ax.set(xlim=(-.5,540),xticks=[0,16,512],xticklabels=["0","16","512"])
    ax.xaxis.set_minor_locator(NullLocator())


def draw_checkpoints(p,d):
    """Target-12 rollouts of five checkpoints of the run in C, one strip each, earliest at the top."""
    p.title("Training checkpoints")
    with np.load(CHECKPOINTS) as data:
        checkpoints,counts=data["checkpoints"],data["counts"]
    assert checkpoints.tolist()==[0,4,8,20,512] and counts.shape==(5,200)
    x,w,top,floor=27,64,25,71
    frame=p.fig.add_axes(p.rect(x,top,w,floor-top))
    strips,cmap=figure1.plot_training_strips(p.fig,frame,np.arange(200),counts,checkpoints,key=False)
    strips[-1].xaxis.set_label_coords(.5,-.45*35/(72*p.fig.get_figheight()*strips[-1].get_position().height))
    # The ramp names the order of the strips. Update numbers beside them would read as targets.
    p.words(12,18,"Training updates")
    p.words(62,18,"Early")
    bar=p.fig.add_axes(p.rect(79,14,18,3.6))
    bar.imshow(np.linspace(0,1,256)[None,:],cmap=cmap,aspect="auto")
    bar.set_axis_off()
    p.words(99,18,"Late")


def draw_random(p,d):
    p.title("Randomly initialized policies")
    ax=p.axis(27,56,"Target 12","Time (hours)","Cells")
    targets,starts,reps=d["cases"].T
    choice=(targets==12)&(starts==10)&(reps==0)
    for counts in d["untrained"]:
        trace=counts[choice][0].astype(int)
        kind=0 if trace[-1]==0 else 1 if (trace==24).any() else 3
        ax.plot(trace,color=OUTCOMES[kind][0] if kind<3 else "#8a8a8a",lw=.6)
    ax.axhline(12,color="black",ls="--",lw=.45)
    ax.set(xlim=(0,160),xticks=[0,80,160],ylim=(-1,25),yticks=[0,12,24])
    ax=p.axis(129,56,"Outcome by 160 h","Target (cells)","Simulations (%)")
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
    for x,(color,label) in zip((123,148,173),[o for o in OUTCOMES if o[1]!="Near"]):
        p.words(x,18,label,color=color if label!="Other" else "#666666")


def draw_training(p,d):
    # Behavior of the saved checkpoints only.
    p.title("Size control as the Figure 1 policy trains")
    target_key(p,117)
    axes = [p.axis(x,56,title,"Training update",label) for x,title,label in [
        (27,"Distance to target","Error (cells)"),(129,"Extinct or at cap","Simulations (%)")]]
    y=d["checkpoints"][:,:,-1].astype(float)
    for t,color in zip(TARGETS,TARGET):
        chosen=y[:,d["cases"][:,0]==t]
        axes[0].plot(UPDATES,abs(chosen-t).mean(1),".-",color=color,lw=.65,ms=2)
        axes[1].plot(UPDATES,((chosen==0)|(chosen==24)).mean(1)*100,".-",color=color,lw=.65,ms=2)
    axes[0].set(ylim=(0,21),yticks=[0,10,20])
    axes[1].set(ylim=(-2,102),yticks=[0,50,100])
    for ax in axes:
        checkpoint_axis(ax)


def draw_founders(p,d):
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


def draw_recovery(p,d):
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


def draw_tuning(p,d):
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


DRAW=dict(zip("ABCDEFGH",(draw_checkpoints,draw_random,draw_training,draw_founders,draw_recovery,draw_tuning,
                          draw_circuit,draw_responses)))


def render(names,extent,stem,data,lettered):
    fig=plt.figure(figsize=(extent[2]/72,extent[3]/72),dpi=288)
    for name in names:
        box=PANELS[name]
        panel=Panel(fig,box,extent)
        if name in DRAW:
            DRAW[name](panel,data)
        else:
            from mutants import draw_fate,draw_sensing
            panel.title("Fate of sensing mutants" if name=="I" else "Sensing responses at target 12")
            draw = draw_fate if name=="I" else draw_sensing
            draw(fig,panel.rect(0,0,box[2],box[3]))
            for ax in fig.axes[-(2 if name=="I" else 4):]:
                ax.yaxis.set_major_formatter(PLAIN)
        if lettered:
            _,y,_,_=panel.rect(0,-4,0,0)
            fig.text((LETTER_X[name]-BEARINGS[ord(name)-65]*12/2048)/extent[2],y,name,
                     fontsize=12,weight="bold",va="baseline")
    fig.canvas.draw()
    if not lettered:
        check_ink(fig,names)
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
