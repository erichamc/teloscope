# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the target-12 policy response and mutant lineage panels."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from biomarl.viz import plotting

from replay_mutants import CULTURES, HOURS, MUTANT, NAIVE, REV

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("size_figure2_art", HERE.parents[1]/"main_figures/figure2/artwork.py")
art = module_from_spec(spec)
spec.loader.exec_module(art)
COLORS = (art.NAIVE, art.BIPHASIC)


def read_assays():
    with np.load(HERE/"mutant_assays.npz") as data:
        assert str(data["revision"]) == REV and tuple(data["runs"]) == (*NAIVE,*MUTANT)
        assert tuple(data["keys"]) == ("p_birth","p_die","cytokine_flux","delta")
        assert data["counts"].shape == (8,HOURS+1,CULTURES,2)
        assert data["responses"].shape == (8,4,len(data["cytokine"]))
        return data["cytokine"], data["responses"], data["counts"]


def axes(fig, box, index, n, title, xlabel, ylabel):
    x, y, w, h = box
    width, height = fig.get_size_inches()*72
    slot = w/n
    ax = fig.add_axes([x+slot*index+23/width,y+27/height,slot-29/width,42/height])
    ax.set(xlabel=xlabel, ylabel=ylabel)
    plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
    ax.spines[["right","top"]].set_visible(False)
    ax.tick_params(width=.5,pad=2,length=2.5)
    ax.grid(False)
    ax.patch.set_visible(False)
    ax.xaxis.set_label_coords(.5,-.45*35/42)  # Same drop as the plots of the rows above.
    fig.text(x+slot*index+23/width+(slot-29/width)/2,y+76/height,title,
             fontsize=6,ha="center",va="baseline")
    return ax


def key(fig,box):
    """Name the two training conditions beside a swatch of their line."""
    x,y,w,h=box
    width,height=fig.get_size_inches()*72
    for text,color,offset in zip(("Naive","Mutant-trained"),COLORS,(4,36),strict=True):
        left=x+offset/width
        fig.add_artist(Line2D([left,left+7/width],[y+93.1/height]*2,color=color,lw=.8,
                              solid_capstyle="butt"))
        fig.text(left+9/width,y+91/height,text,color=color,fontsize=6,va="baseline")


def crossings(x,y):
    idx, = np.where(np.diff(np.signbit(y)))
    roots = x[idx] - y[idx]*(x[idx+1]-x[idx])/(y[idx+1]-y[idx])
    return roots, y[idx]>y[idx+1]


def draw_sensing(fig, box):
    x, curves, _ = read_assays()
    key(fig, box)
    for i,(title,units,ylim,ticks) in enumerate((
        ("Proliferation","Probability",(-.03,1.02),[0,.5,1]),
        ("Death","Probability",(-.015,.415),[0,.2,.4]),
        ("Secretion","Cytokine flux",(2.18,3.22),[2.2,2.7,3.2]),
        ("Prolif. – death","Growth rate",(-.42,1.02),[-.4,0,1]))):
        ax = axes(fig, box, i, 4, title,"[Cytokine]",units)
        for k,y in enumerate(curves[:,i]):
            color=COLORS[k//4]
            ax.plot(x,y,color=color,lw=.65,alpha=.85)
            if i==3:
                roots,falling=crossings(x,y)
                ax.scatter(roots[falling],np.zeros(falling.sum()),s=5,c=color,lw=0,zorder=5)
                ax.scatter(roots[~falling],np.zeros((~falling).sum()),s=5,
                           facecolors="white",edgecolors=color,lw=.5,zorder=5)
        if i==3:
            ax.axhline(0,color="#646567",lw=.4,zorder=0)
        ax.set(xlim=(0,4),xticks=[0,2,4],ylim=ylim,yticks=ticks)


def draw_fate(fig, box):
    _, _, counts = read_assays()
    key(fig, box)
    for i,(title,ylabel,ylim,ticks) in enumerate((
        ("Mutant fraction","Fraction",(-.03,1.03),[0,.5,1]),
        ("Population size","Cells",(0,25),[0,12,24]))):
        ax=axes(fig,box,i,2,title,"Time (hours)",ylabel)
        for k,history in enumerate(counts):
            history=history[:,history[0,:,1]>0,:].astype(float)
            n,m=history.transpose(2,0,1)
            assert np.all(n>0)
            values=m/n if i==0 else n
            ax.plot(np.arange(len(n)),values.mean(axis=1),c=COLORS[k//4],lw=.7)
            rng=np.random.default_rng(325)
            weights=rng.multinomial(n.shape[1],np.full(n.shape[1],1/n.shape[1]),size=2000)
            lo,hi=np.percentile(values@weights.T/n.shape[1],[2.5,97.5],axis=1)
            ax.fill_between(np.arange(len(n)),lo,hi,color=COLORS[k//4],alpha=.14,lw=0)
        if i==1:
            ax.axhline(12,color="#646567",lw=.5,ls="--",zorder=0)
        else:
            final=np.array([(h[-1,h[0,:,1]>0,1]>0).mean() for h in counts[4:]])
            assert sorted(final.round(2)) == [0, .94, .94, .94]
            ax.text(192,.3,"Held in 3 policies,\ncleared in 1",color=COLORS[1],fontsize=6,ha="right",va="center",linespacing=1.15)
        ax.set(xlim=(0,HOURS),xticks=[0,100,198],ylim=ylim,yticks=ticks)
