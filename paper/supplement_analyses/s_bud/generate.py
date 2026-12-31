# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the five final-size panel pages and assemble the protuberance supplement."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from biomarl.viz import plotting, task_diagram

import layout as L

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "protuberance_formation"
MAIN = HERE.parents[1] / "main_figures"
sys.path.insert(0, str(MAIN))
from protrusion_mechanism.initiation_panels import EDGE

SCREEN = SOURCE / "condition-comparison"
SELECTION = SOURCE / "movies/two-signal/best-rollouts/secad-move-train2.json"
CLEAN, NOISE, KO = "#494d51", "#368080", "#846984"
PDF_PYTHON = Path(sys.executable)
NAME = {
    "contact-v01": "Full signaling", "contact-nobasesec": "No base release",
    "base-adha-ppo-mb32768": "No motility", "contact-noadha-basesec": "Fixed adhesion",
    "no-motility-noadha-basesec": "Both actions fixed", "corrected-reward": "Inert base, both fixed",
    "v01-sec4-only": "Secreted only", "secad-move": "Two signals",
    "secad-nomove": "Two signals, immotile", "secad-move-noadha": "Two signals, fixed adhesion",
    "secad-nomove-noadha": "Two signals, both fixed", "v01-sec1-only": "Secreted only",
    "v01-contact4-only": "Surface only", "v01-contact1-only": "Surface only",
    "seca-surfa-move": "Mixed signals", "seca-surfa-nomove": "Mixed signals, immotile",
    "basefixd-seca-move": "Fixed basal secD", "basefixd-seca-surfa-move": "Fixed basal secD",
    "basefixd-surfa-surfb-move": "Fixed basal secD", "seca-tf005": "Dynamic TFs",
    "surfa-tf005": "Dynamic TFs", "seca-surfa-tf005": "Dynamic TFs",
}


def label(fig, x, y, words, **kwargs):
    w, h = fig.get_size_inches()*72
    return fig.text(x/w, 1-y/h, words, va="baseline", ha=kwargs.pop("ha", "center"),
                    fontsize=6, **kwargs)


def axes(fig, rect, xlabel="", ylabel=""):
    x, y, w, h = rect
    W,H = fig.get_size_inches()*72
    ax = fig.add_axes([x/W, 1-(y+h)/H, w/W, h/H])
    plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
    ax.spines[["top","right"]].set_visible(False)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(False)
    ax.patch.set_visible(False)
    return ax


def ci(samples):
    samples = np.asarray(samples)
    rng = np.random.default_rng(470)
    draws = rng.integers(len(samples), size=(2000,len(samples)))
    return np.percentile(samples[draws].mean(axis=1), [2.5,97.5], axis=0)


def panel_a(fig, reference):
    con = pd.read_csv(SCREEN / "conditions.tsv", sep="\t")
    pol = pd.read_csv(SCREEN / "policies.tsv", sep="\t")
    roll = pd.read_csv(SCREEN / "rollouts.tsv", sep="\t")
    assert len(con) == 34 and len(pol) == 112 and not pol.duplicated(["condition","training_seed"]).any()
    counts = roll.groupby(["condition","training_seed"]).size()
    assert len(counts) == 112 and (counts == 16).all()
    assert all(sorted(group.rollout_seed) == list(range(16))
               for _, group in roll.groupby(["condition", "training_seed"]))
    means = roll.groupby(["condition", "training_seed"]).score.mean().sort_index()
    published = pol.set_index(["condition", "training_seed"]).score.sort_index()
    assert means.index.equals(published.index)
    np.testing.assert_allclose(means, published, atol=2e-8)
    archive = json.loads(SELECTION.read_text())
    selected = pol[pol.artifact == archive["artifact"]].iloc[0]
    np.testing.assert_allclose(selected.score, archive["rollout_score_mean"])
    assert selected.condition == "secad-move" and selected.training_seed == 2
    data = pol.merge(con, on="condition", validate="many_to_one", suffixes=("","_cond"))
    parents = con[con.sensing == "Clean"]
    assert list(parents.parent) == list(NAME)
    colors = {"Clean": CLEAN, "Inherited gain variation": NOISE, "Inherited sensing KO": KO}
    offsets = {"Clean": 0, "Inherited gain variation": -1.7, "Inherited sensing KO": 1.7}
    for origin, first in L.SCREEN:
        for xx, title in [(0,"Configuration"), (90,"Sec"), (112,"Surf"), (136,"Move"), (158,"Adh")]:
            label(fig, origin+xx+1, 11, title, ha="left" if xx == 0 else "center")
        xplot = origin+179
        label(fig, xplot+36, 11, "Reward of each trained policy")
        ax = axes(fig, (xplot, 15, 75, 106))
        ax.axvline(reference, ls="--", lw=.55, color="#858688")
        ax.spines["left"].set_visible(False)
        ax.set(xlim=(.19,.354), ylim=(121,15), yticks=[], xticks=[.20,.27,.34],
               xticklabels=["0.20","0.27","0.34"])
        for i, (_,r) in enumerate(parents.iloc[first:first+11].iterrows()):
            y = 20+9.55*i
            desc = NAME[r.parent]
            label(fig, origin+1, y+1.8, desc, ha="left", color=CLEAN)
            def channels(value):
                return "–" if value == "none" else "".join(s[-1] for s in value.split(", "))
            for xx, value in [(90, channels(r.growing_secreted)), (112,channels(r.growing_senses_surface)),
                              (136, "+" if r.movement else "–"), (158, "+" if r.learned_AA else "–")]:
                label(fig, origin+xx+1,y+1.8,value)
            for condition, group in data[data.parent == r.parent].groupby("sensing"):
                group = group.sort_values("score")
                # Offset nearby seeds slightly in the otherwise empty vertical space.
                jitter = np.linspace(-.65,.65,len(group))
                heights = y + offsets[condition] + jitter
                ax.scatter(group.score, heights, s=11, color=colors[condition], linewidths=.2, edgecolors="white")
                chosen = group.artifact == archive["artifact"]
                if chosen.any():
                    ax.scatter(group.score[chosen], heights[chosen.to_numpy()], s=34,
                               facecolors="none", edgecolors="black", lw=.75)
    for x, color, name in [(1,CLEAN,"Unaltered sensing"),(77,NOISE,"Inherited gain variation"),(170,KO,"Inherited sensing loss")]:
        fig.add_artist(Line2D([(x+3)/L.WIDTH], [1-143/L.HEIGHT["A"]], transform=fig.transFigure,
                              marker="o", ms=4.5, mfc=color, mew=0, ls="none"))
        label(fig,x+8,145,name,ha="left")
    fig.add_artist(Line2D([266/L.WIDTH], [1-143/L.HEIGHT["A"]], transform=fig.transFigure,
                          marker="o", ms=5.4, mfc="none", mec="black", mew=.75, ls="none"))
    label(fig,272,145,"Figure 3 training run",ha="left")
    fig.add_artist(Line2D([356/L.WIDTH]*2, [1-146.5/L.HEIGHT["A"],1-140/L.HEIGHT["A"]], transform=fig.transFigure,
                          ls="--", lw=.55, color="#858688"))
    label(fig,361,145,"Flat living sheet",ha="left")
    label(fig,428,145,"+ trained   – fixed or absent",ha="left")


def panel_b(fig, train):
    heights, morphology = train["height"], train["morphology"]
    assert heights.shape == (48,256)
    np.testing.assert_array_equal(train["seed"], np.arange(39400,39448))
    hours = np.arange(1,257)
    peak = heights.max(axis=1)
    onset = (heights >= 4.05).argmax(axis=1) + 1
    success = peak >= 4.05
    assert (success.sum(), (peak >= 6).sum()) == (39,28)
    rects = L.B_RECTS
    names = ["Attached outgrowth","Heights reached","Individual time courses","Bud onset","Buds per world","Dominant apex"]
    for (x,y,w,h), name in zip(rects,names):
        label(fig,x+w/2,11,name)
    ax = axes(fig,rects[0])
    xy=train["example"]
    ax.scatter(np.arange(.25,10,.5), np.zeros(20), s=6, c=task_diagram.CELL_FILLS["B"], lw=.3, edgecolors=EDGE)
    ax.scatter((xy[:,0]-morphology[0,1]+5)%10,xy[:,1],s=6,color=task_diagram.CELL_FILLS["A"],lw=.3,edgecolors=EDGE)
    ax.set(xlim=(0,10),ylim=(-.4,8))
    ax.axis("off")
    ax.set_aspect("equal")
    label(fig,37,83,f"Hour {int(train['example_hour'])}")
    ax=axes(fig,rects[1],"Height (units)","Worlds (%)")
    thresholds=np.array([2,3,4.05,5,6])
    frac=(peak[:,None] >= thresholds)*100.
    ax.fill_between(thresholds,*ci(frac),lw=0,color=EDGE,alpha=.32)
    ax.plot(thresholds,frac.mean(axis=0),".-",c=CLEAN,lw=.8,ms=2)
    ax.set(ylim=(0,100),xticks=[2,4,6],yticks=[0,50,100])
    ax=axes(fig,rects[2],"Time (hours)","Height (units)")
    ax.plot(hours, heights.T,c="#a5b0b6",lw=.26,alpha=.55)
    ax.plot(hours, heights.mean(axis=0),c="black",lw=.75)
    ax.axhline(4.05,c=CLEAN,ls="--",lw=.45)
    ax.text(5,7.5,"Dashed, bud threshold",fontsize=6,va="center",color=CLEAN)
    ax.set(xlim=(0,256),xticks=[0,128,256],ylim=(0,8),yticks=[0,4,8])
    ax=axes(fig,rects[3],"Time (hours)","Worlds (%)")
    ax.step(hours,100*((onset[success,None] <= hours).sum(axis=0))/len(peak),where="post",color=CLEAN,lw=.9)
    ax.set(xlim=(0,256),xticks=[0,256],ylim=(0,100),yticks=[0,100])
    ax=axes(fig,rects[4],"Bud count","Worlds")
    values,counts=np.unique(morphology[:,0],return_counts=True)
    ax.bar(values,counts,width=.66,color=EDGE)
    ax.set(xticks=values.astype(int),yticks=[0,20],ylim=(0,max(24,counts.max()+2)))
    ax=axes(fig,rects[5],"Along sheet (units)","Worlds")
    ax.hist(morphology[success,1],bins=np.arange(0,11,2),color=EDGE,rwidth=.90)
    ax.set(xlim=(0,10),xticks=[0,5,10],yticks=[0,5,10])


def main(pdf_python):
    from draw_fate import draw_turnover, draw_detachment
    from draw_steering import draw_reversal
    train = np.load(HERE / "training_geometry.npz")
    task_diagram.apply_style()
    mpl.rcParams.update({"axes.linewidth":.5, "axes.labelpad":2, "xtick.major.pad":2, "ytick.major.pad":2,
                         "xtick.major.width":.5,"ytick.major.width":.5,"savefig.bbox":None})
    draw = {"A":lambda f:panel_a(f,float(train["flat_score"])), "B":lambda f:panel_b(f,train),
            "C":lambda f:draw_reversal(f,(0,0,L.WIDTH,L.HEIGHT["C"])),
            "D":lambda f:draw_turnover(f,(0,0,L.WIDTH,L.HEIGHT["D"])),
            "E":lambda f:draw_detachment(f,(0,0,L.WIDTH,L.HEIGHT["E"]))}
    for letter, height in L.HEIGHT.items():
        fig=plt.figure(figsize=(L.WIDTH/72,height/72))
        draw[letter](fig)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        texts = list(fig.texts)
        for ax in fig.axes:
            texts.extend(ax.texts)
            if ax.axison:
                texts.extend([ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()])
        for txt in texts:
            if not txt.get_visible() or not txt.get_text().strip():
                continue
            box=txt.get_window_extent(renderer)
            if not (box.width and box.height):
                continue
            if box.x0 < -.6 or box.x1 > fig.bbox.width+.6 or box.y0 < -.6 or box.y1 > fig.bbox.height+.6:
                raise ValueError(f"Label outside panel {letter}: {txt.get_text()}")
        formats=("pdf","svg") if letter in "BCDE" else ("pdf",)
        plotting.save_figure(fig,HERE/"panels"/f"s_bud_{letter}",formats=formats,dpi=400,transparent=False)
    subprocess.run([pdf_python,HERE/"assemble.py"],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-python",type=Path,default=PDF_PYTHON)
    main(parser.parse_args().pdf_python)
