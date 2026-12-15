# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose the survey score overview, family evidence panels and rollout filmstrips."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
from PIL import Image

from data import HERE, export, interval, load
from biomarl.viz import plotting, task_diagram

# Left edges and widths in page points. C has two axes on the same baseline.
WIDTH = 522
PANELS = {"A":(4,152), "B":(162,82), "C":(250,268)}
AXES = {"A":(38,108), "B":(184,54), "score":(280,88), "outcome":(414,96)}
PITCH = 87
SEEDS = ("#305A87","#BE7253","#628B72")
GROUP = "#626363"  # Group and column titles, as in Figures 1–3.


def style():
    task_diagram.apply_style()
    matplotlib.rcParams.update({"axes.linewidth":.5, "xtick.major.width":.5,"ytick.major.width":.5,
                                "axes.grid":False,"xtick.major.pad":2,"ytick.major.pad":2,
                                "axes.labelpad":2})


def canvas(w,h):
    return plt.figure(figsize=(w/72,h/72), facecolor="white")


def words(fig,x,y,text,**kw):
    w,h=fig.get_size_inches()*72
    return fig.text(x/w,1-y/h,text,ha=kw.pop("ha","left"),va="baseline",fontsize=kw.pop("size",6),**kw)


def axes(fig,x,y,w,h):
    W,H=fig.get_size_inches()*72
    assert 0<=x<x+w<=W+.01 and 0<=y<y+h<=H+.01
    ax=fig.add_axes([x/W,(H-y-h)/H,w/W,h/H])
    plotting.conform_style(ax,font_size=6,major_tick_length=2.5)
    ax.spines[["top","right"]].set_visible(False)
    ax.patch.set_visible(False)
    ax.grid(False)
    return ax


def panel_axes(fig,slot,top):
    x,w=AXES[slot]
    return axes(fig,x,top,w,36)


def curve(ax, task):
    seen=set()
    for i,(seed,r) in enumerate(sorted(task["seeds"].items())):
        s=r["trace"]
        for q in s["annotations"]["cue_intervals"]:
            key=tuple(q[k] for k in ("start_hours","end_hours","strength"))
            if key not in seen:
                seen.add(key)
                ax.axvspan(key[0],key[1],color="0.45",alpha=key[2]*.22,lw=0)
        for e in s["annotations"]["events"]:
            t=e["time_hours"]
            if t not in seen:
                seen.add(t)
                ax.axvline(t,color=".55",lw=.45,ls="--",zorder=0)
        ax.plot(s["time_hours"],s["values"],color=SEEDS[i],lw=.65)
        if r["outer"] is not None:
            # Second reward condition of group sizing: the same count in the outer radius.
            ax.plot(s["time_hours"],r["outer"],color=SEEDS[i],lw=.65,ls=(0,(2.5,1.2)))
    ax.set(xlim=(0,s["time_hours"][-1]),xticks=[0,s["time_hours"][-1]],
           xlabel="Time (hours)", ylabel=task["metric"]["label"])
    ax.yaxis.set_major_locator(MaxNLocator(3,min_n_ticks=2))
    if r["outer"] is not None:
        ax.set(ylim=(0,18),yticks=[0,6,12,18],ylabel="Cells nearby")
        end=s["time_hours"][-1]
        ax.text(end*.97,2.2,"Inner radius",ha="right",va="center",fontsize=6,color=GROUP)
        ax.text(end*.03,15.3,"Outer radius",ha="left",va="center",fontsize=6,color=GROUP)
    target=task["metric"]["reference"]
    if target is not None:
        ax.axhline(target,color=".35",lw=.5,ls="--")


def batch(ax,seeds):
    """Untrained (open) and trained (filled) score of each seed, side by side."""
    ids=list(sorted(seeds))
    ax.axhline(1,color=".6",ls="--",lw=.45)
    for i,seed in enumerate(ids):
        for key,shift,face in (("first",-.17,"white"),("last",.17,SEEDS[i])):
            vals=seeds[seed][key]
            ax.errorbar(seed+shift,vals.mean(),yerr=interval(vals),fmt="o",color=SEEDS[i],mfc=face,
                        mec=SEEDS[i],mew=.6,ms=2.9,lw=.7)
    ax.set(xlim=(min(ids)-.5,max(ids)+.5),xticks=ids,ylim=(-.55,1.08),yticks=[0,1],
           xlabel="Seed", ylabel="Score / bound")


def empirical(ax,values,label,*,ylabel=True):
    ordered=np.sort(values)
    # Exact empirical quantiles, including the tails, for 24 independent worlds.
    ax.step(np.r_[ordered[0], ordered], np.arange(len(ordered)+1)/len(ordered),
            where="post",color="#175b80",lw=.85)
    if np.ptp(ordered) == 0 and ordered[0] == 0:
        ax.set_xlim(-.08,1)
        ax.set_xticks([0,1])
    ax.set(ylim=(0,1.05),yticks=[0,1],xlabel=label, ylabel="Cumulative fraction\nof worlds" if ylabel else "")
    if np.ptp(ordered) > 0:
        ax.xaxis.set_major_locator(MaxNLocator(2,min_n_ticks=2))
    ax.ticklabel_format(useOffset=False,style="plain",axis="x")


def family_page(tasks,family,ids,slug):
    h=36+len(ids)*PITCH
    fig=canvas(WIDTH,h)
    words(fig,WIDTH/2,10,family["name"],size=7,color=family["text_color"],ha="center")
    headings=("Example rollout",None,"Figure 4 policy across 24 worlds")
    letters={}
    for (key,(left,width)),heading in zip(PANELS.items(),headings):
        letters[key]=words(fig,left,25,key,size=12,weight="bold")
        if heading:
            words(fig,left+width/2,35,heading,ha="center",color=GROUP)
    # Key for B in place of a heading: open marker untrained, filled marker trained.
    for x,face,name in [(173,"white","Untrained"),(213,GROUP,"Trained")]:
        fig.add_artist(matplotlib.lines.Line2D([x/WIDTH],[1-33/h],marker="o",ms=2.9,mfc=face,mec=GROUP,mew=.6,ls="none"))
        words(fig,x+5,35,name,color=GROUP)
    for idx,case in enumerate(ids):
        top=44+PITCH*idx
        task=tasks[case]
        control=task["pictured_batches"]
        if control:
            first,last=np.mean(control["first"]),np.mean(control["final"])
            words(fig,258,top,f"Figure 4 variant, first to final batch score {first:.3f} to {last:.3f}")
        words(fig,5,top,task["label"],color=family["text_color"])
        art=panel_axes(fig,"A",top+16)
        curve(art,task)
        batch(panel_axes(fig,"B",top+16),task["seeds"])
        vals=np.array(task["worlds"])
        empirical(panel_axes(fig,"score",top+16),vals[:,1],"Task score")
        empirical(panel_axes(fig,"outcome",top+16),vals[:,2],task["outcome"],ylabel=False)
    panels=HERE/"panels"/slug
    panels.mkdir(parents=True,exist_ok=True)
    # Remove only the column letter; the editable placement keeps its heading.
    for key,(left,width) in PANELS.items():
        letters[key].set_visible(False)
        bounds=Bbox.from_extents(left/72,0,(left+width)/72,(h-15)/72)
        fig.savefig(panels/f"s_survey_rollouts_{key}.pdf",bbox_inches=bounds,pad_inches=0)
        letters[key].set_visible(True)
    return fig


# Overview page in page points: task names at the left, one score axis at the right.
OVERVIEW = dict(width=260, height=306, names=4, axis=(86,34,165,239), title=12, heading=27, key=299)


def summary(tasks,families):
    """One row per task: each seed's mean score before and after training."""
    L=OVERVIEW
    W,H=L["width"],L["height"]
    left,top,width,height=L["axis"]
    fig=canvas(W,H)
    words(fig,W/2,L["title"],"Survey performance across training seeds",size=7,ha="center",color=GROUP)
    words(fig,left+width/2,L["heading"],"Score as a fraction of the reward bound",ha="center")
    ordered=[(case,f) for f in families for case in f["members"] if case in tasks]
    n=len(ordered)
    ax=axes(fig,left,top,width,height)
    ax.set(ylim=(n-.5,-.5),yticks=[],xlim=(-.55,1.04),xticks=[-.5,0,.5,1],xticklabels=["−0.5","0","0.5","1"])
    ax.spines["left"].set_visible(False)
    ax.axvline(1,color=".6",ls="--",lw=.5)
    for i,(case,f) in enumerate(ordered):
        task=tasks[case]
        words(fig,L["names"],top+(i+.5)*height/n+2,task["label"],color=f["text_color"])
        # Seeds in ascending order from top to bottom within the row.
        for j,(seed,row) in enumerate(sorted(task["seeds"].items())):
            line_y=i+(j-1)*.20
            a,b=row["first"].mean(),row["last"].mean()
            ax.plot([a,b],[line_y,line_y],color=".65",lw=.4)
            ax.plot(a,line_y,"o",ms=2.2,mec=".5",mfc="white",mew=.5)
            ax.plot(b,line_y,"o",ms=2.2,mec="none",mfc="#175b80")
    for x,face,name in [(left+2,"white","Untrained"),(left+46,"#175b80","Trained")]:
        fig.add_artist(matplotlib.lines.Line2D([x/W],[1-(L["key"]-2)/H],marker="o",ms=2.2,mfc=face,
                                               mec=".5" if face=="white" else "none",mew=.5,ls="none"))
        words(fig,x+5,L["key"],name)
    return fig


def filmstrip_page(task, family, rows, manifest):
    """Each row is an independent world and each column shares one simulation time."""
    seeds, steps, hours = (manifest[k] for k in ("seeds", "steps", "hours"))
    if (manifest["checkpoint"] != task["selected"]
            or manifest["training_seed"] != task["selected_seed"]):
        raise ValueError(f"Filmstrip and quantitative pages select different checkpoints for {task['label']}")
    if list(seeds) != [0, 1, 2] or len(rows) != 3 or any(len(row) != 9 for row in rows):
        raise ValueError(f"Expected three rollout seeds and nine frames for {task['label']}")
    if (len(steps) != 9 or steps[0] != 0 or steps[-1] != manifest["horizon"]
            or len(hours) != 9 or hours[0] != 0 or np.any(np.diff(hours) <= 0)):
        raise ValueError(f"Invalid filmstrip timeline for {task['label']}")
    if np.max(np.abs(np.asarray(steps) - np.linspace(0, steps[-1], 9))) > .5:
        raise ValueError(f"Uneven filmstrip sampling for {task['label']}")

    left, right, gap, row_gap, top = 36, 3, 2, 3, 30
    side = (WIDTH - left - right - 8 * gap) / 9
    height = top + 3 * side + 2 * row_gap + 3
    fig = canvas(WIDTH, height)
    center = (left + WIDTH - right) / 2
    words(fig, center, 12, task["label"], size=9, color=family["text_color"], ha="center")
    words(fig, left - 4, top - 3, "Time (h)", ha="right")
    for col, hour in enumerate(hours):
        x = left + col * (side + gap) + side / 2
        words(fig, x, top - 3, f"{hour:g}", ha="center")
    for row, (seed, paths) in enumerate(zip(seeds, rows)):
        y = top + row * (side + row_gap)
        words(fig, left - 4, y + side / 2 + 2, f"Seed {seed}", ha="right")
        for col, path in enumerate(paths):
            x = left + col * (side + gap)
            ax = fig.add_axes([x / WIDTH, 1 - (y + side) / height, side / WIDTH, side / height])
            with Image.open(path) as image:
                ax.imshow(image.convert("RGB"), interpolation="lanczos", aspect="equal")
            ax.set_axis_off()
    return fig


def main():
    from render_films import load_film

    style()
    tasks,families=load()
    export(tasks)
    out=HERE/"pages"
    out.mkdir(exist_ok=True)
    target = HERE / "s_survey_rollouts.pdf"
    with TemporaryDirectory(dir=HERE) as staged:
        staged_pdf = Path(staged) / target.name
        with PdfPages(staged_pdf) as pdf:
            fig=summary(tasks,families)
            pdf.savefig(fig)
            fig.savefig(HERE/"s_survey_rollouts.png",dpi=400)
            plt.close(fig)
            for f in families:
                ids=[case for case in f["members"] if case in tasks]
                slug=f["name"].lower().replace(" ","_")
                fig=family_page(tasks,f,ids,slug)
                pdf.savefig(fig)
                fig.savefig(out/f"{slug}.pdf")
                fig.savefig(out/f"{slug}.png",dpi=400)
                plt.close(fig)
            for family in families:
                for case in family["members"]:
                    if case in tasks:
                        rows, manifest = load_film(case)
                        fig = filmstrip_page(tasks[case], family, rows, manifest)
                        pdf.savefig(fig, dpi=400)
                        fig.savefig(out / f"filmstrip_{case}.pdf", dpi=400)
                        fig.savefig(out / f"filmstrip_{case}.png", dpi=400)
                        plt.close(fig)
        staged_pdf.replace(target)


if __name__=="__main__":
    main()
