# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot stage-specific motion, secretion and survival tests on fresh native rollouts.

Run with the BioMARL plotting environment. The default figure compares the
learned actor, the preceding bud_policy.py, and the frozen cell_policy.py.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biomarl.viz import plotting
from feedback_source_transplant_figure import BODY, INK, MUTE, SOURCE
from feedback_summary import estimate

HERE = Path(__file__).resolve().parent
DATA = HERE / "evidence"
OUTPUT = HERE / "illustrations/bud_robustness"

HEADINGS = ("Ordinary heading", "Toward short cue only", "Away from broad cue only", "Reverse sideways turn")
MOTORS = ("native", "short_only", "long_only", "mirror_heading")
DELIVERY = ("native", "shuffle_local", "shuffle_global", "equal_sites")
SURVIVAL = ("native", "equal_short", "lottery")


def load_rows(path, container, start):
    record = json.loads(path.read_text())
    rows = record[container] if container else record
    assert [row["seed"] for row in rows] == list(range(start, start + 48)), path
    return rows


def summarize(rows, names, field, *, incidence=False):
    estimates = []
    for name in names:
        values = np.array([row[name][field] for row in rows])
        if incidence:
            # A Wilson interval remains informative for zero events in 48 starts.
            z = 1.959963984540054
            n = len(values)
            p = values.mean()
            center = (p + z*z/(2*n)) / (1 + z*z/n)
            spread = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
            estimates.append([p, max(0., center-spread), min(1., center+spread)])
        else:
            estimates.append(estimate(values))
    return 100 * np.array(estimates)


def data(actor):
    motion = load_rows(DATA/"intact-motion"/f"{actor}.json", "rows", 31200)
    routing_actor = "learned" if actor == "reference" else actor
    delivered = load_rows(DATA/"intact-allocation"/f"{routing_actor}.json", "episodes", 31000)
    fates = load_rows(DATA/"intact-survival"/f"seeds-{actor}.json", None, 31100)
    movement = [r["arms"] for r in motion]
    established = [r for r in movement if r["native"]["switch_height"] >= 4.05]
    outcomes = [
        summarize(movement, [m if m == "native" else m+"_0" for m in MOTORS],
                  "ever_tall", incidence=True),
        summarize(established, [m if m == "native" else m+"_128" for m in MOTORS], "tall_late"),
        summarize([r["arms"] for r in delivered], DELIVERY, "tall"),
        summarize([r["windows"]["0"] for r in fates], SURVIVAL, "tall"),
    ]
    return outcomes, len(established)


def draw(candidate="candidate"):
    actors = ["reference", "symbolic", candidate]
    labels = ["Learned", "Prior symbolic", "Revised symbolic"]
    colors = [SOURCE, BODY, "#aa5629"]
    markers = ["o", "s", "^"]
    values, sizes = zip(*(data(actor) for actor in actors))
    established = ", ".join(f"{k} {n}" for k,n in zip(("learned", "prior", "revised"), sizes))

    plotting.apply_style(dpi=160, base_font_size=9)
    plotting.set_plot_params(font_size=9, major_tick_length=3, dpi=160)
    fig = plt.figure(figsize=(9.7, 6.4))
    lefts = (.045, .549)
    ys = (.582, .112)
    widths = .260
    positions = [(.199, ys[0]), (.704, ys[0]), (.199, ys[1]), (.704, ys[1])]
    titles = ("Can a flat sheet form a tall bud?", "Can an established bud stay tall?",
              "Where does the short signal arrive?", "Which cells receive survival protection?")
    notes = ("Set heading from the start, keeping speed.",
             "Switch heading after 128 hours, keeping speed.",
             "Redistribute each hour’s released signal at fixed total.",
             "Reassign the same number of deaths on each tissue state.")
    categories = (HEADINGS, HEADINGS,
                  ("Ordinary delivery", "Shuffle nearby sites", "Shuffle all sites", "Equal at every site"),
                  ("Ordinary survival", "Same short reading for all", "Deaths assigned at random"))
    axes_titles = ("Starts that reach tall height (%)", "Subsequent 128 hours spent tall (%)",
                   "Episode spent tall (%)", "Episode spent tall (%)")
    offsets = (.22, 0., -.22)

    for panel, ((x,y), names) in enumerate(zip(positions, categories)):
        left = lefts[panel % 2]
        top = .897 if panel < 2 else .462
        fig.text(left-.032,top,chr(ord("A")+panel),fontweight="bold",fontsize=13,color=INK)
        fig.text(left,top,titles[panel],fontweight="bold",fontsize=11,color=INK)
        fig.text(left,top-.035,notes[panel],fontsize=8.6,color=MUTE)
        if panel == 1:
            fig.text(left,top-.059, f"Already tall at the switch ({established}).",
                     fontsize=8.3,color=MUTE)
        ax = fig.add_axes([x,y,widths,.224])
        for i,(color,marker) in enumerate(zip(colors,markers)):
            means,lower,upper = values[i][panel].T
            heights = np.arange(len(names))[::-1]+offsets[i]
            ax.hlines(heights,lower,upper,color=color,lw=1.45)
            ax.plot(means,heights,ls="none",marker=marker,color=color,
                    mfc=color if i==0 else "white",mew=1.25,ms=4.7,zorder=3)
        limit = 100 if panel < 2 else max(60,20*np.ceil(max(v[panel][:,2].max() for v in values)/20))
        ax.set_xlim(-2,limit+2)
        ax.set_ylim(-.53,len(names)-.47)
        ax.set_yticks(range(len(names)),names[::-1])
        ax.set_xticks([0,25,50,75,100] if panel < 2 else np.arange(0,limit+1,20))
        ax.set_xlabel(axes_titles[panel],labelpad=4)
        plotting.conform_style(ax,color=INK,font_size=8.4,major_tick_length=3)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_bounds(0,limit)
        ax.tick_params(axis="y",length=0,pad=7)
    for ax in fig.axes:
        ax.spines[["left","top","right"]].set_visible(False)
    fig.text(.045,.961,"Requirements for reliable attached growth",fontsize=13.3,color=INK,weight="bold")
    for i,(label,color,marker) in enumerate(zip(labels,colors,markers)):
        x = .526 + i*.150
        fig.add_artist(plt.Line2D([x],[.968],transform=fig.transFigure,marker=marker,ms=5.3,mew=1.3,
                                  color=color,mfc=color if i==0 else "white"))
        fig.text(x+.012,.968,label,va="center",fontsize=8.8,color=color,weight="bold")
    fig.text(.045,.021,"Tall = attached excess height ≥ 4.05. Movement, delivery and survival use separate sets of 48 "
             "paired starts. Bars show 95% intervals.",fontsize=8.3,color=MUTE)
    plotting.save_figure(fig,OUTPUT,dpi=220,transparent=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="candidate",
                        help="Revised symbolic actor filename stem shared by all three assays")
    draw(parser.parse_args().candidate)
