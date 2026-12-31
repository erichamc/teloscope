# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the steady-sheet response and paired effects on sustained attached growth."""
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from scipy.optimize import brentq

from biomarl.viz import plotting
from band_stability import SHORT, LONG, edge, slope
from illustrated_rollouts import HERE, OUT, START


GREEN, RUST, INK = "#126d63", "#aa512e", "#253b37"
LABELS = {"short_only_motor": "Initiation · steer only toward the short cue",
          "no_side_correction": "Extension · remove sideways steering",
          "mean_survival_signal": "Survival · hide local short levels",
          "no_broad_slope_survival": "Survival · hide the long gradient",
          "shuffle_mortality": "Survival · shuffle which cells die",
          "no_birth": "Renewal · stop new divisions",
          "no_shortage_response": "Secretion · ignore a shortage",
          "no_broad_context": "Secretion · remove the broad slope from the adjustment",
          "quarter_broad_context": "Secretion · retain ¼ of the broad slope in the adjustment"}


def finish(ax):
    plotting.conform_style(ax, color=INK, font_size=9, major_tick_length=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)


def onset():
    w = np.linspace(0, 3.75, 181)
    def drive(w):
        return edge(w, LONG) - edge(w, SHORT)
    zero = brentq(drive, 1, 2)
    minimum = brentq(lambda v: slope(v, LONG)-slope(v, SHORT), .1, 1.)
    fig, ax = plt.subplots(figsize=(4.45, 2.62), layout="constrained")
    ax.axhline(0, lw=.8, color="#8c9d95")
    ax.plot(w, drive(w), color=GREEN, lw=2)
    ax.plot(w, -edge(w, SHORT), color=RUST, lw=1.6, ls="--")
    ax.plot(zero, 0, "o", ms=5, c=GREEN)
    ax.annotate(f"Outward above {zero:.2f}", (zero, 0), (.7, .66),
                arrowprops=dict(arrowstyle="-",color=GREEN), color=GREEN, fontsize=8.6)
    ax.annotate("Both cues", (3.1, drive(3.1)), (2.78, .46), color=GREEN, fontsize=9)
    ax.text(2.2, -1.27, "Short attraction alone", color=RUST, fontsize=9)
    ax.set(xlim=(0,3.75),ylim=(-1.65,1.22),xticks=[0,1,2,3],yticks=[-1,0,1],
           xlabel="Thickness of the patch (world units)", ylabel="Outward chemical drive\nper unit source density")
    finish(ax)
    plotting.save_figure(fig, HERE/"illustrations/feedback_onset_response", dpi=195, transparent=False)
    return dict(absolute_crossover=zero, relative_crossover=minimum)


def path_response():
    """Enumerate every deletion on two explicit contact graphs, including the remaining route."""
    from itertools import combinations
    from scipy.sparse.csgraph import connected_components
    fig, (sketch, ax) = plt.subplots(1, 2, figsize=(8.1, 3.1), gridspec_kw={"width_ratios":[1.12,1]})
    fig.subplots_adjust(left=.03,right=.97,bottom=.23,top=.79,wspace=.29)
    p = np.linspace(0, .20, 101)
    for lanes, center, color in ((1,0.,RUST),(2,2.45,GREEN)):
        xs = [0.] if lanes==1 else [-.35,.35]
        coords = np.array([(0.,0.), *((x,y) for x in xs for y in (.4,.92)), (0.,1.32)])
        near = np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)<=.55
        eligible = range(1,len(coords)-1)
        probability = np.zeros_like(p)
        for n in range(len(eligible)+1):
            for lost in combinations(eligible,n):
                live = np.ones(len(coords),dtype=bool)
                live[list(lost)] = False
                _, groups = connected_components(near[live][:,live],directed=False)
                if groups[0]!=groups[-1]:
                    probability+=p**n*(1-p)**(len(eligible)-n)
        np.testing.assert_allclose(probability, (1-(1-p)**2)**lanes, atol=1e-12)
        # Both cartoons lose the upper cell of the first route.
        lost = 2
        for i,(xx,yy) in enumerate(coords):
            fc = "#93a599" if i==0 else "#c0ded1"
            if i==len(coords)-1:
                fc = "#e5b798" if lanes==1 else "#81baaa"
            sketch.add_patch(Circle((xx+center,yy),.235,fc="white" if i==lost else fc,
                                    ec="#ad6345" if i==lost else "#59756b",lw=.9,
                                    ls="--" if i==lost else "-"))
            if i==lost:
                sketch.plot(xx+center,yy,marker="x",ms=5.5,color=RUST)
        sketch.text(center,1.81,"One path" if lanes==1 else "Two paths",ha="center",weight="bold",color=INK,fontsize=10)
        sketch.text(center,-.49,"Tip detaches" if lanes==1 else "Tip stays attached",ha="center",color=color,fontsize=9)
        ax.plot(100*p,100*probability,color=color,lw=2)
    sketch.set(xlim=(-1.1,3.55),ylim=(-.65,2.02),aspect="equal")
    sketch.axis("off")
    ax.text(13.2,32.0,"One path",color=RUST,fontsize=9)
    ax.text(14.3,3.2,"Two paths",color=GREEN,fontsize=9)
    ax.set(xlim=(0,20),ylim=(0,40),xticks=[0,5,10,15,20],yticks=[0,10,20,30,40],
           xlabel="Loss probability per intervening cell (%)",ylabel="Chance the tip detaches (%)")
    finish(ax)
    fig.text(.03,.92,"A    One cell is lost",fontsize=11,weight="bold",color=INK)
    fig.text(.565,.92,"B    Risk across possible losses",fontsize=11,weight="bold",color=INK)
    plotting.save_figure(fig,HERE/"illustrations/feedback_path_response",dpi=200,transparent=False)


def cohort(onset_values):
    actors = ("symbolic", "reference")
    result = {a: json.loads((OUT/f"{a}.json").read_text()) for a in actors}
    fig, ax = plt.subplots(figsize=(8.4,4.5))
    fig.subplots_adjust(left=.51,right=.97,bottom=.19,top=.88)
    ax.axvline(0,color="#82978b",lw=.8,zorder=-1)
    n = len(START)
    for i, arm in enumerate(START):
        for actor, color, marker, offset in (("symbolic","#4d536c","o",.14),("reference",GREEN,"s",-.14)):
            delta, lo, hi = np.array(result[actor]["summaries"][arm]["tall"]["delta"])*100
            y = n-i-1+offset
            ax.hlines(y,lo,hi,color=color,lw=1.3)
            ax.plot(delta,y,marker=marker,c=color,ls="none",ms=4.4)
    ax.set_yticks(range(n),[LABELS[k] for k in reversed(START)])
    ax.set(xlabel="Change in time with a tall attached bud (percentage points)",ylim=(-.6,n-.4))
    finish(ax)
    fig.text(.51,.942,"●  Symbolic",color="#4d536c",fontsize=10)
    fig.text(.68,.942,"■  Learned",color=GREEN,fontsize=10)
    plotting.save_figure(fig,HERE/"illustrations/feedback_rollout_effects",dpi=190,transparent=False)
    compact={actor:{arm:info["tall"] for arm,info in result[actor]["summaries"].items()} for actor in actors}
    candidate=json.loads((OUT/"mixture.json").read_text())
    compact["mixture"]={}
    for arm in ("no_short","no_broad","published","regulated_mean","reference"):
        if arm=="regulated_mean":
            delta=candidate["contrasts"]["regulated_mean_minus_regulated"]["tall"]
        else:
            mean,lo,hi=candidate["contrasts"][f"regulated_minus_{arm}"]["tall"]
            delta=[-mean,-hi,-lo]
        compact["mixture"][arm]=dict(intact=candidate["summary"]["regulated"]["tall"],
                                     changed=candidate["summary"][arm]["tall"],delta=delta)
    matched = json.loads((OUT/"matched-context.json").read_text())
    transplant = json.loads((OUT/"source-transplant.json").read_text())["summary"]["tall"]
    def triplet(summary):
        return [summary["mean"], *summary["ci95"]]

    for body, other in (("reference","regulated"), ("regulated","reference")):
        summaries = matched["summary"][body]
        compact["matched_"+body] = {
            arm: dict(intact=summaries["native"]["tall"]["value"],
                      changed=row["tall"]["value"], delta=row["tall"]["delta_vs_native"])
            for arm, row in summaries.items() if arm != "native"
        }
        exchange = {}
        for arm, baseline, contrast in (
            ("swap", "native", f"{body}_body_swap_minus_own_intact"),
            ("zero_broad", "native", f"{body}_body_{body}_source_cut_minus_intact"),
            ("swap_zero", "swap", f"{body}_body_{other}_source_cut_minus_intact"),
        ):
            exchange[arm] = dict(
                intact=triplet(transplant["arms"][f"{body}_{baseline}"]),
                changed=triplet(transplant["arms"][f"{body}_{arm}"]),
                delta=triplet(transplant["contrasts"][contrast]),
            )
        compact["transplant_"+body] = exchange
    (OUT/"cohort.js").write_text("window.budCohort="+json.dumps(compact,separators=(",",":"))+";\n")
    print("Sheet crossovers",onset_values)
    for arm in START:
        print(arm,[(actor,*(round(100*compact[actor][arm][key][0],1)
                           for key in ("intact","changed","delta"))) for actor in actors])


if __name__ == "__main__":
    plotting.apply_style()
    plotting.set_plot_params(font_size=9, tick_label_size=8, dpi=160)
    path_response()
    cohort(onset())
