# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Fig. S_survey_mechanisms: the score overview, one or two sheets per task, and the literature table.

Each task's sheets come from build(number) in pages/task_NNN.py (see pages/README.md). They read
pages/data and the archived guide and audit files, so this build runs no simulation.
"""
import argparse
import importlib
import json
import os
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import t

from biomarl.viz import plotting
from atlas import ENDPOINTS, FAMILY, task_slug
from comparisons import PRECEDENTS, RELATED
from refined_replays import LAWS, fingerprint
import mechanism_grid
import filmstrips
from pages import kit

from common import *  # paths, palette and page furniture


def verified_scores(refined):
    summary = read(GUIDE / "current_figures/summary.json")
    rollout_runs = read(HERE.parent / "survey_trajectory_grid/selection.json")["runs"]
    worlds = pd.read_csv(GUIDE / "current_figures/matched-worlds.csv", dtype={"case":str})
    rows = []
    cases = {case: summary["cases"][case] for case in ENDPOINTS}   # the guide also holds tasks that are not in the figure
    for case, current in cases.items():
        table = worlds[worlds["case"] == case]
        rollout_ids = [Path(run["remote_artifact_dir"]).name for run in rollout_runs if run["survey"] == case]
        if case in refined:
            replay = refined[case]
            policy, metric = LAWS[case]
            if replay["policy"] != policy or replay["sha256"] != fingerprint(HERE/"refinements"/policy):
                raise ValueError(f"Stale symbolic replay for {case}")
            rerun = pd.DataFrame(replay["worlds"]).set_index("seed")
            assert list(rerun.index) == summary["seeds"]
            example = replay["example"]
            assert example["metric"] == metric and example["seed"] == summary["seeds"][0] and len(example["hourly"]) == replay.get("horizon", 256 if case in ("003","020","102") else 192)
            assert set(rerun.columns) == {"score", *current["arms"]["checkpoint"]["endpoints"]}
            current["policy_sha256"] = replay["sha256"]
        for measure, group in table.groupby("outcome", sort=False):
            data = group.pivot(index="world", columns="controller", values="value")
            assert list(data.index) == summary["seeds"] and data.shape == (24, 4) and data.notna().all().all()
            score = measure == "Task score"
            for arm, info in current["arms"].items():
                expected = info["score"] if score else info["endpoints"][measure]
                np.testing.assert_allclose(data[arm].mean(), expected, atol=1e-9)
            effect = current["effects"]["updated_minus_checkpoint"]
            expected = effect["score"] if score else effect["endpoints"][measure]
            mean, lo, hi = paired_stats(data.updated-data.checkpoint)
            np.testing.assert_allclose([mean,lo,hi], [expected[k] for k in ("mean","lo","hi")], atol=1e-9)
            if case in refined:
                values = rerun["score" if score else measure]
                data["updated"] = values
                mean, lo, hi = paired_stats(values - data.checkpoint)
                expected.update(mean=mean, lo=lo, hi=hi)
                dest = current["arms"]["updated"]
                if score:
                    dest["score"] = values.mean()
                else:
                    dest["endpoints"][measure] = values.mean()
            if score:
                # Express both paired score differences on the neural policy's own scale.
                scale = 100/data.checkpoint.mean()
                current["relative"] = {arm: dict(zip(("mean","lo","hi"), paired_stats(scale*(data[arm]-data.checkpoint))))
                                       for arm in ("literature","updated")}
            rows.append(dict(case=case, outcome=measure, worlds=len(data), neural=data.checkpoint.mean(),
                             symbolic=data.updated.mean(), literature=data.literature.mean(),
                             symbolic_minus_neural=mean, ci_low=lo, ci_high=hi,
                             checkpoint=current["checkpoint"], training_seed=current["training_seed"],
                             in_trajectory_grid=current["checkpoint"] in rollout_ids, symbolic_sha256=current["policy_sha256"]))
    return cases, pd.DataFrame(rows)


def overview(summary):
    fig = sheet(1, f"Reconstructing collective behavior across {len(summary)} tasks",
                "The trained neural policy and its symbolic reconstruction start from the same 24 worlds in each task.")
    arms = [("checkpoint","Neural",NEURAL,"o"),("updated","Symbolic",SYMBOLIC,"s")]
    columns = [.283,.353]
    panel(fig,.055,.839,"A","Task score")
    panel(fig,.395,.839,"B","Relative score")
    panel(fig,.625,.839,"C","Tissue behavior")
    label(fig,.055,.791,"Task",8.6)
    for x, arm in zip(columns, arms):
        label(fig,x,.791,arm[1],8.1,ha="right",color=arm[2])
    label(fig,.617,.791,"Measurement",8.3)
    for x, role in zip([.880,.960], ROLES):
        label(fig,x,.791,role[1],8.1,ha="right",color=role[2])
    rule(fig,.768)
    n=len(summary)
    start, step=.751,.5358/n               # the rows fill the space between the two rules
    top, bottom=start+step/2,start-step*(n-.5)
    ax=axis(fig,[.385,bottom,.200,top-bottom])
    ax.axvline(0,color=GREY,lw=.8,ls="--")
    ax.set(ylim=(n-.5,-.5),xlim=(-50,50),yticks=[],xticks=[-40,-20,0,20,40])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference from neural score (%)",fontsize=8)
    ax.tick_params(labelsize=7.5)
    for i,(case,(name,metric,index)) in enumerate(ENDPOINTS.items()):
        c=summary[case]
        y=start-i*step+.0064
        fig.add_artist(Rectangle((.045,y-.0165),.0035,.0195,transform=fig.transFigure,
                                 facecolor=FAMILY[case]["color"],edgecolor="none"))
        label(fig,.055,y,name,7.3)
        for (role,_,color,_),x in zip(arms,columns):
            label(fig,x,y,f"{c['arms'][role]['score']:.3f}",8.2,ha="right",color=color)
        e=c["relative"]["updated"]
        assert -50 < e["lo"] and e["hi"] < 50, f"The symbolic interval of task {case} leaves panel B"
        ax.plot([e["lo"],e["hi"]],[i,i],color=SYMBOLIC,lw=1.05)
        ax.plot(e["mean"],i,"s",ms=3.6,color=SYMBOLIC,mew=.9)
        k=list(c["arms"]["checkpoint"]["endpoints"])[index]
        label(fig,.617,y,metric,7.6)
        v=[c["arms"][role]["endpoints"][k] for role in ("checkpoint","updated")]
        for x,value,role in zip([.880,.960],v,ROLES):
            label(fig,x,y,f"{value:.2f}",8.2,ha="right",color=role[2])
    intervals = [c["effects"]["updated_minus_checkpoint"]["score"] for c in summary.values()]
    below = sum(e["hi"] < 0 for e in intervals)
    above = sum(e["lo"] > 0 for e in intervals)
    crossing = len(intervals) - below - above
    share = [100*c["arms"]["updated"]["score"]/c["arms"]["checkpoint"]["score"] for c in summary.values()]
    rule(fig,.158)
    label(fig,.055,.139,"Symbolic rules recover most of the neural score",10.5,weight="bold")
    label(fig,.055,.113,f"The symbolic policies reach a median of {np.median(share):.0f}% of the neural score (range {min(share):.0f}% to {max(share):.0f}%). By the paired 95% intervals, the symbolic\n"
          f"score is lower than neural in {below} tasks and higher in {above}. In the other {crossing}, the interval includes zero. Similar scores can accompany\n"
          "different tissue behavior. In noisy migration the symbolic tissue spends longer near the source at an equal score.",9.2)
    label(fig,.055,.050,"Intervals are pointwise paired t intervals across 24 starting worlds for one trained policy per task, divided by that task’s mean neural score.\n"
          "Tasks are grouped by the task families of the main figure, which the colored bars mark.",8.1,color=MUTED)
    return fig


def recovery():
    """Rebuild each of the eight aligned curves from the archived hourly measurements."""
    records = pd.read_csv(GUIDE / "clearance_aligned_effector.csv")
    excess = records.mean_effector - records.pretarget_mean
    traces = records.assign(excess=excess).pivot(index="seed", columns="hour_after_clearance", values="excess")
    assert traces.shape == (8, 33) and list(traces.columns) == list(range(33))
    assert np.isfinite(traces.to_numpy()).all()
    return traces.to_numpy(), records


def wrapped(fig, x, y, words, width, size=7.2, **kwargs):
    """Left-aligned text from the top at (x, y), wrapped to width (figure fraction). Returns the number of lines."""
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, "", fontsize=size)
    lines, line = [], ""
    words = re.sub(r"(\d) (h|cells)\b", "\\1\u00a0\\2", words)   # keep a number with its unit
    for word in words.split(" "):
        trial = (line + " " + word).strip()
        probe.set_text(trial)
        if line and probe.get_window_extent(renderer).width/fig.bbox.width > width:
            lines.append(line)
            line = word
        else:
            line = trial
    probe.remove()
    lines.append(line)
    label(fig, x, y, "\n".join(lines), size, linespacing=1.18, **kwargs)
    return len(lines)


def cited(fig, x, y, statement, sources, width, line, size, minor, indent=.008, gap=.005):
    """One published principle from the top at (x, y), with its linked citations after it, or on the next
    line when they do not fit. Lines after the first are indented. Returns the height used (figure fraction)."""
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, "")

    def extent(words, size):
        probe.set_text(words)
        probe.set_fontsize(size)
        return probe.get_window_extent(renderer).width/fig.bbox.width

    lines, current = [], ""
    for word in statement.split(" "):
        trial = (current + " " + word).strip()
        if current and extent(trial, size) > width - (indent if lines else 0):
            lines.append(current)
            current = word
        else:
            current = trial
    lines.append(current)
    for k, words in enumerate(lines):
        label(fig, x + (indent if k else 0), y - k*line, words, size)
    row = len(lines) - 1
    at = x + (indent if row else 0) + extent(lines[-1], size) + gap
    for k, (cite, url) in enumerate(sources):                    # each citation carries its own link
        words = cite + (";" if k < len(sources) - 1 else "")
        if at + extent(words, minor) > x + width:
            row += 1
            at = x + indent
        label(fig, at, y - row*line - (size - minor)*.001, words, minor, color=MUTED, url=url)
        at += extent(words, minor) + .0045
    probe.remove()
    return (row + 1)*line


def literature_page(number):
    fig=sheet(number,"Published principles and what the learned circuits add",
              "Published principles related to each learned circuit, and the design principle it suggests (evidence in grey).")
    columns=((.055,.105,"Task"),(.165,.395,"Published principles"),(.575,.375,"Design principle suggested"))
    for x,_,title in columns:
        label(fig,x,.893,title,8.6,weight="bold")
    rule(fig,.875)
    size,minor=7.0,6.3
    y,line,small,gap=.866,size*.001414,minor*.001414,.0048     # line pitches of the two type sizes, and the space between rows
    for case in ENDPOINTS:
        motif,cites,_,principle,evidence=PRECEDENTS[case]    # the added interaction is recorded but not printed
        name=wrapped(fig,columns[0][0],y,ENDPOINTS[case][0],columns[0][1],size)
        used=0
        for statement,sources in ((motif,cites),)+RELATED[case]:   # the literature design's principle comes first
            used+=cited(fig,columns[1][0],y-used,statement,sources,columns[1][1],line,size,minor)
        lead=wrapped(fig,columns[2][0],y,principle,columns[2][1],size)
        support=wrapped(fig,columns[2][0],y-lead*line,evidence,columns[2][1],minor,color=MUTED)
        y-=max(name*line,used,lead*line+support*small)+gap
    rule(fig,y+.002)
    assert y > .078, f"The table of published principles runs off the page ({y:.3f})"
    label(fig,.055,y-.012,"The first principle listed for a task is the one its literature design implements. The others are the closest published relatives of the learned\n"
          "circuit, each matching the tissue behavior or one local interaction. Each design principle rests on an interaction that is in the final symbolic rule,\n"
          "was shown by the trained neural policy, and is absent from the literature design. Evidence was measured on the neural policy, in closed loop on\n"
          "matched worlds, by hiding the named input from the named decision or holding the named action. Worlds and intervals are on each task page.\n"
          "Each design principle interprets one trained policy.",7.2)
    return fig


def sheet_style():
    """Type and strokes of the overview and literature sheets."""
    plotting.apply_style(base_font_size=9)
    plotting.set_plot_params(font_size=8.5,major_tick_length=3,dpi=160)
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Helvetica","Arial","DejaVu Sans"],
                         "mathtext.fontset":"custom","mathtext.rm":"Helvetica","mathtext.it":"Helvetica:italic",
                         "savefig.bbox":None,"axes.grid":False,"axes.linewidth":.95,
                         "text.color":INK,"axes.labelcolor":INK})


def task_module(case):
    """The page module of a task: cell rule, evidence for each interaction and predicted dynamics."""
    return importlib.import_module(f"pages.task_{task_slug(case)}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--pages",type=int,nargs="*",help="render only these pages as PNG, for layout checks")
    parser.add_argument("--tasks",nargs="*",help="render only these tasks' pages as PNG, for layout checks")
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    sheet_style()
    refined = read(HERE/"refined_replays.json")
    assert set(refined) == set(LAWS)
    summary,stats=verified_scores(refined)
    stats.to_csv(out/"matched_comparisons.csv",index=False)
    traces,records=recovery()
    records.to_csv(out/"clearance_aligned_effector.csv",index=False)
    assert list(summary)==list(ENDPOINTS) and all(task_module(case) for case in summary)
    film_records = read(filmstrips.ASSETS/"manifest.json")
    assert set(summary) <= set(film_records) == set(filmstrips.HOURS)

    legends = {}                      # the legend text of each task's sheets, which the pages do not print

    def task(case, number):
        """The sheets of one task, beginning at this page number."""
        kit.setup()
        built = kit.sheets(task_module(case), number)
        legends[case] = [page.legends for page in built]
        for page in built:
            found = page.problems()
            if found:
                raise ValueError(f"Task {case}:\n" + "\n".join(found))
        return [page.fig for page in built]

    # Each entry builds the figures of one section, given its first page number.
    sections = [("overview", lambda n: [overview(summary)])]
    for case in ENDPOINTS:
        record = film_records[case]
        assert record["checkpoint"] == summary[case]["checkpoint"]
        assert record["policy_sha256"] == summary[case]["policy_sha256"]
        sections.append((case, lambda n, c=case: task(c, n)))
    sections.append(("literature", lambda n: [literature_page(n)]))
    preview = args.pages or args.tasks
    if not preview:
        for stale in out.glob("survey_mechanisms_??.png"):
            stale.unlink()
    number, index = 1, {}
    pdf = None if preview else PdfPages(out/"survey_mechanisms.pdf",metadata={"Title":"Mechanisms across the Teloscope task survey"})
    for name, build in sections:
        if args.tasks and name not in args.tasks:
            continue
        sheet_style()
        figs = build(number)
        index[name] = list(range(number, number + len(figs)))
        for fig in figs:
            if pdf:
                pdf.savefig(fig, dpi=400)
            if not args.pages or number in args.pages:
                plotting.save_figure(fig,out/f"survey_mechanisms_{number:02}",formats=("png",),
                                     dpi=200 if preview else 280,transparent=False)
            plt.close(fig)
            number += 1
    if pdf:
        pdf.close()
        (out/"page_index.json").write_text(json.dumps(index,indent=1)+"\n")
        text = ["# Legend text of the task pages", "",
                "Written by generate.py from the `page.legend(...)` text of each page module, where the numbers are filled",
                "from the page data. The pages do not print this text. It gives what each panel measured, in how many",
                "worlds, and what each interval is. The legend shared by all task pages is in [pages/LEGEND.md](pages/LEGEND.md).", ""]
        for case, sheets in legends.items():
            for number, paragraphs in zip(index[case], sheets):
                text += [f"## {ENDPOINTS[case][0]} (page {number})", ""]
                for block in paragraphs:
                    text += [line + "\n" for line in block.split("\n")]
        (out/"task_legends.md").write_text("\n".join(text))


if __name__=="__main__":
    main()
