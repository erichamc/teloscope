# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Synchronized oscillation: the complete cell rule, evidence for each interaction, and its dynamics.

The symbolic policy is refinements/aligned_synchronized_oscillation.py (record: refinements/aligned_synchronized_oscillation.md).
Data: pages/data/105.json and 105_worlds.csv, written by pages/analysis/model_synchronized_oscillation.py from replays made with
pages/tools/sim.py and pages/analysis/study_synchronized_oscillation.py, and from phase transplants made with
pages/analysis/run_105.py. Phase recovery over time (last panel): audit resolution/105.

    python pages/tools/sim.py 105 --study pages/analysis/study_synchronized_oscillation.py --probe --out <raw>
    python pages/tools/sim.py 105 --study pages/analysis/study_synchronized_oscillation.py --arm neural symbolic \
        --conditions native hold_D_at_A hold_A_at_D_synthesis hold_D_at_D_synthesis hold_A_at_D_release \
        hold_A_at_D_uptake uptake_x0 uptake_x0.02 uptake_x0.05 uptake_x0.1 uptake_x0.25 uptake_x0.5 \
        uptake_x0.75 uptake_x1.25 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 105 --study pages/analysis/study_synchronized_oscillation.py --arm neural \
        --conditions only_A_and_D --seeds $(seq 67201 67212) --out <raw>
    python pages/analysis/run_105.py --seeds $(seq 33321 33332) --out <raw>
    python pages/analysis/run_105.py --seeds $(seq 33321 33332) --wall --out <raw>
    python pages/analysis/model_synchronized_oscillation.py

with <raw> = analysis_outputs/survey_mechanism_pages/105 in the BioMARL checkout.
"""
import numpy as np

import mechanism_grid as g
from common import GUIDE, MUTED, NEURAL, SYMBOLIC, paired_stats, read
from pages import kit

CASE = "105"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "D above about 1.4 switches A synthesis off",
    2: "A raises D synthesis and opens D release",
    3: "D lowers D synthesis",
    4: "A closes D uptake",
    5: "Once A has fallen, uptake clears D and synthesis restarts",
    6: "D spreads across the sheet and sets a common phase",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 228), x=63, y=235, w=468, h=124, zoom=1.3)
# Two rows of evidence. A column holds one interaction: the response of the action above, the cut below.
EVIDENCE = dict(band=(379, 200), w=52, h=42, x=[63, 151, 239, 327, 415, 503],
                rows=[dict(letters=375, top=417, foot=477.5), dict(letters=492.5, top=518, foot=578.5)])
DYNAMICS = dict(letters=599.5, band=(603.5, 112), top=642.5, h=48, foot=709, w=[42, 58, 58, 58, 58],
                x=[63, 181, 281, 381, 483])
KEY, NOTES = 730, 745


def rule(ax):
    """Three scenes: the pulse, its reset, and sharing of D across the sheet."""
    # 1. D low. The cell makes A. A raises D synthesis and release and closes D uptake. D lowers D synthesis.
    g.words(ax, 62, 6, "D low: pulse", color=g.MUTED)
    g.cell(ax, 20, 49, 7)
    g.arrow(ax, (28.5, 49), (50.5, 49)); g.verb(ax, 39.5, 44, "Make A")
    g.halo(ax, 62, 49, 7.5, "A"); g.cloud(ax, 62, 49, "A", label=None)
    g.words(ax, 71.5, 49, "A,\nlocal", align="left")
    g.halo(ax, 106, 49, 11, "D"); g.cloud(ax, 106, 49, "D", label=None)
    g.words(ax, 106, 64.5, "D, broad")
    g.arrow(ax, (24, 41), (98, 41.5), rad=-.42); g.verb(ax, 36, 20.5, "Make and\nrelease D")
    g.arrow(ax, (98, 57), (24, 57.5), rad=-.42); g.verb(ax, 39, 78.5, "Take up D")
    g.arrow(ax, (62, 39.5), (62, 28.5), g.COLOR["A"]); numeral(ax, 68, 34, 2)
    g.bar(ax, (62, 58.5), (62, 69.3), g.COLOR["A"]); numeral(ax, 68, 64, 4)
    g.bar(ax, (103, 37.5), (87.5, 28.6), g.COLOR["D"], rad=.3); numeral(ax, 100, 26.5, 3)
    g.words(ax, 62, 90.5, "A raises D and blocks its uptake. D limits itself", size=g.CAPTION)

    # Between the scenes: D rises during the pulse and falls during the reset.
    g.arrow(ax, (127, 39), (147, 39), dashed=True, lw=.6); g.words(ax, 137, 33.5, "D rises", color=g.MUTED)
    g.arrow(ax, (147, 60), (127, 60), dashed=True, lw=.6); g.words(ax, 137, 66, "D falls", color=g.MUTED)

    # 2. D high. D stops A synthesis. With A gone, the cell takes D up again.
    g.words(ax, 205, 6, "D high: reset", color=g.MUTED)
    g.cell(ax, 168, 57, 7)
    g.arrow(ax, (176.5, 57), (212, 57)); g.verb(ax, 194, 62.5, "Make A")
    g.token(ax, 220, 57, "A", 3.3); g.words(ax, 226, 57, "A", align="left")
    g.halo(ax, 205, 26, 11, "D"); g.cloud(ax, 205, 26, "D", label="right")
    g.bar(ax, (202, 37.5), (198.5, 53.6), g.COLOR["D"]); numeral(ax, 207, 45.5, 1)
    g.arrow(ax, (193.5, 26), (171, 48.5), rad=.25); g.verb(ax, 163, 29, "Take up D"); numeral(ax, 187.5, 40, 5)
    g.words(ax, 205, 90.5, "D stops A. Uptake then clears D", size=g.CAPTION)

    # 3. A stays at its source and D covers the sheet, so neighbors switch together.
    g.words(ax, 305, 6, "Across the sheet", color=g.MUTED)
    g.halo(ax, 305, 49, 36, "D")
    for x in (279, 305, 331):
        g.halo(ax, x, 49, 6.6, "A")
        g.cell(ax, x, 49, 4.2, lw=.5)
    g.words(ax, 305, 25, "D reaches every cell"); numeral(ax, 305, 70, 6)
    g.words(ax, 305, 60.5, "A stays at its source", color=g.MUTED)
    g.words(ax, 305, 90.5, "Shared D aligns neighbors", size=g.CAPTION)


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def build(number):
    data = read(kit.DATA/"105.json")
    worlds = data["worlds"]
    mean = lambda arm, condition, quantity: float(np.nanmean(worlds[f"{arm}/{condition}"][quantity]))
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Cells in a fixed sheet must\nrelease A together, with a\nnew pulse about every 12 h.", color=kit.INK)
    page.note(kit.LEFT, 128, "Red glow, extracellular A.\nBoth rows start from the\nsame world. Each sheet\n"
              "settles into its own phase,\nso the rows need not be\nin step.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-N. Evidence for each numbered interaction: responses above, cuts below ---------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction: how the action responds (above) and what hiding the input does to the sheet (below)")
    dose = data["dose"]

    def panel(row, i, heading, n, xlabel, ylabel):
        r = e["rows"][row]
        page.letter(e["x"][i] - 30, r["letters"])
        return page.axes(e["x"][i], r["top"], e["w"], e["h"], heading, n, r["foot"], xlabel, ylabel)

    def response(i, heading, n, by, name, xlabel, ylabel, **limits):
        ax = panel(0, i, heading, n, xlabel, ylabel)
        kit.response(ax, dose[by], {"symbolic": dose[f"symbolic_{name}"], "neural": dose[f"neural_{name}"]})
        ax.set(**limits)

    def cut(row, i, heading, n, condition, xlabel, labels=("Seen", "Hidden"), quantity="amplitude",
            ylabel="Pulse size (A per h)", **limits):
        ax = panel(row, i, heading, n, xlabel, ylabel)
        kit.paired(ax, {arm: np.column_stack([worlds[f"{arm}/native"][quantity], worlds[f"{arm}/{condition}"][quantity]])
                        for arm in ("neural", "symbolic")}, list(labels))
        ax.set(**(limits or dict(ylim=(0, 1.04), yticks=[0, 1])))

    a_axis, d_axis = dict(xlim=(0, 6), xticks=[0, 3, 6]), dict(xlim=(.9, 2), xticks=[1, 1.5, 2])
    response(0, "D stops\nA synthesis", 1, "D", "synthesis_A_by_D", "Sensed D", "A synthesis rate",
             **d_axis, ylim=(-.04, 1.04), yticks=[0, 1])
    response(1, "A raises\nD synthesis", 2, "A", "synthesis_D_by_A", "Sensed A", "D synthesis rate",
             **a_axis, ylim=(-.015, .4), yticks=[0, .2, .4])
    response(2, "A opens\nD release", 2, "A", "release_D_by_A", "Sensed A", "D release rate",
             **a_axis, ylim=(-.03, .8), yticks=[0, .4, .8])
    response(3, "D lowers\nD synthesis", 3, "D", "synthesis_D_by_D", "Sensed D", "D synthesis rate",
             **d_axis, ylim=(-.015, .4), yticks=[0, .2, .4])
    response(4, "A closes\nD uptake", 4, "A", "uptake_D_by_A", "Sensed A", "D uptake rate",
             **a_axis, ylim=(-.03, .8), yticks=[0, .4, .8])
    cut(0, 5, "Without uptake\npulses shrink", 5, "uptake_x0", "D uptake", ("Intact", "Off"))

    cut(1, 0, "A synthesis blind\nto D: pulses stop", 1, "hold_D_at_A", "D at A synthesis")
    cut(1, 1, "D synthesis blind\nto A: pulses stop", 2, "hold_A_at_D_synthesis", "A at D synthesis")
    cut(1, 2, "D release blind to A:\nonly neural shrinks", 2, "hold_A_at_D_release", "A at D release")
    cut(1, 3, "D synthesis blind\nto D: cycle slows", 3, "hold_D_at_D_synthesis", "D at D synthesis",
        quantity="period", ylabel="Period (h)", ylim=(11, 15.3), yticks=[12, 14])
    cut(1, 4, "D uptake blind\nto A: pulses shrink", 4, "hold_A_at_D_uptake", "A at D uptake")
    ax = panel(1, 5, "Shared D pulls\nhalves into phase", 6, "D across the midline", "Lag 60–72 h later (h)")
    late = lambda arm: np.column_stack([np.array(data["transplant"][arm][seam])[:, 5] for seam in ("blocked", "shared")])
    kit.paired(ax, {"neural": late("neural"), "symbolic": late("symbolic")}, ["Blocked", "Shared"])
    ax.set(ylim=(0, 5), yticks=[0, 2, 4])

    # O-S. From the rule to the rhythm --------------------------------------------------------------
    d = DYNAMICS
    page.band(*d["band"], "What the rule predicts for the sheet, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"][i], d["h"], heading, None, d["foot"], xlabel, ylabel)

    medium = data["medium"]
    ax = plot(0, "Where released ligand\nis sensed (computed)", "Hours since release", "Level per unit released")
    hours = np.arange(1, 7)
    own_a, all_a = np.array(medium["own_A"][:6]), np.array(medium["all_A"][:6])
    curves = [("A, own cell", own_a, "A", "-", .30), ("A, other cells", all_a - own_a, "A", (0, (1, 1.4)), .135),
              ("D, own footprint", np.array(medium["own_D"][:6]), "D", "-", .058),
              ("D, whole sheet", medium["density"]*np.exp(-.02*hours), "D", (0, (1, 1.4)), .92)]
    for name, values, ligand, dash, height in curves:
        ax.plot(hours, values, color=g.COLOR[ligand], lw=.9, ls=dash)
        ax.text(6.25, height, name, color=g.COLOR[ligand], fontsize=5, va="center", clip_on=False)
    ax.set(xlim=(1, 6), xticks=[1, 6], yscale="log", ylim=(.02, 4), yticks=[.1, 1], yticklabels=["0.1", "1"])
    ax.minorticks_off()

    cycle = data["cycle"]
    ax = plot(1, "One cycle in the\nA–D plane", "Sensed A", "Sensed D")
    for arm in ("neural", "symbolic"):
        ax.plot(cycle[f"{arm}_A"][:14], cycle[f"{arm}_D"][:14], **kit.STYLE[arm])
    ax.plot(cycle["model_A"][:14], cycle["model_D"][:14], **kit.STYLE["theory"])
    ax.axhline(1.42, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(0, 6.9), xticks=[0, 3, 6], ylim=(.9, 2.1), yticks=[1, 1.5, 2])
    # The legs of the cycle, by the interaction that drives each.
    g.diagram.dart_patch(ax, (3.7, .975), (5.2, .975), head=2.7, lw=.5, color=kit.INK)
    for n, x, y in ((2, 6.45, 1.45), (3, 6.3, 1.9), (1, 3.6, 2.0), (5, .85, 1.62), (4, 2.5, .975)):
        ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", zorder=7,
                bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=kit.INK, lw=.4))

    def aligned(series):
        """24 h starting at the first trough, so the three time courses can be compared."""
        series = np.asarray(series)
        start = int(np.argmin(series[:13]))
        return series[start:start + 25]

    ax = plot(2, "Released A\nover two cycles", "Time (h)", "A release (per h)")
    for arm in ("neural", "symbolic"):
        ax.plot(aligned(cycle[f"{arm}_efflux_A"]), **kit.STYLE[arm])
    ax.plot(aligned(cycle["model_efflux_A"]), **kit.STYLE["theory"])
    ax.set(xlim=(0, 24), xticks=[0, 12, 24], ylim=(0, 1.04), yticks=[0, 1])

    ax = plot(3, "Period against\nuptake strength", "D uptake (× native)", "Period (h)")
    scan = data["uptake_scan"]
    ax.plot(scan["scale"], scan["model_period"], **kit.STYLE["theory"])
    scales = [0, .02, .05, .1, .25, .5, .75, 1, 1.25]
    for arm in ("neural", "symbolic"):
        values = np.column_stack([worlds[f"{arm}/" + ("native" if s == 1 else f"uptake_x{s:g}")]["period"] for s in scales])
        mid, low, high = paired_stats(values)
        style = kit.POINTS[arm]
        ax.errorbar(scales, mid, yerr=[mid - low, high - mid], fmt=style["marker"], color=style["color"],
                    ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)
    ax.set(xlim=(-.05, 1.3), xticks=[0, .5, 1], ylim=(11, 18.5), yticks=[12, 15, 18])

    phase = data["phase"]
    ax = plot(4, "Recovery of a\n4 h phase difference", "Time (h)", "Lag between halves (h)")
    for name, fill in (("open", NEURAL), ("blocked", "white")):
        ax.plot(phase["elapsed"], phase[f"model_{name}"], **kit.STYLE["theory"])
        rows = [r for r in phase["neural"] if r["seam"] == ("open" if name == "open" else "Dwall")]
        ax.plot([r["elapsed_h"] for r in rows], [r["observed_h"] for r in rows], marker="o", ms=2.8, ls="none",
                mfc=fill, mec=NEURAL, mew=.7)
    ax.set(xlim=(-4, 124), xticks=[0, 60, 120], ylim=(0, 5.4), yticks=[0, 2, 4])
    ax.text(60, 4.85, "D blocked", fontsize=5, ha="center", color=MUTED)
    ax.text(4, .55, "D shared", fontsize=5, ha="left", color=MUTED)

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    period = np.mean(data["model"]["period"])
    page.legend((
        "C–G: mean action over 2,000 recorded cell states with one sensed level replaced. The constants of the symbolic rule were fitted to "
        "these responses of the neural policy. H–M: 12 matched worlds, grey lines join a world, bars are 95% intervals. Hidden: that one action reads "
        "the median level (A 3.76, D 1.42) and every other action reads the real one. Pulse size is the 5th–95th percentile range of "
        "sheet-mean A release after hour 72. K: the symbolic sheet keeps its pulses because its D synthesis still follows A. "
        "N: the halves were set 4 h apart and their lag was measured 60–72 h later, with D reflected at the midline or free to cross, 12 worlds.\n"
        "O: level a cell senses per unit of ligand released earlier by itself or by the other cells, from diffusion and decay on the grid. "
        "D, own footprint: the part of the sheet level that comes from the cell's own release. P–S: the reduced model is a population "
        f"of cells that follow the symbolic rule, read their own A and share D. It is not fitted to either sheet. Its period is {period:.1f} h "
        f"(neural {mean('neural', 'native', 'period'):.1f} h, symbolic {mean('symbolic', 'native', 'period'):.1f} h). "
        "P: grey line, the D level at which A synthesis switches. The cycle runs in the direction of the arrow. Numerals mark where each interaction acts. "
        "The legs take about 4 h (A rises until D is released), 2 h (D rises to the switch), 4.5 h (A falls) and 2 h (uptake clears D), which sets the period. "
        "R: uptake command multiplied by the factor shown. S: the lag of N followed over time. Open circles, D blocked. Filled, D shared. Twelve neural worlds per point. "
        f"With every input except the levels of A and D hidden, the neural sheet keeps its rhythm (period {mean('neural', 'only_A_and_D', 'period'):.1f} h, "
        f"pulse size {mean('neural', 'only_A_and_D', 'amplitude'):.2f})."), width=kit.RIGHT - kit.LEFT)
    return page
