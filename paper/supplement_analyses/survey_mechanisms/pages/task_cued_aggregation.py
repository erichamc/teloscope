# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cued aggregation: the complete cell rule, evidence for each interaction, and what it implies for the tissue.

The symbolic policy is the revised rule refinements/aligned_cued_aggregation.py (record: refinements/aligned_cued_aggregation.md).

Data: pages/data/001.json and 001_worlds.csv, written by pages/analysis/model_cued_aggregation.py from replays made with
pages/tools/sim.py and pages/analysis/study_cued_aggregation.py. From the figure folder, with <raw> =
analysis_outputs/survey_mechanism_pages/001 and S = "--study pages/analysis/study_cued_aggregation.py --arm neural
symbolic --seeds $(seq 67201 67224) --out <raw>":

    python pages/tools/sim.py 001 --study pages/analysis/study_cued_aggregation.py --probe --out <raw>
    python pages/tools/sim.py 001 $S --conditions native hide_C_motor hide_D_motor hide_CD_motor flip_cue_motor \
        C_level_0_motor undamp_D_motor release_C_off release_D_off release_off chem_cue_low no_drift step_cue_motor \
        hide_D_high_motor hide_C_low_motor
    python pages/tools/sim.py 001 $S --conditions square square+hide_C_motor square+hide_D_motor \
        square+hide_CD_motor square+C_level_0_motor square+undamp_D_motor square+chem_cue_low square+chem_cue_high \
        square+speed_x0.25 square+speed_x0.5 square+speed_x0.75 square+no_drift square+hide_D_high_motor \
        square+drift_x0.5 square+drift_x1.5
    python pages/tools/sim.py 001 $S --conditions square+Cgain_x0.1 square+Cgain_x0.25 square+Cgain_x0.5 \
        square+Cgain_x2 square+Cgain_x4 square+Dgain_x0.1 square+Dgain_x0.25 square+Dgain_x0.5 square+Dgain_x2 \
        square+Dgain_x4
    python pages/tools/sim.py 001 $S --conditions level0 level0.1 level0.2 level0.3 level0.4 level0.45 level0.5 \
        level0.55 level0.6 level0.7 level0.8 level0.9 level1
    python pages/tools/sim.py 001 --study pages/analysis/study_cued_aggregation.py --arm neural --seeds $(seq 67201 67224) \
        --out <raw> --conditions square+hide_AB_motor
    python pages/analysis/model_cued_aggregation.py
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "001"
# Interactions numbered in the drawing, in the evidence panels and in the mathematical section.
INTERACTIONS = {
    1: "Every cell releases C (short range) and D (long range)",
    2: "The cue sets the steering: toward C above 0.5, more strongly at a higher cue, and away from D and C below",
    3: "At high cue cells climb the C gradient",
    4: "High local C weakens the climb",
    5: "At low cue cells descend the D gradient and, more weakly, the C gradient",
    6: "A cell that senses little gradient drifts in a fixed direction, and steering replaces the drift",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 226), x=63, y=232, w=468, h=110, zoom=1.3)
EVIDENCE = dict(band=(356, 214), w=44, h=42, x=[63, 151, 239, 327, 415, 503],
                rows=[dict(letters=352, top=396, foot=460.5), dict(letters=479, top=499, foot=563.5)])
PREDICT = dict(letters=588, band=(592, 116), top=632, h=50, foot=702.5,
               x=[63, 146, 268, 352, 436, 514], w=[44, 80, 44, 44, 44, 44])
KEY, NOTES = 722, 735
C_COLOR, D_COLOR = g.COLOR["C"], g.COLOR["D"]


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def cluster(ax, x, y, r=3.2):
    for dx, dy in ((-3.1, -2.7), (3.1, -2.7), (0, 2.8)):
        g.cell(ax, x + dx, y + dy, r, lw=.45)


def rule(ax):
    """Four scenes: release, gathering at high cue, scattering at low cue, and the drift that C from a group stops."""
    # 1. Every cell releases both ligands. C stays near its source and D spreads.
    g.words(ax, 44, 7, "Every cell", color=g.MUTED)
    g.cell(ax, 13, 43, 6)
    g.arrow(ax, (20, 38.5), (35.5, 27)); g.arrow(ax, (20, 47.5), (33, 58))
    g.verb(ax, 19.5, 26, "Release"); numeral(ax, 30, 43, 1)
    g.halo(ax, 43, 22.5, 7.5, "C"); g.cloud(ax, 43, 22.5, "C", label=None)
    g.words(ax, 53, 22.5, "C, short\nrange", align="left")
    g.halo(ax, 46, 62, 14, "D"); g.cloud(ax, 46, 62, "D", label=None)
    g.words(ax, 62.5, 62, "D, long\nrange", align="left")
    g.words(ax, 44, 79.5, "Cells release C and D", size=g.CAPTION)

    # 2. Cue high: a cell on the flank of its neighbors' C moves up it. C where the cell sits weakens the climb.
    g.words(ax, 126, 7, "Cue high", color=g.MUTED); numeral(ax, 144, 7, 2)
    g.halo(ax, 156, 46, 19, "C"); cluster(ax, 156, 46)
    g.cell(ax, 101, 46, 6)
    g.arrow(ax, (108.5, 46), (131, 46)); g.verb(ax, 116.5, 51.8, "Move"); numeral(ax, 128.5, 52.6, 3)
    g.cloud(ax, 119.5, 22.5, "C", label=None); g.words(ax, 111, 22.5, "Local C", align="right")
    g.bar(ax, (119.5, 28.5), (119.5, 43.3), C_COLOR); numeral(ax, 126.5, 35.5, 4)
    g.words(ax, 156, 60.5, "C from\nneighbors", color=g.MUTED)
    g.words(ax, 131, 79.5, "Cells climb C and gather", size=g.CAPTION)

    # 3. Cue low: a cell at the edge of a group moves down D and C.
    g.words(ax, 228, 7, "Cue low", color=g.MUTED); numeral(ax, 245, 7, 2)
    g.halo(ax, 215, 43, 24, "D"); g.halo(ax, 215, 43, 12, "C"); cluster(ax, 211, 43)
    g.cell(ax, 225, 43, 3.2, lw=.45)
    g.arrow(ax, (230.5, 43), (258, 43)); g.verb(ax, 248, 37.2, "Move"); numeral(ax, 248, 50.5, 5)
    g.words(ax, 213, 60, "D and C\nfrom neighbors", color=g.MUTED)
    g.words(ax, 230, 79.5, "Cells descend D and C and scatter", size=g.CAPTION)

    # 4. Any cue: a lone cell drifts in a fixed direction. C from a group stops the drift, so groups stay.
    g.words(ax, 318, 7, "Any cue", color=g.MUTED)
    for x, y in ((292, 22), (312, 30)):
        g.cell(ax, x, y, 3.2, lw=.45)
        g.arrow(ax, (x - 2.8, y + 4.6), (x - 10.5, y + 17.5))
    g.verb(ax, 285, 46.5, "Drift")
    g.halo(ax, 340, 41, 14, "C"); cluster(ax, 340, 41)
    g.bar(ax, (325.5, 41), (310.5, 41), C_COLOR); numeral(ax, 317.5, 35.2, 6)
    g.words(ax, 340, 59.5, "C from\na group", color=g.MUTED)
    g.words(ax, 318, 79.5, "Lone cells drift, groups stay", size=g.CAPTION)


def ligand_curves(ax, x, data, pairs, labels):
    """Neural points and symbolic dashes in each ligand's color. pairs are (ligand, key suffix)."""
    for ligand, key in pairs:
        color = g.COLOR[ligand]
        ax.plot(x, data["symbolic_" + key], **{**kit.STYLE["symbolic"], "color": color})
        ax.plot(x, data["neural_" + key], **{**kit.POINTS["neural"], "color": color, "mfc": color})
    for ligand, tx, ty in labels:
        ax.text(tx, ty, ligand, color=g.COLOR[ligand], fontsize=5, ha="center", va="center")


def complete(values):
    values = np.asarray(values, float)
    return values[np.isfinite(values).all(axis=1)]


def scan(ax, x, summary, names, key, interval=True):
    """A summary quantity of the square-cue runs against a scaled parameter, for the three arms."""
    ax.plot(x, [summary[f"model/{n}"][key] for n in names], **kit.STYLE["theory"])
    for arm in ("symbolic", "neural"):
        y = np.array([summary[f"{arm}/{n}"][key] for n in names])
        style = kit.POINTS[arm]
        if interval:
            low, high = np.array([summary[f"{arm}/{n}"]["interval"][key] for n in names]).T
            ax.errorbar(x, y, yerr=[np.maximum(y - low, 0), np.maximum(high - y, 0)], fmt="none", ecolor=style["color"],
                        lw=.6, capsize=1.2, capthick=.5)
        ax.plot(x, y, **style)


def build(number):
    data = read(kit.DATA/"001.json")
    worlds, probe, square = data["worlds"], data["probe"], data["square"]
    summary = square["summary"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Mobile cells must gather\nwhile an external cue is\nhigh and scatter while\nit is low.", color=kit.INK)
    page.note(kit.LEFT, 135, "The cue is the same everywhere\nand steps every 48 to 80 h.\nHere it is low until 189 h, then\nhigh. Dots are cells. Colors\nshow the cue and ligand fields.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-N. Evidence: a response panel above an intervention panel for each interaction ------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction: the response (top) and a cut in the tissue (bottom)")

    def panel(row, i, heading, n, xlabel, ylabel):
        r = e["rows"][row]
        page.letter(e["x"][i] - 30, r["letters"])
        return page.axes(e["x"][i], r["top"], e["w"], e["h"], heading, n, r["foot"], xlabel, ylabel)

    release = data["release_by_cue"]
    ax = panel(0, 0, "Cells release C\nand D at any cue", 1, "Cue level", "Release (per h)")
    for ligand, ty in (("C", .87), ("D", .1)):
        ax.axhline(data["closed"]["flux"][ligand], **{**kit.STYLE["symbolic"], "color": g.COLOR[ligand]})
        ax.plot(release["cue"], release[ligand], **{**kit.POINTS["neural"], "color": g.COLOR[ligand], "mfc": g.COLOR[ligand]})
        ax.text(.93, ty, ligand, color=g.COLOR[ligand], fontsize=5, ha="center", va="center")
    ax.set(xlim=(-.04, 1.04), xticks=[0, .5, 1], ylim=(0, 1), yticks=[0, .5, 1])

    ax = panel(0, 1, "The cue sets the sign\nand size of steering", 2, "Cue level", "Speed up C (units/h)")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    kit.response(ax, probe["grid_cue"], {"symbolic": probe["symbolic_C_by_cue"], "neural": probe["neural_C_by_cue"]})
    ax.set(xlim=(-.04, 1.04), xticks=[0, .5, 1], ylim=(-.03, .06), yticks=[0, .05])

    ax = panel(0, 2, "At high cue\ncells climb C", 3, "Gradient size", "Speed uphill (units/h)")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ligand_curves(ax, probe["grid_gradient"], probe, (("C", "C_high"), ("D", "D_high")), (("C", .78, .108), ("D", 1.2, .028)))
    ax.set(xlim=(0, 1.55), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(-.09, .13), yticks=[-.1, 0, .1])

    ax = panel(0, 3, "High local C\nweakens the climb", 4, "Local C", "Speed up C (units/h)")
    kit.response(ax, probe["grid_C_wide"], {"symbolic": probe["symbolic_C_by_C_cue1"], "neural": probe["neural_C_by_C_cue1"]})
    ax.set(xlim=(-.15, 4.15), xticks=[0, 2, 4], ylim=(0, .045), yticks=[0, .02, .04])

    ax = panel(0, 4, "At low cue cells\ndescend D and C", 5, "Gradient size", "Speed uphill (units/h)")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ligand_curves(ax, probe["grid_gradient"], probe, (("D", "D_low"), ("C", "C_low")), (("D", .62, -.072), ("C", 1.2, .04)))
    ax.set(xlim=(0, 1.55), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(-.09, .13), yticks=[-.1, 0, .1])

    ax = panel(0, 5, "A steep gradient\nreplaces the drift", 6, "C gradient size", "Drift (units/h)")
    kit.response(ax, probe["grid_gradient"], {arm: np.linalg.norm(probe[f"{arm}_drift_cue1"], axis=1)
                                              for arm in ("symbolic", "neural")})
    ax.set(xlim=(-.05, 1.55), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(0, .12), yticks=[0, .05, .1])

    def pairs(conditions, key="high"):
        if key == "contrast":
            return {arm: complete(np.column_stack([np.subtract(worlds[f"{arm}/{c}"]["high"], worlds[f"{arm}/{c}"]["low"])
                                                    for c in conditions])) for arm in ("neural", "symbolic")}
        return {arm: complete(np.column_stack([worlds[f"{arm}/{c}"][key] for c in conditions]))
                for arm in ("neural", "symbolic")}

    ax = panel(1, 0, "Without C release\nfewer cells gather", 1, "C release", "Neighbors, high cue")
    kit.paired(ax, pairs(["native", "release_C_off"]), ["Intact", "Off"])
    ax.set(ylim=(0, 6.5), yticks=[0, 3, 6])

    ax = panel(1, 1, "Inverting the cue\nreverses the behavior", 2, "Cue read by motor", "Neighbors, high − low")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    kit.paired(ax, pairs(["native", "flip_cue_motor"], "contrast"), ["Real", "Inverted"])
    ax.set(ylim=(-6.5, 6.5), yticks=[-5, 0, 5])

    ax = panel(1, 2, "Hiding the C gradient\nstops gathering", 3, "C gradient at motor", "Neighbors, high cue")
    kit.paired(ax, pairs(["native", "hide_C_motor"]), ["Real", "Hidden"])
    ax.set(ylim=(0, 6.5), yticks=[0, 3, 6])

    ax = panel(1, 3, "Reading no local C\nadds neighbors", 4, "Local C at motor", "Neighbors, high cue")
    kit.paired(ax, pairs(["native", "C_level_0_motor"]), ["Real", "Zero"])
    ax.set(ylim=(0, 6.5), yticks=[0, 3, 6])

    ax = panel(1, 4, "Hiding the D gradient\nslows scattering", 5, "D gradient at motor", "Neighbors after 8 h")
    kit.paired(ax, {arm: np.column_stack([summary[f"{arm}/square"]["after8_worlds"],
                                          summary[f"{arm}/square+hide_D_motor"]["after8_worlds"]])
                    for arm in ("neural", "symbolic")}, ["Real", "Hidden"])
    ax.set(ylim=(0, 4.2), yticks=[0, 2, 4])

    ax = panel(1, 5, "Without drift\nfewer cells gather", 6, "Drift", "Neighbors, high cue")
    kit.paired(ax, pairs(["native", "no_drift"]), ["Intact", "Off"])
    ax.set(ylim=(0, 6.5), yticks=[0, 3, 6])

    # O-T. From the rule to the tissue -----------------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"][i], d["h"], heading, None, d["foot"], xlabel, ylabel)

    drifts = [0., .5, 1., 1.5]
    ax = plot(0, "Neighbors against\ndrift speed", "Drift (× native)", "Neighbors, high cue")
    scan(ax, drifts, summary, ["square+no_drift", "square+drift_x0.5", "square", "square+drift_x1.5"], "high", interval=False)
    ax.set(xlim=(-.15, 1.65), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(0, 6), yticks=[0, 2, 4, 6])

    ax = plot(1, "Gathering and scattering\nunder an imposed cue", "Time (h)", "Neighbors per cell")
    hours = np.arange(256)
    for start in (0, 128):
        ax.axvspan(start, start + 64, color="#f4e3c3", lw=0, zorder=0)
    for arm in ("neural", "symbolic"):
        ax.plot(hours, square["courses"][f"{arm}/square"]["mean"], **kit.STYLE[arm])
    ax.plot(hours, square["courses"]["model/square"]["mean"], **kit.STYLE["theory"])
    ax.text(32, 5.35, "Cue\nhigh", fontsize=5, ha="center", va="center", color=MUTED, linespacing=1.)
    ax.text(96, 5.35, "Cue\nlow", fontsize=5, ha="center", va="center", color=MUTED, linespacing=1.)
    ax.set(xlim=(0, 256), xticks=[0, 64, 128, 192, 256], ylim=(0, 6), yticks=[0, 2, 4, 6])

    levels = data["levels"]
    ax = plot(2, "Gathering needs a\ncue above 0.5", "Constant cue level", "Neighbors per cell")
    ax.plot(levels["cue"], np.mean(levels["model"], axis=1), **kit.STYLE["theory"])
    for arm in ("symbolic", "neural"):
        ax.plot(levels["cue"], np.mean(levels[arm], axis=1), **kit.POINTS[arm])
    ax.set(xlim=(-.04, 1.04), xticks=[0, .5, 1], ylim=(-.2, 6), yticks=[0, 2, 4, 6])

    speeds = [.25, .5, .75, 1.]
    names = [f"square+speed_x{s:g}" if s != 1 else "square" for s in speeds]
    ax = plot(3, "Scatter time against\nmotor speed", "Motor speed (× native)", "Scatter half-time (h)")
    scan(ax, speeds, summary, names, "disperse")
    ax.set(xlim=(.15, 1.08), xticks=[.25, .5, 1], xticklabels=["0.25", "0.5", "1"], ylim=(0, 20), yticks=[0, 10, 20])

    gains = [.1, .25, .5, 1., 2., 4.]
    ax = plot(4, "Scatter time against\nD-gradient gain", "D gain (× native)", "Scatter half-time (h)")
    scan(ax, gains, summary, [f"square+Dgain_x{s:g}" if s != 1 else "square" for s in gains], "disperse")
    ax.set(xscale="log", xlim=(.07, 5.6), xticks=[.1, 1, 4], xticklabels=["0.1", "1", "4"], ylim=(0, 10), yticks=[0, 5, 10])
    ax.minorticks_off()

    ax = plot(5, "Neighbors against\nC-gradient gain", "C gain (× native)", "Neighbors, high cue")
    scan(ax, gains, summary, [f"square+Cgain_x{s:g}" if s != 1 else "square" for s in gains], "high", interval=False)
    ax.set(xscale="log", xlim=(.07, 5.6), xticks=[.1, 1, 4], xticklabels=["0.1", "1", "4"], ylim=(0, 6), yticks=[0, 2, 4, 6])
    ax.minorticks_off()

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    s_ = summary
    high = {arm: float(np.nanmean(worlds[f"{arm}/native"]["high"])) for arm in ("neural", "symbolic")}
    page.legend((
        "Lengths are in world units (a cell is 0.5 across, the world 10). Neighbors are other cells within 0.85, averaged over cells. "
        "The motor is the cell's velocity command. "
        "C–H: mean action on recorded cell states with one input replaced. Points, neural policy. Dashes, symbolic rule. In C, E and G "
        "color names the ligand (green C, ochre D). C: release per cell per hour. D: speed along a C gradient of 0.2. E, G: speed along "
        "an imposed gradient of C or D, on 1,500 high-cue and 1,344 low-cue states. The rule ignores D at high cue. F: speed along a C "
        "gradient of 0.1 at cue 1. H: size of the mean velocity left when a C gradient is imposed in four directions in turn (cue 1, no "
        "D gradient).\n"
        "I–N: 24 matched worlds, grey lines join a world, bars are 95% intervals. I–L and N use each world's own cue schedule and "
        "plateaus at least 24 h old (cue above 0.65 or below 0.35; 20 worlds have a high plateau). M: 8 h after the cue falls in the "
        "protocol of P. L: the motor reads local C as zero. N: the part of the motor command that stays the same when every sensed "
        "direction is reversed is removed.\n"
        "O–T: the reduced model moves 24 point cells by the symbolic rule in the C and D they release. No parameter is fitted. "
        "P: the cue read by every cell is set to 1 (shaded) or 0 for 64 h in turn, mean of 24 worlds. O, T: last 16 h of each high "
        "phase, with the drift (as in N) or the C gradient at the motor scaled. The drift has one direction, shared by all cells. It "
        "carries lone cells past groups, whose C captures them. Q: hours 128–256 at a constant cue. R, S: hours for "
        "neighbors to fall halfway after the cue falls, with the motor command or the D gradient scaled. Bars are 95% intervals from "
        f"resampling worlds. The neural tissue still gathers faster and into larger groups (P: {s_['neural/square']['high']:.1f} against "
        f"{s_['symbolic/square']['high']:.1f} neighbors; own schedules: {high['neural']:.1f} against {high['symbolic']:.1f}). A neural "
        "cell also raises C release with the cue (C), climbs C three times more steeply in the first 3 h of an episode and climbs D "
        "weakly where C is scarce. The rule omits these."),
        width=kit.RIGHT - kit.LEFT)
    return page
