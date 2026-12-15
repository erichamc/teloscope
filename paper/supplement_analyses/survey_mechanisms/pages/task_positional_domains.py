# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Positional domains: the complete cell rule, evidence for each interaction, and the band pattern it implies.

Data: pages/data/020.json and 020_worlds.csv, written by pages/analysis/model_positional_domains.py from replays made with
pages/tools/sim.py and pages/analysis/study_positional_domains.py (canonical extracellular-concentration checkpoint). The
symbolic policy is refinements/aligned_positional_domains.py (record: refinements/aligned_positional_domains.md).

    python pages/tools/sim.py 020 --study pages/analysis/study_positional_domains.py --arm neural symbolic \
        --conditions native --seeds 67201 67202 67203 67204 --out <raw>
    python pages/tools/sim.py 020 --study pages/analysis/study_positional_domains.py --arm neural symbolic \
        --conditions mask_all mask_middle --seeds 67201 67202 --out <raw>
    python pages/tools/sim.py 020 --study pages/analysis/study_positional_domains.py --probe --out <raw>
    PAGE_020_LIGHT=1 python pages/tools/sim.py 020 --study pages/analysis/study_positional_domains.py --arm neural symbolic \
        --conditions native cue_shift_-0.08 cue_shift_-0.04 cue_shift_0.04 cue_shift_0.08 cue_first_0.08 \
        cue_later_0.08 cue_first_-0.08 cue_later_-0.08 cue_off_1 uptake_x0 uptake_x0.01 uptake_x0.03 \
        uptake_x0.1 uptake_x0.2 uptake_x0.3 uptake_x0.5 late_A late_B late_C mask_all mask_middle mask_right \
        mask_block_A --seeds $(seq 67201 67212) --out <raw>/light
    python pages/analysis/model_positional_domains.py

with <raw> = analysis_outputs/survey_mechanism_pages/020 in the BioMARL checkout. The first three commands
record per-cell inputs for the open-loop probes. PAGE_020_LIGHT leaves those records out of the 12-world runs.
pages/analysis/align_positional_domains.py compares the previous and the revised rule with the trained policy.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "020"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "In the empty medium of the first hour the level of the D cue picks a cell's ligand: A at high D, B at intermediate D, C at low D",
    2: "From then on the ligand that leads around a cell is its ligand. The cell makes A or B only where it leads",
    3: "Every cell makes C",
    4: "A cell takes up the two ligands that do not lead around it, so C stays only where it leads",
    5: "Where C rises toward the right band a cell stops taking up B, so B can lead only there",
    6: "A that reaches a C cell recruits it to A, and a C slope opposes this",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 228), x=kit.LEFT, y=234, w=529, h=109, zoom=1.3)
FIRST = dict(letters=358, band=(362, 106), top=400, h=44, foot=462.5, w=[62, 56, 48, 82, 50],
             x=[63, 170, 272, 364, 498])
SECOND = dict(letters=483, band=(487, 98), top=517, h=44, foot=579.5, w=[46, 56, 42, 56, 96],
              x=[63, 160, 266, 356, 452])
TISSUE = dict(letters=600, band=(604, 114), top=644, h=50, foot=712.5, w=[112, 54, 54, 54, 54],
              x=[63, 215, 309, 403, 497])
KEY, NOTES = 731, 743
TINT = {"A": "#f3cfc9", "B": "#cfdaee", "C": "#cfe6d0"}  # pale tones of the ligand colors


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Four scenes: the first hour, the program of one cell afterwards, the middle band, and the right band."""
    # 1. In the first hour the cue level picks the ligand.
    g.words(ax, 49, 6.5, "First hour: the cue picks the ligand", color=g.MUTED)
    for x, ligand, level in ((17, "A", "High D"), (49, "B", "Mid D"), (81, "C", "Low D")):
        g.cell(ax, x, 43, 5.2, fill=TINT[ligand])
        g.arrow(ax, (x, 36.5), (x, 25))
        g.cloud(ax, x, 18.5, ligand, label="right")
        g.words(ax, x, 54.5, level, color=g.MUTED)
    g.verb(ax, 23, 31, "Make", align="left")
    g.wedge(ax, (92, 63), (6, 63), "D", width=5)
    g.token(ax, 27, 70.5, "D", 3.3); g.words(ax, 53, 70.5, "D cue, imposed"); numeral(ax, 9.5, 31, 1)
    g.words(ax, 49, 80, "Bands form. Then the cue is ignored", size=g.CAPTION)

    # 2. Afterwards the leading ligand is made and spared. Every cell makes C. The others are taken up.
    g.words(ax, 153, 6.5, "Then: the leading ligand wins", color=g.MUTED)
    g.cell(ax, 120, 46, 6.2, fill=TINT["A"])
    g.words(ax, 113, 31.5, "A leads\nhere", color=g.MUTED)
    g.arrow(ax, (125.5, 40.5), (158, 21)); g.verb(ax, 134, 24.5, "Make C")
    g.words(ax, 130, 17.5, "Every cell:", color=g.MUTED)
    g.cloud(ax, 166, 17.5, "C", count=2, label="right"); numeral(ax, 150, 16.5, 3)
    g.arrow(ax, (128, 46), (159, 46)); g.verb(ax, 141, 51, "Make A")
    g.halo(ax, 170, 46, 7.5, "A"); g.cloud(ax, 170, 46, "A", label=None)
    g.words(ax, 181, 46, "A,\nlocal", align="left")
    g.arrow(ax, (167, 36.5), (150, 43.3), g.COLOR["A"], rad=.35); numeral(ax, 156, 32.5, 2)
    g.cloud(ax, 166, 71.5, "B", count=2, label="right"); g.cloud(ax, 185, 71.5, "C", count=2, label="right")
    g.arrow(ax, (158, 70.5), (125.5, 52.5)); g.verb(ax, 127, 68.5, "Take up B, C")
    g.arrow(ax, (167.5, 55.5), (151, 64.5), g.COLOR["A"], rad=-.25); numeral(ax, 165, 63, 4)
    g.words(ax, 153, 80, "Where B or C leads, that ligand is kept", size=g.CAPTION)

    # 3. Where C rises, B is not taken up.
    g.words(ax, 252, 6.5, "Middle band", color=g.MUTED)
    xs = np.linspace(214, 298, 100)
    g.curve(ax, xs, 33 - 15/(1 + np.exp(-(xs - 257)/7)), "C")
    g.line(ax, [214, 298], [33.7, 33.7])
    g.words(ax, 288, 12, "C, broad", color=g.COLOR["C"])
    for x, name in ((223, "A cells"), (250, "B cells"), (286, "C cells")):
        g.words(ax, x, 37.6, name, color=g.MUTED)
    g.words(ax, 233, 20, "C spreads from\nthe C cells", color=g.MUTED)
    g.cell(ax, 230, 59, 5.6, fill=TINT["B"])
    g.cloud(ax, 290, 59, "B", label="right")
    g.arrow(ax, (281, 59), (237.5, 59)); g.verb(ax, 253, 64, "Take up B")
    g.bar(ax, (264.5, 27.5), (264.5, 55.8), g.COLOR["C"]); numeral(ax, 258.5, 48.5, 5)
    g.words(ax, 279, 48.5, "C slope", color=g.MUTED)
    g.words(ax, 256, 80, "A rising C slope stops B uptake: B holds", size=g.CAPTION)

    # 4. Incoming A recruits C cells unless they read a C slope.
    g.words(ax, 358, 6.5, "Right band", color=g.MUTED)
    g.cell(ax, 328, 44, 6.2, fill=TINT["C"])
    g.words(ax, 326, 56, "C leads here", color=g.MUTED)
    g.arrow(ax, (336, 44), (373, 44)); g.verb(ax, 363, 49, "Make A")
    g.cloud(ax, 382, 44, "A", label="right")
    g.cloud(ax, 341, 23, "A", count=2, label=None); g.words(ax, 341, 15.5, "A arriving from the left")
    g.arrow(ax, (345, 27.5), (349.5, 40.8), g.COLOR["A"]); numeral(ax, 354.5, 32, 6)
    numeral(ax, 351.5, 58, 6)
    g.wedge(ax, (339, 70), (349, 70), "C", width=4); g.words(ax, 362, 70, "C slope")
    g.bar(ax, (346, 65), (346, 47.8), g.COLOR["C"])
    g.words(ax, 358, 80, "Arriving A recruits. A C slope resists", size=g.CAPTION)


def ligand_response(ax, x, curves):
    """Mean action against one sensed input, colored by ligand. curves: {ligand: (neural, symbolic)}."""
    for ligand, (neural, symbolic) in curves.items():
        color = g.COLOR[ligand]
        ax.plot(x, symbolic, color=color, lw=.9, ls=(0, (4, 1.6)))
        ax.plot(x, neural, marker="o", ms=2.1, mfc=color, mew=0, ls="none")


def interval(ax, x, values, arm):
    """Mean and 95% interval across worlds at each x."""
    mean, low, high = paired_stats(np.asarray(values, float))
    style = kit.POINTS[arm]
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)


def build(number):
    data = read(kit.DATA/"020.json")
    worlds, dose = data["worlds"], data["dose"]
    page = kit.Page(number, CASE)

    def column(condition, key, scale=1.):
        return {arm: scale*np.array([np.nan if v is None else v for v in worlds[f"{arm}/{condition}"][key]])
                for arm in ("neural", "symbolic")}

    def table(conditions, key, scale=1.):
        """Worlds by conditions for each arm. key may be one name or one per condition."""
        keys = [key]*len(conditions) if isinstance(key, str) else key
        return {arm: np.column_stack([column(c, k, scale)[arm] for c, k in zip(conditions, keys)])
                for arm in ("neural", "symbolic")}

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "A sheet of 91 cells must\nhold A on the left, B in\nthe middle and C on\nthe right. A graded cue\nD marks position for the\nfirst 64 h only.", color=kit.INK)
    page.note(kit.LEFT, 150, "Red, blue and green:\nA, B and C around the\ncells. Both rows start\nfrom the same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-L. Evidence for each numbered interaction ---------------------------------------------
    page.band(*FIRST["band"], "Evidence for each numbered interaction")
    page.band(*SECOND["band"])

    def panel(row, i, heading, n, xlabel, ylabel):
        page.letter(row["x"][i] - 30, row["letters"])
        return page.axes(row["x"][i], row["top"], row["w"][i], row["h"], heading, n, row["foot"], xlabel, ylabel)

    ax = panel(FIRST, 0, "The cue level picks\nthe ligand released", 1, "Sensed D, first hour", "Release (per hour)")
    ligand_response(ax, dose["cue"], {c: (dose[f"neural_start_steady_{c}"], dose[f"symbolic_start_steady_{c}"]) for c in "ABC"})
    ax.set(xlim=(.35, .85), xticks=[.4, .6, .8], ylim=(-.03, .8), yticks=[0, .3, .6], yticklabels=["0", "0.3", "0.6"])
    for c, x, y in (("C", .40, .64), ("B", .60, .75), ("A", .80, .63)):
        ax.text(x, y, c, color=g.COLOR[c], fontsize=5, ha="center", va="center", weight="bold")

    ax = panel(FIRST, 1, "The cue is read\nat hour 0 only", 1, "Cue lowered by 0.08", "A–B boundary")
    kit.paired(ax, table(["native", "cue_first_-0.08", "cue_later_-0.08"], "ab_cue"), ["Never", "Hour 0", "Later"])
    ax.set(ylim=(2.2, 3.6), yticks=[2.5, 3, 3.5], yticklabels=["2.5", "3", "3.5"])

    ax = panel(FIRST, 2, "Ligand in the medium\nstops the reading", 1, "A + B + C sensed", "Cue effect on A release")
    kit.response(ax, dose["gate_level"], {"symbolic": dose["symbolic_gate"], "neural": dose["neural_gate"]})
    ax.set(xlim=(-.03, .88), xticks=[0, .4, .8], ylim=(-.015, .32), yticks=[0, .15, .3], yticklabels=["0", "0.15", "0.3"])

    ax = panel(FIRST, 3, "Every band releases C. Neural\ncells release A in two bands", 3, "Band (left, middle, right)", "Release (per cell-hour)")
    page.numeral(FIRST["x"][3] + FIRST["w"][3]/2 - 29*1.55 - 13, FIRST["top"] - 11.6, 2)     # the panel also tests interaction 2
    bands = ("left", "middle", "right")
    at = np.arange(9) + np.repeat([0, .6, 1.2], 3)
    for arm, shift in (("neural", -.17), ("symbolic", .17)):
        values = np.column_stack([worlds[f"{arm}/native"][f"release_{c}_{band}"] for c in "ABC" for band in bands])
        mean, low, high = paired_stats(values)
        style = kit.POINTS[arm]
        ax.errorbar(at + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                    mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)
    ax.set(xlim=(-.7, at[-1] + .7), xticks=at, xticklabels=["L", "M", "R"]*3, ylim=(-.012, .27), yticks=[0, .1, .2])
    ax.tick_params(axis="x", length=0, pad=1.5)
    for k, c in enumerate("ABC"):
        ax.text(at[3*k + 1], .255, c, color=g.COLOR[c], fontsize=5, ha="center", va="center", weight="bold")

    ax = panel(FIRST, 4, "Sensed A raises\nuptake of B and C", 4, "Sensed A", "Uptake rate")
    ligand_response(ax, dose["level"], {c: (dose[f"neural_A_own_uptake_{c}"], dose[f"symbolic_A_own_uptake_{c}"]) for c in "BC"})
    ax.set(xlim=(0, 1.6), xticks=[0, 1], ylim=(-.03, 1), yticks=[0, .5, 1])
    ax.text(.45, .88, "B", color=g.COLOR["B"], fontsize=5, ha="center", va="center", weight="bold")
    ax.text(.62, .12, "C", color=g.COLOR["C"], fontsize=5, ha="center", va="center", weight="bold")

    ax = panel(SECOND, 0, "Without uptake only\nthe C band is left", 4, "Uptake", "Correct cells (%)")
    kit.paired(ax, table(["native", "uptake_x0"], "correct", 100), ["Intact", "Off"])
    ax.set(ylim=(-4, 104), yticks=[0, 50, 100])

    ax = panel(SECOND, 1, "A rising C slope\nlowers B uptake", 5, "Sensed C slope", "B uptake rate")
    kit.response(ax, dose["slope"], {"symbolic": dose["symbolic_middle_slope_uptake_B"], "neural": dose["neural_middle_slope_uptake_B"]})
    ax.set(xlim=(-.6, 1.2), xticks=[-.5, 0, .5, 1], xticklabels=["−0.5", "0", "0.5", "1"], ylim=(-.03, .8), yticks=[0, .4, .8])

    ax = panel(SECOND, 2, "Hiding the slope\nerases the B band", 5, "C slope read", "Correct middle cells (%)")
    kit.paired(ax, table(["native", "mask_all"], "middle_correct", 100), ["Real", "Zero"])
    ax.set(ylim=(-4, 104), yticks=[0, 50, 100])

    ax = panel(SECOND, 3, "A C slope lowers\nA release", 6, "Sensed C slope", "A release (per hour)")
    kit.response(ax, dose["relay_slope"], {"symbolic": dose["symbolic_relay_slope_steady_A"], "neural": dose["neural_relay_slope_steady_A"]})
    ax.set(xlim=(-.2, 1), xticks=[0, .5, 1], ylim=(-.005, .13), yticks=[0, .05, .1])

    ax = panel(SECOND, 4, "With no slope read, A released by\nmiddle cells takes the right band", 6, "Cells that read the C slope as zero", "Correct right cells (%)")
    kit.paired(ax, table(["mask_right", "mask_middle", "mask_all", "mask_block_A"], "right_correct", 100),
               ["Right", "Middle", "All", "All, no A"])
    ax.set(ylim=(-4, 104), yticks=[0, 50, 100])

    # M-Q. From the rule to the tissue ------------------------------------------------------------
    t = TISSUE
    page.band(*t["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(t["x"][i] - 30, t["letters"])
        return page.axes(t["x"][i], t["top"], t["w"][i], t["h"], heading, None, t["foot"], xlabel, ylabel)

    x = np.array(data["x"])
    ax = plot(0, "Levels across the tissue,\n160 h after the cue ended", "Position along the axis", "Level")
    for k, ligand in enumerate("ABC"):
        for arm in ("neural", "symbolic", "model"):
            style = dict(kit.STYLE["theory" if arm == "model" else arm], color=g.COLOR[ligand])
            ax.plot(x, data["profile"][arm][k], **style)
    for edge in data["thirds"]:
        ax.axvline(edge, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(1.8, 6.2), xticks=[2, 4, 6], ylim=(0, 1.3), yticks=[0, .5, 1])
    for c, at in (("A", 2.8), ("B", 4.0), ("C", 5.3)):
        ax.text(at, 1.22, c, color=g.COLOR[c], fontsize=5, ha="center", va="center", weight="bold")

    shift = data["shift"]
    ax = plot(1, "Boundaries follow\nthe cue thresholds", "Cue offset, hour 0", "Boundary position")
    offsets = [-.08, -.04, 0, .04, .08]
    conditions = ["native" if d == 0 else f"cue_shift_{d:g}" for d in offsets]
    for key, name in (("ab", "A–B"), ("bc", "B–C")):
        ax.plot(shift["offset"], shift[f"threshold_{key}"], **kit.STYLE["theory"])
        for arm in ("neural", "symbolic"):
            interval(ax, offsets, table(conditions, f"{key}_late")[arm], arm)
    ax.text(.03, 3.0, "A–B", fontsize=5, color=MUTED, ha="left")
    ax.text(-.085, 5.0, "B–C", fontsize=5, color=MUTED, ha="left")
    ax.set(xlim=(-.1, .1), xticks=[-.08, 0, .08], xticklabels=["−0.08", "0", "0.08"], ylim=(2, 6), yticks=[2, 4, 6])

    uptake = data["uptake"]
    ax = plot(2, "Weak uptake lets\nC take the tissue", "Uptake (× normal rate)", "Correct cells (%)")
    floor = .0015                     # zero uptake is drawn at the left end of the logarithmic axis
    at = lambda values: np.maximum(np.asarray(values, float), floor)
    ax.plot(at(uptake["scale"]), 100*np.array(uptake["model_correct"]), **kit.STYLE["theory"])
    scales = uptake["sim_scale"]
    conditions = ["native" if s == 1 else f"uptake_x{s:g}" for s in scales]
    for arm in ("neural", "symbolic"):
        interval(ax, at(scales), table(conditions, "correct", 100)[arm], arm)
    ax.set(xscale="log", xlim=(.001, 1.5), xticks=[floor, .01, .1, 1], xticklabels=["0", "0.01", "0.1", "1"],
           ylim=(-4, 104), yticks=[0, 50, 100])
    ax.minorticks_off()

    collapse = data["collapse"]
    hours = np.array(collapse["hours"])
    ax = plot(3, "A advances once the\nslope is hidden", "Time (h)", "Right end of A (position)")
    for arm, key in (("neural", "neural_front"), ("symbolic", "symbolic_front"), ("theory", "model_front")):
        ax.plot(hours[64:], np.array(collapse[key], float)[64:], **kit.STYLE[arm])
    ax.set(xlim=(64, 256), xticks=[64, 160, 256], ylim=(3, 6.1), yticks=[3, 4, 5, 6])

    ax = plot(4, "The B band fails first,\nthen the C band", "Time (h)", "Correct cells (%)")
    for arm, key in (("neural", "neural"), ("symbolic", "symbolic"), ("theory", "model")):
        ax.plot(hours[60:], 100*np.array(collapse[f"{key}_middle"])[60:], **{**kit.STYLE[arm], "color": g.COLOR["B"]})
        ax.plot(hours[60:], 100*np.array(collapse[f"{key}_right"])[60:], **{**kit.STYLE[arm], "color": g.COLOR["C"]})
    ax.text(84, 68, "B", fontsize=5, color=g.COLOR["B"], ha="left", weight="bold")
    ax.text(214, 28, "C", fontsize=5, color=g.COLOR["C"], ha="left", weight="bold")
    ax.set(xlim=(60, 256), xticks=[64, 160, 256], ylim=(-4, 104), yticks=[0, 50, 100])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    half = {arm: np.nanmedian(column("mask_all", "right_half_hour")[arm]) for arm in ("neural", "symbolic")}
    mean = lambda arm, condition, key: float(np.nanmean(column(condition, key)[arm]))
    lost = np.mean([v is None for v in collapse["model_right_half_hour"]])
    speeds = dict(zip(("model", "symbolic", "neural"), collapse["speed"]))
    page.legend((
        "Positions are in simulator length units: the tissue spans 2.1 to 5.9, a cell is 0.39 wide, target boundaries are 3.33 and 4.67 (grey lines in M). Rates are per hour. "
        "A cell is correct when its band's ligand is at least 0.5 around it and above the two others. Late values average hours 128–255. C slope: change of C per unit length, positive "
        "where C rises to the right. A and B end within half a cell of their band, C about a cell further. In C, F, G, M, Q color names the ligand or its band: points and solid lines neural, dashed symbolic, dotted model.\n"
        "C, E, G, I, K: mean action over 1,500 recorded cell states with one sensed input replaced (C, E, all cells at the first decision. G, left-band cells. I, middle cells. K, right-band cells "
        "that A has reached). Release in C and K: the amount per hour that the commanded synthesis, store decay and release sustain. L, last group: middle cells release no A. "
        "E: the levels a cell senses one hour later are written in at a fraction. Its y axis is A release at D above 0.7 minus that at D below 0.6. D: sensed D lowered at hour 0 only, or from hour 1. "
        "D, F, H, J, L: 12 matched worlds, grey lines join a world, bars 95% intervals. "
        f"F: gross release, hours 128–255. Neural cells release A in the left and middle bands alike ({mean('neural', 'native', 'release_A_left'):.2f}, {mean('neural', 'native', 'release_A_middle'):.2f}). The rule releases A only where A leads. "
        f"B decays ten times slower than A and C, so little release holds it. H: C then fills the tissue (left band: neural {mean('neural', 'uptake_x0', 'level_C_left'):.1f}, symbolic {mean('symbolic', 'uptake_x0', 'level_C_left'):.1f}).\n"
        "M–Q: the reduced model follows the symbolic rule along the axis with the simulator's diffusion, decay and uptake. N: boundaries at 224–255 h. O: uptake commands multiplied after the cue ends. "
        "Every cell releases C and must remove its own: the model loses the A and B bands below a factor of 0.1, as both tissues do. P, Q: every cell reads the C slope as zero from hour 64. "
        "The B band is lost within an hour in the model and the symbolic tissue, and fades in the neural tissue (I). "
        f"The C band falls below 50% at hour {half['symbolic']:.0f} (symbolic) and {half['neural']:.0f} (neural), medians. The model front is slower ({speeds['model']:.3f} per hour against "
        f"{speeds['symbolic']:.3f} and {speeds['neural']:.3f}), and {100*lost:.0f}% of its runs keep the C band to hour 255."),
        width=kit.RIGHT - kit.LEFT)
    return page
