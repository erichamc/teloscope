# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Scale-invariant morphogen: the complete cell rule, evidence for each interaction, and the patch it predicts.

The symbolic policy is refinements/aligned_scale_invariant_morphogen.py (record in refinements/aligned_scale_invariant_morphogen.md).
Data: pages/data/023.json and 023_worlds.csv, written by pages/analysis/model_scale_invariant_morphogen.py from replays and
probes made with pages/tools/sim.py and pages/analysis/study_scale_invariant_morphogen.py. The neural arm is written to <raw>,
the symbolic arm to <raw>/aligned, with <raw> = analysis_outputs/survey_mechanism_pages/023 in the BioMARL
checkout. For each line below run `--arm neural --out <raw>` and `--arm symbolic --out <raw>/aligned`.

    python pages/tools/sim.py 023 --study pages/analysis/study_scale_invariant_morphogen.py --probe --out <raw>/aligned
    python pages/tools/sim.py 023 --study pages/analysis/study_scale_invariant_morphogen.py --arm ... \
        --conditions native hide_B hide_D slope_x0 slope_x0.5 slope_x2 hold_A relay_off C_fixed wash_A D_half_B \
        --seeds $(seq 67201 67212) --out ...
    python pages/tools/sim.py 023 --study pages/analysis/study_scale_invariant_morphogen.py --arm ... \
        --conditions cap_8 cap_16 cap_24 cap_32 cap_48 cap_64 cap_96 wash_hold_A hide_C C_x0 C_x0.5 C_x2 \
        --seeds $(seq 67201 67212) --out ...
    python pages/tools/sim.py 023 --study pages/analysis/study_scale_invariant_morphogen.py --arm ... \
        --conditions B_x0.6 B_x0.8 B_x0.9 B_x1.1 B_x1.25 B_x1.5 B_x2 D_x0.5 D_x0.7 D_x0.8 D_x0.9 D_x1.1 D_x1.25 D_x1.5 \
        --seeds $(seq 67201 67212) --out ...
    python pages/analysis/model_scale_invariant_morphogen.py
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "023"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Sensed D raises the secretion of B and of D in every cell (the relay)",
    2: "B raises A secretion",
    3: "D lowers A secretion",
    4: "Steep B or D slopes lower A secretion",
    5: "C raises A secretion",
    6: "A lowers its own secretion and holds a set level",
    7: "Cells that make A lower their D secretion",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=63, y=238, w=468, h=126, zoom=1.3)
SEVEN = [61 + 75.4*i for i in range(7)]
RESPONSE = dict(letters=378, band=(382, 103), top=422, h=38, foot=478, w=46, x=SEVEN)
CUT = dict(letters=494, band=(498, 103), top=538, h=38, foot=594, w=46, x=SEVEN)
PREDICT = dict(letters=610, band=(614, 108), top=654, h=42, foot=714, w=52, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 731, 742
RADIUS = (0, 3.3)                  # shared patch-radius axis


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Three scenes: what every cell secretes, the fields across the colony, and the A decision."""
    # 1. Every cell makes B, C and D. Sensed D switches B and D on. Cells that make A make less D.
    g.words(ax, 56, 6, "Every cell: B, C and D secretion", color=g.MUTED)
    g.cell(ax, 15, 44, 7)
    g.arrow(ax, (21, 38.5), (50, 18)); g.verb(ax, 22.5, 20.5, "Make C")
    g.cloud(ax, 58, 15.5, "C", label=None)
    g.words(ax, 66.5, 15.5, "C, short range,\nshort lived", align="left")
    g.arrow(ax, (23.5, 44), (58, 44)); g.verb(ax, 39, 39.5, "Make B")
    g.halo(ax, 67, 44, 7, "B"); g.cloud(ax, 67, 44, "B", label=None)
    g.words(ax, 77, 44, "B, short\nrange", align="left")
    g.arrow(ax, (21, 49.5), (50, 70)); g.verb(ax, 48.5, 54, "Make D")
    g.halo(ax, 63, 73, 11, "D"); g.cloud(ax, 63, 73, "D", label=None)
    g.words(ax, 77, 73, "D, broad", align="left")
    g.arrow(ax, (69, 62), (58, 47), g.COLOR["D"], rad=.15); numeral(ax, 68.5, 53, 1)
    g.arrow(ax, (53.5, 81.5), (38.5, 63.5), g.COLOR["D"], rad=-.45); numeral(ax, 39.5, 77.5, 1)
    g.words(ax, 11, 74.5, "Cell that\nmakes A")
    g.bar(ax, (14.5, 67.5), (24.5, 57), g.INK); numeral(ax, 24.5, 66, 7)
    g.words(ax, 56, 91, "D switches on B and D", size=g.CAPTION)

    # 2. The colony's B and C are peaked and its D is broad.
    g.words(ax, 180, 6, "Across the colony", color=g.MUTED)
    xs = np.linspace(130, 230, 160)
    u = (xs - 180)/34.
    top = 1/(1 + np.exp((np.abs(u) - .92)/.19))
    g.curve(ax, xs, 54 - 13*np.exp(-(u/1.9)**2) - 5, "D")
    g.curve(ax, xs, 54 - 14*top, "C")
    g.curve(ax, xs, 54 - 38*top, "B")
    g.line(ax, [130, 230], [54.7, 54.7])
    g.words(ax, 180, 21.5, "B", color=g.COLOR["B"], weight="bold")
    g.words(ax, 228.5, 33.5, "D", color=g.COLOR["D"], weight="bold")
    g.words(ax, 180, 45, "C", color=g.COLOR["C"], weight="bold")
    for x in (163, 197):
        ax.plot([x, x], [16, 54], color=g.MUTED, lw=.45, ls=(0, (1.4, 1.2)), zorder=1)
    for k in range(-4, 5):
        x = 180 + 8.5*k
        g.cell(ax, x, 61.5, 3.5, lw=.45, fill=g.COLOR["A"] if abs(k) < 2 else None)
    g.words(ax, 180, 70.5, "B, C high, flat:", color=g.MUTED)
    g.verb(ax, 180, 77, "Make A")
    g.words(ax, 141, 73.5, "B, D steep,\nB, C lower:\nno A", color=g.MUTED)
    g.words(ax, 219, 73.5, "B, D steep,\nB, C lower:\nno A", color=g.MUTED)
    g.words(ax, 180, 91, "Only the center has B, C high and flat", size=g.CAPTION)

    # 3. The A decision of one cell.
    g.words(ax, 304, 6, "One cell: A secretion", color=g.MUTED)
    g.cell(ax, 258, 54, 7)
    g.arrow(ax, (266.5, 54), (323, 54)); g.verb(ax, 317.5, 48.5, "Make A")
    g.halo(ax, 334, 54, 6.5, "A"); g.cloud(ax, 334, 54, "A", label=None)
    g.words(ax, 343.5, 54, "A,\nlocal", align="left")
    g.cloud(ax, 273, 27, "B", label="above")
    g.arrow(ax, (273, 33.5), (273, 50.6), g.COLOR["B"]); numeral(ax, 279, 41, 2)
    g.cloud(ax, 286.5, 27, "C", label="above")
    g.arrow(ax, (286.5, 33.5), (286.5, 50.6), g.COLOR["C"]); numeral(ax, 292.5, 41, 5)
    g.cloud(ax, 300, 27, "D", label="above")
    g.bar(ax, (300, 33.5), (300, 50.6), g.COLOR["D"]); numeral(ax, 306, 41, 3)
    g.wedge(ax, (259, 76.5), (268, 76.5), "B"); g.wedge(ax, (259, 82.5), (268, 82.5), "D")
    g.words(ax, 287, 79.5, "Steep slope\nof B or D")
    g.bar(ax, (287, 72.5), (287, 57.4), g.INK); numeral(ax, 293.5, 65.5, 4)
    g.bar(ax, (331, 63), (310, 59), g.COLOR["A"], rad=-.3); numeral(ax, 325, 70, 6)
    g.words(ax, 304, 91, "B, C raise A. D, steep slopes and A lower it", size=g.CAPTION)


def build(number):
    data = read(kit.DATA/"023.json")
    worlds, dose = data["worlds"], data["dose"]
    page = kit.Page(number, CASE)
    late = lambda arm, condition, key="r50": np.asarray(worlds[f"{arm}/{condition}"][key], float)
    pair = lambda conditions, key="r50": {arm: np.column_stack([late(arm, c, key) for c in conditions])
                                          for arm in ("neural", "symbolic")}

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "A colony grows from a few\ncells to 128. At every size it\nmust hold A at 1 inside a\ncentral disc of radius 0.85\nand at 0 outside.",
              color=kit.INK)
    page.note(kit.LEFT, 142, "Red glow, extracellular A.\nBoth rows start from the\nsame world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-I. Open-loop responses ----------------------------------------------------------------------
    e = RESPONSE
    page.band(*e["band"], "Evidence, one sensed input replaced: secretion per cell-hour")

    def panel(layout, i, heading, n, xlabel, ylabel):
        page.letter(layout["x"][i] - 28, layout["letters"])
        return page.axes(layout["x"][i], layout["top"], layout["w"], layout["h"], heading, n, layout["foot"], xlabel, ylabel)

    ax = panel(e, 0, "D switches on\nB and D", 1, "Sensed D", "B, D secretion")
    relay = dose["relay"]
    for ligand, where in (("B", (1.9, .238)), ("D", (3.3, .085))):
        color = g.COLOR[ligand]
        ax.plot(relay["x"], relay[f"symbolic_{ligand}"], color=color, lw=.9, ls=(0, (4, 1.6)))
        ax.plot(relay["x"][::2], relay[f"neural_{ligand}"][::2], marker="o", ms=2.2, ls="none", color=color, mew=0)
        ax.text(*where, ligand, color=color, fontsize=6, va="center", ha="center")
    ax.set(xlim=(-.1, 4), xticks=[0, 2, 4], ylim=(-.008, .26))
    ax.set_yticks([0, .1, .2], ["0", "0.1", "0.2"])

    for i, (name, heading, n, xlabel, top, step) in enumerate((
            ("B", "B raises\nA secretion", 2, "B reading (×)", .1, 1),
            ("D", "D lowers\nA secretion", 3, "D reading (×)", .2, 1),
            ("slope", "Steep slopes\nlower A", 4, "Slopes (×)", .1, 1),
            ("C", "C raises\nA secretion", 5, "Sensed C", .1, 1),
            ("A", "A lowers its\nown secretion", 6, "Sensed A", .2, 1)), start=1):
        ax = panel(e, i, heading, n, xlabel, "A secretion")
        kit.response(ax, dose[name]["x"], {"symbolic": dose[name]["symbolic_A"], "neural": dose[name]["neural_A"]})
        high = max(dose[name]["x"])
        ax.set(xlim=(-.03*high, high), xticks={2.: [0, 1, 2], 3.: [0, 1, 2, 3], 5.: [0, 2.5, 5]}[high], ylim=(-.03*top, top*(1.1 if name == "D" else 1)))
        if high == 5:
            ax.set_xticks([0, 2.5, 5], ["0", "2.5", "5"])
        ax.set_yticks([0, top/2, top], ["0", f"{top/2:g}", f"{top:g}"])
    ax = panel(e, 6, "B also lowers\nD secretion", 7, "B reading (×)", "D secretion")
    kit.response(ax, dose["B"]["x"], {"symbolic": dose["B"]["symbolic_D"], "neural": dose["B"]["neural_D"]})
    ax.set(xlim=(-.06, 2), xticks=[0, 1, 2], ylim=(0, .25))
    ax.set_yticks([0, .1, .2], ["0", "0.1", "0.2"])

    # J-P. Closed-loop cuts -----------------------------------------------------------------------
    c = CUT
    page.band(*c["band"], "Evidence, one reading altered at every decision of a growing colony")
    edge = data["profile"]["colony_radius"]

    def colony_line(ax, label=True):
        ax.axhline(edge, color=kit.GREY, lw=.5, zorder=0)
        if label:
            ax.text(ax.get_xlim()[1], edge - .13, "Colony", fontsize=5, color=MUTED, va="top", ha="right")

    ax = panel(c, 0, "Without relay,\nD stays low", 1, "D read by relay", "D at colony center")
    kit.paired(ax, pair(["native", "relay_off"], "core_D"), ["Sensed", "Hidden"])
    ax.set(ylim=(0, 20), yticks=[0, 10, 20])

    ax = panel(c, 1, "Hiding B\nerases the patch", 2, "B read by A", "Patch radius")
    kit.paired(ax, pair(["native", "hide_B"]), ["Sensed", "Hidden"])
    ax.set(ylim=RADIUS, yticks=[0, 1, 2, 3]); colony_line(ax)

    ax = panel(c, 2, "Hiding D\nspreads A", 3, "D read by A", "Patch radius")
    kit.paired(ax, pair(["native", "hide_D"]), ["Sensed", "Hidden"])
    ax.set(ylim=RADIUS, yticks=[0, 1, 2, 3]); colony_line(ax, label=False)

    ax = panel(c, 3, "Steeper slopes,\nsmaller patch", 4, "Slopes read (×)", "Patch radius")
    kit.paired(ax, pair(["slope_x0", "slope_x0.5", "native", "slope_x2"]), ["0", "0.5", "1", "2"])
    ax.set(ylim=RADIUS, yticks=[0, 1, 2, 3]); colony_line(ax, label=False)

    ax = panel(c, 4, "More C read,\nlarger patch", 5, "C read by A (×)", "Patch radius")
    kit.paired(ax, pair(["C_x0", "C_x0.5", "native", "C_x2"]), ["0", "0.5", "1", "2"])
    ax.set(ylim=RADIUS, yticks=[0, 1, 2, 3]); colony_line(ax, label=False)

    ax = panel(c, 5, "A refills only\nif sensed", 6, "A read by A", "Core A after 1 h")
    kit.paired(ax, pair(["wash_A", "wash_hold_A"], "washed_1h"), ["Sensed", "Fixed"])
    ax.set(ylim=(0, 1.2))
    ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])

    ax = panel(c, 6, "Uniform D output\nshrinks the patch", 7, "B read by D (×)", "Patch radius")
    kit.paired(ax, pair(["native", "D_half_B"]), ["1", "0.5"])
    ax.set(ylim=RADIUS, yticks=[0, 1, 2, 3]); colony_line(ax, label=False)

    # Q-V. From the rule to the patch -----------------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the colony, against the simulated policies")

    ax = panel(d, 0, "Slopes end the patch\n1.3 from the center", None, "Distance from center", "Balance")
    balance = data["balance"]
    ax.axhspan(*balance["band"], color="#d9dcde", lw=0, zorder=0)
    ax.text(.08, -42, "Band: A\nturns on", fontsize=5, color=MUTED, va="center", ha="left")
    ax.plot(balance["model_r"], balance["model_levels"], color=kit.GREY, lw=.8, zorder=1)
    ax.text(3.05, 22, "Levels alone", fontsize=5, color=MUTED, va="bottom", ha="right")
    for arm in ("neural", "symbolic"):
        ax.plot(balance["r"], balance[arm], **kit.STYLE[arm])
    ax.plot(balance["model_r"], balance["model"], **kit.STYLE["theory"])
    ax.set(xlim=(0, 3.1), xticks=[0, 1, 2, 3], ylim=(-65, 35), yticks=[-60, -30, 0, 30])
    ax.set_yticklabels(["−60", "−30", "0", "30"])

    ax = panel(d, 1, "D takes off in a\ncolony of about 30", None, "Colony size (cells)", "D at colony center")
    onset = data["onset"]
    for arm in ("neural", "symbolic"):
        ax.plot(onset["cells"], onset[arm], **kit.STYLE[arm])
    ax.plot(onset["cells"], onset["model"], **kit.STYLE["theory"])
    ax.axhline(.5, color=kit.GREY, lw=.5, zorder=0)
    ax.text(120, .36, "Switch\nlevel", fontsize=5, color=MUTED, va="top", ha="right")
    ax.set(xscale="log", yscale="log", xlim=(8, 128), ylim=(.005, 30), xticks=[8, 32, 128], xticklabels=["8", "32", "128"],
           yticks=[.01, 1], yticklabels=["0.01", "1"])
    ax.minorticks_off()

    ax = panel(d, 2, "Patch radius as\nthe colony grows", None, "Time (h)", "Radius")
    growth = data["growth"]
    ax.plot(growth["hours"], growth["radius"], color=kit.GREY, lw=.8, zorder=0)
    ax.text(150, 2.95, "Colony", fontsize=5, color=MUTED, va="bottom", ha="right")
    for arm in ("neural", "symbolic"):
        ax.plot(growth["hours"], growth[f"{arm}_r50"], **kit.STYLE[arm])
    ax.plot(growth["hours"], growth["model_r50"], **kit.STYLE["theory"])
    ax.text(250, .8, "A patch", fontsize=5, color=MUTED, va="top", ha="right")
    ax.set(xlim=(0, 256), xticks=[0, 128, 256], ylim=RADIUS, yticks=[0, 1, 2, 3])

    def points(ax, x, values, arm, shift=1.):
        mean, low, high = paired_stats(np.asarray(values, float).T)
        style = kit.POINTS[arm]
        ax.errorbar(np.asarray(x)*shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                    ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)

    ax = panel(d, 3, "Patch radius at\nfixed colony size", None, "Colony size (cells)", "Radius")
    cap = data["cap"]
    ax.plot(cap["curve_cells"][:13], cap["curve_radius"][:13], color=kit.GREY, lw=.8, zorder=0)
    ax.plot(cap["curve_cells"], cap["curve_r50"], **kit.STYLE["theory"])
    for arm, shift in (("neural", .96), ("symbolic", 1.04)):
        points(ax, cap["cap"], cap[f"{arm}_r50"], arm, shift)
    ax.axvline(128, color=kit.GREY, lw=.5, ls=(0, (2, 1.5)), zorder=0)
    ax.text(118, .12, "Cell limit", fontsize=5, color=MUTED, va="bottom", ha="right")
    ax.text(44, 2.3, "Colony", fontsize=5, color=MUTED, va="bottom", ha="right")
    ax.set(xscale="log", xlim=(6, 256), xticks=[8, 32, 128], xticklabels=["8", "32", "128"], ylim=RADIUS, yticks=[0, 1, 2, 3])
    ax.minorticks_off()

    ax = panel(d, 4, "Patch radius against\nthe D reading", None, "D reading (×)", "Radius")
    scan = data["scan_D"]
    ax.plot(scan["model_scale"], scan["model"], **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        points(ax, scan["scale"], scan[arm], arm)
    ax.set(xlim=(.45, 1.55), ylim=RADIUS, yticks=[0, 1, 2, 3])
    ax.set_xticks([.5, 1, 1.5], ["0.5", "1", "1.5"])

    ax = panel(d, 5, "Refill after\nA washout", None, "Hours after washout", "A in patch core")
    wash = data["wash"]
    hours = np.array(wash["hours"])                 # 0 is the last hour before the washout
    assert hours[1] == 0

    def washed(values):
        """The level before the washout, zero at the washout, then the hourly refill."""
        values = np.asarray(values, float)
        return np.r_[-2, hours[:2], 0, hours[2:]], np.r_[values[0], values[:2], 0, values[2:]]

    for arm in ("neural", "symbolic"):
        ax.plot(*washed(np.mean(wash[f"{arm}_intact"], axis=0)), **kit.STYLE[arm])
    ax.plot(*washed(wash["model"]), **kit.STYLE["theory"])
    ax.axhline(1, color=kit.GREY, lw=.5, zorder=0)
    ax.set(xlim=(-2, 8), xticks=[0, 4, 8], ylim=(0, 1.5))
    ax.set_yticks([0, .5, 1, 1.5], ["0", "0.5", "1", "1.5"])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    model = data["model"]
    radius = {arm: late(arm, "native").mean() for arm in ("neural", "symbolic")}
    page.legend((
        "C–I: mean steady secretion per cell-hour (production × release / total store loss) of up to 2,000 recorded cell-hours with one reading replaced. "
        "(×): the recorded value times the factor shown. "
        "C: hours 40–71, color names the secreted ligand (points neural, dashed symbolic). D–G, I: cells within 1.6 of the colony "
        "center after hour 160 (E: readings below 0.2× lie outside what these cells meet). H: within 0.8. "
        "I: the B reading that raises A secretion (D) lowers D secretion in the same cells. "
        "J–P, T, U: 12 matched worlds. Grey lines join a world, bars are 95% intervals. Patch radius: radius of a disc with the area where A > 0.5, "
        "mean of hours 208–255. A falls off gradually, so it exceeds the target radius of 0.85. Core: within 0.875 of the colony center. "
        "O: extracellular A removed at hour 128. Fixed: A secretion reads A = 1 at every decision. "
        "P: the D secretion decision reads half the B, so patch cells secrete as much D as all others, and D in the patch becomes higher and steeper.\n"
        "Q–V: the reduced model is a uniform disc of tissue that follows the symbolic rule, given the cell number and radius of each colony. "
        "The constants of the rule were set from the cell-level responses of the neural policy (C–I), not from a tissue. "
        f"Mature patch radius: model {np.mean(model['r50']):.2f}, symbolic {radius['symbolic']:.2f}, neural {radius['neural']:.2f}. "
        "Q: the balance a cell computes after hour 208, B + 4.2 C − 2.2 D − 1.8 × B slope − 8.5 × D slope. Grey curve, the three levels alone. "
        "Band, the balance over which A secretion rises from 12% to 88% of full. R: medians over world-hours. Grey line, the D level above which "
        "the balance sets the patch. S, T: grey curve, colony radius. T: division stopped at the stated cell number. The task allows 128 cells. "
        "Beyond them the model predicts that the patch shrinks and vanishes (not testable).\n"
        f"Where the policies differ: in colonies held at 16 to 32 cells the neural patch is larger ({np.mean(cap['neural_r50'][1]):.2f} to "
        f"{np.mean(cap['neural_r50'][2]):.2f}, symbolic {np.mean(cap['symbolic_r50'][1]):.2f} to {np.mean(cap['symbolic_r50'][3]):.2f}, T): its relay takes off in a larger "
        "colony (R) and it lowers B secretion in the patch core. With slopes hidden its patch stops short of the colony edge "
        f"({late('neural', 'slope_x0').mean():.2f}, symbolic {late('symbolic', 'slope_x0').mean():.2f}). It also secretes more C inside the patch than outside."),
        width=kit.RIGHT - kit.LEFT)
    return page
