# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Partner sorting: the complete cell rule, evidence for each interaction, and what it implies for the tissue.

Data: pages/data/003.json and 003_worlds.csv, written by pages/analysis/model_partner_sorting.py from replays and probes
made with pages/tools/sim.py and pages/analysis/study_partner_sorting.py. The symbolic policy is
refinements/aligned_partner_sorting.py (study record refinements/aligned_partner_sorting.md).

    python pages/tools/sim.py 003 --study pages/analysis/study_partner_sorting.py --probe --out <raw>
    python pages/tools/sim.py 003 --study pages/analysis/study_partner_sorting.py --arm neural symbolic \
        --conditions native contact_x1 contact_x0 contact_x0.25 contact_x0.5 contact_x2 contact_x4 hide_A hide_pref \
        --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 003 --study pages/analysis/study_partner_sorting.py --arm neural symbolic \
        --conditions hide_D_at_cyan hide_Dx_at_cyan hide_Dy_at_cyan level_x0 no_heading hide_A_at_cyan \
        hide_A_at_mauve hide_C_at_mauve --seeds $(seq 67201 67224) --out <raw>
    python pages/analysis/model_partner_sorting.py

with <raw> = analysis_outputs/survey_mechanism_pages/003/aligned in the BioMARL checkout.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, SYMBOLIC, read
from pages import kit

CASE = "003"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Each type releases its own attractant (C or D) and climbs its gradient",
    2: "Surface contact with neighbors lowers the gain of all steering",
    3: "Every cell releases short-range A and turns weakly away from it",
    4: "Cyan cells back away from D, the attractant of the mauve type, along the horizontal axis only",
    5: "Each type keeps a fixed heading. The headings oppose along the horizontal axis and carry the cyan group toward the mauve group",
    6: "A high level of its own attractant also lowers the gain of steering",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 66), top=56, frame=56)
RULE = dict(letter=(kit.LEFT, 196), x=kit.LEFT, y=202, w=529, h=120, zoom=1.3)
COLUMNS = [63, 151, 239, 327, 415, 503]
EVIDENCE = dict(band=(340, 222), letters=[336, 460], top=[380, 488], h=42, foot=[444.5, 552.5], w=52, x=COLUMNS)
PREDICT = dict(letters=576, band=(580, 114), top=620, h=46, foot=688.5, w=52, x=COLUMNS)
KEY, NOTES = 704, 716
STEER = "Steering along\ngradient (per h)"
CYAN_TEXT, MAUVE_TEXT = "#4ab2d5", "#b377a4"          # label colors of the two cell types (house palette)


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Four scenes: attraction to like cells, what weakens steering, the two repulsions, and the fixed
    headings with the stand-off they produce."""
    # 1. Each type makes its own attractant and climbs it.
    g.words(ax, 50, 6.5, "Like cells attract", color=g.MUTED)
    for y, kind, ligand, radius, reach in ((25, "A", "C", 7.5, "C, mid-range"), (59, "B", "D", 11.5, "D, broad")):
        for dx, dy in ((-3.2, -3.1), (-3.2, 3.1), (2.4, 0)):
            g.cell(ax, 9 + dx, y + dy, 2.9, kind, lw=.45)
        g.arrow(ax, (15.5, y), (26, y), lw=.6); g.verb(ax, 20.5, y - 5.5, "Make " + ligand)
        g.halo(ax, 42, y, radius, ligand); g.cloud(ax, 42, y, ligand, label=None)
        g.words(ax, 42, y + radius + 3.6, reach)
        g.cell(ax, 93, y, 4.6, kind)
        g.arrow(ax, (87, y), (57.5 if ligand == "D" else 54, y)); g.verb(ax, 73, y - 5.5, "Move up " + ligand)
        numeral(ax, 73, y + 6, 1)
    g.words(ax, 50, 86, "Each type climbs its own attractant", size=g.CAPTION)

    # 2, 6. Surface ligand on touching neighbors and a high level of the own attractant weaken steering.
    g.words(ax, 150, 6.5, "In a group", color=g.MUTED)
    g.halo(ax, 116, 26, 7.5, "C"); g.cloud(ax, 116, 26, "C", label="left")
    g.cell(ax, 190, 26, 4.6, "A")
    g.arrow(ax, (184, 26), (128, 26)); g.verb(ax, 156, 20.5, "Move up C")
    g.cell(ax, 144, 55, 4.6, "A"); g.stalk(ax, 144, 55, 4.6, -90)
    g.cell(ax, 153.4, 56.5, 4.6, "B", lw=.5)
    g.bar(ax, (144, 41.2), (144, 28.8))
    numeral(ax, 138, 35, 2)
    g.words(ax, 138, 68.5, "Surface ligand on\ntouching neighbors", color=g.MUTED)
    g.cloud(ax, 177, 52.5, "C", label=None)
    g.bar(ax, (177, 43.5), (177, 28.8), g.COLOR["C"])
    numeral(ax, 183, 35.5, 6)
    g.words(ax, 180, 64.5, "Own attractant,\nhigh level", color=g.MUTED)
    g.words(ax, 150, 86, "Contact and own level weaken all steering", size=g.CAPTION)

    # 3, 4. Two repulsions: short-range A from any cell, and D for cyan cells along the horizontal axis.
    g.words(ax, 255, 6.5, "Cells repel", color=g.MUTED)
    g.cell(ax, 211, 23.6, 2.9, "A", lw=.45); g.cell(ax, 211, 30.4, 2.9, "B", lw=.45)
    g.arrow(ax, (216.5, 27), (227, 27), lw=.6); g.verb(ax, 221, 15.8, "Both types\nmake A")
    g.halo(ax, 237, 27, 5.8, "A"); g.cloud(ax, 237, 27, "A", label=None)
    g.words(ax, 234, 37.5, "A, local")
    g.cell(ax, 255, 27, 4.6, "S")
    g.arrow(ax, (261, 27), (294, 27)); g.verb(ax, 278, 21.5, "Move down A")
    numeral(ax, 278, 33, 3)
    g.words(ax, 265, 38.5, "Any cell, weakly", color=g.MUTED)
    for dx, dy in ((-3.2, -3.1), (-3.2, 3.1), (2.4, 0)):
        g.cell(ax, 212 + dx, 61 + dy, 2.9, "B", lw=.45)
    g.arrow(ax, (217.5, 61), (227.5, 61), lw=.6); g.verb(ax, 218, 52, "Make D")
    g.halo(ax, 242, 61, 11.5, "D"); g.cloud(ax, 242, 61, "D", label=None)
    g.cell(ax, 264, 61, 4.6, "A")
    g.arrow(ax, (270, 61), (298, 61)); g.verb(ax, 285, 55.5, "Move down D")
    numeral(ax, 285, 67, 4)
    g.words(ax, 272, 73, "Cyan cell, left or right only", color=g.MUTED)
    g.words(ax, 255, 86, "All cells avoid A. Cyan cells back off D", size=g.CAPTION)

    # 5. Fixed headings, and the stand-off where the heading of cyan cells meets the D of mauve cells.
    g.words(ax, 357, 6.5, "Always", color=g.MUTED)
    g.cell(ax, 349, 22, 4.6, "A"); g.arrow(ax, (343, 22), (323, 22)); g.verb(ax, 333, 16.5, "Move")
    g.cell(ax, 365, 22, 4.6, "B"); g.arrow(ax, (371, 22), (391, 22)); g.verb(ax, 381, 16.5, "Move")
    numeral(ax, 357, 33.5, 5)
    g.words(ax, 333, 33.5, "Fixed heading", color=g.MUTED); g.words(ax, 381, 33.5, "Fixed heading", color=g.MUTED)
    g.halo(ax, 327, 60, 12.5, "D"); g.cloud(ax, 332, 60, "D", label=None)
    for dx, dy in ((-3.2, -3.1), (-3.2, 3.1), (2.4, 0)):
        g.cell(ax, 318 + dx, 60 + dy, 2.9, "B", lw=.45)
        g.cell(ax, 389 - dx, 60 + dy, 2.9, "A", lw=.45)
    g.arrow(ax, (382, 55), (363, 55)); numeral(ax, 372.5, 49.5, 5)
    g.arrow(ax, (343, 65), (362, 65)); numeral(ax, 352.5, 70.5, 4)
    g.words(ax, 357, 77, "Cyan heads for mauve and stops short", color=g.MUTED)
    g.words(ax, 357, 86, "Headings close the gap. D holds cyan off", size=g.CAPTION)


def scan(ax, x, rows, arm, shift=0.):
    """Mean and 95% interval at each x. rows are [mean, low, high, n]."""
    rows = np.asarray(rows, float)
    style = kit.POINTS[arm]
    ax.errorbar(np.asarray(x) + shift, rows[:, 0], yerr=[rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 0]],
                fmt=style["marker"], color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]),
                mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)


def dots(ax, x, values, arm, spread=.56):
    """One mark per world, spread sideways in a fixed order."""
    values = np.sort(np.asarray(values, float))
    side = spread*((np.arange(len(values))*.61803) % 1 - .5)
    style = dict(kit.POINTS[arm]) if arm in kit.POINTS else dict(marker="o", color=kit.THEORY, ms=1.1, ls="none", mew=0)
    style["ms"] = style["ms"]*.6 if arm in kit.POINTS else style["ms"]
    ax.plot(x + side, values, **{**style, "zorder": 3})


def build(number):
    data = read(kit.DATA/"003.json")
    worlds, dose, cuts = data["worlds"], data["dose"], data["cuts"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"], frame=FILM["frame"])
    page.text(kit.LEFT, 84, "Task", weight="bold")
    page.note(kit.LEFT, 93, "Two cell types start mixed.\nEach cell must gather with\nits own type and keep clear\nof the other type.", color=kit.INK)
    page.note(kit.LEFT, 130, "Orange cells here are drawn\ncyan in B, and blue cells mauve.\nGlow, released ligands. Both\nrows start from the same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-N. Evidence: a response row and an intervention row, one column per interaction --------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction. Top: steering, the commanded velocity along a sensed gradient. Bottom: the same input hidden in the running tissue")

    def panel(row, i, heading, n, xlabel, ylabel):
        page.letter(e["x"][i] - 30, e["letters"][row])
        return page.axes(e["x"][i], e["top"][row], e["w"], e["h"], heading, n, e["foot"][row], xlabel, ylabel)

    def curves(name):
        return {"symbolic": dose[f"symbolic_{name}"], "neural": dose[f"neural_{name}"]}

    ax = panel(0, 0, "Cells climb their\nown attractant", 1, "Own gradient", STEER)
    kit.response(ax, dose["grid_own"], curves("own"))
    ax.set(xlim=(0, 2.6), xticks=[0, 1, 2], ylim=(0, .21), yticks=[0, .1, .2])

    ax = panel(0, 1, "Contact weakens\nsteering", 2, "Sensed contact", STEER)
    kit.response(ax, dose["grid_contact"], curves("contact"))
    ax.set(xlim=(-.3, 9.3), xticks=[0, 4, 8], ylim=(0, .26), yticks=[0, .1, .2])

    ax = panel(0, 2, "Cells turn\naway from A", 3, "A gradient", STEER)
    kit.response(ax, dose["grid_short"], curves("short"))
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(-.15, 4.15), xticks=[0, 2, 4], ylim=(-.065, .006), yticks=[-.06, -.03, 0])

    ax = panel(0, 3, "Cyan cells back off\nD along x only", 4, "D gradient", "Steering along\nthat axis (per h)")
    for axis in ("x", "y"):
        kit.response(ax, dose["grid_cross"], {"symbolic": dose[f"symbolic_cross_{axis}_cyan"], "neural": dose[f"neural_cross_{axis}_cyan"]})
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.text(1.62, -.014, "Along y", fontsize=5, ha="right", va="center", color=MUTED)
    ax.text(.1, -.07, "Along x", fontsize=5, ha="left", va="center", color=MUTED)
    ax.set(xlim=(-.06, 1.66), xticks=[0, .8, 1.6], ylim=(-.1, .008), yticks=[-.08, -.04, 0])

    ax = panel(0, 4, "Headings oppose\nalong x", 5, "Velocity x (length/h)", "Velocity y (length/h)")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0); ax.axvline(0, color=kit.GREY, lw=.4, zorder=0)
    for arm, color, dash in (("symbolic", SYMBOLIC, (0, (4, 1.6))), ("neural", NEURAL, "-")):
        for kind in ("cyan", "mauve"):
            vy, vx = dose[f"{arm}_undirected"][kind]
            g.diagram.dart_patch(ax, (0, 0), (vx, vy), head=3.4, lw=.9, color=color, linestyle=dash,
                                 zorder=3 if arm == "neural" else 2)
    ax.text(-.1, .075, "Cyan\ncells", fontsize=5.5, ha="center", va="center", color=CYAN_TEXT, weight="bold", linespacing=1.05)
    ax.text(.105, .075, "Mauve\ncells", fontsize=5.5, ha="center", va="center", color=MAUVE_TEXT, weight="bold", linespacing=1.05)
    ax.set(xlim=(-.17, .17), xticks=[-.1, 0, .1], ylim=(-.17, .17), yticks=[-.1, 0, .1])

    ax = panel(0, 5, "Own level lowers the\ngain of a lone cell", 6, "Own level (share of max)", "Steering gain")
    kit.response(ax, dose["grid_level"], curves("lone_gain_by_level"))
    ax.set(xlim=(-.04, 1.04), xticks=[0, .5, 1], ylim=(0, 5), yticks=[0, 2, 4])

    def pair(arm_key, *conditions):
        out = {}
        for arm in ("neural", "symbolic"):
            rows = np.column_stack([np.array(worlds[f"{arm}/{c}"][arm_key], float) for c in conditions])
            out[arm] = rows[~np.isnan(rows).any(axis=1)]
        return out

    ax = panel(1, 0, "Hiding it\nscatters the cells", 1, "Own gradient", "Largest like group (%)")
    kit.paired(ax, pair("largest", "native", "hide_pref"), ["Real", "Hidden"])
    ax.set(ylim=(0, 104), yticks=[0, 50, 100])

    ax = panel(1, 1, "More contact,\nwider spacing", 2, "Sensed contact (× native)", "Spacing (length)")
    kit.paired(ax, pair("nearest", "contact_x0.5", "contact_x1", "contact_x2"), ["0.5", "1", "2"], width=.3)
    ax.set(ylim=(.32, .41), yticks=[.32, .36, .4])

    ax = panel(1, 2, "Hiding A changes\njoining little", 3, "A gradient", "Group pairs that\nlater join (%)")
    kit.paired(ax, pair("cross", "contact_x1", "hide_A"), ["Real", "Hidden"], lines=False)
    ax.set(ylim=(40, 100), yticks=[40, 70, 100])

    ax = panel(1, 3, "Hiding D lets\nthe types mix", 4, "D read by cyan cells", "Like neighbors (%)")
    kit.paired(ax, pair("purity", "native", "hide_D_at_cyan"), ["Real", "Hidden"])
    ax.set(ylim=(60, 102), yticks=[60, 80, 100])

    ax = panel(1, 4, "Without headings, types\nsit farther apart", 5, "Heading", "Unlike cell (length)")
    kit.paired(ax, pair("unlike", "native", "no_heading"), ["Real", "Hidden"])
    ax.set(ylim=(0, 6.2), yticks=[0, 3, 6])

    ax = panel(1, 5, "Hiding the level hardly\nchanges spacing", 6, "Own level", "Spacing (length)")
    kit.paired(ax, pair("nearest", "contact_x1", "level_x0"), ["Real", "Hidden"])
    ax.set(ylim=(.3, .39), yticks=[.3, .34, .38])

    # O-T. From the rule to the tissue ----------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    kernels = data["kernels"]
    ax = plot(0, "Reach of each signal\n(computed)", "Distance from a cell", "Sensed gradient")
    radius = np.array(kernels["radius"])
    for ligand, where in (("A", (1.02, 1.25)), ("C", (2.3, .028)), ("D", (3.1, .28))):
        ax.plot(radius, kernels["release"][ligand]*np.array(kernels[f"gradient_{ligand}"]), color=g.COLOR[ligand], lw=.9)
        ax.text(*where, ligand, color=g.COLOR[ligand], fontsize=6, ha="center", va="center")
    ax.axvline(.5, color=kit.GREY, lw=.4, zorder=0)
    ax.plot([.56, 1.75], [2.75, 2.75], color=kit.GREY, lw=.4)
    ax.text(1.85, 2.75, "One cell\ndiameter", fontsize=5, ha="left", va="top", color=MUTED, linespacing=1.05)
    ax.set(xlim=(0, 4), xticks=[0, 2, 4], yscale="log", ylim=(.01, 4), yticks=[.01, .1, 1], yticklabels=["0.01", "0.1", "1"])
    ax.minorticks_off()

    course = data["course"]
    hours = np.array(course["hours"])
    ax = plot(1, "Like cells converge\nover days", "Time (h)", "Like-pair\ndistance (length)")
    for arm in ("neural", "symbolic"):
        mean, low, high = course[arm]
        ax.fill_between(hours, low, high, color=kit.STYLE[arm]["color"], alpha=.14, lw=0)
        ax.plot(hours, mean, **kit.STYLE[arm])
    ax.plot(hours, course["model"], **kit.STYLE["theory"])
    ax.set(xlim=(0, 256), xticks=[0, 128, 256], ylim=(1, 3.9), yticks=[1, 2, 3])

    model, tissue = data["model"], data["scan"]
    scales = np.array(model["scale"])
    ax = plot(2, "Spacing against\nsensed contact", "Sensed contact (× native)", "Spacing (length)")
    ax.plot(scales, [v[0] for v in model["nearest"]], **kit.STYLE["theory"])
    for arm, shift in (("neural", -.06), ("symbolic", .06)):
        scan(ax, scales, tissue[arm]["nearest"], arm, shift)
    ax.set(xlim=(-.25, 4.25), xticks=[0, 2, 4], ylim=(.32, .43), yticks=[.32, .37, .42])

    ax = plot(3, "Spacing follows the\ncommanded speed", "Mean command (length/h)", "Spacing (length)")
    ax.plot([v[0] for v in model["speed"]], [v[0] for v in model["nearest"]], **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        ax.plot([v[0] for v in tissue[arm]["speed"]], [v[0] for v in tissue[arm]["nearest"]], **kit.POINTS[arm])
    ax.set(xlim=(.07, .235), xticks=[.1, .2], ylim=(.32, .43), yticks=[.32, .37, .42])

    ax = plot(4, "More contact,\nfewer groups join", "Sensed contact (× native)", "Group pairs that\njoin (change, %)")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.plot(scales, [v[0] for v in model["cross_change"]], **kit.STYLE["theory"])
    for arm, shift in (("neural", -.07), ("symbolic", .07)):
        scan(ax, scales, tissue[arm]["cross_change"], arm, shift)
    ax.set(xlim=(-.3, 4.3), xticks=[0, 2, 4], ylim=(-42, 34), yticks=[-40, -20, 0, 20])

    stand = data["standoff"]
    ax = plot(5, "Cyan cells stand off\nto one side of mauve", "Tissue", "Cyan center from\nmauve, x (length)")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.plot([-.5, 2.5], [stand["predicted"]]*2, **kit.STYLE["theory"])
    for i, arm in enumerate(("neural", "symbolic", "model")):
        dots(ax, i, stand[arm], arm)
    ax.set(xlim=(-.5, 2.5), xticks=[0, 1, 2], xticklabels=["Neural", "Rule", "Model"], ylim=(-5.4, 5.4), yticks=[-5, 0, 5])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    packing = data["packing"]
    minus = lambda text: text.replace("-", "−")
    change = lambda arm, label, digits=0: minus("{0:+.{d}f} [{1:.{d}f}, {2:.{d}f}]".format(*cuts[arm][label][:3], d=digits))
    ratio = dose["neural_short_cyan"][-1]/dose["neural_short_mauve"][-1]
    rest = dose["neural_rest"]["cyan"]
    score = {arm: np.array(worlds[f"{arm}/native"]["score"], float) for arm in ("neural", "symbolic")}
    gap = score["symbolic"] - score["neural"]
    half = 2.0687*gap.std(ddof=1)/np.sqrt(len(gap))                # Student 97.5% point for 23 degrees of freedom
    assert len(gap) == 24
    page.legend((
        "C–H: mean movement command over 1,500 recorded states per cell type with one input replaced. Steering is half the "
        "difference between the commands for a gradient and for its reverse, taken along the gradient. Lengths are in sheet units "
        "(sheet side 10, cell diameter 0.5). Sensed contact is the summed surface ligand (open square on a stalk in B) of "
        "neighbors within 0.92. It weakens steering from A and D by the same factor as the climb. "
        f"E: mean of both types. Neural cyan cells respond {ratio:.0f} times more than neural mauve cells. "
        "F: the D gradient is set along one axis of the sheet and the same component of the command is read. Cyan cells answer along x, "
        "the axis of the headings. G: command with every direction hidden, on the recorded states. The headings are fixed in the axes of "
        "the sheet and belong to this trained checkpoint. On the periodic sheet they carry the cyan group toward the mauve group until D "
        f"stops it (T). In the first hour, before any signal, neural cyan cells head elsewhere ({minus(f'{rest[1]:.2f}')}, {rest[0]:.2f}). "
        "H: a cell with no contact and no other signal. Gain: change of atanh(v/0.208) per unit of gradient.\n"
        "I–N: the named input is hidden from the movement command only (I, L, M from the start; J, K, N from hour 48). 24 matched worlds, "
        "means over hours 128–255. Grey lines join a world, bars are 95% intervals. Spacing is the distance to the nearest "
        "like cell. K: share of cell pairs from the two largest like groups at hour 48 that later share a group. "
        f"Change {change('neural', 'K hide A: joined pairs (points)')} points neural, "
        f"{change('symbolic', 'K hide A: joined pairs (points)')} symbolic. L: hiding only the y component changes nothing. "
        "M: the command given with every direction hidden is removed inside the speed cap. Symbolic cyan cells then retreat from D to the "
        "far side of the sheet and neural ones settle 2.7 on the other side of mauve. The score does not change.\n"
        "O: gradient sensed at a distance from one cell releasing at the symbolic rates. "
        "P–T: the reduced model is 32 particles that follow the symbolic rule on steady fields around the present cell positions, "
        "with the contact mechanics of the simulator. No parameter is fitted. P: bands, 95% intervals over 24 worlds. The symbolic "
        f"tissue merges its like groups less completely and scores {score['symbolic'].mean():.3f} against {score['neural'].mean():.3f} "
        f"({minus(f'{gap.mean():+.3f} [{gap.mean() - half:.3f}, {gap.mean() + half:.3f}]')}). "
        "Q–S: the contact read by movement is multiplied by the factor shown from hour 48. R: spacing = 0.5 − τ × command in a packed "
        f"group, τ = {packing['constant']['16']:.2f} h computed for 16 cells and {np.mean(packing['tissue_constant']['neural']):.2f} h in "
        "the neural tissue. S: change in the share of K. T: one mark per world or model run. +5 and −5 are the same place, the far side of "
        "the periodic sheet. Dotted line: where the D gradient of 16 mauve cells balances the heading of the cyan cells. Within 1 of it: "
        f"{100*stand['share']['neural']:.0f}% of neural worlds, {100*stand['share']['symbolic']:.0f}% of symbolic worlds, "
        f"{100*stand['share']['model']:.0f}% of model runs."), width=kit.RIGHT - kit.LEFT)
    return page
