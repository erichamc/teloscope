# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Axis selection: the complete cell rule, evidence for each interaction, and what it implies for the tissue.

Data: pages/data/009.json and 009_worlds.csv, written by pages/analysis/model_axis_selection.py from replays made with
pages/tools/sim.py and pages/analysis/study_axis_selection.py (24 matched worlds, 81101-81124, per condition). The
symbolic policy is refinements/aligned_axis_selection.py.

    python pages/tools/sim.py 009 --study pages/analysis/study_axis_selection.py --arm symbolic --conditions native \
        --seeds $(seq 81125 81148) --out <raw>/aligned/states
    python pages/tools/sim.py 009 --study pages/analysis/study_axis_selection.py --probe --out <raw>/aligned
    for arm in neural symbolic; do
    python pages/tools/sim.py 009 --study pages/analysis/study_axis_selection.py --arm $arm \
        --conditions native flat_A flat_C flat_contact flat_contactA flat_contactB flat_D contact_x0.25 \
        contact_x0.5 contact_x0.75 contact_x1.5 --seeds $(seq 81101 81124) --out <out>
    python pages/tools/sim.py 009 --study pages/analysis/study_axis_selection.py --arm $arm \
        --conditions hold_D_0.3 hold_D_1 hold_D_2.5 hold_D_5 hold_D_8 D_off_early D_rescue8 \
        only_surface_scale_D_0.5 \
        --seeds $(seq 81101 81124) --out <out>
    python pages/tools/sim.py 009 --study pages/analysis/study_axis_selection.py --arm $arm \
        --conditions hold_C_0 hold_C_1.5 scale_D_0.25 scale_D_0.5 scale_D_2 scale_D_4 hold_B_0 \
        dsource_hold_A_0 dsource_hold_D_0 dsource_flat_A --seeds $(seq 81101 81124) --out <out>
    done
    python pages/analysis/model_axis_selection.py

with <raw> = analysis_outputs/survey_mechanism_pages/009 in the BioMARL checkout and <out> = <raw> for the
neural arm, <raw>/aligned for the symbolic arm. The probe reads the neural states of the archived replays
analysis_outputs/survey_mechanism_refinements/onset_confirmation (worlds 81125-81148) and the symbolic
states written by the first command.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "009"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "A, which stays near its source, raises the release of A and C",
    2: "C, released with A and spread across the tissue, lowers release",
    3: "A cell whose switch is off displays a surface marker, and the share of its neighbors that show it "
       "lowers a cell's release. A second marker on every cell gives the number of neighbors",
    4: "D, shared by the tissue, steepens the response, most at intermediate D",
    5: "Every cell releases D. A lowers D release and D sustains it",
}
# The neural policy shows one more interaction, which the rule lacks (panels H and N): D raises the display of
# the inactive marker, and the pole weakens as D accumulates.

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 225), x=63, y=231, w=499, h=118, zoom=1.3)
COLUMNS = [63, 173.75, 284.5, 395.25, 506]
SIX = [61 + 89.4*i for i in range(6)]
EVIDENCE = dict(band=(368, 204), w=50, h=38, x=SIX,
                rows=[dict(letters=364, top=403, foot=461.5), dict(letters=479, top=506, foot=564.5)])
PREDICT = dict(letters=588, band=(592, 106), top=628, h=46, foot=692.5, w=56, x=COLUMNS)
KEY, NOTES = 711, 723
LATE = "Late pole contrast"


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def marker(ax, x, y, r, angle, active):
    """A surface marker on a stalk: filled for the active state, hollow for the inactive state."""
    g.stalk(ax, x, y, r, angle)
    if active:
        ax.lines[-1].set_markerfacecolor(g.INK)


def rule(ax):
    """Four scenes: the switch, contact between neighbors, the supply of D, and the tissue."""
    # 1. One release arrow for A and C. A raises it, C lowers it and D steepens the response.
    g.words(ax, 57, 6.5, "The switch", color=g.MUTED)
    g.cell(ax, 14, 50, 7)
    g.arrow(ax, (22.5, 50), (74, 50)); g.verb(ax, 39, 55.8, "Release A, C")
    g.halo(ax, 88, 36, 6.5, "A"); g.cloud(ax, 88, 36, "A", label=None)
    g.words(ax, 96.5, 36, "A,\nlocal", align="left")
    g.halo(ax, 88, 63, 12, "C"); g.cloud(ax, 88, 63, "C", label=None)
    g.words(ax, 88, 79.5, "C, broad")
    g.arrow(ax, (82.5, 31), (65, 47.5), g.COLOR["A"], rad=.35); numeral(ax, 69.5, 31.5, 1)
    g.bar(ax, (77.5, 60.5), (63, 53.6), g.COLOR["C"], rad=-.3); numeral(ax, 66, 63.5, 2)
    g.cloud(ax, 38, 19, "D", label="left")
    g.arrow(ax, (38, 25.5), (38, 47.5), g.COLOR["D"]); numeral(ax, 44.5, 36, 4)
    g.words(ax, 34.5, 33, "most at\nmoderate D", align="right", color=g.MUTED, size=5)
    g.words(ax, 57, 87, "A reinforces, C restrains, D amplifies", size=g.CAPTION)

    # 2. A cell whose switch is off shows a marker. The share of neighbors that show it restrains a cell.
    #    A second marker on every cell gives the number of neighbors.
    g.words(ax, 165, 6.5, "Neighbors in contact", color=g.MUTED)
    g.cell(ax, 130, 50, 7)
    g.arrow(ax, (138.5, 50), (196, 50)); g.verb(ax, 155.5, 55.8, "Release A, C")
    g.cell(ax, 166, 19, 5); marker(ax, 166, 19, 5, 90, False)
    g.words(ax, 158.5, 19, "Inactive neighbor\nshows a marker", align="right")
    g.bar(ax, (166, 33.5), (166, 46.4)); numeral(ax, 172.5, 40, 3)
    g.cell(ax, 184, 76, 5); marker(ax, 184, 76, 5, -90, True)
    g.words(ax, 176.5, 76, "Every neighbor shows a\nconstant count marker", align="right")
    g.words(ax, 165, 87, "The share of inactive neighbors restrains", size=g.CAPTION)

    # 3. Every cell releases D. A lowers that release and D sustains it.
    g.words(ax, 262, 6.5, "The supply of D", color=g.MUTED)
    g.cell(ax, 228, 50, 7); g.words(ax, 228, 63.5, "Every cell", color=g.MUTED)
    g.arrow(ax, (236.5, 50), (278, 50)); g.verb(ax, 250, 44.4, "Release D")
    g.halo(ax, 293, 50, 13, "D"); g.cloud(ax, 293, 50, "D", label=None)
    g.words(ax, 293, 70, "D, shared,\nlong-lived")
    g.token(ax, 266, 20, "A", 3.3); g.words(ax, 271, 20, "A", align="left")
    g.bar(ax, (266, 24.8), (266, 46.4), g.COLOR["A"]); numeral(ax, 243.5, 56.5, 5)
    g.words(ax, 270, 34, "lowers", align="left", color=g.MUTED, size=5)
    g.arrow(ax, (285.5, 59.5), (258, 52.6), g.COLOR["D"], rad=-.35)
    g.words(ax, 262, 66.5, "sustains", color=g.MUTED, size=5)
    g.words(ax, 262, 87, "D starts while A is scarce", size=g.CAPTION)

    # 4. The tissue: one side keeps releasing, and C from that side covers every cell.
    g.words(ax, 345, 6.5, "Across the tissue", color=g.MUTED)
    cells = g.hexdisc(3, 6.1)                    # the 37 cells of the task
    g.halo(ax, 348, 46, 27, "C")
    for x, y in cells:
        if x > 1:
            g.halo(ax, 345 + x, 46 + y, 4.6, "A")
    for x, y in cells:
        g.cell(ax, 345 + x, 46 + y, 2.6, lw=.4)
    g.words(ax, 345, 14.5, "C reaches every cell")
    g.words(ax, 345, 77.5, "A stays on the active side")
    g.words(ax, 345, 87, "One pole of A", size=g.CAPTION)


def build(number):
    data = read(kit.DATA/"009.json")
    worlds, dose, theory, series = data["worlds"], data["dose"], data["theory"], data["series"]
    page = kit.Page(number, CASE)

    def column(arm, conditions, key):
        return np.column_stack([np.array(worlds[f"{arm}/{c}"][key], float) for c in conditions])

    def paired(ax, conditions, labels, key="late"):
        kit.paired(ax, {arm: column(arm, conditions, key) for arm in ("neural", "symbolic")}, labels, width=.3)
        if len(labels) > 2:
            ax.tick_params(axis="x", labelsize=5.2)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "A disk of 37 identical, fixed\ncells must make A high on\none side and low on the\nother, and keep it so.",
              color=kit.INK)
    page.note(kit.LEFT, 135, "Red glow, extracellular A.\nNo side is marked at the\nstart. Both rows start\nfrom the same world.")
    page.note(kit.LEFT, 164, "Pole contrast:\nA at the high end\nminus A at the low\nend of the tissue.")
    page.note(kit.LEFT, 196, "The neural pole weakens\nlate. The rule's does\nnot (panels H, N, Q).")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-N. Evidence: one column per interaction, a response above and an intervention below ------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction: response of the cell (top) and intervention in the tissue (bottom)")

    def panel(row, i, heading, n, xlabel, ylabel):
        r = e["rows"][row]
        page.letter(e["x"][i] - 28, r["letters"])
        return page.axes(e["x"][i], r["top"], e["w"], e["h"], heading, n, r["foot"], xlabel, ylabel)

    def response(ax, grid, key):
        kit.response(ax, dose[grid], {"symbolic": dose["symbolic"][key], "neural": dose["neural"][key]})

    ax = panel(0, 0, "A raises\nrelease", 1, "Sensed A", "A release (per h)")
    response(ax, "grid_A", "release_by_A")
    ax.set(xlim=(0, 8), xticks=[0, 4, 8], ylim=(-.02, .7), yticks=[0, .3, .6])

    ax = panel(0, 1, "C lowers\nrelease", 2, "Sensed C", "A release (per h)")
    response(ax, "grid_C", "release_by_C")
    ax.set(xlim=(0, 3), xticks=[0, 1.5, 3], ylim=(-.02, .7), yticks=[0, .3, .6])

    ax = panel(0, 2, "Inactive neighbors\nlower release", 3, "Inactive marker (of range)", "A release (per h)")
    response(ax, "grid_contactB", "release_by_contactB")
    ax.set(xlim=(0, 1), xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"], ylim=(-.02, .7), yticks=[0, .3, .6])

    ax = panel(0, 3, "D steepens the\nresponse to A", 4, "Sensed D", "Slope of release\nagainst A")
    response(ax, "grid_gain_D", "gain_by_D")
    ax.set(xlim=(0, 10), xticks=[0, 5, 10], ylim=(0, .15), yticks=[0, .07, .14], yticklabels=["0", "0.07", "0.14"])

    ax = panel(0, 4, "A lowers\nD release", 5, "Sensed A", "D release (per h)")
    response(ax, "grid_A", "D_release_by_A")
    ax.set(xlim=(0, 8), xticks=[0, 4, 8], ylim=(-.02, .7), yticks=[0, .3, .6])

    ax = panel(0, 5, "Neural only: D raises\nthe inactive marker", None, "Sensed D", "Marker shown (× D = 0)")
    response(ax, "grid_D", "markerB_by_D")
    ax.set(xlim=(0, 10), xticks=[0, 5, 10], ylim=(0, 4), yticks=[0, 2, 4])

    ax = panel(1, 0, "Without differences\nin A, no pole", 1, "A read by the switch", LATE)
    paired(ax, ["native", "flat_A"], ["Native", "Mean"])
    ax.set(ylim=(-.6, 9), yticks=[0, 4, 8])

    ax = panel(1, 1, "C acts through\nits tissue level", 2, "C read by the switch", LATE)
    paired(ax, ["native", "flat_C", "hold_C_1.5"], ["Native", "Mean", "Fixed"])
    ax.set(ylim=(-.6, 9), yticks=[0, 4, 8])

    ax = panel(1, 2, "The inactive marker\ncarries the pole", 3, "Marker read as tissue mean", LATE)
    paired(ax, ["native", "flat_contactA", "flat_contactB"], ["None", "Count", "State"])
    ax.set(ylim=(-.6, 9), yticks=[0, 4, 8])

    ax = panel(1, 3, "Early D sets\nthe onset", 4, "D release, hours 0–7", "Early pole contrast")
    paired(ax, ["native", "D_off_early", "D_rescue8"], ["Native", "Off", "Pulse"], key="early")
    ax.set(ylim=(-.6, 9), yticks=[0, 4, 8])

    ax = panel(1, 4, "A restrains D,\nD sustains D", 5, "Hidden from D release", "D level, hours 8–24")
    paired(ax, ["native", "dsource_hold_A_0", "dsource_hold_D_0"], ["None", "A", "D"], key="D_early")
    ax.set(ylim=(-.9, 13), yticks=[0, 6, 12])

    ax = panel(1, 5, "Neural only: less D at\nmarkers keeps the pole", None, "D read by the markers", LATE)
    paired(ax, ["native", "only_surface_scale_D_0.5"], ["× 1", "× 0.5"])
    ax.set(ylim=(-.6, 9), yticks=[0, 4, 8])

    # O-S. From the rule to the pole -------------------------------------------------------------
    p = PREDICT
    page.band(*p["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(p["x"][i] - 30, p["letters"])
        return page.axes(p["x"][i], p["top"], p["w"], p["h"], heading, None, p["foot"], xlabel, ylabel)

    ax = plot(0, "Gain of a pattern per\npass of the feedback loop", "Poles in the pattern", "Gain per pass")
    orders = theory["orders"]
    for key, name, color, height in (("gain_A", "A alone", "#667077", .9), ("gain_A_C", "A and C", "#3a4246", .4),
                                     ("gain_A_C_contact", "A, C and\ncontact", kit.THEORY, 1.42)):
        ax.plot(orders, theory[key], color=color, lw=.9, marker="o", ms=2.2, mfc=color, mew=0)
        ax.text(3.25, height, name, color=color, fontsize=5, va="center", clip_on=False, linespacing=1.)
    ax.axhline(1, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(-.25, 3.1), xticks=orders, ylim=(0, 1.6), yticks=[0, 1])

    hours = np.arange(1, 193)
    ax = plot(1, "The first asymmetry\ngrows about 2× per h", "Time (h)", "Release asymmetry")
    for arm, style in (("neural", "neural"), ("symbolic", "symbolic"), ("model", "theory")):
        ax.plot(hours[:12], series[arm]["dipole"][:12], **kit.STYLE[style])
    ax.set(xlim=(1, 12), xticks=[1, 6, 12], yscale="log", ylim=(.005, .3), yticks=[.01, .1], yticklabels=["0.01", "0.1"])
    ax.minorticks_off()

    ax = plot(2, "Pole contrast\nover time", "Time (h)", "Pole contrast")
    for arm, style in (("neural", "neural"), ("symbolic", "symbolic"), ("model", "theory")):
        ax.plot(hours, series[arm]["contrast"], **kit.STYLE[style])
    ax.axhline(2, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(1, 192), xscale="log", xticks=[1, 10, 100], xticklabels=["1", "10", "100"], ylim=(0, 7), yticks=[0, 3, 6])
    ax.minorticks_off()

    def scan(ax, scales, names, model_scales, model_names, key="late"):
        ax.plot(model_scales, [np.mean(worlds[f"model/{c}"][key]) for c in model_names], **kit.STYLE["theory"])
        for arm in ("neural", "symbolic"):
            mean, low, high = paired_stats(column(arm, names, key))
            style = kit.POINTS[arm]
            ax.errorbar(scales, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                        ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)

    ax = plot(3, "Late contrast against\ncontact differences", "Contact difference (× native)", LATE)
    contact = [0, .25, .5, .75, 1, 1.5]
    name = lambda s: "flat_contact" if s == 0 else "native" if s == 1 else f"contact_x{s:g}"
    model_name = lambda s: "native" if s == 1 else f"contact_x{s:g}"
    scan(ax, contact, [name(s) for s in contact], theory["contact_scale"], [model_name(s) for s in theory["contact_scale"]])
    ax.set(xlim=(-.08, 1.6), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(0, 9), yticks=[0, 4, 8])

    ax = plot(4, "Early contrast\nagainst D reading", "D reading (× native)", "Early pole contrast")
    scales = [.25, .5, 1, 2, 4]
    name = lambda s: "native" if s == 1 else f"scale_D_{s:g}"
    scan(ax, scales, [name(s) for s in scales], theory["D_scale"], [name(s) for s in theory["D_scale"]], key="early")
    ax.set(xscale="log", xlim=(.2, 5), xticks=[.25, 1, 4], xticklabels=["0.25", "1", "4"], ylim=(0, 6), yticks=[0, 3, 6])
    ax.minorticks_off()

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    onset = lambda arm, c="native": np.median([np.inf if v is None else v for v in worlds[f"{arm}/{c}"]["onset"]])
    late = lambda c, arm="neural": np.mean(worlds[f"{arm}/{c}"]["late"])
    mean = lambda key, arm: np.mean(worlds[f"{arm}/native"][key])
    kept = lambda arm: np.array(worlds[f"{arm}/native"]["late"]) >= 1          # worlds that keep a pole
    sources = lambda arm: np.array(worlds[f"{arm}/native"]["source_fraction"])[kept(arm)].mean()
    unit = dose["contact_scale"]
    page.legend((
        "B: a surface marker is a ligand on the cell surface that touching neighbors read. Hollow tip, the marker of a cell whose switch is off; filled tip, "
        "the count marker, which every cell shows at a constant level. C–H: mean command over "
        "3,000 cell-hours (hours 2–24) recorded in each policy's own tissue, with one sensed input replaced. Release is the amount per hour that a constant "
        f"command sustains. E: the reading as a share of its largest value in that policy's tissue (neural {unit['neural']['contactB']:.1f}, symbolic "
        f"{unit['symbolic']['contactB']:.2f}). F: rise in A release per unit of sensed A, between A = 1 and A = 6. H: marker level "
        "that the command sustains. I–N: 24 matched worlds. Grey lines join a world and bars are 95% intervals. Early, mean of hours 8–24. Late, hours 97–192. Mean: every "
        "cell reads the tissue mean of that input. Fixed: every cell reads C = 1.5. Count, State: the constant marker or the marker of inactive cells is "
        "read as its tissue mean. M: the D release commands read zero for A or for D. Without A they "
        "release more D, and without D they release almost none: D release needs D (D sustains D). L: D release blocked in hours 0–7, then (Pulse) a centered D pulse "
        "without direction at hour 8. N: only the marker commands read half the D.\n"
        "O: theory only. Gain of a small pattern of release after one pass of the feedback loop, by its number of poles. 0 poles is the uniform pattern. "
        "A pattern grows if its gain exceeds 1 (grey line). With A and C alone no pattern grows, because C cancels the uniform "
        "pattern and A is too weak for the others. P–S: the reduced model is 37 cells that follow the "
        "symbolic rule and exchange A and C through the computed spread of each ligand, with D shared. No parameter is fitted. P: first moment of A release, "
        f"median of worlds. Q: median contrast. Grey line, the contrast of 2 that defines onset (median onset: neural {onset('neural'):.0f} "
        f"h, symbolic {onset('symbolic'):.1f} h, model {onset('model'):.1f} h). Model worlds end with a full pole or none, and their median steps up near "
        "100 h, when the thirteenth of 24 reaches a full pole. R: each cell's contact readings are moved toward (0) or away from the tissue "
        "mean. S: the D reading is multiplied by the factor shown.\n"
        "Departures: the neural pole weakens after the first day (Q) because D raises the display of the inactive marker "
        f"(H), which the rule lacks. With half the D at its marker commands its late contrast is {late('only_surface_scale_D_0.5'):.1f} against "
        f"{late('native'):.1f} (N). In worlds that keep a pole, {sources('neural'):.2f} of its cells release at least half the strongest rate, "
        f"against {sources('symbolic'):.2f} in the rule. It does not need the count marker (K). Its responses to C and D are less steep (D, F). It also "
        "releases soluble B (local, long-lived), which the rule omits: with B hidden, its release of A rises from "
        f"{mean('release_late', 'neural'):.2f} to {np.mean(worlds['neural/hold_B_0']['release_late']):.2f} per h."),
        width=kit.RIGHT - kit.LEFT)
    return page
