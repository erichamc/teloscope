# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Core-shell assembly: the complete cell rule, evidence for each interaction, and the ring it predicts.

The symbolic policy is the revised rule refinements/aligned_core_shell_assembly.py (record in refinements/aligned_core_shell_assembly.md).
Data: pages/data/004.json and 004_worlds.csv, written by pages/analysis/model_core_shell_assembly.py from replays made with
pages/tools/sim.py and pages/analysis/study_core_shell_assembly.py. Every cut starts at hour 96. Worlds 67201-67212.

    python pages/tools/sim.py 004 --study pages/analysis/study_core_shell_assembly.py --probe --out <raw>/aligned/page
    python pages/tools/sim.py 004 --study pages/analysis/study_core_shell_assembly.py --arm neural --seeds $(seq 67201 67212) \
        --out <raw> --conditions native S_noAlevel S_holdA3.1 S_noAgrad S_noBgrad S_noCgrad S_noDgrad C_noCgrad \
        gap gap+S_noAlevel gap+S_noAgrad radius1.3 radius1.6 radius2.2 radius2.6 radius3.0 radius3.5 S_push0.02 \
        S_push0.04 S_push0.06 S_push0.08 S_push0.1 S_push0.14 S_holdA0.5 S_holdA1 S_holdA1.5 S_holdA2 S_holdA2.5 \
        S_holdA4 S_holdA5 S_Dgradx0.5 S_Dgradx2 S_Cgradx0.5 S_Cgradx2 S_noAgrad+S_noCgrad
    python pages/tools/sim.py 004 --study pages/analysis/study_core_shell_assembly.py --arm symbolic --seeds $(seq 67201 67212) \
        --out <raw>/aligned/page --conditions <the same list> C_noDgrad C_noCgrad+C_noDgrad S_meanA S_meanAgrad
    python pages/tools/sim.py 004 --study pages/analysis/study_core_shell_assembly.py --arm neural --seeds $(seq 67201 67212) \
        --out <raw>/aligned/page --conditions C_noDgrad C_noCgrad+C_noDgrad S_noCrelease S_noBrelease+C_noBrelease \
        S_holdB5.7 S_holdC1.33 S_holdD2.95 S_meanB S_meanBgrad S_meanB+S_meanBgrad S_meanA S_meanAgrad
    python pages/analysis/model_core_shell_assembly.py

with <raw> = analysis_outputs/survey_mechanism_pages/004 in the BioMARL checkout. The symbolic arm is the
policy registered for the task in refined_replays.json (pass --policy refinements/aligned_core_shell_assembly.py until it is
registered). Run each sim.py command in a few batches of about a dozen conditions.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, paired_stats, read
from pages import kit

CASE = "004"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Core cells move up C, which they make, and pack into a core",
    2: "Shell cells move down C, away from the core (symbolic rule; weak in the neural policy)",
    3: "Shell cells move up D, which all cells make, toward the tissue",
    4: "A shell cell's own A level sets a drift that all shell cells share: none near A = 3.1, one way below, the other way above",
    5: "Shell cells move down A in every direction, away from the core and from their neighbors",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 226), x=63, y=232, w=468, h=106, zoom=1.3)
EVIDENCE = dict(band=(360, 218), h=42,
                rows=[dict(letters=356, top=398, foot=462.5, w=50, x=[63, 169, 275, 381, 487]),
                      dict(letters=482, top=508, foot=572.5, w=50, x=[63, 151, 239, 327, 415, 503])])
DYNAMICS = dict(letters=596, band=(600, 114), top=640, h=50, foot=708.5, w=52, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 725, 737.5


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Three scenes: the distance from the core, the drift that own A sets, and movement away from A."""
    # 1. Two slopes set the distance. C falls steeply from the core, D gently.
    g.words(ax, 76, 6.5, "Distance from the core", color=g.MUTED)
    xs = np.linspace(12, 142, 120)
    g.curve(ax, xs, 35 - 22*np.exp(-(xs - 12)/125), "D")
    g.curve(ax, xs, 35 - 16*np.exp(-(xs - 12)/27), "C")
    g.line(ax, [12, 142], [36, 36])
    g.token(ax, 88, 17.5, "D", 3); g.words(ax, 114, 17.5, "D, from all cells", color=g.COLOR["D"])
    g.token(ax, 51, 27.4, "C", 3); g.words(ax, 78, 27.6, "C, from core cells", color=g.COLOR["C"])
    for dx, dy in ((-3, -2.6), (3, -2.6), (0, 2.8)):
        g.cell(ax, 17 + dx, 52 + dy, 3, "A", lw=.45)
    g.words(ax, 17, 62.5, "Core", color=g.MUTED)
    g.cell(ax, 52, 52, 3, "A", lw=.45)
    g.arrow(ax, (47.5, 52), (26.5, 52)); g.verb(ax, 37, 46.2, "Move up C"); numeral(ax, 37, 58.3, 1)
    g.cell(ax, 100, 52, 4.6, "B"); g.words(ax, 100, 62.5, "Shell", color=g.MUTED)
    g.arrow(ax, (94, 52), (72, 52)); g.verb(ax, 82, 46.2, "Move up D"); numeral(ax, 83, 58.3, 3)
    g.arrow(ax, (106, 52), (128, 52)); g.verb(ax, 121, 46.2, "Move down C"); numeral(ax, 117, 58.3, 2)
    g.words(ax, 76, 76, "Pull up D meets push down C at the ring", size=g.CAPTION)

    # 2. The cell sits in the A that it makes. That level sets a drift common to all shell cells.
    g.words(ax, 207, 6.5, "Shared drift of the shell", color=g.MUTED)
    g.cell(ax, 207, 56, 4.6, "B")
    g.arrow(ax, (207, 49.5), (207, 35)); g.verb(ax, 210.5, 43, "Make A", align="left")
    g.halo(ax, 207, 26, 7.5, "A"); g.cloud(ax, 207, 26, "A", label=None)
    g.words(ax, 207, 14.5, "Own A, local")
    g.arrow(ax, (214, 56), (251, 56), dashed=True); g.words(ax, 236, 64.5, "A < 3.1: drift\nin one direction")
    g.arrow(ax, (200, 56), (163, 56), dashed=True); g.words(ax, 178, 64.5, "A > 3.1: drift\nthe other way")
    g.bar(ax, (215.5, 27.5), (237, 52.6), g.COLOR["A"], rad=-.3); numeral(ax, 239.5, 35, 4)
    g.arrow(ax, (198.5, 27.5), (177, 52.2), g.COLOR["A"], rad=.3); numeral(ax, 174.5, 35, 4)
    g.words(ax, 207, 76, "No drift at A = 3.1, the level in the ring", size=g.CAPTION)

    # 3. A cell moves down A in every direction: away from the core and from its ring neighbors.
    g.words(ax, 310, 6.5, "Away from A, which all cells make", color=g.MUTED)
    angles = np.radians(np.linspace(-34, 34, 60))
    g.line(ax, 310 + 58*np.sin(angles), 100 - 58*np.cos(angles), dash_capstyle="butt", ls=(0, (1.2, 1.6)))
    spots = [(310 + 58*np.sin(np.radians(a)), 100 - 58*np.cos(np.radians(a))) for a in (-26, -6, 26)]
    g.halo(ax, 310, 66, 9, "A")
    for x, y in spots:
        g.halo(ax, x, y, 8, "A")
    for x, y in spots:
        g.cell(ax, x, y, 4.2, "B")
    for dx, dy in ((-6.2, 1.4), (0, 0), (6.2, 1.4)):
        g.cell(ax, 310 + dx, 65.5 + dy, 3, "A", lw=.45)
    g.arrow(ax, (303.3, 36.6), (301.8, 22)); g.arrow(ax, (309.6, 42.3), (325.5, 44.6))
    g.verb(ax, 331, 25, "Move down A"); numeral(ax, 313.5, 34, 5)
    g.words(ax, 279, 60.5, "A of neighbor")
    g.words(ax, 335, 67, "A of core")
    g.words(ax, 351, 57, "Ring", color=g.MUTED)
    g.words(ax, 310, 76, "A of core and neighbors repels", size=g.CAPTION)


def trio(worlds, conditions, metric, arms=("neural", "symbolic")):
    return {arm: np.column_stack([worlds[f"{arm}/{c}"][metric] for c in conditions]) for arm in arms}


def shaded(ax, x, curve, arm, **kwargs):
    style = dict(kit.STYLE[arm], **kwargs)
    ax.fill_between(x, curve["low"], curve["high"], color=style["color"], alpha=.14, lw=0)
    ax.plot(x, curve["mean"], **style)


def points(ax, x, values, arm):
    mean, low, high = paired_stats(np.asarray(values, float))
    style = kit.POINTS[arm]
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)


def build(number):
    data = read(kit.DATA/"004.json")
    worlds, probe, model, series = data["worlds"], data["probe"], data["model"], data["series"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Core cells must gather\nat the center. Shell cells\nmust surround them evenly.", color=kit.INK)
    page.note(kit.LEFT, 128, "Orange, core cells. Blue,\nshell cells. Both rows start\nfrom the same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-M. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")

    def panel(row, i, heading, n, xlabel, ylabel):
        r = e["rows"][row]
        page.letter(r["x"][i] - 30, r["letters"])
        return page.axes(r["x"][i], r["top"], r["w"], e["h"], heading, n, r["foot"], xlabel, ylabel)

    def curves(name):
        return {"symbolic": probe["symbolic"][name], "neural": probe["neural"][name]}

    ax = panel(0, 0, "Core cells\nclimb C", 1, "C slope, outward", "Outward speed (per h)")
    kit.response(ax, probe["grid_C"], curves("core_radial_by_C"))
    ax.set(xlim=(-2, 2), xticks=[-2, 0, 2], ylim=(-.22, .22), yticks=[-.2, 0, .2])

    ax = panel(0, 1, "Hiding C\nloosens the core", 1, "C slope at core cells", "Core radius")
    kit.paired(ax, trio(worlds, ["native", "C_noCgrad"], "core_radius"), ["Read", "Hidden"])
    ax.set(ylim=(.5, 1.25), yticks=[.5, 1])

    ax = panel(0, 2, "Shell descends C\nonly in the rule", 2, "C slope, outward", "Outward speed (per h)")
    kit.response(ax, probe["grid_C"], curves("shell_radial_by_C"))
    ax.set(xlim=(-2, 2), xticks=[-2, 0, 2], ylim=(-.22, .22), yticks=[-.2, 0, .2])

    ax = panel(0, 3, "Shell cells\nclimb D", 3, "D slope, outward", "Outward speed (per h)")
    kit.response(ax, probe["grid_D"], curves("shell_radial_by_D"))
    ax.set(xlim=(-2, 2), xticks=[-2, 0, 2], ylim=(-.22, .22), yticks=[-.2, 0, .2])

    ax = panel(0, 4, "Hiding D frees the shell.\nHiding C: rule only", 3, "Slope hidden from shell", "Shell radius")
    r = e["rows"][0]
    page.numeral(r["x"][4] + r["w"]/2 - 25*1.55 - 2 - 9.5, r["top"] - 6 - kit.LINE - 2 + kit.LINE/2, 2)
    kit.paired(ax, trio(worlds, ["native", "S_noCgrad", "S_noDgrad"], "shell_radius"), ["None", "C", "D"], width=.24)
    ax.set(ylim=(0, 5.2), yticks=[0, 2, 4])

    ax = panel(1, 0, "A below or above 3\nadds a drift", 4, "Sensed A", "Drift speed (per h)")
    kit.response(ax, probe["grid_level"], curves("shell_drift_by_A_level"))
    ax.set(xlim=(0, 6), xticks=[0, 3, 6], ylim=(-.07, .12), yticks=[0, .1])

    ax = panel(1, 1, "Without its A level\nthe shell leaves", 4, "A level read", "Shell travel (units)")
    kit.paired(ax, trio(worlds, ["native", "S_noAlevel", "S_holdA3.1"], "travel"), ["Real", "Zero", "Fixed"], width=.24)
    ax.set(ylim=(0, 7), yticks=[0, 3, 6])

    ax = panel(1, 2, "Shell cells move\ndown A, outward", 5, "A slope, outward", "Outward speed (per h)")
    kit.response(ax, probe["grid_A"], curves("shell_radial_by_A"))
    ax.set(xlim=(-4, 4), xticks=[-4, 0, 4], ylim=(-.1, .1), yticks=[-.1, 0, .1])

    ax = panel(1, 3, "Down A\nalong the ring", 5, "A slope along ring", "Speed along ring (per h)")
    kit.response(ax, probe["grid_A"], curves("shell_ring_by_A"))
    ax.set(xlim=(-4, 4), xticks=[-4, 0, 4], ylim=(-.1, .1), yticks=[-.1, 0, .1])

    ax = panel(1, 4, "Hiding the A slope\nshrinks the ring", 5, "A slope at shell", "Shell radius")
    kit.paired(ax, trio(worlds, ["native", "S_noAgrad"], "shell_radius"), ["Read", "Hidden"])
    ax.set(ylim=(1.2, 2.2), yticks=[1.5, 2])

    ax = panel(1, 5, "Outside the rule: neural\nshell needs the B slope", None, "B slope at shell", "Shell radius")
    kit.paired(ax, trio(worlds, ["native", "S_noBgrad"], "shell_radius"), ["Read", "Hidden"])
    ax.set(ylim=(0, 5.2), yticks=[0, 2, 4])

    # N-S. From the rule to the ring ----------------------------------------------------------------
    d = DYNAMICS
    page.band(*d["band"], "What the rule predicts for the shell, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    b = model["balance"]
    ax = plot(0, "Pull and push on a\nshell cell (computed)", "Distance from center", "Speed (per h)")
    ax.plot(b["radius"], b["pull"], color=g.COLOR["D"], lw=.9)
    ax.plot(b["radius"], b["push"], color=g.COLOR["C"], lw=.9)
    ax.plot(b["radius"], b["push_A"], color=g.COLOR["A"], lw=.9)
    ax.text(2.15, .275, "Push\ndown C", color=g.COLOR["C"], fontsize=5, va="center", linespacing=1.05)
    ax.text(3.25, .15, "Pull\nup D", color=g.COLOR["D"], fontsize=5, va="center", linespacing=1.05)
    ax.text(3.4, .275, "Push\ndown A", color=g.COLOR["A"], fontsize=5, va="center", linespacing=1.05)
    ax.plot([b["ring_radius"]]*2, [0, np.interp(b["ring_radius"], b["radius"], b["pull"])], **kit.STYLE["theory"])
    ax.set(xlim=(1, 4.5), xticks=[1, 2, 3, 4], ylim=(0, .32), yticks=[0, .15, .3])

    ax = plot(1, "A displaced shell\nreturns to the ring", "Time since move (h)", "Shell radius")
    hours = np.arange(96)
    for start in ("1.3", "3.0"):
        for arm in ("neural", "symbolic"):
            shaded(ax, hours, series[f"{arm}/radius{start}/radius"], arm)
        ax.plot(np.arange(97), model[f"radius{float(start):g}"], **kit.STYLE["theory"])
    ax.set(xlim=(0, 96), xticks=[0, 48, 96], ylim=(1.2, 3.1), yticks=[1.5, 2, 2.5, 3])

    ax = plot(2, "Ring radius against\ngain on the D slope", "D slope read (× true)", "Shell radius")
    ax.axhspan(0, 1., color="#d9dcde", lw=0, zorder=0)
    ax.text(2.6, .5, "Core", fontsize=5, ha="right", va="center", color=MUTED)
    ax.plot(model["gain_d"]["gain"], model["gain_d"]["radius"], **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        points(ax, [.5, 1, 2], trio(worlds, ["S_Dgradx0.5", "native", "S_Dgradx2"], "shell_radius")[arm], arm)
    ax.set(xscale="log", xlim=(.4, 2.6), ylim=(0, 4), yticks=[0, 2, 4])
    ax.set_xticks([.5, 1, 2], ["0.5", "1", "2"])
    ax.minorticks_off()

    ax = plot(3, "Shell travel against\nthe A level it reads", "A level read by shell", "Shell travel (units)")
    levels = [0, .5, 1, 1.5, 2, 2.5, 3.1, 4, 5]
    names = ["S_noAlevel"] + [f"S_holdA{a:g}" for a in levels[1:]]
    ax.plot(model["hold_A"]["level"], model["hold_A"]["travel"], **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        points(ax, levels, trio(worlds, names, "travel")[arm], arm)
    ax.set(xlim=(-.3, 5.6), xticks=[0, 3, 5], ylim=(0, 10.5), yticks=[0, 5, 10])

    ax = plot(4, "Ring survives a drift\nbelow the largest pull", "Drift added to shell (per h)", "Shell cells in ring (%)")
    pushes = [0, .02, .04, .06, .08, .1, .14]
    names = ["native"] + [f"S_push{u:g}" for u in pushes[1:]]
    ax.plot(model["push"]["push"], 100*np.array(model["push"]["in_ring"]), **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        points(ax, pushes, 100*trio(worlds, names, "in_ring")[arm], arm)
    slope = max(np.abs(b["pull"][i])/.18 for i, r in enumerate(b["radius"]) if r > b["ring_radius"])
    for value, color in ((b["strongest_pull"], kit.THEORY), (probe["slopes"]["neural_shell_D"]*slope, NEURAL)):
        ax.scatter(value, 108, s=10, marker="v", fc=color, ec="none", clip_on=False, zorder=5)
    ax.set(xlim=(-.005, .145), xticks=[0, .07, .14], ylim=(0, 104), yticks=[0, 50, 100])
    ax.set_xticklabels(["0", "0.07", "0.14"])

    ax = plot(5, "Gaps opened in the\nring close again", "Time since gaps (h)", "Ring sectors filled")
    hours = np.arange(96)
    for arm in ("neural", "symbolic"):
        shaded(ax, hours, series[f"{arm}/gap/sectors"], arm)
    ax.plot(np.arange(97), model["gap"], **kit.STYLE["theory"])
    ax.set(xlim=(0, 96), xticks=[0, 48, 96], ylim=(9, 16.3), yticks=[10, 13, 16])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    s = probe["slopes"]
    w = lambda arm, condition, metric: np.mean(worlds[f"{arm}/{condition}"][metric])
    gain = lambda name: f"{s[name]:.3f}".replace("-", "−")
    ratios = [s[f"symbolic_{k}"]/s[f"neural_{k}"] for k in ("core_C", "shell_C", "shell_D")]
    page.legend((
        "Lengths are in world units (cell diameter 0.5, world 10 × 10). C, E, F, H, J, K: mean movement of 2,000 recorded cells when one sensed slope or level is replaced, read along the same direction. "
        f"Gains per unit slope: neural {gain('neural_core_C')} (C), {gain('neural_shell_C')} (E), {gain('neural_shell_D')} (F), {gain('neural_shell_A_radial')} (J), {gain('neural_shell_A_ring')} (K). "
        f"Rule: {gain('symbolic_core_C')}, {gain('symbolic_shell_C')}, {gain('symbolic_shell_D')}, {gain('symbolic_shell_A_radial')}, {gain('symbolic_shell_A_ring')}. "
        "The rule's gain in J and K was set from the neural response. H: the drift has one direction in the world, the same for every shell cell. "
        "D, G, I, L, M: 12 matched worlds. From hour 96 the named input of that movement is set to zero or, for Fixed, to 3.1. Measured over hours 144–191. "
        "Radius, mean distance from the core center. Travel, displacement of the shell relative to the core in 96 h.\n"
        f"Where the neural policy departs from the rule: its shell barely reads the C slope (E, G), its gains on the C and D slopes are {min(ratios):.0f} to {max(ratios):.0f} times smaller (C, E, F), "
        f"hiding the A slope thins its ring ({w('neural', 'native', 'sectors'):.1f} to {w('neural', 'S_noAgrad', 'sectors'):.1f} of 16 sectors; symbolic "
        f"{w('symbolic', 'native', 'sectors'):.1f} to {w('symbolic', 'S_noAgrad', 'sectors'):.1f}), it needs the slope of a fourth ligand, B (M), which all neural cells release, "
        "and its shell cells also release C. The symbolic core gathers later (A).\n"
        "N–S: the reduced model is 16 point shell cells that follow the rule around a fixed packed core, with ligands spread as in the simulator. No parameter is fitted to either tissue. "
        f"N: 0.18 × D slope balances 0.145 × C slope plus 0.015 × A slope at {b['ring_radius']:.2f} (dotted line). Simulated ring radius: neural {w('neural', 'native', 'shell_radius'):.2f}, "
        f"symbolic {w('symbolic', 'native', 'shell_radius'):.2f}. "
        "O: shell placed at radius 1.3 or 3.0. P: shell movement reads the D slope times the factor shown. Grey, inside the core. "
        f"Q: shell movement reads the A level shown from hour 96 (real level: travel {w('neural', 'native', 'travel'):.2f} neural, {w('symbolic', 'native', 'travel'):.2f} symbolic). "
        f"R: a drift is added to every shell cell. Triangles, largest inward speed beyond the ring: {b['strongest_pull']:.3f} per h in the rule (black), "
        f"{s['neural_shell_D']*slope:.3f} with the neural D gain of F (blue). "
        "S: shell turned into two 120° arcs at hour 96. Sectors filled: those, of 16 around the center, with a shell cell 1.1–2.8 from it. "
        "O–S: 12 worlds per policy. Bands and bars, 95% intervals."), width=kit.RIGHT - kit.LEFT)
    return page
