# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Noisy migration: the complete cell rule, evidence for each interaction, and the motion of the group.

The symbolic policy is refinements/noisy_migration.py. The revisions tested for it were rejected
(refinements/aligned_noisy_migration.md).

Data: pages/data/109.json, 109_worlds.csv and 109_fields.json. In the survey_mechanisms folder,

    python pages/analysis/measure.py noisy_migration

replays both policies with pages/tools/sim.py and pages/analysis/study_noisy_migration.py, and
pages/analysis/model_noisy_migration.py computes the reduced model and writes the data. The page is then drawn from
them. measure.py lists every condition and its worlds.

Every condition is replayed in 12 matched worlds (67201 to 67212). The conditions that test steering along each
arena axis (panels E, K and their notes) are defined in pages/analysis/align_noisy_migration.py. Steering on tagged
ligand is measured by pages/analysis/tags_noisy_migration.py. The signals drawn in panel B come from
pages/analysis/fields_noisy_migration.py.
"""
from matplotlib.lines import Line2D
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, paired_stats, read
from pages import kit

CASE = "109"
GRADED = {**kit.STYLE["theory"], "color": NEURAL, "lw": .8}      # the reduced model with the neural steering response
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Source evidence (ligand A and its local variation) closes uptake of B and D",
    2: "Release escapes at the front and is recaptured at the rear, so B and D are highest toward the source",
    3: "Cells move up the gradients of D and B",
    4: "D reopens uptake, so the source evidence needed rises with D",
    5: "B closes its own uptake",
    6: "Cells take up A, which steepens its fall across the group",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60, frame=64)
RULE = dict(letter=(kit.LEFT, 214), x=kit.LEFT, y=222, w=529, h=134, zoom=1.)
COLUMNS = [63, 151, 239, 327, 415, 503]
EVIDENCE = dict(band=(369, 222), w=52, h=44,
                response=dict(letters=365, top=409, foot=471.5),
                cut=dict(letters=493, top=523, foot=585.5))
MOTION = dict(letters=601, band=(605, 118), top=645, h=52, foot=715.5, w=52)
KEY, NOTES = 733, 742


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=5.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.5))


# Cell-rule drawing: four scenes in page points. The curves are cuts through the reduced model (fields_noisy_migration.py).
SCENES = dict(problem=(0, 121), rule=(136, 121), result=(272, 121), control=(408, 121))      # left edge, width
SPAN = (2.4, 9.75)                  # the stretch of the line to the source that a scene shows, in length units
GROUND, PEAK = 71, 28               # canvas y of the zero of a signal, and of its highest value
HEAD = 7.


def heading(ax, scene, words):
    ax.text(SCENES[scene][0], 9, words, fontsize=HEAD, ha="left", va="center", color=kit.INK, linespacing=1.15)


def source_star(ax, x, y):
    ax.plot(x, y, marker="*", ms=8.5, mfc=g.COLOR["A"], mec=kit.INK, mew=.4, zorder=5)


def side_view(ax, scene, data, ligand, state, reading, top=None):
    """One ligand as a height above the ground, the row of cells that senses it, and where it rises at each cell."""
    left, width = SCENES[scene]
    scale = width/(SPAN[1] - SPAN[0])
    across = lambda x: left + (np.asarray(x) - SPAN[0])*scale
    x = np.array(data["x"])
    shown = (x > SPAN[0]) & (x < SPAN[1])
    level = np.array(state[ligand])[shown]
    height = lambda values: (GROUND - PEAK)*np.asarray(values)/(top or level.max())
    x, color = across(x[shown]), g.COLOR[ligand]
    if ligand == "A":           # one bar per grid cell, as noisy as the cells sense it. Square root, so that weak A shows
        ax.bar(x, -(GROUND - PEAK)*np.sqrt(level/level.max()), bottom=GROUND, width=10/64*scale*.8, color=color, lw=0, zorder=1)
    else:
        ax.fill_between(x, GROUND, GROUND - height(level), color=color, alpha=.35, lw=0, zorder=1)
        ax.plot(x, GROUND - height(level), color=color, lw=1.1, zorder=2)
    g.line(ax, [left, left + width], [GROUND, GROUND], lw=.5)
    for c, (toward, side) in zip(across(state[ligand + "_cells"]), state[ligand + "_rises"]):
        g.cell(ax, c, GROUND + 6, .25*scale - .2, lw=.5)
        dx, dy = 3.4*toward, 3.4*side
        g.arrow(ax, (c - dx, GROUND + 16 + dy), (c + dx, GROUND + 16 - dy), color, lw=.9)      # canvas y runs down
    source_star(ax, across(data["source"]), GROUND + 6)
    g.words(ax, left, GROUND + 26, reading, size=kit.TEXT, align="left")
    return across, lambda values: (x, GROUND - height(np.asarray(values)[shown]))


def rule(ax):
    """What A tells a cell, what each cell does about it, what that does to the group, and the control."""
    data = read(kit.DATA/"109_fields.json")
    native, control = data["native"], data["no_uptake"]
    label = lambda x, y, words, **kw: g.words(ax, x, y, words, size=kit.TEXT, **kw)

    # 1. The problem: the level of A is readable, its direction is not.
    heading(ax, "problem", "The level of A reflects distance to the\nsource, but its gradient is unreliable")
    left = SCENES["problem"][0]
    across, _ = side_view(ax, "problem", data, "A", native, "Sensed A gradient: nearly random")
    label(left + 1, 33, "A, noisy cue\nfrom the source", color=g.COLOR["A"], align="left")
    label(across(data["source"]), GROUND + 16, "Source")

    # 2. The rule: every cell secretes D, and the level of A sets how much of it the cell takes up.
    heading(ax, "rule", "All cells secrete a signal, D.\nCells that sense low A take it up")
    left = SCENES["rule"][0]
    far, near, y = left + 33, left + 93, 60
    few, many = [(0, 0)], [(-10, 0), (-5, 2.5), (0, 0), (5, 2.5), (10, 0), (0, 5)]
    for x, spots, words, reach in ((far, few, "Far cell: low A", 0), (near, many, "Near cell: high A", 10)):
        g.cell(ax, x, y, 8.5)
        g.arrow(ax, (x - 4.5, y - 10.5), (x - 4.5, y - 22), lw=.9)
        g.verb(ax, x - 7.5, y - 16, "Secrete", align="right", size=kit.TEXT)
        for dx, dy in spots:
            g.token(ax, x + dx, y + 14.5 + dy, "A", size=3.4)
        label(x + reach + 4, y + 14.5, "A", color=g.COLOR["A"], align="left", weight="bold")
        label(x, GROUND + 26, words)
    g.arrow(ax, (far + 4.5, y - 22), (far + 4.5, y - 10.5), lw=.9)
    g.verb(ax, far + 7.5, y - 16, "Take\nup", align="left", size=kit.TEXT)
    numeral(ax, far + 14.5, y - 3.5, 1)
    for dx in (-3, 3):
        g.token(ax, far + dx, y - 27.5, "D", size=3.4)
    for dx, dy in ((-9, 0), (-3, 0), (3, 0), (9, 0), (-6, -5.6), (0, -5.6), (6, -5.6), (-3, -11.2), (3, -11.2)):
        g.token(ax, near + dx, y - 27.5 + dy, "D", size=3.4)
    label(far + 7.5, y - 27.5, "D", color=g.COLOR["D"], align="left", weight="bold")
    label(near + 13.5, y - 27.5, "D", color=g.COLOR["D"], align="left", weight="bold")
    label(near + 2, y - 16, "Low\nuptake", align="left")

    # 3. The result, now and once the group has nearly arrived, at one scale.
    heading(ax, "result", "D forms a gradient toward the source\nthat moves with the migrating group")
    left = SCENES["result"][0]
    across, trace = side_view(ax, "result", data, "D", native, "Cells migrate up the D gradient",
                              top=max(native["D_later"]))
    ax.plot(*trace(native["D_later"]), color=g.COLOR["D"], lw=.9, ls=(0, (3, 2)), zorder=2)
    label(left + 1, 33, "D, guidance signal\npooled from all cells", color=g.COLOR["D"], align="left")
    label(across(7.75), 29, "Later", color=g.COLOR["D"], align="right")
    label(across(4.6), GROUND - 4.2, "High uptake")      # what the rear and the front cells do
    label(across(7.3), GROUND - 4.2, "Low uptake")
    numeral(ax, across(7.3), 56.5, 2)
    g.arrow(ax, (across(7.68), GROUND + 6), (across(8.4), GROUND + 6), lw=1.1)
    numeral(ax, across(8.05), GROUND + 15, 3)

    # 4. The control.
    heading(ax, "control", "Without uptake, D would peak at the\ngroup center and stall migration")
    side_view(ax, "control", data, "D", control, "The D gradient points to the center")
    times = max(control["D"])/max(native["D"])
    label(sum(SCENES["control"]), 33, f"{times:.0f}-fold higher\nthan with uptake", color=g.COLOR["D"], align="right")

    # The rest of the rule, numbered as in the evidence panels.
    g.line(ax, [0, 529], [107, 107], color=kit.GREY, lw=.4)
    label(0, 116, "Additional interactions", align="left", weight="bold")
    label(0, 123.4, "Evidence for 1–6 in C–N", align="left", color=kit.MUTED)
    for x, n, words in ((98, 4, "High D increases uptake, so a higher\nlevel of A is needed to reduce uptake"),
                        (246, 5, "A second signal, B, acts like D over shorter\ndistances and also reduces its own uptake"),
                        (410, 6, "Cells also take up A, which further\nlowers A far from the source")):
        numeral(ax, x, 119.6, n)
        label(x + 7, 119.6, words, align="left")


def build(number):
    data = read(kit.DATA/"109.json")
    worlds, dose, axis = data["worlds"], data["dose"], data["axis"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"], frame=FILM["frame"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Cells must reach the source of\nligand A and stay within two\nlength units of it. Every reading\n"
                            "of A carries strong noise.", color=kit.INK)
    page.note(kit.LEFT, 135, "Orange, cells. Blue, source. Glow,\nligands in the medium. Both rows\nstart from the same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule: cells convert a noisy cue, A, into a reliable guidance signal, D")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-N. Evidence: a response and an intervention for each numbered interaction ---------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction: what a cell does (upper row) and what happens without it (lower row)")

    def panel(row, i, heading, n, xlabel, ylabel=None):
        r = e[row]
        page.letter(COLUMNS[i] - 30, r["letters"])
        return page.axes(COLUMNS[i], r["top"], e["w"], e["h"], heading, n, r["foot"], xlabel, ylabel)

    def closed(ax, x, name, ligands):
        for ligand in ligands:
            for arm in ("symbolic", "neural"):
                y = 100*np.array(dose[f"{arm}_closed_{ligand}_by_{name}"])
                if arm == "neural":
                    ax.plot(x, y, **{**kit.POINTS["neural"], "ms": 2.2})
                else:
                    ax.plot(x, y, **kit.STYLE[arm])
        ax.set(ylim=(-3, 100), yticks=[0, 50, 100])

    def late(condition, arm):
        return 100*np.array(worlds[f"{arm}/{condition}"]["late"])

    def cut(ax, conditions, labels):
        kit.paired(ax, {arm: np.column_stack([late(c, arm) for c in conditions]) for arm in ("neural", "symbolic")}, labels)
        ax.set(ylim=(-3, 103), yticks=[0, 50, 100])

    # Upper row: the response exists.
    ax = panel("response", 0, "Source evidence\ncloses uptake", 1, "Source evidence", "Uptake closed (%)")
    closed(ax, np.array(dose["h_grid"]), "h", "BD")
    ax.set(xlim=(-.1, 3.1), xticks=[0, 1.5, 3])
    ax.text(.05, 92, "D uptake", fontsize=5, va="center")
    ax.text(1.75, 22, "B uptake", fontsize=5, va="center")

    ax = panel("response", 1, "Net release is larger\nat the front", 2, "Third of the group", "Net release (per h)")
    net = lambda arm, side: np.array(worlds[f"{arm}/native"][f"net_B_{side}"]) + np.array(worlds[f"{arm}/native"][f"net_D_{side}"])
    kit.paired(ax, {arm: np.column_stack([net(arm, "front"), net(arm, "rear")]) for arm in ("neural", "symbolic")}, ["Front", "Rear"])
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.set(ylim=(-.02, .16), yticks=[0, .1])

    # The rule climbs the D gradient along both arena axes. The neural policy does so along x only.
    ax = panel("response", 2, "Neural cells climb\nD along x, not y", 3, "D gradient (per length)", "Velocity (per h)")
    grid = np.array(axis["g_grid"])
    for along, tone in (("x", 1.), ("y", .45)):
        ax.plot(grid, axis[f"symbolic_{along}"], **{**kit.STYLE["symbolic"], "alpha": tone})
        ax.plot(grid, axis[f"neural_{along}"], **{**kit.POINTS["neural"], "ms": 2.2, "alpha": tone})
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(-.65, .65), xticks=[-.5, 0, .5], ylim=(-.15, .15), yticks=[-.1, 0, .1])
    ax.text(.69, axis["neural_x"][-1], "x", fontsize=6, va="center", clip_on=False, color=NEURAL)
    ax.text(.69, axis["neural_y"][-1] + .025, "y", fontsize=6, va="center", clip_on=False, color=NEURAL, alpha=.6)
    ax.text(.12, -.095, "Rule,\nx and y", fontsize=5, va="center", color=kit.STYLE["symbolic"]["color"])

    ax = panel("response", 3, "D reopens\nuptake", 4, "Sensed D", "Uptake closed (%)")
    closed(ax, np.array(dose["d_grid"]), "D", "BD")
    ax.set(xlim=(-.1, 3.1), xticks=[0, 1.5, 3])
    ax.text(1.3, 62, "D uptake", fontsize=5, va="center")
    ax.text(1.3, 17, "B uptake", fontsize=5, va="center")

    ax = panel("response", 4, "B closes\nits own uptake", 5, "Sensed B", "B uptake closed (%)")
    closed(ax, np.array(dose["b_grid"]), "B", "B")
    ax.set(xlim=(-.15, 4.15), xticks=[0, 2, 4])

    ax = panel("response", 5, "Uptake steepens\nthe fall of A", 6, "A uptake", "Evidence, front ÷ rear")
    ratio = lambda c, arm: np.array(worlds[f"{arm}/{c}"]["h_front"])/np.array(worlds[f"{arm}/{c}"]["h_rear"])
    kit.paired(ax, {arm: np.column_stack([ratio("native", arm), ratio("no_A_uptake", arm)]) for arm in ("neural", "symbolic")},
               ["On", "Off"])
    ax.set(ylim=(0, 14), yticks=[0, 5, 10])

    # Lower row: cells near the source late in the run, with one reading or action changed.
    ax = panel("cut", 0, "Uptake blind to A:\nno migration", 1, "A read by uptake", "Cells near source (%)")
    cut(ax, ["native", "blind_uptake"], ["Real", "None"])
    ax = panel("cut", 1, "Uptake swapped\namong cells", 2, "Uptake commands", "Cells near source (%)")
    cut(ax, ["native", "relocate"], ["Own", "Swapped"])
    ax = panel("cut", 2, "Neural cells need\nonly D along x", 3, "Gradient hidden", "Cells near source (%)")
    hidden = {arm: np.column_stack([late("native", arm), late("no_grad_B", arm), late("no_grad_D", arm),
                                    *(100*np.array(axis["worlds"][f"{arm}/no_grad_D{along}"]) for along in "yx")])
              for arm in ("neural", "symbolic")}
    kit.paired(ax, hidden, ["None", "B", "D", "Dy", "Dx"], lines=False)
    ax.set(ylim=(-3, 103), yticks=[0, 50, 100])
    ax.tick_params(axis="x", labelsize=5.4)
    ax = panel("cut", 3, "Fixed D reading:\nfewer cells arrive", 4, "D read by uptake", "Cells near source (%)")
    cut(ax, ["native", "low_D_uptake", "high_D_uptake"], ["Real", "0.15", "1.9"])
    ax = panel("cut", 4, "Not needed\nfor arrival", 5, "B read by B uptake", "Cells near source (%)")
    cut(ax, ["native", "no_B_uptake"], ["Real", "Zero"])
    ax = panel("cut", 5, "Without A uptake\nfewer cells arrive", 6, "A uptake", "Cells near source (%)")
    cut(ax, ["native", "no_A_uptake"], ["On", "Off"])

    # O-T. From the rule to the motion of the group -------------------------------------------------
    d = MOTION
    page.band(*d["band"], "What the rule predicts for the group, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(COLUMNS[i] - 30, d["letters"])
        return page.axes(COLUMNS[i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    medium = data["medium"]
    ax = plot(0, "Open uptake takes a cell's\nrelease back (computed)", "Uptake command", "Release taken back (%)")
    ax.plot(medium["u"], 100*np.array(medium["rho"]), color=kit.THEORY, lw=1.)
    ax.axvline(.06, color=kit.GREY, lw=.4, zorder=0)
    ax.text(.04, 78, "Closed", fontsize=5, ha="right", color=MUTED)
    ax.set(xscale="log", xlim=(.002, 1), xticks=[.01, .1, 1], xticklabels=["0.01", "0.1", "1"],
           ylim=(-3, 103), yticks=[0, 50, 100])
    ax.minorticks_off()

    profile = data["profile"]
    ax = plot(1, "D across\nthe group", "Position toward source", "Sensed D")
    for arm in ("neural", "symbolic"):
        ax.plot(profile["x"], profile[arm]["D"], **kit.STYLE[arm])
    ax.plot(profile["x"], profile["model"]["D"], **kit.STYLE["theory"])
    ax.set(xlim=(-2.2, 2.2), xticks=[-2, 0, 2], ylim=(0, 1.2), yticks=[0, .5, 1])

    ax = plot(2, "The relay gives the\ndirection that A lacks", "Gradient of", "Alignment with source")
    aligned = lambda arm: np.column_stack([worlds[f"{arm}/native"][f"cosine_{x}"] for x in "ABD"])
    kit.paired(ax, {arm: aligned(arm) for arm in ("neural", "symbolic")}, ["A", "B", "D"], lines=False)
    for i, value in enumerate(aligned("model").mean(axis=0)):
        ax.plot([i - .32, i + .32], [value, value], **kit.STYLE["theory"])
    ax.set(ylim=(0, 1), yticks=[0, .5, 1])

    time = data["time"]
    hours = np.array(time["hours"])
    ax = plot(3, "Distance of the group\nfrom the source", "Time (h)", "Median distance")
    for arm in ("neural", "symbolic"):
        kit.band_line(ax, hours, time[arm]["distance"], arm)
    ax.plot(hours, np.mean(time["model"]["distance"], axis=0), **kit.STYLE["theory"])
    ax.axhline(2, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(0, 256), xticks=[0, 128, 256], ylim=(0, 4.2), yticks=[0, 2, 4])

    scan = data["scan"]

    def scan_panel(i, heading, xlabel, name, key, floor):
        ax = plot(i, heading, xlabel, "Cells near source (%)")
        where = lambda s: np.log10(np.maximum(np.asarray(s, float), floor))      # zero sits at the left edge
        ax.plot(where(scan[name]), 100*np.array(scan[f"model_{name}"]), **kit.STYLE["theory"])
        if name == "uptake":
            ax.plot(where(scan[name]), 100*np.array(scan["graded_uptake"]), **GRADED)
        tested = scan[f"tested_{name}"]
        for arm in ("neural", "symbolic"):
            values = np.column_stack([late("native" if s == 1 else f"{key}{s:g}", arm) for s in tested])
            mean, low, high = paired_stats(values)
            style = kit.POINTS[arm]
            ax.errorbar(where(tested), mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                        ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)
        ax.set(ylim=(-3, 103), yticks=[0, 50, 100])
        return ax, where

    ax, where = scan_panel(4, "Arrival against\nuptake strength", "B, D uptake (×)", "uptake", "uptake_x", .001)
    ax.set(xlim=(-3.15, 1.6), xticks=where([0, .1, 10]), xticklabels=["0", "0.1", "10"])
    ax, where = scan_panel(5, "Arrival against\nthe A reading", "A reading (×)", "reading", "source_x", .03)
    ax.set(xlim=(-1.65, 1.02), xticks=where([0, .25, 4]), xticklabels=["0", "0.25", "4"])

    # Key and measurement notes -----------------------------------------------------------------
    end = page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                                   ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                                   ("line", "theory", "Reduced model")])
    page.fig.add_artist(Line2D([page.fx(end), page.fx(end + 12)], [page.fy(KEY - 2)]*2, transform=page.fig.transFigure, **GRADED))
    page.text(end + 15, KEY, "Reduced model with neural steering", color=NEURAL)
    model, tags = data["model"], data["tags"]
    share = lambda c, arm: 100*float(np.mean(worlds[f"{arm}/{c}"]["late"]))
    hid = lambda key: 100*float(np.mean(axis["worlds"][key]))
    closed = [100*axis["neural_closed_D_by_gradDy"][i] for i in (0, -1)]
    page.legend((
        "B: the symbolic policy. Heights are levels along the line through the middle of the group to the source, from the reduced model of P–T, at hour 72 and "
        "(dashed) hour 144. A: one hour of a typical run, one bar per grid cell, square-root scale. D: means of 12 runs. The two curves of the third drawing share "
        "one scale and the fourth drawing has its own. Small arrows: direction of the sensed gradient at a cell, with the source to the right. The front cell is past "
        "the peak of D and turns back to it. Uptake: endocytosis. Fourth drawing: no uptake of B and D (the zero of S). "
        "The neural policy climbs D along one arena axis only (E, K). Colors differ from A, where cells are orange and the source is blue.\n"
        "Source evidence: the sensed level of A plus its change over one grid cell. Uptake closed: command below 0.06. Cells near source: within 2 length "
        "units, hours 129–256. C, E–G: 2,000 recorded cell states with one sensed input replaced, six draws each. D, H–N: 12 matched worlds, grey lines "
        "join a world, bars are 95% intervals. D, H: front and rear are the thirds of the cells nearest to and farthest from the source, hours 17–96. "
        "D: B plus D released minus taken up, per cell. J: each cell uses the uptake commands of another cell. L: uptake reads a fixed low or high level of D. "
        f"Steering on other cells' ligand alone gave {100*np.mean(tags['others_all']):.0f}% and on a cell's own ligand alone "
        f"{100*np.mean(tags['self_all']):.0f}% (neural, 8 worlds, audit).\n"
        "E: velocity along one arena axis against the D gradient imposed along that axis. K: gradient hidden from steering (Dy, Dx: only the y or the x "
        "component of the D gradient), means over 12 worlds. The rule steers on the gradient along both axes. The neural policy steers on it along x only. Its velocity along y "
        f"follows the number of cells it touches and the level of D (contact sum hidden from steering: {hid('neural/no_contact_sum'):.0f}% arrive), and the "
        f"y gradient acts through D uptake (closed in {closed[0]:.0f}% of cell states at a y gradient of −0.6, {closed[1]:.0f}% at +0.6. Hidden from uptake: "
        f"{hid('neural/uptake_no_Dy'):.0f}% arrive). The rule keeps {share('no_grad_D', 'symbolic'):.0f}% on the B gradient alone. It also steers away from "
        "contacts, and the neural cell climbs a B gradient a fifth to a third as fast as a D gradient (neither drawn). Neural cells that lose the "
        f"group drift toward +y (up in A): {100*axis['stragglers']['share']:.0f}% of cells never arrive.\n"
        "O: share of its own release that a cell takes back within the hour, from the capped uptake of the simulator. P–T: the reduced model holds the 32 cells "
        "as a close-packed disc that follows the symbolic chemistry on the simulation grid and moves at the mean commanded velocity times "
        f"{model['transmission']:.2f}, the share that contact lets through. No parameter is fitted. P: hours 33–96, along the line to the source. "
        "Q: mean cosine between a sensed gradient and the direction to the source, cells farther than 2 units, hours 17–96. "
        f"R: bands, 95% intervals over 12 worlds. Half of the cells are near the source after {model['half_time']['model']:.0f} h (model), "
        f"{model['half_time']['symbolic']:.0f} h (symbolic) and {model['half_time']['neural']:.0f} h (neural). S, T: uptake commands or readings of A "
        "multiplied by the factor on the axis, 1 is unchanged. S: blue dotted, the model with the graded steering of the neural policy (E) and its looser "
        f"packing (contact lets through {data['graded_motor']['transmission']:.2f}), both measured in unchanged worlds."),
        width=kit.RIGHT - kit.LEFT)
    return page
