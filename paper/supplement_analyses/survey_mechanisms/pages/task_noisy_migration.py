# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Noisy migration: the complete cell rule, evidence for each interaction, and the motion of the group.

Data: pages/data/109.json and 109_worlds.csv, written by pages/analysis/model_noisy_migration.py from replays made with
pages/tools/sim.py and pages/analysis/study_noisy_migration.py. Steering on tagged ligand: audit resolution/109.

    python pages/tools/sim.py 109 --study pages/analysis/study_noisy_migration.py --probe --out <raw>
    python pages/tools/sim.py 109 --study pages/analysis/study_noisy_migration.py --arm neural symbolic \
        --conditions native relocate blind_uptake low_D_uptake high_D_uptake no_B_uptake no_grad_D no_grad_B \
        no_grad no_A_uptake --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 109 --study pages/analysis/study_noisy_migration.py --arm neural symbolic \
        --conditions uptake_x0 uptake_x0.003 uptake_x0.01 uptake_x0.03 uptake_x0.1 uptake_x0.3 uptake_x3 \
        uptake_x10 uptake_x30 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 109 --study pages/analysis/study_noisy_migration.py --arm neural symbolic \
        --conditions source_x0 source_x0.1 source_x0.25 source_x0.5 source_x2 source_x4 source_x8 \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/analysis/model_noisy_migration.py

Steering along each arena axis (panels H, N and their notes), with the study file pages/analysis/align_noisy_migration.py:

    python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py --probe --out <raw>/aligned
    python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py --arm neural symbolic \
        --conditions no_grad_Dx no_grad_Dy no_contact_sum no_contact_dir --seeds $(seq 67201 67212) --out <raw>/aligned
    python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py --arm neural \
        --conditions uptake_no_Dy chem_no_y --seeds $(seq 67201 67212) --out <raw>/aligned
    python pages/analysis/model_noisy_migration.py axis

with <raw> = analysis_outputs/survey_mechanism_pages/109 in the BioMARL checkout.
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
    2: "D reopens uptake, so the source evidence needed rises with D",
    3: "B closes its own uptake",
    4: "Cells take up A, which steepens its fall across the group",
    5: "Release escapes at the front and is recaptured at the rear, so B and D are highest toward the source",
    6: "Cells move up the gradients of D and B",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60, frame=64)
RULE = dict(letter=(kit.LEFT, 214), x=63, y=220, w=468, h=121, zoom=1.3)
COLUMNS = [63, 151, 239, 327, 415, 503]
EVIDENCE = dict(band=(363, 222), w=52, h=44,
                response=dict(letters=359, top=403, foot=465.5),
                cut=dict(letters=487, top=517, foot=579.5))
MOTION = dict(letters=595, band=(599, 118), top=639, h=52, foot=709.5, w=52)
KEY, NOTES = 727, 736


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Two scenes: what sets one cell's uptake, and what that does across the group."""
    # 1. A cell releases B and D all the time. Uptake decides whether they stay outside.
    g.words(ax, 68, 6, "Each cell, every hour", color=g.MUTED)
    g.cell(ax, 20, 31, 7)
    g.arrow(ax, (28.5, 28), (96, 28)); g.verb(ax, 62, 23, "Release B, D")
    g.cloud(ax, 106, 23, "B", label=None); g.words(ax, 112.5, 23, "B, local", align="left")
    g.cloud(ax, 106, 39, "D", label=None); g.words(ax, 112.5, 39, "D, broad", align="left")
    g.arrow(ax, (97, 38), (27, 38.5), rad=-.5); g.verb(ax, 62, 45.5, "Take up B, D")
    g.cloud(ax, 30, 73, "A", label=None); g.words(ax, 34, 81, "A, broad, from the source")
    g.bar(ax, (33, 67), (41.5, 57.5), g.COLOR["A"]); numeral(ax, 31, 60.5, 1)
    g.token(ax, 65, 74, "D"); g.words(ax, 70, 74, "D", align="left")
    g.arrow(ax, (65, 69.5), (65, 61.5), g.COLOR["D"]); numeral(ax, 71.5, 66, 2)
    g.token(ax, 100, 73, "B"); g.words(ax, 105, 73, "B", align="left")
    g.bar(ax, (97, 68), (88.5, 57.5), g.COLOR["B"]); numeral(ax, 99, 61, 3)
    g.words(ax, 117, 62, "B uptake\nonly", color=g.MUTED)
    g.words(ax, 68, 89, "A closes uptake. D reopens it", size=g.CAPTION)

    # 2. Across the group. Source at the left.
    g.words(ax, 250, 6, "Across the group", color=g.MUTED)
    xs = np.linspace(190, 318, 90)
    g.line(ax, [190, 318], [25, 25])
    g.curve(ax, xs, 24 - 2.5 - 9.5*np.exp(-(xs - 190)/55), "D")
    g.curve(ax, xs, 24 - .6 - 14.5*np.exp(-(xs - 190)/26), "B")
    g.words(ax, 186, 8.5, "B", color=g.COLOR["B"], weight="bold"); g.words(ax, 186, 15.5, "D", color=g.COLOR["D"], weight="bold")
    g.words(ax, 340, 15, "B, D highest\ntoward\nthe source"); numeral(ax, 340, 30, 5)
    g.star(ax, 164, 42); g.words(ax, 164, 50.5, "Source")
    for x in (204, 222, 240, 258, 276, 294):
        g.cell(ax, x, 42, 5.5)
    g.arrow(ax, (197, 42), (173, 42)); g.verb(ax, 185, 37, "Move"); numeral(ax, 177, 47.5, 6)
    g.words(ax, 190.5, 47.8, "up D, B")
    g.words(ax, 168, 28.5, "Neural policy:\nalong one axis", color=g.MUTED)
    g.arrow(ax, (204, 35.2), (204, 27.3)); g.verb(ax, 207.5, 31.3, "Release", align="left")
    g.arrow(ax, (294, 27.3), (294, 35.2)); g.verb(ax, 290.5, 31.3, "Take up", align="right")
    # A falls from the source and is used up by the cells it meets first.
    xa = np.linspace(170, 318, 100)
    level = np.where(xa < 198, 13 - 2.2*(xa - 170)/28, .8 + 10*np.exp(-(xa - 198)/30))
    g.line(ax, [170, 318], [73, 73])
    g.curve(ax, xa, 72 - level, "A")
    g.words(ax, 164, 61, "A", color=g.COLOR["A"], weight="bold"); g.words(ax, 164, 67, "noisy", color=g.MUTED)
    g.arrow(ax, (222, 60), (222, 49.3)); g.verb(ax, 225.5, 55, "Take up A", align="left"); numeral(ax, 254, 55, 4)
    g.words(ax, 204, 79.5, "A strong", color=g.MUTED); g.words(ax, 294, 79.5, "A weak", color=g.MUTED)
    g.words(ax, 250, 89, "B and D escape at the front and are taken back at the rear", size=g.CAPTION)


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
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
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

    ax = panel("response", 1, "D reopens\nuptake", 2, "Sensed D", "Uptake closed (%)")
    closed(ax, np.array(dose["d_grid"]), "D", "BD")
    ax.set(xlim=(-.1, 3.1), xticks=[0, 1.5, 3])
    ax.text(1.3, 62, "D uptake", fontsize=5, va="center")
    ax.text(1.3, 17, "B uptake", fontsize=5, va="center")

    ax = panel("response", 2, "B closes\nits own uptake", 3, "Sensed B", "B uptake closed (%)")
    closed(ax, np.array(dose["b_grid"]), "B", "B")
    ax.set(xlim=(-.15, 4.15), xticks=[0, 2, 4])

    ax = panel("response", 3, "Uptake steepens\nthe fall of A", 4, "A uptake", "Evidence, front ÷ rear")
    ratio = lambda c, arm: np.array(worlds[f"{arm}/{c}"]["h_front"])/np.array(worlds[f"{arm}/{c}"]["h_rear"])
    kit.paired(ax, {arm: np.column_stack([ratio("native", arm), ratio("no_A_uptake", arm)]) for arm in ("neural", "symbolic")},
               ["On", "Off"])
    ax.set(ylim=(0, 14), yticks=[0, 5, 10])

    ax = panel("response", 4, "Net release is larger\nat the front", 5, "Third of the group", "Net release (per h)")
    net = lambda arm, side: np.array(worlds[f"{arm}/native"][f"net_B_{side}"]) + np.array(worlds[f"{arm}/native"][f"net_D_{side}"])
    kit.paired(ax, {arm: np.column_stack([net(arm, "front"), net(arm, "rear")]) for arm in ("neural", "symbolic")}, ["Front", "Rear"])
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.set(ylim=(-.02, .16), yticks=[0, .1])

    # The rule climbs the D gradient along both arena axes. The neural policy does so along x only.
    ax = panel("response", 5, "Neural cells climb\nD along x, not y", 6, "D gradient (per length)", "Velocity (per h)")
    grid = np.array(axis["g_grid"])
    for along, tone in (("x", 1.), ("y", .45)):
        ax.plot(grid, axis[f"symbolic_{along}"], **{**kit.STYLE["symbolic"], "alpha": tone})
        ax.plot(grid, axis[f"neural_{along}"], **{**kit.POINTS["neural"], "ms": 2.2, "alpha": tone})
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(-.65, .65), xticks=[-.5, 0, .5], ylim=(-.15, .15), yticks=[-.1, 0, .1])
    ax.text(.69, axis["neural_x"][-1], "x", fontsize=6, va="center", clip_on=False, color=NEURAL)
    ax.text(.69, axis["neural_y"][-1] + .025, "y", fontsize=6, va="center", clip_on=False, color=NEURAL, alpha=.6)
    ax.text(.12, -.095, "Rule,\nx and y", fontsize=5, va="center", color=kit.STYLE["symbolic"]["color"])

    # Lower row: cells near the source late in the run, with one reading or action changed.
    ax = panel("cut", 0, "Uptake blind to A:\nno migration", 1, "A read by uptake", "Cells near source (%)")
    cut(ax, ["native", "blind_uptake"], ["Real", "None"])
    ax = panel("cut", 1, "Fixed D reading:\nfewer cells arrive", 2, "D read by uptake", "Cells near source (%)")
    cut(ax, ["native", "low_D_uptake", "high_D_uptake"], ["Real", "0.15", "1.9"])
    ax = panel("cut", 2, "Not needed\nfor arrival", 3, "B read by B uptake", "Cells near source (%)")
    cut(ax, ["native", "no_B_uptake"], ["Real", "Zero"])
    ax = panel("cut", 3, "Without A uptake\nfewer cells arrive", 4, "A uptake", "Cells near source (%)")
    cut(ax, ["native", "no_A_uptake"], ["On", "Off"])
    ax = panel("cut", 4, "Uptake swapped\namong cells", 5, "Uptake commands", "Cells near source (%)")
    cut(ax, ["native", "relocate"], ["Own", "Swapped"])
    ax = panel("cut", 5, "Neural cells need\nonly D along x", 6, "Gradient hidden", "Cells near source (%)")
    hidden = {arm: np.column_stack([late("native", arm), late("no_grad_B", arm), late("no_grad_D", arm),
                                    *(100*np.array(axis["worlds"][f"{arm}/no_grad_D{along}"]) for along in "yx")])
              for arm in ("neural", "symbolic")}
    kit.paired(ax, hidden, ["None", "B", "D", "Dy", "Dx"], lines=False)
    ax.set(ylim=(-3, 103), yticks=[0, 50, 100])
    ax.tick_params(axis="x", labelsize=5.4)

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
        "Source evidence: the sensed level of A plus its change over one grid cell. Uptake closed: command below 0.06. Cells near source: within 2 length "
        "units, hours 129–256. C–E, H: 2,000 recorded cell states with one sensed input replaced, six draws each. F, G, I–N: 12 matched worlds, grey lines "
        "join a world, bars are 95% intervals. F, G: front and rear are the thirds of the cells nearest to and farthest from the source, hours 17–96. "
        "G: B plus D released minus taken up, per cell. J: uptake reads a fixed low or high level of D. M: each cell uses the uptake commands of another cell. "
        f"Steering on other cells' ligand alone gave {100*np.mean(tags['others_all']):.0f}% and on a cell's own ligand alone "
        f"{100*np.mean(tags['self_all']):.0f}% (neural, 8 worlds, audit).\n"
        "H: velocity along one arena axis against the D gradient imposed along that axis. N: gradient hidden from steering (Dy, Dx: only the y or the x "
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
        "multiplied by the factor on the axis, 1 is unchanged. S: blue dotted, the model with the graded steering of the neural policy (H) and its looser "
        f"packing (contact lets through {data['graded_motor']['transmission']:.2f}), both measured in unchanged worlds."),
        width=kit.RIGHT - kit.LEFT)
    return page
