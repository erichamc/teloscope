# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Scale-dependent gradient: the complete cell rule, evidence for each interaction, and the profile it implies.

The symbolic policy is the revised rule refinements/aligned_scale_dependent_gradient.py (record: refinements/aligned_scale_dependent_gradient.md).

Data: pages/data/104.json and 104_worlds.csv, written by pages/analysis/model_scale_dependent_gradient.py from replays made with
pages/tools/sim.py and pages/analysis/study_scale_dependent_gradient.py.

    python pages/tools/sim.py 104 --study pages/analysis/study_scale_dependent_gradient.py --probe --out <raw>
    python pages/tools/sim.py 104 --study pages/analysis/study_scale_dependent_gradient.py --arm neural symbolic \
        --conditions native fbA_x0 fbA_x0.5 fbA_x2 pulse_A fbA_x0_pulse fbA_x0.5_pulse fbA_x2_pulse pulse_D \
        flat_D_to_D flat_D_to_A flat_A_to_D --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 104 --study pages/analysis/study_scale_dependent_gradient.py --arm neural symbolic \
        --conditions flat_Dlevel_to_D flat_Dslope_to_D flat_Dlevel_to_A flat_Dslope_to_A place_0.5 place_1 \
        place_1.5 place_2 place_2.5 source_A_off source_D_off source_off --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 104 --study pages/analysis/study_scale_dependent_gradient.py --arm neural symbolic \
        --conditions flat_B flat_C flat_BC old_B old_C flat_Bslope_to_D --seeds $(seq 67201 67212) --out <raw>
    python pages/analysis/model_scale_dependent_gradient.py

with <raw> = analysis_outputs/survey_mechanism_pages/104/aligned in the BioMARL checkout.
"""
import numpy as np

import mechanism_grid as g
from common import GREY, MUTED, paired_stats, read
from pages import kit

CASE = "104"
# Interactions numbered in the drawing, in the evidence and prediction panels and in math/scale_dependent_gradient.md.
INTERACTIONS = {
    1: "D above a threshold level raises D release, so the tissue amplifies its own cue",
    2: "D above the same threshold raises A release",
    3: "A steeper fall of D away from the wall lowers release of A and D",
    4: "A lowers A release",
    5: "A lowers D release, with little effect on the tissue",
    6: "B builds up as the sheet ages and lowers D release, so a young sheet releases more D",
    7: "The wall reflects D, so D is highest at the wall",
    8: "Source cells at the wall release A at a nearly steady rate, a little less when A is high",
}

# Layout table (page points, y down) ---------------------------------------------------------
COLUMNS = [60 + 64.5*i for i in range(8)]       # left edge of each plot area; its letter sits 27 pt left
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=63, y=238, w=468, h=148, zoom=1.3)
EVIDENCE = dict(letters=408, band=(412, 112), top=452, h=48, foot=518.5, w=38, x=COLUMNS)
PREDICT = dict(letters=544, band=(548, 116), top=588, h=52, foot=658.5, w=38, x=COLUMNS)
KEY, NOTES = 678, 690


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def tissue(ax, wall, y, count=6, pitch=11.5, r=4.4):
    """A wall, one source cell against it and a row of growing cells. Returns the cell centers."""
    g.line(ax, [wall, wall], [y - 44, y + 9], color=g.INK, lw=1)
    xs = wall + 6 + pitch*np.arange(count + 1)
    g.cell(ax, xs[0], y, r, "B", lw=.5)
    for x in xs[1:]:
        g.cell(ax, x, y, r, lw=.5)
    return xs


def rule(ax):
    """Three scenes: the growing cell's rule, D as a position cue, and the A profile that follows."""
    # 1. One growing cell releases D to the left and A to the right. Regulators from D arrive from above,
    #    regulators from A from below, and B from the lower left.
    g.words(ax, 78, 7, "Growing cell", color=g.MUTED)
    g.cell(ax, 80, 50, 7.5)
    g.arrow(ax, (71.5, 50), (31.5, 50)); g.verb(ax, 58.5, 45, "Release D")
    g.arrow(ax, (88.5, 50), (131, 50)); g.verb(ax, 101, 55.2, "Release A")
    g.halo(ax, 16, 50, 12.5, "D"); g.cloud(ax, 16, 50, "D", label=None)
    g.words(ax, 15, 68.5, "D,\nbroad")
    g.halo(ax, 140, 50, 6.5, "A"); g.cloud(ax, 140, 50, "A", label=None)
    g.words(ax, 141, 36, "A,\nlocal")
    g.arrow(ax, (21, 37.5), (40.5, 47.4), g.COLOR["D"], rad=-.4); numeral(ax, 38, 34.5, 1)
    g.arrow(ax, (11, 38), (106, 47.4), g.COLOR["D"], rad=-.36); numeral(ax, 58, 22.5, 2)
    g.bar(ax, (136, 61), (120.5, 53.6), g.COLOR["A"], rad=-.4); numeral(ax, 123, 64, 4)
    g.bar(ax, (144.5, 61.5), (54, 54.6), g.COLOR["A"], rad=-.3); numeral(ax, 99, 75, 5)
    g.cloud(ax, 30, 88.5, "B", label=None)
    g.bar(ax, (32.5, 82), (40, 53.8), g.COLOR["B"]); numeral(ax, 43.5, 70, 6)
    g.words(ax, 37.5, 91.5, "B, local, from all growing cells.\nIt builds up as the sheet ages\nand lowers D release", align="left")
    g.words(ax, 78, 108.5, "D raises both releases. A lowers both. B lowers D release", size=g.CAPTION)

    # 2. Across the tissue. D is highest and flat at the wall and falls toward the growing edge.
    g.words(ax, 203, 7, "D marks position", color=g.MUTED)
    xs = tissue(ax, 160, 70)
    g.arrow(ax, (xs[-1] + 7, 70), (xs[-1] + 16, 70), dashed=True, lw=.6)
    g.words(ax, xs[-1] + 11, 77.5, "Growth", color=g.MUTED, size=5)
    u = np.linspace(0, 1, 60)
    g.line(ax, [162.5, 246.5], [55, 55])
    g.curve(ax, 162.5 + 84*u, 30 + 21*(1 - np.cos(np.pi*u))/2, "D")
    g.words(ax, 169, 20.5, "The wall reflects D, so D piles up", align="left"); numeral(ax, 163.5, 20.5, 7)
    g.words(ax, 250.5, 48.5, "D", color=g.COLOR["D"], weight="bold")
    g.words(ax, 164, 87, "D high, flat:\nrelease most", align="left")
    g.words(ax, 214, 87, "D low, falling:\nrelease least", align="left"); numeral(ax, 208.5, 87, 3)
    g.words(ax, 203, 108.5, "D level and slope tell a cell where it is", size=g.CAPTION)

    # 3. A stays near the cell that released it, so the A profile follows release along the sheet.
    g.words(ax, 308, 7, "A follows release", color=g.MUTED)
    xs = tissue(ax, 266, 70)
    for x, r in zip(xs, (8.4, 8.4, 7.6, 6.8, 6.1, 5.5, 5.0)):
        g.halo(ax, x, 70, r, "A")
    tissue(ax, 266, 70)
    cx = np.linspace(xs[0], xs[-1], 40)
    g.line(ax, [268.5, 348], [55, 55])
    g.curve(ax, cx, 31 + 23*(cx - xs[0])/(xs[-1] - xs[0]), "A")
    g.words(ax, 285, 30, "A", color=g.COLOR["A"], weight="bold")
    g.words(ax, 275.5, 87, "Source cells at the\nwall: steady A", align="left"); numeral(ax, 270, 87, 8)
    g.words(ax, 334, 87, "Growing\ncells")
    g.words(ax, 308, 108.5, "Graded release gives a graded A profile", size=g.CAPTION)


def errorbars(ax, x, values, arm, alpha=1.):
    """Mean and 95% interval across worlds (columns of values are the x positions)."""
    mean, low, high = paired_stats(np.asarray(values, float))
    style = kit.POINTS[arm]
    ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3, alpha=alpha)


def trim(ax):
    """Tick labels without trailing zeros."""
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}".replace("-", "−"))
    return ax


def build(number):
    data = read(kit.DATA/"104.json")
    worlds = data["worlds"]
    arms = ("neural", "symbolic")
    line = lambda arm: kit.STYLE["theory" if arm == "model" else arm]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "A sheet grows from a wall.\nA must fall in a straight\nline from 1 at the wall to\n0 at the growing edge,\nat every sheet length.", color=kit.INK)
    page.note(kit.LEFT, 143, "Red glow, extracellular A.\nThe gradient is faint in the\nframes. Panels M and N\nplot it. Source cells line\nthe wall at the left.\nBoth rows: same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-J. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")
    dose = data["dose"]

    def panel(i, heading, n, xlabel, ylabel):
        page.letter(e["x"][i] - 27, e["letters"])
        return trim(page.axes(e["x"][i], e["top"], e["w"], e["h"], heading, n, e["foot"], xlabel, ylabel))

    def response(i, heading, n, xlabel, ylabel, out, by):
        ax = panel(i, heading, n, xlabel, ylabel)
        kit.response(ax, dose[by], {arm: dose[f"{arm}_{out}_by_{by}"] for arm in ("symbolic", "neural")})
        return ax

    def cut(i, heading, n, xlabel, ylabel, conditions, key, labels):
        ax = panel(i, heading, n, xlabel, ylabel)
        kit.paired(ax, {arm: np.column_stack([worlds[f"{arm}/{c}"][key] for c in conditions]) for arm in arms}, labels)
        return ax

    ax = response(0, "D raises\nD release", 1, "Sensed D level", "D release (per h)", "D", "D")
    ax.set(xlim=(2.5, 15), xticks=[5, 10, 15], ylim=(0, .32), yticks=[0, .15, .3])

    ax = response(1, "D raises\nA release", 2, "Sensed D level", "A release (per h)", "A", "D")
    ax.set(xlim=(2.5, 15), xticks=[5, 10, 15], ylim=(0, .21), yticks=[0, .1, .2])

    ax = response(2, "Falling D lowers\nA release", 3, "D slope (per length)", "A release (per h)", "A", "DX")
    ax.set(xlim=(-2.8, .8), xticks=[-2, -1, 0], ylim=(0, .21), yticks=[0, .1, .2])

    ax = response(3, "A lowers\nA release", 4, "Sensed A level", "A release (per h)", "A", "A")
    ax.set(xlim=(-.1, 1.7), xticks=[0, .8, 1.6], ylim=(0, .21), yticks=[0, .1, .2])

    ax = response(4, "A lowers D release\n(little tissue effect)", 5, "Sensed A level", "D release (per h)", "D", "A")
    ax.set(xlim=(-.1, 1.7), xticks=[0, .8, 1.6], ylim=(0, .32), yticks=[0, .15, .3])

    ax = panel(5, "Without low B\nthe error rises", 6, "Sheet length", "Profile error added")
    ax.axhline(0, color=GREY, lw=.4, zorder=0)
    for arm, shift in zip(arms, (-.12, .12)):
        errorbars(ax, np.array(data["by_length"]["length"]) + shift, data["by_length"][arm]["rmse_added_old_B_worlds"], arm)
    ax.set(xlim=(1.4, 7.6), xticks=[2, 4, 6], ylim=(-.025, .125), yticks=[0, .05, .1])

    ax = cut(6, "Off the wall,\nD reverses", 7, "Sheet distance to wall", "D, wall end − edge",
             ("place_0.5", "place_2.5"), "D_contrast_end", ["0.5", "2.5"])
    ax.axhline(0, color=GREY, lw=.4, zorder=0)
    ax.set(ylim=(-6.5, 9.5), yticks=[-5, 0, 5])

    ax = cut(7, "Source A fills\nthe wall end", 8, "A from source", "A at wall end",
             ("native", "source_A_off"), "source_mean", ["On", "Off"])
    ax.set(ylim=(0, 1.35), yticks=[0, .5, 1])

    # K-R. From the rule to the profile ---------------------------------------------------------
    p = PREDICT
    page.band(*p["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel, n=None):
        page.letter(p["x"][i] - 27, p["letters"])
        return trim(page.axes(p["x"][i], p["top"], p["w"], p["h"], heading, n, p["foot"], xlabel, ylabel))

    by = data["by_length"]
    relative = np.array(by["relative"])
    ax = plot(0, "Position signal grows\nwith the sheet", "Sheet length", "D, wall end − edge", 1)
    ax.plot(by["length"], by["model"]["D_contrast"], **kit.STYLE["theory"])
    ax.plot(by["length"], np.mean(by["model"]["D_contrast_blind_worlds"], axis=0), **{**kit.STYLE["theory"], "color": GREY})
    for arm in arms:
        errorbars(ax, by["length"], by[arm]["D_contrast_worlds"], arm)
        ax.plot(by["length"], np.mean(by[arm]["D_contrast_blind_worlds"], axis=0), **{**kit.STYLE[arm], "lw": .7, "alpha": .45})
    ax.text(1.7, 9.6, "Intact", fontsize=5, color=kit.INK, va="top")
    ax.text(7.5, 2.9, "Blind", fontsize=5, color=MUTED, ha="right", va="top")
    ax.set(xlim=(1.4, 7.6), xticks=[2, 4, 6], ylim=(0, 10), yticks=[0, 5, 10])

    late = data["late"]
    ax = plot(1, "Blind to D,\nA goes flat", "Position in sheet", "A level", 2)
    ax.plot(relative, 1 - relative, color=GREY, lw=.5, zorder=0)
    for arm in ("neural", "symbolic", "model"):
        ax.plot(relative, late[arm]["flat_D_to_A"]["A"], **line(arm))
    ax.set(xlim=(0, 1), xticks=[0, 1], xticklabels=["Wall", "Edge"], ylim=(0, 1.25), yticks=[0, .5, 1])

    for i, length in enumerate((2, 7)):
        ax = plot(2 + i, f"A profile at\nlength {length}", "Position in sheet", None)
        j = by["length"].index(length)
        ax.plot(relative, 1 - relative, color=GREY, lw=.5, zorder=0)
        for arm in ("neural", "symbolic", "model"):
            ax.plot(relative, by[arm]["relative_A"][j], **line(arm))
        ax.set(xlim=(0, 1), xticks=[0, 1], xticklabels=["Wall", "Edge"], ylim=(0, 1.25), yticks=[0, .5, 1])

    ax = plot(4, "Error against\nsheet length", "Sheet length", "Profile error")
    ax.plot(by["length"], by["model"]["rmse"], **kit.STYLE["theory"])
    for arm in arms:
        errorbars(ax, by["length"], by[arm]["rmse_worlds"], arm)
    ax.set(xlim=(1.4, 7.6), xticks=[2, 4, 6], ylim=(0, .31), yticks=[0, .15, .3])

    scan, sims = data["gain_scan"], data["gain_sim"]
    ax = plot(5, "Feedback speeds\npulse decay", "A feedback (× native)", "A left 5 h after pulse", 4)
    ax.axhline(data["pulse"]["passive_A"][5], color=GREY, lw=.4, zorder=0)
    ax.plot(scan["gain"], scan["excess_5h"], **kit.STYLE["theory"])
    for arm, shift in zip(arms, (-.07, .07)):
        errorbars(ax, np.array(sims["gain"]) + shift, np.array(sims[f"{arm}_excess_5h"]).T, arm)
    ax.set(xlim=(-.2, 2.6), xticks=[0, 1, 2], ylim=(.07, .16), yticks=[.08, .12, .16])

    ax = plot(6, "Error against\nfeedback gain", "A feedback (× native)", "Profile error", 4)
    ax.plot(scan["gain"], scan["rmse"], **kit.STYLE["theory"])
    for arm, shift in zip(arms, (-.07, .07)):
        errorbars(ax, np.array(sims["gain"]) + shift, np.array(sims[f"{arm}_rmse"]).T, arm)
    ax.set(xlim=(-.2, 2.6), xticks=[0, 1, 2], ylim=(0, .31), yticks=[0, .15, .3])

    place = data["placement"]
    ax = plot(7, "D difference\nby position", "Sheet distance to wall", "D, wall end − edge", 7)
    ax.axhline(0, color=GREY, lw=.4, zorder=0)
    ax.plot(place["start"], np.mean(place["model_D_contrast"], axis=1), **kit.STYLE["theory"])
    for arm in arms:
        errorbars(ax, place["start"], np.array(place[f"{arm}_D_contrast"]).T, arm)
    ax.set(xlim=(.3, 2.7), xticks=[.5, 1.5, 2.5], ylim=(-6.5, 9.5), yticks=[-5, 0, 5])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    mean = lambda arm, condition, key: float(np.mean(worlds[f"{arm}/{condition}"][key]))
    score = lambda condition, arm="neural": f"{mean(arm, condition, 'score'):.2f}"
    error = lambda condition, arm: f"{mean(arm, condition, 'rmse'):.2f}"
    page.legend((
        "Levels are in field units and lengths in units of the chamber, which is 10 units wide. In a mature sheet D falls from about 13 at the wall to 6 at the far edge. "
        "C, D: the rule reads a D level below 7 as 7. E: a negative slope means that D falls toward the growing edge, as it does throughout an intact sheet. "
        "C–G: release per hour that a cell's commanded production, decay and release rates sustain, averaged over 2,000 recorded states of growing cells (hours 96–256) "
        "with one sensed input replaced. The gains of the symbolic rule were set from these neural responses, so C–G show the fit and H–R test it. "
        "H–J: 12 matched worlds, bars are 95% intervals. Profile error is the task's root-mean-square distance of A from the target. "
        "H: a young sheet has little B and so releases more D (interaction 6). Here the release decisions read the B level of an old sheet, 13.3, at every age, "
        "which removes that extra D. Plotted: the profile error this adds at each sheet length. "
        "I, J: grey lines join a world. I, R: D at the source cells minus D at the far edge, final 32 h, in a sheet held seven units long from hour 128 with its source cells "
        "0.5 to 2.5 units from the wall. J: A at the source cells, final 128 h.\n"
        "K–R: the reduced model applies the symbolic rule to fields averaged across the sheet width, at the recorded cell positions, which are the same for both policies. "
        "No parameter is fitted to a tissue. K, M–O: when the sheet first reaches each length. K: pale lines, labeled Blind, the D release decision reads the tissue-mean D level and slope. "
        "A release follows D, so A can fall from 1 to 0 across a longer sheet only because the D difference grows with the sheet (K). If it stayed as small as in a short sheet, "
        "the middle of a long profile would be flat, as in L. "
        "L: the A release decision reads the tissue-mean D level and slope, final 32 h. L–N: grey line, the target. "
        "P: chamber-mean A that remains 5 h after a uniform pulse of 0.4 at hour 128. Grey line, decay without cells. "
        "P, Q: the A release decision reads 0.73 + factor × (A − 0.73), so factor 0 removes the A feedback and 1 is the policy as trained. "
        "Both policies were simulated at factors 0, 0.5, 1 and 2, and the model at eight. In P the intervals are smaller than the marks. Q: final 128 h.\n"
        f"Both policies need interaction 4: without A feedback (Q, factor 0) the neural error rises from {error('native', 'neural')} to {error('fbA_x0', 'neural')} "
        f"and the symbolic error from {error('native', 'symbolic')} to {error('fbA_x0', 'symbolic')}. "
        "Departures of the neural policy. It also reads the slope of B, which falls steeply at the growing edge, and releases less D there. The rule has no such term: "
        f"with the B slope hidden from D release the neural score falls to {score('flat_Bslope_to_D')} and the symbolic score does not change. "
        "The neural sheet needs low B while it is short and the symbolic sheet at lengths 5 and 6 (H): a young neural cell also raises A release with D below 7. "
        "The neural D difference is larger above length 3 (K), its profile is nearer the target at every length (M–O), and its D reverses further at the far wall (R).\n"
        f"Task score of the neural policy: {score('native')} intact, {score('flat_D_to_D')} with interaction 1 removed, {score('flat_D_to_A')} without 2, "
        f"{score('flat_Dslope_to_A')} and {score('flat_Dslope_to_D')} without 3 (at A and at D release), {score('fbA_x0')} without 4, {score('flat_A_to_D')} without 5, "
        f"{score('old_B')} without 6, {score('source_A_off')} without 8. Symbolic policy: {score('native', 'symbolic')} intact. "
        f"Not drawn: growing cells also release C, more when young, and C raises A release ({score('old_C')} with C read at its level in an old sheet). "
        f"Source cells also release D, which is not needed ({score('source_D_off')} without it)."),
        width=kit.RIGHT - kit.LEFT)
    return page
