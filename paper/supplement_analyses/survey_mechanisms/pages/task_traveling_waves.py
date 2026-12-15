# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Traveling waves: the complete cell rule, evidence for each interaction, and the wave it implies.

Two sheets: rollouts, rule and evidence on the first, predictions on the second.
Data: pages/data/108.json and 108_worlds.csv, written by pages/analysis/model_traveling_waves.py from replays made with
pages/tools/sim.py, pages/analysis/run_108.py (D diffusivity changed) and pages/analysis/study_traveling_waves.py.
The symbolic policy is refinements/aligned_traveling_waves.py (record in refinements/aligned_traveling_waves.md).

    conditions="native cut_Dg_P cut_Dg_R cut_Dg_PR hold_A_at_D hold_A_at_Dall hold_A_at_Dall+flat_A_at_Dall \
        hold_A_at_P hold_A_at_R hold_C supply supply+hold_C imprint_3 imprint_8 \
        supply_x0.5 supply_x0.6 supply_x0.7 supply_x0.8 supply_x0.9"
    python pages/tools/sim.py 108 --study pages/analysis/study_traveling_waves.py --probe --out <raw>/aligned
    python pages/tools/sim.py 108 --study pages/analysis/study_traveling_waves.py --arm neural \
        --conditions $conditions --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 108 --study pages/analysis/study_traveling_waves.py --arm symbolic \
        --conditions $conditions --seeds $(seq 67201 67212) --out <raw>/aligned
    python pages/tools/sim.py 108 --study pages/analysis/study_traveling_waves.py --arm neural \
        --conditions supply+flat_D_at_Dall supply+cut_Dg_D supply+hold_A_at_Dall --seeds $(seq 67201 67212) --out <raw>/aligned
    python pages/analysis/run_108.py --arm neural --diffusion-D 0.05 0.1 0.3 0.4 --seeds $(seq 67201 67212) --out <raw>
    python pages/analysis/run_108.py --arm symbolic --diffusion-D 0.05 0.1 0.3 0.4 --seeds $(seq 67201 67212) \
        --out <raw>/aligned
    python pages/tools/sim.py 108 --study pages/analysis/study_traveling_waves.py --policy refinements/aligned_traveling_waves_graded_D.py \
        --arm symbolic --conditions native cut_Dg_P cut_Dg_R --seeds $(seq 67201 67212) --out <raw>/aligned/graded_D
    python pages/analysis/model_traveling_waves.py

with <raw> = analysis_outputs/survey_mechanism_pages/108 in the BioMARL checkout. Replays of the symbolic policy
go to <raw>/aligned, so that replays of the earlier rule (refinements/wave.py) in <raw> stay as they were.
"""
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, SYMBOLIC, paired_stats, read
from pages import kit

CASE = "108"
# Interactions numbered in the drawing and in the evidence panels. Loading is synthesis into the A store.
INTERACTIONS = {
    1: "Local A lowers A loading",
    2: "Local A raises A export, so a pulse feeds itself",
    3: "High A opens D export, so each pulse leaves D behind",
    4: "A D slope that rises upstream raises A loading",
    5: "The same D slope raises A export",
}

# Layout tables (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60, frame=70)
RULE = dict(letter=(kit.LEFT, 232), x=63, y=238, w=468, h=132, zoom=1.3)
EVIDENCE = dict(band=(392, 226), letters=[388, 518], top=[432, 542], h=52, foot=[502.5, 612.5], w=52,
                x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 636, 650
# Second sheet.
CELL = dict(letters=70, band=(74, 152), top=118, h=84, foot=220.5, x=[63, 192, 321, 452], w=[92, 92, 96, 104])
WAVE = dict(letters=248, band=(252, 152), top=296, h=84, foot=398.5, film=dict(x=[63, 105, 147], w=36),
            x=[226, 322, 420, 502], w=[66, 66, 52, 56])
SUPPLY = dict(letters=424, band=(428, 152), top=472, h=84, foot=574.5, x=[63, 192, 321], w=[92, 92, 92], note=(452, 470, 126))
KEY2, NOTES2 = 600, 614


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Three scenes: the store and its two gates, the signals a cell releases, and the row of cells."""
    # 1. One cell loads an A store and exports it. A and the D slope act on both steps.
    g.words(ax, 76, 7, "One cell: load the A store, then export it", color=g.MUTED)
    g.halo(ax, 120, 49, 7, "A")
    g.cell(ax, 62, 49, 10)
    for dx, dy in ((-4.5, -5.5), (4, -6), (-6, 4.5), (0, 6.5), (6, 4.5)):
        g.token(ax, 62 + dx, 49 + dy, "A", 2.4)
    g.words(ax, 62, 49, "A store", zorder=6)
    g.arrow(ax, (30.5, 49), (51, 49)); g.verb(ax, 28.5, 49, "Load A", align="right")
    g.arrow(ax, (73, 49), (111.5, 49)); g.verb(ax, 99, 55.4, "Export A")
    g.cloud(ax, 120, 49, "A", label=None); g.words(ax, 129.5, 49, "A, local", align="left")
    g.arrow(ax, (114, 43.5), (97, 46.4), g.COLOR["A"], rad=.35); numeral(ax, 103.5, 37, 2)
    g.bar(ax, (120.5, 40), (41, 44.6), g.COLOR["A"], rad=.33); numeral(ax, 80, 21.5, 1)
    # The D profile across the cell: higher on the upstream side.
    g.wedge(ax, (80, 67.5), (44, 67.5), "D", width=7)
    g.arrow(ax, (50, 61.2), (42, 52), g.COLOR["D"]); numeral(ax, 40.5, 60, 4)
    g.arrow(ax, (66, 63.6), (81, 52), g.COLOR["D"]); numeral(ax, 79.5, 61.5, 5)
    g.words(ax, 62, 79, "D slope: D higher upstream")
    g.words(ax, 76, 95, "Local A triggers export. The D slope times both steps", size=g.CAPTION)

    # 2. What a pulse leaves behind: D, exported while local A is high.
    g.words(ax, 208, 7, "The signal a pulse leaves", color=g.MUTED)
    g.cell(ax, 172, 40, 5.5)
    g.arrow(ax, (178.5, 40), (211, 40)); g.verb(ax, 188.5, 34.5, "Export D")
    g.halo(ax, 222, 40, 10, "D"); g.cloud(ax, 222, 40, "D", label=None); g.words(ax, 234.5, 40, "D, broad", align="left")
    g.cloud(ax, 203, 64, "A", label="left")
    g.arrow(ax, (203, 56.8), (203, 42.6), g.COLOR["A"]); numeral(ax, 209.5, 50, 3)
    g.words(ax, 211, 79, "High local A opens D export")
    g.words(ax, 211, 95, "Each A pulse releases a pulse of D", size=g.CAPTION)

    # 3. The row of cells: D left by the crest is higher upstream of the cells ahead, which go next.
    g.words(ax, 314, 7, "Across the sheet", color=g.MUTED)
    xs = np.linspace(273, 355, 60)
    g.curve(ax, xs, 33 - 15*np.exp(-(xs - 303)**2/(2*13**2)), "D"); g.line(ax, [273, 355], [33.6, 33.6])
    g.words(ax, 279.5, 20.5, "D level", color=g.MUTED)
    for x in (278, 292, 306, 320, 334, 348):
        g.cell(ax, x, 56, 3.6, lw=.5)
    for k in range(2):
        g.token(ax, 306, 47.5 - 4.6*k, "A", 3.2)
    g.arrow(ax, (311.5, 44.2), (325, 44.2), dashed=True, lw=.6)
    g.words(ax, 341.5, 44.2, "Crest moves\ndownstream", color=g.MUTED)
    g.words(ax, 285, 71.5, "D higher\ndownstream:\nrest")
    g.words(ax, 334, 71.5, "D higher\nupstream:\nload, export next")
    g.words(ax, 313, 95, "D left by a pulse triggers cells ahead", size=g.CAPTION)


def trio(ax, worlds, model, conditions, key, labels, width=.2):
    """Neural, symbolic and reduced model side by side at each condition. Worlds of one arm are joined."""
    groups = {arm: np.column_stack([worlds[f"{arm}/{c}"][key] for c in conditions]) for arm in ("neural", "symbolic")}
    xs = np.arange(len(labels))
    for x in xs[:-1]:
        ax.axvline(x + .5, color="white", lw=.8, zorder=0)
    for i, arm in enumerate(("neural", "symbolic")):
        shift = (i - 1)*width
        mean, low, high = paired_stats(groups[arm])
        style = kit.POINTS[arm]
        ax.errorbar(xs + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                    ms=style["ms"] + .6, mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.7, lw=.7,
                    capsize=1.5, capthick=.6, zorder=3)
    ax.plot(xs + width, [model[c][key] for c in conditions], zorder=3, **kit.POINTS["theory"])
    ax.set_xticks(xs, labels)
    ax.set_xlim(-.5, len(labels) - .5)


def first_sheet(number, data):
    worlds, dose = data["worlds"], data["dose"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"], frame=FILM["frame"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Cells in a fixed sheet must\nsend pulses of A across the\nsheet as a plane wave, one\ncrest about every 12 h.", color=kit.INK)
    page.note(kit.LEFT, 135, "Red glow, extracellular A.\nSix frames cannot show the\ndirection of travel. Panel S\non the next sheet does.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-N. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")

    def panel(row, i, heading, n, xlabel, ylabel):
        page.letter(e["x"][i] - 30, e["letters"][row])
        return page.axes(e["x"][i], e["top"][row], e["w"], e["h"], heading, n, e["foot"][row], xlabel, ylabel)

    def response(ax, axis, name, xlim, xticks, ylim, yticks):
        kit.response(ax, dose[f"grid_{axis}"], {arm: dose[f"{arm}_{name}_by_{axis}"] for arm in ("symbolic", "neural")})
        ax.set(xlim=xlim, xticks=xticks, ylim=ylim, yticks=yticks)

    def pair(ax, conditions, key, labels, ylim, yticks):
        kit.paired(ax, {arm: np.column_stack([worlds[f"{arm}/{c}"][key] for c in conditions])
                        for arm in ("neural", "symbolic")}, labels)
        ax.set(ylim=ylim, yticks=yticks)

    unit = dict(ylim=(-.04, 1.04), yticks=[0, 1])
    level = dict(xlim=(0, 12), xticks=[0, 6, 12])
    slope = dict(xlim=(-2, 2), xticks=[-2, 0, 2])
    cycle = dict(ylim=(9, 15), yticks=[10, 12, 14])

    ax = panel(0, 0, "A lowers\nA loading", 1, "Sensed A", "A loading rate")
    response(ax, "A", "synthesis_A", **level, **unit)
    ax = panel(0, 1, "Loading blind to A:\nlonger cycle", 1, "A read by loading", "Period (h)")
    pair(ax, ["native", "hold_A_at_P"], "period", ["Read", "Held"], (9, 17), [10, 13, 16])
    ax = panel(0, 2, "A above 4 raises\nA export", 2, "Sensed A", "A export rate")
    response(ax, "A", "export_A", **level, **unit)
    ax = panel(0, 3, "Export blind to A:\nshorter cycle", 2, "A read by A export", "Period (h)")
    pair(ax, ["native", "hold_A_at_R"], "period", ["Read", "Held"], **cycle)
    ax = panel(0, 4, "A opens\nD export", 3, "Sensed A", "D export rate")
    response(ax, "A", "export_D", **level, **unit)
    ax = panel(0, 5, "Rule needs the A level.\nNeural: level or gradient", 3, "Hidden from D release", "Directed wave power")
    pair(ax, ["native", "hold_A_at_Dall", "hold_A_at_Dall+flat_A_at_Dall"], "power", ["None", "Level", "Both"],
         (-.04, 1.04), [0, .5, 1])

    ax = panel(1, 0, "D slope raises\nA loading", 4, "Upstream D slope", "A loading rate")
    response(ax, "g", "synthesis_A", **slope, **unit)
    ax = panel(1, 1, "Loading blind to\nslope: shorter cycle", 4, "Slope read by loading", "Period (h)")
    pair(ax, ["native", "cut_Dg_P"], "period", ["Read", "Hidden"], **cycle)
    ax = panel(1, 2, "D slope raises\nA export", 5, "Upstream D slope", "A export rate")
    response(ax, "g", "export_A", **slope, **unit)
    ax = panel(1, 3, "Export blind to\nslope: longer cycle", 5, "Slope read by export", "Period (h)")
    pair(ax, ["native", "cut_Dg_R"], "period", ["Read", "Hidden"], **cycle)
    # A third signal of the neural policy, which the rule omits.
    ax = panel(1, 4, "Neural export rises a\nlittle with C. No step", None, "Sensed C", "A export rate")
    response(ax, "C", "export_A", (0, 1.6), [0, .8, 1.6], **unit)
    ax = panel(1, 5, "C held steady: neural\nperiod hardly changes", None, "Sensed C at 60% loading", "Period (h)")
    kit.paired(ax, {"neural": np.column_stack([worlds[f"neural/{c}"]["period"] for c in ("supply", "supply+hold_C")])},
               ["Read", "Held"], arms=("neural",))
    ax.set(ylim=(9, 15), yticks=[10, 12, 14])

    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "symbolic", "Symbolic rule")])
    mean = lambda arm, condition, key: float(np.mean(worlds[f"{arm}/{condition}"][key]))
    effect = data["effects"]
    shift = lambda arm, condition: abs(effect[f"{arm}/{condition}/period"][0])
    page.legend((
        "Loading is synthesis into the cell's internal A store. Export releases the store. Cells are one length unit across and one "
        "length unit apart, on a sheet 10 length units wide. The upstream D slope is the D gradient (D per length unit) along the one "
        "sheet axis that the rule reads. It is positive when D is higher on the side the wave comes from, and swings between about "
        "−1 and 1.3 in intact neural waves, around a D level near 7.\n"
        "C, E, G, I, K, M: mean action over 2,000 recorded cell states with one sensed input replaced. D, F, H, J, L, N: 12 matched "
        "worlds, grey lines join a world, bars are 95% intervals. One input was replaced at the named action only. D, F: sensed A held "
        "at 5.35, its mean. J, L: D gradient set to zero. H: at D synthesis, store loss, export and uptake, sensed A held at 5.35 (Level), and "
        "the A gradient also set to zero (Both). N: neural policy only, sensed C held at 0.4 at loading and both exports, with A loading "
        "cut to 60% from hour 72. Period is read from A release over the last 72 h. Directed wave power is the share of the 12 h rhythm "
        "of A release that forms a plane wave traveling one way (0 to 1).\n"
        "Why the period shifts, by the legs of the cycle in panel O. F: low A normally keeps export shut while the store loads. Blind "
        "to A, export opens as soon as the D slope turns positive, so loading ends early. J: the negative slope behind a crest normally "
        "holds loading down. Without it loading restarts sooner, so the rest is shorter. L: the positive slope ahead of a crest normally "
        "opens export. Without it export waits for the cell's own leaked A, so loading lasts longer.\n"
        f"Where the neural policy departs from the rule. D: A weighs less on its loading (period longer by {shift('neural', 'hold_A_at_P'):.1f} h, "
        f"rule {shift('symbolic', 'hold_A_at_P'):.1f} h). E: its export also rises below A = 4. G: its D export rises by degrees and "
        "levels off at 0.6. H: its D release reads the A pulse through the A gradient as well as the A level, so hiding the level alone "
        f"leaves a wave (power {mean('neural', 'hold_A_at_Dall', 'power'):.2f}, intact {mean('neural', 'native', 'power'):.2f}), where the "
        "wave of the rule stops. M, N: the neural policy also releases a third signal, C, when A is scarce. Its actions respond weakly to "
        f"C, and holding C changes its period by {shift('neural', 'hold_C'):.2f} h intact and {shift('neural', 'supply+hold_C'):.1f} h at "
        "60% loading. The rule therefore neither makes nor reads C."), width=kit.RIGHT - kit.LEFT)
    return page


def second_sheet(number, data):
    worlds, model = data["worlds"], data["model"]["sheet"]
    page = kit.Page(number, CASE, continued=True)
    page.letters = iter("OPQRSTUVWXYZ")
    mean = lambda arm, condition, key: float(np.mean(worlds[f"{arm}/{condition}"][key]))

    # O-R. From one cell to the wave ------------------------------------------------------------
    c = CELL
    page.band(*c["band"], "From one cell to the wave: what the rule predicts, against the simulated policies")

    def cell_plot(i, heading, xlabel, ylabel):
        page.letter(c["x"][i] - 30, c["letters"])
        return page.axes(c["x"][i], c["top"], c["w"][i], c["h"], heading, None, c["foot"], xlabel, ylabel)

    def legs(ax, top, numerals=True):
        """Mark the three legs of a cycle along the top of the axes, with the interactions that drive them."""
        for x in (-1, 2):
            ax.axvline(x, color="white", lw=.8, zorder=0)
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        for x, name, drivers in ((-3.5, "Load", (4,)), (.5, "Export", (5, 2)), (4, "Rest", (1,))):
            ax.text(x, top, name, fontsize=5, ha="center", va="center", color=MUTED)
            for j, n in enumerate(drivers if numerals else ()):
                ax.text(x + 1.3*(j - (len(drivers) - 1)/2), top - .115*span, str(n), fontsize=4.6, ha="center", va="center",
                        zorder=7, bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=kit.INK, lw=.4))

    pulse = data["pulse"]
    lag = np.array(pulse["lag"])
    ax = cell_plot(0, "A store of one cell\naround one pulse", "Time from peak release (h)", "A store (amount)")
    for arm, style in (("neural", "neural"), ("symbolic", "symbolic"), ("model", "theory")):
        ax.plot(lag, pulse[arm]["store"], **kit.STYLE[style])
    ax.set(xlim=(-6, 6), xticks=[-6, 0, 6], ylim=(0, 6), yticks=[0, 2, 4])
    legs(ax, 5.6)

    ax = cell_plot(1, "The D slope it reads\nover the same cycle", "Time from peak release (h)", "Upstream D slope")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    for arm, style in (("neural", "neural"), ("symbolic", "symbolic"), ("model", "theory")):
        ax.plot(lag, pulse[arm]["slope"], **kit.STYLE[style])
    ax.set(xlim=(-6, 6), xticks=[-6, 0, 6], ylim=(-1.4, 2.1), yticks=[-1, 0, 1])
    legs(ax, 1.87, numerals=False)

    lone = data["lone"]
    ax = cell_plot(2, "Slope hidden at both gates:\ncells of the rule settle", "Time from empty stores (h)", "A release (per h)")
    for arm, style in (("neural", "neural"), ("symbolic", "symbolic"), ("model", "theory")):
        ax.plot(lone["hours"][:73], lone[arm][:73], **kit.STYLE[style])
    ax.set(xlim=(0, 72), xticks=[0, 24, 48, 72], ylim=(0, 2.8), yticks=[0, 1, 2])

    linear = data["linear"]
    ax = cell_plot(3, "A uniform sheet amplifies only\nripples that travel downstream", "Wavelength of ripple (length units)",
                   "Growth per hour (×)")
    length = np.array(linear["wavelength_grid"])
    ax.axhline(1, color=kit.GREY, lw=.4, zorder=0)
    ax.plot(length, linear["rate_against"], color=kit.GREY, lw=.8)
    ax.plot(length, linear["rate"], **kit.STYLE["theory"])
    ax.set(xscale="log", xlim=(2, 300), ylim=(.7, 1.72), yticks=[1, 1.5])
    ax.set_xticks([2, 5, 20, 100], ["2", "5", "20", "100"])
    ax.minorticks_off()
    ax.text(12, 1.55, "Downstream\nripples grow", fontsize=5, ha="left", va="center", color=kit.THEORY, linespacing=1.05)
    ax.text(280, .76, "Upstream ripples decay", fontsize=5, ha="right", va="center", color=MUTED)
    for arm, color in (("neural", NEURAL), ("symbolic", SYMBOLIC)):     # wavelengths of the simulated waves, as ticks at the top
        ax.plot([mean(arm, "native", "wavelength")]*2, [1.64, 1.72], color=color, lw=1., solid_capstyle="butt")

    # S-W. The wave ------------------------------------------------------------------------------
    d = WAVE
    page.band(*d["band"], "The wave on the sheet: reduced model against the simulated policies")
    film, k = d["film"], data["kymograph"]
    page.letter(film["x"][0] - 30, d["letters"])
    shade = LinearSegmentedColormap.from_list("release", ["#ffffff", g.COLOR["A"]])
    page.text(film["x"][1] + film["w"]/2, d["top"] - 13.2, "A release along the wave axis", ha="center")
    for i, (arm, name, color) in enumerate((("neural", "Neural", NEURAL), ("symbolic", "Symbolic", SYMBOLIC),
                                            ("model", "Model", kit.THEORY))):
        ax = page.axes(film["x"][i], d["top"], film["w"], d["h"], None, None, d["foot"],
                       "Time (h)" if i == 1 else None, "Position (length units)" if i == 0 else None)
        page.text(film["x"][i] + film["w"]/2, d["top"] - 6, name, ha="center", color=color)
        # Rows run upstream to downstream, so crests climb.
        ax.imshow(np.array(k[arm], float)[::-1], extent=(0, 36, -5, 5), origin="lower", aspect="auto", cmap=shade,
                  vmin=0, vmax=2.6, interpolation="nearest")
        ax.set(xticks=[0, 12, 24, 36], xticklabels=["0", "", "24", ""], yticks=[-5, 0, 5])
        if i:
            ax.set_yticklabels([])

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"][i], d["h"], heading, None, d["foot"], xlabel, ylabel)

    cuts = ["native", "cut_Dg_P", "cut_Dg_R"]
    ax = plot(0, "Period when one gate\nloses the D slope", "Slope hidden at", "Period (h)")
    trio(ax, worlds, model, cuts, "period", ["None", "Loading", "Export"])
    ax.set(ylim=(9, 15), yticks=[10, 12, 14])
    ax = plot(1, "Wavelength under\nthe same cuts", "Slope hidden at", "Wavelength (length units)")
    trio(ax, worlds, model, cuts, "wavelength", ["None", "Loading", "Export"])
    ax.set(ylim=(3, 7.4), yticks=[3, 5, 7])

    ax = plot(2, "Recovery from an\nimposed spacing", "Time since release (h)", "Wavelength (length units)")
    imprint = data["imprint"]
    hours = np.array(imprint["hours"]) - 72
    keep = hours >= 0
    for spacing in (3, 8):
        for arm in ("neural", "symbolic"):
            course = np.nanmedian(np.array(imprint[f"{arm}_{spacing}"], float), axis=0)
            ax.plot(hours[keep], 2*np.pi/course[keep], **kit.STYLE[arm])
        ax.plot(hours[keep], 2*np.pi/np.array(imprint[f"model_{spacing}"], float)[keep], **kit.STYLE["theory"])
    ax.set(xlim=(0, 110), xticks=[0, 50, 100], ylim=(2.5, 8.6), yticks=[3, 5, 7])
    ax.text(106, 8.05, "Forced at 8", fontsize=5, ha="right", va="center", color=MUTED)
    ax.text(106, 3.05, "Forced at 3", fontsize=5, ha="right", va="center", color=MUTED)

    ax = plot(3, "Wavelength against\nD diffusivity", "D diffusivity (length²/h)", "Wavelength (length units)")
    scan = data["diffusion"]
    ax.plot(scan["scan"], scan["onset_wavelength"], color=kit.GREY, lw=.8, zorder=1)
    ax.plot(scan["scan"], scan["sheet_wavelength"], **kit.STYLE["theory"])
    tested = scan["tested"]
    for arm in ("neural", "symbolic"):
        values = np.column_stack([worlds[f"{arm}/" + ("native" if v == .2 else f"diffD_{v:g}")]["wavelength"] for v in tested])
        low_high = paired_stats(values)
        style = kit.POINTS[arm]
        ax.errorbar(tested, low_high[0], yerr=[low_high[0] - low_high[1], low_high[2] - low_high[0]], fmt=style["marker"],
                    color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6,
                    lw=.6, capsize=1.2)
    ax.set(xlim=(0, .46), xticks=[0, .2, .4], ylim=(1.5, 10.5), yticks=[2, 6, 10])
    ax.text(.45, 2.9, "Fastest-growing\nripple of panel R", fontsize=5, ha="right", va="center", color=MUTED, linespacing=1.05)

    # X, Y. Reduced A supply, a condition outside the task ----------------------------------------
    u = SUPPLY
    page.band(*u["band"], "Reduced A supply, outside the task: the rule slows, the neural policy speeds up")
    factors = [.5, .6, .7, .8, .9, 1.]
    name = lambda f: "native" if f == 1 else f"supply_x{f:g}"
    for i, (key, heading, ylabel, ylim, yticks) in enumerate((
            ("period", "Period against\nA supply", "Period (h)", (8, 25), [10, 15, 20]),
            ("wavelength", "Wavelength against\nA supply", "Wavelength (length units)", (3, 17.5), [4, 8, 12, 16]),
            ("power", "Directed power\nagainst A supply", "Directed wave power", (-.04, 1.04), [0, .5, 1]))):
        page.letter(u["x"][i] - 30, u["letters"])
        ax = page.axes(u["x"][i], u["top"], u["w"][i], u["h"], heading, None, u["foot"], "A loading (share of full)", ylabel)
        ax.plot(factors, [model[name(f)][key] for f in factors], **kit.STYLE["theory"])
        for arm in ("neural", "symbolic"):
            values = np.column_stack([worlds[f"{arm}/{name(f)}"][key] for f in factors])
            stats = paired_stats(values)
            style = kit.POINTS[arm]
            ax.errorbar(np.array(factors) + (-.012 if arm == "neural" else .012), stats[0], yerr=[stats[0] - stats[1], stats[2] - stats[0]],
                        fmt=style["marker"], color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]),
                        mec=style["color"], mew=.6, lw=.6, capsize=1.2)
        ax.set(xlim=(.44, 1.06), xticks=[.5, .75, 1], ylim=ylim, yticks=yticks)
    page.note(u["note"][0], u["note"][1], (
        "The task never lowers A supply.\nThe rule releases the same amount\nper pulse at any supply, so a store\nthat loads more slowly fires less\n"
        "often. The neural policy releases\nsmaller pulses more often. What\nsets its pace is only partly known\n(notes below)."), color=kit.INK)

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY2, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                              ("points", "theory", "Reduced model"), ("line", "neural", "Neural, simulated"),
                              ("line", "symbolic", "Symbolic, simulated"), ("line", "theory", "Reduced model")])
    speed = lambda arm: mean(arm, "native", "wavelength")/mean(arm, "native", "period")
    effect = data["effects"]
    cut = lambda arm, condition: -effect[f"{arm}/{condition}/wavelength"][0]
    low, extra, graded = data["supply"]["low"], data["supply"]["routes"], data["graded"]
    page.legend((
        "The reduced model is a continuum of cells that follow the symbolic rule, read the A they released themselves and share D. "
        "No parameter is fitted. O–R concern one cell and a uniform sheet. S–Z use the 10 × 10 walled sheet of the task.\n"
        f"O, P: mean around release peaks of central cells, hours 96 to 186 ({pulse['neural']['events']:,} neural and "
        f"{pulse['symbolic']['events']:,} symbolic pulses in 12 worlds). Numerals name the interactions that drive each leg. The store "
        "loads for about 6 h while local A is low and the D slope turns positive (4). The rising slope opens export (5) and the "
        "released A opens it further (2), which empties the store within 3 h. The released A (1) and the negative slope behind the "
        "crest then hold loading down for about 4 h. Loading, export and rest add up to the 12 h period. P: the neural slope swings "
        "twice as far as the slope of the rule. The neural policy also loads more D and takes up less D when the slope is positive, "
        "which the rule omits.\n"
        "Q: A release of one central cell in the first world with the D slope hidden from loading and export, and the model cell in a "
        "flat D field. Cells of the rule ring down to steady release: one cell is not a clock. The neural cell keeps pulsing, and the "
        "audit traced this to the A gradient, which the rule does not read.\n"
        "R: computed from the rule and the medium for a small ripple on a uniform sheet without walls. Above 1 a ripple grows. "
        f"Ripples traveling downstream grow fastest at {linear['wavelength']:.1f} length units, with a period of {linear['period']:.1f} h. "
        "Ripples traveling upstream and uniform changes die out, so the wave arises from coupling between cells and travels one way. "
        f"Ticks at the top, wavelengths of the neural ({mean('neural', 'native', 'wavelength'):.1f}) and symbolic ({mean('symbolic', 'native', 'wavelength'):.1f}) waves in S.\n"
        "S: A release in red, the color of A in the drawing and in the rollouts. Cells within 2.5 length units of the midline, "
        "hours 150 to 186 of the first world. Position increases downstream. Crests travel at "
        f"{speed('neural'):.2f} (neural), {speed('symbolic'):.2f} (symbolic) and {model['native']['wavelength']/model['native']['period']:.2f} "
        f"(model) length units per hour. T–Z: 12 worlds per condition, bars are 95% intervals. Intact, the model gives {model['native']['period']:.1f} h "
        f"and {model['native']['wavelength']:.1f} length units (symbolic {mean('symbolic', 'native', 'period'):.1f} h and "
        f"{mean('symbolic', 'native', 'wavelength'):.1f}, neural {mean('neural', 'native', 'period'):.1f} h and "
        f"{mean('neural', 'native', 'wavelength'):.1f}). The model and both policies agree that hiding the slope shortens the cycle at "
        f"loading and lengthens it at export (T). U: the neural wave is shorter and shortens under both cuts (by {cut('neural', 'cut_Dg_P'):.1f} and "
        f"{cut('neural', 'cut_Dg_R'):.1f} length units). The symbolic wave shortens by {cut('symbolic', 'cut_Dg_P'):.1f} and "
        f"{cut('symbolic', 'cut_Dg_R'):.1f}. The steep D export of the rule accounts for part of the gap: a rule with a graded D export "
        f"fitted to the neural response of panel G gives {graded['native']['wavelength']:.1f} length units intact and "
        f"{graded['cut_Dg_P']['wavelength']:.1f} and {graded['cut_Dg_R']['wavelength']:.1f} under the cuts, but a weaker wave (directed power "
        f"{graded['native']['power']:.2f} against {mean('symbolic', 'native', 'power'):.2f}), and was not adopted. "
        "V: a plane wave of spacing 3 or 8 "
        "length units was forced for 72 h, then released. Medians of 12 worlds. W: the D diffusivity of the medium was changed with both "
        "policies fixed. Dotted, model on the sheet. Grey, the fastest-growing ripple of panel R, which follows "
        f"{linear['wavelength']/np.sqrt(.2):.1f} × √diffusivity.\n"
        "X–Z: A loading was multiplied by the given share from hour 0. Dotted, model on the sheet. A cell of the rule releases "
        f"{low['symbolic_full']:.1f} units of A per pulse at full supply and {low['symbolic_low']:.1f} at 60%, so its period grows as supply "
        f"falls. A neural cell releases {low['neural_full']:.1f} and {low['neural_low']:.1f} units, and its period falls from "
        f"{mean('neural', 'native', 'period'):.1f} to {mean('neural', 'supply_x0.6', 'period'):.1f} h. Part of that speed-up was traced: "
        f"at 60% supply, hiding the D slope from D loading, export and uptake lengthens the neural period by {extra['flat_D_at_Dall'][0]:.1f} h "
        f"[{extra['flat_D_at_Dall'][1]:.1f}, {extra['flat_D_at_Dall'][2]:.1f}], and holding C by {effect['neural/supply+hold_C/period'][0]:.1f} h. "
        "The rule has neither response."), width=kit.RIGHT - kit.LEFT)
    return page


def build(number):
    data = read(kit.DATA/"108.json")
    return [first_sheet(number, data), second_sheet(number, data)]
