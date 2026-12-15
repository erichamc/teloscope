# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Population control: the complete cell rule, evidence for each interaction, and the census it implies.

The symbolic policy is the revised rule refinements/aligned_population_control.py (record in refinements/aligned_population_control.md).

Data: pages/data/032.json and 032_worlds.csv, written by pages/analysis/model_population_control.py from replays and
probes made with pages/tools/sim.py and pages/analysis/study_population_control.py.

    STUDY_032_CELLS=1 python pages/tools/sim.py 032 --study pages/analysis/study_population_control.py --arm neural symbolic \
        --conditions native --seeds $(seq 67201 67216) --out <raw>
    python pages/tools/sim.py 032 --study pages/analysis/study_population_control.py --arm neural symbolic \
        --conditions hide_D_birth hide_D_death hide_C_death hide_A_death hide_contact_death D_release_off \
        hold_D_release hold_D_synthesis hide_C_birth hide_B_birth --seeds $(seq 67201 67216) --out <raw>
    python pages/tools/sim.py 032 --study pages/analysis/study_population_control.py --arm neural symbolic \
        --conditions supply_x0.25 supply_x0.5 supply_x0.75 supply_x1.25 supply_x1.5 supply_x2 \
        --seeds $(seq 67201 67216) --out <raw>
    python pages/tools/sim.py 032 --study pages/analysis/study_population_control.py --probe --out <raw>
    python pages/analysis/model_population_control.py

with <raw> = analysis_outputs/survey_mechanism_pages/032/aligned in the BioMARL checkout. The probe reads the native
neural replays, so run it after them.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, paired_stats, read
from pages import kit

CASE = "032"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Every cell releases D, which spreads and persists, so D rises with the census",
    2: "D and the short-lived signal C stop division",
    3: "D above a cell's threshold triggers its death, and C adds to D",
    4: "A and B at a cell's own site raise that threshold and contact lowers it, so newcomers die first",
    5: "Low D speeds D release, so a founding colony builds D early",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 228), x=63, y=233, w=468, h=120, zoom=1.3)
COLUMNS = [63, 169, 275, 381, 487]
CELLS = dict(letters=371, band=(375, 108), top=413, h=46, foot=477.5, w=46, x=[63, 152, 241, 330, 419, 508])
COLONIES = dict(letters=497, band=(501, 108), top=539, h=46, foot=603.5, w=56, x=COLUMNS)
PREDICT = dict(letters=623, band=(627, 112), top=665, h=50, foot=733.5, w=[50, 56, 56, 56, 56],
               x=[63, 175, 278, 381, 487])
KEY, NOTES = 755, 769


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Three scenes: the signals every cell makes, the division brake, and who dies."""
    # 1. Every cell stores and releases D, makes short-lived C, and keeps A and B at its own site.
    g.words(ax, 52, 6, "Every cell signals", color=g.MUTED)
    g.cell(ax, 14, 41, 10.5)
    for dx, dy in ((-4, -4.5), (3.5, -5), (-5, 3.5), (4.5, 3)):
        g.token(ax, 14 + dx, 41 + dy, "D", 2.2)
    g.words(ax, 14, 41, "D store", zorder=6)
    g.arrow(ax, (24, 36), (55, 25.5)); g.verb(ax, 47.5, 36.5, "Release D"); numeral(ax, 30.5, 28, 1)
    g.halo(ax, 68, 22, 12.5, "D"); g.cloud(ax, 68, 22, "D", label=None)
    g.words(ax, 83.5, 22, "D, broad,\nlasts 50 h", align="left")
    g.bar(ax, (63, 11), (42.3, 25.6), g.COLOR["D"], rad=.45); numeral(ax, 43.5, 13.5, 5)
    g.arrow(ax, (25, 44.5), (55.5, 50)); g.verb(ax, 41, 54.5, "Make C")
    g.cloud(ax, 64, 51.5, "C", label=None)
    g.words(ax, 72.5, 51.5, "C, shorter range,\nlasts 5 h", align="left")
    g.arrow(ax, (21.5, 50), (42, 67)); g.verb(ax, 18.5, 66, "Make A, B")
    g.halo(ax, 49, 70.5, 5.2, "A"); g.token(ax, 49, 70.5, "A", 3.3)
    g.halo(ax, 58, 70.5, 5.2, "B"); g.token(ax, 58, 70.5, "B", 3.3)
    g.words(ax, 66, 70.5, "A, B build up\nat its own site", align="left")
    g.words(ax, 56, 86, "D and C rise with the number of cells", size=g.CAPTION)

    # 2. D and C stop division. B at the cell's site favors it.
    g.words(ax, 172, 6, "Division", color=g.MUTED)
    g.cell(ax, 136, 46, 7)
    g.arrow(ax, (144.5, 46), (196, 46)); g.verb(ax, 185, 51.5, "Divide")
    g.daughters(ax, 205, 46, "A", r=3.6)
    g.cloud(ax, 160, 20, "D", label="left")
    g.bar(ax, (160, 27.5), (160, 42.3), g.COLOR["D"]); numeral(ax, 166.5, 34, 2)
    g.cloud(ax, 160, 72, "C", label="left")
    g.bar(ax, (160, 64.5), (160, 49.7), g.COLOR["C"]); numeral(ax, 166.5, 58, 2)
    g.cloud(ax, 181, 20, "B", count=2, label=None); g.words(ax, 188.5, 20, "Own B", align="left")
    g.arrow(ax, (181, 26.5), (181, 43), g.COLOR["B"])
    g.words(ax, 172, 86, "D and C stop division. B favors it", size=g.CAPTION)

    # 3. D and C together trigger death. A cell's own A and B protect it, and contact exposes a newcomer.
    g.words(ax, 250, 6, "Resident", color=g.MUTED)
    g.words(ax, 330, 6, "Newcomer", color=g.MUTED)
    g.cloud(ax, 282.5, 13, "D", label="above"); g.cloud(ax, 299.5, 13, "C", label="above")
    g.cell(ax, 238, 44, 5)
    g.arrow(ax, (244.5, 44), (274, 44)); g.verb(ax, 249.5, 38.5, "Die"); g.loss(ax, 279.5, 44)
    g.arrow(ax, (286.5, 19.5), (266.5, 40.3), rad=.12); numeral(ax, 271.5, 26, 3)
    g.token(ax, 252, 64, "A", 3.3); g.token(ax, 258.5, 64, "B", 3.3)
    g.bar(ax, (255.2, 59), (255.2, 47.7), g.MUTED); numeral(ax, 261.5, 53.5, 4)
    g.words(ax, 247, 73.5, "Own A, B at its site")
    g.cell(ax, 306, 44, 5); g.cell(ax, 314, 44, 5)
    g.arrow(ax, (320.5, 44), (345.5, 44)); g.verb(ax, 340, 49.5, "Die"); g.loss(ax, 351, 44)
    g.arrow(ax, (295.5, 19.5), (331, 40.3), rad=-.12); numeral(ax, 320.5, 24, 3)
    g.words(ax, 318, 63, "Daughter or added cell:\ntouches a neighbor,\nnew site, little A, B"); numeral(ax, 284.5, 63, 4)
    g.words(ax, 296, 86, "D with C kills newcomers before residents", size=g.CAPTION)


def build(number):
    data = read(kit.DATA/"032.json")
    worlds, dose = data["worlds"], data["dose"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "A colony must grow to 64\ncells and hold that number\nwhile cells are added or\nremoved at random times.\nCells also die at random,\n0.5% per hour.", color=kit.INK)
    page.note(kit.LEFT, 149, "Each disc is a cell. Glow,\nsecreted ligands. Both rows\nstart from the same 16 cells.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-H. Single cells: one sensed input replaced -----------------------------------------------
    e = CELLS
    page.band(*e["band"], "Evidence in single cells: mean decision when one sensed input is replaced")

    def panel(layout, i, heading, n, xlabel, ylabel):
        width = layout["w"][i] if isinstance(layout["w"], list) else layout["w"]
        page.letter(layout["x"][i] - 30, layout["letters"])
        return page.axes(layout["x"][i], layout["top"], width, layout["h"], heading, n, layout["foot"], xlabel, ylabel)

    def response(ax, name, **style):
        d = dose[name]
        ax.plot(d["x"], d["symbolic"], **{**kit.STYLE["symbolic"], **style.get("line", {})})
        ax.plot(d["x"][::style.get("every", 2)], d["neural"][::style.get("every", 2)],
                **{**kit.POINTS["neural"], **style.get("points", {})})

    ax = panel(e, 0, "D stops\ndivision", 2, "Sensed D", "Division probability")
    response(ax, "division_by_D")
    ax.set(xlim=(2.5, 6.5), xticks=[3, 4, 5, 6], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(e, 1, "C stops\ndivision", 2, "Sensed C", "Division probability")
    response(ax, "division_by_C", every=1)
    ax.set(xlim=(0, .4), xticks=[0, .2, .4], ylim=(-.04, 1.04), yticks=[0, 1])

    hollow = dict(mfc="white", mec=NEURAL, mew=.6)
    ax = panel(e, 2, "D kills daughters\nbefore residents", 3, "Sensed D", "Death probability")
    response(ax, "daughter_death_by_D")
    response(ax, "resident_death_by_D", points=hollow)
    ax.set(xlim=(.6, 8), xticks=[2, 4, 6, 8], ylim=(-.04, 1.04), yticks=[0, 1])
    for y, words, style in ((.92, "Daughters", {}), (.72, "Residents", hollow)):
        ax.scatter([1.05], [y], s=kit.POINTS["neural"]["ms"]**2, marker="o", fc=style.get("mfc", NEURAL), ec=NEURAL, lw=.6, zorder=3)
        ax.text(1.5, y, words, fontsize=5, ha="left", va="center", color=MUTED)

    ax = panel(e, 3, "C adds to D\nat death", 3, "Sensed C", "Death probability")
    response(ax, "daughter_death_by_C", every=1)
    response(ax, "resident_death_by_C", every=1, points=hollow)
    ax.set(xlim=(0, .8), xticks=[0, .4, .8], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(e, 4, "Own B protects\na daughter", 4, "Sensed B", "Death probability")
    response(ax, "daughter_death_by_B", every=1)
    ax.set(xlim=(3, 11), xticks=[4, 7, 10], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(e, 5, "Low D speeds\nD release", 5, "Sensed D", "D release rate (per h)")
    response(ax, "founding_release_by_D", every=1)
    ax.set(xlim=(0, 6), xticks=[0, 3, 6], ylim=(0, .62), yticks=[0, .3, .6])

    # I-M. Colonies: one input hidden from one decision --------------------------------------------
    c = COLONIES
    page.band(*c["band"], "Evidence in colonies: one input hidden from one decision, or one action changed")

    def colonies(ax, quantity, conditions, labels):
        kit.paired(ax, {arm: np.column_stack([worlds[f"{arm}/{name}"][quantity] for name in conditions])
                        for arm in ("neural", "symbolic")}, labels)

    ax = panel(c, 0, "Without D release\nthe colony fills up", 1, "D release", "Cells, late")
    colonies(ax, "census", ["native", "D_release_off"], ["Intact", "Off"])
    ax.axhline(64, color=kit.GREY, lw=.4, zorder=0)
    ax.set(ylim=(0, 132), yticks=[0, 64, 128])

    ax = panel(c, 1, "Hiding D or C\nfrees division", 2, "Hidden at division", "Births per h")
    colonies(ax, "births", ["native", "hide_D_birth", "hide_C_birth"], ["None", "D", "C"])
    ax.set(ylim=(0, 3.2), yticks=[0, 1, 2, 3])

    ax = panel(c, 2, "Hiding D stops death,\nhiding C lowers it", 3, "Hidden at death", "Deaths per h")
    colonies(ax, "deaths", ["native", "hide_D_death", "hide_C_death"], ["None", "D", "C"])
    ax.set(ylim=(-.02, .62), yticks=[0, .3, .6])

    ax = panel(c, 3, "A protects,\ncontact exposes", 4, "Hidden at death", "Deaths per h")
    colonies(ax, "deaths", ["native", "hide_A_death", "hide_contact_death"], ["None", "A", "Contact"])
    ax.set(ylim=(-.04, 1.3), yticks=[0, .6, 1.2])

    ax = panel(c, 4, "Fast early release\nlimits the overshoot", 5, "D level read by release", "Overshoot (cells)")
    colonies(ax, "overshoot", ["native", "hold_D_release"], ["Real", "Mature"])
    ax.set(ylim=(-1, 34), yticks=[0, 15, 30])

    # N-R. From the rule to the census ------------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the colony, against the simulated policies")
    medium = data["medium"]

    ax = panel(d, 0, "A, B mark a cell's site,\nC, D the colony (computed)", None, "Hours of release", "Level per unit release")
    hours = np.array(medium["hours"])
    for ligand, source, name, dash, height in (("B", "own", "B, own site", "-", 15.5), ("A", "own", "A, own site", "-", 5.6),
                                               ("D", "sheet", "D, 64 cells", (0, (1, 1.4)), 40.),
                                               ("C", "sheet", "C, 64 cells", (0, (1, 1.4)), 2.2)):
        ax.plot(hours, medium[source][ligand], color=g.COLOR[ligand], lw=.9, ls=dash)
        ax.text(126, height, name, color=g.COLOR[ligand], fontsize=5, va="center", clip_on=False)
    ax.set(xlim=(0, 120), xticks=[0, 60, 120], yscale="log", ylim=(.2, 60), yticks=[1, 10], yticklabels=["1", "10"])
    ax.minorticks_off()

    census = data["census"]
    ax = panel(d, 1, "Census of a\nfounding colony", None, "Time (h)", "Cells")
    span = np.arange(0, 129)
    ax.axhline(64, color=kit.GREY, lw=.4, zorder=0)
    for arm in ("neural", "symbolic"):
        mean, half = np.array(census[f"{arm}/native"]["mean"])[span], np.array(census[f"{arm}/native"]["half_width"])[span]
        ax.fill_between(span, mean - half, mean + half, color=kit.STYLE[arm]["color"], alpha=.14, lw=0)
        ax.plot(span, mean, **kit.STYLE[arm])
    ax.plot(span, np.array(census["model/native"]["mean"])[span], **kit.STYLE["theory"])
    ax.set(xlim=(0, 128), xticks=[0, 64, 128], ylim=(0, 90), yticks=[0, 32, 64])

    def points(ax, xs, values, arm, shift=0.):
        mean, low, high = paired_stats(np.asarray(values, float))
        style = kit.POINTS[arm]
        ax.errorbar(np.asarray(xs) + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                    ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)

    ax = panel(d, 2, "Census against\nD supply", None, "D synthesis (× native)", "Cells, late")
    point = data["set_point"]
    ax.plot(point["supply"], point["census"], **kit.STYLE["theory"])
    scales = [.25, .5, .75, 1, 1.25, 1.5, 2]
    name = lambda s: "native" if s == 1 else f"supply_x{s:g}"
    for arm in ("neural", "symbolic"):
        points(ax, scales, np.column_stack([worlds[f"{arm}/{name(s)}"]["census"] for s in scales]), arm)
    points(ax, scales, np.column_stack([worlds[f"model/{name(s)}"]["census"] for s in scales]), "theory")
    ax.axhline(64, color=kit.GREY, lw=.4, zorder=0)
    ax.set(xlim=(.1, 2.15), xticks=[.5, 1, 2], xticklabels=["0.5", "1", "2"], ylim=(0, 132), yticks=[0, 64, 128])

    recovery = data["recovery"]
    ax = panel(d, 3, "Return after cells\nare added or removed", None, "Time since change (h)", "Change in cells")
    lags = np.array(recovery["lags"])
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    for kind in ("added", "removed"):
        for arm, key in (("neural", "neural"), ("symbolic", "symbolic"), ("theory", "model")):
            ax.plot(lags, recovery[f"{key}/{kind}"]["mean"], **kit.STYLE[arm])
    ax.set(xlim=(0, 32), xticks=[0, 16, 32], ylim=(-19, 19), yticks=[-15, 0, 15])
    ax.text(31, 13.5, "Added", fontsize=5, ha="right", color=MUTED)
    ax.text(31, -15.5, "Removed", fontsize=5, ha="right", color=MUTED)

    ax = panel(d, 4, "Turnover with and\nwithout the D brake", None, "D at division", "Births per h")
    kit.paired(ax, {arm: np.column_stack([worlds[f"{key}/{condition}"]["births"] for condition in ("native", "hide_D_birth")])
                    for arm, key in (("neural", "neural"), ("symbolic", "symbolic"), ("theory", "model"))},
               ["Sensed", "Hidden"], arms=("neural", "symbolic", "theory"), lines=False)
    ax.axhline(point["turnover_unbraked"], color=kit.THEORY, lw=.6, ls=(0, (1, 1.4)), zorder=0)
    ax.text(-.42, point["turnover_unbraked"] + .14, "64 cells / 22 h", fontsize=5, color=MUTED)
    ax.set(ylim=(0, 3.9), yticks=[0, 1, 2, 3])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model"), ("points", "theory", "Reduced model, simulated colony")])
    native = {arm: np.mean(worlds[f"{arm}/native"]["census"]) for arm in ("neural", "symbolic", "model")}
    early = lambda arm, condition: np.mean(worlds[f"{arm}/{condition}"]["early_deaths"])
    page.legend((
        "C–H: mean decision over up to 2,000 recorded cell states of the neural colony with one sensed level replaced. C, D: cells free to divide. "
        "E, F: daughters at their first decision (filled) and cells at least 24 h old (open). G: daughters. H: cells in the first 42 h.\n"
        "I–M: 16 matched worlds, grey lines join a world, bars are 95% intervals. The world holds at most 128 cells. Cells, births and programmed deaths are means over hours 128–255. "
        f"K: hiding C at death also removes the programmed deaths of the first 64 h ({early('neural', 'native'):.1f} to {early('neural', 'hide_C_death'):.1f} per world, "
        f"symbolic {early('symbolic', 'native'):.1f} to {early('symbolic', 'hide_C_death'):.1f}). "
        "M: the release decision reads D = 4.9, the level of a mature colony, from the start. Overshoot is the highest census before the first imposed change, minus 64. "
        f"Not shown: hiding B at division lowers the late census to {np.mean(worlds['neural/hide_B_birth']['census']):.1f} cells (symbolic {np.mean(worlds['symbolic/hide_B_birth']['census']):.1f}).\n"
        "N: level sensed per unit release rate, from diffusion and decay on the simulation grid: at the releasing cell (solid) and as the colony mean for 64 cells (dotted). "
        "O–R: the reduced model is a colony of cells that follow the symbolic rule, sense their own site and share the colony mean, with no fitted parameter. "
        f"Its late census is {native['model']:.1f} cells (neural {native['neural']:.1f}, symbolic {native['symbolic']:.1f}). O, Q: dotted, the simulated model colony. O: mean of 16 worlds, bands are 95% intervals. "
        f"P: dotted, the census at which division balances loss, in closed form. Q: changes of at least 8 cells imposed on a colony of at least 56 "
        f"({recovery['neural/added']['events']} additions and {recovery['neural/removed']['events']} removals in the neural worlds). "
        "R: dotted, every cell dividing once per 22 h, the shortest interval the division clock allows."), width=kit.RIGHT - kit.LEFT)
    return page
