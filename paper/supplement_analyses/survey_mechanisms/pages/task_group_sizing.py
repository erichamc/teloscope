# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Group sizing: the complete cell rule, evidence for each interaction, and what the rule implies for groups.

The symbolic policy is refinements/aligned_group_sizing.py (the guide rule with its motor refitted to the trained
policy and ligand A added; record in refinements/aligned_group_sizing.md).

Data: pages/data/002.json and 002_worlds.csv, written by pages/analysis/model_group_sizing.py from replays made with
pages/tools/sim.py and pages/analysis/study_group_sizing.py.

    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --probe --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural symbolic \
        --conditions native release_off release_AB_off release_CD_off release_A_off no_grad_A no_grad_C no_grad_D \
        no_grad_CD chem_hold motor_hold --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural \
        --conditions motor_isotropic iso_release_A_off iso_release_CD_off iso_no_grad_A iso_no_grad_C iso_no_grad_D \
        iso_no_grad_CD iso_no_contact iso_motor_hold iso_motor_A_hold no_contact chem_A_hold motor_A_hold \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural \
        --conditions isopull_N1 isopull_N2 isopull_N3 isopull_N4 isopull_N6 isopull_N8 isopull_N10 \
        --seeds $(seq 67201 67206) --steps 112 --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural symbolic \
        --conditions release_x0.25 release_x0.5 release_x0.75 release_x1.5 read_x0.5 read_x0.75 read_x1.5 read_x2 \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural symbolic \
        --conditions static_N1 static_N2 static_N3 static_N4 static_N6 static_N8 static_N12 static_N20 \
        --seeds $(seq 67201 67206) --steps 112 --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural symbolic \
        --conditions pull_N1 pull_N2 pull_N3 pull_N4 pull_N6 pull_N8 pull_N10 \
        --seeds $(seq 67201 67206) --steps 112 --out <raw>
    python pages/tools/sim.py 002 --study pages/analysis/study_group_sizing.py --arm neural symbolic \
        --conditions pair_N4_d1.6 pair_N4_d2 pair_N4_d2.5 pair_N4_d3 pair_N6_d1.6 pair_N6_d2 pair_N6_d2.5 \
        pair_N6_d3 pair_N8_d1.6 pair_N8_d2 pair_N8_d2.5 pair_N8_d3 --seeds $(seq 67201 67206) --steps 112 --out <raw>
    python pages/analysis/model_group_sizing.py

with <raw> = analysis_outputs/survey_mechanism_pages/002 in the BioMARL checkout.
"""
import numpy as np

import mechanism_grid as g
from common import GREY, MUTED, paired_stats, read
from pages import kit

CASE = "002"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Every cell releases A, C and D: A reaches only the cells it touches, C its group, and D the whole tissue",
    2: "Cells climb the gradients of D and C and, with a tenth of the weight, of A",
    3: "High C or D lowers the release of C and D",
    4: "High C or D slows the climb",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 229), x=63, y=235, w=468, h=113, zoom=1.3)
EVIDENCE = dict(band=(364, 212), w=60, h=44, x=[63, 169, 275, 381, 487],
                rows=[dict(letters=360, top=404, foot=466.5), dict(letters=482, top=508, foot=570.5)])
PREDICT = dict(letters=588, band=(592, 116), top=632, h=50, foot=700.5, w=52, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 716, 727
TARGET = 6


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Three scenes: release and its gate, movement and its brake, and the consequence for groups."""
    # 1. Every cell releases A, C and D. High C or D lowers the release of C and D. A is released steadily.
    g.words(ax, 56, 7, "Release", color=g.MUTED)
    g.cell(ax, 14, 39, 7)
    g.arrow(ax, (22.5, 39), (74, 39)); g.verb(ax, 39, 33.5, "Release C, D"); numeral(ax, 28, 45.5, 1)
    g.halo(ax, 68, 18, 6.5, "C"); g.cloud(ax, 68, 18, "C", label=None)
    g.words(ax, 77, 18, "C, short range", align="left")
    g.halo(ax, 68, 61, 11, "D"); g.cloud(ax, 68, 61, "D", label=None)
    g.words(ax, 81.5, 61, "D, long range", align="left")
    g.bar(ax, (66.5, 26.5), (63, 35.6), g.COLOR["C"])
    g.bar(ax, (64, 52.5), (60.5, 42.4), g.COLOR["D"])
    numeral(ax, 72.5, 31, 3); numeral(ax, 69.5, 46.5, 3)
    g.arrow(ax, (14, 47.5), (14, 63.5)); g.verb(ax, 17.5, 55, "Release A", align="left"); numeral(ax, 8, 55, 1)
    g.halo(ax, 14, 70.5, 4.5, "A"); g.cloud(ax, 14, 70.5, "A", label=None)
    g.words(ax, 22, 70.5, "A, shortest range", align="left")
    g.words(ax, 60, 83, "High C or D lowers release of C and D", size=g.CAPTION)

    # 2. Cells climb the three gradients toward a group. High C or D slows them.
    g.words(ax, 187, 7, "Movement", color=g.MUTED)
    g.halo(ax, 150, 45, 32, "D"); g.halo(ax, 150, 45, 13.5, "C"); g.halo(ax, 150, 45, 8, "A")
    for dx, dy in ((-3.6, -2.2), (3.6, -2.2), (0, 4)):
        g.cell(ax, 150 + dx, 45 + dy, 3.4, lw=.5)
    g.words(ax, 150, 27, "C field"); g.words(ax, 150, 17.5, "D field"); g.words(ax, 150, 35.3, "A field")
    g.words(ax, 150, 62.5, "Group", color=g.MUTED)
    g.cell(ax, 204, 45, 5.5)
    g.arrow(ax, (197, 45), (170, 45)); g.verb(ax, 185, 50.5, "Move"); numeral(ax, 176, 39.5, 2)
    g.words(ax, 211.5, 45, "toward higher\nD, C and,\nweakly, A", align="left", color=g.MUTED)
    g.token(ax, 186, 22.5, "C", 3.3); g.token(ax, 192, 22.5, "D", 3.3)
    g.words(ax, 197.5, 22.5, "High C, D: slower", align="left")
    g.bar(ax, (189, 27), (189, 42.4), g.MUTED); numeral(ax, 195, 34.5, 4)
    g.words(ax, 187, 83, "Cells climb the gradients, slower where crowded", size=g.CAPTION)

    # 3. The outcome: release per cell falls as a group fills, so its pull grows less than its size.
    g.words(ax, 312, 7, "In the tissue", color=g.MUTED)
    g.halo(ax, 284, 44, 17, "D")
    for dx in (-3.5, 3.5):
        g.cell(ax, 284 + dx, 44, 3.2, lw=.5)
    g.halo(ax, 337, 44, 19, "D")
    for dx, dy in g.hexdisc(1, 6.6):
        g.cell(ax, 337 + dx, 44 + dy, 3.2, lw=.5)
    g.words(ax, 284, 20.5, "Few cells:\neach releases much", color=g.MUTED)
    g.words(ax, 337, 18.5, "Many cells:\neach releases little", color=g.MUTED)
    g.words(ax, 284, 66.5, "D field", color=g.MUTED); g.words(ax, 337, 68.5, "D field", color=g.MUTED)
    g.words(ax, 312, 83, "Pull grows less than group size", size=g.CAPTION)


def census(worlds, arm, conditions, key="outer"):
    return np.column_stack([worlds[f"{arm}/{c}"][key] for c in conditions])


def build(number):
    data = read(kit.DATA/"002.json")
    worlds, dose = data["worlds"], data["dose"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "About 40 motile cells must\ngather into separate\ngroups of six: six cells\nwithin 0.83 of each cell\nand no others within 1.67.", color=kit.INK)
    page.note(kit.LEFT, 143, "Glow, extracellular ligand.\nBoth rows start from the\nsame world. Lengths are\nin world units: side\n10, cell diameter 0.5.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-L. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")
    count = iter(range(10))

    def panel(heading, n, xlabel, ylabel):
        i = next(count)
        row = e["rows"][i//5]
        x = e["x"][i % 5]
        page.letter(x - 30, row["letters"])
        return page.axes(x, row["top"], e["w"], e["h"], heading, n, row["foot"], xlabel, ylabel)

    def cut(ax, conditions, labels, width=.24):
        kit.paired(ax, {arm: census(worlds, arm, conditions) for arm in ("neural", "symbolic")}, labels, width=width)
        ax.axhline(TARGET, color=kit.INK, lw=.5, ls=(0, (3, 2)), zorder=0)
        ax.set(ylim=(0, 20), yticks=[0, 10, 20])

    ax = panel("Without release\nno groups form", 1, "Ligands released", "Cells within 1.67")
    cut(ax, ["native", "release_AB_off", "release_CD_off", "release_off"], ["All", "C, D", "A, B", "None"])

    for ligand, top in (("D", .82), ("C", .82), ("A", 3.1)):
        ax = panel("Cells climb the A\ngradient, weakly" if ligand == "A" else f"Cells climb\nthe {ligand} gradient", 2,
                   f"{ligand} gradient (per length)", "Climbing speed (length/h)")
        grid = dose["gradient_A" if ligand == "A" else "gradient"]
        kit.response(ax, grid, {"symbolic": dose[f"symbolic_steer_{ligand}"], "neural": dose[f"neural_steer_{ligand}"]})
        ax.set(xlim=(0, top), xticks=[0, 1.5, 3] if ligand == "A" else [0, .4, .8], ylim=(-.004, .12), yticks=[0, .06, .12])

    ax = panel("Hiding C and D gradients\nimpairs grouping", 2, "Gradient hidden from motion", "Cells within 1.67")
    cut(ax, ["native", "no_grad_A", "no_grad_C", "no_grad_D", "no_grad_CD"], ["None", "A", "C", "D", "C, D"], width=.3)

    ax = panel("C lowers\nD release", 3, "Sensed C", "D release (per h)")
    kit.response(ax, dose["C"], {"symbolic": dose["symbolic_qD_by_C"], "neural": dose["neural_qD_by_C"]})
    ax.set(xlim=(0, 2.4), xticks=[0, 1, 2], ylim=(-.02, .6), yticks=[0, .3, .6])

    ax = panel("D lowers\nC release", 3, "Sensed D", "C release (per h)")
    kit.response(ax, dose["D"], {"symbolic": dose["symbolic_qC_by_D"], "neural": dose["neural_qC_by_D"]})
    ax.set(xlim=(0, 4.8), xticks=[0, 2, 4], ylim=(-.03, .8), yticks=[0, .4, .8])

    ax = panel("Release blind to crowding:\nlarger neighborhoods", 3, "C, D read by release", "Cells within 1.67")
    cut(ax, ["native", "chem_hold"], ["True", "Fixed"])

    ax = panel("C slows\nthe climb", 4, "Sensed C", "Climbing speed (length/h)")
    kit.response(ax, dose["C"], {"symbolic": dose["symbolic_pull_D_by_C"], "neural": dose["neural_pull_D_by_C"]})
    ax.set(xlim=(0, 2.4), xticks=[0, 1, 2], ylim=(-.004, .12), yticks=[0, .06, .12])

    ax = panel("Removing the brake\nchanges size little", 4, "C, D read by motion", "Cells within 1.67")
    cut(ax, ["native", "motor_hold"], ["True", "Fixed"])

    # M-R. From the rule to the groups ---------------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    def marks(ax, x, values, arm, shift=0.):
        """World means with 95% intervals. values is worlds x points and may hold empty entries."""
        values, x = np.array(values, float), np.asarray(x, float) + shift
        mean, low, high = (np.array(v) for v in zip(*[paired_stats(column[~np.isnan(column)][:, None]) if (~np.isnan(column)).sum() > 1
                                                      else (np.array([np.nan]),)*3 for column in values.T]))
        mean, low, high = mean[:, 0], low[:, 0], high[:, 0]
        style = kit.POINTS[arm]
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                    mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)

    kernel = data["kernel"]
    ax = plot(0, "Where released ligand\nis sensed (computed)", "Distance from source", "Level per unit released")
    for ligand, at, height in (("A", 2.05, .03), ("C", 5.15, .0075), ("D", 5.15, .4)):
        ax.plot(kernel["r"], kernel[ligand], color=g.COLOR[ligand], lw=.9)
        ax.text(at, height, ligand, color=g.COLOR[ligand], fontsize=5, va="center", clip_on=False)
    ax.set(xlim=(0, 5), xticks=[0, 2.5, 5], xticklabels=["0", "2.5", "5"], yscale="log", ylim=(.005, 10), yticks=[.01, .1, 1, 10],
           yticklabels=["0.01", "0.1", "1", "10"])
    ax.minorticks_off()

    sizes = data["sizes"]
    n = np.array(sizes["size"])
    ax = plot(1, "D release of a group\nagainst its size", "Cells in group", "D release (per h)")
    lone = np.nanmean(np.array(sizes["model"]["q_D"], float), axis=0)[0]
    ax.plot(n, lone*n, color=GREY, lw=.6)
    for arm, shift in (("symbolic", .2), ("neural", -.2)):
        marks(ax, n, sizes[arm]["q_D"], arm, shift)
    ax.plot(n, np.nanmean(np.array(sizes["model"]["q_D"], float), axis=0), zorder=6, **kit.STYLE["theory"])
    ax.set(xlim=(0, 12.6), xticks=[1, 6, 12], ylim=(0, 1.6), yticks=[0, .8, 1.6])

    pull = data["pull"]
    ax = plot(2, "Pull on a cell 2.0\nfrom a group of N cells", "Cells in group", "Inward speed (length/h)")
    at = pull["r"].index(2.0)
    ax.plot(pull["N"], np.array(pull["model"], float)[:, at], **kit.STYLE["theory"])
    for arm in ("symbolic", "neural"):
        marks(ax, pull["N"], np.array(pull[arm], float)[:, :, at].T, arm)
    ax.set(xlim=(0, 10.5), xticks=[1, 5, 10], ylim=(0, .15), yticks=[0, .07, .14])

    scales = [.5, .75, 1, 1.5, 2]
    names = ["native" if s == 1 else f"read_x{s:g}" for s in scales]
    ax = plot(3, "D level compensates\na scaled reading", "Level read by release (× true)", "Sensed D")
    ax.plot(scales, [np.mean(worlds[f"model/{c}"]["D"]) for c in names], **kit.STYLE["theory"])
    for arm in ("symbolic", "neural"):
        marks(ax, scales, census(worlds, arm, names, "D"), arm)
    ax.set(xlim=(.4, 2.1), xticks=[.5, 1, 2], xticklabels=["0.5", "1", "2"], ylim=(0, 4.6), yticks=[0, 2, 4])

    course = data["course"]
    ax = plot(4, "No set size: neighbor-\nhoods keep growing", "Time (h)", "Cells within 1.67")
    for arm in ("neural", "symbolic"):
        kit.band_line(ax, course["hours"], course[f"{arm}/native"], arm)
    ax.plot(course["hours"], np.mean(course["model/native"], axis=0), **kit.STYLE["theory"])
    ax.axhline(TARGET, color=kit.INK, lw=.5, ls=(0, (3, 2)), zorder=0)
    ax.set(xlim=(0, 256), xticks=[0, 128, 256], ylim=(0, 16), yticks=[0, 8, 16])

    scales = [.25, .5, .75, 1, 1.5]
    names = ["native" if s == 1 else f"release_x{s:g}" for s in scales]
    ax = plot(5, "Neighborhood against\nrelease strength", "Release (× native)", "Cells within 1.67")
    ax.plot(scales, [np.mean(worlds[f"model/{c}"]["outer"]) for c in names], **kit.STYLE["theory"])
    for arm in ("symbolic", "neural"):
        marks(ax, scales, census(worlds, arm, names), arm)
    ax.axhline(TARGET, color=kit.INK, lw=.5, ls=(0, (3, 2)), zorder=0)
    ax.set(xlim=(.15, 1.6), xticks=[.25, 1, 1.5], xticklabels=["0.25", "1", "1.5"], ylim=(0, 16), yticks=[0, 8, 16])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    late = lambda arm, condition, key="outer": np.mean(worlds[f"{arm}/{condition}"][key])

    def change(arm, condition, base="native"):
        """Paired change in cells within 1.67, with its 95% interval over worlds."""
        mean, low, high = paired_stats(np.subtract(worlds[f"{arm}/{condition}"]["outer"], worlds[f"{arm}/{base}"]["outer"])[:, None])
        return f"{mean[0]:+.1f} [{low[0]:.1f}, {high[0]:.1f}]".replace("-", "−")

    fit = data["motor_fit"]
    at = dose["gradient"].index(.3)
    added = lambda *args: change(*args).lstrip("+")
    page.legend((
        "Cells within 1.67 include the cell itself, averaged over cells and hours 224–255. Dashed line, the target of six. "
        f"Counts within 0.83 are {late('neural', 'native', 'core'):.1f} (neural), {late('symbolic', 'native', 'core'):.1f} (symbolic) and {late('model', 'native', 'core'):.1f} (model): groups are compact but not separate. "
        "C, G, J, L: 12 matched worlds, grey lines join a world, bars are 95% intervals. J, L: Fixed, release (J) or motion (L) reads C = 1.1 and D = 2.0 "
        "in place of the true levels. D–F, H, I, K: mean over 2,000 recorded cell states with one input replaced. H, I: steady release implied by the synthesis, turnover and export commands. "
        "D–F, K: a cell touching no other (contact inputs zero), with only the named gradient. Speed along it, averaged over the four axis directions. K: at a D gradient of 0.3.\n"
        f"The rule's motor constants were fitted to the neural velocity command of such free cells in 3,000 recorded states (R² = {fit['r2_rule']:.2f}). The neural motor has two parts that the rule lacks. "
        "It drifts along fixed axes at a speed set by the sensed levels. Averaging its command over the eight symmetries of the square removes the drift and leaves the tissue unchanged "
        f"({late('neural', 'motor_isotropic'):.1f} cells against {late('neural', 'native'):.1f}), so D–F, K and O show the averaged command. And a cell touching others climbs at about half speed "
        f"({dose['neural_steer_D_touching'][at]:.3f} against {dose['neural_steer_D'][at]:.3f} at a D gradient of 0.3). Hiding contact from the averaged motor changes the neighborhood by {change('neural', 'iso_no_contact', 'motor_isotropic')}.\n"
        f"C: without A release the neural neighborhood gains {added('neural', 'release_A_off')} cells. This needs the drift: with the averaged motor it gains {added('neural', 'iso_release_A_off', 'motor_isotropic')}, "
        f"and the rule gains {added('symbolic', 'release_A_off')}. The neural policy still gathers without C and D ({late('neural', 'release_CD_off'):.1f} cells) and the rule does not ({late('symbolic', 'release_CD_off'):.1f}). "
        f"G: hiding the A gradient adds {added('neural', 'no_grad_A')} cells in the neural policy and {added('symbolic', 'no_grad_A')} in the rule. "
        "K: the neural climb peaks near C = 0.6 and the rule's falls throughout. L: removing the brake barely changes neighborhood size. B is not in the rule, and the neural policy releases little of it.\n"
        "M: level sensed at a distance from a cell releasing one unit per hour. N–R: the reduced model is the rule with each cell's ligand store and the ligand fields in steady state "
        "around the cells' current positions. No parameter is fitted to a tissue. N: groups are cells linked by centre distances below 0.75, hours 24–111, 12 worlds. Grey, "
        "release proportional to size. O: four held groups of N cells and a silent test cell 2.0 away, six worlds. Pull is the speed the test cell commands toward the group. "
        "P: release reads the true C and D levels times the factor shown. "
        "R: C and D export commands times the factor shown. P–R: 12 worlds, 95% band in Q. The rule restrains growth but sets no group size."),
        width=kit.RIGHT - kit.LEFT)
    return page
