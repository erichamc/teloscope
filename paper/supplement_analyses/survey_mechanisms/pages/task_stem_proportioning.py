# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Stem proportioning: the complete cell rule, evidence for each interaction, and the set point it implies.

Data: pages/data/025.json and 025_worlds.csv, written by pages/analysis/model_stem_proportioning.py from replays made with
pages/tools/sim.py and pages/analysis/study_stem_proportioning.py, from the audit's bath assay (resolution/025/bath_counts.csv),
its recorded native worlds (inputs/clean-025/references) and the 24 archived worlds of the neural policy.
The symbolic policy is refinements/aligned_stem_proportioning.py.

    python pages/tools/sim.py 025 --study pages/analysis/study_stem_proportioning.py --probe --out <raw>
    python pages/tools/sim.py 025 --study pages/analysis/study_stem_proportioning.py --arm neural symbolic \
        --conditions native hide_B_div hide_C_div hide_D_div Dx0.8_div Dx0.9_div Dx1.1_div Dx1.25_div Dx1.5_div \
        fate_D0 fate_D13 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 025 --study pages/analysis/study_stem_proportioning.py --arm neural symbolic \
        --conditions Bx0.5_div Bx0.75_div Bx0.9_div Bx1.1_div Bx1.25_div Cx0.5_div Cx1.5_div remove_half \
        remove_half_hold_C remove_A24 remove_B24 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 025 --study pages/analysis/study_stem_proportioning.py --arm neural symbolic \
        --conditions pulse_B pulse_D pulse_pair wave terminal_B_off terminal_D_off stem_B_off stem_D_off all_C_off \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 025 --study pages/analysis/study_stem_proportioning.py --arm symbolic --conditions native \
        --seeds $(seq 67213 67224) --out <raw>
    python pages/analysis/model_stem_proportioning.py

with <raw> = analysis_outputs/survey_mechanism_pages/025/aligned in the BioMARL checkout. The task's two
terminal cell types are named A and B in its configuration. The page calls them fate 1 and fate 2, because
letters name ligands in the drawings.
"""
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "025"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Local B raises the probability that a stem commands division",
    2: "Broad D lowers it, and 0.235 D offsets one B",
    3: "Local, short-lived C lowers it too, and follows the number of nearby cells within hours",
    4: "D shifts daughters from stem renewal to the terminal fates",
    5: "A terminal daughter takes either fate with equal odds, whatever the tissue holds",
    6: "Every cell supplies B, C and D, and supply falls as D rises, except for B from stem cells",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 228), x=63, y=233, w=468, h=112, zoom=1.3)
EVIDENCE = dict(band=(365, 203), letters=[361, 481], top=[405, 502], h=42, foot=[465.5, 562.5], w=50,
                x=[63, 151, 239, 327, 415, 503])
PREDICT = dict(letters=584, band=(588, 112), top=628, h=48, foot=694.5, w=50, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 706, 717
LIGAND = {x: g.COLOR[x] for x in "BCD"}


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Three scenes: the division decision, the daughter's fate, and who supplies the three ligands."""
    # 1. A stem divides when local B outweighs broad D and local, short-lived C.
    g.words(ax, 56, 6, "Division decision", color=g.MUTED)
    g.cell(ax, 18, 43, 7, "S"); g.words(ax, 18, 55.5, "Stem cell")
    g.arrow(ax, (26.5, 43), (88, 43)); g.verb(ax, 77, 38, "Divide")
    g.cell(ax, 95, 43, 3.6, "blank", lw=.5); g.words(ax, 97, 51.5, "Daughter")
    g.halo(ax, 46, 18, 7.5, "B"); g.cloud(ax, 46, 18, "B", label=None); g.words(ax, 56, 18, "B, local", align="left")
    g.arrow(ax, (46, 27), (46, 40.2), g.COLOR["B"]); numeral(ax, 52, 33.5, 1)
    g.halo(ax, 40, 68, 11, "D"); g.cloud(ax, 40, 68, "D", label=None); g.words(ax, 27.5, 68, "D, broad", align="right")
    g.bar(ax, (40, 57.5), (40, 45.9), g.COLOR["D"]); numeral(ax, 46, 52, 2)
    g.halo(ax, 68, 66, 7.5, "C"); g.cloud(ax, 68, 66, "C", label=None)
    g.words(ax, 78, 66, "C, local,\nshort-lived", align="left")
    g.bar(ax, (68, 57), (68, 45.9), g.COLOR["C"]); numeral(ax, 74, 52, 3)
    g.words(ax, 56, 81, "B promotes, D and C block division", size=g.CAPTION)

    # 2. The daughter renews the stem pool while D is low and is terminal once D is high.
    g.words(ax, 173, 6, "Fate of the daughter", color=g.MUTED)
    g.cell(ax, 133, 45, 3.6, "blank", lw=.5); g.words(ax, 133, 53.5, "Daughter")
    g.arrow(ax, (137.5, 42.5), (175, 24.5)); g.verb(ax, 169, 36, "Renew")
    g.arrow(ax, (138, 45), (175, 45))
    g.arrow(ax, (137.5, 47.5), (175, 65.5)); g.verb(ax, 151, 63.5, "Mature")
    g.cell(ax, 182, 22, 5, "S"); g.words(ax, 190.5, 22, "Stem cell", align="left")
    g.cell(ax, 182, 45, 5, "A"); g.words(ax, 190.5, 45, "Fate 1", align="left")
    g.cell(ax, 182, 68, 5, "B"); g.words(ax, 190.5, 68, "Fate 2", align="left")
    g.words(ax, 190.5, 56.5, "equal chance", align="left", color=g.MUTED); numeral(ax, 182, 56.5, 5)
    g.cloud(ax, 145, 16, "D", label="left")
    g.bar(ax, (149.2, 22.6), (154.5, 31.2), g.COLOR["D"]); numeral(ax, 158, 22.5, 4)
    g.words(ax, 173, 81, "D turns renewal into terminal cells", size=g.CAPTION)

    # 3. All cells make the three ligands. B and C stay near their sources and D spreads over the tissue.
    g.words(ax, 296, 6, "Supply, range and lifetime", color=g.MUTED)
    for y, kind in ((32, "S"), (43, "A"), (54, "B")):
        g.cell(ax, 243, y, 3.8, kind, lw=.5)
    g.words(ax, 243, 66, "Stem cells and\nboth fates")
    g.arrow(ax, (249, 43), (278, 43)); g.verb(ax, 264, 38, "Make B, C, D")
    g.cloud(ax, 285, 31, "B", count=2, label="right"); g.cloud(ax, 285, 43, "C", count=2, label="right")
    g.cloud(ax, 285, 55, "D", count=2, label="right")
    g.bar(ax, (284, 61), (265, 46), g.COLOR["D"], rad=-.5); numeral(ax, 270, 62.5, 6)
    g.words(ax, 291, 68, "D lowers\nall three", color=g.MUTED)
    g.halo(ax, 326, 35, 21, "D"); g.halo(ax, 326, 35, 11.5, "B")
    spots = [(0, 0, "S"), (6.6, 0, "A"), (-6.6, 0, "B"), (3.3, 5.7, "B"), (-3.3, 5.7, "A"), (3.3, -5.7, "A"), (-3.3, -5.7, "B")]
    for dx, dy, kind in spots:
        g.cell(ax, 326 + dx, 35 + dy, 2.9, kind, lw=.45)
    g.words(ax, 326, 18.5, "D covers the tissue")
    g.words(ax, 326, 52, "B and C stay nearby")
    g.words(ax, 326, 65, "C lasts 5 h,\nB and D 50 h", color=g.MUTED)
    g.words(ax, 296, 81, "D counts all cells, C counts nearby cells fast", size=g.CAPTION)


def build(number):
    data = read(kit.DATA/"025.json")
    worlds, dose = data["worlds"], data["dose"]
    page = kit.Page(number, CASE)

    def column(arm, conditions, name="late_T"):
        return np.column_stack([worlds[f"{arm}/{c}"][name] for c in conditions])

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "One to five stem cells must\nbuild and hold 48 cells of\neach of two terminal fates.\n"
              "Terminal cells are lost at\n0.5% per hour.", color=kit.INK)
    page.note(kit.LEFT, 143, "Green, stem cells. Orange and\nblue, the two terminal fates.\nGlow, secreted ligand. Both\nrows start from the same world.")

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
        """Axes with the heading centered over them and the interaction numerals to its left."""
        page.letter(e["x"][i] - 30, e["letters"][row])
        ax = page.axes(e["x"][i], e["top"][row], e["w"], e["h"], None, None, e["foot"][row], xlabel, ylabel)
        lines = heading.count("\n") + 1
        base = e["top"][row] - 6 - kit.LINE*(lines - 1)
        widest = max(len(part) for part in heading.split("\n"))
        center = e["x"][i] + e["w"]/2 + 4.5*len(n)
        page.text(center, base, heading, ha="center")
        for j, numeral_ in enumerate(reversed(n)):
            page.numeral(center - widest*1.55 - 7 - 9*j, base - 2 + kit.LINE*(lines - 1)/2, numeral_)
        return ax

    def capacity(ax):
        """The most terminal cells that fit: 72 of each fate."""
        ax.axhline(144, color=kit.GREY, lw=.4, zorder=0)
        ax.text(-.42, 139, "Capacity", fontsize=5, ha="left", va="top", color=MUTED)

    def supply(arm, ligand):
        return (np.array(dose[f"{arm}_A_{ligand}_by_D"]) + np.array(dose[f"{arm}_B_{ligand}_by_D"]))/2

    ax = panel(0, 0, "B raises\ndivision", [1], "Sensed B", "Division probability")
    kit.response(ax, dose["B"], {"symbolic": dose["symbolic_division_by_B"], "neural": dose["neural_division_by_B"]})
    ax.set(xlim=(0, 62), xticks=[0, 30, 60], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(0, 1, "D blocks\ndivision", [2], "Sensed D", "Division probability")
    kit.response(ax, dose["D"], {"symbolic": dose["symbolic_division_by_D"], "neural": dose["neural_division_by_D"]})
    ax.set(xlim=(0, 20.5), xticks=[0, 10, 20], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(0, 2, "C blocks\ndivision", [3], "Sensed C", "Division probability")
    kit.response(ax, dose["C"], {"symbolic": dose["symbolic_division_by_C"], "neural": dose["neural_division_by_C"]})
    ax.set(xlim=(0, 4.1), xticks=[0, 2, 4], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(0, 3, "B shifts the\nD threshold", [1, 2], "Imposed D", "Fraction dividing")
    bath = data["bath"]
    ramp = LinearSegmentedColormap.from_list("b", ["#b9c8e6", "#2f4f8f"])  # light to dark in the color of B
    for i, level in enumerate(bath["B"]):
        color = ramp(i/(len(bath["B"]) - 1))
        ax.plot(bath["D"], bath["symbolic"][i], color=color, lw=.7, ls=(0, (4, 1.6)))
        ax.plot(bath["D"], bath["neural"][i], marker="o", ms=1.7, mew=0, ls="none", color=color)
    for i, x in ((0, 1.8), (2, 8.), (4, 16.6)):          # imposed B, written over the shoulder of its curve
        ax.text(x, 1.1, f"{bath['B'][i]:g}", fontsize=5, ha="center", va="bottom", color=ramp(i/(len(bath["B"]) - 1)))
    ax.text(37, .98, "Numbers,\nimposed B.\nBetween,\n10 and 40", fontsize=5, ha="right", va="top", color=LIGAND["B"], linespacing=1.05)
    ax.set(xlim=(0, 37), xticks=[0, 10, 20], ylim=(-.04, 1.3), yticks=[0, 1])

    ax = panel(0, 4, "Matched doses\ncancel", [1, 2], "Added to the medium", "Fraction dividing")
    doses = ["native", "pulse_B", "pulse_D", "pulse_pair"]
    kit.paired(ax, {arm: column(arm, doses, "command_160") for arm in ("neural", "symbolic")}, ["None", "B", "D", "Both"],
               width=.3, lines=False)
    ax.set(ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(0, 5, "Each input sets\nthe tissue size", [1, 2, 3], "Hidden from division", "Terminal cells")
    kit.paired(ax, {arm: column(arm, ["native", "hide_B_div", "hide_D_div", "hide_C_div"]) for arm in ("neural", "symbolic")},
               ["None", "B", "D", "C"], width=.3)
    capacity(ax)
    ax.set(ylim=(0, 150), yticks=[0, 48, 96, 144])

    removal = data["removal"]
    ax = panel(1, 0, "Fast C speeds\nrecovery", [3], "C read by division", "Half recovery (h)")
    kit.paired(ax, {arm: np.column_stack([removal[arm + "_half_times"], removal[arm + "_held_half_times"]])
                    for arm in ("neural", "symbolic")}, ["Sensed", "Held"], width=.3)
    ax.set(ylim=(0, 150), yticks=[0, 60, 120])

    ax = panel(1, 1, "D lowers\nstem renewal", [4], "Sensed D", "Chance of renewal")
    kit.response(ax, dose["D"], {"symbolic": dose["symbolic_share_by_D_early"], "neural": dose["neural_share_by_D_early"]})
    ax.set(xlim=(0, 20.5), xticks=[0, 10, 20], ylim=(-.04, 1.04), yticks=[0, 1])

    ax = panel(1, 2, "Low D lets the\nstem pool fill", [4], "D read by daughter choice", "Stem cells at 64 h")
    kit.paired(ax, {arm: column(arm, ["native", "fate_D13"], "stems_64") for arm in ("neural", "symbolic")},
               ["Sensed", "D = 13"], width=.3)
    ax.set(ylim=(0, 12.6), yticks=[0, 6, 12])

    ax = panel(1, 3, "Fate choice ignores\nthe tissue's makeup", [5], "Fate 1 minus fate 2 (cells)", "Chance of fate 1")
    odds = data["fate_odds"]
    ax.axhline(.5, color=kit.GREY, lw=.4, zorder=0)
    for arm in ("symbolic", "neural"):
        keep = [i for i, v in enumerate(odds[arm]) if v is not None]
        style = kit.STYLE[arm] if arm == "symbolic" else kit.POINTS[arm]
        ax.plot(np.array(odds["excess"])[keep], np.array(odds[arm], float)[keep], **style)
    ax.set(xlim=(-23, 23), xticks=[-20, 0, 20], ylim=(-.04, 1.04), yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"])

    ax = panel(1, 4, "D lowers\nligand supply", [6], "Sensed D", "Supply per cell (per h)")
    for ligand, height in (("B", .5), ("C", .275), ("D", .1)):
        ax.plot(dose["D"], supply("symbolic", ligand), color=LIGAND[ligand], lw=.9, ls=(0, (4, 1.6)))
        ax.plot(dose["D"][::2], supply("neural", ligand)[::2], marker="o", ms=2., mew=0, ls="none", color=LIGAND[ligand])
        ax.text(21.5, height, ligand, color=LIGAND[ligand], fontsize=6, ha="left", va="center")
    ax.set(xlim=(0, 20.5), xticks=[0, 10, 20], ylim=(0, .56), yticks=[0, .25, .5], yticklabels=["0", "0.25", "0.5"])

    ax = panel(1, 5, "Tissue size when a\nligand is not released", [6], "Release stopped", "Terminal cells")
    kit.paired(ax, {arm: column(arm, ["native", "terminal_B_off", "terminal_D_off", "all_C_off"]) for arm in ("neural", "symbolic")},
               ["None", "B", "D", "C"], width=.3)
    capacity(ax)
    ax.set(ylim=(0, 150), yticks=[0, 48, 96, 144])

    # O-T. From the rule to the set point -------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    def errors(ax, x, values, arm):
        mean, low, high = paired_stats(values)
        style = kit.POINTS[arm]
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                    mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)

    balance = data["balance"]
    local = lambda source: 4.4 + .235*np.array(source["B"]) - .9*np.array(source["C"])
    ax = plot(0, "Local drive saturates,\nbroad D keeps rising", "Terminal cells", "Level at stem cells")
    sizes = np.array(balance["T"])
    curves = {"B": local({x: balance["model_" + x] for x in "BC"}), "D": np.array(balance["model_D"])}
    for ligand, curve in curves.items():
        ax.plot(sizes, curve, color=LIGAND[ligand], lw=1., ls=(0, (1, 1.4)))
        for arm in ("neural", "symbolic"):
            style = dict(kit.POINTS[arm], color=LIGAND[ligand], mec=LIGAND[ligand], ms=2.3)
            style["mfc"] = LIGAND[ligand] if arm == "neural" else "white"
            level = local({x: balance[arm]["stem_" + x] for x in "BC"}) if ligand == "B" else balance[arm]["stem_D"]
            ax.plot(balance[arm]["late_T"], level, **style)
    ax.text(150, 7., "Local drive:\n4.4 + 0.235 B\n− 0.9 C", color=LIGAND["B"], fontsize=5, ha="right", va="top", linespacing=1.05)
    ax.text(100, 16.6, "D", color=LIGAND["D"], fontsize=6, ha="right", va="center")
    ax.set(xlim=(0, 150), xticks=[0, 48, 96, 144], ylim=(0, 18), yticks=[0, 6, 12, 18])

    growth = data["growth"]
    ax = plot(1, "Growth to\nthe set point", "Time (h)", "Terminal cells")
    ax.axhline(96, color=kit.GREY, lw=.4, zorder=0)
    for arm in ("neural", "symbolic"):
        ax.fill_between(growth["hours"], growth[arm + "_low"], growth[arm + "_high"], color=kit.STYLE[arm]["color"], alpha=.14, lw=0)
        ax.plot(growth["hours"], growth[arm], **kit.STYLE[arm])
    ax.plot(growth["hours"], growth["model"], **kit.STYLE["theory"])
    ax.text(505, 110, "Target", fontsize=5, ha="right", va="center", color=MUTED)
    ax.set(xlim=(0, 512), xticks=[0, 256, 512], ylim=(0, 120), yticks=[0, 48, 96])

    scan = data["scan"]
    ax = plot(2, "Set point against\ninput gain", "Gain of B or D reading", "Terminal cells")
    for ligand, gains, where in (("D", scan["D_gain"], (1.62, 37)), ("B", scan["B_gain"], (1.62, 125))):
        ax.plot(scan[f"model_{ligand}_gain"], scan[f"model_{ligand}"], **kit.STYLE["theory"])
        names = ["native" if v == 1 else f"hide_{ligand}_div" if v == 0 else f"{ligand}x{v:g}_div" for v in gains]
        for arm in ("neural", "symbolic"):
            errors(ax, gains, column(arm, names), arm)
        ax.text(*where, ligand, color=LIGAND[ligand], fontsize=6, ha="left", va="center")
    ax.set(xlim=(-.06, 1.56), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(0, 150), yticks=[0, 48, 96, 144])

    ax = plot(3, "Recovery after half\nthe cells are removed", "Time after removal (h)", "Terminal cells")
    for arm in ("neural", "symbolic"):
        ax.fill_between(removal["hours"], removal[arm + "_low"], removal[arm + "_high"], color=kit.STYLE[arm]["color"], alpha=.14, lw=0)
        ax.plot(removal["hours"], removal[arm], **kit.STYLE[arm])
    ax.plot(removal["hours"], removal["model"], **kit.STYLE["theory"])
    ax.set(xlim=(-32, 256), xticks=[0, 120, 240], ylim=(0, 120), yticks=[0, 48, 96])

    gap = data["gap"]
    ax = plot(4, "A fate deficit decays\nonly by turnover", "Time after removal (h)", "Fate gap (cells)")
    for arm in ("neural", "symbolic"):
        ax.fill_between(gap["hours"], gap[arm + "_low"], gap[arm + "_high"], color=kit.STYLE[arm]["color"], alpha=.14, lw=0)
        ax.plot(gap["hours"], gap[arm], **kit.STYLE[arm])
    ax.plot(gap["hours"], gap["model"], **kit.STYLE["theory"])
    ax.set(xlim=(-32, 256), xticks=[0, 120, 240], ylim=(0, 60), yticks=[0, 24, 48])

    ripple = data["ripple"]
    ax = plot(5, "D ripple fades first,\nB ripple then acts", "Time after ripple (h)", "Change in fraction dividing")
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    hours = np.array(ripple["hours"])
    for place in ("crest", "trough"):
        ax.plot(hours, ripple["model_" + place], **kit.STYLE["theory"])
        for arm in ("neural", "symbolic"):
            ax.plot(hours, ripple[f"{arm}_{place}"], **dict(kit.POINTS[arm], ms=2.1))
    ax.text(69, .5, "Stems at\ncrests", fontsize=5, ha="right", va="top", color=MUTED, linespacing=1.05)
    ax.text(69, -.5, "Stems at\ntroughs", fontsize=5, ha="right", va="bottom", color=MUTED, linespacing=1.05)
    ax.set(xlim=(-12, 70), xticks=[0, 30, 60], ylim=(-.52, .52), yticks=[-.5, 0, .5], yticklabels=["−0.5", "0", "0.5"])

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    model, late = data["model"], lambda arm, c="native": np.mean(worlds[f"{arm}/{c}"]["late_T"])
    before, after = removal["neural_before"], removal["neural_after"]
    page.legend((
        "Stems are stem cells. Ligand levels are in the concentration units of the simulation, and supply is release per cell "
        "per hour. C, D, E, J, M: mean action over 2,000 recorded cell states with one sensed level replaced (C–E mature stems, J "
        "founding stems, M terminal cells; supply is the steady release that the mean synthesis, degradation and export rates give). "
        f"F: levels imposed on the whole medium for one hour at a time, neural policy, 8 worlds, at least {bath['stem_hours']} stem-hours "
        "per point. Dashed, the symbolic rule on recorded mature stems at the same B and D. G–I, K, N, Q–T: 12 matched worlds per "
        "policy. Grey lines join a world, bars and bands are 95% intervals. Terminal cells are averaged over hours 384–511. Capacity, "
        "72 cells of each fate (144 in all). G: 10 B, 2.35 D or both added at hour 160, and the fraction of stems that "
        "command division in that hour. H: the ligand is still released, and only the division command no longer reads it. N: cells "
        "stop releasing the ligand (B or D in terminal cells, C in all cells). I: hours until a tissue that lost half its terminal "
        f"cells at hour 256 regains half of the loss. Held, from hour 256 the division command reads C = {removal['held_level']:g}, "
        f"its level before the loss. In the next 16 h neural stems read C = {after['stem_C']:.2f} (before, "
        f"{before['stem_C']:.2f}) and D = {after['stem_D']:.1f} ({before['stem_D']:.1f}). "
        f"L: {sum(data['fate_odds']['neural_n']):,} stem-hours of native worlds. L, S: each terminal daughter takes a fate with equal "
        "odds, so the 48:48 split holds on average and an imbalance decays only as cells turn over. P: 24 worlds per policy.\n"
        "O–T: in the reduced model up to 12 stems follow the symbolic rule, and B, C and D at a stem are the "
        "supply of every cell passed through the diffusion and decay of the medium. Where cells sit relative to stems is calibrated "
        f"on cell positions in 12 other native worlds. No count or response is fitted. The model holds {model['late_T']:.0f} terminal "
        f"cells (neural {late('neural'):.0f}, symbolic {late('symbolic'):.0f}), and {model['mixed_late_T']:.0f} if all ligands were well "
        "stirred. O: both curves are in the concentration units of D. Red, the local drive 4.4 + 0.235 B − 0.9 C, the D at which a "
        "stem with those B and C divides half the time. Yellow, the D that stems read. Points, hours 384–511 of each condition in Q "
        "and of four gains of the C reading. Q: the B or D read by the division command is multiplied by the gain. R: the neural "
        f"tissue regains half its loss in {removal['neural_half_time']:.0f} h (symbolic {removal['symbolic_half_time']:.0f} h, model "
        f"{removal['model_half_time']:.0f} h). S: difference in fate 1 minus fate 2 between worlds that lost 24 cells of fate 2 and "
        "of fate 1. T: 10 B and 2.35 D added in the same stripes (two periods across the tissue), so that they cancel at first. "
        "Upper branch of the markers and of the dotted line, stems at crests, where most was added. Lower branch, stems at troughs. "
        "Dotted, the division rule on those stems' native readings plus what diffusion leaves of each stripe pattern."), width=kit.RIGHT - kit.LEFT)
    return page
