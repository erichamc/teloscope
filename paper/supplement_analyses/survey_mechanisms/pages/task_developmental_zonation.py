# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Developmental zonation: the complete cell rule, evidence for each interaction, and the tissue it builds.

Data: pages/data/101.json and 101_worlds.csv, written by pages/analysis/model_developmental_zonation.py from replays made with
pages/tools/sim.py and pages/analysis/study_developmental_zonation.py.

    python pages/tools/sim.py 101 --study pages/analysis/study_developmental_zonation.py --probe --out <raw>
    python pages/tools/sim.py 101 --study pages/analysis/study_developmental_zonation.py --arm neural symbolic \
        --conditions native --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 101 --study pages/analysis/study_developmental_zonation.py --arm neural symbolic \
        --conditions fate_D1 fate_D10 fate_B2 fate_B16 fate_flat divide_D5 divide_B6 divide_C0 no_outward no_mobile \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 101 --study pages/analysis/study_developmental_zonation.py --arm neural symbolic \
        --conditions mobile_D1 mobile_B2 mobile_B16 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 101 --study pages/analysis/study_developmental_zonation.py --arm neural symbolic \
        --conditions dprod_x0.5 dprod_x0.7 dprod_x1.4 dprod_x2 injury wash injury_wash \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 101 --study pages/analysis/film_developmental_zonation.py --arm neural symbolic \
        --conditions native --seeds 67201 --out <raw>/film
    python pages/analysis/model_developmental_zonation.py

with <raw> = analysis_outputs/survey_mechanism_pages/101 in the BioMARL checkout. The symbolic policy is
refinements/aligned_developmental_zonation.py (refinements/aligned_developmental_zonation.md records how it was aligned with the trained policy).
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "101"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "B at a basal stem holds its daughters to the near fate",
    2: "D from the progeny switches daughters to the far fate",
    3: "D above about 5 stops basal stem division, and contact lowers that level",
    4: "Mobile stems move outward",
    5: "Mobile stems divide where B is low for the D level, mostly into the far fate",
    6: "High D removes mobile stems",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=kit.LEFT, y=238, w=529, h=162.5, zoom=1.3)
EVIDENCE = dict(letters=422, band=(426, 112), top=466, h=48, foot=532.5, w=33,
                x=[59 + 58.7*i for i in range(9)])
PREDICT = dict(letters=558, band=(562, 118), top=602, h=54, foot=674.5, w=45,
               x=[59 + 74.3*i for i in range(7)])
KEY, NOTES = 700, 716


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Fate choice of a basal stem, its division brake, the mobile stem, and the tissue they build."""
    # 1. A daughter of a basal stem takes one of two fates. B holds it to the near fate, D switches it.
    g.words(ax, 78, 6.5, "Fate of a daughter", color=g.MUTED)
    for y in (47, 57, 67):
        g.cell(ax, 8, y, 3.3, "C", lw=.5)
    g.words(ax, 8, 76, "Base", color=g.MUTED)
    g.cell(ax, 26, 52, 6, "S"); g.words(ax, 26, 65.5, "Basal\nstem", color=g.MUTED)
    g.halo(ax, 26, 21, 7.5, "B"); g.cloud(ax, 26, 21, "B", label=None); g.words(ax, 26, 9.5, "B, local")
    g.arrow(ax, (26, 45), (26, 31.5)); g.verb(ax, 14, 37, "Make B")
    g.arrow(ax, (33.5, 52), (60.5, 52)); g.verb(ax, 47, 46.5, "Divide")
    g.cell(ax, 66, 52, 3.8, "blank"); g.words(ax, 66, 60.5, "Daughter", color=g.MUTED)
    g.arrow(ax, (70.5, 49.8), (111.5, 33.3)); g.arrow(ax, (70.5, 54.2), (111.5, 70.7))
    g.cell(ax, 118, 30.5, 5, "A"); g.words(ax, 118, 20.5, "Far fate")
    g.cell(ax, 118, 73.5, 5, "B"); g.words(ax, 118, 83.5, "Near fate")
    g.halo(ax, 152, 52, 12, "D"); g.cloud(ax, 152, 52, "D", label=None); g.words(ax, 152, 69, "D, broad")
    g.arrow(ax, (124, 33.5), (143, 45.5)); g.arrow(ax, (124, 70.5), (143, 58.5)); g.verb(ax, 141, 34, "Make D")
    g.bar(ax, (34, 22.5), (84.6, 39.8), g.COLOR["B"], rad=-.22); numeral(ax, 62, 21.5, 1)
    g.arrow(ax, (139.5, 54), (98.4, 42.2), g.COLOR["D"], rad=-.2); numeral(ax, 119, 57.5, 2)
    g.words(ax, 78, 119, "B favors the near fate, D the far fate", size=g.CAPTION)

    # 2. D also stops the division itself, at a lower level where the stem is in contact with neighbors.
    g.words(ax, 214, 6.5, "Division brake", color=g.MUTED)
    g.cell(ax, 190, 44, 6, "S")
    g.arrow(ax, (197.5, 44), (231, 44)); g.verb(ax, 205.5, 38.5, "Divide")
    g.cell(ax, 237, 44, 3.8, "blank")
    g.cloud(ax, 219, 21, "D", label=None); g.words(ax, 227, 21, "D from\nprogeny", align="left")
    g.bar(ax, (219, 27.5), (219, 40.6), g.COLOR["D"]); numeral(ax, 226, 34.5, 3)
    g.cell(ax, 209, 65.5, 2.6, "blank", lw=.45); g.stalk(ax, 209, 65.5, 2.6, -90, length=3.)
    g.words(ax, 214, 64, "Neighbor\nin contact", align="left")
    g.bar(ax, (209, 54.5), (209, 47.4), g.INK); numeral(ax, 216, 51.5, 3)

    # 3. One daughter in 12 is a mobile stem. It moves outward, divides where B is low for the D level,
    # and dies when D is high.
    g.words(ax, 318, 6.5, "Mobile stem", color=g.MUTED)
    g.cell(ax, 272, 42, 4.8, "S"); g.words(ax, 272, 58, "1 in 12 daughters\nof a basal stem", color=g.MUTED)
    g.arrow(ax, (278.5, 42), (303.5, 42)); g.verb(ax, 291, 36.5, "Move out"); numeral(ax, 291, 47.5, 4)
    g.cell(ax, 310, 42, 4.8, "S")
    g.arrow(ax, (316.5, 42), (347, 42)); g.verb(ax, 325, 47.5, "Divide")
    for dx, dy, kind in ((-2.8, -2.8, "A"), (2.8, -2.8, "A"), (-2.8, 2.8, "A"), (2.8, 2.8, "B")):
        g.cell(ax, 355 + dx, 42 + dy, 2.5, kind, lw=.45)
    g.words(ax, 363, 42, "Mostly\nfar fate", color=g.MUTED, align="left")
    g.cloud(ax, 337, 62, "B", label=None); g.words(ax, 330, 62, "B nearby", align="right")
    g.bar(ax, (337, 54.5), (337, 45.4), g.COLOR["B"]); numeral(ax, 343.5, 50.5, 5)
    g.arrow(ax, (310, 35.5), (310, 20.5)); g.loss(ax, 310, 15.5); g.verb(ax, 303, 28, "Die", align="right")
    g.cloud(ax, 339, 21, "D", label="right")
    g.arrow(ax, (331.5, 22.5), (313, 27), g.COLOR["D"]); numeral(ax, 322, 19.5, 6)
    g.arrow(ax, (334, 27.5), (324, 38.4), g.COLOR["D"]); numeral(ax, 335.5, 34, 5)

    # 4. The tissue. Growth carries the stems outward, so early daughters stay by the base and later
    # daughters are born farther out. Mobile stems seed the far end.
    x0, pitch = 200, 6.6
    rows = (("Early", 78, "SBB", "D low: near-fate daughters, by the base"),
            ("Later", 90, "BBBSABA", "D rises: far fate. The stem has moved outward"),
            ("End", 102, "BBABSBABAAABA", "D high: division stops"))
    for name, y, kinds, note in rows:
        g.words(ax, x0 - 12, y, name, align="right", color=g.MUTED)
        g.cell(ax, x0 - 6, y, 2.6, "C", lw=.45)
        for k, kind in enumerate(kinds):
            g.cell(ax, x0 + pitch*k, y, 2.6, kind, lw=.45)
        g.words(ax, x0 + pitch*13 + 4, y, note, align="left")
    g.words(ax, x0, 72, "Stem", color=g.MUTED); g.words(ax, x0 + pitch*3, 84, "Stem", color=g.MUTED)
    g.cell(ax, x0 + pitch*10.5, 90, 2.6, "S", lw=.45); g.cell(ax, x0 + pitch*11.5, 90, 2.6, "A", lw=.45)
    g.words(ax, x0 + pitch*11, 84, "Mobile stem", color=g.MUTED)
    for k, text in ((1.5, "20%"), (6.5, "50%"), (10.5, "80% far fate")):
        g.words(ax, x0 + pitch*k, 110, text, color=g.MUTED, align="center" if k < 10 else "left")
    g.words(ax, 300, 119, "Later daughters are born farther out. Mobile stems seed the far end", size=g.CAPTION)


def dodge(ax, groups, labels, model=None, width=.2):
    """Mean and 95% interval across worlds for each arm, with the reduced model beside them."""
    kit.paired(ax, groups, labels, width=width, lines=False)
    if model is not None:
        ax.plot(np.arange(len(labels)) + 1.6*width, model, **kit.POINTS["theory"])


def build(number):
    data = read(kit.DATA/"101.json")
    worlds, dose, model = data["worlds"], data["dose"], data["model"]
    page = kit.Page(number, CASE)
    pair = lambda key, *conditions: {arm: np.column_stack([worlds[f"{arm}/{c}"][key][:12] for c in conditions])
                                     for arm in ("neural", "symbolic")}

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Stems beside a fixed base\nmust build about 90 cells\nof two fates: 20% far fate\nnear the base, 50% in the\nmiddle, 80% far from it.", color=kit.INK)
    page.note(kit.LEFT, 141, "Orange, base. Blue, basal\nstems. Green, mobile\nstems. Purple, near fate.\nGold, far fate.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-K. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")

    def panel(i, heading, n, xlabel, ylabel):
        page.letter(e["x"][i] - 21, e["letters"])
        return page.axes(e["x"][i], e["top"], e["w"], e["h"], heading, n, e["foot"], xlabel, ylabel)

    def front(ax):
        """Draw the rule's curve over the neural points, which it would otherwise hide where the two agree."""
        for line in ax.lines:
            if line.get_color() == kit.STYLE["symbolic"]["color"] and line.get_marker() in ("None", None, ""):
                line.set_zorder(6)

    def respond(ax, x, *keys):
        """One action against one input at two levels of a second input (every other neural point, for clarity)."""
        for key in keys:
            ax.plot(x[::2], dose["neural_" + key][::2], **kit.POINTS["neural"])
            ax.plot(x, dose["symbolic_" + key], **kit.STYLE["symbolic"])

    share = "Far-fate share"
    ax = panel(0, "B favors\nthe near fate", 1, "Sensed B", share)
    kit.response(ax, dose["B"], {"symbolic": dose["symbolic_far_by_B"], "neural": dose["neural_far_by_B"]})
    ax.set(xlim=(0, 24), xticks=[0, 12, 24], ylim=(-.04, 1.04), yticks=[0, 1])
    front(ax)

    ax = panel(1, "Low B reading:\nfar fate spreads", 1, "B read for fate", "Far fate (%)")
    kit.paired(ax, {k: 100*v for k, v in pair("share_near", "native", "fate_B2").items()}, ["Real", "B = 2"])
    ax.text(-.42, 99, "Near\nzone", fontsize=5, color=MUTED, ha="left", va="top", linespacing=1.)
    ax.set(ylim=(0, 100), yticks=[0, 50, 100])

    ax = panel(2, "D favors\nthe far fate", 2, "Sensed D", share)
    kit.response(ax, dose["D"], {"symbolic": dose["symbolic_far_by_D"], "neural": dose["neural_far_by_D"]})
    ax.set(xlim=(0, 18), xticks=[0, 9, 18], ylim=(-.04, 1.04), yticks=[0, 1])
    front(ax)

    ax = panel(3, "Low D reading:\nfar fate is lost", 2, "D read for fate", "Far fate (%)")
    kit.paired(ax, {k: 100*v for k, v in pair("share_middle", "native", "fate_D1").items()}, ["Real", "D = 1"])
    ax.text(1.42, 99, "Middle\nzone", fontsize=5, color=MUTED, ha="right", va="top", linespacing=1.)
    ax.set(ylim=(0, 100), yticks=[0, 50, 100])

    ax = panel(4, "D stops division,\nsooner in contact", 3, "Sensed D", "Division")
    respond(ax, np.array(dose["D"]), "divide_by_D_contact0.2", "divide_by_D_contact1")
    ax.text(.2, 1.2, "Contact 1", fontsize=5, color=MUTED, ha="left", va="center")
    ax.text(17.8, 1.2, "0.2", fontsize=5, color=MUTED, ha="right", va="center")
    ax.set(xlim=(0, 18), xticks=[0, 9, 18], ylim=(-.04, 1.32), yticks=[0, 1])
    front(ax)

    ax = panel(5, "Low D reading:\ngrowth runs on", 3, "D read to divide", "Terminal cells")
    kit.paired(ax, pair("final", "native", "divide_D5"), ["Real", "D = 5"])
    ax.set(ylim=(0, 170), yticks=[0, 80, 160])

    ax = panel(6, "Mobile stems\nfill the far zone", 4, "Mobile stems", "Cells in far zone")
    kit.paired(ax, pair("cells_far", "native", "no_outward", "no_mobile"), ["Free", "Still", "None"])
    ax.set(ylim=(0, 42), yticks=[0, 20, 40])
    ax.tick_params(axis="x", labelsize=5)

    ax = panel(7, "They divide\nwhere B is low", 5, "Sensed B", "Division")
    respond(ax, np.array(dose["B"]), "mobile_divide_by_B_D2", "mobile_divide_by_B_D10")
    ax.text(.3, 1.2, "D = 2", fontsize=5, color=MUTED, ha="left", va="center")
    ax.text(23.7, 1.2, "10", fontsize=5, color=MUTED, ha="right", va="center")
    ax.set(xlim=(0, 24), xticks=[0, 12, 24], ylim=(-.04, 1.32), yticks=[0, 1])
    front(ax)

    ax = panel(8, "D kills\nmobile stems", 6, "Sensed D", "Death (per h)")
    kit.response(ax, dose["D"], {"symbolic": dose["symbolic_mobile_die_by_D"], "neural": dose["neural_mobile_die_by_D"]})
    ax.set(xlim=(0, 18), xticks=[0, 9, 18], ylim=(-.008, .22), yticks=[0, .1, .2])
    front(ax)

    # L-R. From the rule to the tissue ------------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 29, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    hours = np.array(data["hours"])
    growth = data["growth"]

    def lines(ax, key):
        for arm in ("neural", "symbolic"):
            band = growth[arm][key]
            ax.fill_between(hours, band["low"], band["high"], color=kit.STYLE[arm]["color"], alpha=.14, lw=0)
            ax.plot(hours, band["mean"], **kit.STYLE[arm])
        ax.plot(hours, model[key], **kit.STYLE["theory"])

    ax = plot(0, "D at the stems\nover time", "Time (h)", "D at basal stems")
    lines(ax, "stem_D")
    ax.axhline(model["brake_level"], color=kit.GREY, lw=.4, zorder=0)
    ax.text(505, model["brake_level"] - .7, "Division halved", fontsize=5, ha="right", va="top", color=MUTED)
    ax.set(xlim=(0, 512), xticks=[0, 256, 512], ylim=(0, 16), yticks=[0, 8, 16])

    out = data["output"]
    ax = plot(1, "Far-fate output\npeaks, then stops", "D at basal stems", "Far-fate births\nper stem per 100 h")
    ax.plot(out["D"], out["model"], **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        ax.plot(out["D"], out[arm], **kit.POINTS[arm])
    ax.set(xlim=(0, 16), xticks=[0, 8, 16], ylim=(0, 5), yticks=[0, 2, 4])

    ax = plot(2, "Terminal cells\nover time", "Time (h)", "Terminal cells")
    lines(ax, "count")
    ax.set(xlim=(0, 512), xticks=[0, 256, 512], ylim=(0, 100), yticks=[0, 50, 100])

    ax = plot(3, "Composition\nof the three zones", "Zone", "Far fate (%)")
    values = {arm: 100*np.column_stack([worlds[f"{arm}/native"][f"share_{z}"] for z in ("near", "middle", "far")])
              for arm in ("neural", "symbolic")}
    dodge(ax, values, ["Near", "Mid", "Far"], [100*model["native"][f"share_{z}"] for z in ("near", "middle", "far")])
    for x, target in enumerate(data["targets"]):
        ax.plot([x - .42, x + .42], [target, target], color=kit.INK, lw=.5, ls=(0, (3, 2)), zorder=0)
    ax.text(-.45, 9, "Target", fontsize=5, color=MUTED, va="center")
    ax.set(xlim=(-.55, 2.6), ylim=(0, 100), yticks=[0, 50, 100])

    ax = plot(4, "Final count against\nD made by progeny", "D synthesis (× native)", "Terminal cells")
    ax.plot(model["scale"]["scale"], model["scale"]["final"], **kit.STYLE["theory"])
    scales = [.5, .7, 1., 1.4, 2.]
    for arm in ("neural", "symbolic"):
        runs = [worlds[f"{arm}/" + ("native" if s == 1 else f"dprod_x{s:g}")] for s in scales]
        mean, low, high = paired_stats(np.column_stack([run["final"][:12] for run in runs]))
        style = kit.POINTS[arm]
        ax.errorbar(scales, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                    ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)
    ax.set(xscale="log", xlim=(.44, 2.3), xticks=[.5, 1, 2], xticklabels=["0.5", "1", "2"], ylim=(0, 150),
           yticks=[0, 70, 140])
    ax.minorticks_off()

    repair = data["repair"]
    ax = plot(5, "Regrowth after half\nthe cells are removed", "Time (h)", "Terminal cells")
    for event in ("injury", "injury_wash"):
        for arm in ("neural", "symbolic"):
            ax.plot(hours, repair[f"{arm}/{event}"]["mean"], **kit.STYLE[arm])
        ax.plot(hours, model["repair"][event]["count"], **kit.STYLE["theory"])
    ax.text(508, 104, "D out", fontsize=5, ha="right", color=MUTED)
    ax.text(508, 50, "D kept", fontsize=5, ha="right", color=MUTED)
    ax.set(xlim=(200, 512), xticks=[256, 512], ylim=(0, 115), yticks=[0, 50, 100])

    middle = "Far fate, middle zone (%)"
    ax = plot(6, "After washout, regrown\ncells take the near fate", "After cell removal", middle)
    conditions = ("native", "injury", "injury_wash")
    dodge(ax, {k: 100*v for k, v in pair("share_middle", *conditions).items()}, ["Intact", "D kept", "D out"],
          [100*model["repair"][c]["share_middle"] for c in conditions])
    ax.plot([-.45, 2.5], [50, 50], color=kit.INK, lw=.5, ls=(0, (3, 2)), zorder=0)
    ax.text(2.55, 55, "Target", fontsize=5, color=MUTED, ha="right", va="center")
    ax.set(xlim=(-.55, 2.6), ylim=(0, 75), yticks=[0, 25, 50, 75])
    ax.tick_params(axis="x", labelsize=5)

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model"), ("points", "theory", "Reduced model, single values")])
    native = {arm: worlds[f"{arm}/native"] for arm in ("neural", "symbolic")}
    parts = {row["hour"]: row for row in data["budget"]["neural"]}

    def share(source, hour):
        row = parts[hour]
        return round(100*row[source]/sum(row[k] for k in ("own", "other_stems", "base", "mobile", "terminal")))

    def effect(key, condition):
        """Mean change from the uncut tissue in the 12 matched worlds, neural then symbolic."""
        value = lambda run: np.asarray(run["final"] if key == "final" else np.add(run["born_SC2_A"], run["born_SC2_B"]))[:12]
        return tuple(float(np.mean(value(worlds[f"{arm}/{condition}"]) - value(worlds[f"{arm}/native"])))
                     for arm in ("neural", "symbolic"))

    contact, low_d, high_b = effect("final", "divide_C0"), effect("mobile", "mobile_D1"), effect("mobile", "mobile_B16")
    change = np.asarray(worlds["neural/divide_B6"]["final"][:12]) - np.asarray(worlds["neural/native"]["final"][:12])
    hidden = [float(v[0]) for v in paired_stats(change[:, None])]
    page.legend((
        "Far fate and near fate are the two terminal cell types. Zones are thirds of the axis from the base. Every cell type releases B and D. "
        f"In the neural rollout of A, a basal stem's own deposit supplies {share('own', 32)}% of the B it reads at 32 h, {share('own', 64)}% at 64 h "
        f"and {share('own', 511)}% at the end, and terminal cells supply {share('terminal', 32)}%, {share('terminal', 64)}% and {share('terminal', 511)}%. "
        "The drawing shows the stem's own B and the D of the terminal cells, which make most of the D. "
        "One daughter in 12 becomes a mobile stem whatever the stem senses, and mobile stems move away from the base at a fixed speed. "
        "A mobile stem divides where the B around it is low, and D raises the B level that it tolerates. "
        "C, E, G: mean over the recorded states of basal stems that still divide (sensed D below 9), with the level on the x axis replaced. "
        "C, E: share of the far fate among terminal daughters. G: probability that a ready stem divides, with contact also set, "
        "to 1 (left curves) or to 0.2 (right curves). "
        "J, K: mean command over 1,500 recorded states of mobile stems. In J, D is also set, to 2 (left curves) or to 10 (right curves). "
        "D, F, H, I: 12 matched worlds, grey lines join a world, bars are 95% intervals. Only the named decision reads the level shown. "
        "In H the neural tissue reaches the simulator's limit of 80 cells in both fates and the symbolic tissue in the far fate. "
        "The neural basal stems also multiply there, from 8 to 24, which the rule's do not. "
        "I: Still, mobile stems cannot move outward. None, basal stems make no mobile stems. "
        f"Not drawn as panels, same 12 worlds: when the division of basal stems reads no contact the tissue gains {contact[0]:.0f} cells "
        f"(symbolic {contact[1]:.0f}). When the division of mobile stems reads D = 1 they make {-low_d[0]:.0f} fewer terminal cells "
        f"(symbolic {-low_d[1]:.0f}), and {-high_b[0]:.0f} fewer when it reads B = 16 (symbolic {-high_b[1]:.0f}).\n"
        "L–R: the reduced model follows stems that obey the symbolic rule in a one-dimensional tissue: B and D diffuse and decay, "
        "packed cells push one another outward, and mobile stems crawl only where the way is free. No parameter is fitted. "
        "L, N, O: 24 worlds, shading and bars are 95% intervals. L: grey line, the D level at which the rule halves the division of a basal stem "
        "at a contact of 0.6. M: far-fate daughters of basal stems per stem, binned by the mean D that the stems sense (24 worlds pooled). "
        f"Final count: model {model['native']['final']:.0f}, neural {np.mean(native['neural']['final']):.0f}, "
        f"symbolic {np.mean(native['symbolic']['final']):.0f} cells. "
        "P: D synthesis of terminal cells multiplied by the factor shown, 12 worlds. At 0.5 and 0.7 the near fate reaches the 80-cell limit in some worlds. "
        "Q, R: half of the terminal cells removed at 256 h, with the D field kept or set to zero (D out), 12 worlds. Intact, no removal. "
        "The neural basal stems also divide more where B is high and renew themselves in 1 to 2% of divisions. The rule has neither: "
        f"when their division reads B = 6 the neural count changes by {hidden[0]:.0f} cells (95% interval {hidden[1]:.0f} to {hidden[2]:.0f})."),
        width=kit.RIGHT - kit.LEFT)
    return page
