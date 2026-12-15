# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Spot spacing: the complete cell rule, evidence for each interaction, and the pattern it implies.

The symbolic policy is the revised rule refinements/aligned_spot_spacing.py (record: refinements/aligned_spot_spacing.md).

Data: pages/data/017.json and 017_worlds.csv, written by pages/analysis/model_spot_spacing.py from replays made with
pages/tools/sim.py and pages/analysis/study_spot_spacing.py. Marker exchanges and forced claims: archived challenge
runs (survey_stabilizer_panels/challenge_runs/017, current_figures/data_017.json). Each sim.py line below is
run once per arm, the neural arm into <raw> and the symbolic arm into <raw>/aligned:

    STUDY017_OBS=1 python pages/tools/sim.py 017 --study pages/analysis/study_spot_spacing.py --arm neural \
        --conditions native --seeds $(seq 67201 67206) --out <raw>/obs
    python pages/tools/sim.py 017 --study pages/analysis/study_spot_spacing.py --probe --out <raw>/aligned
    python pages/tools/sim.py 017 --study pages/analysis/study_spot_spacing.py --arm <arm> \
        --conditions native claim_blind withdraw_blind support_x0.5 support_x0.25 support_x0.1 support_x0.03 \
        support_x0.01 support_x0 late_no_claim no_secretion evict_mature boost_blind --seeds $(seq 67201 67212) \
        --out <folder>
    python pages/tools/sim.py 017 --study pages/analysis/study_spot_spacing.py --arm <arm> \
        --conditions q0_0 q0_0.005 q0_0.015 q0_0.05 q0_0.15 q0_0.4 blindq0_0.05 blindq0_0.15 claim_x0.1 \
        claim_x0.25 claim_x0.5 claim_x2 claim_x4 --seeds $(seq 67201 67212) --out <folder>
    python pages/tools/sim.py 017 --study pages/analysis/study_spot_spacing.py --arm <arm> \
        --conditions native --seeds $(seq 67213 67224) --out <folder>
    python pages/analysis/model_spot_spacing.py

with <raw> = analysis_outputs/survey_mechanism_pages/017 in the BioMARL checkout.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, SYMBOLIC, paired_stats, read
from pages import kit

CASE = "017"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Spot marker on a neighbor stops a non-spot from claiming",
    2: "Spot marker on a neighbor makes a spot withdraw",
    3: "The marker builds up with time as a spot, so the newer of two touching spots withdraws",
    4: "Non-spot marker on the neighbors keeps a lone spot from withdrawing",
    5: "Non-spot marker raises the spot marker needed to evict a spot, so a young sheet prunes at once",
    6: "Non-spot marker speeds the claim of a non-spot with no spot neighbor",
}
SPOT, NONSPOT = "#b377a4", "#4ab2d5"          # the two contact markers, in the label colors of the cell types

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=kit.LEFT, y=238, w=529, h=127.5, zoom=1.25)
EVIDENCE = dict(letters=388, band=(392, 112), top=432, h=48, foot=498.5, w=38,
                x=[60 + 64.86*k for k in range(8)])
PATTERN = dict(letters=524, band=(528, 118), top=568, h=54, foot=640.5, w=42,
               x=[60 + 75.67*k for k in range(7)])
KEY, NOTES = 666, 682


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def display(ax, x, y, r, angle, color):
    """A contact marker on the cell surface: the stalk of mechanism_grid with its tip in the marker's color."""
    g.stalk(ax, x, y, r, angle)
    ax.lines[-1].set_markerfacecolor(color)
    ax.lines[-1].set_markeredgecolor(color)


def spot(ax, x, y, r=6.5, **kwargs):
    g.cell(ax, x, y, r, "B", **kwargs)


def nonspot(ax, x, y, r=6.5, **kwargs):
    g.cell(ax, x, y, r, "A", **kwargs)


def sheet(ax, cx, cy, spots, pitch=4.9):
    for i, (x, y) in enumerate(g.hexdisc(2, pitch)):
        g.cell(ax, cx + x, cy + y, 2.25, "B" if i in spots else "A", lw=.45)


def rule(ax):
    """The two fate changes and what regulates them, the build-up of the marker, and the steps in the sheet."""
    reach = 6.5 + 4.4 + 1.35 + 3.4               # from a cell center to the start of a regulator above its marker

    # 1 and 6. Claim: spot marker on a neighbor stops it, non-spot marker on the neighbors speeds it.
    g.words(ax, 48, 7, "A non-spot claims", color=g.MUTED)
    nonspot(ax, 14, 31); spot(ax, 82, 31)
    g.arrow(ax, (22.5, 31), (73.5, 31)); g.verb(ax, 48, 25.5, "Claim")
    g.words(ax, 14, 43, "Non-spot"); g.words(ax, 82, 43, "Spot")
    nonspot(ax, 35, 72); display(ax, 35, 72, 6.5, -90, NONSPOT)
    g.arrow(ax, (35, 72 - reach), (35, 33.4), NONSPOT); numeral(ax, 41.5, 46, 6)
    spot(ax, 61, 72); display(ax, 61, 72, 6.5, -90, SPOT)
    g.bar(ax, (61, 72 - reach), (61, 33.8), SPOT); numeral(ax, 54.5, 46, 1)
    g.words(ax, 25.5, 72, "Neighbor\nnon-spot", align="right")
    g.words(ax, 70.5, 72, "Neighbor\nspot", align="left")
    g.words(ax, 30, 60.5, "Non-spot\nmarker", align="right", color=NONSPOT)
    g.words(ax, 66, 60.5, "Spot\nmarker", align="left", color=SPOT)
    g.words(ax, 48, 95.5, "Spots block, non-spots hasten", size=g.CAPTION)

    # 2, 4 and 5. Withdrawal: spot marker on a neighbor raises it. Non-spot marker lowers it, and also
    # weakens the spot marker's push.
    g.words(ax, 162, 7, "A spot withdraws", color=g.MUTED)
    spot(ax, 120, 31); nonspot(ax, 204, 31)
    g.arrow(ax, (128.5, 31), (195.5, 31)); g.verb(ax, 162, 25.5, "Withdraw")
    spot(ax, 144, 72); display(ax, 144, 72, 6.5, -90, SPOT)
    g.arrow(ax, (144, 72 - reach), (144, 33.4), SPOT); numeral(ax, 137.5, 43, 2)
    nonspot(ax, 180, 72); display(ax, 180, 72, 6.5, -90, NONSPOT)
    g.bar(ax, (180, 72 - reach), (180, 33.8), NONSPOT); numeral(ax, 186.5, 43, 4)
    g.bar(ax, (180, 50), (146.6, 50), NONSPOT); numeral(ax, 162, 44.5, 5)
    g.words(ax, 134.5, 72, "Neighbor\nspot", align="right")
    g.words(ax, 189.5, 72, "Neighbor\nnon-spot", align="left")
    g.words(ax, 139, 60.5, "Spot\nmarker", align="right", color=SPOT)
    g.words(ax, 185, 60.5, "Non-spot\nmarker", align="left", color=NONSPOT)
    g.words(ax, 162, 95.5, "Spots evict, non-spots protect", size=g.CAPTION)

    # 3. The marker builds up with time in a fate, so the newer of two touching spots reads more and goes.
    g.words(ax, 267, 7, "The marker builds up with time", color=g.MUTED)
    spot(ax, 240, 27, 5.2); display(ax, 240, 27, 5.2, -90, SPOT)
    g.arrow(ax, (248.5, 27), (283.5, 27), dashed=True, lw=.6); g.words(ax, 266, 32.5, "Hours as a spot", color=g.MUTED)
    spot(ax, 292, 27, 5.2)
    for angle in (-130, -90, -50):
        display(ax, 292, 27, 5.2, angle, SPOT)
    spot(ax, 236, 70); spot(ax, 249.5, 70)
    for angle in (-170, -130, -90):
        display(ax, 236, 70, 6.5, angle, SPOT)
    display(ax, 249.5, 70, 6.5, 45, SPOT)
    g.arrow(ax, (258, 70), (294.5, 70)); g.verb(ax, 279, 75.5, "Withdraw"); nonspot(ax, 303, 70)
    g.arrow(ax, (238.5, 54), (276, 67.2), SPOT, rad=-.36); numeral(ax, 268, 51, 3)
    g.words(ax, 229, 84, "Old spot"); g.words(ax, 256, 86.5, "New spot")
    g.words(ax, 267, 95.5, "The newer spot yields", size=g.CAPTION)

    # In the sheet: parallel claims, pruning, refilling.
    g.words(ax, 371, 7, "In the sheet", color=g.MUTED)
    states = (({1, 4, 6, 8, 11, 12, 14, 15, 16, 18}, "Many claim\nat once"),
              ({1, 8, 14}, "Touching\nspots go"),
              ({1, 6, 8, 14, 16}, "Gaps refill,\nspots stay"))
    for k, (spots, words) in enumerate(states):
        x = 334 + 37*k
        sheet(ax, x, 53, spots)
        g.words(ax, x, 26, words)
        if k:
            g.arrow(ax, (x - 24, 53), (x - 13, 53), dashed=True, lw=.6)
    g.words(ax, 371, 95.5, "No two spots touch", size=g.CAPTION)


def build(number):
    data = read(kit.DATA/"017.json")
    worlds = data["worlds"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Cells in a fixed sheet\nswitch between two fates.\nAs many spots as possible\nmust form, none touching.", color=kit.INK)
    page.note(kit.LEFT, 135, "Blue cells are spots, orange\ncells non-spots (pink and\ncyan in panel B). Both rows\nstart from the same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule. Each cell displays a marker of its fate on its surface, and reads the markers of the cells it touches")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-J. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")
    dose = data["dose"]

    def panel(i, heading, n, xlabel, ylabel, also=None):
        page.letter(e["x"][i] - 27, e["letters"])
        ax = page.axes(e["x"][i], e["top"], e["w"], e["h"], heading, n, e["foot"], xlabel, ylabel)
        if also:                                  # a second interaction shown by the same panel
            lines = heading.count("\n") + 1
            widest = max(len(part) for part in heading.split("\n"))
            page.numeral(e["x"][i] + e["w"]/2 - widest*1.55 - 11.5, e["top"] - 8 - kit.LINE*(lines - 1)/2, also)
        return ax

    def cut(i, heading, n, xlabel, condition, key="late_isolated", ylabel="Isolated spots", scale=1.):
        ax = panel(i, heading, n, xlabel, ylabel)
        kit.paired(ax, {arm: scale*np.column_stack([worlds[f"{arm}/native"][key], worlds[f"{arm}/{condition}"][key]])
                        for arm in ("neural", "symbolic")}, ["Read", "Hidden"])
        return ax

    def in_sheet(ax, low, high, y, text_y):
        ax.plot([low, high], [y, y], color=MUTED, lw=2., solid_capstyle="butt")
        ax.text(np.sqrt(low*high), text_y, "In the\nsheet", fontsize=5, ha="center", color=MUTED, linespacing=1.05)

    ax = panel(0, "Spot marker\nstops claims", 1, "Spot marker read", "Claims (per h)")
    x = np.array(dose["claim"]["x"])
    kit.response(ax, x[1:], {"symbolic": dose["claim"]["symbolic"][1:], "neural": dose["claim"]["neural"][1:]})
    in_sheet(ax, dose["smallest_spot_reading"], 40., .25, .29)
    ax.set(xscale="log", xlim=(.02, 40), xticks=[.1, 1, 10], xticklabels=["0.1", "1", "10"], ylim=(-.024, .6), yticks=[0, .25, .5],
           yticklabels=["0", "0.25", "0.5"])
    ax.minorticks_off()

    ax = cut(1, "Hidden: spots\nform in touch", 1, "Spot marker", "claim_blind")
    ax.set(ylim=(0, 40), yticks=[0, 20, 40])

    ax = panel(2, "Spot marker\nevicts a spot", 5, "Spot marker read", "Withdrawals (per h)", also=2)
    x = np.array(dose["withdraw"]["x"])
    for name in ("low", "high"):
        ax.plot(x, dose["withdraw"][f"symbolic_{name}"], **kit.STYLE["symbolic"])
    ax.plot(x[::2], dose["withdraw"]["neural_high"][::2], **kit.POINTS["neural"])
    ax.plot(x[::2], dose["withdraw"]["neural_low"][::2], **{**kit.POINTS["neural"], "mfc": "white", "mew": .6, "mec": NEURAL})
    for y, name, fill in ((.42, "Young", "white"), (.2, "Old", NEURAL)):
        ax.scatter([3.7], [y], s=2.6**2, marker="o", facecolor=fill, edgecolor=NEURAL, linewidth=.6)
        ax.text(4.2, y, name, fontsize=5, va="center", color=NEURAL)
    ax.set(xlim=(0, 6), xticks=[0, 3, 6], ylim=(-.04, 1.04), yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"])

    ax = cut(3, "Hidden: touching\nspots stay", 2, "Spot marker", "withdraw_blind")
    ax.set(ylim=(0, 40), yticks=[0, 20, 40])

    swap = data["exchange"]
    ax = panel(4, "Markers swapped:\nold spot yields", 3, "Markers of the pair", "Old spot lost (%)")
    kit.paired(ax, {"neural": 100*np.array(swap["neural_old"]), "symbolic": 100*np.array(swap["symbolic_old"])}, ["Own", "Swapped"])
    ax.set(ylim=(-4, 104), yticks=[0, 50, 100])

    ax = panel(5, "Non-spot marker\nkeeps a lone spot", 4, "Non-spot marker read", "Withdrawals (%/h)")
    x = np.array(dose["support"]["x"])
    ax.plot(x[1:], 100*np.array(dose["support"]["symbolic"][1:]), **kit.STYLE["symbolic"])
    ax.plot(x[1::2], 100*np.array(dose["support"]["neural"][1::2]), **kit.POINTS["neural"])
    low, _, high = dose["support"]["natural"]
    in_sheet(ax, low, high, .6, .85)
    ax.set(xscale="log", xlim=(.05, 400), xticks=[.1, 10], xticklabels=["0.1", "10"], yscale="log", ylim=(.07, 40),
           yticks=[.1, 1, 10], yticklabels=["0.1", "1", "10"])
    ax.minorticks_off()

    ax = cut(6, "Hidden: lone\nspots withdraw", 4, "Non-spot marker", "support_x0", "lone_rate",
             "Lone spots lost (%/h)", 100.)
    ax.set(ylim=(0, 20), yticks=[0, 10, 20])

    ax = panel(7, "Non-spot marker\nhastens claims", 6, "Non-spot marker read", "Claims (per h)")
    x = np.array(dose["boost"]["x"])
    ax.plot(x[1:], dose["boost"]["symbolic"][1:], **kit.STYLE["symbolic"])
    ax.plot(x[1::2], dose["boost"]["neural"][1::2], **kit.POINTS["neural"])
    ax.set(xscale="log", xlim=(.05, 400), xticks=[.1, 10], xticklabels=["0.1", "10"], ylim=(-.024, .6), yticks=[0, .25, .5],
           yticklabels=["0", "0.25", "0.5"])
    ax.minorticks_off()

    # K-Q. From the rule to the pattern ----------------------------------------------------------
    d = PATTERN
    page.band(*d["band"], "What the rule predicts for the sheet, against the simulated policies")

    def plot(i, heading, xlabel, ylabel, n=None):
        page.letter(d["x"][i] - 27, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, n, d["foot"], xlabel, ylabel)

    course = data["course"]
    hours = np.array(course["hours"])
    ax = plot(0, "Too many spots form,\ntouching ones go", "Time (h)", "Spots")
    for arm in ("symbolic", "neural"):
        kit.band_line(ax, hours[:16], np.array(course[f"{arm}_spots"])[:, :16], arm)
    ax.plot(hours[:16], course["model_spots"][:16], **kit.STYLE["theory"])
    ax.set(xlim=(0, 12), xticks=[0, 4, 8, 12], ylim=(0, 62), yticks=[0, 30, 60])

    held = data["held"]
    ax = plot(1, "Held as in an old\nsheet, they go later", "Time (h)", "Spots", 5)
    for arm in ("symbolic", "neural"):
        kit.band_line(ax, hours[:16], np.array(held[arm])[:, :16], arm)
    ax.plot(hours[:16], held["model"][:16], **kit.STYLE["theory"])
    ax.set(xlim=(0, 12), xticks=[0, 4, 8, 12], ylim=(0, 62), yticks=[0, 30, 60])

    ax = plot(2, "Isolated spots settle,\nthen creep upward", "Time (h)", "Isolated spots")
    ax.axhline(data["graph"]["sequential"], color=kit.GREY, lw=.5, zorder=0)
    ax.text(250, data["graph"]["sequential"] - 1.3, "Claims one\nby one", fontsize=5, ha="right", va="top", color=MUTED, linespacing=1.05)
    window = slice(5, 256)
    for arm in ("symbolic", "neural"):
        kit.band_line(ax, hours[window], smooth(np.array(course[f"{arm}_isolated"]))[:, window], arm)
    ax.plot(hours[window], smooth(np.array(course["model_isolated"])[None])[0, window], **kit.STYLE["theory"])
    ax.set(xscale="log", xlim=(6, 256), xticks=[8, 32, 128], xticklabels=["8", "32", "128"], ylim=(20, 36), yticks=[20, 28, 36])
    ax.minorticks_off()

    spacing = data["spacing"]
    ax = plot(3, "The nearest spots\nsit 1.7 cells away", "Distance (cells)", "Sites that are spots")
    r = np.array(spacing["distance"])
    ax.axhline(spacing["model_density"], color=kit.GREY, lw=.5, zorder=0)
    ax.plot(r, spacing["model"], **kit.STYLE["theory"])
    for arm, shift in (("symbolic", .05), ("neural", -.05)):
        mean, low, high = np.array(spacing[arm]).T
        style = kit.POINTS[arm]
        ax.errorbar(r + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                    mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2)
    ax.set(xlim=(.8, 3.2), xticks=[1, 2, 3], ylim=(-.02, .6), yticks=[0, .3, .6], yticklabels=["0", "0.3", "0.6"])

    survival = data["survival"]
    tau = np.array(survival["hours"])
    ax = plot(4, "Rare claims beside a\nspot end its isolation", "Time (h)", "Still isolated")
    for condition, model in (("native", data["closed"]["survival"]), ("late_no_claim", data["closed"]["survival_blocked"])):
        for arm in ("symbolic", "neural"):
            ax.plot(tau, np.mean(survival[f"{arm}/{condition}"], axis=0), **kit.STYLE[arm])
        ax.plot(tau, model, **kit.STYLE["theory"])
    ax.text(31.5, .905, "Blocked", fontsize=5, ha="right", va="center", color=MUTED)
    ax.text(6, .8, "Intact", fontsize=5, ha="left", color=MUTED)
    ax.set(xlim=(0, 32), xticks=[0, 16, 32], ylim=(.6, 1.005), yticks=[.6, .8, 1], yticklabels=["0.6", "0.8", "1"])

    scan, blind = data["scan"], data["blind"]
    ax = plot(5, "Slow turnover adds\nspots, fast removes", "Lone-spot loss (%/h)", "Isolated spots", 6)
    zero = .03
    rate = 100*np.array(scan["rate"])
    ax.plot(np.r_[zero, rate[1:]], scan["model"], **kit.STYLE["theory"])
    points(ax, np.r_[zero, 100*np.array(scan["imposed"][1:])], scan, "imposed")
    mean, low, high = np.array(blind["neural"]).T
    ax.errorbar(100*np.array(blind["rate"]), mean, yerr=[mean - low, high - mean], fmt="o", color=NEURAL, ms=2.6, mfc="white",
                mec=NEURAL, mew=.6, lw=.6, capsize=1.2, zorder=4)
    ax.text(3.5, 27.5, "Claims\nblind", fontsize=5, ha="right", va="center", color=NEURAL, linespacing=1.05)
    ax.set(xscale="log", xlim=(.02, 25), xticks=[zero, 1, 10], xticklabels=["0", "1", "10"], ylim=(15, 38), yticks=[20, 30])
    ax.minorticks_off()

    ax = plot(6, "Less protection adds\nspots until it fails", "Non-spot reading (×)", "Isolated spots")
    zero = .003
    scale = np.array(scan["support_scale"])
    ax.plot(np.r_[zero, scale[1:]], scan["model_support"], **kit.STYLE["theory"])
    order = np.argsort(scan["support"])
    points(ax, np.r_[zero, np.sort(scan["support"])[1:]], scan, "support", order)
    ax.set(xscale="log", xlim=(.002, 1.5), xticks=[zero, .03, 1], xticklabels=["0", "0.03", "1"], ylim=(15, 38), yticks=[20, 30])
    ax.minorticks_off()

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    model, native, closed, graph = data["model"], data["native24"], data["closed"], data["graph"]
    late = {arm: np.mean(native[arm]["late_isolated"]) for arm in native}
    mean = lambda arm, condition, key: np.mean(worlds[f"{arm}/{condition}"][key])
    page.legend((
        f"B: the task fixes the markers. A cell displays 100 (1 − exp(−t/100)) of its marker t hours after taking its fate, about one unit per hour, "
        "and starts from zero when it changes fate. A reading is the sum over touching cells of marker × contact weight (0.33), so a neighbor adds about t/3 (0.33 after one hour, 7 after a day). "
        "Non-spot marker is therefore scarce in a young sheet and ample in an old one. The policies set only the two fate changes. "
        "4 acts on a spot with no spot neighbor. 5 acts on a spot beside a spot: the more non-spot marker it reads, the more spot marker it takes to evict it. "
        f"C, E, H, J: mean over recorded cell states from {dose['worlds']} neural worlds with one reading replaced "
        f"({dose['claim']['n']:,} non-spots beside a spot, {dose['withdraw']['n_low']} and {dose['withdraw']['n_high']} spots beside a spot, {dose['support']['n']:,} lone spots, "
        f"{dose['boost']['n']:,} non-spots with no spot neighbor). "
        f"C: the rule blocks claims at readings of 0.1 or more. A spot neighbor reads {dose['smallest_spot_reading']:.2f} or more (grey bar), and at its first reading claims are {100*data['natural']['neural']['first_reading']['rate']:.1f}% per hour in the neural sheet. "
        "Smaller readings do not occur. There the neural mean is low because the policy also senses on which side the spot marker lies, a second input that the rule does not read. "
        "E: open, states with a non-spot reading below 5 (young sheet). Filled, above 100 (old sheet). The two dashed curves are the rule on the same states. The shift between them is interaction 5. "
        "H: withdrawal of spots with no spot neighbor. Grey bar, their readings in the sheet after hour 32 (5th to 95th percentile). "
        "D, F, I: 12 matched worlds, hours 129–256, grey lines join a world, bars are 95% intervals. Hidden, the reading and its direction terms are removed from that decision only. "
        f"G: {swap['encounters']} encounters of a new and an old spot in 12 neural worlds, each cell given the other's marker for one decision.\n"
        f"K–Q: the reduced model is the symbolic rule on the contact graph of the sheet ({graph['sites']} sites, {graph['contacts']} contacts) with the marker clock. No parameter is fitted. "
        "K, M: 24 worlds per policy, bands are 95% intervals, 2,000 model sheets. "
        f"L: 12 worlds. Every spot that reads spot marker is given a non-spot reading of 100, as in an old sheet. Spots at hour 3 rise from {mean('neural', 'native', 'spots_3'):.0f} to {mean('neural', 'evict_mature', 'spots_3'):.0f} "
        f"(neural), {mean('symbolic', 'native', 'spots_3'):.0f} to {mean('symbolic', 'evict_mature', 'spots_3'):.0f} (symbolic) and {held['model_native'][2]:.0f} to {held['model'][2]:.0f} (model). "
        f"M: three-hour running mean. Grey line, {graph['sequential']:.1f} spots when sites claim one at a time in random order. "
        f"Isolated spots in hours 129–256: model {model['late_isolated']:.1f}, symbolic {late['symbolic']:.1f}, neural {late['neural']:.1f}. The largest possible number is {graph['largest']}. "
        "N: fraction of sites at each distance from a spot that are spots. Grey line, the fraction of all sites. "
        f"O: fraction of isolated spots that stay isolated without a break, from hours 129–224. A non-spot beside a spot still claims at 0.13% per hour in the rule ({100*native['neural']['beside_late']:.2f}% in the neural sheet) and then withdraws. "
        "Upper curves (the three coincide), such claims blocked after hour 128. "
        "P: the withdrawal probability of a spot with no spot neighbor is replaced by the value shown. The place of a withdrawn lone spot is retaken by one cell, or by two that do not touch, so slow turnover adds spots. "
        f"Fast turnover leaves places empty. Open circles, neural sheet with the non-spot marker also hidden from claims (interaction 6): free cells then claim half as fast and fewer places are filled "
        f"(symbolic {blind['symbolic'][0][0]:.1f} and {blind['symbolic'][1][0]:.1f}, model {blind['model'][0]:.1f} and {blind['model'][1]:.1f}). "
        "Q: the non-spot reading of spots is multiplied by the factor shown. P, Q: 12 worlds, hours 129–256, 95% intervals."),
        width=kit.RIGHT - kit.LEFT)
    return page


def smooth(values, width=3):
    """Centered running mean along time, for hourly counts."""
    kernel = np.ones(width)/width
    padded = np.pad(values, ((0, 0), (width//2, width//2)), mode="edge")
    return np.stack([np.convolve(row, kernel, "valid") for row in padded])


def points(ax, x, scan, name, order=None):
    for arm in ("symbolic", "neural"):
        mean, low, high = np.array(scan[f"{arm}_{name}"]).T
        if order is not None:
            mean, low, high = mean[order], low[order], high[order]
        mean, low, high = mean[:len(x)], low[:len(x)], high[:len(x)]
        style = kit.POINTS[arm]
        ax.errorbar(x, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                    mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)
