# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Organizer election: the complete cell rule, evidence for each interaction, and the niche chain it implies.

The symbolic policy is refinements/aligned_organizer_election.py (record in refinements/aligned_organizer_election.md).

Data: pages/data/014.json and 014_worlds.csv, written by pages/analysis/model_organizer_election.py from replays and probes made
with pages/tools/sim.py and pages/analysis/study_organizer_election.py.

    PAGE014_FULL=1 python pages/tools/sim.py 014 --study pages/analysis/study_organizer_election.py --arm neural \
        --conditions native --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 014 --study pages/analysis/study_organizer_election.py --arm neural symbolic \
        --conditions slope_x0 slope_x0.5 slope_x1.5 slope_x2 slope_x3 claim_D0 claim_noD source_x0 source_x0.5 \
        source_x2 quit_hold_contact keep_noD keep_even keep_blind uptake_low --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 014 --study pages/analysis/study_organizer_election.py --arm symbolic \
        --conditions native --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 014 --study pages/analysis/study_organizer_election.py --arm neural \
        --conditions fate_blind_A fate_blind_B fate_blind_C fate_blind_contact release_only_D \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 014 --study pages/analysis/study_organizer_election.py --probe --out <raw>
    python pages/analysis/model_organizer_election.py

with <raw> = analysis_outputs/survey_mechanism_pages/014 in the BioMARL checkout.
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, paired_stats, read
from pages import kit

CASE = "014"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Organizers make D, which spreads through the niche and which non-organizers take up",
    2: "D lowers the claim probability of non-organizers a little",
    3: "A steep D slope makes an organizer withdraw",
    4: "Beside an organizer a non-organizer keeps its surface ligand",
    5: "Surface ligand on the cells it touches holds an organizer in place",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=63, y=238, w=468, h=127, zoom=1.2)
EVIDENCE = dict(letters=387, band=(391, 112), top=431, h=48, foot=497.5, w=52, x=[63, 151, 239, 327, 415, 503])
PREDICT = dict(letters=523, band=(527, 118), top=567, h=54, foot=639.5, w=52, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 665, 681


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def ligand(ax, x, y, r, angles):
    """Surface ligand on a cell: stalks at the given angles (degrees, 0 to the right, 90 down)."""
    for angle in angles:
        g.stalk(ax, x, y, r, angle, length=3.2, tip=2.3)


def rule(ax):
    """Five scenes: claiming, withdrawing, the cells beside an organizer, a tie read from the D profile, the outcome."""
    # 1. A non-organizer claims. The organizer makes D. Non-organizers take D up. D lowers further claims a little.
    g.words(ax, 39, 6, "Claiming", color=g.MUTED)
    g.cell(ax, 13, 62, 6.5, "S"); g.words(ax, 18, 74, "Non-organizer", color=g.MUTED)
    g.cell(ax, 66, 62, 6.5, "B"); g.words(ax, 64, 74, "Organizer", color=g.MUTED)
    g.arrow(ax, (21.5, 62), (57.5, 62)); g.verb(ax, 39.5, 67.5, "Claim")
    g.halo(ax, 39.5, 30, 11, "D"); g.cloud(ax, 39.5, 30, "D", label=None)
    g.words(ax, 39.5, 14.5, "D, broad")
    g.arrow(ax, (64.5, 53.5), (51.5, 34.5), rad=.18); g.verb(ax, 62, 41.5, "Make D", align="left"); numeral(ax, 54.5, 47.5, 1)
    g.arrow(ax, (28.5, 34), (15, 54), rad=-.15); g.verb(ax, 10.5, 41.5, "Take\nup D")
    g.bar(ax, (39.5, 43), (39.5, 58.6), g.COLOR["D"]); numeral(ax, 45.5, 51.5, 2)
    g.words(ax, 39, 97, "D lowers claims a little", size=g.CAPTION)

    # 2. An organizer withdraws when the D slope is steep. Surface ligand on its neighbors holds it.
    g.words(ax, 120, 6, "Withdrawing", color=g.MUTED)
    g.cell(ax, 94, 62, 6.5, "B"); g.cell(ax, 146, 62, 6.5, "S")
    g.arrow(ax, (102.5, 62), (137.5, 62)); g.verb(ax, 120, 67.5, "Withdraw")
    g.words(ax, 106, 27, "Steep\nD slope")
    g.arrow(ax, (107, 35), (107, 59.4), g.COLOR["D"]); numeral(ax, 100.5, 47.5, 3)
    g.words(ax, 131, 27, "Ligand on\nneighbors")
    g.bar(ax, (128, 35), (128, 58.6)); numeral(ax, 134.5, 47.5, 5)
    g.words(ax, 120, 97, "Slope ousts, neighbors hold", size=g.CAPTION)

    # 3. Beside an organizer, a non-organizer keeps its surface ligand. Elsewhere it loses it fast.
    g.words(ax, 202, 6, "Beside an organizer", color=g.MUTED)
    g.halo(ax, 202, 36, 12, "D")
    g.cell(ax, 202, 36, 6.5, "B"); g.cell(ax, 188, 36, 6.5, "S"); g.cell(ax, 216, 36, 6.5, "S")
    ligand(ax, 188, 36, 6.5, (150, 195, 240)); ligand(ax, 216, 36, 6.5, (30, -15, -60))
    g.words(ax, 202, 20, "Organizer, bare", color=g.MUTED)
    g.verb(ax, 232, 50, "Make\nligand")
    g.arrow(ax, (188, 43.5), (188, 68)); g.loss(ax, 188, 72.5); g.verb(ax, 176, 57, "Lose\nligand")
    g.bar(ax, (201.5, 43.5), (192.8, 56), g.COLOR["D"], rad=-.15); numeral(ax, 202, 54, 4)
    g.words(ax, 214, 67, "High, steep D\nand a bare\nneighbor")
    g.words(ax, 202, 97, "Neighbors keep their ligand", size=g.CAPTION)

    # 4. A tie. Each organizer reads the slope of D where it sits and the ligand on the cells it touches.
    g.words(ax, 297, 6, "A tie in one niche", color=g.MUTED)
    xs = np.linspace(249, 345, 220)
    profile = lambda x: 2.5 + 26*np.exp(-((x - 275)/22)**2) + 5*np.exp(-((x - 307)/6.5)**2)
    g.curve(ax, xs, 46 - profile(xs), "D"); g.line(ax, [249, 345], [46, 46])
    g.words(ax, 254, 23, "D", color=g.COLOR["D"], weight="bold")
    for x in (275, 307):
        ax.plot([x, x], [46 - profile(x) + 1.6, 50], color=g.MUTED, lw=.45, ls=(0, (1.4, 1.2)), zorder=1)
    for x, rich in ((275, True), (307, False)):
        g.cell(ax, x, 57, 5, "B")
        for side in (-1, 1):
            g.cell(ax, x + side*8.6, 57, 3.3, "S", lw=.45)
            if rich:
                ligand(ax, x + side*8.6, 57, 3.3, (90 - side*90 - 40, 90 - side*90 + 40))
    g.words(ax, 273, 69, "Incumbent", color=g.MUTED); g.words(ax, 313, 69, "Newcomer", color=g.MUTED)
    g.words(ax, 273, 78.5, "Flat D, ligand\non neighbors"); g.words(ax, 313, 78.5, "Steep D, bare\nneighbors")
    g.words(ax, 273, 88, "Stays"); g.words(ax, 313, 88, "Withdraws")
    g.words(ax, 297, 97, "The newcomer sits on the incumbent's flank", size=g.CAPTION)

    # 5. The outcome in a niche.
    g.words(ax, 370, 6, "Outcome", color=g.MUTED)
    cx, cy = 370, 44
    for k in range(12):
        a = 2*np.pi*k/12 - np.pi/2
        x, y = cx + 14*np.cos(a), cy + 14*np.sin(a)
        if k == 0:
            g.halo(ax, x, y, 9, "D")
        g.cell(ax, x, y, 2.9, "B" if k == 0 else "S", lw=.45)
    g.words(ax, 370, 82, "One organizer", size=g.CAPTION)
    g.words(ax, 370, 89, "per niche", size=g.CAPTION)


def per_world(worlds, key, name):
    w = worlds[key]
    hours = np.asarray(w[f"{name}_hours"], float)
    return np.where(hours > 0, 100*np.asarray(w[f"{name}_events"])/np.maximum(hours, 1), np.nan)


def pooled(world, name, draws=2000):
    """Events per hour at risk, pooled over worlds (%), with a 95% interval from resampling worlds."""
    events, hours = np.asarray(world[f"{name}_events"], float), np.asarray(world[f"{name}_hours"], float)
    pick = np.random.default_rng(14).integers(0, len(events), (draws, len(events)))
    boot = events[pick].sum(axis=1)/hours[pick].sum(axis=1)
    return 100*events.sum()/hours.sum(), *(100*np.percentile(boot, [2.5, 97.5]))


def pair(worlds, first, second, value):
    """Worlds by two conditions for each arm, keeping worlds measured in both."""
    out = {}
    for arm in ("neural", "symbolic"):
        table = np.column_stack([value(f"{arm}/{first}"), value(f"{arm}/{second}")])
        out[arm] = table[np.isfinite(table).all(axis=1)]
    return out


def dots(ax, x, mean, low, high, arm, shift=0.):
    style = kit.POINTS[arm]
    ax.errorbar(np.asarray(x, float) + shift, mean, yerr=[np.asarray(mean) - low, np.asarray(high) - mean],
                fmt=style["marker"], color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]),
                mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)


def wilson(k, n):
    """95% interval of a proportion."""
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1)
    p, z = k/n, 1.96
    mid = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return p, mid - half, mid + half


def build(number):
    data = read(kit.DATA/"014.json")
    worlds, dose, model, native = data["worlds"], data["dose"], data["model"], data["native"]
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Cells sit on two rings.\nEach ring, a niche, must\nkeep exactly one\norganizer, the same cell\nfor as long as possible.", color=kit.INK)
    page.note(kit.LEFT, 143, "Blue cells, organizers.\nOrange, non-organizers.\nBoth rows start from\nthe same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-H. Evidence for each numbered interaction ---------------------------------------------
    e = EVIDENCE
    page.band(*e["band"], "Evidence for each numbered interaction")

    def panel(i, heading, n, xlabel, ylabel):
        page.letter(e["x"][i] - 30, e["letters"])
        return page.axes(e["x"][i], e["top"], e["w"], e["h"], heading, n, e["foot"], xlabel, ylabel)

    share = lambda key: 100*np.asarray(worlds[key]["one"])
    ax = panel(0, "Without organizer D\none organizer is rare", 1, "D made by organizers", "One organizer (%)")
    kit.paired(ax, pair(worlds, "native", "source_x0", share), ["Intact", "None"])
    ax.set(ylim=(0, 100), yticks=[0, 50, 100])

    ax = panel(1, "D lowers claims\na little", 2, "Sensed D", "Claim (% per h)")
    kit.response(ax, dose["level"], {"symbolic": 100*np.array(dose["symbolic_claim_by_level"]),
                                     "neural": 100*np.array(dose["neural_claim_by_level"])})
    ax.set(xlim=(0, .8), xticks=[0, .4, .8], ylim=(0, .8), yticks=[0, .4, .8])

    ax = panel(2, "D slope raises\nwithdrawal", 3, "Sensed D slope", "Withdrawal (% per h)")
    kit.response(ax, dose["slope"], {"symbolic": 100*np.array(dose["symbolic_quit_by_slope"]),
                                     "neural": 100*np.array(dose["neural_quit_by_slope"])})
    ax.set(xlim=(0, .2), xticks=[0, .1, .2], ylim=(0, 100), yticks=[0, 50, 100])

    ax = panel(3, "Hiding the slope\nleaves ties unresolved", 3, "D slope at withdrawal", "Crowded niches (%)")
    kit.paired(ax, pair(worlds, "native", "slope_x0", lambda key: 100*np.asarray(worlds[key]["crowded"])), ["Read", "Hidden"])
    ax.set(ylim=(0, 100), yticks=[0, 50, 100])

    ax = panel(4, "Beside an organizer\ncells keep their ligand", 4, "Organizer beside the cell", "Ligand loss (per h)")
    for arm, shift in (("neural", -.1), ("symbolic", .1)):
        rows = np.array([[dose[f"{arm}_beside"][k]["decay"], dose[f"{arm}_beside"][k]["decay_sem"]] for k in ("far", "young", "old")])
        dots(ax, range(3), rows[:, 0], rows[:, 0] - 1.96*rows[:, 1], rows[:, 0] + 1.96*rows[:, 1], arm, shift)
    ax.set(xlim=(-.5, 2.5), xticks=[0, 1, 2], ylim=(0, .6), yticks=[0, .3, .6])
    ax.set_xticklabels(["None", "Young", "Old"], fontsize=5)

    ax = panel(5, "Newcomer given the\nincumbent's reading", 5, "Reading replaced", "Withdrawal (% per h)")
    contest = data["contest"]
    for arm, shift in (("neural", -.1), ("symbolic", .1)):
        rows = np.array([contest[f"{arm}_newcomer"][k][:2] for k in ("none", "slope", "contact")])*100
        dots(ax, range(3), rows[:, 0], rows[:, 0] - 1.96*rows[:, 1], rows[:, 0] + 1.96*rows[:, 1], arm, shift)
    ax.set(xlim=(-.5, 2.5), xticks=[0, 1, 2], ylim=(0, 80), yticks=[0, 40, 80])
    ax.set_xticklabels(["None", "Slope", "Contact"], fontsize=5)

    # I-N. From the rule to the niche ---------------------------------------------------------
    d = PREDICT
    page.band(*d["band"], "What the rule predicts for a niche, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"], d["h"], heading, None, d["foot"], xlabel, ylabel)

    ax = plot(0, "D around one\nestablished organizer", "Cells from organizer", "Sensed D")
    medium = data["medium"]
    for arm in ("neural", "symbolic"):
        ax.plot(range(10), native[arm]["level"], **kit.STYLE[arm])
    ax.plot(medium["distance"], medium["level_total"], **kit.STYLE["theory"])
    ax.set(xlim=(0, 9), xticks=[0, 3, 6, 9], ylim=(0, .6), yticks=[0, .3, .6])

    ax = plot(1, "Contact builds up\nwhile an organizer stays", "Hours as organizer", "Contact")
    ages = np.array(model["by_age"]["age"])
    ax.plot(np.arange(1, 101), model["contact_by_hour"], **kit.STYLE["theory"])
    for arm in ("neural", "symbolic"):
        style = kit.POINTS[arm]
        ax.plot(ages, native[arm]["contact_by_age"], style["marker"], color=style["color"], ms=style["ms"],
                mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, zorder=3)
    ax.set(xscale="log", xlim=(.8, 130), xticks=[1, 10, 100], xticklabels=["1", "10", "100"], ylim=(0, .4), yticks=[0, .2, .4])
    ax.minorticks_off()

    ax = plot(2, "Hourly rates of\nthe niche chain", "Rate (% per h)", None)
    names = ("fill", "challenge", "loss", "repair")
    for arm, shift in (("neural", -.24), ("symbolic", 0.)):
        rows = np.array([pooled(worlds[f"{arm}/native"], n) for n in names])
        style = kit.POINTS[arm]
        ax.errorbar(rows[:, 0], np.arange(4) + shift, xerr=[rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 0]],
                    fmt=style["marker"], color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]),
                    mec=style["color"], mew=.6, lw=.6, capsize=1.2, zorder=3)
    ax.plot([100*model[n] for n in names], np.arange(4) + .24, **kit.POINTS["theory"])
    ax.set(ylim=(3.6, -.6), yticks=range(4), xlim=(0, 20), xticks=[0, 10, 20])
    ax.set_yticklabels(["Fill", "Rival", "Loss", "Repair"])

    ax = plot(3, "Settled pairs cost\nthe rule late on", "Hour of the episode", "One organizer (%)")
    days = 12 + 24*np.arange(8)
    ax.plot(np.arange(1, 193), 100*np.array(model["one_by_hour"]), **kit.STYLE["theory"])
    for arm, shift in (("neural", -2.5), ("symbolic", 2.5)):
        mean, low, high = paired_stats(100*np.array(native[arm]["one_by_day"]))
        dots(ax, days, mean, low, high, arm, shift)
    ax.set(xlim=(0, 192), xticks=[0, 96, 192], ylim=(0, 100), yticks=[0, 50, 100])

    ax = plot(4, "The slope reading\nhas a best strength", "D slope reading (× native)", "One organizer (%)")
    scan = data["gain_scan"]
    ax.plot(scan["gain"], 100*np.array(scan["share"])[:, 1], **kit.STYLE["theory"])
    conditions = [(0, "slope_x0"), (.5, "slope_x0.5"), (1, "native"), (1.5, "slope_x1.5"), (2, "slope_x2"), (3, "slope_x3")]
    for arm, shift in (("neural", -.03), ("symbolic", .03)):
        mean, low, high = paired_stats(np.column_stack([share(f"{arm}/{c}") for _, c in conditions]))
        dots(ax, [x for x, _ in conditions], mean, low, high, arm, shift)
    ax.set(xlim=(-.15, 3.15), xticks=[0, 1, 2, 3], ylim=(0, 80), yticks=[0, 40, 80])

    ax = plot(5, "Cutting the contact\nroute costs organizers", "Contact route", "One organizer (%)")
    cuts = ("native", "keep_blind", "quit_hold_contact")
    for arm, shift in (("neural", -.2), ("symbolic", 0.)):
        mean, low, high = paired_stats(np.column_stack([share(f"{arm}/{c}") for c in cuts]))
        dots(ax, range(3), mean, low, high, arm, shift)
    ax.plot(np.arange(3) + .2, [100*data["cuts"][c]["share"][1] for c in cuts], **kit.POINTS["theory"])
    ax.set(xlim=(-.5, 2.5), xticks=[0, 1, 2], ylim=(0, 80), yticks=[0, 40, 80])
    ax.set_xticklabels(["Intact", "Blind", "Held"], fontsize=5)

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model"), ("points", "theory", "Reduced model, rates")])
    one = {arm: 100*np.mean(worlds[f"{arm}/native"]["one"]) for arm in ("neural", "symbolic")}
    claim = {arm: 100*np.array(dose[f"{arm}_claim_by_level"]) for arm in ("neural", "symbolic")}
    late = {arm: 100*np.mean(np.array(native[arm]["one_by_day"])[:, 4:]) for arm in ("neural", "symbolic")}
    early = {arm: 100*np.mean(np.array(native[arm]["one_by_day"])[:, :4]) for arm in ("neural", "symbolic")}
    newcomer = lambda arm, k: 100*contest[f"{arm}_newcomer"][k][0]
    page.legend((
        "B: the complete symbolic rule, revised to follow the neural policy. Non-organizers make the surface ligand at a constant rate and "
        "lose it fast, except beside an organizer (4). Organizers carry none. Not drawn: non-organizers make D at 1% of the organizer "
        "rate, and the surface ligand is carried on two channels that the rule treats alike. "
        f"D, E: mean probability over {dose['states']['non_organizer']:,} recorded states of non-organizers (D) and "
        f"{dose['states']['organizer']:,} of organizers (E), with one sensed input replaced. "
        "C, F: 24 matched worlds, grey lines join a world, bars are 95% intervals. C, F, L, M, N: shares of niche-hours. A crowded niche "
        "holds more than one organizer. "
        "G: rate at which a non-organizer loses surface ligand when no organizer touches it (seven or nine places away), when it touches an "
        f"organizer at most 3 h old, and one 30 h or older, {dose['states']['beside']} recorded states each. "
        f"H: withdrawal probability of the newcomer in the first hour of {contest['ties']} recorded ties, with its own readings (None) or with "
        "its D gradient or its contact readings replaced by the incumbent's. Contact is the surface ligand summed over touching cells. "
        "Bars in G and H are 95% intervals.\n"
        f"What the rule still misses. With other inputs as recorded, neural claims fall from {claim['neural'][0]:.2f}% to "
        f"{claim['neural'][-1]:.2f}% per hour and the rule's from {claim['symbolic'][0]:.2f}% to {claim['symbolic'][-1]:.2f}% (D): the rule "
        "follows recorded states, where slope and contact change with D. A neural newcomer given only the incumbent's D level withdraws as "
        f"often as before ({newcomer('neural', 'level'):.0f}%), and the rule no longer reads the level. The neural policy samples every action "
        "each hour and the rule does not, so the contact and slope read by settled organizers vary less in the symbolic tissue. Two organizers "
        "on opposite sides of a ring then outlast each other for longer, and after 96 h the symbolic tissue holds fewer single organizers (L).\n"
        "I: D read at each distance along the ring from a lone organizer older than 20 h. J: contact read by a lone organizer. "
        "K–N: the reduced model iterates the D field and the surface ligand around one organizer, a tie and a vacated niche, takes the "
        "hazards of the rule from what each cell then reads, and runs a chain on the state of a niche (empty, one organizer, fresh tie, "
        "settled pair) for the 192 h of an episode. No parameter is fitted. K: fill, an empty niche gains an organizer. Rival, a second "
        "organizer appears. Loss, a lone organizer withdraws. Repair, a crowded niche returns to one. Rates are pooled over worlds, bars are "
        "95% intervals. L: means of 24-h blocks. M: the D gradient read by the withdrawal decision is multiplied by the factor shown. "
        "N: Blind, the surface-ligand actions of non-organizers read no D and even contact. Held, the withdrawal decision reads the contact "
        f"of an established organizer. Niche-hours with one organizer: reduced model {100*model['share'][1]:.0f}%, symbolic "
        f"{one['symbolic']:.0f}%, neural {one['neural']:.0f}%. In the first 96 h: symbolic {early['symbolic']:.0f}%, neural {early['neural']:.0f}%. "
        f"Later: {late['symbolic']:.0f}% and {late['neural']:.0f}%."), width=kit.RIGHT - kit.LEFT)
    return page
