# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Immune surveillance: the complete sentinel rule, evidence for each interaction, and search and clearance.

Data: pages/data/123.json, 123_worlds.csv and 123_lineages.csv, written by pages/analysis/model_immune_surveillance.py from
replays made with pages/tools/sim.py and pages/analysis/study_immune_surveillance.py.

    python pages/tools/sim.py 123 --study pages/analysis/study_immune_surveillance.py --probe --out <raw>
    python pages/tools/sim.py 123 --study pages/analysis/study_immune_surveillance.py --arm neural symbolic \
        --conditions native patrol_x0 patrol_x0.25 patrol_x0.5 patrol_x0.75 patrol_x1.5 \
        --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 123 --study pages/analysis/study_immune_surveillance.py --arm neural symbolic \
        --conditions no_pursuit no_arming no_restraint arming_free no_division no_spacing no_slopes no_healthy_turn \
        exchange_heading exchange_patrol exchange_pursuit no_slope_A no_slope_B no_slope_C \
        no_slope_AB no_slope_BD only_slope_B only_slope_D only_slope_BD \
        effector_x0.5 effector_x0.75 effector_x1.25 effector_x1.5 effector_x2 effector_x3 \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/analysis/model_immune_surveillance.py

with <raw> = analysis_outputs/survey_mechanism_pages/123/aligned in the BioMARL checkout. The symbolic policy is
refinements/aligned_immune_surveillance.py (pass --policy refinements/aligned_immune_surveillance.py until it is registered in refined_replays.json).
"""
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, paired_stats, read
from pages import kit

CASE = "123"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Target contact turns movement toward the target (pursuit)",
    2: "Target contact above a threshold raises production of surface killing ligand (arming)",
    3: "Healthy contact lowers killing ligand production and raises the arming threshold, so patrol killing ligand stays "
       "below the killing dose",
    4: "Target contact that outweighs healthy contact triggers sentinel division",
    5: "On patrol, sentinels keep a shared heading and move down the slopes of two ligands that sentinels make, "
       "B and D",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60, frame=62)
RULE = dict(letter=(kit.LEFT, 213), x=63, y=219, w=468, h=117, zoom=1.3)
RESPONSE = dict(letters=353, band=(357, 104), top=395, h=44, foot=459.5, w=52, x=[63, 151, 239, 327, 415, 503])
CUTS = dict(letters=477, band=(481, 104), top=519, h=44, foot=583.5, w=52, x=[63, 151, 239, 327, 415, 503])
TISSUE = dict(letters=601, band=(605, 112), top=645, h=50, foot=713.5, w=52, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 732, 745


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def effector(ax, x, y):
    """The surface killing ligand as a product: one stalk standing at (x, y)."""
    g.stalk(ax, x, y, 0, -90)


def rule(ax):
    """Four scenes: patrol movement, patrol killing ligand, the response to a target, and killing by dose."""
    # 1. Patrol. Sentinels make the ligands that each one moves away from, and share a heading.
    g.words(ax, 44, 6.5, "Patrol: spread out", color=g.MUTED)
    g.halo(ax, 66, 37, 17, "D"); g.halo(ax, 66, 37, 9.5, "B")
    g.cell(ax, 66, 37, 5.2, "B")
    g.words(ax, 54, 14.5, "Sentinels make B and D", color=g.MUTED)
    g.words(ax, 66, 58.5, "B near, D broad")
    g.cell(ax, 26, 37, 6.2, "B")
    g.wedge(ax, (35, 34), (47.5, 34), "B", width=2.6); g.wedge(ax, (35, 40), (47.5, 40), "D", width=2.6)
    g.arrow(ax, (18.5, 37), (4.5, 37)); g.verb(ax, 11.5, 32, "Move"); numeral(ax, 11.5, 43, 5)
    g.words(ax, 19, 49.5, "Sentinel", color=g.MUTED)
    g.words(ax, 44, 28, "Slope of B", color=g.MUTED)
    g.words(ax, 46, 46, "Slope of D", color=g.MUTED)
    g.arrow(ax, (5, 68), (19, 64.5), dashed=True, lw=.6); g.arrow(ax, (5, 75), (19, 71.5), dashed=True, lw=.6)
    g.words(ax, 31, 69.5, "Shared\nheading", color=g.MUTED)
    g.words(ax, 44, 85.5, "Sentinels spread out and sweep", size=g.CAPTION)

    # 2. Patrol. Healthy contact lowers killing ligand production.
    g.words(ax, 134, 6.5, "Patrol: killing ligand low", color=g.MUTED)
    g.cell(ax, 110, 36, 6.2, "B"); g.stalk(ax, 110, 36, 6.2, -90)
    g.arrow(ax, (118.5, 36), (148, 36)); g.verb(ax, 133, 28.5, "Make killing\nligand")
    effector(ax, 154, 38.5); g.words(ax, 155, 48, "Surface killing ligand\n(acts by contact)")
    g.cell(ax, 115, 63, 5.2, "A"); g.cell(ax, 128, 67, 5.2, "A"); g.cell(ax, 141, 63, 5.2, "A")
    g.words(ax, 131, 76.5, "Healthy cells in contact", color=g.MUTED)
    g.bar(ax, (128, 60), (128, 39), g.MUTED); numeral(ax, 121.5, 50, 3)
    g.words(ax, 134, 85.5, "Healthy contact keeps the ligand low", size=g.CAPTION)

    # 3. A target in contact: pursue it, make killing ligand, divide. Healthy contact restrains both responses.
    g.words(ax, 228, 6.5, "Target in contact", color=g.MUTED)
    g.cell(ax, 212, 44, 6.2, "B")
    g.cell(ax, 256, 44, 3.2, "C"); g.words(ax, 261.5, 44, "Target", align="left", color=g.MUTED)
    g.arrow(ax, (220.5, 44), (249.5, 44)); g.verb(ax, 234, 48.8, "Move"); numeral(ax, 243, 39, 1)
    g.arrow(ax, (212, 35.5), (212, 19.5)); effector(ax, 212, 17)
    g.verb(ax, 217, 13.5, "Make killing ligand", align="left")
    g.arrow(ax, (253.5, 40), (215, 27.5), g.CUE, rad=.32); numeral(ax, 234, 23.5, 2)
    g.arrow(ax, (212, 52.5), (212, 66)); g.daughters(ax, 212, 72, "B"); g.verb(ax, 221, 74, "Divide", align="left")
    g.arrow(ax, (253.5, 48), (215, 59.5), g.CUE, rad=-.32); numeral(ax, 234, 64.5, 4)
    g.cell(ax, 190, 44, 5.2, "A"); g.words(ax, 187, 58.5, "Healthy\ncell", color=g.MUTED)
    g.bar(ax, (194, 39.5), (208, 29.5), g.MUTED); numeral(ax, 198.5, 30, 3)
    g.bar(ax, (194.5, 47.5), (208, 57), g.MUTED)
    g.words(ax, 228, 85.5, "A target is pursued and armed against", size=g.CAPTION)

    # 4. Killing. Dose is killing ligand times closeness, summed over the sentinels that touch a cell.
    g.words(ax, 318, 6.5, "Killing by dose", color=g.MUTED)
    g.cell(ax, 302, 40, 6.2, "B")
    for angle in (-150, -110, -70, -30, 10):
        g.stalk(ax, 302, 40, 6.2, angle)
    g.words(ax, 302, 22, "Killing ligand high", color=g.MUTED)
    g.cell(ax, 319, 46, 3.2, "C")
    g.arrow(ax, (324, 46), (341, 46)); g.verb(ax, 332, 41.5, "Die"); g.loss(ax, 346.5, 46)
    g.words(ax, 334, 53.5, "Target, close", color=g.MUTED)
    g.cell(ax, 293, 58, 5.2, "A")
    g.arrow(ax, (300, 60), (317, 64), dashed=True, lw=.6); g.loss(ax, 322.5, 65)
    g.words(ax, 318, 75, "Healthy cell: dies if killing\nligand stays high", color=g.MUTED)
    g.words(ax, 318, 85.5, "A high dose kills any touched cell", size=g.CAPTION)


def scan(ax, x, values, arm, shift=0.):
    """Mean and 95% interval across worlds at each value of a scanned parameter."""
    mean, low, high = paired_stats(np.asarray(values, float).T)
    style = kit.POINTS[arm]
    ax.errorbar(np.asarray(x) + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2,
                zorder=3)


def build(number):
    data = read(kit.DATA/"123.json")
    worlds, dose, search = data["worlds"], data["dose"], data["search"]
    page = kit.Page(number, CASE)

    def column(key, conditions, arm):
        return np.column_stack([worlds[f"{arm}/{c}"][key][:12] for c in conditions])

    def pairs(ax, key, conditions, labels):
        kit.paired(ax, {arm: column(key, conditions, arm) for arm in ("neural", "symbolic")}, labels)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"], frame=FILM["frame"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Sentinels must find and kill targets\nthat appear and divide among healthy\ncells, and spare the healthy cells.",
              color=kit.INK)
    page.note(kit.LEFT, 125, "Orange, healthy cells. Blue, sentinels.\nMagenta, targets. Healthy cells and\ntargets each display their own surface\n"
              "ligand, which a sentinel senses by\ncontact. Background tint, ligands\nsecreted by sentinels (A to D in the\n"
              "neural row, B and D in the symbolic\nrow). Open patches, sites of lost\nhealthy cells. Both rows start from\nthe same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Sentinel rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-H. Open-loop responses ------------------------------------------------------------------
    r = RESPONSE
    page.band(*r["band"], "Evidence: response of a sentinel to one sensed input, other inputs as recorded")

    def response(i, heading, n, xlabel, ylabel, x=None, key=None):
        page.letter(r["x"][i] - 30, r["letters"])
        ax = page.axes(r["x"][i], r["top"], r["w"], r["h"], heading, n, r["foot"], xlabel, ylabel)
        if key:
            kit.response(ax, x, {"symbolic": dose[f"symbolic_{key}"], "neural": dose[f"neural_{key}"]})
        return ax

    def family(ax, key, levels, labels):
        """One action against target contact with healthy contact held at each of several values."""
        for level, y in zip(levels, labels):
            i = dose["healthy_levels"].index(level)
            ax.plot(dose["target"], dose[f"symbolic_{key}"][i], **kit.STYLE["symbolic"])
            ax.plot(dose["target"][::2], dose[f"neural_{key}"][i][::2], **kit.POINTS["neural"])
            ax.text(3.16, y, f"{level:g}", fontsize=5, ha="left", va="center", color=MUTED, clip_on=False)
        ax.text(.07, 1., "Healthy contact:", fontsize=5, ha="left", va="top", color=MUTED, transform=ax.transAxes)

    ax = response(0, "Target contact turns\nmovement to the target", 1, "Target contact", "Speed to target (per h)",
                  dose["target"], "pursuit_by_target")
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(-.015, .26), yticks=[0, .1, .2])
    ax = response(1, "Healthy contact raises the\ncontact needed to arm", 2, "Target contact", "Ligand production")
    family(ax, "effector_by_target_healthy", (0., 1., 2.), (.93, .75, .56))
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(-.03, 1.02), yticks=[0, .5, 1])
    ax = response(2, "Healthy contact lowers\nresting production", 3, "Healthy contact", "Ligand production",
                  dose["healthy"], "effector_by_healthy")
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(0, .105), yticks=[0, .05, .1])
    ax = response(3, "Division needs more target\nthan healthy contact", 4, "Target contact", "Division (per h)")
    family(ax, "division_by_target_healthy", (0., 1.), (.47, .19))
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(-.015, .55), yticks=[0, .25, .5])
    ax = response(4, "Sentinels move down\nthe slope of D", 5, "Slope of D across path", "Sideways velocity (per h)",
                  dose["z"], "vx_by_z_D")
    ax.set(xlim=(-3.2, 3.2), xticks=[-3, 0, 3], ylim=(-.1, .06), yticks=[-.1, -.05, 0, .05])
    ax = response(5, "and sidestep down\nthe slope of B", 5, "Slope of B across path", "Sideways velocity (per h)",
                  dose["z"], "vx_by_z_B")
    ax.set(xlim=(-3.2, 3.2), xticks=[-3, 0, 3], ylim=(-.1, .06), yticks=[-.1, -.05, 0, .05])

    # I-N. Closed-loop cuts -----------------------------------------------------------------------
    c = CUTS
    page.band(*c["band"], "Evidence: one input hidden from one action in closed loop, 12 matched worlds")

    def cut(i, heading, n, xlabel, ylabel):
        page.letter(c["x"][i] - 30, c["letters"])
        return page.axes(c["x"][i], c["top"], c["w"], c["h"], heading, n, c["foot"], xlabel, ylabel)

    ax = cut(0, "Without pursuit\ntargets escape", 1, "Movement sees target", "Targets at end")
    pairs(ax, "final_targets", ["native", "no_pursuit"], ["Yes", "No"])
    ax.set(ylim=(-8, 264), yticks=[0, 128, 256])
    ax = cut(1, "Scrambled headings harm\nonly by breaking pursuit", 1, "Headings scrambled during", "Healthy cells lost")
    pairs(ax, "healthy_lost", ["native", "exchange_patrol", "exchange_pursuit"], ["None", "Patrol", "Pursuit"])
    ax.set(ylim=(-8, 264), yticks=[0, 100, 200])
    ax = cut(2, "Without arming\ntargets escape", 2, "Killing ligand sees target", "Targets at end")
    pairs(ax, "final_targets", ["native", "no_arming"], ["Yes", "No"])
    ax.set(ylim=(-8, 264), yticks=[0, 128, 256])
    ax = cut(3, "Without restraint\nhealthy cells die", 3, "Killing ligand sees healthy", "Healthy cells lost")
    pairs(ax, "healthy_lost", ["native", "no_restraint"], ["Yes", "No"])
    ax.set(ylim=(-8, 264), yticks=[0, 100, 200])
    ax = cut(4, "Division is dispensable\nfor clearance", 4, "Sentinel division", "Targets at end")
    pairs(ax, "final_targets", ["native", "no_division"], ["On", "Off"])
    ax.set(ylim=(-8, 264), yticks=[0, 128, 256])
    ax = cut(5, "Hidden slopes\ndelay first contact", 5, "Slopes hidden", "Targets untouched\nat 16 h (fraction)")
    kit.paired(ax, {arm: np.column_stack([search[f"{arm}/{k}"]["untouched_16"][:12]
                                          for k in ("native", "no_spacing", "no_slope_B", "no_slopes")])
                    for arm in ("neural", "symbolic")}, ["None", "D", "B", "All"])
    ax.set(ylim=(0, .8), yticks=[0, .4, .8])

    # O-T. From the rule to search and clearance ---------------------------------------------------
    t = TISSUE
    page.band(*t["band"], "What the rule predicts for the tissue, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(t["x"][i] - 30, t["letters"])
        return page.axes(t["x"][i], t["top"], t["w"], t["h"], heading, None, t["foot"], xlabel, ylabel)

    effector = data["effector"]
    ax = plot(0, "Killing ligand after\na contact ends", "Time after contact ends (h)", "Surface killing ligand")
    hours = np.array(effector["hours"]) - 1          # hour 0 is the first decision without contact
    ax.plot([0, 24.5], [.75, .75], color=kit.GREY, lw=.4, zorder=0)
    ax.text(25.5, .75, "Killing\ndose", fontsize=5, ha="left", va="center", color=MUTED, linespacing=1.)
    for arm in ("neural", "symbolic"):
        ax.plot(hours[5:], effector[f"{arm}_observed"][5:], **kit.STYLE[arm])
    ax.plot(hours[5:], effector["neural_rule"][5:], **kit.STYLE["theory"])
    ax.set(xlim=(0, 39), xticks=[0, 12, 24], ylim=(.3, 1.2), yticks=[.4, .8, 1.2])

    collateral = data["collateral"]
    ax = plot(1, "Healthy cells lost\nagainst killing ligand level", "Killing ligand production (× native)", "Healthy lost in 24 h")
    ax.plot(collateral["scale"], collateral["model_sweep"], **kit.STYLE["theory"])
    scales = collateral["measured"]
    for arm, shift in (("neural", -.03), ("symbolic", .03)):
        scan(ax, scales, [worlds[f"{arm}/" + ("native" if s == 1 else f"effector_x{s:g}")]["healthy_lost_24_48"][:12]
                          for s in scales], arm, shift)
    ax.set(xlim=(.35, 3.2), xticks=[1, 2, 3], ylim=(-2, 60), yticks=[0, 25, 50])

    ax = plot(2, "Targets not yet\ntouched by a sentinel", "Time (h)", "Targets untouched")
    for arm in ("neural", "symbolic"):
        ax.plot(search["hours"], search[f"{arm}/native"]["untouched"], **kit.STYLE[arm])
    for name in ("gas", "lanes"):
        ax.plot(search["hours"], search[f"model_{name}"], **kit.STYLE["theory"])
    ax.text(31.5, .7, "Random", fontsize=5, ha="right", va="bottom", color=MUTED)
    ax.text(1, .06, "Spaced", fontsize=5, ha="left", va="bottom", color=MUTED)
    ax.set(xlim=(0, 32), xticks=[0, 16, 32], ylim=(0, 1.02), yticks=[0, .5, 1])

    model = search["model"]
    speeds = search["speeds"]
    name = lambda s: "native" if s == 1 else f"patrol_x{s:g}"
    ax = plot(3, "Untouched at 16 h\nagainst patrol speed", "Patrol speed (× native)", "Targets untouched")
    for key in ("gas_16", "lanes_16"):
        ax.plot(model["speed"], model[key], **kit.STYLE["theory"])
    ax.text(1.56, .68, "Random", fontsize=5, ha="right", va="bottom", color=MUTED)
    ax.text(-.04, .05, "Spaced", fontsize=5, ha="left", va="bottom", color=MUTED)
    for arm, shift in (("neural", -.025), ("symbolic", .025)):
        scan(ax, speeds, [search[f"{arm}/{name(s)}"]["untouched_16"] for s in speeds], arm, shift)
    ax.set(xlim=(-.08, 1.58), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], ylim=(0, 1.02), yticks=[0, .5, 1])

    ax = plot(4, "Lineage size at first\ncontact against speed", "Patrol speed (× native)", "Cells in lineage")
    for key in ("gas_size", "lanes_size"):
        ax.plot(model["speed"], model[key], **kit.STYLE["theory"])
    ax.text(1.56, 80, "Random", fontsize=5, ha="right", va="bottom", color=MUTED)
    ax.text(.62, 1.15, "Spaced", fontsize=5, ha="center", va="bottom", color=MUTED)
    for arm, shift in (("neural", -.025), ("symbolic", .025)):
        sizes = [search[f"{arm}_seeds"][name(s)]["size_by_world"] for s in speeds]
        mean = [np.mean(v) for v in sizes]
        style = kit.POINTS[arm]
        ax.plot(np.asarray(speeds) + shift, mean, **style, zorder=3)
    ax.set(xlim=(-.08, 1.58), xticks=[0, .5, 1, 1.5], xticklabels=["0", "0.5", "1", "1.5"], yscale="log", ylim=(1, 300),
           yticks=[1, 10, 100], yticklabels=["1", "10", "100"])
    ax.minorticks_off()

    race = data["race"]
    ax = plot(5, "Targets with and\nwithout pursuit", "Time since arrival (h)", "Targets")
    for arm in ("neural", "symbolic"):
        for condition in ("native", "no_pursuit"):
            ax.plot(race["hours"], np.maximum(race[f"{arm}/{condition}"]["mean"], .5), **kit.STYLE[arm])
    ax.plot(race["hours"], race["model"], **kit.STYLE["theory"])
    ax.text(6, .95, "Intact", fontsize=5, ha="left", va="bottom", color=MUTED)
    ax.text(118, 30, "No\npursuit", fontsize=5, ha="right", va="top", color=MUTED, linespacing=1.)
    ax.set(xlim=(0, 120), xticks=[0, 60, 120], yscale="log", ylim=(.8, 400), yticks=[1, 10, 100], yticklabels=["1", "10", "100"])
    ax.minorticks_off()

    # Key and measurement notes -----------------------------------------------------------------
    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                             ("line", "theory", "Reduced model")])
    lone, wait = data["no_arming"], data["kill_delay"]
    both = np.mean(search["neural/only_slope_BD"]["untouched_16"])
    lost = {arm: worlds[f"{arm}/native"]["healthy_lost"] for arm in ("neural", "symbolic")}     # first entry: world 67201
    mean = lambda arm, condition, key: np.nanmean(worlds[f"{arm}/{condition}"][key][:12])
    above = {arm: int(np.sum(np.array(effector[f"{arm}_observed"][5:]) > .75)) for arm in ("neural", "symbolic")}
    last = {arm: np.mean(worlds[f"{arm}/native"]["clearance_h"]) for arm in ("neural", "symbolic")}
    page.legend((
        f"A: the world shown lost {lost['neural'][0]:.0f} (neural) and {lost['symbolic'][0]:.0f} (symbolic) healthy cells (means "
        f"{np.mean(lost['neural']):.1f} and {np.mean(lost['symbolic']):.1f}). The site of a lost cell "
        "stays open for hours. B: gold arrows, target contact raising an action. Grey bars, healthy contact lowering it. C–H: mean "
        "action over 1,500 recorded patrol states with one input replaced. Contact sums the touching cells, each counted 1 at zero distance "
        "and 0 at the edge of reach. D, F: healthy contact held at the value beside each curve. G, H: slope across the patrol path, divided "
        "by its standard deviation on patrol. The neural policy also makes and reads ligands A and C. "
        "I–N: grey lines join a world, bars are 95% intervals. J: each sentinel receives another's heading, only while on patrol or only "
        "while it touches a target. The shared heading is kept and was not tested on its own. Scrambling on patrol loses "
        f"{mean('neural', 'exchange_patrol', 'healthy_lost'):.1f} against {mean('neural', 'native', 'healthy_lost'):.1f} healthy cells "
        f"(neural) and {mean('symbolic', 'exchange_patrol', 'healthy_lost'):.1f} against {mean('symbolic', 'native', 'healthy_lost'):.1f} "
        f"(symbolic). Both intervals include zero. K: without arming, symbolic sentinels divide to {mean('symbolic', 'no_arming', 'sentinels_end'):.0f} "
        f"and their patrol doses add on the targets, so {np.sum(worlds['symbolic/no_arming']['cleared']):.0f} of 12 worlds clear. Neural "
        f"sentinels in a crowd lower their production, hold killing ligand at {lone['neural']['effector']:.2f} and kill nothing. L: hiding healthy "
        "contact only from the response to a target (not shown) shortens first contact to first kill from "
        f"{np.mean(wait['neural']['intact_12']):.1f} to {np.mean(wait['neural']['arming_free_12']):.1f} h (neural) and "
        f"{np.mean(wait['symbolic']['intact_12']):.1f} to {np.mean(wait['symbolic']['arming_free_12']):.1f} h (symbolic). M: "
        f"{np.sum(worlds['neural/no_division']['cleared']):.0f} and {np.sum(worlds['symbolic/no_division']['cleared']):.0f} "
        "of 12 worlds clear without division, and one symbolic world fills. N, Q, R: 400 virtual targets per world that walk like targets on the recorded "
        f"patrol from hour 16, before real targets arrive. N: with only the B and D slopes visible the neural value is {both:.2f}."
        f"\nO: {effector['neural_n']} neural and {effector['symbolic_n']} symbolic contact episodes. Dotted, turnover at 0.1 per hour with "
        "the rule's production on the inputs the neural sentinels recorded. The sentinel is below the killing dose again after "
        f"{above['neural']} h (neural) and {above['symbolic']} h (symbolic). P: hours 24–48, before targets arrive. Dotted, the dose a moving "
        "sentinel gives the cells it passes. Q–S: 24 worlds per point. Dotted limits, sentinels placed at random or spaced in lanes that "
        "never overlap. S: mean cells in a seeded lineage when a sentinel first touches it. T: mean count over 24 intact worlds and 12 "
        "without pursuit. Dotted, growth at ln 1.1 per hour with no killing. A world loses its last target after "
        f"{last['symbolic']:.0f} h (symbolic) and {last['neural']:.0f} h (neural) on average. The constants of the rule were set from the "
        "neural responses (C–H). The reduced model has no parameter fitted to a tissue."),
        width=kit.RIGHT - kit.LEFT)
    return page
