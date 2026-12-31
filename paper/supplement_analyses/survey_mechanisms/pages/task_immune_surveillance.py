# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Immune surveillance: the complete cell rule, evidence for each interaction, and search and clearance.

The symbolic policy is refinements/aligned_immune_surveillance.py (record in
refinements/aligned_immune_surveillance.md).

Data: pages/data/123.json, 123_worlds.csv, 123_lineages.csv and 123_encounter.json. In the survey_mechanisms
folder,

    python pages/analysis/measure.py immune_surveillance

replays both policies with pages/tools/sim.py and pages/analysis/study_immune_surveillance.py, and
pages/analysis/model_immune_surveillance.py computes the reduced model and writes the data. The page is then drawn
from them. measure.py lists every condition and its worlds.

Intact tissues and those with a changed patrol speed are replayed in 24 matched worlds (67201 to 67224) and every
other condition in the first 12. The encounter and the losses drawn in panel B come from
pages/analysis/encounter_immune_surveillance.py.
"""
from matplotlib.patches import Circle
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, paired_stats, read
from pages import kit

CASE = "123"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "Healthy contact lowers killing ligand production and raises the pathogen contact needed to raise it, so killing "
       "ligand stays below the killing dose on patrol (restraint)",
    2: "Pathogen contact above a threshold raises production of surface killing ligand (arming)",
    3: "Pathogen contact turns movement toward the pathogen (pursuit)",
    4: "Pathogen contact that outweighs healthy contact triggers sentinel division",
    5: "On patrol, sentinels keep a shared heading and move down the slopes of two ligands that sentinels make, "
       "B and D",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60, frame=62)
RULE = dict(letter=(kit.LEFT, 213), x=kit.LEFT, y=221, w=529, h=134, zoom=1.)
RESPONSE = dict(letters=365, band=(369, 104), top=407, h=44, foot=471.5, w=52, x=[63, 151, 239, 327, 415, 503])
CUTS = dict(letters=489, band=(493, 104), top=531, h=44, foot=595.5, w=52, x=[63, 151, 239, 327, 415, 503])
TISSUE = dict(letters=613, band=(617, 112), top=657, h=50, foot=725.5, w=52, x=[63, 151, 239, 327, 415, 503])
KEY, NOTES = 744, 757


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=5.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.5))


# Cell-rule drawing: four scenes in page points. Scenes 3 and 4 are drawn from replays of the symbolic policy
# (pages/analysis/encounter_immune_surveillance.py).
SCENES = dict(problem=(0, 121), rule=(136, 121), result=(272, 121), control=(408, 121))      # left edge, width
HEAD = 7.
# Cells take the colors of the rollouts in panel A, not of the drawings on the other sheets. Readers who met the two
# panels together took the blue healthy cells and orange pathogens of the usual palette for sentinels and healthy cells.
HEALTHY, SENTINEL, PATHOGEN = "#e9a07c", "#7fb2e5", "#d017c4"
FOOT = 97                           # canvas y of the labels under a scene


def heading(ax, scene, words):
    ax.text(SCENES[scene][0], 9, words, fontsize=HEAD, ha="left", va="center", color=kit.INK, linespacing=1.15)


def tissue(ax, x, y, size, healthy, lost):
    """The healthy cells of one world at the start, and a cross where each healthy cell died during the run."""
    scale = size/10
    for dx, dy in (np.array(healthy) - 5)*scale:
        ax.add_patch(Circle((x + dx, y + dy), .5*scale - .15, fc=HEALTHY, ec=g.INK, lw=.35, zorder=2))
    sites = (np.array(lost) - 5)*scale
    ax.plot(x + sites[:, 0], y + sites[:, 1], ls="none", marker="x", ms=2.6, mew=.7, color=g.INK, zorder=5)


def rule(ax):
    """What the killing ligand does, what contact does to it, one encounter, and the tissue without restraint."""
    data = read(kit.DATA/"123_encounter.json")
    label = lambda x, y, words, **kw: g.words(ax, x, y, words, size=kit.TEXT, **kw)

    # 1. The problem: the killing ligand does not discriminate.
    heading(ax, "problem", "A high level of killing ligand kills\npathogens and healthy cells alike")
    x, y = SCENES["problem"][0] + 58, 54
    g.cell(ax, x, y, 10.5, fill=SENTINEL)
    for angle in (180, -140, -115, -90, -65, -40, 0):
        g.stalk(ax, x, y, 10.5, angle)
    g.cell(ax, x - 27.4, y, 10.5, fill=HEALTHY); g.cell(ax, x + 20, y, 3.2, fill=PATHOGEN)
    label(x, y - 25, "Surface killing ligand")
    label(x, y + 16, "Sentinel")
    label(x - 29, y - 15.5, "Healthy cell")
    label(x + 25, y, "Pathogen", align="left")
    for dx, start in ((-27.4, 13), (20, 6)):
        g.arrow(ax, (x + dx, y + start), (x + dx, y + 30), lw=.9)
        g.loss(ax, x + dx, y + 36, 3.2)
    g.verb(ax, x - 31, y + 22, "Dies", align="right", size=kit.TEXT)
    g.verb(ax, x + 24, y + 22, "Dies", align="left", size=kit.TEXT)

    # 2. The rule: contact sets the level of the ligand, and starts the pursuit.
    heading(ax, "rule", "Healthy contact restrains the ligand.\nEnough pathogen contact raises it")
    left, y, r = SCENES["rule"][0], 56, 9
    calm, alert = left + 28, left + 84
    around = lambda x, angle, reach: (x + reach*np.cos(np.radians(angle)), y + reach*np.sin(np.radians(angle)))
    label(calm, 27, "On patrol", color=kit.MUTED)
    label(alert + 4, 27, "Pathogens in contact", color=kit.MUTED)
    g.cell(ax, calm, y, r, fill=SENTINEL); g.stalk(ax, calm, y, r, -90)
    for angle in (150, 90, 30):
        g.cell(ax, *around(calm, angle, 18.6), r, fill=HEALTHY)
    g.bar(ax, (calm - 17, y - 1.5), (calm - 4.4, y - 13), rad=-.2, lw=.9); numeral(ax, calm - 17.5, y - 14, 1)
    label(calm, FOOT, "Low killing ligand")
    g.cell(ax, alert, y, r, fill=SENTINEL)
    for angle in (-126, -108, -90, -72, -54):
        g.stalk(ax, alert, y, r, angle)
    g.cell(ax, *around(alert, 150, 18.6), r, fill=HEALTHY)
    for angle in (-20, 6, 32):
        g.cell(ax, *around(alert, angle, r + 2.9), 2.6, fill=PATHOGEN, lw=.5)
    g.bar(ax, (alert - 17, y - 1.5), (alert - 13.4, y - 12.3), kit.MUTED, rad=-.15, lw=.7)      # healthy contact still counts
    g.arrow(ax, (alert + 17, y - 5), (alert + 12.2, y - 14.4), rad=.3, lw=.9); numeral(ax, alert + 21.5, y - 13.5, 2)
    g.arrow(ax, (alert + 4.5, y + 12), (alert + 26, y + 12), lw=.9); numeral(ax, alert + 32, y + 12, 3)
    g.verb(ax, alert + 14.5, y + 19, "Pursue pathogens", size=kit.TEXT)
    label(alert + 4, FOOT, "High killing ligand")

    # 3. The result: one sentinel followed through one encounter.
    heading(ax, "result", "The ligand passes the killing dose\nafter a sentinel contacts pathogens")
    (left, width), seen = SCENES["result"], data["encounter"]
    hours, base, floor = np.array(seen["hours"]), 74, 93
    across = lambda h: left + (np.asarray(h) - hours[0])/(hours[-1] - hours[0])*width
    height = lambda k: base - 35*np.asarray(k)
    g.line(ax, [left, left + width], [base, base], color=kit.GREY, lw=.5)
    ax.plot([left, left + width], [height(.75)]*2, color=kit.MUTED, lw=.6, ls=(0, (3, 2)), zorder=1)
    ax.plot(across(hours), height(seen["ligand"]), color=g.INK, lw=1.1, zorder=3)
    contact = 14*np.array(seen["pathogen"])/max(seen["pathogen"])
    ax.bar(across(hours), -contact, bottom=floor, width=width/len(hours), color=PATHOGEN, lw=0, zorder=2)
    g.line(ax, [left, left + width], [floor, floor], color=kit.GREY, lw=.5)
    label(left + 1, height(.75) - 4.5, "Killing dose", align="left", color=kit.MUTED)
    label(left + 1, height(.37) + 5, "Patrol level", align="left", color=kit.MUTED)
    label(across(14), height(1.27), "Killing ligand\nof one sentinel", align="left")
    label(across(19), floor - 8, "Contact with\npathogens", align="left")
    g.line(ax, across([28, 40]), [floor + 5, floor + 5], color=g.INK, lw=.7)
    label(across(27), floor + 5, "12 h", align="right")

    # 4. The control: every healthy cell lost in one world, with and without restraint.
    heading(ax, "control", "Without this restraint, sentinels kill\nhealthy cells throughout the tissue")
    left, width = SCENES["control"]
    lost, size = data["losses"], 57
    for name, x, words in (("native", left + size/2, "With restraint"), ("no_restraint", left + width - size/2, "Without")):
        tissue(ax, x, 60.5, size, lost["healthy"], lost[name]["sites"])
        label(x, 27, words, color=kit.MUTED)
        label(x + 2.5, FOOT, f"{len(lost[name]['sites'])} lost in 256 h")
        ax.plot(x - {1: 20, 3: 23}[len(str(len(lost[name]["sites"])))], FOOT, ls="none", marker="x", ms=3, mew=.8, color=g.INK)

    # The rest of the rule, numbered as in the evidence panels.
    g.line(ax, [0, 529], [107, 107], color=kit.GREY, lw=.4)
    label(0, 116, "Additional interactions", align="left", weight="bold")
    label(0, 123.4, "Evidence for 1–5 in C–N", align="left", color=kit.MUTED)
    for x, n, words in ((98, 4, "Sentinels divide when contact with pathogens\noutweighs contact with healthy cells"),
                        (300, 5, "On patrol, sentinels secrete two repulsive signals (ligands B and D)\nand avoid one another, which shortens the time to detection")):
        numeral(ax, x, 119.6, n)
        label(x + 7, 119.6, words, align="left")


def scan(ax, x, values, arm, shift=0.):
    """Mean and 95% interval across worlds at each value of a scanned parameter."""
    mean, low, high = paired_stats(np.asarray(values, float).T)
    style = kit.POINTS[arm]
    ax.errorbar(np.asarray(x) + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=1.2,
                zorder=3)


def build(number):
    data, drawn = read(kit.DATA/"123.json"), read(kit.DATA/"123_encounter.json")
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
    page.note(kit.LEFT, 99, "Sentinels must find and kill pathogens\nthat appear and divide among healthy\ncells, and spare the healthy cells.",
              color=kit.INK)
    page.note(kit.LEFT, 125, "Orange, healthy cells. Blue, sentinels.\nMagenta, pathogens. Healthy cells and\npathogens each display their own surface\n"
              "ligand, which a sentinel senses by\ncontact. Background tint, ligands\nsecreted by sentinels (A to D in the\n"
              "neural row, B and D in the symbolic\nrow). Open patches, sites of lost\nhealthy cells. Both rows start from\nthe same world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule: healthy cells restrain killing until a sentinel contacts pathogens")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-H. Open-loop responses ------------------------------------------------------------------
    r = RESPONSE
    page.band(*r["band"], "Evidence for each numbered interaction: response of a sentinel to one sensed input, other inputs as recorded")

    def response(i, heading, n, xlabel, ylabel, x=None, key=None):
        page.letter(r["x"][i] - 30, r["letters"])
        ax = page.axes(r["x"][i], r["top"], r["w"], r["h"], heading, n, r["foot"], xlabel, ylabel)
        if key:
            kit.response(ax, x, {"symbolic": dose[f"symbolic_{key}"], "neural": dose[f"neural_{key}"]})
        return ax

    def family(ax, key, levels, labels):
        """One action against pathogen contact with healthy contact held at each of several values."""
        for level, y in zip(levels, labels):
            i = dose["healthy_levels"].index(level)
            ax.plot(dose["target"], dose[f"symbolic_{key}"][i], **kit.STYLE["symbolic"])
            ax.plot(dose["target"][::2], dose[f"neural_{key}"][i][::2], **kit.POINTS["neural"])
            ax.text(3.16, y, f"{level:g}", fontsize=5, ha="left", va="center", color=MUTED, clip_on=False)
        ax.text(.07, 1., "Healthy contact:", fontsize=5, ha="left", va="top", color=MUTED, transform=ax.transAxes)

    ax = response(0, "Healthy contact lowers\nresting production", 1, "Healthy contact", "Ligand production",
                  dose["healthy"], "effector_by_healthy")
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(0, .105), yticks=[0, .05, .1])
    ax = response(1, "Pathogen contact\nraises production", 2, "Pathogen contact", "Ligand production")
    family(ax, "effector_by_target_healthy", (0., 1., 2.), (.93, .75, .56))
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(-.03, 1.02), yticks=[0, .5, 1])
    ax = response(2, "Pathogen contact\nstarts pursuit", 3, "Pathogen contact", "Pursuit speed (per h)",
                  dose["target"], "pursuit_by_target")
    ax.set(xlim=(-.1, 3), xticks=[0, 1, 2, 3], ylim=(-.015, .26), yticks=[0, .1, .2])
    ax = response(3, "Pathogen contact starts\ndivision", 4, "Pathogen contact", "Division (per h)")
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
    page.band(*c["band"], "Evidence for each numbered interaction: one input hidden from one action in closed loop, 12 matched worlds")

    def cut(i, heading, n, xlabel, ylabel):
        page.letter(c["x"][i] - 30, c["letters"])
        return page.axes(c["x"][i], c["top"], c["w"], c["h"], heading, n, c["foot"], xlabel, ylabel)

    ax = cut(0, "Without restraint\nhealthy cells die", 1, "Ligand sees healthy cells", "Healthy cells lost")
    pairs(ax, "healthy_lost", ["native", "no_restraint"], ["Yes", "No"])
    ax.set(ylim=(-8, 264), yticks=[0, 100, 200])
    ax = cut(1, "Without the rise\npathogens escape", 2, "Ligand sees pathogens", "Pathogens at end")
    pairs(ax, "final_targets", ["native", "no_arming"], ["Yes", "No"])
    ax.set(ylim=(-8, 264), yticks=[0, 128, 256])
    ax = cut(2, "Without pursuit\npathogens escape", 3, "Movement sees pathogens", "Pathogens at end")
    pairs(ax, "final_targets", ["native", "no_pursuit"], ["Yes", "No"])
    ax.set(ylim=(-8, 264), yticks=[0, 128, 256])
    ax = cut(3, "Scrambled headings harm\nonly by breaking pursuit", 3, "Headings scrambled during", "Healthy cells lost")
    pairs(ax, "healthy_lost", ["native", "exchange_patrol", "exchange_pursuit"], ["None", "Patrol", "Pursuit"])
    ax.set(ylim=(-8, 264), yticks=[0, 100, 200])
    ax = cut(4, "Division is dispensable\nfor clearance", 4, "Sentinel division", "Pathogens at end")
    pairs(ax, "final_targets", ["native", "no_division"], ["On", "Off"])
    ax.set(ylim=(-8, 264), yticks=[0, 128, 256])
    ax = cut(5, "Hidden slopes\ndelay first contact", 5, "Slopes hidden", "Pathogens untouched\nat 16 h (fraction)")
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

    ax = plot(2, "Pathogens not yet\ntouched by a sentinel", "Time (h)", "Pathogens untouched")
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
    ax = plot(3, "Untouched at 16 h\nagainst patrol speed", "Patrol speed (× native)", "Pathogens untouched")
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
    ax = plot(5, "Pathogens with and\nwithout pursuit", "Time since arrival (h)", "Pathogens")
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
    lone = data["no_arming"]
    both = np.mean(search["neural/only_slope_BD"]["untouched_16"])
    seen, losses, above_dose = drawn["encounter"], drawn["losses"], drawn["dose"]
    lost = {arm: worlds[f"{arm}/native"]["healthy_lost"] for arm in ("neural", "symbolic")}     # first entry: world 67201
    mean = lambda arm, condition, key: np.nanmean(worlds[f"{arm}/{condition}"][key][:12])
    above = {arm: int(np.sum(np.array(effector[f"{arm}_observed"][5:]) > .75)) for arm in ("neural", "symbolic")}
    last = {arm: np.mean(worlds[f"{arm}/native"]["clearance_h"]) for arm in ("neural", "symbolic")}
    page.legend((
        f"A: the world shown lost {lost['neural'][0]:.0f} (neural) and {lost['symbolic'][0]:.0f} (symbolic) healthy cells (means of 24 worlds "
        f"{np.mean(lost['neural']):.1f} and {np.mean(lost['symbolic']):.1f}). The site of a lost cell "
        "stays open for hours. The last pathogen of this world dies "
        f"{worlds['neural/native']['clearance_h'][0]:.0f} h (neural) and {worlds['symbolic/native']['clearance_h'][0]:.0f} h (symbolic) after the first one arrives, "
        "in the symbolic row after the last frame.\nB: the symbolic policy. Second drawing: healthy contact still counts beside pathogens and raises the "
        "pathogen contact that is needed (D). Third drawing: the killing ligand of one sentinel and its summed contact with pathogens, in the encounter closest to the median "
        f"peak and duration of the {seen['armed']} that passed the killing dose. Dashed line, the dose at which a cell at zero distance dies with probability one half per "
        "hour. Doses fall with distance and add over sentinels. The ligand decays with a time constant of 10 h. Before pathogens arrive no sentinel passes the dose (highest level "
        f"{above_dose['before_arrival']:.2f}, 24 worlds). Later, {above_dose['untouched']} of {above_dose['hours']:,} sentinel-hours above it belong to sentinels that touched no "
        "pathogen, in gaps with little healthy contact. Fourth drawing: healthy cells at the start, and a cross where each one died. Lost cells are replaced by "
        "division. Without: healthy contact hidden from killing ligand production in the same world, the one closest to the means of "
        f"{losses['mean']['native']:.1f} and {losses['mean']['no_restraint']:.0f} lost (12 worlds).\nC–H: mean "
        "action over 1,500 recorded patrol states with one input replaced. Contact sums the touching cells, each counted 1 at zero distance "
        "and 0 at the edge of reach. D, F: healthy contact held at the value beside each curve. G, H: slope across the patrol path, divided "
        "by its standard deviation on patrol. The neural policy also makes and reads ligands A and C.\n"
        "I–N: grey lines join a world, bars are 95% intervals. J: with the rise in killing ligand "
        f"removed, symbolic sentinels divide to {mean('symbolic', 'no_arming', 'sentinels_end'):.0f} "
        f"and their patrol doses add on the pathogens, so {np.sum(worlds['symbolic/no_arming']['cleared']):.0f} of 12 worlds clear. Neural "
        f"sentinels in a crowd lower their production, hold killing ligand at {lone['neural']['effector']:.2f} and kill nothing. "
        "L: each sentinel receives another's heading, only while on patrol or only "
        "while it touches a pathogen. The shared heading is kept and was not tested on its own. Scrambling on patrol loses "
        f"{mean('neural', 'exchange_patrol', 'healthy_lost'):.1f} against {mean('neural', 'native', 'healthy_lost'):.1f} healthy cells "
        f"(neural) and {mean('symbolic', 'exchange_patrol', 'healthy_lost'):.1f} against {mean('symbolic', 'native', 'healthy_lost'):.1f} "
        "(symbolic). Both intervals include zero. M: "
        f"{np.sum(worlds['neural/no_division']['cleared']):.0f} and {np.sum(worlds['symbolic/no_division']['cleared']):.0f} "
        "of 12 worlds clear without division, and one symbolic world fills. N, Q, R: 400 virtual pathogens per world that walk like pathogens on the recorded "
        f"patrol from hour 16, before real pathogens arrive. N: with only the B and D slopes visible the neural value is {both:.2f}."
        f"\nO: {effector['neural_n']} neural and {effector['symbolic_n']} symbolic contact episodes. Dotted, turnover at 0.1 per hour with "
        "the rule's production on the inputs the neural sentinels recorded. The sentinel is below the killing dose again after "
        f"{above['neural']} h (neural) and {above['symbolic']} h (symbolic). P: hours 24–48, before pathogens arrive. Dotted, the dose a moving "
        "sentinel gives the cells it passes. Q–S: 24 worlds per point. Dotted limits, sentinels placed at random or spaced in lanes that "
        "never overlap. S: mean cells in a seeded lineage when a sentinel first touches it. T: mean count over 24 intact worlds and 12 "
        "without pursuit. Dotted, growth at ln 1.1 per hour with no killing. A world loses its last pathogen after "
        f"{last['symbolic']:.0f} h (symbolic) and {last['neural']:.0f} h (neural) on average. The constants of the rule were set from the "
        "neural responses (C–H). The reduced model has no parameter fitted to a tissue."),
        width=kit.RIGHT - kit.LEFT)
    return page
