# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rod growth: the complete cell rule, evidence for each interaction, and what the rule predicts for the tissue.

Two sheets. The first holds the rollouts, the cell rule and one response and one intervention per numbered
interaction. The second holds the tests of which cells die and the reduced model against the simulated tissues.

The symbolic policy is refinements/aligned_protuberance_formation.py (record: refinements/aligned_protuberance_formation.md). The constants of its
division decision come from pages/analysis/fit_protuberance_formation.py.

Data: pages/data/102.json and 102_worlds.csv, written by pages/analysis/model_protuberance_formation.py from replays made with
pages/tools/sim.py and pages/analysis/study_protuberance_formation.py. Archived: the exchange of A readings between links and
edges (refinements/rod_links_worlds.csv) and deaths reassigned at matched counts (audit
resolution/102/per_seed.csv).

    python pages/tools/sim.py 102 --study pages/analysis/study_protuberance_formation.py --arm neural symbolic \
        --conditions native --seeds $(seq 67201 67224) --out <raw>
    python pages/tools/sim.py 102 --study pages/analysis/study_protuberance_formation.py --probe --out <raw>
    python pages/tools/sim.py 102 --study pages/analysis/study_protuberance_formation.py --arm neural symbolic \
        --conditions D_x0.5_death D_x0.75_death D_x0.9_death D_x1.1_death D_x1.25_death gradA_x0_death \
        gradA_x0.5_death gradA_x1.5_death gradA_x2_death gradB_x0.5_death gradB_x2_death noturn_death \
        noalign_birth C_x0.5_death levelB_x0.5_birth levelB_x2_birth --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 102 --study pages/analysis/study_protuberance_formation.py --arm neural symbolic \
        --conditions late_sham_death late_shuffleLevelA_death late_shuffleA_death --seeds $(seq 67201 67224) --out <raw>
    python pages/analysis/model_protuberance_formation.py

with <raw> = analysis_outputs/survey_mechanism_pages/102 in the BioMARL checkout.
"""
import numpy as np
import pandas as pd

import mechanism_grid as g
from common import AUDIT, HERE as FIGURE, MUTED, NEURAL, SYMBOLIC, paired_stats, read
from pages import kit

CASE = "102"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "D, broad and long-lived, builds up with the colony and permits death",
    2: "C from neighbors, short-lived, opposes death",
    3: "A steep A gradient raises death. Neighbors on opposite sides cancel it",
    4: "A steep B gradient offsets a steep A gradient",
    5: "A B gradient turned clockwise from the A gradient raises death",
    6: "An A gradient along a steep B gradient permits division",
    7: "A high B level opposes division",
}
ROLE = {"End": "#bd6a14", "Edge": "#a85068", "Interior": "#398465", "Link": "#326c9c"}   # as in Figure 3H

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=kit.LEFT, y=238, w=529, h=198, zoom=1.3)
COLUMNS = [64, 139, 214, 289, 364, 439, 514]
RESPONSE = dict(letters=455, band=(459, 104), top=498, h=44, foot=558.5, w=42, x=COLUMNS)
CUT = dict(letters=581, band=(585, 104), top=624, h=44, foot=684.5, w=42, x=COLUMNS)
CUT7 = dict(heading="A higher B reading\nslows growth", ylabel="Hour colony is full", metric="full_hour", ylim=(50, 130), yticks=[60, 90, 120])
KEY, NOTES = 708, 724
# Second sheet.
WHICH = dict(letters=70, band=(74, 114), top=114, h=46, foot=184.5, w=[60, 60, 44, 44, 60], x=[66, 174, 284, 384, 484])
MODEL = dict(letters=[207, 358], band=(211, 262), draw=dict(x=40, y=240, w=104, h=92, zoom=1.3),
             top=[250, 386], h=56, foot=[322.5, 458.5], w=[78, 60, 60, 60], x=[193, 318, 408, 498],
             x2=[70, 240, 410], w2=[100, 100, 100])
SHUFFLE = dict(deaths=((0, 4), [0, 2, 4]), connected=((60, 100), [60, 80, 100]))
KEY2, NOTES2 = 494, 510


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Four scenes: the four ligands, the permission to die, the exposed cell, and the turn of the gradients."""
    # 1. Every cell makes four ligands that differ in reach and lifetime.
    g.words(ax, 50, 7, "Every cell makes four ligands", color=g.MUTED)
    g.cell(ax, 13, 60, 6)
    g.verb(ax, 13, 72.5, "Make")
    g.words(ax, 74, 19, "Reach, lifetime", color=g.MUTED)
    for y, ligand, label in ((31, "A", "0.6 cell, 5 h"), (50, "B", "2 cells, 50 h"), (69, "C", "2 cells, 5 h"),
                             (88, "D", "6 cells, 50 h")):
        g.arrow(ax, (20.5, 60 + (y - 60)*.2), (37, y), lw=.6)
        g.cloud(ax, 45, y, ligand, label="right")
        g.words(ax, 60, y, label, align="left")
    g.words(ax, 50, 108, "A is the most local, D the broadest", size=g.CAPTION)

    # 2. D permits death and C from neighbors opposes it.
    g.words(ax, 152, 7, "When cells die", color=g.MUTED)
    g.cell(ax, 119, 58, 6)
    g.arrow(ax, (126.5, 58), (176, 58)); g.loss(ax, 182.5, 58); g.verb(ax, 182.5, 67.5, "Die")
    g.cloud(ax, 141, 30, "D", label=None)
    g.words(ax, 141, 19.5, "D builds up\nas the colony grows")
    g.arrow(ax, (141, 37.5), (141, 55.3), g.COLOR["D"]); numeral(ax, 147.5, 46, 1)
    g.cloud(ax, 160, 84, "C", label=None)
    g.words(ax, 160, 94.5, "C from neighbors")
    g.bar(ax, (160, 76.5), (160, 61), g.COLOR["C"]); numeral(ax, 166.5, 70, 2)
    g.words(ax, 152, 108, "D permits death. C holds it off", size=g.CAPTION)

    # 3. A steep A gradient marks an exposed cell. A steep B gradient offsets it.
    g.words(ax, 256, 7, "Which cells die", color=g.MUTED)
    row = (220, 232, 244, 256, 268)
    for x in row:
        g.halo(ax, x, 74, 9.5, "A")
    g.halo(ax, 262, 63.6, 9.5, "A")
    for x in row:
        g.cell(ax, x, 74, 5.2, lw=.5)
    g.cell(ax, 262, 63.6, 5.2, lw=.5)
    g.words(ax, 236, 88.5, "Neighbors on both sides:\nweaker A gradient, spared")
    g.words(ax, 272, 60.5, "Exposed", align="left", color=g.MUTED)
    g.arrow(ax, (262, 57), (262, 22.5)); g.loss(ax, 262, 16); g.verb(ax, 268.5, 16, "Die", align="left")
    g.words(ax, 228, 44.5, "Steep A\ngradient")
    g.arrow(ax, (240.5, 44.5), (259.3, 44.5), g.COLOR["A"]); numeral(ax, 249.5, 38.5, 3)
    g.words(ax, 296, 32, "Steep B\ngradient")
    g.bar(ax, (283.5, 32), (265, 32), g.COLOR["B"]); numeral(ax, 274.5, 26, 4)
    g.words(ax, 254, 108, "Steep A kills. Steep B offsets it", size=g.CAPTION)

    # 4. The turn from the A gradient to the B gradient separates death from division. The B level holds division back.
    g.words(ax, 355, 7, "Turn from A gradient to B gradient", color=g.MUTED)
    for cx, angle, fate, n in ((331, 100, "Die", 5), (377, 30, "Divide", 6)):
        # Screen angle of the B gradient, clockwise from the A gradient, which points up.
        dx, dy = np.sin(np.radians(angle)), -np.cos(np.radians(angle))
        g.cell(ax, cx, 58, 5.2, lw=.5)
        g.wedge(ax, (cx, 51.5), (cx, 33), "A")
        g.words(ax, cx - 4.5, 35, "A", color=g.COLOR["A"], align="right", weight="bold")
        g.wedge(ax, (cx + 6.5*dx, 58 + 6.5*dy), (cx + 25*dx, 58 + 25*dy), "B")
        g.words(ax, cx + 29.5*dx + (0 if n == 5 else 1.5), 58 + 29.5*dy + (0 if n == 5 else 1), "B", color=g.COLOR["B"], weight="bold")
        g.arrow(ax, (cx, 64.5), (cx, 82))
        if n == 5:
            g.loss(ax, cx, 88.5)
        else:
            g.daughters(ax, cx, 88.5, "A")
        g.verb(ax, cx + 7.5, 88.5, fate, align="left")
        numeral(ax, cx - 7, 73, n)
    g.words(ax, 331, 20.5, "B clockwise of A", color=g.MUTED)
    g.words(ax, 377, 20.5, "B along A", color=g.MUTED)
    g.cloud(ax, 398, 73, "B", label=None)
    g.words(ax, 398, 62.5, "High B")
    g.bar(ax, (391.5, 73), (380, 73), g.COLOR["B"]); numeral(ax, 386, 67.5, 7)
    g.words(ax, 355, 108, "The turn sorts dying from dividing", size=g.CAPTION)

    # In the tissue: the colony fills, exposed cells are pruned while links stay, and a rod remains.
    g.words(ax, 6, 135, "In the\ntissue", align="left", color=g.MUTED)
    disc = g.hexdisc(2, 5.)
    g.halo(ax, 58, 135, 21, "D")
    for x, y in disc:
        g.cell(ax, 58 + x, 135 + y, 2.4, lw=.4)
    g.words(ax, 76, 135, "The colony fills\nand D rises", align="left")
    g.arrow(ax, (118, 135), (135, 135), dashed=True, lw=.6)
    for x, y in disc:
        flank = abs(y) > 6
        g.cell(ax, 156 + x, 135 + y, 2.4, lw=.4, fill=g.DEAD_FILL if flank else None, edge=g.DEAD_EDGE if flank else g.INK)
    g.words(ax, 174, 135, "Exposed cells die.\nDeath spreads to the\nneighbors of lost cells", align="left")
    g.arrow(ax, (236, 135), (253, 135), dashed=True, lw=.6)
    for j, y in enumerate((132.5, 137.5)):
        for i in range(9):
            g.cell(ax, 266 + 5.*i + 2.5*j, y, 2.4, lw=.4)
    g.words(ax, 319, 135, "A connected band remains\nand renews by division.\nIts direction varies by world", align="left")


def neighborhoods(ax, lattice):
    """The four idealized neighborhoods whose A readings are summed from the kernel."""
    pitch = 7.2
    spots = {"End": (22, 20), "Edge": (60, 20), "Interior": (22, 52), "Link": (60, 52)}
    for name, (x, y) in spots.items():
        sites = np.array(lattice[name]["sites"], float)
        offsets = pitch*np.column_stack([sites[:, 0] + sites[:, 1]/2, -sites[:, 1]*np.sqrt(3)/2])
        for dx, dy in offsets:
            g.halo(ax, x + dx, y + dy, 6.2, "A")
        for dx, dy in offsets:
            g.cell(ax, x + dx, y + dy, 3.3, lw=.45, fill="#e6e8ec", edge="#8d959c")
        g.cell(ax, x, y, 3.3, lw=.6, fill="white", edge=ROLE[name])
        g.words(ax, x, y + (-13.5 if y < 40 else 13.5), name, color=ROLE[name])


def worlds_table():
    table = pd.read_csv(kit.DATA/"102_worlds.csv")
    return table[table.seed <= 67212]


def pairs(table, conditions, metric):
    """Worlds x conditions for both arms."""
    out = {}
    for arm in ("neural", "symbolic"):
        wide = table[table.arm == arm].pivot(index="seed", columns="condition", values=metric)[list(conditions)]
        assert len(wide) == 12 and wide.notna().all().all()
        out[arm] = wide.to_numpy()
    return out


def interval(ax, x, values, arm, shift=0.):
    mean, low, high = paired_stats(np.asarray(values, float))
    style = kit.POINTS[arm]
    ax.errorbar(np.asarray(x, float) + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"],
                color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"],
                mew=.6, lw=.6, capsize=1.2, zorder=3)


def log_percent(ax, low=.1, high=100):
    ax.set_yscale("log")
    ticks = [t for t in (.1, 1, 10, 100) if low <= t <= high]
    ax.set(ylim=(low, high*1.25), yticks=ticks, yticklabels=[f"{t:g}" for t in ticks])
    ax.minorticks_off()


def first_sheet(page, data, table):
    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Sixteen cells must grow\ninto one long, connected\nrod. No cue marks an axis.\nAt most 128 cells fit.", color=kit.INK)
    page.note(kit.LEFT, 136, "Orange discs, living cells.\nBoth rows start from the\nsame world.")

    # B. The complete cell rule -----------------------------------------------------------------
    page.letter(*RULE["letter"])
    page.group(RULE["letter"][0] + 13, RULE["letter"][1], "Cell rule")
    ax = page.drawing(RULE["x"], RULE["y"], RULE["w"], RULE["h"], RULE["zoom"])
    rule(ax)
    page.enlarge(ax)

    # C-H. Responses of the two fate decisions to one sensed input -----------------------------
    r, dose = RESPONSE, data["dose"]
    page.band(*r["band"], "Response of one cell: the hourly decision against one sensed input, the others as recorded")

    def panel(layout, i, heading, n, xlabel, ylabel):
        page.letter(layout["x"][i] - 31, layout["letters"])
        return page.axes(layout["x"][i], layout["top"], layout["w"], layout["h"], heading, n, layout["foot"], xlabel, ylabel)

    def percent(values):
        return 100*np.asarray(values)

    ax = panel(r, 0, "D permits\ndeath", 1, "Sensed D", "Death per hour (%)")
    kit.response(ax, dose["D"]["x"], {"symbolic": percent(dose["D"]["symbolic_die"]), "neural": percent(dose["D"]["neural_die"])})
    log_percent(ax); ax.set(xlim=(4, 24), xticks=[5, 15])

    ax = panel(r, 1, "C opposes\ndeath", 2, "Sensed C", "Death per hour (%)")
    kit.response(ax, dose["C"]["x"], {"symbolic": percent(dose["C"]["symbolic_die"]), "neural": percent(dose["C"]["neural_die"])})
    log_percent(ax); ax.set(xlim=(0, 6.2), xticks=[0, 3, 6])

    ax = panel(r, 2, "A steep A gradient\nraises death", 3, "A gradient size", "Death per hour (%)")
    kit.response(ax, dose["gradA"]["x"], {"symbolic": percent(dose["gradA"]["symbolic_die"]), "neural": percent(dose["gradA"]["neural_die"])})
    log_percent(ax); ax.set(xlim=(-.2, 7.2), xticks=[0, 3, 6])

    ax = panel(r, 3, "A steep B gradient\noffsets it", 4, "A gradient size", "Death per hour (%)")
    for b, alpha in ((4, 1.), (16, .4)):
        curve = dose[f"gradA_at_gradB{b}"]
        ax.plot(curve["x"], percent(curve["symbolic_die"]), alpha=alpha, **kit.STYLE["symbolic"])
        ax.plot(curve["x"], percent(curve["neural_die"]), alpha=alpha, **kit.POINTS["neural"])
    log_percent(ax); ax.set(xlim=(-.2, 7.2), xticks=[0, 3, 6])
    ax.text(.7, 105, "B shallow", fontsize=5, color=kit.INK, va="center")
    ax.text(7., .22, "B steep", fontsize=5, color=MUTED, va="center", ha="right")

    ax = panel(r, 4, "A clockwise turn\nraises death", 5, "Clockwise turn (°)", "Death per hour (%)")
    kit.response(ax, dose["turn"]["x"], {"symbolic": percent(dose["turn"]["symbolic_die"]), "neural": percent(dose["turn"]["neural_die"])})
    log_percent(ax); ax.set(xlim=(-190, 190), xticks=[-180, 0, 180])

    ax = panel(r, 5, "Aligned gradients\npermit division", 6, "Clockwise turn (°)", "Division proposal (%)")
    kit.response(ax, dose["turn"]["x"], {"symbolic": percent(dose["turn"]["symbolic_divide"]), "neural": percent(dose["turn"]["neural_divide"])})
    ax.set(xlim=(-190, 190), xticks=[-180, 0, 180], ylim=(0, 80), yticks=[0, 40, 80])

    ax = panel(r, 6, "A high B level\nlowers division", 7, "Sensed B", "Division proposal (%)")
    kit.response(ax, dose["B"]["x"], {"symbolic": percent(dose["B"]["symbolic_divide"]), "neural": percent(dose["B"]["neural_divide"])})
    ax.set(xlim=(6, 46), xticks=[10, 40], ylim=(0, 80), yticks=[0, 40, 80])

    # J-P. One input changed at one decision for the whole episode ---------------------------------
    c = CUT
    page.band(*c["band"], "One input changed at one decision: the tissue in closed loop (J, K, M–P) and single cells (L)")

    ax = panel(c, 0, "With D halved\nno cell is pruned", 1, "D read at death", "Cells, 193–256 h")
    kit.paired(ax, pairs(table, ["native", "D_x0.5_death"], "late_cells"), ["Real", "Halved"])
    ax.set(ylim=(0, 136), yticks=[0, 64, 128])

    ax = panel(c, 1, "With C halved\npruning starts early", 2, "C read at death", "Cells at 128 h")
    kit.paired(ax, pairs(table, ["native", "C_x0.5_death"], "cells_128"), ["Real", "Halved"])
    ax.set(ylim=(0, 136), yticks=[0, 64, 128])

    ax = panel(c, 2, "Exchanged gradient\nsize moves the risk", 3, "A reading exchanged", "Neural death (% per h)")
    links = pd.read_csv(FIGURE/"refinements/rod_links_worlds.csv")
    tests = ["probe_native", "probe_A_level", "probe_A_slope"]
    for i, role in enumerate(("edge", "link")):
        wide = links[(links.arm == "network") & (links.role == role)].pivot(index="seed", columns="test", values="value")[tests]
        assert len(wide) == 24
        mean, low, high = paired_stats(100*wide.to_numpy())
        ax.errorbar(np.arange(3) + (i - .5)*.24, mean, yerr=[mean - low, high - mean], fmt="o", color=NEURAL, ms=3,
                    mfc=NEURAL if role == "edge" else "white", mec=NEURAL, mew=.7, lw=.7, capsize=1.5, zorder=3)
    ax.set(xlim=(-.5, 2.5), xticks=range(3), xticklabels=["None", "Level", "Size"], ylim=(0, 6), yticks=[0, 3, 6])
    ax.tick_params(axis="x", labelsize=5)
    ax.text(-.42, 5.3, "Edge", fontsize=5, color=NEURAL)
    ax.text(2.42, .3, "Link", fontsize=5, color=NEURAL, ha="right")

    ax = panel(c, 3, "A steeper B gradient\nspares cells", 4, "B gradient at death (× real)", "Cells, 193–256 h")
    kit.paired(ax, pairs(table, ["gradB_x0.5_death", "native", "gradB_x2_death"], "late_cells"), ["0.5", "1", "2"])
    ax.set(ylim=(0, 136), yticks=[0, 64, 128])

    ax = panel(c, 4, "Without the turn\nthe colony is rounder", 5, "Turn read at death", "Long / short axis")
    kit.paired(ax, pairs(table, ["native", "noturn_death"], "late_aspect"), ["Real", "Removed"])
    ax.set(ylim=(1, 3.2), yticks=[1, 2, 3])

    ax = panel(c, 5, "Without alignment\ndivision falls", 6, "Alignment at division", "Births per hour")
    kit.paired(ax, pairs(table, ["native", "noalign_birth"], "births_160"), ["Real", "Removed"])
    ax.set(ylim=(0, 2.6), yticks=[0, 1, 2])

    ax = panel(c, 6, CUT7["heading"], 7, "B at division (× real)", CUT7["ylabel"])
    kit.paired(ax, pairs(table, ["levelB_x0.5_birth", "native", "levelB_x2_birth"], CUT7["metric"]), ["0.5", "1", "2"])
    ax.set(ylim=CUT7["ylim"], yticks=CUT7["yticks"])

    page.key(kit.LEFT, KEY, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                             ("line", "symbolic", "Symbolic rule")])
    page.legend((
        "B: reach is the distance over which a ligand falls e-fold, in cell diameters. Wedges widen toward higher concentration. "
        "The turn is drawn as it appears in the rollouts. Not drawn: the symbolic rule also raises death with the B level, where "
        "the neural policy lowers it, and gates death by the imbalance of contacts, which the neural policy reads weakly. "
        "In both policies a steep D gradient raises death, and a D gradient along the B gradient lowers division.\n"
        "C–I: mean hourly probability over 6,000 recorded states of living cells (neural tissue, 128–255 h, 12 worlds) with one "
        "sensed input replaced, in simulator units. A gradient size is rescaled together with every product that contains it. "
        "C, G: the neural response keeps rising where the symbolic one levels off near 3% (C) and 5% (G) per hour. F: B gradient size set to 4 "
        "(dark) or 16 (light). G, H: the B gradient is rotated about the cell. The turn is its angle from the A gradient, "
        "positive clockwise as seen in the rollouts. −180° and 180° are the same direction, opposite to the A gradient. "
        "H, I: a proposal takes effect once 21 h have passed since the cell last divided and a slot is free. The constants of the "
        "symbolic division decision were fitted to the neural one on recorded and perturbed states (text).\n"
        "J, K, M–P: 12 matched worlds, the named input changed only at the named decision from hour 0. Grey lines join a world, "
        "bars are 95% intervals. N: turn removed by reflecting the B gradient wherever it lies clockwise of the A gradient. "
        "O: alignment removed by reflecting it wherever the two gradients make an acute angle. Births are per hour over 160–255 h. "
        "P: the hour at which the colony first holds 127 cells.\n"
        "L: neural policy only, evaluated on recorded states of links (cells whose loss would split the tissue, open circles) and "
        "edge cells (filled) matched by hour, world and neighbor count, 24 worlds, after exchanging the A level or the A gradient size within each pair."),
        width=kit.RIGHT - kit.LEFT)


def second_sheet(page, data, table):
    # Q-T. Which cells die -----------------------------------------------------------------------
    w = WHICH
    page.band(*w["band"], "Which cells die keeps the rod in one piece and gives it its shape")
    conditions = ["late_sham_death", "late_shuffleLevelA_death", "late_shuffleA_death"]

    def shuffled(metric):
        out = {arm: 100*np.column_stack([data["shuffle"][arm][c][metric] for c in conditions]) for arm in ("neural", "symbolic")}
        assert all(v.shape == (24, 3) and np.isfinite(v).all() for v in out.values())
        return out

    def panel(i, heading, n, xlabel, ylabel, letter=True):
        if letter:                        # the two shuffle plots are one panel
            page.letter(w["x"][i] - 33, w["letters"])
        return page.axes(w["x"][i], w["top"], w["w"][i], w["h"], heading, n, w["foot"], xlabel, ylabel)

    labels = ["None", "Level", "Size"]
    ax = panel(0, "Shuffling A gradient\nsize kills more links", 3, "A reading shuffled", "Link deaths per hour (%)")
    kit.paired(ax, shuffled("link_deaths"), labels, lines=False)
    ax.set(ylim=SHUFFLE["deaths"][0], yticks=SHUFFLE["deaths"][1])
    ax = panel(1, "and fewer cells\nstay connected", 3, "A reading shuffled", "Cells in largest group (%)", letter=False)
    kit.paired(ax, shuffled("connected"), labels, lines=False)
    ax.set(ylim=SHUFFLE["connected"][0], yticks=SHUFFLE["connected"][1])
    ax = panel(2, "Deaths placed at random\nleave a round colony", None, "Who dies", "Long / short axis")
    yoked = data["yoked"]
    kit.paired(ax, {"neural": np.column_stack([yoked["native"]["late_aspect"], yoked["yoked_uniform"]["late_aspect"]])},
               ["Chosen", "Random"], arms=("neural",))
    ax.set(ylim=(.9, 2.8), yticks=[1, 2])
    ax = panel(3, "Death spreads\nfrom a wound", None, "Side of the colony", "Deaths per cell-hour (%)")
    wound = pd.read_csv(AUDIT/"resolution/102/wound_per_seed.csv")
    wound = wound[(wound.start == 118) & (wound.end == 128) & (wound.metric == "deaths")]
    assert len(wound) == 12
    kit.paired(ax, {"neural": 100*wound[["mirror", "wound"]].to_numpy()}, ["Intact", "Wounded"], arms=("neural",))
    ax.set(ylim=(0, 18), yticks=[0, 8, 16])
    ax = panel(4, "Added D prunes its sides\nand sets the axis", 1, "D added at 112 h", "Shape at 144 h")
    steer = pd.read_csv(AUDIT/"resolution/102/per_seed.csv")
    wide = steer[steer.arm.isin(["D_high_horizontal", "D_high_vertical"])].pivot(index="seed", columns="arm", values="ex144")
    assert len(wide) == 20
    kit.paired(ax, {"neural": wide[["D_high_horizontal", "D_high_vertical"]].to_numpy()}, ["Left,\nright", "Top,\nbottom"], arms=("neural",))
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    ax.set(ylim=(-1.1, 1.1), yticks=[-1, 0, 1], yticklabels=["Tall", "Round", "Wide"])

    # U-Z. The reduced model against the simulated tissues ---------------------------------------
    m = MODEL
    page.band(*m["band"], "What the rule predicts for the tissue, against the simulated policies")
    geometry, course, scan = data["geometry"], data["course"], data["scan"]

    page.letter(kit.LEFT, m["letters"][0])
    d = m["draw"]
    ax = page.drawing(d["x"], d["y"], d["w"], d["h"], d["zoom"], background=None)
    neighborhoods(ax, geometry["lattice"])
    page.enlarge(ax)
    page.text(d["x"] + d["w"]/2, 230, "Idealized neighborhoods", ha="center")

    def plot(row, i, heading, xlabel, ylabel, n=None):
        xs, ws = (m["x"], m["w"]) if row == 0 else (m["x2"], m["w2"])
        if (row, i) not in ((0, 0), (1, 1)):   # the neighborhoods and their readings are one panel, as are the two scans
            page.letter(xs[i] - 33, m["letters"][row])
        return page.axes(xs[i], m["top"][row], ws[i], m["h"], heading, n, m["foot"][row], xlabel, ylabel)

    ax = plot(0, 0, "Neighborhood sets\nthe A reading", "A level", "A gradient size", 3)
    marks = {name: [(geometry["lattice"][name]["level"], geometry["lattice"][name]["gradient"])]
             + [(geometry["classes"][arm][name]["level"][1], geometry["classes"][arm][name]["gradient"][1])
                for arm in ("neural", "symbolic")] for name in ROLE}
    for name, color in ROLE.items():
        ax.plot(*zip(*marks[name]), color=color, lw=.6, zorder=2)
    ax.plot(*zip(*[marks[name][0] for name in ROLE]), marker="D", ms=3.2, mfc="white", mec=kit.THEORY, mew=.8, ls="none", zorder=4)
    for i, arm in enumerate(("neural", "symbolic")):
        ax.plot(*zip(*[marks[name][i + 1] for name in ROLE]), **kit.POINTS[arm], zorder=3)
    for name, (x, y, ha) in {"End": (2.55, 3.95, "right"), "Edge": (4.15, 3.75, "left"), "Interior": (5.15, .55, "left"),
                             "Link": (2.55, .5, "right")}.items():
        ax.text(x, y, name, fontsize=5, color=ROLE[name], ha=ha, va="center")
    ax.set(xlim=(1.5, 6.5), xticks=[2, 4, 6], ylim=(-.15, 4.4), yticks=[0, 2, 4])

    ax = plot(0, 1, "Death falls with\nneighbor count", "Neighbors", "Death per hour (%)")
    degrees = np.arange(1, 7)
    ax.plot(degrees, [100*v[0] for v in geometry["classes"]["model"]["by_degree"][1:]], **kit.STYLE["theory"])
    for arm, shift in (("neural", -.1), ("symbolic", .1)):
        rows = np.array(geometry["classes"][arm]["by_degree"][1:])*100
        style = kit.POINTS[arm]
        ax.errorbar(degrees + shift, rows[:, 0], yerr=[rows[:, 0] - rows[:, 1], rows[:, 2] - rows[:, 0]], fmt=style["marker"],
                    color=style["color"], ms=style["ms"], mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6,
                    lw=.6, capsize=1.2, zorder=3)
    ax.set(xlim=(.5, 6.5), xticks=[1, 3, 5], ylim=(0, 10), yticks=[0, 5, 10])

    hours = np.array(course["hours"])
    for i, (key, heading, ylabel, limits, ticks) in enumerate((
            ("cells", "Growth, pruning\nand regrowth", "Living cells", (0, 136), [0, 64, 128]),
            ("aspect", "Elongation\nof the tissue", "Long / short axis", (.9, 2.6), [1, 2]))):
        ax = plot(0, 2 + i, heading, "Time (h)", ylabel)
        for arm in ("neural", "symbolic"):
            style = kit.STYLE[arm]
            ax.fill_between(hours, course[arm][key]["low"], course[arm][key]["high"], color=style["color"], alpha=.14, lw=0)
            ax.plot(hours, course[arm][key]["mean"], **style)
        ax.plot(hours, course["model"][key]["mean"], **kit.STYLE["theory"])
        ax.set(xlim=(0, 256), xticks=[0, 128, 256], ylim=limits, yticks=ticks)

    def gains(ax, name, metric, conditions):
        ax.plot(scan[name]["gain"], scan[name][metric], **kit.STYLE["theory"])
        values = pairs(table, [c for _, c in conditions], metric)
        for arm, shift in (("neural", -.012), ("symbolic", .012)):
            interval(ax, [x for x, _ in conditions], values[arm], arm, shift*(2 if name == "gradA" else 1))

    a_conditions = [(0., "gradA_x0_death"), (.5, "gradA_x0.5_death"), (1., "native"), (1.5, "gradA_x1.5_death"), (2., "gradA_x2_death")]
    d_conditions = [(.5, "D_x0.5_death"), (.75, "D_x0.75_death"), (.9, "D_x0.9_death"), (1., "native"), (1.1, "D_x1.1_death"),
                    (1.25, "D_x1.25_death")]
    ax = plot(1, 0, "Rod size against\nthe D reading", "D read at death (× real)", "Cells, 193–256 h", 1)
    gains(ax, "D", "late_cells", d_conditions)
    ax.set(xlim=(.45, 1.3), xticks=[.5, 1], xticklabels=["0.5", "1"], ylim=(0, 136), yticks=[0, 64, 128])
    ax = plot(1, 1, "Rod size against\nthe A gradient reading", "A gradient at death (× real)", "Cells, 193–256 h", 3)
    gains(ax, "gradA", "late_cells", a_conditions)
    ax.set(xlim=(-.1, 2.1), xticks=[0, 1, 2], ylim=(0, 136), yticks=[0, 64, 128])
    ax = plot(1, 2, "Deaths make\nthe axis", "Event, 112–160 h", "Change in anisotropy")
    budget = data["budget"]
    groups = {arm: np.column_stack([budget[key][k] for k in ("deaths", "motion", "births")])
              for arm, key in (("neural", "neural"), ("symbolic", "symbolic"), ("theory", "model"))}
    ax.axhline(0, color=kit.GREY, lw=.4, zorder=0)
    kit.paired(ax, groups, ["Deaths", "Motion", "Births"], arms=("neural", "symbolic", "theory"), width=.26, lines=False)
    ax.set(ylim=(-.25, 1.), yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"])

    page.key(kit.LEFT, KEY2, [("points", "neural", "Neural policy"), ("points", "symbolic", "Symbolic policy"),
                              ("line", "neural", "Neural, simulated"), ("line", "symbolic", "Symbolic, simulated"),
                              ("line", "theory", "Reduced model"), ("points", "theory", "Reduced model, single values")])
    s = data["summary"]
    lattice = geometry["lattice"]
    page.legend((
        "Q: 24 matched worlds. From hour 160 the death decision of each cell read the A level or the A gradient size of another living cell "
        "with the same number of neighbors. Links are cells whose loss would split the tissue. Means over 160–223 h and 95% intervals. "
        "R–T: neural policy. R: the tissue's own births and "
        "deaths replayed with the dying cells drawn at random at matched counts every hour, 20 worlds, 193–256 h. S: six cells "
        "removed on one side at hour 112, deaths 6–15 h later within 1.5 length units of the wound and of its mirror image, 12 worlds. "
        "T: D added on two opposite sides of the colony and removed from the other two at hour 112, 20 worlds. Shape is the "
        "difference of the horizontal and vertical variances of cell positions over their sum.\n"
        f"U: a cell reads the sum of its neighbors' A, which falls {geometry['kernel']['level'][0]/geometry['kernel']['level'][3]:.1f}-fold over one cell spacing. "
        "The level counts neighbors and the gradient is the vector sum of their pulls, which cancels across opposite sides. "
        "Diamonds, reduced model: lattice sums for the neighborhoods drawn at left. Points, medians of cells in the simulated tissues at "
        "160–255 h, classed by their neighbors (End, one or two. Edge, three or four on one side. Interior, five or six. Link, its "
        "loss splits the tissue). A line joins the three values of a class. Cancellation is partial in the irregular tissues.\n"
        "V–Z: the reduced model is a colony on a hexagonal lattice whose cells follow the symbolic rule in the simulated ligand fields, "
        "without mechanics. No parameter of the model is fitted to either tissue. The lattice spacing is the measured cell spacing at 128 cells. "
        "V: 160–255 h, 12 worlds, 95% intervals. W, X: 24 worlds, bands are 95% intervals. Y: the reading multiplied by the factor "
        "shown at the death decision from hour 0, 12 worlds per point.\n"
        f"W: the model colony and the symbolic tissue fill the world at {data['growth']['model']['full_hour']:.0f} and {data['growth']['symbolic']['full_hour']:.0f} h, "
        f"the neural tissue at {data['growth']['neural']['full_hour']:.0f} h. The model colony falls to {s['model']['trough']:.0f} cells "
        f"(neural {s['neural']['trough']:.0f}, symbolic {s['symbolic']['trough']:.0f}). It breaks into pieces "
        f"({100*s['model']['connected']:.0f}% of cells in the largest group, against "
        f"{100*s['neural']['connected']:.0f}% and {100*s['symbolic']['connected']:.0f}%), so its long axis is shorter (X). "
        "Z: change of the anisotropy of the cell positions along the axis present at 160 h, summed over the removal of dying cells, "
        "the motion of survivors and the addition of daughters, 24 worlds. Which direction the axis takes differs between worlds "
        "and is not predicted."), width=kit.RIGHT - kit.LEFT)


def build(number):
    data = read(kit.DATA/"102.json")
    table = worlds_table()
    first = kit.Page(number, CASE)
    first_sheet(first, data, table)
    second = kit.Page(number, CASE, continued=True)
    second.letters = first.letters
    second_sheet(second, data, table)
    return [first, second]
