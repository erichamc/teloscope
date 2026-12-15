# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Signal relay: the complete cell rule, evidence for each interaction, and the front it predicts.

The symbolic policy is the revised relay rule, refinements/aligned_signal_relay.py (record in aligned_signal_relay.md).

Data: pages/data/110.json and 110_worlds.csv, written by pages/analysis/model_signal_relay.py from replays made with
pages/tools/sim.py and pages/analysis/study_signal_relay.py. The neural arm goes to <raw>, the symbolic arm and the
probe to <raw>/aligned, with <raw> = analysis_outputs/survey_mechanism_pages/110 in the BioMARL checkout.

    python pages/tools/sim.py 110 --study pages/analysis/study_signal_relay.py --probe --out <raw>/aligned
    python pages/tools/sim.py 110 --study pages/analysis/study_signal_relay.py --arm neural \
        --conditions native no_cue no_arrival no_return outlet_no_return early quiet early+mute6 early+mute8 \
        --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 110 --study pages/analysis/study_signal_relay.py --arm neural \
        --conditions early+x0.1 early+x0.15 early+x0.2 early+x0.25 early+x0.3 early+x0.4 early+x0.5 \
        early+x0.7 early+x1.5 early+x2 early+x3 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 110 --study pages/analysis/study_signal_relay.py --arm neural \
        --conditions cue1 cue2 cue4 cue6 cue18 cue24 cue36 --seeds $(seq 67201 67212) --out <raw>
    (the same three commands with --arm symbolic --out <raw>/aligned)
    python pages/tools/sim.py 110 --study pages/analysis/study_signal_relay.py --arm neural \
        --conditions only_A early+only_A quiet+only_A early+level_A early+only_A+x0.15 early+only_A+x0.2 \
        early+only_A+x0.4 early+only_A+x0.7 early+only_A+x2 early+only_A+mute6 --seeds $(seq 67201 67212) --out <raw>
    python pages/tools/sim.py 110 --study pages/analysis/study_signal_relay.py --arm neural \
        --conditions level_export no_return+level_export outlet_no_return+level_export only_A+no_return \
        early+level_export early+level_store --seeds $(seq 67201 67212) --out <raw>
    python pages/analysis/model_signal_relay.py
"""
from matplotlib.lines import Line2D
import numpy as np

import mechanism_grid as g
from common import MUTED, NEURAL, paired_stats, read
from pages import kit

CASE = "110"
# Interactions numbered in the drawing and in the evidence panels.
INTERACTIONS = {
    1: "The inlet cue opens A export in the first row",
    2: "More A behind a cell than ahead of it opens its A export",
    3: "A from the row ahead offsets the A behind a cell and closes its A export",
    4: "At the outlet wall a cell's own A collects on the far side and closes its export",
}

# Layout table (page points, y down) ---------------------------------------------------------
FILM = dict(letter=(kit.LEFT, 70), top=60)
RULE = dict(letter=(kit.LEFT, 232), x=63, y=238, w=468, h=127.4, zoom=1.3)
EVIDENCE = dict(letters=390, band=(394, 112), top=434, h=48, foot=500.5, w=52,
                x=[63, 151, 239, 327, 415, 503])
DYNAMICS = dict(letters=526, band=(530, 118), top=570, h=54, foot=642.5, w=[46, 56, 56, 56, 56],
                x=[63, 175, 276, 379, 482])
KEY, NOTES = 668, 684
# The row model run with the neural policy's own responses (a helper style, not in the kit).
PROBED = dict(color=NEURAL, lw=1., ls=(0, (1, 1.4)))


def numeral(ax, x, y, n):
    ax.text(x, y, str(n), fontsize=4.6, ha="center", va="center", color=g.INK, zorder=7,
            bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=g.INK, lw=.4))


def rule(ax):
    """Four scenes along the sheet, inlet at the left: the cue, the pulse arriving, the row ahead firing, the wall."""
    y, top = 64, 28                               # cell centers, and the tip of each export arrow

    def exporter(x, name=None):
        g.cell(ax, x, y, 6, lw=.9)
        g.arrow(ax, (x, y - 7.2), (x, top)); g.verb(ax, x, top - 5.5, "Export A")
        if name:
            g.words(ax, x, y + 10.5, name, color=g.MUTED)

    def neighbor(x, name, side=0):
        """A neighboring row. side = +1 or -1 puts its released A toward the receiver on that side."""
        g.cell(ax, x, y, 5, lw=.6)
        g.words(ax, x, y + 13.2, name, color=g.MUTED)
        if side:
            g.arrow(ax, (x + side*3.6, y - 4.6), (x + side*9.6, y - 16.6), lw=.6)
            g.halo(ax, x + side*14, y - 24.5, 7, "A")
            g.cloud(ax, x + side*14, y - 24.5, "A", label="left" if side > 0 else "right")

    # 1. The first row reads the cue.
    g.words(ax, 40, 7, "First row", color=g.MUTED)
    exporter(44)
    g.words(ax, 19, 45, "Inlet\ncue", color=g.CUE)
    g.arrow(ax, (27.5, 45), (41.4, 45), g.CUE); numeral(ax, 34, 38.5, 1)
    g.words(ax, 40, 88.6, "The cue opens export", size=g.CAPTION)

    # 2. The pulse arrives: the row behind releases A, the row ahead is silent.
    g.words(ax, 131, 7, "Pulse arrives", color=g.MUTED)
    neighbor(99, "Row behind\n(inlet side)", +1); exporter(131, "Receiver"); neighbor(163, "Row ahead\n(outlet side)")
    g.arrow(ax, (120.6, 40), (128.4, 41), g.COLOR["A"]); numeral(ax, 124, 31.5, 2)
    g.words(ax, 131, 88.6, "More A behind: export opens", size=g.CAPTION)

    g.arrow(ax, (178, 45), (192, 45), dashed=True, lw=.6); g.words(ax, 185, 36.5, "same cells,\nlater", color=g.MUTED)

    # 3. The row ahead has fired too: its A offsets the A from behind.
    g.words(ax, 239, 7, "Row ahead has fired", color=g.MUTED)
    neighbor(207, "Row behind\n(inlet side)", +1); exporter(239, "Receiver"); neighbor(271, "Row ahead\n(outlet side)", -1)
    g.arrow(ax, (228.6, 41.5), (236.4, 48.5), g.COLOR["A"])
    g.bar(ax, (249.4, 38.6), (242.1, 37.6), g.COLOR["A"]); numeral(ax, 246, 30, 3)
    g.words(ax, 239, 88.6, "A ahead offsets A behind: export closes", size=g.CAPTION)

    # 4. The last row: its own A cannot pass the wall and collects on the far side of the cell.
    g.words(ax, 324, 7, "Last row", color=g.MUTED)
    exporter(312)
    g.line(ax, [345, 345], [16, 80], color=g.MUTED, lw=1.4); g.words(ax, 352, 45, "Wall", color=g.MUTED, rotation=90)
    g.arrow(ax, (316.2, y - 5.2), (323.2, y - 16.6), lw=.6)
    g.halo(ax, 329.5, y - 24.5, 7, "A"); g.cloud(ax, 329.5, y - 24.5, "A", label=None)
    g.words(ax, 331.5, y - 36, "Own A")
    # The bar ends at the export arrow with the least clearance the drawing check allows (2.6 pt).
    g.bar(ax, (322.8, 40), (314.7, 41), g.COLOR["A"]); numeral(ax, 319, 31.5, 4)
    g.words(ax, 322, 91.5, "Own A, held by the wall,\ncloses the cell's export", size=g.CAPTION)


def key_line(page, x, y, entries):
    """One line of swatches and words, as kit.Page.key, for styles given explicitly."""
    for kind, style, words in entries:
        xs = [page.fx(x + 6)] if kind == "points" else [page.fx(x), page.fx(x + 12)]
        page.fig.add_artist(Line2D(xs, [page.fy(y - 2)]*len(xs), transform=page.fig.transFigure, **style))
        label = page.text(x + 15, y, words, color=style["color"])
        page.fig.canvas.draw()
        x += 15 + label.get_window_extent().width*72/page.fig.dpi + 10
    return x


def build(number):
    data = read(kit.DATA/"110.json")
    worlds, dose, front, scan, quiet, mute = (data[k] for k in ("worlds", "dose", "front", "scan", "quiet", "mute"))
    page = kit.Page(number, CASE)

    # A. Rollouts -----------------------------------------------------------------------------
    page.letter(*FILM["letter"])
    page.filmstrip(FILM["top"])
    page.text(kit.LEFT, 90, "Task", weight="bold")
    page.note(kit.LEFT, 99, "Only the first row reads\nthe cue, two 12 h pulses\nat random times. The\nlast row must answer\neach with a pulse of A,\nas soon as it can, and\nstay quiet otherwise.", color=kit.INK)
    page.note(kit.LEFT, 158, "Red field, the cue at\nthe inlet (top). Blue\nfield, released A. About\nsix rows release at a\ntime: each releases\nfor 13 h and the front\nmoves a row every 2\nto 2.5 h.")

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

    def pairs(key, intact, cut):
        return {arm: np.column_stack([worlds[f"{arm}/{intact}"][key], worlds[f"{arm}/{cut}"][key]])
                for arm in ("neural", "symbolic")}

    def sides(ax):
        ax.axvline(0, color=kit.GREY, lw=.4, zorder=0)
        ax.text(-.19, .2, "more A\nbehind", fontsize=5, color=MUTED, ha="left", va="center")
        ax.text(.2, .78, "more A\nahead", fontsize=5, color=MUTED, ha="right", va="center")
        ax.set(xlim=(-.2, .2), ylim=(-.04, 1.04), yticks=[0, 1])
        ax.set_xticks([-.2, 0, .2], ["\u22120.2", "0", "0.2"])

    ax = panel(0, "The cue opens\nthe first row", 1, "Inlet cue", "First-row release (A/h)")
    kit.paired(ax, pairs("inlet", "native", "no_cue"), ["Sensed", "Hidden"])
    ax.set(ylim=(0, .8)); ax.set_yticks([0, .4, .8], ["0", "0.4", "0.8"])

    ax = panel(1, "A from behind opens\na resting cell", 2, "A slope (ahead \u2212 behind)", "A export rate")
    kit.response(ax, dose["slope"], {"symbolic": dose["symbolic_resting"]["export"], "neural": dose["neural_resting"]["export"]})
    sides(ax)

    ax = panel(2, "Hiding it stops\nthe relay", 2, "A from behind", "Last-row release (A/h)")
    kit.paired(ax, pairs("on", "native", "no_arrival"), ["Sensed", "Hidden"])
    ax.set(ylim=(0, .6)); ax.set_yticks([0, .3, .6], ["0", "0.3", "0.6"])

    def pulses(ax, left, right, labels):
        """Pulse length per world in two situations, with the row model's values as dotted marks."""
        kit.paired(ax, {arm: np.column_stack([mute[arm][left], mute[arm][right]]) for arm in ("neural", "symbolic")}, labels)
        for name, style in (("model_rule", kit.STYLE["theory"]), ("model_probed", PROBED)):
            side = .2 if name == "model_rule" else -.46        # beside the policy that the model stands for
            for i, key in enumerate((left, right)):
                ax.plot([i + side, i + side + .26], [mute[name][key]]*2, **style, zorder=2)
        ax.set(ylim=(0, 45), yticks=[0, 20, 40])

    ax = panel(3, "Silencing the rows ahead\nprolongs the pulse", 3, "Rows ahead", "Pulse at row 5 (h)")
    pulses(ax, "intact", "silenced", ["Release", "Silent"])

    ax = panel(4, "A from ahead closes a\ncell that has released", 3, "A slope (ahead \u2212 behind)", "A export rate")
    kit.response(ax, dose["slope"], {"symbolic": dose["symbolic_releasing"]["export"], "neural": dose["neural_releasing"]["export"]})
    sides(ax)

    ax = panel(5, "With no row ahead, the\nwall ends the pulse", 4, "Ahead of the row", "Pulse (h)")
    pulses(ax, "silenced", "last", ["Silent rows", "Wall"])

    # I-M. From the rule to the front -----------------------------------------------------------
    d = DYNAMICS
    page.band(*d["band"], "What the rule predicts for the sheet, against the simulated policies")

    def plot(i, heading, xlabel, ylabel):
        page.letter(d["x"][i] - 30, d["letters"])
        return page.axes(d["x"][i], d["top"], d["w"][i], d["h"], heading, None, d["foot"], xlabel, ylabel)

    medium = data["medium"]
    ax = plot(0, "A slope after a row\nswitches on (computed)", "Hours since switch-on", "A slope sensed")
    hours = np.r_[0, medium["lags"][:12]]
    # Negative slopes, as in D and G: the releasing row lies behind the rows that sense it.
    for name, values, dash, height in (("next row", medium["behind"], "-", -.66), ("row after next", medium["two_behind"], (0, (1, 1.4)), .0)):
        ax.plot(hours, np.r_[0, -medium["plateau"]*np.cumsum(values[:12])], color=g.COLOR["A"], lw=.9, ls=dash)
        ax.text(12.5, height, name, color=g.COLOR["A"], fontsize=5, va="center", clip_on=False)
    ax.axhline(-medium["threshold"], color=kit.GREY, lw=.4, zorder=0)
    ax.text(12.5, -.3, "export\nhalf open", color=MUTED, fontsize=5, va="center", clip_on=False)
    ax.plot([12.15, 13.6], [-medium["threshold"] - .01, -.21], color=kit.GREY, lw=.4, clip_on=False)
    ax.set(xlim=(0, 12), xticks=[0, 6, 12], ylim=(-.8, 0)); ax.set_yticks([-.8, -.4, 0], ["\u22120.8", "\u22120.4", "0"])

    rows = np.arange(1, 11)
    ax = plot(1, "A 12 h cue starts a front\nthat crosses the sheet", "Row from the inlet", "Arrival (h after cue on)")
    ax.plot(rows, front["model_rule"]["arrival"], **kit.STYLE["theory"])
    ax.plot(rows, front["model_probed"]["arrival"], **PROBED)
    ax.plot(rows, front["symbolic"]["arrival"][1], **kit.POINTS["symbolic"])
    ax.plot(rows, front["neural"]["arrival"][1], **kit.POINTS["neural"])
    ax.set(xlim=(.5, 10.5), xticks=[1, 5, 10], ylim=(-1, 25), yticks=[0, 10, 20])

    ax = plot(2, "A weaker slope reading\nslows the front, then stops it", "Slope reading (× native)", "Delay per row (h)")
    fine = np.array(scan["fine"])
    ax.plot(fine, np.array(scan["model_rule"]["delay"], float), **kit.STYLE["theory"])
    ax.plot(fine, np.array(scan["model_probed"]["delay"], float), **PROBED)
    for arm in ("symbolic", "neural"):
        delays = np.array(scan[arm]["delay"], float)                    # factors x worlds
        reached = np.median(scan[arm]["rows_reached"], axis=1)
        alive = reached >= 5
        style = kit.POINTS[arm]
        ax.plot(np.array(scan["factors"])[alive], np.nanmedian(delays[alive], axis=1), **style)
        ax.scatter(np.array(scan["factors"])[~alive], np.full((~alive).sum(), 7.55 if arm == "neural" else 7.05), marker="x", s=2.6**2,
                   linewidths=.7, color=style["color"], clip_on=False)
    ax.set(xscale="log", xlim=(.085, 3.6), ylim=(1, 7.8), yticks=[2, 4, 6])
    ax.set_xticks([.1, .3, 1, 3], ["0.1", "0.3", "1", "3"])
    ax.minorticks_off()

    ax = plot(3, "Pulse length does not\nfollow cue length", "Cue length (h)", "Pulse at row 5 (h)")
    lengths = data["lengths"]
    cue_hours = np.array(lengths["lengths"])
    ax.plot([0, 36], [0, 36], color=kit.GREY, lw=.4, zorder=0)
    ax.text(21, 31, "as long as\nthe cue", fontsize=5, color=MUTED, ha="right", va="center")
    ax.plot(cue_hours, lengths["model_rule"]["fifth"], **kit.STYLE["theory"])
    ax.plot(cue_hours, lengths["model_probed"]["fifth"], **PROBED)
    for arm in ("symbolic", "neural"):
        ax.plot(cue_hours, np.nanmedian(np.array(lengths[arm]["fifth"], float), axis=1), **kit.POINTS[arm])
    ax.set(xlim=(0, 38), xticks=[0, 12, 24, 36], ylim=(0, 38), yticks=[0, 12, 24, 36])

    ax = plot(4, "With no cue the symbolic\nsheet stays silent", "Row from the inlet", "Mean release (A/h)")
    ax.plot(rows, quiet["model_rule"]["by_row"], **kit.STYLE["theory"])
    ax.plot(rows, quiet["model_probed"]["by_row"], **PROBED)
    for arm in ("symbolic", "neural"):
        mean, low, high = paired_stats(np.array(quiet[arm]["by_row"]))
        style = kit.POINTS[arm]
        ax.errorbar(rows, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"], ms=style["ms"],
                    mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.6, lw=.6, capsize=0)
    ax.set(xlim=(.5, 10.5), xticks=[1, 5, 10], ylim=(-.006, .15)); ax.set_yticks([0, .05, .1, .15], ["0", "0.05", "0.1", "0.15"])

    # Key and measurement notes -----------------------------------------------------------------
    key_line(page, kit.LEFT, KEY, [
        ("points", kit.POINTS["neural"], "Neural policy"), ("points", kit.POINTS["symbolic"], "Symbolic policy"),
        ("line", kit.STYLE["symbolic"], "Symbolic rule (D, G)"),
        ("line", kit.STYLE["theory"], "Row model, symbolic rule"), ("line", PROBED, "Row model, neural responses")])
    score = {f"{arm}/{c}": np.mean(worlds[f"{arm}/{c}"]["score"]) for arm in ("neural", "symbolic") for c in ("native", "no_cue")}
    held = np.mean(quiet["neural_held"]["by_row"])
    positive = data["positive"]
    fronts = np.mean(quiet["neural"]["fronts"])
    page.legend((
        "A/h, amount of A per cell per hour. A slope, change of the A level per row spacing toward the outlet: negative when there is more A behind the cell. Export is the rate at which a cell empties its A store, and release is the amount that leaves. "
        "A: the four brighter cells are extra cells that the task places between rows. B: the dashed arrow joins two states of the same three cells. The gate is closed when A is equal on both sides and half open when the A slope is \u22120.05. The same gate sets A synthesis (0.32 per hour closed, 1 open), so a closed cell keeps a store. "
        f"D, G: mean export over recorded cell states with the A slope replaced, in resting cells (A level below 0.5, {dose['states']['resting']:,} states) and in "
        f"cells that have released (A level above 2, {dose['states']['releasing']:,} states). Grey line, zero slope. D: the two constants of the rule's gate were fitted to these neural points. "
        "G: the rule ignores the A level and is closed at zero slope. A neural cell that has released stays partly open until the slope turns positive. "
        "C, E: 12 matched worlds with the task's random schedule of two cues, grey lines join a world, bars are 95% intervals. The input named on the x axis is hidden "
        "from A synthesis, store decay and export. E: release of the last row during its answer window, the cue hours moved later by that world's relay delay. "
        "F, H: hours for which a row releases at least 0.3 A/h after one 12 h cue, 12 worlds. F: row 5 in the intact sheet, and with the export of rows 6 to 10 set to zero. "
        "H: row 5 with rows 6 to 10 silent, so that nothing releases ahead of it and there is no wall, against the last row of the intact sheet, which has the wall ahead. The dotted stubs beside the points are predictions of the row model described under J\u2013M: black with the symbolic rule, blue with the neural responses.\n"
        "I: slope sensed by the next row and by the row after it once a row releases at its plateau, from diffusion, decay and the grid stencils of the simulator. "
        "J\u2013M: the row model is ten rows that follow the cell rule and read each other through that slope. Black, the symbolic rule, nothing fitted to a tissue. "
        "Blue dotted (row model, neural responses), the same ten rows with the rule's three rates replaced by the neural policy's export, synthesis and store decay as measured on single cells. "
        "J\u2013L: one cue from hour 2, lasting 12 h (J, K) or the length shown (L). Medians of 12 worlds (the symbolic sheet is identical in all). "
        "K: the sensed slope is multiplied by the factor shown. Delay from row 2 to row 5. Crosses, the front died before row 5. "
        "L: hours for which row 5 releases at least 0.3 A/h. Grey line, a pulse as long as the cue. The task only gives 12 h cues. "
        f"M: no cue for 96 h, mean and 95% interval. The neural sheet releases a little in its far rows and starts {fronts:.1f} fronts per world on average. "
        f"That release is not part of the relay rule: it falls to {held:.2f} A/h in every row, with no front, when inputs other than A are held at their means. "
        "Not in the rule: positive slopes and the A level. Hiding positive slopes from the neural policy raises last-row release between pulses by "
        f"{positive['neural']['mean']:.2f} A/h ({positive['neural_outlet']['mean']:.2f} when hidden in the last row only), and by {positive['symbolic']['mean']:.2f} in the rule. "
        f"The neural rise is {positive['neural_level_hidden']['mean']:.2f} when the A level is hidden from export and {abs(positive['neural_held']['mean']):.2f} when inputs other than A are held, "
        "so it acts on release that the other ligands drive. "
        f"Task score (0 to 1) with the cue sensed and hidden: symbolic {score['symbolic/native']:.2f} and {score['symbolic/no_cue']:.2f}, "
        f"neural {score['neural/native']:.2f} and {score['neural/no_cue']:.2f}. The neural fronts that start without a cue score when they happen to line up with it. "
        f"The row model scores {np.mean(worlds['neural/model_rule']['score']):.2f} with the rule and {np.mean(worlds['neural/model_probed']['score']):.2f} with neural responses on the same schedules."),
        width=kit.RIGHT - kit.LEFT)
    return page
