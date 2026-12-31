# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Drawings of Figure 2: what ratio-control cells may sense and do (F) and the
naive and mutant-trained ratio circuits (M). Both are illustrations whose content is asserted
against the saved task configuration and the measured growth responses before anything is drawn.
Both draw a signal as a pool of dots, the tokens of the Figure 2 artwork.
"""
import json
import sys

import numpy as np
from matplotlib.patches import Arc, Circle, PathPatch
from matplotlib.path import Path as Curve

from biomarl.viz import task_diagram as diagram

import page
from page_layout import FOOT, HEAD, PANELS

sys.path[:0] = [str(page.MAIN / "figure2"), str(page.MAIN)]
import artwork as marks
import schematics as figure2
from fig1_cell_ligands.draw import notched_arrow

A_SIGNAL, B_SIGNAL = marks.ENTRY["A"], marks.ENTRY["B"]
TYPE = {"A": marks.BLUE, "B": marks.PINK}


def read_configuration():
    """Signals and actions of the two cell types in the trained ratio run of panels G-I."""
    sys.path.insert(0, str(page.SUPPLEMENT / "fig3_seed14_no_endocytosis"))
    from replay import checkpoint
    run, _ = checkpoint("clean")
    config = json.loads((run / "configs/experiment.json").read_text())
    for kind in "AB":
        cell = config["types"][kind]
        actions = cell["actions"]
        if cell["biochem"]["receptors"] != ["recA", "recB"]:
            raise ValueError(f"The drawing requires cell type {kind} to sense both signals")
        if actions["secreted_release_channels"] != [f"sec{kind}"]:
            raise ValueError(f"The drawing requires cell type {kind} to secrete only its own signal")
        if not (actions["proliferation"]["enabled"] and actions["death"]["enabled"]):
            raise ValueError(f"The drawing requires cell type {kind} to divide and die")
        if actions["velocity"] or actions["differentiate"] or actions["field_endocytosis_channels"]:
            raise ValueError(f"The drawing shows every action of cell type {kind}, and found another")
    return config


def dotted(ax, points):
    path = Curve(points, [Curve.MOVETO] + [Curve.CURVE4] * (len(points) - 1))
    ax.add_patch(PathPatch(path, fill=False, edgecolor="black", linewidth=.7, linestyle=(0, (1.4, 1.3))))


def underlined(ax, x, y, words):
    page.text(ax, x, y, words)
    ax.plot([x, x + page.width(ax, words)], [y + 2.1, y + 2.1], color="black", lw=.4)


# A released pool of one signal, as the dots of the Figure 2 drawings: (dx, dy, radius) about the
# pool's origin. The B pool mirrors the A pool.
POOL = [(-3.5, 0, 1.65), (1.1, -.4, 1.33), (3.8, 2.6, 1.65), (-.9, 3.6, 1.33), (-4.3, 4.9, 1.33)]


def pool(ax, x, y, kind, spots=POOL):
    """Tokens of the A signal, or mirrored tokens of the B signal, about x, y."""
    for dx, dy, radius in spots:
        marks.ligand(ax, x + (dx if kind == "A" else -dx), y + dy, radius, kind, zorder=3)


def configuration(art):
    """What each cell type senses and may do, in the form of the Figure 1 observation-action drawing,
    and the reward that scores it."""
    config = read_configuration()
    left, _, right, _ = PANELS["F"]  # The two row labels start at the left.
    reach, side = 12.2, 26.6  # From the middle to the pools, and to the outer two actions.
    cx = left + 24.2 + side
    names = HEAD["F"][0]   # Baseline of the two signal names.
    y0 = names + 5         # Origin of the two pools, whose tokens reach 6.2 below it.
    low = y0 + 7.7
    # What the cells sense: a pool of each signal, drawn as dots.
    underlined(art, left, y0 + 4.3, "Sense")
    for sign, kind, color in [(-1, "A", A_SIGNAL), (1, "B", B_SIGNAL)]:
        pool(art, cx + sign*reach, y0, kind)
        page.text(art, cx + sign*reach, names, f"{kind} signal", color=color, align="center")
    # Actions: which signal sets which action is what training has to find.
    row = y0 + 27  # Centers of the dots that end the dotted branches.
    spots = {"Divide": cx - side, "Secrete": cx, "Die": cx + side}
    for sign, sx in [(-1, spots["Divide"]), (1, spots["Die"])]:
        dotted(art, [(cx + sign*(reach + 6), low), (cx + sign*(reach + 11), low + 1.5), (sx, low + 9), (sx, row - 1.6)])
        art.add_patch(Circle((sx, row), 1.6, fc="black", ec="none"))
        page.text(art, sx - sign*5.2, row + .6, "?", align="center")
    art.plot([cx, cx], [low - 3, row - 7.6], color="black", lw=.7, ls=(0, (1.4, 1.3)))
    art.add_patch(Circle((cx, row - 6), 1.6, fc="black", ec="none"))
    page.text(art, cx + 4.6, row - 5.2, "?", align="center")
    underlined(art, left, row + 2.1, "Actions")
    words = row + 11
    for name, sx in spots.items():
        page.text(art, sx, words, name, style="italic", align="center")
    # The two cell types under the action they share. Each secretes into the pool of its own signal:
    # the arrow leaves the cell and passes between the names of the actions.
    cells, scale = words + 12.5, .74
    a, b = cx - 7.6, cx + 7.6
    figure2.cell(art, a, cells, "A", scale)
    figure2.cell(art, b, cells, "B", scale)
    for sign in (-1, 1):
        notched_arrow(art, (cx + sign*11.9, cells - 5), (cx + sign*reach, y0 + 9.2),
                      controls=[(cx + sign*16.4, row + 3), (cx + sign*reach, row - 12)], head=3.5, lw=.78)
    # Divide: an open loop left of the cells. Die: an arrow to the loss mark.
    lx, radius, end_angle = spots["Divide"], 5.6, 55
    art.add_patch(Arc((lx, cells), 2*radius, 2*radius, theta1=end_angle, theta2=318, color="black", linewidth=.9))
    angle = np.radians(end_angle)
    end = (lx + radius*np.cos(angle), cells + radius*np.sin(angle))
    notched_arrow(art, end, (end[0] + 3.2*np.sin(angle), end[1] - 3.2*np.cos(angle)), head=4.2, lw=.9)
    loss = spots["Die"] + 1
    diagram.dart(art, (b + 8.2, cells), (loss - 5.9, cells), head=4, color="black", lw=.9)
    diagram.loss(art, (loss, cells))
    # The reward takes the foot of the panel. It is wider than the drawing, so it ends at the right edge.
    figure2.ratio_reward(art, config, dx=right - .5 - 173.1, dy=FOOT["F"] - 276.55)


def own_signal_response(net, cell):
    """Growth rate against a cell's own signal, with the partner signal at its balanced level."""
    levels = np.linspace(0, 2, net.shape[0])
    middle, = np.flatnonzero(levels == 1)
    # Rows of a growth map are B-signal levels and columns are A-signal levels.
    return levels, net[middle, :] if cell == "A" else net[:, middle]


def assert_circuits(responses):
    """The links drawn in M, checked on the measured responses of the four learned actors."""
    for (condition, cell), net in responses.items():
        levels, own = own_signal_response(net, cell)
        middle, = np.flatnonzero(levels == 1)
        partner = net[:, middle] if cell == "A" else net[middle, :]
        blind = net[:, 0] if cell == "A" else net[0, :]  # Own signal read as zero, any partner level.
        # Both circuits: the partner's signal raises growth, and excess own signal lowers it.
        assert partner[-1] > .4 and partner[0] <= 0, (condition, cell, "partner signal must activate")
        assert own[-1] < -.1, (condition, cell, "excess own signal must inhibit")
        if condition == "clean":
            # Naive: growth is highest with no own signal, so a cell blind to it overgrows.
            assert np.argmax(own) == 0 and own[0] > .9 and blind[middle] > .9, (cell, "naive response")
        else:
            # Mutant-trained: no growth without own signal at any partner level, and a peak at a
            # low own-signal level. This is the added activating link.
            assert np.abs(blind).max() < .01 and own.max() > .7 and 0 < levels[np.argmax(own)] < 1, (
                cell, "mutant-trained response")


def spark(ax, x, y, levels, values, color, *, width=21, height=13):
    """A measured response at icon size: growth rate against own signal, on thin axes at x, y."""
    lo, hi = -.5, 1.
    ys = y + height * (hi - np.clip(values, lo, hi)) / (hi - lo)
    zero = y + height * hi / (hi - lo)
    ax.plot([x, x + width], [zero, zero], color="#9aa0a4", lw=.35, ls=(0, (1.2, 1.2)))
    ax.plot([x, x, x + width], [y - 1, y + height, y + height], color="black", lw=.45,
            solid_joinstyle="miter", solid_capstyle="butt")
    ax.plot(x + width * levels / levels[-1], ys, color=color, lw=.95, solid_capstyle="round")


def link(ax, points, color, *, bar=False, half=3.1, lw=.8):
    """A regulatory link in its ligand's color: a notched head activates, a flat bar inhibits.
    `half` is half the length of the bar."""
    points = [tuple(p) for p in points]
    (x0, y0), (x1, y1) = points[-2:]
    if bar:
        marks.line(ax, points, color, lw=lw)
        across = (0, half) if abs(x1 - x0) > abs(y1 - y0) else (half, 0)
        marks.line(ax, [(x1 - across[0], y1 - across[1]), (x1 + across[0], y1 + across[1])], color, lw=lw)
    else:
        length = np.hypot(x1 - x0, y1 - y0)
        back = (x1 - (x1 - x0) * 3.2 / length, y1 - (y1 - y0) * 3.2 / length)
        marks.line(ax, [*points[:-1], back], color, lw=lw)
        diagram.dart(ax, back, (x1, y1), color=color, head=4.2, lw=lw)


# The tokens of a signal's pool in M, as (dx, dy, radius) from the middle of the A pool. The B pool is
# the A pool turned half a turn. Each link starts on its own token, and secretion arrives at the outer one.
TOKEN = {"secreted": (-6.8, -1.1, 1.65), "inhibits": (-5.2, 3., 1.33), "filler": (-1.8, -1.8, 1.33),
         "activates": (-1.6, 2.7, 1.33), "partner": (3.4, -1.1, 1.5)}
REACH, DROP, SCALE = 40, 16, 1.05     # Middle of a circuit to the cell centers and to the pools, and cell size.
HALF = REACH + 9.6                    # From the middle of a circuit to the outer ink of a cell.
RESPONSE = (36, 17)                   # Size of the measured response under each circuit.


def circuit(art, cx, top, color, responses, condition):
    """One ratio circuit: the two cell types side by side, the A signal above them and the B signal
    below. Turned half a turn, the drawing exchanges the two types, so no link crosses another."""
    robust = condition == "ab-ko"
    cy = top + 23.8  # Cell centers.
    half_w, half_h = 8.6*SCALE, 7.7*SCALE
    for turn, kind, partner, signal in [(1, "A", "B", A_SIGNAL), (-1, "B", "A", B_SIGNAL)]:
        def at(dx, dy):
            """A point of the A half of the circuit, or the matching point of the B half."""
            return (cx + turn*dx, cy + turn*dy)

        def token(name):
            dx, dy, _ = TOKEN[name]
            return dx, dy - DROP

        inner = half_w - REACH  # The edge of the cell that faces its partner.
        # The signal activates the partner cell type.
        px, py = token("partner")
        link(art, [at(px, py), at(REACH, py), at(REACH, -half_h - 1.6)], signal)
        # It inhibits the type that secretes it.
        ix, iy = token("inhibits")
        link(art, [at(ix, iy), at(ix, -4.9), at(inner + 2.7, -4.9)], signal, bar=True, half=2.6)
        if robust:
            # Mutant-trained only: the same signal is also required for growth.
            kx, ky = token("activates")
            link(art, [at(kx, ky), at(kx, .9), at(inner + 1.4, .9)], signal)
        # Each cell type secretes into the pool of its own signal. The arrow stops short of the token.
        ox, oy = token("secreted")
        marks.line(art, [at(-REACH, -half_h - 1), at(-REACH, oy), at(-REACH + 4, oy)], "black", lw=marks.GLYPH_STROKE)
        diagram.dart(art, at(-REACH + 3.5, oy), at(ox - TOKEN["secreted"][2] - 1.6, oy), head=4.6,
                     lw=marks.GLYPH_STROKE, color="black")
        for name, (_, _, radius) in TOKEN.items():
            marks.ligand(art, *at(*token(name)), radius, kind, zorder=3)
        figure2.cell(art, cx - turn*REACH, cy, kind, SCALE)
        page.text(art, cx - turn*(REACH + 6.4), cy + half_h + 5.6, kind, color=TYPE[kind], align="center")
        # Each signal is named under its link to the partner, inside the loop.
        page.text(art, cx + turn*17, cy - 9 if kind == "A" else cy + 13.3, f"{kind} signal", color=signal, align="center")
    # Under the links, the measured response they give type A to its own signal.
    levels, own = own_signal_response(responses[condition, "A"], "A")
    width, height = RESPONSE
    sx, sy = cx - width/2, cy + DROP + 7.6
    spark(art, sx, sy, levels, own, color, width=width, height=height)
    page.text(art, cx, sy + height + 6.8, "Own signal", align="center")
    page.text(art, sx - 2.4, sy + height/2 + 2.1, "Growth", align="right")


def circuits(art, responses):
    """Two columns, each a title, a circuit, the growth response of that circuit and what it says."""
    assert_circuits(responses)
    left, _, right, _ = PANELS["M"]
    for cx, condition, title, color, caption in [
        (left + HALF, "clean", "Naive circuit", marks.NAIVE, "Own signal inhibits growth"),
        (right - HALF - .6, "ab-ko", "Mutant-trained circuit", marks.MUTANT, "Own signal is also required for growth"),
    ]:
        page.text(art, cx, HEAD["M"][0], title, color=color, align="center")
        circuit(art, cx, HEAD["M"][0], color, responses, condition)
        page.text(art, cx, FOOT["M"], caption, align="center")
