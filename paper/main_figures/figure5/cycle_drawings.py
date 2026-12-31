# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Drawings of Figure 5, the synthetic and natural cycles.

The circuit in the stack and on the right is the naive ratio circuit of Figure 2M. The two designs on the left
solve one problem, a balance of two cell types, with different wiring. They are schematic, as are
all the curves.
"""
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

import page
from cycle_layout import (BOX, CAPTION, CARD, DESIGN, DOWN, FORK, FORK_NAME, GROUPS, MIDDLE, MORE, PLACES, PLOT,
                          RETURN, RETURN_NAME, RETURN_WORDS, SMALL, STACK, VARIANTS)

sys.path.append(str(page.MAIN / "figure2"))
import artwork as marks

d = page.task_diagram
FRAME, FLOW = "#9aa9ad", "#87949b"          # Card edges, and the arrows between the steps, as in Figure 1.
FILL = d.CELL_FILLS
SIGNAL = marks.ENTRY
TOKEN = {"A": marks.GREEN, "B": marks.RED}   # Without the hairline edge of Figure 2, so that all lines are alike.
LINE = .8                                   # Every line of the figure, in printer's points.
CUT = "#e0141e"                             # The cross of a perturbation.


# Marks ---------------------------------------------------------------------------------------------------------

THREE = ((-2.4, 1.1), (2.4, 1.1), (0, -2.3))    # Middles of the three tokens of a signal.


def cell(ax, x, y, kind, r):
    ax.add_patch(Circle((x, y), r, fc=FILL[kind], ec=d.INK, lw=LINE, zorder=3))


def card(ax, x, y, w, h, z=1.):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=FRAME, lw=LINE, zorder=z))


def pointed(ax, points, color, head=3.4):
    """A line along its corners to a notched head. The head gives the point where its shaft ends, so no seam shows."""
    end = d.dart_head(ax, points[-1], points[-2], head=head, color=color)
    marks.line(ax, [*points[:-1], end], color, lw=LINE, zorder=2)


def flow(ax, *points):
    """From one step to the next, straight or with right-angle corners."""
    pointed(ax, points, FLOW, head=4.4)


def link(ax, points, color, *, bar=False, head=3.4, half=2.4):
    """A regulatory link in the color of its signal: a notched head activates, a flat bar inhibits."""
    if not bar:
        return pointed(ax, points, color, head)
    marks.line(ax, points, color, lw=LINE, zorder=2)
    (x0, _), (x, y) = points[-2:]
    across = (half, 0) if x == x0 else (0, half)
    marks.line(ax, [(x - across[0], y - across[1]), (x + across[0], y + across[1])], color, lw=LINE, zorder=2)


def circuit(ax, x, y, s, cut=None, feedback=False):
    """The naive ratio circuit of Figure 2M about x, y. Each cell type releases a signal that inhibits its own growth
    and activates that of the other type. Turned half a turn, the drawing exchanges the types.

    `cut` names a link of the A signal that is broken: "own", to the cells that release it, or "other".
    `feedback` draws a related design from the same cells and signals: type A activates B, and B inhibits A.
    """
    t = 1 if s > .6 else .8                 # Size of the tokens, heads, bars and cross, which shrink less than the rest.
    reach, pool, r = 21*s, max(9*t, 14.5*s), 5.4*s
    head, half, arm = 3.4*t, 2.4*t, 1.45*t
    bar = r + 2.4 - reach                   # Where the inhibition of a cell type ends, short of the cell.
    for turn, kind in ((1, "A"), (-1, "B")):
        def at(dx, dy):
            return x + turn*dx, y + turn*dy

        cell(ax, *at(-reach, 0), kind, r)
        for dx, dy in THREE:
            marks.dot(ax, *at(t*dx, t*dy - pool), 1.45*t, TOKEN[kind], zorder=4)
        # Secretion, in black, and the two links of the signal.
        pointed(ax, [at(-reach, -r - .4), at(-reach, -pool), at(-5.4*t, -pool)], d.INK, head)
        inhibits = feedback and kind == "B"
        link(ax, [at(5.2*t, -pool), at(reach, -pool), at(reach, -r - (2.4 if inhibits else 1.4))], SIGNAL[kind],
             bar=inhibits, head=head, half=half)
        if feedback:
            continue
        link(ax, [at(-2.4*t, 4*t - pool), at(-2.4*t, -.2*r), at(bar, -.2*r)], SIGNAL[kind], bar=True, half=half)
    if cut:
        cx, cy = {"own": (-2.4*t, (4*t - pool - .2*r)/2), "other": ((5.2*t + reach)/2, -pool)}[cut]
        # The link shows on both sides of the cross and through it, so that a reader sees what is broken.
        for side in (-1, 1):
            ax.plot([x + cx - arm, x + cx + arm], [y + cy - arm*side, y + cy + arm*side], color=CUT, lw=LINE,
                    solid_capstyle="round", zorder=6)


# Experiments ---------------------------------------------------------------------------------------------------

def smooth(t):
    """Both types approach the balance directly. Distances of A and B from it, which start equal and opposite."""
    return np.exp(-4*t), -np.exp(-4*t)


def overshoot(t):
    """A raises B and B lowers A, so the two types circle the balance as they approach it, with B behind A."""
    turn, fade = 3.6*np.pi*t, np.exp(-2.8*t)
    return fade*(np.cos(turn) + np.sin(turn)), fade*(np.sin(turn) - np.cos(turn))


def runaway(t):
    """Type A no longer inhibits itself, so it outgrows the balance, and type B follows its signal."""
    def rise(delay):
        return 1/(1 + np.exp(-13*(t - delay))) - 1/(1 + np.exp(13*delay))
    return 1.2*rise(.36), 1.08*rise(.5)


def collapse(t):
    """Type B no longer responds to A and is lost, and type A follows as the signal of B fades."""
    return -1.24*(1 - np.exp(-6*t)*(1 + 6*t)), -1.24*(1 - np.exp(-5.5*t))


# What is drawn of the circuit, and the cell numbers that it gives.
DESIGNS = ((dict(), smooth), (dict(feedback=True), overshoot))
PERTURBATIONS = ((dict(cut="own"), runaway), (dict(cut="other"), collapse))


def predicted(ax, x, y, wiring, course):
    """A circuit, and the numbers of its two cell types over time about their balance. The curves are schematic.

    x, y is the upper left corner of the card.
    """
    circuit(ax, x + SMALL[0], y + CARD[1]/2, SMALL[1], **wiring)
    left, top, w, h = x + PLOT[0], y + PLOT[1], *PLOT[2:]
    t = np.linspace(0, 1, 200)
    for distance, color in zip(course(t), (marks.BLUE, marks.PINK)):
        ax.plot(left + w*t, top + h/2 - .38*h*distance, color=color, lw=LINE, solid_capstyle="butt", zorder=3)
    ax.plot([left, left, left + w], [top, top + h, top + h], color="black", lw=LINE, solid_joinstyle="miter")
    page.text(ax, left - 1.8, top + h/2, "Cells", rotation=90, rotation_mode="anchor", align="center")
    page.text(ax, left + w/2, top + h + 6.8, "Time", align="center")


EXPERIMENTS = (
    ("Synthetic", "Construct and test\nalternative circuit designs",
     [lambda ax, x, y, shown=shown: predicted(ax, x, y, *shown) for shown in DESIGNS]),
    ("Natural", "Predict and measure\nperturbation effects",
     [lambda ax, x, y, shown=shown: predicted(ax, x, y, *shown) for shown in PERTURBATIONS]))


def experiments(art):
    w, h, top, gap = CARD
    for side, left, (name, words, draws) in zip((-1, 1), GROUPS, EXPERIMENTS):
        middle = left + w + gap/2
        start, branch, tip = FORK
        flow(art, (MIDDLE, start), (MIDDLE, branch), (middle, branch), (middle, tip))
        page.text(art, middle, FORK_NAME, name, align="left" if side < 0 else "right")
        for i, draw in enumerate(draws):
            x = left + i*(w + gap)
            card(art, x, top, w, h)
            draw(art, x, top)
        for i in (-1, 0, 1):                # More of the same between the two cards.
            marks.dot(art, middle + i*MORE[0], top + h/2, MORE[1], "black", zorder=3)
        page.text(art, middle, CAPTION, words, align="center")


# The computer --------------------------------------------------------------------------------------------------

def teloscope(art):
    w, h, top = BOX
    art.add_patch(Rectangle((MIDDLE - w/2, top), w, h, fc="white", ec=d.INK, lw=LINE, zorder=2))
    page.text(art, MIDDLE, top + h/2 + 2.1, "Teloscope", align="center")


def circuits(art):
    """One arrow from Teloscope for each variant of the task, to the design found for it.

    The cards step far enough to the right that each arrow reaches its own, and only the front circuit shows.
    """
    w, h, top, right, up = STACK
    start, gap, place = DOWN
    left = MIDDLE - (w + 2*right)/2
    for i in (2, 1, 0):
        x, y = left + i*right, top - i*up
        card(art, x, y, w, h, z=1 - .1*i)
        page.text(art, x + DESIGN[0], y + DESIGN[1], f"Design #{i + 1}")
        flow(art, (x + place, start), (x + place, y - gap))
    circuit(art, left + w/2, top + h/2 + 3, .7)
    page.text(art, left + 2*right + place + VARIANTS[0], VARIANTS[1], "Task variants")


def returns(art):
    """From each experiment back to Teloscope, with what the synthetic one changes in the problem."""
    away, start, corner, tip = RETURN
    for side in (-1, 1):
        flow(art, (MIDDLE + side*away, start), (MIDDLE + side*away, corner), (MIDDLE + side*tip, corner))
    page.text(art, MIDDLE - RETURN_NAME, RETURN_WORDS, "Adjust constraints\nand parameters")


def places(art):
    """What happens in the computer and what in the experiment."""
    for x, top, bottom, name in PLACES:
        art.plot([x, x + 4, x + 4, x], [top, top, bottom, bottom], color="#9aa3a8", lw=LINE, solid_joinstyle="miter")
        page.text(art, x + 11.5, (top + bottom)/2, name, color=page.GREY, rotation=90, rotation_mode="anchor",
                  align="center")


DRAW = (teloscope, circuits, experiments, returns, places)
