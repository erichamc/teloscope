# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A: cells with a few capabilities form circuits, and circuits give tissues their functions. Inverse design goes back.

Three columns run from what a cell can do, through multicellular circuit designs, to multicellular functions. The arrow
under them returns from a function to a circuit, which is the problem of the paper. Only the front card
of each stack is drawn. The cards behind stand for the rest. The circuit is invented: it shows how capabilities combine,
and does not produce the function beside it.
"""
import numpy as np
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path

from biomarl.viz import task_diagram as d

import circuits
import page
from circuits import BASE, BLUE, CAPABILITIES, RISE, capability
from framework_drawings import CHANNELS, TOKENS, marks, tint
from page_layout import FEET, HEAD

# The words are those of the manuscript.
HEADS = "Cellular\ncapabilities", "Multicellular\ncircuit designs", "Multicellular\nfunctions"
FUNCTIONS = ["Development", "Immunity", "Tissue homeostasis"]           # From the front card to the back.
INVERSE = "Inverse design problem"
VERBS = [*CAPABILITIES[:4], "Adhere", *CAPABILITIES[4:], "Kill"]          # Adhere follows Move, as in Figure 3B.
KILL = "#d8372e"                                      # The cell-killing ligand of Figure 4D.
GREEN, PURPLE, AMBER = TOKENS["c1"], TOKENS["c2"], (tint(CHANNELS[2][3]), CHANNELS[2][3])
MAUVE = BASE
FRAME, FLOW = "#9aa9ad", "#c3ced2"

LEFT_A, RIGHT_A, HEADS_A = 8.5, 223.5, HEAD["A"][0]       # The headings are level with those of B and C.
CARD, STEP = (60.5, 121.8), (3, 10.4)                       # A front card, and how far each card behind it shows.
TOP_A = HEADS_A + page.LEADING + 6.5
STACK = CARD[0] + 2*STEP[0], CARD[1] + 2*STEP[1]
FUNCTIONS_A = RIGHT_A - STACK[0]                       # Left edges of the two stacks and the words of the first column.
DESIGNS_A = FUNCTIONS_A - 15 - STACK[0]
WORDS_A = LEFT_A + 21.5
BRACE_A = DESIGNS_A - 7.4                              # The brace leads straight to the cards, with no arrow.
RETURN_A = FEET[1] - 2.2                               # Height of the arrow that goes back.


def cell(art, x, y, radius=3.3, colors=BLUE, lw=.65):
    art.add_patch(Circle((x, y), radius, fc=colors[0], ec=colors[1], lw=lw, zorder=3))


def adhere(art, x, y, dx, dy, radius=3.3, colors=BLUE, lw=.65):
    """Two cells that hold on to each other, along the direction dx, dy: the drawing of Figure 3B."""
    for side in (-.9, .9):
        cell(art, x + side*radius*dx, y + side*radius*dy, radius, colors, lw)
    half = radius*np.sqrt(1 - .9**2)
    art.plot([x - half*dy, x + half*dy], [y - half*dx, y + half*dx], color=d.INK, lw=.46*radius, zorder=6,
             solid_capstyle="round")


# What cells can do ------------------------------------------------------------------------------------------------

def kill(art, x, y):
    """One cell kills another by contact, with the ligand on its surface."""
    cell(art, x - 5.6, y, 2.9, lw=.6)
    art.plot([x - 2.6, x + .4], [y, y], color=KILL, lw=.9, zorder=3)
    art.add_patch(Rectangle((x - .1, y - 1.15), 2.3, 2.3, fc=KILL, ec=d.INK, lw=.4, zorder=3.2))
    circuits.die(art, x + 7.6, y)


def brace(art, x, top, bottom, w=4.2):
    """A curly brace that opens to the left."""
    middle, r = (top + bottom)/2, w/2
    M, L, C = Path.MOVETO, Path.LINETO, Path.CURVE3
    path = Path([(x, top), (x + r, top), (x + r, top + 3.4), (x + r, middle - 3.4), (x + r, middle), (x + w, middle),
                 (x + r, middle), (x + r, middle + 3.4), (x + r, bottom - 3.4), (x + r, bottom), (x, bottom)],
                [M, C, C, L, C, C, C, C, L, C, C])
    art.add_patch(PathPatch(path, fc="none", ec=d.INK, lw=.65, capstyle="round", zorder=2))


def capabilities(art, top, bottom):
    pitch = (bottom - top)/len(VERBS)
    for n, verb in enumerate(VERBS):
        y = top + pitch*(n + .5)
        if verb == "Kill":
            kill(art, LEFT_A + 8.1, y)
        elif verb == "Adhere":
            adhere(art, LEFT_A + 9.2, y, 1, 0, colors=circuits.PALE)
        else:
            capability(art, LEFT_A + 9.2, y, verb)
        page.text(art, WORDS_A, y + 2.1, verb, style="italic")
    brace(art, BRACE_A, top + 2, bottom - 2)


# One circuit and the function that it gives a tissue ---------------------------------------------------------------

def does(art, points):
    """Something a cell does: a black arrow along points."""
    (x0, y0), (x1, y1) = points[-2:]
    u = np.array([x1 - x0, y1 - y0])/np.hypot(x1 - x0, y1 - y0)
    tip = np.array(points[-1])
    marks.line(art, [*points[:-1], tuple(tip - 2.5*u)], d.INK, lw=.75)
    d.dart(art, tuple(tip - 5.5*u), tuple(tip), head=3.4, lw=.75, color=d.INK)


def pool(art, x, y, colors):
    """A secreted signal: three tokens."""
    for dx, dy in ((-2.6, 1.3), (2.6, 1.3), (0, -2.6)):
        marks.dot(art, x + dx, y + dy, 1.6, *colors, zorder=3)


def drives(art, start, tip, color):
    d.dart(art, start, tip, head=3.4, lw=.9, color=color)


def blocks(art, start, stop, color):
    """A level link that ends in a bar."""
    marks.line(art, [start, stop], color, lw=.9)
    marks.line(art, [(stop[0], stop[1] - 2.7), (stop[0], stop[1] + 2.7)], color, lw=.9)


def divide(art, x, y, toward, scale=.86):
    """The divide symbol of the shared marks about its center x, y, rotated so that its gap faces an angle (90 is up).

    The arc, its gap and its head are those of marks.proliferation, whose gap faces 17 degrees.
    """
    radius, size, start, tip, turn = 5.3*scale, marks.LOOP_HEAD*scale, 38, 4, 9
    rotation = toward - (start - tip)/2

    def ray(degrees):
        angle = np.radians(degrees + rotation)
        return np.stack([np.cos(angle), -np.sin(angle)], axis=-1)

    half = np.degrees(np.arcsin(.35*size/radius))
    notch = 360 - tip - 2*half
    base = np.array([x, y]) + radius*ray(notch)
    d.dart_head(art, tuple(base + .7*size*ray(notch + half + 90 - turn)), tuple(base), head=size, color=marks.INK)
    marks.line(art, np.array([x, y]) + radius*ray(np.linspace(start, notch + 4, 90)), lw=marks.GLYPH_STROKE, zorder=4)


def circuit(art, x, y):
    """An invented circuit of three cell types and three signals, in which cells use every capability of the list.

    A grey cell divides and gives rise to blue and mauve cells. Each blue and mauve cell secretes a signal that regulates
    the other cells. Blue cells move to mauve cells, adhere to each other there and kill the mauve cells.
    """
    at = lambda dx, dy: (x + dx, y + dy)
    size, clear = 4.1, 5.2                              # Radius of a cell, and where its arrows start and end.
    left, mid, right = (CARD[0]/2 + dx for dx in (-19, 0, 19))
    loop, first, middle, second, last = (CARD[1]/2 + dy for dy in (-45.9, -36, 0, 36, 45.9))        # Five rows.
    for place, colors in ((at(left, first), circuits.PALE), (at(right, first), BLUE),
                          (at(left, second), MAUVE)):
        cell(art, *place, size, colors, .75)
    # The blue cell that arrives adheres to the one that kills.
    adhere(art, *at(right, second - .9*size), 0, 1, size, BLUE, .75)
    arrival = second - 1.8*size
    # Fates, and the blue cell on its way to the mauve one.
    does(art, [at(left + clear, first), at(right - clear, first)])
    does(art, [at(left, first + clear), at(left, second - clear)])
    does(art, [at(right, first + clear), at(right, arrival - clear)])
    # Two cell types divide. Both ends of the loop face the cell.
    divide(art, *at(left, loop), 270)
    divide(art, *at(left, last), 90)
    # The blue cell kills the mauve one by contact.
    does(art, [at(left + clear, second), at(mid - 5.6, second)])
    marks.death(art, *at(mid, second), .88)
    marks.line(art, [at(right - size, second), at(mid + 8, second)], KILL, lw=1.1)
    art.add_patch(Rectangle(at(mid + 6, second - 1.4), 2.8, 2.8, fc=KILL, ec=d.INK, lw=.4, zorder=3.2))
    # The blue cell secretes one signal before it moves and another after, and each holds back a division.
    for level, start, color in ((loop, first - clear, GREEN), (last, second + clear, AMBER)):
        does(art, [at(right, start), at(right, level), at(mid + 10.2, level)])
        pool(art, *at(mid + 3, level), color)
        blocks(art, at(mid - 3.6, level), at(left + 7.4, level), color[1])
    # The signal of the mauve cell attracts the blue cell and turns the fate of the grey cell from mauve to blue.
    does(art, [at(left + 3.2, second - 4.4), at(mid - 3.6, middle + 7.2)])
    pool(art, *at(mid, middle), PURPLE)
    drives(art, at(mid + 7, middle), at(right - 1.6, middle), PURPLE[1])
    drives(art, at(mid, middle - 7.2), at(mid, first + 1.6), PURPLE[1])
    blocks(art, at(mid - 7, middle), at(left + 2.4, middle), PURPLE[1])


def development(art, x, y):
    """A flat sheet of cells on its base, the bud that forms on it and the narrow protuberance that the bud becomes."""
    w, r, pitch = CARD[0], 2.2, 4.6

    def sheet(floor, tiers):
        for row, colors in ((0, BASE), (1, BLUE)):
            for n in range(-9, 10):
                dx = pitch*(n + .5*row)
                if abs(dx) + r < w/2 - 3:
                    cell(art, x + w/2 + dx, y + floor - pitch*RISE*row, r, colors, .5)
        for row in range(2, tiers + 2):
            for n in (-.5, .5) if row % 2 else (0,):
                cell(art, x + w/2 + pitch*n, y + floor - pitch*RISE*row, r, lw=.5)

    sheet(11.7, 0)
    sheet(44.2, 3)
    for top in (15.8, 48.3):
        d.dart(art, (x + w/2, y + top), (x + w/2, y + top + 8.3), head=4.2, lw=.9, color=d.INK)
    sheet(108.7, 11)


# The page ---------------------------------------------------------------------------------------------------------

def stack(art, left, draw, names=("", "", "")):
    """Three cards, one behind the other. Only the front one is drawn. A name stands along the lower edge of its card."""
    (w, h), (dx, dy) = CARD, STEP
    for n in (2, 1, 0):
        x, y = left + n*dx, TOP_A + n*dy
        art.add_patch(Rectangle((x, y), w, h, fc="white", ec=FRAME, lw=.55, zorder=.8 - .1*n))
        if names[n]:
            page.text(art, x + w/2, y + h - 2.6, names[n], align="center")
    draw(art, left, TOP_A)


def inverse(art):
    """From a function back to a circuit. The arrow has square corners and carries its name in line."""
    start, stop = FUNCTIONS_A + STACK[0]/2 + 13, DESIGNS_A + STACK[0]/2 - 13
    top, radius, gap = TOP_A + STACK[1] + 2, 5, 3
    wide = page.width(art, INVERSE)
    left = (start + stop - wide - 2*radius - gap)/2               # Left edge of the question mark.
    marks.line(art, [(start, top), (start, RETURN_A), (left + 2*radius + gap + wide + 2.6, RETURN_A)], d.INK, lw=1.1)
    marks.line(art, [(left, RETURN_A), (stop, RETURN_A), (stop, top + 3)], d.INK, lw=1.1)
    d.dart(art, (stop, top + 5), (stop, top), head=5, lw=1.1, color=d.INK)
    art.add_patch(Circle((left + radius, RETURN_A), radius, fc="white", ec=d.INK, lw=.8, zorder=4))
    page.text(art, left + radius, RETURN_A + 2.7, "?", align="center", size=7.4)
    page.text(art, left + 2*radius + gap, FEET[1], INVERSE)


def opening(art):
    bottom = TOP_A + STACK[1]
    centers = (LEFT_A + BRACE_A)/2, DESIGNS_A + STACK[0]/2, FUNCTIONS_A + STACK[0]/2
    for x, words in zip(centers, HEADS):
        page.text(art, x, HEADS_A, words, align="center")
    capabilities(art, TOP_A, bottom)
    stack(art, DESIGNS_A, circuit)
    stack(art, FUNCTIONS_A, development, FUNCTIONS)
    middle = (TOP_A + bottom)/2
    d.dart(art, (DESIGNS_A + STACK[0] + 2.2, middle), (FUNCTIONS_A - 2, middle), head=6.6, lw=3.2, color=FLOW)
    inverse(art)
