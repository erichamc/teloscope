# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Drawings of Figure 4: 18 tasks (A) and three extracted mechanisms (B-D).

A shows frames of the survey rollouts as the paper's renderer drew them, with the key to their colors.

B-D follow the panels of Figure 3 that explain the bud (3D-F): pale cells, bands for the level of a signal, numbered
steps. Cells have the colors of A, the ordinary ones in a light tint, so that marks drawn over them stay clear. Of each row, the tissue and the fields of these steps are computed (mechanism_scenes.npz):
  B  steps 1 and 3 and the tissue without uptake, from the reduced model of the task page
  C  steps 1 and 3 and the tissue without inhibition, from replays of the trained policy
The rules (B2, C2 and the single spot of C3) and row D are drawings of interactions audited in
../../supplement_analyses/survey_mechanisms/pages/, under the names of the tasks.

Words follow the manuscript: target cell and cue, guidance signal, self-generated gradient, lateral inhibition, cell-killing
ligand. Headings name a step. Captions are sentences.
"""
from functools import cache
from pathlib import Path
import sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle

import page
import page_layout as plan
from page_layout import (A1, ARROW, BASELINES, BOX, CAPTION, FRAME_GAP, FRAMES, GRID, GRID_PITCH, HEAD, HIGH, KEY, LEFT, MIDDLES,
                  NAMES, PAIR, PAIRED, REACH, RIGHT, RULE, STEPS, TILE, TILE_GAP, TOP)

sys.path[:0] = [str(page.SUPPLEMENT / "survey_mechanisms")]
import mechanism_grid as g

d = page.task_diagram
INK = "#15181c"
SMALL_ARROW = dict(lw=.75, head=3.3)                         # On the cells of B to D, and in the keys of B and C.
INHIBIT = 4.77                                              # Length of the bar from a spot to its neighbor in C.
SUPPORT = 5.4                                               # Length of the arrow from a cell to the spot it supports in C.
SENSED = 4.46                                               # Length of the arrow on a cell of B: .95 of its diameter.
PALE, PALE_EDGE = "#fbd0bd", "#cf8565"                      # An ordinary cell: a light tint of the orange of A.
BLUE, BLUE_EDGE = "#7fb4e6", "#2a5f9e"                      # The source, the spots, the sentinel: blue in the frames too.
PATHOGEN, PATHOGEN_EDGE = "#ea6ddf", "#a5209b"
DEAD, DEAD_EDGE = "#f4f5f7", "#4a525c"                      # A dying cell, as in Figure 3F.
CUE, SIGNAL, CUE_WORDS, SIGNAL_WORDS = g.COLOR["A"], g.COLOR["D"], "#b0392c", "#8a5c12"
LIGAND = "#d8372e"                                          # Killing ligand.
WITHOUT = "#7c838a"


@cache
def scenes():
    with np.load(Path(__file__).with_name("mechanism_scenes.npz")) as data:
        return dict(data)


# Marks --------------------------------------------------------------------------------------------------------

def cell(ax, x, y, r, fill=PALE, edge=PALE_EDGE, lw=.55, z=3):
    ax.add_patch(Circle((x, y), r, fc=fill, ec=edge, lw=lw, zorder=z))


def dead(ax, x, y, r, z=3.2):
    ax.add_patch(Circle((x, y), r, fc=DEAD, ec=DEAD_EDGE, lw=.6, ls=(0, (2, 1.4)), zorder=z))
    s = min(.42*r + .3, 2.7)
    for a in (-1, 1):
        ax.plot([x - s, x + s], [y - a*s, y + a*s], color=DEAD_EDGE, lw=.9 if r > 3 else .75, solid_capstyle="round", zorder=z + .1)


def dart(ax, a, b, color=INK, lw=.8, head=3.8, **kwargs):
    d.dart(ax, a, b, head=head, color=color, lw=lw, **kwargs)


def tee(ax, a, b, color, lw=1., bar=4.2):
    d.tee(ax, a, b, bar=bar, color=color, lw=lw)


def dots(ax, points, color, size=2.2):
    ax.plot(*np.transpose(points), ls="none", marker="o", ms=size*plan.ZOOM, mfc=color, mec=INK, mew=.35, zorder=5)


def around(x, y, reach, angle):
    return x + reach*np.cos(np.radians(angle)), y + reach*np.sin(np.radians(angle))


def spikes(ax, x, y, r, angles, length=4.2, tip=2.9):
    """Surface ligand: a short stalk with a square tip, red throughout, so that it differs from the black bars."""
    for a in angles:
        (x0, y0), (x1, y1) = around(x, y, r, a), around(x, y, r + length, a)
        ax.plot([x0, x1], [y0, y1], color=LIGAND, lw=1.3, solid_capstyle="butt", zorder=6)
        ax.plot(x1, y1, ls="none", marker=(4, 0, 45 - a), ms=tip*1.42*plan.ZOOM, mfc=LIGAND, mec=INK, mew=.5, zorder=6.1)


# A: the tasks -------------------------------------------------------------------------------------------------

# Early and late frame, of the three that the survey keeps, and the share of the side kept about the center.
SHOWN = {"001": (1, 2), "123": (1, 2), "105": (0, 1), "110": (0, 1)}
CROPPED = {"004": .72, "009": .56, "020": .74, "023": .9, "002": .8, "003": .8}


@cache
def survey():
    """Frames, names and groups of the 18 tasks, from the composer of the survey figure."""
    from survey_figure import rollouts
    frames, labels, _, families = rollouts()
    return frames, labels, families


def underline(art, left, right, y, color):
    """The rule under the name of a group, and under the title of a task that B-D explain."""
    art.add_patch(Rectangle((left, y + RULE - .8), right - left, 1.4, fc=color, ec="none"))


def tasks(art):
    from atlas import PRINTED
    frames, labels, families = survey()
    groups = {family["name"]: family for family in families}
    for row, members in enumerate(GRID):
        column = 0
        for name, numbers in members:
            assert sorted(groups[name]["members"]) == sorted(numbers), f"{name} holds {groups[name]['members']}"
            left, y = LEFT + column*(TILE + TILE_GAP), A1 + row*GRID_PITCH
            right = left + len(numbers)*(TILE + TILE_GAP) - TILE_GAP
            page.text(art, left, y, PRINTED.get(name, name))
            underline(art, left, right, y, groups[name]["color"])
            for number in numbers:
                x = LEFT + column*(TILE + TILE_GAP)
                page.text(art, x + TILE/2, y + NAMES, "\n".join(labels[number].split()), align="center")
                if number in PAIRED.values():
                    top = y + NAMES - 6.2
                    art.add_patch(Rectangle((x - BOX, top), TILE + 2*BOX, y + FRAMES + PAIR + BOX - top, fc="none",
                                            ec=groups[name]["color"], lw=1.4, joinstyle="miter"))
                for i, k in enumerate(SHOWN.get(number, (0, 2))):
                    image = np.asarray(frames[number][k])
                    cut = round(len(image)*(1 - CROPPED.get(number, 1))/2)
                    ax = page.inset(art, (x, y + FRAMES + i*(TILE + FRAME_GAP), TILE, TILE))
                    ax.imshow(image[cut:len(image) - cut, cut:len(image) - cut], interpolation="lanczos", aspect="auto")
                    ax.set_axis_off()
                column += 1
        middle = A1 + row*GRID_PITCH + FRAMES + TILE + FRAME_GAP/2      # Where early frames meet late ones.
        dart(art, (ARROW, middle - REACH), (ARROW, middle + REACH), lw=1, head=4.2)
        page.text(art, ARROW, middle - REACH - 2.4, "Early", align="center")
        page.text(art, ARROW, middle + REACH + 6.8, "Late", align="center")
    frame_key(art)


def pathogen_color():
    """The color that the immune surveillance frames give to pathogens, their third cell type."""
    import survey_figure as s
    chosen = s.grid.read_json(s.layouts.HERE / "progression_frames.json")[PAIRED["D"]]["extra_render_args"]
    return tuple(bytes.fromhex(chosen[chosen.index("--cell-type-colors") + 1].split(",")[2]))


def frame_key(art):
    """The key, on one line: what the cells and the glow of a frame are."""
    import survey_figure as s
    side, gap, y = 7.4, 14, KEY
    ax = page.native(art, (0, y - 6, plan.WIDTH, 12), (plan.WIDTH, 12))
    middle, base = 6, y + 2.1
    x = LEFT

    def words(value, gap):
        nonlocal x
        page.text(art, x, base, value)
        x += page.width(art, value) + gap

    words("Cell types", 2.6)
    for rgb in s.CELL_RGB:
        s.cells(ax, x + side/2, middle, [(0, rgb, s.BODY, .72, True)], side, side)
        x += side + 1
    x += gap - 1
    s.cells(ax, x + side/2, middle, [(0, pathogen_color(), 1, .46, True)], side, side)
    x += side + 1.8
    words("Pathogen", gap)
    newborn = (1.0*s.SHOWN, .62, True)
    s.cells(ax, x + 5.6, middle, [(-.56, s.CELL_RGB[0], *newborn), (.56, s.CELL_RGB[0], *newborn)], 11.2, side)
    x += 13.2
    words("Cell division", gap)
    words("Secreted ligands", 3)
    for rgb in s.LIGAND_RGB.values():
        s.glow(ax, x + side/2, middle, rgb, side)
        x += side + 1
    x += gap - 1
    s.glow(ax, x + side/2, middle, s.CUE_RGB, side)
    x += side + 1.8
    words("External cue", gap)
    words("Ligand level", 4)
    words("Low", 2)
    ramp = np.linspace(0, 1, 96)[None, :, None]**.8
    long = RIGHT - x - page.width(art, "High") - 2
    ax.imshow(np.clip(s.GROUND + ramp*(1 - s.GROUND), 0, 1), extent=(x, x + long, middle + 2, middle - 2), aspect="auto", zorder=2)
    x += long + 2
    words("High", 0)
    ax.set(xlim=(0, plan.WIDTH), ylim=(12, 0))


# B-D: shared --------------------------------------------------------------------------------------------------

def opening(art, name, task, goal):
    """The first line of a row: the task. Its title is underlined in the color of its group, as its box in A."""
    _, labels, families = survey()
    assert labels[PAIRED[name]] == task, f"{name} explains {labels[PAIRED[name]]}"
    color, = (family["color"] for family in families if PAIRED[name] in family["members"])
    page.text(art, LEFT, BASELINES[name], f"{task} task: {goal}")
    underline(art, LEFT, LEFT + page.width(art, f"{task} task"), BASELINES[name], color)


def key(art, name, entries, gap=9):
    """The symbols of a row, set right on its first line. An entry is a drawing function, its width, and its words."""
    y = BASELINES[name]
    x = RIGHT
    for draw, wide, words in reversed(entries):
        x -= page.width(art, words)
        page.text(art, x, y, words)
        x -= 2.6 + wide
        draw(art, x + wide/2, y - 2.1)
        x -= gap


def numbered(art, middle, baseline, number, title):
    start = middle - (11.4 + page.width(art, title))/2
    page.step(art, start + 4.1, baseline - 2.1, number, color="black", radius=4.1)
    page.text(art, start + 11.4, baseline, title)


def step(art, name, i, title, caption, wide=None, shift=0):
    """Heading, caption and drawing axes of one step. The three steps carry numerals; the tissue without one is grey."""
    y, middle, wide = BASELINES[name], MIDDLES[i] + shift, wide or STEPS[i]
    x = middle - wide/2
    if i < 3:
        numbered(art, middle, y + HEAD, i + 1, title)
    else:
        page.text(art, middle, y + HEAD, title, align="center", color=WITHOUT)
    for k, line in enumerate(caption.split("\n")):
        page.text(art, middle, y + CAPTION + 7.2*k, line, align="center")
    ax = page.native(art, (x, y + TOP, wide, HIGH), (wide, HIGH))
    ax.ground, ax.text_size = "white", 6
    return ax


# B: noisy migration -------------------------------------------------------------------------------------------

LEVELS = np.array([.09, .23, .37, .51, .65, .79, .93, 1.01])            # Bands of Figure 3D.


def bands(color, strength=.84):
    return [1 - strength*(n + 1)/7*(1 - np.array(to_rgb(color))) for n in range(7)]


def level_mark(ax, x, y, color):
    """Key to a signal: the shade of its level, and the dot that stands for it in the drawing of the rule."""
    ax.add_patch(Rectangle((x - 4.5, y - 2.9), 9, 5.8, fc=bands(color)[3], ec="none"))
    dots(ax, [(x, y)], color)


def sensed(ax, x, y, dx=1, dy=0):
    """The direction in which a cell senses a signal to rise: an arrow that fits within the cell. The key shows the same one."""
    dart(ax, (x - SENSED/2*dx, y - SENSED/2*dy), (x + SENSED/2*dx, y + SENSED/2*dy), **SMALL_ARROW)


def tissue(ax, field, cells, rise, color, strength=.84, top=None):
    """The group in a signal: its level in bands, and on every cell the direction in which the cell senses it to rise."""
    steps = scenes()
    side, n = float(steps["migration/side"]), len(field)
    source = steps["migration/source"]
    wide, high = ax.get_xlim()[1], HIGH
    view = 6.6                                                          # Width of the map, in units of length.
    unit = wide/view                                                    # Page units per unit of length.
    x0, y0 = side - view - .32, source[0] - high/unit/2
    grid = (np.arange(n) + .5)*side/n
    level = np.clip(field/(top or field.max()), 0, 1)
    ax.contourf((grid - x0)*unit, (grid - y0)*unit, level, levels=LEVELS, colors=bands(color, strength), zorder=0)
    ax.add_patch(Rectangle((0, 0), wide, high, fc=1 - .07*(1 - np.array(to_rgb(color))), ec="none", zorder=-1))
    gap = np.linalg.norm(cells[:, None] - cells[None], axis=-1)
    r = .47*unit*gap[gap > 0].min()
    for (y, x), (dy, dx) in zip(cells, rise):
        px, py = (x - x0)*unit, (y - y0)*unit
        cell(ax, px, py, r, lw=.45)
        sensed(ax, px, py, dx, dy)
    cell(ax, (source[1] - x0)*unit, (source[0] - y0)*unit, 1.25*r, BLUE, BLUE_EDGE, lw=.7)
    ax.set(xlim=(0, wide), ylim=(high, 0))


def migration(art):
    steps = scenes()
    opening(art, "B", "Noisy migration", "migrate to a target cell that emits a noisy cue")
    key(art, "B", [
        (lambda ax, x, y: cell(ax, x, y, 2.9), 6, "Migrating cell"),
        (lambda ax, x, y: cell(ax, x, y, 2.9, BLUE, BLUE_EDGE), 6, "Target cell"),
        (lambda ax, x, y: level_mark(ax, x, y, CUE), 9, "Target cue"),
        (lambda ax, x, y: level_mark(ax, x, y, SIGNAL), 9, "Guidance signal"),
        (sensed, SENSED, "Sensed gradient")], gap=6)

    ax = step(art, "B", 0, "Unreliable cue gradient", "The cue is noisy, so neighboring cells\nsense gradients in different directions")
    tissue(ax, steps["migration/cue"], steps["migration/native/cells"], steps["migration/cue_rise"], CUE, .7,
           np.quantile(steps["migration/cue"], .995))

    ax = step(art, "B", 1, "Cue-dependent uptake", "Cells secrete a guidance signal and\ntake it back up where the cue is low")
    r, y, far, near, tip = 5.1, 21.5, 26, 73, 8.6
    for x in (far, near):
        cell(ax, x, y, r, lw=.7)
    dart(ax, (far - 3, y - r - 1.4), (far - 3, tip), lw=.7, head=3.2)
    dart(ax, (far + 3, tip), (far + 3, y - r - 1.4), lw=.7, head=3.2)
    dart(ax, (near, y - r - 1.4), (near, tip), lw=.7, head=3.2)
    dots(ax, [(far - 3.4, 5), (far + 2.6, 3.8)], SIGNAL)
    dots(ax, [(near + a, b) for a, b in ((-9.6, 5.6), (-4.8, 4.8), (0, 5.6), (4.8, 4.8), (9.6, 5.6), (-7.2, 1.7), (-2.4, 1.2), (2.4, 1.2), (7.2, 1.7))], SIGNAL)
    page.text(ax, far - 5.2, 14.2, "Secrete", align="right", style="italic")
    page.text(ax, far + 5.2, 14.2, "Take up", style="italic")
    page.text(ax, near + 2.4, 14.2, "Secrete", style="italic")
    dots(ax, [around(far, y, r + 2.4, 90)], CUE)
    dots(ax, [around(near, y, r + 2.4, a) for a in np.linspace(9, 171, 7)], CUE)
    page.text(ax, far, HIGH - 1.4, "Far: low cue", align="center", color=CUE_WORDS)
    page.text(ax, near, HIGH - 1.4, "Near: high cue", align="center", color=CUE_WORDS)

    ax = step(art, "B", 2, "Self-generated gradient", "The signal peaks on the target side,\nand cells migrate up its gradient")
    tissue(ax, *(steps[f"migration/native/{k}"] for k in ("signal", "cells", "rise")), SIGNAL)
    dart(ax, (46.5, 9.8), (61.5, 9.8), lw=1.1, head=4.6)
    page.text(ax, 54, 6.2, "Migrate", align="center", style="italic")
    ax = step(art, "B", 3, "Without uptake", "The signal peaks at the group’s center,\nleading to few cells reaching the target")
    tissue(ax, *(steps[f"migration/blocked/{k}"] for k in ("signal", "cells", "rise")), SIGNAL)


# C: spot spacing ----------------------------------------------------------------------------------------------

def sheet(ax, spots, middle=None):
    """The patch of the simulated sheet."""
    cells = scenes()["spots/cells"]
    r = HIGH/(2 + 6*np.sqrt(3))*.99
    middle = middle or ax.get_xlim()[1]/2
    for (x, y), spot in sorted(zip(cells*2*r, spots), key=lambda item: item[1]):
        cell(ax, middle + x, HIGH/2 + y, .96*r, *((BLUE, BLUE_EDGE) if spot else ()), z=3 + .1*spot)


def rosette(ax, x, y, r, spots=()):
    for i, a in enumerate(range(0, 360, 60)):
        cell(ax, *around(x, y, 2*r, a), .97*r, *((BLUE, BLUE_EDGE) if i in spots else ()), lw=.65)
    cell(ax, x, y, .97*r, BLUE, BLUE_EDGE, lw=.65)


def spacing(art):
    steps = scenes()
    opening(art, "C", "Spot spacing", "form as many spots as possible, with no two touching")
    key(art, "C", [(lambda ax, x, y: cell(ax, x, y, 2.9, BLUE, BLUE_EDGE), 6, "Spot (differentiated cell)"),
                   (lambda ax, x, y: cell(ax, x, y, 2.9), 6, "Undifferentiated cell"),
                   (lambda ax, x, y: tee(ax, (x - INHIBIT/2, y), (x + INHIBIT/2, y), INK, lw=.75, bar=2.6), INHIBIT, "Inhibits"),
                   (lambda ax, x, y: dart(ax, (x - SUPPORT/2, y), (x + SUPPORT/2, y), **SMALL_ARROW), SUPPORT, "Supports")])
    ax = step(art, "C", 0, "Excess spots", "Many cells differentiate initially")
    sheet(ax, steps["spots/early"])

    ax = step(art, "C", 1, "Lateral inhibition", "Spots inhibit their neighbors and drive\nde-differentiation of newer neighbor spots", shift=-3.5)
    r, y, left_x, right_x = 4.5, 19, 22.2, STEPS[1] - 22.2
    for x, spots in ((left_x, (5,)), (right_x, ())):
        rosette(ax, x, y, r, spots)
        for a in range(0, 360, 60):
            tee(ax, around(x, y, .62*r, a), around(x, y, .62*r + INHIBIT, a), INK, lw=.75, bar=2.6)
    dart(ax, (STEPS[1]/2 - 6.5, y), (STEPS[1]/2 + 6.5, y), lw=.8, head=3.8)
    x, top = around(left_x, y, 2*r, -60)
    page.text(ax, x + 1, 4.2, "Newer spot", align="center")
    page.text(ax, right_x + r - 3, 4.2, "Reverted cell", align="center")
    for left in (x, right_x + r):
        ax.plot([left, left], [5.4, top - .9*r], color=INK, lw=.45, zorder=7)

    ax.plot([left_x]*2, [y + .72*r, HIGH - 5], color=INK, lw=.45, zorder=7)
    page.text(ax, left_x, HIGH - 1.4, "Older spot", align="center")

    # A spot between undifferentiated neighbors, as step 2 leaves it, and the sheet of such spots.
    ax = step(art, "C", 2, "Isolated spots", "Undifferentiated cells support the\ndifferentiated state of neighboring spots", wide=88, shift=3.5)
    r, x, y = 4.9, 15.6, HIGH/2
    rosette(ax, x, y, r)
    for a in range(0, 360, 60):
        dart(ax, around(x, y, r + SUPPORT/2, a), around(x, y, r - SUPPORT/2, a), **SMALL_ARROW)
    sheet(ax, steps["spots/late"], middle=66)
    ax = step(art, "C", 3, "Without inhibition", "Excess neighboring spots persist")
    sheet(ax, steps["spots/blocked"])


# D: immune surveillance ---------------------------------------------------------------------------------------

HEALTHY, NEIGHBORS = 6.4, 7                     # Radius of a healthy cell, and how many of them touch the sentinel.
SENTINEL = HEALTHY*(1/np.sin(np.pi/NEIGHBORS) - 1)
SMALL_BAR, BAR_LENGTH = dict(lw=.75, bar=2.4), 6.72   # Inhibition of the sentinel, and its mark in the key.
ACTIVATE = 5.3                                  # Length of the arrow from a pathogen into the sentinel, and in the key.
GERM = 2.75                                     # Radius of a pathogen. Not to scale: .2 of a healthy cell's in the simulation.
TOUCHING = (-63, -21, 21, 63)                   # Where pathogens touch the sentinel.
FIELD = np.array([plan.STEPS[1] + 4*HEALTHY, HIGH + 4*HEALTHY])


def relax(p, fixed, held=0, rounds=3000):
    """Discs that overlap push one another apart. The first `held` of them stay where they are."""
    for _ in range(rounds):
        gap = p[:, None] - p[None]
        far = np.linalg.norm(gap, axis=-1) + np.eye(len(p))*99
        push = (np.clip(2*HEALTHY - far, 0, None)[..., None]*gap/far[..., None]).sum(1)*.3
        for x, y, r in fixed:
            out = p - [x, y]
            reach = np.linalg.norm(out, axis=1, keepdims=True)
            push += np.clip(r + HEALTHY - reach, 0, None)*out/reach*.7
        push[:held] = 0
        p = np.clip(p + push, -FIELD/2, FIELD/2)
    return p


@cache
def tissue_cells():
    """Healthy cells packed about the sentinel, which is at (0, 0). The first seven touch it, from the left around."""
    ring = np.array([around(0, 0, SENTINEL + HEALTHY, 360*(i + .5)/NEIGHBORS) for i in (2, 3, 4, 5, 6, 0, 1)])
    row = np.sqrt(3)*HEALTHY
    grid = np.array([(x + HEALTHY*(j % 2), j*row) for j in range(-7, 8) for x in np.arange(-9, 10)*2*HEALTHY])
    grid = grid[(np.abs(grid) <= FIELD/2).all(axis=1) & (np.linalg.norm(grid, axis=1) > SENTINEL + 2.5*HEALTHY)]
    return relax(np.concatenate([ring, grid]), [(0, 0, SENTINEL)], held=NEIGHBORS)


def clump():
    """Pathogens, as separate cells: four that touch the sentinel, and others that it has yet to reach. They take the
    place of four of its seven healthy neighbors: while killing ligand is above the killing dose, healthy contact is a
    third of that on patrol (medians of 12 worlds, 0.4 and 1.3)."""
    touching = [around(0, 0, SENTINEL + GERM + .3, a) for a in TOUCHING]
    apart = [(21.4, -5.6), (21.8, 4.6), (29.4, -1.2), (16.8, 14.4), (16, -15.6), (29.6, 9.8)]
    return [(*at, GERM) for at in touching + [(HEALTHY/7.3*x, HEALTHY/7.3*y) for x, y in apart]]


def patch(ax, with_pathogens=False, killed=()):
    """The same patch of tissue in every step. Pathogens make room for themselves between the healthy cells."""
    x, y = ax.get_xlim()[1]/2, HIGH/2
    cells = tissue_cells()
    if with_pathogens:
        cells = np.concatenate([cells[:3], cells[NEIGHBORS:]])          # Pathogens take the place of four neighbors.
        cells = relax(cells, [(0, 0, SENTINEL), *((u, v, r + .4) for u, v, r in clump())], held=3)
        assert all(np.hypot(*(cells - [u, v]).T).min() > HEALTHY + r - .4 for u, v, r in clump()), "A healthy cell covers a pathogen"
    for i, (u, v) in enumerate(cells):
        if abs(u) > x + HEALTHY or abs(v) > y + HEALTHY:
            continue
        (dead if i in killed else cell)(ax, x + u, y + v, .97*HEALTHY)
    cell(ax, x, y, .98*SENTINEL, BLUE, BLUE_EDGE, lw=.8, z=3.5)
    return x, y, cells


def inhibition(ax, x, y, cells):
    """An inhibition bar from every healthy cell that touches the sentinel."""
    for u, v in cells:
        if np.hypot(u, v) < SENTINEL + 1.12*HEALTHY:
            a = np.degrees(np.arctan2(v, u))
            tee(ax, around(x, y, SENTINEL - 2.75 + BAR_LENGTH, a), around(x, y, SENTINEL - 2.75, a), INK, **SMALL_BAR)


def immunity(art):
    opening(art, "D", "Immune surveillance", "kill pathogens, spare healthy cells")
    key(art, "D", [
        (lambda ax, x, y: cell(ax, x, y, 2.9, BLUE, BLUE_EDGE), 6, "Sentinel"),
        (lambda ax, x, y: cell(ax, x, y, 2.9), 6, "Healthy cell"),
        (lambda ax, x, y: cell(ax, x, y, 2.1, PATHOGEN, PATHOGEN_EDGE), 4.2, "Pathogen"),
        (lambda ax, x, y: tee(ax, (x - BAR_LENGTH/2, y), (x + BAR_LENGTH/2, y), INK, **SMALL_BAR), BAR_LENGTH, "Inhibits"),
        (lambda ax, x, y: dart(ax, (x - ACTIVATE/2, y), (x + ACTIVATE/2, y), **SMALL_ARROW), ACTIVATE, "Activates"),
        (lambda ax, x, y: spikes(ax, x - 3.8, y, 0, (0,), 5.6), 7.6, "Killing ligand"),
        (lambda ax, x, y: dead(ax, x, y, 2.9), 6, "Cell death")], gap=5)
    # One mark of killing ligand stands for a level of about 0.15: 0.4 on patrol, 1.3 at the peak of an encounter
    # (pages/data/123_encounter.json), and 0.8 without inhibition and pathogens. Cells die above 0.75.
    gaps = np.arange(NEIGHBORS)*360/NEIGHBORS              # Between neighbors, clear of the bars.
    few = (107, *gaps[[3, 4]])
    ax = step(art, "D", 0, "Inhibition by healthy cells", "Contact with healthy cells keeps\nthe cell-killing ligand level low")
    x, y, cells = patch(ax)
    inhibition(ax, x, y, cells)
    spikes(ax, x, y, SENTINEL, few)

    ax = step(art, "D", 1, "Activation by pathogens", "Contact with pathogens outweighs\ninhibition and raises the ligand level")
    x, y, cells = patch(ax, True)
    for u, v, r in clump():
        cell(ax, x + u, y + v, .96*r, PATHOGEN, PATHOGEN_EDGE, lw=.55, z=4)
    for a in TOUCHING:
        dart(ax, around(x, y, SENTINEL + .4, a), around(x, y, SENTINEL + .4 - ACTIVATE, a), **SMALL_ARROW)
    inhibition(ax, x, y, cells)
    spikes(ax, x, y, SENTINEL, (0, 42, 85, 107, 154, 206, 253, 275, 318))

    ax = step(art, "D", 2, "Selective killing", "After pathogens are pursued and die,\nthe killing-ligand level falls")
    x, y, cells = patch(ax, True)
    for u, v, r in clump():
        dead(ax, x + u, y + v, .96*r)
    inhibition(ax, x, y, cells)
    spikes(ax, x, y, SENTINEL, few)

    ax = step(art, "D", 3, "Without inhibition", "The ligand level is high\nand kills healthy cells")
    x, y, cells = patch(ax, killed=(2, 4, 6))
    spikes(ax, x, y, SENTINEL, gaps[[0, 1, 2, 4, 6]])
