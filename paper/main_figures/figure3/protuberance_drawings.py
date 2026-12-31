# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Drawings of Figure 3: the capabilities panel (B) and the stalk (F).

B states what the cells of this task can do in space. Every statement is asserted against the saved
configuration of the run that panels C-I analyze, and the signal halos of B are computed from it.
"""
from functools import cache
import json

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, Rectangle
from scipy.special import k0

from biomarl.viz import task_diagram as d

import page
from page_layout import B1, B_CENTER, BASE, CALLOUTS, COLUMNS, DRIFT, FEET, HALOS, TILE_ROWS, TILES
import sys
sys.path[:0] = [str(page.MAIN)]
from fig1_cell_ligands.draw import notched_arrow
from protrusion_mechanism import initiation_panels as initiation, lattice_link_protection as lattice
from protrusion_mechanism import turnover_schematic as turnover
from protrusion_mechanism.initiation_panels import LONG_COLOR, SHORT_COLOR

SELECTION = (page.SUPPLEMENT / "protuberance_formation/movies/two-signal/best-rollouts"
             / "secad-move-train2.json")
COLOR = {"secA": SHORT_COLOR, "secD": LONG_COLOR}
SIGNALS = {key: d.Signal(d.SIGNALS[key].marker, color) for key, color in COLOR.items()}
A, BASAL = d.CELL_FILLS["A"], d.CELL_FILLS["B"]
HALO, SENDER = 16.5, 2.1                  # Radius of a signal halo, and of the cell at its center.


@cache
def configuration():
    """The saved configuration, after checking every capability that the drawings state."""
    run = page.PROJECT / json.loads(SELECTION.read_text())["artifact"]
    config = json.loads((run / "configs/experiment.json").read_text())
    inputs = {"field:secA:mean", "field:secD:mean", "grad:secA", "grad:secD"}
    for name, cell in config["types"].items():
        actions = cell["actions"]
        if set(actions["secreted_release_channels"]) != {"secA", "secD"}:
            raise ValueError(f"The drawing requires {name} cells to secrete both signals")
        if set(cell["observables"]["features"]) != inputs:
            raise ValueError(f"The drawing requires {name} cells to sense the level and gradient of both signals")
        able = actions["velocity"], actions["proliferation"]["enabled"], actions["death"]["enabled"]
        if able != (name == "A",) * 3:
            raise ValueError(f"The drawing gives movement, division and death to A cells only, not {name}: {able}")
        if actions["differentiate"] or actions["field_endocytosis_channels"] or not cell["physics"]["contact_forces"]:
            raise ValueError(f"The drawing does not show what {name} cells do")
    if config["biophysics"]["surface_mechanics"]["adhesion_affinity"] != {
            "adhA": {"adhA": .01}, "anchorA": {"anchorBase": 1.0}, "anchorBase": {"anchorA": 1.0}}:
        raise ValueError("The drawing requires A cells to adhere to the base and, weakly, to each other")
    return config


def reach(signal):
    """Decay length of a signal's steady field, sqrt(D/k), in cell diameters."""
    config = configuration()
    field = config["world"]["fields"][signal]
    return np.sqrt(field["diffusion"] / field["decay"]) / (2 * config["types"]["A"]["physics"]["cell_radius"])


def received(signal, distance):
    """Steady level around one secreting cell, relative to its own edge. Distance in cell diameters."""
    return k0(np.maximum(distance, .5) / reach(signal)) / k0(.5 / reach(signal))


def mix(color, amount):
    return tuple(1 + (np.array(to_rgb(color)) - 1) * amount)


def cell(ax, x, y, radius, fill=A, *, lw=.6, zorder=3):
    ax.add_patch(Circle((x, y), radius, fc=fill, ec=d.INK, lw=lw, zorder=zorder))


ANY = "#e9eef0"                         # A cell of either type, as the key of B says.


def halo(ax, x, y, signal):
    """Steady level of a signal around one secreting cell, on the scale of that cell and faded at the rim."""
    for r in np.linspace(HALO, SENDER, 60):
        fade = np.clip((HALO - r) / (.3 * HALO), 0, 1)
        level = received(signal, r / (2 * SENDER)) * fade
        ax.add_patch(Circle((x, y), r, fc=mix(COLOR[signal], level), ec="none", lw=0, zorder=2))
    cell(ax, x, y, SENDER, ANY)


def secrete(ax, x, y):
    for signal, center in HALOS.items():
        halo(ax, center, y, signal)
        named(ax, center, y + HALO + 4.9, signal, signal)


def named(ax, center, baseline, signal, words):
    """A caption that opens with the signal's token."""
    start = center - (page.width(ax, words) + 6) / 2
    d.signal(ax, (start + 1.8, baseline - 2.1), SIGNALS[signal], size=3.9)
    page.text(ax, start + 6, baseline, words)


def sense(ax, x, y):
    """A cell of either type where both signals slope. No arrow, which reads as movement."""
    w, h, steps = 36, 21, 36
    for signal, top in (("secA", y - h/2), ("secD", y)):
        for i in range(steps):
            ax.add_patch(Rectangle((x - w/2 + i*w/steps, top), w/steps + .1, h/2, lw=0, zorder=1,
                                   fc=mix(COLOR[signal], .03 + .87 * (i / (steps - 1)) ** 1.5)))
    cell(ax, x, y, 5, ANY)


def adhere(ax, x, y):
    """The two adhesions of the task: A to A, and A to the base."""
    r, step = 5, 9
    half = np.sqrt(r**2 - (step / 2)**2)
    for i, fill in enumerate((A, A, BASAL)):
        cell(ax, x + (i - 1) * step, y, r, fill)
    for contact in (x - step/2, x + step/2):
        ax.plot([contact] * 2, [y - half, y + half], color=d.INK, lw=2.2, zorder=6, solid_capstyle="round")


def move(ax, x, y):
    cell(ax, x - 7.5, y, 5)
    notched_arrow(ax, (x - .5, y), (x + 12.5, y), head=3.8, lw=.8, color="black")


CAPTIONS = {"Secrete": ("Secrete diffusing signals", "secD spreads 10× farther"),
            "Sense": ("Sense level", "and gradient"), "Adhere": ("Adhere on contact",)}


def capabilities(ax):
    """B: the spatial capabilities given to the cells. Division and death are left to the legend."""
    assert abs(reach("secD") / reach("secA") - 10) < 1e-6, "The caption gives the ratio of ranges as 10"
    page.text(ax, B_CENTER, B1, "Spatial capabilities of cells in task", align="center")
    for verb, paint in [("Secrete", secrete), ("Sense", sense), ("Adhere", adhere), ("Move", move)]:
        column, row = TILES[verb]
        middle, baseline = TILE_ROWS[row]
        paint(ax, COLUMNS[column], middle)
        for i, line in enumerate(CAPTIONS.get(verb, (verb,))):
            page.text(ax, COLUMNS[column], baseline + i*page.LEADING, line, align="center",
                      style="normal" if line.startswith("secD") else "italic")
    # Whose capability it is. Cyan and mauve are explained by the key of A.
    key = [(ANY, "Either cell type"), (A, "Type A only")]
    x = B_CENTER + 2.9 - (sum(page.width(ax, words) + 8.4 for _, words in key) + 10.6) / 2
    for fill, words in key:
        cell(ax, x, FEET[0] - 2.1, 2.9, fill)
        page.text(ax, x + 5.5, FEET[0], words)
        x += page.width(ax, words) + 19


def stalk(ax):
    """F: the turnover schematic on a narrower lattice, with its glyphs, sites and callouts."""
    configuration()
    x0, y0, pitch = BASE

    def point(x, y):
        return x0 + pitch * x, y0 - pitch * y

    ax.plot(*zip(point(-11.6, -.62), point(12.1, -.62)), color="#9aa1ab", lw=1.6, solid_capstyle="butt", zorder=1)
    kinds = {**dict.fromkeys(turnover.DAUGHTERS, "daughter"), **dict.fromkeys(turnover.DEATHS, "death"),
             **dict.fromkeys(turnover.SPARED_LINKS, "link")}
    for row, columns in enumerate(turnover.ROWS):
        for col in columns:
            turnover.cell(ax, point(col + .5*(row % 2), row*turnover.RISE), kinds.get((col, row), "cell"), pitch)
    for (x, y), kind in turnover.DETACHED:
        turnover.cell(ax, point(x + DRIFT[0], y + DRIFT[1]), kind, pitch)
    notched_arrow(ax, point(-2, 2.9), point(-2, 7.4), head=3.8, lw=.65)

    def callout(name, words, target, line):
        """Text at its place in the layout, joined to its target from the middle of one of its lines."""
        x, y = CALLOUTS[name]
        page.text(ax, x, y, words)
        height = y + line*page.LEADING - 2.1
        start = x - 2 if target[0] < x else x + page.width(ax, words.split("\n")[line]) + 2
        ax.plot([start, target[0]], [height, target[1]], color=turnover.LEADER, lw=.45, zorder=1)
        ax.add_patch(Circle(target, .8, fc=turnover.LEADER, ec="none", zorder=5))

    callout("tip", "Distal cells (low secD)\ndivide and rarely die,\nleading to tip growth",
            point(-.46, 12*turnover.RISE), 2)
    callout("stalk", "Cell division and\nmovement drive\nupward growth", point(-2, 4.9), 1)
    death_x, death_y = (site + drift for site, drift in zip(turnover.DETACHED_DEATH, DRIFT))
    callout("detached", "Cells with no\ntissue contact\n(low secA) die off", point(death_x + turnover.CELL_RADIUS, death_y), 2)
    callout("link", "Linking cells are\nselectively protected\nto avoid detachment", point(.44, 6*turnover.RISE + .16), 2)
    callout("flank", "Flanks and edges\nare pruned", point(2 + turnover.CELL_RADIUS, 4*turnover.RISE), 0)
    key = (("daughter", "Daughter"), ("death", "Death"), ("link", "Spared link"))
    x = x0 - (sum(page.width(ax, words) + 5.3 for _, words in key) + 22) / 2 + 3
    for kind, words in key:
        turnover.cell(ax, (x, FEET[1] - 2), kind, pitch=6.4)
        page.text(ax, x + 5.3, FEET[1], words)
        x += 5.3 + page.width(ax, words) + 11
