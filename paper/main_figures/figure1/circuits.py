# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Glyphs of the cellular capabilities in A, and the cell colors of A and B."""
from matplotlib.patches import Circle

from biomarl.viz import task_diagram as d

from framework_drawings import marks

CAPABILITIES = ["Divide", "Die", "Differentiate", "Move", "Secrete", "Sense"]
PALE, BLUE = ("#e9eef0", "#87949b"), (d.CELL_FILLS["A"], d.INK)     # A cell, and one that has differentiated.
BASE = (d.CELL_FILLS["B"], d.INK)                                    # The other cell type, and the base of a tissue.
RISE = .87                                                           # Height of a row of packed cells, in their pitch.


def cell(ax, x, y, colors=PALE):
    ax.add_patch(Circle((x, y), 2.9, fc=colors[0], ec=colors[1], lw=.6, zorder=3))


def act(ax, start, end):
    """A black arrow: something a cell does."""
    d.dart(ax, start, end, head=2.9, lw=.65, color=d.INK)


def divide(ax, x, y):
    marks.proliferation(ax, x + 3.6, y - 2.8, .78)


def die(ax, x, y):
    marks.death(ax, x, y, .72)


def signal(ax, x, y):
    for dx, dy in ((-1.9, .9), (1.9, .9), (0, -1.9)):
        marks.ligand(ax, x + dx, y + dy, 1.2, zorder=3)


def capability(ax, x, y, verb):
    if verb == "Divide":
        divide(ax, x, y)
    elif verb == "Die":
        die(ax, x, y)
    elif verb == "Secrete":
        cell(ax, x - 5.4, y)
        act(ax, (x - 2, y), (x + 3, y))
        signal(ax, x + 6.8, y)
    elif verb == "Sense":
        signal(ax, x - 6.8, y)
        act(ax, (x - 3, y), (x + 2, y))
        cell(ax, x + 5.4, y)
    elif verb == "Move":
        cell(ax, x - 3.2, y)
        act(ax, (x + .4, y), (x + 6.4, y))
    else:
        cell(ax, x - 6, y)
        act(ax, (x - 2.5, y), (x + 2.5, y))
        cell(ax, x + 6, y, BLUE)
