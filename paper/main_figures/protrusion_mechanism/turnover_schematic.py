# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cell turnover in a maturing stalk, drawn on the supplied hexagonal lattice."""

from math import sqrt

from matplotlib.patches import Circle

from fig1_cell_ligands.draw import UNITS_PER_POINT as FIG1_UNITS_PER_POINT
from fig1_cell_ligands.draw import notched_arrow


TURNOVER_WIDTH, TURNOVER_HEIGHT = 162, 99  # Manuscript points.
RISE = sqrt(3) / 2
CELL_PITCH = 6.1
CELL_RADIUS = .46  # In lattice diameters.
CELL_FILL, CELL_EDGE = "#e6e8ec", "#aab1bb"
# Green and charcoal keep clear of the blue and red that Figure 3F uses for steering direction,
# and of the amber and violet of secA and secD.
BIRTH_FILL, BIRTH_EDGE = "#bfe3cf", "#2e9360"
DEATH_FILL, DEATH_EDGE = "#f4f5f7", "#4a525c"
LEADER = "#5b626b"
TEXT = dict(fontfamily="Helvetica", fontsize=6, fontweight="normal", fontstyle="normal",
            color="#000000", ha="left", linespacing=1.23)

# Occupied columns from the basal sheet (row 0) to the apex (row 12).
ROWS = (
    range(-11, 12), range(-11, 12), (-10, -9, -6, -2, -1, 0, 1, 2, 6, 7, 10),
    (-2, -1, 0, 1), (-1, 0, 1, 2), (-1, 0), (-1, 0), (-1, 0), (-1, 0, 1),
    (-1, 0), (-1, 0, 1), (-1, 0), (0,),
)
DAUGHTERS = {(0, 12), (-1, 10), (0, 9), (-4, 1), (7, 1), (-10, 2)}
DEATHS = {(2, 4), (-1, 6), (1, 8), (-8, 1), (4, 1), (9, 1), (-6, 2)}
SPARED_LINKS = {(0, 6), (0, 5)}
# The detached cluster is turned a quarter-turn so its dying cell faces the label.
DETACHED_DEATH = (3.25, 9.25)
DETACHED = ((DETACHED_DEATH, "death"), ((2.8, 10.2), "loose"), ((2.2, 9.75), "loose"))


def cell(ax, center, kind, pitch=CELL_PITCH):
    """Use the same glyphs in the tissue and its legend."""
    x, y = center
    radius = CELL_RADIUS * pitch
    if kind == "daughter":
        ax.add_patch(Circle(center, radius, fc=BIRTH_FILL, ec=BIRTH_EDGE, lw=.7, zorder=2))
        ax.add_patch(Circle(center, .15 * pitch, fc=BIRTH_EDGE, ec="none", zorder=3))
    elif kind == "death":
        ax.add_patch(Circle(center, radius, fc=DEATH_FILL, ec=DEATH_EDGE, lw=.6,
                            ls=(0, (2, 1.4)), zorder=2))
        arm = .24 * pitch
        for dy in (-arm, arm):
            ax.plot([x - arm, x + arm], [y - dy, y + dy], color=DEATH_EDGE, lw=.9,
                    solid_capstyle="round", zorder=3)
    elif kind == "link":
        ax.add_patch(Circle(center, .41 * pitch, fc=CELL_FILL, ec="#1a1a1a", lw=1.3, zorder=3))
    elif kind == "loose":
        ax.add_patch(Circle(center, radius, fc="#f3f4f6", ec=CELL_EDGE, lw=.6,
                            ls=(0, (2, 1.4)), zorder=2))
    else:
        ax.add_patch(Circle(center, radius, fc=CELL_FILL, ec=CELL_EDGE, lw=.5, zorder=2))


def callout(ax, x, y, caption, start_x, target):
    ax.text(x, y, caption, va="top", **TEXT)
    target_x, target_y = target
    ax.plot([start_x, target_x], [target_y, target_y], color=LEADER, lw=.45,
            solid_capstyle="round", zorder=1)
    ax.add_patch(Circle(target, .82, fc=LEADER, ec="none", zorder=5))


def maturing_stalk_turnover(ax):
    """Map the lattice into print points so typography and arrowheads stay at manuscript size."""
    def point(x, y):
        return (79 + CELL_PITCH * x, 74.5 - CELL_PITCH * y)

    ax.plot(*zip(point(-11.6, -.62), point(12.1, -.62)), color="#9aa1ab", lw=1.6,
            solid_capstyle="butt", zorder=1)
    kinds = dict.fromkeys(DAUGHTERS, "daughter")
    kinds.update(dict.fromkeys(DEATHS, "death"))
    kinds.update(dict.fromkeys(SPARED_LINKS, "link"))
    for row, columns in enumerate(ROWS):
        for col in columns:
            center = point(col + .5 * (row % 2), row * RISE)
            cell(ax, center, kinds.get((col, row), "cell"))
    for center, kind in DETACHED:
        cell(ax, point(*center), kind)

    # Both arrows use twice Figure 1's 16-unit head length at the same shaft width.
    arrow_style = dict(head=2 * 16 / FIG1_UNITS_PER_POINT, lw=.55)
    movement_x = -2
    notched_arrow(ax, point(movement_x, 2.9), point(movement_x, 7.4), **arrow_style)

    left, right = 2.8, 105
    callout(ax, left, 8.4,
            "Distal cells (low secD)\ndivide and rarely die,\nleading to tip growth",
            64, point(-.45, 12 * RISE + .08))
    callout(ax, left, 36.5,
            "Cell division and\nmovement drive\nupward growth",
            48, point(movement_x, 4.7))
    death_x, death_y = DETACHED_DEATH
    callout(ax, right + 2.5, 2.5,
            "Cells with no\ntissue contact\n(low secA) die off",
            right, point(death_x + CELL_RADIUS, death_y))
    callout(ax, right, 26,
            "Linking cells are\nselectively protected\nto avoid detachment",
            right - 3, point(.44, 6 * RISE + .16))
    callout(ax, right, 48.6, "Flanks and edges\nare pruned",
            right - 3, point(2 + CELL_RADIUS, 4 * RISE))

    legend_y = 91.5
    # Center the 6 pt Helvetica letterforms on the symbols using a shared baseline.
    legend_baseline = legend_y + 1.82
    for x, kind, label in ((4.8, "daughter", "Daughter"), (40, "death", "Death"),
                           (67.5, "link", "Spared link")):
        cell(ax, (x, legend_y), kind, pitch=6.5)
        ax.text(x + 5.5, legend_baseline, label, va="baseline", **TEXT)
    notched_arrow(ax, (107, legend_y), (116, legend_y), **arrow_style)
    ax.text(119, legend_baseline, "Cell movement", va="baseline", **TEXT)
