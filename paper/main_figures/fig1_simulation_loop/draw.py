# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the compilation inputs and the default Teloscope simulation timestep.

Run this script in the BioMARL environment to export the transparent SVG, PDF
and PNG. Cells i and j sense the same well-mixed fields and use the policies
for types A and B, respectively. The stores, ligand exchange and fates are illustrative.
The loop follows the environment step with field substepping disabled.
"""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from biomarl.viz import plotting
from biomarl.viz import task_diagram as d

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from fig1_cell_ligands.draw import CHANNELS, UNITS_PER_POINT, notched_arrow


WIDTH, HEIGHT = 216, 126
GREEN, PURPLE, GOLD = "#51b07a", "#9a53a1", "#e9a423"


def label(ax, x, y, value, *, align="center"):
    return d.label(ax, (x, y), value, align=align, color="black")


def arrow(ax, start, end):
    notched_arrow(ax, start, end, head=3.4, lw=.65, color=d.INK)


def elbow(ax, points):
    """Keep the manuscript arrowhead on the last segment of a bent connector."""
    ax.plot(*zip(*points[:-1]), color=d.INK, lw=.65, solid_capstyle="round",
            solid_joinstyle="round", zorder=2)
    arrow(ax, points[-2], points[-1])


def bracket(ax, x, top, bottom, tick):
    ax.plot([x+tick, x, x, x+tick], [top, top, bottom, bottom],
            color=d.MUTED, lw=.45, solid_capstyle="butt")


def configuration_document(ax, x, y):
    ax.add_patch(Rectangle((x, y), 9, 13, fc="none", ec=d.INK, lw=.65))
    for dy, length in [(3.5, 6), (6.5, 4), (9.5, 5.5)]:
        ax.plot([x+1.5, x+1.5+length], [y+dy, y+dy], color=d.MUTED, lw=.55)


def setup(ax):
    configuration_document(ax, 4, 8)
    label(ax, 16, 14.5, "Environment\nconfiguration", align="left")
    label(ax, 57, 14.5, "+")
    label(ax, 88, 7.2, "Frozen policy weights\nby cell type")
    for x, name, color, values in [
        (67, "A", "#3899af", (.3, .85, .6, .8, .4, .55)),
        (92, "B", "#a16c9d", (.8, .35, .55, .45, .9, .3)),
    ]:
        for idx, opacity in enumerate(values):
            row, col = divmod(idx, 3)
            ax.add_patch(Rectangle((x+col*3, 16+row*3), 3, 3, facecolor=color,
                                   alpha=opacity, edgecolor="none"))
        ax.add_patch(Rectangle((x, 16), 9, 6, facecolor="none", edgecolor=d.INK, lw=.5))
        label(ax, x+15, 19, rf"$\theta_{{{name}}}$")
    label(ax, 127, 21, "Compile")
    arrow(ax, (116, 15), (138, 15))
    d.population_snapshot(ax, (142, 8), 17, world_size=(15, 22),
                          positions={"A": [(4.3, 5), (10.7, 12)], "B": [(5.1, 17)]},
                          radii={"A": 2.3, "B": 2.3})
    label(ax, 162, 14.5, "Multicellular\nagent-based model", align="left")


def policy_glyph(ax, y, cell_type):
    inputs = [(63, y+v) for v in (-2.4, 2.4)]
    hidden = [(69, y+v) for v in (-4.2, 0, 4.2)]
    outputs = [(75, y+v) for v in (-2.4, 2.4)]
    edges = [(a, b) for left, right in [(inputs, hidden), (hidden, outputs)]
             for a in left for b in right]
    ax.add_collection(LineCollection(edges, colors="#99a4aa", linewidths=.45, zorder=1))
    for xy in [*inputs, *hidden, *outputs]:
        ax.add_patch(Circle(xy, 1.25, facecolor=d.CELL_FILLS[cell_type],
                            edgecolor=d.INK, linewidth=.45, zorder=3))
    label(ax, 69, y+11.4, rf"$\theta_{{{cell_type}}}$")


def external_ligands(ax, x, center_y):
    """The vector of external ligands. Returns its right edge."""
    width, row_height = 27.1/UNITS_PER_POINT, 44.5/UNITS_PER_POINT
    top = center_y - 1.5*row_height
    for row, (index, _, _, label_color, fill) in enumerate(CHANNELS):
        ax.add_patch(Rectangle((x, top + row*row_height), width, row_height, facecolor=fill,
                               edgecolor="black", linewidth=1, joinstyle="miter"))
        d.label(ax, (x - 3.3, top + (row + .5)*row_height), "c" + "₁₂₃"[int(index) - 1],
                align="right", color=label_color)
    for offset in (146.5, 156, 165.5):
        ax.add_patch(Circle((x + width/2, top + offset/UNITS_PER_POINT), 2.65/UNITS_PER_POINT,
                            facecolor="black", edgecolor="none"))
    return x + width


def sense_and_act(ax, y, cell_index, cell_type, vector_right, vector_y):
    """One cell senses the shared external ligands, and its policy chooses its actions."""
    side = 1 if y > vector_y else -1
    label(ax, 46, y + 8.6*side, rf"Cell ${cell_index}$")
    d.cell(ax, (46, y), cell_type, radius=4.9)
    arrow(ax, (vector_right + 1.2, vector_y + 3.8*side), (40.4, y - 1.9*side))
    arrow(ax, (52.5, y), (60, y))
    policy_glyph(ax, y, cell_type)
    arrow(ax, (78, y), (83, y))
    label(ax, 90, y, rf"$a_{{{cell_index},t}}$")


def update_cell(ax, y, cell_type, store_levels, secretion_size, fate):
    fill = d.CELL_FILLS[cell_type]
    cell_radius = 5.1
    arrow(ax, (97, y), (106, y))
    d.cell(ax, (114, y), radius=cell_radius, fill=fill)
    for dx, level, color in zip((-3, -.75, 1.5), store_levels, (GREEN, PURPLE, GOLD)):
        height = .7 * level
        ax.add_patch(Rectangle((114+dx, y+2.45-height), 1.5, height, facecolor=color,
                               edgecolor="none", zorder=4))

    d.cell(ax, (143, y+1), radius=cell_radius, fill=fill)
    start = (146.5, y-.5)
    tip = (start[0] + 14*secretion_size, start[1] - 6*secretion_size)
    notched_arrow(ax, start, tip, head=6.2*secretion_size, lw=2*secretion_size, color=GREEN)
    notched_arrow(ax, (159, y+8), (148, y+3.5), head=3.8, lw=1.1, color=PURPLE)

    if fate == "Division":
        d.division(ax, (178, y), fill=fill)
    else:
        d.loss(ax, (178, y))
    label(ax, 187, y, fate, align="left")


def next_step(ax):
    # On the default path, lifecycle eligibility uses the existing division timer.
    # The timer advances after events and resets in dividing parents and newborns.
    bracket(ax, 210, 62, 97, -2)
    elbow(ax, [(210, 79.5), (212.5, 79.5), (212.5, 112), (186, 112)])
    ax.add_patch(Circle((179, 112), 4.6, fc="none", ec=d.INK, lw=.65))
    ax.plot([179, 179, 181.6], [108.7, 112, 113], color=d.INK, lw=.65)
    label(ax, 152, 112, "Advance\ncell cycle timers")
    arrow(ax, (129, 112), (112, 112))
    label(ax, 92, 112, "Decay fields")
    bracket(ax, 13.5, 62, 97, 2)
    elbow(ax, [(73, 112), (3.5, 112), (3.5, 79.5), (13.5, 79.5)])
    label(ax, 37, 118.5, "Next timestep")


def draw_loop(ax):
    d.canvas(ax, WIDTH, HEIGHT)
    setup(ax)
    ax.add_patch(Rectangle((.75, 39), WIDTH-1.5, 85, facecolor="none",
                           edgecolor=d.MUTED, linewidth=.6, linestyle=(0, (5, 3)),
                           zorder=0))
    label(ax, WIDTH/2, 32, "Simulation loop")
    elbow(ax, [(187, 23), (187, 32), (131, 32)])
    heading_y = 49.5
    for x, text in [(34, "Sensed ligands"), (69, "Policy"), (90, "Actions"),
                    (152, "Update ligand stores,\nligand exchange, and cell fate")]:
        label(ax, x, heading_y, text)
    # Both cells sense one vector of external ligands, drawn midway between them.
    vector_y = 79.5
    vector_right = external_ligands(ax, 25, vector_y)
    for y, idx, cell_type, stores, secretion_size, fate in [
        (68, "i", "A", (7, 2.5, 4.5), 1.0, "Division"),
        (91, "j", "B", (2.5, 6.5, 3.5), .5, "Death"),
    ]:
        sense_and_act(ax, y, idx, cell_type, vector_right, vector_y)
        update_cell(ax, y, cell_type, stores, secretion_size, fate)
    label(ax, 114, 103, "C₁, C₂, C₃")
    next_step(ax)


def main(out=OUT, formats=("svg", "pdf", "png")):
    with mpl.rc_context():
        d.apply_style()
        fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
        ax = fig.add_axes((0, 0, 1, 1))
        draw_loop(ax)
        plotting.save_figure(fig, out / "simulation_loop", formats=formats,
                             transparent=True, dpi=600)


if __name__ == "__main__":
    main()
