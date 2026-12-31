# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Generate the Figure 1A design question, alone and beside the Turing example.

Run in the BioMARL Python environment. Coordinates and type sizes are in points.
"""
import argparse
from math import hypot
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
from matplotlib.path import Path as BezierPath

from biomarl.viz import plotting
from biomarl.viz.task_diagram import CELL_FILLS, INK

OUT = Path(__file__).resolve().parent
MAIN_FIGURES = OUT.parents[1]
sys.path.insert(0, str(MAIN_FIGURES))
from fig1_cell_ligands.draw import notched_arrow
from fig3a_spatial_mechanics.draw_schematics import label, line, ring
from turing_reaction_diffusion import draw as turing

BEHAVIORS_WIDTH, CIRCUITS_WIDTH, HEIGHT = 71, 48, 90
WIDTH = BEHAVIORS_WIDTH + CIRCUITS_WIDTH
ACT, INH = turing.ACT, turing.INH
CELL_RADIUS, CELL_STROKE = 2.75, .5
CIRCUIT_FILLS = {**CELL_FILLS, "C": "#f3d98e"}

# One behavior per line. Survey IDs refer to the Figure 1 manifest.
FIRST_TASK_BASELINE, TASK_LINE_SPACING = 27.5, 8.0
BEHAVIORS = [
    "Cell sorting,",             # 003
    "Tissue homeostasis,",       # 037
    "Wound closure,",            # 053
    "Immune surveillance,",      # 123
    "Signaling waves,",          # 022
    "Branching morphogenesis,",  # 103
    "Collective chemotaxis ...", # 039
]


def cell(ax, x, y, kind, *, neighbors=()):
    """Draw one letter per group, with same-type neighbors behind it."""
    for dx, dy in neighbors:
        ring(ax, x + dx, y + dy, 2.15, fill=CIRCUIT_FILLS[kind], lw=.4)
    ring(ax, x, y, CELL_RADIUS, fill=CIRCUIT_FILLS[kind], lw=CELL_STROKE)
    label(ax, x, y, kind, fontsize=3.8, color=INK)


def activate(ax, start, tip, controls=(), *, head=2.45):
    notched_arrow(ax, start, tip, controls=controls, head=head, color=turing.LINK, lw=.51)


def inhibit(ax, start, target_center, controls=()):
    """Leave 1.5 pt of white space between the T-bar and the cell outline."""
    previous = controls[-1] if controls else start
    dx, dy = target_center[0]-previous[0], target_center[1]-previous[1]
    length = hypot(dx, dy)
    ux, uy = dx/length, dy/length
    bar_width = .8
    distance = CELL_RADIUS + CELL_STROKE/2 + 1.5 + bar_width/2
    x, y = target_center[0]-distance*ux, target_center[1]-distance*uy
    codes = [BezierPath.CURVE4] * 3 if controls else [BezierPath.LINETO]
    shaft = BezierPath([start, *controls, (x, y)], [BezierPath.MOVETO, *codes])
    ax.add_patch(PathPatch(shaft, fill=False, ec=turing.LINK, lw=.52, zorder=4))
    line(ax, [(x-1.65*uy, y+1.65*ux), (x+1.65*uy, y-1.65*ux)], color=turing.LINK, lw=bar_width)


def candidate_circuits(ax):
    # Put the extra cells on the sides away from the ligand and arrows.
    for x, y, kind, back_dx in [(9, 28.6, "A", -3.6), (37.5, 21.7, "B", 3.6),
                                (37.5, 35.5, "C", 3.6)]:
        cell(ax, x, y, kind, neighbors=[(back_dx, -2), (back_dx, 2)])
    notched_arrow(ax, (12, 28.6), (18.5, 28.6), color=INK, head=3.2, lw=.49)
    turing.ligand_cluster(ax, 22.3, 28.6, ACT)
    activate(ax, (25.4, 27.5), (33.5, 23.1), [(28.3, 26.9), (29.7, 24.5)], head=3.8)
    activate(ax, (25.4, 29.7), (33.5, 34.1), [(28.3, 30.3), (29.7, 32.7)], head=3.8)

    # Mutual inhibition between two cells.
    cell(ax, 5, 48.5, "A")
    cell(ax, 19.5, 46.8, "A")
    inhibit(ax, (5.9, 45.8), (19.5, 46.8), [(8.2, 40.2), (14, 39.8)])
    inhibit(ax, (18.8, 49.5), (5, 48.5), [(16.7, 55.7), (10.5, 55.5)])

    # Activation cycles through the three cell types.
    cell(ax, 33, 44, "B", neighbors=[(-3.5, -.7)])
    cell(ax, 43, 50, "C", neighbors=[(2.4, -2.5)])
    cell(ax, 34.2, 58.2, "A", neighbors=[(-2.9, 2.6)])
    activate(ax, (35.4, 45.4), (40.2, 48.3))
    activate(ax, (41, 52), (36.5, 56))
    activate(ax, (33.8, 55.4), (32.8, 47.1))

    # An autocrine activation loop and a secreted inhibitory signal.
    cell(ax, 15.5, 69, "B", neighbors=[(.6, 3.6)])
    cell(ax, 38, 66.8, "A", neighbors=[(3.5, 1.2)])
    activate(ax, (12.9, 69.9), (14.3, 66.2), [(3.4, 71.3), (9.2, 59.4)])
    notched_arrow(ax, (18.5, 68.6), (23.3, 68), color=INK, head=2.2, lw=.49)
    turing.ligand_cluster(ax, 26, 67.8, INH)
    inhibit(ax, (28.4, 67.6), (38, 66.8))


def design_problem(fig):
    words = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    words.set_axis_off()
    label(words, WIDTH/2, 9.6, "Multicellular circuit design problem",
          va="baseline", fontsize=6, color="black")
    for line_index, behavior in enumerate(BEHAVIORS):
        baseline = FIRST_TASK_BASELINE + line_index * TASK_LINE_SPACING
        label(words, 2, baseline, behavior, align="left", va="baseline", fontsize=6, color="black")
    arrow_start, arrow_end = BEHAVIORS_WIDTH - 12, BEHAVIORS_WIDTH - 1
    label(words, (arrow_start + arrow_end)/2, 39, "?", fontsize=8.6, color="black")
    notched_arrow(words, (arrow_start, 45), (arrow_end, 45), head=3.6, color="black", lw=.65)

    circuits = fig.add_axes((BEHAVIORS_WIDTH/WIDTH, 0, CIRCUITS_WIDTH/WIDTH, 1),
                            xlim=(0, CIRCUITS_WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    circuits.set_axis_off()
    candidate_circuits(circuits)
    label(circuits, 17, 82, "Cell types", align="right", fontsize=5, color="black")
    for x, kind in [(22.5, "A"), (30, "B"), (37.5, "C")]:
        cell(circuits, x, 82, kind)
    label(circuits, 45, 82, "...", fontsize=5, color="black")


def main(insert_only=False):
    plotting.apply_style()
    plotting.set_plot_params(font_family="Helvetica", font_size=6)
    mpl.rcParams.update({"font.family": "Helvetica", "svg.fonttype": "none",
                         "svg.hashsalt": "fig1-design-problem", "savefig.bbox": None})
    formats = ("svg", "pdf", "png")
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
    design_problem(fig)
    plotting.save_figure(fig, OUT / "design_problem", formats=formats, dpi=600)

    if insert_only:
        return

    gap, letter_margin = 4, turing.INVERSE_DESIGN_HEADROOM
    width, height = WIDTH + gap + turing.ROW_WIDTH, HEIGHT + letter_margin
    fig = plt.figure(figsize=(width/72, height/72))
    grid = fig.add_gridspec(2, 3, width_ratios=[WIDTH, gap, turing.ROW_WIDTH],
                            height_ratios=[letter_margin, HEIGHT], wspace=0, hspace=0)
    design_problem(fig.add_subfigure(grid[1, 0]))
    turing.draw_row(fig.add_subfigure(grid[:, 2]), turing.row_drawings(no_legend=True),
                    height, inverse_design=True)
    fig.text(1.5/width, 1-1.5/height, "A", fontsize=12, va="top", weight="bold", color="black")
    plotting.save_figure(fig, OUT / "figure1a", formats=("svg", "pdf"), dpi=600, close=False)
    plotting.save_figure(fig, OUT / "figure1a", formats=("png",), dpi=600, transparent=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--insert-only", action="store_true", help="Draw the standalone manuscript panel")
    main(insert_only=parser.parse_args().insert_only)
