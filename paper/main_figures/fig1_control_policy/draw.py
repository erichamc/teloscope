# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the Figure 1 cell-type-specific neural policy in manuscript points.

Run `python draw.py` in the BioMARL environment to export the transparent panel.
The three sensed external ligand concentrations feed two illustrative hidden
layers. Each ligand action stands for a family of outputs indexed by ligand.
"""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from biomarl.viz import plotting

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from fig1_cell_ligands.draw import CHANNELS, notched_arrow
from fig1_simulation_loop.draw import arrow, configuration_document


WIDTH, BODY_HEIGHT = 100, 78
HEADER_HEIGHT = 36
HEADING_BASELINE = 7
EDGE = "#a1aaae"
INK = "#25343b"
ACTIONS = ("Divide", "Die", "Produce Cᵢ", "Decay Cᵢ", "Secrete Cᵢ", "Uptake cᵢ")


def vertical_ellipsis(ax, x, first_y):
    for offset in (0, 1.8, 3.6):
        ax.add_patch(Circle((x, first_y + offset), .42, facecolor=INK, edgecolor="none"))


def external_ligands(ax):
    """Draw the three sensed concentrations in the companion panel's colors."""
    x, width, pitch = 22, 4.8, 6.7
    for row, word in enumerate(("Sensed", "external", "ligands")):
        ax.text(x, HEADING_BASELINE + 6.5*row, word, ha="center", va="baseline")
    terminals = []
    for row, (index, _, _, label_color, fill) in enumerate(CHANNELS):
        y = 38.5 + (row - 1)*pitch
        ax.text(x-1.7, y, f"$c_{{{index},t}}$", ha="right", va="center", color=label_color)
        ax.add_patch(Rectangle((x, y-pitch/2), width, pitch, facecolor=fill,
                               edgecolor="black", linewidth=.65, zorder=3))
        terminals.append((x+width, y))
    vertical_ellipsis(ax, x + width/2, terminals[-1][1] + pitch/2 + 2.6)
    return terminals


def connect_layers(ax, sources, targets):
    edges = [(source, target) for source in sources for target in targets]
    ax.add_collection(LineCollection(edges, colors=EDGE, linewidths=.35, zorder=1))


def draw_policy(ax):
    ax.set(xlim=(0, WIDTH), ylim=(BODY_HEIGHT, -HEADER_HEIGHT), aspect="equal")
    ax.set_axis_off()
    configuration_document(ax, 17, -33)
    ax.text(30, -26.5, "Configurable sensing\nand action channels", ha="left", va="center")
    arrow(ax, (WIDTH/2, -18), (WIDTH/2, -10))
    ax.text(WIDTH/2, -5, r"Cellᵢ neural network control policy $\theta$", ha="center", va="center")
    ax.text(WIDTH-4.8, HEADING_BASELINE, "Actions at time", ha="right", va="baseline")
    ax.text(WIDTH-1.5, HEADING_BASELINE, "t", ha="right", va="baseline", fontstyle="italic")

    previous = external_ligands(ax)
    for x in (39.4, 47.4):
        layer = [(x, 20.5 + 9*row) for row in range(5)]
        connect_layers(ax, previous, layer)
        for center in layer:
            ax.add_patch(Circle(center, 2.05, facecolor="#dbe2e7", edgecolor=INK,
                                linewidth=.6, zorder=3))
        previous = layer

    # The short arrows give the dense network edges one clear direction per output.
    output_x = 63.65
    outputs = [(output_x, 16 + 8.8*row) for row in range(len(ACTIONS))]
    connect_layers(ax, previous, [(x-7.4, y) for x, y in outputs])
    for (x, y), action in zip(outputs, ACTIONS):
        notched_arrow(ax, (x-7.4, y), (x-2.2, y), head=2.5, lw=.45, color=INK)
        ax.add_patch(Circle((x, y), 1.85, facecolor="white", edgecolor=INK,
                            linewidth=.6, zorder=3))
        ax.text(x+5, y, action, ha="left", va="center")
    vertical_ellipsis(ax, output_x, 64.4)


def main():
    with mpl.rc_context():
        plotting.apply_style()
        plotting.set_plot_params(font_family="Helvetica", font_size=6)
        mpl.rcParams.update({"font.family": "Helvetica", "text.color": "black",
                             "mathtext.fontset": "custom", "mathtext.it": "Helvetica:italic",
                             "mathtext.rm": "Helvetica",
                             "svg.fonttype": "none", "savefig.bbox": None})
        fig = plt.figure(figsize=(WIDTH/72, (BODY_HEIGHT + HEADER_HEIGHT)/72))
        draw_policy(fig.add_axes((0, 0, 1, 1)))
        plotting.save_figure(fig, OUT / "control_policy", formats=("svg", "pdf", "png"),
                             transparent=True, dpi=600)


if __name__ == "__main__":
    main()
