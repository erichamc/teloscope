# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw Figure 3A and its individual editable SVGs. Run in the BioMARL environment."""
import json
import sys
from math import cos, radians, sin
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle

from biomarl.viz import plotting
from biomarl.viz.task_diagram import CELL_FILLS, INK


OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from fig1_cell_ligands.draw import notched_arrow

HEIGHT = 83  # All coordinates are in manuscript points.
# The two field colors of these tiles are fixed here, apart from the survey ligand tokens.
SECRETED_LIGAND_COLOR, SECOND_LIGAND_COLOR = "#64a861", "#ce6453"
SURFACE_LIGAND_COLOR = "#875397"
STROKE = 0.85
HEADING_BASELINE = 16.55


def line(ax, points, *, lw=STROKE, ls="-", color=INK):
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=lw, ls=ls, solid_capstyle="round",
            solid_joinstyle="round", clip_on=False, zorder=4)


def ring(ax, x, y, radius, *, fill="white", lw=STROKE):
    ax.add_patch(Circle((x, y), radius, edgecolor=INK,
                        facecolor=fill, lw=lw, zorder=3))


def dot(ax, x, y, radius=0.8, *, color=INK):
    ring(ax, x, y, radius, fill=color, lw=0)


def arrow(ax, start, end, *, head=3.4, color=INK):
    notched_arrow(ax, start, end, head=head, color=color, lw=STROKE)


def label(ax, x, y, value, *, align="center", va="center", color=INK, **kwargs):
    ax.text(x, y, value, va=va, ha=align, color=color,
            linespacing=1.06, zorder=5, **kwargs)


def motion(ax):
    label(ax, 23, 38.5, "Cells", fontsize=5, color="#666666")
    for x, y, dx, dy in [(23, 28, 13, -8), (38, 44, -13, 8)]:
        ring(ax, x, y, 6)
        arrow(ax, (x, y), (x + dx, y + dy))


def diffusion(ax):
    # Show net flux away from a localized concentration maximum.
    for dx, dy in [(0, 0), (-3, -2), (2, -3), (3, 1), (-1, 4), (-4, 2),
                   (0, -6), (6, -3), (7, 4), (2, 8), (-8, 3), (-6, -6)]:
        dot(ax, 31 + dx, 35 + dy, 0.85, color=SECRETED_LIGAND_COLOR)
    for start, end in [((22, 29), (16, 24)), ((40, 29), (46, 24)),
                       ((40, 42), (46, 47)), ((22, 42), (16, 47))]:
        arrow(ax, start, end, head=2.8)


def cell_size(ax):
    for x, y, radius in [(21, 45, 5), (37, 29, 10)]:
        ring(ax, x, y, radius)
        dot(ax, x, y, 0.7)
        arrow(ax, (x, y), (x + radius, y), head=2.6)


def physical_contact(ax, center_x):
    radius = 9
    dx = radius * cos(radians(35))
    for end_x in (center_x - dx, center_x + dx):
        arrow(ax, (center_x, 20), (end_x, 20), head=2.8)
    for center, low, high in [(center_x-dx, 35, 325), (center_x+dx, 215, 505)]:
        outline = [(center + radius*cos(radians(a)), 35 + radius*sin(radians(a)))
                   for a in range(low, high + 1, 5)]
        line(ax, outline)
    half = radius*sin(radians(35))
    line(ax, [(center_x, 35-half), (center_x, 35+half)], lw=1.6)


CONFIG = (OUT.parents[1] / "supplement_analyses" / "protuberance_formation" / "policies"
          / "contact-v01" / "configs" / "experiment.json")


def passive_ab_potential(distance, cfg):
    """Effective U for fixed A–Base anchors, with U=0 beyond interaction reach.

    For the saved framework's overlap clamp, molecular adhesion acts only
    outside membrane overlap. dU/dd equals force toward the neighbor.
    """
    physics = cfg["biophysics"]
    surface = physics["surface_mechanics"]
    types = cfg["types"]
    touch = sum(types[name]["physics"]["cell_radius"] for name in ("A", "Base"))
    reach = touch + physics["adhesion_pad"]
    anchors = [types[name]["perturbations"]["mutations"]["surface"] for name in ("A", "Base")]
    assert all(a["min_value"] == a["max_value"] for a in anchors)
    affinity = surface["adhesion_affinity"]["anchorA"]["anchorBase"]
    adhesion = min(surface["max_pair_strength"], surface["adhesion_scale"] * affinity
                   * anchors[0]["min_value"] * anchors[1]["min_value"])
    assert surface["enabled"] and surface["repulsion_scale"] == 0 and physics["k_adhesion"] == 0
    # Integrate the clamped inward force separately on either side of touch.
    shell = np.maximum(reach - np.maximum(distance, touch), 0)
    overlap = np.maximum(touch - distance, 0)
    return physics["k_repulsion"] * overlap**2 / 2 - adhesion * shell**2 / (2 * reach)


def cell_contact(ax):
    physical_contact(ax, center_x=-1.5)
    cfg = json.loads(CONFIG.read_text())
    radius = cfg["types"]["A"]["physics"]["cell_radius"]
    touch = radius + cfg["types"]["Base"]["physics"]["cell_radius"]
    reach = touch + cfg["biophysics"]["adhesion_pad"]
    max_repulsion = abs(cfg["biophysics"]["k_repulsion"] * touch)
    # Integrating F/|F_rep,max| over d/r gives U/(r |F_rep,max|).
    energy_scale = radius * max_repulsion
    lo, hi = -0.72, 0.48  # Signed surface gap in cell radii.

    def x(gap_in_radii):
        return 33 + 47 * (gap_in_radii - lo) / (hi - lo)

    def y(relative_potential):
        return 29 - 107.5 * relative_potential

    gaps = np.unique(np.r_[np.linspace(lo, hi, 220), 0, (reach - touch) / radius])
    center_distances = touch + gaps * radius
    potential = 2 * passive_ab_potential(center_distances, cfg) / energy_scale
    line(ax, [(x(lo), 11), (x(lo), 46), (x(hi), 46)], lw=0.5)
    line(ax, [(x(lo), y(0)), (x(hi), y(0))], lw=0.45, ls=(0, (2, 2)))
    for d in (-0.4, 0, 0.4):  # Evenly spaced, so the tick labels keep clear of each other.
        line(ax, [(x(d), 46), (x(d), 46 + plotting.TICK_LENGTH)], lw=0.5)
        label(ax, x(d), 46 + plotting.TICK_LENGTH + plotting.TICK_PAD, f"{d:g}".replace("-", "−"), va="top")
    for u, value in [(0.1, "0.1"), (0, "0"), (-0.1, "−0.1")]:
        line(ax, [(x(lo)-plotting.TICK_LENGTH, y(u)), (x(lo), y(u))], lw=0.5)
        label(ax, x(lo)-plotting.TICK_LENGTH-plotting.TICK_PAD, y(u), value, align="right")
    label(ax, (x(lo) + x(hi)) / 2, HEADING_BASELINE, "Potential", va="baseline")
    line(ax, list(zip(x(gaps), y(potential))), lw=1.05)
    label(ax, (x(lo) + x(hi)) / 2, 60.5, "Distance")


def contact_sensing(ax):
    # At equal distances the two exposures share a scale, shown in units of one mark.
    for x in (16, 31, 46):
        ring(ax, x, 30, 7.5)
    # Space the ligand marks around each neighbor's membrane, starting at the top.
    for cx, count in [(16, 1), (46, 3)]:
        for i in range(count):
            a = radians(-90 + 360 * i / count)
            dot(ax, cx + 7.5 * cos(a), 30 + 7.5 * sin(a), 1.35, color=SURFACE_LIGAND_COLOR)
    label(ax, 16, 30, "1")
    label(ax, 46, 30, "3")
    label(ax, 31, HEADING_BASELINE, "Surface ligand", va="baseline")
    label(ax, 31, 45, "Sum = 4")
    label(ax, 29, 54, "Direction = ½")
    arrow(ax, (49, 54), (55, 54), head=2.3)


def local_sensing(ax):
    # Gradient directions share the sample location; the arc gives their angle.
    ring(ax, 26, 34, 11)
    dot(ax, 26, 34, 1.25)
    arrow(ax, (26, 34), (26, 10), color=SECRETED_LIGAND_COLOR)
    arrow(ax, (26, 34), (48, 21), color=SECOND_LIGAND_COLOR)
    ax.add_patch(Arc((26, 34), 31, 31, theta1=270, theta2=329,
                     color=INK, lw=0.6, zorder=4))
    label(ax, 36.5, 16, "θ")
    label(ax, 22, 6, "∇c₁", color=SECRETED_LIGAND_COLOR)
    label(ax, 51, 15, "∇c₂", color=SECOND_LIGAND_COLOR)
    label(ax, 31, 53.2, "Local fields", va="baseline")
    label(ax, 29.4, 59, "c₁", align="right", va="baseline", color=SECRETED_LIGAND_COLOR)
    label(ax, 30.2, 59, ",", va="baseline")
    label(ax, 32.6, 59, "c₂", align="left", va="baseline", color=SECOND_LIGAND_COLOR)


def differentiation(ax):
    ring(ax, 15, 35, 6.6)
    line(ax, [(23.5, 35), (28, 35)])
    arrow(ax, (28, 35), (38, 24))
    arrow(ax, (28, 35), (38, 46))
    ring(ax, 45, 20, 6.8, fill=CELL_FILLS["A"])
    ring(ax, 45, 50, 6.8, fill=CELL_FILLS["B"])


def programmed_killing(ax):
    # Membrane-tethered ligand (filled head) engages a receptor on the target.
    for x in (18, 45):
        ring(ax, x, 26, 6.7)
    line(ax, [(24.7, 26), (29, 26)], color=SURFACE_LIGAND_COLOR)
    dot(ax, 30.4, 26, 1.7, color=SURFACE_LIGAND_COLOR)
    line(ax, [(29, 22.7), (33.5, 24.1), (33.5, 27.9), (29, 29.3)], lw=1.1)
    line(ax, [(33.5, 26), (38.3, 26)])
    arrow(ax, (45, 35), (45, 43))
    ax.add_patch(Circle((45, 51), 6.7, fill=False, edgecolor=INK,
                        lw=0.65, ls=(0, (1.7, 2))))
    line(ax, [(42.4, 48.4), (47.6, 53.6)])
    line(ax, [(42.4, 53.6), (47.6, 48.4)])


def non_player_cells(ax):
    label(ax, 31, HEADING_BASELINE, "Fixed program", va="baseline")
    y = 35
    ring(ax, 25, y, 7.8)
    line(ax, [(19.5, y+1.8), (22, y+1.8), (22, y-2.4), (26.8, y-2.4),
              (26.8, y+1.8), (30.6, y+1.8)], lw=0.9)
    arrow(ax, (33, y-1.8), (40.7, y-5), head=2.6)
    arrow(ax, (33, y+1.8), (40.7, y+5), head=2.6)
    for dx, dy in [(18, -5.8), (21, -4.7), (18, 5.8), (21, 4.7)]:
        dot(ax, 25+dx, y+dy, 0.85, color=SECRETED_LIGAND_COLOR)


# Widths allocate space for quantitative labels while keeping one 180 mm row.
TILES = [
    ("01_cell_motion", "Cell\nmovement", 40, motion),
    ("02_ligand_diffusion", "Ligand\ndiffusion", 42, diffusion),
    ("03_cell_size", "Cell size", 40, cell_size),
    ("04_cell_contact", "Cell–cell contact", 118, cell_contact),
    ("06_contact_sensing", "Contact\nobservations", 56, contact_sensing),
    ("07_local_sensing", "Concentration\nand gradients", 52, local_sensing),
    ("08_differentiation", "Differentiation", 53, differentiation),
    ("09_programmed_killing", "Programmed\nkilling", 50, programmed_killing),
    ("10_non_player_cells", "Non-player\ncells (NPCs)", 47, non_player_cells),
]


def space_panel_linework(fig):
    # Measure in figure coordinates so moving an axes only translates its drawing.
    to_figure = fig.transFigure.inverted()
    panel_width_pt = fig.get_figwidth() * 72
    bounds = []
    for ax in fig.axes:
        edges = []
        for artist in [*ax.lines, *ax.patches]:
            path = artist.get_path().get_extents(artist.get_transform() + to_figure)
            half_stroke = artist.get_linewidth() / (2 * panel_width_pt)
            edges.append((path.x0 - half_stroke, path.x1 + half_stroke))
        bounds.append((min(left for left, _ in edges), max(right for _, right in edges)))

    # Preserve the two outside edges and distribute the interior whitespace.
    widths = [right - left for left, right in bounds]
    span = bounds[-1][1] - bounds[0][0]
    gap = (span - sum(widths)) / (len(bounds) - 1)
    next_left = bounds[0][0]
    for ax, (left, right) in zip(fig.axes, bounds):
        ax.set_position(ax.get_position().translated(next_left - left, 0))
        next_left += right - left + gap


def render(tiles, path, *, panel=False):
    margin = 12 if panel else 0
    total = sum(tile[2] for tile in tiles) + margin
    fig = plt.figure(figsize=(total / 72, HEIGHT / 72))
    left = margin
    for stem, title, width, draw in tiles:
        ax = fig.add_axes((left / total, 0, width / total, 1))
        left += width
        ax.set_gid(stem.split("_", 1)[1])
        ax.set(xlim=(31 - width / 2, 31 + width / 2), ylim=(HEIGHT, 0), aspect="equal")
        ax.set_axis_off()
        draw(ax)
        # First baselines align even for a single-line caption.
        label(ax, 31, 70, title.splitlines()[0])
        if "\n" in title:
            label(ax, 31, 78, title.splitlines()[1])
    if panel:
        space_panel_linework(fig)
        fig.text(margin / total, 1 - 3 / HEIGHT, "Extending Teloscope to complex spatial tasks",
                 ha="left", va="top", fontsize=7, color=INK)
    formats = ("svg", "pdf", "png") if panel else ("svg",)
    plotting.save_figure(fig, path, formats=formats, transparent=False)


if __name__ == "__main__":
    plotting.apply_style()
    plotting.set_plot_params()
    mpl.rcParams.update({"font.family": "Helvetica", "svg.fonttype": "none",
                         "svg.hashsalt": "teloscope-spatial-mechanics",
                         "savefig.bbox": None})
    for item in TILES:
        render([item], OUT / "individual" / item[0])
    render(TILES, OUT / "fig3a_spatial_mechanics", panel=True)
