# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Three Figure 3-style drawings of one illustrative Turing circuit.

Run with the BioMARL Python environment. All drawing coordinates are printer's
points. Individual SVGs and the unlettered row use the same artwork and scale.
Pass --no-legend to export the vertically aligned baseline version into no_legend/.
"""
import argparse
from functools import partial
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, ConnectionPatch, PathPatch, Rectangle, RegularPolygon
from matplotlib.tri import Triangulation, UniformTriRefiner
from matplotlib.path import Path as BezierPath
import numpy as np
from scipy import fft, ndimage

from biomarl.viz import plotting
from biomarl.viz.task_diagram import INK

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from fig1_cell_ligands.draw import notched_arrow
from fig3a_spatial_mechanics.draw_schematics import dot, label, line, ring

# Activator and inhibitor ligands. A link takes the color of the ligand whose influence it
# conveys, and the head or bar gives the sign. A link that names no ligand is black (Figure 1A).
ACT, INH = "#64a861", "#ce6453"
LINK = "black"
ARCH_WIDTH, DYNAMICS_WIDTH, SPOTS_WIDTH = 38, 55, 49.032
# The standalone panels have blank side margins. Share 4 pt of those margins
# at each join in the assembled row, preserving the drawing scale.
PANEL_OVERLAP = 4
ROW_WIDTH = ARCH_WIDTH + DYNAMICS_WIDTH + SPOTS_WIDTH - 2*PANEL_OVERLAP
HEIGHT = 94
INVERSE_DESIGN_HEADROOM = 15  # Points above the three column headings.
CELL_CENTER_Y = 47
N = 96
DIFFUSION = (.7, 28.)
CELL_SPACING = 2.0  # Distance between adjacent centers on the tissue lattice, in model units.
CELL_RADIUS_TO_SPACING = .46
NEIGHBORHOOD_SCALE = 1.25
NEIGHBORHOOD_PITCH = 5.9  # Drawing points between cell centers, before scaling.
ACTIVATION_ARROW_SPACING = 4.4  # Perpendicular distance between reciprocal shafts, in points.
BASELINE_PRODUCTION = .01
PRODUCTION_MULTIPLIER = 10
# A* = 0.5 lies midway between the bounds on secretion, so regions of high and low
# activator are equally favored and the spots join into winding stripes.
STRIPE_PRODUCTION = .2
# The overview shows WINDOW model units of the field from this corner at OVERVIEW_SIDE points.
CROP_ROW, CROP_COL, WINDOW, OVERVIEW_SIDE = 32, 19, 52, 35.5
# The stripe row enlarges the cells within ZOOM_RINGS steps of ZOOM_CELL (row and column on
# the overview's cell lattice), wide enough to show a stripe and both of its flanks. Cells are
# drawn at ZOOM_SCALE so this patch is as wide as the three-ring patch of the annotated row.
ZOOM_CELL, ZOOM_RINGS = (13, 5), 4
ZOOM_SCALE = NEIGHBORHOOD_SCALE * 7/9
SCALE_BAR_Y = 74.5
T_END = 600
NOISE_SD = .002


def secretion(a, i, basal):
    """Nonnegative rates of release of activator and inhibitor."""
    return np.clip(1.6*a - 1.5*i + basal, 0, 1), np.clip(a - .5*i, 0, 1)


def initial_fields(seed, basal):
    # A* = b / 0.4 and I* = b / 0.6 in the unsaturated regime.
    fluctuations = np.random.default_rng(seed).normal(0, NOISE_SD, (2, N, N))
    return basal / .4 + fluctuations[0], basal / .6 + fluctuations[1]


def simulate(basal, seed=0, dt=.3):
    """Periodic five-point diffusion. Production explicit, decay and diffusion implicit."""
    a, i = initial_fields(seed, basal)
    k2 = 4 * (np.sin(np.pi * fft.fftfreq(N))[:, None]**2
              + np.sin(np.pi * fft.rfftfreq(N))[None, :]**2)
    denom_a, denom_i = (1 + dt * (1 + d*k2) for d in DIFFUSION)
    for _ in range(round(T_END / dt)):
        pa, pi = secretion(a, i, basal)
        a = fft.irfft2(fft.rfft2(a + dt*pa) / denom_a)
        i = fft.irfft2(fft.rfft2(i + dt*pi) / denom_i)
    return a, i


def spot_geometry(field):
    """Centroids (row, column) and area-equivalent diameters of complete spots."""
    mask = field > .5
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    complete = np.setdiff1d(np.arange(1, count+1), border)
    areas = np.bincount(labels.ravel())[complete]
    centers = ndimage.center_of_mass(mask, labels, complete)
    return np.asarray(centers), 2 * np.sqrt(areas / np.pi)


def scale_bar(ax, x, length, cells):
    """A bar spanning a whole number of cell spacings, labeled at its right end."""
    line(ax, [(x, SCALE_BAR_Y), (x + length, SCALE_BAR_Y)], lw=.6, color="black")
    label(ax, x + length + 2, SCALE_BAR_Y, f"{cells} cells", align="left", color="black")


def ligand_cluster(ax, x, y, color, *, scale=1.0):
    for dx, dy in [(-1.6, 0), (0, -1.2), (1.7, .4), (-.2, 1.4)]:
        dot(ax, x + scale*dx, y + scale*dy, .65*scale, color=color)


def feedback(ax, source, target, arch_x, *, inhibitory=False):
    """Aim the feedback head at the secretion shaft across a visible gap."""
    x, y = target
    side = 1 if arch_x > x else -1
    color = INH if inhibitory else ACT
    tip_x = x + side * 3.5
    controls = [(arch_x, source[1]), (arch_x, y)]
    if inhibitory:
        path = BezierPath([source, *controls, (tip_x, y)],
                          [BezierPath.MOVETO, *([BezierPath.CURVE4] * 3)])
        ax.add_patch(PathPatch(path, fill=False, edgecolor=color, linewidth=.55,
                               capstyle="round", zorder=4))
        line(ax, [(tip_x, y-1.4), (tip_x, y+1.4)], color=color, lw=.75)
    else:
        notched_arrow(ax, source, (tip_x, y), controls=controls, head=4.2, lw=.55, color=color)


def cellular(ax):
    x = ARCH_WIDTH / 2
    ring(ax, x, CELL_CENTER_Y, 6.1, lw=.65)
    label(ax, x, CELL_CENTER_Y, "Cell", color="black")
    notched_arrow(ax, (x, 40.9), (x, 34.4), head=2.7, color=INK)
    notched_arrow(ax, (x, 53.1), (x, 59.6), head=2.7, color=INK)
    activator_y, inhibitor_y = 30.1, 63.9
    ligand_cluster(ax, x, activator_y, ACT, scale=1.6)
    ligand_cluster(ax, x, inhibitor_y, INH, scale=1.6)
    label(ax, x, activator_y-6.3, "Activator", color="black")
    label(ax, x, inhibitor_y+7.6, "Inhibitor", color="black")

    # Two short return loops and two longer cross-links. Each shaft receives
    # one green arrowhead and one red T-bar at distinct positions.
    feedback(ax, (x-4.5, activator_y), (x, 35.9), x-12.5)
    feedback(ax, (x+4.5, activator_y), (x, 54.9), x+17.5)
    feedback(ax, (x+4.5, inhibitor_y), (x, 58.1), x+11.5, inhibitory=True)
    feedback(ax, (x-4.5, inhibitor_y), (x, 39.1), x-17.5, inhibitory=True)


def neighborhood_offsets(rings):
    """Row and column steps from the central cell to each cell of the hexagonal patch."""
    span = range(-rings, rings+1)
    return np.array([(r, q) for r in span for q in span if abs(q+r) <= rings])


def overview_fields(fields, offsets):
    """Activator and inhibitor of the overview pattern at the cells around ZOOM_CELL."""
    r, q = offsets.T
    zoom_row, zoom_col = ZOOM_CELL
    rows = CROP_ROW + CELL_SPACING * np.sqrt(3)/2 * (zoom_row + r)
    cols = CROP_COL + CELL_SPACING * (zoom_col + .5*(zoom_row % 2) + q + .5*r)
    return np.stack([ndimage.map_coordinates(field, [rows, cols], order=1, mode="wrap")
                     for field in fields])


def hex_spot_fields(offsets):
    """Follow a noise-initiated spot on a periodic lattice with six neighbors.

    Record the release history of the visible cells. Replaying just the releases
    of the final spot cells traces their contribution to each local ligand field.
    The tagged ligands obey the same linear diffusion and decay as the totals.
    """
    dt, spacing, basal = .3, CELL_SPACING, .10
    q_mode = np.pi * fft.rfftfreq(N)[None, :]
    r_mode = np.pi * fft.fftfreq(N)[:, None]
    k2 = 8 / (3 * spacing**2) * (np.sin(q_mode)**2 + np.sin(r_mode)**2
                                 + np.sin(r_mode - q_mode)**2)
    denom = 1 + dt * (1 + np.asarray(DIFFUSION)[:, None, None] * k2)
    rows, cols = offsets.T + np.array([[38], [32]])
    fields = np.stack(initial_fields(0, basal))
    local_rates = []
    for _ in range(120):
        rates = np.stack(secretion(*fields, basal))
        local_rates.append(rates[:, rows, cols])
        fields = fft.irfft2(fft.rfft2(fields + dt * rates) / denom)

    spot = fields[0, rows, cols] > .5  # t = 36
    tagged = np.zeros_like(fields)
    sources = np.zeros_like(fields)
    for rates in local_rates:
        sources[:, rows[spot], cols[spot]] = rates[:, spot]
        tagged = fft.irfft2(fft.rfft2(tagged + dt * sources) / denom)
    return tagged[:, rows, cols]


# Reciprocal activation between two pairs of adjacent cells, then inhibition of two distant
# cells, as (source, target) sites of the patch. LEVELS are the inhibitor contours.
SPOT_LINKS = dict(activation=[((0, 0), (-1, 1)), ((1, -1), (1, 0))],
                  inhibition=[((-1, 1), (0, 2)), ((1, -1), (2, -3))], levels=[.5, .72])
STRIPE_LINKS = dict(activation=[((0, 0), (-1, 1)), ((1, -1), (1, 0))],
                    inhibition=[((-2, 1), (-4, 2)), ((2, -1), (4, -2))], levels=[.8, .9])


def neighborhood(ax, fields=None, *, center_y=39, show_legend=True):
    """Draw the patch of cells. Given the overview's fields, show the cells around ZOOM_CELL.
    Otherwise follow one spot as it forms."""
    rings, scale = (3, NEIGHBORHOOD_SCALE) if fields is None else (ZOOM_RINGS, ZOOM_SCALE)
    pitch = NEIGHBORHOOD_PITCH * scale
    offsets = neighborhood_offsets(rings)
    if fields is None:
        tagged, links = hex_spot_fields(offsets), SPOT_LINKS
    else:
        tagged, links = overview_fields(fields, offsets), STRIPE_LINKS
    r, q = offsets.T
    xy = np.column_stack((DYNAMICS_WIDTH/2 + pitch*(q + .5*r), center_y + pitch*np.sqrt(3)/2*r))
    centers = dict(zip(map(tuple, offsets), xy))
    radius = CELL_RADIUS_TO_SPACING * pitch

    # Compare spatial reach at each ligand's own peak-normalized scale.
    a_level, i_level = tagged / tagged.max(axis=1, keepdims=True)
    for center, level in zip(xy, a_level):
        fill = 1 - .90*level*(1 - np.array(to_rgb(ACT)))
        ax.add_patch(Circle(center, radius, fc=fill, ec="#a4afa6", lw=.27*scale, zorder=2))

    mesh = Triangulation(*xy.T)
    fine_mesh, i_smooth = UniformTriRefiner(mesh).refine_field(i_level, subdiv=3)
    ax.tricontour(fine_mesh, i_smooth, levels=links["levels"], colors=["#d8998e", "#c47769"],
                  linewidths=.42*scale, zorder=3)

    # Each drawn link must match the fields: activation joins cells inside the pattern,
    # and inhibition runs from a cell inside it to a cell outside.
    level = dict(zip(map(tuple, offsets), a_level))
    assert all(level[site] > .5 for pair in links["activation"] for site in pair)
    assert all(level[a] > .5 and level[b] < .3 for a, b in links["inhibition"])

    activating, inhibiting = "#285f35", "#994536"
    for source, target in links["activation"]:
        a, b = centers[source], centers[target]
        unit = (b-a) / np.linalg.norm(b-a)
        offset = .5*ACTIVATION_ARROW_SPACING*np.array([-unit[1], unit[0]])
        start, end = a+.25*scale*unit, b-.25*scale*unit
        notched_arrow(ax, start+offset, end+offset, head=3.5*scale, lw=.85*scale, color=activating)
        notched_arrow(ax, end-offset, start-offset, head=3.5*scale, lw=.85*scale, color=activating)

    for source, target in links["inhibition"]:
        a, b = centers[source], centers[target]
        unit = (b-a) / np.linalg.norm(b-a)
        normal = scale*np.array([-unit[1], unit[0]])
        end = b - .3*scale*unit
        line(ax, [a+1.2*scale*unit, end], color=inhibiting, lw=.55*scale)
        line(ax, [end-normal, end+normal], color=inhibiting, lw=.7*scale)

    if show_legend:
        x = 6.8
        upper, lower = 70.5 - ACTIVATION_ARROW_SPACING/2, 70.5 + ACTIVATION_ARROW_SPACING/2
        notched_arrow(ax, (x, upper), (x+5.8, upper), head=3.5, color=activating)
        notched_arrow(ax, (x+5.8, lower), (x, lower), head=3.5, color=activating)
        label(ax, x+8, 70.5, "Short-range\nactivation", align="left", color="black")
        line(ax, [(x, 86), (x+5.8, 86)], color=inhibiting, lw=.55)
        line(ax, [(x+5.8, 84.7), (x+5.8, 87.3)], color=inhibiting, lw=.75)
        label(ax, x+8, 86, "Long-range\ninhibition", align="left", color="black")
    else:
        scale_bar(ax, DYNAMICS_WIDTH/2 - 18, 2*pitch, 2)

    # Enlarged end of the zoom leaders, just outside two peripheral cells.
    return [centers[site] + (radius + .3, 0) for site in [(-2, rings), (2, rings-2)]]


def cell_lattice(ax, frame, scale):
    """Show the neighborhood's circular cells at the overview's points per model unit."""
    pitch = CELL_SPACING * scale
    row_step = pitch * np.sqrt(3)/2
    columns = np.arange(-1, np.ceil(frame.get_width()/pitch) + 1)
    rows = np.arange(np.ceil(frame.get_height()/row_step) + 1)
    col, row = np.meshgrid(columns, rows)
    diameter = 2 * CELL_RADIUS_TO_SPACING * pitch
    cells = ax.scatter(frame.get_x() + pitch*(col + .5*(row % 2)),
                       frame.get_y() + row_step*row, s=diameter**2, marker="o",
                       facecolors="none", edgecolors="#91a196", alpha=.65,
                       linewidths=.14, zorder=2.1)
    cells.set_gid("cell_lattice")
    cells.set_clip_path(frame)


def zoom_anchor(mask):
    """Center (row, column) and radius of the widest disc inside the pattern, clear of
    the crop edges, nearest the midpoint of the left edge."""
    depth = ndimage.distance_transform_edt(mask)
    rows, cols = np.indices(mask.shape)
    margin = np.minimum.reduce([rows, cols, mask.shape[0]-1-rows, mask.shape[1]-1-cols])
    ridge = mask & (depth == ndimage.maximum_filter(depth, size=5)) & (depth < margin)
    r, c = np.argwhere(ridge).T
    best = np.argmin(np.hypot(c, r - (mask.shape[0]-1)/2))
    return r[best], c[best], depth[r[best], c[best]]


def spots(ax, baseline, higher_production=None, *, center_y=35, zoom=False):
    side, window = OVERVIEW_SIDE, WINDOW
    x, y = (SPOTS_WIDTH-side)/2, center_y - side/2
    row, col = CROP_ROW, CROP_COL
    scale = side/window
    crop = baseline[row:row+window+1, col:col+window+1]
    coord = scale*np.arange(window+1)
    ax.contourf(x+coord, y+coord, crop, levels=[.5, 1.01], colors=[ACT], zorder=2)
    frame = Rectangle((x, y), side, side, fill=False, ec=INK, lw=.4, zorder=4)
    ax.add_patch(frame)
    cell_lattice(ax, frame, scale)
    if higher_production is not None:
        centers, baseline_diameters = spot_geometry(baseline)
        dx, dy = scale * (centers[:, ::-1] - [col, row]).T
        radii = baseline_diameters * scale/2
        # Apply the simulated change in median diameter at fixed baseline centers.
        _, predicted_diameters = spot_geometry(higher_production)
        diameter_ratio = np.median(predicted_diameters) / np.median(baseline_diameters)
        radii = radii * diameter_ratio
        dashed = dict(fill=False, ec=INK, lw=.30, ls=(0, (2.1, 1.6)))
        for sx, sy, radius in zip(dx, dy, radii):
            if -radius <= sx <= side+radius and -radius <= sy <= side+radius:
                outline = Circle((x+sx, y+sy), radius, zorder=3, **dashed)
                ax.add_patch(outline)
                outline.set_clip_path(frame)

        key_radius = np.median(baseline_diameters) * scale/2
        ax.add_patch(Circle((3.5, 61.5), key_radius, fc=ACT, ec="none"))
        label(ax, 7.9, 61.5, "Baseline\nspots", align="left", color="black")
        ax.add_patch(Circle((3.5, 73.1), key_radius * diameter_ratio, **dashed))
        label(ax, 7.9, 70.5, f"Predicted spot\nsize at {PRODUCTION_MULTIPLIER}×\nbasal activator",
              align="left", va="top", color="black")

    if zoom:
        # Outline the cells enlarged in the neighborhood. The leaders end on its left corners.
        zoom_row, zoom_col = ZOOM_CELL
        pitch = CELL_SPACING * scale
        center = np.array([x + pitch*(zoom_col + .5*(zoom_row % 2)), y + pitch*np.sqrt(3)/2*zoom_row])
        reach = pitch * (ZOOM_RINGS + .5)
        ax.add_patch(RegularPolygon(center, 6, radius=reach, orientation=np.pi/6, fill=False,
                                    ec=INK, lw=.4, joinstyle="round", zorder=4))
        scale_bar(ax, x, 10*pitch, 10)
        return center + reach * np.array([[-.5, -np.sqrt(3)/2], [-.5, np.sqrt(3)/2]])

    # The zoom leaders end on the stretch of pattern nearest the frame's left edge.
    anchor_row, anchor_col, radius = zoom_anchor(crop > .5)
    center = np.array([x + scale*anchor_col, y + scale*anchor_row])
    return center + (scale*radius / np.sqrt(2)) * np.array([[-1, -1], [-1, 1]])


def draw_inverse_design(fig, width, height):
    ax = fig.add_axes((0, 0, 1, 1), frameon=False)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    ax.set_gid("inverse_design")

    # Rise from Emergent behavior, then point left to Circuit architecture.
    tip_x = ARCH_WIDTH/2
    bend_x = width - SPOTS_WIDTH/2
    shaft_y = 9
    line(ax, [(bend_x, INVERSE_DESIGN_HEADROOM), (bend_x, shaft_y)], lw=.6, color="black")
    notched_arrow(ax, (bend_x, shaft_y), (tip_x, shaft_y), head=5, color="black", lw=.6)
    label(ax, (tip_x + bend_x)/2, 3.8, "Inverse design", color="black")


def row_width(drawings):
    return sum(w for _, _, w, _ in drawings) - PANEL_OVERLAP*(len(drawings)-1)


def draw_row(fig, drawings, height, *, inverse_design=False):
    """Place the drawings on a Figure or a manuscript-sized SubFigure."""
    width = row_width(drawings)
    headroom = INVERSE_DESIGN_HEADROOM if inverse_design else 0
    x = 0
    panels = {}
    for name, title, w, draw in drawings:
        ax = fig.add_axes((x/width, 0, w/width, 1))
        ax.set(xlim=(0, w), ylim=(height-headroom, -headroom), aspect="equal")
        ax.set_gid(name)
        ax.set_axis_off()
        label(ax, w/2, 2, title, va="top", color="black")
        panels[name] = ax, draw(ax)
        x += w-PANEL_OVERLAP
    if "neighborhood_circuit" in panels and "spot_diameter" in panels:
        grid_ax, grid_edges = panels["neighborhood_circuit"]
        spot_ax, spot_edges = panels["spot_diameter"]
        for grid_point, spot_point in zip(grid_edges, spot_edges):
            leader = ConnectionPatch(grid_point, spot_point, grid_ax.transData, spot_ax.transData,
                                     color="#6a7275", lw=.48, ls=(0, (4, 2.8)), clip_on=False)
            fig.add_artist(leader)
    if inverse_design:
        draw_inverse_design(fig, width, height)


def render(drawings, path, height, *, transparent=False, inverse_design=False):
    width = row_width(drawings)
    fig = plt.figure(figsize=(width/72, height/72))
    draw_row(fig, drawings, height, inverse_design=inverse_design)
    plotting.save_figure(fig, path, formats=("svg", "pdf", "png"), transparent=transparent)


def row_drawings(*, no_legend):
    # Figure 1B shows winding stripes, with the neighborhood enlarged from them and a scale bar
    # under each. The annotated row keeps spots, whose size it predicts.
    fields = simulate(STRIPE_PRODUCTION if no_legend else BASELINE_PRODUCTION)
    baseline = fields[0]
    higher = None if no_legend else simulate(BASELINE_PRODUCTION * PRODUCTION_MULTIPLIER)[0]
    center_y = CELL_CENTER_Y if no_legend else 35
    circuit_title = "Circuit\narchitecture" if no_legend else "Architecture"
    return [("cellular_production", circuit_title, ARCH_WIDTH, cellular),
            ("neighborhood_circuit", "Dynamics in\nenvironment", DYNAMICS_WIDTH,
             partial(neighborhood, fields=fields if no_legend else None,
                     center_y=CELL_CENTER_Y if no_legend else 39, show_legend=not no_legend)),
            ("spot_diameter", "Emergent\nbehavior", SPOTS_WIDTH,
             partial(spots, baseline=baseline, higher_production=higher, center_y=center_y,
                     zoom=no_legend))]


def main(*, no_legend=False):
    plotting.apply_style()
    plotting.set_plot_params(font_family="Helvetica", font_size=6)
    mpl.rcParams.update({"font.family": "Helvetica", "svg.fonttype": "none",
                         "svg.hashsalt": "turing-drawings", "savefig.bbox": None})
    drawings = row_drawings(no_legend=no_legend)
    height = 81 if no_legend else HEIGHT
    directory = OUT / "no_legend" if no_legend else OUT
    for drawing in drawings:
        render([drawing], directory / drawing[0], height, transparent=no_legend)
    row_height = height + INVERSE_DESIGN_HEADROOM if no_legend else height
    render(drawings, directory / "turing_drawing_row", row_height,
           transparent=no_legend, inverse_design=no_legend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-legend", action="store_true")
    main(no_legend=parser.parse_args().no_legend)
