# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Fixed-shape two-signal illustration, in cell diameters and manuscript points."""

from functools import cache

import matplotlib.colors as mcolors
import numpy as np
from matplotlib.patches import Circle, Rectangle
from matplotlib.text import Text
from scipy.optimize import brentq
from scipy.special import k0, k1

from biomarl.viz import plotting, task_diagram
from fig1_cell_ligands.draw import notched_arrow

# GAIN is the long-range push relative to the short-range pull at a thick flat edge. It equals the
# ratio of mean secretion per growing cell, 0.45 / 0.18, because D k is the same for both ligands.
SHORT, LONG, GAIN = .632, 6.32, 2.5
RISE = np.sqrt(3) / 2
SLOT_W, SLOT_H = 61, 55.5
COLUMN_GAP, ROW_GAP = 4.5, 6.75
LAYOUT_W, LAYOUT_H = 3 * SLOT_W + 2 * COLUMN_GAP, 130.5
E_SCALE = 1.25
E_WIDTH, E_HEIGHT = E_SCALE * LAYOUT_W, E_SCALE * LAYOUT_H
F_WIDTH, F_HEIGHT = 122, 74
FOUR_COLUMN_W = 4 * SLOT_W + 3 * COLUMN_GAP
LEFT_MARGIN = 12
TWO_ROW_WIDTH = LEFT_MARGIN + E_SCALE * FOUR_COLUMN_W
ONE_ROW_WIDTH = 7.23 * 72  # Manuscript points.
ONE_ROW_GAP = E_SCALE * COLUMN_GAP
ONE_ROW_SLOT_WIDTH = (ONE_ROW_WIDTH - 6 * ONE_ROW_GAP) / 7
ONE_ROW_HEIGHT = E_SCALE * (LAYOUT_H - SLOT_H - ROW_GAP)
INK, CELL, EDGE = "#15181c", "#dfe3ea", "#929ca9"
SHORT_COLOR, LONG_COLOR = "#FFB000", "#8064F4"
INWARD, NEUTRAL, OUTWARD = "#257de0", "#e9ebee", "#dc3c3d"
STEERING_COLOR_LIMIT = .8
# Daughter columns by row in the attachment's seed-1 birth-only realization
# (91 columns, two starting layers, probability 0.1 per eligible parent per hour, 8 hours).
BIRTH_ROWS = (
    (-44, -43, -42, -41, -38, -37, -36, -35, -34, -33, -32, -31, -30, -29,
     -27, -26, -25, -24, -23, -22, -21, -19, -17, -16, -15, -13, -12, -10,
     -9, -8, -4, -3, -2, -1, 0, 1, 2, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18,
     19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 40,
     41, 43, 44, 45),
    (-36, -35, -34, -31, -30, -27, -26, -22, -13, -3, -2, -1, 0, 1, 5, 18,
     24, 29, 30, 34, 36, 40, 44),
    (-30, 0, 1),
    (0,),
)


def band(n, half):
    return [(c, r) for r in range(n) for c in range(-half, half + 1)]


def positions(sites):
    c, r = np.asarray(sites).T
    return np.column_stack((c + .5 * (r % 2), r * RISE))


def gradients(point, sources):
    delta = sources - point
    distance = np.hypot(*delta.T)
    other = distance > 1e-6
    unit = delta[other] / distance[other, None]
    r = distance[other]
    near = r < 5
    return np.array([(k1(r[near] / SHORT) / SHORT) @ unit[near],
                     (k1(r / LONG) / LONG) @ unit])


@cache
def band_edge(n):
    return -gradients(positions([(0, n - 1)])[0], positions(band(n, 70)))[:, 1]


@cache
def shape(kind):
    sites = band(2, 45)
    rows = {"flat": (), "rough": BIRTH_ROWS,
            # Seven layers (5.2 cell diameters), so that the crest lies beyond the 3.2-diameter switch.
            "mound": (range(-4, 5), range(-3, 3), range(-2, 3), range(-2, 2), range(-1, 2)),
            "bud": (range(-1, 2),) * 8}[kind]
    sites.extend((c, r) for r, columns in enumerate(rows, 2) for c in columns)
    sources = positions(sites)
    occupied = set(sites)
    surface = {}
    for (c, r), p in zip(sites, sources):
        left = c if r % 2 else c - 1
        neighbors = ((c - 1, r), (c + 1, r), (left, r + 1), (left + 1, r + 1))
        if abs(c) <= 32 and any(site not in occupied for site in neighbors):
            surface[c, r] = gradients(p, sources) / band_edge(45)[:, None]
    return sites, sources, surface


def net(grad):
    pull, broad = grad
    velocity = pull - GAIN * broad
    outward = -pull / np.linalg.norm(pull)
    return velocity, velocity @ outward


def band_drive(w):
    return -GAIN * np.expm1(-w / LONG) + np.expm1(-w / SHORT)


# Thicknesses reported in the figure legend.
MINIMUM = np.log(LONG / (SHORT * GAIN)) / (1 / SHORT - 1 / LONG)
SWITCH = brentq(band_drive, MINIMUM, 30)
X_HALF = 10.75
RADIUS = .46
CELL_PITCH_PT = SLOT_W / (2 * X_HALF)
SCENE_HEIGHT = 40.5
SCENE_BOTTOM = -1.65
SCENE_TOP = SCENE_BOTTOM + SCENE_HEIGHT / CELL_PITCH_PT
STAGE_BOTTOM = -3.25  # Leave clearance between downward steering arrows and the captions.
# CSS pixels in cell diameters at the HTML's desktop layout.
FIELD_MAP_PIXEL = 27 / 517
STAGE_PIXEL = 28 / 513
SHORT_MAP_SCALE, LONG_MAP_SCALE = 1.05, 4.2  # Cell diameters per normalized gradient unit.
NET_ARROW_SCALE = LONG_MAP_SCALE  # Same display multiplier, applied to a unit of net steering.


def mix(start, end, t):
    a, b = np.array(mcolors.to_rgb(start)), np.array(mcolors.to_rgb(end))
    return a + (b - a) * t


def outward_color(signed):
    return mix(NEUTRAL, INWARD if signed < 0 else OUTWARD,
               min(1, abs(signed) / STEERING_COLOR_LIMIT))


@cache
def concentration(length):
    """Steady screened 2-D point-source field, on the displayed part of the mound."""
    _, sources, _ = shape("mound")
    x = np.linspace(-X_HALF, X_HALF, 242)
    y = np.arange(-.5, SCENE_TOP + .09, .09)
    xx, yy = np.meshgrid(x, y)
    field = np.zeros_like(xx)
    for cx, cy in sources:
        r = np.hypot(xx - cx, yy - cy)
        mask = r < 4.5 if length == SHORT else np.ones_like(r, dtype=bool)
        field[mask] += k0(np.maximum(r[mask], .5) / length)
    ref = 1.
    if length == LONG:
        d = np.linalg.norm(sources - positions([(20, 1)])[0], axis=1)
        ref = k0(d[d > 1e-6] / LONG).sum()
    return x, y, np.minimum(1, field / ref) ** .8


def steering_arrow(ax, center, displacement, pixel, *, cell_pitch=1.0):
    """Draw the manuscript’s notched arrow. Displacement and pixel size are in cell diameters."""
    length = np.linalg.norm(displacement)
    if length < 3 * pixel:
        ax.add_patch(Circle(center, 1.5 * pixel * cell_pitch, facecolor=INK, lw=0, zorder=4))
        return
    tip = center + displacement * cell_pitch
    head = min(13 * pixel, .95 * length) * cell_pitch
    notched_arrow(ax, center, tip, head=head, color=INK, lw=2.5 * pixel * CELL_PITCH_PT)


def scene(ax, left, top, kind, signal=None, *, color_by_base=False, slot_width=SLOT_W):
    layout_w, layout_h = ax.get_xlim()[1], ax.get_ylim()[0]
    # Fit the full tissue view proportionally, anchored above its caption.
    scene_height = SCENE_HEIGHT * (slot_width / SLOT_W)
    viewport = ax.inset_axes([left / layout_w, 1 - (top + 6.75 + SCENE_HEIGHT) / layout_h,
                              slot_width / layout_w, scene_height / layout_h])
    bottom = SCENE_BOTTOM if signal is not None else STAGE_BOTTOM
    viewport.set(xlim=(-X_HALF, X_HALF), ylim=(bottom, bottom + SCENE_HEIGHT / CELL_PITCH_PT),
                 aspect="equal")
    viewport.set_axis_off()
    sites, sources, surface = shape(kind)
    pixel = STAGE_PIXEL if signal is None else FIELD_MAP_PIXEL
    if signal is not None:
        length, color = (SHORT, SHORT_COLOR) if signal == 0 else (LONG, LONG_COLOR)
        x, y, field = concentration(length)
        levels = np.array([.09, .23, .37, .51, .65, .79, .93, 1.01])
        colors = [mix("white", color, .84 * (n + 1) / 7) for n in range(7)]
        viewport.contourf(x, y, field, levels=levels, colors=colors, antialiased=False)
    viewport.add_patch(Rectangle((-X_HALF, -.76), 2 * X_HALF, .25,
                                 color="#8f98a5", lw=0, zorder=2))
    for site, point in zip(sites, sources):
        if abs(point[0]) > X_HALF + RADIUS:
            continue
        fill, vector = CELL, None
        if site in surface:
            grad = surface[site]
            if signal is None:
                velocity, surface_normal_component = net(grad)
                vector = NET_ARROW_SCALE * velocity
                # Positive lattice y points away from the horizontal base.
                fill = outward_color(velocity[1] if color_by_base else surface_normal_component)
            else:
                vector = SHORT_MAP_SCALE * grad[0] if signal == 0 else -LONG_MAP_SCALE * grad[1]
        viewport.add_patch(Circle(point, RADIUS, facecolor=fill, edgecolor=EDGE,
                                  lw=.065 * CELL_PITCH_PT, zorder=3))
        if vector is not None and abs(point[0]) + RADIUS <= X_HALF:
            steering_arrow(viewport, point, vector, pixel)
    return viewport


def text(ax, x, y, value, size=6, **kwargs):
    ax.text(x, y, value, fontsize=size, va="center", ha="center", color=INK, **kwargs)


def initiation(ax, *, stages_in_one_row=False, detail_size=5, color_by_base=False):
    mid, last = SLOT_W + COLUMN_GAP, 2 * (SLOT_W + COLUMN_GAP)
    top, bottom = 3, 3 + SLOT_H + ROW_GAP
    if stages_in_one_row:
        layout_w = FOUR_COLUMN_W
        map_slots = ((0, top), (mid, top))
        stage_slots = [(i * mid, bottom) for i in range(4)]
        color_mid, key_x = layout_w / 2, None
    else:
        layout_w = LAYOUT_W
        map_slots = ((0, top), (0, bottom))
        stage_slots = ((mid, top), (last, top), (mid, bottom), (last, bottom))
        color_mid = .32 * layout_w if color_by_base else mid + SLOT_W / 2 - 2
        key_x = .62 * layout_w if color_by_base else last + 3
    ax.set(xlim=(0, layout_w), ylim=(LAYOUT_H, 0))
    draw_initiation(ax, map_slots, stage_slots, detail_size=detail_size,
                    color_by_base=color_by_base, color_mid=color_mid, key_x=key_x)


def draw_initiation(ax, map_slots, stage_slots, *, detail_size, color_by_base, color_mid,
                    key_x=None, slot_width=SLOT_W, compact_key=False):
    """Place the six tissue illustrations and their key at the supplied coordinates."""
    for signal, ((x, y), heading) in enumerate(zip(map_slots, ("Short-range attraction", "Long-range repulsion"))):
        text(ax, x + slot_width / 2, y + 3.1, heading, 6)
        scene(ax, x, y, "mound", signal, slot_width=slot_width)
        caption = ("secA pulls toward\nnearby cells", "secD pushes away\nfrom the tissue")[signal]
        text(ax, x + slot_width / 2, y + 50.6, caption, detail_size, linespacing=1.)
    stages = (("flat", "Initial flat sheet", "Surface cells\nsteer inward"),
              ("rough", "Random divisions", "Daughters raise\npatches of the sheet"),
              ("mound", "Thickening patch", "The crest\nsteers outward"),
              ("bud", "Bud extension", "Flank cells steer\nup the stalk"))
    for i, ((x, y), (kind, heading, caption)) in enumerate(zip(stage_slots, stages)):
        cy = y + 3.3
        ax.add_patch(Circle((x + 3.8, cy), 3.15, facecolor="white", edgecolor=INK, lw=.45))
        text(ax, x + 3.8, cy + .48 / E_SCALE, str(i + 1), detail_size)
        ax.text(x + 9, cy, heading, va="center", ha="left", fontsize=6, color=INK)
        scene(ax, x, y, kind, color_by_base=color_by_base, slot_width=slot_width)
        text(ax, x + slot_width / 2, y + 50.6, caption, detail_size, linespacing=1.)
    if stage_slots:
        steering_key(ax, key_x, color_mid, detail_size, compact_key, color_by_base)

    # Stroke widths follow the artwork scale. Labels use fixed manuscript point sizes.
    for view in (ax, *ax.child_axes):
        stroke_scale = E_SCALE if view is ax else E_SCALE * (slot_width / SLOT_W)
        for stroke in (*view.lines, *view.patches):
            stroke.set_linewidth(stroke_scale * stroke.get_linewidth())


def steering_key(ax, key_x, color_mid, detail_size, compact_key, color_by_base):
    key_y = ax.get_ylim()[0] - 4
    if compact_key:
        negative_label, positive_label = "Move toward base", "Move away from base"
        bar_width, label_gap = 10, 2
    elif color_by_base:
        negative_label, positive_label = "Toward the base", "Away from the base"
        bar_width, label_gap = 32, 7
    else:
        negative_label, positive_label = "Inward", "Outward"
        bar_width, label_gap = 16, 2
    left = color_mid - bar_width / 2
    right = color_mid + bar_width / 2
    values = np.linspace(-STEERING_COLOR_LIMIT, STEERING_COLOR_LIMIT, 37)
    step = bar_width / len(values)
    for i, value in enumerate(values):
        ax.add_patch(Rectangle((left + i * step, key_y - 1.2), step + .015, 2.4,
                               facecolor=outward_color(value), edgecolor="none"))
    ax.text(left - label_gap, key_y, negative_label, ha="right", va="center", fontsize=detail_size, color=INK)
    ax.text(right + label_gap, key_y, positive_label, ha="left", va="center", fontsize=detail_size, color=INK)
    if key_x is not None:
        steering_arrow(ax, (key_x, key_y), np.array([NET_ARROW_SCALE, 0]), STAGE_PIXEL,
                       cell_pitch=CELL_PITCH_PT)
        ax.text(key_x + NET_ARROW_SCALE * CELL_PITCH_PT + 2, key_y, "1 unit of net steering",
                ha="left", va="center", fontsize=detail_size, color=INK)


def switch(ax, *, title_size=7.1, right_margin=4, wrap_labels=False):
    width, height = ax.get_xlim()[1], ax.get_ylim()[0]
    if wrap_labels:
        title, xlabel = "Analytical thickness-\nsteering relation", "Tissue thickness\n(cell diameters)"
        title_y, left, top, bottom = 10.5, 16, 20, 23
        title_x = (left + width - right_margin) / 2
    else:
        title, xlabel = "Analytical thickness-steering relation", "Tissue thickness (cell diameters)"
        title_y, left, top, bottom = 4.5, 21, 14, 20
        title_x = width / 2
    text(ax, title_x, title_y, title, title_size, linespacing=1.)
    graph = ax.inset_axes([left / width, bottom / height, (width - left - right_margin) / width,
                           (height - top - bottom) / height])
    w = np.linspace(0, 17, 401)
    layers = np.arange(1, 21)
    pull, broad = (np.stack([band_edge(n) for n in layers]) / band_edge(45)).T
    graph.axhline(0, color="#8e989f", lw=.55)
    graph.plot(w, band_drive(w), color=INK, lw=1)
    graph.scatter((layers - 1) * RISE, GAIN * broad - pull, s=5, facecolor=INK,
                  edgecolor="white", linewidth=.3, zorder=3, clip_on=False)
    graph.set(xlim=(0, 17), ylim=(-.85, 2.1), xticks=[0, 4, 8, 12, 16], yticks=[0, 1, 2])
    graph.set_xlabel(xlabel, labelpad=1.8, linespacing=1.)
    graph.set_ylabel("Push − pull", labelpad=1.2)
    plotting.conform_style(graph, color=INK, font_size=6)
    graph.spines[["top", "right"]].set_visible(False)
    graph.grid(False)


def two_row_placement(ax):
    """Two signal maps and the steering chart above four numbered stages."""
    tissue_width = E_SCALE * FOUR_COLUMN_W
    tissue = ax.inset_axes([LEFT_MARGIN / TWO_ROW_WIDTH, 0, tissue_width / TWO_ROW_WIDTH, 1])
    task_diagram.canvas(tissue, FOUR_COLUMN_W, LAYOUT_H)
    initiation(tissue, stages_in_one_row=True, detail_size=6, color_by_base=True)

    # The chart occupies the two rightmost columns and their intervening gutter.
    chart_width = E_SCALE * (2 * SLOT_W + COLUMN_GAP)
    chart_left = TWO_ROW_WIDTH - chart_width
    title_y = E_SCALE * (3 + 3.1)
    chart_top = title_y - 4.5
    chart_bottom = E_SCALE * (3 + SLOT_H)
    chart_height = chart_bottom - chart_top
    chart = ax.inset_axes([chart_left / TWO_ROW_WIDTH, 1 - chart_bottom / E_HEIGHT,
                           chart_width / TWO_ROW_WIDTH, chart_height / E_HEIGHT])
    task_diagram.canvas(chart, chart_width, chart_height)
    switch(chart, title_size=6, right_margin=0)


def one_row_placement(ax, *, part=None):
    """Two signals, one steering plot and four stages in seven equal-width slots."""
    layout_w, layout_h = ONE_ROW_WIDTH / E_SCALE, ONE_ROW_HEIGHT / E_SCALE
    task_diagram.canvas(ax, layout_w, layout_h)
    slot_width = ONE_ROW_SLOT_WIDTH / E_SCALE
    map_step = slot_width + 4.5 / E_SCALE
    # The rotated y label starts about 2 pt inside the chart slot.
    chart_left = 2 * map_step - 2 / E_SCALE
    stage_step = slot_width + 2.25 / E_SCALE
    top = 3
    map_slots = ((0, top), (map_step, top))
    stage_slots = [(layout_w - slot_width - (3 - i) * stage_step, top) for i in range(4)]
    draw_initiation(ax, () if part == "F" else map_slots, () if part == "E" else stage_slots,
                    detail_size=6, color_by_base=True,
                    color_mid=layout_w - 69 / E_SCALE, slot_width=slot_width, compact_key=True)

    if part != "F":
        chart_height = top + SLOT_H
        chart = ax.inset_axes([chart_left / layout_w, 1 - chart_height / layout_h,
                               slot_width / layout_w, chart_height / layout_h])
        task_diagram.canvas(chart, E_SCALE * slot_width, E_SCALE * chart_height)
        switch(chart, title_size=6, right_margin=1.5, wrap_labels=True)

    # Fix the print typography for every label, including the inset chart's ticks.
    for label in ax.findobj(Text):
        label.set(fontfamily="Helvetica", fontsize=6, fontstyle="normal",
                  fontweight="normal", color="#000000")
