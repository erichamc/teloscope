# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw manuscript marks in artboard points. Positions use a downward y axis."""
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
from matplotlib.path import Path

from biomarl.viz import task_diagram as diagram

# The mutant-trained circuit and its biphasic response share one teal, clear of the reds
# that Figure 2 uses for the B signal, the density map and positive growth.
NAIVE, MUTANT = "#9972b0", "#0f7a70"
BIPHASIC = MUTANT
BLUE, PINK = "#4ab2d5", "#b377a4"
GREEN, GREEN_EDGE = "#aad7a8", "#63b970"
RED, INK = "#b53029", "#050606"
# Stroke of the action arrows and length of their notched head, in points. The head covers the
# same area as the 4.7 by 5.4 pt triangle of the Illustrator artboard it replaces.
GLYPH_STROKE, GLYPH_HEAD = .9, 5.6
# Outline of a drawn cell, as in the Figure 3 cell drawings.
CELL_OUTLINE = .85
# How a secreted ligand is drawn. "vector" is the figure (adopted 2026-12-13) and follows
# Figure 1: a ligand is an entry of the external-ligand vector, and an axis label that names a
# ligand carries no mark. "tokens" is the earlier drawing, a cluster of dots in L and P and beside
# each such axis label. generate.py sets this.
LIGANDS = "vector"
# Fill of a vector entry, the color of the links it sends in panel P and of its label.
ENTRY = {"A": "#5db86f", "B": "#c7443f"}


def text(ax, x, y, value, *, color="black", size=6, align="left", spacing=7.2, **kwargs):
    """Anchor each line on its typesetting baseline, including rich-text runs."""
    for i, line in enumerate(value.split("\n")):
        diagram.label(ax, (x, y + i * spacing), line, align=align, valign="baseline",
                      size=size, color=color, clip_on=False, zorder=10, **kwargs)


def line(ax, points, color=INK, lw=.8, **kwargs):
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter",
            **kwargs)


def dot(ax, x, y, radius, fill, edge="none", lw=.25, **kwargs):
    ax.add_patch(Circle((x, y), radius, facecolor=fill, edgecolor=edge, lw=lw, **kwargs))


def polygon(ax, points, color):
    ax.add_patch(Polygon(points, closed=True, facecolor=color, edgecolor="none"))


def bezier(ax, points, *, fill="none", edge=INK, lw=.8, **kwargs):
    path = Path(points, [Path.MOVETO] + [Path.CURVE4] * (len(points) - 1))
    ax.add_patch(PathPatch(path, facecolor=fill, edgecolor=edge, lw=lw, **kwargs))


def ligand(ax, x, y, radius, species="A", **kwargs):
    fill, edge = (GREEN, GREEN_EDGE) if species == "A" else (RED, INK)
    dot(ax, x, y, radius, fill, edge, **kwargs)


def ligand_vector():
    return LIGANDS == "vector"


def entries(ax, x, y, species="A", *, width=6.4, height=5.6, **kwargs):
    """Figure 1's ligand vector: one outlined entry per species, from the upper-left corner x, y."""
    for i, kind in enumerate(species):
        ax.add_patch(Rectangle((x + i*width, y), width, height, facecolor=ENTRY[kind],
                               edgecolor="black", linewidth=.65, joinstyle="miter", **kwargs))


def cytokine(ax, x, y):
    """Four-token symbol next to the concentration axis on A–D and H."""
    if ligand_vector():
        return
    for dx, dy, r in [(0, 0, 1.65), (6.96, .23, 1.33), (4.22, 4.46, 1.65), (8.74, 5.80, 1.33)]:
        ligand(ax, x + dx, y + dy, r)


def signal_axes(ax, x, y, *, b_x=None, b_y=None):
    if ligand_vector():
        return
    for dx, dy, r in [(0, 0, 1.65), (3.61, -3.49, 1.65), (4.26, 1.11, 1.33)]:
        ligand(ax, x + dx, y + dy, r)
    if b_x is not None:
        for dx, dy in [(0, 0), (3.45, 1.16), (1.45, 4.49)]:
            ligand(ax, b_x + dx, b_y + dy, 1.33, "B")


def proliferation(ax, x, y, scale=1, mirror=False):
    """Illustrator's curved proliferation arrow, relative to the upper-right tail.

    The mirrored loop opens to the left and takes x, y as its upper-left tail.
    """
    origin, step = np.array([x, y]), scale * np.array([-1 if mirror else 1, 1])
    bezier(ax, origin + step * np.array([(0, 0), (-2.11, -2.07), (-5.50, -2.03),
           (-7.57, .08), (-9.64, 2.19), (-9.60, 5.58), (-7.49, 7.65),
           (-6.38, 8.74), (-4.90, 9.25), (-3.46, 9.17)]), lw=GLYPH_STROKE)
    arrow(ax, origin + step * np.array((-3.46, 9.17)), origin + step * np.array((.08, 7.57)),
          head=GLYPH_HEAD * scale, lw=GLYPH_STROKE)


def death(ax, x, y, scale=1):
    dot(ax, x, y, 3.69*scale, "none", INK, lw=.9)
    line(ax, [(x-5.2*scale, y+5.52*scale), (x+5.02*scale, y-5.28*scale)], lw=.9)


def secrete(ax, tip, angle=0, color=INK):
    """Secretion arrow, 9.5 pt long. A positive angle rotates its tip clockwise."""
    theta = np.deg2rad(angle)
    tail = np.array(tip) + 9.5*np.array([-np.sin(theta), np.cos(theta)])
    arrow(ax, tail, tip, color=color, head=GLYPH_HEAD, lw=GLYPH_STROKE)


def arrow(ax, start, end, *, color=INK, head=3.2, lw=.6):
    diagram.dart(ax, start, end, color=color, head=head, lw=lw)


def head(ax, shaft_end, tip, *, size=4, color=INK, lw=1):
    """Figure 1's notched head on a shaft drawn elsewhere, joined to that shaft's end by a short stub."""
    line(ax, [shaft_end, diagram.dart_head(ax, tip, shaft_end, head=size, color=color)], color, lw)


def gradient(ax, bounds, colors, *, vertical=False):
    left, top, right, bottom = bounds
    cmap = LinearSegmentedColormap.from_list("manuscript_key", colors)
    values = np.linspace(0, 1, 256)[None, :]
    ax.imshow(values.T if vertical else values, cmap=cmap, aspect="auto", origin="upper",
              extent=(left, right, bottom, top), interpolation="bilinear", zorder=1)


def inset(art, bounds):
    """Place a data axes using the same page-point coordinates as the artwork."""
    left, top, width, height = bounds
    x0, x1 = art.get_xlim()
    y1, y0 = art.get_ylim()
    return art.figure.add_axes([(left-x0)/(x1-x0), (y1-top-height)/(y1-y0),
                                width/(x1-x0), height/(y1-y0)])
