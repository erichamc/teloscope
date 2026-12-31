# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the Figure 1 cell–ligand exchange schematic using Matplotlib.

Three cells, each holding its own intracellular ligands, secrete into and sense one shared
vector of external ligands.

Run `python draw.py` to write SVG, PDF and transparent PNG beside this file.
Import `draw_cell_ligands(ax)` to place the artwork on a manuscript axis.
"""
from math import hypot
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath


# Coordinates follow the reference drawing, with the origin at the upper left.
WIDTH, HEIGHT = 464, 635
UNITS_PER_POINT = 6.5
FONT_PT = 6
C1_GREEN = "#51b07a"
CHANNELS = (
    # Subscript, symbol's right edge, baseline, label color, compartment fill
    ("1", 343, 149, C1_GREEN, C1_GREEN),
    ("2", 339, 192, "#9a53a1", "#ad96bb"),
    ("3", 339, 239, "#e9a423", "#e9a423"),
)
# Contours of the reference cell and its nucleus, whose body is centered on REFERENCE_Y.
REFERENCE_Y = 172
BODY = [(78, 114), (111, 114), (138, 144), (139.5, 174), (141.5, 207), (114, 229.5),
        (77, 229.5), (40, 230), (12, 210), (13, 175), (13.5, 141), (44, 114), (78, 114)]
NUCLEUS = [(62, 149.3), (75.5, 149.3), (85.8, 159.2), (86.6, 172.2), (87.3, 184.5),
           (76.1, 192.6), (62.5, 192.6), (48.1, 192.5), (38.1, 184), (38.1, 171.2),
           (38.1, 158.7), (48.5, 149.3), (62, 149.3)]
# Each cell's index, center height, and illustrative stores of C1, C2 and C3. Cells i and j
# hold the stores that the Figure 1F simulation loop shows for them.
CELLS = (("i", 160, (7, 2.5, 4.5)), ("j", 340, (2.5, 6.5, 3.5)), ("k", 520, (4.5, 3.5, 6.5)))
# The store bars of Figure 1F (1.5 pt wide, 0.75 pt apart, 0.7 pt per unit of store) at 0.85 of
# their size, which fits them between the nucleus and the cell outline.
BAR_SCALE = .85 * UNITS_PER_POINT
EXTERNAL_Y = 340  # Center of the shared external vector, level with the middle cell.


def cell_outline(ax, vertices, facecolor, edgecolor, linewidth):
    """A closed contour made of four cubic Bézier segments."""
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 12 + [MplPath.CLOSEPOLY]
    contour = MplPath([*vertices, vertices[0]], codes)
    ax.add_patch(PathPatch(contour, facecolor=facecolor, edgecolor=edgecolor,
                           linewidth=linewidth, joinstyle="round"))


def text(ax, x, y, value, *, size=FONT_PT, align="center", color="black"):
    ax.text(x, y, value, fontsize=size, fontfamily=["Helvetica", "Arial", "DejaVu Sans"],
            fontweight="normal", ha=align, va="baseline", color=color)


def subscripted(ax, x, y, base, index, *, color="black"):
    # Keep both the symbol and its lowered index editable as text in the SVG.
    text(ax, x, y, base, align="right", color=color)
    text(ax, x + .8, y + 11.8, index, size=3.35, align="left", color=color)


def notched_arrow(ax, start, tip, *, head, color="black", lw=.85, controls=()):
    """Draw a notched dart on a straight shaft or a cubic with two controls.

    Head length is in drawing coordinates. Shaft width is in printer's points.
    Both axes use the same data scale so the head rotates without distortion.
    """
    previous = controls[-1] if controls else start
    dx, dy = tip[0] - previous[0], tip[1] - previous[1]
    length = hypot(dx, dy)
    ux, uy = dx/length, dy/length
    half_width, notch_depth = .4*head, .3*head
    bx, by = tip[0] - head*ux, tip[1] - head*uy
    notch = (bx + notch_depth*ux, by + notch_depth*uy)
    # Slight overlap keeps a transparent seam from appearing at the join.
    shaft_end = (notch[0] + .1*head*ux, notch[1] + .1*head*uy)
    segments = [MplPath.CURVE4]*3 if controls else [MplPath.LINETO]
    shaft = MplPath([start, *controls, shaft_end], [MplPath.MOVETO, *segments])
    ax.add_patch(PathPatch(shaft, fill=False, edgecolor=color, linewidth=lw,
                           capstyle="butt", zorder=4))
    vertices = [tip, (bx - half_width*uy, by + half_width*ux), notch,
                (bx + half_width*uy, by - half_width*ux)]
    ax.add_patch(Polygon(vertices, closed=True, facecolor=color, edgecolor="none", zorder=4))


def cell(ax, index, center_y, levels):
    """A cell holding its own intracellular ligands, drawn as the bars of Figure 1F."""
    dy = center_y - REFERENCE_Y
    cell_outline(ax, [(x, y + dy) for x, y in BODY], "#e9eef0", "#a5b0b6", .8)
    cell_outline(ax, [(x, y + dy) for x, y in NUCLEUS], "#dbe2e7", "#aab5bb", .6)
    x, width, pitch = 99, 1.5*BAR_SCALE, 2.25*BAR_SCALE
    baseline = center_y + 2.45*BAR_SCALE
    for column, (channel, level) in enumerate(zip(CHANNELS, levels, strict=True)):
        height = .7 * level * BAR_SCALE
        ax.add_patch(Rectangle((x + column*pitch, baseline - height), width, height,
                               facecolor=channel[3], edgecolor="none"))
    subscripted(ax, 105, center_y + 94, "Cell", index)


def exchange(ax, cell_y, vector_y, bend):
    """One arrow between a cell's right side and the external vector. An arrow that changes
    height leaves and arrives level, turning near x = bend."""
    start, tip = (144, cell_y), (287, vector_y)
    controls = [] if cell_y == vector_y else [(bend + 10, cell_y), (bend - 10, vector_y)]
    return start, tip, controls


def draw_cell_ligands(ax):
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.set_axis_off()

    text(ax, 8, 40, "Intracellular", align="left")
    text(ax, 8, 85, "ligands", align="left")
    for index, center_y, levels in CELLS:
        cell(ax, index, center_y, levels)

    # Every cell secretes into the same external vector and senses it. Secretion points from
    # the cell toward the channels, sensing returns to the cell. The arrows of the outer cells
    # mirror each other, with secretion uppermost and sensing lowermost.
    (_, top, _), (_, middle, _), (_, bottom, _) = CELLS
    arrow = dict(head=16, lw=.55)
    for (cell_y, vector_y, bend), secretes in [
            ((top - 16, EXTERNAL_Y - 62, 222), True), ((top + 22, EXTERNAL_Y - 40, 200), False),
            ((middle - 14, EXTERNAL_Y - 14, 0), True), ((middle + 14, EXTERNAL_Y + 14, 0), False),
            ((bottom - 22, EXTERNAL_Y + 40, 200), True), ((bottom + 16, EXTERNAL_Y + 62, 222), False)]:
        start, tip, controls = exchange(ax, cell_y, vector_y, bend)
        if secretes:
            notched_arrow(ax, start, tip, controls=controls, **arrow)
        else:
            notched_arrow(ax, tip, start, controls=controls[::-1], **arrow)
    text(ax, 226, top - 28, "Secrete")
    text(ax, 226, bottom + 52, "Sense")

    x, width, row_height = 364.5, 27.1, 44.5
    y = EXTERNAL_Y - 1.5*row_height
    text(ax, 375.5, y - 59.8, "External")
    text(ax, 375.5, y - 14.8, "ligands")
    for row, (index, symbol_right, baseline, label_color, fill) in enumerate(CHANNELS):
        ax.add_patch(Rectangle((x, y + row * row_height), width, row_height,
                               facecolor=fill, edgecolor="black", linewidth=1,
                               joinstyle="miter"))
        subscripted(ax, symbol_right, baseline + y - 121.8, "c", index, color=label_color)
    for offset in (146.5, 156, 165.5):
        ax.add_patch(Circle((x + width/2, y + offset), 2.65, facecolor="black", edgecolor="none"))


def main():
    output = Path(__file__).with_name("cell_ligands")
    inches_per_unit = 1 / (72 * UNITS_PER_POINT)
    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "savefig.bbox": None}):
        fig = Figure(figsize=(WIDTH * inches_per_unit, HEIGHT * inches_per_unit))
        FigureCanvasAgg(fig)
        draw_cell_ligands(fig.add_axes((0, 0, 1, 1)))
        for extension in (".svg", ".pdf", ".png"):
            fig.savefig(output.with_suffix(extension), transparent=True, dpi=600)


if __name__ == "__main__":
    main()
