# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Redraw Fig1_v1 panels I–J in artboard points. Pass --artboard-png for a placement preview."""

import argparse
from math import cos, radians, sin
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, PathPatch, Rectangle
from matplotlib.path import Path as Curve
from PIL import Image

from biomarl.viz import plotting, task_diagram as diagram
from paper.supplement_analyses.survey_mechanisms.mechanism_grid import check_text

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from fig1_cell_ligands.draw import CHANNELS, notched_arrow

# Upper-left coordinates on the 540 × 355.4 pt A–M artboard.
LEFT, TOP, RIGHT, BOTTOM = 4, 254, 208.4, 354
WIDTH, HEIGHT = RIGHT - LEFT, BOTTOM - TOP
AXIS_WIDTH = plotting.SPINE_WIDTH
TARGET = "#bc352b"  # the label of the target-size observation


def label(ax, x, y, text, *, size=6, **kwargs):
    return diagram.label(ax, (x, y), text, size=size, color=kwargs.pop("color", "black"), **kwargs)


def curve(ax, vertices, *, color, width, dashed=False):
    path = Curve(vertices, [Curve.MOVETO] + [Curve.CURVE4] * (len(vertices) - 1))
    ax.add_patch(PathPatch(path, fill=False, edgecolor=color, linewidth=width,
                           linestyle=(0, (1.4, 1.3)) if dashed else "solid"))


def convergence(ax):
    label(ax, 61.4, 268.3, "Population size homeostasis")
    label(ax, 61.4, 275.6, r"$\mathbf{Task}$: regulate to target size")
    ax.plot([20.99, 20.99, 99.35], [279.53, 325.4, 325.4], color="black",
            lw=AXIS_WIDTH, solid_capstyle="butt", solid_joinstyle="miter")
    label(ax, 15.4, 302.5, "Cell count", rotation=90)
    label(ax, 55.7, 330.8, "Time")

    # The four paths in Fig1_v1.ai illustrate convergence from above and below
    # a sensed target. Coordinates are in this drawing's point coordinate system.
    paths = [
        ((.239, .710, .290), [(22.87, 280.79), (24.57, 282.94), (27.28, 285.92), (31.20, 288.62),
                              (38.39, 293.57), (45.54, 294.77), (52.03, 295.58),
                              (67.98, 297.58), (82.96, 297.67), (93.68, 297.35)]),
        ((.573, .784, .243), [(22.87, 291.4), (25.47, 292.65), (29.41, 294.31), (34.39, 295.58),
                              (38.67, 296.66), (42.37, 297.1), (45.76, 297.35),
                              (54.31, 297.96), (72.74, 298.16), (96.86, 297.49)]),
        ((.878, .898, .106), [(22.87, 305.34), (25.09, 304.17), (28.40, 302.61), (32.61, 301.34),
                              (40.68, 298.92), (47.24, 299.02), (50.05, 299.04),
                              (60.18, 299.11), (76.60, 298.43), (98.36, 297.35)]),
        ((1.000, .835, .298), [(22.87, 322.37), (24.46, 319.46), (27.13, 315.46), (31.42, 311.73),
                              (37.47, 306.47), (43.88, 304.37), (50.47, 302.72),
                              (67.77, 298.38), (85.16, 297.5), (95.38, 297.35)]),
    ]
    for color, points in paths:
        curve(ax, points, color=color, width=.95)
    ax.plot([21.4, 99.35], [297.91, 297.91], color="black", lw=.75, ls=(0, (1, 1.2)))
    label(ax, 82.8, 288.1, "Sensed\ntarget size")
    notched_arrow(ax, (98.3, 288.6), (98.1, 295.7), controls=[(101, 290.6), (101, 293.5)],
                  head=2.7, lw=.6)
    # The size reward the task scores, under the goal it rewards.
    label(ax, 25.5, 345.3, r"$R_t \sim e^{-d/\sigma}$", size=8)
    label(ax, 45.5, 340.9, r"$d = \left\vert\,\mathrm{count} - \mathrm{target}\,\right\vert$", align="left")
    label(ax, 45.5, 348.8, "σ = size tolerance", align="left")


def cell(ax, x, y, width, height, *, upper=False, angle=0):
    # Match D's pale cell body and off-center nucleus in the original J.
    body = ("#f2f5f6", "#becbd0") if upper else ("#e9eef0", "#a5b0b6")
    nucleus = ("#e9eef0", "#d3dce0") if upper else ("#dbe2e7", "#aab5bb")
    for cx, w, h, colors, lw in [(x, width, height, body, .34 if upper else .76),
                                  (x - width * .11, width * .39, height * .39,
                                   nucleus, .22 if upper else .48)]:
        ax.add_patch(Ellipse((cx, y), w, h, angle=angle, facecolor=colors[0],
                             edgecolor=colors[1], linewidth=lw))


def observations_and_actions(ax):
    label(ax, 114.8, 282.9, "Observations", align="left")
    ax.plot([114.8, 150.5], [286.6, 286.6], color="black", lw=.4)
    _, _, _, green, _ = CHANNELS[0]
    # The drawing sits 6 pt below its Fig1_v1 position, in the room its reward equation left.
    # Adjacent entries are the two observations. Only the cytokine is secreted.
    x, y, w, h = 166.8, 290.2, 9.4, 6.3
    tip_offset = 1.9  # Points from the vector outline's centerline.
    label(ax, x - 2, y + h/2, "Cytokine amount  c₁", align="right", color=green)
    label(ax, x + 2*w + 2, y + h/2, "Target\nsize", align="left", color=TARGET)
    for col, color in enumerate((green, plotting.soften("#c53c34", .4))):
        ax.add_patch(Rectangle((x + col*w, y), w, h, facecolor=color,
                               edgecolor="black", linewidth=.65))

    for cx, cy, angle, start, fraction in [
        (157.8, 277.3, -18, (160.7, 283.2), .14),
        (171.5, 272.8, 12, (171.5, 280.1), .50),
        (188.0, 277.3, 20, (184.8, 283.2), .86),
    ]:
        cell(ax, cx, cy, 12.0, 12.8, upper=True, angle=angle)
        diagram.dart(ax, start, (x + fraction*w, y - tip_offset), head=2.7, color="black", lw=.58)

    # Dotted branches and question marks retain the original drawing's
    # unspecified policy dependence of each action on the observations.
    label(ax, 123.4, 310.4, "Actions", align="left")
    ax.plot([123.4, 143.5], [314, 314], color="black", lw=.4)
    # The branches are black: a branch does not say which observation sets its action.
    for points, question in [
        ([(164.8, 299.2), (158, 300.2), (149.6, 305), (149.6, 311)], (156, 309.4)),
        ([(169.2, 299.5), (167.1, 302.7), (165, 307), (165, 311)], (162, 309.4)),
        ([(182.7, 299.5), (190, 300.4), (197.5, 304.1), (197.5, 311)], (192.9, 309.4)),
    ]:
        curve(ax, points, color="black", width=.7, dashed=True)
        cx, cy = points[-1]
        ax.add_patch(Circle((cx, cy + .75), 1.6, fc="black", ec="none"))
        label(ax, *question, "?", size=6.2)

    # The focal cell reaches the same green entry from below.
    notched_arrow(ax, (174.7, 315), (x + w/2, y + h + tip_offset),
                  controls=[(176.3, 308.4), (173.8, 300.6 + tip_offset)], head=3.5, lw=.78)
    for cx, text in [(146.2, "Divide"), (175, "Secrete"), (200.7, "Die")]:
        label(ax, cx, 318.6, text, style="italic")
    cell(ax, 175.8, 330.6, 19.7, 18.1)
    # An open circle with the arrowhead tangent to its lower-right end.
    cx, cy, radius = 154.0, 330.5, 6.6
    end_angle = 55
    ax.add_patch(Arc((cx, cy), 2*radius, 2*radius, theta1=end_angle, theta2=318,
                     color="black", linewidth=.9))
    angle = radians(end_angle)
    end = (cx + radius*cos(angle), cy + radius*sin(angle))
    tip = (end[0] + 3.2*sin(angle), end[1] - 3.2*cos(angle))
    notched_arrow(ax, end, tip, head=4.2, lw=.9)
    diagram.dart(ax, (189.1, 330.6), (195.8, 330.6), head=4.4, color="black", lw=.9)
    diagram.loss(ax, (201.9, 330.6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artboard-png", type=Path, help="Current 540 × 355.4 pt Fig1_v1 PNG export")
    parser.add_argument("--manuscript-parts", type=Path, help="Write separate I and J drawings here")
    args = parser.parse_args()
    diagram.apply_style()
    def draw_page(drawings):
        fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(LEFT, RIGHT), ylim=(BOTTOM, TOP), aspect="equal")
        ax.set_axis_off()
        for drawing in drawings:
            drawing(ax)
        return fig

    fig = draw_page((convergence, observations_and_actions))
    check_text(fig)
    plotting.save_figure(fig, OUT / "population_size_ij", formats=("svg", "pdf", "png"), dpi=400)
    if args.manuscript_parts:
        for name, draw in [("I", convergence), ("J", observations_and_actions)]:
            plotting.save_figure(draw_page([draw]), args.manuscript_parts / name, formats=("pdf",))

    if args.artboard_png:
        with Image.open(args.artboard_png) as source, Image.open(OUT / "population_size_ij.png") as insert:
            if abs(source.height - source.width * 355.4 / 540) > 1:
                raise ValueError("Expected the A–M Fig1_v1 artboard aspect ratio")
            bounds = tuple(round(v * scale) for v, scale in zip((LEFT, TOP, RIGHT, BOTTOM),
                           [source.width/540, source.height/355.4] * 2))
            page = source.convert("RGB")
            patch = insert.resize((bounds[2]-bounds[0], bounds[3]-bounds[1]), Image.Resampling.LANCZOS)
            page.paste("white", bounds)
            page.paste(patch, bounds[:2], patch)
            page.save(OUT / "figure1_with_population_size_ij.png")


if __name__ == "__main__":
    main()
