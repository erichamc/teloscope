# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw Extended Data Fig. 4: spatial capabilities, simulation throughput, and the task of Figure 3.

    uv run --locked --group paper python paper/supplement_analyses/s_spatial_optimization/draw.py

The page helpers are those of the main figures, and the checked configuration of the task is that of
Figure 3.
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
MAIN = HERE.parents[1] / "main_figures"
sys.path[:0] = [str(HERE), str(MAIN), str(MAIN / "figure3")]

import numpy as np
import page
from manuscript_pdf import compose
import layout
import scaling
from layout import AXES, B3, BOX, COLUMNS, FEET, PAGE, PAIRS, PANELS, RATES, ROWS, TABLE_STEP, TABLE_TOP, ZOOM

import protuberance_drawings as figure3  # Its configuration() checks the saved run.
from biomarl.viz import task_diagram as d

STRIP = page.MAIN / "fig3a_spatial_mechanics/draw_schematics.py"


def strip(panels):
    """A: the nine tiles, set closer so that they print at 7 pt across the page."""
    schematics = page.load("spatial_strip", STRIP)
    schematics.PANEL_WIDTH = layout.STRIP_WIDTH
    def save(fig, path, **options):
        """Give the title the form of the other panel titles, and the one small label the type size."""
        title, = fig.texts
        title.set(x=12/schematics.PANEL_WIDTH, y=1 - 5.2/schematics.HEIGHT, ha="left", va="baseline", fontsize=6, color=page.GREY)
        for ax in fig.axes:
            for item in ax.texts:
                if item.get_text() == "Cells":
                    item.set_fontsize(6)
        page.plotting.save_figure(fig, path, formats=("pdf",), transparent=True)

    schematics.plotting = SimpleNamespace(save_figure=save)
    schematics.render(schematics.TILES, panels / "s_spatial_optimization_A", panel=True)


def checkbox(ax, x, y, checked, size=4.4):
    ax.plot(np.array([-1, 1, 1, -1, -1])*size/2 + x, np.array([-1, -1, 1, 1, -1])*size/2 + y,
            color="black" if checked else "#a5b0b6", lw=.55)
    if checked:
        ax.plot([x - 1.3, x - .3, x + 1.6], [y + .1, y + 1.2, y - 1.5], color="black", lw=.8)


def task_box(ax, label="Protuberance task of Figure 3"):
    """A thin box around F-H, with the name of the task set into its top edge."""
    left, top, right, bottom = BOX
    center = (left + right) / 2
    page.text(ax, center, top + 2.1, label, color=page.GREY, align="center")
    half = page.width(ax, label)/2 + 4
    ax.plot([center - half, left, left, right, right, center + half], [top, top, bottom, bottom, top, top],
            color="#a5b0b6", lw=.6, solid_joinstyle="miter")


def capabilities(ax, config):
    """F: what each cell type is given, read from the run's configuration."""
    page.text(ax, 101, B3, "Cell capabilities", align="center")
    types = [config["types"][name] for name in ("A", "Base")]
    for x, name in zip(COLUMNS, "AB"):
        page.text(ax, x, B3 + 14, f"Cell type {name}", align="center")
    on = [t["actions"] for t in types]
    features = [set(t["observables"]["features"]) for t in types]
    wait = types[0]["actions"]["proliferation"]["min_division_time"]
    rows = [("Sense secA and secD levels", [{"field:secA:mean", "field:secD:mean"} <= f for f in features]),
            ("Sense secA and secD gradients", [{"grad:secA", "grad:secD"} <= f for f in features]),
            ("Secrete secA and secD", [set(a["secreted_release_channels"]) == {"secA", "secD"} for a in on]),
            ("Move while touching a cell", [a["velocity"] and a["velocity_requires_contact"] for a in on]),
            (f"Divide, at most every {wait:g} h", [a["proliferation"]["enabled"] for a in on]),
            ("Die", [a["death"]["enabled"] for a in on]),
            ("Regulate A–A adhesion", ["adhA" in a["surface_prod_channels"] for a in on]),
            ("Differentiate or kill", [a["differentiate"] for a in on])]
    for i, (words, allowed) in enumerate(rows):
        y = TABLE_TOP + i*TABLE_STEP
        page.text(ax, 19.5, y, words)
        for x, value in zip(COLUMNS, allowed):
            checkbox(ax, x, y - 2.1, value)
    counts = [t["min_initial"] for t in types]
    page.text(ax, 19.5, FEET[2], f"Start: {counts[0]} A cells on {counts[1]} B cells, reward 1/6")


def adhesion(ax, config):
    """G: the two surface-ligand pairs, with their affinities."""
    affinity = config["biophysics"]["surface_mechanics"]["adhesion_affinity"]
    markers = {"anchorA": "p", "anchorBase": "P", "adhA": "X"}
    center = 255
    page.text(ax, center, B3, "Contact adhesion", align="center")
    for y, left, partner, right, words, value in [
            (PAIRS[0], "anchorA", "B", "anchorBase", "Fixed, holds the bud to its base", affinity["anchorA"]["anchorBase"]),
            (PAIRS[1], "adhA", "A", "adhA", "Regulated by each A cell", affinity["adhA"]["adhA"])]:
        page.text(ax, center, y - 12.5, words, align="center")
        for side, name, ligand in [(-1, "A", left), (1, partner, right)]:
            x = center + side*25
            d.cell(ax, (x, y), name, radius=6)
            d.surface_ligand(ax, (x, y), 6, 0 if side < 0 else 180, markers[ligand], tip_size=4.6)
            figure3.notched_arrow(ax, (center + side*8.6, y), (center + side*1.2, y), head=3.2, lw=.7, color=d.INK)
        page.text(ax, center, y + 14.5, f"Affinity {value:g}", align="center")


def ranges(art, config):
    """H: steady level around one secreting cell, and the coefficients that set it."""
    rect = AXES["H"]
    ax = page.inset(art, rect)
    x = np.linspace(.5, 10, 400)
    for signal in ("secA", "secD"):
        ax.plot(x, figure3.received(signal, x), color=figure3.COLOR[signal], lw=1)
    ax.set(xlim=(0, 10), ylim=(0, 1.02), xticks=[0, 5, 10], yticks=[0, 1], ylabel="Relative level")
    page.finish(art, ax, rect, rect[1] + rect[3] + 18)
    page.text(art, rect[0] + rect[2]/2, B3, "Signal around one secreting cell", align="center")
    page.text(art, rect[0] + rect[2]/2, rect[1] + rect[3] + 16, "Distance (cell diameters)", align="center")
    page.text(art, page.to_page(rect, (0, 10), 5.4, "x"), rect[1] + 24, "secD", color=figure3.COLOR["secD"])
    page.text(art, page.to_page(rect, (0, 10), 2.3, "x"), rect[1] + 45, "secA", color="#c98a00")
    columns = 408, 440
    fields = config["world"]["fields"]
    for x, signal in zip(columns, fields):
        d.signal(art, (x - 9, RATES - 2.1), figure3.SIGNALS[signal], size=3.9)
        page.text(art, x - 5, RATES, signal)
    # The last three lines end on the foot of the row.
    step = (FEET[2] - RATES) / 2
    rows = [("Diffusion (units²/h)", [fields[s]["diffusion"] for s in fields]),
            ("Decay (1/h)", [fields[s]["decay"] for s in fields])]
    for i, (words, values) in enumerate(rows, 1):
        page.text(art, 324, RATES + i*step, words)
        for x, value in zip(columns, values):
            page.text(art, x, RATES + i*step, f"{value:g}", align="center")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for a trial build (default: this one)")
    args = parser.parse_args()
    out = args.out.resolve()
    panels = out / "panels"
    panels.mkdir(parents=True, exist_ok=True)
    page.setup(1)
    strip(panels)
    scaling.HERE, scaling.WIDTH = out, layout.SCALING
    scaling.main()
    page.setup(ZOOM)
    config = figure3.configuration()
    fig, art = page.canvas(PAGE)
    fig.patch.set_alpha(0)
    task_box(art)
    capabilities(art, config)
    adhesion(art, config)
    ranges(art, config)
    page.letter_panels(art, ROWS)
    page.enlarge(fig)
    found = page.text_problems(fig, art, PAGE) + page.drawing_problems(fig)
    page.plotting.save_figure(fig, panels / "s_spatial_optimization_F_H", formats=("pdf",), transparent=True)
    print("\n".join(found) if found else "No layout or text problems")
    # The stamps have a white ground, so the page with the letters lies over them.
    compose(out / "s_spatial_optimization.pdf", layout.PRINT, panels / "s_spatial_optimization_F_H.pdf",
            [(panels / name, *place) for name, *place in layout.STAMPS], drawn_on_top=True)


if __name__ == "__main__":
    main()
