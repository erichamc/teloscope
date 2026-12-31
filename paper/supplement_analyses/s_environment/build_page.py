# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Extended Data Fig. 1: the environment settings, one timestep, and the simulation and training loops.

    uv run --locked --group paper python paper/supplement_analyses/s_environment/build_page.py

simulate.py measures the simulator, and generate.py draws panels A-D and F. This script gives each of them a
place on a 540 pt page and a spread, and puts each letter to the left of its panel. The simulation loop (E),
policy training (G) and training throughput (H) are drawn by the scripts of main_figures and stamped on the
page. --simulate measures the simulator again first.
"""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "main_figures")]

import matplotlib as mpl
from matplotlib.transforms import Bbox

import page
from manuscript_pdf import compose
import generate   # The panel functions, their titles and their native layout.
import simulate
from page_layout import BASELINE, CENTER, GUTTER, INK, LETTERS, ORIGIN, PAGE, RIGHT, ROWS, SPREAD, STAMPS, THROUGHPUT, TIMESTEP

DRAW = {"A": (generate.environment, "fields"), "B": (generate.populations, "population"),
        "C": (generate.pulses, "pulses"), "D": (generate.mutations, "mutants"),
        "F": (lambda art, trace: generate.timestep(art, trace, TIMESTEP), "trace")}


def panel(fig, name):
    """Axes that carry one panel's native coordinates, spread about its origin on this page."""
    x, y, right, foot = generate.PANELS[name]
    y += generate.TITLE_HEIGHT
    if name == "F":
        foot = y + TIMESTEP["foot"]  # Its rows and note run deeper than its native panel.
    left, top = ORIGIN[name]
    # generate.axes places data axes through these bounds: the page as the native layout sees it.
    bounds = (x - left/SPREAD, y - top/SPREAD, x + (PAGE[2] - left)/SPREAD, y + (PAGE[3] - top)/SPREAD)
    art = fig.add_axes(generate.rect(bounds, x, y, right - x, foot - y), gid="art")
    art._page_bounds = bounds
    art.set(xlim=(0, right - x), ylim=(foot - y, 0), autoscale_on=False)
    art.axis("off")
    return art


def ink(fig, art, drawn):
    """Left and right ink edges, in page points, of a panel's drawing and the data axes it made."""
    renderer = fig.canvas.get_renderer()
    boxes = [item.get_window_extent(renderer) for item in [*art.texts, *art.patches, *art.lines, *art.collections]]
    boxes += [ax.get_tightbbox(renderer) for ax in drawn]
    box = Bbox.union([box for box in boxes if box.width or box.height])
    return box.x0 * 72 / fig.dpi, box.x1 * 72 / fig.dpi


def throughput(target):
    """H: the checked benchmark plots, by their own generator, on a page of this figure's size."""
    folder = page.MAIN / "figure1/training_scaling"
    sys.path.insert(0, str(folder))
    source = page.load("training_throughput", folder / "draw.py")
    draw_figure, plotting = source.draw_figure, source.plotting
    size, left, right, gap, top, bottom, heading = (
        THROUGHPUT[key] for key in ("size", "left", "right", "gap", "top", "bottom", "heading"))

    def save(fig, path, *, formats, **options):
        if "pdf" not in formats:
            return
        fig.set_size_inches(size[0] / 72, size[1] / 72)
        plot = (right - left - gap) / 2
        fig.subplots_adjust(left=left / size[0], right=right / size[0], wspace=gap / plot,
                            top=1 - top / size[1], bottom=bottom / size[1])
        fig._suptitle.set(x=(left + right) / 2 / size[0], y=1 - heading / size[1])
        plotting.save_figure(fig, target, formats=("pdf",), transparent=True)

    def draw(*args):
        """Read from the benchmark's folder, and write its summary table to a temporary one."""
        with TemporaryDirectory() as scratch:
            source.HERE = Path(scratch)
            source.plotting = SimpleNamespace(save_figure=save, conform_style=plotting.conform_style)
            draw_figure(*args)

    source.draw_figure = draw
    arguments, sys.argv = sys.argv, [str(folder / "draw.py"), "--pair"]
    try:
        with mpl.rc_context():
            source.main()
    finally:
        sys.argv = arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for a trial build (default: this one)")
    parser.add_argument("--simulate", action="store_true", help="Measure the simulator again first")
    args = parser.parse_args()
    out = args.out.resolve()
    panels = out / "panels"
    panels.mkdir(parents=True, exist_ok=True)
    if args.simulate:
        simulate.main()
    data = json.loads((HERE / "demonstrations.json").read_text())
    if data["source_sha256"] != simulate.source_hashes():
        raise ValueError("Simulator sources changed; refresh the measurements with --simulate")
    for name in ("simulation_loop", "policy_training"):
        page.load(name, page.MAIN / "figure1" / name / "draw.py").main(panels, ("pdf",))
    throughput(panels / "s_environment_H")
    page.setup()
    mpl.rcParams.update({"axes.labelsize": 6, "axes.labelpad": 1.5})
    fig, art = page.canvas(PAGE)
    fig.patch.set_alpha(0)
    found = []
    for name, (draw, key) in DRAW.items():
        before = list(fig.axes)
        own = panel(fig, name)
        draw(own, data[key])
        page.text(art, CENTER[name], BASELINE[name], generate.TITLES[name], color=page.GREY, align="center")
        fig.canvas.draw()
        left, right = ink(fig, own, [ax for ax in fig.axes if ax not in before and ax is not own])
        # The layout table states where each panel's ink begins. Fail if the drawing has moved.
        if abs(left - LETTERS[name] - GUTTER) > .5:
            found.append(f"{name} starts {left - LETTERS[name]:.1f} pt right of its letter, not {GUTTER}")
        ends_row = name in "BDF"
        if (ends_row and abs(right - RIGHT) > .5) or abs(right - left - (INK[name][1] - INK[name][0])) > .5:
            found.append(f"{name} ends at {right:.1f} pt, {right - left:.1f} pt wide")
    page.letter_panels(art, ROWS)
    found += page.text_problems(fig, art, PAGE)
    found += page.drawing_problems(fig)
    page.plotting.save_figure(fig, panels / "s_environment_drawn", formats=("pdf",), transparent=True)
    print("\n".join(found) if found else "No layout or text problems")
    compose(out / "s_environment.pdf", PAGE, panels / "s_environment_drawn.pdf",
            [(panels / name, *place) for name, *place in STAMPS])


if __name__ == "__main__":
    main()
