# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Figure 3: the protuberance task, the spatial capabilities of its cells, and the learned mechanism.

Panels C-E and G-I plot saved analyses of run 7opnc50y through the functions of those analyses.
The page is laid out in design units and printed at 7/6, so its type is 7 pt (see ../page.py).

    uv run --locked --group paper python paper/main_figures/figure3/build_page.py --panels
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import PercentFormatter
from PIL import Image

import page
import protuberance_drawings
from protuberance_drawings import initiation, lattice, notched_arrow
from page_layout import (AXES, B1, B2, B3, CHART, COLORBAR, FEET, FLOOR, FRAME, FRAME_TOP, FRAMES, GAP, KEY_CENTER,
                         NEIGHBORS, PAGE, PANELS, RIGHT, ROWS, SCENES, STRIP, TILE, ZOOM)

from biomarl.viz import plotting, task_diagram as d

STEM = "figure3"
STUDY = page.SUPPLEMENT / "protuberance_formation/mechanism/secad-move-train2/evidence"
DEATHS = STUDY / "seca-growth-response/four_input"
LATTICE = STUDY / "lattice-link-protection"
HOURS = tuple(round(i * 192 / 5) for i in range(6))
INK = initiation.INK


def native(art, left, top, width, height):
    """Axes at a page rectangle whose units are design units from its own upper left."""
    ax = page.native(art, (left, top, width, height), (width, height))
    return ax


def task(art):
    """A: the initial sheet and the rewarded shape, from the run's configuration."""
    task_grid = page.load("survey_configuration", page.SUPPLEMENT / "survey_task_grid/configuration_diagrams/draw.py")
    config = protuberance_drawings.configuration()
    start, grown = task_grid.protrusion_states(config)
    radii = {key: config["types"][name]["physics"]["cell_radius"] for key, name in [("A", "A"), ("B", "Base")]}
    center = (FRAMES[0] + FRAMES[1] + FRAME) / 2
    lead = "Task"
    line = ": grow one tall, thin bud"
    x = center - (page.width(art, lead, weight="bold") + page.width(art, line)) / 2
    page.text(art, x, B1, lead, weight="bold")
    page.text(art, x + page.width(art, lead, weight="bold"), B1, line)
    page.text(art, center, B1 + page.LEADING, "from a flat sheet of cells", align="center")
    for left, title, state, reward in zip(FRAMES, ("Start", "Goal"), (start, grown), ("low", "high")):
        page.text(art, left + FRAME/2, FRAME_TOP - 4, title, align="center")
        d.population_snapshot(art, (left, FRAME_TOP), FRAME, world_size=config["world"]["size"],
                              positions=state, radii=radii)
        page.text(art, left + FRAME/2, FRAME_TOP + FRAME + 9.5, f"Reward: {reward}", align="center")
    middle = FRAME_TOP + FRAME/2
    notched_arrow(art, (FRAMES[0] + FRAME + 1.6, middle), (FRAMES[1] - 1.6, middle), head=3.2, lw=.7)
    for y, name, words in [(-10.5, "A", "Type A, growing"), (0, "B", "Type B, fixed base")]:
        protuberance_drawings.cell(art, center - 24, FEET[0] + y - 2.1, 2.9, d.CELL_FILLS[name])
        page.text(art, center - 18.5, FEET[0] + y, words)


def render_frames(folder):
    """Replay the policy of C with seed 3 in a 30 x 10 world and render its six hours into a folder."""
    colors = {"A": d.CELL_FILLS["A"], "Base": d.CELL_FILLS["B"], **protuberance_drawings.COLOR}
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, page.MAIN / "fig3d_contact_v01_rollout/render_frames.py",
                    page.PROJECT / "tasks/protuberance_formation", protuberance_drawings.SELECTION, folder.resolve(),
                    json.dumps(HOURS), json.dumps({name: [round(255*c) for c in to_rgb(color)]
                                                   for name, color in colors.items()}),
                    "--tall-world"], cwd=page.PROJECT, check=True)


def rollout(art):
    """C: six hours of the learned policy, from the images in frames/."""
    for i, hour in enumerate(HOURS):
        row, col = divmod(i, 3)
        ax = page.inset(art, (STRIP[0] + col*(TILE + GAP), STRIP[1] + row*(TILE + GAP), TILE, TILE))
        with Image.open(HERE / f"frames/{hour}.png") as frame:
            ax.imshow(np.asarray(frame), interpolation="lanczos")
        ax.set_axis_off()
        ax.text(.94, .93, f"t = {hour} h", transform=ax.transAxes, ha="right", va="top",
                color="white", fontsize=6, weight="bold")


def scene(art, name, kind, heading, words, signal=None):
    """One tissue view of the steering model between its heading and its caption."""
    left, baseline, floor, caption, width = SCENES[name]
    height = initiation.SCENE_HEIGHT * width / initiation.SLOT_W
    # initiation.scene places a view 6.75 + SCENE_HEIGHT below `top`.
    top = floor - 6.75 - initiation.SCENE_HEIGHT
    ax = native(art, left, top, width, height + 20)
    view = initiation.scene(ax, 0, 0, kind, signal, color_by_base=True, slot_width=width)
    for stroke in (*view.lines, *view.patches):
        stroke.set_linewidth(stroke.get_linewidth() * ZOOM)
    center = left + width/2
    if signal is None:
        start = center - (page.width(art, heading) + 9.6)/2
        page.step(art, start + 3.7, baseline - 2.1, name, color="black", radius=3.7)
        page.text(art, start + 9.6, baseline, heading)
    else:
        page.text(art, center, baseline, heading, align="center")
    page.text(art, center, caption, words, align="center")


def steering(art):
    """D: the two fields around one mound, and the thickness at which their balance turns."""
    scene(art, "pull", "mound", "Short-range attraction", "secA pulls toward\nnearby cells", 0)
    scene(art, "push", "mound", "Long-range repulsion", "secD pushes away\nfrom the tissue", 1)
    left, top, width, height = CHART
    ax = page.inset(art, CHART)
    thickness, layers = np.linspace(0, 17, 401), np.arange(1, 21)
    pull, push = (np.stack([initiation.band_edge(n) for n in layers]) / initiation.band_edge(45)).T
    ax.axhline(0, color="#8e989f", lw=.4)
    ax.plot(thickness, initiation.band_drive(thickness), color=INK, lw=1)
    ax.scatter((layers - 1)*initiation.RISE, initiation.GAIN*push - pull, s=5, fc=INK, ec="white", lw=.3,
               zorder=3, clip_on=False)
    ax.set(xlim=(0, 17), ylim=(-.85, 2.1), xticks=[0, 8, 16], yticks=[0, 2], ylabel="Push − pull",
           xlabel="Tissue thickness (cell diameters)")
    page.finish(art, ax, CHART, FEET[1])
    page.text(art, left + width/2 - 4, top - 5, "Analytical thickness-steering relation", align="center")


def stages(art):
    """E: the steering model on four illustrative tissues, in reading order."""
    scene(art, 1, "flat", "Initial flat sheet", "Surface cells\nsteer inward")
    scene(art, 2, "rough", "Random divisions", "Daughters raise\npatches of the sheet")
    scene(art, 3, "mound", "Thickening patch", "The crest\nsteers outward")
    scene(art, 4, "bud", "Bud extension", "Flank cells steer\nup the stalk")
    # Color key, on the foot line.
    words = "Move toward base", "Move away from base"
    x = KEY_CENTER + 10 + (page.width(art, words[0]) - page.width(art, words[1])) / 2
    page.text(art, x, FEET[1], words[1])
    limit = initiation.STEERING_COLOR_LIMIT
    for i, value in enumerate(np.linspace(-limit, limit, 40)):
        art.add_patch(Rectangle((x - 18 + i*.4, FEET[1] - 3.7), .43, 3.2, fc=initiation.outward_color(value), ec="none"))
    page.text(art, x - 20, FEET[1], words[0], align="right")


def link_risk(art, data, edge):
    """G: per-bud death probability of edge and linking cells, as in plot_edge_link_death.py."""
    seeds, bud = np.unique(data["ids"][:, 0], return_inverse=True)
    risk = native_probability(data)
    masks = edge, data["link"]
    counts = np.column_stack([np.bincount(bud[m], minlength=len(seeds)) for m in masks])
    sums = np.column_stack([np.bincount(bud[m], weights=risk[m], minlength=len(seeds)) for m in masks])
    mean = 100 * sums.sum(axis=0) / counts.sum(axis=0)
    each = np.divide(100*sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    weights = np.random.default_rng(58248).multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), 10000)
    low, high = np.quantile(100 * (weights @ sums) / (weights @ counts), [.025, .975], axis=0)
    print(f"G: {len(seeds)} buds, edge {mean[0]:.2f}% ({low[0]:.2f}-{high[0]:.2f}), "
          f"linking {mean[1]:.2f}% ({low[1]:.2f}-{high[1]:.2f})")
    ax = page.inset(art, AXES["G"])
    ax.plot([0, 1], each.T, color="#b8bec2", lw=.4, marker="o", ms=1.7, mew=0, alpha=.65, zorder=1)
    ax.errorbar([0, 1], mean, yerr=[mean - low, high - mean], fmt="o", color="black", ms=2.8, elinewidth=.8,
                capsize=2, capthick=.7, zorder=3)
    ax.set(xlim=(-.38, 1.38), ylim=(0, 1.08*np.nanmax(each)), yticks=[0, 5, 10], xticks=[0, 1],
           ylabel="Death probability per hour")
    ax.set_xticklabels(["", ""])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    page.finish(art, ax, AXES["G"], FEET[2])
    for x, words in enumerate(("Edge\ncells", "Linking\ncells")):
        page.text(art, page.to_page(AXES["G"], (-.38, 1.38), x, "x"), FEET[2] - page.LEADING, words, align="center")


def native_probability(data):
    probe = np.flatnonzero((data["axes"] == "gA") & (data["scales"] == 1)).item()
    return data["probes"][probe].astype(float)


def death_map(art, data, edge):
    """H: death probability over secA level and gradient, with the density of each group of cells."""
    source = page.load("seca_death_density", DEATHS / "plot_seca_natural_death_density.py")
    rect = AXES["H"]
    ax = page.inset(art, rect)
    points = data["obs"][:, [0, 2]].astype(float)
    colors = LinearSegmentedColormap.from_list("mortality", [
        "#fffaf4", "#ffedcf", "#ffc887", "#ed8756", "#c74e38", "#8b262d"])
    field = source.plot_checkpoint_means(ax, points, native_probability(data), data["ids"][:, 0], colors,
                                         AsinhNorm(linear_width=.001, vmin=0, vmax=1))
    bandwidth = points.std(axis=0, ddof=1) * len(points)**(-1/6)
    groups = [("Linking cells", data["link"], "#125679", "-"), ("Edge cells", edge, "#232323", "--")]
    for _, mask, color, style in groups:
        source.density_contours(ax, points[mask], bandwidth, color, style, (.75, .50))
    ax.set(xlim=(0, 7), ylim=(0, 9), xticks=[0, 3, 6], yticks=[0, 4, 8], xlabel="secA level",
           ylabel="secA gradient magnitude")
    page.finish(art, ax, rect, FEET[2])
    auc = json.loads((DEATHS / "edge_link_auc.json").read_text())["edge_classifier"]["auc"]
    over = page.overlay(art)                 # The map has an opaque ground.
    for i, line in enumerate(("Edge vs. link", f"AUC = {auc:.2f}")):
        page.text(over, rect[0] + rect[2] - 1.5, rect[1] + 6.4 + i*page.LEADING, line, align="right")
    bar = art.figure.colorbar(field, cax=page.inset(art, COLORBAR), ticks=[0, .001, .01, .1, 1])
    bar.set_ticklabels(["0%", "0.1%", "1%", "10%", "100%"])
    bar.minorticks_off()
    bar.outline.set_linewidth(page.STROKE)
    bar.ax.tick_params(labelsize=6*ZOOM, length=page.TICK, width=page.STROKE, pad=page.TICK_PAD)
    art.text(PANELS["H"][2] - 3.6, rect[1] + rect[3]/2, "Death prob. per hour", rotation=270, fontsize=6,
             ha="center", va="center", color="black")
    center = rect[0] + rect[2]/2 + 2
    page.text(art, center, B3, "Cell density contours", align="center")
    x = center - 47
    for name, _, color, style in reversed(groups):
        art.plot([x, x + 6.5], [B3 + 5.4]*2, color=color, lw=.9, ls=style if style == "-" else (0, (2.4, 1.3)))
        page.text(art, x + 8, B3 + 7.5, name, color=color)
        x += 8 + page.width(art, name) + 5


def geometry(art):
    """I: four neighborhoods, and where each lies in the space of secA level and gradient."""
    model = json.loads((LATTICE / "panel_h_data.json").read_text())
    rect = AXES["I"]
    left, top, scale = NEIGHBORS
    lattice.neighborhoods(page.moved(art, (0, 0), (left, top), scale), model)
    page.text(art, left + 26.5*scale, FEET[2] - page.LEADING, "Lattice simulations\nof ligand geometry", align="center")
    page.text(art, (left + RIGHT) / 2, B3, "Ligand level and gradient encode neighborhood", align="center")
    # lattice.signal_map draws an 84 x 64 axes on a page of its own, which is set over this rectangle.
    host = native(art, rect[0] - 26, rect[1] - 4, 115, 99)
    with np.load(LATTICE / "geometry_readings.npz") as readings:
        lattice.signal_map(host, dict(readings))
    ax, = host.child_axes
    ax.get_legend().remove()
    ax.set_axes_locator(None)
    ax.set_position(page.inset(art, rect).get_position())
    art.figure.axes[-1].remove()
    ax.set(xticks=[0, 4, 8], yticks=[0, 1, 2, 3])
    page.finish(art, ax, rect, FEET[2])
    # Each cloud is named in the color of its neighborhood.
    for name, x, y, align in [("End", 1.35, 2.66, "center"), ("Edge", 5.65, 2.72, "left"),
                              ("Link", 5.2, 1.4, "left"), ("Interior", 7.0, .78, "center")]:
        page.text(art, page.to_page(rect, (0, 9), x, "x"), page.to_page(rect, (0, 3.2), y), name,
                  color=lattice.GEOMETRY_COLORS[name], align=align)


def draw(art, names):
    with np.load(DEATHS / "confirmation.npz") as saved, np.load(DEATHS / "edge_cell_labels.npz") as labels:
        np.testing.assert_array_equal(saved["ids"], labels["ids"])
        data, edge = {key: saved[key] for key in ("ids", "obs", "link", "axes", "scales", "probes")}, labels["edge"]
    steps = {"A": task, "B": protuberance_drawings.capabilities, "C": rollout, "D": steering, "E": stages, "F": protuberance_drawings.stalk,
             "G": lambda a: link_risk(a, data, edge), "H": lambda a: death_map(a, data, edge), "I": geometry}
    for letter in names:
        steps[letter](art)


def render(names, bounds, path, *, lettered=False, formats=("pdf",)):
    fig, art = page.canvas(bounds)
    draw(art, names)
    if lettered:
        page.letter_panels(art, ROWS)
    page.enlarge(fig)
    found = []
    if lettered:
        found += page.alignment_problems(fig, art, PANELS, AXES, ROWS, exempt="C")  # C holds only frames.
        found += page.text_problems(fig, art, PAGE)
        found += page.drawing_problems(fig)
    page.save(fig, path, formats)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--panels", action="store_true", help="Also write one unlettered page per panel")
    parser.add_argument("--frames", type=Path, help="Render the frames of C again into this folder, and stop")
    args = parser.parse_args()
    if args.frames:
        return render_frames(args.frames)
    page.setup(ZOOM)
    found = page.layout_problems(PAGE, PANELS, AXES, ROWS)
    if found:
        raise SystemExit("\n".join(found))
    if args.panels:
        for name in PANELS:
            render(name, PANELS[name], args.out / "panels" / f"{STEM}_{name}")
    found = render("".join(PANELS), PAGE, args.out / STEM, lettered=True, formats=("pdf", "png"))
    print("\n".join(found) if found else "No layout, alignment or text problems")


if __name__ == "__main__":
    main()
