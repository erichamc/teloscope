# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Figure 2: how circuits resist sensing mutation, in size control and then in ratio control.

The plotted series are the saved population-size series and the seed-14 ratio analyses. The page is
laid out in design units and printed at 7/6, so its type is 7 pt (see ../page.py).

    uv run --locked --group paper python paper/main_figures/figure2/build_page.py --panels
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import matplotlib as mpl
import numpy as np

import page
from page_layout import AXES, FOOT, HEAD, PAGE, PANELS, RATIO_FRAME, RATIO_TASK, RATIO_XLABEL, ROWS, ZOOM
from question_drawing import question
import ratio_drawings as drawings
from ratio_drawings import figure2, marks

from biomarl.viz import plotting, task_diagram

import population_ratio as ratio  # Colors and the cached actor responses.

seed14 = ratio.seed14
# A-signal level that the arrowhead above L points at. Along the top of the map, up to twice this
# level, the naive growth rate exceeds 0.9 and the mutant-trained growth rate is zero.
DIFFERENCE = .1
SERIES = page.MAIN / "figure2/population_size.npz"
STEM = "figure2"


def axes(art, letter):
    return page.inset(art, AXES[letter])


def finish(art, ax, letter):
    page.finish(art, ax, AXES[letter], FOOT[letter])


def trajectories(art, letter, key, colors):
    ax = axes(art, letter)
    with np.load(SERIES) as data:
        ax.axhline(12, color="black", ls="--", lw=.6)
        for i, color in enumerate(colors):
            ax.plot(data[f"{key}_x{i}"], data[f"{key}_y{i}"], color=color, lw=.8 if i == 0 else .9)
        limits = tuple(data[f"{key}_ylim"])
        ends = [float(data[f"{key}_y{i}"][-1]) for i in range(len(colors))]
        ax.set(xlim=data[f"{key}_xlim"], ylim=limits)
    ax.set(xticks=[0, 100], yticks=[0, 20], xlabel="Time (hours)", ylabel="Cells")
    finish(art, ax, letter)
    return [page.to_page(AXES[letter], limits, end) for end in ends]


def size_mutants(art):
    naive, trained = trajectories(art, "B", "G", ("#a887ba", marks.MUTANT))
    page.heading(art, AXES["B"], ["Rare sensing mutants"], HEAD["B"][1])
    right = AXES["B"][0] + AXES["B"][2] + 2.2
    page.text(art, right, naive + 5.6, "Naive\ncircuit", color=marks.NAIVE)
    page.text(art, right, trained + 9.2, "Mutant-\ntrained\ncircuit", color=marks.MUTANT)


def proliferation(art):
    rect = AXES["C"]
    ax = axes(art, "C")
    with np.load(SERIES) as data:
        for i, color in enumerate(("#9e77b2", marks.MUTANT)):
            ax.plot(data[f"H_x{i}"], data[f"H_y{i}"], color=color, lw=.9)
        ax.set(xlim=data["H_xlim"], ylim=data["H_ylim"])
    ax.set(xticks=[0, 2], yticks=[0, .5], yticklabels=["0", "0.5"], xlabel="[Cytokine]", ylabel="Probability")
    finish(art, ax, "C")
    words = "Proliferation"
    start = rect[0] + rect[2]/2 - (13.7 + page.width(art, words))/2
    marks.proliferation(art, start + 11.5, HEAD["C"][1] - 6.3)
    page.text(art, start + 13.7, HEAD["C"][1], words)
    # The curves share the low-cytokine corner, so they are named in a key beside the flat tail.
    x, y = rect[0] + 22, rect[1] + 9
    for dy, color, value in [(0, marks.NAIVE, "Naive"), (7.6, marks.BIPHASIC, "Mutant-\ntrained")]:
        marks.line(art, [(x, y + dy - 1.65), (x + 5, y + dy - 1.65)], color, lw=1)
        page.text(art, x + 6.6, y + dy, value, color=color)


def patched(art):
    # The panel says something about mutants only if the plotted replicate holds one throughout, and if the
    # same replicate is taken over when the naive symbolic circuit is left unpatched.
    with np.load(SERIES) as data:
        capacity = data["J_ylim"][1] - 1
        if (data["J_mutants"].min() < 1 or data["J_unpatched_cells"][int(data["J_replicate"]), -1] < capacity
                or data["J_y1"].max() > (12 + capacity)/2):
            raise ValueError("D: the saved replicate does not test the patched circuit against sensing mutants")
    end, _ = trajectories(art, "D", "J", ("#9972af", "#9972af"))
    page.heading(art, AXES["D"], [[("Biphasic function", marks.BIPHASIC)],
                                  [("rescues ", "black"), ("naive circuit", marks.NAIVE)]], HEAD["D"][0])
    page.text(art, AXES["D"][0] + AXES["D"][2] + 2.2, end - 4.6, "Patched\nnaive\ncircuit", color=marks.NAIVE)


def ratio_task(art):
    """E: the sketch of the ratio task. Its frame is level with the axes of B-D and its heading moves onto
    the heading lines of the row. It has no tick labels, so its x label stays beside its axis."""
    moved = page.moved(art, **RATIO_TASK)
    figure2.ratio_task(moved)
    lines = {"Size-invariant composition": HEAD["E"][0], "homeostasis (e.g. in blood)?": HEAD["E"][1],
             "Cell type A count": RATIO_XLABEL}
    center = RATIO_FRAME[0] + RATIO_FRAME[2] / 2
    for item in list(moved.texts):
        if item.get_text() in lines:
            page.text(art, center, lines.pop(item.get_text()), item.get_text(), color=item.get_color(), align="center")
            item.remove()
    assert not lines, f"The ratio-task sketch no longer has {sorted(lines)}"


def count_dynamics(art):
    rect = AXES["G"]
    ax = axes(art, "G")
    with np.load(seed14.CACHE / "D_count_dynamics.npz") as data:
        seed14.draw_portrait(ax, data["support"], data["mean_delta"], data["edges"],
                             ("A count", "B count"), stream_color="#909194", stream_width=.6)
    ax.set(xticks=(0, 16, 32), yticks=(0, 16, 32))
    finish(art, ax, "G")
    page.heading(art, rect, ["Counts converge on", "the target ratio"], HEAD["G"][0])
    x, y = rect[0] + rect[2] + 6, rect[1] + 6
    page.text(art, x, y, "Density")
    marks.gradient(art, (x + 1, y + 4, x + 5, y + 26), ["#c33336", "#dc8878", "#fcf1eb"], vertical=True)
    page.text(art, x + 7, y + 8.6, "High")
    page.text(art, x + 7, y + 25.6, "Low")


def growth_map(art, letter, condition, cell):
    ax = axes(art, letter)
    net, _ = ratio.receiver(condition, cell)
    image = seed14.draw_heatmap(ax, net, cmap=ratio.GROWTH)
    if letter == "I":  # Its y axis is that of H beside it.
        ax.set_ylabel("")
    finish(art, ax, letter)
    return net, image


def colorbar(art, image, x, y):
    cax = page.inset(art, (x, y, 5, 30))
    bar = art.figure.colorbar(image, cax=cax, ticks=[-1, 0, 1])
    bar.outline.set_linewidth(plotting.SPINE_WIDTH)
    bar.ax.tick_params(labelsize=6 * ZOOM, length=page.TICK, width=page.STROKE, pad=page.TICK_PAD)
    page.text(art, x, y - 11.6, "Growth\nrate")


def naive_growth(art, responses):
    for letter, cell in [("H", "A"), ("I", "B")]:
        responses["clean", cell], image = growth_map(art, letter, "clean", cell)
        page.heading(art, AXES[letter], [[(f"Cell type {cell}", drawings.TYPE[cell])]], HEAD[letter][1])
    colorbar(art, image, AXES["I"][0] + AXES["I"][2] + 6, AXES["I"][1] + 17)


def tuning(art):
    rect = AXES["J"]
    ax = axes(art, "J")
    with np.load(seed14.HERE / "clean_model/tuning.npz") as data:
        np.testing.assert_allclose(data["qA_fold"], [.25, .5, 1, 2, 4])
        density = seed14.tuning_density(data["support"])
    seed14.draw_tuning_contours(ax, density, seed14.SECRETION_CMAP(np.linspace(0, 1, len(density))))
    ax.set(xticks=(16, 32), yticks=(16, 32))
    finish(art, ax, "J")
    page.heading(art, rect, ["Secretion rate tunes the ratio", "in the symbolic circuit"], HEAD["J"][0])
    x, y = rect[0] + rect[2] + 6, rect[1] + 6
    page.text(art, x, y, "A signal\nsecretion")
    marks.gradient(art, (x + 1, y + 11.2, x + 5, y + 33.2), ratio.SECRETION_KEY, vertical=True)
    page.text(art, x + 7, y + 15.8, "4×")
    page.text(art, x + 7, y + 32.8, "0.25×")


def ratio_mutants(art):
    rect = AXES["K"]
    ax = axes(art, "K")
    seed14.draw_count_trajectories_by_size(ax, colors=(seed14.FIG2_NAIVE, marks.MUTANT))
    finish(art, ax, "K")
    page.heading(art, rect, ["Own-signal sensing mutant"], HEAD["K"][1])
    # Each circuit is named beside where its trajectories end. The marker key takes the empty corner.
    right = rect[0] + rect[2] + 3
    page.text(art, right, page.to_page(rect, (0, 34), 31.5), "Naive\ncircuit", color=marks.NAIVE)
    page.text(art, right, page.to_page(rect, (0, 34), 20.5), "Mutant-\ntrained\ncircuit", color=marks.MUTANT)
    x, y = rect[0] + 27.5, rect[1] + rect[3] - 11.5
    marks.dot(art, x + 2.4, y - 2.1, 1.65, "white", "black", lw=.6)
    page.text(art, x + 7.4, y, "Start")
    ends = [seed14.size_shades(base)[size] for size in ("large", "small")
            for base in (marks.MUTANT, seed14.FIG2_NAIVE)]
    for i, color in enumerate(ends):
        marks.dot(art, x + .9 + 3.08*(i % 2), y + 4.0 + 2.44*(i // 2), 1.09, color)
    page.text(art, x + 7.4, y + 7.2, "End")


def trained_growth(art, responses):
    for cell in "AB":  # Type B is drawn in M only as a link, and is checked there.
        responses["ab-ko", cell], _ = ratio.receiver("ab-ko", cell)
    growth_map(art, "L", "ab-ko", "A")
    page.heading(art, AXES["L"], [[("Mutant-trained circuit", marks.MUTANT)],
                                  [("Cell type A", drawings.TYPE["A"])]], HEAD["L"][0])
    # One arrowhead above the map marks where it differs from H: with little of its own signal,
    # the naive cell grows fastest and the mutant-trained cell does not grow.
    naive, trained = responses["clean", "A"], responses["ab-ko", "A"]
    levels = np.linspace(0, 2, naive.shape[0])
    marked = levels <= 2 * DIFFERENCE
    assert naive[-1, marked].min() > .9 and np.abs(trained[-1, marked]).max() < .05
    rect = AXES["L"]
    x = page.to_page(rect, (0, 2), DIFFERENCE, "x")
    task_diagram.dart_head(art, (x, rect[1] - 1.2), (x, rect[1] - 6.2), head=5, color="black")


def draw(art, names):
    responses = {}
    steps = {
        "A": question, "B": size_mutants, "C": proliferation, "D": patched, "E": ratio_task,
        "F": drawings.configuration, "G": count_dynamics,
        "H": lambda a: naive_growth(a, responses), "I": None, "J": tuning, "K": ratio_mutants,
        "L": lambda a: trained_growth(a, responses), "M": lambda a: drawings.circuits(a, responses),
    }
    # I shares H's color scale, L marks its difference from H, and M draws what H and L measured.
    needed = set(names) | ({"H", "L"} if "M" in names else set()) | ({"H"} if set("IL") & set(names) else set())
    for letter, step in steps.items():
        if letter in needed and step:
            step(art)


def render(names, bounds, path, *, lettered=False, formats=("pdf", "png")):
    fig, art = page.canvas(bounds)
    draw(art, names)
    found = []
    if lettered:
        page.letter_panels(art, ROWS)
    page.enlarge(fig)
    if lettered:
        # E ends at the x label of its sketch, which stands beside its axis.
        found += page.alignment_problems(fig, art, PANELS, {**AXES, "E": RATIO_FRAME}, ROWS, own_foot="E")
        found += page.ink_problems(fig, art, PANELS, ROWS)
        found += page.text_problems(fig, art, PAGE)
        found += page.drawing_problems(fig)
    page.save(fig, path, formats)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--panels", action="store_true", help="Also write one unlettered page per panel")
    args = parser.parse_args()
    page.setup(ZOOM)
    found = page.layout_problems(PAGE, PANELS, {**AXES, "E": RATIO_FRAME}, ROWS)
    if found:
        raise SystemExit("\n".join(found))
    if args.panels:
        for name in PANELS:
            render(name, PANELS[name], args.out / "panels" / f"{STEM}_{name}", formats=("pdf",))
    found = render("".join(PANELS), PAGE, args.out / STEM, lettered=True, formats=("pdf", "png"))
    print("\n".join(found) if found else "No layout, alignment or text problems")


if __name__ == "__main__":
    main()
