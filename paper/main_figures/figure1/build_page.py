# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Figure 1: cellular capabilities, multicellular circuit designs and functions (A), the four steps of the
framework (B-E), and population-size control followed through those steps (F-O).

A is drawn by opening.py with the glyphs of circuits.py, B by multi_agent_problem.py, and C-E and G by
framework_drawings.py. F is the drawing of population_size/schematics.py. H is plotted from the metrics saved during
training, I from a saved replay of the trained policy, J-M and O from the saved series of the learned and the symbolic
policy, and N is the circuit of Extended Data Fig. 2G.

The page is laid out in design units and printed at 7/6, so its type is 7 pt (see ../page.py).

    uv run --locked --group paper python paper/main_figures/figure1/build_page.py --panels
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np

import page
from page_layout import (AXES, BESIDE, CAPABILITIES, CIRCUIT, CIRCUIT_CENTER, FOOT, GOAL, GOAL_FRAME, HEAD, HEADINGS4,
                         LETTER_ROWS, PAGE, PANELS, ROWS, STEP_TITLES, TICK_LABELS, ZOOM)
import framework_drawings as drawings
from framework_drawings import marks, population
from multi_agent_problem import specify_goal
from opening import opening

# Figure 2: its target and scale colors. A folder here has the same name, so the module is loaded by its file.
figure2_plots = page.load("figure2_population_size", page.MAIN / "figure2/population_size.py")

sys.path.insert(0, str(page.SUPPLEMENT / "fig2e_symbolic_refit"))
from refit import draw_symbolic_replays

symbolic = page.load("sizecontrol_symbolic", page.SUPPLEMENT / "s_sizecontrol/symbolic.py")

STEM = "figure1"
SERIES = page.MAIN / "figure2/population_size.npz"
REPLAYS = page.SUPPLEMENT / "fig2e_symbolic_refit/replays.npz"
PERTURBATIONS = HERE / "population_size/perturbations.npz"
METRICS = page.PROJECT / "tasks/population_size/runs/training-checkpoints/metrics/metrics_time_env.npz"
TARGET_COLORS = {4: "#52caef", 8: "#758bc6", 12: "#8d5da6", 16: "#b953a0"}
CELL_LIMITS, CELL_TICKS = (1.95, 25.05), (10, 20)
STEPS = {"F": (1, "Goal"), "G": (2, "Cellular capabilities"), "H": (3, "Learning"), "J": (4, "Explain the learned circuit")}
EVENT = dict(marker="v", ms=4, mew=0, color="black", ls="none")  # A perturbation, above the axes.


def step_heading(art, letter):
    """The grey title of a step of the size-control task, placed by the layout table, with a line over the panels that
    follow where it heads more than one."""
    number, words = STEPS[letter]
    x, align, rule = STEP_TITLES[letter]
    baseline = HEAD[letter][0]
    drawings.step_title(art, x, baseline, number, words, color=page.GREY, align=align)
    if rule:
        marks.line(art, [(x + 10.6 + page.width(art, words) + 4, baseline - 2.1), (rule, baseline - 2.1)],
                   page.GREY, lw=.5)


def goal(art):
    """F: population size converging on a setpoint, and the reward for it."""
    moved = page.moved(art, **GOAL)
    population.convergence(moved)
    # The sketch has no ticks. Its x label is set again, level with the tick labels of H and I.
    label, = [item for item in moved.texts if item.get_text() == "Time"]
    label.remove()
    page.text(art, GOAL_FRAME[0] + GOAL_FRAME[2]/2, GOAL_FRAME[1] + GOAL_FRAME[3] + TICK_LABELS, "Time",
              align="center")


def capabilities(art):
    """G: what a cell of this task senses and does, with what it senses as pools of dots."""
    drawings.capabilities_example(page.moved(art, **CAPABILITIES))


def training_reward(art):
    """H: mean reward of the training run whose checkpoints Extended Data Fig. 2 A and C follow."""
    with np.load(METRICS) as history:
        values = history["global_reward"]
        if values.shape != (512, 128, 1) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete or unexpected reward history in {METRICS}")
        reward = values[:, :, 0].mean(axis=1, dtype=np.float64)
    rect = AXES["H"]
    ax = page.inset(art, rect)
    ax.plot(np.arange(1, len(reward) + 1), reward, color="#262626", lw=.65)
    ax.set(xlim=(0, 512), xticks=[0, 256, 512], xlabel="Training updates", ylim=(0, 1),
           yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"], ylabel="Mean reward")
    page.finish(art, ax, rect, FOOT["H"])


def perturbations(art):
    """I: the trained policy at four targets, with cells added every 200 hours."""
    rect = AXES["I"]
    ax = page.inset(art, rect)
    with np.load(PERTURBATIONS) as data:
        targets, counts, interval = data["targets"], data["counts"], int(data["pulse_interval"])
    np.testing.assert_array_equal(targets, sorted(TARGET_COLORS))
    assert counts.shape == (4, 1000) and np.isfinite(counts).all() and interval == 200
    hours = np.arange(counts.shape[1])
    pulses = np.arange(interval, len(hours), interval)
    assert (counts[:, pulses] > counts[:, pulses - 1]).all()   # Each marked hour is a perturbation.
    for target, trace in zip(targets, counts, strict=True):
        ax.axhline(target, color="black", ls="--", lw=.5, alpha=.9)
        ax.plot(hours, trace, color=TARGET_COLORS[int(target)], lw=.8, alpha=.9)
    ax.set(xlim=(0, hours[-1]), xticks=[0, 500, 1000], ylim=CELL_LIMITS, yticks=CELL_TICKS,
           xlabel="Time (hours)", ylabel="Cells")
    page.finish(art, ax, rect, FOOT["I"])
    # A black triangle above the axes at each pulse, named once above them.
    xs = [page.to_page(rect, (0, hours[-1]), pulse, "x") for pulse in pulses]
    art.plot(xs, np.full(len(xs), rect[1] - 3.2), **EVENT)
    page.text(art, rect[0] + rect[2]/2, rect[1] - 7.6, "Perturbations", align="center")
    right = rect[0] + rect[2] + 4
    page.text(art, right, page.to_page(rect, CELL_LIMITS, 16) - 6.2, "Target")
    for target in targets:
        page.text(art, right, page.to_page(rect, CELL_LIMITS, target) + 2.1, f"{target:g}",
                  color=TARGET_COLORS[int(target)])


def glyph_heading(art, rect, glyph, words):
    """A response-function heading: the action's glyph and its name, centered over the axes."""
    baseline, middle = HEADINGS4[1], HEADINGS4[1] - 2.15
    reach = {"proliferation": 10.3, "death": 10.4, "secretion": 4.5}[glyph]
    gap = 3.2
    left = rect[0] + rect[2]/2 - (reach + gap + page.width(art, words))/2
    if glyph == "proliferation":
        marks.proliferation(art, left + 9.64, middle - 3.6)
    elif glyph == "death":
        marks.death(art, left + 5.2, middle)
    else:
        marks.secrete(art, (left + 2.25, middle - 4.75))
    page.text(art, left + reach + gap, baseline, words)


def responses(art, names="JKLM"):
    """J-M: the response functions of the learned policy, on like axes."""
    panels = [("J", "A", "proliferation", "Proliferation", "Probability", [0, .5], ["0", "0.5"]),
              ("K", "B", "death", "Death", "Probability", [0, .25], ["0", "0.25"]),
              ("L", "C", "secretion", "Secretion", "Cytokine flux", [0, 2], ["0", "2"]),
              ("M", "D", None, "Prolif. – death", "Growth rate", [-.5, 0, .5], ["−0.5", "0", "0.5"])]
    colors = figure2_plots.TARGET
    with np.load(SERIES) as data:
        for letter, source, glyph, words, ylabel, ticks, tick_names in panels:
            if letter not in names:
                continue
            rect = AXES[letter]
            ax = page.inset(art, rect)
            if source == "D":
                ax.axhline(0, color="black", ls="--", lw=.5)
            for i, color in enumerate(colors):
                ax.plot(data[f"{source}_x{i}"], data[f"{source}_y{i}"], color=color, lw=.7)
                if source == "D":
                    ax.scatter(*data[f"D_marker{i}"].T, s=12, color=color, linewidths=0, zorder=5)
            ax.set(xlim=data[f"{source}_xlim"], ylim=data[f"{source}_ylim"], xticks=[0, 2], yticks=ticks,
                   yticklabels=tick_names, xlabel="[Cytokine]", ylabel=ylabel)
            page.finish(art, ax, rect, FOOT[letter])
            if glyph:
                glyph_heading(art, rect, glyph, words)
            else:
                page.heading(art, rect, [words], HEADINGS4[1])
    if "J" in names:    # One key for the four targets, in the empty corner of the first plot.
        left, top = AXES["J"][:2]
        page.text(art, left + 26.5, top + .7, "Target")
        for i, target in enumerate((16, 12, 8, 4)):
            baseline = top + 7.2 + 5.6*i
            marks.line(art, [(left + 28.5, baseline - 1.9), (left + 33.5, baseline - 1.9)], colors[3 - i], lw=1)
            page.text(art, left + 35.2, baseline, str(target))
    if "M" in names:    # The stable points, where growth crosses zero, are named once.
        left, top = AXES["M"][:2]
        page.text(art, left + 24.5, top + 2, "Stable\npoints")
        for i, color in enumerate(colors):
            marks.dot(art, left + 26.2 + 4.6*i, top + 13.6, 1.55, color)


def circuit(art):
    """N: the symbolic circuit of Extended Data Fig. 2G, without its parameter labels."""
    moved = page.moved(art, **CIRCUIT)
    symbolic.circuit(moved, symbolic.read_fit())
    # The EC50 scale k is introduced in the supplementary panel and in O's key.
    for item in [item for item in moved.texts if item.get_text() in ("EC50 ×", "k")]:
        item.remove()
    page.text(art, CIRCUIT_CENTER, HEADINGS4[1], "Symbolic circuit", align="center")


def symbolic_test(art):
    """O: the symbolic approximation in the simulator, at five scales of its EC50s."""
    rect = AXES["O"]
    ax = page.inset(art, rect)
    scales, colors = figure2_plots.SCALES, figure2_plots.SCALE_COLORS
    with np.load(REPLAYS) as data:
        draw_symbolic_replays(ax, data, colors)
        hours, counts = data["hours"], data["symbolic"][:, 0]
    limits = ax.get_ylim()
    ax.set(xticks=[0, 200], yticks=[0, 200])
    page.finish(art, ax, rect, FOOT["O"])
    page.heading(art, rect, ["Symbolic approximation", "fit to learned circuit"], HEADINGS4[0])
    # The perturbation is the hour at which every replay loses most of its cells.
    drop = np.diff(counts, axis=1).argmin(axis=1) + 1
    assert len(set(drop)) == 1 and 195 <= hours[drop[0]] <= 205
    x = page.to_page(rect, (0, hours[-1]), hours[drop[0]], "x")
    art.plot([x], [rect[1] - 3.2], **EVENT)
    page.text(art, x - 3.4, rect[1] - 1.3, "Perturb", align="right")
    # Each replay is named at its right end by the scale of its EC50s.
    right = rect[0] + rect[2] + 2.5
    page.text(art, right - 3, rect[1] - 1.3, "k", color=symbolic.K_COLOR, weight="bold")
    page.text(art, right - 3 + page.width(art, "k", weight="bold"), rect[1] - 1.3, " scale")
    ends = [page.to_page(rect, limits, level) + 2.1 for level in counts[:, -30:].mean(axis=1)]
    for i in range(1, len(ends)):                      # Ascending scales: later labels sit higher.
        ends[i] = min(ends[i], ends[i - 1] - 6.2)
    for scale, color, y in zip(scales, colors, ends, strict=True):
        page.text(art, right, y, f"{scale}×", color=color)


# Label boxes that meet without their ink touching: I's target numbers stand 8 units apart, and
# the key of O sets "k" and " scale" as neighboring runs.
ALLOWED = [{"4", "8", "12", "16"}, {"k", " scale"}]

DRAW = {"A": opening,
        "B": specify_goal, "C": drawings.cell_capabilities, "D": drawings.learn, "E": drawings.explain,
        "F": goal, "G": capabilities, "H": training_reward, "I": perturbations,
        **{name: lambda art, name=name: responses(art, name) for name in "JKLM"},
        "N": circuit, "O": symbolic_test}


def render(names, bounds, path, *, lettered=False, formats=("pdf",)):
    fig, art = page.canvas(bounds)
    for name in names:
        DRAW[name](art)
    if lettered:                        # The step titles of rows 3 and 4 belong to the page, as the letters do.
        for name in STEPS:
            step_heading(art, name)
        page.letter_panels(art, LETTER_ROWS)
    page.enlarge(fig)
    found = []
    if lettered:
        # A runs beside rows 1 and 2. F's reward and G's drawing end below the x labels of H and I.
        found += page.alignment_problems(fig, art, PANELS, AXES, ROWS, exempt="AFG")
        found += page.ink_problems(fig, art, PANELS, BESIDE)           # A-E stay right of their letters and apart.
        found += page.text_problems(fig, art, PAGE)
        found += page.drawing_problems(fig, allow=ALLOWED)
    page.save(fig, path, formats)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--panels", action="store_true", help="Also write one unlettered page per panel")
    args = parser.parse_args()
    page.setup(ZOOM)
    found = page.layout_problems(PAGE, PANELS, AXES, ROWS)
    if found:
        raise SystemExit("\n".join(found))
    if args.panels:
        for name in DRAW:
            render(name, PANELS[name], args.out / "panels" / f"{STEM}_{name}")
    found = render("".join(DRAW), PAGE, args.out / STEM, lettered=True, formats=("pdf", "png"))
    print(f"{PAGE[2]*ZOOM:.0f} x {PAGE[3]*ZOOM:.0f} pt")
    print("\n".join(found) if found else "No layout, alignment or text problems")


if __name__ == "__main__":
    main()
