# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw row C of the protuberance supplement, the steering-reversal test, and save its summary."""
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from biomarl.viz import plotting, task_diagram

import layout as L
import steering_analysis as S

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "main_figures"))
from protrusion_mechanism.initiation_panels import EDGE, SHORT_COLOR, LONG_COLOR
from protrusion_mechanism.turnover_schematic import CELL_EDGE, CELL_FILL

# Printer's points from the row's upper-left corner. The heading and key lines, the
# tissue drawing and the axis height are those of rows D and E.
SIZE = (L.WIDTH, L.HEIGHT["C"])
TISSUE = 37                       # Center of the tissue drawing, as in rows D and E.
LEFTS, AXIS_WIDTH = (132, 276, 420), 96
AXIS_TOP, AXIS_HEIGHT = 31, 43
HEADING, KEY, FOOT = 10, 22, 90
POLICY = {"learned": ("Learned", "#175b80"), "symbolic": ("Symbolic", "#875496")}
DARK, GREY = "#252a2e", "#646567"
CELL = .5  # One cell diameter in world units.


def label(fig, x, y, words, **kwargs):
    return fig.text(x/SIZE[0], 1-y/SIZE[1], words, va="center", ha=kwargs.pop("ha", "center"), fontsize=6, **kwargs)


def sample(fig, x, y, **style):
    """A short line sample centered at a page position."""
    fig.add_artist(Line2D([(x-3.5)/SIZE[0], (x+3.5)/SIZE[0]], [1-y/SIZE[1]]*2, transform=fig.transFigure, **style))


def inset(fig, left, top, width, height):
    return fig.add_axes([left/SIZE[0], 1-(top+height)/SIZE[1], width/SIZE[0], height/SIZE[1]])


def axes(fig, index, heading, ylabel="", **kwargs):
    left = LEFTS[index]
    ax = inset(fig, left, AXIS_TOP, AXIS_WIDTH, AXIS_HEIGHT)
    plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel(ylabel, labelpad=2)
    ax.grid(False)
    ax.minorticks_off()
    ax.patch.set_visible(False)
    ax.set(xlim=(0, S.TEST_LIMIT/CELL), xticks=[0, 2, 4, 6, 8])   # Thickness is plotted in cell diameters.
    label(fig, left+AXIS_WIDTH/2, HEADING, heading, **kwargs)
    label(fig, left+AXIS_WIDTH/2, FOOT, "Tissue thickness (cell diameters)")
    return ax


def trace(ax, x, c, color):
    """A binned mean and its interval against thickness, which the analysis holds in world units."""
    used = c["used"]
    ax.fill_between(x[used]/CELL, c["low"][used], c["high"][used], color=color, alpha=.2, lw=0)
    ax.plot(x[used]/CELL, c["mean"][used], color=color, lw=.85)


def tissue(fig):
    """The sampling rule on the tissue of rows D and E: the uppermost cell near each of 20 positions."""
    example = json.loads((HERE / "fate_measurements.json").read_text())["example"]
    x, z = np.asarray(example["xz"]).T
    assert 0 < z.min() and z.max() < 9
    base = .25 + .5*np.arange(20)
    near = np.abs((x - base[:, None] + 5) % 10 - 5) < .5
    assert near.any(axis=1).all()
    edge = np.unique(np.where(near, z, -1.).argmax(axis=1))
    shown = (x + 2.5) % 10  # The display shift of rows D and E.
    scale = 75/10.6         # Their points per world unit.
    right = 12.2
    ax = inset(fig, 2, 23, (right+.3)*scale, 52)
    ax.scatter(base, np.zeros(20), s=5.5, facecolor=task_diagram.CELL_FILLS["B"], edgecolor=EDGE, lw=.3)
    ax.scatter(shown, z, s=5.5, facecolor=CELL_FILL, edgecolor=CELL_EDGE, lw=.3)
    ax.scatter(shown[edge], z[edge], s=5.5, color=DARK, lw=.3)
    # The thickness of the tallest edge cell, measured from the basal row.
    top = edge[z[edge].argmax()]
    rule = dict(color=DARK, lw=.5, solid_capstyle="butt")
    ax.plot([shown[top]+.45, 11.1], [z[top]]*2, color=CELL_EDGE, lw=.4, ls=(0, (1, 1.5)))
    ax.plot([10.85]*2, [0, z[top]], **rule)
    for level in (0, z[top]):
        ax.plot([10.6, 11.1], [level]*2, **rule)
    ax.text(11.75, z[top]/2, "Thickness", rotation=90, fontsize=6, ha="center", va="center")
    ax.set(xlim=(-.3, right), ylim=(-.4, max(6.5, z.max()+.3)), aspect="equal")
    ax.set_axis_off()
    label(fig, TISSUE, HEADING, "Sampled edge cells")
    label(fig, TISSUE, FOOT-7.2, "Edge cells in black")
    label(fig, TISSUE, FOOT, f"Hour {example['hour']}")


def steering(fig, result):
    """Does the direction of edge-cell movement reverse with thickness?"""
    ax = axes(fig, 0, "Edge-cell steering", "Outward velocity\n(units per hour)")
    ax.axhline(0, color="#9aa1a6", lw=.4, zorder=0)
    ax.axvline(S.PREDICTED/CELL, color="black", ls="--", lw=.55, zorder=0)
    ax.text(S.PREDICTED/CELL+.2, .084, "Predicted reversal", fontsize=6, va="center", ha="left")
    ax.text(.24, .084, "Outward", fontsize=6, va="center", ha="left", color=GREY)
    ax.text(7.8, -.084, "Inward", fontsize=6, va="center", ha="right", color=GREY)
    for arm, (name, color) in POLICY.items():
        x, velocity = S.binned(arm, "outward_velocity", S.TEST_LIMIT)
        trace(ax, x, S.curve(velocity), color)
        reversal = result["policies"][arm]["reversal"]
        assert reversal["sign_changes"] == 1
        # The Methods statement: the measured reversal is within one cell diameter of the prediction.
        assert all(abs(v - S.PREDICTED) < CELL for v in (reversal["value"], *reversal["ci95"]))
    ax.set(ylim=(-.1, .1), yticks=[-.1, 0, .1], yticklabels=["−0.1", "0", "0.1"])
    center = LEFTS[0] + AXIS_WIDTH/2
    for x, (name, color) in zip((center-36, center+1), POLICY.values()):
        sample(fig, x+3.5, KEY, color=color, lw=.85, ls="-")
        label(fig, x+9, KEY, name, ha="left", color=color)


def gradients(fig, result):
    """Which of the two gradients sensed by the same edge cells is the larger?"""
    for index, (arm, (name, color)), ylabel in zip((1, 2), POLICY.items(), ("Sensed gradient", "")):
        ax = axes(fig, index, f"{name} policy", ylabel, color=color)
        for ligand_color, name in ((SHORT_COLOR, "inward_secA_gradient"), (LONG_COLOR, "inward_secD_gradient")):
            x, sensed = S.binned(arm, name, S.TEST_LIMIT)
            trace(ax, x, S.curve(sensed), ligand_color)
        ax.set(ylim=(0, 6), yticks=[0, 3, 6])
        crossing = result["policies"][arm]["sensed_gradients_cross_post_hoc"]["value"]
        assert abs(crossing - result["policies"][arm]["reversal"]["value"]) < .1
    start = (LEFTS[1] + LEFTS[2] + AXIS_WIDTH)/2 - 66.5   # Centered over the two panels.
    for x, name, color in ((start, "secA pulls inward", SHORT_COLOR), (start+68, "secD pushes outward", LONG_COLOR)):
        sample(fig, x+3.5, KEY, color=color, lw=.85, ls="-")
        label(fig, x+9, KEY, name, ha="left", color=color)


def check(fig, name="C"):
    """Every text is 6 pt, lies on its page and is clear of every other text."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += ax.texts
        if ax.axison:
            texts += [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    texts = [t for t in texts if t.get_visible() and t.get_text().strip()]
    assert all(abs(t.get_fontsize() - 6) < 1e-6 for t in texts)
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    for words, box in boxes:
        if box.x0 < -.4 or box.x1 > fig.bbox.width+.4 or box.y0 < -.4 or box.y1 > fig.bbox.height+.4:
            raise ValueError(f"Label outside panel {name}: {words}")
    for i, (a, first) in enumerate(boxes):
        for b, second in boxes[i+1:]:
            if first.overlaps(second):
                raise ValueError(f"Labels touch in panel {name}: {a!r} and {b!r}")


def draw_reversal(fig, bounds):
    assert tuple(bounds) == (0, 0, *SIZE)
    result = S.summary()
    (HERE / "steering_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    tissue(fig)
    steering(fig, result)
    gradients(fig, result)
    check(fig)


def main():
    task_diagram.apply_style()
    mpl.rcParams.update({"axes.linewidth": .5, "axes.labelpad": 2, "xtick.major.pad": 2, "ytick.major.pad": 2,
                         "xtick.major.width": .5, "ytick.major.width": .5, "savefig.bbox": None})
    fig = plt.figure(figsize=(SIZE[0]/72, SIZE[1]/72))
    draw_reversal(fig, (0, 0, *SIZE))
    plotting.save_figure(fig, HERE/"panels"/"s_bud_C", formats=("pdf", "svg"), dpi=400, transparent=False)
    plt.close(fig)


if __name__ == "__main__":
    main()
