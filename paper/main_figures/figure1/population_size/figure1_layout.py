# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the population-size trajectories and training reward with current BioMARL."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from biomarl.viz import plotting


OUT = Path(__file__).resolve().parent
# Page and axes widths in points from the original placement PDFs.
TRAINING_WIDTHS = (79.79952, 40.727645)
TARGET_WIDTHS = (80.39952, 41.327645)
PAGE_HEIGHT, AXES_HEIGHT = 71.39952, 33.53077
SCALE = 1.5
# Panel L spans 3–24 observed cells with 5% plotting margins.
CELL_LIMITS = (1.95, 25.05)
CELL_TICKS = (10, 20)
# Manuscript swatches in ascending target order, also used for the direct labels.
TARGET_COLORS = {4: "#52caef", 8: "#758bc6", 12: "#8d5da6", 16: "#b953a0"}


def panel(widths):
    page_width, axes_width = widths
    width, height = SCALE * page_width, SCALE * PAGE_HEIGHT
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((30 / width, 30 / height, SCALE * axes_width / width,
                       SCALE * AXES_HEIGHT / height))
    return fig, ax


def plot_training_strips(fig, frame, hours, counts, checkpoints, key=True):
    """One strip per checkpoint, earliest at the top, in place of five overlaid traces.

    The strips share the frame of the single axes they replace and one cell-count scale.
    Each stands on its own axis at zero cells, which marks it as a separate plot, and carries
    the dashed target of 12 cells. The cap of 24 cells is ticked on every strip and dashed on the first. Without the key above the strips, the caller
    draws its own from the returned color map (Extended Data Fig. 2A).
    """
    box = frame.get_position()
    frame.remove()
    gap = 3 / (72 * fig.get_figheight())  # Three points between strips.
    height = (box.height - gap * (len(checkpoints) - 1)) / len(checkpoints)
    colors = mpl.colormaps["viridis_r"](np.linspace(.15, 1, 256))
    cmap = LinearSegmentedColormap.from_list("training_traces", colors)
    strips = []
    for rank, (checkpoint, trace) in enumerate(zip(checkpoints, counts, strict=True)):
        last = rank == len(checkpoints) - 1
        ax = fig.add_axes((box.x0, box.y1 - (rank + 1) * height - rank * gap, box.width, height))
        color = cmap(rank / (len(checkpoints) - 1))
        ax.axhline(12, ls="--", color="black", lw=.45, alpha=.75, zorder=0)
        ax.plot(hours, trace, color=color, lw=.6, zorder=2)
        ax.set(xlim=(0, hours[-1]), ylim=(0, CELL_LIMITS[1]), xticks=[0, 100], yticks=[12, 24])
        plotting.conform_style(ax)
        # Label the cap on the first strip and the target on the last, so the labels do not collide.
        ax.set_yticklabels(["", "24"] if rank == 0 else ["12", ""] if last else ["", ""])
        strips.append(ax)
    # A color bar names the order of the strips. Numbers beside them would read as targets, as in M.
    if key:
        bar = fig.add_axes((box.x0 + .34*box.width, box.y1 + .075*box.height, .32*box.width, .064*box.height))
        bar.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto")
        bar.set_axis_off()
        middle = box.y1 + .107*box.height
        fig.text(box.x0 + .5*box.width, box.y1 + .21*box.height, "Training updates", ha="center", va="bottom")
        fig.text(box.x0 + .30*box.width, middle, "Early", ha="right", va="center")
        fig.text(box.x0 + .70*box.width, middle, "Late", va="center")
    # Every strip keeps its axis line at zero. Only the last carries the time ticks and labels.
    for ax in strips[:-1]:
        ax.tick_params(bottom=False, labelbottom=False)
    # The first strip also carries the cap of 24 cells, which the untrained policy reaches. Each
    # dashed line is named once in the grey of a reference-level label: the cap beside the first
    # strip, and the target beside the second, joined to its line by a thin solid leader.
    grey = "#646567"
    strips[0].axhline(24, ls="--", color="black", lw=.45, alpha=.75, zorder=0)
    strips[0].text(1.015, 24, "Capacity", transform=strips[0].get_yaxis_transform(), va="center", color=grey)
    width = 72 * fig.get_figwidth() * box.width  # Strip width in points.
    strips[1].plot([1, 1 + 5/width], [12, 12], transform=strips[1].get_yaxis_transform(), color=grey,
                   lw=.45, solid_capstyle="butt", clip_on=False)
    strips[1].text(1 + 6.5/width, 12, "Target", transform=strips[1].get_yaxis_transform(), va="center",
                   color=grey)
    strips[-1].set_xlabel("Time (hours)")
    strips[len(strips) // 2].set_ylabel("Cells")
    return strips, cmap


def annotate_targets(ax, targets, interval, horizon):
    steps = np.arange(interval, horizon, interval)
    ax.plot(steps, np.full(steps.size, 1.065), "v", transform=ax.get_xaxis_transform(),
            markersize=4, markeredgewidth=0, color="black", clip_on=False)
    ax.text(.5, 1.16, "Perturbations", transform=ax.transAxes, ha="center", va="bottom")
    coords = ax.get_yaxis_transform()
    for target in targets:
        ax.text(1.14, target, f"{target:g}", transform=coords, ha="right", va="center",
                color=TARGET_COLORS[target])
    ax.text(1.09, max(targets) + 2.5, "Target", transform=coords, ha="center", va="bottom")
    ax.set(xticks=[0, 500], ylim=CELL_LIMITS, yticks=CELL_TICKS)


def plot_trajectories(name, series):
    with np.load(series, allow_pickle=False) as data, mpl.rc_context():
        plotting.apply_style()
        plotting.set_plot_params()
        training = name == "training"
        fig, ax = panel(TRAINING_WIDTHS if training else TARGET_WIDTHS)
        counts = data["counts"]
        hours = np.arange(counts.shape[1])
        if training:
            checkpoints = data["checkpoints"]
            np.testing.assert_array_equal(checkpoints, [0, 4, 8, 20, 512])
            plot_training_strips(fig, ax, hours, counts, checkpoints)
        else:
            targets = data["targets"]
            np.testing.assert_array_equal(targets, sorted(TARGET_COLORS))
            for target, trace in zip(targets, counts, strict=True):
                valid = np.isfinite(trace)
                ax.plot(hours[valid], trace[valid], color=TARGET_COLORS[target], lw=.8, alpha=.85)
                ax.axhline(target, color="black", ls="--", lw=.6, alpha=.9)
            annotate_targets(ax, targets, int(data["pulse_interval"]), len(hours))
        if not training:
            ax.set(xlim=(0, hours[-1]), xlabel="Time (hours)", ylabel="Cells")
            plotting.conform_style(ax)
        with mpl.rc_context({"savefig.bbox": None}):
            plotting.save_figure(fig, OUT / name, dpi=400)
