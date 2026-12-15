# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render the replicated spatial benchmark and quantify endpoint step-time growth."""
from pathlib import Path
import csv
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, ticker
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "environment_runtime_scaling"))
from biomarl.viz import plotting, task_diagram
from benchmark import SWEEPS
from generate import COLORS, SYMBOLS, pilot_summary
from process_intervals import summarize_device

STEM = HERE.name
# Upper-left page coordinates, in points. Every copy of a panel uses these bounds.
WIDTH, HEIGHT = 135, 87
AX_LEFT, AX_TOP, AX_WIDTH, AX_HEIGHT = 34, 22, 55, 39
FOOT = AX_TOP + AX_HEIGHT + 19
LETTER_BASE = 12
BEARINGS = (52, 161, 92, 156)
PANELS = (
    ("A", "batch", "Parallel worlds", (1, 16, 256)),
    ("B", "agents", "Cells per world", (16, 128, 512)),
    ("C", "area", "World area (units²)", (56.25, 400, 1600)),
    ("D", "fields", "Ligand fields", (1, 4, 16)),
)


def data():
    pilot_summary()  # Verify cross-device input pairing before reading the process data.
    summaries = {d: summarize_device(d)[0] for d in COLORS}
    series, endpoints = {}, []
    for letter, name, _, ticks in PANELS:
        cases = SWEEPS[name]
        x = np.asarray([{"batch": c.batch, "area": c.side ** 2, "agents": c.slots,
                         "fields": c.fields}[name] for c in cases])
        if not (np.all(np.diff(x) > 0) and x[0] == ticks[0] and x[-1] == ticks[-1]):
            raise ValueError(f"Unexpected benchmark range for {name}")
        for device, records in summaries.items():
            rows = [records[case] for case in cases]
            if any(row["sessions"] != 30 for row in rows):
                raise ValueError(f"Incomplete {device} process series")
            divisor = x if name == "batch" else 1
            y, lo, hi = [np.array([r[key] for r in rows]) / divisor for key in (
                "environment_steps_per_second", "run_p2_5_steps_per_second",
                "run_p97_5_steps_per_second")]
            fold_time = rows[-1]["median_ms"] / rows[0]["median_ms"]
            series[letter, device] = x, y, lo, hi, fold_time
            endpoints.append(dict(panel=letter, sweep=name, device=device, processes=30,
                                  min_workload=x[0], max_workload=x[-1],
                                  workload_fold=x[-1]/x[0], low_workload_ms=rows[0]["median_ms"],
                                  high_workload_ms=rows[-1]["median_ms"], step_time_fold=fold_time))
    with (HERE / "endpoint_scaling.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=endpoints[0])
        writer.writeheader()
        writer.writerows(endpoints)
    return series


def draw(indices, series, *, lettered):
    width = WIDTH * len(indices)
    fig = plt.figure(figsize=(width / 72, HEIGHT / 72))
    for col, index in enumerate(indices):
        letter, name, xlabel, ticks = PANELS[index]
        left = col * WIDTH
        ax = fig.add_axes([(left + AX_LEFT)/width, 1-(AX_TOP+AX_HEIGHT)/HEIGHT,
                           AX_WIDTH/width, AX_HEIGHT/HEIGHT])
        ax.set(xscale="log", yscale="log", ylim=(24, 4000) if name == "batch" else (650, 240000),
               xlabel=xlabel, ylabel="Steps/s\n(per world)" if name == "batch" else "Total steps/s\n(64 worlds)")
        ax.set_yticks((30, 300, 3000) if name == "batch" else (1000, 10000, 100000))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(
            lambda v, _: f"{v/1000:g}k" if v >= 1000 else f"{v:g}"))
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        margin = (ticks[-1] / ticks[0]) ** .035
        ax.set_xlim(ticks[0] / margin, ticks[-1] * margin)
        ax.minorticks_off()
        cx = (left + AX_LEFT + AX_WIDTH/2)/width
        for device in COLORS:
            x, y, lo, hi, fold = series[letter, device]
            ax.vlines(x, lo, hi, color=COLORS[device], lw=.6)
            ax.plot(x, y, color=COLORS[device], marker=SYMBOLS[device], lw=.8, ms=2.3)
            label = "M4 Pro CPU" if device == "cpu" else "H200 GPU"
            ax.annotate(f"{label}\n{fold:.2g}× slower", xy=(x[-1], y[-1]), xytext=(4, 0),
                        linespacing=1.15,
                        textcoords="offset points", color=COLORS[device], va="center",
                        annotation_clip=False)
        plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(False)
        ax.patch.set_visible(False)
        ax.xaxis.set_label_coords(cx, 1 - FOOT/HEIGHT, transform=fig.transFigure)
        ax.xaxis.label.set_va("baseline")
        if lettered:
            fig.text((left + 3 - 12*BEARINGS[index]/2048)/width, 1 - LETTER_BASE/HEIGHT,
                     letter, va="baseline", fontsize=12, weight="bold")
    # Check visible text against its actual placement page before saving.
    fig.canvas.draw()
    texts = list(fig.texts)
    for ax in fig.axes:
        texts += [*ax.texts, ax.xaxis.label, ax.yaxis.label,
                  *ax.get_xticklabels(), *ax.get_yticklabels()]
    for text in texts:
        box = text.get_window_extent().transformed(fig.transFigure.inverted())
        if text.get_visible() and text.get_text() and (
                min(box.x0, box.y0) < -0.0001 or max(box.x1, box.y1) > 1.0001):
            raise ValueError(f"Clipped figure text: {text.get_text()!r}")
    target = HERE/STEM if lettered else HERE/"panels"/f"{STEM}_{letter}"
    plotting.save_figure(fig, target, formats=("pdf", "png") if lettered else ("pdf",),
                         dpi=400, transparent=False)


if __name__ == "__main__":
    if not (WIDTH * len(PANELS) <= 540 and FOOT < HEIGHT <= 648 and AX_LEFT+AX_WIDTH < WIDTH):
        raise ValueError("Invalid placement bounds")
    task_diagram.apply_style()
    mpl.rcParams.update({"axes.grid": False, "axes.linewidth": .5, "font.size": 6})
    measured = data()
    for i in range(len(PANELS)):
        draw([i], measured, lettered=False)
    draw(range(len(PANELS)), measured, lettered=True)
