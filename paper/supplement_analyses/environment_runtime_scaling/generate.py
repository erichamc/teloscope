# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Validate the paired timing data, export numeric summaries, and draw the figure."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

host_font_cache = os.environ.get("MPLCONFIGDIR")

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
from matplotlib.lines import Line2D
import numpy as np

from biomarl.viz import plotting
from benchmark import BASE, Case, HERE, REPEATS, SEEDS, SWEEPS
from process_intervals import recorded_hash, write_device_results

PANELS = [
    ("agents", "Population size", "Living agents per environment", lambda c: c.slots),
    ("area", "Environment area", "Physical area (world units²)", lambda c: c.side ** 2),
    ("fields", "Secreted fields", "Active field channels", lambda c: c.fields),
    ("batch", "Parallel environments", "Environments per batch", lambda c: c.batch),
]
DEVICES = {"cpu": "Apple M4 Pro CPU", "h200": "NVIDIA H200 GPU"}
# Match Figure 1's training-throughput panels.
COLORS = {"cpu": "#858585", "h200": "#000000"}
SYMBOLS = {"cpu": "o", "h200": "s"}


def write_csv(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def pilot_summary():
    cases = set(c for values in SWEEPS.values() for c in values)
    paired = {}
    summary = {}
    for device in DEVICES:
        data = json.loads((HERE / f"{device}.json").read_text())
        meta = data["metadata"]
        assert meta["benchmark_sha256"] == recorded_hash("benchmark.py")
        assert meta["source_manifest_sha256"] == recorded_hash("inputs/manifest.json")
        assert meta["jax"] == meta["jaxlib"] == "0.7.2"
        assert (meta["backend"] == "cpu" if device == "cpu" else "H200" in meta["device"])
        assert len(data["rows"]) == len(SEEDS) * (len(cases) + 1)
        observations = {}
        identities = {}
        for row in data["rows"]:
            case = Case(**row["case"])
            key = (case, row["seed"], row["drift_anchor"])
            assert key not in identities
            identities[key] = row["input_sha256"]
            timings = np.asarray(row["samples_ms"])
            assert np.isfinite(timings).all() and min(timings) > 0 and len(timings) == REPEATS
            assert row["min_field_efflux"] > 0 and row["min_field_sum"] > 0
            if not row["drift_anchor"]:
                observations.setdefault(case, {})[row["seed"]] = np.median(timings)
        for seed in SEEDS:
            assert identities[(BASE, seed, True)] == identities[(BASE, seed, False)]
        assert set(observations) == cases
        for case, blocks in observations.items():
            assert set(blocks) == set(SEEDS)
            times = list(blocks.values())
            latency = np.median(times)
            record = dict(device=device, **vars(case), median_ms=latency, seed_min_ms=min(times),
                          seed_max_ms=max(times), environment_steps_per_second=1000 * case.batch / latency)
            summary[device, case] = record
        paired[device] = identities
    assert paired["cpu"] == paired["h200"], "The devices measured different inputs."
    return summary


def plot_sweep(ax, cases, coord, summary, devices, keys, *, pilot=False, divisor=1):
    x = [coord(c) for c in cases]
    for dev in devices:
        series = [summary[dev, c] for c in cases]
        y, low, high = (np.array([r[key] for r in series]) / divisor for key in keys)
        if pilot:
            ax.fill_between(x, low, high, color=COLORS[dev], alpha=0.15, linewidth=0)
        else:
            ax.errorbar(x, y, yerr=[y - low, high - y], fmt="none", ecolor=COLORS[dev],
                        elinewidth=0.7, capsize=1.6, capthick=0.35)
        ax.plot(x, y, color=COLORS[dev], marker=SYMBOLS[dev], markersize=3.4,
                linewidth=0.9, markeredgewidth=0.35, markeredgecolor="white")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", choices=("processes", *DEVICES, "pilot"), default="processes")
    parser.add_argument("--scale", choices=("log", "linear"), default="log",
                        help="Scale for both axes.")
    parser.add_argument("--layout", choices=("latency", "throughput-first"), default="latency",
                        help="Plot batch step latency or aggregate environment steps per second.")
    args = parser.parse_args()
    throughput_first = args.layout == "throughput-first"
    if throughput_first and (args.scale != "log" or args.series != "processes"):
        parser.error("The throughput-first figure uses both replicated device series on log–log axes.")
    series_name = args.series
    devices = (series_name,) if series_name in DEVICES else tuple(DEVICES)
    if series_name == "pilot":
        summary = pilot_summary()
        low_key, high_key = "seed_min_ms", "seed_max_ms"
    else:
        if series_name == "processes":
            pilot_summary()  # Verify the cross-device input keys used to validate every launch.
        summary = {(dev, case): record for dev in devices
                   for case, record in write_device_results(dev).items()}
        low_key, high_key = "ci95_low_ms", "ci95_high_ms"
        if series_name == "processes":
            write_csv("timings_summary.csv", list(summary.values()))
    plotting.apply_style()
    plotting.set_plot_params(font_size=6.5, tick_label_size=6, major_tick_length=2.4, line_width=0.9)
    # macOS ships Helvetica in a collection. Register the extracted individual faces
    # if the repository's setup_matplotlib_helvetica.py has populated the host cache.
    cache = Path(host_font_cache or mpl.get_cachedir()) / "fonts" / "ttf"
    for path in sorted(cache.glob("Helvetica-*.ttf")):
        font_manager.fontManager.addfont(path)
    mpl.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Helvetica", "Arial", "DejaVu Sans"],
                         "axes.grid":False, "axes.linewidth":0.6, "savefig.bbox":None,
                         "xtick.major.width":0.6, "ytick.major.width":0.6})
    fig, axes = plt.subplots(2, 2, figsize=(3.9, 3.0), sharey=args.scale == "log" and not throughput_first)
    if throughput_first:
        axes[1, 0].sharey(axes[0, 1])
        axes[1, 1].sharey(axes[0, 1])
    fig.subplots_adjust(left=0.17, right=0.975, bottom=0.14, top=0.84, hspace=0.95, wspace=0.65)
    all_records = [summary[dev, c] for dev in devices for axis, *_ in PANELS for c in SWEEPS[axis]]
    metric = "median_ms"
    y_ticks = (0.1, 0.3, 1, 3, 10, 30, 100)
    if throughput_first:
        metric, low_key, high_key = ("environment_steps_per_second", "run_p2_5_steps_per_second",
                                     "run_p97_5_steps_per_second")
        y_ticks = (1000, 3000, 10000, 30000, 100000, 300000)
    lo = min(r[low_key] for r in all_records) / 1.35
    hi = max(r[high_key] for r in all_records) * 1.3
    panels = [PANELS[-1], *PANELS[:-1]] if throughput_first else PANELS
    for ax, letter, (name, title, xlabel, coord) in zip(axes.flat, "ABCD", panels):
        cases = SWEEPS[name]
        x = np.asarray([coord(c) for c in cases])
        divisor = 1
        panel_lo, panel_hi, panel_ticks = lo, hi, y_ticks
        if throughput_first and name == "batch":
            title, xlabel = "Per-environment throughput", "Parallel environments"
            divisor = x
            panel_lo = min(summary[dev, c][low_key] / c.batch for dev in devices for c in cases) / 1.35
            panel_hi = max(summary[dev, c][high_key] / c.batch for dev in devices for c in cases) * 1.3
            panel_ticks = (30, 100, 300, 1000, 3000)
        if throughput_first and name == "area":
            title = "Environment area\n(fixed voxel width)"
        plot_sweep(ax, cases, coord, summary, devices, (metric, low_key, high_key),
                   pilot=series_name == "pilot", divisor=divisor)
        ax.set(xscale=args.scale, yscale=args.scale, xlabel=xlabel)
        if args.scale == "log":
            ticks = {"batch": (1, 4, 16, 64, 256), "area": (100, 400, 1600)}.get(name, x)
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.set_ylim(panel_lo, panel_hi)
            ax.set_yticks([t for t in panel_ticks if panel_lo <= t <= panel_hi])
        else:
            peak = max(summary[dev, c][high_key] for dev in devices for c in cases)
            ax.set_xlim(-0.025 * x.max(), 1.035 * x.max())
            ax.set_xticks(np.linspace(0, x.max(), 5))
            ax.set_ylim(-0.02 * peak, 1.09 * peak)
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        formatter = (lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}") if throughput_first else (lambda v, _: f"{v:g}")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(formatter))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        if throughput_first:
            ax.set_ylabel("Simulation steps/s")
        elif ax in axes[:, 0]:
            ax.set_ylabel("Batch tick latency (ms)")
        ax.set_title(title, loc="center", pad=4)
        plotting.conform_style(ax, font_size=6.5, major_tick_length=2.4)
        ax.tick_params(labelleft=True, labelsize=6, pad=2)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 2.5
        box = ax.get_position()
        fig.text(box.x0 - 0.13, box.y1 + 0.025, letter, fontweight="bold", fontsize=10, va="baseline")
    handles = [Line2D([], [], color=COLORS[d], marker=SYMBOLS[d], lw=0.9, markersize=3.4, label=DEVICES[d])
               for d in devices]
    if series_name != "pilot" and not throughput_first:
        whisker = axes[0, 0].errorbar([], [], yerr=[], fmt="none", ecolor="0.3", capsize=3,
                                      elinewidth=0.7, label="95% CI (30 runs)")
        handles.append(whisker)
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.975, 0.994), ncol=len(handles),
               frameon=False, fontsize=6.5, handlelength=1.35, columnspacing=1.2, handletextpad=0.45)
    suffix = "" if series_name == "processes" else f"_{series_name}"
    if throughput_first:
        suffix = "_throughput_first"
    if args.scale == "linear":
        suffix += "_linear"
    plotting.save_figure(fig, HERE / ("environment_runtime_scaling" + suffix), transparent=False)


if __name__ == "__main__":
    main()
