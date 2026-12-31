# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Validate the measured updates and draw the scaling curves of training throughput (Extended Data Fig. 1H)."""
from dataclasses import replace
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt, ticker
import numpy as np

from biomarl.viz import plotting
import benchmark
import production_sweeps
from benchmark import Case, HERE, INPUT

DEVICES = {
    "cpu": ("Apple M4 Pro CPU", "#858585"),
    "h200": ("NVIDIA H200 GPU", "#000000"),
}

AXES = {
    "types": ("Cell-type policies", (1, 2, 4, 8)),
    "founders": ("Cells per simulation", (8, 32, 128, 512)),
    "envs": ("Parallel simulations", (1, 4, 16, 64, 256)),
    "refractory_hours": ("Births + deaths per 100 cell-steps", (1, 2, 4, 8, 16, 32)),
}

PANEL_FILES = {
    "types": "panel_a_cell_type_policies",
    "founders": "panel_b_acting_cells",
    "envs": "panel_c_parallel_simulations",
    "refractory_hours": "panel_d_turnover",
}


def read_device(key, workload):
    is_short = workload is benchmark
    prefix = "" if is_short else "sweep_"
    run = json.loads((HERE / f"{prefix}{key}.json").read_text())
    meta = run["metadata"]
    assert meta["input_sha256"] == hashlib.sha256(INPUT.read_bytes()).hexdigest()
    assert meta["benchmark_sha256"] == hashlib.sha256((HERE / "benchmark.py").read_bytes()).hexdigest()
    if not is_short:
        assert meta["sweep_driver_sha256"] == hashlib.sha256(Path(workload.__file__).read_bytes()).hexdigest()
    assert (run["horizon"], run["epochs"], run["minibatch"]) == (
        workload.HORIZON, workload.EPOCHS, workload.MINIBATCH)
    assert meta["backend"] == {"cpu": "cpu", "h200": "gpu"}[key]
    assert ("M4 Pro" if key == "cpu" else "H200") in " ".join(meta["hardware"])
    rows = {}
    for result in run["cases"]:
        case = Case(**result["case"])
        assert case not in rows
        samples = result["samples"]
        first = 2 if is_short else 1
        expected = {(seed, step) for seed in workload.SEEDS
                    for step in range(first, first + workload.UPDATES)}
        assert len(samples) == len(expected) and {(s["seed"], s["update"]) for s in samples} == expected
        for s in samples:
            assert np.isfinite(s["seconds"]) and s["seconds"] > 0
            assert s["world_steps"] == case.envs * workload.HORIZON and s["acting_cell_steps"] > 0
            assert s["births"] >= 0 and s["deaths"] >= 0
            assert case.envs * case.founders + s["births"] - s["deaths"] == s["final_alive"]
            if not is_short:
                slots_per_type = 3 * case.founders // (2 * case.types)
                actor_work = workload.EPOCHS * max(1, s["world_steps"] * slots_per_type // workload.MINIBATCH)
                assert len(s["actor_minibatches"]) == case.types
                assert all(n == actor_work for n in s["actor_minibatches"].values())
                assert s["critic_minibatches"] == workload.EPOCHS * max(1, s["world_steps"] // workload.MINIBATCH)
        rates = []
        for seed in workload.SEEDS:
            group = [s for s in samples if s["seed"] == seed]
            # Each timed run_steps(state, 1) completes one outer MAPPO update.
            rates.append(len(group) / sum(s["seconds"] for s in group))
        worlds = sum(s["world_steps"] for s in samples)
        acting = sum(s["acting_cell_steps"] for s in samples)
        births, deaths = (sum(s[k] for s in samples) for k in ("births", "deaths"))
        assert births > 0 and deaths > 0
        rows[case] = dict(training_updates_s=float(np.median(rates)), low=min(rates), high=max(rates),
                          mean_acting_cells=acting / worlds,
                          events_per_100_cell_steps=100 * (births + deaths) / acting,
                          births=births, deaths=deaths)
    assert set(rows) == set(workload.cases())
    return meta, rows


def check_canonical_timings():
    """Check the production reference geometry and reproduce the calibration ratios."""
    archived = (HERE / "archived_training.json").read_bytes()
    source = json.loads(INPUT.read_bytes())
    # Only machine paths changed on export. Keep the original fingerprint used by both benchmark drivers.
    exported = json.loads((HERE / "export.json").read_bytes())
    assert source["training_sha256"] == exported["training_sha256"]
    assert hashlib.sha256(archived).hexdigest() == exported["portable_sha256"]
    cfg = json.loads(archived)
    assert (cfg["horizon"], cfg["epochs"], cfg["minibatch_size"], cfg["num_envs"]) == (
        production_sweeps.HORIZON, production_sweeps.EPOCHS, production_sweeps.MINIBATCH,
        production_sweeps.REFERENCE.envs)
    checks = [json.loads((HERE / f"production_{device}.json").read_bytes()) for device in DEVICES]
    for run in checks:
        assert [arm["arm"] for arm in run["runs"]] == ["canonical", "fixed_fp16", "fixed_fp32"]
        assert run["metadata"]["production_driver_sha256"] == hashlib.sha256(
            (HERE / "check_production.py").read_bytes()).hexdigest()
    for key in ("framework_sha256", "benchmark_sha256", "input_sha256", "jax", "jaxlib", "flax", "optax"):
        assert checks[0]["metadata"][key] == checks[1]["metadata"][key]
    assert checks[0]["metadata"]["backend"] == "cpu" and checks[1]["metadata"]["backend"] == "gpu"
    worlds = cfg["horizon"] * cfg["num_envs"]
    actor_budget = cfg["epochs"] * max(1, worlds * source["experiment"]["types"]["A"]["max_agents"]
                                       // cfg["minibatch_size"])
    critic_budget = cfg["epochs"] * max(1, worlds // cfg["minibatch_size"])
    for cpu, gpu in zip(checks[0]["runs"], checks[1]["runs"], strict=True):
        assert cpu["arm"] == gpu["arm"] and cpu["training"] == gpu["training"]
        assert [s["accepted_actor_minibatches"] for s in cpu["samples"]] == [
            s["accepted_actor_minibatches"] for s in gpu["samples"]]
        times = []
        for arm in (cpu, gpu):
            warm, *samples = arm["samples"]
            assert warm["warmup"] and [s["update"] for s in samples] == list(range(2, 7))
            previous_critic = warm["global_steps"]
            for s in samples:
                assert not s["warmup"] and np.isfinite(s["seconds"]) and s["seconds"] > 0
                actor_steps = s["accepted_actor_minibatches"]["A"]
                assert 0 < actor_steps <= actor_budget
                if arm["training"]["target_kl"] is None:
                    assert actor_steps == actor_budget
                assert s["global_steps"] - previous_critic == critic_budget
                previous_critic = s["global_steps"]
            times.append(float(np.median([s["seconds"] for s in samples])))
        print(f"{cpu['arm']}: {times[0]:.3f} s CPU, {times[1]:.3f} s H200, {times[0]/times[1]:.2f}x")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--short", action="store_true", help="Regenerate the separate 16-tick control")
    mode.add_argument("--panels", action="store_true", help="Export individual production panels and their data")
    mode.add_argument("--pair", action="store_true", help="Place parallel simulations and acting cells side by side")
    args = parser.parse_args()
    workload = benchmark if args.short else production_sweeps
    stem = "short_updates" if args.short else "training_scaling"
    if not args.short:
        check_canonical_timings()
    devices = {key: read_device(key, workload) for key in DEVICES}
    for identity in ("framework_sha256", "input_sha256", "benchmark_sha256", "jax", "jaxlib"):
        assert len({meta[identity] for meta, _ in devices.values()}) == 1, identity

    plotting.apply_style()
    plotting.set_plot_params(font_size=6.5, tick_label_size=6, line_width=0.9)
    for font in (Path(mpl.get_cachedir()) / "fonts" / "ttf").glob("Helvetica-*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                         "axes.grid": False, "savefig.bbox": None})
    panels = list(zip("ABCD", AXES, strict=True))
    if args.panels:
        for letter, setting in panels:
            draw_figure(workload, devices, [(letter, setting)], PANEL_FILES[setting])
    elif args.pair:
        draw_figure(workload, devices, [("C", "envs"), ("B", "founders")], "parallel_simulations_and_cells")
    else:
        draw_figure(workload, devices, panels, stem)


def draw_figure(workload, devices, panels, stem):
    standalone = len(panels) == 1
    if standalone:
        fig, axes = plt.subplots(figsize=(1.5, 1.5), squeeze=False)
        fig.subplots_adjust(left=0.285, right=0.95, bottom=0.38, top=0.955)
    elif len(panels) == 2:
        # Add a 12 pt title band above the original 90 pt plot layout.
        fig, axes = plt.subplots(1, 2, figsize=(2.5, 102 / 72), squeeze=False, sharey=True)
        fig.subplots_adjust(left=0.17, right=0.975, bottom=0.24 * 90 / 102,
                            top=0.96 * 90 / 102, wspace=0.22)
        fig.suptitle("Training loop throughput", y=96 / 102, va="center",
                     fontsize=6, fontweight="normal", color="black")
    else:
        fig, axes = plt.subplots(2, 2, figsize=(3.9, 3.0), sharey=True)
        fig.subplots_adjust(left=0.14, right=0.977, bottom=0.19, top=0.97, hspace=0.52, wspace=0.28)
    summary = []
    handles = {}
    for ax, (letter, setting) in zip(axes.flat, panels, strict=True):
        label, ticks = AXES[setting]
        if standalone and setting == "refractory_hours":
            label = "Births + deaths per\n100 cell-steps"
        for device, (name, color) in DEVICES.items():
            points = []
            for value in workload.SWEEPS[setting]:
                row = devices[device][1][replace(workload.REFERENCE, **{setting: value})]
                x = {"founders": row["mean_acting_cells"],
                     "refractory_hours": row["events_per_100_cell_steps"]}.get(setting, value)
                points.append((x, row["training_updates_s"], row["low"], row["high"]))
                summary.append(dict(panel=letter, device=device, setting=setting, value=value, x=x, **row))
            x, y, lo, hi = np.asarray(sorted(points)).T
            handle = ax.errorbar(x, y, yerr=(y - lo, hi - y), color=color, marker="o",
                                 ms=3.6, mfc=color, mec="white", mew=0.35,
                                 lw=0.9, elinewidth=0.7, capsize=1.6, label=name)
            handles[device] = handle.lines[0]
        ax.set_xscale("log", base=2)
        if workload is production_sweeps and setting == "refractory_hours":
            ticks = (0.5, 1, 2, 4, 8, 16)
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        bounds = ax.get_xlim()
        ax.set_xlim(min(bounds[0], ticks[0] / 1.12), max(bounds[1], ticks[-1] * 1.12))
        ax.grid(False)
        ax.set_yscale("log")
        ax.set_xlabel(label, labelpad=2.5)
        if ax in axes[:, 0]:
            ax.set_ylabel("Training updates/s", labelpad=2.5)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        plotting.conform_style(ax, font_size=6 if len(panels) == 2 else 6.5)
        ax.tick_params(pad=2, labelsize=6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    # Keep every standalone panel on the same scale as the assembled figure.
    low = min(row["low"] for _, rows in devices.values() for row in rows.values())
    high = max(row["high"] for _, rows in devices.values() for row in rows.values())
    ax.set_ylim(low / 1.27, high * 1.30)
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1,) if high / low > 300 else (1, 3)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{v/1000:g}k" if v >= 1000 else f"{v:g}"))
    short_labels = ["M4 Pro CPU", "H200 GPU"]
    if len(panels) == 2:
        axes[0, 1].legend(handles=list(handles.values()), labels=short_labels, loc="upper right",
                          frameon=False, fontsize=6, handlelength=1.15, handletextpad=0.4,
                          borderaxespad=0.2, borderpad=0.15, labelspacing=0.15)
    else:
        fig.legend(handles=list(handles.values()), labels=short_labels if standalone else [v[0] for v in DEVICES.values()],
                   loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=2, frameon=False,
                   fontsize=6 if standalone else 6.5, handlelength=1.35, columnspacing=1.2, handletextpad=0.45)
    plotting.save_figure(fig, HERE / stem, formats=("png",), transparent=False, close=False)
    plotting.save_figure(fig, HERE / stem, formats=("pdf",))
    with (HERE / f"{stem}_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
