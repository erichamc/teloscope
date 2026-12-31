# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from .benchmarks import EnvBenchmarkResult, TrainingBenchmarkResult


def plot_env_results(
    results: Sequence[EnvBenchmarkResult],
    output_path: Path,
    *,
    projection_grid: Optional[Sequence[dict]] = None,
) -> Optional[Path]:
    if not results:
        return None

    grouped = {}
    for res in results:
        bucket = grouped.setdefault(res.config.num_types, {})
        bucket[res.config.agents_per_type] = {
            "measured": res.mean_step_time_s,
            "predicted": res.mean_step_time_s,
            "is_measured": True,
        }

    if projection_grid:
        for entry in projection_grid:
            num_types = entry["num_types"]
            bucket = grouped.setdefault(num_types, {})
            bucket.setdefault(
                entry["agents_per_type"],
                {
                    "measured": None,
                    "predicted": entry["predicted_mean_step_time_s"],
                    "is_measured": False,
                },
            )
            bucket[entry["agents_per_type"]]["predicted"] = entry["predicted_mean_step_time_s"]
            if entry.get("measured_mean_step_time_s") is not None:
                bucket[entry["agents_per_type"]]["measured"] = entry["measured_mean_step_time_s"]
                bucket[entry["agents_per_type"]]["is_measured"] = True

    fig, ax = plt.subplots(figsize=(6, 4))
    for num_types, points in sorted(grouped.items()):
        points_sorted = sorted(points.items())
        xs = [agents for agents, _ in points_sorted]
        preds = [info["predicted"] for _, info in points_sorted]
        ax.plot(xs, preds, linestyle="--", label=f"{num_types} types (projection)")

        measured_x = [agents for agents, info in points_sorted if info["is_measured"] and info["measured"] is not None]
        measured_y = [info["measured"] for agents, info in points_sorted if info["is_measured"] and info["measured"] is not None]
        if measured_x:
            ax.scatter(measured_x, measured_y, marker="o", s=45, label=f"{num_types} types (measured)")

    ax.set_title("Environment Step Performance")
    ax.set_xlabel("Agents per type")
    ax.set_ylabel("Mean step time (s)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_training_per_step_views(
    results: Sequence[TrainingBenchmarkResult], output_dir: Path
) -> Dict[str, Optional[Path]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "per_step_vs_params": None,
        "per_step_vs_envs": None,
        "per_step_vs_agents_total": None,
        "per_step_vs_agents_per_type": None,
    }
    if not results:
        return outputs

    def _plot_curve(subset, value_fn, xlabel, title, filename):
        if not subset:
            return None
        table = {}
        for res in subset:
            key = value_fn(res)
            table.setdefault(key, []).append(res.per_step_time_s)
        xs = sorted(table.keys())
        ys = [float(np.mean(table[x])) for x in xs]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, ys, marker="o")
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Per-step time (s)")
        ax.grid(True, linestyle="--", alpha=0.4)
        path = output_dir / filename
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return path

    # 1) Hidden-dim sweep (label == "params")
    subset_params = [res for res in results if res.config.label == "params"]
    if subset_params:
        envs = {res.config.num_envs for res in subset_params}
        types = {res.config.num_types for res in subset_params}
        agents = {res.config.agents_per_type for res in subset_params}
        if len(envs) == 1 and len(types) == 1 and len(agents) == 1:
            env_val = next(iter(envs))
            type_val = next(iter(types))
            agents_val = next(iter(agents))
            outputs["per_step_vs_params"] = _plot_curve(
                subset_params,
                lambda res: res.total_params(),
                "Policy parameters (total)",
                f"Per-step vs policy params (envs={env_val}, types={type_val}, agents/type={agents_val})",
                "training_per_step_vs_params.png",
            )

    # 2) Environment sweep (label == "envs")
    subset_envs = [res for res in results if res.config.label == "envs"]
    if subset_envs:
        hidden = {res.config.policy_hidden_dim for res in subset_envs}
        types = {res.config.num_types for res in subset_envs}
        agents = {res.config.agents_per_type for res in subset_envs}
        if len(hidden) == 1 and len(types) == 1 and len(agents) == 1:
            hidden_val = next(iter(hidden))
            type_val = next(iter(types))
            agents_val = next(iter(agents))
            outputs["per_step_vs_envs"] = _plot_curve(
                subset_envs,
                lambda res: res.config.num_envs,
                "Number of environments",
                f"Per-step vs env count (h={hidden_val}, types={type_val}, agents/type={agents_val})",
                "training_per_step_vs_envs.png",
            )

    # 3) Total agents sweep (label == "agents_total")
    subset_agents_total = [res for res in results if res.config.label == "agents_total"]
    if subset_agents_total:
        hidden = {res.config.policy_hidden_dim for res in subset_agents_total}
        envs = {res.config.num_envs for res in subset_agents_total}
        if len(hidden) == 1 and len(envs) == 1:
            hidden_val = next(iter(hidden))
            env_val = next(iter(envs))
            outputs["per_step_vs_agents_total"] = _plot_curve(
                subset_agents_total,
                lambda res: res.config.num_types * res.config.agents_per_type,
                "Total agents",
                f"Per-step vs total agents (envs={env_val}, h={hidden_val})",
                "training_per_step_vs_agents_total.png",
            )

    # 4) Agents per type sweep (label == "agents_per_type")
    subset_agents_per_type = [res for res in results if res.config.label == "agents_per_type"]
    if subset_agents_per_type:
        hidden = {res.config.policy_hidden_dim for res in subset_agents_per_type}
        envs = {res.config.num_envs for res in subset_agents_per_type}
        types = {res.config.num_types for res in subset_agents_per_type}
        if len(hidden) == 1 and len(envs) == 1 and len(types) == 1:
            hidden_val = next(iter(hidden))
            env_val = next(iter(envs))
            type_val = next(iter(types))
            outputs["per_step_vs_agents_per_type"] = _plot_curve(
                subset_agents_per_type,
                lambda res: res.config.agents_per_type,
                "Agents per type",
                f"Per-step vs agents/type (envs={env_val}, types={type_val}, h={hidden_val})",
                "training_per_step_vs_agents_per_type.png",
            )

    return outputs
