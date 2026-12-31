# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import numpy as np

from .benchmarks import (
    EnvBenchmarkConfig,
    EnvBenchmarkResult,
    TrainingBenchmarkConfig,
    TrainingBenchmarkResult,
    fit_env_scaling,
    fit_training_scaling,
    run_env_benchmarks,
    run_training_benchmarks,
)
from .plots import plot_env_results, plot_training_per_step_views

DEFAULT_RESULTS_ROOT = Path(".perf_runs")


def _serialize_env_results(results: Sequence[EnvBenchmarkResult]) -> Sequence[Dict[str, Any]]:
    return [res.to_dict() for res in results]


def _serialize_training_results(results: Sequence[TrainingBenchmarkResult]) -> Sequence[Dict[str, Any]]:
    return [res.to_dict() for res in results]


def _build_metadata(env_cfgs: Sequence[EnvBenchmarkConfig], train_cfgs: Sequence[TrainingBenchmarkConfig]) -> Dict[str, Any]:
    devices = [f"{d.platform}:{d.device_kind}" for d in jax.devices()]
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "jax_version": jax.__version__,
        "numpy_version": np.__version__,
        "devices": devices,
        "env_configs": [asdict(cfg) for cfg in env_cfgs],
        "training_configs": [asdict(cfg) for cfg in train_cfgs],
    }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _unique_sorted(values: Sequence[int]) -> Sequence[int]:
    return tuple(sorted({int(v) for v in values}))


def _build_env_projection_grid(
    results: Sequence[EnvBenchmarkResult], predict_fn, *, multiplier: int = 10
) -> Sequence[Dict[str, Any]]:
    measured = {
        (res.config.agents_per_type, res.config.num_types): res
        for res in results
    }
    agents_vals = _unique_sorted(res.config.agents_per_type for res in results)
    type_vals = _unique_sorted(res.config.num_types for res in results)
    if agents_vals:
        agents_vals = tuple(sorted(set(agents_vals) | {agents_vals[-1] * multiplier}))
    if type_vals:
        type_vals = tuple(sorted(set(type_vals) | {type_vals[-1] * multiplier}))

    grid = []
    for agents in agents_vals:
        for num_types in type_vals:
            key = (agents, num_types)
            entry = measured.get(key)
            measured_time = entry.mean_step_time_s if entry else None
            predicted_time = float(predict_fn(agents, num_types))
            grid.append(
                {
                    "agents_per_type": int(agents),
                    "num_types": int(num_types),
                    "predicted_mean_step_time_s": predicted_time,
                    "measured_mean_step_time_s": measured_time,
                    "is_measured": entry is not None,
                }
            )
    return grid


def _build_training_projection_grid(
    results: Sequence[TrainingBenchmarkResult], predict_fn, *, multiplier: int = 10
) -> Sequence[Dict[str, Any]]:
    projections = []
    for res in results:
        cfg = res.config
        params = res.total_params()
        projections.append(
            {
                "num_envs": cfg.num_envs,
                "steps": cfg.steps,
                "agents_per_type": cfg.agents_per_type,
                "num_types": cfg.num_types,
                "policy_params": params,
                "policy_hidden_dim": cfg.policy_hidden_dim,
                "predicted_total_time_s": res.total_time_s,
                "measured_total_time_s": res.total_time_s,
                "step_factor": 1,
                "is_measured": True,
            }
        )
        for factor in (2, multiplier):
            steps = max(1, cfg.steps * factor)
            total_time = float(
                predict_fn(
                    cfg.num_envs,
                    steps,
                    cfg.agents_per_type,
                    cfg.num_types,
                    params,
                    cfg.policy_hidden_dim,
                )
            )
            projections.append(
                {
                    "num_envs": cfg.num_envs,
                    "steps": steps,
                    "agents_per_type": cfg.agents_per_type,
                    "num_types": cfg.num_types,
                    "policy_params": params,
                    "policy_hidden_dim": cfg.policy_hidden_dim,
                    "predicted_total_time_s": total_time,
                    "measured_total_time_s": None,
                    "step_factor": factor,
                    "is_measured": False,
                }
            )
    return projections


def run_performance_suite(
    env_configs: Sequence[EnvBenchmarkConfig],
    training_configs: Sequence[TrainingBenchmarkConfig],
    *,
    output_root: Optional[Path] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    if output_root is None:
        output_root = DEFAULT_RESULTS_ROOT
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    stamp = timestamp or datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = output_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    env_results = run_env_benchmarks(env_configs)
    training_results = run_training_benchmarks(training_configs)

    _write_json(run_dir / "env_benchmarks.json", _serialize_env_results(env_results))
    _write_json(run_dir / "training_benchmarks.json", _serialize_training_results(training_results))

    metadata = _build_metadata(env_configs, training_configs)
    metadata["output_dir"] = str(run_dir)
    _write_json(run_dir / "metadata.json", metadata)

    scaling: Dict[str, Any] = {}
    env_grid = []
    training_projection = []
    if env_results:
        coeffs_env, env_predict = fit_env_scaling(env_results)
        env_grid = _build_env_projection_grid(env_results, env_predict)
        scaling["env"] = {
            "coefficients": coeffs_env.tolist(),
            "grid": env_grid,
        }
    if training_results:
        coeffs_train, train_predict = fit_training_scaling(training_results)
        training_projection = _build_training_projection_grid(training_results, train_predict)
        scaling["training"] = {
            "coefficients": coeffs_train.tolist(),
            "projections": training_projection,
        }

    if env_results:
        plot_env_results(env_results, run_dir / "env_performance.png", projection_grid=env_grid)
    if training_results:
        plot_training_per_step_views(training_results, run_dir)

    if scaling:
        _write_json(run_dir / "scaling.json", scaling)

    return {
        "env_results": env_results,
        "training_results": training_results,
        "scaling": scaling,
        "output_dir": run_dir,
    }
