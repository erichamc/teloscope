# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest

from biomarl.perf import (
    DEFAULT_RESULTS_ROOT,
    EnvBenchmarkConfig,
    TrainingBenchmarkConfig,
    fit_env_scaling,
    fit_training_scaling,
    run_env_benchmarks,
    run_performance_suite,
    run_training_benchmarks,
)


ENV_CONFIGS = [
    EnvBenchmarkConfig(agents_per_type=2, num_types=1, measure_steps=1, warmup_steps=1, seed=11),
    EnvBenchmarkConfig(agents_per_type=3, num_types=2, measure_steps=1, warmup_steps=1, seed=12),
]

TRAIN_CONFIGS = [
    TrainingBenchmarkConfig(
        label="params",
        num_envs=2,
        steps=1,
        warmup_steps=1,
        agents_per_type=4,
        num_types=2,
        policy_hidden_dim=4,
        policy_hidden_dim_sweep=(4, 8),
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=21,
    ),
    TrainingBenchmarkConfig(
        label="envs",
        num_envs=1,
        steps=1,
        warmup_steps=1,
        agents_per_type=4,
        num_types=2,
        policy_hidden_dim=8,
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=31,
    ),
    TrainingBenchmarkConfig(
        label="envs",
        num_envs=2,
        steps=1,
        warmup_steps=1,
        agents_per_type=4,
        num_types=2,
        policy_hidden_dim=8,
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=32,
    ),
    TrainingBenchmarkConfig(
        label="agents_total",
        num_envs=2,
        steps=1,
        warmup_steps=1,
        agents_per_type=4,
        num_types=1,
        policy_hidden_dim=8,
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=41,
    ),
    TrainingBenchmarkConfig(
        label="agents_total",
        num_envs=2,
        steps=1,
        warmup_steps=1,
        agents_per_type=4,
        num_types=2,
        policy_hidden_dim=8,
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=42,
    ),
    TrainingBenchmarkConfig(
        label="agents_per_type",
        num_envs=2,
        steps=1,
        warmup_steps=1,
        agents_per_type=2,
        num_types=2,
        policy_hidden_dim=8,
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=51,
    ),
    TrainingBenchmarkConfig(
        label="agents_per_type",
        num_envs=2,
        steps=1,
        warmup_steps=1,
        agents_per_type=4,
        num_types=2,
        policy_hidden_dim=8,
        horizon=8,
        minibatch_size=16,
        epochs=1,
        seed=52,
    ),
]


def test_benchmark_utilities():
    env_results = run_env_benchmarks(ENV_CONFIGS)
    assert len(env_results) == len(ENV_CONFIGS)
    for res, cfg in zip(env_results, ENV_CONFIGS):
        assert res.mean_step_time_s > 0.0
        assert res.per_step_times_s
        assert res.config == cfg

    coeffs_env, predict_env = fit_env_scaling(env_results)
    assert coeffs_env.shape[0] == 4
    projected_env = predict_env(ENV_CONFIGS[-1].agents_per_type * 10, ENV_CONFIGS[-1].num_types * 10)
    assert projected_env > 0.0

    train_results = run_training_benchmarks(TRAIN_CONFIGS)
    expected_results = sum(len(cfg.policy_hidden_dim_sweep) or 1 for cfg in TRAIN_CONFIGS)
    assert len(train_results) == expected_results
    params_results = [res for res in train_results if res.config.label == "params"]
    assert params_results
    hidden_dims_recorded = {res.config.policy_hidden_dim for res in params_results}
    assert hidden_dims_recorded == set(TRAIN_CONFIGS[0].policy_hidden_dim_sweep)
    train_res = params_results[0]
    assert train_res.total_time_s > 0.0
    assert train_res.per_step_time_s > 0.0
    assert train_res.policy_param_counts
    assert train_res.final_metrics

    coeffs_train, predict_train = fit_training_scaling(train_results)
    assert coeffs_train.shape[0] == 10
    params_cfg = TRAIN_CONFIGS[0]
    est = predict_train(
        params_cfg.num_envs,
        params_cfg.steps * 2,
        params_cfg.agents_per_type,
        params_cfg.num_types,
        train_res.total_params(),
        params_cfg.policy_hidden_dim,
    )
    assert est > 0.0


def test_result_artifacts(tmp_path: Path):
    out = run_performance_suite(
        ENV_CONFIGS,
        TRAIN_CONFIGS,
        output_root=tmp_path,
        timestamp="testrun",
    )

    run_dir = tmp_path / "testrun"
    assert run_dir.exists()

    env_path = run_dir / "env_benchmarks.json"
    train_path = run_dir / "training_benchmarks.json"
    meta_path = run_dir / "metadata.json"
    scaling_path = run_dir / "scaling.json"

    for path in (env_path, train_path, meta_path, scaling_path):
        assert path.exists()

    with env_path.open("r", encoding="utf-8") as f:
        env_entries = json.load(f)
    assert len(env_entries) == len(ENV_CONFIGS)

    with train_path.open("r", encoding="utf-8") as f:
        train_entries = json.load(f)
    expected_entries = sum(len(cfg.policy_hidden_dim_sweep) or 1 for cfg in TRAIN_CONFIGS)
    assert len(train_entries) == expected_entries

    with scaling_path.open("r", encoding="utf-8") as f:
        scaling = json.load(f)
    assert "env" in scaling and "training" in scaling
    assert "grid" in scaling["env"]
    assert any(entry["agents_per_type"] == ENV_CONFIGS[-1].agents_per_type * 10 for entry in scaling["env"]["grid"])
    train_proj = scaling["training"]["projections"]
    assert any(entry.get("is_measured") for entry in train_proj)
    measured_hidden_dims = {entry["policy_hidden_dim"] for entry in train_proj if entry.get("is_measured")}
    assert set(TRAIN_CONFIGS[0].policy_hidden_dim_sweep).issubset(measured_hidden_dims)

    env_plot = run_dir / "env_performance.png"
    assert env_plot.exists()
    expected_training_plots = [
        run_dir / "training_per_step_vs_params.png",
        run_dir / "training_per_step_vs_envs.png",
        run_dir / "training_per_step_vs_agents_total.png",
        run_dir / "training_per_step_vs_agents_per_type.png",
    ]
    for path in expected_training_plots:
        assert path.exists()

    assert out["output_dir"] == run_dir
    assert len(out["env_results"]) == len(ENV_CONFIGS)
    assert len(out["training_results"]) == expected_entries

    assert DEFAULT_RESULTS_ROOT.name.startswith(".perf")
