# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Performance benchmarking helpers for BioMARL."""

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
from .lifecycle_benchmarks import (
    LifecycleBenchmarkConfig,
    LifecycleBenchmarkResult,
    run_lifecycle_benchmarks,
)
from .global_credit import (
    GLOBAL_CREDIT_LIFECYCLES,
    GlobalCreditBenchmarkConfig,
    GlobalCreditTrainingBenchmarkConfig,
    benchmark_global_credit_estimators,
    benchmark_global_credit_training,
    estimate_global_credit_tensor_bytes,
)
from .agent_critic import (
    AgentCriticBenchmarkConfig,
    benchmark_agent_critic_preflight,
    benchmark_agent_critic_predictive_ablation,
    benchmark_agent_critic_profiles,
    benchmark_agent_critic_training_profiles,
    build_agent_critic_benchmark_experiment,
)
from .marl_env_regression import (
    DEFAULT_CUSTOM_GEOMETRY_RUNTIME_CASES,
    DEFAULT_MARL_ENV_RUNTIME_CASES,
    DEFAULT_MARL_ENV_COST_BUDGETS,
    DEFAULT_MARL_ENV_REGRESSION_CASES,
    MarlEnvCompiledCost,
    MarlEnvCostBudget,
    MarlEnvCostEvaluation,
    MarlEnvMetricComparison,
    MarlEnvRegressionCase,
    MarlEnvRuntimeMeasurement,
    build_marl_env_regression_env,
    collect_marl_env_compiled_cost,
    collect_marl_env_runtime,
    evaluate_marl_env_compiled_cost,
    get_default_marl_env_cost_budget,
)
from .plots import plot_env_results, plot_training_per_step_views
from .runner import DEFAULT_RESULTS_ROOT, run_performance_suite

__all__ = [
    "build_marl_env_regression_env",
    "collect_marl_env_compiled_cost",
    "collect_marl_env_runtime",
    "evaluate_marl_env_compiled_cost",
    "DEFAULT_CUSTOM_GEOMETRY_RUNTIME_CASES",
    "DEFAULT_MARL_ENV_RUNTIME_CASES",
    "EnvBenchmarkConfig",
    "EnvBenchmarkResult",
    "DEFAULT_MARL_ENV_COST_BUDGETS",
    "DEFAULT_MARL_ENV_REGRESSION_CASES",
    "LifecycleBenchmarkConfig",
    "LifecycleBenchmarkResult",
    "MarlEnvCompiledCost",
    "MarlEnvCostBudget",
    "MarlEnvCostEvaluation",
    "MarlEnvMetricComparison",
    "MarlEnvRegressionCase",
    "MarlEnvRuntimeMeasurement",
    "TrainingBenchmarkConfig",
    "TrainingBenchmarkResult",
    "get_default_marl_env_cost_budget",
    "AgentCriticBenchmarkConfig",
    "benchmark_agent_critic_preflight",
    "benchmark_agent_critic_predictive_ablation",
    "benchmark_agent_critic_profiles",
    "benchmark_agent_critic_training_profiles",
    "build_agent_critic_benchmark_experiment",
    "GLOBAL_CREDIT_LIFECYCLES",
    "GlobalCreditBenchmarkConfig",
    "GlobalCreditTrainingBenchmarkConfig",
    "benchmark_global_credit_estimators",
    "benchmark_global_credit_training",
    "estimate_global_credit_tensor_bytes",
    "run_env_benchmarks",
    "run_lifecycle_benchmarks",
    "run_training_benchmarks",
    "fit_env_scaling",
    "fit_training_scaling",
    "plot_env_results",
    "plot_training_per_step_views",
    "run_performance_suite",
    "DEFAULT_RESULTS_ROOT",
]
