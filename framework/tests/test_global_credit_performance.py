# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np

from biomarl.perf.global_credit import (
    GlobalCreditBenchmarkConfig,
    benchmark_global_credit_estimators,
    estimate_global_credit_tensor_bytes,
)


def test_global_credit_tensor_bytes_are_linear_and_name_bootstrap_increment():
    small = estimate_global_credit_tensor_bytes(4, 3, 2)
    double_time = estimate_global_credit_tensor_bytes(8, 3, 2)

    assert small["agent_life_gae_increment_over_agent_conditioned"] == 3 * 2 * 4
    assert double_time["agent_life_gae_increment_over_agent_conditioned"] == small[
        "agent_life_gae_increment_over_agent_conditioned"
    ]
    for name in (
        "agent_global_values",
        "alive",
        "life_id",
        "individual_advantages_and_returns",
        "agent_global_advantages_and_returns",
    ):
        assert double_time[name] == 2 * small[name]


def test_global_credit_microbenchmark_is_synchronized_and_json_serializable():
    result = benchmark_global_credit_estimators(
        GlobalCreditBenchmarkConfig(
            time_steps=4,
            num_envs=2,
            slots=3,
            lifecycle="same_step_reuse",
            warmup_calls=1,
            measure_calls=2,
            seed=7,
        )
    )

    assert set(result["timings"]) == {
        "individual_gae",
        "agent_conditioned_targets",
        "agent_life_gae_fused_targets",
        "agent_life_gae_fused",
    }
    for timings in result["timings"].values():
        assert timings["compile_plus_first_s"] > 0.0
        assert timings["steady_median_s"] > 0.0
        assert len(timings["steady_samples_s"]) == 2
        assert np.all(np.isfinite(timings["steady_samples_s"]))
    assert set(result["paired_timings"]) == {
        "agent_life_gae_fused_targets_over_individual_gae",
        "agent_life_gae_fused_over_individual_gae",
    }
    for timings in result["paired_timings"].values():
        assert len(timings["reference_samples_s"]) == 2
        assert len(timings["candidate_samples_s"]) == 2
        assert len(timings["ratio_samples"]) == 2
        assert timings["ratio_median"] > 0.0
        assert np.all(np.isfinite(timings["ratio_samples"]))
    assert np.isfinite(result["ratios"]["life_fused_over_individual_gae"])
    assert np.isfinite(
        result["ratios"]["life_fused_targets_over_individual_gae"]
    )
    assert result["complexity"] == {
        "outputs": "O(T*E*N)",
        "scan_carry": "O(E*N)",
        "historical_life_axis": False,
    }
    json.dumps(result)
