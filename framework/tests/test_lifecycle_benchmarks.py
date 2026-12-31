# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from biomarl.perf import (
    LifecycleBenchmarkConfig,
    run_lifecycle_benchmarks,
)


def test_lifecycle_benchmarks_smoke():
    cfg = LifecycleBenchmarkConfig(
        capacity_per_type=12,
        num_types=3,
        payload_dim=8,
        target_alive_fraction=0.5,
        turnover_fraction=0.25,
        differentiate_fraction=0.4,
        compute_repeats=1,
        warmup_steps=0,
        measure_steps=1,
        seed=7,
    )
    results = run_lifecycle_benchmarks([cfg])
    assert len(results) == 3

    variants = {res.variant for res in results}
    assert variants == {"masked_freelist", "alive_index", "packed_prefix"}

    for res in results:
        assert res.compile_time_s >= 0.0
        assert res.mean_step_time_s > 0.0
        assert len(res.per_step_times_s) == 1
        assert len(res.final_alive_counts) == cfg.num_types
        assert all(count >= 0 for count in res.final_alive_counts)
