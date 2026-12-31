# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from biomarl.perf.cpu_parallelism import (
    default_pmap_device_counts,
    parse_int_csv,
    parse_method_csv,
    unique_positive,
)


def test_parse_int_csv_skips_empty_chunks():
    assert parse_int_csv("16, 64, ,128") == (16, 64, 128)


def test_default_pmap_device_counts_scales_with_cpus_per_task():
    assert default_pmap_device_counts(8) == (2,)
    assert default_pmap_device_counts(16) == (2, 4)
    assert default_pmap_device_counts(32) == (2, 4, 8)


def test_unique_positive_preserves_order():
    assert unique_positive([16, 0, 16, 64, -1, 32]) == (16, 64, 32)


def test_parse_method_csv_deduplicates_and_preserves_order():
    assert parse_method_csv("pmap_vmap, shard_map_vmap, pmap_vmap") == (
        "pmap_vmap",
        "shard_map_vmap",
    )


def test_parse_method_csv_rejects_unknown_methods():
    try:
        parse_method_csv("pmap_vmap, nope")
    except ValueError as exc:
        assert "Unsupported sharded env-step method" in str(exc)
    else:
        raise AssertionError("expected parse_method_csv to reject unknown methods")
