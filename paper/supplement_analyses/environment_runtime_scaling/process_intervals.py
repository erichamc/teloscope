# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize independent launches; one median latency per process and condition."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from math import comb

import numpy as np

from benchmark import Case, HERE, REPEATS, SEEDS, SWEEPS
from replicates import RUN_COUNT


def recorded_hash(name):
    """Verify the renamed source before comparing against the original benchmark receipt."""
    hashes = json.loads((HERE / "release_hashes.json").read_text())[name]
    if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != hashes["released"]:
        raise ValueError(f"Changed benchmark input: {name}")
    return hashes["recorded"]


def median_interval(values):
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) != RUN_COUNT or not np.isfinite(values).all():
        raise ValueError("Expected 30 finite session medians")
    # P[X_(k) <= median <= X_(n+1-k)] = 1 - 2 P[Binomial(n, 0.5) < k].
    tails = 1  # Binomial coefficient for zero successes.
    for rank in range(1, len(values) // 2 + 1):
        coverage = 1 - 2 * tails / 2 ** len(values)
        if coverage < 0.95:
            break
        lo, hi, actual_coverage = values[rank - 1], values[-rank], coverage
        tails += comb(len(values), rank)
    return np.median(values), lo, hi, actual_coverage


def read_sessions(device):
    files = sorted((HERE / "replicates" / device).glob("run_*.json"))
    if len(files) != RUN_COUNT:
        raise ValueError(f"{device}: {len(files)} of {RUN_COUNT} completed sessions")
    pilot = json.loads((HERE / f"{device}.json").read_text())
    expected = {(Case(**row["case"]), row["seed"]): row for row in pilot["rows"] if not row["drift_anchor"]}
    session_ids = set()
    last_end = None
    gpu_ids = set()
    driver_hash = recorded_hash("replicates.py")
    source_hash = recorded_hash("inputs/manifest.json")
    benchmark_hash = recorded_hash("benchmark.py")
    cases = list(dict.fromkeys(c for sweep in SWEEPS.values() for c in sweep))
    process_values = {c: [] for c in cases}
    for i, file in enumerate(files, start=1):
        data = json.loads(file.read_text())
        meta = data["metadata"]
        assert meta["run"] == i and meta["session_id"] not in session_ids
        session_ids.add(meta["session_id"])
        start, end = (datetime.fromisoformat(meta[k]) for k in ("started_utc", "finished_utc"))
        assert start < end and (last_end is None or start >= last_end), "Overlapping sessions"
        last_end = end
        assert meta["replicates_sha256"] == driver_hash
        assert meta["source_manifest_sha256"] == source_hash and meta["benchmark_sha256"] == benchmark_hash
        assert meta["jax"] == meta["jaxlib"] == "0.7.2"
        assert meta["backend"] == pilot["metadata"]["backend"] and meta["device"] == pilot["metadata"]["device"]
        if device == "h200":
            gpu_ids.add(tuple(meta["gpu_inventory"]))
            assert meta["qos"] == "debug"
        blocks = {}
        for row in data["rows"]:
            key = Case(**row["case"]), row["seed"]
            assert key not in blocks and key in expected
            for attr in ("input_sha256", "alive_mean", "geometry_neighbors_per_live"):
                assert row[attr] == expected[key][attr]
            samples = np.asarray(row["samples_ms"])
            assert len(samples) == REPEATS and np.isfinite(samples).all() and np.all(samples > 0)
            assert min(row["min_field_efflux"], row["min_field_sum"]) > 0
            blocks[key] = np.median(samples)
        assert blocks.keys() == expected.keys()
        for case in cases:
            process_values[case].append(float(np.median([blocks[case, seed] for seed in SEEDS])))
    if device == "h200" and (len(gpu_ids) != 1 or len(next(iter(gpu_ids))) != 1):
        raise ValueError("The run-to-run interval requires a single verified physical H200")
    return process_values, gpu_ids


def summarize_device(device):
    values, gpu_ids = read_sessions(device)
    records = {}
    # A secondary sensitivity check retains short-range ordering in the series.
    block_size = 5
    starts = np.random.default_rng(20261104).integers(
        RUN_COUNT, size=(20000, RUN_COUNT // block_size, 1))
    indices = ((starts + np.arange(block_size)) % RUN_COUNT).reshape(-1, RUN_COUNT)
    for case, sequence in values.items():
        median, lo, hi, coverage = median_interval(sequence)
        run_rates = 1000 * case.batch / np.asarray(sequence)
        rate_p2_5, rate_p97_5 = np.percentile(run_rates, (2.5, 97.5), method="linear")
        bootstrap_medians = np.median(np.asarray(sequence)[indices], axis=1)
        block_lo, block_hi = np.quantile(bootstrap_medians, (0.025, 0.975))
        records[case] = dict(device=device, **vars(case), sessions=RUN_COUNT, median_ms=median,
                             ci95_low_ms=lo, ci95_high_ms=hi, exact_coverage=coverage,
                             environment_steps_per_second=1000 * case.batch / median,
                             ci95_low_steps_per_second=1000 * case.batch / hi,
                             ci95_high_steps_per_second=1000 * case.batch / lo,
                             run_p2_5_steps_per_second=rate_p2_5,
                             run_p97_5_steps_per_second=rate_p97_5,
                             late_early_ratio=np.median(sequence[-10:]) / np.median(sequence[:10]),
                             lag1_correlation=np.corrcoef(sequence[:-1], sequence[1:])[0, 1],
                             block5_low_ms=block_lo, block5_high_ms=block_hi)
    return records, values, gpu_ids


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_device_results(device):
    records, values, gpu_ids = summarize_device(device)
    save_csv(HERE / "replicates" / device / "intervals.csv", list(records.values()))
    save_csv(HERE / "replicates" / device / "process_medians.csv",
             [dict(run=i, **vars(case), process_median_ms=value)
              for case, seq in values.items() for i, value in enumerate(seq, 1)])
    if device == "h200":
        print("Observed GPU inventories:", sorted(gpu_ids))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "h200"), required=True)
    write_device_results(parser.parse_args().device)
