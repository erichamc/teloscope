# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Resolve the two seed-14 checkpoints used to produce the archived measurements."""
from pathlib import Path
import csv

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks/population_ratio"
CACHE = HERE / "measurements"
REGISTRY = CACHE / "terminal_runs.csv"


def checkpoint(condition):
    import yaml
    with REGISTRY.open() as stream:
        row, = [r for r in csv.DictReader(stream) if r["seed"] == "14"
                and r["condition"] == f"distinct2-{condition}-e0-t0"]
    path = TASK / "runs" / {"clean": "clean", "ab-ko": "knockout-trained"}[condition]
    record = yaml.safe_load((path / "run.yaml").read_text())
    assert record["source_run"] == row["run_id"]
    assert record["training_identity"]["framework_source_digest"] == row["framework_digest"]
    return path, row["framework_digest"].split(":")[1]
