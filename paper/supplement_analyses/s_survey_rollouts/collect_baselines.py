# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Read the first and last training batch of each survey run from its training metrics.

Training saves the global reward of every update, parallel simulation and cell type in metrics/metrics_time_env.npz.
The first batch was collected before the first policy update, so it scores the untrained policy. The published runs
do not include these arrays. training_batches.json keeps their first and last batch, averaged over cell types.
This program repeats that reduction for the original files found below --metrics, which it recognizes by digest.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RECORD = HERE / "training_batches.json"
SELECTION = HERE.parent / "survey_trajectory_grid/selection.json"


def batches(path, metric):
    """Score of each parallel simulation in the first and last training batch."""
    with np.load(path, allow_pickle=False) as data:
        rewards = data["global_reward"]
        if metric["excluded_shaping_terms"]:  # Organizer election is scored without its local shaping.
            rewards = sum(data["global_reward_term/" + name] for name in metric["included_global_terms"])
    scores = rewards.mean(axis=2, dtype=float)
    np.testing.assert_allclose(scores[-1].mean(), metric["value"], atol=2e-6)
    return scores[0].tolist(), scores[-1].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Folder that holds the training runs")
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for the batches (default: this one)")
    args = parser.parse_args()
    archives = {hashlib.sha256(path.read_bytes()).hexdigest(): path
                for path in args.metrics.rglob("metrics_time_env.npz")}
    metrics = {(r["survey"], r["seed"]): r["training_global_reward"] for r in json.loads(SELECTION.read_text())["runs"]}
    rows = json.loads(RECORD.read_text())
    found, change = 0, 0.
    for row in rows:
        path = archives.get(row["sha256"])
        if path is None:
            continue
        first, final = batches(path, metrics[row["survey"], row["seed"]])
        change = max(change, np.max(np.abs(np.subtract([first, final], [row["first"], row["final"]]))))
        row.update(first=first, final=final)
        found += 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RECORD.name).write_text(json.dumps(rows, indent=2) + "\n")
    print(f"Read {found} of {len(rows)} runs. Largest change from the record: {change:g}")


if __name__ == "__main__":
    main()
