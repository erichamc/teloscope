# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize the historical flux-trained v4 confirmation replays, with one row per paired world and condition."""
import argparse
import csv
from pathlib import Path

import numpy as np


CONDITIONS = ("native", "mean_flank_uptake", "hide_C_at_sources", "hide_C_at_uptake",
              "hide_contact", "contact_at_flank_sources", "reverse_B_slope")
SEEDS = range(88401, 88425)


def measure(directory):
    rows = []
    for condition in CONDITIONS:
        arms = ("network", "survey", "refined") if condition == "native" else ("network", "refined")
        for arm in arms:
            prefix = f"020-{arm}-{condition}"
            with (directory/f"{prefix}-{SEEDS.start}.csv").open() as f:
                records = list(csv.DictReader(f))
            assert [int(r["seed"]) for r in records] == list(SEEDS)
            for record in records:
                seed = int(record["seed"])
                with np.load(directory/f"{prefix}-{seed}.npz") as d:
                    assert d["correct"].shape == (256,)
                    score = float(record["score"])
                    np.testing.assert_allclose(score, d["global_reward"].mean(dtype=float), atol=1.e-10)
                    row = dict(seed=seed, arm=arm, condition=condition, score=score,
                               correct_percent=100*d["correct"][-128:].mean(dtype=float))
                    for region in range(3):
                        for kind in ("field", "flux", "dominant"):
                            values = d[f"region{region}_{kind}"]
                            assert values.shape == (256, 3)
                            for marker, value in zip("ABC", values[-128:].mean(axis=0, dtype=float)):
                                row[f"{kind}_{marker}_{region}"] = value
                    if not all(np.isfinite(v) for v in row.values() if not isinstance(v, str)):
                        raise ValueError(f"Invalid value for {prefix} {seed}")
                    rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = measure(args.directory)
    with Path(__file__).with_name("domain_worlds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
