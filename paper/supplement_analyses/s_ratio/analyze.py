# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Match the archived recovery, lineage and tuning assays to their training runs and experimental conditions."""

import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "fig3_seed14_no_endocytosis"
sys.path.insert(0, str(SOURCE))
from replay import REGISTRY

SEEDS = tuple(range(32800, 32808))
FOLDS = (0.25, 0.5, 1.0, 2.0, 4.0)
PULSES = ((12, 0), (0, 12), (-12, 0), (0, -12))


def policy_row(seed):
    with REGISTRY.open() as stream:
        (row,) = (
            r
            for r in csv.DictReader(stream)
            if r["condition"] == "distinct2-clean-e0-t0" and r["seed"] == str(seed)
        )
    return row


def cases_for(stage):
    # Each row specifies initial counts, A/B source multipliers and one pulse.
    if stage == "recovery":
        arms = [(a, b, 1, 1, 0, 0) for a, b in ((6, 26), (13, 19), (19, 13), (26, 6))]
        arms += [(n, n, 1, 1, da, db) for n in (8, 24) for da, db in PULSES]
    elif stage == "tuning":
        arms = [(12, 12, 1, f, 0, 0) for f in FOLDS]
        arms += [(a, b, f, 1, 0, 0) for f in (0.5, 2) for a, b in ((4, 12), (12, 4), (8, 24), (24, 8))]
    else:
        arms = [(16, 16, 1, 1, 0, 0)]
    return np.array([(*arm, seed) for arm in arms for seed in SEEDS])
