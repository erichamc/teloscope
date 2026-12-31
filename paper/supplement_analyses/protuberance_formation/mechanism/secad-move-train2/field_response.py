# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Transport the checkpoint's hour-96, geometry-stratified fate rates to new tissues."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
STRATA = ("slope_protects", "alignment_dominates")
CHALLENGES = ("boost_A_fate", "halve_D_fate", "halve_grad_D")


def estimate(training, validation):
    estimates = {}
    for condition in CHALLENGES:
        rates = {}
        for group in STRATA:
            cells, natural, changed = np.sum([r[condition][group] for r in training], axis=0)
            rates[group] = np.array([natural, changed]) / cells
        for group in (*STRATA, "all"):
            groups = STRATA if group == "all" else (group,)
            predicted = np.array([sum(r[condition][g][0] * rates[g] for g in groups) for r in validation])
            observed = np.array([r[condition][group][1:3] for r in validation])
            residual = observed - predicted
            estimates[f"{condition}/{group}"] = dict(
                expected=predicted.sum(0).tolist(), observed=observed.sum(0).tolist(),
                mean_absolute_error_per_episode=np.abs(residual).mean(0).tolist())
    return estimates


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--training", type=Path, default=ROOT/"evidence/refinement/reference-fate.json")
    ap.add_argument("--validation", type=Path, default=ROOT/"evidence/final/reference-fate.json")
    ap.add_argument("--output", type=Path, default=ROOT/"evidence/final/field-response.json")
    args = ap.parse_args()
    training, validation = [json.loads(p.read_text()) for p in (args.training, args.validation)]
    assert not {r["seed"] for r in training}.intersection(r["seed"] for r in validation)
    args.output.write_text(json.dumps(estimate(training, validation), indent=2) + "\n")
