# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Alignment of the previous rule (refinements/domains.py) and the revised rule (refinements/aligned_positional_domains.py)
with the trained policy of the positional domains: responses, closed-loop cuts, tissue quantities and scores.

Reads, under analysis_outputs/survey_mechanism_pages/020:

    probe.npz                          probes of the trained policy and the revised rule (study_positional_domains.probe)
    aligned/previous_probe/probe.npz   the same probes with --policy refinements/domains.py
    light/<arm>-<condition>-<seed>.npz 12 matched worlds (67201 to 67212): trained policy and revised rule
    aligned/previous_raw/light/        the same worlds under the previous rule
    aligned/dev/<arm>/                 scores on development worlds 79301 to 79312 (aligned_positional_domains_replay.py)
    aligned/score/                     the revised rule on the survey's 24 worlds

and the archived survey replays of the trained policy and the previous rule. Prints the tables recorded in
refinements/aligned_positional_domains.md.

    python pages/analysis/align_positional_domains.py
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_positional_domains as model

RAW = model.RAW
FIGURE = HERE.parents[1]
CANONICAL = model.ROOT/"analysis_outputs/canonical_domains"
SEEDS = range(67201, 67213)
# Response panels: name, probe key, column of the probe output (16 to 18: steady release of A, B, C), grid key.
RESPONSES = [
    ("C  cue -> A release, first hour", "by_cue_start", 16, "grid_cue"),
    ("C  cue -> B release, first hour", "by_cue_start", 17, "grid_cue"),
    ("C  cue -> C release, first hour", "by_cue_start", 18, "grid_cue"),
    ("   cue -> A uptake, first hour", "by_cue_start", 13, "grid_cue"),
    ("D  cue -> A release, hours 8-63", "by_cue_held", 16, "grid_cue"),
    ("   cue -> A uptake, hours 8-63", "by_cue_held", 13, "grid_cue"),
    ("E  cue contrast vs summed level", "gate", None, "gate_level"),
    ("G  sensed A -> A release, left cells", "A_by_own", 16, "grid_level"),
    ("H  sensed A -> C release, left cells", "A_by_own", 18, "grid_level"),
    ("J  sensed A -> B uptake, left cells", "A_by_own", 14, "grid_level"),
    ("J  sensed A -> C uptake, left cells", "A_by_own", 15, "grid_level"),
    ("L  C slope -> B uptake, middle cells", "middle_by_slope", 14, "grid_slope"),
    ("N  C slope -> A release, recruited cells", "relay_by_slope", 16, "grid_relay_slope"),
]


def interval(values):
    values = np.asarray(values, float)
    half = t.ppf(.975, len(values) - 1)*values.std(ddof=1)/np.sqrt(len(values))
    return values.mean(), values.mean() - half, values.mean() + half


def responses():
    revised = np.load(RAW/"probe.npz")
    previous = np.load(RAW/"aligned/previous_probe/probe.npz")
    print("Response alignment: rms(symbolic - neural) / range(neural). In brackets: the neural range.")
    print(f"{'response':44s} {'previous':>9s} {'revised':>9s}")
    for name, key, column, grid in RESPONSES:
        neural = revised[f"neural_{key}"] if column is None else revised[f"neural_{key}"][:, column]
        span = neural.max() - neural.min()
        out = []
        for probe in (previous, revised):
            symbolic = probe[f"symbolic_{key}"] if column is None else probe[f"symbolic_{key}"][:, column]
            rms = np.sqrt(np.mean((symbolic - neural)**2))
            out.append(rms/span if span > .02 else rms)
        unit = "" if span > .02 else "  (absolute rms: the neural response is flat)"
        print(f"{name:44s} {out[0]:9.2f} {out[1]:9.2f}   [{span:.2f}]{unit}")


def worlds(arm, condition, folder):
    return [model.world_row(model.load(arm, condition, seed, raw=folder)) for seed in SEEDS]


def cuts():
    sources = {"neural": ("neural", RAW), "previous": ("symbolic", RAW/"aligned/previous_raw"), "revised": ("symbolic", RAW)}
    table = [("native", "correct", 100), ("native", "score", 1), ("cue_first_0.08", "ab_cue", 1), ("cue_later_0.08", "ab_cue", 1),
             ("cue_first_-0.08", "ab_cue", 1), ("cue_later_-0.08", "ab_cue", 1), ("native", "ab_cue", 1),
             ("cue_off_1", "score", 1), ("late_A", "left_correct", 100), ("late_A", "middle_correct", 100),
             ("late_B", "middle_correct", 100), ("late_C", "right_correct", 100),
             ("uptake_x0", "correct", 100), ("uptake_x0", "level_C_left", 1), ("uptake_x0", "right_correct", 100),
             ("uptake_x0.01", "correct", 100), ("uptake_x0.03", "correct", 100), ("uptake_x0.1", "correct", 100),
             ("uptake_x0.2", "correct", 100), ("uptake_x0.3", "correct", 100), ("uptake_x0.5", "correct", 100),
             ("mask_all", "middle_correct", 100), ("mask_all", "right_correct", 100), ("mask_all", "right_half_hour", 1),
             ("mask_middle", "right_correct", 100), ("mask_right", "right_correct", 100), ("mask_block_A", "right_correct", 100),
             ("native", "release_A_left", 1), ("native", "release_A_middle", 1), ("native", "release_A_right", 1),
             ("native", "release_B_left", 1), ("native", "release_B_middle", 1), ("native", "release_B_right", 1),
             ("native", "release_C_left", 1), ("native", "release_C_middle", 1), ("native", "release_C_right", 1),
             ("native", "ab_late", 1), ("native", "bc_late", 1)]
    cache = {}
    print("\nClosed-loop cuts and tissue quantities, 12 matched worlds 67201 to 67212 (means; right_half_hour: median)")
    print(f"{'condition':18s} {'quantity':18s} {'neural':>8s} {'previous':>9s} {'revised':>8s}")
    for condition, key, scale in table:
        line = []
        for name, (arm, folder) in sources.items():
            rows = cache.setdefault((name, condition), worlds(arm, condition, folder))
            values = np.array([r[key] for r in rows], float)*scale
            line.append(np.nanmedian(values) if key == "right_half_hour" else np.nanmean(values))
        print(f"{condition:18s} {key:18s} {line[0]:8.3f} {line[1]:9.3f} {line[2]:8.3f}")


def read_scores(path, column="score"):
    with open(path) as f:
        return {int(r["seed"]): {k: float(v) for k, v in r.items() if k != "seed"} for r in csv.DictReader(f)}


def scores():
    print("\nScores (mean hourly global reward over 256 h), paired by world")
    dev = {arm: read_scores(RAW/f"aligned/dev/{arm}/{'neural' if arm == 'neural' else 'symbolic'}-native.csv")
           for arm in ("neural", "previous", "revised")}
    survey = {"revised": read_scores(RAW/"aligned/score/symbolic-native.csv")}
    record = json.loads((FIGURE/"refined_replays.json").read_text())["020"]
    assert record["policy"] == "domains.py", "The registered record no longer holds the previous rule"
    survey["previous"] = {int(w["seed"]): {k: v for k, v in w.items() if k != "seed"} for w in record["worlds"]}
    survey["neural"] = {}
    for seed in range(67201, 67225):
        with np.load(CANONICAL/f"neural-native-{seed}.npz") as d:
            survey["neural"][seed] = {"score": float(d["global_reward"].mean(dtype=float)),
                                      model_correct: float(d["correct"][128:].mean(dtype=float)*100),
                                      model_error: float(np.sqrt(d["mse"][128:].mean(dtype=float)))}
    for label, group in (("development, 79301 to 79312", dev), ("survey, 67201 to 67224", survey)):
        seeds = sorted(group["revised"])
        print(label, f"({len(seeds)} worlds)")
        for arm in ("neural", "previous", "revised"):
            print(f"  {arm:9s}", " ".join(f"{key[:28]}: {np.mean([group[arm][s][key] for s in seeds]):.4f}" for key in group["revised"][seeds[0]]))
        for other in ("neural", "previous"):
            for key in group["revised"][seeds[0]]:
                mean, low, high = interval([group["revised"][s][key] - group[other][s][key] for s in seeds])
                print(f"  revised - {other:9s} {key[:28]:28s} {mean:+.4f} [{low:+.4f}, {high:+.4f}]")


model_correct = "Dominant intended concentration at or above 0.5 (%, final 128 h)"
model_error = "Extracellular one-hot RMSE (field units, final 128 h)"

if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    responses()
    cuts()
    scores()
