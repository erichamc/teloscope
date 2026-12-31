# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Score the trained policies in the survey's 24 matched worlds (matched-worlds.csv and summary.json).

    uv run --locked --group paper python \\
        paper/supplement_analyses/survey_mechanisms/measurements/current_figures/measure_worlds.py [task ...]

matched-worlds.csv holds the task score and the biological endpoints of four policies per task and world. This program
measures the two that the figure compares: the trained policy ("checkpoint") of every task, and the published symbolic
policy ("updated") of noisy migration. The symbolic policies of the other tasks are measured in refined_replays.py, and
the figure reads them from refined_replays.json.

The other rows are kept as saved: the comparison policies written from the literature ("literature"), the earlier
symbolic policies ("updated") and their versions without one interaction ("edge_off"), and all rows of protuberance
formation. These policies are not part of the published figure. summary.json gives the mean of every policy over the
worlds, and the paired differences from "updated" with 95% Student intervals. It is computed from the whole table.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from common import paired_stats
from refined_replays import options, scores, selected, worlds

SCORE = "Task score"
REFERENCES = ("literature", "checkpoint", "edge_off")


def grouped(values):
    return {"score": values[SCORE], "endpoints": {name: value for name, value in values.items() if name != SCORE}}


def summarize(record, rows):
    """Means and paired differences of one task."""
    columns = {arm: {} for arm in record["arms"]}
    for row in rows:
        columns[row["controller"]].setdefault(row["outcome"], []).append(float(row["value"]))
    columns = {arm: {name: np.array(values) for name, values in table.items()} for arm, table in columns.items()}
    record["arms"] = {arm: grouped({name: float(values.mean()) for name, values in table.items()})
                      for arm, table in columns.items()}
    record["effects"] = {f"updated_minus_{other}": grouped(
        {name: dict(zip(("mean", "lo", "hi"), map(float, paired_stats(values - columns[other][name]))))
         for name, values in columns["updated"].items()}) for other in REFERENCES}


def main():
    args = options(__doc__, HERE).parse_args()
    summary = json.loads((HERE / "summary.json").read_text())
    with (HERE / "matched-worlds.csv").open(newline="") as f:
        table = list(csv.DictReader(f))
    cases = selected(args.tasks, [case for case in summary["cases"] if case != "102"])
    measured = {}
    for arm, controller, chosen in (("neural", "checkpoint", cases), ("symbolic", "updated", [c for c in cases if c == "109"])):
        for case, folder in scores(chosen, arm, args.jobs, args.again).items():
            measured |= {(case, controller, str(row["seed"]), SCORE if name == "score" else name): value
                         for row in worlds(folder, arm) for name, value in row.items() if name != "seed"}
    for row in table:
        key = row["case"], row["controller"], row["world"], row["outcome"]
        if key in measured:
            row["value"] = measured.pop(key)
    assert not measured, "Unexpected outcomes"
    for case, record in summary["cases"].items():
        summarize(record, [row for row in table if row["case"] == case])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "matched-worlds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
