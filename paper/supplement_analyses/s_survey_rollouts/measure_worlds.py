# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure one trained policy per task in 24 worlds with random starting states (world_measurements.csv).

    uv run --locked --group paper python paper/supplement_analyses/s_survey_rollouts/measure_worlds.py [task ...]

Each row gives the task score and one biological endpoint of the trained policy in one world (seeds 67201 to 67224).
The replays are those of survey_mechanisms/pages/tools/score.py. They are kept in survey_mechanisms/pages/cache and are
shared with survey_mechanisms/measurements/current_figures/measure_worlds.py. The task, trained run and endpoint of
each row are read from the table.
"""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "survey_mechanisms"))
from refined_replays import options, scores, selected, worlds

# The endpoint that the table lists for positional domains under a shorter name.
NAMES = {"Correct extracellular marker (%, final 128 h)": "Dominant intended concentration at or above 0.5 (%, final 128 h)"}


def main():
    args = options(__doc__, HERE).parse_args()
    with (HERE / "world_measurements.csv").open(newline="") as f:
        table = list(csv.DictReader(f))
    cases = selected(args.tasks, dict.fromkeys(row["survey"] for row in table))
    measured = {(case, str(row["seed"])): row for case, folder in scores(cases, "neural", args.jobs, args.again).items()
                for row in worlds(folder, "neural")}
    for row in table:
        world = measured.get((row["survey"], row["world"]))
        if world:
            row.update(native_score=world["score"], value=world[NAMES.get(row["outcome"], row["outcome"])])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "world_measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
