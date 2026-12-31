# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The symbolic policy of each task, and its scores in the survey's 24 matched worlds (refined_replays.json).

    uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/refined_replays.py [task ...]

replays the published symbolic policies with pages/tools/score.py and writes the task score and the biological
endpoints of every world, and the hourly series of the first world. The policies and their fingerprints are read from
the record and stay as they are, as does every entry that this program does not measure: the fingerprint of the
original file, the hourly series of all worlds of positional domains, and protuberance formation, whose policy belongs
to another trained run than the published ones. The scores are kept in pages/cache/<task number>/scores and are not
repeated when they are already there.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
# Final symbolic policy of each task that has one in refinements/, and the hourly series kept as its example.
# aligned_NNN.py policies were revised against the evidence of the task pages (record in aligned_NNN.md).
# Tasks not listed use the guide policy.
LAWS = {"001": ("aligned_cued_aggregation.py", "global_reward"), "002": ("aligned_group_sizing.py", "global_reward"), "003": ("aligned_partner_sorting.py", "same_distance"),
        "004": ("aligned_core_shell_assembly.py", "global_reward"), "009": ("aligned_axis_selection.py", "pole_contrast"),
        "014": ("aligned_organizer_election.py", "ring_n0"), "017": ("aligned_spot_spacing.py", "global_reward"),
        "020": ("aligned_positional_domains.py", "correct"),
        "023": ("aligned_scale_invariant_morphogen.py", "global_reward"), "025": ("aligned_stem_proportioning.py", "global_reward"),
        "032": ("aligned_population_control.py", "global_reward"), "101": ("aligned_developmental_zonation.py", "global_reward"),
        "102": ("aligned_protuberance_formation.py", "aspect"), "104": ("aligned_scale_dependent_gradient.py", "global_reward"),
        "105": ("aligned_synchronized_oscillation.py", "global_reward"), "108": ("aligned_traveling_waves.py", "flux_cell0"),
        "110": ("aligned_signal_relay.py", "global_reward"), "123": ("aligned_immune_surveillance.py", "global_reward")}
# The policies these replaced, kept for the record: sorting_contact.py, axis_onset.py, organizer.py, domains.py,
# rod_gradient.py and wave.py, and the guide policies of the other tasks.


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(cases, arm, jobs=4, again=False):
    """The folder with the scores of one policy per task, replayed in the 24 worlds where they are not there yet.

    arm is "neural" for the trained policy or "symbolic" for the published symbolic policy. The saved scores of the
    trained policies were computed on a single thread. With several threads those of axis selection change in the
    seventh digit, because sums are taken in another order.
    """
    settings = dict(os.environ)
    if arm == "neural":
        settings["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    sys.path.insert(0, str(HERE / "pages/tools"))
    import sim
    folders = {case: sim.REPLAYS / case / "scores" for case in cases}

    def score(case):
        if again or not (folders[case] / f"{arm}.csv").is_file():
            subprocess.run([sys.executable, str(HERE / "pages/tools/score.py"), case, "--arm", arm,
                            "--out", str(folders[case])], check=True, env=settings)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(score, cases))
    return folders


def worlds(folder, arm):
    """The scores of one policy: a row for each world, in order."""
    with (folder / f"{arm}.csv").open() as f:
        rows = [{k: int(v) if k == "seed" else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    assert [row["seed"] for row in rows] == list(range(67201, 67225)), "Survey seed mismatch"
    return rows


def options(description, out):
    """The options shared by the programs that measure the survey's worlds."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", help="Names or numbers of the tasks to measure (default: all)")
    parser.add_argument("--jobs", type=int, default=4, help="Processes at a time")
    parser.add_argument("--again", action="store_true", help="Replay worlds that are already in the cache")
    parser.add_argument("--out", type=Path, default=out, help="Folder of the result (default: the published one)")
    return parser


def selected(names, cases):
    """The numbers of the named tasks, or all of them."""
    sys.path.insert(0, str(HERE / "pages/tools"))
    import sim
    chosen = [sim.case_number(name) for name in names] or list(cases)
    if set(chosen) - set(cases):
        raise SystemExit(f"Not measured here: {', '.join(sorted(set(chosen) - set(cases)))}")
    return chosen


def main():
    import numpy as np
    args = options(__doc__, HERE).parse_args()
    records = json.loads((HERE / "refined_replays.json").read_text())
    cases = selected(args.tasks, [case for case in records if case != "102"])
    for case, folder in scores(cases, "symbolic", args.jobs, args.again).items():
        record, (policy, metric) = records[case], LAWS[case]
        assert record["policy"] == policy and record["sha256"] == fingerprint(HERE / "refinements" / policy)
        with np.load(folder / "symbolic-67201.npz") as series:
            hourly = series[metric].tolist()
        assert record["example"]["metric"] == metric and len(hourly) == len(record["example"]["hourly"])
        record["worlds"], record["example"]["hourly"] = worlds(folder, "symbolic"), hourly
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "refined_replays.json").write_text(json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
