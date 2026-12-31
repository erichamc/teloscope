# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure the example trajectories of the survey: one rollout of each of the three training seeds per task.

Each trajectory in survey_trajectory_grid.json names its trained policy, rollout seed and length. This program
replays the policy (or reads the replay from the cache), computes the observable of metrics.py at every time step,
and reads the cue windows and the times of scheduled population pulses. It replaces the time axis, values and
annotations of each entry, and keeps the identities of the runs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "survey_task_grid")]
import rollout_store as store
from annotations import recorded_cues
from metrics import DEFINITIONS, series
from biomarl.release_runtime import in_runtime

RECORD = HERE / "survey_trajectory_grid.json"
HOURS = {"hour": 1, "minute": 1/60, "second": 1/3600, "day": 24}


def pulse_events(entry, run, experiment, time):
    """Times of the scheduled population pulses, observed in a second replay of the same trajectory."""
    pulses = [(cell["perturbations"].get("transient_population_pulse") or {}).get("enabled")
              for cell in experiment["types"].values()]
    if not any(pulses):
        return []
    with tempfile.TemporaryDirectory() as folder:
        request, arrays, events = (Path(folder) / name for name in ("request.json", "arrays.npz", "events.json"))
        request.write_text(json.dumps(dict(run=str(run), seed=entry["seed"], steps=entry["steps"], output=str(arrays),
                                           events=str(events), replay=str(Path(store.__file__).resolve()))))
        done = in_runtime(run, [HERE / "event_worker.py", request], cwd=folder, capture=True,
                          environment={"JAX_PLATFORMS": "cpu"})
        if done.returncode:
            raise RuntimeError(f"Replay of {entry['task']} failed:\n{(done.stdout + done.stderr)[-4000:]}")
        if store.arrays_sha256(arrays) != entry["arrays_sha256"]:
            raise ValueError(f"The observed replay of {entry['task']} differs from the saved trajectory")
        return [dict(event, time_hours=time[event["frame"]], source="verified pulse scheduler")
                for event in json.loads(events.read_text())]


def measure(record):
    """The record of one trajectory with its measured quantities replaced."""
    name = Path(record["rollout"]).name
    entry = store.index()[name]
    run = store.REPO / "tasks" / entry["task"] / "runs" / entry["run"]
    path = store.rollout(HERE.parents[1] / entry["cache"] / name)
    experiment = json.loads((run / "configs/experiment.json").read_text())
    clock = experiment["time"]
    with np.load(path, allow_pickle=False) as arrays:
        values = series(record["survey"], arrays, experiment)
        time = (np.arange(len(values)) * clock["step_duration"] * HOURS[clock["step_unit"]]).tolist()
        cues = recorded_cues(arrays, experiment, time)
    if np.isinf(values).any() or not np.isfinite(values).any():
        raise ValueError(f"No finite or infinite values: {entry['task']}")
    values = [float(v) if np.isfinite(v) else None for v in values]
    annotations = dict(record["annotations"], cue_intervals=cues, events=pulse_events(entry, run, experiment, time))
    return dict(record, time_hours=time, values=values, annotations=annotations)


def difference(old, new):
    """The largest change of a value between two records of the same trajectory."""
    if old["time_hours"] != new["time_hours"] or [v is None for v in old["values"]] != [v is None for v in new["values"]]:
        return np.inf
    if old["annotations"] != new["annotations"]:
        return np.inf
    return max(abs(a - b) for a, b in zip(old["values"], new["values"]) if a is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for the measurements (default: this one)")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    data = json.loads(RECORD.read_text())
    # Rod growth is not a task of the paper. Its three trajectories stay as recorded and no figure reads them.
    published = [i for i, r in enumerate(data["series"]) if Path(r["rollout"]).name in store.index()]
    changes = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, new in zip(published, pool.map(measure, [data["series"][i] for i in published])):
            changes.append(difference(data["series"][i], new))
            print(f"{DEFINITIONS[new['survey']][0]}, training seed {new['training_seed']}: "
                  f"largest change {changes[-1]:g}", flush=True)
            data["series"][i] = new
    data["metric_definitions"] = {task: dict(label=label, definition=text, reference=reference)
                                  for task, (label, text, reference) in DEFINITIONS.items()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RECORD.name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Measured {len(published)} trajectories. Largest change from the saved record: {max(changes):g}")


if __name__ == "__main__":
    main()
