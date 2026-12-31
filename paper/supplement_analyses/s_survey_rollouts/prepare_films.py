# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Prepare native rollout seeds 0–2 for the trained checkpoints pictured in Figure 4A."""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import argparse
import fcntl
import os
import subprocess

HERE = Path(__file__).resolve().parent
GRID = HERE.parent / "survey_task_grid"
SEEDS = (0, 1, 2)

# Use the grid's identical cache keys, artifact fingerprints, and verified worker.
_grid_spec = spec_from_file_location("manuscript_survey_grid", GRID / "generate.py")
grid = module_from_spec(_grid_spec)
_grid_spec.loader.exec_module(grid)


def selected_panels():
    import sys
    sys.path.insert(0, str(GRID))
    from generate_time_layouts import progression_source
    from sys import path
    path.insert(0, str(GRID.parent / "survey_mechanisms"))
    from atlas import ENDPOINTS
    source = progression_source(grid.read_json(GRID / "survey_task_grid_centered.json"))
    panels = [p for p in source["panels"] if p["survey"] in ENDPOINTS]
    assert len(panels) == len(ENDPOINTS) == len({p["survey"] for p in panels})
    return panels


@cache
def artifact_files(artifact):
    return grid.artifact_identity(artifact)


def get_rollout(panel, seed):
    """Return a verified raw rollout path and its grid-format provenance dictionary."""
    if seed not in SEEDS:
        raise ValueError(f"Expected one of the three prespecified rollout seeds {SEEDS}")
    case = panel["survey"]
    original = panel["rollout_provenance"]
    artifact = grid.store.run_folder(panel["selection"]["local_artifact"])
    identity = dict(original["identity"], seed=seed)
    if artifact_files(artifact) != identity["files"] or grid.store.replay_worker_sha256() != identity["worker"]:
        raise ValueError(f"Checkpoint or replay implementation differs from Figure 4A for {grid.task_label(case)}")
    if original["steps"] != identity["steps"] or original["reset_frame"] != 0:
        raise ValueError(f"Inconsistent Figure 4A time basis for {grid.task_label(case)}")
    identity.pop("artifact", None)
    key = grid.store.rollout_key(identity)
    name = f"{case}_{key}.npz"
    entry = grid.store.index()[name]
    path = grid.store.rollout(GRID.parents[1] / entry["cache"] / name)
    if grid.store.rollout_sha256(path) != entry["npz_sha256"]:
        raise ValueError(f"Rollout does not match published record: {name}")
    return path, checked_record(path, identity)


def checked_record(path, identity):
    record = grid.read_json(path.with_suffix(".json"))
    if (record["identity"] != identity or record["seed"] != identity["seed"]
            or record["steps"] != identity["steps"] or record["frame_count"] != identity["steps"] + 1
            or record["reset_frame"] != 0 or record["arrays_sha256"] != grid.store.index()[path.name]["arrays_sha256"]):
        raise ValueError(f"Inconsistent rollout provenance: {path}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()

    def prepare(pair):
        panel, seed = pair
        path, _ = get_rollout(panel, seed)
        print(f"{grid.task_label(panel['survey'])} rollout seed {seed}: {path.name}", flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(prepare, ((p, s) for p in selected_panels() for s in SEEDS)))


if __name__ == "__main__":
    main()
