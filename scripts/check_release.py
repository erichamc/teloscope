# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Check the published run inventory, capsule locks, packaged weights and replay compatibility."""
from collections import defaultdict
import hashlib
import json
import os
import re
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def verify_files(folder, hashes):
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"File digest mismatch in {folder}: {name}")


def load_group(paths):
    from biomarl.utils.io import load_training_artifact
    options = {} if os.environ["BIOMARL_RELEASE_STRICT"] == "1" else {"allow_framework_mismatch": True}
    for path in paths:
        artifact = load_training_artifact(Path(path), load_params=True, load_train_state=False,
                                          compatibility_level="replay", **options)
        artifact.compatibility.require("replay")


def main():
    from biomarl.release_runtime import in_runtime, runtime
    from biomarl.workspace import (load_framework_lock, runtime_source_digest, validate_task_capsule,
                                   validate_task_framework_separation)
    framework = ROOT / "framework"
    source = runtime_source_digest(framework)
    inventory = json.loads((ROOT / "runtimes/inventory.json").read_text())
    tasks = sorted(p.parent for p in (ROOT / "tasks").glob("*/task.yaml"))
    if [task.name for task in tasks] != sorted(inventory):
        raise ValueError("Task inventory changed")
    groups = defaultdict(list)
    registered = set()
    for task in tasks:
        validate_task_framework_separation(task_root=task, framework_root=framework)
        validation = validate_task_capsule(task)
        if validation["task_id"] != f"teloscope.{task.name}":
            raise ValueError(f"Task identity differs from its directory in {task}")
        lock = load_framework_lock(task / "framework.lock.json", task_root=task)
        if lock.runtime_source_digest != source or any((lock.repository, lock.base_commit, lock.head_commit,
                                                         lock.diff_digest, lock.patch)):
            raise ValueError(f"Stale or nonportable lock in {task}")
        runs = sorted(p.parent for p in task.glob("runs/*/run.yaml"))
        if [run.name for run in runs] != sorted(inventory[task.name]):
            raise ValueError(f"Run inventory changed in {task}")
        for run in runs:
            key = run.relative_to(ROOT).as_posix()
            record = yaml.safe_load((run / "run.yaml").read_text())
            if task.name not in {"population_size", "population_ratio"}:
                slug = re.sub(r"[^a-z]+", "_", record["paper_name"].lower())
                if slug != task.name:
                    raise ValueError(f"Task name differs from its figure label in {run}")
            verify_files(run, inventory[task.name][run.name])
            verify_files(run / "params", record["weights_sha256"])
            verify_files(run / "mechanism", {name: item["sha256"]
                                              for name, item in record["mechanism"].items()})
            provenance = json.loads((run / "metadata.json").read_text()).get("provenance") or {}
            fw = provenance.get("framework") or {}
            expected = dict(framework_source_digest=fw.get("runtime_source_digest"),
                            package_digest=fw.get("package_digest"),
                            task_source_digest=(provenance.get("task") or {}).get("source_digest"))
            if record["training_identity"] != expected:
                raise ValueError(f"Training identity changed for {key}")
            package, code, named = runtime(run)
            if named:
                registered.add(key)
            groups[package, code].append(run)
    if registered != set(json.loads((ROOT / "runtimes/index.json").read_text())):
        raise ValueError("Unreferenced runtime registrations")
    for runs in groups.values():
        in_runtime(runs[0], [__file__, "--load", *runs]).check_returncode()
        print(f"Loaded {len(runs)} runs for {runs[0].parents[1].name}", flush=True)
    count = sum(map(len, groups.values()))
    print(f"Validated {len(tasks)} tasks and loaded {count} runs, {len(registered)} with archived packages.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--load"]:
        load_group(sys.argv[2:])
    else:
        main()
