# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Check the survey's published rollout identities without running a simulation."""
from pathlib import Path

import pytest


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from paper.supplement_analyses.survey_task_grid import generate
    return generate


def test_reference_keys_from_public_runs(grid, tmp_path, monkeypatch):
    # Exercise Figure 4's lookup, including Signal relay at seed 111. Stop
    # immediately before the public runtime would regenerate the arrays.
    monkeypatch.setattr(grid.store, "rollout", lambda path: path)
    index = grid.store.index()
    assert any(e["task"] == "signal_relay" and e["seed"] == 111 for e in index.values())
    for name, entry in index.items():
        run = grid.store.REPO / "tasks" / entry["task"] / "runs" / entry["run"]
        row = {"survey": name.split("_", 1)[0]}
        path = grid.ensure_rollout(row, run, entry, tmp_path, "auto")
        assert path.name == name


def test_worker_changes_cannot_match_the_archived_identity(grid, tmp_path, monkeypatch):
    worker = tmp_path / "replay_worker.py"
    original = (grid.HERE / worker.name).read_bytes()
    monkeypatch.setattr(grid.store, "HERE", tmp_path)
    worker.write_bytes(original + b"\n")
    identity = next(iter(grid.store.index().values()))["record"]["identity"]
    with pytest.raises(ValueError, match="got 0"):
        grid.store.rollout_key(dict(identity, worker=grid.store.replay_worker_sha256()))

    worker.write_bytes(original.replace(b"# Teloscope", b"# Changed", 1))
    with pytest.raises(ValueError, match="Invalid release header"):
        grid.store.replay_worker_sha256()
