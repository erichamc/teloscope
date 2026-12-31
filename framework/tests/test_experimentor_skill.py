# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / ".agents"
    / "skills"
    / "experimentor"
    / "scripts"
    / "scaffold_experiment_notebook.py"
)


def _load_module():
    spec = importlib.util.spec_from_file_location("scaffold_experiment_notebook", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scaffolder_writes_and_appends_inside_task_history(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_module()
    task_root = tmp_path / "task"

    first_args = [
        str(SCRIPT_PATH),
        "--task-root",
        str(task_root),
        "--task-spec",
        "Test task",
        "--session-summary",
        "First wave",
    ]
    monkeypatch.setattr(sys, "argv", first_args)
    module.main()

    second_args = [
        str(SCRIPT_PATH),
        "--task-root",
        str(task_root),
        "--task-spec",
        "Test task",
        "--session-summary",
        "Second wave",
    ]
    monkeypatch.setattr(sys, "argv", second_args)
    module.main()

    history = task_root / "history"
    index = history / "experiment_notebook.md"
    dated = sorted(history.glob("[0-9]*_experiment_notebook.md"))

    assert index.is_file()
    assert len(dated) == 2
    index_text = index.read_text(encoding="utf-8")
    assert "First wave" in index_text
    assert "Second wave" in index_text
    assert all(path.parent == history for path in dated)
    assert all(
        "<!-- biomarl:variants:start -->" in path.read_text(encoding="utf-8")
        and "<!-- biomarl:variants:end -->" in path.read_text(encoding="utf-8")
        and "| Variant | Parent | Scientific Delta |" in path.read_text(
            encoding="utf-8"
        )
        for path in dated
    )
    assert not (
        Path(__file__).resolve().parents[1] / "scripts" / "experiments" / task_root.name
    ).exists()


def test_skill_defaults_variants_to_dev_without_implicit_ceremony() -> None:
    skill = SCRIPT_PATH.parents[1] / "SKILL.md"
    text = skill.read_text(encoding="utf-8")

    assert "Default to `dev`" in text
    assert "ordinary variant request must not invoke" in text
    assert "requests the corresponding result" in text
    assert "Canonicalization attaches to the same dev variant" in text
    assert "four visible transport" in text


def test_review_and_task_design_skills_have_explicit_trigger_boundaries() -> None:
    skills_root = SCRIPT_PATH.parents[2]
    expected = {
        "task-config": "only for a new task baseline or a major redesign",
        "experiment-plausibility": "Run this skill only when the user explicitly requests",
        "task-evaluator": "This is an opt-in advisory review",
        "biomarl-run-assessor": "Run only for an explicit assessment request",
        "hpc-launcher": "Default to one-shot `dev` deployment",
    }
    for skill_name, contract in expected.items():
        text = (skills_root / skill_name / "SKILL.md").read_text(encoding="utf-8")
        assert contract in text


def test_scaffolder_rejects_task_root_inside_biomarl(
    monkeypatch,
) -> None:
    module = _load_module()
    repository_root = SCRIPT_PATH.parents[4]
    args = [
        str(SCRIPT_PATH),
        "--task-root",
        str(repository_root / "experiments" / "misplaced-task"),
        "--task-spec",
        "Test task",
    ]
    monkeypatch.setattr(sys, "argv", args)

    with pytest.raises(ValueError, match="must not be inside the BioMARL checkout"):
        module.main()
