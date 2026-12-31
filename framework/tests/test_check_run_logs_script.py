# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path


def _prepare_script_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = tmp_path / "repo"
    (repo_root / "scripts").mkdir(parents=True)
    source_script = Path(__file__).resolve().parents[1] / "scripts" / "check_run_logs.sh"
    target_script = repo_root / "scripts" / "check_run_logs.sh"
    target_script.write_text(source_script.read_text())
    target_script.chmod(target_script.stat().st_mode | stat.S_IXUSR)
    return repo_root, target_script


def _run_probe(script_path: Path, *args: str) -> str:
    result = subprocess.run(
        [str(script_path), *args],
        cwd=script_path.parent.parent,
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, "LC_ALL": "C"},
    )
    return result.stdout


def test_expected_count_reports_all_indices(tmp_path: Path) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20260220_010203004"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    bm0 = repo_root / "multirun" / ts / "0" / "bm_runner.log"
    bm2 = repo_root / "multirun" / ts / "2" / "bm_runner.log"
    bm0.parent.mkdir(parents=True)
    bm2.parent.mkdir(parents=True)
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Submitted job_id=123\n")
    bm0.write_text("ok\n")
    bm2.write_text("ok\n")

    output = _run_probe(script_path, "--expected-count", "3", ts)

    assert f"LOG_OK logs/runner.{ts}.log" in output
    assert f"BM_OK idx=0 path=multirun/{ts}/0/bm_runner.log" in output
    assert f"BM_MISSING idx=1 path=multirun/{ts}/1/bm_runner.log" in output
    assert f"BM_OK idx=2 path=multirun/{ts}/2/bm_runner.log" in output
    assert "BM_INDEX_SUMMARY declared=3 inspected=3 ok=2 missing=1" in output


def test_discovered_indices_mode_uses_existing_numeric_dirs(tmp_path: Path) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20260220_111213014"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    bm1 = repo_root / "multirun" / ts / "1" / "bm_runner.log"
    bm3 = repo_root / "multirun" / ts / "3" / "bm_runner.log"
    extra_dir = repo_root / "multirun" / ts / "metadata"
    bm1.parent.mkdir(parents=True)
    bm3.parent.mkdir(parents=True)
    extra_dir.mkdir(parents=True)
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Submitted job_id=456\n")
    bm1.write_text("ok\n")
    bm3.write_text("ok\n")

    output = _run_probe(script_path, ts)

    assert "INDEX_DIRS_PRESENT 1 3" in output
    assert f"BM_OK idx=1 path=multirun/{ts}/1/bm_runner.log" in output
    assert f"BM_OK idx=3 path=multirun/{ts}/3/bm_runner.log" in output
    assert f"BM_MISSING idx=0 path=multirun/{ts}/0/bm_runner.log" not in output
    assert "BM_INDEX_SUMMARY declared=2 inspected=2 ok=2 missing=0" in output


def test_probe_reports_runner_summary_fields_when_present(tmp_path: Path) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20260220_151617018"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    bm0 = repo_root / "multirun" / ts / "0" / "bm_runner.log"
    summary0 = repo_root / "multirun" / ts / "0" / "runner_summary.json"
    bm0.parent.mkdir(parents=True)
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Submitted job_id=789\n")
    bm0.write_text("ok\n")
    summary0.write_text(
        '{"seed": 233, "run_id": "artifact-0", "artifact_dir": "/tmp/art0", '
        '"wandb_run_dir": "/tmp/wandb/run-abc/files", "wandb_run_id": "run-abc"}'
    )

    output = _run_probe(script_path, "--expected-count", "1", ts)

    assert f"RUN_SUMMARY_OK idx=0 path=multirun/{ts}/0/runner_summary.json" in output
    assert (
        'RUN_SUMMARY idx=0 {"artifact_dir": "/tmp/art0", "run_id": "artifact-0", '
        '"seed": 233, "status": "completed", "wandb_run_dir": "/tmp/wandb/run-abc/files", '
        '"wandb_run_id": "run-abc"}'
    ) in output


def test_summary_only_jsonl_reports_structured_status(tmp_path: Path) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20260220_202122023"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    bm0 = repo_root / "multirun" / ts / "0" / "bm_runner.log"
    summary0 = repo_root / "multirun" / ts / "0" / "runner_summary.json"
    bm0.parent.mkdir(parents=True)
    log_path.parent.mkdir(parents=True)
    log_path.write_text(
        "Submitted job_id=61820000_0 idx=0 path=multirun/20260220_202122023/0/bm_runner.log\n"
    )
    bm0.write_text("ok\n")
    summary0.write_text(
        '{"seed": 233, "run_id": "artifact-0", "artifact_dir": "/tmp/art0", '
        '"wandb_run_dir": "/tmp/wandb/run-abc/files", "wandb_run_id": "run-abc"}'
    )

    output = _run_probe(script_path, "--summary-only", "--format", "jsonl", f"{ts}:2")
    payload = json.loads(output.strip())

    assert payload["ts"] == ts
    assert payload["expected_count"] == 2
    assert payload["log_exists"] is True
    assert payload["discovered_indices"] == [0]
    assert payload["bm_ok_indices"] == [0]
    assert payload["bm_missing_indices"] == [1]
    assert payload["submitted_job_ids"] == [{"idx": 0, "job_id": "61820000_0"}]
    assert payload["run_summaries"] == [
        {
            "artifact_dir": "/tmp/art0",
            "idx": 0,
            "run_id": "artifact-0",
            "seed": 233,
            "status": "completed",
            "wandb_run_dir": "/tmp/wandb/run-abc/files",
            "wandb_run_id": "run-abc",
        }
    ]
    assert payload["status_hint"] == "running"


def test_summary_only_discovers_native_hydra_job_record(tmp_path: Path) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20260810_202122023"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    run_dir = repo_root / "multirun" / ts / "0"
    run_dir.mkdir(parents=True)
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Submitit 'slurm' sweep output dir : multirun\n")
    (run_dir / "bm_runner.log").write_text("worker started\n")
    (run_dir / "runner_job.json").write_text(
        json.dumps(
            {
                "slurm_job_id": "70000001",
                "slurm_array_job_id": "70000000",
                "slurm_array_task_id": "0",
            }
        )
    )

    output = _run_probe(
        script_path, "--summary-only", "--format", "jsonl", f"{ts}:1"
    )
    payload = json.loads(output.strip())

    assert payload["submitted_job_ids"] == [{"idx": 0, "job_id": "70000000_0"}]
    assert payload["status_hint"] == "running"


def test_summary_only_discovers_job_from_pending_submitit_directory(
    tmp_path: Path,
) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20260811_170446686"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    submitit_dir = repo_root / "multirun" / ts / ".submitit" / "415890"
    submitit_dir.mkdir(parents=True)
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Submitit 'slurm' sweep output dir : multirun\n")
    (submitit_dir / "415890_submitted.pkl").write_bytes(b"submitted")

    output = _run_probe(
        script_path, "--summary-only", "--format", "jsonl", f"{ts}:1"
    )
    payload = json.loads(output.strip())

    assert payload["submitted_job_ids"] == [{"idx": 0, "job_id": "415890"}]
    assert payload["discovered_indices"] == []
    assert payload["status_hint"] == "running"

def test_pending_array_ignores_base_directory_without_accepting_partial_members(
    tmp_path: Path,
) -> None:
    repo_root, script_path = _prepare_script_repo(tmp_path)
    ts = "20261105_130406962"
    log_path = repo_root / "logs" / f"runner.{ts}.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("Submitit 'slurm' sweep output dir : multirun\n")
    submitit_root = repo_root / "multirun" / ts / ".submitit"
    base = submitit_root / "6275812"
    base.mkdir(parents=True)
    (base / "6275812_submission.sh").write_text("submission script\n")
    (submitit_root / "6275812_0").mkdir()

    output = _run_probe(script_path, "--summary-only", "--format", "jsonl", f"{ts}:2")
    assert json.loads(output)["submitted_job_ids"] == []

    (submitit_root / "6275812_1").mkdir()
    output = _run_probe(script_path, "--summary-only", "--format", "jsonl", f"{ts}:2")
    payload = json.loads(output)
    assert payload["submitted_job_ids"] == [
        {"idx": 0, "job_id": "6275812_0"},
        {"idx": 1, "job_id": "6275812_1"},
    ]
    assert payload["discovered_indices"] == []
    assert payload["status_hint"] == "running"

    (base / "6275812_submission.sh").unlink()
    base.rmdir()
    member_only = json.loads(
        _run_probe(script_path, "--summary-only", "--format", "jsonl", f"{ts}:2")
    )
    assert member_only["submitted_job_ids"] == payload["submitted_job_ids"]
