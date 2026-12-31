# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shlex
import tarfile
from types import SimpleNamespace

import pytest

from scripts.check_run_registry_batch import (
    ProbeSummary,
    append_variant_status_events,
    build_fetch_plan,
    build_terminal_fetch_plan,
    finalize_terminal_fetch_plan,
    load_fetched_active_job_ids,
    refresh_registry_entries,
    refresh_registry_payload_from_fetched,
    run_active_job_probe,
    should_probe_entry,
)


def _terminal_registry_fixture(tmp_path: Path) -> tuple[Path, dict[str, object], Path]:
    task_root = tmp_path / "task"
    (task_root / "data").mkdir(parents=True)
    (task_root / "data" / "manifest.yaml").write_text(
        "schema_version: 1\nassets: {}\n", encoding="utf-8"
    )
    (task_root / "data" / "evidence.yaml").write_text(
        "schema_version: 1\n", encoding="utf-8"
    )
    (task_root / "task.yaml").write_text(
        """schema_version: 1
task:
  id: teloscope.example
  version: 0.1.0
package:
  distribution: teloscope-example
  import_package: teloscope_example
  providers: [teloscope.example]
  hydra_choices: [teloscope/example]
framework:
  distribution: biomarl
  requires: '>=0.5,<0.6'
  capabilities: [reward-provider-api-v1]
data_manifest: data/manifest.yaml
""",
        encoding="utf-8",
    )
    (task_root / "framework.lock.json").write_text("{}\n", encoding="utf-8")
    variant_id = "variant-terminal"
    variant_root = task_root / "variants" / variant_id
    variant_root.mkdir(parents=True)
    for name in (
        "variant.json",
        "readiness.json",
        "launch_request.json",
        "prepared_submission.json",
    ):
        (variant_root / name).write_text("{}\n", encoding="utf-8")
    (variant_root / "events.jsonl").write_text("", encoding="utf-8")
    (variant_root / "resolved_runner.yaml").write_text("run: {}\n", encoding="utf-8")

    remote_task = "/remote/workspace/task"
    remote_output = f"{remote_task}/runs"
    ts = "workspace-submit-20260808"
    registry: dict[str, object] = {
        "schema_version": 1,
        "submission_id": "submit123",
        "workspace": {
            "workspace_id": "workspace-abc123",
            "task_root": remote_task,
            "output_root": remote_output,
            "local_task_root": str(task_root),
        },
        "entries": [
            {
                "variant_id": variant_id,
                "ts": ts,
                "log_path": f"{remote_output}/logs/runner.{ts}.log",
                "expected_run_count": 1,
                "status": "completed",
                "runs": [
                    {
                        "idx": 0,
                        "status": "completed",
                        "job_id": "66970001",
                        "artifact_dir": f"{remote_output}/multirun/{ts}/0/wandb/files/artifacts/run-a",
                    }
                ],
            }
        ],
    }
    registry_path = variant_root / "run_registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    return registry_path, registry, task_root


def test_append_variant_status_events_indexes_transition_by_variant(tmp_path: Path) -> None:
    variant_dir = tmp_path / "variants" / "variant-a"
    variant_dir.mkdir(parents=True)
    previous = {
        "workspace": {"local_task_root": str(tmp_path)},
        "entries": [{"variant_id": "variant-a", "status": "running"}],
    }
    refreshed = {
        "workspace": {"local_task_root": str(tmp_path)},
        "entries": [
            {
                "variant_id": "variant-a",
                "status": "completed",
                "status_reason": "runner_summary_count=1/1",
                "present_index_count": 1,
                "bm_ok_count": 1,
                "expected_run_count": 1,
            }
        ],
    }
    written = append_variant_status_events(
        previous, refreshed, registry_path=variant_dir / "run_registry.json"
    )
    assert written == [variant_dir / "events.jsonl"]
    event = json.loads((variant_dir / "events.jsonl").read_text())
    assert event["before"] == "running"
    assert event["after"] == "completed"


def test_refresh_registry_entries_merges_completed_runs_and_active_jobs() -> None:
    entries = [
        {
            "config_id": "cfg_a",
            "ts": "20260327_010101001",
            "expected_run_count": 2,
            "runs": [{"idx": 0, "status": "unknown"}, {"idx": 1, "status": "unknown"}],
        }
    ]
    summaries = {
        "20260327_010101001": ProbeSummary(
            ts="20260327_010101001",
            expected_count=2,
            log_path="logs/runner.20260327_010101001.log",
            log_exists=True,
            discovered_indices=(0, 1),
            inspected_indices=(0, 1),
            bm_ok_indices=(0, 1),
            bm_missing_indices=(),
            submitted_job_ids={0: "61820000_0", 1: "61820000_1"},
            run_summaries={
                0: {
                    "artifact_dir": "/tmp/art0",
                    "run_id": "artifact-0",
                    "seed": 233,
                    "status": "completed",
                    "wandb_run_dir": "/tmp/wandb/run-abc/files",
                    "wandb_run_id": "run-abc",
                }
            },
            launcher_fatal_lines=(),
            status_hint="running",
        )
    }

    refreshed = refresh_registry_entries(
        entries,
        summaries=summaries,
        active_job_ids={"61820000_1"},
        missing_stall_checks=3,
        probed_at="2026-03-27T10:15:00Z",
    )

    entry = refreshed[0]
    assert entry["status"] == "running"
    assert entry["present_index_count"] == 2
    assert entry["bm_ok_count"] == 2
    assert entry["missing_stall_checks"] == 0
    assert entry["last_probe_at"] == "2026-03-27T10:15:00Z"
    assert entry["job_ids"] == ["61820000_0", "61820000_1"]
    assert entry["runs"] == [
        {
            "artifact_dir": "/tmp/art0",
            "idx": 0,
            "job_id": "61820000_0",
            "run_id": "artifact-0",
            "seed": 233,
            "status": "completed",
            "wandb_run_dir": "/tmp/wandb/run-abc/files",
            "wandb_run_id": "run-abc",
        },
        {
            "idx": 1,
            "job_id": "61820000_1",
            "status": "running",
        },
    ]


def test_refresh_registry_entries_treats_slurm_array_base_id_as_active() -> None:
    entries = [
        {
            "config_id": "cfg_array",
            "ts": "20260327_010101001",
            "expected_run_count": 2,
            "runs": [{"idx": 0, "status": "unknown"}, {"idx": 1, "status": "unknown"}],
        }
    ]
    summaries = {
        "20260327_010101001": ProbeSummary(
            ts="20260327_010101001",
            expected_count=2,
            log_path="logs/runner.20260327_010101001.log",
            log_exists=True,
            discovered_indices=(0, 1),
            inspected_indices=(0, 1),
            bm_ok_indices=(),
            bm_missing_indices=(),
            submitted_job_ids={0: "61820000_0", 1: "61820000_1"},
            run_summaries={},
            launcher_fatal_lines=(),
            status_hint="running",
        )
    }

    refreshed = refresh_registry_entries(
        entries,
        summaries=summaries,
        active_job_ids={"61820000"},
        missing_stall_checks=3,
        probed_at="2026-03-27T10:15:00Z",
    )

    entry = refreshed[0]
    assert entry["status"] == "running"
    assert entry["status_reason"] == "active_jobs_present"
    assert entry["missing_stall_checks"] == 0
    assert [run["status"] for run in entry["runs"]] == ["running", "running"]


def test_expanded_array_probe_keeps_surviving_member_active_after_base_job_exits(tmp_path: Path) -> None:
    # Real failure pattern: concrete job 3379011 remains active as 3379009_0,
    # while concrete job 3379009 (array member _1) has already exited.
    output = "3379009 3379009_0\n3380000 3380000\n"
    commands = []

    def runner(argv, **kwargs):
        commands.append(argv)
        return SimpleNamespace(stdout=output)

    active = run_active_job_probe(host="example", remote_user="user", runner=runner)
    assert shlex.split(commands[0][2]) == ["squeue", "-u", "user", "-h", "-r", "-o", "%F %i"]
    fetched = tmp_path / "active.txt"
    fetched.write_text(output, encoding="utf-8")
    assert load_fetched_active_job_ids({"active_jobs": {"local_path": str(fetched)}}) == active
    assert active == {"3379009_0", "3380000"}
    entry = {"ts": "array-wave", "expected_run_count": 2, "missing_stall_checks": 2,
             "present_index_count": 2,
             "runs": [{"idx": 0, "job_id": "3379009_0", "status": "missing"},
                      {"idx": 1, "job_id": "3379009_1", "status": "failed"}]}
    summary = ProbeSummary(
        ts="array-wave", expected_count=2, log_path="runner.log", log_exists=True,
        discovered_indices=(0, 1), inspected_indices=(0, 1), bm_ok_indices=(),
        bm_missing_indices=(), submitted_job_ids={0: "3379009_0", 1: "3379009_1"},
        run_summaries={}, launcher_fatal_lines=(), status_hint="running",
    )
    refreshed = refresh_registry_entries([entry], summaries={"array-wave": summary},
        active_job_ids=active, missing_stall_checks=3, probed_at="2026-09-23T00:00:00Z")[0]
    assert refreshed["status"] == "running"
    assert refreshed["missing_stall_checks"] == 0
    assert [run["status"] for run in refreshed["runs"]] == ["running", "failed"]
    fetched.write_text("3379009\n", encoding="utf-8")
    assert load_fetched_active_job_ids({"active_jobs": {"local_path": str(fetched)}}) == {"3379009"}


def test_legacy_post_handoff_timeout_is_recovered_as_active_launch() -> None:
    ts = "workspace-submit-20260811_170446686"
    entry = {
        "config_id": "cfg_recover",
        "ts": ts,
        "launch_status": "failed",
        "error": (
            f"runner did not exit within 300s after creating `/remote/{ts}`; "
            "Last log lines: Submitit 'slurm' sweep output dir"
        ),
        "expected_run_count": 1,
        "runs": [{"idx": 0, "status": "unknown"}],
    }
    summary = ProbeSummary(
        ts=ts,
        expected_count=1,
        log_path=f"logs/runner.{ts}.log",
        log_exists=True,
        discovered_indices=(0,),
        inspected_indices=(0,),
        bm_ok_indices=(),
        bm_missing_indices=(),
        submitted_job_ids={0: "415890"},
        run_summaries={},
        launcher_fatal_lines=(),
        status_hint="running",
    )

    assert should_probe_entry(entry) is True
    refreshed = refresh_registry_entries(
        [entry],
        summaries={ts: summary},
        active_job_ids={"415890"},
        missing_stall_checks=3,
        probed_at="2026-08-12T00:00:00Z",
    )[0]

    assert refreshed["launch_status"] == "launched"
    assert refreshed["status"] == "running"
    assert refreshed["runs"][0]["job_id"] == "415890"
    assert refreshed["launch_recovery"]["reason"].startswith("submitit_handoff")
    assert "error" not in refreshed


def test_refresh_registry_entries_marks_failed_and_missing_entries() -> None:
    entries = [
        {
            "config_id": "cfg_failed",
            "ts": "20260327_020202002",
            "expected_run_count": 1,
            "runs": [{"idx": 0, "status": "running"}],
        },
        {
            "config_id": "cfg_missing",
            "ts": "20260327_030303003",
            "expected_run_count": 1,
            "status": "running",
            "present_index_count": 1,
            "missing_stall_checks": 2,
            "runs": [{"idx": 0, "status": "unknown", "job_id": "70000000_0"}],
        },
    ]
    summaries = {
        "20260327_020202002": ProbeSummary(
            ts="20260327_020202002",
            expected_count=1,
            log_path="logs/runner.20260327_020202002.log",
            log_exists=True,
            discovered_indices=(0,),
            inspected_indices=(0,),
            bm_ok_indices=(0,),
            bm_missing_indices=(),
            submitted_job_ids={0: "61900000_0"},
            run_summaries={},
            launcher_fatal_lines=("Traceback (most recent call last):",),
            status_hint="failed",
        ),
        "20260327_030303003": ProbeSummary(
            ts="20260327_030303003",
            expected_count=1,
            log_path="logs/runner.20260327_030303003.log",
            log_exists=True,
            discovered_indices=(),
            inspected_indices=(0,),
            bm_ok_indices=(),
            bm_missing_indices=(0,),
            submitted_job_ids={0: "70000000_0"},
            run_summaries={},
            launcher_fatal_lines=(),
            status_hint="running",
        ),
    }

    refreshed = refresh_registry_entries(
        entries,
        summaries=summaries,
        active_job_ids=set(),
        missing_stall_checks=3,
        probed_at="2026-03-27T10:20:00Z",
    )

    failed_entry, missing_entry = refreshed
    assert failed_entry["status"] == "failed"
    assert failed_entry["missing_stall_checks"] == 0
    assert failed_entry["runs"] == [{"idx": 0, "job_id": "61900000_0", "status": "failed"}]

    assert missing_entry["status"] == "missing"
    assert missing_entry["status_reason"] == "stall_checks=3"
    assert missing_entry["missing_stall_checks"] == 3
    assert missing_entry["runs"] == [{"idx": 0, "job_id": "70000000_0", "status": "missing"}]


def test_build_fetch_plan_emits_approved_top_level_ssh_and_scp_commands(tmp_path: Path) -> None:
    registry_path = tmp_path / "wave_registry.json"
    entries = [
        {"ts": "20260327_010101001", "expected_run_count": 2, "runs": []},
        {"ts": "20260327_020202002", "expected_run_count": 1, "runs": []},
    ]

    plan = build_fetch_plan(
        registry_path=registry_path,
        entries=entries,
        host="researcher@login.example.edu",
        remote_repo="/cluster/projects/example/researcher/src/biomarl",
        remote_user="researcher",
        fetched_dir=tmp_path / "fetched",
        chunk_size=1,
    )

    assert plan["active_jobs"]["remote_path"].startswith("/home/researcher/tmp/biomarl_hpc_launch/")
    assert plan["chunks"][0]["local_path"].endswith("wave_registry.probe.001.jsonl")
    assert plan["commands"][0] == (
        "ssh researcher@login.example.edu "
        "'mkdir -p /home/researcher/tmp/biomarl_hpc_launch'"
    )
    program, probe, destination = shlex.split(plan["commands"][1])
    assert program == "scp"
    assert Path(probe) == Path(__file__).resolve().parents[1] / "scripts/check_run_logs.sh"
    assert destination.startswith("researcher@login.example.edu:/home/researcher/tmp/biomarl_hpc_launch/")
    assert plan["commands"][2].startswith(
        "ssh researcher@login.example.edu "
        "'bash /home/researcher/tmp/biomarl_hpc_launch/"
    )
    assert (
        "--summary-only --format jsonl 20260327_010101001:2 > "
        in plan["commands"][2]
    )
    assert plan["commands"][3].startswith(
        "scp researcher@login.example.edu:/home/researcher/tmp/biomarl_hpc_launch/"
    )
    capture = shlex.split(plan["commands"][-2])
    assert capture[:2] == ["ssh", "researcher@login.example.edu"]
    assert shlex.split(capture[2])[:8] == ["squeue", "-u", "researcher", "-h", "-r", "-o", "%F %i", ">"]
    assert plan["commands"][-1].startswith(
        "scp researcher@login.example.edu:/home/researcher/tmp/biomarl_hpc_launch/"
    )


def test_workspace_fetch_plan_probes_task_output_and_namespaces_staging(tmp_path: Path) -> None:
    plan = build_fetch_plan(
        registry_path=tmp_path / "run_registry.json",
        entries=[{"ts": "workspace-submit-20260807", "expected_run_count": 1, "runs": []}],
        host="researcher@login.example.edu",
        remote_repo="/remote/workspace/biomarl",
        remote_user="researcher",
        fetched_dir=tmp_path / "fetched",
        chunk_size=10,
        remote_output_root="/remote/workspace/task/runs",
        transport_id="workspace.submit123",
    )

    assert "--output-root /remote/workspace/task/runs" in plan["commands"][2]
    assert "/workspace.submit123.run_registry.probe.001.jsonl" in plan["commands"][2]
    assert plan["remote_output_root"] == "/remote/workspace/task/runs"


def test_multi_workspace_fetch_plan_probes_each_entry_output_root(tmp_path: Path) -> None:
    plan = build_fetch_plan(
        registry_path=tmp_path / "run_registry.json",
        entries=[
            {
                "config_id": "survey17",
                "workspace_id": "workspace-17",
                "ts": "survey17-ts",
                "expected_run_count": 1,
                "runs": [],
            },
            {
                "config_id": "survey18",
                "workspace_id": "workspace-18",
                "ts": "survey18-ts",
                "expected_run_count": 1,
                "runs": [],
            },
        ],
        host="researcher@login.example.edu",
        remote_repo="/remote/biomarl",
        remote_user="researcher",
        fetched_dir=tmp_path / "fetched",
        chunk_size=10,
        remote_output_roots_by_workspace={
            "workspace-17": "/remote/survey17/runs",
            "workspace-18": "/remote/survey18/runs",
        },
    )

    probe_commands = plan["commands"][2:6:2]
    assert "--output-root /remote/survey17/runs" in probe_commands[0]
    assert "survey17-ts:1" in probe_commands[0]
    assert "survey18-ts:1" not in probe_commands[0]
    assert "--output-root /remote/survey18/runs" in probe_commands[1]
    assert "survey18-ts:1" in probe_commands[1]
    assert plan["remote_output_roots_by_workspace"] == {
        "workspace-17": "/remote/survey17/runs",
        "workspace-18": "/remote/survey18/runs",
    }


def test_refresh_registry_payload_from_fetched_uses_local_probe_files(tmp_path: Path) -> None:
    registry = {
        "entries": [
            {
                "config_id": "cfg_a",
                "ts": "20260327_010101001",
                "expected_run_count": 2,
                "runs": [{"idx": 0, "status": "unknown"}, {"idx": 1, "status": "unknown"}],
            }
        ]
    }
    chunk_path = tmp_path / "fetched" / "wave_registry.probe.001.jsonl"
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts": "20260327_010101001",
        "expected_count": 2,
        "log_path": "logs/runner.20260327_010101001.log",
        "log_exists": True,
        "discovered_indices": [0, 1],
        "inspected_indices": [0, 1],
        "bm_ok_indices": [0, 1],
        "bm_missing_indices": [],
        "submitted_job_ids": [{"idx": 0, "job_id": "61820000_0"}, {"idx": 1, "job_id": "61820000_1"}],
        "run_summaries": [
            {
                "idx": 0,
                "status": "completed",
                "artifact_dir": "/tmp/art0",
                "run_id": "cfg_a_seed10",
                "seed": 10,
                "wandb_run_dir": "/tmp/wandb/run-a/files",
                "wandb_run_id": "run-a",
            },
            {
                "idx": 1,
                "status": "completed",
                "artifact_dir": "/tmp/art1",
                "run_id": "cfg_a_seed11",
                "seed": 11,
                "wandb_run_dir": "/tmp/wandb/run-b/files",
                "wandb_run_id": "run-b",
            },
        ],
        "launcher_fatal_lines": [],
        "status_hint": "completed",
    }
    chunk_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    active_jobs_path = tmp_path / "fetched" / "wave_registry.active_job_ids.txt"
    active_jobs_path.write_text("", encoding="utf-8")

    plan = {
        "chunks": [{"local_path": str(chunk_path)}],
        "active_jobs": {"local_path": str(active_jobs_path)},
    }
    refreshed = refresh_registry_payload_from_fetched(
        registry,
        plan=plan,
        missing_stall_checks=3,
        probed_at="2026-03-27T12:00:00Z",
    )

    entry = refreshed["entries"][0]
    assert entry["status"] == "completed"
    assert entry["status_reason"] == "runner_summary_count=2/2"
    assert entry["last_probe_at"] == "2026-03-27T12:00:00Z"
    assert entry["job_ids"] == ["61820000_0", "61820000_1"]
    assert [run["status"] for run in entry["runs"]] == ["completed", "completed"]


def test_terminal_fetch_plan_bundles_completed_evidence_in_two_commands(
    tmp_path: Path,
) -> None:
    registry_path, registry, _task_root = _terminal_registry_fixture(tmp_path)
    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    assert len(plan["commands"]) == 2
    assert plan["remote_stage_dir"].startswith(
        "/remote/workspace/task/runs/.terminal-fetch/"
    )
    assert "/home/" not in plan["commands"][0]
    assert "tar -czf" in plan["commands"][0]
    assert "sacct -j 66970001" in plan["commands"][0]
    assert plan["commands"][1].startswith("scp configured@login.example:")
    assert ".terminal.tar.gz" in plan["commands"][1]
    assert ".terminal.tar.gz.sha256" in plan["commands"][1]
    assert ".sacct.txt" in plan["commands"][1]

    source_paths = set(plan["entries"][0]["remote_members"])
    assert "task.yaml" in source_paths
    assert "framework.lock.json" in source_paths
    assert "data/manifest.yaml" in source_paths
    assert "variants/variant-terminal/resolved_runner.yaml" in source_paths
    assert not any(source.endswith("runner_job.json") for source in source_paths)
    assert not any("launch_request" in source for source in source_paths)
    assert not any("evidence.yaml" in source for source in source_paths)


def test_terminal_fetch_plan_allows_dev_task_without_framework_lock(
    tmp_path: Path,
) -> None:
    registry_path, registry, task_root = _terminal_registry_fixture(tmp_path)
    (task_root / "framework.lock.json").unlink()

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    source_paths = set(plan["entries"][0]["remote_members"])
    assert "task.yaml" in source_paths
    assert "framework.lock.json" not in source_paths
    assert "data/manifest.yaml" in source_paths
    assert "variants/variant-terminal/resolved_runner.yaml" in source_paths


def test_terminal_fetch_plan_finds_deployment_launch_request(tmp_path: Path) -> None:
    registry_path, registry, task_root = _terminal_registry_fixture(tmp_path)
    variant_root = task_root / "variants" / "variant-terminal"
    deployment_root = variant_root / "deployments" / "hpc-workspace-abc123"
    deployment_root.mkdir(parents=True)
    launch_request = variant_root / "launch_request.json"
    payload = json.loads(launch_request.read_text(encoding="utf-8"))
    payload["workspace"] = {"workspace_id": "workspace-abc123"}
    deployment_request = deployment_root / "launch_request.json"
    deployment_request.write_text(json.dumps(payload), encoding="utf-8")
    launch_request.unlink()

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    launch_sources = [
        source
        for source in plan["entries"][0]["local_sources"]
        if source["destination"].endswith("/launch_request.json")
    ]
    assert launch_sources == [
        {
            "source": str(deployment_request.resolve()),
            "destination": "local/variants/variant-terminal/launch_request.json",
            "required": True,
        }
    ]


def test_terminal_fetch_plan_supports_multi_workspace_wave(tmp_path: Path) -> None:
    registry_path, first_registry, _first_task = _terminal_registry_fixture(
        tmp_path / "first"
    )
    _second_registry_path, second_registry, second_task = _terminal_registry_fixture(
        tmp_path / "second"
    )
    second_variant = "variant-terminal-b"
    (second_task / "variants" / "variant-terminal").rename(
        second_task / "variants" / second_variant
    )

    first_workspace = dict(first_registry["workspace"])
    first_workspace["workspace_id"] = "workspace-a"
    second_workspace = dict(second_registry["workspace"])
    second_workspace.update(
        {
            "workspace_id": "workspace-b",
            "task_root": "/remote/workspace-b/task",
            "output_root": "/remote/workspace-b/output",
        }
    )
    first_entry = dict(first_registry["entries"][0])
    first_entry["workspace_id"] = "workspace-a"
    second_entry = dict(second_registry["entries"][0])
    second_entry.update(
        {
            "variant_id": second_variant,
            "workspace_id": "workspace-b",
            "ts": "workspace-b-submit",
            "log_path": "/remote/workspace-b/output/logs/runner.workspace-b-submit.log",
        }
    )
    second_entry["runs"] = [
        {
            "idx": 0,
            "status": "completed",
            "job_id": "66970002",
            "artifact_dir": (
                "/remote/workspace-b/output/multirun/workspace-b-submit/0/"
                "wandb/files/artifacts/run-b"
            ),
        }
    ]
    registry = {
        "schema_version": 1,
        "submission_id": "wave-submit",
        "workspace": None,
        "workspaces": [first_workspace, second_workspace],
        "entries": [first_entry, second_entry],
    }

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    assert len(plan["commands"]) == 2
    assert plan["remote_task_root"] is None
    assert plan["remote_output_root"] is None
    assert set(plan["remote_stage_dirs"]) == {"workspace-a", "workspace-b"}
    assert "/remote/workspace/task/runs/.terminal-fetch/" in plan["commands"][0]
    assert "/remote/workspace-b/output/.terminal-fetch/" in plan["commands"][0]
    assert "sacct -j 66970001,66970002" in plan["commands"][0]
    assert [entry["remote_destination"] for entry in plan["entries"]] == [
        "workspaces/workspace-a",
        "workspaces/workspace-b",
    ]


def test_terminal_fetch_includes_native_hydra_job_record_when_discovered(
    tmp_path: Path,
) -> None:
    registry_path, registry, _task_root = _terminal_registry_fixture(tmp_path)
    registry["entries"][0]["runs"][0]["hydra_job_num"] = 0

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    assert any(
        source.endswith("runner_job.json")
        for source in plan["entries"][0]["remote_members"]
    )


def test_terminal_fetch_plan_rejects_artifact_outside_output_root(tmp_path: Path) -> None:
    registry_path, registry, _task_root = _terminal_registry_fixture(tmp_path)
    registry["entries"][0]["runs"][0]["artifact_dir"] = "/shared/other/artifact"
    with pytest.raises(ValueError, match="artifact idx=0 escapes the output root"):
        build_terminal_fetch_plan(
            registry_path=registry_path,
            registry=registry,
            host="configured@login.example",
            fetched_dir=tmp_path / "fetched",
        )


def test_terminal_fetch_plan_supports_disjoint_task_and_output_roots(
    tmp_path: Path,
) -> None:
    registry_path, registry, _task_root = _terminal_registry_fixture(tmp_path)
    output_root = "/remote/outputs/variant-terminal"
    registry["workspace"]["output_root"] = output_root
    entry = registry["entries"][0]
    entry["log_path"] = f"{output_root}/logs/runner.disjoint.log"
    entry["runs"][0]["artifact_dir"] = (
        f"{output_root}/multirun/{entry['ts']}/0/artifacts/run-a"
    )

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    command = plan["commands"][0]
    assert "-C /remote/workspace/task" in command
    assert f"-C {output_root}" in command
    assert "logs/runner.disjoint.log" in plan["entries"][0]["remote_members"]
    assert plan["entries"][0]["runs"][0]["remote_artifact"].startswith(
        "multirun/"
    )


def test_terminal_fetch_plan_namespaces_multiple_variants(tmp_path: Path) -> None:
    registry_path, registry, task_root = _terminal_registry_fixture(tmp_path)
    second_variant = "variant-terminal-b"
    second_root = task_root / "variants" / second_variant
    second_root.mkdir(parents=True)
    for name in (
        "variant.json",
        "readiness.json",
        "launch_request.json",
        "prepared_submission.json",
        "resolved_runner.yaml",
    ):
        (second_root / name).write_text("{}\n", encoding="utf-8")
    first = registry["entries"][0]
    second = json.loads(json.dumps(first))
    second["variant_id"] = second_variant
    second["ts"] = "workspace-submit-20260808-b"
    second["log_path"] = "/remote/workspace/task/runs/logs/runner.b.log"
    second["runs"][0]["job_id"] = "66970002"
    second["runs"][0]["artifact_dir"] = (
        "/remote/workspace/task/runs/multirun/workspace-submit-20260808-b/0/artifact"
    )
    registry["entries"].append(second)

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    destinations = {
        source["destination"]
        for entry in plan["entries"]
        for source in entry["local_sources"]
    }
    assert "local/variants/variant-terminal/variant.json" in destinations
    assert "local/variants/variant-terminal-b/variant.json" in destinations
    assert plan["scheduler"]["job_ids"] == ["66970001", "66970002"]


def test_terminal_fetch_plan_skips_noncompleted_entries(tmp_path: Path) -> None:
    registry_path, registry, _task_root = _terminal_registry_fixture(tmp_path)
    running = json.loads(json.dumps(registry["entries"][0]))
    running["variant_id"] = "variant-running"
    running["status"] = "running"
    running["runs"][0]["status"] = "running"
    registry["entries"].append(running)

    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=tmp_path / "fetched",
    )

    assert [entry["variant_id"] for entry in plan["entries"]] == [
        "variant-terminal"
    ]
    assert plan["scheduler"]["job_ids"] == ["66970001"]


def test_finalize_terminal_fetch_verifies_extracts_and_indexes_evidence(
    tmp_path: Path,
) -> None:
    registry_path, registry, _task_root = _terminal_registry_fixture(tmp_path)
    fetched_dir = tmp_path / "fetched"
    plan = build_terminal_fetch_plan(
        registry_path=registry_path,
        registry=registry,
        host="configured@login.example",
        fetched_dir=fetched_dir,
    )
    entry = plan["entries"][0]
    remote_tree = tmp_path / "remote-tree"
    directory_members = {
        entry["runs"][0]["remote_artifact"],
        entry["runs"][0]["remote_run_root"] + "/.hydra",
    }
    for source_name in entry["remote_members"]:
        source_path = remote_tree / source_name
        if source_name in directory_members:
            source_path.mkdir(parents=True, exist_ok=True)
            (source_path / "payload.txt").write_text(
                f"remote:{source_name}\n", encoding="utf-8"
            )
        else:
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_text(f"remote:{source_name}\n", encoding="utf-8")

    archive = Path(entry["local_archive"])
    archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "w:gz") as handle:
        seen: set[str] = set()
        for source_name in entry["remote_members"]:
            if source_name in seen:
                continue
            seen.add(source_name)
            handle.add(remote_tree / source_name, arcname=source_name)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    Path(entry["local_sha256"]).write_text(
        f"{digest}  {entry['remote_archive']}\n", encoding="utf-8"
    )
    scheduler_path = Path(plan["scheduler"]["local_path"])
    scheduler_path.write_text(
        "JobIDRaw|State|ExitCode\n66970001|COMPLETED|0:0\n", encoding="utf-8"
    )

    manifest = finalize_terminal_fetch_plan(plan=plan)

    assert manifest["file_count"] > 0
    assert manifest["total_bytes"] > 0
    remote_root = fetched_dir / "remote"
    remote_run = remote_root / entry["runs"][0]["remote_run_root"]
    remote_artifact = remote_root / entry["runs"][0]["remote_artifact"]
    assert (remote_root / entry["remote_members"][0]).is_file()
    assert (remote_run / "bm_runner.log").is_file()
    assert (remote_run / "runner_summary.json").is_file()
    assert (remote_run / ".hydra" / "payload.txt").is_file()
    assert (remote_artifact / "payload.txt").is_file()
    assert (fetched_dir / "local" / "variants" / "variant-terminal" / "variant.json").is_file()
    assert (fetched_dir / "local" / "data" / "evidence.yaml").is_file()
    assert (fetched_dir / "scheduler" / "sacct.txt").is_file()
    assert (fetched_dir / "terminal_fetch_manifest.json").is_file()
    assert not archive.exists()
    assert not Path(entry["local_sha256"]).exists()

    refreshed = json.loads(registry_path.read_text(encoding="utf-8"))
    refreshed_entry = refreshed["entries"][0]
    assert refreshed_entry["terminal_evidence_dir"] == str(fetched_dir.resolve())
    assert refreshed_entry["runs"][0]["fetched_artifact_dir"] == str(remote_artifact)


def test_terminal_fetch_explicit_subset_preserves_original_indices():
    from scripts.check_run_registry_batch import _completed_entry_runs
    runs = [dict(idx=i, status='completed', artifact_dir=f'/artifact/{i}', job_id=f'100_{i}') for i in [2, 0]]
    entry = dict(expected_run_count=3, terminal_run_indices=[2, 0], runs=runs)
    selected = _completed_entry_runs(entry)
    assert [(r['idx'], r['artifact_dir'], r['job_id']) for r in selected] == [(0, '/artifact/0', '100_0'), (2, '/artifact/2', '100_2')]
    assert [r['idx'] for r in entry['runs']] == [2, 0]
    del entry['terminal_run_indices']
    with pytest.raises(ValueError, match='complete run records'):
        _completed_entry_runs(entry)


@pytest.mark.parametrize('indices', [[], [0, 0], [-1], [3], [True], ['0'], '0,2', [0, []]])
def test_terminal_fetch_rejects_invalid_subset(indices):
    from scripts.check_run_registry_batch import _completed_entry_runs
    with pytest.raises(ValueError, match='terminal_run_indices'):
        _completed_entry_runs(dict(expected_run_count=3, terminal_run_indices=indices, runs=[]))


def test_terminal_fetch_subset_rejects_wrong_member_and_unfinished_run():
    from scripts.check_run_registry_batch import _completed_entry_runs
    entry = dict(expected_run_count=3, terminal_run_indices=[2], runs=[dict(idx=0, status='completed', artifact_dir='/a', job_id='1')])
    with pytest.raises(ValueError, match='run indices'):
        _completed_entry_runs(entry)
    entry['runs'][0].update(idx=2, status='running')
    with pytest.raises(ValueError, match='completed runs only'):
        _completed_entry_runs(entry)
