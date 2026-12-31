#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Refresh a run registry by batching remote status probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from biomarl.utils.hpc import load_hpc_config
from biomarl.workspace import load_task_manifest


TERMINAL_STATUSES = {"completed", "failed", "missing"}


@dataclass(frozen=True)
class ProbeSummary:
    ts: str
    expected_count: int
    log_path: str
    log_exists: bool
    discovered_indices: tuple[int, ...]
    inspected_indices: tuple[int, ...]
    bm_ok_indices: tuple[int, ...]
    bm_missing_indices: tuple[int, ...]
    submitted_job_ids: dict[int, str]
    run_summaries: dict[int, dict[str, Any]]
    launcher_fatal_lines: tuple[str, ...]
    status_hint: str

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "ProbeSummary":
        job_ids: dict[int, str] = {}
        for item in payload.get("submitted_job_ids", []):
            if not isinstance(item, Mapping):
                continue
            idx = item.get("idx")
            job_id = str(item.get("job_id", "")).strip()
            if isinstance(idx, int) and job_id:
                job_ids[idx] = job_id

        run_summaries: dict[int, dict[str, Any]] = {}
        for item in payload.get("run_summaries", []):
            if not isinstance(item, Mapping):
                continue
            idx = item.get("idx")
            if not isinstance(idx, int):
                continue
            run_summaries[idx] = dict(item)

        return cls(
            ts=str(payload.get("ts", "")).strip(),
            expected_count=int(payload.get("expected_count", 0)),
            log_path=str(payload.get("log_path", "")).strip(),
            log_exists=bool(payload.get("log_exists", False)),
            discovered_indices=tuple(int(idx) for idx in payload.get("discovered_indices", [])),
            inspected_indices=tuple(int(idx) for idx in payload.get("inspected_indices", [])),
            bm_ok_indices=tuple(int(idx) for idx in payload.get("bm_ok_indices", [])),
            bm_missing_indices=tuple(int(idx) for idx in payload.get("bm_missing_indices", [])),
            submitted_job_ids=job_ids,
            run_summaries=run_summaries,
            launcher_fatal_lines=tuple(str(line) for line in payload.get("launcher_fatal_lines", [])),
            status_hint=str(payload.get("status_hint", "unknown")).strip() or "unknown",
        )


def parse_probe_summary_lines(text: str) -> dict[str, ProbeSummary]:
    summaries: dict[str, ProbeSummary] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        summary = ProbeSummary.from_payload(payload)
        if summary.ts:
            summaries[summary.ts] = summary
    return summaries


def _remote_user_from_host(host: str) -> str | None:
    if "@" not in host:
        return None
    user, _ = host.split("@", 1)
    user = user.strip()
    return user or None


def _approval_safe_remote_path(path: str, *, host: str) -> str:
    value = path.strip()
    if not value.startswith("~"):
        return value
    user = _remote_user_from_host(host)
    if not user:
        return value
    if value == "~":
        return f"/home/{user}"
    if value.startswith("~/"):
        suffix = value[2:]
        return f"/home/{user}/{suffix}" if suffix else f"/home/{user}"
    return value


def _remote_probe_stage_dir(*, host: str) -> str:
    user = _remote_user_from_host(host)
    if user:
        return f"/home/{user}/tmp/biomarl_hpc_launch"
    return "/tmp/biomarl_hpc_launch"


def _default_fetch_plan_path(registry_path: Path, fetched_dir: Path) -> Path:
    return fetched_dir / f"{registry_path.stem}.fetch_plan.json"


def _default_terminal_fetch_plan_path(registry_path: Path, fetched_dir: Path) -> Path:
    return fetched_dir / f"{registry_path.stem}.terminal_fetch_plan.json"


def _safe_transport_label(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    return normalized or "legacy"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _remote_relative_path(
    path: str,
    *,
    root: str,
    label: str,
    root_label: str = "task root",
) -> str:
    candidate = PurePosixPath(path)
    root_path = PurePosixPath(root)
    if not candidate.is_absolute() or not root_path.is_absolute():
        raise ValueError(f"{label} and its root must be absolute remote paths.")
    try:
        relative = candidate.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(f"{label} escapes the {root_label}: {path}") from exc
    if not relative.parts or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Invalid {label}: {path}")
    return relative.as_posix()


def _completed_entry_runs(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    expected_count = int(entry.get("expected_run_count", 0))
    selected_indices = entry.get("terminal_run_indices")
    if selected_indices is None:
        expected_indices = list(range(expected_count))
    else:
        if (
            not isinstance(selected_indices, list)
            or not selected_indices
            or any(type(idx) is not int or not 0 <= idx < expected_count for idx in selected_indices)
            or len(set(selected_indices)) != len(selected_indices)
        ):
            raise ValueError("terminal_run_indices must contain unique in-range integer indices.")
        expected_indices = sorted(selected_indices)
    runs = [dict(run) for run in entry.get("runs", []) if isinstance(run, Mapping)]
    if expected_count <= 0 or len(runs) != len(expected_indices):
        raise ValueError(
            f"Terminal fetch requires {len(expected_indices)} complete run records; found {len(runs)}."
        )
    runs.sort(key=lambda run: int(run.get("idx", -1)))
    actual_indices = [int(run.get("idx", -1)) for run in runs]
    if actual_indices != expected_indices:
        raise ValueError(
            f"Terminal fetch requires run indices {expected_indices}; found {actual_indices}."
        )
    for run in runs:
        if str(run.get("status", "")).strip() != "completed":
            raise ValueError(
                f"Terminal fetch supports completed runs only; idx={run['idx']} "
                f"has status={run.get('status')!r}."
            )
        if not str(run.get("artifact_dir", "")).strip():
            raise ValueError(f"Completed run idx={run['idx']} has no artifact_dir.")
        if not str(run.get("job_id", "")).strip():
            raise ValueError(f"Completed run idx={run['idx']} has no scheduler job_id.")
    return runs


def _local_terminal_sources(
    *,
    local_task_root: Path,
    variant_id: str,
    workspace_id: str,
    registry_path: Path,
) -> list[dict[str, Any]]:
    variant_root = local_task_root / "variants" / variant_id
    local_variant_root = f"local/variants/{variant_id}"
    launch_request = variant_root / "launch_request.json"
    if not launch_request.is_file():
        deployment_requests = sorted(
            (variant_root / "deployments").glob("*/launch_request.json")
        )
        matching_requests: list[Path] = []
        for candidate in deployment_requests:
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            workspace = payload.get("workspace")
            if isinstance(workspace, Mapping) and str(
                workspace.get("workspace_id", "")
            ).strip() == workspace_id:
                matching_requests.append(candidate)
        if len(matching_requests) == 1:
            launch_request = matching_requests[0]
        elif len(deployment_requests) == 1:
            launch_request = deployment_requests[0]
    prepared_submission = launch_request.with_name("prepared_submission.json")
    if not prepared_submission.is_file():
        prepared_submission = variant_root / "prepared_submission.json"
    candidates = [
        (variant_root / "variant.json", f"{local_variant_root}/variant.json", True),
        (variant_root / "readiness.json", f"{local_variant_root}/readiness.json", True),
        (
            launch_request,
            f"{local_variant_root}/launch_request.json",
            True,
        ),
        (
            prepared_submission,
            f"{local_variant_root}/prepared_submission.json",
            False,
        ),
        (registry_path, f"{local_variant_root}/run_registry.json", True),
        (variant_root / "events.jsonl", f"{local_variant_root}/events.jsonl", False),
        (
            local_task_root / "data" / "evidence.yaml",
            "local/data/evidence.yaml",
            False,
        ),
    ]
    return [
        {"source": str(source.resolve()), "destination": destination, "required": required}
        for source, destination, required in candidates
    ]


def build_terminal_fetch_plan(
    *,
    registry_path: Path,
    registry: Mapping[str, Any],
    host: str,
    fetched_dir: Path,
) -> dict[str, Any]:
    """Build one allowlisted remote archive and one transfer command."""

    singular_workspace = registry.get("workspace")
    raw_workspaces: list[Mapping[str, Any]]
    if isinstance(singular_workspace, Mapping):
        raw_workspaces = [singular_workspace]
    else:
        raw_workspaces = [
            raw
            for raw in registry.get("workspaces", [])
            if isinstance(raw, Mapping)
        ]
    if not raw_workspaces:
        raise ValueError("Terminal fetch requires registry.workspace or registry.workspaces.")

    workspaces_by_id: dict[str, dict[str, Any]] = {}
    for raw_workspace in raw_workspaces:
        workspace = dict(raw_workspace)
        workspace_id = str(workspace.get("workspace_id", "")).strip()
        remote_task_root = str(workspace.get("task_root", "")).strip()
        remote_output_root = str(workspace.get("output_root", "")).strip()
        local_task_root_value = str(workspace.get("local_task_root", "")).strip()
        if (
            not workspace_id
            or not remote_task_root
            or not remote_output_root
            or not local_task_root_value
        ):
            raise ValueError(
                "Terminal fetch requires each workspace to define workspace_id, "
                "task_root, output_root, and local_task_root."
            )
        if workspace_id in workspaces_by_id:
            raise ValueError(f"Duplicate terminal workspace_id: {workspace_id}")
        workspaces_by_id[workspace_id] = workspace

    fetched_dir = fetched_dir.expanduser().resolve()
    transfer_dir = fetched_dir / ".terminal-transfer"
    transfer_dir.mkdir(parents=True, exist_ok=True)
    singular_workspace_id = (
        next(iter(workspaces_by_id)) if len(workspaces_by_id) == 1 else ""
    )
    transport_id = _safe_transport_label(
        ".".join(
            part
            for part in (
                singular_workspace_id,
                str(registry.get("submission_id", "")).strip(),
            )
            if part
        )
        or registry_path.stem
    )

    entries: list[dict[str, Any]] = []
    stage_commands: list[str] = []
    remote_stage_dirs: dict[str, str] = {}
    transfer_sources: list[str] = []
    all_job_ids: list[str] = []

    for raw_entry in registry.get("entries", []):
        if not isinstance(raw_entry, Mapping):
            continue
        entry = dict(raw_entry)
        if str(entry.get("status", "")).strip() != "completed":
            continue
        variant_id = str(entry.get("variant_id", "")).strip()
        ts = str(entry.get("ts", "")).strip()
        log_path = str(entry.get("log_path", "")).strip()
        if not variant_id or not ts or not log_path:
            raise ValueError("Terminal fetch requires entry variant_id, ts, and log_path.")
        entry_workspace_id = str(entry.get("workspace_id", "")).strip()
        if len(workspaces_by_id) == 1:
            entry_workspace_id = entry_workspace_id or singular_workspace_id
        try:
            workspace = workspaces_by_id[entry_workspace_id]
        except KeyError as exc:
            raise ValueError(
                f"Terminal entry {variant_id!r} has no workspace metadata for "
                f"workspace_id={entry_workspace_id!r}."
            ) from exc
        remote_task_root = str(workspace["task_root"]).strip()
        remote_output_root = str(workspace["output_root"]).strip()
        local_task_root = Path(str(workspace["local_task_root"])).expanduser().resolve()
        task_manifest = load_task_manifest(local_task_root / "task.yaml")
        data_manifest_relative = task_manifest.data_manifest.resolve().relative_to(
            local_task_root
        ).as_posix()
        remote_stage_dir = remote_stage_dirs.get(entry_workspace_id)
        if remote_stage_dir is None:
            remote_stage_dir = (
                f"{remote_output_root.rstrip('/')}/.terminal-fetch/{transport_id}"
            )
            remote_stage_dirs[entry_workspace_id] = remote_stage_dir
            stage_commands.append(shlex.join(["mkdir", "-p", remote_stage_dir]))
        runs = _completed_entry_runs(entry)
        task_members = ["task.yaml"]
        # Dev capsules intentionally have no strict framework lock. Retain the
        # lock for canonical/strict tasks without making it a terminal-fetch
        # precondition for ordinary dev runs.
        if (local_task_root / "framework.lock.json").is_file():
            task_members.append("framework.lock.json")
        task_members.extend(
            [
                data_manifest_relative,
                f"variants/{variant_id}/resolved_runner.yaml",
            ]
        )
        output_members = [
            _remote_relative_path(
                log_path,
                root=remote_output_root,
                label="launcher log",
                root_label="output root",
            )
        ]
        run_records: list[dict[str, Any]] = []
        for run in runs:
            idx = int(run["idx"])
            run_root = f"{remote_output_root.rstrip('/')}/multirun/{ts}/{idx}"
            run_root_relative = _remote_relative_path(
                run_root,
                root=remote_output_root,
                label=f"run root idx={idx}",
                root_label="output root",
            )
            artifact_relative = _remote_relative_path(
                str(run["artifact_dir"]),
                root=remote_output_root,
                label=f"artifact idx={idx}",
                root_label="output root",
            )
            output_members.extend(
                [
                    f"{run_root_relative}/bm_runner.log",
                    f"{run_root_relative}/runner_summary.json",
                    f"{run_root_relative}/.hydra",
                    artifact_relative,
                ]
            )
            if run.get("hydra_job_num") is not None:
                output_members.append(f"{run_root_relative}/runner_job.json")
            all_job_ids.append(str(run["job_id"]).strip())
            run_records.append(
                {
                    **run,
                    "remote_run_root": run_root_relative,
                    "remote_artifact": artifact_relative,
                }
            )

        archive_name = f"{_safe_transport_label(variant_id)}.terminal.tar.gz"
        remote_archive = f"{remote_stage_dir}/{archive_name}"
        remote_sha256 = remote_archive + ".sha256"
        local_archive = transfer_dir / archive_name
        local_sha256 = transfer_dir / (archive_name + ".sha256")
        task_members = list(dict.fromkeys(task_members))
        output_members = list(dict.fromkeys(output_members))
        remote_members = list(dict.fromkeys([*task_members, *output_members]))
        stage_commands.append(
            shlex.join(
                [
                    "tar",
                    "-czf",
                    remote_archive,
                    "-C",
                    remote_task_root,
                    *task_members,
                    "-C",
                    remote_output_root,
                    *output_members,
                ]
            )
        )
        stage_commands.append(
            f"{shlex.join(['sha256sum', remote_archive])} > {shlex.quote(remote_sha256)}"
        )
        transfer_sources.extend([remote_archive, remote_sha256])
        entries.append(
            {
                "variant_id": variant_id,
                "workspace_id": entry_workspace_id,
                "ts": ts,
                "runs": run_records,
                "remote_archive": remote_archive,
                "remote_sha256": remote_sha256,
                "local_archive": str(local_archive),
                "local_sha256": str(local_sha256),
                "remote_members": remote_members,
                "remote_destination": (
                    f"workspaces/{_safe_transport_label(entry_workspace_id)}"
                    if len(workspaces_by_id) > 1
                    else ""
                ),
                "local_sources": _local_terminal_sources(
                    local_task_root=local_task_root,
                    variant_id=variant_id,
                    workspace_id=entry_workspace_id,
                    registry_path=registry_path,
                ),
            }
        )

    if not entries:
        raise ValueError("Terminal fetch requires at least one completed registry entry.")

    if not entries:
        raise ValueError("Terminal fetch found no registry entries.")
    if len(set(all_job_ids)) != len(all_job_ids):
        all_job_ids = list(dict.fromkeys(all_job_ids))
    sacct_name = f"{transport_id}.sacct.txt"
    scheduler_stage_dir = next(iter(remote_stage_dirs.values()))
    remote_sacct = f"{scheduler_stage_dir}/{sacct_name}"
    local_sacct = transfer_dir / sacct_name
    stage_commands.append(
        f"{shlex.join(['sacct', '-j', ','.join(all_job_ids), '--format=JobIDRaw,JobName%30,State,ExitCode,Elapsed,Start,End,NodeList', '--parsable2'])} "
        f"> {shlex.quote(remote_sacct)}"
    )
    transfer_sources.append(remote_sacct)
    remote_command = "set -eu; " + "; ".join(stage_commands)
    commands = [
        f"ssh {host} {shlex.quote(remote_command)}",
        " ".join(
            ["scp", *[f"{host}:{path}" for path in transfer_sources], shlex.quote(str(transfer_dir))]
        ),
    ]
    return {
        "schema_version": 1,
        "kind": "terminal_run_evidence",
        "registry_path": str(registry_path.expanduser().resolve()),
        "host": host,
        "fetched_dir": str(fetched_dir),
        "transfer_dir": str(transfer_dir),
        "remote_task_root": (
            str(next(iter(workspaces_by_id.values()))["task_root"])
            if len(workspaces_by_id) == 1
            else None
        ),
        "remote_output_root": (
            str(next(iter(workspaces_by_id.values()))["output_root"])
            if len(workspaces_by_id) == 1
            else None
        ),
        "remote_stage_dir": (
            next(iter(remote_stage_dirs.values()))
            if len(remote_stage_dirs) == 1
            else None
        ),
        "remote_stage_dirs": remote_stage_dirs,
        "scheduler": {
            "job_ids": all_job_ids,
            "remote_path": remote_sacct,
            "local_path": str(local_sacct),
        },
        "entries": entries,
        "commands": commands,
    }


def _entry_run_terminal(run: Mapping[str, Any]) -> bool:
    return str(run.get("status", "")).strip() in TERMINAL_STATUSES


def _entry_has_recoverable_submitit_handoff(entry: Mapping[str, Any]) -> bool:
    """Recognize registries written by controllers that timed out post-submit."""
    if str(entry.get("launch_status", "")).strip() != "failed":
        return False
    error = str(entry.get("error", ""))
    ts = str(entry.get("ts", "")).strip()
    return bool(ts and "Submitit 'slurm' sweep output dir" in error and ts in error)


def should_probe_entry(entry: Mapping[str, Any]) -> bool:
    ts = str(entry.get("ts", "")).strip()
    if not ts:
        return False
    if (
        str(entry.get("launch_status", "launched")).strip() == "failed"
        and not _entry_has_recoverable_submitit_handoff(entry)
    ):
        return False
    status = str(entry.get("status", "")).strip()
    runs = entry.get("runs", [])
    if status in TERMINAL_STATUSES and all(
        isinstance(run, Mapping) and _entry_run_terminal(run) for run in runs
    ):
        return False
    return True


def build_probe_specs(entries: Sequence[Mapping[str, Any]]) -> list[str]:
    specs: list[str] = []
    for entry in entries:
        if not should_probe_entry(entry):
            continue
        ts = str(entry.get("ts", "")).strip()
        expected = int(entry.get("expected_run_count", 0))
        if ts and expected > 0:
            specs.append(f"{ts}:{expected}")
    return specs


def chunk_specs(specs: Sequence[str], chunk_size: int) -> list[list[str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    return [list(specs[idx : idx + chunk_size]) for idx in range(0, len(specs), chunk_size)]


def build_fetch_plan(
    *,
    registry_path: Path,
    entries: Sequence[Mapping[str, Any]],
    host: str,
    remote_repo: str,
    remote_user: str,
    fetched_dir: Path,
    chunk_size: int,
    remote_output_root: str | None = None,
    remote_output_roots_by_workspace: Mapping[str, str] | None = None,
    transport_id: str | None = None,
) -> dict[str, Any]:
    fetched_dir = fetched_dir.resolve()
    remote_stage_dir = _remote_probe_stage_dir(host=host)
    registry_stem = registry_path.stem
    remote_prefix = (
        f"{_safe_transport_label(transport_id)}.{registry_stem}"
        if transport_id
        else registry_stem
    )
    output_roots_by_workspace = {
        str(workspace_id): str(output_root)
        for workspace_id, output_root in (remote_output_roots_by_workspace or {}).items()
        if str(workspace_id).strip() and str(output_root).strip()
    }
    grouped_entries: list[tuple[str | None, list[Mapping[str, Any]]]] = []
    if output_roots_by_workspace:
        entries_by_root: dict[str, list[Mapping[str, Any]]] = {}
        for entry in entries:
            workspace_id = str(entry.get("workspace_id", "")).strip()
            try:
                output_root = output_roots_by_workspace[workspace_id]
            except KeyError as exc:
                raise ValueError(
                    f"Registry entry {entry.get('config_id')!r} has no output root "
                    f"for workspace {workspace_id!r}."
                ) from exc
            entries_by_root.setdefault(output_root, []).append(entry)
        grouped_entries = list(entries_by_root.items())
    else:
        grouped_entries = [(remote_output_root, list(entries))]

    chunk_entries: list[dict[str, Any]] = []
    commands: list[str] = [f"ssh {host} {shlex.quote(f'mkdir -p {shlex.quote(remote_stage_dir)}')}"]
    local_check = Path(__file__).resolve().with_name("check_run_logs.sh")
    if not local_check.is_file():
        raise FileNotFoundError(f"Run probe script is missing: {local_check}")
    remote_check = f"{remote_stage_dir}/{remote_prefix}.check_run_logs.sh"
    commands.append(f"scp {shlex.quote(str(local_check))} {host}:{remote_check}")

    chunk_index = 0
    for output_root, grouped in grouped_entries:
        for chunk in chunk_specs(build_probe_specs(grouped), chunk_size):
            chunk_index += 1
            local_path = fetched_dir / f"{registry_stem}.probe.{chunk_index:03d}.jsonl"
            remote_path = f"{remote_stage_dir}/{remote_prefix}.probe.{chunk_index:03d}.jsonl"
            probe_argv = ["bash", remote_check]
            if output_root:
                probe_argv.extend(["--output-root", output_root])
            probe_argv.extend(["--summary-only", "--format", "jsonl", *chunk])
            remote_summary_command = shlex.join(probe_argv)
            remote_capture_command = f"{remote_summary_command} > {shlex.quote(remote_path)}"
            commands.append(f"ssh {host} {shlex.quote(remote_capture_command)}")
            commands.append(f"scp {host}:{remote_path} {shlex.quote(str(local_path))}")
            chunk_entries.append(
                {
                    "chunk_index": chunk_index,
                    "specs": list(chunk),
                    "remote_output_root": output_root,
                    "remote_path": remote_path,
                    "local_path": str(local_path),
                }
            )

    active_jobs_local_path = fetched_dir / f"{registry_stem}.active_job_ids.txt"
    active_jobs_remote_path = f"{remote_stage_dir}/{remote_prefix}.active_job_ids.txt"
    remote_job_capture_command = (
        f"{shlex.join(['squeue', '-u', remote_user, '-h', '-r', '-o', '%F %i'])} > "
        f"{shlex.quote(active_jobs_remote_path)}"
    )
    commands.append(f"ssh {host} {shlex.quote(remote_job_capture_command)}")
    commands.append(f"scp {host}:{active_jobs_remote_path} {shlex.quote(str(active_jobs_local_path))}")

    return {
        "schema_version": 1,
        "registry_path": str(registry_path.resolve()),
        "host": host,
        "remote_repo": remote_repo,
        "remote_output_root": remote_output_root,
        "remote_output_roots_by_workspace": output_roots_by_workspace,
        "transport_id": transport_id,
        "remote_user": remote_user,
        "fetched_dir": str(fetched_dir),
        "chunk_size": chunk_size,
        "chunks": chunk_entries,
        "probe_script": {
            "local_path": str(local_check),
            "remote_path": remote_check,
        },
        "active_jobs": {
            "remote_path": active_jobs_remote_path,
            "local_path": str(active_jobs_local_path),
        },
        "commands": commands,
    }


def run_remote_probe(
    *,
    host: str,
    remote_repo: str,
    specs: Sequence[str],
    remote_output_root: str | None = None,
    runner: Any = subprocess.run,
) -> dict[str, ProbeSummary]:
    if not specs:
        return {}
    remote_check = f"{remote_repo}/scripts/check_run_logs.sh"
    argv = [remote_check]
    if remote_output_root:
        argv.extend(["--output-root", remote_output_root])
    argv.extend(["--summary-only", "--format", "jsonl", *specs])
    remote_command = shlex.join(argv)
    result = runner(
        ["ssh", host, remote_command],
        check=True,
        capture_output=True,
        text=True,
    )
    return parse_probe_summary_lines(result.stdout)


def run_active_job_probe(
    *,
    host: str,
    remote_user: str,
    runner: Any = subprocess.run,
) -> set[str]:
    remote_command = shlex.join(["squeue", "-u", remote_user, "-h", "-r", "-o", "%F %i"])
    result = runner(
        ["ssh", host, remote_command],
        check=True,
        capture_output=True,
        text=True,
    )
    return _parse_active_job_ids(result.stdout)


def _parse_active_job_ids(output: str) -> set[str]:
    """Read expanded array identities, accepting historical single-column probes.

    Slurm %A is the concrete scheduler ID, which need not equal the array
    submission ID after another member exits. %i retains base_task identity;
    -r expands pending arrays to individual members. Keep %F for an explicit
    array-base provenance column, but do not mark every sibling active merely
    because its base has a live member.
    """
    return {parts[-1] for line in output.splitlines() if (parts := line.split())}


def load_fetched_summaries(plan: Mapping[str, Any]) -> dict[str, ProbeSummary]:
    summaries: dict[str, ProbeSummary] = {}
    for chunk in plan.get("chunks", []):
        if not isinstance(chunk, Mapping):
            continue
        local_path = Path(str(chunk.get("local_path", "")).strip())
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing fetched probe chunk: {local_path}")
        summaries.update(parse_probe_summary_lines(local_path.read_text(encoding="utf-8")))
    return summaries


def load_fetched_active_job_ids(plan: Mapping[str, Any]) -> set[str]:
    active_jobs = plan.get("active_jobs", {})
    if not isinstance(active_jobs, Mapping):
        return set()
    local_path = Path(str(active_jobs.get("local_path", "")).strip())
    if not local_path.is_file():
        raise FileNotFoundError(f"Missing fetched active-job probe: {local_path}")
    return _parse_active_job_ids(local_path.read_text(encoding="utf-8"))


def _coerce_run_map(entry: Mapping[str, Any], expected_count: int) -> dict[int, dict[str, Any]]:
    runs = {
        int(run["idx"]): dict(run)
        for run in entry.get("runs", [])
        if isinstance(run, Mapping) and "idx" in run
    }
    for idx in range(expected_count):
        runs.setdefault(idx, {"idx": idx, "status": "unknown"})
    return runs


def _completed_run_count(runs: Mapping[int, Mapping[str, Any]]) -> int:
    return sum(1 for run in runs.values() if str(run.get("status", "")).strip() == "completed")


def _terminalize_noncompleted_runs(runs: dict[int, dict[str, Any]], terminal_status: str) -> None:
    for run in runs.values():
        if str(run.get("status", "")).strip() == "completed":
            continue
        run["status"] = terminal_status


def _job_id_is_active(job_id: str, active_job_ids: set[str]) -> bool:
    """Return true when a SLURM job or its array base id is active."""
    job_id = str(job_id).strip()
    if not job_id:
        return False
    if job_id in active_job_ids:
        return True
    array_base = job_id.split("_", 1)[0]
    if array_base in active_job_ids:
        return True
    # A base-only registry reference can represent its whole array, but a
    # concrete array member must not borrow another member's active state.
    if "_" not in job_id:
        array_prefix = f"{array_base}_"
        return any(active_id.startswith(array_prefix) for active_id in active_job_ids)
    return False


def _status_reason(
    summary: ProbeSummary,
    *,
    active_for_entry: bool,
    stall_checks: int,
    completed_count: int,
    terminal_missing: bool = False,
) -> str:
    if summary.launcher_fatal_lines:
        return summary.launcher_fatal_lines[-1]
    if completed_count == summary.expected_count and summary.expected_count > 0:
        return f"runner_summary_count={completed_count}/{summary.expected_count}"
    if active_for_entry:
        return "active_jobs_present"
    if terminal_missing:
        return f"stall_checks={stall_checks}"
    if summary.bm_ok_indices:
        return f"bm_ok={len(summary.bm_ok_indices)}/{summary.expected_count}"
    if summary.discovered_indices:
        return f"present_indices={len(summary.discovered_indices)}/{summary.expected_count}"
    return f"stall_checks={stall_checks}"


def refresh_registry_entries(
    entries: Sequence[Mapping[str, Any]],
    *,
    summaries: Mapping[str, ProbeSummary],
    active_job_ids: set[str],
    missing_stall_checks: int,
    probed_at: str,
) -> list[dict[str, Any]]:
    refreshed: list[dict[str, Any]] = []
    for raw_entry in entries:
        entry = dict(raw_entry)
        ts = str(entry.get("ts", "")).strip()
        summary = summaries.get(ts)
        if summary is None:
            refreshed.append(entry)
            continue

        recoverable_handoff = _entry_has_recoverable_submitit_handoff(entry)
        if recoverable_handoff and summary.log_exists and not summary.launcher_fatal_lines:
            controller_error = str(entry.pop("error", "")).strip()
            entry["launch_status"] = "launched"
            entry["launch_recovery"] = {
                "reason": "submitit_handoff_observed_before_legacy_controller_timeout",
                "recovered_at": probed_at,
                **({"controller_error": controller_error} if controller_error else {}),
            }

        expected_count = int(entry.get("expected_run_count", summary.expected_count))
        runs = _coerce_run_map(entry, expected_count)
        prev_present_count = int(entry.get("present_index_count", 0))
        prev_completed_count = _completed_run_count(runs)
        present_index_count = len(summary.discovered_indices)
        bm_ok_count = len(summary.bm_ok_indices)

        active_for_entry = False
        for idx, run in runs.items():
            job_id = summary.submitted_job_ids.get(idx)
            if not job_id:
                existing_job_id = str(run.get("job_id", "")).strip()
                job_id = existing_job_id or None
            if job_id:
                run["job_id"] = job_id
                if _job_id_is_active(job_id, active_job_ids):
                    active_for_entry = True

            payload = summary.run_summaries.get(idx)
            if payload is not None:
                for key, value in payload.items():
                    if value is not None:
                        run[key] = value
                run["status"] = str(payload.get("status", "completed"))
                continue

            if str(run.get("status", "")).strip() == "completed":
                continue
            if job_id and _job_id_is_active(job_id, active_job_ids):
                run["status"] = "running"
            elif idx in summary.bm_ok_indices:
                run["status"] = "running"

        completed_count = _completed_run_count(runs)
        progress = (
            present_index_count > prev_present_count or completed_count > prev_completed_count
        )
        stall_checks = int(entry.get("missing_stall_checks", 0))

        if summary.launcher_fatal_lines or completed_count == expected_count:
            stall_checks = 0
        elif active_for_entry or progress:
            stall_checks = 0
        else:
            stall_checks += 1

        evidence_of_life = bool(
            summary.log_exists
            or summary.discovered_indices
            or summary.bm_ok_indices
            or summary.submitted_job_ids
        )

        if summary.launcher_fatal_lines:
            status = "failed"
            _terminalize_noncompleted_runs(runs, "failed")
        elif expected_count > 0 and completed_count == expected_count:
            status = "completed"
        elif not active_for_entry and stall_checks >= missing_stall_checks:
            status = "missing"
            _terminalize_noncompleted_runs(runs, "missing")
        elif active_for_entry or progress or evidence_of_life:
            status = "running"
        else:
            status = str(entry.get("status", "unknown")).strip() or "unknown"

        entry["status"] = status
        entry["status_reason"] = _status_reason(
            summary,
            active_for_entry=active_for_entry,
            stall_checks=stall_checks,
            completed_count=completed_count,
            terminal_missing=status == "missing",
        )
        entry["last_probe_at"] = probed_at
        entry["present_index_count"] = present_index_count
        entry["bm_ok_count"] = bm_ok_count
        entry["missing_stall_checks"] = stall_checks
        entry["job_ids"] = [
            run["job_id"]
            for idx, run in sorted(runs.items())
            if str(run.get("job_id", "")).strip()
        ]
        entry["runs"] = [runs[idx] for idx in sorted(runs)]
        refreshed.append(entry)
    return refreshed


def refresh_registry_payload(
    registry: Mapping[str, Any],
    *,
    host: str,
    remote_repo: str,
    remote_user: str,
    missing_stall_checks: int,
    chunk_size: int,
    remote_output_root: str | None = None,
    runner: Any = subprocess.run,
    probed_at: str | None = None,
) -> dict[str, Any]:
    entries = [dict(entry) for entry in registry.get("entries", [])]
    specs = build_probe_specs(entries)
    summaries: dict[str, ProbeSummary] = {}
    for chunk in chunk_specs(specs, chunk_size):
        summaries.update(
            run_remote_probe(
                host=host,
                remote_repo=remote_repo,
                specs=chunk,
                remote_output_root=remote_output_root,
                runner=runner,
            )
        )

    active_job_ids = run_active_job_probe(
        host=host,
        remote_user=remote_user,
        runner=runner,
    )
    refreshed = dict(registry)
    refreshed["entries"] = refresh_registry_entries(
        entries,
        summaries=summaries,
        active_job_ids=active_job_ids,
        missing_stall_checks=missing_stall_checks,
        probed_at=probed_at
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    )
    return refreshed


def refresh_registry_payload_from_fetched(
    registry: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    missing_stall_checks: int,
    probed_at: str | None = None,
) -> dict[str, Any]:
    entries = [dict(entry) for entry in registry.get("entries", [])]
    summaries = load_fetched_summaries(plan)
    active_job_ids = load_fetched_active_job_ids(plan)
    refreshed = dict(registry)
    refreshed["entries"] = refresh_registry_entries(
        entries,
        summaries=summaries,
        active_job_ids=active_job_ids,
        missing_stall_checks=missing_stall_checks,
        probed_at=probed_at
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    )
    return refreshed


def append_variant_status_events(
    previous: Mapping[str, Any],
    refreshed: Mapping[str, Any],
    *,
    registry_path: Path,
) -> list[Path]:
    """Attach append-only transitions when a registry carries variant IDs."""
    workspace = refreshed.get("workspace")
    if not isinstance(workspace, Mapping):
        return []
    task_root_value = str(workspace.get("local_task_root", "")).strip()
    if not task_root_value:
        return []
    task_root = Path(task_root_value).expanduser().resolve()
    if not (task_root / "variants").is_dir():
        return []
    previous_by_variant = {
        str(entry.get("variant_id")): entry
        for entry in previous.get("entries", [])
        if isinstance(entry, Mapping) and entry.get("variant_id")
    }
    written: list[Path] = []
    for entry in refreshed.get("entries", []):
        if not isinstance(entry, Mapping):
            continue
        variant_id = str(entry.get("variant_id", "")).strip()
        if not variant_id:
            continue
        status = str(entry.get("status", "unknown")).strip() or "unknown"
        old = previous_by_variant.get(variant_id, {})
        old_status = str(old.get("status", "unknown")).strip() or "unknown"
        if status == old_status:
            continue
        event_path = task_root / "variants" / variant_id / "events.jsonl"
        if not event_path.parent.is_dir():
            continue
        event = {
            "at": datetime.now(timezone.utc).isoformat(),
            "event": "status",
            "variant_id": variant_id,
            "before": old_status,
            "after": status,
            "registry": str(registry_path.resolve()),
            "evidence": {
                "status_reason": entry.get("status_reason"),
                "present_index_count": entry.get("present_index_count"),
                "bm_ok_count": entry.get("bm_ok_count"),
                "expected_run_count": entry.get("expected_run_count"),
            },
        }
        with event_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")
        written.append(event_path)
    return written


def _verify_downloaded_archive(archive: Path, checksum_path: Path) -> str:
    if not archive.is_file():
        raise FileNotFoundError(f"Missing terminal archive: {archive}")
    if not checksum_path.is_file():
        raise FileNotFoundError(f"Missing terminal archive checksum: {checksum_path}")
    fields = checksum_path.read_text(encoding="utf-8").strip().split()
    if not fields:
        raise ValueError(f"Empty terminal archive checksum: {checksum_path}")
    expected = "sha256:" + fields[0].removeprefix("sha256:")
    actual = _sha256_file(archive)
    if actual != expected:
        raise ValueError(
            f"Terminal archive digest mismatch for {archive}: expected {expected}, got {actual}"
        )
    return actual


def _normalized_tar_name(name: str) -> str:
    normalized = PurePosixPath(name).as_posix().removeprefix("./")
    if not normalized or normalized.startswith("/"):
        raise ValueError(f"Unsafe terminal archive member: {name!r}")
    parts = PurePosixPath(normalized).parts
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe terminal archive member: {name!r}")
    return normalized.rstrip("/")


def _copy_local_terminal_sources(
    *, fetched_dir: Path, sources: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    copied: list[dict[str, Any]] = []
    for source in sources:
        source_path = Path(str(source.get("source", ""))).expanduser().resolve()
        required = bool(source.get("required", False))
        if not source_path.is_file():
            if required:
                raise FileNotFoundError(f"Missing required local provenance file: {source_path}")
            continue
        destination = Path(str(source.get("destination", "")))
        if destination.is_absolute() or ".." in destination.parts:
            raise ValueError(f"Unsafe local provenance destination: {destination}")
        target = fetched_dir / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        copied.append(
            {
                "source": str(source_path),
                "destination": target.relative_to(fetched_dir).as_posix(),
                "size": target.stat().st_size,
                "digest": _sha256_file(target),
            }
        )
    return copied


def _terminal_file_inventory(fetched_dir: Path) -> list[dict[str, Any]]:
    excluded = {"terminal_fetch_manifest.json"}
    inventory: list[dict[str, Any]] = []
    for path in sorted(candidate for candidate in fetched_dir.rglob("*") if candidate.is_file()):
        relative = path.relative_to(fetched_dir).as_posix()
        if relative in excluded or relative.startswith(".terminal-transfer/"):
            continue
        inventory.append(
            {
                "path": relative,
                "size": path.stat().st_size,
                "digest": _sha256_file(path),
            }
        )
    return inventory


def finalize_terminal_fetch_plan(
    *, plan: Mapping[str, Any], keep_archives: bool = False
) -> dict[str, Any]:
    fetched_dir = Path(str(plan.get("fetched_dir", ""))).expanduser().resolve()
    registry_path = Path(str(plan.get("registry_path", ""))).expanduser().resolve()
    scheduler = plan.get("scheduler")
    if not isinstance(scheduler, Mapping):
        raise ValueError("Terminal fetch plan is missing scheduler evidence.")
    scheduler_source = Path(str(scheduler.get("local_path", ""))).expanduser().resolve()
    if not scheduler_source.is_file() or scheduler_source.stat().st_size == 0:
        raise FileNotFoundError(f"Missing terminal scheduler evidence: {scheduler_source}")
    scheduler_target = fetched_dir / "scheduler" / "sacct.txt"
    scheduler_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(scheduler_source, scheduler_target)

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_entries = {
        str(entry.get("variant_id", "")): entry
        for entry in registry.get("entries", [])
        if isinstance(entry, Mapping)
    }
    completed_entries: list[dict[str, Any]] = []
    local_sources: list[dict[str, Any]] = []
    archives_to_remove: list[Path] = []
    checksums_to_remove: list[Path] = []
    remote_root = fetched_dir / "remote"
    remote_root.mkdir(parents=True, exist_ok=True)

    for raw_entry in plan.get("entries", []):
        if not isinstance(raw_entry, Mapping):
            continue
        entry = dict(raw_entry)
        variant_id = str(entry.get("variant_id", "")).strip()
        archive = Path(str(entry.get("local_archive", ""))).expanduser().resolve()
        checksum = Path(str(entry.get("local_sha256", ""))).expanduser().resolve()
        archive_digest = _verify_downloaded_archive(archive, checksum)
        allowed = [_normalized_tar_name(str(path)) for path in entry["remote_members"]]
        remote_destination_value = str(entry.get("remote_destination", "")).strip()
        if remote_destination_value:
            remote_destination = _normalized_tar_name(remote_destination_value)
            entry_remote_root = remote_root / remote_destination
        else:
            remote_destination = ""
            entry_remote_root = remote_root
        entry_remote_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as handle:
            member_names = [_normalized_tar_name(member.name) for member in handle.getmembers()]
            unexpected = [
                name
                for name in member_names
                if not any(name == root or name.startswith(root + "/") for root in allowed)
            ]
            if unexpected:
                raise ValueError(
                    f"Terminal archive {archive} contains unexpected member {unexpected[0]!r}."
                )
            handle.extractall(entry_remote_root, filter="data")
        registry_entry = registry_entries.get(variant_id)
        if not isinstance(registry_entry, dict):
            raise ValueError(f"Registry no longer contains terminal variant {variant_id!r}.")
        registry_entry["terminal_evidence_dir"] = str(fetched_dir)
        runs_by_idx = {
            int(run.get("idx", -1)): run
            for run in registry_entry.get("runs", [])
            if isinstance(run, dict)
        }
        for run in entry.get("runs", []):
            if not isinstance(run, Mapping):
                continue
            idx = int(run.get("idx", -1))
            registry_run = runs_by_idx.get(idx)
            if registry_run is None:
                raise ValueError(f"Registry no longer contains terminal run idx={idx}.")
            registry_run["fetched_run_dir"] = str(
                entry_remote_root / str(run["remote_run_root"])
            )
            registry_run["fetched_artifact_dir"] = str(
                entry_remote_root / str(run["remote_artifact"])
            )
        local_sources.extend(
            dict(source)
            for source in entry.get("local_sources", [])
            if isinstance(source, Mapping)
        )
        completed_entries.append(
            {
                "variant_id": variant_id,
                "workspace_id": entry.get("workspace_id"),
                "ts": entry.get("ts"),
                "archive_digest": archive_digest,
                "remote_destination": remote_destination,
                "remote_members": sorted(member_names),
            }
        )
        if not keep_archives:
            archives_to_remove.append(archive)
            checksums_to_remove.append(checksum)

    registry_path.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    copied_local = _copy_local_terminal_sources(
        fetched_dir=fetched_dir, sources=local_sources
    )
    inventory = _terminal_file_inventory(fetched_dir)
    manifest = {
        "schema_version": 1,
        "kind": "terminal_run_evidence",
        "registry_path": str(registry_path),
        "fetched_dir": str(fetched_dir),
        "scheduler": {
            "job_ids": list(scheduler.get("job_ids", [])),
            "path": scheduler_target.relative_to(fetched_dir).as_posix(),
            "digest": _sha256_file(scheduler_target),
        },
        "entries": completed_entries,
        "local_provenance": copied_local,
        "files": inventory,
        "file_count": len(inventory),
        "total_bytes": sum(int(item["size"]) for item in inventory),
    }
    _write_text(
        fetched_dir / "terminal_fetch_manifest.json",
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    if not keep_archives:
        for path in [*archives_to_remove, *checksums_to_remove, scheduler_source]:
            path.unlink(missing_ok=True)
        transfer_dir = Path(str(plan.get("transfer_dir", ""))).expanduser().resolve()
        if transfer_dir.is_dir() and not any(transfer_dir.iterdir()):
            transfer_dir.rmdir()
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh a run_registry.json via batched remote probes.")
    parser.add_argument("--registry", required=True, help="Path to run_registry.json")
    parser.add_argument("--output", help="Optional output path. Defaults to overwriting --registry.")
    parser.add_argument("--config", default="configs/local_config.yaml", help="Local config YAML path")
    parser.add_argument(
        "--prepare-fetch",
        action="store_true",
        help="Prepare a no-network fetch plan and print literal ssh/scp commands.",
    )
    parser.add_argument(
        "--merge-fetched",
        action="store_true",
        help="Merge previously fetched probe files into the registry without opening ssh.",
    )
    parser.add_argument(
        "--prepare-terminal-fetch",
        action="store_true",
        help="Prepare one bundled remote evidence archive per completed registry entry.",
    )
    parser.add_argument(
        "--finalize-terminal-fetch",
        action="store_true",
        help="Verify and unpack a completed terminal fetch, update the registry, and write its manifest.",
    )
    parser.add_argument(
        "--keep-terminal-archives",
        action="store_true",
        help="Retain downloaded terminal tarballs after successful verification and extraction.",
    )
    parser.add_argument(
        "--fetched-dir",
        help="Directory holding fetched probe files and the fetch-plan manifest.",
    )
    parser.add_argument(
        "--fetch-plan",
        help="Optional path for the fetch-plan manifest. Defaults to <fetched-dir>/<registry-stem>.fetch_plan.json.",
    )
    parser.add_argument(
        "--missing-stall-checks",
        type=int,
        default=3,
        help="Consecutive no-progress checks before marking a run missing",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100,
        help="Number of timestamp specs to send in each remote summary probe",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    modes = [
        args.prepare_fetch,
        args.merge_fetched,
        args.prepare_terminal_fetch,
        args.finalize_terminal_fetch,
    ]
    if sum(bool(mode) for mode in modes) > 1:
        raise SystemExit(
            "Choose at most one fetch mode: --prepare-fetch, --merge-fetched, "
            "--prepare-terminal-fetch, or --finalize-terminal-fetch."
        )

    registry_path = Path(args.registry)
    output_path = Path(args.output) if args.output else registry_path
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    fetched_dir = Path(args.fetched_dir) if args.fetched_dir else None
    fetch_plan_path = None
    if args.fetch_plan:
        fetch_plan_path = Path(args.fetch_plan)
    elif fetched_dir is not None:
        fetch_plan_path = (
            _default_terminal_fetch_plan_path(registry_path, fetched_dir)
            if args.prepare_terminal_fetch or args.finalize_terminal_fetch
            else _default_fetch_plan_path(registry_path, fetched_dir)
        )

    if args.merge_fetched:
        if fetch_plan_path is None or not fetch_plan_path.is_file():
            raise SystemExit(
                "--merge-fetched requires an existing fetch plan. Pass --fetched-dir or --fetch-plan."
            )
        plan = json.loads(fetch_plan_path.read_text(encoding="utf-8"))
        refreshed = refresh_registry_payload_from_fetched(
            registry,
            plan=plan,
            missing_stall_checks=args.missing_stall_checks,
        )
        output_path.write_text(json.dumps(refreshed, indent=2, sort_keys=True), encoding="utf-8")
        append_variant_status_events(registry, refreshed, registry_path=output_path)
        counts: dict[str, int] = {}
        for entry in refreshed.get("entries", []):
            status = str(entry.get("status", "unknown")).strip() or "unknown"
            counts[status] = counts.get(status, 0) + 1
        summary = ", ".join(f"{status}={counts[status]}" for status in sorted(counts))
        print(f"Updated {output_path} ({summary})")
        return 0

    if args.finalize_terminal_fetch:
        if fetch_plan_path is None or not fetch_plan_path.is_file():
            raise SystemExit(
                "--finalize-terminal-fetch requires an existing terminal fetch plan. "
                "Pass --fetched-dir or --fetch-plan."
            )
        plan = json.loads(fetch_plan_path.read_text(encoding="utf-8"))
        try:
            manifest = finalize_terminal_fetch_plan(
                plan=plan, keep_archives=args.keep_terminal_archives
            )
        except (FileNotFoundError, ValueError, tarfile.TarError) as exc:
            raise SystemExit(str(exc)) from exc
        print(
            f"Completed terminal fetch {manifest['fetched_dir']} "
            f"(entries={len(manifest['entries'])}, files={manifest['file_count']}, "
            f"bytes={manifest['total_bytes']})"
        )
        return 0

    hpc_config = load_hpc_config(args.config)
    host = hpc_config.ssh_host
    remote_repo = _approval_safe_remote_path(str(hpc_config.repo_dir), host=host)
    workspace = registry.get("workspace")
    remote_output_root = None
    remote_output_roots_by_workspace: dict[str, str] = {}
    workspace_id = None
    if isinstance(workspace, Mapping):
        raw_output_root = str(workspace.get("output_root", "")).strip()
        if raw_output_root:
            remote_output_root = _approval_safe_remote_path(raw_output_root, host=host)
        workspace_id = str(workspace.get("workspace_id", "")).strip() or None
    for raw_workspace in registry.get("workspaces", []):
        if not isinstance(raw_workspace, Mapping):
            continue
        workspace_key = str(raw_workspace.get("workspace_id", "")).strip()
        raw_output_root = str(raw_workspace.get("output_root", "")).strip()
        if workspace_key and raw_output_root:
            remote_output_roots_by_workspace[workspace_key] = (
                _approval_safe_remote_path(raw_output_root, host=host)
            )
    submission_id = str(registry.get("submission_id", "")).strip() or None
    transport_id = ".".join(part for part in (workspace_id, submission_id) if part) or None
    remote_user = _remote_user_from_host(host)
    if not remote_user:
        raise SystemExit(f"Could not derive remote user from ssh_host={host!r}")

    if args.prepare_fetch:
        if fetched_dir is None or fetch_plan_path is None:
            raise SystemExit("--prepare-fetch requires --fetched-dir.")
        plan = build_fetch_plan(
            registry_path=registry_path,
            entries=[dict(entry) for entry in registry.get("entries", [])],
            host=host,
            remote_repo=remote_repo,
            remote_user=remote_user,
            fetched_dir=fetched_dir,
            chunk_size=args.chunk_size,
            remote_output_root=remote_output_root,
            remote_output_roots_by_workspace=remote_output_roots_by_workspace,
            transport_id=transport_id,
        )
        _write_text(fetch_plan_path, json.dumps(plan, indent=2, sort_keys=True) + "\n")
        print(f"Prepared fetch plan {fetch_plan_path}")
        for command in plan["commands"]:
            print(command)
        return 0

    if args.prepare_terminal_fetch:
        if fetched_dir is None or fetch_plan_path is None:
            raise SystemExit("--prepare-terminal-fetch requires --fetched-dir.")
        try:
            plan = build_terminal_fetch_plan(
                registry_path=registry_path,
                registry=registry,
                host=host,
                fetched_dir=fetched_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        _write_text(fetch_plan_path, json.dumps(plan, indent=2, sort_keys=True) + "\n")
        print(
            f"Prepared terminal fetch plan {fetch_plan_path} "
            f"(entries={len(plan['entries'])}, commands={len(plan['commands'])})"
        )
        for command in plan["commands"]:
            print(command)
        return 0

    refreshed = refresh_registry_payload(
        registry,
        host=host,
        remote_repo=remote_repo,
        remote_user=remote_user,
        missing_stall_checks=args.missing_stall_checks,
        chunk_size=args.chunk_size,
        remote_output_root=remote_output_root,
    )
    output_path.write_text(json.dumps(refreshed, indent=2, sort_keys=True), encoding="utf-8")
    append_variant_status_events(registry, refreshed, registry_path=output_path)

    counts: dict[str, int] = {}
    for entry in refreshed.get("entries", []):
        status = str(entry.get("status", "unknown")).strip() or "unknown"
        counts[status] = counts.get(status, 0) + 1
    summary = ", ".join(f"{status}={counts[status]}" for status in sorted(counts))
    print(f"Updated {output_path} ({summary})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
