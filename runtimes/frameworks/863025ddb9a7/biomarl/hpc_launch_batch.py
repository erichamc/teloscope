#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Packaged approval-safe HPC runner submission controller."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biomarl.utils.project_env import cuda_extra_for_gpu_type, project_env_path
from biomarl.workspace import (
    _artifact_build_lock,
    _atomic_json_file,
    _python_overlay_wrapper,
    build_environment,
    digest_path,
    environment_plan,
    export_task_capsule,
    export_framework_snapshot,
    import_task_capsule,
    runtime_source_digest,
    validate_identifier,
    verify_environment,
)


_RUN_SUMMARY_RE = re.compile(r"^RUN_SUMMARY idx=(\d+) (\{.*\})$")
_CONTROLLER_PROTOCOL_VERSION = 2
_LEGACY_CONTROLLER_PROTOCOL_VERSION = 1
_LAUNCH_ENVELOPE_SCHEMA_VERSION = 1
_LAUNCH_ENVELOPE_MANIFEST = "_launch/transport_manifest.json"
_LAUNCH_ENVELOPE_REQUEST = "_launch/launch_request.json"
_SPECIAL_CPU_GPU_TYPES = {"", "cpu", "none", "null"}
_SUBMISSION_METADATA_KEY = "_submission"
_REMOTE_STAGE_DIR_SUFFIX = "tmp/biomarl_hpc_launch"
_REMOTE_LAUNCH_START_TIMEOUT_S = 120.0
_REMOTE_LAUNCH_POLL_INTERVAL_S = 0.2
_REMOTE_LAUNCH_SUCCESS_MARKERS = ("Submitit 'slurm' sweep output dir",)
_REMOTE_LAUNCH_FAILURE_MARKERS = (
    "Traceback (most recent call last):",
    "Error executing job with overrides:",
    "ValueError:",
)
_SUBMIT_DEPRECATED_MESSAGE = (
    "The `submit` subcommand is disabled because it wraps ssh inside local Python and "
    "loses the approval-safe top-level `ssh` command shape. Use `prepare-submit` plus "
    "`print-submit-command` instead."
)


@dataclass(frozen=True)
class CapsuleLaunch:
    """Immutable inputs and verified runtime roots for one launch entry."""

    root: str
    manifest_path: str
    manifest_digest: str
    config_path: str
    config_digest: str
    environment_root: str
    environment_id: str
    output_root: str


@dataclass(frozen=True)
class LaunchEntry:
    config_id: str
    expected_run_count: int
    preferred_gpu_type: str
    allow_queue_if_full: bool = True
    variant_id: str | None = None
    run_command: str | None = None
    capsule: CapsuleLaunch | None = None
    hydra_overrides: tuple[str, ...] = ()
    workspace_id: str | None = None

    @property
    def is_capsule(self) -> bool:
        return self.capsule is not None


@dataclass(frozen=True)
class LaunchWorkspace:
    """Remote task-owned roots used by an isolated launch."""

    workspace_id: str
    task_root: str
    environment_root: str
    output_root: str
    local_task_root: str | None = None
    local_framework_root: str | None = None
    canonical_manifest: str | None = None
    environment_id: str | None = None
    framework_root: str | None = None
    base_environment_store: str | None = None
    base_environment_root: str | None = None
    uv_cache_dir: str | None = None
    accelerator: str = "cpu"
    platform_tag: str | None = None
    python_version: str | None = None


@dataclass(frozen=True)
class LaunchRequest:
    schema_version: int
    experiment_slug: str
    wave_label: str
    batch_id: str
    entries: tuple[LaunchEntry, ...]
    workspace: LaunchWorkspace | None = None
    variant_ids: tuple[str, ...] = ()
    fingerprints: Mapping[str, Any] | None = None
    workflow_level: str | None = None
    workspaces: tuple[LaunchWorkspace, ...] = ()


def _request_workspaces(request: LaunchRequest) -> tuple[LaunchWorkspace, ...]:
    if request.workspaces:
        return request.workspaces
    return (request.workspace,) if request.workspace is not None else ()


def _entry_workspace(request: LaunchRequest, entry: LaunchEntry) -> LaunchWorkspace | None:
    workspaces = _request_workspaces(request)
    if entry.workspace_id:
        matches = [
            workspace
            for workspace in workspaces
            if workspace.workspace_id == entry.workspace_id
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Launch entry {entry.config_id!r} names unknown workspace "
                f"{entry.workspace_id!r}."
            )
        return matches[0]
    if len(workspaces) == 1:
        return workspaces[0]
    if workspaces:
        raise ValueError(
            f"Launch entry {entry.config_id!r} must name workspace_id in a multi-task wave."
        )
    return None


@dataclass(frozen=True)
class RemoteRootPolicy:
    """Deployment-owned roots accepted by the fixed remote controller."""

    capsule_roots: tuple[str, ...]
    environment_roots: tuple[str, ...]
    output_roots: tuple[str, ...]


@dataclass(frozen=True)
class GpuAvailability:
    gpu_type: str
    total: int
    allocated: int
    free: int


class TimestampFactory:
    """Generates unique millisecond timestamps for sweep IDs."""

    def __init__(self) -> None:
        self._last: Optional[datetime] = None

    def __call__(self) -> str:
        now = datetime.now()
        if self._last is not None and now <= self._last:
            now = self._last + timedelta(milliseconds=1)
        self._last = now
        return now.strftime("%Y%m%d_%H%M%S%f")[:-3]


def _load_local_config(*, config_path: Path | None = None) -> Mapping[str, Any]:
    import yaml

    cfg_path = config_path or (REPO_ROOT / "configs" / "local_config.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Config must contain a mapping: {cfg_path}")
    return cfg


def _read_local_config_value(key: str, *, config_path: Path | None = None) -> Any:
    cur: Any = _load_local_config(config_path=config_path)
    for part in key.split("."):
        if not isinstance(cur, Mapping) or part not in cur:
            raise KeyError(key)
        cur = cur[part]
    return cur


def _read_local_config(key: str, *, config_path: Path | None = None) -> str:
    cur = _read_local_config_value(key, config_path=config_path)
    return str(cur)


def _read_optional_local_config(
    key: str, *, config_path: Path | None = None
) -> str | None:
    try:
        value = _read_local_config(key, config_path=config_path).strip()
    except KeyError:
        return None
    return value or None


def _load_validator():
    from scripts import prevalidate_hpc_runner_command as validator

    return validator


def _strip_redirections(tokens: Sequence[str]) -> list[str]:
    out: list[str] = []
    for token in tokens:
        if token in {">", "1>", "2>", "<", ">>", "1>>", "2>>", "2>&1"}:
            break
        if token.startswith("1>") or token.startswith("2>"):
            break
        out.append(token)
    return out


def _extract_runner_post_tokens(command: str) -> list[str]:
    validator = _load_validator()
    parsed, errors = validator.parse_runner_command(command)
    if parsed is None or errors:
        detail = "; ".join(errors) if errors else "unknown parse failure"
        raise ValueError(f"Invalid runner command: {detail}")
    tokens = shlex.split(parsed.normalized_command)
    return _strip_redirections(tokens[parsed.runner_index + 1 :])


def _normalize_workspace(raw: Any) -> LaunchWorkspace | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("Launch request `workspace` must be a mapping.")

    def required(name: str) -> str:
        value = str(raw.get(name, "")).strip()
        if not value:
            raise ValueError(f"Launch workspace is missing `{name}`.")
        return value

    workspace_id = required("workspace_id")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", workspace_id):
        raise ValueError(
            "Launch workspace_id may contain only letters, numbers, dot, underscore, and dash."
        )
    environment_id = str(raw.get("environment_id", "")).strip() or None
    if environment_id is not None:
        validate_identifier(environment_id, field="environment_id")
    framework_root = str(raw.get("framework_root", "")).strip() or None
    if framework_root is not None and not Path(framework_root).is_absolute():
        raise ValueError("Launch workspace framework_root must be an absolute path.")
    local_framework_root = str(raw.get("local_framework_root", "")).strip() or None
    if local_framework_root is not None and not Path(local_framework_root).is_absolute():
        raise ValueError("Launch workspace local_framework_root must be an absolute path.")
    base_environment_store = str(raw.get("base_environment_store", "")).strip() or None
    base_environment_root = str(raw.get("base_environment_root", "")).strip() or None
    canonical_manifest = str(raw.get("canonical_manifest", "")).strip() or None
    uv_cache_dir = str(raw.get("uv_cache_dir", "")).strip() or None
    for field_name, value in (
        ("base_environment_store", base_environment_store),
        ("base_environment_root", base_environment_root),
        ("uv_cache_dir", uv_cache_dir),
        ("canonical_manifest", canonical_manifest),
    ):
        if value is not None and not Path(value).is_absolute():
            raise ValueError(f"Launch workspace {field_name} must be an absolute path.")
    return LaunchWorkspace(
        workspace_id=workspace_id,
        task_root=required("task_root"),
        environment_root=required("environment_root"),
        output_root=required("output_root"),
        local_task_root=(str(raw.get("local_task_root", "")).strip() or None),
        local_framework_root=local_framework_root,
        canonical_manifest=canonical_manifest,
        environment_id=environment_id,
        framework_root=framework_root,
        base_environment_store=base_environment_store,
        base_environment_root=base_environment_root,
        uv_cache_dir=uv_cache_dir,
        accelerator=validate_identifier(
            str(raw.get("accelerator", "cpu")), field="accelerator"
        ),
        platform_tag=str(raw.get("platform_tag", "")).strip() or None,
        python_version=str(raw.get("python_version", "")).strip() or None,
    )


def _require_sha256(value: Any, *, field: str) -> str:
    digest = str(value or "").strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise ValueError(f"{field} must be a lowercase sha256 digest.")
    return digest


def _require_relative_path(value: Any, *, field: str) -> str:
    text = str(value or "").strip()
    path = Path(text)
    if not text or path.is_absolute() or ".." in path.parts or path == Path("."):
        raise ValueError(f"{field} must be a non-empty path relative to the capsule root.")
    return path.as_posix()


def _normalize_capsule(raw: Any, *, config_id: str) -> CapsuleLaunch | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"Launch entry `{config_id}` capsule must be a mapping.")

    def required(name: str) -> str:
        value = str(raw.get(name, "")).strip()
        if not value:
            raise ValueError(f"Launch entry `{config_id}` capsule is missing `{name}`.")
        return value

    root = required("root")
    environment_root = required("environment_root")
    output_root = required("output_root")
    for field, value in (
        ("root", root),
        ("environment_root", environment_root),
        ("output_root", output_root),
    ):
        if not Path(value).is_absolute():
            raise ValueError(
                f"Launch entry `{config_id}` capsule `{field}` must be an absolute path."
            )
    environment_id = validate_identifier(
        required("environment_id"), field="environment_id"
    )
    return CapsuleLaunch(
        root=root,
        manifest_path=_require_relative_path(
            raw.get("manifest_path"), field="capsule.manifest_path"
        ),
        manifest_digest=_require_sha256(
            raw.get("manifest_digest"), field="capsule.manifest_digest"
        ),
        config_path=_require_relative_path(
            raw.get("config_path"), field="capsule.config_path"
        ),
        config_digest=_require_sha256(
            raw.get("config_digest"), field="capsule.config_digest"
        ),
        environment_root=environment_root,
        environment_id=environment_id,
        output_root=output_root,
    )


def _normalize_entry(raw: Mapping[str, Any]) -> LaunchEntry:
    config_id = str(raw.get("config_id", "")).strip()
    if not config_id:
        raise ValueError("Launch entry is missing `config_id`.")
    capsule = _normalize_capsule(raw.get("capsule"), config_id=config_id)
    run_command = str(raw.get("run_command", "")).strip() or None
    if capsule is None and run_command is None:
        raise ValueError(
            f"Launch entry `{config_id}` must provide either `capsule` or legacy `run_command`."
        )
    if capsule is not None and "run_command" in raw:
        raise ValueError(
            f"Launch entry `{config_id}` capsule form may not select a `run_command`."
        )
    if capsule is not None:
        forbidden = sorted(
            key
            for key in ("command", "executable", "shell_command", "worker_executable")
            if key in raw
        )
        if forbidden:
            raise ValueError(
                f"Launch entry `{config_id}` capsule form rejects executable fields: "
                + ", ".join(forbidden)
            )
    expected_run_count = int(raw.get("expected_run_count", 0))
    if expected_run_count <= 0:
        raise ValueError(
            f"Launch entry `{config_id}` must set `expected_run_count` to a positive integer."
        )
    preferred_gpu_type = str(raw.get("preferred_gpu_type", "")).strip()
    if not preferred_gpu_type:
        raise ValueError(f"Launch entry `{config_id}` is missing `preferred_gpu_type`.")
    allow_queue_raw = raw.get("allow_queue_if_full", True)
    if isinstance(allow_queue_raw, bool):
        allow_queue_if_full = allow_queue_raw
    else:
        raise ValueError(
            f"Launch entry `{config_id}` must set `allow_queue_if_full` to a JSON boolean."
        )

    variant_id = str(raw.get("variant_id", "")).strip() or None
    if variant_id is not None:
        validate_identifier(variant_id, field="variant_id")
    overrides_raw = raw.get("hydra_overrides", [])
    if not isinstance(overrides_raw, Sequence) or isinstance(overrides_raw, (str, bytes)):
        raise ValueError(f"Launch entry `{config_id}` hydra_overrides must be an argv array.")
    hydra_overrides = tuple(str(value) for value in overrides_raw)
    if capsule is None and hydra_overrides:
        raise ValueError(
            f"Launch entry `{config_id}` legacy form carries overrides inside run_command."
        )
    for override in hydra_overrides:
        if not override or "\x00" in override or "\n" in override or override.startswith("-"):
            raise ValueError(
                f"Launch entry `{config_id}` contains an invalid Hydra override argv item."
            )
        key = override.split("=", 1)[0].lstrip("+")
        allowed_hydra_keys = {
            "hydra/launcher",
            "hydra.launcher.partition",
            "hydra.launcher.qos",
            "hydra.launcher.account",
            "hydra.launcher.constraint",
            "hydra.launcher.timeout_min",
            "hydra.launcher.max_num_timeout",
            "hydra.launcher.array_parallelism",
            "hydra.launcher.nodes",
            "hydra.launcher.tasks_per_node",
            "hydra.launcher.gpus_per_node",
            "hydra.launcher.cpus_per_task",
            "hydra.launcher.additional_parameters.mem",
            "hydra.launcher.additional_parameters.gres",
            "hydra.launcher.additional_parameters.hint",
            "hydra.launcher.additional_parameters.exclude",
        }
        if key.startswith("hydra") and key not in allowed_hydra_keys:
            raise ValueError(
                f"Launch entry `{config_id}` may not override controller-owned Hydra key `{key}`."
            )
        if key == "hydra/launcher" and override.split("=", 1)[-1] != "submitit_biomarl":
            raise ValueError(
                f"Launch entry `{config_id}` must use hydra/launcher=submitit_biomarl."
            )
        if key in {"runner_config_file", "experiment_file", "run.artifact_root"}:
            raise ValueError(
                f"Launch entry `{config_id}` may not redirect execution through `{key}`."
            )
    workspace_id = str(raw.get("workspace_id", "")).strip() or None
    if workspace_id is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", workspace_id):
        raise ValueError(
            f"Launch entry `{config_id}` workspace_id contains invalid characters."
        )
    return LaunchEntry(
        config_id=config_id,
        variant_id=variant_id,
        run_command=run_command,
        capsule=capsule,
        hydra_overrides=hydra_overrides,
        expected_run_count=expected_run_count,
        preferred_gpu_type=preferred_gpu_type,
        allow_queue_if_full=allow_queue_if_full,
        workspace_id=workspace_id,
    )


def _validate_and_normalize_entry(
    raw: Mapping[str, Any], *, repo_root: Path | None = None
) -> LaunchEntry:
    validator = _load_validator()
    entry = _normalize_entry(raw)
    if entry.is_capsule:
        return entry
    assert entry.run_command is not None
    report = validator.prevalidate_command(
        entry.run_command, repo_root=repo_root or REPO_ROOT
    )
    if report.errors:
        raise ValueError(
            f"Launch entry `{entry.config_id}` failed prevalidation: {'; '.join(report.errors)}"
        )

    return LaunchEntry(
        config_id=entry.config_id,
        variant_id=entry.variant_id,
        run_command=report.normalized_command,
        capsule=None,
        hydra_overrides=(),
        expected_run_count=entry.expected_run_count,
        preferred_gpu_type=entry.preferred_gpu_type,
        allow_queue_if_full=entry.allow_queue_if_full,
        workspace_id=entry.workspace_id,
    )


def _request_from_raw(raw: Mapping[str, Any], *, validate_commands: bool) -> LaunchRequest:
    schema_version = int(raw.get("schema_version", 0))
    if schema_version not in {1, 2}:
        raise ValueError(f"Unsupported schema_version={schema_version!r}; expected 1 or 2.")
    workflow_level = str(raw.get("workflow_level", "")).strip() or None
    if schema_version == 2 and workflow_level not in {"dev", "canonical"}:
        raise ValueError("Schema-v2 launch requests require workflow_level=dev or canonical.")
    experiment_slug = str(raw.get("experiment_slug", "")).strip()
    wave_label = str(raw.get("wave_label", "")).strip()
    batch_id = str(raw.get("batch_id", "")).strip()
    if not experiment_slug:
        raise ValueError("Launch request is missing `experiment_slug`.")
    if not wave_label:
        raise ValueError("Launch request is missing `wave_label`.")
    if not batch_id:
        raise ValueError("Launch request is missing `batch_id`.")
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, list) or not entries_raw:
        raise ValueError("Launch request must include a non-empty `entries` list.")
    workspace = _normalize_workspace(raw.get("workspace"))
    workspaces_raw = raw.get("workspaces", [])
    if not isinstance(workspaces_raw, Sequence) or isinstance(
        workspaces_raw, (str, bytes)
    ):
        raise ValueError("Launch request workspaces must be a sequence.")
    workspaces = tuple(_normalize_workspace(item) for item in workspaces_raw)
    if any(item is None for item in workspaces):
        raise ValueError("Launch request workspaces may not contain null entries.")
    normalized_workspaces = tuple(item for item in workspaces if item is not None)
    workspace_ids = [item.workspace_id for item in normalized_workspaces]
    if len(workspace_ids) != len(set(workspace_ids)):
        raise ValueError("Launch request workspace IDs must be unique.")
    if workspace is not None and normalized_workspaces:
        raise ValueError("Use either workspace or workspaces, not both.")
    validation_root = (
        Path(workspace.local_task_root).expanduser().resolve()
        if workspace is not None and workspace.local_task_root
        else REPO_ROOT
    )
    entries = tuple(
        _validate_and_normalize_entry(entry, repo_root=validation_root)
        if validate_commands
        else _normalize_entry(entry)
        for entry in entries_raw
    )
    variant_ids_raw = raw.get("variant_ids", [])
    if not isinstance(variant_ids_raw, Sequence) or isinstance(variant_ids_raw, (str, bytes)):
        raise ValueError("Launch request variant_ids must be a sequence.")
    variant_ids = tuple(
        validate_identifier(value, field="variant_ids")
        for value in variant_ids_raw
        if str(value).strip()
    )
    fingerprints = raw.get("fingerprints")
    if fingerprints is not None and not isinstance(fingerprints, Mapping):
        raise ValueError("Launch request fingerprints must be a mapping.")
    return LaunchRequest(
        schema_version=schema_version,
        experiment_slug=experiment_slug,
        wave_label=wave_label,
        batch_id=batch_id,
        entries=entries,
        workspace=workspace,
        variant_ids=variant_ids,
        fingerprints=dict(fingerprints) if fingerprints is not None else None,
        workflow_level=workflow_level,
        workspaces=normalized_workspaces,
    )


def load_launch_request(path: Path) -> LaunchRequest:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return _request_from_raw(raw, validate_commands=True)


def _request_to_dict(request: LaunchRequest) -> dict[str, Any]:
    def entry_dict(entry: LaunchEntry) -> dict[str, Any]:
        result: dict[str, Any] = {
            "config_id": entry.config_id,
            "expected_run_count": entry.expected_run_count,
            "preferred_gpu_type": entry.preferred_gpu_type,
            "allow_queue_if_full": entry.allow_queue_if_full,
            **({"variant_id": entry.variant_id} if entry.variant_id else {}),
            **({"workspace_id": entry.workspace_id} if entry.workspace_id else {}),
        }
        if entry.capsule is not None:
            result["capsule"] = {
                "root": entry.capsule.root,
                "manifest_path": entry.capsule.manifest_path,
                "manifest_digest": entry.capsule.manifest_digest,
                "config_path": entry.capsule.config_path,
                "config_digest": entry.capsule.config_digest,
                "environment_root": entry.capsule.environment_root,
                "environment_id": entry.capsule.environment_id,
                "output_root": entry.capsule.output_root,
            }
            result["hydra_overrides"] = list(entry.hydra_overrides)
        else:
            result["run_command"] = entry.run_command
        return result

    result = {
        "schema_version": request.schema_version,
        "experiment_slug": request.experiment_slug,
        "wave_label": request.wave_label,
        "batch_id": request.batch_id,
        "entries": [entry_dict(entry) for entry in request.entries],
    }
    if request.workflow_level is not None:
        result["workflow_level"] = request.workflow_level
    if request.workspace is not None:
        result["workspace"] = {
            "workspace_id": request.workspace.workspace_id,
            "task_root": request.workspace.task_root,
            "environment_root": request.workspace.environment_root,
            "output_root": request.workspace.output_root,
            **(
                {"local_task_root": request.workspace.local_task_root}
                if request.workspace.local_task_root
                else {}
            ),
            **(
                {"local_framework_root": request.workspace.local_framework_root}
                if request.workspace.local_framework_root
                else {}
            ),
            **(
                {"canonical_manifest": request.workspace.canonical_manifest}
                if request.workspace.canonical_manifest
                else {}
            ),
            **(
                {"environment_id": request.workspace.environment_id}
                if request.workspace.environment_id
                else {}
            ),
            **(
                {"framework_root": request.workspace.framework_root}
                if request.workspace.framework_root
                else {}
            ),
            **(
                {"base_environment_store": request.workspace.base_environment_store}
                if request.workspace.base_environment_store
                else {}
            ),
            **(
                {"base_environment_root": request.workspace.base_environment_root}
                if request.workspace.base_environment_root
                else {}
            ),
            **(
                {"uv_cache_dir": request.workspace.uv_cache_dir}
                if request.workspace.uv_cache_dir
                else {}
            ),
            "accelerator": request.workspace.accelerator,
            **(
                {"platform_tag": request.workspace.platform_tag}
                if request.workspace.platform_tag
                else {}
            ),
            **(
                {"python_version": request.workspace.python_version}
                if request.workspace.python_version
                else {}
            ),
        }
    if request.workspaces:
        result["workspaces"] = [
            _request_to_dict(
                LaunchRequest(
                    schema_version=request.schema_version,
                    experiment_slug=request.experiment_slug,
                    wave_label=request.wave_label,
                    batch_id=request.batch_id,
                    entries=(),
                    workspace=workspace,
                )
            )["workspace"]
            for workspace in request.workspaces
        ]
    if request.variant_ids:
        result["variant_ids"] = list(request.variant_ids)
    if request.fingerprints is not None:
        result["fingerprints"] = dict(request.fingerprints)
    return result


def compose_launch_requests(
    request_paths: Sequence[Path],
    *,
    batch_id: str,
    wave_label: str | None = None,
) -> LaunchRequest:
    """Combine ready requests, including different tasks, into one HPC wave."""
    paths = [Path(path).expanduser().resolve() for path in request_paths]
    if len(paths) < 2:
        raise ValueError("A batch launch requires at least two request paths.")
    requests = [load_launch_request(path) for path in paths]
    first = requests[0]
    if any(not _request_workspaces(request) for request in requests):
        raise ValueError("Batch launch requires workspace-bound requests.")
    levels = {request.workflow_level for request in requests}
    if len(levels) != 1:
        raise ValueError("A launch wave may not mix dev, canonical, and legacy requests.")
    workspaces_by_id: dict[str, LaunchWorkspace] = {}
    normalized_entries: list[LaunchEntry] = []
    for request in requests:
        for workspace in _request_workspaces(request):
            prior = workspaces_by_id.get(workspace.workspace_id)
            if prior is not None and prior != workspace:
                raise ValueError(
                    f"Workspace {workspace.workspace_id!r} has conflicting definitions."
                )
            workspaces_by_id[workspace.workspace_id] = workspace
        for entry in request.entries:
            workspace = _entry_workspace(request, entry)
            normalized_entries.append(
                entry
                if entry.workspace_id is not None or workspace is None
                else replace(entry, workspace_id=workspace.workspace_id)
            )

    entries = tuple(normalized_entries)
    config_ids = [entry.config_id for entry in entries]
    duplicates = sorted(
        config_id for config_id in set(config_ids) if config_ids.count(config_id) > 1
    )
    if duplicates:
        raise ValueError(f"Batch launch config_id values must be unique: {duplicates}")

    variant_ids: list[str] = []
    for request in requests:
        candidates = request.variant_ids or tuple(
            entry.variant_id for entry in request.entries if entry.variant_id
        )
        for variant_id in candidates:
            if variant_id not in variant_ids:
                variant_ids.append(variant_id)

    fingerprints: Mapping[str, Any] | None
    if all(request.fingerprints == first.fingerprints for request in requests[1:]):
        fingerprints = first.fingerprints
    else:
        fingerprints = {
            "by_config_id": {
                entry.config_id: dict(request.fingerprints or {})
                for request in requests
                for entry in request.entries
            }
        }
    resolved_batch_id = str(batch_id).strip()
    if not resolved_batch_id:
        raise ValueError("batch_id must not be empty")
    return LaunchRequest(
        schema_version=2 if first.workflow_level else 1,
        experiment_slug=(
            first.experiment_slug
            if all(item.experiment_slug == first.experiment_slug for item in requests)
            else "multi-task"
        ),
        wave_label=str(wave_label or resolved_batch_id).strip(),
        batch_id=resolved_batch_id,
        entries=entries,
        workspace=(
            next(iter(workspaces_by_id.values()))
            if len(workspaces_by_id) == 1
            else None
        ),
        variant_ids=tuple(variant_ids),
        fingerprints=fingerprints,
        workflow_level=first.workflow_level,
        workspaces=(
            tuple(workspaces_by_id.values()) if len(workspaces_by_id) > 1 else ()
        ),
    )


def write_composed_launch_request(
    request_paths: Sequence[Path],
    *,
    output_path: Path,
    batch_id: str,
    wave_label: str | None = None,
) -> LaunchRequest:
    """Atomically persist one same-workspace multi-entry launch request."""
    request = compose_launch_requests(
        request_paths,
        batch_id=batch_id,
        wave_label=wave_label,
    )
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(_request_to_dict(request), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    return request


def _root_values(value: Any, *, field: str) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{field} must be a non-empty sequence of absolute paths.")
    roots = tuple(str(item).strip() for item in value)
    if any(not root or not Path(root).is_absolute() for root in roots):
        raise ValueError(f"{field} must contain only absolute paths.")
    return roots


def load_remote_root_policy(
    *, config_path: Path | None = None
) -> RemoteRootPolicy:
    """Load deployment-owned path allowlists for typed capsule requests."""
    return RemoteRootPolicy(
        capsule_roots=_root_values(
            _read_local_config_value("hpc.capsule_roots", config_path=config_path),
            field="hpc.capsule_roots",
        ),
        environment_roots=_root_values(
            _read_local_config_value("hpc.environment_roots", config_path=config_path),
            field="hpc.environment_roots",
        ),
        output_roots=_root_values(
            _read_local_config_value("hpc.output_roots", config_path=config_path),
            field="hpc.output_roots",
        ),
    )


def _resolved_under(value: str, roots: Sequence[str], *, field: str) -> Path:
    resolved = Path(value).expanduser().resolve()
    allowed = [Path(root).expanduser().resolve() for root in roots]
    if not any(resolved == root or root in resolved.parents for root in allowed):
        raise ValueError(
            f"{field} `{resolved}` is outside the controller's configured roots."
        )
    return resolved


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def verify_capsule_entry(
    entry: LaunchEntry,
    *,
    root_policy: RemoteRootPolicy,
) -> dict[str, Any]:
    """Validate all immutable capsule files before scheduler submission."""
    capsule = entry.capsule
    if capsule is None:
        raise ValueError("verify_capsule_entry requires a typed capsule entry.")
    root = _resolved_under(
        capsule.root, root_policy.capsule_roots, field="capsule.root"
    )
    environment_root = _resolved_under(
        capsule.environment_root,
        root_policy.environment_roots,
        field="capsule.environment_root",
    )
    output_root = _resolved_under(
        capsule.output_root, root_policy.output_roots, field="capsule.output_root"
    )
    manifest_path = (root / capsule.manifest_path).resolve()
    config_path = (root / capsule.config_path).resolve()
    for field, path in (
        ("capsule.manifest_path", manifest_path),
        ("capsule.config_path", config_path),
    ):
        if path != root and root not in path.parents:
            raise ValueError(f"{field} escapes capsule.root after path resolution.")
        if not path.is_file():
            raise FileNotFoundError(f"{field} does not exist: {path}")
    actual_manifest_digest = _file_digest(manifest_path)
    if actual_manifest_digest != capsule.manifest_digest:
        raise ValueError(
            f"Capsule manifest digest mismatch: expected {capsule.manifest_digest}, "
            f"observed {actual_manifest_digest}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping) or int(manifest.get("schema_version", 0)) != 1:
        raise ValueError("Capsule manifest must be a schema_version=1 mapping.")
    inventory = manifest.get("inventory")
    if not isinstance(inventory, list) or not inventory:
        raise ValueError("Capsule manifest inventory must be a non-empty list.")

    aggregate = hashlib.sha256()
    inventory_by_path: dict[str, str] = {}
    for raw_record in inventory:
        if not isinstance(raw_record, Mapping):
            raise ValueError("Capsule manifest inventory records must be mappings.")
        relative = _require_relative_path(
            raw_record.get("path"), field="capsule.inventory.path"
        )
        expected = _require_sha256(
            raw_record.get("digest"), field=f"capsule.inventory[{relative}].digest"
        )
        file_path = (root / relative).resolve()
        if file_path != root and root not in file_path.parents:
            raise ValueError(f"Capsule inventory path escapes root: {relative}")
        if not file_path.is_file():
            raise FileNotFoundError(f"Capsule inventory file is missing: {file_path}")
        observed = _file_digest(file_path)
        if observed != expected:
            raise ValueError(
                f"Capsule inventory digest mismatch for {relative}: "
                f"expected {expected}, observed {observed}."
            )
        inventory_by_path[relative] = observed
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(observed.encode("ascii"))
        aggregate.update(b"\n")
    expected_bundle = _require_sha256(
        manifest.get("bundle_digest"), field="capsule.bundle_digest"
    )
    observed_bundle = f"sha256:{aggregate.hexdigest()}"
    if observed_bundle != expected_bundle:
        raise ValueError(
            f"Capsule bundle digest mismatch: expected {expected_bundle}, "
            f"observed {observed_bundle}."
        )
    observed_config = inventory_by_path.get(capsule.config_path)
    if observed_config is None:
        raise ValueError("Capsule config_path is not present in the manifest inventory.")
    if observed_config != capsule.config_digest:
        raise ValueError(
            f"Capsule config digest mismatch: expected {capsule.config_digest}, "
            f"observed {observed_config}."
        )
    manifest_config = manifest.get("config")
    if isinstance(manifest_config, Mapping):
        if str(manifest_config.get("path", "")) != capsule.config_path:
            raise ValueError("Capsule manifest config path does not match the request.")
        if str(manifest_config.get("digest", "")) != capsule.config_digest:
            raise ValueError("Capsule manifest config digest does not match the request.")
    manifest_environment = manifest.get("environment")
    if isinstance(manifest_environment, Mapping):
        if (
            manifest_environment.get("guarantee") != "none"
            and str(manifest_environment.get("id", "")) != capsule.environment_id
        ):
            raise ValueError("Capsule environment identity does not match the request.")
    worker = environment_root / "bin" / "biomarl-train"
    if not worker.is_file() or not os.access(worker, os.X_OK):
        raise FileNotFoundError(
            f"Verified environment has no executable biomarl-train entrypoint: {worker}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    return {
        "root": str(root),
        "manifest_path": str(manifest_path),
        "manifest_digest": actual_manifest_digest,
        "bundle_digest": observed_bundle,
        "config_path": str(config_path),
        "config_digest": observed_config,
        "environment_root": str(environment_root),
        "environment_id": capsule.environment_id,
        "output_root": str(output_root),
    }


def validate_capsule_roots(
    request: LaunchRequest, *, root_policy: RemoteRootPolicy
) -> None:
    """Reject typed paths outside deployment roots without touching remote files."""
    for entry in request.entries:
        capsule = entry.capsule
        if capsule is None:
            continue
        _resolved_under(capsule.root, root_policy.capsule_roots, field="capsule.root")
        _resolved_under(
            capsule.environment_root,
            root_policy.environment_roots,
            field="capsule.environment_root",
        )
        _resolved_under(
            capsule.output_root, root_policy.output_roots, field="capsule.output_root"
        )


def _remote_user_from_host(host: str) -> str | None:
    if "@" not in host:
        return None
    user, _ = host.split("@", 1)
    user = user.strip()
    return user or None


def _approval_safe_remote_path(path: str, *, host: str | None) -> str:
    value = path.strip()
    if host is None or not value.startswith("~"):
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


def _remote_stage_dir(*, host: str | None) -> str:
    user = _remote_user_from_host(host or "")
    if user:
        return f"/home/{user}/{_REMOTE_STAGE_DIR_SUFFIX}"
    return f"/{_REMOTE_STAGE_DIR_SUFFIX}"


def build_remote_controller_argv(
    *,
    remote_repo: str,
    uv_bin: str,
    host: str | None = None,
    python_bin: str | None = None,
) -> list[str]:
    transport_repo = _approval_safe_remote_path(remote_repo, host=host)
    # Controller startup is a warm-path operation.  It must not invoke `uv run`,
    # which can inspect or mutate the shared deployment environment and races
    # when independent batches start together.  `uv_bin` remains in this public
    # signature because remote-submit still passes it to legacy worker paths.
    controller_python = python_bin or f"{transport_repo}/.venv/bin/python"
    transport_python = _approval_safe_remote_path(controller_python, host=host)
    return [
        transport_python,
        f"{transport_repo}/scripts/hpc_launch_batch.py",
    ]


def build_remote_submit_argv(
    *,
    remote_repo: str,
    uv_bin: str,
    host: str | None = None,
    python_bin: str | None = None,
) -> list[str]:
    transport_repo = _approval_safe_remote_path(remote_repo, host=host)
    transport_uv_bin = _approval_safe_remote_path(uv_bin, host=host)
    return [
        *build_remote_controller_argv(
            remote_repo=remote_repo,
            uv_bin=uv_bin,
            host=host,
            python_bin=python_bin,
        ),
        "remote-submit",
        "--remote-repo",
        transport_repo,
        "--uv-bin",
        transport_uv_bin,
    ]


def build_remote_submit_command(
    *,
    remote_repo: str,
    uv_bin: str,
    host: str | None = None,
    python_bin: str | None = None,
) -> str:
    return shlex.join(
        build_remote_submit_argv(
            remote_repo=remote_repo,
            uv_bin=uv_bin,
            host=host,
            python_bin=python_bin,
        )
    )


def build_ssh_submit_argv(
    *, host: str, remote_repo: str, uv_bin: str, python_bin: str | None = None
) -> list[str]:
    return [
        "ssh",
        host,
        *build_remote_submit_argv(
            remote_repo=remote_repo,
            uv_bin=uv_bin,
            host=host,
            python_bin=python_bin,
        ),
    ]


def build_ssh_submit_command(
    *, host: str, remote_repo: str, uv_bin: str, python_bin: str | None = None
) -> str:
    return shlex.join(
        build_ssh_submit_argv(
            host=host,
            remote_repo=remote_repo,
            uv_bin=uv_bin,
            python_bin=python_bin,
        )
    )


def _sanitize_transport_label(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    sanitized = sanitized.strip("._")
    return sanitized or "submission"


def build_prepared_submission(
    request: LaunchRequest,
    *,
    host: str,
    remote_repo: str,
    uv_bin: str,
    controller_python: str | None = None,
    submission_id: str | None = None,
) -> dict[str, Any]:
    prepared = _request_to_dict(request)
    ssh_submit_argv = build_ssh_submit_argv(
        host=host,
        remote_repo=remote_repo,
        uv_bin=uv_bin,
        python_bin=controller_python,
    )
    controller_argv = build_remote_controller_argv(
        remote_repo=remote_repo,
        uv_bin=uv_bin,
        host=host,
        python_bin=controller_python,
    )
    prepared[_SUBMISSION_METADATA_KEY] = {
        "host": host,
        "remote_repo": remote_repo,
        "uv_bin": uv_bin,
        "controller_python": controller_python,
        "submission_id": submission_id or uuid.uuid4().hex,
        "remote_controller_argv": controller_argv,
        "remote_submit_command": build_remote_submit_command(
            remote_repo=remote_repo,
            uv_bin=uv_bin,
            host=host,
            python_bin=controller_python,
        ),
        "ssh_submit_command": build_ssh_submit_command(
            host=host,
            remote_repo=remote_repo,
            uv_bin=uv_bin,
            python_bin=controller_python,
        ),
        "ssh_submit_prefix_rule": ssh_submit_argv,
    }
    return prepared


def prepare_submit(
    request_path: Path,
    prepared_path: Path,
    *,
    local_config_path: Path | None = None,
) -> dict[str, Any]:
    request = load_launch_request(request_path)
    if any(entry.is_capsule for entry in request.entries):
        validate_capsule_roots(
            request,
            root_policy=load_remote_root_policy(config_path=local_config_path),
        )
    host = _read_local_config("hpc.ssh_host", config_path=local_config_path)
    remote_repo = _read_local_config("hpc.repo_dir", config_path=local_config_path)
    uv_bin = _read_local_config("hpc.uv_bin", config_path=local_config_path)
    controller_python = _read_optional_local_config(
        "hpc.controller_python", config_path=local_config_path
    )
    prepared = build_prepared_submission(
        request,
        host=host,
        remote_repo=remote_repo,
        uv_bin=uv_bin,
        controller_python=controller_python,
    )
    prepared_path.parent.mkdir(parents=True, exist_ok=True)
    prepared_path.write_text(json.dumps(prepared, indent=2, sort_keys=True), encoding="utf-8")
    return prepared


def load_prepared_submission(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    request = _request_from_raw(raw, validate_commands=False)
    metadata = raw.get(_SUBMISSION_METADATA_KEY)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Prepared submission is missing `{_SUBMISSION_METADATA_KEY}` metadata.")
    host = str(metadata.get("host", "")).strip()
    remote_repo = str(metadata.get("remote_repo", "")).strip()
    uv_bin = str(metadata.get("uv_bin", "")).strip()
    submission_id = str(metadata.get("submission_id", "")).strip()
    controller_python = str(metadata.get("controller_python", "")).strip() or None
    if not host or not remote_repo or not uv_bin:
        raise ValueError(
            f"Prepared submission `{path}` must include host, remote_repo, and uv_bin metadata."
        )
    return build_prepared_submission(
        request,
        host=host,
        remote_repo=remote_repo,
        uv_bin=uv_bin,
        controller_python=controller_python,
        submission_id=submission_id or None,
    )


def _root_policy_to_dict(policy: RemoteRootPolicy) -> dict[str, list[str]]:
    return {
        "capsule_roots": list(policy.capsule_roots),
        "environment_roots": list(policy.environment_roots),
        "output_roots": list(policy.output_roots),
    }


def _root_policy_from_raw(raw: Any) -> RemoteRootPolicy:
    if not isinstance(raw, Mapping):
        raise ValueError("Launch envelope root_policy must be a mapping.")
    return RemoteRootPolicy(
        capsule_roots=_root_values(
            raw.get("capsule_roots"), field="root_policy.capsule_roots"
        ),
        environment_roots=_root_values(
            raw.get("environment_roots"), field="root_policy.environment_roots"
        ),
        output_roots=_root_values(
            raw.get("output_roots"), field="root_policy.output_roots"
        ),
    )


def _controller_envelope_sources() -> dict[str, bytes]:
    """Return the minimal controller runtime embedded in every typed launch."""
    sources = {
        "biomarl/hpc_launch_batch.py": REPO_ROOT / "biomarl" / "hpc_launch_batch.py",
        "biomarl/__init__.py": REPO_ROOT / "biomarl" / "__init__.py",
        "biomarl/workspace.py": REPO_ROOT / "biomarl" / "workspace.py",
        "biomarl/utils/project_env.py": (
            REPO_ROOT / "biomarl" / "utils" / "project_env.py"
        ),
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Cannot build the self-contained launch controller; missing: "
            + ", ".join(missing)
        )
    return {
        "__main__.py": (
            b"from biomarl.hpc_launch_batch import main\n"
            b"raise SystemExit(main())\n"
        ),
        "biomarl/utils/__init__.py": b"",
        **{name: path.read_bytes() for name, path in sources.items()},
    }


def build_launch_envelope(
    *,
    request: LaunchRequest,
    output_path: Path,
    root_policy: RemoteRootPolicy,
) -> dict[str, Any]:
    """Build one executable payload containing controller, request, and capsules."""
    workspaces = _request_workspaces(request)
    if not workspaces or any(not workspace.local_task_root for workspace in workspaces):
        raise ValueError(
            "Self-contained launch transport requires every local task root."
        )
    for workspace in workspaces:
        local_task_root = Path(str(workspace.local_task_root)).expanduser().resolve()
        if not local_task_root.is_dir():
            raise FileNotFoundError(
                f"Local task root for launch envelope does not exist: {local_task_root}"
            )
    typed_entries = [entry for entry in request.entries if entry.capsule is not None]
    if len(typed_entries) != len(request.entries):
        raise ValueError("Launch envelopes require typed capsule entries only.")

    request_bytes = (
        json.dumps(_request_to_dict(request), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    request_digest = f"sha256:{hashlib.sha256(request_bytes).hexdigest()}"
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_suffix(output.suffix + f".{uuid.uuid4().hex}.tmp")
    capsule_records: list[dict[str, str]] = []
    framework_records: list[dict[str, str]] = []
    canonical_records: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="biomarl-launch-envelope-") as temp_text:
        temp_root = Path(temp_text)
        if request.workflow_level == "canonical":
            for workspace in workspaces:
                if not workspace.canonical_manifest:
                    raise ValueError(
                        "Canonical launch envelopes require canonical_manifest."
                    )
                canonical_manifest = Path(
                    workspace.canonical_manifest
                ).expanduser().resolve()
                canonical_bytes = canonical_manifest.read_bytes()
                canonical_document = json.loads(canonical_bytes)
                if (
                    not isinstance(canonical_document, Mapping)
                    or canonical_document.get("workflow_level") != "canonical"
                ):
                    raise ValueError("Canonical launch manifest is invalid.")
                store = Path(
                    str(canonical_document.get("artifact_store", ""))
                ).expanduser().resolve()
                artifacts = canonical_document.get("artifacts")
                if not isinstance(artifacts, Mapping):
                    raise ValueError("Canonical launch manifest has no artifacts.")
                captured: dict[str, Any] = {}
                for artifact_name in (
                    "task",
                    "framework",
                    "runtime_environment",
                    "base_environment",
                ):
                    raw_artifact = artifacts.get(artifact_name)
                    if not isinstance(raw_artifact, Mapping):
                        raise ValueError(
                            f"Canonical manifest is missing {artifact_name}."
                        )
                    blob = (store / str(raw_artifact.get("blob", ""))).resolve()
                    if blob != store and store not in blob.parents:
                        raise ValueError("Canonical artifact path escapes its store.")
                    expected_digest = _require_sha256(
                        raw_artifact.get("digest"),
                        field=f"canonical.artifacts.{artifact_name}.digest",
                    )
                    if _file_digest(blob) != expected_digest:
                        raise ValueError(
                            f"Canonical artifact {artifact_name} digest mismatch."
                        )
                    member = (
                        f"_launch/canonical/{workspace.workspace_id}/"
                        f"{artifact_name}.blob"
                    )
                    captured[artifact_name] = {
                        **dict(raw_artifact),
                        "path": member,
                        "local_blob": str(blob),
                    }
                canonical_records.append(
                    {
                        "workspace_id": workspace.workspace_id,
                        "manifest_path": (
                            f"_launch/canonical/{workspace.workspace_id}/manifest.json"
                        ),
                        "manifest_digest": (
                            "sha256:" + hashlib.sha256(canonical_bytes).hexdigest()
                        ),
                        "local_manifest": str(canonical_manifest),
                        "artifacts": captured,
                    }
                )
        if request.workflow_level == "dev":
            seen_framework_roots: set[str] = set()
            for workspace in workspaces:
                if not workspace.local_framework_root or not workspace.framework_root:
                    raise ValueError(
                        "Dev launch envelopes require local and remote framework roots."
                    )
                if workspace.framework_root in seen_framework_roots:
                    continue
                seen_framework_roots.add(workspace.framework_root)
                local_framework = Path(
                    workspace.local_framework_root
                ).expanduser().resolve()
                framework_digest = runtime_source_digest(local_framework)
                framework_token = framework_digest.split(":", 1)[1]
                framework_member = f"_launch/frameworks/{framework_token}.tar.gz"
                framework_archive = temp_root / f"framework-{framework_token}.tar.gz"
                export_framework_snapshot(
                    framework_root=local_framework,
                    archive_path=framework_archive,
                    archive_root_name=Path(workspace.framework_root).name,
                )
                framework_records.append(
                    {
                        "path": framework_member,
                        "digest": _file_digest(framework_archive),
                        "runtime_source_digest": framework_digest,
                        "remote_root": workspace.framework_root,
                        "local_archive": str(framework_archive),
                    }
                )
        seen_variants: set[str] = set()
        for entry in typed_entries if request.workflow_level != "canonical" else ():
            if not entry.variant_id:
                raise ValueError(
                    f"Typed launch entry {entry.config_id!r} is missing variant_id."
                )
            if entry.variant_id in seen_variants:
                raise ValueError(
                    f"Launch envelope contains duplicate variant_id {entry.variant_id!r}."
                )
            seen_variants.add(entry.variant_id)
            assert entry.capsule is not None
            entry_workspace = _entry_workspace(request, entry)
            if entry_workspace is None or not entry_workspace.local_task_root:
                raise ValueError(
                    f"Launch entry {entry.config_id!r} has no local task workspace."
                )
            local_task_root = Path(
                entry_workspace.local_task_root
            ).expanduser().resolve()
            archive_name = f"_launch/capsules/{entry.variant_id}.tar.gz"
            archive = temp_root / f"{entry.variant_id}.tar.gz"
            export_task_capsule(
                task_root=local_task_root,
                archive_path=archive,
                variant=entry.variant_id,
                strict=request.workflow_level != "dev",
            )
            capsule_records.append(
                {
                    "variant_id": entry.variant_id,
                    "path": archive_name,
                    "digest": _file_digest(archive),
                    "remote_task_root": entry.capsule.root,
                    "local_archive": str(archive),
                }
            )

        manifest = {
            "schema_version": _LAUNCH_ENVELOPE_SCHEMA_VERSION,
            "controller_protocol": _CONTROLLER_PROTOCOL_VERSION,
            "request": {
                "path": _LAUNCH_ENVELOPE_REQUEST,
                "digest": request_digest,
            },
            "capsules": [
                {key: value for key, value in record.items() if key != "local_archive"}
                for record in capsule_records
            ],
            "frameworks": [
                {key: value for key, value in record.items() if key != "local_archive"}
                for record in framework_records
            ],
            "canonicals": [
                {
                    **{
                        key: value
                        for key, value in record.items()
                        if key not in {"local_manifest", "artifacts"}
                    },
                    "artifacts": {
                        name: {
                            key: value
                            for key, value in artifact.items()
                            if key != "local_blob"
                        }
                        for name, artifact in record["artifacts"].items()
                    },
                }
                for record in canonical_records
            ],
            "root_policy": _root_policy_to_dict(root_policy),
        }
        with zipfile.ZipFile(
            temporary_output, mode="w", compression=zipfile.ZIP_DEFLATED
        ) as bundle:
            for name, source in _controller_envelope_sources().items():
                bundle.writestr(name, source)
            bundle.writestr(_LAUNCH_ENVELOPE_REQUEST, request_bytes)
            bundle.writestr(
                _LAUNCH_ENVELOPE_MANIFEST,
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            )
            for record in capsule_records:
                bundle.write(record["local_archive"], arcname=record["path"])
            for record in framework_records:
                bundle.write(record["local_archive"], arcname=record["path"])
            for record in canonical_records:
                bundle.write(
                    record["local_manifest"], arcname=record["manifest_path"]
                )
                for artifact in record["artifacts"].values():
                    bundle.write(artifact["local_blob"], arcname=artifact["path"])
        temporary_output.replace(output)
    return {
        "path": str(output),
        "digest": _file_digest(output),
        "request_digest": request_digest,
        "capsule_count": len(capsule_records),
        "protocol": _CONTROLLER_PROTOCOL_VERSION,
    }


def _install_canonical_archive_tree(
    *,
    archive_bytes: bytes,
    target: Path,
    archive_root: str,
    artifact_digest: str,
    tree_digest: str,
) -> None:
    """Atomically install one verified canonical tree, or reuse an exact hit."""
    target.parent.mkdir(parents=True, exist_ok=True)
    marker = target.parent / f".{target.name}.canonical-source.json"
    lock_id = "canonical-" + hashlib.sha256(str(target).encode("utf-8")).hexdigest()[:20]
    with _artifact_build_lock(target.parent, lock_id):
        if target.exists():
            if not marker.is_file():
                raise ValueError(f"Unverified canonical cache already exists: {target}")
            recorded = json.loads(marker.read_text(encoding="utf-8"))
            if (
                recorded.get("artifact_digest") != artifact_digest
                or recorded.get("tree_digest") != tree_digest
            ):
                raise ValueError(f"Canonical cache artifact mismatch: {target}")
            expected_installed_digest = recorded.get(
                "deployed_tree_digest", tree_digest
            )
            if digest_path(target) != expected_installed_digest:
                raise ValueError(f"Canonical cache tree changed after install: {target}")
            return
        with tempfile.TemporaryDirectory(
            prefix=f".{target.name}.canonical-", dir=target.parent
        ) as temp_text:
            temporary = Path(temp_text)
            archive = temporary / "artifact.tar"
            archive.write_bytes(archive_bytes)
            with tarfile.open(archive, mode="r:*") as source:
                members = source.getmembers()
                for member in members:
                    member_path = Path(member.name)
                    if (
                        member_path.is_absolute()
                        or ".." in member_path.parts
                        or member.issym()
                        or member.islnk()
                    ):
                        raise ValueError(
                            f"Unsafe canonical archive member: {member.name}"
                        )
                if sys.version_info >= (3, 12):
                    source.extractall(temporary, filter="data")
                else:  # Explicit validation above protects older Python.
                    source.extractall(temporary)
            staged = temporary / archive_root
            if not staged.is_dir() or digest_path(staged) != tree_digest:
                raise ValueError(
                    f"Canonical {archive_root} tree digest mismatch after extraction."
                )
            staged.replace(target)
        _atomic_json_file(
            marker,
            {
                "schema_version": 1,
                "artifact_digest": artifact_digest,
                "tree_digest": tree_digest,
            },
        )


def _record_deployed_canonical_tree(
    *, target: Path, artifact_digest: str, source_tree_digest: str
) -> None:
    """Seal the post-relocation canonical tree used by subsequent cache hits."""
    marker = target.parent / f".{target.name}.canonical-source.json"
    _atomic_json_file(
        marker,
        {
            "schema_version": 1,
            "artifact_digest": artifact_digest,
            "tree_digest": source_tree_digest,
            "deployed_tree_digest": digest_path(target),
        },
    )


def _read_launch_envelope(
    path: Path,
    *,
    uv_bin: str | None = None,
) -> tuple[LaunchRequest, RemoteRootPolicy, str, str]:
    """Verify, import, and resolve one staged executable launch envelope."""
    envelope_digest = _file_digest(path)
    with zipfile.ZipFile(path, mode="r") as bundle:
        infos = bundle.infolist()
        names = [info.filename for info in infos]
        if len(names) != len(set(names)):
            raise ValueError("Launch envelope contains duplicate members.")
        for name in names:
            member = Path(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"Unsafe launch envelope member: {name}")
        try:
            manifest_raw = json.loads(
                bundle.read(_LAUNCH_ENVELOPE_MANIFEST).decode("utf-8")
            )
        except KeyError as exc:
            raise ValueError("Launch envelope is missing its transport manifest.") from exc
        if not isinstance(manifest_raw, Mapping):
            raise ValueError("Launch envelope transport manifest must be a mapping.")
        if int(manifest_raw.get("schema_version", 0)) != _LAUNCH_ENVELOPE_SCHEMA_VERSION:
            raise ValueError("Unsupported launch envelope schema version.")
        if int(manifest_raw.get("controller_protocol", 0)) != _CONTROLLER_PROTOCOL_VERSION:
            raise ValueError("Launch envelope controller protocol is incompatible.")
        request_record = manifest_raw.get("request")
        if not isinstance(request_record, Mapping):
            raise ValueError("Launch envelope request record must be a mapping.")
        request_member = str(request_record.get("path", ""))
        if request_member != _LAUNCH_ENVELOPE_REQUEST:
            raise ValueError("Launch envelope request path is invalid.")
        request_bytes = bundle.read(request_member)
        request_digest = f"sha256:{hashlib.sha256(request_bytes).hexdigest()}"
        if request_digest != _require_sha256(
            request_record.get("digest"), field="envelope.request.digest"
        ):
            raise ValueError("Launch envelope request digest mismatch.")
        request_raw = json.loads(request_bytes.decode("utf-8"))
        if not isinstance(request_raw, Mapping):
            raise ValueError("Launch envelope request must be a mapping.")
        request = _request_from_raw(request_raw, validate_commands=False)
        workspaces = _request_workspaces(request)
        if not workspaces:
            raise ValueError("Launch envelope request is not bound to a workspace.")
        root_policy = _root_policy_from_raw(manifest_raw.get("root_policy"))
        validate_capsule_roots(request, root_policy=root_policy)

        canonical_raw = manifest_raw.get("canonicals", [])
        if not isinstance(canonical_raw, list):
            raise ValueError("Launch envelope canonicals must be a list.")
        if request.workflow_level == "canonical":
            workspaces_by_id = {
                workspace.workspace_id: workspace for workspace in workspaces
            }
            if len(canonical_raw) != len(workspaces_by_id):
                raise ValueError(
                    "Canonical launch envelope does not match its workspaces."
                )
            observed_workspace_ids: set[str] = set()
            for canonical_index, raw_canonical in enumerate(canonical_raw):
                if not isinstance(raw_canonical, Mapping):
                    raise ValueError("Canonical envelope record must be a mapping.")
                workspace_id = validate_identifier(
                    raw_canonical.get("workspace_id"),
                    field=f"canonicals.{canonical_index}.workspace_id",
                )
                workspace = workspaces_by_id.get(workspace_id)
                if workspace is None or workspace_id in observed_workspace_ids:
                    raise ValueError("Canonical envelope workspace identity mismatch.")
                observed_workspace_ids.add(workspace_id)
                if not workspace.framework_root or not workspace.base_environment_root:
                    raise ValueError(
                        "Canonical workspace requires framework_root and "
                        "base_environment_root."
                    )
                task_root = _resolved_under(
                    workspace.task_root,
                    root_policy.capsule_roots,
                    field="canonical.workspace.task_root",
                )
                framework_root = _resolved_under(
                    workspace.framework_root,
                    root_policy.capsule_roots,
                    field="canonical.workspace.framework_root",
                )
                environment_root = _resolved_under(
                    workspace.environment_root,
                    root_policy.environment_roots,
                    field="canonical.workspace.environment_root",
                )
                base_root = _resolved_under(
                    workspace.base_environment_root,
                    root_policy.environment_roots,
                    field="canonical.workspace.base_environment_root",
                )
                manifest_member = str(raw_canonical.get("manifest_path", ""))
                canonical_bytes = bundle.read(manifest_member)
                actual_manifest_digest = (
                    "sha256:" + hashlib.sha256(canonical_bytes).hexdigest()
                )
                if actual_manifest_digest != _require_sha256(
                    raw_canonical.get("manifest_digest"),
                    field=f"canonicals.{canonical_index}.manifest_digest",
                ):
                    raise ValueError("Canonical manifest changed in transport.")
                canonical_document = json.loads(canonical_bytes)
                if (
                    not isinstance(canonical_document, Mapping)
                    or canonical_document.get("workflow_level") != "canonical"
                    or canonical_document.get("target_id") is None
                ):
                    raise ValueError("Transported canonical manifest is invalid.")
                artifact_records = raw_canonical.get("artifacts")
                if not isinstance(artifact_records, Mapping):
                    raise ValueError("Canonical envelope has no artifact records.")
                artifact_bytes: dict[str, bytes] = {}
                for artifact_name in (
                    "task",
                    "framework",
                    "runtime_environment",
                    "base_environment",
                ):
                    raw_artifact = artifact_records.get(artifact_name)
                    if not isinstance(raw_artifact, Mapping):
                        raise ValueError(
                            f"Canonical envelope is missing {artifact_name}."
                        )
                    content = bundle.read(str(raw_artifact.get("path", "")))
                    expected_digest = _require_sha256(
                        raw_artifact.get("digest"),
                        field=(
                            f"canonicals.{canonical_index}.artifacts."
                            f"{artifact_name}.digest"
                        ),
                    )
                    if "sha256:" + hashlib.sha256(content).hexdigest() != expected_digest:
                        raise ValueError(
                            f"Canonical {artifact_name} artifact changed in transport."
                        )
                    artifact_bytes[artifact_name] = content

                task_record = artifact_records["task"]
                task_digest = _require_sha256(
                    task_record.get("digest"), field="canonical.task.digest"
                )
                task_root.parent.mkdir(parents=True, exist_ok=True)
                with _artifact_build_lock(
                    task_root.parent,
                    "canonical-task-" + task_digest.split(":", 1)[1][:20],
                ):
                    with tempfile.TemporaryDirectory(
                        prefix="biomarl-canonical-task-", dir=task_root.parent
                    ) as canonical_temp_text:
                        task_archive = Path(canonical_temp_text) / "task.tar.gz"
                        task_archive.write_bytes(artifact_bytes["task"])
                        imported = import_task_capsule(
                            archive_path=task_archive,
                            destination_root=task_root.parent,
                            run_tests=False,
                            update_existing=task_root.exists(),
                        )
                    if imported.resolve() != task_root:
                        raise ValueError(
                            "Canonical task identity resolved to an unexpected root."
                        )

                for artifact_name, target, archive_root in (
                    ("framework", framework_root, "framework"),
                    ("runtime_environment", environment_root, "runtime"),
                    ("base_environment", base_root, "base"),
                ):
                    record = artifact_records[artifact_name]
                    _install_canonical_archive_tree(
                        archive_bytes=artifact_bytes[artifact_name],
                        target=target,
                        archive_root=archive_root,
                        artifact_digest=_require_sha256(
                            record.get("digest"),
                            field=f"canonical.{artifact_name}.digest",
                        ),
                        tree_digest=_require_sha256(
                            record.get("tree_digest"),
                            field=f"canonical.{artifact_name}.tree_digest",
                        ),
                    )
                environment_record_path = environment_root / "environment.json"
                environment_record = json.loads(
                    environment_record_path.read_text(encoding="utf-8")
                )
                if not isinstance(environment_record, Mapping):
                    raise ValueError("Canonical environment record is invalid.")
                rewritten_environment = {
                    **dict(environment_record),
                    "environment_root": str(environment_root),
                    "record_path": str(environment_record_path),
                    "base_environment_root": str(base_root),
                }
                _atomic_json_file(environment_record_path, rewritten_environment)
                runtime_python = environment_root / "bin" / "python"
                runtime_python.write_text(
                    _python_overlay_wrapper(
                        base_python=base_root / "bin" / "python",
                        overlay=environment_root / "site-packages",
                    ),
                    encoding="utf-8",
                )
                runtime_python.chmod(0o755)
                runner = environment_root / "bin" / "biomarl-train"
                runner.write_text(
                    "#!/usr/bin/env bash\n"
                    "set -euo pipefail\n"
                    f"export PYTHONPATH={shlex.quote(str(environment_root / 'site-packages'))}"
                    "${PYTHONPATH:+:${PYTHONPATH}}\n"
                    f"exec {shlex.quote(str(base_root / 'bin' / 'python'))} "
                    f"{shlex.quote(str(environment_root / 'site-packages' / 'bin' / 'biomarl-train'))} \"$@\"\n",
                    encoding="utf-8",
                )
                runner.chmod(0o755)
                verification = verify_environment(rewritten_environment)
                if (
                    rewritten_environment.get("environment_id")
                    != workspace.environment_id
                    or not verification["verified"]
                ):
                    raise ValueError(
                        "Reconstructed canonical environment failed verification: "
                        f"{verification['reasons']}"
                    )
                runtime_artifact = artifact_records["runtime_environment"]
                _record_deployed_canonical_tree(
                    target=environment_root,
                    artifact_digest=_require_sha256(
                        runtime_artifact.get("digest"),
                        field="canonical.runtime_environment.digest",
                    ),
                    source_tree_digest=_require_sha256(
                        runtime_artifact.get("tree_digest"),
                        field="canonical.runtime_environment.tree_digest",
                    ),
                )
        elif canonical_raw:
            raise ValueError("Noncanonical launch envelope contains canonical artifacts.")

        framework_records = manifest_raw.get("frameworks", [])
        if not isinstance(framework_records, list):
            raise ValueError("Launch envelope frameworks must be a list.")
        if request.workflow_level == "dev":
            expected_framework_roots = {
                str(Path(workspace.framework_root or "").expanduser().resolve())
                for workspace in workspaces
            }
            if len(framework_records) != len(expected_framework_roots):
                raise ValueError(
                    "Dev launch envelope framework set does not match its workspaces."
                )
            observed_framework_roots: set[str] = set()
            for framework_index, raw_framework in enumerate(framework_records):
                if not isinstance(raw_framework, Mapping):
                    raise ValueError("Launch envelope framework record must be a mapping.")
                remote_framework = Path(
                    str(raw_framework.get("remote_root", ""))
                ).expanduser().resolve()
                _resolved_under(
                    remote_framework,
                    root_policy.capsule_roots,
                    field=f"frameworks.{framework_index}.remote_root",
                )
                if str(remote_framework) not in expected_framework_roots:
                    raise ValueError("Launch envelope framework root changed in transport.")
                observed_framework_roots.add(str(remote_framework))
                member_name = str(raw_framework.get("path", ""))
                archive_bytes = bundle.read(member_name)
                actual_digest = f"sha256:{hashlib.sha256(archive_bytes).hexdigest()}"
                if actual_digest != _require_sha256(
                    raw_framework.get("digest"),
                    field=f"frameworks.{framework_index}.digest",
                ):
                    raise ValueError("Launch envelope framework digest mismatch.")
                expected_runtime_digest = _require_sha256(
                    raw_framework.get("runtime_source_digest"),
                    field=f"frameworks.{framework_index}.runtime_source_digest",
                )
                if remote_framework.exists():
                    if runtime_source_digest(remote_framework) != expected_runtime_digest:
                        raise ValueError("Remote framework cache digest mismatch.")
                    continue
                remote_framework.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(
                    prefix="biomarl-framework-import-", dir=remote_framework.parent
                ) as framework_temp_text:
                    framework_temp = Path(framework_temp_text)
                    archive = framework_temp / "framework.tar.gz"
                    archive.write_bytes(archive_bytes)
                    with tarfile.open(archive, mode="r:*") as framework_bundle:
                        framework_members = framework_bundle.getmembers()
                        for member in framework_members:
                            member_path = Path(member.name)
                            if (
                                member_path.is_absolute()
                                or ".." in member_path.parts
                                or member.issym()
                                or member.islnk()
                            ):
                                raise ValueError(
                                    f"Unsafe framework member: {member.name}"
                                )
                        if sys.version_info >= (3, 12):
                            framework_bundle.extractall(framework_temp, filter="data")
                        else:  # Explicit validation above protects older Python.
                            framework_bundle.extractall(framework_temp)
                    staged_framework = framework_temp / remote_framework.name
                    if runtime_source_digest(staged_framework) != expected_runtime_digest:
                        raise ValueError("Extracted framework runtime digest mismatch.")
                    staged_framework.replace(remote_framework)
            if observed_framework_roots != expected_framework_roots:
                raise ValueError("Launch envelope is missing a framework artifact.")

        capsule_records = manifest_raw.get("capsules")
        if not isinstance(capsule_records, list):
            raise ValueError("Launch envelope capsules must be a list.")
        expected = {} if request.workflow_level == "canonical" else {
            entry.variant_id: entry
            for entry in request.entries
            if entry.variant_id is not None and entry.capsule is not None
        }
        observed_ids = {
            str(record.get("variant_id", ""))
            for record in capsule_records
            if isinstance(record, Mapping)
        }
        if observed_ids != set(expected) or len(capsule_records) != len(expected):
            raise ValueError("Launch envelope capsule set does not match its request.")

        for entry in request.entries:
            assert entry.capsule is not None
            entry_workspace = _entry_workspace(request, entry)
            if entry_workspace is None:
                raise ValueError("Typed launch entry is not bound to a workspace.")
            expected_task_root = _resolved_under(
                entry_workspace.task_root,
                root_policy.capsule_roots,
                field="workspace.task_root",
            )
            if Path(entry.capsule.root).expanduser().resolve() != expected_task_root:
                raise ValueError(
                    "Launch envelope workspace and capsule task roots disagree."
                )
        with tempfile.TemporaryDirectory(
            prefix="biomarl-envelope-import-", dir=_controller_stage_dir()
        ) as temp_text:
            temp_root = Path(temp_text)
            for index, raw_record in enumerate(capsule_records):
                if not isinstance(raw_record, Mapping):
                    raise ValueError(f"Launch envelope capsule {index} must be a mapping.")
                variant_id = validate_identifier(
                    raw_record.get("variant_id"), field=f"capsules.{index}.variant_id"
                )
                entry = expected[variant_id]
                assert entry.capsule is not None
                entry_workspace = _entry_workspace(request, entry)
                if entry_workspace is None:
                    raise ValueError("Capsule is not bound to a workspace.")
                expected_task_root = _resolved_under(
                    entry_workspace.task_root,
                    root_policy.capsule_roots,
                    field="workspace.task_root",
                )
                if str(raw_record.get("remote_task_root", "")) != entry.capsule.root:
                    raise ValueError(
                        f"Launch envelope capsule {variant_id!r} changed its task root."
                    )
                member_name = str(raw_record.get("path", ""))
                if member_name != f"_launch/capsules/{variant_id}.tar.gz":
                    raise ValueError(
                        f"Launch envelope capsule {variant_id!r} has an invalid path."
                    )
                archive_bytes = bundle.read(member_name)
                actual_digest = f"sha256:{hashlib.sha256(archive_bytes).hexdigest()}"
                expected_digest = _require_sha256(
                    raw_record.get("digest"), field=f"capsules.{index}.digest"
                )
                if actual_digest != expected_digest:
                    raise ValueError(
                        f"Launch envelope capsule {variant_id!r} digest mismatch."
                    )
                archive = temp_root / f"{variant_id}.tar.gz"
                archive.write_bytes(archive_bytes)
                if expected_task_root.exists():
                    cached_manifest_path = (
                        expected_task_root / entry.capsule.manifest_path
                    )
                    if _file_digest(cached_manifest_path) != entry.capsule.manifest_digest:
                        raise ValueError("Remote task capsule cache manifest mismatch.")
                    cached_manifest = json.loads(
                        cached_manifest_path.read_text(encoding="utf-8")
                    )
                    for cached_item in cached_manifest.get("inventory", []):
                        if not isinstance(cached_item, Mapping):
                            raise ValueError("Remote task capsule inventory is invalid.")
                        cached_path = expected_task_root / _require_relative_path(
                            cached_item.get("path"), field="capsule.inventory.path"
                        )
                        if _file_digest(cached_path) != cached_item.get("digest"):
                            raise ValueError("Remote task capsule cache digest mismatch.")
                else:
                    imported = import_task_capsule(
                        archive_path=archive,
                        destination_root=expected_task_root.parent,
                        run_tests=False,
                        update_existing=False,
                    )
                    if imported.resolve() != expected_task_root:
                        raise ValueError(
                            "Imported task identity does not resolve to the requested task root: "
                            f"expected {expected_task_root}, observed {imported.resolve()}"
                        )
        if request.workflow_level == "dev":
            if uv_bin is None:
                raise ValueError("Dev envelope provisioning requires the remote uv path.")
            for entry in request.entries:
                workspace = _entry_workspace(request, entry)
                assert workspace is not None
                remote_framework = Path(workspace.framework_root or "").resolve()
                expected_task_root = Path(workspace.task_root).expanduser().resolve()
                plan = environment_plan(
                    task_root=expected_task_root,
                    framework_root=remote_framework,
                    accelerator=workspace.accelerator,
                    environment_store=Path(workspace.environment_root).parent,
                    base_environment_store=workspace.base_environment_store,
                    platform_tag=workspace.platform_tag,
                    python_version=workspace.python_version,
                )
                if (
                    plan["environment_id"] != workspace.environment_id
                    or plan["environment_root"] != workspace.environment_root
                ):
                    raise ValueError(
                        "Dev environment plan changed between local and remote."
                    )
                if not verify_environment(plan)["verified"]:
                    build_environment(
                        plan,
                        workspace_project=expected_task_root / ".biomarl-workspace",
                        uv_bin=uv_bin,
                        uv_cache_dir=workspace.uv_cache_dir,
                    )
    return request, root_policy, request_digest, envelope_digest


def _build_submit_transport_plan(
    *,
    payload_path: Path,
    payload: Mapping[str, Any],
    submission: Mapping[str, Any],
    registry_path: Path,
    payload_kind: str = "request",
    protocol: int | None = _LEGACY_CONTROLLER_PROTOCOL_VERSION,
    self_contained_controller: bool = False,
    payload_digest: str | None = None,
) -> dict[str, Any]:
    host = str(submission["host"]).strip()
    controller_raw = submission.get("remote_controller_argv")
    if not isinstance(controller_raw, Sequence) or isinstance(controller_raw, (str, bytes)):
        raise ValueError(
            f"Submission payload `{payload_path}` is missing fixed controller argv."
        )
    controller_argv = [str(value) for value in controller_raw]
    if not host or not controller_argv:
        raise ValueError(
            f"Submission payload `{payload_path}` is missing host or controller metadata."
        )
    batch_id = str(payload.get("batch_id", "")).strip()
    safe_batch_id = _sanitize_transport_label(batch_id or payload_path.stem)
    safe_prepared_name = _sanitize_transport_label(payload_path.stem)
    safe_registry_name = _sanitize_transport_label(registry_path.stem)
    submission_id = _sanitize_transport_label(
        str(submission.get("submission_id", "")).strip() or uuid.uuid4().hex
    )
    workspace_id = _sanitize_transport_label(
        payload.get("workspace", {}).get("workspace_id", "legacy")
        if isinstance(payload.get("workspace"), Mapping)
        else "legacy"
    )
    remote_stage_dir = _remote_stage_dir(host=host)
    transport_repo = _approval_safe_remote_path(
        str(submission["remote_repo"]), host=host
    )
    transport_uv_bin = _approval_safe_remote_path(
        str(submission["uv_bin"]), host=host
    )
    if payload_kind not in {"request", "envelope"}:
        raise ValueError(f"Unsupported transport payload kind: {payload_kind!r}")
    if payload_digest is not None:
        payload_digest = _require_sha256(
            payload_digest, field="transport.payload_digest"
        )
    payload_suffix = "launch.pyz" if payload_kind == "envelope" else "request.json"
    remote_payload_path = (
        f"{remote_stage_dir}/{workspace_id}.{submission_id}.{safe_batch_id}."
        f"{safe_prepared_name}.{payload_suffix}"
    )
    remote_registry_path = (
        f"{remote_stage_dir}/{workspace_id}.{submission_id}.{safe_batch_id}."
        f"{safe_registry_name}.run_registry.json"
    )
    stage_command = shlex.join(
        [
            "scp",
            str(payload_path),
            f"{host}:{remote_payload_path}",
        ]
    )
    protocol_argv = ["--protocol", str(protocol)] if protocol is not None else []
    if self_contained_controller:
        controller_python_raw = submission.get("controller_python")
        controller_python = (
            str(controller_python_raw).strip() if controller_python_raw else ""
        )
        if not controller_python:
            # The one-shot controller creates the requested runtime overlay, so
            # it cannot start through that not-yet-existing environment.
            controller_python = controller_argv[0]
        active_controller_argv = [
            _approval_safe_remote_path(controller_python, host=host),
            remote_payload_path,
        ]
    else:
        active_controller_argv = controller_argv
    submit_command = shlex.join(
        [
            "ssh",
            host,
            *active_controller_argv,
            "remote-submit",
            *protocol_argv,
            "--remote-repo",
            transport_repo,
            "--uv-bin",
            transport_uv_bin,
            f"--{payload_kind}",
            remote_payload_path,
            *(
                ["--envelope-digest", payload_digest]
                if payload_kind == "envelope" and payload_digest is not None
                else []
            ),
            "--registry",
            remote_registry_path,
            "--submission-id",
            submission_id,
        ]
    )
    fetch_command = shlex.join(
        [
            "scp",
            f"{host}:{remote_registry_path}",
            str(registry_path),
        ]
    )
    if self_contained_controller:
        ensure_stage_dir_command = shlex.join(
            ["ssh", host, "mkdir", "-p", remote_stage_dir]
        )
    else:
        ensure_stage_dir_command = shlex.join(
            [
                "ssh",
                host,
                *controller_argv,
                "ensure-stage",
                *protocol_argv,
            ]
        )
    return {
        "host": host,
        "submission_id": submission_id,
        "workspace_id": workspace_id,
        "remote_payload_path": remote_payload_path,
        "remote_registry_path": remote_registry_path,
        "payload_kind": payload_kind,
        "protocol": protocol,
        "self_contained_controller": self_contained_controller,
        "ensure_stage_dir_command": ensure_stage_dir_command,
        "stage_command": stage_command,
        "submit_command": submit_command,
        "fetch_command": fetch_command,
        "commands": [
            ensure_stage_dir_command,
            stage_command,
            submit_command,
            fetch_command,
        ],
    }


def build_submit_transport_plan(*, prepared_path: Path, registry_path: Path) -> dict[str, Any]:
    prepared = load_prepared_submission(prepared_path)
    return _build_submit_transport_plan(
        payload_path=prepared_path,
        payload=prepared,
        submission=prepared[_SUBMISSION_METADATA_KEY],
        registry_path=registry_path,
    )


def _local_launch_payload_path(
    *, request: LaunchRequest, request_path: Path
) -> Path:
    """Keep generated launch payloads in the declared isolated task root."""
    workspaces = _request_workspaces(request)
    if not workspaces or any(not workspace.local_task_root for workspace in workspaces):
        raise ValueError(
            "Self-contained launch transport requires every local task root."
        )
    local_task_roots = [
        Path(str(workspace.local_task_root)).expanduser().resolve()
        for workspace in workspaces
    ]
    for local_task_root in local_task_roots:
        if local_task_root == REPO_ROOT or REPO_ROOT in local_task_root.parents:
            raise ValueError(
                "workspace.local_task_root must be outside the BioMARL framework "
                "checkout; use an isolated teloscope-experiments task root"
            )

    resolved_request = Path(request_path).expanduser().resolve()
    if len(local_task_roots) > 1:
        if resolved_request == REPO_ROOT or REPO_ROOT in resolved_request.parents:
            raise ValueError("Multi-task launch requests must live outside BioMARL.")
        return (resolved_request.parent / "launch_payload.pyz").resolve()
    local_task_root = local_task_roots[0]
    try:
        resolved_request.relative_to(local_task_root)
        payload_parent = resolved_request.parent
    except ValueError:
        variant_ids = request.variant_ids or tuple(
            entry.variant_id for entry in request.entries if entry.variant_id
        )
        unique_variant_ids = tuple(dict.fromkeys(variant_ids))
        if len(unique_variant_ids) == 1:
            payload_parent = (
                local_task_root
                / "variants"
                / validate_identifier(unique_variant_ids[0], field="variant_id")
            )
        else:
            payload_parent = (
                local_task_root
                / "launches"
                / validate_identifier(request.batch_id, field="batch_id")
            )

    output = (payload_parent / "launch_payload.pyz").resolve()
    try:
        output.relative_to(local_task_root)
    except ValueError as exc:  # pragma: no cover - defensive invariant
        raise ValueError(
            "Resolved launch payload path escapes workspace.local_task_root"
        ) from exc
    return output


def build_request_transport_plan(
    *,
    request_path: Path,
    registry_path: Path,
    local_config_path: Path | None = None,
) -> dict[str, Any]:
    """Plan the four transport operations directly from the authoritative request."""
    request = load_launch_request(request_path)
    root_policy: RemoteRootPolicy | None = None
    if any(entry.is_capsule for entry in request.entries):
        root_policy = load_remote_root_policy(config_path=local_config_path)
        validate_capsule_roots(request, root_policy=root_policy)
    host = _read_local_config("hpc.ssh_host", config_path=local_config_path)
    remote_repo = _read_local_config("hpc.repo_dir", config_path=local_config_path)
    uv_bin = _read_local_config("hpc.uv_bin", config_path=local_config_path)
    controller_python = _read_optional_local_config(
        "hpc.controller_python", config_path=local_config_path
    )
    prepared = build_prepared_submission(
        request,
        host=host,
        remote_repo=remote_repo,
        uv_bin=uv_bin,
        controller_python=controller_python,
    )
    configured_mode = _read_optional_local_config(
        "hpc.transport_mode", config_path=local_config_path
    )
    if configured_mode not in {None, "request", "envelope"}:
        raise ValueError(
            "hpc.transport_mode must be either `request` or `envelope`."
        )
    envelope_capable = bool(
        root_policy is not None
        and _request_workspaces(request)
        and all(workspace.local_task_root for workspace in _request_workspaces(request))
        and all(entry.is_capsule and entry.variant_id for entry in request.entries)
    )
    use_envelope = configured_mode == "envelope" or (
        configured_mode is None and envelope_capable
    )
    if use_envelope and not envelope_capable:
        raise ValueError(
            "Envelope transport requires typed variant capsules and "
            "workspace.local_task_root."
        )
    if use_envelope:
        assert root_policy is not None
        payload_path = _local_launch_payload_path(
            request=request, request_path=request_path
        )
        envelope = build_launch_envelope(
            request=request,
            output_path=payload_path,
            root_policy=root_policy,
        )
        plan = _build_submit_transport_plan(
            payload_path=payload_path,
            payload=_request_to_dict(request),
            submission=prepared[_SUBMISSION_METADATA_KEY],
            registry_path=registry_path,
            payload_kind="envelope",
            protocol=_CONTROLLER_PROTOCOL_VERSION,
            self_contained_controller=True,
            payload_digest=str(envelope["digest"]),
        )
        plan["envelope"] = envelope
        return plan

    protocol_value = _read_optional_local_config(
        "hpc.controller_protocol", config_path=local_config_path
    )
    protocol = int(protocol_value) if protocol_value is not None else None
    return _build_submit_transport_plan(
        payload_path=request_path,
        payload=_request_to_dict(request),
        submission=prepared[_SUBMISSION_METADATA_KEY],
        registry_path=registry_path,
        payload_kind="request",
        protocol=protocol,
    )


def build_submit_transport_commands(*, prepared_path: Path, registry_path: Path) -> list[str]:
    plan = build_submit_transport_plan(
        prepared_path=prepared_path,
        registry_path=registry_path,
    )
    commands = plan.get("commands")
    if not isinstance(commands, list) or not all(isinstance(cmd, str) for cmd in commands):
        raise ValueError("Submit transport plan is missing command strings.")
    return list(commands)


def build_request_transport_commands(
    *,
    request_path: Path,
    registry_path: Path,
    local_config_path: Path | None = None,
) -> list[str]:
    plan = build_request_transport_plan(
        request_path=request_path,
        registry_path=registry_path,
        local_config_path=local_config_path,
    )
    commands = plan.get("commands")
    if not isinstance(commands, list) or not all(isinstance(cmd, str) for cmd in commands):
        raise ValueError("Request transport plan is missing command strings.")
    return list(commands)


def _parse_gpu_probe_output(text: str) -> dict[str, GpuAvailability]:
    records: dict[str, GpuAvailability] = {}
    in_by_type = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not in_by_type:
            if line.lower().startswith("by type"):
                in_by_type = True
            continue
        lower = line.lower()
        if "total" in lower and "free" in lower:
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            total = int(parts[-3])
            allocated = int(parts[-2])
            free = int(parts[-1])
        except ValueError:
            continue
        gpu_type = " ".join(parts[:-3]).strip()
        if not gpu_type:
            continue
        records[gpu_type] = GpuAvailability(
            gpu_type=gpu_type,
            total=total,
            allocated=allocated,
            free=free,
        )
    return records


def _choose_gpu_type(entry: LaunchEntry, availability: Mapping[str, GpuAvailability]) -> Optional[str]:
    preferred = entry.preferred_gpu_type.strip()
    if preferred.lower() in _SPECIAL_CPU_GPU_TYPES:
        return None
    if preferred == "generic":
        return "generic"
    record = availability.get(preferred)
    if record is None:
        raise ValueError(
            f"Preferred GPU type `{preferred}` for `{entry.config_id}` was not present in the probe output."
        )
    if record.free < entry.expected_run_count and not entry.allow_queue_if_full:
        raise ValueError(
            f"Preferred GPU type `{preferred}` for `{entry.config_id}` has free={record.free}, "
            f"expected={entry.expected_run_count}, and queueing is disabled."
        )
    return preferred


def _apply_gpu_overrides(tokens: Sequence[str], selected_gpu_type: Optional[str]) -> list[str]:
    out: list[str] = []
    seen_gres = False
    seen_gpus_per_node = False
    desired_gres: Optional[str]
    typed_gpu = False
    if selected_gpu_type is None:
        desired_gres = None
    elif selected_gpu_type == "generic":
        desired_gres = "hydra.launcher.additional_parameters.gres=gpu:1"
    else:
        desired_gres = f"hydra.launcher.additional_parameters.gres=gpu:{selected_gpu_type}:1"
        typed_gpu = True

    for token in tokens:
        key = token.split("=", 1)[0]
        if key == "hydra.launcher.additional_parameters.gres":
            if desired_gres is None:
                out.append(token)
            else:
                out.append(desired_gres)
                seen_gres = True
            continue
        if key == "hydra.launcher.gpus_per_node":
            if typed_gpu:
                out.append("hydra.launcher.gpus_per_node=null")
            else:
                out.append(token)
            seen_gpus_per_node = True
            continue
        out.append(token)

    if desired_gres is not None and not seen_gres:
        out.append(desired_gres)
    if typed_gpu and not seen_gpus_per_node:
        out.append("hydra.launcher.gpus_per_node=null")
    return out


def _apply_cpu_thread_hint(tokens: Sequence[str], selected_gpu_type: Optional[str]) -> list[str]:
    """Keep Slurm's CPU allocation physical-core aligned for threaded workers."""
    if selected_gpu_type is not None:
        return list(tokens)
    cpus_per_task = 1
    for token in tokens:
        key, separator, value = token.partition("=")
        if key == "hydra.launcher.additional_parameters.hint":
            return list(tokens)
        if key == "hydra.launcher.cpus_per_task" and separator:
            try:
                cpus_per_task = int(value)
            except ValueError:
                return list(tokens)
    if cpus_per_task <= 1:
        return list(tokens)
    return [*tokens, "+hydra.launcher.additional_parameters.hint=nomultithread"]


def _build_remote_runner_tokens(
    command: str | None,
    *,
    remote_repo: str,
    uv_bin: str,
    selected_gpu_type: Optional[str],
    workspace: LaunchWorkspace | None = None,
    entry: LaunchEntry | None = None,
) -> list[str]:
    if entry is not None and entry.capsule is not None:
        capsule = entry.capsule
        config_file = (Path(capsule.root) / capsule.config_path).resolve()
        overrides = list(entry.hydra_overrides)
        if not any(value.split("=", 1)[0] == "hydra/launcher" for value in overrides):
            overrides.insert(0, "hydra/launcher=submitit_biomarl")
        overrides = _apply_gpu_overrides(overrides, selected_gpu_type)
        overrides = _apply_cpu_thread_hint(overrides, selected_gpu_type)
        overrides.extend(
            [
                "hydra.job.chdir=true",
                f"hydra.sweep.dir={capsule.output_root}/multirun/${{oc.env:HYDRA_SWEEP_TS}}",
                "hydra.sweep.subdir=${hydra.job.num}",
                f"run.artifact_root={capsule.output_root}/artifacts",
            ]
        )
        return [
            str(Path(capsule.environment_root) / "bin" / "biomarl-train"),
            "--multirun",
            "--config-path",
            str(config_file.parent),
            "--config-name",
            config_file.stem,
            *overrides,
        ]
    if command is None:
        raise ValueError("Legacy launch entry is missing run_command.")
    post_runner_tokens = _extract_runner_post_tokens(command)
    adjusted_post_tokens = _apply_gpu_overrides(post_runner_tokens, selected_gpu_type)
    if workspace is not None:
        _extra, selected_env = _selected_env_metadata(
            remote_repo=remote_repo,
            selected_gpu_type=selected_gpu_type,
            workspace=workspace,
        )
        return [
            str(Path(selected_env) / "bin" / "biomarl-train"),
            *adjusted_post_tokens,
        ]
    _extra, selected_env = _selected_env_metadata(
        remote_repo=remote_repo,
        selected_gpu_type=selected_gpu_type,
    )
    return [str(Path(selected_env) / "bin" / "biomarl-train"), *adjusted_post_tokens]


def _selected_env_metadata(
    *,
    remote_repo: str,
    selected_gpu_type: Optional[str],
    workspace: LaunchWorkspace | None = None,
) -> tuple[str | None, str]:
    extra = cuda_extra_for_gpu_type(selected_gpu_type)
    if workspace is not None:
        base_env = Path(workspace.environment_root).expanduser()
        if workspace.environment_id:
            # New workspace contracts select an accelerator-specific immutable
            # environment by identity. Legacy workspaces still derive siblings.
            env_path = base_env
        elif extra is None:
            env_path = base_env
        else:
            project_root = base_env.parent if base_env.name.startswith(".venv") else base_env
            env_path = project_env_path(project_root, extra)
    else:
        env_path = project_env_path(Path(remote_repo), extra)
    return extra, str(env_path)


def _launch_remote_entry(
    runner_tokens: Sequence[str],
    *,
    remote_repo: str,
    ts: str,
    log_path: Path,
    selected_gpu_type: Optional[str],
    workspace: LaunchWorkspace | None = None,
    submission_id: str | None = None,
    launch_request_digest: str | None = None,
    variant_id: str | None = None,
    capsule_verification: Mapping[str, Any] | None = None,
) -> subprocess.Popen[str]:
    env = os.environ.copy()
    if capsule_verification is not None:
        execution_root = str(capsule_verification["root"])
        output_root = str(capsule_verification["output_root"])
    else:
        execution_root = workspace.task_root if workspace is not None else remote_repo
        output_root = workspace.output_root if workspace is not None else remote_repo
    env["HYDRA_SWEEP_TS"] = ts
    env["HYDRA_SWEEP_DIR"] = f"{output_root}/multirun/{ts}"
    env["HYDRA_RUN_DIR"] = f"{output_root}/outputs/{ts}"
    env["HYDRA_SUBMITIT_FOLDER"] = f"{output_root}/multirun/{ts}/.submitit/%j"
    env["BIOMARL_SUBMISSION_ID"] = submission_id or "unknown"
    env["BIOMARL_FRAMEWORK_ROOT"] = (
        workspace.framework_root
        if workspace is not None and workspace.framework_root
        else remote_repo
    )
    env["BIOMARL_OUTPUT_ROOT"] = output_root
    if launch_request_digest:
        env["BIOMARL_LAUNCH_REQUEST_DIGEST"] = launch_request_digest
    if variant_id:
        env["BIOMARL_VARIANT_ID"] = variant_id
    if capsule_verification is not None:
        env.update(
            {
                "BIOMARL_TASK_ROOT": str(capsule_verification["root"]),
                "BIOMARL_CAPSULE_ROOT": str(capsule_verification["root"]),
                "BIOMARL_CAPSULE_MANIFEST": str(
                    capsule_verification["manifest_path"]
                ),
                "BIOMARL_CAPSULE_DIGEST": str(
                    capsule_verification["manifest_digest"]
                ),
                "BIOMARL_CAPSULE_BUNDLE_DIGEST": str(
                    capsule_verification["bundle_digest"]
                ),
                "BIOMARL_CONFIG_PATH": str(capsule_verification["config_path"]),
                "BIOMARL_CONFIG_DIGEST": str(capsule_verification["config_digest"]),
                "BIOMARL_ENVIRONMENT_ID": str(
                    capsule_verification["environment_id"]
                ),
            }
        )
    if workspace is not None and capsule_verification is None:
        env.update(
            {
                "BIOMARL_WORKSPACE_ID": workspace.workspace_id,
                "BIOMARL_TASK_ROOT": workspace.task_root,
            }
        )
        if workspace.environment_id:
            env["BIOMARL_ENVIRONMENT_ID"] = workspace.environment_id
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            list(runner_tokens),
            cwd=execution_root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    return process


def _read_launch_log_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""


def _extract_launch_failure(log_text: str) -> str | None:
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        if any(marker in line for marker in _REMOTE_LAUNCH_FAILURE_MARKERS):
            return line
    return None


def _summarize_launch_log(log_text: str, *, max_lines: int = 8) -> str:
    lines = [line.strip() for line in log_text.splitlines() if line.strip()]
    if not lines:
        return ""
    return " | ".join(lines[-max_lines:])


def _terminate_launch_process(process: Any) -> None:
    if process is None or not hasattr(process, "poll"):
        return
    if process.poll() is not None:
        return
    try:
        process.terminate()
        process.wait(timeout=2)
        return
    except Exception:
        pass
    try:
        process.kill()
        process.wait(timeout=2)
    except Exception:
        pass


def _wait_for_remote_launch_start(
    process: Any,
    *,
    remote_repo: str,
    ts: str,
    log_path: Path,
    timeout_s: float = _REMOTE_LAUNCH_START_TIMEOUT_S,
    poll_interval_s: float = _REMOTE_LAUNCH_POLL_INTERVAL_S,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    if process is None:
        return

    sweep_dir = Path(remote_repo) / "multirun" / ts
    deadline = monotonic_fn() + timeout_s
    while True:
        log_text = _read_launch_log_text(log_path)
        failure_detail = _extract_launch_failure(log_text)
        if failure_detail is not None:
            raise RuntimeError(failure_detail)

        exit_code = process.poll() if hasattr(process, "poll") else None
        if exit_code is not None:
            handoff_observed = any(
                marker in log_text for marker in _REMOTE_LAUNCH_SUCCESS_MARKERS
            )
            if exit_code == 0 and handoff_observed:
                return
            summary = _summarize_launch_log(log_text)
            message = (
                "runner exited before emitting the Submitit handoff marker "
                f"for `{sweep_dir}` (exit={exit_code})."
            )
            if summary:
                message += f" Last log lines: {summary}"
            raise RuntimeError(message)

        if any(marker in log_text for marker in _REMOTE_LAUNCH_SUCCESS_MARKERS):
            return

        if monotonic_fn() >= deadline:
            _terminate_launch_process(process)
            log_text = _read_launch_log_text(log_path)
            summary = _summarize_launch_log(log_text)
            message = (
                "runner did not emit the Submitit handoff marker for "
                f"`{sweep_dir}` within {timeout_s:.0f}s; launch aborted."
            )
            if summary:
                message += f" Last log lines: {summary}"
            raise RuntimeError(message)

        sleep_fn(poll_interval_s)


def _wait_for_remote_launch_handoff(
    process: Any,
    *,
    remote_repo: str,
    ts: str,
    log_path: Path,
) -> None:
    _wait_for_remote_launch_start(
        process,
        remote_repo=remote_repo,
        ts=ts,
        log_path=log_path,
    )


def _default_gpu_probe() -> str:
    probe_path = Path.home() / "gpu_available_for_account.py"
    result = subprocess.run(
        [sys.executable, str(probe_path)],
        text=True,
        capture_output=True,
        check=True,
    )
    return result.stdout


def build_registry_for_remote_submit(
    request: LaunchRequest,
    *,
    remote_repo: str,
    uv_bin: str,
    timestamp_factory: Optional[Callable[[], str]] = None,
    gpu_probe: Optional[Callable[[], str]] = None,
    launch_runner: Optional[Callable[[Sequence[str], str, str, Path], Any]] = None,
    launch_waiter: Optional[Callable[[Any, str, str, Path], None]] = None,
    submission_id: str | None = None,
    root_policy: RemoteRootPolicy | None = None,
    launch_request_digest: str | None = None,
    launch_envelope_digest: str | None = None,
) -> dict[str, Any]:
    remote_repo = str(Path(remote_repo).expanduser())
    ts_factory = timestamp_factory or TimestampFactory()
    resolved_submission_id = submission_id or uuid.uuid4().hex
    single_workspace = request.workspace
    probe_gpu = gpu_probe or _default_gpu_probe
    waiter = launch_waiter or (
        lambda process, repo, ts, log_path: _wait_for_remote_launch_handoff(
            process,
            remote_repo=repo,
            ts=ts,
            log_path=log_path,
        )
    )

    registry_entries: list[dict[str, Any]] = []
    request_digest = launch_request_digest or (
        "sha256:"
        + hashlib.sha256(
            json.dumps(
                _request_to_dict(request), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
    )
    availability_cache: dict[str, GpuAvailability] | None = None
    for entry in request.entries:
        workspace = _entry_workspace(request, entry)
        capsule_verification: Mapping[str, Any] | None = None
        ts: str | None = None
        log_path: Path | None = None
        runner_tokens: list[str] | None = None
        selected_gpu_type: str | None = None
        selected_cuda_extra: str | None = None
        selected_project_env: str | None = None
        try:
            if entry.capsule is not None:
                if root_policy is None:
                    raise ValueError(
                        "Typed capsule submission requires configured remote root policy."
                    )
                capsule_verification = verify_capsule_entry(
                    entry, root_policy=root_policy
                )
                execution_root = str(capsule_verification["root"])
                output_root = str(capsule_verification["output_root"])
            else:
                execution_root = (
                    workspace.task_root if workspace is not None else remote_repo
                )
                output_root = (
                    workspace.output_root if workspace is not None else remote_repo
                )
            preferred_gpu_type = entry.preferred_gpu_type.strip()
            if preferred_gpu_type.lower() in _SPECIAL_CPU_GPU_TYPES or preferred_gpu_type == "generic":
                availability: dict[str, GpuAvailability] = {}
            else:
                if availability_cache is None:
                    probe_output = probe_gpu()
                    availability_cache = _parse_gpu_probe_output(probe_output)
                availability = availability_cache
            selected_gpu_type = _choose_gpu_type(entry, availability)
            base_ts = ts_factory()
            ts = (
                f"{workspace.workspace_id}-{resolved_submission_id[:12]}-{base_ts}"
                if workspace is not None
                else base_ts
            )
            log_path = Path(output_root) / "logs" / f"runner.{ts}.log"
            selected_cuda_extra = cuda_extra_for_gpu_type(selected_gpu_type)
            if capsule_verification is not None:
                selected_project_env = str(capsule_verification["environment_root"])
            else:
                _extra, selected_project_env = _selected_env_metadata(
                    remote_repo=remote_repo,
                    selected_gpu_type=selected_gpu_type,
                    workspace=workspace,
                )
            runner_tokens = _build_remote_runner_tokens(
                entry.run_command,
                remote_repo=remote_repo,
                uv_bin=uv_bin,
                selected_gpu_type=selected_gpu_type,
                workspace=workspace,
                entry=entry,
            )
            if launch_runner is None:
                process = _launch_remote_entry(
                    runner_tokens,
                    remote_repo=remote_repo,
                    ts=ts,
                    log_path=log_path,
                    selected_gpu_type=selected_gpu_type,
                    workspace=workspace,
                    submission_id=resolved_submission_id,
                    launch_request_digest=request_digest,
                    variant_id=entry.variant_id,
                    capsule_verification=capsule_verification,
                )
            else:
                process = launch_runner(runner_tokens, execution_root, ts, log_path)
            waiter(process, output_root, ts, log_path)
            registry_entries.append(
                {
                    "config_id": entry.config_id,
                    **({"variant_id": entry.variant_id} if entry.variant_id else {}),
                    **(
                        {
                            "capsule": {
                                "root": capsule_verification["root"],
                                "manifest_path": capsule_verification["manifest_path"],
                                "manifest_digest": capsule_verification[
                                    "manifest_digest"
                                ],
                                "bundle_digest": capsule_verification[
                                    "bundle_digest"
                                ],
                                "config_path": capsule_verification["config_path"],
                                "config_digest": capsule_verification["config_digest"],
                            },
                            "hydra_overrides": list(entry.hydra_overrides),
                        }
                        if capsule_verification is not None
                        else {"run_command": entry.run_command}
                    ),
                    "resolved_run_command": shlex.join(runner_tokens),
                    "expected_run_count": entry.expected_run_count,
                    "preferred_gpu_type": entry.preferred_gpu_type,
                    "allow_queue_if_full": entry.allow_queue_if_full,
                    "ts": ts,
                    "log_path": str(log_path),
                    "selected_gpu_type": selected_gpu_type,
                    "selected_cuda_extra": selected_cuda_extra,
                    "selected_project_env": selected_project_env,
                    "workspace_id": workspace.workspace_id if workspace is not None else None,
                    "submission_id": resolved_submission_id,
                    "launch_status": "launched",
                    "runs": [
                        {"idx": idx, "status": "unknown"}
                        for idx in range(entry.expected_run_count)
                    ],
                }
            )
        except Exception as exc:
            registry_entries.append(
                {
                    "config_id": entry.config_id,
                    **({"variant_id": entry.variant_id} if entry.variant_id else {}),
                    **(
                        {
                            "capsule": {
                                "root": capsule_verification["root"],
                                "manifest_path": capsule_verification["manifest_path"],
                                "manifest_digest": capsule_verification[
                                    "manifest_digest"
                                ],
                                "bundle_digest": capsule_verification[
                                    "bundle_digest"
                                ],
                                "config_path": capsule_verification["config_path"],
                                "config_digest": capsule_verification["config_digest"],
                            },
                            "hydra_overrides": list(entry.hydra_overrides),
                        }
                        if capsule_verification is not None
                        else {"hydra_overrides": list(entry.hydra_overrides)}
                        if entry.capsule is not None
                        else {"run_command": entry.run_command}
                    ),
                    **(
                        {"resolved_run_command": shlex.join(runner_tokens)}
                        if runner_tokens is not None
                        else {}
                    ),
                    **({"ts": ts} if ts is not None else {}),
                    **({"log_path": str(log_path)} if log_path is not None else {}),
                    **(
                        {"selected_gpu_type": selected_gpu_type}
                        if selected_project_env is not None
                        else {}
                    ),
                    **(
                        {
                            "selected_cuda_extra": selected_cuda_extra,
                            "selected_project_env": selected_project_env,
                        }
                        if selected_project_env is not None
                        else {}
                    ),
                    "workspace_id": workspace.workspace_id if workspace is not None else None,
                    "submission_id": resolved_submission_id,
                    "expected_run_count": entry.expected_run_count,
                    "preferred_gpu_type": entry.preferred_gpu_type,
                    "allow_queue_if_full": entry.allow_queue_if_full,
                    "launch_status": "failed",
                    "error": str(exc),
                    "runs": [
                        {"idx": idx, "status": "unknown"}
                        for idx in range(entry.expected_run_count)
                    ],
                }
            )

    registry_workspace = _request_to_dict(request).get("workspace")
    if registry_workspace is None:
        capsule_entries = [entry.capsule for entry in request.entries if entry.capsule]
        if capsule_entries and len(capsule_entries) == len(request.entries):
            first = capsule_entries[0]
            assert first is not None
            if all(
                item is not None
                and item.root == first.root
                and item.environment_root == first.environment_root
                and item.output_root == first.output_root
                for item in capsule_entries
            ):
                registry_workspace = {
                    "workspace_id": _sanitize_transport_label(request.experiment_slug),
                    "task_root": first.root,
                    "environment_root": first.environment_root,
                    "environment_id": first.environment_id,
                    "output_root": first.output_root,
                }
    registry = {
        "schema_version": 2 if request.workspaces else 1,
        "batch_id": request.batch_id,
        "experiment_slug": request.experiment_slug,
        "wave_label": request.wave_label,
        "workspace": registry_workspace,
        "submission_id": resolved_submission_id,
        "launch_request_digest": request_digest,
        "entries": registry_entries,
    }
    if request.workspaces:
        registry["workspaces"] = _request_to_dict(request).get("workspaces", [])
    if launch_envelope_digest is not None:
        registry["launch_envelope_digest"] = launch_envelope_digest
    if request.variant_ids:
        registry["variant_ids"] = list(request.variant_ids)
    if request.fingerprints is not None:
        registry["fingerprints"] = dict(request.fingerprints)
    return registry


def _run_remote_submit_over_ssh(
    request: LaunchRequest,
    *,
    host: str,
    remote_repo: str,
    uv_bin: str,
) -> dict[str, Any]:
    payload = json.dumps(_request_to_dict(request), sort_keys=True)
    result = subprocess.run(
        build_ssh_submit_argv(
            host=host,
            remote_repo=remote_repo,
            uv_bin=uv_bin,
        ),
        input=payload,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise RuntimeError(stderr or f"remote-submit failed with exit code {result.returncode}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Failed to parse remote registry JSON: {exc}\nSTDOUT:\n{result.stdout}") from exc


def submit_batch(
    request_path: Path,
    registry_path: Path,
    *,
    transport: Optional[Callable[[LaunchRequest, str, str, str], dict[str, Any]]] = None,
) -> dict[str, Any]:
    request = load_launch_request(request_path)
    host = _read_local_config("hpc.ssh_host")
    remote_repo = _read_local_config("hpc.repo_dir")
    uv_bin = _read_local_config("hpc.uv_bin")
    transport_fn = transport or (
        lambda req, host_name, repo, uv: _run_remote_submit_over_ssh(
            req,
            host=host_name,
            remote_repo=repo,
            uv_bin=uv,
        )
    )
    registry = transport_fn(request, host, remote_repo, uv_bin)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    return registry


def enrich_registry_entry_from_probe_output(
    entry: Mapping[str, Any],
    probe_output: str,
) -> dict[str, Any]:
    enriched = copy.deepcopy(dict(entry))
    expected = int(enriched.get("expected_run_count", 0))
    runs = {
        int(run["idx"]): dict(run)
        for run in enriched.get("runs", [])
        if isinstance(run, Mapping) and "idx" in run
    }
    for idx in range(expected):
        runs.setdefault(idx, {"idx": idx, "status": "unknown"})

    for raw_line in probe_output.splitlines():
        match = _RUN_SUMMARY_RE.match(raw_line.strip())
        if match is None:
            continue
        idx = int(match.group(1))
        payload = json.loads(match.group(2))
        run = runs.setdefault(idx, {"idx": idx, "status": "unknown"})
        for key in ("seed", "run_id", "artifact_dir", "wandb_run_dir", "wandb_run_id", "status"):
            value = payload.get(key)
            if value is not None:
                run[key] = value

    enriched["runs"] = [runs[idx] for idx in sorted(runs)]
    return enriched


def _cmd_submit(args: argparse.Namespace) -> int:
    print(_SUBMIT_DEPRECATED_MESSAGE, file=sys.stderr)
    return 2


def _cmd_prepare_submit(args: argparse.Namespace) -> int:
    prepared = prepare_submit(
        Path(args.request),
        Path(args.prepared),
        local_config_path=(Path(args.local_config) if args.local_config else None),
    )
    if args.print_ssh_command:
        submission = prepared[_SUBMISSION_METADATA_KEY]
        print(submission["ssh_submit_command"])
    return 0


def _cmd_print_ssh_command(args: argparse.Namespace) -> int:
    prepared = load_prepared_submission(Path(args.prepared))
    submission = prepared[_SUBMISSION_METADATA_KEY]
    print(submission["ssh_submit_command"])
    return 0


def _cmd_print_submit_command(args: argparse.Namespace) -> int:
    if args.request:
        commands = build_request_transport_commands(
            request_path=Path(args.request),
            registry_path=Path(args.registry),
            local_config_path=(Path(args.local_config) if args.local_config else None),
        )
    else:
        commands = build_submit_transport_commands(
            prepared_path=Path(args.prepared),
            registry_path=Path(args.registry),
        )
    for command in commands:
        print(command)
    return 0


def _cmd_compose_request(args: argparse.Namespace) -> int:
    request = write_composed_launch_request(
        [Path(path) for path in args.request],
        output_path=Path(args.output),
        batch_id=args.batch_id,
        wave_label=args.wave_label,
    )
    print(
        json.dumps(
            {
                "batch_id": request.batch_id,
                "entry_count": len(request.entries),
                "expected_run_count": sum(
                    entry.expected_run_count for entry in request.entries
                ),
                "output": str(Path(args.output).expanduser().resolve()),
                "variant_ids": list(request.variant_ids),
                "workspace_id": (
                    request.workspace.workspace_id if request.workspace else None
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _controller_stage_dir() -> Path:
    return Path.home() / _REMOTE_STAGE_DIR_SUFFIX


def _require_controller_stage_file(value: str, *, field: str) -> Path:
    stage = _controller_stage_dir().resolve()
    path = Path(value).expanduser().resolve()
    if path.parent != stage:
        raise ValueError(f"{field} must be a direct child of the controller stage directory.")
    return path


def _cmd_ensure_stage(args: argparse.Namespace) -> int:
    if args.protocol not in {
        None,
        _LEGACY_CONTROLLER_PROTOCOL_VERSION,
        _CONTROLLER_PROTOCOL_VERSION,
    }:
        raise ValueError(
            "Controller protocol mismatch: "
            f"requested={args.protocol}, supported="
            f"{_LEGACY_CONTROLLER_PROTOCOL_VERSION},{_CONTROLLER_PROTOCOL_VERSION}"
        )
    stage = _controller_stage_dir()
    stage.mkdir(parents=True, exist_ok=True)
    print(stage)
    return 0


def _cmd_remote_submit(args: argparse.Namespace) -> int:
    envelope_value = getattr(args, "envelope", None)
    if envelope_value and args.protocol != _CONTROLLER_PROTOCOL_VERSION:
        raise ValueError(
            "Controller protocol mismatch: "
            f"requested={args.protocol}, supported={_CONTROLLER_PROTOCOL_VERSION}"
        )
    if not envelope_value and args.protocol not in {
        None,
        _LEGACY_CONTROLLER_PROTOCOL_VERSION,
        _CONTROLLER_PROTOCOL_VERSION,
    }:
        raise ValueError(
            "Controller protocol mismatch: "
            f"requested={args.protocol}, supported="
            f"{_LEGACY_CONTROLLER_PROTOCOL_VERSION},{_CONTROLLER_PROTOCOL_VERSION}"
        )
    registry_path = _require_controller_stage_file(args.registry, field="--registry")
    launch_envelope_digest: str | None = None
    if envelope_value:
        envelope_path = _require_controller_stage_file(
            envelope_value, field="--envelope"
        )
        expected_envelope_digest = _require_sha256(
            args.envelope_digest, field="--envelope-digest"
        )
        observed_envelope_digest = _file_digest(envelope_path)
        if observed_envelope_digest != expected_envelope_digest:
            raise ValueError(
                "Staged launch envelope digest mismatch: "
                f"expected {expected_envelope_digest}, "
                f"observed {observed_envelope_digest}"
            )
        request, root_policy, request_digest, launch_envelope_digest = (
            _read_launch_envelope(envelope_path, uv_bin=args.uv_bin)
        )
        metadata_submission_id = None
    else:
        request_path = _require_controller_stage_file(args.request, field="--request")
        request_raw = json.loads(request_path.read_text(encoding="utf-8"))
        request = _request_from_raw(request_raw, validate_commands=False)
        submission_metadata = request_raw.get(_SUBMISSION_METADATA_KEY)
        metadata_submission_id = (
            str(submission_metadata.get("submission_id", "")).strip()
            if isinstance(submission_metadata, Mapping)
            else None
        )
        root_policy = (
            load_remote_root_policy()
            if any(entry.is_capsule for entry in request.entries)
            else None
        )
        request_digest = _file_digest(request_path)
    registry = build_registry_for_remote_submit(
        request,
        remote_repo=args.remote_repo,
        uv_bin=args.uv_bin,
        submission_id=args.submission_id or metadata_submission_id or None,
        root_policy=root_policy,
        launch_request_digest=request_digest,
        launch_envelope_digest=launch_envelope_digest,
    )
    temporary = registry_path.with_suffix(registry_path.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(registry, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(registry_path)
    print(registry_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Submit batches of HPC runner commands.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ensure_parser = subparsers.add_parser(
        "ensure-stage", help="Create the fixed controller staging directory."
    )
    ensure_parser.add_argument("--protocol", type=int)
    ensure_parser.set_defaults(func=_cmd_ensure_stage)

    compose_parser = subparsers.add_parser(
        "compose-request",
        help="Combine two or more ready requests from one task workspace into one batch.",
    )
    compose_parser.add_argument(
        "--request",
        action="append",
        required=True,
        help="Ready per-variant launch_request.json; repeat once per variant.",
    )
    compose_parser.add_argument("--output", required=True)
    compose_parser.add_argument("--batch-id", required=True)
    compose_parser.add_argument("--wave-label")
    compose_parser.set_defaults(func=_cmd_compose_request)

    prepare_parser = subparsers.add_parser(
        "prepare-submit",
        help="Validate locally, resolve transport metadata, and write a prepared payload for top-level SSH submission.",
    )
    prepare_parser.add_argument("--request", required=True, help="Path to launch_request.json")
    prepare_parser.add_argument("--prepared", required=True, help="Path to write the prepared submission payload")
    prepare_parser.add_argument(
        "--local-config",
        help=(
            "Optional local HPC config path. Use this for an isolated remote "
            "snapshot without changing configs/local_config.yaml."
        ),
    )
    prepare_parser.add_argument(
        "--print-ssh-command",
        action="store_true",
        help="Print the literal top-level ssh remote-submit command without staging or local redirection helpers.",
    )
    prepare_parser.set_defaults(func=_cmd_prepare_submit)

    print_parser = subparsers.add_parser(
        "print-ssh-command",
        help="Print the literal top-level ssh command for a previously prepared submission payload.",
    )
    print_parser.add_argument("--prepared", required=True, help="Path to the prepared submission payload")
    print_parser.set_defaults(func=_cmd_print_ssh_command)

    submit_command_parser = subparsers.add_parser(
        "print-submit-command",
        help="Print the exact no-redirection scp/ssh/scp transport commands in execution order.",
    )
    submit_source = submit_command_parser.add_mutually_exclusive_group(required=True)
    submit_source.add_argument(
        "--request",
        help="Path to the authoritative launch_request.json",
    )
    submit_source.add_argument(
        "--prepared",
        help="Compatibility path to a prepared submission payload",
    )
    submit_command_parser.add_argument(
        "--registry",
        required=True,
        help="Path where run_registry.json should be captured",
    )
    submit_command_parser.add_argument(
        "--local-config",
        help="Ignored local HPC config; required when printing directly from a request outside the default deployment.",
    )
    submit_command_parser.set_defaults(func=_cmd_print_submit_command)

    submit_parser = subparsers.add_parser(
        "submit",
        help="Deprecated: intentionally disabled because Python-wrapped SSH loses the approval-safe command shape.",
    )
    submit_parser.add_argument("--request", required=True, help="Path to launch_request.json")
    submit_parser.add_argument("--registry", required=True, help="Path to write run_registry.json")
    submit_parser.set_defaults(func=_cmd_submit)

    remote_parser = subparsers.add_parser(
        "remote-submit",
        help="Read a staged request, submit it, and atomically write its registry.",
    )
    remote_parser.add_argument("--protocol", type=int)
    remote_parser.add_argument("--remote-repo", required=True, help="Absolute path to the remote repo checkout")
    remote_parser.add_argument("--uv-bin", required=True, help="Absolute path to uv on the remote host")
    remote_source = remote_parser.add_mutually_exclusive_group(required=True)
    remote_source.add_argument("--request", help="Staged request JSON path")
    remote_source.add_argument(
        "--envelope",
        help="Staged self-contained launch payload (.pyz)",
    )
    remote_parser.add_argument(
        "--envelope-digest",
        help="Expected lowercase SHA-256 digest for --envelope",
    )
    remote_parser.add_argument("--registry", required=True, help="Staged registry JSON path")
    remote_parser.add_argument("--submission-id", default=None)
    remote_parser.set_defaults(func=_cmd_remote_submit)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
