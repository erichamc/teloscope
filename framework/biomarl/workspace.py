# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Task-workspace contracts for isolated BioMARL experiment development.

The canonical research task lives outside BioMARL.  This module deliberately
contains only the generic, versioned contract needed to validate a task capsule,
bind it to an adjacent framework checkout, and generate a private uv project.
It does not import or otherwise depend on Teloscope.
"""

from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Mapping, Sequence
import uuid

import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib


TASK_MANIFEST_SCHEMA_VERSION = 1
FRAMEWORK_LOCK_SCHEMA_VERSION = 1
WORKSPACE_SCHEMA_VERSION = 2
SUPPORTED_WORKSPACE_SCHEMA_VERSIONS = frozenset({1, WORKSPACE_SCHEMA_VERSION})
BIOMARL_CAPABILITIES = frozenset(
    {
        "artifact-v2",
        "experiment-schema-v2",
        "exogenous-function-provider-v1",
        "installed-runner-v1",
        "hex-packed-placement-v1",
        "hierarchical-control-v1",
        "episode-program-ppo-v1",
        "isolated-task-workspace-v1",
        "reward-signal-population-fractions-v1",
        "reward-provider-api-v1",
        "task-assets-v1",
        "variant-workflow-v1",
        "shared-focal-events-v1",
    }
)

_IDENTIFIER_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_RESERVED_WORKSPACE_PREFIXES = ("regime-", "variant-", "run-")


def validate_task_framework_separation(
    *, task_root: str | Path, framework_root: str | Path
) -> None:
    """Reject task state nested inside the framework source checkout."""
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    if task == framework or framework in task.parents:
        raise ValueError(
            "Task root must be outside the BioMARL framework root. "
            "Place the task in a sibling directory"
        )


def _source_framework_checkout() -> Path | None:
    """Return the active BioMARL source root when this is a source checkout."""
    root = Path(__file__).resolve().parents[1]
    if (root / "pyproject.toml").is_file() and (root / "biomarl").is_dir():
        return root
    return None


def validate_identifier(value: Any, *, field: str) -> str:
    """Return a canonical task-scoped identifier or raise a precise error."""
    identifier = _require_text(value, field=field)
    if not _IDENTIFIER_RE.fullmatch(identifier):
        raise ValueError(
            f"{field} must use lowercase letters, numbers, dot, underscore, or dash "
            "with no repeated or trailing separators"
        )
    return identifier


def validate_provider_id(value: Any, *, field: str = "provider_id") -> str:
    """Validate the shared package/provider/URI-scheme identifier grammar."""
    identifier = _require_text(value, field=field)
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:[.-][a-z0-9]+)*", identifier):
        raise ValueError(
            f"{field} must be lowercase and URI-safe (letters, numbers, dot, and dash)"
        )
    return identifier


def _require_mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _require_text(value: Any, *, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field} must be a non-empty string")
    return text


def _text_tuple(value: Any, *, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field} must be a sequence of strings")
    result = tuple(_require_text(item, field=field) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{field} contains duplicate values")
    return result


def _relative_capsule_path(root: Path, value: Any, *, field: str) -> Path:
    raw = Path(_require_text(value, field=field))
    if raw.is_absolute():
        raise ValueError(f"{field} must be relative to the task root")
    resolved = (root / raw).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"{field} escapes the task root")
    return resolved


@dataclass(frozen=True)
class TaskManifest:
    """Validated identity and entrypoints for one independently movable task."""

    path: Path
    task_id: str
    version: str
    distribution: str
    import_package: str
    providers: tuple[str, ...]
    legacy_providers: tuple[str, ...]
    hydra_choices: tuple[str, ...]
    data_manifest: Path
    evidence_manifest: Path | None
    framework_distribution: str
    framework_requires: str
    required_capabilities: tuple[str, ...]
    maturity: str
    execution_inputs: tuple[Path, ...]
    evidence_paths: tuple[Path, ...]

    @property
    def root(self) -> Path:
        return self.path.parent


@dataclass(frozen=True)
class FrameworkLock:
    """Recorded framework source identity required by a task capsule."""

    path: Path
    distribution: str
    version: str | None
    repository: str | None
    base_commit: str | None
    head_commit: str | None
    dirty: bool
    diff_digest: str | None
    patch: Path | None
    capabilities: tuple[str, ...]
    runtime_source_digest: str | None = None


@dataclass(frozen=True)
class WorkspaceDescriptor:
    """Resolved mutable roots for one isolated task execution workspace."""

    path: Path
    workspace_id: str
    task_root: Path
    framework_root: Path
    environment_root: Path
    output_root: Path
    task_manifest: Path
    framework_lock: Path | None
    task_id: str | None = None
    execution_location: str = "local"
    environment_id: str | None = None
    launch_ready: bool = False


def load_task_manifest(path: str | Path) -> TaskManifest:
    manifest_path = Path(path).expanduser().resolve()
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parent
    document = _require_mapping(raw, field="task manifest")
    schema_version = int(document.get("schema_version", 0))
    if schema_version != TASK_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported task manifest schema {schema_version}; "
            f"expected {TASK_MANIFEST_SCHEMA_VERSION}"
        )

    task = _require_mapping(document.get("task"), field="task")
    package = _require_mapping(document.get("package"), field="package")
    framework = _require_mapping(document.get("framework"), field="framework")
    providers = tuple(
        validate_provider_id(value, field="package.providers")
        for value in _text_tuple(package.get("providers"), field="package.providers")
    )
    import_package = _require_text(package.get("import_package"), field="package.import_package")
    if not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", import_package):
        raise ValueError("package.import_package must be a valid lowercase Python package")
    hydra_choices = _text_tuple(package.get("hydra_choices"), field="package.hydra_choices")
    for choice in hydra_choices:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._-]*", choice):
            raise ValueError(f"package.hydra_choices contains invalid choice {choice!r}")

    data_manifest = _relative_capsule_path(
        root,
        document.get("data_manifest", "data/manifest.yaml"),
        field="data_manifest",
    )
    evidence_manifest_value = document.get("evidence_manifest")
    evidence_manifest = (
        _relative_capsule_path(
            root,
            evidence_manifest_value,
            field="evidence_manifest",
        )
        if evidence_manifest_value
        else None
    )
    task_id = validate_identifier(task.get("id"), field="task.id")
    maturity = str(task.get("maturity", "executable")).strip().lower()
    if maturity not in {"archived", "config-only", "executable", "launch-ready"}:
        raise ValueError(
            "task.maturity must be archived, config-only, executable, or launch-ready"
        )
    execution = _require_mapping(document.get("execution", {}), field="execution")
    execution_inputs = tuple(
        _relative_capsule_path(root, value, field="execution.inputs")
        for value in _text_tuple(execution.get("inputs"), field="execution.inputs")
    )
    evidence_paths = tuple(
        _relative_capsule_path(root, value, field="execution.evidence")
        for value in _text_tuple(execution.get("evidence"), field="execution.evidence")
    )
    return TaskManifest(
        path=manifest_path,
        task_id=task_id,
        version=_require_text(task.get("version"), field="task.version"),
        distribution=_require_text(package.get("distribution"), field="package.distribution"),
        import_package=import_package,
        providers=providers,
        legacy_providers=_text_tuple(
            package.get("legacy_providers"), field="package.legacy_providers"
        ),
        hydra_choices=hydra_choices,
        data_manifest=data_manifest,
        evidence_manifest=evidence_manifest,
        framework_distribution=_require_text(
            framework.get("distribution", "biomarl"), field="framework.distribution"
        ),
        framework_requires=_require_text(
            framework.get("requires"), field="framework.requires"
        ),
        required_capabilities=_text_tuple(
            framework.get("capabilities"), field="framework.capabilities"
        ),
        maturity=maturity,
        execution_inputs=execution_inputs,
        evidence_paths=evidence_paths,
    )


def load_framework_lock(path: str | Path, *, task_root: str | Path | None = None) -> FrameworkLock:
    lock_path = Path(path).expanduser().resolve()
    document = _require_mapping(
        json.loads(lock_path.read_text(encoding="utf-8")), field="framework lock"
    )
    schema_version = int(document.get("schema_version", 0))
    if schema_version != FRAMEWORK_LOCK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported framework lock schema {schema_version}; "
            f"expected {FRAMEWORK_LOCK_SCHEMA_VERSION}"
        )
    framework = _require_mapping(document.get("framework"), field="framework")
    patch_value = framework.get("patch")
    patch = None
    if patch_value:
        root = Path(task_root).expanduser().resolve() if task_root else lock_path.parent
        patch = _relative_capsule_path(root, patch_value, field="framework.patch")
    return FrameworkLock(
        path=lock_path,
        distribution=_require_text(
            framework.get("distribution", "biomarl"), field="framework.distribution"
        ),
        version=str(framework["version"]) if framework.get("version") is not None else None,
        repository=str(framework["repository"]) if framework.get("repository") else None,
        base_commit=str(framework["base_commit"]) if framework.get("base_commit") else None,
        head_commit=str(framework["head_commit"]) if framework.get("head_commit") else None,
        dirty=bool(framework.get("dirty", False)),
        diff_digest=str(framework["diff_digest"]) if framework.get("diff_digest") else None,
        patch=patch,
        capabilities=_text_tuple(document.get("capabilities"), field="capabilities"),
        runtime_source_digest=(
            str(framework["runtime_source_digest"])
            if framework.get("runtime_source_digest")
            else None
        ),
    )


def load_workspace_descriptor(path: str | Path) -> WorkspaceDescriptor:
    descriptor_path = Path(path).expanduser().resolve()
    document = _require_mapping(
        json.loads(descriptor_path.read_text(encoding="utf-8")), field="workspace descriptor"
    )
    schema_version = int(document.get("schema_version", 0))
    if schema_version not in SUPPORTED_WORKSPACE_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported workspace schema {schema_version}; expected one of "
            f"{sorted(SUPPORTED_WORKSPACE_SCHEMA_VERSIONS)}"
        )
    roots = _require_mapping(document.get("roots"), field="roots")
    return WorkspaceDescriptor(
        path=descriptor_path,
        workspace_id=_require_text(document.get("workspace_id"), field="workspace_id"),
        task_root=Path(_require_text(roots.get("task"), field="roots.task")).expanduser().resolve(),
        framework_root=Path(
            _require_text(roots.get("framework"), field="roots.framework")
        ).expanduser().resolve(),
        environment_root=Path(
            _require_text(roots.get("environment"), field="roots.environment")
        ).expanduser().resolve(),
        output_root=Path(
            _require_text(roots.get("output"), field="roots.output")
        ).expanduser().resolve(),
        task_manifest=Path(
            _require_text(document.get("task_manifest"), field="task_manifest")
        ).expanduser().resolve(),
        framework_lock=(
            Path(str(document["framework_lock"])).expanduser().resolve()
            if document.get("framework_lock")
            else None
        ),
        task_id=str(document["task_id"]) if document.get("task_id") else None,
        execution_location=str(document.get("execution_location", "local")),
        environment_id=(
            str(document["environment_id"]) if document.get("environment_id") else None
        ),
        launch_ready=bool(document.get("launch_ready", False)),
    )


def _run_git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout.strip()


def _git_diff_bytes(root: Path) -> bytes:
    unstaged = subprocess.run(
        ["git", "-C", str(root), "diff", "--binary", "--no-ext-diff"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout
    staged = subprocess.run(
        ["git", "-C", str(root), "diff", "--binary", "--cached", "--no-ext-diff"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout
    untracked = _run_git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    untracked_records = bytearray()
    for relative in sorted(line for line in untracked if line):
        path = root / relative
        untracked_records.extend(relative.encode("utf-8"))
        untracked_records.extend(b"\0")
        if path.is_file():
            untracked_records.extend(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        untracked_records.extend(b"\n")
    return (
        unstaged
        + b"\n--STAGED--\n"
        + staged
        + b"\n--UNTRACKED-CONTENT--\n"
        + bytes(untracked_records)
    )


def _git_diff_digest(root: Path) -> str:
    """Hash dirty Git state without materializing potentially large binary diffs."""
    digest = hashlib.sha256()
    for label, args in (
        (b"UNSTAGED\0", ("diff", "--binary", "--no-ext-diff")),
        (b"STAGED\0", ("diff", "--binary", "--cached", "--no-ext-diff")),
    ):
        digest.update(label)
        process = subprocess.Popen(
            ["git", "-C", str(root), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert process.stdout is not None
        for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
            digest.update(chunk)
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, process.args, stderr=stderr)
    digest.update(b"UNTRACKED\0")
    untracked = _run_git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    for relative in sorted(line for line in untracked if line):
        path = root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        if path.is_file():
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


_VOLATILE_TREE_PARTS = frozenset(
    {".venv", ".uv-cache", ".pytest_cache", ".mypy_cache", ".ruff_cache", "__pycache__"}
)


def _update_digest_from_file(digest: "hashlib._Hash", path: Path) -> None:
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def digest_path(path: str | Path) -> str:
    """Digest one file or a directory tree using stable relative paths."""
    source = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    if source.is_file():
        _update_digest_from_file(digest, source)
    elif source.is_dir():
        for child in sorted(item for item in source.rglob("*") if item.is_file()):
            relative = child.relative_to(source)
            if any(part in _VOLATILE_TREE_PARTS for part in relative.parts):
                continue
            digest.update(relative.as_posix().encode("utf-8"))
            digest.update(b"\0")
            _update_digest_from_file(digest, child)
    else:
        raise FileNotFoundError(source)
    return f"sha256:{digest.hexdigest()}"


_CAPSULE_EXCLUDED_PARTS = _VOLATILE_TREE_PARTS | frozenset(
    {
        ".git",
        ".biomarl-workspace",
        "runs",
        "variants",
        "regimes",
        "history",
        "launches",
        "assessments",
        "archive",
        "videos",
    }
)

_RUNTIME_SOURCE_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".json", ".toml", ".sh"})


def runtime_source_digest(root: str | Path) -> str:
    """Digest executable/package source independently of unrelated Git dirtiness."""
    source_root = Path(root).expanduser().resolve()
    if (source_root / "biomarl").is_dir():
        candidates = [source_root / "biomarl"]
        candidates.extend(path for path in (source_root / "pyproject.toml",) if path.is_file())
    elif (source_root / "src").is_dir():
        candidates = [source_root / "src"]
        candidates.extend(
            path
            for path in (source_root / "pyproject.toml", source_root / "task.yaml")
            if path.is_file()
        )
    else:
        candidates = [source_root]
    digest = hashlib.sha256()
    files: set[Path] = set()
    for candidate in candidates:
        if candidate.is_file():
            files.add(candidate)
        elif candidate.is_dir():
            files.update(item for item in candidate.rglob("*") if item.is_file())
    for child in sorted(files):
        relative = child.relative_to(source_root)
        if any(part in _CAPSULE_EXCLUDED_PARTS for part in relative.parts):
            continue
        if child.suffix.lower() not in _RUNTIME_SOURCE_SUFFIXES:
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        _update_digest_from_file(digest, child)
    return f"sha256:{digest.hexdigest()}"


def capsule_source_digest(task_root: str | Path, *, version: int = 2) -> str:
    """Hash task sources. Version 1 reproduces historical records including build output."""
    if version not in (1, 2):
        raise ValueError(f"Unknown capsule source digest version {version}")
    root = Path(task_root).expanduser().resolve()
    digest = hashlib.sha256()
    for child in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = child.relative_to(root)
        if any(part in _CAPSULE_EXCLUDED_PARTS for part in relative.parts):
            continue
        if version == 2 and (
            relative.parts[0] in {"build", "dist"}
            or any(part.endswith((".egg-info", ".dist-info")) for part in relative.parts)
        ):
            continue
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        _update_digest_from_file(digest, child)
    return f"sha256:{digest.hexdigest()}"


def git_source_identity(root: str | Path) -> dict[str, Any]:
    """Capture enough Git and dirty-source identity to distinguish private clones."""
    source_root = Path(root).expanduser().resolve()
    repository = None
    head = None
    status = ""
    try:
        repository = _run_git(source_root, "remote", "get-url", "origin") or None
    except subprocess.CalledProcessError:
        pass
    try:
        head = _run_git(source_root, "rev-parse", "HEAD") or None
        status = _run_git(source_root, "status", "--porcelain=v1")
        diff_digest = _git_diff_digest(source_root) if status else None
    except subprocess.CalledProcessError:
        diff_digest = None
        status = "not-a-git-worktree"
    return {
        "root": str(source_root),
        "repository": repository,
        "base_commit": head,
        "head_commit": head,
        "dirty": bool(status),
        "diff_digest": diff_digest,
    }


def framework_patch_bytes(framework_root: str | Path) -> bytes:
    """Create an applyable binary patch for tracked and untracked framework files."""
    root = Path(framework_root).expanduser().resolve()
    tracked = subprocess.run(
        ["git", "-C", str(root), "diff", "--binary", "HEAD", "--"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout
    chunks = [tracked]
    untracked = _run_git(root, "ls-files", "--others", "--exclude-standard").splitlines()
    for relative in sorted(line for line in untracked if line and (root / line).is_file()):
        result = subprocess.run(
            ["git", "diff", "--no-index", "--binary", "--", "/dev/null", relative],
            cwd=root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode not in {0, 1}:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
        chunks.append(result.stdout)
    return b"\n".join(chunk for chunk in chunks if chunk)


def _iter_selected_files(path: Path, *, task_root: Path, explicit: bool) -> list[Path]:
    if not path.exists():
        raise FileNotFoundError(path)
    candidates = [path] if path.is_file() else sorted(item for item in path.rglob("*") if item.is_file())
    selected: list[Path] = []
    for child in candidates:
        relative = child.relative_to(task_root)
        if any(part in _VOLATILE_TREE_PARTS | {".git", ".biomarl-workspace"} for part in relative.parts):
            continue
        if not explicit and any(part in _CAPSULE_EXCLUDED_PARTS for part in relative.parts):
            continue
        if not explicit and child.suffix.lower() not in _RUNTIME_SOURCE_SUFFIXES | {".md"}:
            continue
        if any(part.endswith(".egg-info") for part in relative.parts):
            continue
        selected.append(child)
    return selected


def _variant_document(
    value: str | Path | Mapping[str, Any] | None,
    *,
    task_root: Path,
) -> tuple[dict[str, Any] | None, Path | None]:
    if value is None:
        return None, None
    if isinstance(value, Mapping):
        return dict(value), None
    path = Path(value).expanduser()
    if not path.exists() and len(path.parts) == 1:
        path = task_root / "variants" / path.name / "variant.json"
    elif path.is_dir():
        path = path / "variant.json"
    path = path.resolve()
    document = _require_mapping(
        json.loads(path.read_text(encoding="utf-8")), field="variant record"
    )
    return dict(document), path


def plan_execution_bundle(
    *,
    task_root: str | Path,
    variant: str | Path | Mapping[str, Any] | None = None,
    strict_inputs: bool = True,
) -> dict[str, Any]:
    """Return a fail-closed, variant-driven execution bundle inventory."""
    task = Path(task_root).expanduser().resolve()
    manifest = load_task_manifest(task / "task.yaml")
    data = resolved_data_manifest(
        manifest.data_manifest,
        task_root=task,
        metadata_only=not strict_inputs,
    )
    variant_document, variant_path = _variant_document(variant, task_root=task)

    selected: dict[Path, set[str]] = {}

    def add(path: Path, reason: str, *, explicit: bool = False) -> None:
        resolved = path.expanduser().resolve()
        if resolved != task and task not in resolved.parents:
            raise ValueError(f"Execution input escapes the task root: {resolved}")
        for child in _iter_selected_files(resolved, task_root=task, explicit=explicit):
            selected.setdefault(child, set()).add(reason)

    metadata_names = [
        "task.yaml",
        "framework.lock.json",
        "pyproject.toml",
        "uv.lock",
        manifest.data_manifest.relative_to(task).as_posix(),
    ]
    for name in metadata_names:
        path = task / name
        if path.is_file():
            add(path, f"task.{name}")
    for name in ("src", "tests"):
        path = task / name
        if path.is_dir():
            add(path, f"task.{name}")
    for path in manifest.execution_inputs:
        add(path, "task.execution.inputs", explicit=True)

    if variant_document is None:
        for logical_name, record in data["input_assets"].items():
            path_value = record.get("resolved_path")
            if path_value:
                add(
                    Path(str(path_value)),
                    f"manifest.assets.{logical_name}",
                    explicit=True,
                )
    else:
        inputs = variant_document.get("execution_inputs", [])
        if not isinstance(inputs, Sequence) or isinstance(inputs, (str, bytes)):
            raise ValueError("variant.execution_inputs must be a sequence")
        for index, raw in enumerate(inputs):
            if isinstance(raw, Mapping):
                path_value = raw.get("path")
                reason = str(raw.get("reason", f"variant.execution_inputs.{index}"))
            else:
                path_value = raw
                reason = f"variant.execution_inputs.{index}"
            add(
                _relative_capsule_path(task, path_value, field=f"execution_inputs.{index}"),
                reason,
                explicit=True,
            )
        if variant_path is not None and variant_path.parent == task / "variants" / variant_path.parent.name:
            # The record itself is provenance, not a runtime input. Only its explicitly
            # listed resolved config/asset files are transported.
            pass

    inventory = []
    digest = hashlib.sha256()
    total_bytes = 0
    for path in sorted(selected, key=lambda item: item.relative_to(task).as_posix()):
        relative = path.relative_to(task).as_posix()
        file_digest = digest_path(path)
        size = path.stat().st_size
        reasons = sorted(selected[path])
        inventory.append(
            {"path": relative, "digest": file_digest, "size": size, "reasons": reasons}
        )
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
        total_bytes += size
    return {
        "schema_version": 1,
        "task_id": manifest.task_id,
        "variant_id": variant_document.get("variant_id") if variant_document else None,
        "inventory": inventory,
        "file_count": len(inventory),
        "total_bytes": total_bytes,
        "bundle_digest": f"sha256:{digest.hexdigest()}",
    }


def _promotable_files(task_root: Path) -> list[Path]:
    """Compatibility helper returning the default explicit bundle inventory."""
    plan = plan_execution_bundle(task_root=task_root)
    return [task_root / str(item["path"]) for item in plan["inventory"]]


def export_task_capsule(
    *,
    task_root: str | Path,
    archive_path: str | Path,
    framework_root: str | Path | None = None,
    variant: str | Path | Mapping[str, Any] | None = None,
    strict: bool = True,
) -> Path:
    """Export a task capsule plus a separately identified framework patch."""
    task = Path(task_root).expanduser().resolve()
    archive = Path(os.path.abspath(os.path.expanduser(str(archive_path))))
    manifest = load_task_manifest(task / "task.yaml")
    lock_path = task / "framework.lock.json"
    lock = (
        load_framework_lock(lock_path, task_root=task)
        if strict or lock_path.is_file()
        else None
    )
    resolved_data_manifest(
        manifest.data_manifest,
        task_root=task,
        metadata_only=not strict,
    )
    bundle_plan = plan_execution_bundle(
        task_root=task,
        variant=variant,
        strict_inputs=strict,
    )
    files = [task / str(item["path"]) for item in bundle_plan["inventory"]]
    variant_document, _variant_path = _variant_document(variant, task_root=task)
    if variant_document is not None:
        capsule_record = variant_document.get("execution_capsule")
        if isinstance(capsule_record, Mapping):
            capsule_manifest = _relative_capsule_path(
                task,
                capsule_record.get("manifest"),
                field="variant.execution_capsule.manifest",
            )
            if not capsule_manifest.is_file():
                raise FileNotFoundError(
                    f"Variant execution capsule manifest is missing: {capsule_manifest}"
                )
            if digest_path(capsule_manifest) != str(
                capsule_record.get("manifest_digest", "")
            ):
                raise ValueError("Variant execution capsule manifest digest is stale")
            files.append(capsule_manifest)
    files = list(dict.fromkeys(files))
    file_digests = {
        path.relative_to(task).as_posix(): digest_path(path)
        for path in files
    }
    framework_identity = (
        git_source_identity(framework_root) if framework_root is not None else None
    )
    patch_bytes = b""
    patch_relative = None
    if framework_root is not None and framework_identity and framework_identity["dirty"]:
        patch_bytes = framework_patch_bytes(framework_root)
        if not patch_bytes:
            raise ValueError("Framework is dirty but no exportable patch content was produced")
        patch_relative = "framework-patches/biomarl.patch"

    export_manifest = {
        "schema_version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "task_id": manifest.task_id,
        "task_version": manifest.version,
        "workflow_level": "canonical" if strict else "dev",
        "task_source_digest": bundle_plan["bundle_digest"],
        "files": file_digests,
        "bundle": bundle_plan,
        "framework": framework_identity,
        "framework_lock_digest": digest_path(lock.path) if lock is not None else None,
        "framework_patch": (
            {
                "path": patch_relative,
                "digest": f"sha256:{hashlib.sha256(patch_bytes).hexdigest()}",
            }
            if patch_relative
            else None
        ),
    }
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(archive.suffix + f".{uuid.uuid4().hex}.tmp")
    with tarfile.open(temporary, mode="w:gz") as bundle:
        for path in files:
            bundle.add(path, arcname=f"task/{path.relative_to(task).as_posix()}", recursive=False)
        if patch_relative:
            with tempfile.NamedTemporaryFile() as handle:
                handle.write(patch_bytes)
                handle.flush()
                bundle.add(handle.name, arcname=patch_relative, recursive=False)
        encoded = (json.dumps(export_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        info = tarfile.TarInfo("export-manifest.json")
        info.size = len(encoded)
        info.mtime = int(datetime.now(timezone.utc).timestamp())
        import io

        bundle.addfile(info, io.BytesIO(encoded))
    temporary.replace(archive)
    return archive


def export_framework_snapshot(
    *,
    framework_root: str | Path,
    archive_path: str | Path,
    archive_root_name: str,
) -> Path:
    """Export the exact buildable framework runtime into a content-addressed tree."""
    framework = Path(framework_root).expanduser().resolve()
    archive = Path(os.path.abspath(os.path.expanduser(str(archive_path))))
    root_name = validate_identifier(archive_root_name, field="archive_root_name")
    required = [framework / "biomarl", framework / "pyproject.toml", framework / "uv.lock"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Framework snapshot is missing required build inputs: " + ", ".join(missing)
        )
    selected = [framework / "pyproject.toml", framework / "uv.lock"]
    readme = framework / "README.md"
    if readme.is_file():
        selected.append(readme)
    selected.extend(
        child
        for child in sorted((framework / "biomarl").rglob("*"))
        if child.is_file()
        and not child.is_symlink()
        and not any(part in _VOLATILE_TREE_PARTS for part in child.relative_to(framework).parts)
    )
    manifest = {
        "schema_version": 1,
        "runtime_source_digest": runtime_source_digest(framework),
        "files": {
            path.relative_to(framework).as_posix(): digest_path(path)
            for path in selected
        },
    }
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_suffix(archive.suffix + f".{uuid.uuid4().hex}.tmp")
    with tarfile.open(temporary, mode="w:gz") as bundle:
        for path in selected:
            bundle.add(
                path,
                arcname=f"{root_name}/{path.relative_to(framework).as_posix()}",
                recursive=False,
            )
        encoded = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        import io

        info = tarfile.TarInfo(f"{root_name}/framework-snapshot.json")
        info.size = len(encoded)
        info.mtime = int(datetime.now(timezone.utc).timestamp())
        bundle.addfile(info, io.BytesIO(encoded))
    temporary.replace(archive)
    return archive


def import_task_capsule(
    *,
    archive_path: str | Path,
    destination_root: str | Path,
    run_tests: bool = True,
    update_existing: bool = False,
) -> Path:
    """Verify and import one capsule without overwriting a canonical task."""
    archive = Path(os.path.abspath(os.path.expanduser(str(archive_path))))
    destination = Path(destination_root).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="biomarl-task-import-") as temporary_text:
        temporary = Path(temporary_text)
        with tarfile.open(archive, mode="r:*") as bundle:
            members = bundle.getmembers()
            for member in members:
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts or member.issym() or member.islnk():
                    raise ValueError(f"Unsafe task export member: {member.name}")
            if sys.version_info >= (3, 12):
                bundle.extractall(temporary, filter="data")
            else:  # Members were explicitly validated above for Python 3.10/3.11.
                bundle.extractall(temporary)
        export_manifest_path = temporary / "export-manifest.json"
        export_manifest = _require_mapping(
            json.loads(export_manifest_path.read_text(encoding="utf-8")),
            field="export manifest",
        )
        task = temporary / "task"
        manifest = load_task_manifest(task / "task.yaml")
        if manifest.task_id != export_manifest.get("task_id"):
            raise ValueError("Export task identity does not match task.yaml")
        expected_files = _require_mapping(export_manifest.get("files"), field="export files")
        actual_files = {
            path.relative_to(task).as_posix(): digest_path(path)
            for path in sorted(item for item in task.rglob("*") if item.is_file())
        }
        if dict(expected_files) != actual_files:
            raise ValueError("Exported task file inventory or digest does not match its manifest")
        bundle_record = export_manifest.get("bundle")
        if isinstance(bundle_record, Mapping):
            digest = hashlib.sha256()
            inventory = bundle_record.get("inventory", [])
            if not isinstance(inventory, Sequence) or isinstance(inventory, (str, bytes)):
                raise ValueError("Exported execution bundle inventory is invalid")
            bundle_files = {
                str(record.get("path")): actual_files.get(str(record.get("path")))
                for record in inventory
                if isinstance(record, Mapping)
            }
            if None in bundle_files.values():
                raise ValueError("Exported execution bundle inventory file is missing")
            for relative, file_digest in sorted(bundle_files.items()):
                digest.update(relative.encode("utf-8"))
                digest.update(b"\0")
                assert file_digest is not None
                digest.update(file_digest.encode("ascii"))
                digest.update(b"\n")
            if f"sha256:{digest.hexdigest()}" != str(bundle_record.get("bundle_digest")):
                raise ValueError("Exported execution bundle digest does not match its manifest")
        patch_record = export_manifest.get("framework_patch")
        if isinstance(patch_record, Mapping):
            patch_path = temporary / str(patch_record["path"])
            if digest_path(patch_path) != str(patch_record["digest"]):
                raise ValueError("Exported framework patch digest mismatch")

        task_slug = manifest.task_id.rsplit(".", 1)[-1]
        target = destination / task_slug
        source_framework = _source_framework_checkout()
        if source_framework is not None:
            validate_task_framework_separation(
                task_root=target, framework_root=source_framework
            )
        if target.exists() and not update_existing:
            raise FileExistsError(f"Canonical task already exists: {target}")
        for existing_manifest_path in destination.glob("*/task.yaml") if destination.exists() else ():
            if existing_manifest_path.parent.resolve() == target.resolve():
                continue
            existing = load_task_manifest(existing_manifest_path)
            namespace_overlap = set(existing.providers) & set(manifest.providers)
            choice_overlap = set(existing.hydra_choices) & set(manifest.hydra_choices)
            if namespace_overlap or choice_overlap or existing.task_id == manifest.task_id:
                raise ValueError(
                    f"Task namespace collides with existing capsule {existing.root}"
                )
        destination.mkdir(parents=True, exist_ok=True)
        if target.exists():
            existing_manifest = load_task_manifest(target / "task.yaml")
            if existing_manifest.task_id != manifest.task_id:
                raise ValueError("Existing remote task identity does not match imported bundle")
            for source_file in sorted(item for item in task.rglob("*") if item.is_file()):
                relative = source_file.relative_to(task)
                target_file = target / relative
                if target_file.exists():
                    if digest_path(target_file) != digest_path(source_file):
                        raise ValueError(
                            f"Existing task input differs from imported bundle: {relative}"
                        )
                    continue
                target_file.parent.mkdir(parents=True, exist_ok=True)
                temporary_file = target_file.with_suffix(target_file.suffix + ".tmp")
                shutil.copy2(source_file, temporary_file)
                temporary_file.replace(target_file)
        else:
            shutil.copytree(task, target)
        if patch_record:
            patch_target = target / "framework-patches" / "biomarl.patch"
            patch_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(temporary / str(patch_record["path"]), patch_target)
        if run_tests and (target / "tests").is_dir():
            test_environment = os.environ.copy()
            source_root = target / "src"
            python_path = [str(source_root)] if source_root.is_dir() else []
            existing_python_path = test_environment.get("PYTHONPATH")
            if existing_python_path:
                python_path.append(existing_python_path)
            if python_path:
                test_environment["PYTHONPATH"] = os.pathsep.join(python_path)
            subprocess.run(
                [sys.executable, "-m", "pytest", str(target / "tests")],
                cwd=target,
                env=test_environment,
                check=True,
            )
        return target


def resolved_data_manifest(
    path: str | Path,
    *,
    task_root: str | Path,
    metadata_only: bool = False,
) -> dict[str, Any]:
    """Validate and resolve the versioned task data manifest for run provenance."""
    manifest_path = Path(path).expanduser().resolve()
    root = Path(task_root).expanduser().resolve()
    raw_bytes = manifest_path.read_bytes()
    document = _require_mapping(yaml.safe_load(raw_bytes), field="data manifest")
    if int(document.get("schema_version", 0)) != 1:
        raise ValueError("Unsupported data manifest schema; expected 1")
    assets = _require_mapping(document.get("assets", {}), field="data manifest assets")
    resolved_assets: dict[str, Any] = {}
    input_assets: dict[str, Any] = {}
    for logical_name, raw_record in sorted(assets.items(), key=lambda item: str(item[0])):
        if isinstance(raw_record, str):
            record: Mapping[str, Any] = {"mode": "tracked", "path": raw_record}
        else:
            record = _require_mapping(raw_record, field=f"assets.{logical_name}")
        mode = str(record.get("mode", "tracked"))
        if mode not in {"tracked", "external", "generated", "local"}:
            raise ValueError(f"assets.{logical_name}.mode has unsupported value '{mode}'")
        role = str(record.get("role", "input")).strip().lower()
        if role not in {"input", "evidence", "operational"}:
            raise ValueError(
                f"assets.{logical_name}.role must be input, evidence, or operational"
            )
        resolved_path = None
        actual_digest = None
        path_value = record.get("path")
        if path_value:
            resolved_path = _relative_capsule_path(
                root, path_value, field=f"assets.{logical_name}.path"
            )
            if resolved_path.exists():
                actual_digest = digest_path(resolved_path)
        expected_digest = record.get("digest")
        if (
            not metadata_only
            and role == "input"
            and expected_digest
            and actual_digest
            and str(expected_digest) != actual_digest
        ):
            raise ValueError(
                f"assets.{logical_name} digest mismatch: expected {expected_digest}, "
                f"found {actual_digest}"
            )
        if (
            not metadata_only
            and role == "input"
            and mode == "tracked"
            and (resolved_path is None or not resolved_path.exists())
        ):
            raise FileNotFoundError(f"Tracked task asset is missing: {logical_name}")
        resolved_record = {
            **{str(key): value for key, value in record.items()},
            "mode": mode,
            "role": role,
            "resolved_path": str(resolved_path) if resolved_path else None,
            "resolved_digest": actual_digest,
            "available": bool(resolved_path and resolved_path.exists()),
        }
        resolved_assets[str(logical_name)] = resolved_record
        if role == "input":
            input_assets[str(logical_name)] = resolved_record
    normalized_inputs = {
        name: {
            key: value
            for key, value in record.items()
            if key not in {"resolved_path", "available"}
        }
        for name, record in input_assets.items()
    }
    return {
        "path": str(manifest_path),
        "digest": f"sha256:{hashlib.sha256(raw_bytes).hexdigest()}",
        "input_digest": "sha256:"
        + hashlib.sha256(
            json.dumps(normalized_inputs, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
        "document": dict(document),
        "resolved_assets": resolved_assets,
        "input_assets": input_assets,
    }


def validate_task_capsule(
    task_root: str | Path,
    *,
    metadata_only: bool = False,
) -> dict[str, Any]:
    """Validate task metadata and, by default, all resolved scientific inputs."""
    task = Path(task_root).expanduser().resolve()
    manifest = load_task_manifest(task / "task.yaml")
    lock = load_framework_lock(task / "framework.lock.json", task_root=task)
    missing = sorted(set(manifest.required_capabilities) - set(lock.capabilities))
    if missing:
        raise ValueError(f"Framework lock is missing required capabilities: {', '.join(missing)}")
    unsupported = sorted(set(manifest.required_capabilities) - BIOMARL_CAPABILITIES)
    if unsupported:
        raise ValueError(f"Running framework lacks required capabilities: {', '.join(unsupported)}")
    data = resolved_data_manifest(
        manifest.data_manifest,
        task_root=task,
        metadata_only=metadata_only,
    )
    evidence_count = 0
    if manifest.evidence_manifest is not None and manifest.evidence_manifest.is_file():
        evidence_document = _require_mapping(
            yaml.safe_load(manifest.evidence_manifest.read_text(encoding="utf-8")),
            field="evidence manifest",
        )
        if int(evidence_document.get("schema_version", 0)) != 1:
            raise ValueError("Unsupported evidence manifest schema; expected 1")
        evidence_records = _require_mapping(
            evidence_document.get("records", {}), field="evidence records"
        )
        evidence_count = len(evidence_records)
    return {
        "schema_version": 1,
        "task_id": manifest.task_id,
        "maturity": manifest.maturity,
        "validation": "metadata-only" if metadata_only else "strict",
        "status": "valid",
        "task_manifest_digest": digest_path(manifest.path),
        "framework_lock_digest": digest_path(lock.path),
        "input_manifest_digest": data["input_digest"],
        "input_asset_count": len(data["input_assets"]),
        "evidence_record_count": evidence_count,
    }


def validate_dev_task_capsule(task_root: str | Path) -> dict[str, Any]:
    """Validate current task inputs without requiring a reproducibility lock."""
    task = Path(task_root).expanduser().resolve()
    manifest = load_task_manifest(task / "task.yaml")
    data = resolved_data_manifest(
        manifest.data_manifest,
        task_root=task,
        metadata_only=True,
    )
    unavailable = sorted(
        name
        for name, record in data["input_assets"].items()
        if record.get("resolved_path") and not record.get("available")
    )
    missing_execution_inputs = sorted(
        str(path.relative_to(task))
        for path in manifest.execution_inputs
        if not path.exists()
    )
    if unavailable or missing_execution_inputs:
        details = [*(f"asset:{name}" for name in unavailable)]
        details.extend(f"execution_input:{path}" for path in missing_execution_inputs)
        raise FileNotFoundError(
            "Dev task runtime inputs are unavailable: " + ", ".join(details)
        )
    lock_path = task / "framework.lock.json"
    return {
        "schema_version": 1,
        "workflow_level": "dev",
        "task_id": manifest.task_id,
        "maturity": manifest.maturity,
        "validation": "dev-mechanical",
        "status": "valid",
        "task_manifest_digest": digest_path(manifest.path),
        "framework_lock_digest": digest_path(lock_path) if lock_path.is_file() else None,
        "input_manifest_digest": data["input_digest"],
        "input_asset_count": len(data["input_assets"]),
    }


def task_input_fingerprint(task_root: str | Path) -> str:
    """Fingerprint task inputs without mutable evidence or operational records."""
    plan = plan_execution_bundle(task_root=task_root)
    return str(plan["bundle_digest"])


def environment_plan(
    *,
    task_root: str | Path,
    framework_root: str | Path,
    accelerator: str = "cpu",
    environment_store: str | Path | None = None,
    base_environment_store: str | Path | None = None,
    platform_tag: str | None = None,
    python_version: str | None = None,
) -> dict[str, Any]:
    """Resolve a shared dependency base plus an immutable local-package runtime."""
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    validate_task_framework_separation(
        task_root=task, framework_root=framework
    )
    manifest = load_task_manifest(task / "task.yaml")
    lock_path = framework / "uv.lock"
    if not lock_path.is_file():
        lock_path = task / "uv.lock"
    if not lock_path.is_file():
        lock_path = task / "pyproject.toml"
    if not lock_path.is_file():
        raise FileNotFoundError("Task has neither uv.lock nor pyproject.toml")
    base_identity = {
        "schema_version": 1,
        "platform": platform_tag
        or f"{platform.system().lower()}-{platform.machine().lower()}",
        "python": python_version
        or f"{sys.version_info.major}.{sys.version_info.minor}",
        "accelerator": validate_identifier(accelerator, field="accelerator"),
        "dependency_lock_digest": digest_path(lock_path),
    }
    base_encoded = json.dumps(
        base_identity, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    base_environment_id = f"base-{hashlib.sha256(base_encoded).hexdigest()[:20]}"
    identity = {
        **base_identity,
        "base_environment_id": base_environment_id,
        "framework_runtime_digest": runtime_source_digest(framework),
        "task_distribution": manifest.distribution,
        "task_runtime_digest": runtime_source_digest(task),
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    environment_id = f"env-{hashlib.sha256(encoded).hexdigest()[:20]}"
    store = (
        Path(environment_store).expanduser().resolve()
        if environment_store is not None
        else task / ".biomarl-workspace" / "environments"
    )
    base_store = (
        Path(base_environment_store).expanduser().resolve()
        if base_environment_store is not None
        else store / "bases"
    )
    base_root = base_store / base_environment_id
    root = store / environment_id
    return {
        **identity,
        "task_root": str(task),
        "framework_root": str(framework),
        "dependency_lock": str(lock_path),
        "base_environment_store": str(base_store),
        "base_environment_root": str(base_root),
        "base_record_path": str(base_root / "base-environment.json"),
        "environment_id": environment_id,
        "environment_store": str(store),
        "environment_root": str(root),
        "record_path": str(root / "environment.json"),
        "base_build_required": not (base_root / "base-environment.json").is_file(),
        "runtime_build_required": not (root / "environment.json").is_file(),
        "build_required": not (root / "environment.json").is_file(),
    }


def local_replay_base_store() -> Path:
    """Persistent local dependency storage, independent of scientific sources."""
    configured = os.environ.get("BIOMARL_BASE_ENVIRONMENT_STORE", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return (cache_home / "biomarl" / "replay" / "bases").expanduser().resolve()


def _read_local_environment_record(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, Mapping) else {}


def _replay_base_matches(root: Path, plan: Mapping[str, Any]) -> bool:
    record = _read_local_environment_record(root / "base-environment.json")
    keys = ("base_environment_id", "platform", "python", "accelerator", "dependency_lock_digest")
    return bool(
        record.get("status") == "ready"
        and all(record.get(key) == plan.get(key) for key in keys)
        and (root / "bin" / "python").is_file()
        and os.access(root / "bin" / "python", os.X_OK)
    )


def local_replay_environment_plan(
    *, task_root: str | Path, framework_root: str | Path,
    base_environment_store: str | Path | None = None,
    uv_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Find a compatible recorded/shared base without scanning task directories."""
    store = (Path(base_environment_store).expanduser().resolve()
             if base_environment_store is not None else local_replay_base_store())
    plan = environment_plan(task_root=task_root, framework_root=framework_root,
                            accelerator="cpu", base_environment_store=store)
    task = Path(plan["task_root"])
    descriptor = _read_local_environment_record(task / ".biomarl-workspace" / "workspace.json")
    roots = descriptor.get("roots") or {}
    environment_root = roots.get("environment") if isinstance(roots, Mapping) else None
    previous = (_read_local_environment_record(Path(environment_root) / "environment.json")
                if isinstance(environment_root, str) else {})
    index_path = store / ".locations" / f"{plan['base_environment_id']}.json"
    indexed = _read_local_environment_record(index_path)
    candidates = [Path(plan["base_environment_root"])]
    explicit_store = base_environment_store is not None or bool(
        os.environ.get("BIOMARL_BASE_ENVIRONMENT_STORE", "").strip())
    if not explicit_store:
        recorded = previous.get("base_environment_root")
        if isinstance(recorded, str):
            candidates.insert(0, Path(recorded))
    registered = indexed.get("base_environment_root")
    if isinstance(registered, str):
        candidates.append(Path(registered))
    if not explicit_store:
        candidates.append(task / ".biomarl-workspace" / "environments" / "bases"
                          / plan["base_environment_id"])
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if _replay_base_matches(candidate, plan):
            plan.update(base_environment_root=str(candidate),
                        base_environment_store=str(candidate.parent),
                        base_record_path=str(candidate / "base-environment.json"),
                        base_build_required=False)
            break
    plan["base_build_required"] = not _replay_base_matches(
        Path(plan["base_environment_root"]), plan)
    configured_cache = uv_cache_dir or os.environ.get("UV_CACHE_DIR", "").strip()
    cache = configured_cache or previous.get("uv_cache_dir")
    if not cache:
        # Ask uv for its platform/config-aware default; never infer it from the
        # selected framework snapshot or require a new explicit path to exist.
        cache = subprocess.check_output(["uv", "cache", "dir"], text=True).strip()
    if not cache:
        raise ValueError("uv did not report a cache directory")
    plan["uv_cache_dir"] = str(Path(cache).expanduser().resolve())
    plan["replay_base_index_store"] = str(store)
    return plan


def remember_local_replay_base(plan: Mapping[str, Any]) -> None:
    """Index a verified legacy base for reuse by future local replay tasks."""
    record = _read_local_environment_record(Path(plan["record_path"]))
    root_value = record.get("base_environment_root")
    if not isinstance(root_value, str):
        return
    root = Path(root_value).resolve()
    if not _replay_base_matches(root, plan):
        return
    store = Path(plan["replay_base_index_store"])
    base_id = validate_identifier(plan["base_environment_id"], field="base_environment_id")
    with _artifact_build_lock(store, base_id):
        index = store / ".locations" / f"{base_id}.json"
        index.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json_file(index, {"schema_version": 1, "base_environment_root": str(root)})


def _python_overlay_wrapper(*, base_python: Path, overlay: Path) -> str:
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"export PYTHONPATH={shlex.quote(str(overlay))}${{PYTHONPATH:+:${{PYTHONPATH}}}}\n"
        f"exec {shlex.quote(str(base_python))} \"$@\"\n"
    )


def _atomic_json_file(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


@contextmanager
def _artifact_build_lock(store: Path, artifact_id: str):
    """Serialize publication of one content-addressed cache artifact."""
    import fcntl

    lock_root = store / ".locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{validate_identifier(artifact_id, field='artifact_id')}.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _quarantine_unverified_cache_path(path: Path) -> Path | None:
    """Move an invalid published cache entry aside so an identical retry can run."""
    if not path.exists():
        return None
    quarantine_root = path.parent / ".quarantine"
    quarantine_root.mkdir(parents=True, exist_ok=True)
    target = quarantine_root / f"{path.name}.{uuid.uuid4().hex}.failed"
    path.replace(target)
    return target


def _base_environment_verified(root: Path, base_environment_id: Any) -> bool:
    record_path = root / "base-environment.json"
    if not record_path.is_file() or not (root / "bin" / "python").is_file():
        return False
    try:
        record = _require_mapping(
            json.loads(record_path.read_text(encoding="utf-8")),
            field="base environment record",
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(
        record.get("base_environment_id") == base_environment_id
        and record.get("status") == "ready"
    )


def verify_environment(plan_or_record: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(_require_text(plan_or_record.get("environment_root"), field="environment_root"))
    record_path = root / "environment.json"
    reasons: list[str] = []
    if not record_path.is_file():
        reasons.append("missing_environment_record")
        record: Mapping[str, Any] = {}
    else:
        record = _require_mapping(
            json.loads(record_path.read_text(encoding="utf-8")), field="environment record"
        )
        if record.get("environment_id") != plan_or_record.get("environment_id"):
            reasons.append("environment_id_mismatch")
        if record.get("status") != "ready":
            reasons.append("environment_not_ready")
    runner = root / "bin" / "biomarl-train"
    if not runner.is_file():
        reasons.append("missing_installed_runner")
    runtime_python = root / "bin" / "python"
    if not runtime_python.is_file():
        reasons.append("missing_runtime_python")
    if record and not record.get("adopted"):
        base_root_value = record.get("base_environment_root")
        if not base_root_value:
            reasons.append("missing_base_environment_root")
        else:
            base_root = Path(str(base_root_value))
            base_record_path = base_root / "base-environment.json"
            if not base_record_path.is_file():
                reasons.append("missing_base_environment_record")
            else:
                base_record = _require_mapping(
                    json.loads(base_record_path.read_text(encoding="utf-8")),
                    field="base environment record",
                )
                if base_record.get("base_environment_id") != record.get(
                    "base_environment_id"
                ):
                    reasons.append("base_environment_id_mismatch")
                if base_record.get("status") != "ready":
                    reasons.append("base_environment_not_ready")
            base_python = base_root / "bin" / "python"
            if not base_python.is_file():
                reasons.append("missing_base_python")
            elif runtime_python.is_file():
                expected = _python_overlay_wrapper(
                    base_python=base_python,
                    overlay=root / "site-packages",
                )
                if (
                    runtime_python.read_text(encoding="utf-8") != expected
                    or not os.access(runtime_python, os.X_OK)
                ):
                    reasons.append("runtime_python_mismatch")
    return {
        "environment_id": plan_or_record.get("environment_id"),
        "environment_root": str(root),
        "verified": not reasons,
        "reasons": reasons,
        "runner": str(runner),
        "python": str(runtime_python),
        "base_environment_id": record.get("base_environment_id") if record else None,
        "base_environment_root": record.get("base_environment_root") if record else None,
    }


def build_environment(
    plan: Mapping[str, Any],
    *,
    workspace_project: str | Path,
    uv_bin: str = "uv",
    uv_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Atomically build a shared dependency base and digest-isolated source overlay."""
    root = Path(_require_text(plan.get("environment_root"), field="environment_root"))
    root.parent.mkdir(parents=True, exist_ok=True)
    record = {**dict(plan), "status": "building", "created_at": datetime.now(timezone.utc).isoformat()}
    base_root = Path(
        _require_text(plan.get("base_environment_root"), field="base_environment_root")
    )
    base_root.parent.mkdir(parents=True, exist_ok=True)
    framework = Path(
        _require_text(plan.get("framework_root"), field="framework_root")
    ).expanduser().resolve()
    task = Path(_require_text(plan.get("task_root"), field="task_root")).expanduser().resolve()
    accelerator = str(plan.get("accelerator", "cpu"))
    cache = (
        Path(uv_cache_dir).expanduser().resolve()
        if uv_cache_dir is not None
        else base_root.parent / ".uv-cache"
    )
    cache.mkdir(parents=True, exist_ok=True)
    if (
        cache.stat().st_dev != root.parent.stat().st_dev
        or cache.stat().st_dev != base_root.parent.stat().st_dev
    ):
        raise ValueError(
            "uv cache, dependency bases, and runtime overlays must share a filesystem: "
            f"{cache}, {base_root.parent}, {root.parent}"
        )
    record["uv_cache_dir"] = str(cache)
    process_environment = os.environ.copy()
    process_environment.pop("VIRTUAL_ENV", None)
    process_environment["UV_CACHE_DIR"] = str(cache)
    process_environment["UV_OFFLINE"] = "1"
    base_record = {
        "schema_version": 1,
        "base_environment_id": plan.get("base_environment_id"),
        "base_environment_root": str(base_root),
        "dependency_lock": plan.get("dependency_lock"),
        "dependency_lock_digest": plan.get("dependency_lock_digest"),
        "platform": plan.get("platform"),
        "python": plan.get("python"),
        "accelerator": plan.get("accelerator"),
        "uv_cache_dir": str(cache),
        "status": "building",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    environment_id = _require_text(plan.get("environment_id"), field="environment_id")
    base_environment_id = _require_text(
        plan.get("base_environment_id"), field="base_environment_id"
    )
    with _artifact_build_lock(root.parent, environment_id):
        if root.exists():
            verification = verify_environment(plan)
            if verification["verified"]:
                return verification
            _quarantine_unverified_cache_path(root)

        with _artifact_build_lock(base_root.parent, base_environment_id):
            base_verified = (
                _replay_base_matches(base_root, plan)
                if plan.get("replay_base_index_store")
                else _base_environment_verified(base_root, plan.get("base_environment_id"))
            )
            if base_root.exists() and not base_verified:
                _quarantine_unverified_cache_path(base_root)
            if not base_root.exists():
                base_temporary = Path(
                    tempfile.mkdtemp(
                        prefix=f".{base_environment_id}.", dir=base_root.parent
                    )
                )
                try:
                    subprocess.run(
                        [
                            uv_bin,
                            "venv",
                            "--python",
                            _require_text(plan.get("python"), field="python"),
                            str(base_temporary),
                        ],
                        check=True,
                        env=process_environment,
                    )
                    base_environment = dict(process_environment)
                    base_environment["UV_PROJECT_ENVIRONMENT"] = str(base_temporary)
                    sync_command = [
                        uv_bin,
                        "sync",
                        "--offline",
                        "--frozen",
                        "--no-editable",
                        "--no-install-project",
                        "--project",
                        str(framework),
                    ]
                    if accelerator != "cpu":
                        sync_command.extend(["--extra", accelerator])
                    subprocess.run(sync_command, check=True, env=base_environment)
                    base_record["status"] = "ready"
                    base_record["verified_at"] = datetime.now(timezone.utc).isoformat()
                    _atomic_json_file(
                        base_temporary / "base-environment.json", base_record
                    )
                    if not (base_temporary / "bin" / "python").is_file():
                        raise RuntimeError("Built dependency base has no bin/python")
                    base_temporary.replace(base_root)
                except Exception:
                    shutil.rmtree(base_temporary, ignore_errors=True)
                    raise
            base_record = _require_mapping(
                json.loads(
                    (base_root / "base-environment.json").read_text(encoding="utf-8")
                ),
                field="base environment record",
            )

        temporary = Path(
            tempfile.mkdtemp(prefix=f".{environment_id}.", dir=root.parent)
        )
        try:
            overlay = temporary / "site-packages"
            package_cache_id = hashlib.sha256(
                (
                    str(plan.get("framework_runtime_digest", ""))
                    + "\0"
                    + str(plan.get("task_runtime_digest", ""))
                ).encode("utf-8")
            ).hexdigest()[:20]
            package_cache = root.parent / ".package-cache" / f"sources-{package_cache_id}"
            package_cache.mkdir(parents=True, exist_ok=True)
            overlay_environment = dict(process_environment)
            overlay_environment["UV_CACHE_DIR"] = str(package_cache)
            subprocess.run(
                [
                    uv_bin,
                    "pip",
                    "install",
                    "--offline",
                    "--no-build-isolation",
                    "--no-config",
                    "--no-sources",
                    "--python",
                    str(base_root / "bin" / "python"),
                    "--target",
                    str(overlay),
                    "--no-deps",
                    str(framework),
                    str(task),
                ],
                check=True,
                env=overlay_environment,
            )
            installed_runner = overlay / "bin" / "biomarl-train"
            if not installed_runner.is_file():
                raise FileNotFoundError(
                    f"Local-package overlay did not install biomarl-train: {installed_runner}"
                )
            runner = temporary / "bin" / "biomarl-train"
            runner.parent.mkdir()
            runtime_python = temporary / "bin" / "python"
            final_overlay = root / "site-packages"
            runtime_python.write_text(
                _python_overlay_wrapper(
                    base_python=base_root / "bin" / "python",
                    overlay=final_overlay,
                ),
                encoding="utf-8",
            )
            runtime_python.chmod(0o755)
            runner.write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                f"export PYTHONPATH={shlex.quote(str(final_overlay))}${{PYTHONPATH:+:${{PYTHONPATH}}}}\n"
                f"exec {shlex.quote(str(base_root / 'bin' / 'python'))} "
                f"{shlex.quote(str(final_overlay / 'bin' / 'biomarl-train'))} \"$@\"\n",
                encoding="utf-8",
            )
            runner.chmod(0o755)
            record.update(
                {
                    "status": "ready",
                    "verified_at": datetime.now(timezone.utc).isoformat(),
                    "local_package_cache_id": f"sources-{package_cache_id}",
                    "local_package_cache_root": str(package_cache),
                }
            )
            _atomic_json_file(temporary / "environment.json", record)
            temporary.replace(root)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        verification = verify_environment(plan)
        if not verification["verified"]:
            quarantined = _quarantine_unverified_cache_path(root)
            raise RuntimeError(
                "Built environment failed verification and was quarantined at "
                f"{quarantined}: {verification['reasons']}"
            )
        return verification


def adopt_environment(
    plan: Mapping[str, Any], *, existing_root: str | Path
) -> dict[str, Any]:
    """Record a verified legacy environment without resolving or installing packages."""
    root = Path(existing_root).expanduser().resolve()
    runner = root / "bin" / "biomarl-train"
    python = root / "bin" / "python"
    if not runner.is_file() or not python.exists():
        raise ValueError("Existing environment lacks bin/python or bin/biomarl-train")
    record_path = root / "environment.json"
    if record_path.exists():
        record = _require_mapping(
            json.loads(record_path.read_text(encoding="utf-8")), field="environment record"
        )
        if (
            record.get("environment_id") != plan.get("environment_id")
            and not record.get("adopted")
        ):
            raise ValueError("Existing environment is recorded under another environment_id")
    record = {
        **dict(plan),
        "environment_root": str(root),
        "record_path": str(record_path),
        "status": "ready",
        "adopted": True,
        "adopted_at": datetime.now(timezone.utc).isoformat(),
        "verification": {
            "runner_digest": digest_path(runner),
            "python": str(python.resolve()),
        },
    }
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return verify_environment(record)


def activate_workspace_environment(
    *,
    task_root: str | Path,
    plan: Mapping[str, Any],
    allow_framework_rebind: bool = False,
) -> WorkspaceDescriptor:
    """Bind a verified environment to its task/location workspace descriptor."""
    task = Path(task_root).expanduser().resolve()
    descriptor_path = task / ".biomarl-workspace" / "workspace.json"
    document = _require_mapping(
        json.loads(descriptor_path.read_text(encoding="utf-8")),
        field="workspace descriptor",
    )
    verification = verify_environment(plan)
    if not verification["verified"]:
        raise ValueError(
            f"Cannot activate an unverified environment: {verification['reasons']}"
        )
    reviewed_id = document.get("environment_id")
    if document.get("execution_location", "local") != "local":
        raise ValueError("Only local workspaces may refresh their environment binding")
    if Path(_require_text(plan.get("task_root"), field="task_root")).resolve() != task:
        raise ValueError("Environment plan belongs to a different task root")
    framework_root = Path(
        _require_text(plan.get("framework_root"), field="framework_root")
    ).resolve()
    descriptor_framework = Path(
        _require_text(
            _require_mapping(document.get("roots"), field="roots").get("framework"),
            field="roots.framework",
        )
    ).resolve()
    framework_changed = framework_root != descriptor_framework
    if framework_changed and not allow_framework_rebind:
        raise ValueError("Environment plan belongs to a different framework root")
    if reviewed_id and (
        reviewed_id != plan.get("environment_id") or framework_changed
    ):
        history = list(document.get("environment_history", []))
        history.append(
            {
                "at": datetime.now(timezone.utc).isoformat(),
                "environment_id": reviewed_id,
                "environment_root": _require_mapping(
                    document.get("roots"), field="roots"
                ).get("environment"),
            }
        )
        document = {**dict(document), "environment_history": history}
    roots = dict(_require_mapping(document.get("roots"), field="roots"))
    if framework_changed:
        framework_history = list(document.get("framework_history", []))
        framework_history.append(
            {
                "at": datetime.now(timezone.utc).isoformat(),
                "framework_root": str(descriptor_framework),
            }
        )
        document = {**dict(document), "framework_history": framework_history}
        roots["framework"] = str(framework_root)
    roots["environment"] = _require_text(
        plan.get("environment_root"), field="environment_root"
    )
    document = {
        **dict(document),
        "environment_id": plan.get("environment_id"),
        "launch_ready": bool(
            document.get("framework_lock")
            and load_task_manifest(task / "task.yaml").maturity == "launch-ready"
        ),
        "roots": roots,
        "environment_verification": {
            **verification,
            "verified_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    temporary = descriptor_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(descriptor_path)
    return load_workspace_descriptor(descriptor_path)


def migrate_workspace(
    *,
    task_root: str | Path,
    framework_root: str | Path,
    execution_location: str = "local",
    accelerator: str = "cpu",
    adopt_existing: bool = False,
) -> WorkspaceDescriptor:
    """Upgrade a schema-v1 task workspace while preserving its installed environment."""
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    descriptor_path = task / ".biomarl-workspace" / "workspace.json"
    document = _require_mapping(
        json.loads(descriptor_path.read_text(encoding="utf-8")), field="workspace descriptor"
    )
    source_schema = int(document.get("schema_version", 0))
    if source_schema == WORKSPACE_SCHEMA_VERSION and not adopt_existing:
        return load_workspace_descriptor(descriptor_path)
    existing = load_workspace_descriptor(descriptor_path)
    manifest = load_task_manifest(task / "task.yaml")
    location = validate_identifier(execution_location, field="execution_location")
    (task / "variants").mkdir(exist_ok=True)
    (task / "runs").mkdir(exist_ok=True)
    identity_material = f"{manifest.task_id}\0{location}".encode("utf-8")
    workspace_id = (
        f"{manifest.task_id.rsplit('.', 1)[-1]}-"
        f"{hashlib.sha256(identity_material).hexdigest()[:12]}"
    )
    plan = environment_plan(
        task_root=task,
        framework_root=framework,
        accelerator=accelerator,
    )
    if adopt_existing:
        verification = adopt_environment(plan, existing_root=existing.environment_root)
        environment_root = existing.environment_root
    else:
        verification = verify_environment(plan)
        environment_root = Path(str(plan["environment_root"]))
        if not verification["verified"]:
            raise ValueError(
                "Environment build is required before migration; run environment-build "
                "or pass adopt_existing=True for a verified legacy environment"
            )
    upgraded = {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "workspace_id": workspace_id,
        "task_id": manifest.task_id,
        "execution_location": location,
        "environment_id": plan["environment_id"],
        "launch_ready": bool(
            manifest.maturity == "launch-ready" and verification["verified"]
        ),
        "task_manifest": str(task / "task.yaml"),
        "framework_lock": str(task / "framework.lock.json"),
        "roots": {
            "task": str(task),
            "framework": str(framework),
            "environment": str(environment_root),
            "output": str(existing.output_root),
        },
        "migration": {
            "from_schema": source_schema,
            "at": datetime.now(timezone.utc).isoformat(),
            "adopted_existing_environment": adopt_existing,
        },
    }
    temporary = descriptor_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(upgraded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(descriptor_path)
    return load_workspace_descriptor(descriptor_path)


def hpc_provision_plan(
    *,
    task_root: str | Path,
    framework_root: str | Path,
    variant: str | Path,
    archive_path: str | Path,
    framework_archive_path: str | Path | None = None,
    host: str,
    remote_task_parent: str,
    remote_framework_root: str,
    remote_environment_store: str,
    remote_workspace_cli: str,
    accelerator: str,
    remote_uv_bin: str | None = None,
    remote_uv_cache_dir: str | None = None,
    remote_base_environment_store: str | None = None,
    local_workspace_descriptor: str | Path | None = None,
) -> dict[str, Any]:
    """Build an approval-safe cold/warm remote provisioning command plan."""
    task = Path(task_root).expanduser().resolve()
    variant_path = Path(variant)
    if not variant_path.is_absolute():
        variant_path = task / "variants" / str(variant) / "variant.json"
    variant_document, _ = _variant_document(variant_path, task_root=task)
    assert variant_document is not None
    if variant_document.get("workflow_level") == "dev":
        raise ValueError(
            "Schema-v2 dev variants use the one-shot `biomarl-experiment deploy-hpc` "
            "path; legacy provision-hpc is retained only for legacy records"
        )
    variant_id = validate_identifier(variant_document.get("variant_id"), field="variant_id")
    reviewed = _require_mapping(
        variant_document.get("fingerprints", {}), field="variant.fingerprints"
    )
    current_fingerprints = {
        "task": task_input_fingerprint(task),
        "runtime_source": runtime_source_digest(task),
        "framework": runtime_source_digest(framework_root),
        "framework_lock": digest_path(task / "framework.lock.json"),
    }
    stale = {
        key: {"reviewed": reviewed.get(key), "current": value}
        for key, value in current_fingerprints.items()
        if reviewed.get(key) != value
    }
    if stale:
        raise ValueError(f"Variant fingerprints are stale: {stale}")
    manifest = load_task_manifest(task / "task.yaml")
    task_slug = manifest.task_id.rsplit(".", 1)[-1]
    remote_task = f"{remote_task_parent.rstrip('/')}/{task_slug}"
    archive = Path(os.path.abspath(os.path.expanduser(str(archive_path))))
    framework_archive = (
        Path(os.path.abspath(os.path.expanduser(str(framework_archive_path))))
        if framework_archive_path is not None
        else None
    )
    if framework_archive is not None and not framework_archive.is_file():
        raise FileNotFoundError(framework_archive)
    remote_stage = f"/tmp/biomarl-provision-{variant_id}"
    remote_archive = f"{remote_stage}/{archive.name}"
    remote_framework_archive = (
        f"{remote_stage}/{framework_archive.name}" if framework_archive is not None else None
    )
    workspace_cli_tokens = shlex.split(remote_workspace_cli)
    if not workspace_cli_tokens:
        raise ValueError("remote_workspace_cli must not be empty")
    quoted_cli = shlex.join(workspace_cli_tokens)
    cache_option = (
        f" --uv-cache-dir {shlex.quote(remote_uv_cache_dir)}"
        if remote_uv_cache_dir is not None
        else ""
    )
    uv_bin_option = (
        f" --uv-bin {shlex.quote(remote_uv_bin)}"
        if remote_uv_bin is not None
        else ""
    )
    base_store_option = (
        f" --base-environment-store {shlex.quote(remote_base_environment_store)}"
        if remote_base_environment_store is not None
        else ""
    )
    commands = [
        shlex.join(
            [
                "ssh",
                host,
                shlex.join(
                    ["mkdir", "-p", remote_stage, str(Path(remote_framework_root).parent)]
                ),
            ]
        ),
    ]
    if framework_archive is not None and remote_framework_archive is not None:
        commands.extend(
            [
                shlex.join(
                    ["scp", str(framework_archive), f"{host}:{remote_framework_archive}"]
                ),
                shlex.join(
                    [
                        "ssh",
                        host,
                        shlex.join(
                            [
                                "tar",
                                "-xzf",
                                remote_framework_archive,
                                "-C",
                                str(Path(remote_framework_root).parent),
                            ]
                        ),
                    ]
                ),
            ]
        )
    commands.extend(
        [
            shlex.join(["scp", str(archive), f"{host}:{remote_archive}"]),
            shlex.join(
                [
                    "ssh",
                    host,
                    (
                        f"{quoted_cli} import --archive {shlex.quote(remote_archive)} "
                        f"--destination-root {shlex.quote(remote_task_parent)} "
                        "--skip-tests --update-existing"
                    ),
                ]
            ),
            shlex.join(
                [
                    "ssh",
                    host,
                    f"{quoted_cli} validate --task-root {shlex.quote(remote_task)}",
                ]
            ),
            shlex.join(
                [
                    "ssh",
                    host,
                    (
                        f"{quoted_cli} init --task-root {shlex.quote(remote_task)} "
                        f"--framework-root {shlex.quote(remote_framework_root)} "
                        "--execution-location hpc "
                        f"--accelerator {shlex.quote(accelerator)} "
                        f"--environment-store {shlex.quote(remote_environment_store)}"
                        f"{base_store_option}"
                    ),
                ]
            ),
            shlex.join(
                [
                    "ssh",
                    host,
                    (
                        f"{quoted_cli} environment-build "
                        f"--task-root {shlex.quote(remote_task)} "
                        f"--framework-root {shlex.quote(remote_framework_root)} "
                        f"--accelerator {shlex.quote(accelerator)} "
                        f"--environment-store {shlex.quote(remote_environment_store)} "
                        f"--workspace-project {shlex.quote(remote_task + '/.biomarl-workspace')}"
                        f"{uv_bin_option}"
                        f"{cache_option}"
                        f"{base_store_option}"
                    ),
                ]
            ),
            shlex.join(
                [
                    "ssh",
                    host,
                    (
                        f"{quoted_cli} environment-verify "
                        f"--task-root {shlex.quote(remote_task)} "
                        f"--framework-root {shlex.quote(remote_framework_root)} "
                        f"--accelerator {shlex.quote(accelerator)} "
                        f"--environment-store {shlex.quote(remote_environment_store)}"
                        f"{base_store_option}"
                    ),
                ]
            ),
        ]
    )
    descriptor_path = None
    if local_workspace_descriptor is not None:
        descriptor = Path(local_workspace_descriptor).expanduser().resolve()
        descriptor.parent.mkdir(parents=True, exist_ok=True)
        descriptor_path = str(descriptor)
        commands.append(
            shlex.join(
                [
                    "scp",
                    f"{host}:{remote_task}/.biomarl-workspace/workspace.json",
                    descriptor_path,
                ]
            )
        )
    bundle = plan_execution_bundle(task_root=task, variant=variant_path)
    return {
        "schema_version": 1,
        "variant_id": variant_id,
        "host": host,
        "local_archive": str(archive),
        "local_framework_archive": (
            str(framework_archive) if framework_archive is not None else None
        ),
        "local_workspace_descriptor": descriptor_path,
        "remote_task_root": remote_task,
        "remote_framework_root": remote_framework_root,
        "remote_environment_store": remote_environment_store,
        "bundle_digest": bundle["bundle_digest"],
        "bundle_bytes": bundle["total_bytes"],
        "commands": commands,
    }


def find_task_root(start: str | Path | None = None) -> Path | None:
    """Locate task.yaml from an explicit runtime root or a source/config path."""
    configured = os.environ.get("BIOMARL_TASK_ROOT")
    candidate = Path(configured).expanduser().resolve() if configured else None
    if candidate is not None and (candidate / "task.yaml").is_file():
        return candidate
    if start is None:
        return None
    current = Path(start).expanduser().resolve()
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        if (parent / "task.yaml").is_file():
            return parent
    return None


def _declared_capabilities(root: Path) -> frozenset[str]:
    """Read the selected source tree without importing or executing its code."""
    source = root / "biomarl/workspace.py"
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "BIOMARL_CAPABILITIES"
                        for t in node.targets)):
            value = node.value
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id == "frozenset" and len(value.args) == 1):
                value = value.args[0]
            declared = ast.literal_eval(value)
            if isinstance(declared, (set, list, tuple)) and all(isinstance(v, str) for v in declared):
                return frozenset(declared)
    raise ValueError(f"Could not read BIOMARL_CAPABILITIES from {source}")


def snapshot_framework(
    framework_root: str | Path,
    *,
    output_path: str | Path,
    capabilities: Sequence[str] = (),
    version: str | None = None,
    portable: bool = False,
) -> dict[str, Any]:
    root = Path(framework_root).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if version is None:
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        version = project["version"]
    required = set()
    manifest = output.parent / "task.yaml"
    if manifest.is_file():
        required.update(load_task_manifest(manifest).required_capabilities)
    if not capabilities or (root / "biomarl/workspace.py").is_file():
        provided = _declared_capabilities(root)
        unsupported = (required | set(capabilities)) - provided
        if unsupported:
            raise ValueError(f"Selected framework lacks capabilities: {', '.join(sorted(unsupported))}")
        capabilities = capabilities or sorted(provided)
    if not required.issubset(capabilities):
        raise ValueError("Selected capabilities omit task requirements")
    identity = (dict(repository=None, base_commit=None, head_commit=None, dirty=False,
                     diff_digest=None) if portable else git_source_identity(root))
    document = {
        "schema_version": FRAMEWORK_LOCK_SCHEMA_VERSION,
        "framework": {
            "distribution": "biomarl",
            "version": version,
            "repository": identity["repository"],
            "base_commit": identity["base_commit"],
            "head_commit": identity["head_commit"],
            "dirty": identity["dirty"],
            "diff_digest": identity["diff_digest"],
            "patch": None,
            "runtime_source_digest": runtime_source_digest(root),
        },
        "capabilities": sorted(set(str(item) for item in capabilities)),
    }
    if not portable:
        document["generated_at"] = datetime.now(timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return document


def _toml_string(value: str) -> str:
    return json.dumps(value)


def _task_has_runtime_package(task: Path, manifest: TaskManifest) -> bool:
    """Return whether a task declares or contains importable runtime content."""
    if manifest.providers or manifest.legacy_providers or manifest.hydra_choices:
        return True
    package_path = Path(*manifest.import_package.split("."))
    candidates = (
        task / package_path,
        task / package_path.with_suffix(".py"),
        task / "src" / package_path,
        task / "src" / package_path.with_suffix(".py"),
    )
    if any(path.exists() for path in candidates):
        return True
    source_root = task / "src"
    return source_root.is_dir() and any(source_root.rglob("*.py"))


def _setuptools_build_backend(document: Mapping[str, Any]) -> bool:
    """Return whether PEP 517 will use setuptools, including its default backend."""
    build_system_value = document.get("build-system")
    if build_system_value is None:
        return True
    build_system = _require_mapping(
        build_system_value, field="pyproject.build-system"
    )
    backend = str(
        build_system.get("build-backend", "setuptools.build_meta:__legacy__")
    )
    return backend == "setuptools.build_meta" or backend.startswith(
        "setuptools.build_meta:"
    )


def _insert_empty_setuptools_package_config(text: str) -> str:
    """Add ``packages = []`` without reordering unrelated TOML metadata."""
    table = re.search(r"(?m)^\s*\[tool\.setuptools\]\s*(?:#.*)?$", text)
    if table is not None:
        line_end = text.find("\n", table.end())
        insertion = len(text) if line_end < 0 else line_end + 1
        return text[:insertion] + "packages = []\n" + text[insertion:]

    subtable = re.search(r"(?m)^\s*\[tool\.setuptools\.", text)
    block = "[tool.setuptools]\npackages = []\n\n"
    if subtable is not None:
        return text[: subtable.start()] + block + text[subtable.start() :]

    separator = (
        ""
        if not text or text.endswith("\n\n")
        else ("\n" if text.endswith("\n") else "\n\n")
    )
    return text + separator + "[tool.setuptools]\npackages = []\n"


def normalize_empty_task_package_metadata(
    task_root: str | Path,
    *,
    manifest: TaskManifest | None = None,
) -> bool:
    """Make a new metadata-only setuptools task safe to install.

    Setuptools falls back to flat-layout discovery when neither packages nor
    modules are selected. Task roots necessarily contain directories such as
    ``data`` and later acquire ``history``, ``runs``, and ``variants``; treating
    those as namespace packages makes an otherwise empty task fail to build.
    This normalization is deliberately limited to tasks with no declared or
    discoverable runtime package.
    """
    task = Path(task_root).expanduser().resolve()
    task_manifest = manifest or load_task_manifest(task / "task.yaml")
    if _task_has_runtime_package(task, task_manifest):
        return False

    pyproject_path = task / "pyproject.toml"
    if not pyproject_path.is_file():
        raise FileNotFoundError(f"Task pyproject not found: {pyproject_path}")
    original = pyproject_path.read_text(encoding="utf-8")
    try:
        document = _require_mapping(
            tomllib.loads(original), field="task pyproject.toml"
        )
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Invalid task pyproject.toml: {exc}") from exc
    if not _setuptools_build_backend(document):
        return False

    project = _require_mapping(document.get("project"), field="pyproject.project")
    entry_point_fields = ("scripts", "gui-scripts", "entry-points")
    if any(project.get(field) for field in entry_point_fields):
        return False

    tool = _require_mapping(document.get("tool", {}), field="pyproject.tool")
    setuptools_config = _require_mapping(
        tool.get("setuptools", {}), field="pyproject.tool.setuptools"
    )
    has_explicit_package_selection = (
        "packages" in setuptools_config or "py-modules" in setuptools_config
    )
    needs_build_system = "build-system" not in document
    if has_explicit_package_selection and not needs_build_system:
        return False

    updated = original
    if needs_build_system:
        updated = (
            '[build-system]\nrequires = ["setuptools>=68"]\n'
            'build-backend = "setuptools.build_meta"\n\n'
            + updated
        )
    if not has_explicit_package_selection:
        updated = _insert_empty_setuptools_package_config(updated)
    try:
        normalized = _require_mapping(
            tomllib.loads(updated), field="normalized task pyproject.toml"
        )
        normalized_tool = _require_mapping(
            normalized.get("tool", {}), field="normalized pyproject.tool"
        )
        normalized_setuptools = _require_mapping(
            normalized_tool.get("setuptools", {}),
            field="normalized pyproject.tool.setuptools",
        )
    except tomllib.TOMLDecodeError as exc:  # pragma: no cover - defensive invariant
        raise ValueError(
            f"Could not safely normalize task pyproject.toml: {exc}"
        ) from exc
    if (
        not has_explicit_package_selection
        and normalized_setuptools.get("packages") != []
    ):
        raise ValueError(
            "Could not safely declare the task distribution as intentionally empty"
        )

    temporary = pyproject_path.with_suffix(f".toml.{uuid.uuid4().hex}.tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(pyproject_path)
    return True


def initialize_workspace(
    *,
    task_root: str | Path,
    framework_root: str | Path,
    workspace_id: str | None = None,
    execution_location: str = "local",
    accelerator: str = "cpu",
    environment_store: str | Path | None = None,
    base_environment_store: str | Path | None = None,
    require_framework_lock: bool = True,
) -> WorkspaceDescriptor:
    """Initialize a local workspace, requiring a strict lock unless opted out.

    ``require_framework_lock=False`` is reserved for explicitly dev-scoped
    execution such as lazy artifact replay. It records a null lock and never
    marks the resulting workspace launch-ready.
    """

    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    validate_task_framework_separation(
        task_root=task, framework_root=framework
    )
    manifest_path = task / "task.yaml"
    framework_lock_path = task / "framework.lock.json"
    manifest = load_task_manifest(manifest_path)
    framework_lock = (
        load_framework_lock(framework_lock_path, task_root=task)
        if framework_lock_path.is_file()
        else None
    )
    if require_framework_lock and framework_lock is None:
        raise FileNotFoundError(
            f"Strict workspace initialization requires {framework_lock_path}"
        )
    if not (framework / "pyproject.toml").exists():
        raise FileNotFoundError(f"BioMARL pyproject not found under {framework}")

    generated = task / ".biomarl-workspace"
    output = task / "runs"
    location = validate_identifier(execution_location, field="execution_location")
    identity_material = f"{manifest.task_id}\0{location}".encode("utf-8")
    stable_identifier = (
        f"{manifest.task_id.rsplit('.', 1)[-1]}-"
        f"{hashlib.sha256(identity_material).hexdigest()[:12]}"
    )
    identifier = validate_identifier(
        workspace_id or stable_identifier, field="workspace_id"
    )
    if identifier.startswith(_RESERVED_WORKSPACE_PREFIXES):
        raise ValueError("workspace_id must identify the task, not a regime, variant, or run")

    descriptor_path = generated / "workspace.json"
    if descriptor_path.is_file():
        existing = load_workspace_descriptor(descriptor_path)
        if existing.task_root != task or existing.framework_root != framework:
            raise ValueError("Existing task workspace points at different task/framework roots")
        if existing.task_id and existing.task_id != manifest.task_id:
            raise ValueError("Existing workspace task identity does not match task.yaml")
        if existing.execution_location != location:
            raise ValueError("Existing workspace has a different execution location")
        if workspace_id is not None and existing.workspace_id != identifier:
            raise ValueError("A task/location workspace already exists with another workspace_id")
        if require_framework_lock and existing.framework_lock is None:
            raise ValueError(
                "Existing dev workspace has no framework lock; strict initialization "
                "requires an explicit locked workspace migration"
            )
        return existing

    normalize_empty_task_package_metadata(task, manifest=manifest)
    environment = environment_plan(
        task_root=task,
        framework_root=framework,
        accelerator=accelerator,
        environment_store=environment_store,
        base_environment_store=base_environment_store,
    )
    output.mkdir(parents=True, exist_ok=True)
    (task / "variants").mkdir(parents=True, exist_ok=True)
    generated.mkdir(parents=True, exist_ok=True)

    project_text = "\n".join(
        [
            "[project]",
            f"name = {_toml_string(identifier.lower().replace('_', '-'))}",
            'version = "0.0.0"',
            'requires-python = ">=3.10"',
            "dependencies = [",
            f"  {_toml_string(manifest.framework_distribution)},",
            f"  {_toml_string(manifest.distribution)},",
            "]",
            "",
            "[tool.uv.sources]",
            (
                f"{manifest.framework_distribution} = "
                f"{{ path = {_toml_string(str(framework))}, editable = false }}"
            ),
            (
                f"{manifest.distribution} = "
                f"{{ path = {_toml_string(str(task))}, editable = false }}"
            ),
            "",
        ]
    )
    (generated / "pyproject.toml").write_text(project_text, encoding="utf-8")
    environment_verification = verify_environment(environment)
    document = {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "workspace_id": identifier,
        "task_id": manifest.task_id,
        "execution_location": location,
        "environment_id": environment["environment_id"],
        "launch_ready": bool(
            framework_lock is not None
            and manifest.maturity == "launch-ready"
            and environment_verification["verified"]
        ),
        "task_manifest": str(manifest_path),
        "framework_lock": str(framework_lock_path) if framework_lock is not None else None,
        "roots": {
            "task": str(task),
            "framework": str(framework),
            "environment": str(environment["environment_root"]),
            "output": str(output),
        },
    }
    descriptor_path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return load_workspace_descriptor(descriptor_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate a task capsule and framework lock")
    validate.add_argument("--task-root", required=True)
    validate.add_argument(
        "--metadata-only",
        action="store_true",
        help="Diagnostic only: skip resolved input digest/availability enforcement",
    )

    initialize = subparsers.add_parser("init", help="Generate a private uv workspace for a task")
    initialize.add_argument("--task-root", required=True)
    initialize.add_argument("--framework-root", required=True)
    initialize.add_argument("--workspace-id")
    initialize.add_argument("--execution-location", default="local")
    initialize.add_argument("--accelerator", default="cpu")
    initialize.add_argument("--environment-store")
    initialize.add_argument("--base-environment-store")

    migrate = subparsers.add_parser("migrate", help="Upgrade a legacy task workspace")
    migrate.add_argument("--task-root", required=True)
    migrate.add_argument("--framework-root", required=True)
    migrate.add_argument("--execution-location", default="local")
    migrate.add_argument("--accelerator", default="cpu")
    migrate.add_argument("--adopt-existing-environment", action="store_true")

    snapshot = subparsers.add_parser("snapshot-framework", help="Refresh framework.lock.json")
    snapshot.add_argument("--task-root", required=True)
    snapshot.add_argument("--framework-root", required=True)
    snapshot.add_argument("--capability", action="append", default=[])
    snapshot.add_argument("--version")
    snapshot.add_argument("--portable", action="store_true",
                          help="Use content identity without repository, timestamps or Git revisions")

    export = subparsers.add_parser("export", help="Export a verified task capsule")
    export.add_argument("--task-root", required=True)
    export.add_argument("--archive")
    export.add_argument("--framework-root")
    export.add_argument("--variant")
    export.add_argument("--plan", action="store_true")

    env_plan = subparsers.add_parser("environment-plan", help="Resolve an immutable environment")
    env_plan.add_argument("--task-root", required=True)
    env_plan.add_argument("--framework-root", required=True)
    env_plan.add_argument("--accelerator", default="cpu")
    env_plan.add_argument("--environment-store")
    env_plan.add_argument("--base-environment-store")

    env_build = subparsers.add_parser("environment-build", help="Explicitly build a frozen environment")
    env_build.add_argument("--task-root", required=True)
    env_build.add_argument("--framework-root", required=True)
    env_build.add_argument("--accelerator", default="cpu")
    env_build.add_argument("--environment-store")
    env_build.add_argument("--base-environment-store")
    env_build.add_argument("--workspace-project")
    env_build.add_argument("--uv-bin", default="uv")
    env_build.add_argument("--uv-cache-dir")

    env_verify = subparsers.add_parser("environment-verify", help="Verify a resolved environment")
    env_verify.add_argument("--task-root", required=True)
    env_verify.add_argument("--framework-root", required=True)
    env_verify.add_argument("--accelerator", default="cpu")
    env_verify.add_argument("--environment-store")
    env_verify.add_argument("--base-environment-store")

    provision = subparsers.add_parser(
        "provision-hpc", help="Plan or execute minimal task/variant HPC provisioning"
    )
    provision.add_argument("--task-root", required=True)
    provision.add_argument("--variant", required=True)
    provision.add_argument("--archive", required=True)
    provision.add_argument("--framework-archive")
    provision.add_argument("--framework-root", required=True)
    provision.add_argument("--host", required=True)
    provision.add_argument("--remote-task-parent", required=True)
    provision.add_argument("--remote-framework-root", required=True)
    provision.add_argument("--remote-environment-store", required=True)
    provision.add_argument("--remote-workspace-cli", required=True)
    provision.add_argument("--remote-uv-bin")
    provision.add_argument("--remote-uv-cache-dir")
    provision.add_argument("--remote-base-environment-store")
    provision.add_argument("--accelerator", required=True)
    provision.add_argument("--local-workspace-descriptor")
    provision.add_argument(
        "--execute",
        action="store_true",
        help="Disabled compatibility flag; execute emitted ssh/scp commands literally.",
    )

    import_parser = subparsers.add_parser("import", help="Import a verified task capsule")
    import_parser.add_argument("--archive", required=True)
    import_parser.add_argument("--destination-root", required=True)
    import_parser.add_argument("--skip-tests", action="store_true")
    import_parser.add_argument("--update-existing", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    task_root_value = getattr(args, "task_root", None)
    task_root = (
        Path(task_root_value).expanduser().resolve() if task_root_value is not None else None
    )
    if args.command == "validate":
        assert task_root is not None
        print(
            json.dumps(
                validate_task_capsule(task_root, metadata_only=args.metadata_only),
                sort_keys=True,
            )
        )
        return 0
    if args.command == "init":
        assert task_root is not None
        descriptor = initialize_workspace(
            task_root=task_root,
            framework_root=args.framework_root,
            workspace_id=args.workspace_id,
            execution_location=args.execution_location,
            accelerator=args.accelerator,
            environment_store=args.environment_store,
            base_environment_store=args.base_environment_store,
        )
        print(descriptor.path)
        return 0
    if args.command == "migrate":
        assert task_root is not None
        descriptor = migrate_workspace(
            task_root=task_root,
            framework_root=args.framework_root,
            execution_location=args.execution_location,
            accelerator=args.accelerator,
            adopt_existing=args.adopt_existing_environment,
        )
        print(json.dumps({"workspace": str(descriptor.path), "workspace_id": descriptor.workspace_id}))
        return 0
    if args.command == "snapshot-framework":
        assert task_root is not None
        document = snapshot_framework(
            args.framework_root,
            output_path=task_root / "framework.lock.json",
            capabilities=args.capability,
            version=args.version,
            portable=args.portable,
        )
        print(json.dumps(document, indent=2, sort_keys=True))
        return 0
    if args.command == "export":
        assert task_root is not None
        if args.plan:
            print(
                json.dumps(
                    plan_execution_bundle(task_root=task_root, variant=args.variant),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if not args.archive:
            raise ValueError("export requires --archive unless --plan is used")
        output = export_task_capsule(
            task_root=task_root,
            archive_path=args.archive,
            framework_root=args.framework_root,
            variant=args.variant,
        )
        print(output)
        return 0
    if args.command == "import":
        target = import_task_capsule(
            archive_path=args.archive,
            destination_root=args.destination_root,
            run_tests=not args.skip_tests,
            update_existing=args.update_existing,
        )
        print(target)
        return 0
    if args.command in {"environment-plan", "environment-build", "environment-verify"}:
        assert task_root is not None
        plan = environment_plan(
            task_root=task_root,
            framework_root=args.framework_root,
            accelerator=args.accelerator,
            environment_store=args.environment_store,
            base_environment_store=args.base_environment_store,
        )
        if args.command == "environment-plan":
            result = plan
        elif args.command == "environment-verify":
            result = verify_environment(plan)
        else:
            workspace_project = args.workspace_project or task_root / ".biomarl-workspace"
            result = build_environment(
                plan,
                workspace_project=workspace_project,
                uv_bin=args.uv_bin,
                uv_cache_dir=args.uv_cache_dir,
            )
            activate_workspace_environment(task_root=task_root, plan=plan)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "provision-hpc":
        assert task_root is not None
        if args.execute:
            raise ValueError(
                "Embedded HPC provisioning is disabled. Export the capsule locally, "
                "run the emitted literal ssh/scp commands as top-level operations, "
                "then verify the remote workspace."
            )
        archive = Path(os.path.abspath(os.path.expanduser(args.archive)))
        plan = hpc_provision_plan(
            task_root=task_root,
            framework_root=args.framework_root,
            variant=args.variant,
            archive_path=archive,
            framework_archive_path=args.framework_archive,
            host=args.host,
            remote_task_parent=args.remote_task_parent,
            remote_framework_root=args.remote_framework_root,
            remote_environment_store=args.remote_environment_store,
            remote_workspace_cli=args.remote_workspace_cli,
            accelerator=args.accelerator,
            remote_uv_bin=args.remote_uv_bin,
            remote_uv_cache_dir=args.remote_uv_cache_dir,
            remote_base_environment_store=args.remote_base_environment_store,
            local_workspace_descriptor=args.local_workspace_descriptor,
        )
        plan["status"] = "transport_planned"
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    raise AssertionError(args.command)


__all__ = [
    "FRAMEWORK_LOCK_SCHEMA_VERSION",
    "BIOMARL_CAPABILITIES",
    "TASK_MANIFEST_SCHEMA_VERSION",
    "WORKSPACE_SCHEMA_VERSION",
    "FrameworkLock",
    "TaskManifest",
    "WorkspaceDescriptor",
    "adopt_environment",
    "activate_workspace_environment",
    "build_environment",
    "capsule_source_digest",
    "digest_path",
    "find_task_root",
    "export_framework_snapshot",
    "export_task_capsule",
    "framework_patch_bytes",
    "git_source_identity",
    "hpc_provision_plan",
    "initialize_workspace",
    "import_task_capsule",
    "load_framework_lock",
    "load_task_manifest",
    "load_workspace_descriptor",
    "main",
    "migrate_workspace",
    "normalize_empty_task_package_metadata",
    "environment_plan",
    "plan_execution_bundle",
    "resolved_data_manifest",
    "runtime_source_digest",
    "snapshot_framework",
    "task_input_fingerprint",
    "validate_identifier",
    "validate_provider_id",
    "validate_task_framework_separation",
    "validate_task_capsule",
    "validate_dev_task_capsule",
    "verify_environment",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
