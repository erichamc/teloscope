# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Canonical artifact capture and source-independent reconstruction."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any, Mapping
import uuid

from biomarl.workspace import (
    digest_path,
    export_framework_snapshot,
    export_task_capsule,
    import_task_capsule,
    load_task_manifest,
    load_workspace_descriptor,
    runtime_source_digest,
    validate_identifier,
    validate_task_capsule,
    verify_environment,
)


CANONICAL_MANIFEST_SCHEMA_VERSION = 1


def _mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _normalized_tar_info(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    return info


def _archive_tree(root: Path, output: Path, *, archive_name: str) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(root)
    temporary = output.with_suffix(output.suffix + f".{uuid.uuid4().hex}.tmp")
    with tarfile.open(temporary, mode="w", dereference=True) as bundle:
        bundle.add(
            root,
            arcname=validate_identifier(archive_name, field="archive_name"),
            recursive=True,
            filter=_normalized_tar_info,
        )
    temporary.replace(output)
    return output


def _archived_tree_digest(archive: Path, *, archive_name: str) -> str:
    with tempfile.TemporaryDirectory(prefix="biomarl-canonical-tree-digest-") as text:
        destination = Path(text)
        _safe_extract(archive, destination)
        return digest_path(destination / archive_name)


def _publish_blob(source: Path, store: Path, *, kind: str) -> dict[str, Any]:
    digest = digest_path(source)
    token = digest.split(":", 1)[1]
    target = store / "blobs" / token
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if digest_path(target) != digest:
            raise ValueError(f"Canonical blob collision at {target}")
        cache = "hit"
    else:
        temporary = target.with_suffix(f".{uuid.uuid4().hex}.tmp")
        shutil.copy2(source, temporary)
        if digest_path(temporary) != digest:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"Canonical blob copy changed bytes for {source}")
        try:
            temporary.replace(target)
            cache = "miss"
        except FileExistsError:
            temporary.unlink(missing_ok=True)
            if digest_path(target) != digest:
                raise
            cache = "hit"
    return {
        "kind": kind,
        "digest": digest,
        "size": target.stat().st_size,
        "blob": str(target.relative_to(store)),
        "cache": cache,
    }


def _safe_extract(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, mode="r:*") as bundle:
        members = bundle.getmembers()
        for member in members:
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"Unsafe canonical archive member: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Canonical archives may not contain links: {member.name}")
        if hasattr(tarfile, "data_filter"):
            bundle.extractall(destination, filter="data")
        else:  # pragma: no cover - Python 3.10/3.11 after explicit validation.
            bundle.extractall(destination)


def _artifact_path(store: Path, record: Mapping[str, Any]) -> Path:
    path = (store / str(record.get("blob", ""))).resolve()
    if path != store and store not in path.parents:
        raise ValueError("Canonical blob path escapes the artifact store")
    expected = str(record.get("digest", ""))
    if digest_path(path) != expected:
        raise ValueError(
            f"Canonical blob digest mismatch for {record.get('kind')}: expected {expected}"
        )
    return path


def _runtime_metadata(runtime_python: Path) -> dict[str, Any]:
    code = (
        "import importlib.metadata as m,json,platform,sys,sysconfig;"
        "print(json.dumps({'python':platform.python_version(),"
        "'implementation':platform.python_implementation(),"
        "'os':platform.system().lower(),'architecture':platform.machine().lower(),"
        "'soabi':sysconfig.get_config_var('SOABI'),"
        "'dependencies':sorted([d.metadata.get('Name',d.name)+'=='+d.version "
        "for d in m.distributions()])},sort_keys=True))"
    )
    completed = subprocess.run(
        [str(runtime_python), "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
    return dict(_mapping(json.loads(completed.stdout), field="runtime metadata"))


def reconstruct_canonical(
    manifest_path: str | Path,
    *,
    destination_root: str | Path | None = None,
    run_smoke: bool = True,
) -> dict[str, Any]:
    """Reconstruct a canonical target with no dependency on its original roots."""
    manifest_file = Path(manifest_path).expanduser().resolve()
    manifest = _mapping(
        json.loads(manifest_file.read_text(encoding="utf-8")),
        field="canonical manifest",
    )
    if int(manifest.get("schema_version", 0)) != CANONICAL_MANIFEST_SCHEMA_VERSION:
        raise ValueError("Unsupported canonical manifest schema")
    if manifest.get("workflow_level") != "canonical":
        raise ValueError("Canonical manifest must declare workflow_level=canonical")
    store = Path(str(manifest.get("artifact_store", ""))).expanduser().resolve()
    artifacts = _mapping(manifest.get("artifacts"), field="canonical artifacts")
    owned_temporary = destination_root is None
    temp_context = (
        tempfile.TemporaryDirectory(prefix="biomarl-canonical-reconstruct-")
        if owned_temporary
        else None
    )
    root = Path(temp_context.name if temp_context else destination_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        task_archive = _artifact_path(store, _mapping(artifacts["task"], field="task artifact"))
        task = import_task_capsule(
            archive_path=task_archive,
            destination_root=root / "tasks",
            run_tests=False,
        )
        framework_record = _mapping(
            artifacts["framework"], field="framework artifact"
        )
        framework_archive = _artifact_path(store, framework_record)
        _safe_extract(framework_archive, root / "framework")
        framework_candidates = [
            path.parent for path in (root / "framework").glob("*/pyproject.toml")
        ]
        if len(framework_candidates) != 1:
            raise ValueError("Canonical framework archive has no unique root")
        framework = framework_candidates[0]
        if digest_path(framework) != framework_record.get("tree_digest"):
            raise ValueError("Canonical framework tree digest mismatch")
        runtime_record = _mapping(
            artifacts["runtime_environment"], field="runtime artifact"
        )
        base_record = _mapping(
            artifacts["base_environment"], field="base artifact"
        )
        runtime_archive = _artifact_path(store, runtime_record)
        base_archive = _artifact_path(store, base_record)
        environment_parent = root / "environment"
        _safe_extract(runtime_archive, environment_parent)
        _safe_extract(base_archive, environment_parent)
        runtime = environment_parent / "runtime"
        base = environment_parent / "base"
        if digest_path(runtime) != runtime_record.get("tree_digest"):
            raise ValueError("Canonical runtime tree digest mismatch")
        if digest_path(base) != base_record.get("tree_digest"):
            raise ValueError("Canonical base tree digest mismatch")
        overlay = runtime / "site-packages"
        runtime_python = runtime / "bin" / "python"
        runtime_python.parent.mkdir(parents=True, exist_ok=True)
        runtime_python.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"export PYTHONPATH={shlex.quote(str(overlay))}"
            "${PYTHONPATH:+:${PYTHONPATH}}\n"
            f"exec {shlex.quote(str(base / 'bin' / 'python'))} \"$@\"\n",
            encoding="utf-8",
        )
        runtime_python.chmod(0o755)
        runner = runtime / "bin" / "biomarl-train"
        runner.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            f"export PYTHONPATH={shlex.quote(str(overlay))}"
            "${PYTHONPATH:+:${PYTHONPATH}}\n"
            f"exec {shlex.quote(str(base / 'bin' / 'python'))} "
            f"{shlex.quote(str(overlay / 'bin' / 'biomarl-train'))} \"$@\"\n",
            encoding="utf-8",
        )
        runner.chmod(0o755)
        environment_record_path = runtime / "environment.json"
        environment_record = _mapping(
            json.loads(environment_record_path.read_text(encoding="utf-8")),
            field="canonical environment record",
        )
        rewritten_environment = {
            **dict(environment_record),
            "environment_root": str(runtime),
            "record_path": str(environment_record_path),
            "base_environment_root": str(base),
        }
        _atomic_json(environment_record_path, rewritten_environment)
        environment_verification = verify_environment(rewritten_environment)
        if not environment_verification["verified"]:
            raise ValueError(
                "Canonical environment failed reconstruction verification: "
                + ", ".join(environment_verification["reasons"])
            )
        config_relative = str(manifest.get("resolved_config", {}).get("path", ""))
        config = (task / config_relative).resolve()
        if task not in config.parents or digest_path(config) != manifest.get(
            "resolved_config", {}
        ).get("digest"):
            raise ValueError("Canonical resolved config is missing or changed")
        smoke = None
        if run_smoke:
            clean_environment = {
                key: value
                for key, value in os.environ.items()
                if key not in {"PYTHONPATH", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"}
            }
            completed = subprocess.run(
                [
                    str(runtime_python),
                    "-m",
                    "biomarl.canonical_runtime",
                    "--task-root",
                    str(task),
                    "--config",
                    str(config),
                ],
                cwd=root,
                env=clean_environment,
                check=True,
                capture_output=True,
                text=True,
            )
            smoke = json.loads(completed.stdout)
        return {
            "status": "verified",
            "manifest": str(manifest_file),
            "destination_root": str(root),
            "task_root": str(task),
            "framework_root": str(framework),
            "environment_root": str(runtime),
            "smoke": smoke,
        }
    finally:
        if temp_context is not None:
            temp_context.cleanup()


def canonicalize_variant(
    *,
    task_root: str | Path,
    framework_root: str | Path,
    variant_record: Mapping[str, Any],
    artifact_store: str | Path | None = None,
    environment_root: str | Path | None = None,
    target_id: str | None = None,
) -> dict[str, Any]:
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    variant_id = validate_identifier(variant_record.get("variant_id"), field="variant_id")
    if variant_record.get("workflow_level") != "dev":
        raise ValueError("Only a schema-v2 dev variant can be canonicalized")
    strict_validation = validate_task_capsule(task)
    if environment_root is None:
        descriptor = load_workspace_descriptor(task / ".biomarl-workspace/workspace.json")
        environment = descriptor.environment_root
    else:
        environment = Path(environment_root).expanduser().resolve()
    environment_record = _mapping(
        json.loads((environment / "environment.json").read_text(encoding="utf-8")),
        field="environment record",
    )
    verification = verify_environment(environment_record)
    if not verification["verified"]:
        raise ValueError(
            "Canonicalization requires a verified environment: "
            + ", ".join(verification["reasons"])
        )
    base = Path(str(environment_record["base_environment_root"])).expanduser().resolve()
    store = (
        Path(artifact_store).expanduser().resolve()
        if artifact_store is not None
        else task / ".biomarl-canonical" / "store"
    )
    store.mkdir(parents=True, exist_ok=True)
    runtime_metadata = _runtime_metadata(environment / "bin" / "python")
    target_identity = {
        "os": runtime_metadata["os"],
        "architecture": runtime_metadata["architecture"],
        "python": runtime_metadata["python"],
        "implementation": runtime_metadata["implementation"],
        "soabi": runtime_metadata.get("soabi"),
        "dependency_lock_digest": environment_record.get("dependency_lock_digest"),
    }
    resolved_target_id = validate_identifier(
        target_id
        or "target-"
        + hashlib.sha256(
            json.dumps(target_identity, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16],
        field="target_id",
    )
    canonical_root = task / "variants" / variant_id / "canonical" / resolved_target_id
    if (canonical_root / "manifest.json").is_file():
        return reconstruct_canonical(canonical_root / "manifest.json")
    canonical_root.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix="biomarl-canonical-capture-") as temp_text:
            temp = Path(temp_text)
            task_archive = export_task_capsule(
                task_root=task,
                archive_path=temp / "task.tar.gz",
                variant=task / "variants" / variant_id / "variant.json",
                strict=True,
            )
            framework_archive = export_framework_snapshot(
                framework_root=framework,
                archive_path=temp / "framework.tar.gz",
                archive_root_name="framework",
            )
            runtime_archive = _archive_tree(
                environment, temp / "runtime.tar", archive_name="runtime"
            )
            base_archive = _archive_tree(base, temp / "base.tar", archive_name="base")
            artifacts = {
                "task": _publish_blob(task_archive, store, kind="task-capsule"),
                "framework": _publish_blob(
                    framework_archive, store, kind="framework-source"
                ),
                "runtime_environment": _publish_blob(
                    runtime_archive, store, kind="runtime-environment"
                ),
                "base_environment": _publish_blob(
                    base_archive, store, kind="base-environment"
                ),
            }
            artifacts["framework"]["tree_digest"] = _archived_tree_digest(
                framework_archive, archive_name="framework"
            )
            artifacts["framework"]["runtime_source_digest"] = runtime_source_digest(
                framework
            )
            artifacts["runtime_environment"]["tree_digest"] = digest_path(
                environment
            )
            artifacts["base_environment"]["tree_digest"] = digest_path(base)
        config_record = _mapping(
            variant_record.get("execution_capsule"), field="execution_capsule"
        )
        capsule_manifest = _mapping(
            json.loads(
                (task / str(config_record["manifest"])).read_text(encoding="utf-8")
            ),
            field="execution capsule manifest",
        )
        manifest = {
            "schema_version": CANONICAL_MANIFEST_SCHEMA_VERSION,
            "workflow_level": "canonical",
            "variant_id": variant_id,
            "task_id": load_task_manifest(task / "task.yaml").task_id,
            "target_id": resolved_target_id,
            "target": target_identity,
            "artifact_store": str(store),
            "artifacts": artifacts,
            "resolved_config": dict(_mapping(capsule_manifest["config"], field="config")),
            "execution_capsule": dict(config_record),
            "hydra_overrides": list(variant_record.get("launch_hydra_overrides", [])),
            "expected_run_count": int(variant_record.get("expected_run_count", 1)),
            "environment": {
                "environment_id": environment_record.get("environment_id"),
                "artifact_digest": "sha256:"
                + hashlib.sha256(
                    json.dumps(artifacts, sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "dependencies": runtime_metadata["dependencies"],
                "accelerator_is_identity": False,
            },
            "runner": "biomarl-train",
            "controller": "biomarl.hpc_launch_batch",
            "scientific_review": dict(
                _mapping(variant_record.get("scientific_review"), field="scientific_review")
            ),
            "strict_task_validation": strict_validation,
            "reproduction_command": (
                "biomarl-experiment reproduce-canonical --manifest "
                + str(canonical_root / "manifest.json")
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = canonical_root / "manifest.json"
        _atomic_json(manifest_path, manifest)
        report = reconstruct_canonical(manifest_path)
        verification_record = {
            **report,
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "original_task_root_excluded": True,
            "original_framework_root_excluded": True,
        }
        _atomic_json(canonical_root / "verification.json", verification_record)
        return {
            "status": "canonical",
            "workflow_level": "canonical",
            "variant_id": variant_id,
            "target_id": resolved_target_id,
            "manifest": str(manifest_path),
            "verification": str(canonical_root / "verification.json"),
            "artifact_store": str(store),
            "cache": {name: record["cache"] for name, record in artifacts.items()},
        }
    except Exception:
        shutil.rmtree(canonical_root, ignore_errors=True)
        raise
