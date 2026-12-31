# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Task-owned asset resolution independent of reward-provider behavior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence
from urllib.parse import urlparse

import yaml

from biomarl.workspace import digest_path, load_task_manifest, validate_identifier


_URI_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")


@dataclass(frozen=True)
class TaskAsset:
    asset_id: str
    logical_reference: str
    path: Path
    digest: str
    source: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "logical_reference": self.logical_reference,
            "path": str(self.path),
            "digest": self.digest,
            "source": dict(self.source),
        }


def _mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _task_asset_records(task_root: Path) -> tuple[str, Mapping[str, Any], Mapping[str, str]]:
    manifest = load_task_manifest(task_root / "task.yaml")
    document = _mapping(
        yaml.safe_load((task_root / "task.yaml").read_text(encoding="utf-8")),
        field="task manifest",
    )
    records = _mapping(document.get("assets", {}), field="assets")
    aliases_raw = _mapping(document.get("asset_aliases", {}), field="asset_aliases")
    aliases = {str(key): str(value) for key, value in aliases_raw.items()}
    return manifest.task_id, records, aliases


def _reference_asset_id(reference: str, *, task_id: str, aliases: Mapping[str, str]) -> str | None:
    if reference in aliases:
        return aliases[reference]
    parsed = urlparse(reference)
    if not parsed.scheme:
        return reference if re.fullmatch(r"[a-z0-9][a-z0-9._-]*", reference) else None
    if not _URI_SCHEME_RE.fullmatch(parsed.scheme):
        raise ValueError(f"Asset URI has an invalid provider scheme: {parsed.scheme!r}")
    canonical_task_scheme = task_id.replace("_", "-")
    if parsed.scheme not in {task_id, canonical_task_scheme}:
        return None
    path = f"{parsed.netloc}{parsed.path}".strip("/")
    if path.startswith("assets/"):
        return path.split("/", 1)[1]
    return path or None


def resolve_task_asset(
    reference: str | Path,
    *,
    task_root: str | Path,
    required: bool = True,
) -> TaskAsset | None:
    """Resolve a stable task asset ID, URI, or recorded legacy alias."""
    root = Path(task_root).expanduser().resolve()
    logical = str(reference)
    task_id, records, aliases = _task_asset_records(root)
    asset_id = _reference_asset_id(logical, task_id=task_id, aliases=aliases)
    if asset_id is None or asset_id not in records:
        if required:
            raise KeyError(f"Unknown task asset: {logical}")
        return None
    safe_id = validate_identifier(asset_id, field="asset_id")
    record = _mapping(records[asset_id], field=f"assets.{asset_id}")
    raw_path = Path(str(record.get("path", "")))
    if raw_path.is_absolute():
        raise ValueError(f"assets.{asset_id}.path must be task-relative")
    path = (root / raw_path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"assets.{asset_id}.path escapes the task root")
    if not path.exists():
        raise FileNotFoundError(f"Task asset {asset_id!r} is missing: {path}")
    actual_digest = digest_path(path)
    expected_digest = str(record.get("digest", "")).strip()
    if expected_digest and actual_digest != expected_digest:
        raise ValueError(
            f"Task asset {asset_id!r} digest mismatch: expected {expected_digest}, "
            f"found {actual_digest}"
        )
    return TaskAsset(
        asset_id=safe_id,
        logical_reference=logical,
        path=path,
        digest=actual_digest,
        source=_mapping(record.get("source", {}), field=f"assets.{asset_id}.source"),
    )


def extract_frozen_params(
    *,
    parent_artifact: str | Path,
    destination: str | Path,
    asset_id: str,
    parameter_types: Sequence[str] = (),
) -> dict[str, Any]:
    """Extract exact ``*_params.npz`` inputs with parent provenance."""
    source = Path(parent_artifact).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    validate_identifier(asset_id, field="asset_id")
    metadata_path = source / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Parent artifact has no metadata.json: {source}")
    metadata = _mapping(
        json.loads(metadata_path.read_text(encoding="utf-8")), field="artifact metadata"
    )
    paths = _mapping(metadata.get("paths", {}), field="artifact paths")
    params_relative = str(paths.get("params") or "params")
    params_root = (source / params_relative).resolve()
    if source not in params_root.parents:
        raise ValueError("Artifact params path escapes the artifact root")
    available = {path.stem.removesuffix("_params"): path for path in params_root.glob("*_params.npz")}
    selected_types = tuple(parameter_types) or tuple(sorted(available))
    missing = sorted(set(selected_types) - set(available))
    if missing:
        raise FileNotFoundError(f"Parent artifact is missing parameter types: {', '.join(missing)}")
    target.mkdir(parents=True, exist_ok=False)
    files: dict[str, dict[str, Any]] = {}
    try:
        for type_name in selected_types:
            source_file = available[type_name]
            target_file = target / source_file.name
            shutil.copy2(source_file, target_file)
            files[type_name] = {
                "path": target_file.name,
                "digest": digest_path(target_file),
                "size": target_file.stat().st_size,
            }
        record = {
            "schema_version": 1,
            "asset_id": asset_id,
            "kind": "frozen-params",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "parent": {
                "artifact_path": str(source),
                "artifact_digest": digest_path(source),
                "run_id": metadata.get("run_id"),
                "artifact_version": metadata.get("artifact_version"),
                "experiment_schema_version": metadata.get("experiment_schema_version"),
                "framework": metadata.get("provenance", {}).get("framework"),
            },
            "parameters": files,
        }
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        record["extraction_digest"] = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
        (target / "asset.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        record["asset_digest"] = digest_path(target)
        return record
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise


__all__ = ["TaskAsset", "extract_frozen_params", "resolve_task_asset"]
