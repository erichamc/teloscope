# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Lean task/regime/variant/run workflow for reproducible BioMARL continuations."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import shlex
import sys
from typing import Any, Mapping, MutableMapping, Sequence
import uuid

import yaml

from biomarl.task_assets import resolve_task_asset
from biomarl.workspace import (
    digest_path,
    environment_plan,
    export_framework_snapshot,
    export_task_capsule,
    hpc_provision_plan,
    load_framework_lock,
    load_task_manifest,
    load_workspace_descriptor,
    plan_execution_bundle,
    runtime_source_digest,
    task_input_fingerprint,
    validate_identifier,
    validate_dev_task_capsule,
    validate_task_capsule,
    validate_task_framework_separation,
    verify_environment,
)
from biomarl.utils.hpc import load_local_config
from biomarl.utils.project_env import cuda_extra_for_gpu_type


REGIME_SCHEMA_VERSION = 1
VARIANT_SCHEMA_VERSION = 2
SUPPORTED_VARIANT_SCHEMA_VERSIONS = frozenset({1, VARIANT_SCHEMA_VERSION})
WORKFLOW_LEVELS = frozenset({"dev", "canonical"})
DELTA_SCHEMA_VERSION = 1
NOTEBOOK_VARIANTS_START = "<!-- biomarl:variants:start -->"
NOTEBOOK_VARIANTS_END = "<!-- biomarl:variants:end -->"
_REGIME_FIELDS = frozenset({"schema_version", "regime_id", "description", "base", "fingerprints"})
_REGIME_FORBIDDEN_FIELDS = frozenset(
    {
        "expected_variants",
        "allowed_overrides",
        "search_space",
        "compatibility",
        "recommended_descendants",
        "head",
        "parent_regime",
    }
)
_RESOURCE_DIFF_PREFIXES = ("resources.", "compute.", "hydra.launcher.")
_RESOURCE_SEED_PATHS = frozenset({"run.seed", "training.seed", "seed"})
_HPC_RESOURCE_KEYS = frozenset(
    {
        "account",
        "constraint",
        "gpu_type",
        "partition",
        "qos",
        "remote_environment_root",
        "remote_framework_root",
        "remote_output_root",
        "remote_task_root",
        "timeout_min",
    }
)


def _requests_hpc(resources: Mapping[str, Any]) -> bool:
    return any(key in resources for key in _HPC_RESOURCE_KEYS) or (
        str(resources.get("device", "")).strip().lower() == "gpu"
    )


def _mapping(value: Any, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a mapping")
    return value


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _read_document(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
    else:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    return dict(_mapping(value, field=str(path)))


def load_regime(path: str | Path) -> dict[str, Any]:
    regime_path = Path(path).expanduser().resolve()
    document = _read_document(regime_path)
    if int(document.get("schema_version", 0)) != REGIME_SCHEMA_VERSION:
        raise ValueError("Unsupported regime schema; expected 1")
    forbidden = sorted(set(document) & _REGIME_FORBIDDEN_FIELDS)
    unknown = sorted(set(document) - _REGIME_FIELDS)
    if forbidden:
        raise ValueError(f"Regime contains policy fields that are not allowed: {', '.join(forbidden)}")
    if unknown:
        raise ValueError(f"Regime contains unknown fields: {', '.join(unknown)}")
    regime_id = validate_identifier(document.get("regime_id"), field="regime_id")
    base = _mapping(document.get("base"), field="regime.base")
    if set(base) - {"type", "reference", "digest"}:
        raise ValueError("regime.base may contain only type, reference, and digest")
    if str(base.get("type")) not in {"artifact", "variant", "config", "resolved-config"}:
        raise ValueError("regime.base.type must be artifact, variant, config, or resolved-config")
    if not str(base.get("reference", "")).strip():
        raise ValueError("regime.base.reference is required")
    return {**document, "regime_id": regime_id, "path": str(regime_path)}


def load_variant(path: str | Path) -> dict[str, Any]:
    variant_path = Path(path).expanduser().resolve()
    document = _read_document(variant_path)
    schema_version = int(document.get("schema_version", 0))
    if schema_version not in SUPPORTED_VARIANT_SCHEMA_VERSIONS:
        raise ValueError(
            "Unsupported variant schema; expected one of "
            f"{sorted(SUPPORTED_VARIANT_SCHEMA_VERSIONS)}"
        )
    validate_identifier(document.get("variant_id"), field="variant_id")
    _mapping(document.get("parent"), field="variant.parent")
    _mapping(document.get("resolved_config"), field="variant.resolved_config")
    _mapping(document.get("fingerprints"), field="variant.fingerprints")
    if schema_version == 1:
        return {
            **document,
            "workflow_level": None,
            "migration_status": "legacy",
            "path": str(variant_path),
        }
    workflow_level = str(document.get("workflow_level", ""))
    if workflow_level != "dev":
        raise ValueError(
            "Variant records use workflow_level=dev; canonical is an attached manifest"
        )
    review = _mapping(document.get("scientific_review"), field="scientific_review")
    if review.get("status") not in {"not_requested", "linked"}:
        raise ValueError("scientific_review.status must be not_requested or linked")
    return {**document, "path": str(variant_path)}


def _resolve_reference_path(task_root: Path, reference: str) -> Path:
    path = Path(reference).expanduser()
    if not path.is_absolute():
        path = task_root / path
    return path.resolve()


def _artifact_resolved_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata_path = path / "metadata.json"
    metadata = _read_document(metadata_path)
    training = _mapping(metadata.get("training", {}), field="artifact.training")
    training_config = _mapping(training.get("config", {}), field="artifact.training.config")
    wandb_config = training_config.get("wandb_config")
    if isinstance(wandb_config, Mapping):
        resolved = copy.deepcopy(dict(wandb_config))
    else:
        paths = _mapping(metadata.get("paths", {}), field="artifact.paths")
        configs = path / str(paths.get("configs", "configs"))
        experiment_path = configs / "experiment.json"
        training_path = configs / "training.json"
        if not experiment_path.is_file() or not training_path.is_file():
            raise ValueError("Artifact does not contain a complete resolved runner config")
        resolved = {
            "experiment": _read_document(experiment_path),
            "training": _read_document(training_path),
            "run": {"steps": training.get("num_updates")},
        }
    parent = {
        "type": "artifact",
        "reference": str(path),
        "digest": digest_path(path),
        "run_id": metadata.get("run_id"),
    }
    return resolved, parent


def resolve_parent(
    *,
    task_root: str | Path,
    parent: str | None = None,
    regime: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str | None]:
    """Resolve a direct parent or optional pinned regime to the same concrete state."""
    task = Path(task_root).expanduser().resolve()
    if bool(parent) == bool(regime):
        raise ValueError("Provide exactly one of parent or regime")
    regime_id: str | None = None
    expected_digest: str | None = None
    if regime:
        regime_path = _resolve_reference_path(task, regime)
        if regime_path.is_dir():
            regime_path = regime_path / "regime.yaml"
        if not regime_path.exists():
            regime_path = task / "regimes" / regime / "regime.yaml"
        regime_record = load_regime(regime_path)
        regime_id = str(regime_record["regime_id"])
        base = _mapping(regime_record["base"], field="regime.base")
        parent_type = str(base["type"])
        reference = str(base["reference"])
        expected_digest = str(base.get("digest") or "") or None
    else:
        assert parent is not None
        if ":" in parent and parent.split(":", 1)[0] in {
            "artifact",
            "variant",
            "config",
            "resolved-config",
        }:
            parent_type, reference = parent.split(":", 1)
        else:
            reference = parent
            path = _resolve_reference_path(task, reference)
            if path.is_dir() and (path / "metadata.json").is_file():
                parent_type = "artifact"
            elif path.is_dir() and (path / "variant.json").is_file():
                parent_type = "variant"
            elif path.is_file():
                parent_type = "config"
            elif (task / "variants" / reference / "variant.json").is_file():
                parent_type = "variant"
            else:
                raise FileNotFoundError(f"Cannot resolve parent reference: {reference}")

    if parent_type == "variant":
        path = _resolve_reference_path(task, reference)
        if path.is_dir():
            path = path / "variant.json"
        if not path.exists():
            path = task / "variants" / reference / "variant.json"
        record = load_variant(path)
        resolved = copy.deepcopy(dict(_mapping(record["resolved_config"], field="resolved_config")))
        concrete_parent = {
            "type": "variant",
            "reference": str(path),
            "digest": digest_path(path),
            "variant_id": record["variant_id"],
        }
    elif parent_type == "artifact":
        path = _resolve_reference_path(task, reference)
        resolved, concrete_parent = _artifact_resolved_config(path)
    else:
        path = _resolve_reference_path(task, reference)
        resolved = _read_document(path)
        concrete_parent = {
            "type": parent_type,
            "reference": str(path),
            "digest": digest_path(path),
        }
    if expected_digest and concrete_parent["digest"] != expected_digest:
        raise ValueError("Regime base digest is stale")
    return resolved, concrete_parent, regime_id


def _parse_assignments(values: Sequence[str], *, field: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{field} must use key=value: {value!r}")
        key, raw = value.split("=", 1)
        key = key.strip()
        if not key or key.startswith(".") or key.endswith(".") or ".." in key:
            raise ValueError(f"{field} has an invalid key: {key!r}")
        if key in result:
            raise ValueError(f"{field} contains duplicate key {key!r}")
        result[key] = yaml.safe_load(raw)
    return result


def _set_path(document: MutableMapping[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    current: MutableMapping[str, Any] = document
    for part in parts[:-1]:
        child = current.get(part)
        if child is None:
            child = {}
            current[part] = child
        if not isinstance(child, MutableMapping):
            raise ValueError(f"Override {path!r} traverses non-mapping field {part!r}")
        current = child
    current[parts[-1]] = value


def _get_path(document: Mapping[str, Any], path: str) -> Any:
    current: Any = document
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise ValueError(f"Delta path does not exist: {path!r}")
        current = current[part]
    return current


def _delete_path(document: MutableMapping[str, Any], path: str) -> None:
    parts = path.split(".")
    current: MutableMapping[str, Any] = document
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, MutableMapping):
            raise ValueError(f"Delta path does not exist: {path!r}")
        current = child
    if parts[-1] not in current:
        raise ValueError(f"Delta path does not exist: {path!r}")
    del current[parts[-1]]


def load_delta(path: str | Path) -> dict[str, Any]:
    """Load and validate an ordered parent-plus-delta document."""
    delta_path = Path(path).expanduser().resolve()
    document = _read_document(delta_path)
    if int(document.get("schema_version", 0)) != DELTA_SCHEMA_VERSION:
        raise ValueError("Unsupported delta schema; expected 1")
    unknown = sorted(set(document) - {"schema_version", "operations"})
    if unknown:
        raise ValueError(f"Delta contains unknown fields: {', '.join(unknown)}")
    operations = document.get("operations")
    if not isinstance(operations, Sequence) or isinstance(operations, (str, bytes)):
        raise ValueError("delta.operations must be a sequence")
    validated: list[dict[str, Any]] = []
    for index, raw in enumerate(operations):
        if not isinstance(raw, Mapping):
            raise ValueError(f"delta.operations[{index}] must be a mapping")
        operation = dict(raw)
        unknown_operation = sorted(set(operation) - {"op", "path", "value"})
        if unknown_operation:
            raise ValueError(
                f"delta.operations[{index}] contains unknown fields: "
                f"{', '.join(unknown_operation)}"
            )
        op = str(operation.get("op", "")).strip()
        path_value = str(operation.get("path", "")).strip()
        if op not in {"set", "append_unique", "remove", "delete"}:
            raise ValueError(
                f"delta.operations[{index}].op must be set, append_unique, remove, or delete"
            )
        if (
            not path_value
            or path_value.startswith(".")
            or path_value.endswith(".")
            or ".." in path_value
        ):
            raise ValueError(f"delta.operations[{index}] has an invalid path")
        has_value = "value" in operation
        if op == "delete" and has_value:
            raise ValueError(f"delta.operations[{index}] delete must not include value")
        if op != "delete" and not has_value:
            raise ValueError(f"delta.operations[{index}] {op} requires value")
        validated.append(
            {
                "op": op,
                "path": path_value,
                **({"value": copy.deepcopy(operation["value"])} if has_value else {}),
            }
        )
    return {
        "schema_version": DELTA_SCHEMA_VERSION,
        "operations": validated,
        "path": str(delta_path),
        "digest": digest_path(delta_path),
    }


def apply_delta(
    document: Mapping[str, Any], operations: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Apply validated ordered delta operations to a copied mapping."""
    result = copy.deepcopy(dict(document))
    for operation in operations:
        op = str(operation["op"])
        path = str(operation["path"])
        if op == "set":
            _set_path(result, path, copy.deepcopy(operation["value"]))
            continue
        if op == "delete":
            _delete_path(result, path)
            continue
        target = _get_path(result, path)
        if not isinstance(target, list):
            raise ValueError(f"Delta operation {op!r} requires a list at {path!r}")
        raw_value = operation["value"]
        values = list(raw_value) if isinstance(raw_value, list) else [raw_value]
        if op == "append_unique":
            for value in values:
                if value not in target:
                    target.append(copy.deepcopy(value))
            continue
        missing = [value for value in values if value not in target]
        if missing:
            raise ValueError(f"Delta remove values are absent at {path!r}: {missing!r}")
        for value in values:
            target.remove(value)
    return result


def normalized_diff(parent: Any, child: Any, *, prefix: str = "") -> list[dict[str, Any]]:
    if isinstance(parent, Mapping) and isinstance(child, Mapping):
        result: list[dict[str, Any]] = []
        for key in sorted(set(parent) | set(child), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in parent:
                result.append({"path": path, "before": None, "after": child[key], "change": "added"})
            elif key not in child:
                result.append({"path": path, "before": parent[key], "after": None, "change": "removed"})
            else:
                result.extend(normalized_diff(parent[key], child[key], prefix=path))
        return result
    if parent != child:
        return [{"path": prefix, "before": parent, "after": child, "change": "changed"}]
    return []


def classify_fastpath(diff: Sequence[Mapping[str, Any]]) -> str:
    paths = {str(item.get("path", "")) for item in diff}
    if not paths:
        return "resource_seed_only"
    resource_or_seed = {
        path
        for path in paths
        if path in _RESOURCE_SEED_PATHS or path.startswith(_RESOURCE_DIFF_PREFIXES)
    }
    if resource_or_seed == paths:
        return "resource_seed_only"
    if all(path.startswith("training.") or path in resource_or_seed for path in paths):
        return "training_hyperparameter_only"
    return "full_preflight"


def _policy_signature(type_name: str, type_cfg: Any, *, world_dim: int) -> dict[str, Any]:
    from biomarl.utils.validate import resolve_differentiate_child_names

    layout = type_cfg.observables.so2_layout(world_dim)
    actions = type_cfg.actions
    action_dims = {
        "vel": 0
        if type_cfg.physics.stationary or not actions.velocity
        else int(world_dim),
        "surf_prod": len(actions.surface_prod_channels),
        "surf_decay": len(actions.surface_decay_channels),
        "sec_prod": len(actions.secreted_prod_channels),
        "sec_decay": len(actions.secreted_decay_channels),
        "sec_release": len(actions.secreted_release_channels),
        "field_endocytosis": len(actions.field_endocytosis_channels),
        "rec_prod": len(actions.receptor_prod_channels),
        "rec_decay": len(actions.receptor_decay_channels),
        "tf_dt": type_cfg.biochem.tf_dim
        if float(type_cfg.biochem.tf_update_alpha) > 0.0
        else 0,
        "tf_sigma": 1 if float(type_cfg.biochem.tf_update_alpha) > 0.0 else 0,
        "p_birth": 1 if actions.proliferation.enabled else 0,
        "p_differentiate": len(resolve_differentiate_child_names(type_name, actions)),
        "p_die": 1 if actions.death.enabled else 0,
    }
    return {
        "trainable": bool(type_cfg.trainable),
        "init_params_path": type_cfg.init_params_path,
        "init_params_type": type_cfg.init_params_type,
        "observation_dim": len(layout.names if layout else type_cfg.observables.features),
        **({"so2_features": list(layout.names)} if layout else {}),
        "action_dim": int(sum(action_dims.values())),
        "action_dims": action_dims,
        "tf_dim": int(type_cfg.biochem.tf_dim),
    }


def preflight_variant(
    *,
    parent_config: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
    task_root: str | Path,
) -> dict[str, Any]:
    """Validate a semantic variant and report policy-shape compatibility."""
    from omegaconf import OmegaConf

    from biomarl.config.runner_validation import validate_runner_config

    task = Path(task_root).expanduser().resolve()
    parent_validation = None
    parent_validation_error: str | None = None
    try:
        parent_validation = validate_runner_config(
            OmegaConf.create(copy.deepcopy(dict(parent_config))), base_dir=task
        )
    except Exception as exc:
        parent_validation_error = str(exc)

    try:
        child_validation = validate_runner_config(
            OmegaConf.create(copy.deepcopy(dict(resolved_config))), base_dir=task
        )
    except Exception as exc:
        return {
            "status": "failed",
            "runner_validation": "failed",
            "compatibility": None,
            "blockers": [
                {
                    "code": "resolved_runner_invalid",
                    "message": str(exc),
                }
            ],
            "warnings": [],
        }

    if parent_validation is None:
        return {
            "status": "passed",
            "runner_validation": "child_passed",
            "compatibility": {
                "status": "unavailable",
                "reason": "parent_runner_invalid",
            },
            "blockers": [],
            "warnings": [
                {
                    "code": "parent_runner_invalid",
                    "message": parent_validation_error or "Parent validation failed",
                }
            ],
        }

    parent_experiment = parent_validation.experiment
    child_experiment = child_validation.experiment
    type_names = sorted(set(parent_experiment.types) | set(child_experiment.types))
    per_type: dict[str, Any] = {}
    blockers: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for type_name in type_names:
        parent_type = parent_experiment.types.get(type_name)
        child_type = child_experiment.types.get(type_name)
        parent_signature = (
            _policy_signature(type_name, parent_type, world_dim=parent_experiment.world.dim)
            if parent_type is not None
            else None
        )
        child_signature = (
            _policy_signature(type_name, child_type, world_dim=child_experiment.world.dim)
            if child_type is not None
            else None
        )
        changed_fields = []
        if parent_signature is None or child_signature is None:
            changed_fields = ["type_presence"]
        else:
            changed_fields = [
                field
                for field in ("observation_dim", "so2_features", "action_dim", "tf_dim")
                if parent_signature.get(field) != child_signature.get(field)
            ]
        per_type[type_name] = {
            "parent": parent_signature,
            "child": child_signature,
            "changed_fields": changed_fields,
        }
        if parent_signature is None or child_signature is None or not changed_fields:
            continue
        same_checkpoint = bool(parent_signature["init_params_path"]) and (
            parent_signature["init_params_path"] == child_signature["init_params_path"]
            and parent_signature["init_params_type"] == child_signature["init_params_type"]
        )
        if not parent_signature["trainable"] and same_checkpoint:
            blockers.append(
                {
                    "code": "frozen_policy_signature_changed",
                    "type": type_name,
                    "changed_fields": changed_fields,
                    "message": (
                        f"Frozen type {type_name!r} reuses the same initialization asset "
                        f"but changes {', '.join(changed_fields)}"
                    ),
                }
            )
        else:
            warnings.append(
                {
                    "code": "policy_signature_changed",
                    "type": type_name,
                    "changed_fields": changed_fields,
                }
            )
    return {
        "status": "blocked" if blockers else "passed",
        "runner_validation": "passed",
        "compatibility": {"types": per_type},
        "blockers": blockers,
        "warnings": warnings,
    }


def _asset_fingerprints(config: Mapping[str, Any], *, task_root: Path) -> list[dict[str, Any]]:
    references: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if key == "init_params_path" and child:
                    references.add(str(child))
                visit(child)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for child in value:
                visit(child)

    visit(config)
    records = []
    for reference in sorted(references):
        task_asset = resolve_task_asset(reference, task_root=task_root, required=False)
        if task_asset is not None:
            records.append(task_asset.to_dict())
            continue
        path = Path(reference).expanduser()
        if not path.is_absolute():
            path = task_root / path
        path = path.resolve()
        records.append(
            {
                "asset_id": None,
                "logical_reference": reference,
                "path": str(path),
                "digest": digest_path(path) if path.exists() else None,
                "available": path.exists(),
            }
        )
    return records


def _workspace_readiness(
    task: Path,
    *,
    framework_root: Path,
    workspace_descriptor: str | Path | None = None,
    resources: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    if workspace_descriptor is not None:
        descriptor_path = Path(workspace_descriptor).expanduser().resolve()
    else:
        resource_request = resources or {}
        requests_hpc = _requests_hpc(resource_request)
        hpc_descriptor = task / ".biomarl-workspace" / "hpc.json"
        descriptor_path = (
            hpc_descriptor
            if requests_hpc and hpc_descriptor.is_file()
            else task / ".biomarl-workspace" / "workspace.json"
        )
    if not descriptor_path.is_file():
        return None, ["workspace_not_initialized"]
    descriptor = load_workspace_descriptor(descriptor_path)
    if descriptor.task_id and descriptor.task_id != load_task_manifest(task / "task.yaml").task_id:
        return None, ["workspace_task_identity_mismatch"]
    is_remote = descriptor.execution_location != "local"
    if is_remote:
        verification = {
            "environment_id": descriptor.environment_id,
            "environment_root": str(descriptor.environment_root),
            "verified": descriptor.launch_ready,
            "remote": True,
            "reasons": [] if descriptor.launch_ready else ["remote_workspace_not_launch_ready"],
        }
    else:
        verification = verify_environment(
            {
                "environment_id": descriptor.environment_id,
                "environment_root": str(descriptor.environment_root),
            }
        )
    reasons = [] if verification["verified"] else list(verification["reasons"])
    environment_record_path = descriptor.environment_root / "environment.json"
    if not is_remote and environment_record_path.is_file():
        environment_record = _mapping(
            json.loads(environment_record_path.read_text(encoding="utf-8")),
            field="environment record",
        )
        current_plan = environment_plan(
            task_root=task,
            framework_root=framework_root,
            accelerator=str(environment_record.get("accelerator", "cpu")),
            environment_store=environment_record.get("environment_store"),
        )
        if current_plan["environment_id"] != descriptor.environment_id:
            reasons.append("environment_fingerprint_stale")
    return {
        "workspace_id": descriptor.workspace_id,
        "environment_id": descriptor.environment_id,
        "task_root": str(descriptor.task_root),
        "environment_root": str(descriptor.environment_root),
        "output_root": str(descriptor.output_root),
        "framework_root": str(descriptor.framework_root),
        "execution_location": descriptor.execution_location,
        "requested_execution_location": (
            "hpc" if _requests_hpc(resources or {}) else descriptor.execution_location
        ),
        "transport_ready": not _requests_hpc(resources or {}) or is_remote,
        "descriptor": str(descriptor_path),
        "verification": verification,
    }, reasons


def _make_variant_id(label: str, config_digest: str) -> str:
    safe_label = validate_identifier(label, field="label")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{safe_label}-{timestamp}-{config_digest.split(':', 1)[-1][:8]}-{uuid.uuid4().hex[:6]}"


def _resource_diff(resources: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"path": f"resources.{key}", "before": None, "after": value, "change": "added"}
        for key, value in sorted(resources.items())
    ]


def _resource_overrides(resources: Mapping[str, Any]) -> list[str]:
    aliases = {
        "device": "compute.device",
        "num_envs": "compute.num_envs",
        "partition": "hydra.launcher.partition",
        "qos": "hydra.launcher.qos",
        "timeout_min": "hydra.launcher.timeout_min",
        "gpus_per_node": "hydra.launcher.gpus_per_node",
    }
    ignored = {
        "gpu_type",
        "expected_run_count",
        "allow_queue_if_full",
        "remote_task_root",
        "remote_framework_root",
        "remote_environment_root",
        "remote_output_root",
    }
    result = []
    for key, value in sorted(resources.items()):
        if key in ignored:
            continue
        target = aliases.get(key, key)
        rendered = json.dumps(value, separators=(",", ":"))
        result.append(f"{target}={rendered}")
    return result


def _normalize_portable_interpolations(config: Mapping[str, Any]) -> dict[str, Any]:
    """Repair config-group-relative selectors after materializing a primary YAML."""
    normalized = copy.deepcopy(dict(config))
    compute = normalized.get("compute")
    if not isinstance(compute, MutableMapping):
        return normalized
    legacy_prefix = "${oc.select:profiles.${profile}."
    portable_prefix = "${oc.select:.profiles.${.profile}."
    for key in ("device", "num_envs", "slurm"):
        value = compute.get(key)
        if isinstance(value, str) and value.startswith(legacy_prefix):
            compute[key] = portable_prefix + value[len(legacy_prefix) :]
    return normalized


def _atomic_json(path: Path, document: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _resolve_notebook_path(task: Path, notebook: str | Path) -> Path:
    path = Path(notebook).expanduser()
    if not path.is_absolute():
        path = task / path
    path = path.resolve()
    try:
        path.relative_to(task)
    except ValueError as exc:
        raise ValueError("Experiment notebook must be inside the task root") from exc
    if not path.is_file():
        raise FileNotFoundError(f"Experiment notebook not found: {path}")
    return path


def _markdown_cell(value: Any) -> str:
    text_value = " ".join(str(value).split())
    return text_value.replace("|", "\\|") or "—"


def _relative_markdown_link(notebook: Path, target: Path, label: str) -> str:
    relative = Path(os.path.relpath(target, start=notebook.parent)).as_posix()
    return f"[{label}]({relative})"


def _parent_label(parent: Mapping[str, Any]) -> str:
    if parent.get("variant_id"):
        return str(parent["variant_id"])
    if parent.get("run_id"):
        return str(parent["run_id"])
    digest = str(parent.get("digest", ""))
    if digest:
        return digest.split(":", 1)[-1][:12]
    return str(parent.get("reference", "unknown"))


def _diff_summary(diff: Sequence[Mapping[str, Any]]) -> str:
    paths = [str(item.get("path", "")) for item in diff if item.get("path")]
    if not paths:
        return "No effective configuration delta"
    preview = paths[:4]
    suffix = f" (+{len(paths) - len(preview)} more)" if len(paths) > len(preview) else ""
    return ", ".join(f"`{path}`" for path in preview) + suffix


def sync_experiment_notebook(
    task_root: str | Path,
    notebook: str | Path,
    *,
    variant_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Refresh the delimited machine-owned variant table in a dated notebook."""
    task = Path(task_root).expanduser().resolve()
    notebook_path = _resolve_notebook_path(task, notebook)
    notebook_relative = str(notebook_path.relative_to(task))
    selected_ids = set(variant_ids or ())
    records: list[dict[str, Any]] = []
    for record_path in sorted((task / "variants").glob("*/variant.json")):
        record = load_variant(record_path)
        configured_notebook = _mapping(
            record.get("notebook", {}), field="variant.notebook"
        ).get("path")
        if selected_ids:
            if record["variant_id"] not in selected_ids:
                continue
        elif configured_notebook != notebook_relative:
            continue
        records.append(record)
    missing_ids = selected_ids - {str(record["variant_id"]) for record in records}
    if missing_ids:
        raise FileNotFoundError(
            f"Variant records not found for notebook sync: {', '.join(sorted(missing_ids))}"
        )

    rows = [
        "| Variant | Parent | Scientific Delta | Hypothesis | Validation | Lifecycle | Authoritative Records |",
        "|---|---|---|---|---|---|---|",
    ]
    for record in sorted(records, key=lambda value: str(value.get("created_at", ""))):
        variant_id = str(record["variant_id"])
        snapshot = variant_status(task, variant_id, verify_fingerprints=False)
        variant_root = task / "variants" / variant_id
        links = [
            _relative_markdown_link(notebook_path, variant_root / "variant.json", "variant"),
            _relative_markdown_link(notebook_path, variant_root / "readiness.json", "readiness"),
        ]
        registry = snapshot.get("run_registry")
        if registry:
            links.append(
                _relative_markdown_link(notebook_path, Path(str(registry)), "registry")
            )
        for index, assessment in enumerate(snapshot.get("assessments", []), start=1):
            links.append(
                _relative_markdown_link(
                    notebook_path,
                    task / str(assessment),
                    "assessment" if index == 1 else f"assessment {index}",
                )
            )
        notebook_metadata = _mapping(record.get("notebook", {}), field="variant.notebook")
        preflight = _mapping(record.get("preflight", {}), field="variant.preflight")
        validation_label = str(
            preflight.get("status")
            or record.get("fastpath", {}).get("classification", "ready")
        )
        rows.append(
            "| "
            + " | ".join(
                (
                    f"`{_markdown_cell(variant_id)}`",
                    f"`{_markdown_cell(_parent_label(record['parent']))}`",
                    _markdown_cell(
                        notebook_metadata.get("scientific_delta")
                        or _diff_summary(record.get("normalized_diff", []))
                    ),
                    _markdown_cell(notebook_metadata.get("hypothesis") or "—"),
                    f"`{_markdown_cell(validation_label)}`",
                    f"`{_markdown_cell(snapshot['status'])}`",
                    " · ".join(links),
                )
            )
            + " |"
        )
    if len(rows) == 2:
        rows.append("| — | — | — | — | — | — | No variants prepared yet |")
    generated = "\n".join(rows)
    text_value = notebook_path.read_text(encoding="utf-8")
    if NOTEBOOK_VARIANTS_START in text_value or NOTEBOOK_VARIANTS_END in text_value:
        if text_value.count(NOTEBOOK_VARIANTS_START) != 1 or text_value.count(NOTEBOOK_VARIANTS_END) != 1:
            raise ValueError(f"Malformed generated variant markers in {notebook_path}")
        before, remainder = text_value.split(NOTEBOOK_VARIANTS_START, 1)
        _, after = remainder.split(NOTEBOOK_VARIANTS_END, 1)
        updated = (
            before.rstrip()
            + "\n"
            + NOTEBOOK_VARIANTS_START
            + "\n"
            + generated
            + "\n"
            + NOTEBOOK_VARIANTS_END
            + after
        )
    else:
        updated = (
            text_value.rstrip()
            + "\n\n## Variant Lifecycle (Generated)\n\n"
            + NOTEBOOK_VARIANTS_START
            + "\n"
            + generated
            + "\n"
            + NOTEBOOK_VARIANTS_END
            + "\n"
        )
    temporary = notebook_path.with_suffix(notebook_path.suffix + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(notebook_path)
    return {
        "status": "synced",
        "notebook": notebook_relative,
        "variant_count": len(records),
        "variant_ids": [str(record["variant_id"]) for record in records],
    }


def prepare_variant(
    *,
    task_root: str | Path,
    framework_root: str | Path,
    parent: str | None = None,
    regime: str | None = None,
    overrides: Sequence[str] = (),
    delta_file: str | Path | None = None,
    resources: Sequence[str] = (),
    sweep_overrides: Sequence[str] = (),
    label: str = "variant",
    workspace_descriptor: str | Path | None = None,
    notebook: str | Path | None = None,
    hypothesis: str | None = None,
    scientific_delta: str | None = None,
) -> dict[str, Any]:
    """Prepare one immutable dev variant with mechanical execution checks only."""
    started = datetime.now(timezone.utc)
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    validate_task_framework_separation(
        task_root=task, framework_root=framework
    )
    manifest = load_task_manifest(task / "task.yaml")
    validation = validate_dev_task_capsule(task)
    parent_config, concrete_parent, regime_id = resolve_parent(
        task_root=task, parent=parent, regime=regime
    )
    parent_config = _normalize_portable_interpolations(parent_config)
    if len(manifest.hydra_choices) == 1:
        parent_config = copy.deepcopy(parent_config)
        parent_config.setdefault("experiment_choice", manifest.hydra_choices[0])
    requested_overrides = _parse_assignments(overrides, field="override")
    resource_request = _parse_assignments(resources, field="resource")
    requested_sweep_overrides = [str(value) for value in sweep_overrides]
    for override in requested_sweep_overrides:
        if (
            not override
            or "=" not in override
            or "\n" in override
            or "\x00" in override
            or override.startswith("-")
        ):
            raise ValueError(
                "sweep_override must be one non-flag Hydra override argv item"
            )
    requested_delta = None
    if delta_file is not None:
        delta_path = _resolve_reference_path(task, str(delta_file))
        requested_delta = load_delta(delta_path)
        resolved_config = apply_delta(parent_config, requested_delta["operations"])
    else:
        resolved_config = copy.deepcopy(parent_config)
    for key, value in requested_overrides.items():
        _set_path(resolved_config, key, value)
    config_diff = normalized_diff(parent_config, resolved_config)
    diff = [*config_diff, *_resource_diff(resource_request)]
    classification = classify_fastpath(diff)
    preflight = (
        preflight_variant(
            parent_config=parent_config,
            resolved_config=resolved_config,
            task_root=task,
        )
        if classification == "full_preflight"
        else {
            "status": "reused",
            "runner_validation": "reused",
            "compatibility": None,
            "blockers": [],
            "warnings": [],
        }
    )
    if preflight["status"] in {"failed", "blocked"}:
        return {
            "schema_version": 1,
            "status": f"preflight_{preflight['status']}",
            "task_id": manifest.task_id,
            "parent": concrete_parent,
            "regime_id": regime_id,
            "requested_delta": requested_delta,
            "requested_overrides": requested_overrides,
            "requested_sweep_overrides": requested_sweep_overrides,
            "resource_request": resource_request,
            "diff": diff,
            "fastpath": classification,
            "preflight": preflight,
            "mutated": False,
        }
    notebook_path = _resolve_notebook_path(task, notebook) if notebook is not None else None
    notebook_metadata = (
        {
            "path": str(notebook_path.relative_to(task)),
            "hypothesis": (hypothesis or "").strip() or None,
            "scientific_delta": (scientific_delta or "").strip() or None,
        }
        if notebook_path is not None
        else {}
    )
    config_digest = _canonical_digest(resolved_config)
    assets = _asset_fingerprints(resolved_config, task_root=task)
    unavailable_assets = [record["logical_reference"] for record in assets if not record.get("digest")]
    if unavailable_assets:
        return {
            "schema_version": 1,
            "status": "preflight_failed",
            "task_id": manifest.task_id,
            "parent": concrete_parent,
            "regime_id": regime_id,
            "requested_delta": requested_delta,
            "requested_overrides": requested_overrides,
            "resource_request": resource_request,
            "fastpath": classification,
            "preflight": preflight,
            "notebook": notebook_metadata or None,
            "missing_prerequisites": sorted(
                f"asset_unavailable:{value}" for value in unavailable_assets
            ),
            "mutated": False,
        }
    # A dev variant deliberately does not inspect, verify, or bind a private
    # workspace.  Deployment resolves an execution environment only when the
    # user actually asks to launch it.
    workspace = {
        "workspace_id": f"{manifest.task_id.rsplit('.', 1)[-1]}-dev",
        "environment_id": None,
        "task_root": str(task),
        "environment_root": None,
        "output_root": str(task / "runs"),
        "framework_root": str(framework),
        "execution_location": "local",
        "requested_execution_location": "local",
        "transport_ready": False,
        "descriptor": None,
        "verification": {
            "verified": False,
            "reasons": ["not_required_for_dev"],
        },
    }
    variant_status_name = "ready"
    framework_lock_path = task / "framework.lock.json"
    current_framework_lock = (
        digest_path(framework_lock_path) if framework_lock_path.is_file() else None
    )
    variant_id = _make_variant_id(label, config_digest)
    variants_root = task / "variants"
    variants_root.mkdir(exist_ok=True)
    variant_root = variants_root / variant_id
    variant_root.mkdir(parents=False, exist_ok=False)
    try:
        resolved_path = variant_root / "resolved_runner.yaml"
        resolved_path.write_text(
            yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8"
        )
        launcher_source = (
            framework
            / "biomarl"
            / "conf"
            / "hydra"
            / "launcher"
            / "submitit_biomarl.yaml"
        )
        launcher_target = variant_root / "hydra" / "launcher" / "submitit_biomarl.yaml"
        if launcher_source.is_file():
            import shutil

            launcher_target.parent.mkdir(parents=True)
            shutil.copy2(launcher_source, launcher_target)
        fingerprints = {
            "task": plan_execution_bundle(
                task_root=task, strict_inputs=False
            )["bundle_digest"],
            "runtime_source": runtime_source_digest(task),
            "config": config_digest,
            "assets": _canonical_digest(assets),
            "framework": runtime_source_digest(framework),
            "framework_lock": current_framework_lock,
            "environment": workspace["environment_id"],
        }
        execution_inputs = [
            {"path": str(resolved_path.relative_to(task)), "reason": "variant.resolved_config"}
        ]
        if launcher_target.is_file():
            execution_inputs.append(
                {
                    "path": str(launcher_target.relative_to(task)),
                    "reason": "variant.hydra_launcher_config",
                }
            )
        for record in assets:
            asset_path = Path(str(record["path"]))
            if task in asset_path.parents:
                execution_inputs.append(
                    {
                        "path": str(asset_path.relative_to(task)),
                        "reason": f"variant.asset:{record['logical_reference']}",
                    }
                )
        hydra_overrides = [
            "hydra/launcher=submitit_biomarl",
            *_resource_overrides(resource_request),
            *requested_sweep_overrides,
        ]
        registry_path = variant_root / "run_registry.json"
        record: dict[str, Any] = {
            "schema_version": VARIANT_SCHEMA_VERSION,
            "workflow_level": "dev",
            "rerun_guarantee": "none",
            "scientific_review": {"status": "not_requested"},
            "variant_id": variant_id,
            "task_id": manifest.task_id,
            "regime_id": regime_id,
            "parent": concrete_parent,
            "framework_source": {"mode": "current_at_prepare"},
            "requested_delta": requested_delta,
            "requested_overrides": requested_overrides,
            "requested_sweep_overrides": requested_sweep_overrides,
            "resolved_config": resolved_config,
            "normalized_diff": diff,
            "fingerprints": fingerprints,
            "fastpath": {
                "classification": classification,
                "reused": (
                    ["current_sources", "resolved_config", "assets"]
                    if classification == "training_hyperparameter_only"
                    else ["current_sources", "resolved_config", "assets", "applicable_validation"]
                    if classification == "resource_seed_only"
                    else ["current_sources", "content_addressed_inputs"]
                ),
                "recomputed": ["resolved_config", "normalized_diff", "fingerprints", "dev_capsule"],
            },
            "execution_inputs": execution_inputs,
            "resource_request": resource_request,
            "preflight": preflight,
            "notebook": notebook_metadata,
            "budget": resolved_config.get("run", {}).get("steps")
            if isinstance(resolved_config.get("run"), Mapping)
            else None,
            "expected_run_count": int(resource_request.get("expected_run_count", 1)),
            "launch_hydra_overrides": hydra_overrides,
            "launch": {
                "request": None,
                "registry": str(registry_path.relative_to(task)),
                "command": f"biomarl-experiment deploy-hpc --variant {variant_id}",
                "finalize_command": (
                    f"biomarl-experiment launch --variant {variant_id} --finalize"
                ),
                "transport_ready": False,
            },
            "status": variant_status_name,
            "events": [],
            "validation": validation,
            "created_at": started.isoformat(),
        }
        bundle = plan_execution_bundle(
            task_root=task, variant=record, strict_inputs=False
        )
        record["execution_bundle"] = bundle
        capsule_path = variant_root / "capsule.json"
        config_file_digest = digest_path(resolved_path)
        capsule_manifest = {
            **bundle,
            "kind": "biomarl-execution-capsule",
            "config": {
                "path": str(resolved_path.relative_to(task)),
                "digest": config_file_digest,
            },
            "framework": {
                "runtime_source_digest": fingerprints["framework"],
                "lock_digest": fingerprints["framework_lock"],
            },
            "environment": {
                "id": workspace["environment_id"],
                "runtime_source_digest": fingerprints["runtime_source"],
                "guarantee": "none",
            },
            "provenance": {
                "task_id": manifest.task_id,
                "variant_id": variant_id,
                "parent": concrete_parent,
            },
        }
        _atomic_json(capsule_path, capsule_manifest)
        capsule_manifest_digest = digest_path(capsule_path)
        record["execution_capsule"] = {
            "manifest": str(capsule_path.relative_to(task)),
            "manifest_digest": capsule_manifest_digest,
            "bundle_digest": bundle["bundle_digest"],
            "config_digest": config_file_digest,
            "environment_id": workspace["environment_id"],
        }
        record["metrics"] = {
            "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
            "workspace_created": False,
            "environment_created": False,
            "source_mutations": False,
            "cache": {
                "workspace": "not-required",
                "environment": "not-required",
                "assets": "hit" if assets else "not-applicable",
            },
            "bundle_file_count": bundle["file_count"],
            "bundle_bytes": bundle["total_bytes"],
            "bundle_bytes_hashed": bundle["total_bytes"],
            "bytes_transferred": 0,
            "external_approvals": 0,
        }
        _atomic_json(variant_root / "variant.json", record)
        review = {
            "status": variant_status_name,
            "variant_id": variant_id,
            "parent": concrete_parent,
            "diff": diff,
            "fastpath": classification,
            "reused": record["fastpath"]["reused"],
            "recomputed": record["fastpath"]["recomputed"],
            "bundle": {
                "file_count": bundle["file_count"],
                "total_bytes": bundle["total_bytes"],
                "digest": bundle["bundle_digest"],
            },
            "workflow_level": "dev",
            "rerun_guarantee": "none",
            "scientific_review": "not_requested",
            "launch_command": record["launch"]["command"],
            "next_command": (
                f"biomarl-experiment --task-root {task} deploy-hpc "
                f"--variant {variant_id} --framework-root {framework}"
            ),
            "elapsed_seconds": (datetime.now(timezone.utc) - started).total_seconds(),
            "metrics": record["metrics"],
            "preflight": preflight,
            "notebook": notebook_metadata or None,
        }
        _atomic_json(variant_root / "readiness.json", review)
        if notebook_path is not None:
            sync_experiment_notebook(task, notebook_path)
        return review
    except Exception:
        import shutil

        shutil.rmtree(variant_root, ignore_errors=True)
        raise


def _verify_dev_variant(
    *,
    task: Path,
    record: Mapping[str, Any],
    framework_root: str | Path | None,
) -> dict[str, Any]:
    reviewed = _mapping(record["fingerprints"], field="fingerprints")
    errors: list[str] = []

    def task_file(relative_value: Any, *, field: str) -> Path:
        relative = Path(str(relative_value or ""))
        if not str(relative_value or "").strip() or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{field} must be a path relative to the task root")
        resolved = (task / relative).resolve()
        if resolved != task and task not in resolved.parents:
            raise ValueError(f"{field} escapes the task root")
        return resolved

    try:
        capsule_record = _mapping(
            record.get("execution_capsule"), field="variant.execution_capsule"
        )
        manifest_path = task_file(
            capsule_record.get("manifest"), field="variant.execution_capsule.manifest"
        )
        if digest_path(manifest_path) != capsule_record.get("manifest_digest"):
            raise ValueError("Dev capsule manifest digest changed")
        manifest = _read_document(manifest_path)
        inventory = manifest.get("inventory")
        if not isinstance(inventory, list) or not inventory:
            raise ValueError("Dev capsule inventory must be a non-empty list")
        aggregate = hashlib.sha256()
        observed: dict[str, str] = {}
        for index, raw_item in enumerate(inventory):
            item = _mapping(raw_item, field=f"execution_capsule.inventory.{index}")
            relative = str(item.get("path", ""))
            path = task_file(relative, field=f"execution_capsule.inventory.{index}.path")
            actual = digest_path(path)
            if actual != item.get("digest"):
                raise ValueError(f"Dev capsule input digest changed for {relative}")
            observed[relative] = actual
            aggregate.update(relative.encode("utf-8"))
            aggregate.update(b"\0")
            aggregate.update(actual.encode("ascii"))
            aggregate.update(b"\n")
        if f"sha256:{aggregate.hexdigest()}" != capsule_record.get("bundle_digest"):
            raise ValueError("Dev capsule bundle digest changed")
        config = _mapping(manifest.get("config"), field="execution_capsule.config")
        if observed.get(str(config.get("path", ""))) != capsule_record.get("config_digest"):
            raise ValueError("Dev capsule resolved config digest changed")
    except Exception as exc:
        errors.append(str(exc))

    current: dict[str, Any] = {
        "task": plan_execution_bundle(
            task_root=task, strict_inputs=False
        )["bundle_digest"],
        "runtime_source": runtime_source_digest(task),
        "config": _canonical_digest(record["resolved_config"]),
        "assets": _canonical_digest(
            _asset_fingerprints(
                _mapping(record["resolved_config"], field="resolved_config"),
                task_root=task,
            )
        ),
    }
    selected_framework_root = (
        Path(framework_root).expanduser().resolve()
        if framework_root is not None
        else None
    )
    if selected_framework_root is None:
        descriptor_path = task / ".biomarl-workspace" / "workspace.json"
        if descriptor_path.is_file():
            selected_framework_root = load_workspace_descriptor(
                descriptor_path
            ).framework_root
    if selected_framework_root is not None:
        current["framework"] = runtime_source_digest(
            selected_framework_root
        )
    stale = {
        key: {"reviewed": reviewed.get(key), "current": value}
        for key, value in current.items()
        if reviewed.get(key) != value
    }
    return {
        "variant_id": record["variant_id"],
        "workflow_level": "dev",
        "rerun_guarantee": "none",
        "status": "stale" if stale or errors else "ready",
        "stale_fingerprints": stale,
        "validation_errors": errors,
        "unchecked_fingerprints": [] if selected_framework_root is not None else ["framework"],
    }


def verify_variant(
    task_root: str | Path,
    variant: str | Path,
    *,
    framework_root: str | Path | None = None,
) -> dict[str, Any]:
    task = Path(task_root).expanduser().resolve()
    path = Path(variant)
    if not path.is_absolute():
        path = task / "variants" / str(variant) / "variant.json"
    record = load_variant(path)
    if record.get("workflow_level") == "dev":
        return _verify_dev_variant(
            task=task,
            record=record,
            framework_root=framework_root,
        )
    reviewed = _mapping(record["fingerprints"], field="fingerprints")
    errors: list[str] = []

    def task_file(relative_value: Any, *, field: str) -> Path:
        relative = Path(str(relative_value or ""))
        if not str(relative_value or "").strip() or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{field} must be a path relative to the task root")
        resolved = (task / relative).resolve()
        if resolved != task and task not in resolved.parents:
            raise ValueError(f"{field} escapes the task root")
        return resolved

    try:
        capsule_record = _mapping(
            record.get("execution_capsule"), field="variant.execution_capsule"
        )
        manifest_path = task_file(
            capsule_record.get("manifest"), field="variant.execution_capsule.manifest"
        )
        observed_manifest_digest = digest_path(manifest_path)
        if observed_manifest_digest != capsule_record.get("manifest_digest"):
            raise ValueError(
                "Execution capsule manifest digest changed after variant review: "
                f"expected {capsule_record.get('manifest_digest')}, "
                f"observed {observed_manifest_digest}"
            )
        capsule_manifest = _read_document(manifest_path)
        if int(capsule_manifest.get("schema_version", 0)) != 1:
            raise ValueError("Execution capsule manifest must use schema_version 1")
        inventory = capsule_manifest.get("inventory")
        if not isinstance(inventory, list) or not inventory:
            raise ValueError("Execution capsule inventory must be a non-empty list")
        aggregate = hashlib.sha256()
        observed_inventory: dict[str, str] = {}
        for index, raw_item in enumerate(inventory):
            item = _mapping(raw_item, field=f"execution_capsule.inventory.{index}")
            relative = str(item.get("path", ""))
            if relative in observed_inventory:
                raise ValueError(f"Duplicate execution capsule inventory path: {relative}")
            input_path = task_file(
                relative, field=f"execution_capsule.inventory.{index}.path"
            )
            observed_digest = digest_path(input_path)
            expected_digest = str(item.get("digest", ""))
            if observed_digest != expected_digest:
                raise ValueError(
                    f"Execution capsule input digest changed for {relative}: "
                    f"expected {expected_digest}, observed {observed_digest}"
                )
            observed_inventory[relative] = observed_digest
            aggregate.update(relative.encode("utf-8"))
            aggregate.update(b"\0")
            aggregate.update(observed_digest.encode("ascii"))
            aggregate.update(b"\n")
        observed_bundle_digest = f"sha256:{aggregate.hexdigest()}"
        expected_bundle_digest = str(capsule_record.get("bundle_digest", ""))
        if observed_bundle_digest != expected_bundle_digest:
            raise ValueError(
                "Execution capsule bundle digest changed after variant review: "
                f"expected {expected_bundle_digest}, observed {observed_bundle_digest}"
            )
        if capsule_manifest.get("bundle_digest") != expected_bundle_digest:
            raise ValueError("Execution capsule record and manifest disagree on bundle digest")
        manifest_config = _mapping(
            capsule_manifest.get("config"), field="execution_capsule.config"
        )
        config_relative = str(manifest_config.get("path", ""))
        observed_config_digest = observed_inventory.get(config_relative)
        expected_config_digest = str(capsule_record.get("config_digest", ""))
        if observed_config_digest != expected_config_digest:
            raise ValueError("Execution capsule config is absent or has an unexpected digest")
        if manifest_config.get("digest") != expected_config_digest:
            raise ValueError("Execution capsule record and manifest disagree on config digest")
        manifest_environment = _mapping(
            capsule_manifest.get("environment"), field="execution_capsule.environment"
        )
        if manifest_environment.get("id") != capsule_record.get("environment_id"):
            raise ValueError("Execution capsule record and manifest disagree on environment identity")

        launch = _mapping(record.get("launch"), field="variant.launch")
        request_path = task_file(launch.get("request"), field="variant.launch.request")
        request = _read_document(request_path)
        entries = request.get("entries")
        if not isinstance(entries, list):
            raise ValueError("Launch request entries must be a list")
        matching = [
            _mapping(item, field="launch_request.entry")
            for item in entries
            if isinstance(item, Mapping) and item.get("variant_id") == record["variant_id"]
        ]
        if len(matching) != 1:
            raise ValueError("Launch request must contain exactly one entry for the reviewed variant")
        requested_capsule = _mapping(
            matching[0].get("capsule"), field="launch_request.entry.capsule"
        )
        expected_request_fields = {
            "manifest": ("manifest_path", str(capsule_record.get("manifest", ""))),
            "manifest digest": (
                "manifest_digest",
                str(capsule_record.get("manifest_digest", "")),
            ),
            "config": ("config_path", config_relative),
            "config digest": ("config_digest", expected_config_digest),
            "environment": (
                "environment_id",
                str(capsule_record.get("environment_id", "")),
            ),
        }
        for label, (field_name, expected_value) in expected_request_fields.items():
            if str(requested_capsule.get(field_name, "")) != expected_value:
                raise ValueError(f"Launch request changed the reviewed capsule {label}")
        requested_hydra_overrides = matching[0].get("hydra_overrides")
        if requested_hydra_overrides != record.get("launch_hydra_overrides"):
            raise ValueError("Launch request changed the reviewed Hydra override argv")
    except Exception as exc:
        errors.append(str(exc))
    try:
        task_fingerprint = task_input_fingerprint(task)
    except Exception as exc:
        task_fingerprint = None
        errors.append(str(exc))
    try:
        asset_fingerprint = _canonical_digest(
            _asset_fingerprints(
                _mapping(record["resolved_config"], field="resolved_config"), task_root=task
            )
        )
    except Exception as exc:
        asset_fingerprint = None
        errors.append(str(exc))
    framework_review = record.get("framework_review")
    inherited_framework = bool(
        isinstance(framework_review, Mapping)
        and framework_review.get("mode") == "inherited_parent"
    )
    if inherited_framework:
        try:
            parent_record = _mapping(record.get("parent"), field="variant.parent")
            if parent_record.get("type") != "variant":
                raise ValueError("Inherited framework review requires a variant parent")
            parent_path = Path(str(parent_record.get("reference", ""))).expanduser().resolve()
            parent_digest = digest_path(parent_path)
            if parent_digest != framework_review.get("parent_record_digest"):
                raise ValueError("Parent variant record changed after framework review inheritance")
            parent_variant = load_variant(parent_path)
            parent_reviewed = _mapping(
                parent_variant.get("fingerprints"), field="parent.fingerprints"
            )
            if parent_reviewed.get("framework") != reviewed.get("framework"):
                raise ValueError("Parent and child framework fingerprints disagree")
            framework_fingerprint = reviewed.get("framework")
        except Exception as exc:
            framework_fingerprint = None
            errors.append(str(exc))
    else:
        reviewed_framework_root = (
            Path(framework_root).expanduser().resolve()
            if framework_root is not None
            else load_workspace_descriptor(
                task / ".biomarl-workspace/workspace.json"
            ).framework_root
        )
        framework_fingerprint = runtime_source_digest(reviewed_framework_root)
    current = {
        "task": task_fingerprint,
        "runtime_source": runtime_source_digest(task),
        "config": _canonical_digest(record["resolved_config"]),
        "assets": asset_fingerprint,
        "framework": framework_fingerprint,
        "framework_lock": digest_path(task / "framework.lock.json"),
        "environment": reviewed.get("environment"),
    }
    stale = {key: {"reviewed": reviewed.get(key), "current": value} for key, value in current.items() if reviewed.get(key) != value}
    verified_status = (
        "stale" if stale or errors else str(record.get("status", "ready"))
    )
    return {
        "variant_id": record["variant_id"],
        "status": verified_status,
        "stale_fingerprints": stale,
        "validation_errors": errors,
    }


def variant_status(
    task_root: str | Path,
    variant_id: str,
    *,
    verify_fingerprints: bool = True,
) -> dict[str, Any]:
    task = Path(task_root).expanduser().resolve()
    validate_identifier(variant_id, field="variant_id")
    record_path = task / "variants" / variant_id / "variant.json"
    record = load_variant(record_path)
    launch = _mapping(record.get("launch", {}), field="variant.launch")
    events_path = record_path.parent / "events.jsonl"
    events = (
        [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line]
        if events_path.is_file()
        else []
    )
    event_registry = next(
        (
            str(event["registry"])
            for event in reversed(events)
            if isinstance(event.get("registry"), str) and str(event["registry"]).strip()
        ),
        None,
    )
    registry_path = task / str(event_registry or launch.get("registry", ""))
    registry = _read_document(registry_path) if registry_path.is_file() else None
    registry_entries = (
        registry.get("entries", []) if isinstance(registry, Mapping) else []
    )
    runs = [
        item
        for item in registry_entries
        if isinstance(item, Mapping)
        and (
            str(item.get("variant_id", "")).strip() == variant_id
            or (
                not str(item.get("variant_id", "")).strip()
                and str(item.get("config_id", "")).strip() == variant_id
            )
        )
    ]
    statuses = [
        str(item["status"])
        for item in runs
        if isinstance(item.get("status"), str)
        and str(item["status"]).strip()
        and str(item["status"]).strip() != "unknown"
    ]
    assessments = {
        str(path.relative_to(task))
        for path in (task / "assessments").glob(f"*{variant_id}*")
    } if (task / "assessments").is_dir() else set()
    for event in events:
        assessment = event.get("assessment")
        if not isinstance(assessment, str) or not assessment.strip():
            continue
        path = Path(assessment)
        path = path if path.is_absolute() else task / path
        try:
            relative = path.resolve().relative_to(task)
        except ValueError:
            continue
        if path.is_file():
            assessments.add(str(relative))
    event_status = next(
        (str(event["status"]) for event in reversed(events) if event.get("status")),
        None,
    )
    executed_request = next(
        (
            str(event["batch_request"])
            for event in reversed(events)
            if isinstance(event.get("batch_request"), str)
            and str(event["batch_request"]).strip()
        ),
        None,
    )
    return {
        "variant_id": variant_id,
        "status": (
            statuses[0]
            if len(set(statuses)) == 1 and statuses
            else event_status or record.get("status", "ready")
        ),
        "variant_record": str(record_path),
        "launch_request": str(task / str(launch.get("request", ""))),
        "executed_launch_request": (
            str(task / executed_request) if executed_request else None
        ),
        "run_registry": str(registry_path) if registry_path.is_file() else None,
        "runs": runs,
        "assessments": sorted(assessments),
        "events": events,
        "fingerprints": verify_variant(task, variant_id) if verify_fingerprints else None,
    }


def link_variant_assessment(
    task_root: str | Path,
    variant_id: str,
    assessment: str | Path,
) -> dict[str, Any]:
    """Link an existing task-owned assessment to an immutable variant."""
    task = Path(task_root).expanduser().resolve()
    validate_identifier(variant_id, field="variant_id")
    record_path = task / "variants" / variant_id / "variant.json"
    record = load_variant(record_path)
    assessment_path = Path(assessment).expanduser()
    if not assessment_path.is_absolute():
        assessment_path = task / assessment_path
    assessment_path = assessment_path.resolve()
    try:
        relative = assessment_path.relative_to(task)
    except ValueError as exc:
        raise ValueError("Assessment must be inside the task root") from exc
    if not assessment_path.is_file():
        raise FileNotFoundError(f"Assessment not found: {assessment_path}")
    event = {
        "at": datetime.now(timezone.utc).isoformat(),
        "event": "assessment_linked",
        "variant_id": variant_id,
        "assessment": str(relative),
        "assessment_digest": digest_path(assessment_path),
    }
    with (record_path.parent / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
    notebook = _mapping(record.get("notebook", {}), field="variant.notebook").get("path")
    if notebook:
        sync_experiment_notebook(task, str(notebook))
    return event


def canonicalize_variant(
    task_root: str | Path,
    variant_id: str,
    *,
    framework_root: str | Path,
    artifact_store: str | Path | None = None,
    environment_root: str | Path | None = None,
    target_id: str | None = None,
) -> dict[str, Any]:
    """Attach a verified canonical target to an unchanged dev variant."""
    from biomarl.canonical import canonicalize_variant as capture

    task = Path(task_root).expanduser().resolve()
    resolved_id = validate_identifier(variant_id, field="variant_id")
    verification = verify_variant(
        task,
        resolved_id,
        framework_root=framework_root,
    )
    if verification["status"] != "ready":
        raise ValueError(
            f"Dev variant cannot be canonicalized: {verification['stale_fingerprints']} "
            f"{verification['validation_errors']}"
        )
    record = load_variant(task / "variants" / resolved_id / "variant.json")
    return capture(
        task_root=task,
        framework_root=framework_root,
        variant_record=record,
        artifact_store=artifact_store,
        environment_root=environment_root,
        target_id=target_id,
    )


def launch_variant(
    task_root: str | Path,
    variant_id: str,
    *,
    execute: bool,
    local_config: str | Path | None = None,
    framework_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify reviewed inputs and return literal approval-safe transport commands."""
    if execute:
        raise ValueError(
            "Embedded launch execution is disabled. Run the emitted literal ssh/scp "
            "commands as top-level operations, then use `launch --finalize`."
        )
    task = Path(task_root).expanduser().resolve()
    verification = verify_variant(task, variant_id, framework_root=framework_root)
    if verification["status"] != "ready":
        if verification["status"] == "hpc_provisioning_required":
            raise ValueError(
                "Variant is scientifically ready but not bound to a verified HPC "
                "workspace; run `biomarl-experiment deploy-hpc` first"
            )
        raise ValueError(
            "Variant is not transport-ready and cannot launch: "
            f"status={verification['status']}, "
            f"stale={verification['stale_fingerprints']}"
        )
    record_path = task / "variants" / variant_id / "variant.json"
    record = load_variant(record_path)
    if record.get("workflow_level") == "dev":
        raise ValueError(
            "Dev variants use one-shot deployment; run `biomarl-experiment deploy-hpc` "
            "to build the capsule, plan four transport operations, and submit."
        )
    launch = _mapping(record["launch"], field="variant.launch")
    request_path = task / str(launch["request"])
    registry_path = task / str(launch["registry"])
    # The reviewed framework root identifies the scientific runtime only.  The
    # operational launch controller comes from the currently running BioMARL
    # installation and is embedded into the transport payload below.
    build_request_transport_plan = importlib.import_module(
        "biomarl.hpc_launch_batch"
    ).build_request_transport_plan

    transport_plan = build_request_transport_plan(
        request_path=request_path,
        registry_path=registry_path,
        local_config_path=(
            Path(local_config).expanduser().resolve() if local_config else None
        ),
    )
    commands = list(transport_plan["commands"])
    return {
        "variant_id": variant_id,
        "status": "transport_planned",
        "request": str(request_path),
        "registry": str(registry_path),
        "commands": commands,
        "commands_executed": 0,
        "mutated_external_state": False,
    }


def _source_variant_artifact_digests(task: Path, record: Mapping[str, Any]) -> dict[str, str]:
    variant_id = str(record["variant_id"])
    root = task / "variants" / variant_id
    paths = [root / "variant.json", root / "resolved_runner.yaml"]
    capsule = record.get("execution_capsule")
    if isinstance(capsule, Mapping) and capsule.get("manifest"):
        paths.append(task / str(capsule["manifest"]))
    launch = record.get("launch")
    if isinstance(launch, Mapping) and launch.get("request"):
        paths.append(task / str(launch["request"]))
    return {str(path.relative_to(task)): digest_path(path) for path in paths if path.is_file()}


def _hpc_deployment_settings(
    *,
    task: Path,
    source: Mapping[str, Any],
    local_config: Path,
) -> dict[str, Any]:
    config = load_local_config(local_config)
    hpc = _mapping(config.get("hpc"), field="hpc")

    def required_text(key: str) -> str:
        value = str(hpc.get(key, "")).strip()
        if not value:
            raise ValueError(f"HPC deployment requires hpc.{key}")
        return value

    def roots(key: str) -> list[str]:
        value = hpc.get(key)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
            raise ValueError(f"HPC deployment requires non-empty hpc.{key}")
        result = [str(item).strip() for item in value]
        if any(not item or not Path(item).is_absolute() for item in result):
            raise ValueError(f"hpc.{key} must contain absolute paths")
        return result

    capsule_root = roots("capsule_roots")[0]
    environment_roots = roots("environment_roots")
    output_roots = roots("output_roots")
    environment_store = str(
        hpc.get("environment_store")
        or hpc.get("base_environment_store")
        or environment_roots[-1]
    )
    if not Path(environment_store).is_absolute():
        raise ValueError("HPC environment store must be absolute")
    framework_digest = str(
        _mapping(source.get("fingerprints"), field="variant.fingerprints").get(
            "framework", ""
        )
    )
    if not framework_digest.startswith("sha256:"):
        raise ValueError("Source variant lacks a reviewed framework fingerprint")
    framework_name = f"biomarl-{framework_digest.split(':', 1)[1][:12]}"
    remote_framework_root = f"{capsule_root.rstrip('/')}/frameworks/{framework_name}"
    remote_task_parent = f"{capsule_root.rstrip('/')}/tasks"
    repo_dir = required_text("repo_dir")
    controller_python = str(
        hpc.get("controller_python") or f"{repo_dir.rstrip('/')}/.venv/bin/python"
    )
    remote_workspace_cli = shlex.join(
        [
            "env",
            f"PYTHONPATH={remote_framework_root}",
            controller_python,
            "-m",
            "biomarl.workspace",
        ]
    )
    resources = _mapping(source.get("resource_request", {}), field="resource_request")
    gpu_type = str(resources.get("gpu_type", "cpu")).lower()
    accelerator = str(
        resources.get("accelerator")
        or cuda_extra_for_gpu_type(gpu_type)
        or ("cuda13" if resources.get("device") == "gpu" else "cpu")
    )
    return {
        "host": required_text("ssh_host"),
        "remote_task_parent": remote_task_parent,
        "remote_capsule_root": capsule_root,
        "remote_output_store": output_roots[0],
        "remote_framework_root": remote_framework_root,
        "remote_environment_store": environment_store,
        "remote_base_environment_store": str(
            hpc.get("base_environment_store") or environment_store
        ),
        "remote_workspace_cli": remote_workspace_cli,
        "remote_uv_bin": required_text("uv_bin"),
        "remote_uv_cache_dir": str(
            hpc.get("uv_cache_dir")
            or f"{environment_store.rstrip('/')}/.uv-cache"
        ),
        "accelerator": accelerator,
        "platform_tag": str(hpc.get("platform_tag") or "linux-x86_64"),
        "python_version": str(
            hpc.get("python_version")
            or f"{sys.version_info.major}.{sys.version_info.minor}"
        ),
        "framework_name": framework_name,
    }


def _deploy_hpc_variant_legacy(
    task_root: str | Path,
    variant_id: str,
    *,
    framework_root: str | Path,
    local_config: str | Path = "configs/local_config.yaml",
) -> dict[str, Any]:
    """Plan cold provisioning or bind and plan transport without mutating the source."""
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    config_path = Path(local_config).expanduser().resolve()
    source_path = task / "variants" / variant_id / "variant.json"
    source = load_variant(source_path)
    verification = verify_variant(task, variant_id, framework_root=framework)
    if verification["status"] == "stale":
        raise ValueError(
            f"Source variant is stale and cannot be deployed: {verification['stale_fingerprints']}"
        )
    settings = _hpc_deployment_settings(
        task=task, source=source, local_config=config_path
    )
    identity = _canonical_digest(
        {
            "source_variant": variant_id,
            "framework": source["fingerprints"]["framework"],
            "remote_task_parent": settings["remote_task_parent"],
            "remote_framework_root": settings["remote_framework_root"],
            "accelerator": settings["accelerator"],
        }
    ).split(":", 1)[1][:12]
    deployment_root = task / "variants" / variant_id / "deployments" / f"hpc-{identity}"
    deployment_root.mkdir(parents=True, exist_ok=True)
    record_path = deployment_root / "provisioning.json"
    source_digests = _source_variant_artifact_digests(task, source)
    existing = _read_document(record_path) if record_path.is_file() else {}
    recorded_digests = existing.get("source_artifact_digests")
    if recorded_digests and recorded_digests != source_digests:
        raise ValueError(
            "Source variant artifacts changed after HPC deployment planning; "
            "prepare a new variant instead of repairing immutable JSON"
        )
    descriptor_path = task / ".biomarl-workspace" / "hpc.json"
    descriptor = None
    if descriptor_path.is_file():
        candidate = load_workspace_descriptor(descriptor_path)
        if (
            candidate.execution_location == "hpc"
            and candidate.launch_ready
            and (not candidate.task_id or candidate.task_id == source["task_id"])
            and str(candidate.framework_root) == settings["remote_framework_root"]
        ):
            descriptor = candidate
    if descriptor is None:
        task_archive = deployment_root / "task-capsule.tar.gz"
        framework_archive = deployment_root / "framework-snapshot.tar.gz"
        export_task_capsule(
            task_root=task,
            archive_path=task_archive,
            variant=source_path,
        )
        export_framework_snapshot(
            framework_root=framework,
            archive_path=framework_archive,
            archive_root_name=settings["framework_name"],
        )
        plan = hpc_provision_plan(
            task_root=task,
            framework_root=framework,
            variant=source_path,
            archive_path=task_archive,
            framework_archive_path=framework_archive,
            host=settings["host"],
            remote_task_parent=settings["remote_task_parent"],
            remote_framework_root=settings["remote_framework_root"],
            remote_environment_store=settings["remote_environment_store"],
            remote_workspace_cli=settings["remote_workspace_cli"],
            accelerator=settings["accelerator"],
            remote_uv_bin=settings["remote_uv_bin"],
            remote_uv_cache_dir=settings["remote_uv_cache_dir"],
            remote_base_environment_store=settings["remote_base_environment_store"],
            local_workspace_descriptor=descriptor_path,
        )
        record = {
            "schema_version": 1,
            "deployment_id": f"hpc-{identity}",
            "status": "hpc_provisioning_required",
            "source_variant_id": variant_id,
            "source_artifact_digests": source_digests,
            "workspace_descriptor": str(descriptor_path.relative_to(task)),
            "settings": settings,
            "commands": plan["commands"],
            "resume_command": (
                f"biomarl-experiment --task-root {task} deploy-hpc "
                f"--variant {variant_id} --framework-root {framework} "
                f"--local-config {config_path}"
            ),
        }
        _atomic_json(record_path, record)
        return {
            **record,
            "provisioning_record": str(record_path),
            "source_variant_unchanged": (
                _source_variant_artifact_digests(task, source) == source_digests
            ),
        }

    bound_variant_id = str(existing.get("bound_variant_id", "")).strip()
    source_launch = _mapping(source.get("launch", {}), field="variant.launch")
    if (
        not bound_variant_id
        and source_launch.get("transport_ready") is True
        and source["fingerprints"].get("environment") == descriptor.environment_id
    ):
        bound_variant_id = variant_id
    if not bound_variant_id:
        resources = dict(
            _mapping(source.get("resource_request", {}), field="resource_request")
        )
        resources.update(
            {
                "remote_task_root": str(descriptor.task_root),
                "remote_framework_root": str(descriptor.framework_root),
                "remote_environment_root": str(descriptor.environment_root),
                "remote_output_root": str(descriptor.output_root),
            }
        )
        notebook = _mapping(source.get("notebook", {}), field="variant.notebook")
        binding = prepare_variant(
            task_root=task,
            framework_root=framework,
            parent=f"variant:{variant_id}",
            resources=[
                f"{key}={json.dumps(value, separators=(',', ':'))}"
                for key, value in sorted(resources.items())
            ],
            sweep_overrides=[str(value) for value in source.get("requested_sweep_overrides", [])],
            label=f"hpc-bind-{str(source['fingerprints']['config']).split(':', 1)[1][:8]}",
            workspace_descriptor=descriptor_path,
            notebook=notebook.get("path"),
            hypothesis=notebook.get("hypothesis"),
            scientific_delta="Execution-location binding only; scientific config unchanged.",
        )
        if binding["status"] != "ready":
            raise ValueError(f"HPC deployment binding did not become ready: {binding}")
        bound_variant_id = str(binding["variant_id"])
    if _source_variant_artifact_digests(task, source) != source_digests:
        raise ValueError("HPC deployment binding mutated the source variant")
    transport = launch_variant(
        task,
        bound_variant_id,
        execute=False,
        local_config=config_path,
        framework_root=framework,
    )
    record = {
        **existing,
        "schema_version": 1,
        "deployment_id": f"hpc-{identity}",
        "status": "transport_planned",
        "source_variant_id": variant_id,
        "bound_variant_id": bound_variant_id,
        "source_artifact_digests": source_digests,
        "workspace_descriptor": str(descriptor_path.relative_to(task)),
        "settings": settings,
        "transport_request": transport["request"],
        "transport_registry": transport["registry"],
        "finalize_command": (
            f"biomarl-experiment --task-root {task} launch "
            f"--variant {bound_variant_id} --finalize"
        ),
    }
    _atomic_json(record_path, record)
    return {
        **record,
        "provisioning_record": str(record_path),
        "commands": transport["commands"],
        "source_variant_unchanged": True,
    }


def deploy_hpc_variant(
    task_root: str | Path,
    variant_id: str,
    *,
    framework_root: str | Path,
    local_config: str | Path = "configs/local_config.yaml",
    plan_transport: bool = True,
) -> dict[str, Any]:
    """Plan one four-operation dev deployment without a binding child variant."""
    task = Path(task_root).expanduser().resolve()
    framework = Path(framework_root).expanduser().resolve()
    config_path = Path(local_config).expanduser().resolve()
    resolved_id = validate_identifier(variant_id, field="variant_id")
    source_path = task / "variants" / resolved_id / "variant.json"
    source = load_variant(source_path)
    if source.get("workflow_level") != "dev":
        return _deploy_hpc_variant_legacy(
            task,
            resolved_id,
            framework_root=framework,
            local_config=config_path,
        )
    verification = verify_variant(task, resolved_id, framework_root=framework)
    if verification["status"] != "ready":
        raise ValueError(
            f"Dev variant is stale and cannot deploy: {verification['stale_fingerprints']}"
        )
    settings = _hpc_deployment_settings(
        task=task,
        source=source,
        local_config=config_path,
    )
    bundle = _mapping(source.get("execution_bundle"), field="execution_bundle")
    bundle_token = str(bundle.get("bundle_digest", "")).split(":", 1)[-1]
    if len(bundle_token) != 64:
        raise ValueError("Dev variant lacks a content-addressed execution bundle")
    manifest = load_task_manifest(task / "task.yaml")
    task_slug = manifest.task_id.rsplit(".", 1)[-1]
    remote_task_parent = (
        f"{settings['remote_capsule_root'].rstrip('/')}/dev/{bundle_token[:20]}"
    )
    remote_task = f"{remote_task_parent}/{task_slug}"
    remote_output = (
        f"{settings['remote_output_store'].rstrip('/')}/dev/"
        f"{task_slug}/{resolved_id}"
    )
    remote_environment_plan = environment_plan(
        task_root=task,
        framework_root=framework,
        accelerator=settings["accelerator"],
        environment_store=settings["remote_environment_store"],
        base_environment_store=settings["remote_base_environment_store"],
        platform_tag=settings["platform_tag"],
        python_version=settings["python_version"],
    )
    remote_environment = str(remote_environment_plan["environment_root"])
    deployment_identity = _canonical_digest(
        {
            "variant": resolved_id,
            "bundle": bundle["bundle_digest"],
            "framework": source["fingerprints"]["framework"],
            "environment": remote_environment_plan["environment_id"],
            "output": remote_output,
        }
    ).split(":", 1)[1][:16]
    deployment_root = (
        task / "variants" / resolved_id / "deployments" / f"hpc-{deployment_identity}"
    )
    deployment_root.mkdir(parents=True, exist_ok=True)
    request_path = deployment_root / "launch_request.json"
    registry_path = deployment_root / "run_registry.json"
    capsule = _mapping(source.get("execution_capsule"), field="execution_capsule")
    capsule_manifest = _read_document(task / str(capsule["manifest"]))
    config = _mapping(capsule_manifest.get("config"), field="capsule.config")
    request = {
        "schema_version": 2,
        "workflow_level": "dev",
        "experiment_slug": task_slug,
        "wave_label": resolved_id,
        "batch_id": f"dev-{deployment_identity}",
        "variant_ids": [resolved_id],
        "workspace": {
            "workspace_id": f"dev-{deployment_identity}",
            "task_root": remote_task,
            "local_task_root": str(task),
            "framework_root": settings["remote_framework_root"],
            "local_framework_root": str(framework),
            "environment_root": remote_environment,
            "environment_id": remote_environment_plan["environment_id"],
            "base_environment_store": settings["remote_base_environment_store"],
            "uv_cache_dir": settings["remote_uv_cache_dir"],
            "accelerator": settings["accelerator"],
            "platform_tag": settings["platform_tag"],
            "python_version": settings["python_version"],
            "output_root": remote_output,
        },
        "entries": [
            {
                "config_id": resolved_id,
                "variant_id": resolved_id,
                "capsule": {
                    "root": remote_task,
                    "manifest_path": str(capsule["manifest"]),
                    "manifest_digest": str(capsule["manifest_digest"]),
                    "config_path": str(config["path"]),
                    "config_digest": str(config["digest"]),
                    "environment_root": remote_environment,
                    "environment_id": remote_environment_plan["environment_id"],
                    "output_root": remote_output,
                },
                "hydra_overrides": list(source.get("launch_hydra_overrides", [])),
                "expected_run_count": int(source.get("expected_run_count", 1)),
                "preferred_gpu_type": str(
                    _mapping(
                        source.get("resource_request", {}), field="resource_request"
                    ).get("gpu_type", "cpu")
                ),
                "allow_queue_if_full": bool(
                    _mapping(
                        source.get("resource_request", {}), field="resource_request"
                    ).get("allow_queue_if_full", True)
                ),
            }
        ],
        "fingerprints": dict(_mapping(source["fingerprints"], field="fingerprints")),
    }
    _atomic_json(request_path, request)
    if plan_transport:
        from biomarl.hpc_launch_batch import build_request_transport_plan

        transport = build_request_transport_plan(
            request_path=request_path,
            registry_path=registry_path,
            local_config_path=config_path,
        )
        commands = list(transport["commands"])
    else:
        commands = []
    record = {
        "schema_version": 2,
        "deployment_id": f"hpc-{deployment_identity}",
        "workflow_level": "dev",
        "status": "transport_planned" if plan_transport else "request_prepared",
        "variant_id": resolved_id,
        "request": str(request_path),
        "registry": str(registry_path),
        "remote": {
            "task_root": remote_task,
            "framework_root": settings["remote_framework_root"],
            "environment_root": remote_environment,
            "output_root": remote_output,
            "accelerator": settings["accelerator"],
        },
        "commands": commands,
        "network_operation_count": len(commands),
        "source_variant_unchanged": True,
        "finalize_command": (
            f"biomarl-experiment --task-root {task} launch "
            f"--variant {resolved_id} --deployment hpc-{deployment_identity} --finalize"
        ),
    }
    _atomic_json(deployment_root / "deployment.json", record)
    return {**record, "deployment_record": str(deployment_root / "deployment.json")}


def deploy_canonical_variant(
    task_root: str | Path,
    *,
    manifest_path: str | Path,
    local_config: str | Path = "configs/local_config.yaml",
    accelerator: str = "cpu",
) -> dict[str, Any]:
    """Plan a canonical launch from retained blobs without current source bytes."""
    task = Path(task_root).expanduser().resolve()
    canonical_path = Path(manifest_path).expanduser().resolve()
    canonical_document = _read_document(canonical_path)
    if canonical_document.get("workflow_level") != "canonical":
        raise ValueError("deploy-canonical requires a canonical manifest")
    variant_id = validate_identifier(
        canonical_document.get("variant_id"), field="variant_id"
    )
    if not (task / "variants" / variant_id).is_dir():
        raise FileNotFoundError(
            f"Canonical variant lifecycle root is missing: {task / 'variants' / variant_id}"
        )
    artifacts = _mapping(canonical_document.get("artifacts"), field="artifacts")
    framework_artifact = _mapping(artifacts.get("framework"), field="framework artifact")
    task_artifact = _mapping(artifacts.get("task"), field="task artifact")
    runtime_artifact = _mapping(
        artifacts.get("runtime_environment"), field="runtime environment artifact"
    )
    base_artifact = _mapping(
        artifacts.get("base_environment"), field="base environment artifact"
    )
    framework_fingerprint = str(
        framework_artifact.get("runtime_source_digest")
        or framework_artifact.get("digest", "")
    )
    requested_accelerator = validate_identifier(accelerator, field="accelerator")
    gpu_type = "cpu" if requested_accelerator == "cpu" else requested_accelerator
    settings = _hpc_deployment_settings(
        task=task,
        source={
            "fingerprints": {"framework": framework_fingerprint},
            "resource_request": {
                "accelerator": requested_accelerator,
                "gpu_type": gpu_type,
                "device": "cpu" if requested_accelerator == "cpu" else "gpu",
            },
        },
        local_config=Path(local_config).expanduser().resolve(),
    )
    task_token = str(task_artifact.get("digest", "")).split(":", 1)[-1]
    runtime_token = str(runtime_artifact.get("digest", "")).split(":", 1)[-1]
    base_token = str(base_artifact.get("digest", "")).split(":", 1)[-1]
    if any(len(token) != 64 for token in (task_token, runtime_token, base_token)):
        raise ValueError("Canonical manifest contains an invalid artifact digest")
    task_slug = str(canonical_document.get("task_id", "")).rsplit(".", 1)[-1]
    remote_task = (
        f"{settings['remote_capsule_root'].rstrip('/')}/canonical/"
        f"{task_token[:20]}/{task_slug}"
    )
    remote_environment = (
        f"{settings['remote_environment_store'].rstrip('/')}/canonical/"
        f"runtime-{runtime_token[:20]}"
    )
    remote_base = (
        f"{settings['remote_base_environment_store'].rstrip('/')}/canonical/"
        f"base-{base_token[:20]}"
    )
    target_id = validate_identifier(
        canonical_document.get("target_id"), field="target_id"
    )
    deployment_identity = _canonical_digest(
        {
            "manifest": digest_path(canonical_path),
            "accelerator": requested_accelerator,
        }
    ).split(":", 1)[1][:16]
    deployment_id = f"canonical-hpc-{deployment_identity}"
    remote_output = (
        f"{settings['remote_output_store'].rstrip('/')}/canonical/"
        f"{task_slug}/{variant_id}/{target_id}/{deployment_id}"
    )
    deployment_root = (
        task / "variants" / variant_id / "deployments" / deployment_id
    )
    deployment_root.mkdir(parents=True, exist_ok=True)
    request_path = deployment_root / "launch_request.json"
    registry_path = deployment_root / "run_registry.json"
    capsule = _mapping(
        canonical_document.get("execution_capsule"), field="execution_capsule"
    )
    config = _mapping(canonical_document.get("resolved_config"), field="resolved_config")
    environment = _mapping(canonical_document.get("environment"), field="environment")
    environment_id = validate_identifier(
        environment.get("environment_id"), field="environment_id"
    )
    request = {
        "schema_version": 2,
        "workflow_level": "canonical",
        "experiment_slug": task_slug,
        "wave_label": deployment_id,
        "batch_id": deployment_id,
        "variant_ids": [variant_id],
        "workspace": {
            "workspace_id": deployment_id,
            "task_root": remote_task,
            "local_task_root": str(task),
            "canonical_manifest": str(canonical_path),
            "framework_root": settings["remote_framework_root"],
            "environment_root": remote_environment,
            "environment_id": environment_id,
            "base_environment_root": remote_base,
            "accelerator": requested_accelerator,
            "output_root": remote_output,
        },
        "entries": [
            {
                "config_id": variant_id,
                "variant_id": variant_id,
                "capsule": {
                    "root": remote_task,
                    "manifest_path": str(capsule["manifest"]),
                    "manifest_digest": str(capsule["manifest_digest"]),
                    "config_path": str(config["path"]),
                    "config_digest": str(config["digest"]),
                    "environment_root": remote_environment,
                    "environment_id": environment_id,
                    "output_root": remote_output,
                },
                "hydra_overrides": list(canonical_document.get("hydra_overrides", [])),
                "expected_run_count": int(
                    canonical_document.get("expected_run_count", 1)
                ),
                "preferred_gpu_type": gpu_type,
                "allow_queue_if_full": True,
            }
        ],
        "fingerprints": {
            name: str(_mapping(value, field=f"artifacts.{name}").get("digest"))
            for name, value in artifacts.items()
        },
    }
    _atomic_json(request_path, request)
    from biomarl.hpc_launch_batch import build_request_transport_plan

    transport = build_request_transport_plan(
        request_path=request_path,
        registry_path=registry_path,
        local_config_path=Path(local_config).expanduser().resolve(),
    )
    commands = list(transport["commands"])
    if len(commands) != 4:
        raise RuntimeError("Canonical deployment violated the four-operation boundary")
    record = {
        "schema_version": 2,
        "workflow_level": "canonical",
        "deployment_id": deployment_id,
        "status": "transport_planned",
        "variant_id": variant_id,
        "target_id": target_id,
        "canonical_manifest": str(canonical_path),
        "request": str(request_path),
        "registry": str(registry_path),
        "remote": {
            "task_root": remote_task,
            "framework_root": settings["remote_framework_root"],
            "environment_root": remote_environment,
            "base_environment_root": remote_base,
            "output_root": remote_output,
            "accelerator": requested_accelerator,
        },
        "commands": commands,
        "network_operation_count": 4,
        "source_variant_unchanged": True,
        "finalize_command": (
            f"biomarl-experiment --task-root {task} launch --variant {variant_id} "
            f"--deployment {deployment_id} --finalize"
        ),
    }
    _atomic_json(deployment_root / "deployment.json", record)
    return {**record, "deployment_record": str(deployment_root / "deployment.json")}


def _record_launch_event(
    *,
    task: Path,
    record: Mapping[str, Any],
    record_path: Path,
    registry_path: Path,
    entry: Mapping[str, Any],
    batch_request_path: Path | None = None,
    batch_id: str | None = None,
    submission_id: Any = None,
) -> dict[str, Any]:
    def task_relative_or_absolute(path: Path) -> str:
        resolved = path.expanduser().resolve()
        try:
            return str(resolved.relative_to(task))
        except ValueError:
            return str(resolved)

    registry_digest = digest_path(registry_path)
    event = {
        "at": datetime.now(timezone.utc).isoformat(),
        "event": "batch_launched" if batch_request_path is not None else "launched",
        "status": str(entry.get("launch_status", "launched")),
        "variant_id": str(record["variant_id"]),
        "registry": task_relative_or_absolute(registry_path),
        "registry_digest": registry_digest,
    }
    if submission_id is not None:
        event["submission_id"] = submission_id
    if batch_request_path is not None:
        event.update(
            {
                "batch_id": batch_id,
                "batch_request": task_relative_or_absolute(batch_request_path),
                "batch_request_digest": digest_path(batch_request_path),
            }
        )
    events_path = record_path.parent / "events.jsonl"
    existing = (
        [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines() if line]
        if events_path.is_file()
        else []
    )
    for prior in reversed(existing):
        if (
            prior.get("variant_id") == event["variant_id"]
            and prior.get("registry") == event["registry"]
            and (
                prior.get("submission_id") == submission_id
                if submission_id is not None
                else prior.get("registry_digest") == registry_digest
            )
        ):
            return dict(prior)
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")
    return event


def finalize_variant_launch(
    task_root: str | Path,
    variant_id: str,
    *,
    deployment_id: str | None = None,
) -> dict[str, Any]:
    """Record a single launch after literal transport fetched its registry."""
    task = Path(task_root).expanduser().resolve()
    resolved_id = validate_identifier(variant_id, field="variant_id")
    record_path = task / "variants" / resolved_id / "variant.json"
    record = load_variant(record_path)
    launch = _mapping(record["launch"], field="variant.launch")
    deployment_record = None
    if deployment_id is not None:
        resolved_deployment = validate_identifier(
            deployment_id, field="deployment_id"
        )
        deployment_path = (
            record_path.parent
            / "deployments"
            / resolved_deployment
            / "deployment.json"
        )
        deployment_record = _read_document(deployment_path)
        registry_path = Path(str(deployment_record["registry"])).expanduser().resolve()
    else:
        registry_path = task / str(launch["registry"])
    if not registry_path.is_file():
        raise FileNotFoundError(
            f"Fetched run registry is missing; execute the literal transport first: {registry_path}"
        )
    registry = _read_document(registry_path)
    entries = [entry for entry in registry.get("entries", []) if isinstance(entry, Mapping)]
    matches = [
        entry
        for entry in entries
        if str(entry.get("variant_id", "")).strip() == resolved_id
        or str(entry.get("config_id", "")).strip() == resolved_id
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one registry entry for {resolved_id!r}; found {len(matches)}"
        )
    event = _record_launch_event(
        task=task,
        record=record,
        record_path=record_path,
        registry_path=registry_path,
        entry=matches[0],
        batch_request_path=(
            Path(str(deployment_record["request"])).expanduser().resolve()
            if deployment_record is not None
            else None
        ),
        batch_id=(
            str(deployment_record["deployment_id"])
            if deployment_record is not None
            else None
        ),
        submission_id=registry.get("submission_id"),
    )
    notebook = _mapping(record.get("notebook", {}), field="variant.notebook").get("path")
    if notebook:
        sync_experiment_notebook(task, str(notebook))
    return {
        "variant_id": resolved_id,
        "status": event["status"],
        "registry": str(registry_path),
        "registry_digest": event["registry_digest"],
        "submission_id": registry.get("submission_id"),
    }


def launch_variants(
    task_root: str | Path,
    variant_ids: Sequence[str],
    *,
    batch_id: str,
    execute: bool,
    local_config: str | Path | None = None,
    framework_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify ready variants and return one literal task-batch transport plan."""
    if execute:
        raise ValueError(
            "Embedded batch execution is disabled. Run the emitted literal ssh/scp "
            "commands as top-level operations, then use `launch-batch --finalize`."
        )
    task = Path(task_root).expanduser().resolve()
    resolved_ids = [validate_identifier(value, field="variant_id") for value in variant_ids]
    if len(resolved_ids) < 2:
        raise ValueError("launch-batch requires at least two variants")
    if len(set(resolved_ids)) != len(resolved_ids):
        raise ValueError("launch-batch variant IDs must be unique")
    resolved_batch_id = validate_identifier(batch_id, field="batch_id")

    records = [
        load_variant(task / "variants" / variant_id / "variant.json")
        for variant_id in resolved_ids
    ]
    if any(record.get("workflow_level") == "dev" for record in records):
        raise ValueError(
            "Dev variants do not have pre-bound launch requests. Use `launch-wave` "
            "for a multi-task dev wave, or `deploy-hpc` for one dev variant."
        )

    request_paths: list[Path] = []
    for variant_id in resolved_ids:
        verification = verify_variant(task, variant_id, framework_root=framework_root)
        if verification["status"] != "ready":
            raise ValueError(
                f"Variant {variant_id!r} is stale and cannot launch: "
                f"{verification['stale_fingerprints']}"
            )
        record_path = task / "variants" / variant_id / "variant.json"
        record = load_variant(record_path)
        launch = _mapping(record["launch"], field="variant.launch")
        request_paths.append(task / str(launch["request"]))

    launcher = importlib.import_module("biomarl.hpc_launch_batch")
    batch_root = task / "launches" / resolved_batch_id
    request_path = batch_root / "launch_request.json"
    registry_path = batch_root / "run_registry.json"
    launcher.write_composed_launch_request(
        request_paths,
        output_path=request_path,
        batch_id=resolved_batch_id,
        wave_label=resolved_batch_id,
    )
    transport_plan = launcher.build_request_transport_plan(
        request_path=request_path,
        registry_path=registry_path,
        local_config_path=(
            Path(local_config).expanduser().resolve() if local_config else None
        ),
    )
    commands = list(transport_plan["commands"])
    return {
        "batch_id": resolved_batch_id,
        "variant_ids": resolved_ids,
        "status": "transport_planned",
        "request": str(request_path),
        "registry": str(registry_path),
        "commands": commands,
        "commands_executed": 0,
        "mutated_external_state": False,
    }


def finalize_variant_batch(
    task_root: str | Path,
    variant_ids: Sequence[str],
    *,
    batch_id: str,
) -> dict[str, Any]:
    """Record a batch after literal transport fetched its shared registry."""
    task = Path(task_root).expanduser().resolve()
    resolved_ids = [validate_identifier(value, field="variant_id") for value in variant_ids]
    if len(resolved_ids) < 2 or len(set(resolved_ids)) != len(resolved_ids):
        raise ValueError("Batch finalization requires at least two unique variant IDs")
    resolved_batch_id = validate_identifier(batch_id, field="batch_id")
    batch_root = task / "launches" / resolved_batch_id
    request_path = batch_root / "launch_request.json"
    registry_path = batch_root / "run_registry.json"
    if not request_path.is_file() or not registry_path.is_file():
        raise FileNotFoundError(
            "Batch request/registry is incomplete; execute all four emitted transport "
            f"commands before finalizing: {batch_root}"
        )
    registry = _read_document(registry_path)
    registry_entries = [
        entry for entry in registry.get("entries", []) if isinstance(entry, Mapping)
    ]
    entry_by_variant = {
        str(entry.get("variant_id", "")): entry for entry in registry_entries
    }
    missing = [variant_id for variant_id in resolved_ids if variant_id not in entry_by_variant]
    if missing:
        raise RuntimeError(f"Batch registry is missing variants: {missing}")

    notebook_paths: set[str] = set()
    for variant_id in resolved_ids:
        record_path = task / "variants" / variant_id / "variant.json"
        record = load_variant(record_path)
        entry = entry_by_variant[variant_id]
        _record_launch_event(
            task=task,
            record=record,
            record_path=record_path,
            registry_path=registry_path,
            entry=entry,
            batch_request_path=request_path,
            batch_id=resolved_batch_id,
            submission_id=registry.get("submission_id"),
        )
        notebook = _mapping(
            record.get("notebook", {}), field="variant.notebook"
        ).get("path")
        if notebook:
            notebook_paths.add(str(notebook))
    for notebook in sorted(notebook_paths):
        sync_experiment_notebook(task, notebook)

    return {
        "batch_id": resolved_batch_id,
        "variant_ids": resolved_ids,
        "status": "launched",
        "request": str(request_path),
        "registry": str(registry_path),
        "submission_id": registry.get("submission_id"),
        "entries": {
            variant_id: str(entry_by_variant[variant_id].get("launch_status", "unknown"))
            for variant_id in resolved_ids
        },
    }


def launch_dev_wave(
    task_variants: Sequence[tuple[str | Path, str]],
    *,
    framework_root: str | Path,
    batch_id: str,
    local_config: str | Path,
    wave_root: str | Path | None = None,
) -> dict[str, Any]:
    """Plan one four-operation transport boundary across dev tasks."""
    if len(task_variants) < 2:
        raise ValueError("A multi-task wave requires at least two task variants")
    resolved_batch = validate_identifier(batch_id, field="batch_id")
    framework = Path(framework_root).expanduser().resolve()
    config = Path(local_config).expanduser().resolve()
    resolved: list[tuple[Path, str, dict[str, Any]]] = []
    for task_value, variant_value in task_variants:
        task = Path(task_value).expanduser().resolve()
        variant_id = validate_identifier(variant_value, field="variant_id")
        deployment = deploy_hpc_variant(
            task,
            variant_id,
            framework_root=framework,
            local_config=config,
            plan_transport=False,
        )
        resolved.append((task, variant_id, deployment))
    root = (
        Path(wave_root).expanduser().resolve()
        if wave_root is not None
        else resolved[0][0].parent / "_waves" / resolved_batch
    )
    root.mkdir(parents=True, exist_ok=True)
    request_path = root / "launch_request.json"
    registry_path = root / "run_registry.json"
    from biomarl.hpc_launch_batch import (
        build_request_transport_plan,
        write_composed_launch_request,
    )

    write_composed_launch_request(
        [Path(item[2]["request"]) for item in resolved],
        output_path=request_path,
        batch_id=resolved_batch,
        wave_label=resolved_batch,
    )
    transport = build_request_transport_plan(
        request_path=request_path,
        registry_path=registry_path,
        local_config_path=config,
    )
    commands = list(transport["commands"])
    if len(commands) != 4:
        raise RuntimeError(
            f"Multi-task wave violated the four-operation boundary: {len(commands)}"
        )
    entries = []
    for task, variant_id, deployment in resolved:
        link = {
            "schema_version": 1,
            "batch_id": resolved_batch,
            "variant_id": variant_id,
            "task_root": str(task),
            "request": str(request_path),
            "registry": str(registry_path),
        }
        deployment_record = Path(str(deployment["deployment_record"]))
        _atomic_json(deployment_record.parent / "wave.json", link)
        entries.append(link)
    record = {
        "schema_version": 2,
        "workflow_level": "dev",
        "batch_id": resolved_batch,
        "status": "transport_planned",
        "request": str(request_path),
        "registry": str(registry_path),
        "entries": entries,
        "commands": commands,
        "network_operation_count": 4,
        "finalize_command": (
            f"biomarl-experiment launch-wave --batch-id {resolved_batch} "
            f"--wave-root {root} --finalize"
        ),
    }
    _atomic_json(root / "wave.json", record)
    return {**record, "wave_record": str(root / "wave.json")}


def finalize_dev_wave(wave_root: str | Path) -> dict[str, Any]:
    root = Path(wave_root).expanduser().resolve()
    record = _read_document(root / "wave.json")
    registry_path = Path(str(record["registry"])).expanduser().resolve()
    registry = _read_document(registry_path)
    registry_entries = [
        item for item in registry.get("entries", []) if isinstance(item, Mapping)
    ]
    by_variant = {str(item.get("variant_id", "")): item for item in registry_entries}
    statuses: dict[str, str] = {}
    for raw_link in record.get("entries", []):
        link = _mapping(raw_link, field="wave entry")
        task = Path(str(link["task_root"])).expanduser().resolve()
        variant_id = str(link["variant_id"])
        entry = by_variant.get(variant_id)
        if entry is None:
            raise RuntimeError(f"Wave registry is missing variant {variant_id}")
        variant_path = task / "variants" / variant_id / "variant.json"
        variant = load_variant(variant_path)
        _record_launch_event(
            task=task,
            record=variant,
            record_path=variant_path,
            registry_path=registry_path,
            entry=entry,
            batch_request_path=Path(str(record["request"])),
            batch_id=str(record["batch_id"]),
            submission_id=registry.get("submission_id"),
        )
        statuses[variant_id] = str(entry.get("launch_status", "unknown"))
    finalized = {
        **record,
        "status": "launched",
        "submission_id": registry.get("submission_id"),
        "statuses": statuses,
    }
    _atomic_json(root / "wave.json", finalized)
    return finalized


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-root", default=".")
    subparsers = parser.add_subparsers(dest="command", required=True)
    continuation = subparsers.add_parser("continue", help="Prepare one immutable parent-plus-delta variant")
    parent_group = continuation.add_mutually_exclusive_group(required=True)
    parent_group.add_argument("--parent")
    parent_group.add_argument("--regime")
    continuation.add_argument("--framework-root", required=True)
    continuation.add_argument("--delta-file")
    continuation.add_argument("--override", action="append", default=[])
    continuation.add_argument("--resource", action="append", default=[])
    continuation.add_argument(
        "--sweep-override",
        action="append",
        default=[],
        help="Pass one Hydra sweep override argv item without parsing or expansion.",
    )
    continuation.add_argument("--label", default="variant")
    continuation.add_argument("--workspace-descriptor")
    continuation.add_argument("--notebook")
    continuation.add_argument("--hypothesis")
    continuation.add_argument("--scientific-delta")

    status = subparsers.add_parser("status", help="Find a complete lifecycle by variant ID")
    status.add_argument("--variant", required=True)

    assessment = subparsers.add_parser(
        "link-assessment", help="Link a task-owned assessment to an immutable variant"
    )
    assessment.add_argument("--variant", required=True)
    assessment.add_argument("--assessment", required=True)

    verify = subparsers.add_parser("verify", help="Reject stale reviewed variant state")
    verify.add_argument("--variant", required=True)
    verify.add_argument("--framework-root")

    canonicalize = subparsers.add_parser(
        "canonicalize",
        help="Capture and independently verify one exact dev variant",
    )
    canonicalize.add_argument("--variant", required=True)
    canonicalize.add_argument("--framework-root", required=True)
    canonicalize.add_argument("--artifact-store")
    canonicalize.add_argument("--environment-root")
    canonicalize.add_argument("--target-id")

    reproduce = subparsers.add_parser(
        "reproduce-canonical",
        help="Verify and reconstruct a canonical manifest in a fresh root",
    )
    reproduce.add_argument("--manifest", required=True)
    reproduce.add_argument("--destination-root")

    deploy_hpc = subparsers.add_parser(
        "deploy-hpc",
        help="Plan a one-shot dev deployment and four-operation transport",
    )
    deploy_hpc.add_argument("--variant", required=True)
    deploy_hpc.add_argument("--framework-root", required=True)
    deploy_hpc.add_argument("--local-config", default="configs/local_config.yaml")

    deploy_canonical = subparsers.add_parser(
        "deploy-canonical",
        help="Plan a canonical deployment directly from retained manifest blobs",
    )
    deploy_canonical.add_argument("--manifest", required=True)
    deploy_canonical.add_argument("--local-config", default="configs/local_config.yaml")
    deploy_canonical.add_argument("--accelerator", default="cpu")

    notebook_sync = subparsers.add_parser(
        "notebook-sync", help="Refresh the generated variant lifecycle table"
    )
    notebook_sync.add_argument("--notebook", required=True)
    notebook_sync.add_argument("--variant", action="append", default=[])

    launch = subparsers.add_parser(
        "launch", help="Plan or finalize the explicit external launch boundary"
    )
    launch.add_argument("--variant", required=True)
    launch_mode = launch.add_mutually_exclusive_group()
    launch_mode.add_argument(
        "--execute",
        action="store_true",
        help="Disabled compatibility flag; execute emitted ssh/scp commands literally.",
    )
    launch_mode.add_argument(
        "--finalize",
        action="store_true",
        help="Record the launch after the literal transport fetched its registry.",
    )
    launch.add_argument("--local-config")
    launch.add_argument("--framework-root")
    launch.add_argument(
        "--deployment",
        help="Dev deployment ID whose fetched registry should be finalized.",
    )

    launch_batch = subparsers.add_parser(
        "launch-batch",
        help="Plan or finalize one transport boundary for multiple ready task variants",
    )
    launch_batch.add_argument("--variant", action="append", required=True)
    launch_batch.add_argument("--batch-id", required=True)
    batch_mode = launch_batch.add_mutually_exclusive_group()
    batch_mode.add_argument(
        "--execute",
        action="store_true",
        help="Disabled compatibility flag; execute emitted ssh/scp commands literally.",
    )
    batch_mode.add_argument(
        "--finalize",
        action="store_true",
        help="Record the batch after the literal transport fetched its registry.",
    )
    launch_batch.add_argument("--local-config")
    launch_batch.add_argument("--framework-root")

    launch_wave = subparsers.add_parser(
        "launch-wave",
        help="Plan or finalize one four-operation wave across multiple dev tasks",
    )
    launch_wave.add_argument(
        "--task-variant",
        action="append",
        default=[],
        help="Repeat TASK_ROOT:VARIANT_ID once per task.",
    )
    launch_wave.add_argument("--framework-root")
    launch_wave.add_argument("--batch-id", required=True)
    launch_wave.add_argument("--local-config")
    launch_wave.add_argument("--wave-root")
    launch_wave.add_argument("--finalize", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    task = Path(args.task_root).expanduser().resolve()
    if args.command == "continue":
        report = prepare_variant(
            task_root=task,
            framework_root=args.framework_root,
            parent=args.parent,
            regime=args.regime,
            delta_file=args.delta_file,
            overrides=args.override,
            resources=args.resource,
            sweep_overrides=args.sweep_override,
            label=args.label,
            workspace_descriptor=args.workspace_descriptor,
            notebook=args.notebook,
            hypothesis=args.hypothesis,
            scientific_delta=args.scientific_delta,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "ready" else 2
    if args.command == "status":
        print(json.dumps(variant_status(task, args.variant), indent=2, sort_keys=True))
        return 0
    if args.command == "link-assessment":
        print(
            json.dumps(
                link_variant_assessment(task, args.variant, args.assessment),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "verify":
        report = verify_variant(task, args.variant, framework_root=args.framework_root)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "ready" else 2
    if args.command == "canonicalize":
        report = canonicalize_variant(
            task,
            args.variant,
            framework_root=args.framework_root,
            artifact_store=args.artifact_store,
            environment_root=args.environment_root,
            target_id=args.target_id,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "reproduce-canonical":
        from biomarl.canonical import reconstruct_canonical

        report = reconstruct_canonical(
            args.manifest,
            destination_root=args.destination_root,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "deploy-hpc":
        report = deploy_hpc_variant(
            task,
            args.variant,
            framework_root=args.framework_root,
            local_config=args.local_config,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "deploy-canonical":
        report = deploy_canonical_variant(
            task,
            manifest_path=args.manifest,
            local_config=args.local_config,
            accelerator=args.accelerator,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "notebook-sync":
        print(
            json.dumps(
                sync_experiment_notebook(
                    task,
                    args.notebook,
                    variant_ids=args.variant or None,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "launch":
        report = (
            finalize_variant_launch(
                task, args.variant, deployment_id=args.deployment
            )
            if args.finalize
            else launch_variant(
                task,
                args.variant,
                execute=args.execute,
                local_config=args.local_config,
                framework_root=args.framework_root,
            )
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "launch-batch":
        report = (
            finalize_variant_batch(
                task,
                args.variant,
                batch_id=args.batch_id,
            )
            if args.finalize
            else launch_variants(
                task,
                args.variant,
                batch_id=args.batch_id,
                execute=args.execute,
                local_config=args.local_config,
                framework_root=args.framework_root,
            )
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.command == "launch-wave":
        if args.finalize:
            if not args.wave_root:
                raise ValueError("launch-wave --finalize requires --wave-root")
            report = finalize_dev_wave(args.wave_root)
        else:
            if not args.framework_root or not args.local_config:
                raise ValueError(
                    "launch-wave requires --framework-root and --local-config"
                )
            task_variants: list[tuple[str, str]] = []
            for value in args.task_variant:
                task_value, separator, variant_value = str(value).rpartition(":")
                if not separator or not task_value or not variant_value:
                    raise ValueError(
                        "--task-variant must use TASK_ROOT:VARIANT_ID"
                    )
                task_variants.append((task_value, variant_value))
            report = launch_dev_wave(
                task_variants,
                framework_root=args.framework_root,
                batch_id=args.batch_id,
                local_config=args.local_config,
                wave_root=args.wave_root,
            )
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "apply_delta",
    "classify_fastpath",
    "canonicalize_variant",
    "deploy_hpc_variant",
    "deploy_canonical_variant",
    "finalize_variant_batch",
    "finalize_variant_launch",
    "load_delta",
    "load_regime",
    "load_variant",
    "launch_variant",
    "launch_dev_wave",
    "launch_variants",
    "link_variant_assessment",
    "normalized_diff",
    "prepare_variant",
    "preflight_variant",
    "resolve_parent",
    "sync_experiment_notebook",
    "variant_status",
    "verify_variant",
    "finalize_dev_wave",
]
