# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Variant-owned symbolic proposal artifact helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Mapping
import uuid

from biomarl.experiment import load_variant
from biomarl.workspace import digest_path as workspace_digest_path
from biomarl.workspace import runtime_source_digest, validate_identifier


_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_ready(value: Any) -> Any:
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return json_ready(value.tolist())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        json_ready(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def digest_bytes(value: bytes) -> str:
    return f"sha256:{hashlib.sha256(value).hexdigest()}"


def digest_value(value: Any) -> str:
    return digest_bytes(canonical_json_bytes(value))


def digest_path(path: str | Path) -> str:
    return workspace_digest_path(Path(path).expanduser().resolve())


def verify_digest(path: str | Path, expected: str, *, label: str) -> None:
    actual = digest_path(path)
    if actual != expected:
        raise ValueError(f"{label} digest mismatch: expected {expected}, observed {actual}")


def atomic_write_bytes(path: str | Path, content: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return target


def atomic_write_text(path: str | Path, content: str) -> Path:
    return atomic_write_bytes(path, content.encode("utf-8"))


def atomic_write_json(path: str | Path, value: Any) -> Path:
    content = json.dumps(
        json_ready(value), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
    )
    return atomic_write_text(path, content + "\n")


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected a JSON mapping: {path}")
    return dict(value)


def ensure_beneath(path: str | Path, root: str | Path, *, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    resolved_root = Path(root).expanduser().resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(f"{label} escapes declared root {resolved_root}: {resolved}")
    return resolved


def _validate_run_id(value: str, *, field: str) -> str:
    if not _RUN_ID_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must match {_RUN_ID_PATTERN.pattern!r}")
    return value


def validate_artifact_id(value: str, *, field: str) -> str:
    return _validate_run_id(value, field=field)


def generate_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{stamp}-{uuid.uuid4().hex[:10]}"


def _git_revision(root: Path) -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


@dataclass(frozen=True)
class VariantBinding:
    task_root: Path
    variant_id: str
    variant_root: Path
    variant_manifest: Path
    resolved_runner: Path
    framework_root: Path
    task_digest: str
    variant_digest: str
    resolved_runner_digest: str
    framework_digest: str
    environment_id: str
    framework_revision: str | None
    variant_record: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_root": str(self.task_root),
            "variant_id": self.variant_id,
            "variant_root": str(self.variant_root),
            "variant_manifest": str(self.variant_manifest),
            "resolved_runner": str(self.resolved_runner),
            "framework_root": str(self.framework_root),
            "task_digest": self.task_digest,
            "variant_digest": self.variant_digest,
            "resolved_runner_digest": self.resolved_runner_digest,
            "framework_digest": self.framework_digest,
            "environment_id": self.environment_id,
            "framework_revision": self.framework_revision,
        }


def resolve_symbolic_variant(
    *,
    task_root: str | Path,
    variant_id: str,
    framework_root: str | Path,
    verify_framework: bool = True,
) -> VariantBinding:
    """Resolve and verify an immutable Teloscope variant binding."""

    task_source = Path(task_root).expanduser()
    if task_source.is_symlink():
        raise ValueError(f"Task root may not be a symlink: {task_source}")
    task = task_source.resolve()
    if not task.is_dir() or not (task / "task.yaml").is_file():
        raise ValueError(f"Not a Teloscope task root: {task}")
    if (task / "task.yaml").is_symlink():
        raise ValueError("task.yaml may not be a symlink")
    validated_id = validate_identifier(variant_id, field="variant_id")
    variants_root = (task / "variants").resolve()
    variant_source = variants_root / validated_id
    if variant_source.is_symlink():
        raise ValueError(f"Variant directory is missing or is a symlink: {variant_source}")
    variant_root = ensure_beneath(variant_source, variants_root, label="variant")
    if not variant_root.is_dir():
        raise ValueError(f"Variant directory is missing or is a symlink: {variant_root}")
    manifest = variant_root / "variant.json"
    resolved_runner = variant_root / "resolved_runner.yaml"
    if not manifest.is_file() or not resolved_runner.is_file():
        raise FileNotFoundError("variant.json and resolved_runner.yaml are required")
    if manifest.is_symlink() or resolved_runner.is_symlink():
        raise ValueError("variant.json and resolved_runner.yaml may not be symlinks")
    record = load_variant(manifest)
    if str(record["variant_id"]) != validated_id:
        raise ValueError("variant manifest ID does not match its directory")

    fingerprints = record.get("fingerprints")
    if not isinstance(fingerprints, Mapping):
        raise ValueError("variant fingerprints are required")
    expected_framework = str(fingerprints.get("framework", ""))
    environment_id = str(fingerprints.get("environment", ""))
    if not expected_framework.startswith("sha256:") or not environment_id:
        raise ValueError("variant framework and environment fingerprints are required")

    framework_source = Path(framework_root).expanduser()
    if framework_source.is_symlink():
        raise ValueError(f"Framework root may not be a symlink: {framework_source}")
    framework = framework_source.resolve()
    if not (framework / "biomarl").is_dir() or not (framework / "pyproject.toml").is_file():
        raise ValueError(f"Not a BioMARL framework root: {framework}")
    observed_framework = runtime_source_digest(framework)
    if verify_framework and observed_framework != expected_framework:
        raise ValueError(
            "Framework fingerprint mismatch for variant: "
            f"expected {expected_framework}, observed {observed_framework}"
        )

    expected_runner = None
    capsule = record.get("execution_capsule")
    if isinstance(capsule, Mapping):
        expected_runner = capsule.get("config_digest")
    observed_runner = digest_path(resolved_runner)
    if expected_runner and str(expected_runner) != observed_runner:
        raise ValueError(
            "Resolved runner digest mismatch: "
            f"expected {expected_runner}, observed {observed_runner}"
        )

    execution_bundle = record.get("execution_bundle", {})
    inventory = execution_bundle.get("inventory", ()) if isinstance(execution_bundle, Mapping) else ()
    if inventory and not isinstance(inventory, list):
        raise ValueError("variant execution bundle inventory must be a list")
    for index, item in enumerate(inventory if isinstance(inventory, list) else ()):
        if not isinstance(item, Mapping):
            raise ValueError(f"execution bundle inventory item {index} must be a mapping")
        relative = Path(str(item.get("path", "")))
        if not str(relative) or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid execution bundle inventory path: {relative}")
        input_source = task / relative
        if input_source.is_symlink():
            raise ValueError(f"execution bundle input may not be a symlink: {relative}")
        input_path = ensure_beneath(input_source, task, label="execution bundle input")
        expected_input_digest = item.get("digest")
        if expected_input_digest and digest_path(input_path) != str(expected_input_digest):
            raise ValueError(f"execution bundle input digest mismatch: {relative}")

    return VariantBinding(
        task_root=task,
        variant_id=validated_id,
        variant_root=variant_root,
        variant_manifest=manifest,
        resolved_runner=resolved_runner,
        framework_root=framework,
        task_digest=str(fingerprints.get("task") or digest_path(task / "task.yaml")),
        variant_digest=digest_path(manifest),
        resolved_runner_digest=observed_runner,
        framework_digest=observed_framework,
        environment_id=environment_id,
        framework_revision=_git_revision(framework),
        variant_record=record,
    )


@dataclass(frozen=True)
class ProposalRun:
    binding: VariantBinding
    proposal_run_id: str
    root: Path

    @property
    def context_root(self) -> Path:
        return self.root / "context"

    @property
    def candidates_root(self) -> Path:
        return self.root / "candidates"

    @property
    def evaluations_root(self) -> Path:
        return self.root / "evaluations"

    def candidate_root(self, candidate_id: str) -> Path:
        _validate_run_id(candidate_id, field="candidate_id")
        source = self.candidates_root / candidate_id
        if source.is_symlink():
            raise ValueError(f"Candidate root may not be a symlink: {source}")
        return ensure_beneath(source, self.candidates_root, label="candidate")


def create_proposal_run(
    binding: VariantBinding,
    *,
    proposal_run_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ProposalRun:
    run_id = _validate_run_id(
        proposal_run_id or generate_id("symbolic"), field="proposal_run_id"
    )
    proposals_root = binding.variant_root / "symbolic_proposals"
    proposals_root.mkdir(parents=True, exist_ok=True)
    root = ensure_beneath(proposals_root / run_id, proposals_root, label="proposal run")
    root.mkdir(parents=False, exist_ok=False)
    for child in ("context", "calls", "candidates", "evaluations"):
        (root / child).mkdir()
    record = {
        "schema_version": 1,
        "proposal_run_id": run_id,
        "created_at": utc_now(),
        "status": "created",
        "binding": binding.to_dict(),
        "metadata": dict(metadata or {}),
    }
    atomic_write_json(root / "metadata.json", record)
    return ProposalRun(binding=binding, proposal_run_id=run_id, root=root)


def load_proposal_run(
    binding: VariantBinding,
    proposal_run_id: str,
) -> ProposalRun:
    run_id = _validate_run_id(proposal_run_id, field="proposal_run_id")
    source = binding.variant_root / "symbolic_proposals" / run_id
    if source.is_symlink():
        raise ValueError(f"Proposal run may not be a symlink: {source}")
    root = ensure_beneath(
        source,
        binding.variant_root / "symbolic_proposals",
        label="proposal run",
    )
    metadata = load_json(root / "metadata.json")
    if metadata.get("proposal_run_id") != run_id:
        raise ValueError("proposal-run metadata ID mismatch")
    recorded = metadata.get("binding")
    if not isinstance(recorded, Mapping):
        raise ValueError("proposal-run binding is missing")
    checks = {
        "variant_digest": binding.variant_digest,
        "resolved_runner_digest": binding.resolved_runner_digest,
        "framework_digest": binding.framework_digest,
        "environment_id": binding.environment_id,
    }
    for key, expected in checks.items():
        if str(recorded.get(key)) != expected:
            raise ValueError(f"proposal-run {key} does not match the resolved variant")
    return ProposalRun(binding=binding, proposal_run_id=run_id, root=root)


def create_empty_staging(parent: Path, *, prefix: str) -> Path:
    _validate_run_id(prefix, field="staging prefix")
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{prefix}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=False, exist_ok=False)
    return staging


def publish_staging(staging: Path, destination: Path) -> Path:
    if not staging.is_dir():
        raise ValueError(f"staging directory does not exist: {staging}")
    if destination.exists():
        raise FileExistsError(destination)
    if staging.parent.resolve() != destination.parent.resolve():
        raise ValueError("atomic publication requires staging and destination siblings")
    os.replace(staging, destination)
    return destination


def load_candidate_seal(candidate_root: str | Path, *, require_valid: bool = True) -> dict[str, Any]:
    root = Path(candidate_root).expanduser().resolve()
    seal = load_json(root / "seal.json")
    if seal.get("status") not in ({"sealed_valid"} if require_valid else {"sealed_valid", "invalid_exhausted"}):
        raise ValueError(f"Candidate is not sealed and structurally valid: {root}")
    recorded_seal_digest = seal.get("seal_digest")
    seal_payload = dict(seal)
    seal_payload.pop("seal_digest", None)
    if recorded_seal_digest != digest_value(seal_payload):
        raise ValueError(f"Candidate seal digest does not match its contents: {root}")
    policy_path = root / "policy.py"
    if str(seal.get("policy_digest")) != digest_path(policy_path):
        raise ValueError(f"Candidate policy digest does not match its seal: {root}")
    feedback_digest = seal.get("feedback_digest")
    if feedback_digest is not None:
        batch_id = _validate_run_id(str(seal.get("batch_id", "")), field="batch_id")
        proposal_run_root = root.parent.parent
        feedback_path = ensure_beneath(
            proposal_run_root / "rounds" / batch_id / "generation_feedback.json",
            proposal_run_root / "rounds",
            label="generation feedback",
        )
        if feedback_path.is_symlink() or not feedback_path.is_file():
            raise ValueError(f"Candidate generation feedback is missing: {root}")
        feedback_record = load_json(feedback_path)
        if str(feedback_record.get("feedback_digest")) != str(feedback_digest):
            raise ValueError(f"Candidate generation feedback digest mismatch: {root}")
        if digest_value(feedback_record.get("payload")) != str(feedback_digest):
            raise ValueError(f"Candidate generation feedback artifact mismatch: {root}")
    prior_results_artifact = seal.get("prior_results_artifact")
    prior_results_digest = seal.get("prior_results_digest")
    prior_results_access_mode = seal.get("prior_results_access_mode")
    if (
        prior_results_artifact is not None
        and prior_results_access_mode is None
        and int(seal.get("schema_version", 0)) <= 3
    ):
        prior_results_access_mode = "read_search"
    if (prior_results_artifact is None) != (prior_results_digest is None):
        raise ValueError(f"Candidate prior-results provenance is incomplete: {root}")
    if prior_results_artifact is None:
        if prior_results_access_mode is not None:
            raise ValueError(f"Candidate prior-results access mode is invalid: {root}")
    elif prior_results_access_mode not in {"read_search", "programmatic"}:
        raise ValueError(f"Candidate prior-results access mode is invalid: {root}")
    if prior_results_artifact is not None:
        batch_id = _validate_run_id(str(seal.get("batch_id", "")), field="batch_id")
        expected_relative = Path("rounds") / batch_id / "prior_results"
        if Path(str(prior_results_artifact)) != expected_relative:
            raise ValueError(f"Candidate prior-results path is invalid: {root}")
        proposal_run_root = root.parent.parent
        snapshot = ensure_beneath(
            proposal_run_root / expected_relative,
            proposal_run_root / "rounds",
            label="prior-results snapshot",
        )
        if snapshot.is_symlink() or not snapshot.is_dir():
            raise ValueError(f"Candidate prior-results snapshot is missing: {root}")
        if digest_path(snapshot) != str(prior_results_digest):
            raise ValueError(f"Candidate prior-results snapshot digest mismatch: {root}")
    return seal


__all__ = [
    "ProposalRun",
    "VariantBinding",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "canonical_json_bytes",
    "create_empty_staging",
    "create_proposal_run",
    "digest_bytes",
    "digest_path",
    "digest_value",
    "ensure_beneath",
    "generate_id",
    "json_ready",
    "load_candidate_seal",
    "load_json",
    "load_proposal_run",
    "publish_staging",
    "resolve_symbolic_variant",
    "utc_now",
    "validate_artifact_id",
    "verify_digest",
]
