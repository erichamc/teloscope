# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Typed host-launcher and sandbox-worker protocol schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal, Mapping


SCHEMA_VERSION = 1
SandboxProfile = Literal[
    "proposal_codex",
    "proposal_codex_analysis",
    "proposal_codex_workspace",
    "policy_validate",
    "policy_evaluate",
]
WorkerOperation = Literal["validate", "evaluate"]
WorkerStatus = Literal[
    "completed",
    "invalid_request",
    "digest_mismatch",
    "invalid_policy",
    "rollout_failed",
    "internal_error",
]


def _strict_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return dict(value)


def _reject_unknown(value: Mapping[str, Any], allowed: set[str], *, name: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")


def _require_version(value: Mapping[str, Any], *, name: str) -> None:
    if int(value.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(f"{name}.schema_version must be {SCHEMA_VERSION}")


def _require_sandbox_path(path: str, root: str, *, name: str) -> None:
    value = PurePosixPath(path)
    base = PurePosixPath(root)
    if not value.is_absolute() or ".." in value.parts:
        raise ValueError(f"{name} must be an absolute normalized sandbox path")
    if value != base and base not in value.parents:
        raise ValueError(f"{name} must be beneath {root}")


def _require_digest(value: str | None, *, name: str) -> None:
    if value is None or not value.startswith("sha256:") or len(value) != 71:
        raise ValueError(f"{name} must be a sha256 digest")


@dataclass(frozen=True)
class SandboxMount:
    role: str
    source: str
    target: str
    mode: Literal["ro", "rw"]
    digest: str | None = None
    logical_path: str | None = None

    def __post_init__(self) -> None:
        if not self.role or not self.source or not self.target:
            raise ValueError("sandbox mount role, source, and target are required")
        if self.mode not in {"ro", "rw"}:
            raise ValueError("sandbox mount mode must be 'ro' or 'rw'")
        if not self.target.startswith("/"):
            raise ValueError("sandbox mount target must be absolute")
        if ".." in PurePosixPath(self.target).parts:
            raise ValueError("sandbox mount target must not contain '..'")
        if self.mode == "ro" and not self.digest:
            raise ValueError(f"read-only mount {self.role!r} requires a digest")
        if self.mode == "ro":
            _require_digest(self.digest, name=f"mount {self.role!r} digest")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SandboxMount":
        data = _strict_mapping(value, name="mount")
        _reject_unknown(
            data,
            {"role", "source", "target", "mode", "digest", "logical_path"},
            name="mount",
        )
        return cls(**data)


@dataclass(frozen=True)
class SandboxEnvironment:
    inherit: tuple[str, ...] = ()
    set: Mapping[str, str] = field(default_factory=dict)
    secret_refs: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SandboxEnvironment":
        data = _strict_mapping(value, name="environment")
        _reject_unknown(data, {"inherit", "set", "secret_refs"}, name="environment")
        return cls(
            inherit=tuple(str(item) for item in data.get("inherit", ())),
            set={str(key): str(item) for key, item in _strict_mapping(data.get("set", {}), name="environment.set").items()},
            secret_refs=tuple(str(item) for item in data.get("secret_refs", ())),
        )


@dataclass(frozen=True)
class SandboxResources:
    wall_timeout_seconds: float = 900.0
    cpu_count: float = 4.0
    memory_bytes: int = 8 * 1024**3
    pids: int = 64
    tmpfs_bytes: int = 1024**3
    output_bytes: int = 512 * 1024**2
    gpu_devices: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        numeric = {
            "wall_timeout_seconds": self.wall_timeout_seconds,
            "cpu_count": self.cpu_count,
            "memory_bytes": self.memory_bytes,
            "pids": self.pids,
            "tmpfs_bytes": self.tmpfs_bytes,
            "output_bytes": self.output_bytes,
        }
        invalid = [name for name, value in numeric.items() if value <= 0]
        if invalid:
            raise ValueError(f"sandbox resource limits must be positive: {', '.join(invalid)}")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SandboxResources":
        data = _strict_mapping(value, name="resources")
        _reject_unknown(
            data,
            {
                "wall_timeout_seconds",
                "cpu_count",
                "memory_bytes",
                "pids",
                "tmpfs_bytes",
                "output_bytes",
                "gpu_devices",
            },
            name="resources",
        )
        if "gpu_devices" in data:
            data["gpu_devices"] = tuple(str(item) for item in data["gpu_devices"])
        return cls(**data)


@dataclass(frozen=True)
class SandboxCapture:
    stdout_bytes: int = 4 * 1024**2
    stderr_bytes: int = 4 * 1024**2

    def __post_init__(self) -> None:
        if self.stdout_bytes <= 0 or self.stderr_bytes <= 0:
            raise ValueError("capture limits must be positive")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SandboxCapture":
        data = _strict_mapping(value, name="capture")
        _reject_unknown(data, {"stdout_bytes", "stderr_bytes"}, name="capture")
        return cls(**data)


@dataclass(frozen=True)
class SandboxLaunchSpecV1:
    launch_id: str
    profile: SandboxProfile
    argv: tuple[str, ...]
    working_directory: str
    mounts: tuple[SandboxMount, ...]
    environment: SandboxEnvironment = field(default_factory=SandboxEnvironment)
    network: Literal["none", "provider-only"] = "none"
    resources: SandboxResources = field(default_factory=SandboxResources)
    capture: SandboxCapture = field(default_factory=SandboxCapture)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"launch schema_version must be {SCHEMA_VERSION}")
        if not self.launch_id or not self.argv:
            raise ValueError("launch_id and argv are required")
        if self.profile not in {
            "proposal_codex",
            "proposal_codex_analysis",
            "proposal_codex_workspace",
            "policy_validate",
            "policy_evaluate",
        }:
            raise ValueError(f"unknown sandbox profile: {self.profile}")
        if not self.working_directory.startswith("/"):
            raise ValueError("working_directory must be an absolute sandbox path")
        if ".." in PurePosixPath(self.working_directory).parts:
            raise ValueError("working_directory must not contain '..'")
        targets = [mount.target for mount in self.mounts]
        if len(set(targets)) != len(targets):
            raise ValueError("sandbox mount targets must be unique")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["argv"] = list(self.argv)
        value["mounts"] = [asdict(item) for item in self.mounts]
        value["environment"]["inherit"] = list(self.environment.inherit)
        value["environment"]["secret_refs"] = list(self.environment.secret_refs)
        value["resources"]["gpu_devices"] = list(self.resources.gpu_devices)
        return value

    def portable_dict(self) -> dict[str, Any]:
        value = self.to_dict()
        for mount in value["mounts"]:
            mount.pop("source", None)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SandboxLaunchSpecV1":
        data = _strict_mapping(value, name="launch")
        _reject_unknown(
            data,
            {
                "schema_version",
                "launch_id",
                "profile",
                "argv",
                "working_directory",
                "mounts",
                "environment",
                "network",
                "resources",
                "capture",
            },
            name="launch",
        )
        _require_version(data, name="launch")
        return cls(
            schema_version=int(data["schema_version"]),
            launch_id=str(data["launch_id"]),
            profile=str(data["profile"]),  # type: ignore[arg-type]
            argv=tuple(str(item) for item in data["argv"]),
            working_directory=str(data["working_directory"]),
            mounts=tuple(SandboxMount.from_dict(item) for item in data.get("mounts", ())),
            environment=SandboxEnvironment.from_dict(data.get("environment", {})),
            network=str(data.get("network", "none")),  # type: ignore[arg-type]
            resources=SandboxResources.from_dict(data.get("resources", {})),
            capture=SandboxCapture.from_dict(data.get("capture", {})),
        )


@dataclass(frozen=True)
class SandboxProcessResult:
    backend: str
    backend_version: str | None
    isolation: bool
    started_at: str
    finished_at: str
    elapsed_seconds: float
    exit_code: int | None
    terminating_signal: int | None
    classification: Literal[
        "completed", "timed_out", "resource_exhausted", "terminated", "launch_failed"
    ]
    stdout: str
    stderr: str
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    job_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkerOutputs:
    result: str
    events: str
    artifacts: str

    def __post_init__(self) -> None:
        values = (self.result, self.events, self.artifacts)
        if len(set(values)) != len(values):
            raise ValueError("worker output paths must be distinct")
        for name, value in zip(("result", "events", "artifacts"), values):
            _require_sandbox_path(value, "/outputs", name=f"worker output {name}")
            if PurePosixPath(value) == PurePosixPath("/outputs"):
                raise ValueError(f"worker output {name} must be below /outputs")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WorkerOutputs":
        data = _strict_mapping(value, name="outputs")
        _reject_unknown(data, {"result", "events", "artifacts"}, name="outputs")
        return cls(**{key: str(data[key]) for key in ("result", "events", "artifacts")})


@dataclass(frozen=True)
class WorkerVariant:
    variant_id: str
    variant_manifest: str
    resolved_runner: str
    expected_digests: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.variant_manifest.startswith("/inputs/task/"):
            raise ValueError("variant_manifest must be beneath /inputs/task")
        if not self.resolved_runner.startswith("/inputs/task/"):
            raise ValueError("resolved_runner must be beneath /inputs/task")
        _require_sandbox_path(
            self.variant_manifest, "/inputs/task", name="variant_manifest"
        )
        _require_sandbox_path(
            self.resolved_runner, "/inputs/task", name="resolved_runner"
        )
        required = {"variant_manifest", "resolved_runner", "framework", "environment"}
        if set(self.expected_digests) != required:
            raise ValueError(f"variant expected_digests must contain exactly {sorted(required)}")
        _require_digest(
            self.expected_digests["variant_manifest"], name="variant manifest digest"
        )
        _require_digest(
            self.expected_digests["resolved_runner"], name="resolved runner digest"
        )
        _require_digest(self.expected_digests["framework"], name="framework digest")
        if not self.variant_id or not self.expected_digests["environment"]:
            raise ValueError("variant ID and environment identity are required")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WorkerVariant":
        data = _strict_mapping(value, name="variant")
        _reject_unknown(
            data,
            {"variant_id", "variant_manifest", "resolved_runner", "expected_digests"},
            name="variant",
        )
        return cls(
            variant_id=str(data["variant_id"]),
            variant_manifest=str(data["variant_manifest"]),
            resolved_runner=str(data["resolved_runner"]),
            expected_digests={
                str(key): str(item)
                for key, item in _strict_mapping(data["expected_digests"], name="expected_digests").items()
            },
        )


@dataclass(frozen=True)
class WorkerCandidate:
    candidate_id: str
    kind: Literal["generated", "noop", "random_valid"] = "generated"
    seal: str | None = None
    policy: str | None = None
    policy_digest: str | None = None
    context_digest: str | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("worker candidate ID is required")
        if self.kind not in {"generated", "noop", "random_valid"}:
            raise ValueError(f"unknown worker candidate kind: {self.kind}")
        if self.kind == "generated" and not all(
            (self.policy, self.policy_digest, self.context_digest)
        ):
            raise ValueError("generated worker candidates require policy and digests")
        if self.kind != "generated" and any((self.seal, self.policy, self.policy_digest)):
            raise ValueError("built-in candidates must not carry generated policy paths")
        if self.policy is not None and not self.policy.startswith("/inputs/candidate/"):
            raise ValueError("candidate policy must be beneath /inputs/candidate")
        if self.seal is not None and not self.seal.startswith("/inputs/candidate/"):
            raise ValueError("candidate seal must be beneath /inputs/candidate")
        if self.policy is not None:
            _require_sandbox_path(
                self.policy, "/inputs/candidate", name="candidate policy"
            )
            _require_digest(self.policy_digest, name="candidate policy digest")
        if self.seal is not None:
            _require_sandbox_path(self.seal, "/inputs/candidate", name="candidate seal")
        if self.context_digest is not None:
            _require_digest(self.context_digest, name="candidate context digest")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WorkerCandidate":
        data = _strict_mapping(value, name="candidate")
        _reject_unknown(
            data,
            {"candidate_id", "kind", "seal", "policy", "policy_digest", "context_digest"},
            name="candidate",
        )
        return cls(**data)


@dataclass(frozen=True)
class WorkerValidation:
    runtime_policy_interface: str
    interface_digest: str
    expected_framework_digest: str
    expected_environment_id: str
    probe_seed: int = 0
    probe_batch_sizes: tuple[int, ...] = (1, 4)
    require_jit: bool = True

    def __post_init__(self) -> None:
        if not self.runtime_policy_interface.startswith("/inputs/"):
            raise ValueError("runtime policy interface must be beneath /inputs")
        if not self.probe_batch_sizes or any(item <= 0 for item in self.probe_batch_sizes):
            raise ValueError("validation probe batch sizes must be positive")
        _require_sandbox_path(
            self.runtime_policy_interface,
            "/inputs",
            name="runtime policy interface",
        )
        _require_digest(self.interface_digest, name="runtime policy interface digest")
        _require_digest(self.expected_framework_digest, name="validation framework digest")
        if not self.expected_environment_id:
            raise ValueError("validation environment identity is required")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WorkerValidation":
        data = _strict_mapping(value, name="validation")
        _reject_unknown(
            data,
            {
                "runtime_policy_interface",
                "interface_digest",
                "expected_framework_digest",
                "expected_environment_id",
                "probe_seed",
                "probe_batch_sizes",
                "require_jit",
            },
            name="validation",
        )
        if "probe_batch_sizes" in data:
            data["probe_batch_sizes"] = tuple(int(item) for item in data["probe_batch_sizes"])
        return cls(**data)


@dataclass(frozen=True)
class WorkerEvaluation:
    evaluation_id: str
    episodes: int
    num_envs: int
    horizon: int
    discount: float
    reward_schedule_step: int
    reset_seeds: tuple[int, ...]
    policy_seeds: tuple[int, ...]
    primary_score: Mapping[str, str]
    excluded_reward_terms: tuple[str, ...] = ()
    success_threshold: float | None = None
    retain_trajectories: Literal["none", "sampled", "full"] = "sampled"
    sampled_trajectory_count: int = 4

    def __post_init__(self) -> None:
        if not self.evaluation_id:
            raise ValueError("evaluation_id is required")
        if self.episodes <= 0 or self.num_envs <= 0 or self.horizon <= 0:
            raise ValueError("evaluation episodes, num_envs, and horizon must be positive")
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("evaluation discount must be in (0, 1]")
        if self.reward_schedule_step < 0:
            raise ValueError("reward_schedule_step must be nonnegative")
        if len(self.reset_seeds) != self.episodes or len(self.policy_seeds) != self.episodes:
            raise ValueError("evaluation seed arrays must contain one seed per episode")
        if any(seed < 0 or seed > 2**32 - 1 for seed in (*self.reset_seeds, *self.policy_seeds)):
            raise ValueError("evaluation seeds must fit uint32")
        if set(self.primary_score) != {"stream", "reducer"}:
            raise ValueError("primary_score must contain exactly stream and reducer")
        stream = self.primary_score["stream"]
        if stream != "global" and not stream.startswith("type:"):
            raise ValueError("primary score stream must be global or type:<name>")
        if self.primary_score["reducer"] not in {
            "episode_sum",
            "discounted_episode_sum",
        }:
            raise ValueError("unknown primary score reducer")
        if self.retain_trajectories not in {"none", "sampled", "full"}:
            raise ValueError("unknown trajectory retention mode")
        if self.sampled_trajectory_count < 0:
            raise ValueError("sampled_trajectory_count must be nonnegative")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "WorkerEvaluation":
        data = _strict_mapping(value, name="evaluation")
        _reject_unknown(
            data,
            {
                "evaluation_id",
                "episodes",
                "num_envs",
                "horizon",
                "discount",
                "reward_schedule_step",
                "reset_seeds",
                "policy_seeds",
                "primary_score",
                "excluded_reward_terms",
                "success_threshold",
                "retain_trajectories",
                "sampled_trajectory_count",
            },
            name="evaluation",
        )
        data["excluded_reward_terms"] = tuple(data.get("excluded_reward_terms", ()))
        data["reset_seeds"] = tuple(int(item) for item in data["reset_seeds"])
        data["policy_seeds"] = tuple(int(item) for item in data["policy_seeds"])
        data["primary_score"] = {
            str(key): str(item)
            for key, item in _strict_mapping(data["primary_score"], name="primary_score").items()
        }
        return cls(**data)


@dataclass(frozen=True)
class SymbolicWorkerRequestV1:
    request_id: str
    operation: WorkerOperation
    candidate: WorkerCandidate
    outputs: WorkerOutputs
    validation: WorkerValidation | None = None
    variant: WorkerVariant | None = None
    evaluation: WorkerEvaluation | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"worker request schema_version must be {SCHEMA_VERSION}")
        if self.operation == "validate":
            if self.validation is None or self.variant is not None or self.evaluation is not None:
                raise ValueError("validate requests require only a validation block")
            if self.candidate.kind != "generated" or self.candidate.seal is not None:
                raise ValueError("validate requests require an unsealed generated candidate")
        elif self.operation == "evaluate":
            if self.variant is None or self.evaluation is None or self.validation is not None:
                raise ValueError("evaluate requests require variant and evaluation blocks")
            if not self.candidate.context_digest:
                raise ValueError("evaluation candidates require a context digest")
            if self.candidate.kind == "generated" and not self.candidate.seal:
                raise ValueError("generated evaluation candidates require a seal")
        else:
            raise ValueError(f"unknown worker operation: {self.operation}")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        if self.validation is not None:
            value["validation"]["probe_batch_sizes"] = list(self.validation.probe_batch_sizes)
        if self.evaluation is not None:
            value["evaluation"]["reset_seeds"] = list(self.evaluation.reset_seeds)
            value["evaluation"]["policy_seeds"] = list(self.evaluation.policy_seeds)
        return {key: item for key, item in value.items() if item is not None}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SymbolicWorkerRequestV1":
        data = _strict_mapping(value, name="worker request")
        _reject_unknown(
            data,
            {
                "schema_version",
                "request_id",
                "operation",
                "candidate",
                "outputs",
                "validation",
                "variant",
                "evaluation",
            },
            name="worker request",
        )
        _require_version(data, name="worker request")
        operation = str(data["operation"])
        return cls(
            schema_version=int(data["schema_version"]),
            request_id=str(data["request_id"]),
            operation=operation,  # type: ignore[arg-type]
            candidate=WorkerCandidate.from_dict(data["candidate"]),
            outputs=WorkerOutputs.from_dict(data["outputs"]),
            validation=(
                WorkerValidation.from_dict(data["validation"])
                if "validation" in data
                else None
            ),
            variant=WorkerVariant.from_dict(data["variant"]) if "variant" in data else None,
            evaluation=(
                WorkerEvaluation.from_dict(data["evaluation"])
                if "evaluation" in data
                else None
            ),
        )


@dataclass(frozen=True)
class WorkerError:
    code: str
    phase: str
    message: str
    traceback: str | None = None


@dataclass(frozen=True)
class SymbolicWorkerResultV1:
    request_id: str
    operation: WorkerOperation
    status: WorkerStatus
    request_digest: str
    candidate_digest: str | None
    runtime: Mapping[str, Any]
    validation: Mapping[str, Any]
    evaluation: Mapping[str, Any] | None
    artifacts: tuple[Mapping[str, Any], ...]
    timing: Mapping[str, Any]
    error: WorkerError | None = None
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"worker result schema_version must be {SCHEMA_VERSION}")
        if self.operation not in {"validate", "evaluate"}:
            raise ValueError(f"unknown worker result operation: {self.operation}")
        if self.status not in {
            "completed",
            "invalid_request",
            "digest_mismatch",
            "invalid_policy",
            "rollout_failed",
            "internal_error",
        }:
            raise ValueError(f"unknown worker result status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["artifacts"] = [dict(item) for item in self.artifacts]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SymbolicWorkerResultV1":
        data = _strict_mapping(value, name="worker result")
        _reject_unknown(
            data,
            {
                "schema_version",
                "request_id",
                "operation",
                "status",
                "request_digest",
                "candidate_digest",
                "runtime",
                "validation",
                "evaluation",
                "artifacts",
                "timing",
                "error",
            },
            name="worker result",
        )
        _require_version(data, name="worker result")
        error = data.get("error")
        if error is not None:
            error_data = _strict_mapping(error, name="worker error")
            _reject_unknown(error_data, {"code", "phase", "message", "traceback"}, name="worker error")
            error = WorkerError(**error_data)
        return cls(
            schema_version=int(data["schema_version"]),
            request_id=str(data["request_id"]),
            operation=str(data["operation"]),  # type: ignore[arg-type]
            status=str(data["status"]),  # type: ignore[arg-type]
            request_digest=str(data["request_digest"]),
            candidate_digest=(str(data["candidate_digest"]) if data.get("candidate_digest") else None),
            runtime=_strict_mapping(data.get("runtime", {}), name="runtime"),
            validation=_strict_mapping(data.get("validation", {}), name="validation"),
            evaluation=(
                _strict_mapping(data["evaluation"], name="evaluation")
                if data.get("evaluation") is not None
                else None
            ),
            artifacts=tuple(
                _strict_mapping(item, name="artifact") for item in data.get("artifacts", ())
            ),
            timing=_strict_mapping(data.get("timing", {}), name="timing"),
            error=error,
        )


__all__ = [
    "SCHEMA_VERSION",
    "SandboxCapture",
    "SandboxEnvironment",
    "SandboxLaunchSpecV1",
    "SandboxMount",
    "SandboxProcessResult",
    "SandboxResources",
    "SymbolicWorkerRequestV1",
    "SymbolicWorkerResultV1",
    "WorkerCandidate",
    "WorkerError",
    "WorkerEvaluation",
    "WorkerOutputs",
    "WorkerValidation",
    "WorkerVariant",
]
