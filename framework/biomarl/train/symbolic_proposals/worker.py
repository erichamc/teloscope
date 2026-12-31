# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Internal sandbox worker for synthetic validation and rollout evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback as traceback_module
from typing import Any, Mapping

import jax

from .artifacts import atomic_write_json, digest_path, digest_value, load_json
from .policy_api import load_policy_module, validate_policy_module
from .protocol import (
    SymbolicWorkerRequestV1,
    SymbolicWorkerResultV1,
    WorkerError,
)


class _DigestMismatch(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mount_map() -> dict[str, str]:
    raw = os.environ.get("BIOMARL_SYMBOLIC_MOUNT_MAP")
    if not raw:
        return {}
    value = json.loads(raw)
    if not isinstance(value, Mapping):
        raise ValueError("BIOMARL_SYMBOLIC_MOUNT_MAP must be a mapping")
    return {str(key): str(item) for key, item in value.items()}


def _resolve(path: str) -> Path:
    for target, source in sorted(_mount_map().items(), key=lambda item: len(item[0]), reverse=True):
        if path == target or path.startswith(target.rstrip("/") + "/"):
            suffix = path[len(target) :].lstrip("/")
            return (Path(source) / suffix).resolve()
    return Path(path).resolve()


def _event(path: Path, event_type: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {"type": event_type, "timestamp": _now(), **fields}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def _verify(path: Path, expected: str, label: str) -> None:
    observed = digest_path(path)
    if observed != expected:
        raise _DigestMismatch(
            f"{label} digest mismatch: expected {expected}, observed {observed}"
        )


def _runtime_identity(expected: Mapping[str, str]) -> dict[str, Any]:
    identity_path = Path("/runtime/identity.json")
    if identity_path.is_file():
        identity = load_json(identity_path)
        if str(identity.get("framework_digest")) != str(expected.get("framework")):
            raise _DigestMismatch("evaluation image framework identity mismatch")
        if str(identity.get("environment_id")) != str(expected.get("environment")):
            raise _DigestMismatch("evaluation image environment identity mismatch")
        return identity
    if _mount_map():
        # Explicit local-process mode: its process result and runtime identity
        # record that the policy worker is not isolated production evidence.
        return {
            "framework_digest": expected.get("framework"),
            "environment_id": expected.get("environment"),
            "identity_source": "local-process-nonisolated",
            "isolation": False,
        }
    raise _DigestMismatch("production evaluation image lacks /runtime/identity.json")


def _validate_request(
    request: SymbolicWorkerRequestV1,
) -> tuple[dict[str, Any], tuple[Mapping[str, Any], ...], dict[str, Any]]:
    assert request.validation is not None
    policy_path = _resolve(str(request.candidate.policy))
    interface_path = _resolve(request.validation.runtime_policy_interface)
    _verify(policy_path, str(request.candidate.policy_digest), "policy")
    _verify(interface_path, request.validation.interface_digest, "runtime interface")
    runtime_identity = _runtime_identity(
        {
            "framework": request.validation.expected_framework_digest,
            "environment": request.validation.expected_environment_id,
        }
    )
    interface = load_json(interface_path)
    module = load_policy_module(policy_path, module_tag=request.request_id)
    validation = validate_policy_module(
        module,
        interface,
        context_digest=str(request.candidate.context_digest),
        probe_batch_sizes=request.validation.probe_batch_sizes,
        probe_seed=request.validation.probe_seed,
        require_jit=request.validation.require_jit,
    )
    return validation.to_dict(), (), runtime_identity


def _evaluate_request(
    request: SymbolicWorkerRequestV1,
) -> tuple[
    dict[str, Any],
    tuple[Mapping[str, Any], ...],
    dict[str, Any],
    dict[str, Any],
]:
    assert request.variant is not None and request.evaluation is not None
    manifest = _resolve(request.variant.variant_manifest)
    runner = _resolve(request.variant.resolved_runner)
    _verify(manifest, request.variant.expected_digests["variant_manifest"], "variant manifest")
    _verify(runner, request.variant.expected_digests["resolved_runner"], "resolved runner")
    variant = load_json(manifest)
    if str(variant.get("variant_id")) != request.variant.variant_id:
        raise _DigestMismatch("variant ID mismatch")
    fingerprints = variant.get("fingerprints", {})
    if not isinstance(fingerprints, Mapping):
        raise _DigestMismatch("variant fingerprints are missing")
    if str(fingerprints.get("framework")) != request.variant.expected_digests["framework"]:
        raise _DigestMismatch("variant framework fingerprint mismatch")
    if str(fingerprints.get("environment")) != request.variant.expected_digests["environment"]:
        raise _DigestMismatch("variant environment fingerprint mismatch")
    runtime_identity = _runtime_identity(request.variant.expected_digests)

    policy_path = None
    if request.candidate.kind == "generated":
        policy_path = _resolve(str(request.candidate.policy))
        seal_path = _resolve(str(request.candidate.seal))
        _verify(policy_path, str(request.candidate.policy_digest), "policy")
        seal = load_json(seal_path)
        if seal.get("status") != "sealed_valid":
            raise _DigestMismatch("candidate seal is not valid")
        seal_payload = dict(seal)
        recorded_seal_digest = seal_payload.pop("seal_digest", None)
        if recorded_seal_digest != digest_value(seal_payload):
            raise _DigestMismatch("candidate seal digest mismatch")
        if str(seal.get("policy_digest")) != request.candidate.policy_digest:
            raise _DigestMismatch("candidate seal policy digest mismatch")
        if str(seal.get("context_digest")) != request.candidate.context_digest:
            raise _DigestMismatch("candidate seal context digest mismatch")

    from .config import EvaluationConfig
    from .evaluate import evaluate_policy_in_process

    evaluation = request.evaluation
    config = EvaluationConfig(
        episodes=evaluation.episodes,
        num_envs=evaluation.num_envs,
        horizon=evaluation.horizon,
        discount=evaluation.discount,
        reward_schedule_step=evaluation.reward_schedule_step,
        reset_seeds=evaluation.reset_seeds,
        policy_seeds=evaluation.policy_seeds,
        excluded_reward_terms=evaluation.excluded_reward_terms,
        primary_stream=str(evaluation.primary_score["stream"]),
        primary_reducer=str(evaluation.primary_score["reducer"]),  # type: ignore[arg-type]
        success_threshold=evaluation.success_threshold,
        baselines=(),
        retain_trajectories=evaluation.retain_trajectories,
        sampled_trajectory_count=evaluation.sampled_trajectory_count,
        evaluation_id=evaluation.evaluation_id,
    )
    task_root = manifest.parents[2]
    artifacts = _resolve(request.outputs.artifacts)
    summary = evaluate_policy_in_process(
        resolved_runner=runner,
        task_root=task_root,
        policy_path=policy_path,
        candidate_kind=request.candidate.kind,
        candidate_id=request.candidate.candidate_id,
        context_digest=str(request.candidate.context_digest),
        config=config,
        artifact_directory=artifacts,
    )
    return summary["validation"], tuple(summary["artifacts"]), {
        "summary": summary,
        "episode_records": summary["episode_records"],
    }, runtime_identity


def _write_result(
    request: SymbolicWorkerRequestV1,
    *,
    request_digest: str,
    status: str,
    started_at: str,
    started: float,
    validation: Mapping[str, Any],
    evaluation: Mapping[str, Any] | None,
    artifacts: tuple[Mapping[str, Any], ...],
    runtime_extra: Mapping[str, Any] | None = None,
    error: WorkerError | None = None,
) -> SymbolicWorkerResultV1:
    finished = time.monotonic()
    result = SymbolicWorkerResultV1(
        request_id=request.request_id,
        operation=request.operation,
        status=status,  # type: ignore[arg-type]
        request_digest=request_digest,
        candidate_digest=request.candidate.policy_digest,
        runtime={
            "jax_backend": jax.default_backend(),
            "jax_version": jax.__version__,
            "jit": True,
            **dict(runtime_extra or {}),
        },
        validation=dict(validation),
        evaluation=dict(evaluation) if evaluation is not None else None,
        artifacts=artifacts,
        timing={
            "started_at": started_at,
            "finished_at": _now(),
            "elapsed_seconds": finished - started,
        },
        error=error,
    )
    atomic_write_json(_resolve(request.outputs.result), result.to_dict())
    return result


def run_worker(request_path: str | Path) -> int:
    started_at = _now()
    started = time.monotonic()
    request_file = Path(request_path).resolve()
    request_digest = digest_path(request_file)
    try:
        request = SymbolicWorkerRequestV1.from_dict(load_json(request_file))
    except Exception as exc:
        # A malformed request may not provide trustworthy output paths.
        print(f"invalid symbolic worker request: {type(exc).__name__}: {exc}", flush=True)
        return 2
    events = _resolve(request.outputs.events)
    _event(events, "worker.started", request_id=request.request_id, operation=request.operation)
    try:
        if request.operation == "validate":
            validation, artifacts, runtime_identity = _validate_request(request)
            status = "completed" if validation.get("status") == "valid" else "invalid_policy"
            _event(
                events,
                "validation.completed",
                candidate_id=request.candidate.candidate_id,
                status=validation.get("status"),
            )
            _write_result(
                request,
                request_digest=request_digest,
                status=status,
                started_at=started_at,
                started=started,
                validation=validation,
                evaluation=None,
                artifacts=artifacts,
                runtime_extra=runtime_identity,
            )
            _event(events, "worker.completed", status=status)
            return 0 if status == "completed" else 3

        validation, artifacts, evaluation, runtime_identity = _evaluate_request(request)
        _write_result(
            request,
            request_digest=request_digest,
            status="completed",
            started_at=started_at,
            started=started,
            validation=validation,
            evaluation=evaluation,
            artifacts=artifacts,
            runtime_extra=runtime_identity,
        )
        _event(
            events,
            "rollout.batch_completed",
            completed_episodes=request.evaluation.episodes if request.evaluation else 0,
            total_episodes=request.evaluation.episodes if request.evaluation else 0,
        )
        _event(events, "worker.completed", status="completed")
        return 0
    except Exception as exc:
        if isinstance(exc, _DigestMismatch):
            status, exit_code, phase = "digest_mismatch", 2, "digest"
        elif request.operation == "validate" or getattr(
            exc, "symbolic_policy_invalid", False
        ):
            status, exit_code, phase = "invalid_policy", 3, "validation"
        else:
            status, exit_code, phase = "rollout_failed", 4, "evaluation"
        trace = "".join(traceback_module.format_exception(type(exc), exc, exc.__traceback__))
        trace = trace[-16_384:]
        error = WorkerError(
            code=f"{phase}.{type(exc).__name__}",
            phase=phase,
            message=str(exc)[:2048],
            traceback=trace,
        )
        _write_result(
            request,
            request_digest=request_digest,
            status=status,
            started_at=started_at,
            started=started,
            validation={"status": "invalid", "diagnostics": [error.message]},
            evaluation=None,
            artifacts=(),
            error=error,
        )
        _event(events, "worker.completed", status=status, error_code=error.code)
        return exit_code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal BioMARL symbolic-policy worker")
    parser.add_argument("--request", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return run_worker(args.request)


if __name__ == "__main__":  # pragma: no cover - exercised through subprocess tests
    raise SystemExit(main())


__all__ = ["main", "run_worker"]
