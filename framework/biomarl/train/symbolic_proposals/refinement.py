# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Opt-in closed-loop symbolic policy generation and rollout refinement."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import shutil
from typing import Any, Mapping

from .artifacts import (
    ProposalRun,
    atomic_write_json,
    create_proposal_run,
    digest_path,
    digest_value,
    load_candidate_seal,
    load_json,
    utc_now,
    validate_artifact_id,
)
from .backends import ProposalBackend
from .config import EvaluationConfig, RefinementLoopConfig
from .context import TaskContext, persist_task_context
from .evaluate import EvaluationPublication, evaluate_sealed_proposals, _resolve_evaluation_config
from .pipeline import (
    ProposalBatch,
    SealedCandidate,
    SummaryArtifact,
    load_summary_artifact,
    propose_symbolic_policies,
    summarize_task,
    validate_and_seal_proposals,
)
from .sandbox import SandboxBackend


@dataclass(frozen=True)
class RefinementRound:
    round_index: int
    round_id: str
    proposal_batch: ProposalBatch
    sealed_candidates: tuple[SealedCandidate, ...]
    evaluation: EvaluationPublication
    generation_feedback_digest: str | None
    prior_results_path: Path | None
    prior_results_digest: str | None
    feedback_source_path: Path


@dataclass(frozen=True)
class RefinementLoopResult:
    proposal_run: ProposalRun
    summary: SummaryArtifact | None
    rounds: tuple[RefinementRound, ...]
    best_candidate: Mapping[str, Any] | None
    manifest_path: Path
    heldout_evaluation: EvaluationPublication | None = None


def _resolve_loop_run(
    context: TaskContext,
    backend: ProposalBackend,
    proposal_run: ProposalRun | None,
) -> ProposalRun:
    backend_run = getattr(backend, "proposal_run", None)
    if backend_run is not None and not isinstance(backend_run, ProposalRun):
        raise TypeError("backend.proposal_run must be a ProposalRun")
    if proposal_run is not None and backend_run is not None:
        if proposal_run.root != backend_run.root:
            raise ValueError("proposal backend is bound to a different proposal run")
    run = proposal_run or backend_run or create_proposal_run(context.binding)
    if run.binding.variant_digest != context.binding.variant_digest:
        raise ValueError("proposal run and task context refer to different variants")
    persist_task_context(context, run)
    return run


def _round_evaluation_config(
    base: EvaluationConfig,
    round_id: str,
) -> EvaluationConfig:
    evaluation_id = (
        round_id if base.evaluation_id is None else f"{base.evaluation_id}-{round_id}"
    )
    validate_artifact_id(evaluation_id, field="round evaluation_id")
    return replace(base, evaluation_id=evaluation_id)


def _candidate_feedback_records(
    batch: ProposalBatch,
    sealed: tuple[SealedCandidate, ...],
    comparison: Mapping[str, Any],
) -> list[dict[str, Any]]:
    statuses = {item.candidate_id: item.status for item in sealed}
    summaries = comparison.get("candidates", {})
    failures = comparison.get("failures", {})
    summaries = summaries if isinstance(summaries, Mapping) else {}
    failures = failures if isinstance(failures, Mapping) else {}
    records = []
    for candidate in batch.candidates:
        metadata = load_json(candidate.root / "candidate.json")
        attempt = int(metadata.get("attempt", candidate.attempt))
        response = load_json(
            candidate.root / "source_attempts" / f"attempt-{attempt:03d}.json"
        )
        seal_path = candidate.root / "seal.json"
        seal = load_json(seal_path) if seal_path.is_file() else None
        records.append(
            {
                "candidate_id": candidate.candidate_id,
                "validation_status": statuses.get(
                    candidate.candidate_id, str(metadata.get("status", "unknown"))
                ),
                "attempt": attempt,
                "policy_source": (candidate.root / "policy.py").read_text(encoding="utf-8"),
                "policy_digest": seal.get("policy_digest") if seal is not None else None,
                "seal_digest": seal.get("seal_digest") if seal is not None else None,
                "strategy": response.get("strategy"),
                "rationale_by_type": response.get("rationale_by_type"),
                "expected_reward_mechanism": response.get("expected_reward_mechanism"),
                "assumptions": response.get("assumptions", []),
                "known_limitations": response.get("known_limitations", []),
                "evaluation_result": _compact_evaluation_summary(
                    summaries.get(candidate.candidate_id)
                ),
                "evaluation_failure": failures.get(candidate.candidate_id),
            }
        )
    return records


def _compact_evaluation_summary(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    omitted = {
        "artifacts",
        "candidate_id",
        "candidate_kind",
        "episode_records",
        "evaluation_config",
        "trajectory_records",
    }
    return {str(key): item for key, item in value.items() if key not in omitted}


def _feedback_source_record(
    *,
    round_index: int,
    round_id: str,
    batch: ProposalBatch,
    sealed: tuple[SealedCandidate, ...],
    evaluation_config: EvaluationConfig,
    publication: EvaluationPublication,
) -> dict[str, Any]:
    comparison = publication.comparison
    summaries = comparison.get("candidates", {})
    summaries = summaries if isinstance(summaries, Mapping) else {}
    baselines = {
        str(candidate_id): _compact_evaluation_summary(summary)
        for candidate_id, summary in summaries.items()
        if str(candidate_id).startswith("baseline-")
    }
    return {
        "schema_version": 1,
        "round_index": round_index,
        "round_id": round_id,
        "proposal_run_id": batch.proposal_run.proposal_run_id,
        "proposal_manifest_digest": digest_path(batch.manifest_path),
        "evaluation_id": publication.evaluation_id,
        "comparison_digest": digest_path(publication.root / "comparison.json"),
        "evaluation_config": evaluation_config.to_dict(),
        "evaluation": {
            "primary_score": comparison.get("primary_score"),
            "paired_reset_seeds": comparison.get("paired_reset_seeds"),
            "execution": comparison.get("execution"),
            "ranking": comparison.get("ranking"),
            "baselines": baselines,
            "failures": comparison.get("failures", {}),
            "omitted_from_prompt_feedback": [
                "redundant per-candidate evaluation config",
                "artifact path/size/digest listings (source comparison digest is retained)",
            ],
            "next_round_evidence": (
                "The trusted controller may copy exact policies, episode records, and "
                "retained trajectories into the next round's sealed prior-results "
                "snapshot. Retained trajectories include pre-action observation and "
                "TF histories plus renderer-compatible full-state Trajectory archives."
            ),
            "stage_boundary": (
                "The evaluator made no model call. These published results are being "
                "exported by the trusted refinement controller after evaluation completed."
            ),
        },
        "policies": _candidate_feedback_records(batch, sealed, comparison),
    }


def _selected_feedback_records(
    records: list[Mapping[str, Any]],
    *,
    scope: str,
) -> list[Mapping[str, Any]]:
    if not records:
        return []
    if scope == "incumbent_and_latest":
        best = _best_generated_candidate(records)
        best_round = best["round_id"] if best else None
        return [record for record in records if record is records[-1] or record["round_id"] == best_round]
    return records[-1:] if scope == "previous_round" else records


def _copy_snapshot_file(
    source: Path,
    destination: Path,
    *,
    source_round_id: str,
    category: str,
    inventory: list[dict[str, Any]],
    snapshot_root: Path,
    required: bool = False,
) -> None:
    if source.is_symlink() or not source.is_file():
        if required:
            raise ValueError(f"required prior-results evidence is missing: {source.name}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    inventory.append(
        {
            "path": destination.relative_to(snapshot_root).as_posix(),
            "digest": digest_path(destination),
            "bytes": destination.stat().st_size,
            "source_round_id": source_round_id,
            "category": category,
        }
    )


def _verify_any_candidate_seal(candidate_root: Path) -> Mapping[str, Any]:
    seal = load_json(candidate_root / "seal.json")
    payload = dict(seal)
    recorded_digest = payload.pop("seal_digest", None)
    if recorded_digest != digest_value(payload):
        raise ValueError(f"candidate seal digest mismatch: {candidate_root.name}")
    if str(seal.get("policy_digest")) != digest_path(candidate_root / "policy.py"):
        raise ValueError(f"candidate policy digest mismatch: {candidate_root.name}")
    if seal.get("status") == "sealed_valid":
        load_candidate_seal(candidate_root)
    return seal


def _verify_evaluation_target_artifacts(
    target_root: Path,
    expected_summary: Mapping[str, Any],
) -> tuple[Path, ...]:
    result_path = target_root / "result.json"
    result = load_json(result_path)
    declared = result.get("artifacts")
    if not isinstance(declared, list):
        raise ValueError(f"evaluation target artifacts are missing: {target_root.name}")
    evaluation = result.get("evaluation")
    if (
        result.get("status") != "completed"
        or not isinstance(evaluation, Mapping)
        or evaluation.get("summary") != expected_summary
    ):
        raise ValueError(f"evaluation target summary mismatch: {target_root.name}")
    expected = {
        "artifacts/episodes.jsonl",
        "artifacts/trajectories.jsonl",
        "artifacts/trajectory_schema.json",
        "artifacts/renderer_trajectory_index.json",
    }
    declared_paths: dict[str, Mapping[str, Any]] = {}
    observed = set()
    for item in declared:
        if not isinstance(item, Mapping):
            raise ValueError(f"invalid evaluation artifact record: {target_root.name}")
        relative = str(item.get("path"))
        if relative in declared_paths:
            raise ValueError(f"duplicate evaluation artifact: {relative}")
        declared_paths[relative] = item
        if relative not in expected:
            continue
        source = target_root / relative
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"evaluation artifact is missing: {relative}")
        if source.stat().st_size != int(item.get("bytes", -1)):
            raise ValueError(f"evaluation artifact size mismatch: {relative}")
        if digest_path(source) != str(item.get("digest")):
            raise ValueError(f"evaluation artifact digest mismatch: {relative}")
        observed.add(relative)
    if observed != expected:
        raise ValueError(
            f"evaluation target is missing required evidence: {sorted(expected - observed)}"
        )
    renderer_index = load_json(
        target_root / "artifacts" / "renderer_trajectory_index.json"
    )
    renderer_files = renderer_index.get("files")
    if not isinstance(renderer_files, list):
        raise ValueError("renderer trajectory index must contain a files list")
    renderer_paths: list[Path] = []
    for record in renderer_files:
        if not isinstance(record, Mapping):
            raise ValueError("renderer trajectory index contains an invalid record")
        relative = Path("artifacts") / str(record.get("path", ""))
        relative_text = relative.as_posix()
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or relative.parts[:2] != ("artifacts", "renderer_trajectories")
        ):
            raise ValueError(f"invalid renderer trajectory path: {relative}")
        declaration = declared_paths.get(relative_text)
        if declaration is None:
            raise ValueError(
                f"renderer trajectory is absent from worker artifacts: {relative}"
            )
        source = target_root / relative
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"renderer trajectory is missing: {relative}")
        expected_digest = str(record.get("digest"))
        expected_bytes = int(record.get("bytes", -1))
        if (
            digest_path(source) != expected_digest
            or source.stat().st_size != expected_bytes
            or str(declaration.get("digest")) != expected_digest
            or int(declaration.get("bytes", -1)) != expected_bytes
        ):
            raise ValueError(f"renderer trajectory evidence mismatch: {relative}")
        renderer_paths.append(relative)
    return tuple(
        [Path(item) for item in sorted(expected)]
        + sorted(renderer_paths, key=lambda item: item.as_posix())
    )


def _create_prior_results_snapshot(
    run: ProposalRun,
    records: list[Mapping[str, Any]],
    *,
    scope: str,
    target_round_index: int,
    round_root: Path,
) -> tuple[str | None, str | None]:
    selected = _selected_feedback_records(records, scope=scope)
    if not selected:
        return None, None
    snapshot_root = round_root / "prior_results"
    if snapshot_root.exists():
        record_path = round_root / "round.json"
        if record_path.exists():
            record = load_json(record_path)
            if record.get("prior_results_digest") != digest_path(snapshot_root):
                raise ValueError("prior-results resume digest mismatch")
            return snapshot_root.relative_to(run.root).as_posix(), record["prior_results_digest"]
        # No published round record: preserve the interrupted copy and rebuild.
        snapshot_root.rename(round_root / ("interrupted-prior-results-" + str(len(list(round_root.iterdir())))))
    snapshot_root.mkdir(parents=False, exist_ok=False)
    inventory: list[dict[str, Any]] = []
    for record in selected:
        source_round_id = validate_artifact_id(
            str(record["round_id"]), field="feedback source round_id"
        )
        source_round_root = run.root / "rounds" / source_round_id
        source_round_record = load_json(source_round_root / "round.json")
        feedback_source = source_round_root / "feedback_source.json"
        if digest_path(feedback_source) != str(
            source_round_record.get("feedback_source_digest")
        ):
            raise ValueError(f"feedback source digest mismatch for {source_round_id}")
        destination_root = snapshot_root / source_round_id
        _copy_snapshot_file(
            feedback_source,
            destination_root / "feedback_source.json",
            source_round_id=source_round_id,
            category="round_feedback",
            inventory=inventory,
            snapshot_root=snapshot_root,
            required=True,
        )
        proposal_manifest = source_round_root / "proposal_manifest.json"
        if digest_path(proposal_manifest) != str(record["proposal_manifest_digest"]):
            raise ValueError(f"proposal manifest digest mismatch for {source_round_id}")
        _copy_snapshot_file(
            proposal_manifest,
            destination_root / "proposal_manifest.json",
            source_round_id=source_round_id,
            category="proposal_manifest",
            inventory=inventory,
            snapshot_root=snapshot_root,
            required=True,
        )

        for policy in record.get("policies", ()):
            if not isinstance(policy, Mapping):
                continue
            candidate_id = validate_artifact_id(
                str(policy["candidate_id"]), field="feedback candidate_id"
            )
            candidate_root = run.candidate_root(candidate_id)
            seal = _verify_any_candidate_seal(candidate_root)
            if seal.get("seal_digest") != policy.get("seal_digest"):
                raise ValueError(f"feedback seal digest mismatch for {candidate_id}")
            candidate_destination = destination_root / "policies" / candidate_id
            for filename in (
                "policy.py",
                "strategy.md",
                "rationale.md",
                "assumptions.json",
                "candidate.json",
                "validation.json",
                "seal.json",
            ):
                _copy_snapshot_file(
                    candidate_root / filename,
                    candidate_destination / filename,
                    source_round_id=source_round_id,
                    category="policy",
                    inventory=inventory,
                    snapshot_root=snapshot_root,
                    required=True,
                )

        evaluation_id = validate_artifact_id(
            str(record["evaluation_id"]), field="feedback evaluation_id"
        )
        evaluation_root = run.evaluations_root / evaluation_id
        comparison_path = evaluation_root / "comparison.json"
        if digest_path(comparison_path) != str(record["comparison_digest"]):
            raise ValueError(f"comparison digest mismatch for {source_round_id}")
        evaluation_destination = destination_root / "evaluation"
        for filename in ("comparison.json", "evaluation_config.json"):
            _copy_snapshot_file(
                evaluation_root / filename,
                evaluation_destination / filename,
                source_round_id=source_round_id,
                category="evaluation_summary",
                inventory=inventory,
                snapshot_root=snapshot_root,
                required=True,
            )
        comparison = load_json(comparison_path)
        candidate_summaries = comparison.get("candidates", {})
        target_ids = (
            {str(value) for value in candidate_summaries}
            if isinstance(candidate_summaries, Mapping)
            else set()
        )
        for target_id in sorted(target_ids):
            validate_artifact_id(target_id, field="evaluation target_id")
            target_root = evaluation_root / "candidates" / target_id
            target_destination = evaluation_destination / "targets" / target_id
            expected_summary = candidate_summaries[target_id]
            if not isinstance(expected_summary, Mapping):
                raise ValueError(
                    f"evaluation summary is invalid for target {target_id}"
                )
            target_artifacts = _verify_evaluation_target_artifacts(
                target_root,
                expected_summary,
            )
            for relative in (Path("result.json"), *target_artifacts):
                destination_relative = (
                    relative.relative_to("artifacts")
                    if relative.parts[0] == "artifacts"
                    else relative
                )
                _copy_snapshot_file(
                    target_root / relative,
                    target_destination / destination_relative,
                    source_round_id=source_round_id,
                    category=(
                        "renderer_trajectory"
                        if "renderer_trajectories" in relative.parts
                        else "trajectory"
                        if relative.name.endswith("jsonl")
                        else "evaluation_result"
                    ),
                    inventory=inventory,
                    snapshot_root=snapshot_root,
                    required=True,
                )
    manifest = {
        "schema_version": 1,
        "target_round_index": target_round_index,
        "feedback_scope": scope,
        "source_round_ids": [str(item["round_id"]) for item in selected],
        "files": sorted(inventory, key=lambda item: item["path"]),
        "safety_boundary": {
            "contains_only_published_evidence": True,
            "excluded": [
                "evaluation inputs and worker requests",
                "task/runtime source",
                "launch records and credentials",
            ],
        },
    }
    atomic_write_json(snapshot_root / "manifest.json", manifest)
    snapshot_digest = digest_path(snapshot_root)
    artifact = snapshot_root.relative_to(run.root).as_posix()
    for path in snapshot_root.rglob("*"):
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(snapshot_root, 0o555)
    return artifact, snapshot_digest


def _generation_feedback(
    records: list[Mapping[str, Any]],
    *,
    scope: str,
    target_round_index: int,
    prior_results_artifact: str,
    prior_results_digest: str,
) -> dict[str, Any] | None:
    selected = _selected_feedback_records(records, scope=scope)
    if not selected:
        return None
    return {
        "schema_version": 2,
        "feedback_scope": scope,
        "target_round_index": target_round_index,
        "source_round_ids": [str(item["round_id"]) for item in selected],
        "prior_results": {
            "manifest_path": "../prior-results/manifest.json",
            "artifact": prior_results_artifact,
            "digest": prior_results_digest,
        },
        "rounds": [
            {
                "round_id": item["round_id"],
                "evaluation_id": item["evaluation_id"],
                "primary_score": item.get("evaluation", {}).get("primary_score"),
                "ranking": item.get("evaluation", {}).get("ranking"),
            }
            for item in selected
        ],
    }


def _best_generated_candidate(
    feedback_records: list[Mapping[str, Any]],
) -> dict[str, Any] | None:
    best = None
    for round_record in feedback_records:
        for policy in round_record.get("policies", ()):
            if not isinstance(policy, Mapping):
                continue
            result = policy.get("evaluation_result")
            if not isinstance(result, Mapping):
                continue
            statistics = result.get("primary_statistics")
            if not isinstance(statistics, Mapping):
                continue
            try:
                mean = float(statistics["mean"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(mean):
                continue
            candidate = {
                "candidate_id": str(policy["candidate_id"]),
                "round_id": str(round_record["round_id"]),
                "evaluation_id": str(round_record["evaluation_id"]),
                "primary_mean": mean,
                "policy_digest": policy.get("policy_digest"),
                "seal_digest": policy.get("seal_digest"),
            }
            if best is None or mean > float(best["primary_mean"]):
                best = candidate
    return best


def run_symbolic_policy_refinement_loop(
    context: TaskContext,
    proposal_backend: ProposalBackend,
    sandbox_backend: SandboxBackend,
    config: RefinementLoopConfig | None = None,
    *,
    proposal_run: ProposalRun | None = None,
    allow_nonisolated: bool = False,
    resume: bool = False,
) -> RefinementLoopResult:
    """Run exactly ``config.rounds`` generation/evaluation cycles.

    Evaluation and proposal execution remain separate sandbox launches. This
    trusted host-side controller exports a digest-recorded, read-only evidence
    snapshot only after each evaluation has atomically published.
    """

    config = config or RefinementLoopConfig()
    run = _resolve_loop_run(context, proposal_backend, proposal_run)
    for round_index in range(config.rounds):
        _round_evaluation_config(config.evaluation, f"round-{round_index:03d}")
    manifest_path = run.root / "loop_manifest.json"
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(manifest_path)
        previous = load_json(manifest_path)
        if previous.get("context_digest") != context.context_digest or previous.get("config") != config.to_dict():
            raise ValueError("refinement resume context or configuration mismatch")
    if (run.root / "proposal_manifest.json").exists():
        raise ValueError("a one-shot proposal batch already exists in this proposal run")
    rounds_root = run.root / "rounds"
    rounds_root.mkdir(parents=False, exist_ok=resume)

    loop_manifest: dict[str, Any] = {
        "schema_version": 1,
        "proposal_run_id": run.proposal_run_id,
        "status": "running",
        "created_at": utc_now(),
        "context_digest": context.context_digest,
        "summary_digest": None,
        "config": config.to_dict(),
        "rounds": [],
        "best_candidate": None,
    }
    atomic_write_json(manifest_path, loop_manifest)
    metadata = load_json(run.root / "metadata.json")
    metadata.update({"status": "refinement_loop_running", "workflow": "refinement_loop"})
    atomic_write_json(run.root / "metadata.json", metadata)

    summary = None
    if config.proposal.prompt_shape not in {
        "direct_from_context",
        "full_workspace_programmatic",
    }:
        try:
            summary = load_summary_artifact(run) if resume and (run.root / "task_summary.json").exists() else summarize_task(
                context,
                proposal_backend,
                config.summary,
                proposal_run=run,
            )
        except Exception as exc:
            loop_manifest.update(
                {
                    "status": "failed",
                    "failed_stage": "summary",
                    "failed_at": utc_now(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            atomic_write_json(manifest_path, loop_manifest)
            metadata = load_json(run.root / "metadata.json")
            metadata.update({"status": "refinement_loop_failed", "completed_rounds": 0})
            atomic_write_json(run.root / "metadata.json", metadata)
            raise
        else:
            loop_manifest["summary_digest"] = summary.summary_digest
            atomic_write_json(manifest_path, loop_manifest)

    evaluation_contract = _resolve_evaluation_config(config.evaluation, run.binding.resolved_runner)
    selection_objective = {
        "horizon": evaluation_contract.horizon,
        "stream": evaluation_contract.primary_stream,
        "reducer": evaluation_contract.primary_reducer,
        "discount": evaluation_contract.discount,
        "excluded_reward_terms": list(evaluation_contract.excluded_reward_terms),
    }
    feedback_records: list[Mapping[str, Any]] = []
    completed_rounds: list[RefinementRound] = []
    for round_index in range(config.rounds):
        round_id = f"round-{round_index:03d}"
        round_root = rounds_root / round_id
        round_root.mkdir(parents=False, exist_ok=resume)
        prior_results_artifact, prior_results_digest = (
            _create_prior_results_snapshot(
                run,
                feedback_records,
                scope=config.feedback_scope,
                target_round_index=round_index,
                round_root=round_root,
            )
        )
        generation_feedback = None
        if prior_results_artifact is not None:
            # Build the small prompt orientation from the same selected lineage;
            # this makes the snapshot path/digest explicit without embedding data.
            generation_feedback = _generation_feedback(
                feedback_records,
                scope=config.feedback_scope,
                target_round_index=round_index,
                prior_results_artifact=str(prior_results_artifact),
                prior_results_digest=str(prior_results_digest),
            )
        round_record: dict[str, Any] = {
            "schema_version": 1,
            "round_index": round_index,
            "round_id": round_id,
            "status": "proposal_running",
            "started_at": utc_now(),
            "generation_feedback_digest": (
                digest_value(generation_feedback)
                if generation_feedback is not None
                else None
            ),
            "generation_feedback_source_rounds": (
                generation_feedback.get("source_round_ids", [])
                if generation_feedback is not None
                else []
            ),
            "prior_results_artifact": prior_results_artifact,
            "prior_results_digest": prior_results_digest,
        }
        atomic_write_json(round_root / "round.json", round_record)
        try:
            batch = propose_symbolic_policies(
                context,
                summary,
                proposal_backend,
                config.proposal,
                proposal_run=run,
                batch_id=round_id,
                generation_feedback=generation_feedback,
                selection_objective=selection_objective,
                prior_results_artifact=prior_results_artifact,
                prior_results_digest=prior_results_digest,
            )
            round_record["status"] = "validation_running"
            round_record["proposal_manifest"] = (
                batch.manifest_path.relative_to(run.root).as_posix()
            )
            atomic_write_json(round_root / "round.json", round_record)
            sealed = validate_and_seal_proposals(
                batch,
                context,
                sandbox_backend,
                config.validation,
            )
            valid_candidate_ids = [
                item.candidate_id for item in sealed if item.status == "sealed_valid"
            ]
            round_record["status"] = "evaluation_running"
            round_record["candidates"] = [
                {
                    "candidate_id": item.candidate_id,
                    "status": item.status,
                    "seal_digest": item.seal.get("seal_digest"),
                }
                for item in sealed
            ]
            atomic_write_json(round_root / "round.json", round_record)
            evaluation_config = _round_evaluation_config(config.evaluation, round_id)
            publication = evaluate_sealed_proposals(
                run,
                valid_candidate_ids,
                evaluation_config,
                sandbox_backend,
                allow_nonisolated=allow_nonisolated,
                resume=resume,
            )
            feedback_source = _feedback_source_record(
                round_index=round_index,
                round_id=round_id,
                batch=batch,
                sealed=sealed,
                evaluation_config=evaluation_config,
                publication=publication,
            )
            feedback_source_path = round_root / "feedback_source.json"
            atomic_write_json(feedback_source_path, feedback_source)
            feedback_records.append(feedback_source)
            round_record.update(
                {
                    "status": "completed",
                    "completed_at": utc_now(),
                    "evaluation_id": publication.evaluation_id,
                    "evaluation": publication.root.relative_to(run.root).as_posix(),
                    "comparison_digest": digest_path(
                        publication.root / "comparison.json"
                    ),
                    "feedback_source": feedback_source_path.relative_to(
                        run.root
                    ).as_posix(),
                    "feedback_source_digest": digest_path(feedback_source_path),
                }
            )
            atomic_write_json(round_root / "round.json", round_record)
            completed_rounds.append(
                RefinementRound(
                    round_index=round_index,
                    round_id=round_id,
                    proposal_batch=batch,
                    sealed_candidates=sealed,
                    evaluation=publication,
                    generation_feedback_digest=batch.feedback_digest,
                    prior_results_path=(
                        run.root / batch.prior_results_artifact
                        if batch.prior_results_artifact is not None
                        else None
                    ),
                    prior_results_digest=batch.prior_results_digest,
                    feedback_source_path=feedback_source_path,
                )
            )
            loop_manifest["rounds"].append(dict(round_record))
            loop_manifest["best_candidate"] = _best_generated_candidate(
                feedback_records
            )
            atomic_write_json(manifest_path, loop_manifest)
            metadata = load_json(run.root / "metadata.json")
            metadata.update(
                {
                    "status": "refinement_loop_running",
                    "completed_rounds": len(completed_rounds),
                }
            )
            atomic_write_json(run.root / "metadata.json", metadata)
        except Exception as exc:
            round_record.update(
                {
                    "status": "failed",
                    "failed_at": utc_now(),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            atomic_write_json(round_root / "round.json", round_record)
            loop_manifest["rounds"].append(dict(round_record))
            loop_manifest.update(
                {
                    "status": "failed",
                    "failed_at": utc_now(),
                    "best_candidate": _best_generated_candidate(feedback_records),
                }
            )
            atomic_write_json(manifest_path, loop_manifest)
            metadata = load_json(run.root / "metadata.json")
            metadata.update(
                {
                    "status": "refinement_loop_failed",
                    "completed_rounds": len(completed_rounds),
                }
            )
            atomic_write_json(run.root / "metadata.json", metadata)
            raise

    best_candidate = _best_generated_candidate(feedback_records)
    heldout = None
    if best_candidate is not None and config.heldout_episodes:
        def heldout_seeds(used):
            excluded = set(used)
            result = []
            seed = (max(excluded) + 100_000_000) % 2**32
            while len(result) < config.heldout_episodes:
                if seed not in excluded:
                    result.append(seed)
                seed = (seed + 1) % 2**32
            return tuple(result)
        heldout_config = replace(
            config.evaluation, episodes=config.heldout_episodes,
            evaluation_id="final-heldout",
            reset_seeds=heldout_seeds(config.evaluation.resolved_reset_seeds()),
            policy_seeds=heldout_seeds(config.evaluation.resolved_policy_seeds()),
            retain_trajectories="none",
        )
        # Freeze the selection before evaluating. Never add this publication to
        # feedback_records or use its scores to pick another candidate.
        loop_manifest["best_candidate"] = best_candidate
        atomic_write_json(manifest_path, loop_manifest)
        heldout = evaluate_sealed_proposals(
            run, [best_candidate["candidate_id"]], heldout_config,
            sandbox_backend, allow_nonisolated=allow_nonisolated, resume=resume,
        )
        loop_manifest["heldout_evaluation"] = heldout.root.relative_to(run.root).as_posix()
    loop_manifest.update(
        {
            "status": "completed",
            "completed_at": utc_now(),
            "completed_rounds": len(completed_rounds),
            "best_candidate": best_candidate,
        }
    )
    atomic_write_json(manifest_path, loop_manifest)
    metadata = load_json(run.root / "metadata.json")
    metadata.update(
        {
            "status": "refinement_loop_completed",
            "completed_rounds": len(completed_rounds),
            "best_candidate": best_candidate,
        }
    )
    atomic_write_json(run.root / "metadata.json", metadata)
    return RefinementLoopResult(
        proposal_run=run,
        summary=summary,
        rounds=tuple(completed_rounds),
        best_candidate=best_candidate,
        manifest_path=manifest_path,
        heldout_evaluation=heldout,
    )


__all__ = [
    "RefinementLoopResult",
    "RefinementRound",
    "run_symbolic_policy_refinement_loop",
]
