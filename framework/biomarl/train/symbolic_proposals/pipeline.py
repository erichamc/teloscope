# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Open-loop summary, proposal, synthetic validation, and sealing stages."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from .artifacts import (
    ProposalRun,
    atomic_write_json,
    atomic_write_text,
    create_empty_staging,
    create_proposal_run,
    digest_path,
    digest_value,
    ensure_beneath,
    generate_id,
    load_json,
    load_candidate_seal,
    publish_staging,
    utc_now,
    validate_artifact_id,
)
from .backends import ProposalBackend
from .config import ProposalConfig, SummaryConfig, ValidationConfig
from .context import TaskContext, persist_task_context
from .prompts import (
    PROPOSAL_PROMPT_VERSION,
    PROPOSAL_RESPONSE_SCHEMA,
    STRATEGY_RESPONSE_SCHEMA,
    SUMMARY_RESPONSE_SCHEMA,
    render_direct_proposal_prompt,
    render_full_workspace_proposal_prompt,
    render_proposal_prompt,
    render_repair_prompt,
    render_strategy_prompt,
    render_summary_prompt,
    schema_digest,
)
from .protocol import (
    SandboxCapture,
    SandboxEnvironment,
    SandboxLaunchSpecV1,
    SandboxMount,
    SandboxResources,
    SymbolicWorkerRequestV1,
    SymbolicWorkerResultV1,
    WorkerCandidate,
    WorkerOutputs,
    WorkerValidation,
)
from .responses import (
    PolicyProposalResponse,
    ProposalQuery,
    ProposalResponse,
    StrategyResponse,
    TaskSummaryResponse,
    parse_policy_proposal,
    parse_strategy,
    parse_task_summary,
    proposal_coverage_warnings,
    summary_coverage_warnings,
)
from .sandbox import SandboxBackend, validate_launch_spec


@dataclass(frozen=True)
class SummaryArtifact:
    proposal_run: ProposalRun
    summary: TaskSummaryResponse
    summary_digest: str
    coverage_warnings: tuple[str, ...]
    call_directories: tuple[Path, ...]


@dataclass(frozen=True)
class CandidateProposal:
    candidate_id: str
    root: Path
    response: PolicyProposalResponse
    attempt: int


@dataclass
class ProposalBatch:
    proposal_run: ProposalRun
    context_digest: str
    summary_digest: str | None
    config: ProposalConfig
    candidates: list[CandidateProposal]
    backend: ProposalBackend
    manifest_path: Path
    batch_id: str | None = None
    feedback_digest: str | None = None
    prior_results_artifact: str | None = None
    prior_results_digest: str | None = None
    prior_results_access_mode: str | None = None


@dataclass(frozen=True)
class SealedCandidate:
    candidate_id: str
    root: Path
    status: str
    seal: Mapping[str, Any]


def load_summary_artifact(proposal_run: ProposalRun) -> SummaryArtifact:
    """Reload a completed summary without making another provider call."""

    value = load_json(proposal_run.root / "task_summary.json")
    summary_fields = {
        key: value[key]
        for key in (
            "task_summary_markdown",
            "per_type_interface_summary",
            "reward_objective_summary",
            "policy_constraints",
            "uncertainties_or_missing_context",
            "additional_source_requests",
        )
    }
    if "important_source_ids" in value:
        summary_fields["important_source_ids"] = value["important_source_ids"]
    else:
        summary_fields["important_source_paths"] = value["important_source_paths"]
    summary = parse_task_summary(summary_fields)
    recorded_digest = str(value.pop("summary_digest", ""))
    if recorded_digest != digest_value(value):
        raise ValueError("task summary artifact digest mismatch")
    call_root = proposal_run.root / "calls" / "summary"
    call_directories = tuple(
        path for path in sorted(call_root.iterdir()) if path.is_dir()
    ) if call_root.is_dir() else ()
    return SummaryArtifact(
        proposal_run=proposal_run,
        summary=summary,
        summary_digest=recorded_digest,
        coverage_warnings=tuple(str(item) for item in value.get("coverage_warnings", ())),
        call_directories=call_directories,
    )


def load_proposal_batch(
    proposal_run: ProposalRun,
    context: TaskContext,
    backend: ProposalBackend,
    *,
    batch_id: str | None = None,
    allow_sealed: bool = False,
) -> ProposalBatch:
    """Reload an unsealed proposal batch for validation in a later process."""

    manifest_path = _proposal_manifest_path(proposal_run, batch_id)
    manifest = load_json(manifest_path)
    if manifest.get("batch_id") != batch_id:
        raise ValueError("proposal manifest batch ID mismatch")
    if manifest.get("proposal_stage_complete") and not allow_sealed:
        raise ValueError("proposal batch is already sealed; evaluate it by candidate ID")
    if str(manifest.get("context_digest")) != context.context_digest:
        raise ValueError("proposal manifest context digest mismatch")
    config_data = manifest.get("proposal_config")
    if not isinstance(config_data, Mapping):
        raise ValueError("proposal manifest configuration is missing")
    config_values = dict(config_data)
    # Historical schema-v3/v4 artifacts exposed the now-removed read/search
    # refinement switch. Keep those artifacts readable without reintroducing
    # the option for new runs.
    config_values.pop("prior_results_access_mode", None)
    config = ProposalConfig(**config_values)
    expected_workspace_access = (
        "full_copy"
        if config.prompt_shape == "full_workspace_programmatic"
        else "curated"
    )
    recorded_workspace_access = str(
        manifest.get("workspace_access") or "curated"
    )
    if recorded_workspace_access != expected_workspace_access:
        raise ValueError("proposal manifest workspace access does not match its config")
    feedback_digest = (
        str(manifest["feedback_digest"])
        if manifest.get("feedback_digest") is not None
        else None
    )
    if feedback_digest is not None:
        feedback_record = load_json(manifest_path.parent / "generation_feedback.json")
        if str(feedback_record.get("feedback_digest")) != feedback_digest:
            raise ValueError("generation feedback recorded digest mismatch")
        if digest_value(feedback_record.get("payload")) != feedback_digest:
            raise ValueError("generation feedback artifact digest mismatch")
    prior_results_artifact = (
        str(manifest["prior_results_artifact"])
        if manifest.get("prior_results_artifact") is not None
        else None
    )
    prior_results_digest = (
        str(manifest["prior_results_digest"])
        if manifest.get("prior_results_digest") is not None
        else None
    )
    _verify_prior_results_snapshot(
        proposal_run,
        batch_id=batch_id,
        artifact=prior_results_artifact,
        expected_digest=prior_results_digest,
    )
    recorded_access_mode = manifest.get("prior_results_access_mode")
    if prior_results_artifact is None:
        if recorded_access_mode is not None:
            raise ValueError(
                "proposal manifest records prior-results access without a snapshot"
            )
        prior_results_access_mode = None
    else:
        # Schema-v3 manifests predate this explicit field and used read/search.
        prior_results_access_mode = str(recorded_access_mode or "read_search")
        if prior_results_access_mode not in {"read_search", "programmatic"}:
            raise ValueError("proposal manifest has an invalid prior-results access mode")
        if (
            int(manifest.get("schema_version", 0)) >= 5
            and prior_results_access_mode != "programmatic"
        ):
            raise ValueError("new proposal manifests require programmatic prior results")
    if config.prompt_shape in {"direct_from_context", "full_workspace_programmatic"}:
        if manifest.get("summary_digest") is not None:
            raise ValueError("no-summary proposal manifest must not contain a summary digest")
        summary_digest = None
    else:
        summary = load_summary_artifact(proposal_run)
        if str(manifest.get("summary_digest")) != summary.summary_digest:
            raise ValueError("proposal manifest summary digest mismatch")
        summary_digest = summary.summary_digest
    candidates = []
    records = manifest.get("candidates")
    if not isinstance(records, list):
        raise ValueError("proposal manifest candidates must be a list")
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("proposal candidate record must be a mapping")
        candidate_id = str(record["candidate_id"])
        root = proposal_run.candidate_root(candidate_id)
        if str(record.get("path")) != f"candidates/{candidate_id}":
            raise ValueError(f"candidate path mismatch for {candidate_id}")
        metadata = load_json(root / "candidate.json")
        if str(metadata.get("workspace_access") or "curated") != expected_workspace_access:
            raise ValueError(f"candidate workspace access mismatch for {candidate_id}")
        metadata_access_mode = metadata.get("prior_results_access_mode")
        if metadata_access_mode is None and prior_results_artifact is not None:
            metadata_access_mode = "read_search"
        if metadata_access_mode != prior_results_access_mode:
            raise ValueError(
                f"candidate prior-results access mode mismatch for {candidate_id}"
            )
        attempt = int(metadata.get("attempt", 0))
        response_path = root / "source_attempts" / f"attempt-{attempt:03d}.json"
        response = parse_policy_proposal(load_json(response_path))
        if (root / "policy.py").read_text(encoding="utf-8") != response.policy_source:
            raise ValueError(f"current policy source does not match attempt {attempt}")
        candidates.append(CandidateProposal(candidate_id, root, response, attempt))
    return ProposalBatch(
        proposal_run=proposal_run,
        context_digest=context.context_digest,
        summary_digest=summary_digest,
        config=config,
        candidates=candidates,
        backend=backend,
        manifest_path=manifest_path,
        batch_id=batch_id,
        feedback_digest=feedback_digest,
        prior_results_artifact=prior_results_artifact,
        prior_results_digest=prior_results_digest,
        prior_results_access_mode=prior_results_access_mode,
    )


def _proposal_manifest_path(run: ProposalRun, batch_id: str | None) -> Path:
    if batch_id is None:
        return run.root / "proposal_manifest.json"
    validated = validate_artifact_id(batch_id, field="batch_id")
    return run.root / "rounds" / validated / "proposal_manifest.json"


def _verify_prior_results_snapshot(
    run: ProposalRun,
    *,
    batch_id: str | None,
    artifact: str | None,
    expected_digest: str | None,
) -> Path | None:
    if (artifact is None) != (expected_digest is None):
        raise ValueError("prior-results artifact and digest must be supplied together")
    if artifact is None:
        return None
    if batch_id is None:
        raise ValueError("prior-results snapshots require a namespaced proposal batch")
    relative = PurePosixPath(artifact)
    expected = PurePosixPath("rounds", batch_id, "prior_results")
    if relative != expected:
        raise ValueError(
            f"prior-results artifact must be {expected.as_posix()!r}, got {artifact!r}"
        )
    snapshot = ensure_beneath(
        run.root / relative.as_posix(),
        run.root / "rounds",
        label="prior-results snapshot",
    )
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("prior-results snapshot is missing or is a symlink")
    if not (snapshot / "manifest.json").is_file():
        raise ValueError("prior-results snapshot manifest is missing")
    if digest_path(snapshot) != expected_digest:
        raise ValueError("prior-results snapshot digest mismatch")
    return snapshot


def _usage_diagnostics(
    query: ProposalQuery,
    response: ProposalResponse,
) -> dict[str, Any]:
    completed_commands: dict[str, Mapping[str, Any]] = {}
    agent_messages = []
    for event in response.events:
        if event.get("type") != "item.completed":
            continue
        item = event.get("item")
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "command_execution":
            identifier = str(item.get("id") or len(completed_commands))
            completed_commands[identifier] = item
        elif item.get("type") == "agent_message" and isinstance(item.get("text"), str):
            agent_messages.append(str(item["text"]))
    tool_output_bytes = sum(
        len(str(item.get("aggregated_output", "")).encode("utf-8"))
        for item in completed_commands.values()
    )
    usage = {str(key): value for key, value in response.usage.items()}
    warnings = []
    observed = {
        "max_tool_calls": len(completed_commands),
        "max_tool_output_bytes": tool_output_bytes,
        "max_cumulative_input_tokens": int(usage.get("input_tokens", 0) or 0),
        "max_output_tokens": int(usage.get("output_tokens", 0) or 0),
    }
    for name, limit in query.usage_limits.items():
        if observed.get(name, 0) > int(limit):
            warnings.append(
                {
                    "metric": name,
                    "observed": observed[name],
                    "limit": int(limit),
                }
            )
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    cached_tokens = int(usage.get("cached_input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    reasoning_tokens = int(usage.get("reasoning_output_tokens", 0) or 0)
    prompt_bytes = len(query.prompt.encode("utf-8"))
    return {
        "schema_version": 1,
        "prompt": {
            "bytes": prompt_bytes,
            "characters": len(query.prompt),
            "estimated_tokens_at_four_chars_per_token": math.ceil(len(query.prompt) / 4),
        },
        "response": {
            "usage": usage,
            "cached_input_fraction": (
                cached_tokens / input_tokens if input_tokens else None
            ),
            "estimated_nonreasoning_output_tokens": max(
                0, output_tokens - reasoning_tokens
            ),
            "completed_tool_calls": len(completed_commands),
            "tool_output_bytes": tool_output_bytes,
            "agent_messages": len(agent_messages),
            "intermediate_agent_messages": max(0, len(agent_messages) - 1),
            "final_message_characters": len(agent_messages[-1]) if agent_messages else 0,
        },
        "limits": dict(query.usage_limits),
        "warnings": warnings,
    }


def _call(
    backend: ProposalBackend,
    *,
    directory: Path,
    stage: str,
    prompt: str,
    schema: Mapping[str, Any],
    model: str | None,
    reasoning_effort: str | None,
    timeout_seconds: float,
    usage_limits: Mapping[str, int],
    candidate_id: str | None = None,
    attempt: int = 0,
    prior_results_artifact: str | None = None,
    prior_results_digest: str | None = None,
    workspace_access: str = "curated",
) -> ProposalResponse:
    # The real backend writes schema inputs beneath this directory before the
    # call, so reserve it first and let the recorder fill the portable files.
    directory.mkdir(parents=True, exist_ok=True)
    query = ProposalQuery(
        stage=stage,
        prompt=prompt,
        response_schema=schema,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
        candidate_id=candidate_id,
        attempt=attempt,
        artifact_directory=str(directory),
        usage_limits=dict(usage_limits),
        prior_results_artifact=prior_results_artifact,
        prior_results_digest=prior_results_digest,
        workspace_access=workspace_access,
    )
    query_record = query.to_dict()
    if (directory / "prompt.json").exists():
        if load_json(directory / "prompt.json") != query_record:
            raise ValueError(f"refusing to reuse a changed model query: {directory}")
    if (directory / "response.json").exists():
        if not (directory / "prompt.json").exists():
            raise ValueError("cached model response has no recorded query")
        saved = load_json(directory / "response.json")
        if saved.get("response_digest") != digest_value(saved["content"]):
            raise ValueError(f"cached model response digest mismatch: {directory}")
        response = ProposalResponse(**{key: saved[key] for key in (
            "content", "provider", "model", "model_revision", "parameters", "usage",
            "latency_seconds", "finish_reason", "request_id", "raw_metadata")})
        return response
    # Keep interrupted backend files as evidence; incomplete calls may be retried.
    if any(directory.iterdir()):
        archive = directory.with_name(directory.name + "-" + generate_id("interrupted"))
        directory.rename(archive)
        directory.mkdir()
    atomic_write_json(directory / "prompt.json", query_record)
    response = backend.complete(query)
    atomic_write_json(directory / "response.json", response.to_dict())
    events_path = directory / "events.jsonl"
    if not events_path.exists():
        atomic_write_text(
            events_path,
            "".join(
                json.dumps(dict(item), sort_keys=True) + "\n"
                for item in response.events
            ),
        )
    atomic_write_json(directory / "usage.json", _usage_diagnostics(query, response))
    return response


def _persist_important_source_records(
    run: ProposalRun,
    source_ids: Sequence[str],
) -> None:
    manifest = load_json(run.context_root / "source_manifest.json")
    entries = {
        str(entry.get("source_id")): entry
        for entry in manifest.get("entries", ())
        if isinstance(entry, Mapping) and entry.get("source_id")
    }
    source_bundle = run.context_root / "proposal_source_bundle"
    records = []
    for source_id in source_ids:
        entry = entries.get(source_id)
        if entry is None:
            records.append({"source_id": source_id, "status": "unknown_source_id"})
            continue
        source = source_bundle / str(entry["access_path"])
        if source.is_symlink() or not source.is_file():
            records.append({"source_id": source_id, "status": "missing_or_symlink"})
            continue
        observed_digest = digest_path(source)
        if observed_digest != str(entry["digest"]):
            records.append({"source_id": source_id, "status": "digest_mismatch"})
            continue
        records.append(
            {
                "source_id": source_id,
                "access_path": str(entry["access_path"]),
                "status": "recorded",
                "digest": observed_digest,
                "bytes": source.stat().st_size,
            }
        )
    atomic_write_json(
        run.context_root / "important_sources.json",
        {"schema_version": 1, "sources": records},
    )


def _resolve_run(context: TaskContext, backend: ProposalBackend) -> ProposalRun:
    backend_run = getattr(backend, "proposal_run", None)
    if backend_run is not None:
        if not isinstance(backend_run, ProposalRun):
            raise TypeError("backend.proposal_run must be a ProposalRun")
        run = backend_run
    else:
        run = create_proposal_run(context.binding)
    persist_task_context(context, run)
    return run


def summarize_task(
    context: TaskContext,
    backend: ProposalBackend,
    config: SummaryConfig | None = None,
    *,
    proposal_run: ProposalRun | None = None,
) -> SummaryArtifact:
    config = config or SummaryConfig()
    run = proposal_run or _resolve_run(context, backend)
    persist_task_context(context, run)
    calls_root = run.root / "calls" / "summary"
    calls_root.mkdir(parents=True, exist_ok=True)
    prompt = render_summary_prompt(
        context.prompt_payload(),
        target_words=config.target_words,
        max_source_reads=config.max_source_reads,
        max_source_lines_per_read=config.max_source_lines_per_read,
    )
    call_directories = []
    summary = None
    warnings: tuple[str, ...] = ()
    for attempt in range(config.max_followups + 1):
        directory = calls_root / f"{attempt:03d}"
        response = _call(
            backend,
            directory=directory,
            stage="summary" if attempt == 0 else "summary_followup",
            prompt=prompt,
            schema=SUMMARY_RESPONSE_SCHEMA,
            model=config.model,
            reasoning_effort=config.reasoning_effort,
            timeout_seconds=config.timeout_seconds,
            usage_limits=config.usage_limits(),
            attempt=attempt,
        )
        call_directories.append(directory)
        summary = parse_task_summary(response.content)
        warnings = summary_coverage_warnings(
            summary, context.runtime_policy_interface, context.reward_context
        )
        if not warnings and not summary.additional_source_requests:
            break
        if attempt >= config.max_followups:
            break
        prompt = (
            render_summary_prompt(
                context.prompt_payload(),
                target_words=config.target_words,
                max_source_reads=config.max_source_reads,
                max_source_lines_per_read=config.max_source_lines_per_read,
            )
            + "\n\nYour prior structured summary was incomplete. Return a complete replacement."
            + f"\nMechanical coverage warnings:\n{json.dumps(list(warnings), indent=2)}"
            + "\nRequested source IDs (inspect only if listed in the manifest):\n"
            + json.dumps(list(summary.additional_source_requests), indent=2)
            + "\nPrior response:\n"
            + json.dumps(summary.to_dict(), sort_keys=True, indent=2)
        )
    assert summary is not None
    summary_document = {
        **summary.to_dict(),
        "context_digest": context.context_digest,
        "coverage_warnings": list(warnings),
        "prompt_version": config.prompt_version,
        "response_schema_digest": schema_digest(SUMMARY_RESPONSE_SCHEMA),
    }
    summary_digest = digest_value(summary_document)
    atomic_write_text(run.root / "task_summary.md", summary.task_summary_markdown)
    atomic_write_json(
        run.root / "task_summary.json",
        {**summary_document, "summary_digest": summary_digest},
    )
    _persist_important_source_records(run, summary.important_source_ids)
    metadata = load_json(run.root / "metadata.json")
    metadata.update({"status": "summarized", "context_digest": context.context_digest})
    atomic_write_json(run.root / "metadata.json", metadata)
    return SummaryArtifact(
        proposal_run=run,
        summary=summary,
        summary_digest=summary_digest,
        coverage_warnings=warnings,
        call_directories=tuple(call_directories),
    )


def _write_candidate_response(
    root: Path,
    response: PolicyProposalResponse,
    *,
    attempt: int,
) -> None:
    attempts = root / "source_attempts"
    attempts.mkdir(exist_ok=True)
    atomic_write_text(attempts / f"attempt-{attempt:03d}.py", response.policy_source)
    atomic_write_json(attempts / f"attempt-{attempt:03d}.json", response.to_dict())
    atomic_write_text(root / "policy.py", response.policy_source)
    atomic_write_text(root / "strategy.md", response.strategy)
    atomic_write_text(
        root / "rationale.md",
        "\n\n".join(
            f"## {type_name}\n\n{rationale}"
            for type_name, rationale in sorted(response.rationale_by_type.items())
        )
        + f"\n\n## Expected reward mechanism\n\n{response.expected_reward_mechanism}\n",
    )
    atomic_write_json(
        root / "assumptions.json",
        {
            "assumptions": list(response.assumptions),
            "known_limitations": list(response.known_limitations),
        },
    )


def propose_symbolic_policies(
    context: TaskContext,
    summary: SummaryArtifact | None = None,
    backend: ProposalBackend | None = None,
    config: ProposalConfig | None = None,
    *,
    proposal_run: ProposalRun | None = None,
    batch_id: str | None = None,
    generation_feedback: Mapping[str, Any] | None = None,
    prior_results_artifact: str | None = None,
    prior_results_digest: str | None = None,
    selection_objective: Mapping[str, Any] | None = None,
) -> ProposalBatch:
    config = config or ProposalConfig()
    objective_instruction = (
        "Outer-controller selection objective (authoritative for ranking):\n"
        + json.dumps(dict(selection_objective), sort_keys=True)
        + "\nExcluded terms remain in reward reports but do not contribute to selection.\n\n"
        if selection_objective is not None else ""
    )
    if config.prompt_version != PROPOSAL_PROMPT_VERSION:
        raise ValueError(
            f"proposal generation requires current prompt version "
            f"{PROPOSAL_PROMPT_VERSION}, got {config.prompt_version}"
        )
    if backend is None:
        raise ValueError("proposal backend is required")
    direct_from_context = config.prompt_shape == "direct_from_context"
    full_workspace = config.prompt_shape == "full_workspace_programmatic"
    workspace_access = "full_copy" if full_workspace else "curated"
    no_summary = direct_from_context or full_workspace
    if no_summary:
        if summary is not None:
            raise ValueError(f"{config.prompt_shape} must not receive a task summary")
        run = proposal_run or _resolve_run(context, backend)
        if run.binding.variant_digest != context.binding.variant_digest:
            raise ValueError("proposal run and task context refer to different variants")
        persist_task_context(context, run)
        summary_digest = None
    else:
        if summary is None:
            raise ValueError(f"{config.prompt_shape} requires a task summary")
        run = summary.proposal_run
        if proposal_run is not None and proposal_run.root != run.root:
            raise ValueError("explicit proposal run does not match the task summary")
        if summary.summary_digest != str(load_json(run.root / "task_summary.json")["summary_digest"]):
            raise ValueError("task summary artifact digest mismatch")
        summary_digest = summary.summary_digest
    manifest_path = _proposal_manifest_path(run, batch_id)
    if batch_id is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        batch = load_proposal_batch(run, context, backend, batch_id=batch_id, allow_sealed=True)
        expected_feedback = digest_value(generation_feedback) if generation_feedback is not None else None
        recorded_objective = load_json(manifest_path).get("selection_objective")
        if batch.config != config or batch.feedback_digest != expected_feedback or recorded_objective != selection_objective:
            raise ValueError("proposal resume configuration or feedback mismatch")
        return batch
    feedback_payload = dict(generation_feedback) if generation_feedback is not None else None
    feedback_digest = digest_value(feedback_payload) if feedback_payload is not None else None
    if (feedback_payload is None) != (prior_results_artifact is None):
        raise ValueError(
            "generation feedback and a prior-results snapshot must be supplied together"
        )
    _verify_prior_results_snapshot(
        run,
        batch_id=batch_id,
        artifact=prior_results_artifact,
        expected_digest=prior_results_digest,
    )
    prior_results_access_mode = "programmatic" if feedback_payload is not None else None
    if feedback_payload is not None:
        atomic_write_json(
            manifest_path.parent / "generation_feedback.json",
            {
                "schema_version": 1,
                "feedback_digest": feedback_digest,
                "payload": feedback_payload,
            },
        )
    candidates = []
    for index in range(config.candidate_count):
        candidate_id = (
            f"{batch_id}-candidate-{index:03d}" if batch_id is not None else f"{index:03d}"
        )
        root = run.candidate_root(candidate_id)
        root.mkdir(parents=False, exist_ok=True)
        calls = root / "calls"
        calls.mkdir(exist_ok=True)
        diversity = (
            f"Develop independent candidate {candidate_id}; favor a coherent causal strategy "
            "without relying on any unprovided current-round candidate."
            if config.request_diverse_strategies and config.candidate_count > 1
            else None
        )
        strategy: StrategyResponse | None = None
        if config.prompt_shape == "plan_then_implement":
            strategy_response = _call(
                backend,
                directory=calls / "strategy-000",
                stage="strategy",
                prompt=objective_instruction + render_strategy_prompt(
                    task_summary=summary.summary.to_dict(),
                    interface=context.runtime_policy_interface,
                    context_digest=context.context_digest,
                    candidate_id=candidate_id,
                    diversity_instruction=diversity,
                    generation_feedback=feedback_payload,
                    max_prior_result_reads=config.max_prior_result_reads,
                ),
                schema=STRATEGY_RESPONSE_SCHEMA,
                model=config.model,
                reasoning_effort=config.reasoning_effort,
                timeout_seconds=config.timeout_seconds,
                usage_limits=config.usage_limits(
                    allow_source_reads=False,
                    allow_prior_result_reads=feedback_payload is not None,
                ),
                candidate_id=candidate_id,
                prior_results_artifact=prior_results_artifact,
                prior_results_digest=prior_results_digest,
            )
            strategy = parse_strategy(strategy_response.content)
        if full_workspace:
            context_payload = context.prompt_payload()
            proposal_prompt = render_full_workspace_proposal_prompt(
                binding=context_payload["binding"],
                reward_context=context.reward_context,
                interface=context.runtime_policy_interface,
                context_digest=context.context_digest,
                candidate_id=candidate_id,
                diversity_instruction=diversity,
                generation_feedback=feedback_payload,
                max_prior_result_reads=config.max_prior_result_reads,
            )
        elif direct_from_context:
            proposal_prompt = render_direct_proposal_prompt(
                context_payload=context.prompt_payload(),
                interface=context.runtime_policy_interface,
                context_digest=context.context_digest,
                candidate_id=candidate_id,
                diversity_instruction=diversity,
                max_source_reads=config.max_direct_source_reads,
                max_source_lines_per_read=config.max_source_lines_per_read,
                generation_feedback=feedback_payload,
                max_prior_result_reads=config.max_prior_result_reads,
            )
        else:
            proposal_prompt = render_proposal_prompt(
                task_summary=summary.summary.to_dict(),  # type: ignore[union-attr]
                interface=context.runtime_policy_interface,
                context_digest=context.context_digest,
                candidate_id=candidate_id,
                strategy=strategy.to_dict() if strategy else None,
                diversity_instruction=diversity,
                generation_feedback=feedback_payload,
                max_prior_result_reads=config.max_prior_result_reads,
            )
        proposal_response = _call(
            backend,
            directory=calls / "proposal-000",
            stage=(
                "proposal_workspace"
                if full_workspace
                else "proposal_direct" if direct_from_context else "proposal"
            ),
            prompt=objective_instruction + proposal_prompt,
            schema=PROPOSAL_RESPONSE_SCHEMA,
            model=config.model,
            reasoning_effort=config.reasoning_effort,
            timeout_seconds=config.timeout_seconds,
            usage_limits=config.usage_limits(
                allow_source_reads=no_summary,
                allow_prior_result_reads=feedback_payload is not None,
            ),
            candidate_id=candidate_id,
            prior_results_artifact=prior_results_artifact,
            prior_results_digest=prior_results_digest,
            workspace_access=workspace_access,
        )
        parsed = parse_policy_proposal(proposal_response.content)
        coverage = proposal_coverage_warnings(parsed, context.runtime_policy_interface)
        _write_candidate_response(root, parsed, attempt=0)
        atomic_write_json(
            root / "candidate.json",
            {
                "schema_version": 1,
                "candidate_id": candidate_id,
                "status": "proposed_unvalidated",
                "created_at": utc_now(),
                "context_digest": context.context_digest,
                "summary_digest": summary_digest,
                "prompt_shape": config.prompt_shape,
                "workspace_access": workspace_access,
                "proposal_config": config.to_dict(),
                "selection_objective": selection_objective,
                "batch_id": batch_id,
                "feedback_digest": feedback_digest,
                "prior_results_artifact": prior_results_artifact,
                "prior_results_digest": prior_results_digest,
                "prior_results_access_mode": prior_results_access_mode,
                "coverage_warnings": list(coverage),
                "attempt": 0,
            },
        )
        candidates.append(CandidateProposal(candidate_id, root, parsed, 0))
    manifest = {
        "schema_version": 5,
        "proposal_run_id": run.proposal_run_id,
        "batch_id": batch_id,
        "context_digest": context.context_digest,
        "summary_digest": summary_digest,
        "feedback_digest": feedback_digest,
        "feedback_artifact": (
            "generation_feedback.json" if feedback_payload is not None else None
        ),
        "prior_results_artifact": prior_results_artifact,
        "prior_results_digest": prior_results_digest,
        "prior_results_access_mode": prior_results_access_mode,
        "workspace_access": workspace_access,
        "proposal_config": config.to_dict(),
        "selection_objective": selection_objective,
        "candidates": [
            {"candidate_id": item.candidate_id, "path": f"candidates/{item.candidate_id}"}
            for item in candidates
        ],
        "model_calls_complete": True,
        "evaluation_started": False,
    }
    atomic_write_json(manifest_path, manifest)
    return ProposalBatch(
        proposal_run=run,
        context_digest=context.context_digest,
        summary_digest=summary_digest,
        config=config,
        candidates=candidates,
        backend=backend,
        manifest_path=manifest_path,
        batch_id=batch_id,
        feedback_digest=feedback_digest,
        prior_results_artifact=prior_results_artifact,
        prior_results_digest=prior_results_digest,
        prior_results_access_mode=prior_results_access_mode,
    )


def _validation_launch(
    candidate: CandidateProposal,
    context: TaskContext,
    run: ProposalRun,
    backend: SandboxBackend,
    config: ValidationConfig,
    *,
    attempt: int,
) -> tuple[SymbolicWorkerResultV1 | None, Path, Mapping[str, Any]]:
    calls = candidate.root / "calls"
    request_directory = calls / f"validation-{attempt:03d}"
    if request_directory.exists():
        request_directory.rename(request_directory.with_name(request_directory.name + "-" + generate_id("interrupted")))
        previous_output = candidate.root / "validations" / f"attempt-{attempt:03d}"
        if previous_output.exists():
            previous_output.rename(previous_output.with_name(previous_output.name + "-" + generate_id("interrupted")))
    request_directory.mkdir(parents=False, exist_ok=False)
    request_path = request_directory / "worker_request.json"
    output_parent = candidate.root / "validations"
    output_parent.mkdir(exist_ok=True)
    output_staging = create_empty_staging(output_parent, prefix=f"attempt-{attempt:03d}")
    interface_path = run.context_root / "runtime_policy_interface.json"
    policy_path = candidate.root / "policy.py"
    request = SymbolicWorkerRequestV1(
        request_id=generate_id("validate"),
        operation="validate",
        candidate=WorkerCandidate(
            candidate_id=candidate.candidate_id,
            kind="generated",
            policy="/inputs/candidate/policy.py",
            policy_digest=digest_path(policy_path),
            context_digest=context.context_digest,
        ),
        validation=WorkerValidation(
            runtime_policy_interface="/inputs/runtime_policy_interface.json",
            interface_digest=digest_path(interface_path),
            expected_framework_digest=run.binding.framework_digest,
            expected_environment_id=run.binding.environment_id,
            probe_seed=config.probe_seed,
            probe_batch_sizes=config.probe_batch_sizes,
            require_jit=config.require_jit,
        ),
        outputs=WorkerOutputs(
            result="/outputs/result.json",
            events="/outputs/events.jsonl",
            artifacts="/outputs/artifacts",
        ),
    )
    atomic_write_json(request_path, request.to_dict())
    spec = SandboxLaunchSpecV1(
        launch_id=generate_id("validate"),
        profile="policy_validate",
        argv=(
            "/runtime/bin/python",
            "-m",
            "biomarl.train.symbolic_proposals.worker",
            "--request",
            "/inputs/worker_request.json",
        ),
        working_directory="/outputs",
        mounts=(
            SandboxMount("worker_request", str(request_path), "/inputs/worker_request.json", "ro", digest_path(request_path)),
            SandboxMount("candidate_source", str(policy_path), "/inputs/candidate/policy.py", "ro", digest_path(policy_path)),
            SandboxMount("policy_interface", str(interface_path), "/inputs/runtime_policy_interface.json", "ro", digest_path(interface_path)),
            SandboxMount("result_staging", str(output_staging), "/outputs", "rw"),
        ),
        environment=SandboxEnvironment(
            inherit=(),
            set={
                "HOME": "/scratch/home",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONUNBUFFERED": "1",
            },
            secret_refs=(),
        ),
        network="none",
        resources=SandboxResources(
            wall_timeout_seconds=config.timeout_seconds,
            cpu_count=2.0,
            memory_bytes=4 * 1024**3,
            pids=32,
            tmpfs_bytes=256 * 1024**2,
        ),
        capture=SandboxCapture(),
    )
    validate_launch_spec(spec, proposal_run_root=run.root)
    try:
        process = backend.launch(spec)
    except Exception as exc:
        launch = {
            "spec": spec.portable_dict(),
            "launch_error": f"{type(exc).__name__}: {exc}",
        }
        atomic_write_json(output_staging / "launch.json", launch)
        atomic_write_json(
            output_staging / "evidence_error.json",
            {"status": "sandbox_launch_failed", "error": launch["launch_error"]},
        )
        destination = output_parent / f"attempt-{attempt:03d}"
        publish_staging(output_staging, destination)
        return None, destination, launch
    launch = {"spec": spec.portable_dict(), "process": process.to_dict()}
    atomic_write_json(output_staging / "launch.json", launch)
    result = None
    result_path = output_staging / "result.json"
    output_files = [path for path in output_staging.rglob("*") if path.is_file()]
    output_size = sum(path.stat().st_size for path in output_files if not path.is_symlink())
    if any(path.is_symlink() for path in output_staging.rglob("*")):
        atomic_write_json(
            output_staging / "evidence_error.json",
            {"status": "untrusted_worker_result", "error": "worker output contains a symlink"},
        )
    elif output_size > spec.resources.output_bytes:
        atomic_write_json(
            output_staging / "evidence_error.json",
            {
                "status": "output_limit_exceeded",
                "bytes": output_size,
                "limit": spec.resources.output_bytes,
            },
        )
    elif process.classification != "completed":
        atomic_write_json(
            output_staging / "evidence_error.json",
            {
                "status": "worker_transport_failure",
                "classification": process.classification,
                "exit_code": process.exit_code,
            },
        )
    elif result_path.is_file():
        try:
            result = SymbolicWorkerResultV1.from_dict(load_json(result_path))
            if result.request_id != request.request_id or result.operation != "validate":
                raise ValueError("validation worker result identity mismatch")
            if result.request_digest != digest_path(request_path):
                raise ValueError("validation worker result request digest mismatch")
            if result.candidate_digest != digest_path(policy_path):
                raise ValueError("validation worker result candidate digest mismatch")
            if str(result.runtime.get("framework_digest")) != run.binding.framework_digest:
                raise ValueError("validation worker framework identity mismatch")
            if str(result.runtime.get("environment_id")) != run.binding.environment_id:
                raise ValueError("validation worker environment identity mismatch")
            if result.artifacts:
                raise ValueError("validation worker unexpectedly declared artifacts")
            if result.status == "completed" and process.exit_code != 0:
                raise ValueError("completed validation result requires worker exit code 0")
        except Exception as exc:
            atomic_write_json(
                output_staging / "evidence_error.json",
                {
                    "status": "untrusted_worker_result",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            result = None
    destination = output_parent / f"attempt-{attempt:03d}"
    publish_staging(output_staging, destination)
    return result, destination, launch


def _seal_candidate(
    candidate: CandidateProposal,
    context: TaskContext,
    summary_digest: str | None,
    validation_path: Path,
    *,
    status: str,
    attempt: int,
    batch_id: str | None,
    feedback_digest: str | None,
    prior_results_artifact: str | None,
    prior_results_digest: str | None,
    prior_results_access_mode: str | None,
    workspace_access: str,
) -> Mapping[str, Any]:
    call_digests = {
        path.relative_to(candidate.root).as_posix(): digest_path(path)
        for path in sorted((candidate.root / "calls").rglob("*"))
        if path.is_file()
    }
    seal = {
        "schema_version": 5,
        "candidate_id": candidate.candidate_id,
        "status": status,
        "sealed_at": utc_now(),
        "attempt": attempt,
        "policy_digest": digest_path(candidate.root / "policy.py"),
        "context_digest": context.context_digest,
        "summary_digest": summary_digest,
        "batch_id": batch_id,
        "feedback_digest": feedback_digest,
        "prior_results_artifact": prior_results_artifact,
        "prior_results_digest": prior_results_digest,
        "prior_results_access_mode": prior_results_access_mode,
        "workspace_access": workspace_access,
        "validation_digest": digest_path(
            validation_path / "result.json"
            if (validation_path / "result.json").is_file()
            else validation_path
        ),
        "validation_result_present": (validation_path / "result.json").is_file(),
        "call_digests": call_digests,
    }
    seal["seal_digest"] = digest_value(seal)
    atomic_write_json(candidate.root / "seal.json", seal)
    if status == "sealed_valid":
        for path in [candidate.root / "policy.py", *sorted((candidate.root / "calls").rglob("*"))]:
            if path.is_file():
                os.chmod(path, 0o444)
    return seal


def validate_and_seal_proposals(
    batch: ProposalBatch,
    context: TaskContext,
    sandbox_backend: SandboxBackend,
    validation_config: ValidationConfig | None = None,
    *,
    repair_backend: ProposalBackend | None = None,
) -> tuple[SealedCandidate, ...]:
    validation_config = validation_config or ValidationConfig()
    repair_backend = repair_backend or batch.backend
    if batch.context_digest != context.context_digest:
        raise ValueError("proposal batch and validation context do not match")
    sealed = []
    already_complete = bool(load_json(batch.manifest_path).get("proposal_stage_complete"))
    for candidate in batch.candidates:
        if (candidate.root / "seal.json").exists():
            seal = load_candidate_seal(candidate.root, require_valid=False)
            if seal["context_digest"] != context.context_digest:
                raise ValueError("sealed candidate context mismatch")
            sealed.append(SealedCandidate(candidate.candidate_id, candidate.root, seal["status"], seal))
            continue
        current = candidate
        terminal_result = None
        terminal_path = None
        terminal_attempt = 0
        for attempt in range(current.attempt, batch.config.max_repairs + 1):
            result, validation_path, _ = _validation_launch(
                current,
                context,
                batch.proposal_run,
                sandbox_backend,
                validation_config,
                attempt=attempt,
            )
            terminal_result = result
            terminal_path = validation_path
            terminal_attempt = attempt
            if result is not None and result.status == "completed" and result.validation.get("status") == "valid":
                break
            if attempt >= batch.config.max_repairs:
                break
            if result is None or result.status != "invalid_policy":
                # Transport, sandbox, and provenance failures are not policy
                # diagnostics and must never be routed to the proposal model.
                break
            diagnostics = (
                list(result.validation.get("diagnostics", ()))
                if result is not None
                else []
            )
            response = _call(
                repair_backend,
                directory=current.root / "calls" / f"repair-{attempt + 1:03d}",
                stage="repair",
                prompt=render_repair_prompt(
                    original_response=current.response.to_dict(),
                    interface=context.runtime_policy_interface,
                    context_digest=context.context_digest,
                    diagnostics=diagnostics,
                ),
                schema=PROPOSAL_RESPONSE_SCHEMA,
                model=batch.config.model,
                reasoning_effort=batch.config.reasoning_effort,
                timeout_seconds=batch.config.timeout_seconds,
                usage_limits=batch.config.usage_limits(allow_source_reads=False),
                candidate_id=current.candidate_id,
                attempt=attempt + 1,
            )
            parsed = parse_policy_proposal(response.content)
            _write_candidate_response(current.root, parsed, attempt=attempt + 1)
            current = CandidateProposal(current.candidate_id, current.root, parsed, attempt + 1)
            metadata = load_json(current.root / "candidate.json")
            metadata.update({"status": "repairing", "attempt": attempt + 1})
            atomic_write_json(current.root / "candidate.json", metadata)
        assert terminal_path is not None
        valid = bool(
            terminal_result is not None
            and terminal_result.status == "completed"
            and terminal_result.validation.get("status") == "valid"
        )
        status = "sealed_valid" if valid else "invalid_exhausted"
        atomic_write_json(current.root / "validation.json", terminal_result.to_dict() if terminal_result else {
            "status": "transport_failure",
            "validation_directory": str(terminal_path),
        })
        seal = _seal_candidate(
            current,
            context,
            batch.summary_digest,
            terminal_path,
            status=status,
            attempt=terminal_attempt,
            batch_id=batch.batch_id,
            feedback_digest=batch.feedback_digest,
            prior_results_artifact=batch.prior_results_artifact,
            prior_results_digest=batch.prior_results_digest,
            prior_results_access_mode=batch.prior_results_access_mode,
            workspace_access=(
                "full_copy"
                if batch.config.prompt_shape == "full_workspace_programmatic"
                else "curated"
            ),
        )
        metadata = load_json(current.root / "candidate.json")
        metadata.update({"status": status, "attempt": terminal_attempt})
        atomic_write_json(current.root / "candidate.json", metadata)
        sealed.append(SealedCandidate(current.candidate_id, current.root, status, seal))
    if already_complete:
        return tuple(sealed)
    manifest = load_json(batch.manifest_path)
    manifest["candidates"] = [
        {
            "candidate_id": item.candidate_id,
            "path": f"candidates/{item.candidate_id}",
            "status": item.status,
            "seal_digest": item.seal.get("seal_digest"),
        }
        for item in sealed
    ]
    manifest["proposal_stage_complete"] = True
    manifest["sealed_at"] = utc_now()
    manifest["validation_summary"] = {
        "candidate_count": len(sealed),
        "sealed_valid_count": sum(item.status == "sealed_valid" for item in sealed),
        "invalid_exhausted_count": sum(item.status != "sealed_valid" for item in sealed),
        "first_pass_valid_count": sum(
            item.status == "sealed_valid" and int(item.seal.get("attempt", 0)) == 0
            for item in sealed
        ),
        "repaired_valid_count": sum(
            item.status == "sealed_valid" and int(item.seal.get("attempt", 0)) > 0
            for item in sealed
        ),
    }
    atomic_write_json(batch.manifest_path, manifest)
    if batch.feedback_digest is not None:
        os.chmod(batch.manifest_path.parent / "generation_feedback.json", 0o444)
    metadata = load_json(batch.proposal_run.root / "metadata.json")
    metadata["status"] = "proposals_sealed"
    atomic_write_json(batch.proposal_run.root / "metadata.json", metadata)
    return tuple(sealed)


__all__ = [
    "CandidateProposal",
    "ProposalBatch",
    "SealedCandidate",
    "SummaryArtifact",
    "load_proposal_batch",
    "load_summary_artifact",
    "propose_symbolic_policies",
    "summarize_task",
    "validate_and_seal_proposals",
]
