# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Provider-neutral query records and structured response validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal, Mapping, Sequence

from .artifacts import digest_value, json_ready


@dataclass(frozen=True)
class ProposalQuery:
    stage: str
    prompt: str
    response_schema: Mapping[str, Any]
    model: str | None = None
    reasoning_effort: str | None = None
    timeout_seconds: float = 900.0
    candidate_id: str | None = None
    attempt: int = 0
    artifact_directory: str | None = None
    usage_limits: Mapping[str, int] = field(default_factory=dict)
    prior_results_artifact: str | None = None
    prior_results_digest: str | None = None
    workspace_access: Literal["curated", "full_copy"] = "curated"

    def __post_init__(self) -> None:
        if self.workspace_access not in {"curated", "full_copy"}:
            raise ValueError("workspace_access must be curated or full_copy")
        if (self.prior_results_artifact is None) != (self.prior_results_digest is None):
            raise ValueError(
                "prior_results_artifact and prior_results_digest must be supplied together"
            )
        if self.prior_results_artifact is not None:
            relative = PurePosixPath(self.prior_results_artifact)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError("prior_results_artifact must be a safe relative path")
            digest = str(self.prior_results_digest)
            if not digest.startswith("sha256:") or len(digest) != 71:
                raise ValueError("prior_results_digest must be a sha256 digest")

    @property
    def prompt_digest(self) -> str:
        value = {
            "stage": self.stage,
            "prompt": self.prompt,
            "workspace_access": self.workspace_access,
        }
        if self.prior_results_artifact is not None:
            value.update(
                {
                    "prior_results_artifact": self.prior_results_artifact,
                    "prior_results_digest": self.prior_results_digest,
                }
            )
        return digest_value(value)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["prompt_digest"] = self.prompt_digest
        return json_ready(value)


@dataclass(frozen=True)
class ProposalResponse:
    content: Mapping[str, Any]
    provider: str
    model: str | None
    model_revision: str | None
    parameters: Mapping[str, Any]
    usage: Mapping[str, Any]
    latency_seconds: float
    finish_reason: str | None
    request_id: str | None
    events: tuple[Mapping[str, Any], ...] = ()
    stderr: str = ""
    raw_metadata: Mapping[str, Any] | None = None

    @property
    def response_digest(self) -> str:
        return digest_value(self.content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": json_ready(self.content),
            "provider": self.provider,
            "model": self.model,
            "model_revision": self.model_revision,
            "parameters": json_ready(self.parameters),
            "usage": json_ready(self.usage),
            "latency_seconds": self.latency_seconds,
            "finish_reason": self.finish_reason,
            "request_id": self.request_id,
            "event_count": len(self.events),
            "events_artifact": "events.jsonl",
            "stderr_artifact": (
                self.raw_metadata.get("stderr_artifact")
                if isinstance(self.raw_metadata, Mapping)
                else None
            ),
            "raw_metadata": json_ready(self.raw_metadata),
            "response_digest": self.response_digest,
        }


@dataclass(frozen=True)
class TaskSummaryResponse:
    task_summary_markdown: str
    per_type_interface_summary: Mapping[str, str]
    reward_objective_summary: str
    policy_constraints: tuple[str, ...]
    uncertainties_or_missing_context: tuple[str, ...]
    additional_source_requests: tuple[str, ...]
    important_source_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "policy_constraints": list(self.policy_constraints),
            "uncertainties_or_missing_context": list(self.uncertainties_or_missing_context),
            "additional_source_requests": list(self.additional_source_requests),
            "important_source_ids": list(self.important_source_ids),
        }


@dataclass(frozen=True)
class PolicyProposalResponse:
    strategy: str
    policy_source: str
    rationale_by_type: Mapping[str, str]
    expected_reward_mechanism: str
    assumptions: tuple[str, ...]
    known_limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "assumptions": list(self.assumptions),
            "known_limitations": list(self.known_limitations),
        }


@dataclass(frozen=True)
class StrategyResponse:
    strategy: str
    rationale_by_type: Mapping[str, str]
    expected_reward_mechanism: str
    assumptions: tuple[str, ...]
    known_limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "assumptions": list(self.assumptions),
            "known_limitations": list(self.known_limitations),
        }


def _exact_fields(value: Mapping[str, Any], expected: set[str], *, name: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing {missing}")
        if unknown:
            parts.append(f"unknown {unknown}")
        raise ValueError(f"Malformed {name}: {'; '.join(parts)}")


def _strings(value: Any, *, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be an array of strings")
    return tuple(value)


def _string_mapping(value: Any, *, name: str) -> dict[str, str]:
    if not isinstance(value, Mapping) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise ValueError(f"{name} must be a string-to-string mapping")
    return dict(value)


def _named_text_records(
    value: Any,
    *,
    name: str,
    name_field: str,
    text_field: str,
) -> dict[str, str]:
    """Parse strict wire arrays while accepting persisted mapping artifacts."""

    if isinstance(value, Mapping):
        return _string_mapping(value, name=name)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be an array of named text records")
    result: dict[str, str] = {}
    for index, item in enumerate(value):
        if not isinstance(item, Mapping) or set(item) != {name_field, text_field}:
            raise ValueError(f"{name}[{index}] has invalid fields")
        item_name = item[name_field]
        text = item[text_field]
        if not isinstance(item_name, str) or not item_name.strip():
            raise ValueError(f"{name}[{index}].{name_field} must be non-empty")
        if not isinstance(text, str):
            raise ValueError(f"{name}[{index}].{text_field} must be a string")
        if item_name in result:
            raise ValueError(f"{name} contains duplicate entry {item_name!r}")
        result[item_name] = text
    return result


def parse_task_summary(value: Mapping[str, Any]) -> TaskSummaryResponse:
    value = dict(value)
    if "important_source_ids" not in value and "important_source_paths" in value:
        value["important_source_ids"] = value.pop("important_source_paths")
    expected = {
        "task_summary_markdown",
        "per_type_interface_summary",
        "reward_objective_summary",
        "policy_constraints",
        "uncertainties_or_missing_context",
        "additional_source_requests",
        "important_source_ids",
    }
    _exact_fields(value, expected, name="task summary")
    for name in ("task_summary_markdown", "reward_objective_summary"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
    return TaskSummaryResponse(
        task_summary_markdown=value["task_summary_markdown"],
        per_type_interface_summary=_named_text_records(
            value["per_type_interface_summary"],
            name="per_type_interface_summary",
            name_field="type_name",
            text_field="summary",
        ),
        reward_objective_summary=value["reward_objective_summary"],
        policy_constraints=_strings(value["policy_constraints"], name="policy_constraints"),
        uncertainties_or_missing_context=_strings(
            value["uncertainties_or_missing_context"],
            name="uncertainties_or_missing_context",
        ),
        additional_source_requests=_strings(
            value["additional_source_requests"], name="additional_source_requests"
        ),
        important_source_ids=_strings(
            value["important_source_ids"], name="important_source_ids"
        ),
    )


def _parse_strategy_fields(value: Mapping[str, Any], *, with_source: bool) -> dict[str, Any]:
    expected = {
        "strategy",
        "rationale_by_type",
        "expected_reward_mechanism",
        "assumptions",
        "known_limitations",
    }
    if with_source:
        expected.add("policy_source")
    _exact_fields(value, expected, name="policy proposal" if with_source else "strategy")
    for name in ("strategy", "expected_reward_mechanism"):
        if not isinstance(value[name], str) or not value[name].strip():
            raise ValueError(f"{name} must be a non-empty string")
    result = {
        "strategy": value["strategy"],
        "rationale_by_type": _named_text_records(
            value["rationale_by_type"],
            name="rationale_by_type",
            name_field="type_name",
            text_field="rationale",
        ),
        "expected_reward_mechanism": value["expected_reward_mechanism"],
        "assumptions": _strings(value["assumptions"], name="assumptions"),
        "known_limitations": _strings(value["known_limitations"], name="known_limitations"),
    }
    if with_source:
        source = value["policy_source"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError("policy_source must be a non-empty string")
        if source.lstrip().startswith("```") or source.rstrip().endswith("```"):
            raise ValueError("policy_source must not be wrapped in Markdown fences")
        result["policy_source"] = source
    return result


def parse_strategy(value: Mapping[str, Any]) -> StrategyResponse:
    return StrategyResponse(**_parse_strategy_fields(value, with_source=False))


def parse_policy_proposal(value: Mapping[str, Any]) -> PolicyProposalResponse:
    return PolicyProposalResponse(**_parse_strategy_fields(value, with_source=True))


def summary_coverage_warnings(
    summary: TaskSummaryResponse,
    interface: Mapping[str, Any],
    reward_context: Mapping[str, Any],
) -> tuple[str, ...]:
    serialized = "\n".join(
        [
            summary.task_summary_markdown,
            summary.reward_objective_summary,
            *summary.per_type_interface_summary.values(),
            *summary.policy_constraints,
        ]
    )
    warnings = []
    types = interface.get("types", {})
    if isinstance(types, Mapping):
        unknown_type_summaries = sorted(set(summary.per_type_interface_summary) - set(types))
        if unknown_type_summaries:
            warnings.append(f"summary introduced unknown type keys: {unknown_type_summaries}")
        for type_name, type_record in types.items():
            if str(type_name) not in serialized:
                warnings.append(f"missing type name: {type_name}")
            if not isinstance(type_record, Mapping):
                continue
            observation = type_record.get("observation", {})
            for feature in observation.get("features", ()) if isinstance(observation, Mapping) else ():
                name = str(feature.get("name"))
                if name not in serialized:
                    warnings.append(f"missing observation feature for {type_name}: {name}")
            actions = type_record.get("actions", {})
            for head in actions.get("heads", ()) if isinstance(actions, Mapping) else ():
                name = str(head.get("name"))
                if name not in serialized:
                    warnings.append(f"missing action head for {type_name}: {name}")
    terms = reward_context.get("terms", {})
    if isinstance(terms, Mapping):
        for term_name in terms:
            if str(term_name) not in serialized:
                warnings.append(f"missing reward term: {term_name}")
    return tuple(warnings)


def proposal_coverage_warnings(
    proposal: PolicyProposalResponse | StrategyResponse,
    interface: Mapping[str, Any],
) -> tuple[str, ...]:
    controlled = {str(item) for item in interface.get("controlled_types", ())}
    present = set(proposal.rationale_by_type)
    warnings = [f"missing rationale for type: {item}" for item in sorted(controlled - present)]
    warnings.extend(f"unknown rationale type: {item}" for item in sorted(present - controlled))
    return tuple(warnings)


__all__ = [
    "PolicyProposalResponse",
    "ProposalQuery",
    "ProposalResponse",
    "StrategyResponse",
    "TaskSummaryResponse",
    "parse_policy_proposal",
    "parse_strategy",
    "parse_task_summary",
    "proposal_coverage_warnings",
    "summary_coverage_warnings",
]
