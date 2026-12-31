# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Configuration objects for symbolic proposal stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


def _positive(name: str, value: int | float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


@dataclass(frozen=True)
class SummaryConfig:
    prompt_version: str = "summary-v3"
    model: str | None = None
    reasoning_effort: str | None = "medium"
    max_followups: int = 0
    target_words: int = 2_200
    max_source_reads: int = 8
    max_source_lines_per_read: int = 240
    warn_cumulative_input_tokens: int = 250_000
    warn_output_tokens: int = 12_000
    warn_tool_output_bytes: int = 128 * 1024
    timeout_seconds: float = 900.0

    def __post_init__(self) -> None:
        if self.prompt_version != "summary-v3":
            raise ValueError(f"unsupported summary prompt version: {self.prompt_version}")
        if self.max_followups < 0:
            raise ValueError("max_followups must be >= 0")
        if self.max_source_reads < 0:
            raise ValueError("max_source_reads must be >= 0")
        for name in (
            "target_words",
            "max_source_lines_per_read",
            "warn_cumulative_input_tokens",
            "warn_output_tokens",
            "warn_tool_output_bytes",
        ):
            _positive(name, getattr(self, name))
        _positive("timeout_seconds", self.timeout_seconds)

    def usage_limits(self) -> dict[str, int]:
        return {
            "max_tool_calls": self.max_source_reads,
            "max_tool_output_bytes": self.warn_tool_output_bytes,
            "max_cumulative_input_tokens": self.warn_cumulative_input_tokens,
            "max_output_tokens": self.warn_output_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProposalConfig:
    prompt_version: str = "proposal-v8"
    prompt_shape: Literal[
        "single_response",
        "plan_then_implement",
        "direct_from_context",
        "full_workspace_programmatic",
    ] = "single_response"
    model: str | None = None
    reasoning_effort: str | None = "high"
    candidate_count: int = 1
    max_repairs: int = 1
    request_diverse_strategies: bool = True
    max_direct_source_reads: int = 8
    max_prior_result_reads: int = 12
    max_source_lines_per_read: int = 240
    warn_cumulative_input_tokens: int = 150_000
    warn_output_tokens: int = 12_000
    warn_tool_output_bytes: int = 64 * 1024
    timeout_seconds: float = 900.0

    def __post_init__(self) -> None:
        if self.prompt_version not in {
            "proposal-v3",
            "proposal-v4",
            "proposal-v5",
            "proposal-v6",
            "proposal-v7",
            "proposal-v8",
        }:
            raise ValueError(f"unsupported proposal prompt version: {self.prompt_version}")
        _positive("candidate_count", self.candidate_count)
        if self.prompt_shape not in {
            "single_response",
            "plan_then_implement",
            "direct_from_context",
            "full_workspace_programmatic",
        }:
            raise ValueError(f"unknown prompt_shape: {self.prompt_shape}")
        if self.max_repairs < 0:
            raise ValueError("max_repairs must be >= 0")
        if self.max_direct_source_reads < 0:
            raise ValueError("max_direct_source_reads must be >= 0")
        if self.max_prior_result_reads < 0:
            raise ValueError("max_prior_result_reads must be >= 0")
        for name in (
            "max_source_lines_per_read",
            "warn_cumulative_input_tokens",
            "warn_output_tokens",
            "warn_tool_output_bytes",
        ):
            _positive(name, getattr(self, name))
        _positive("timeout_seconds", self.timeout_seconds)

    def usage_limits(
        self,
        *,
        allow_source_reads: bool,
        allow_prior_result_reads: bool = False,
    ) -> dict[str, int]:
        return {
            "max_tool_calls": (
                (self.max_direct_source_reads if allow_source_reads else 0)
                + (self.max_prior_result_reads if allow_prior_result_reads else 0)
            ),
            "max_tool_output_bytes": self.warn_tool_output_bytes,
            "max_cumulative_input_tokens": self.warn_cumulative_input_tokens,
            "max_output_tokens": self.warn_output_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidationConfig:
    probe_batch_sizes: tuple[int, ...] = (1, 4)
    probe_seed: int = 0
    require_jit: bool = True
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not self.probe_batch_sizes or any(value <= 0 for value in self.probe_batch_sizes):
            raise ValueError("probe_batch_sizes must contain positive integers")
        _positive("timeout_seconds", self.timeout_seconds)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["probe_batch_sizes"] = list(self.probe_batch_sizes)
        return value


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 32
    num_envs: int = 8
    horizon: int | None = None
    discount: float = 1.0
    reward_schedule_step: int = 0
    reset_seeds: tuple[int, ...] | None = None
    policy_seeds: tuple[int, ...] | None = None
    excluded_reward_terms: tuple[str, ...] = ()
    primary_stream: str = "global"
    primary_reducer: Literal["episode_sum", "discounted_episode_sum"] = "episode_sum"
    success_threshold: float | None = None
    baselines: tuple[Literal["noop", "random_valid"], ...] = ("noop", "random_valid")
    retain_trajectories: Literal["none", "sampled", "full"] = "sampled"
    sampled_trajectory_count: int = 4
    evaluation_id: str | None = None
    wall_timeout_seconds: float = 900.0

    def __post_init__(self) -> None:
        _positive("episodes", self.episodes)
        _positive("num_envs", self.num_envs)
        if self.horizon is not None:
            _positive("horizon", self.horizon)
        if len(set(self.excluded_reward_terms)) != len(self.excluded_reward_terms):
            raise ValueError("excluded_reward_terms must not contain duplicates")
        _positive("wall_timeout_seconds", self.wall_timeout_seconds)
        if not 0.0 < self.discount <= 1.0:
            raise ValueError("discount must be in (0, 1]")
        if self.reward_schedule_step < 0:
            raise ValueError("reward_schedule_step must be nonnegative")
        if self.sampled_trajectory_count < 0:
            raise ValueError("sampled_trajectory_count must be >= 0")
        if self.primary_stream != "global" and not self.primary_stream.startswith("type:"):
            raise ValueError("primary_stream must be global or type:<name>")
        if self.primary_reducer not in {"episode_sum", "discounted_episode_sum"}:
            raise ValueError(f"unknown primary_reducer: {self.primary_reducer}")
        if self.retain_trajectories not in {"none", "sampled", "full"}:
            raise ValueError(f"unknown retain_trajectories mode: {self.retain_trajectories}")
        if self.reset_seeds is not None and len(self.reset_seeds) != self.episodes:
            raise ValueError("reset_seeds must contain exactly one seed per episode")
        if self.policy_seeds is not None and len(self.policy_seeds) != self.episodes:
            raise ValueError("policy_seeds must contain exactly one seed per episode")
        seeds = (*(self.reset_seeds or ()), *(self.policy_seeds or ()))
        if any(value < 0 or value > 2**32 - 1 for value in seeds):
            raise ValueError("evaluation seeds must fit uint32")
        if len(set(self.baselines)) != len(self.baselines):
            raise ValueError("baselines must not contain duplicates")
        unknown_baselines = set(self.baselines) - {"noop", "random_valid"}
        if unknown_baselines:
            raise ValueError(f"unknown baselines: {sorted(unknown_baselines)}")

    def resolved_reset_seeds(self) -> tuple[int, ...]:
        return self.reset_seeds or tuple(range(self.episodes))

    def resolved_policy_seeds(self) -> tuple[int, ...]:
        return self.policy_seeds or tuple(1_000_000 + i for i in range(self.episodes))

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["reset_seeds"] = list(self.resolved_reset_seeds())
        value["policy_seeds"] = list(self.resolved_policy_seeds())
        value["baselines"] = list(self.baselines)
        value["excluded_reward_terms"] = list(self.excluded_reward_terms)
        return value


@dataclass(frozen=True)
class ProposalRunConfig:
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary.to_dict(),
            "proposal": self.proposal.to_dict(),
            "validation": self.validation.to_dict(),
        }


@dataclass(frozen=True)
class RefinementLoopConfig:
    """Configuration for opt-in generation/evaluation refinement rounds.

    ``rounds`` is the total number of complete generation/evaluation cycles.
    A one-round loop therefore has no prior rollout feedback to provide to its
    proposal call.
    """

    rounds: int = 3
    heldout_episodes: int = 32
    feedback_scope: Literal["incumbent_and_latest", "previous_round", "all_previous_rounds"] = (
        "incumbent_and_latest"
    )
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        if isinstance(self.rounds, bool) or not isinstance(self.rounds, int):
            raise ValueError("rounds must be an integer")
        _positive("rounds", self.rounds)
        if self.heldout_episodes < 0:
            raise ValueError("heldout_episodes must be nonnegative")
        if self.feedback_scope not in {"incumbent_and_latest", "previous_round", "all_previous_rounds"}:
            raise ValueError(f"unknown feedback_scope: {self.feedback_scope}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rounds": self.rounds,
            "heldout_episodes": self.heldout_episodes,
            "feedback_scope": self.feedback_scope,
            "summary": self.summary.to_dict(),
            "proposal": self.proposal.to_dict(),
            "validation": self.validation.to_dict(),
            "evaluation": self.evaluation.to_dict(),
        }


__all__ = [
    "EvaluationConfig",
    "ProposalConfig",
    "ProposalRunConfig",
    "RefinementLoopConfig",
    "SummaryConfig",
    "ValidationConfig",
]
