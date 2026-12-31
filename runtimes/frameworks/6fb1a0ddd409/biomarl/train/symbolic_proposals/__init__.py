# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""LLM symbolic-policy proposals, refinement, and isolated evaluation.

One-shot and iterative workflows both separate model generation from rollout
worker authority. Importing this package never loads a generated policy module.
"""

from .artifacts import (
    ProposalRun,
    VariantBinding,
    create_proposal_run,
    load_proposal_run,
    resolve_symbolic_variant,
)
from .backends import CodexExecBackend, FakeProposalBackend, ProposalBackend
from .config import (
    EvaluationConfig,
    ProposalConfig,
    RefinementLoopConfig,
    SummaryConfig,
    ValidationConfig,
)
from .context import TaskContext, build_task_context
from .evaluate import evaluate_sealed_proposals
from .pipeline import (
    load_proposal_batch,
    load_summary_artifact,
    propose_symbolic_policies,
    summarize_task,
    validate_and_seal_proposals,
)
from .refinement import (
    RefinementLoopResult,
    RefinementRound,
    run_symbolic_policy_refinement_loop,
)
from .sandbox import LocalProcessBackend, OCISandboxBackend, SubprocessSandboxBackend

__all__ = [
    "CodexExecBackend",
    "EvaluationConfig",
    "FakeProposalBackend",
    "LocalProcessBackend",
    "OCISandboxBackend",
    "ProposalBackend",
    "ProposalConfig",
    "ProposalRun",
    "RefinementLoopConfig",
    "RefinementLoopResult",
    "RefinementRound",
    "SummaryConfig",
    "SubprocessSandboxBackend",
    "TaskContext",
    "ValidationConfig",
    "VariantBinding",
    "build_task_context",
    "create_proposal_run",
    "evaluate_sealed_proposals",
    "load_proposal_run",
    "load_proposal_batch",
    "load_summary_artifact",
    "propose_symbolic_policies",
    "resolve_symbolic_variant",
    "run_symbolic_policy_refinement_loop",
    "summarize_task",
    "validate_and_seal_proposals",
]
