# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Validation and restoration for runner continuations from saved artifacts."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.utils.io import TrainingArtifact, load_training_artifact
from biomarl.workspace import capsule_source_digest


def validate_resume_options(resume: Any, allow_code_change: bool, seeds: Any) -> None:
    if resume is not None and (not isinstance(resume, str) or not resume.strip()):
        raise ValueError("run.resume must be an artifact directory path or null")
    if allow_code_change and resume is None:
        raise ValueError("run.resume_allow_code_change requires run.resume")
    if resume is not None and seeds and len(seeds) > 1:
        raise ValueError("run.resume requires a single seed; resume each artifact separately")


def _plain(value: Any) -> Any:
    # Saved dataclasses use JSON lists for tuple/sequence fields.
    return json.loads(json.dumps(value))


def _scientific_training_config(config: Any) -> dict[str, Any]:
    ignored = {
        "policy_ctor", "episode_reward_fn", "init_params_base_dir",
        "persistent_cache_dir", "donate_env_state", "donate_trainstate",
        "log_dir", "log_to_tensorboard", "log_to_wandb", "log_flush_interval",
    }
    return _plain({
        key: value for key, value in asdict(config).items()
        if key not in ignored and not key.startswith("wandb_")
    })


def load_resume_artifact(
    path: Path, *, experiment: Any, training: Any, policy: Mapping[str, Any],
    steps: int, reward_registry: Any, allow_code_change: bool = False,
) -> TrainingArtifact:
    """Select the metadata-published checkpoint and reject scientific changes."""
    artifact = load_training_artifact(
        path.resolve(), load_params=False, load_train_state=True,
        compatibility_level="resume", reward_registry=reward_registry,
        allow_framework_mismatch=allow_code_change,
    )
    try:
        artifact.require("resume")
    except RuntimeError as exc:
        if "implementation digest differs" in str(exc):
            raise RuntimeError(
                f"{exc}. To intentionally continue with changed framework code, "
                "set run.resume_allow_code_change=true."
            ) from exc
        raise
    if artifact.checkpoint_state is None:
        raise ValueError("Resume artifact has no training checkpoint")
    if (
        tuple(experiment.types) != tuple(artifact.experiment_config.types)
        or _plain(asdict(experiment)) != _plain(asdict(artifact.experiment_config))
    ):
        raise ValueError("Resume experiment configuration or type order differs from the artifact")
    current = _scientific_training_config(training)
    saved = _scientific_training_config(artifact.training_config)
    changed = sorted(key for key in current.keys() | saved.keys() if current.get(key) != saved.get(key))
    if changed:
        raise ValueError("Resume training configuration differs: " + ", ".join(changed))
    saved_policy = artifact.metadata.get("extra", {}).get("policy")
    if saved_policy is None or _plain(saved_policy) != _plain(dict(policy)):
        raise ValueError("Resume policy configuration differs or is missing from the artifact")
    planned_steps = artifact.metadata.get("extra", {}).get("run", {}).get("steps")
    if planned_steps is None or int(planned_steps) != steps:
        raise ValueError(
            "Resume requires the original total run.steps "
            f"({planned_steps}); changing it can change training schedules"
        )
    completed = resume_step(artifact)
    if completed >= steps:
        raise ValueError(f"Resume artifact already completed {completed} of {steps} updates")
    if completed < 0 or artifact.metadata.get("training", {}).get("num_updates") != completed:
        raise ValueError("Resume checkpoint and artifact update counts disagree")
    # Interrupted writes can leave metrics ahead of published metadata. The
    # earlier prefix still belongs to this checkpoint; never use the extra rows.
    metric_key = "metrics_time_group" if str(training.algorithm).strip().lower() == "grpo" else "metrics_time_env"
    metrics = artifact.metrics.get(metric_key, {})
    if completed and not metrics:
        raise ValueError(f"Resume artifact is missing {metric_key} history")
    for name, values in metrics.items():
        if values.ndim == 0 or values.shape[0] < completed:
            raise ValueError(f"Resume metric {name!r} does not cover checkpoint update {completed}")
    if framework_changed(artifact):
        warnings.warn(
            "Resuming with changed BioMARL framework code as explicitly requested; "
            "continuation may differ from the original training run.",
            stacklevel=2,
        )
    return artifact


def resume_step(artifact: TrainingArtifact) -> int:
    return int(artifact.metadata["checkpoint"]["step"])


def framework_changed(artifact: TrainingArtifact) -> bool:
    recorded = artifact.metadata.get("provenance", {}).get("framework", {}).get("package_digest")
    return bool(recorded and recorded != capsule_source_digest(Path(__file__).resolve().parents[1]))


def resume_metadata(artifact: TrainingArtifact) -> dict[str, Any]:
    payload = artifact.checkpoint_state or {}
    rng_restored = "rng_key" in payload or "__runner__" in payload
    return {
        "artifact_dir": str(artifact.path),
        "run_id": artifact.metadata.get("run_id"),
        "checkpoint": artifact.metadata["checkpoint"]["latest"],
        "updates_completed": resume_step(artifact),
        "rng_restored": rng_restored,
        "framework_changed": framework_changed(artifact),
    }


def restore_runner(runner: Any, artifact: TrainingArtifact) -> tuple[Any, dict[str, Any]]:
    """Hydrate executable optimizer templates and retain prior metric history."""
    completed = resume_step(artifact)
    if str(artifact.training_config.algorithm).strip().lower() == "grpo":
        state = runner.restore_state(artifact.checkpoint_state)
        count = state.update_count
        metric_key = "metrics_time_group"
    else:
        state = runner.restore_state(artifact.checkpoint_state, updates_completed=completed)
        count = state[5]
        metric_key = "metrics_time_env"
    if int(np.asarray(count)) != completed:
        raise ValueError("Restored runner update count disagrees with checkpoint metadata")
    if jax.tree_util.tree_structure(state) != jax.tree_util.tree_structure(runner.initial_state):
        raise ValueError("Resume checkpoint state structure differs from the runner")
    for actual, template in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(runner.initial_state)):
        if np.shape(actual) != np.shape(template):
            raise ValueError("Resume checkpoint state shape differs from the runner")
    metrics = {
        name: jnp.asarray(values[:completed])
        for name, values in artifact.metrics.get(metric_key, {}).items()
    }
    return state, metrics
