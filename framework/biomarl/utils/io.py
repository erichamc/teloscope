# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Artifact utilities for BioMARL training runs.

This module centralises logic for packaging the output of a training run into a
reusable artifact that downstream analysis code (and future training
continuations) can consume.  Artifacts capture:

* A Flax/Orbax checkpoint containing the latest optimiser state so training can
  resume without manual bookkeeping.
* Lightweight parameter dumps (NPZ) per agent type for quick analysis access.
* The experiment configuration and training configuration used during the run.
* Reward summary statistics (mean + confidence interval) computed across
  environments, along with the raw metric traces.
* Logging metadata that ties the run to TensorBoard and Weights & Biases
  outputs.

Functions in this module follow a "boring" JSON/NPZ on-disk layout to keep the
artifacts inspectable without custom tooling.
"""

from __future__ import annotations

import inspect
from importlib import metadata as importlib_metadata
import json
import math
import os
import re
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Union
import uuid
import platform

from statistics import NormalDist

import jax
import numpy as np
import orbax.checkpoint as ocp
from flax.serialization import to_state_dict

from biomarl.config.schemas import ExperimentCfg
from biomarl.config.experiments import LoadedExperiment
from biomarl.rewards.registry import (
    RewardRegistry,
    available_reward_providers,
    builtin_reward_registry,
    load_reward_provider,
    reward_provider_provenance,
)
from biomarl.workspace import (
    BIOMARL_CAPABILITIES,
    capsule_source_digest,
    digest_path,
    find_task_root,
    git_source_identity,
    load_framework_lock,
    load_task_manifest,
    resolved_data_manifest,
    runtime_source_digest,
)
from biomarl.train.mappo import MAPPOConfig

from .biophysics import biophysical_analysis_metadata
from .network import load_saved_params, save_params
from .migrations import (
    CURRENT_ARTIFACT_VERSION,
    migrate_experiment_config,
    migrate_training_config,
)

PathLike = Union[str, Path]


@dataclass
class LegacyGRPOConfig:
    """Configuration stored with historical GRPO artifacts, for inspection and replay."""

    algorithm: str = "grpo"
    variant: str = "episodic_grpo"
    group_size: int = 8
    horizon: int = 128
    num_envs: int = 64
    score_discount: float = 1.0
    advantage_estimator: str = "grpo_standardized"
    advantage_epsilon: float = 1.0e-6
    decision_weighting: str = "per_type_trajectory_mean"
    trajectory_sum_normalizer: Optional[float] = None
    clip_eps: float = 0.2
    entropy_coef: float = 0.02
    entropy_coef_by_type: Optional[Dict[str, float]] = None
    entropy_coef_schedule: Optional[Dict[str, Any]] = None
    entropy_reduction: str = "joint_scoreable_action"
    learning_rate: float = 5.0e-4
    learning_rate_schedule: Optional[Dict[str, Any]] = None
    max_grad_norm: float = 0.5
    minibatch_groups: int = 2
    epochs: int = 4
    target_kl: Optional[float] = None
    reference_kl_coef: float = 0.0
    reference_policy_artifact: Optional[str] = None
    environment_rng_mode: str = "shared_within_group"

    policy_compute_dtype: Optional[str] = None
    policy_dot_precision: str = "highest"
    use_bfloat16: Optional[bool] = None
    deterministic_birth_death: bool = False
    reset_zero: bool = True
    seed: Optional[int] = None
    policy_ctor: Optional[Callable[..., Any]] = None
    init_params_base_dir: Optional[str] = None
    episode_reward_fn: Optional[Callable[[Any, Any, Any], tuple[Any, Any]]] = None

    log_dir: Optional[str] = None
    log_to_tensorboard: bool = False
    log_to_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_notes: Optional[str] = None
    wandb_tags: Optional[tuple[str, ...]] = None
    wandb_config: Optional[Dict[str, Any]] = None
    wandb_mode: Optional[str] = None
    wandb_sync_tensorboard: bool = False
    log_flush_interval: int = 10


TrainerConfig = Union[MAPPOConfig, LegacyGRPOConfig]

ARTIFACT_VERSION = CURRENT_ARTIFACT_VERSION
DEFAULT_CONFIDENCE_LEVEL = 0.95
GLOBAL_TRAIN_STATE_KEY = "__global__"
ARTIFACT_OWNER_FILE = ".artifact-owner.json"


@dataclass(frozen=True)
class RewardSummary:
    """Summary statistics for rollout rewards aggregated across environments."""

    mean: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    num_envs: int
    num_types: int
    num_updates: int
    sample_axis: str = "env"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "confidence_level": self.confidence_level,
            "num_envs": self.num_envs,
            "num_types": self.num_types,
            "num_updates": self.num_updates,
            "sample_axis": self.sample_axis,
        }


@dataclass(frozen=True)
class ArtifactCompatibility:
    """Availability of progressively stronger historical-artifact operations."""

    inspect: bool = True
    reconstruct: bool = True
    replay: bool = True
    resume: bool = True
    reasons: Mapping[str, str] = field(default_factory=dict)

    def require(self, level: str) -> None:
        if level not in {"inspect", "reconstruct", "replay", "resume"}:
            raise ValueError(f"Unknown artifact compatibility level '{level}'")
        if not bool(getattr(self, level)):
            reason = self.reasons.get(level, "compatibility requirements are unavailable")
            raise RuntimeError(f"Artifact cannot {level}: {reason}")


@dataclass(frozen=True)
class TrainingArtifact:
    """In-memory representation of a saved training artifact."""

    path: Path
    metadata: Dict[str, Any]
    experiment_config: ExperimentCfg
    training_config: TrainerConfig
    reward_summary: Optional[RewardSummary]
    params_by_type: Optional[Dict[str, Any]] = None
    train_state_state_dict: Optional[Dict[str, Any]] = None
    metrics: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    compatibility: ArtifactCompatibility = field(default_factory=ArtifactCompatibility)
    owner_token: Optional[str] = field(default=None, repr=False, compare=False)

    def require(self, level: str) -> None:
        self.compatibility.require(level)

    @property
    def checkpoint_state(self) -> Optional[Dict[str, Any]]:
        """Trainer-owned continuation payload (legacy alias remains available)."""
        return self.train_state_state_dict


@dataclass(frozen=True)
class ArtifactReservation:
    path: Path
    run_id: str
    owner_token: str = field(repr=False)


def _safe_run_component(value: str, *, field_name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._=-]+", "-", str(value).strip()).strip(".-")
    if not normalized or normalized in {".", ".."}:
        raise ValueError(f"{field_name} does not contain a safe artifact path component")
    return normalized


def generate_run_id(prefix: str = "run") -> str:
    """Generate a globally collision-resistant, human-readable run identifier."""
    safe_prefix = _safe_run_component(prefix, field_name="run prefix")
    now = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S%f")[:-3]
    return f"{safe_prefix}-{now}-{uuid.uuid4().hex[:12]}"


def reserve_training_artifact(
    *,
    artifact_root: PathLike,
    run_id: str,
    owner_token: str | None = None,
) -> ArtifactReservation:
    """Atomically reserve a new artifact directory for exactly one writer."""
    root = Path(artifact_root)
    root.mkdir(parents=True, exist_ok=True)
    safe_run_id = _safe_run_component(run_id, field_name="run_id")
    if safe_run_id != run_id:
        raise ValueError(f"run_id must already be a safe path component; use {safe_run_id!r}")
    artifact_dir = root / safe_run_id
    artifact_dir.mkdir(parents=False, exist_ok=False)
    token = owner_token or uuid.uuid4().hex
    owner_record = {
        "schema_version": 1,
        "run_id": safe_run_id,
        "owner_token": token,
        "reserved_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with (artifact_dir / ARTIFACT_OWNER_FILE).open("x", encoding="utf-8") as handle:
            json.dump(owner_record, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except Exception:
        artifact_dir.rmdir()
        raise
    return ArtifactReservation(path=artifact_dir, run_id=safe_run_id, owner_token=token)


def _open_artifact_reservation(
    *,
    artifact_root: PathLike,
    run_id: str,
    owner_token: str | None,
) -> ArtifactReservation:
    artifact_dir = Path(artifact_root) / run_id
    if not artifact_dir.exists():
        return reserve_training_artifact(
            artifact_root=artifact_root,
            run_id=run_id,
            owner_token=owner_token,
        )
    if owner_token is None:
        raise FileExistsError(
            f"Artifact directory already exists: {artifact_dir}. "
            "Pass its owner token for an in-process checkpoint update or use an explicit resume flow."
        )
    owner_path = artifact_dir / ARTIFACT_OWNER_FILE
    if not owner_path.is_file():
        raise PermissionError(
            f"Artifact directory {artifact_dir} has no writer ownership record; refusing overwrite."
        )
    owner_record = json.loads(owner_path.read_text(encoding="utf-8"))
    if owner_record.get("owner_token") != owner_token:
        raise PermissionError(f"Artifact writer token does not own {artifact_dir}")
    return ArtifactReservation(path=artifact_dir, run_id=run_id, owner_token=owner_token)


def _serialize_for_json(value: Any) -> Any:
    """Convert dataclasses, Paths, tuples, and numpy scalars to JSON-friendly forms."""
    if is_dataclass(value):
        return _serialize_for_json(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, (tuple, set)):
        return [_serialize_for_json(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _serialize_for_json(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_serialize_for_json(v) for v in value]
    return value


def _z_score(confidence_level: float) -> float:
    """Return the normal z-score for a given two-sided confidence level."""
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    upper_tail = 0.5 + confidence_level / 2.0
    return NormalDist().inv_cdf(upper_tail)


def compute_reward_summary(
    reward_metrics: np.ndarray,
    *,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> RewardSummary:
    """Compute reward statistics from a metrics tensor shaped [updates, envs, types]."""
    if reward_metrics.ndim != 3:
        raise ValueError("reward_metrics must have shape [updates, envs, types]")
    if reward_metrics.size == 0:
        return RewardSummary(
            mean=float("nan"),
            ci_lower=float("nan"),
            ci_upper=float("nan"),
            confidence_level=confidence_level,
            num_envs=0,
            num_types=0,
            num_updates=0,
        )

    updates, num_envs, num_types = reward_metrics.shape
    # Use final update to report latest performance, averaging across agent types.
    latest = reward_metrics[-1]  # [envs, types]
    per_env = np.nanmean(latest, axis=1)  # average across types per environment
    valid = ~np.isnan(per_env)
    samples = per_env[valid]

    if samples.size == 0:
        mean_reward = float("nan")
        ci_low = float("nan")
        ci_high = float("nan")
    else:
        mean_reward = float(np.mean(samples))
        if samples.size == 1:
            ci_low = ci_high = mean_reward
        else:
            std = float(np.std(samples, ddof=1))
            z = _z_score(confidence_level)
            half_width = z * std / math.sqrt(samples.size)
            ci_low = mean_reward - half_width
            ci_high = mean_reward + half_width

    return RewardSummary(
        mean=float(mean_reward),
        ci_lower=float(ci_low),
        ci_upper=float(ci_high),
        confidence_level=confidence_level,
        num_envs=int(num_envs),
        num_types=int(num_types),
        num_updates=int(updates),
    )


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


@contextmanager
def _atomic_output(path: Path, mode: str, **kwargs: Any) -> Iterator[Any]:
    """Publish a complete file, retaining its predecessor if writing fails."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open(mode, **kwargs) as handle:
            yield handle
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _prepare_train_state_state_dict(
    train_state_by_type: Mapping[str, Any],
    global_train_state: Optional[Any] = None,
) -> Dict[str, Any]:
    """Convert TrainState objects to serialization-friendly state dicts."""
    state_dict = {}
    for agent_type, ts in train_state_by_type.items():
        state = to_state_dict(ts)
        state = jax.tree_util.tree_map(lambda x: np.array(x) if isinstance(x, jax.Array) else x, state)
        state_dict[agent_type] = state
    if global_train_state is not None:
        global_state = to_state_dict(global_train_state)
        global_state = jax.tree_util.tree_map(
            lambda x: np.array(x) if isinstance(x, jax.Array) else x,
            global_state,
        )
        state_dict[GLOBAL_TRAIN_STATE_KEY] = global_state
    return state_dict


def _extract_global_train_state(training_outputs: Mapping[str, Any]) -> Optional[Any]:
    global_state = training_outputs.get("global_train_state")
    if global_state is not None:
        return global_state
    runner_state = training_outputs.get("runner_state")
    if isinstance(runner_state, (tuple, list)) and len(runner_state) >= 5:
        return runner_state[4]
    return None


def _resolve_term_value(cfg: Any, type_name: str):
    """Resolve per-type configuration values that may be scalars or mappings."""
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        if type_name in cfg:
            return cfg[type_name]
        if "default" in cfg:
            return cfg["default"]
        return None
    return cfg


def _extract_initial_alive_metadata(
    runner_state: Any,
    *,
    zero_bistable_term: Optional[Any],
) -> Optional[Dict[str, Any]]:
    """Extract per-type initial alive statistics from a runner_state tuple."""
    if not isinstance(runner_state, (tuple, list)) or len(runner_state) < 2:
        return None
    env_state = runner_state[1]
    if env_state is None:
        return None
    initial_alive = getattr(env_state, "initial_alive", None)
    if not isinstance(initial_alive, Mapping) or not initial_alive:
        return None

    metadata: Dict[str, Any] = {}
    for type_name, mask in initial_alive.items():
        mask_arr = jax.device_get(mask)
        mask_np = np.asarray(mask_arr, dtype=bool)
        if mask_np.ndim == 0:
            mask_np = mask_np.reshape(1, 1)
        if mask_np.ndim == 1:
            mask_np = mask_np.reshape(1, mask_np.shape[0])
        env_counts = mask_np.astype(np.int64).sum(axis=1)
        counts_list = [int(c) for c in env_counts.tolist()]
        capacity = int(mask_np.shape[1])
        fractions = [float(c / capacity) if capacity else 0.0 for c in counts_list]

        entry: Dict[str, Any] = {
            "counts": counts_list,
            "capacity": capacity,
            "fractions": fractions,
        }

        if zero_bistable_term is not None:
            threshold_cfg = getattr(zero_bistable_term, "threshold", None)
            target_cfg = getattr(zero_bistable_term, "target", None)
            threshold_val = _resolve_term_value(threshold_cfg, type_name)
            target_val = _resolve_term_value(target_cfg, type_name)
            if threshold_val is not None and target_val is not None:
                threshold_f = float(threshold_val)
                target_f = float(target_val)
                zero_mask = [c <= threshold_f for c in counts_list]
                effective_targets = [0.0 if zero else target_f for zero in zero_mask]
                entry["zero_bistable"] = {
                    "threshold": threshold_f,
                    "target": target_f,
                    "effective_targets": effective_targets,
                    "target_is_zero": zero_mask,
                }

        metadata[type_name] = entry

    return metadata or None


def _save_metrics_npz(metrics: Mapping[str, Any], path: Path) -> None:
    if not metrics:
        return
    arrays = {name: np.asarray(jax.device_get(value)) for name, value in metrics.items()}
    with _atomic_output(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def _prune_stale_checkpoints(checkpoints_dir: Path, latest_step_name: str) -> None:
    for checkpoint_dir in checkpoints_dir.iterdir():
        if not checkpoint_dir.is_dir():
            continue
        if not checkpoint_dir.name.startswith("step_"):
            continue
        if checkpoint_dir.name == latest_step_name:
            continue
        shutil.rmtree(checkpoint_dir)


def _sanitise_config_dict(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a dataclass/asdict output to JSON-friendly primitives."""
    return _serialize_for_json(dict(raw))


def _runtime_source_provenance(
    *, loaded_experiment: LoadedExperiment | None, framework_version: str
) -> dict[str, Any]:
    framework_root_value = os.environ.get("BIOMARL_FRAMEWORK_ROOT")
    framework_root = (
        Path(framework_root_value).expanduser().resolve()
        if framework_root_value
        else Path(__file__).resolve().parents[2]
    )
    framework = git_source_identity(framework_root)
    framework_runtime_digest = runtime_source_digest(framework_root)
    framework.update(
        {
            "distribution": "biomarl",
            "version": framework_version,
            "package_digest": capsule_source_digest(Path(__file__).resolve().parents[1], version=1),
            "runtime_source_digest": framework_runtime_digest,
            "capabilities": sorted(BIOMARL_CAPABILITIES),
        }
    )

    source_hint = None
    if loaded_experiment is not None:
        source_hint = loaded_experiment.source_path or loaded_experiment.base_dir
    task_root = find_task_root(source_hint)
    task: dict[str, Any] | None = None
    data_manifest: dict[str, Any] | None = None
    framework_lock: dict[str, Any] | None = None
    environment_lock: dict[str, Any] | None = None
    if task_root is not None:
        task_manifest = load_task_manifest(task_root / "task.yaml")
        framework_lock_path = task_root / "framework.lock.json"
        lock = (
            load_framework_lock(framework_lock_path, task_root=task_root)
            if framework_lock_path.is_file()
            else None
        )
        if (
            framework.get("head_commit") is None
            and lock is not None
            and lock.runtime_source_digest == framework_runtime_digest
        ):
            framework.update(
                {
                    "repository": lock.repository,
                    "base_commit": lock.base_commit,
                    "head_commit": lock.head_commit,
                    "dirty": lock.dirty,
                    "diff_digest": lock.diff_digest,
                    "identity_source": "framework_lock",
                }
            )
        elif framework.get("head_commit") is None:
            framework["identity_source"] = "runtime_source_digest"
        task = git_source_identity(task_root)
        if task.get("head_commit") is None:
            task.update(
                {
                    "dirty": None,
                    "git_available": False,
                    "identity_source": "capsule_source_digest",
                }
            )
        task.update(
            {
                "task_id": task_manifest.task_id,
                "version": task_manifest.version,
                "manifest_path": str(task_manifest.path),
                "manifest_digest": digest_path(task_manifest.path),
                "source_digest": capsule_source_digest(task_root),
                "source_digest_version": 2,
                "required_capabilities": list(task_manifest.required_capabilities),
            }
        )
        data_manifest = resolved_data_manifest(
            task_manifest.data_manifest,
            task_root=task_root,
        )
        if lock is not None:
            framework_lock = {
                "path": str(lock.path),
                "digest": digest_path(lock.path),
                "capabilities": list(lock.capabilities),
                "required_capabilities_satisfied": not bool(
                    set(task_manifest.required_capabilities) - set(lock.capabilities)
                ),
                "record": _serialize_for_json(asdict(lock)),
            }
        lock_path = task_root / "uv.lock"
        if not lock_path.is_file():
            lock_path = task_root / "pyproject.toml"
        if lock_path.is_file():
            environment_lock = {"path": str(lock_path), "digest": digest_path(lock_path)}

    launch_request = None
    launch_digest = os.environ.get("BIOMARL_LAUNCH_REQUEST_DIGEST")
    launch_path_value = os.environ.get("BIOMARL_LAUNCH_REQUEST")
    if launch_path_value:
        launch_path = Path(launch_path_value).expanduser().resolve()
        if launch_path.is_file():
            launch_request = {
                "path": str(launch_path),
                "digest": digest_path(launch_path),
            }
    elif launch_digest:
        launch_request = {"path": None, "digest": launch_digest}

    execution_capsule = None
    capsule_manifest_value = os.environ.get("BIOMARL_CAPSULE_MANIFEST")
    config_path_value = os.environ.get("BIOMARL_CONFIG_PATH")
    if capsule_manifest_value or config_path_value:
        execution_capsule = {
            "root": os.environ.get("BIOMARL_CAPSULE_ROOT"),
            "manifest_path": capsule_manifest_value,
            "manifest_digest": (
                digest_path(Path(capsule_manifest_value).expanduser().resolve())
                if capsule_manifest_value
                and Path(capsule_manifest_value).expanduser().is_file()
                else os.environ.get("BIOMARL_CAPSULE_DIGEST")
            ),
            "bundle_digest": os.environ.get("BIOMARL_CAPSULE_BUNDLE_DIGEST"),
            "config_path": config_path_value,
            "config_digest": (
                digest_path(Path(config_path_value).expanduser().resolve())
                if config_path_value
                and Path(config_path_value).expanduser().is_file()
                else os.environ.get("BIOMARL_CONFIG_DIGEST")
            ),
            "executed_config_digest": os.environ.get(
                "BIOMARL_EXECUTED_CONFIG_DIGEST"
            ),
            "environment_id": os.environ.get("BIOMARL_ENVIRONMENT_ID"),
        }

    return {
        "workspace_id": os.environ.get("BIOMARL_WORKSPACE_ID"),
        "environment_id": os.environ.get("BIOMARL_ENVIRONMENT_ID"),
        "variant_id": os.environ.get("BIOMARL_VARIANT_ID"),
        "submission_id": os.environ.get("BIOMARL_SUBMISSION_ID"),
        "framework": framework,
        "task": task,
        "framework_lock": framework_lock,
        "data_manifest": data_manifest,
        "environment_lock": environment_lock,
        "launch_request": launch_request,
        "execution_capsule": execution_capsule,
        "runtime": {
            "python": platform.python_version(),
            "jax": getattr(jax, "__version__", None),
            "platform": platform.platform(),
        },
    }


def create_training_artifact(
    *,
    artifact_root: PathLike,
    env_adapter: Any,
    experiment_config: ExperimentCfg,
    training_config: MAPPOConfig,
    training_outputs: Mapping[str, Any],
    run_id: Optional[str] = None,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    env_config_source: Optional[PathLike] = None,
    loaded_experiment: Optional[LoadedExperiment] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
    save_train_state: bool = True,
    save_npz_params: bool = True,
    keep_all_checkpoints: bool = False,
    owner_token: str | None = None,
) -> TrainingArtifact:
    """Package training outputs into a disk artifact."""
    if str(training_config.algorithm).strip().lower() != "mappo":
        raise ValueError("Only MAPPO training artifacts can be written by this release.")
    artifact_root = Path(artifact_root)
    resolved_run_id = run_id or generate_run_id()
    reservation = _open_artifact_reservation(
        artifact_root=artifact_root,
        run_id=resolved_run_id,
        owner_token=owner_token,
    )
    artifact_dir = reservation.path

    configs_dir = artifact_dir / "configs"
    metrics_dir = artifact_dir / "metrics"
    params_dir = artifact_dir / "params"
    checkpoints_dir = artifact_dir / "checkpoints"

    _ensure_directory(configs_dir)
    _ensure_directory(metrics_dir)
    if save_npz_params:
        _ensure_directory(params_dir)
    if save_train_state:
        _ensure_directory(checkpoints_dir)

    # Persist configs
    experiment_dict = _sanitise_config_dict(asdict(experiment_config))
    training_cfg_dict = _sanitise_config_dict(asdict(training_config))

    with _atomic_output(configs_dir / "experiment.json", "w", encoding="utf-8") as handle:
        json.dump(experiment_dict, handle, indent=2, sort_keys=False)
    with _atomic_output(configs_dir / "training.json", "w", encoding="utf-8") as handle:
        json.dump(training_cfg_dict, handle, indent=2, sort_keys=False)

    params_by_type = training_outputs.get("params_by_type")
    if save_npz_params:
        if params_by_type is None:
            raise ValueError("training_outputs must include 'params_by_type' when save_npz_params=True")
        save_params(params_by_type, params_dir)

    # Metrics
    metrics_time_env = training_outputs.get("metrics_time_env")
    metrics_files: Dict[str, str] = {}
    reward_summary: Optional[RewardSummary] = None
    if metrics_time_env is not None:
        _save_metrics_npz(metrics_time_env, metrics_dir / "metrics_time_env.npz")
        metrics_files["metrics_time_env"] = "metrics/metrics_time_env.npz"
        if "reward" in metrics_time_env:
            reward_summary = compute_reward_summary(
                np.asarray(jax.device_get(metrics_time_env["reward"])),
                confidence_level=confidence_level,
            )
    # Checkpoints
    updates_completed = training_outputs.get("updates_completed")
    num_updates: Optional[int] = None
    if updates_completed is not None:
        num_updates = int(updates_completed)
    elif metrics_time_env:
        first_metric = next(iter(metrics_time_env.values()))
        num_updates = int(first_metric.shape[0])

    checkpoint_rel = None
    train_state_state_dict: Optional[Dict[str, Any]] = None
    if save_train_state:
        explicit_checkpoint_state = training_outputs.get("checkpoint_state")
        if explicit_checkpoint_state is not None:
            train_state_state_dict = jax.tree_util.tree_map(
                lambda value: (
                    np.asarray(value) if isinstance(value, jax.Array) else value
                ),
                explicit_checkpoint_state,
            )
        else:
            train_state_by_type = training_outputs.get("train_state_by_type")
            if train_state_by_type is None:
                raise ValueError(
                    "training_outputs must include 'checkpoint_state' or "
                    "'train_state_by_type' when save_train_state=True"
                )
            global_train_state = _extract_global_train_state(training_outputs)
            train_state_state_dict = _prepare_train_state_state_dict(
                train_state_by_type,
                global_train_state,
            )
        latest_step = int(num_updates or 0)
        step_name = f"step_{latest_step:08d}"
        checkpoint_rel = f"checkpoints/{step_name}"
        checkpointer = ocp.PyTreeCheckpointer()
        checkpointer.save(str(checkpoints_dir / step_name), train_state_state_dict, force=True)

    # Assemble metadata
    adapter_cls = env_adapter if isinstance(env_adapter, type) else type(env_adapter)
    try:
        adapter_path = inspect.getfile(adapter_cls)
    except (TypeError, OSError):
        adapter_path = None

    metadata: Dict[str, Any] = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment_schema_version": int(
            getattr(experiment_config, "schema_version", 2)
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": resolved_run_id,
        "paths": {
            "configs": "configs",
            "metrics": "metrics",
            "params": "params" if save_npz_params else None,
            "checkpoints": "checkpoints" if save_train_state else None,
        },
        "environment": {
            "adapter": f"{adapter_cls.__module__}.{adapter_cls.__qualname__}",
            "adapter_file": adapter_path,
            "config_source": str(env_config_source) if env_config_source else None,
            "type_order": [str(t) for t in getattr(env_adapter, "types", experiment_config.types.keys())],
        },
        "training": {
            "algorithm": str(getattr(training_config, "algorithm", "mappo")),
            "config": training_cfg_dict,
            "num_updates": num_updates,
        },
        "logging": {
            "tensorboard_log_dir": training_outputs.get("log_dir"),
            "configured_log_dir": training_config.log_dir,
            "log_to_tensorboard": training_config.log_to_tensorboard,
            "log_to_wandb": training_config.log_to_wandb,
            "wandb_project": training_config.wandb_project,
            "wandb_entity": training_config.wandb_entity,
            "wandb_run_name": training_config.wandb_run_name,
            "wandb_notes": training_config.wandb_notes,
            "wandb_tags": list(training_config.wandb_tags) if training_config.wandb_tags else None,
        },
        "metrics": metrics_files,
    }
    trainer_metadata = training_outputs.get("trainer_metadata")
    if trainer_metadata is None:
        trainer_metadata = {
            "kind": str(getattr(training_config, "algorithm", "mappo")),
            "variant": "mappo",
            "objective_version": "historical",
        }
    metadata["trainer"] = _serialize_for_json(trainer_metadata)
    try:
        framework_version = importlib_metadata.version("biomarl")
    except importlib_metadata.PackageNotFoundError:
        framework_version = "0.5.0"
    metadata["framework"] = {
        "distribution": "biomarl",
        "version": framework_version,
        "commit": None,
    }
    metadata["provenance"] = _runtime_source_provenance(
        loaded_experiment=loaded_experiment,
        framework_version=framework_version,
    )
    metadata["framework"]["commit"] = metadata["provenance"]["framework"].get(
        "head_commit"
    )
    effective_registry = getattr(env_adapter, "reward_registry", builtin_reward_registry)
    reward_definitions = []
    for instance_name, term in experiment_config.rewards.terms.items():
        definition = effective_registry.resolve(instance_name, term)
        reward_definitions.append(
            {
                "instance": instance_name,
                "kind": definition.kind,
                "provider": definition.provider,
                "provider_api_version": definition.provider_api_version,
                "semantic_version": definition.semantic_version,
            }
        )
    metadata["reward_definitions"] = reward_definitions
    if loaded_experiment is not None:
        reward_provider = next(
            (
                provider["name"]
                for provider in loaded_experiment.provider_provenance
                if provider["name"] != "biomarl"
            ),
            "biomarl",
        )
        provider_record = loaded_experiment.reward_registry.providers.get(reward_provider)
        task_provenance = metadata["provenance"].get("task")
        task_id = task_provenance.get("task_id") if isinstance(task_provenance, Mapping) else None
        task_provider = str(task_id).split(".", 1)[0] if task_id else reward_provider
        task_version = (
            task_provenance.get("version")
            if isinstance(task_provenance, Mapping)
            else None
        )
        metadata["task"] = {
            "provider": task_provider,
            "name": loaded_experiment.task_name,
            "version": task_version
            or (provider_record.version if provider_record is not None else None),
            "source_uri": loaded_experiment.source_uri,
            "digest": loaded_experiment.content_digest,
        }
        metadata["providers"] = [dict(item) for item in loaded_experiment.provider_provenance]
        metadata["assets"] = [
            asset.to_dict() for asset in loaded_experiment.configured_assets()
        ]
    else:
        metadata["task"] = {
            "provider": "biomarl",
            "name": Path(env_config_source).stem if env_config_source else None,
            "version": framework_version,
            "source_uri": str(env_config_source) if env_config_source else None,
            "digest": None,
        }
        metadata["providers"] = [
            {
                "name": name,
                "api_version": provider.api_version,
                "version": provider.version,
            }
            for name, provider in sorted(effective_registry.providers.items())
        ]
        metadata["assets"] = []
    pop_dim_attr = getattr(env_adapter, "population_feature_dim", None)
    population_meta: Optional[Dict[str, Any]] = None
    try:
        pop_dim_int = int(pop_dim_attr) if pop_dim_attr is not None else None
    except (TypeError, ValueError):
        pop_dim_int = None
    if pop_dim_int is not None and pop_dim_int > 0:
        population_meta = {"dimension": pop_dim_int}
        if hasattr(env_adapter, "population_feature_layout"):
            per_type: Dict[str, Any] = {}
            for type_name in getattr(env_adapter, "types", []):
                try:
                    layout = env_adapter.population_feature_layout(type_name)
                except Exception:
                    continue
                serial = layout.to_serializable() if hasattr(layout, "to_serializable") else None
                if serial is not None:
                    per_type[type_name] = serial
            if per_type:
                population_meta["layout"] = per_type
        if hasattr(env_adapter, "population_shared_feature_layout"):
            try:
                shared_layout = env_adapter.population_shared_feature_layout()
            except Exception:
                shared_layout = None
            serial = shared_layout.to_serializable() if shared_layout is not None and hasattr(shared_layout, "to_serializable") else None
            if serial is not None:
                population_meta["shared_layout"] = serial
    if population_meta:
        metadata["environment"]["population_features"] = _serialize_for_json(population_meta)
    try:
        resolved_metadata = None
        if hasattr(env_adapter, "biophysical_resolution_metadata"):
            try:
                resolved_metadata = env_adapter.biophysical_resolution_metadata()
            except Exception:
                resolved_metadata = None
        metadata["environment"]["biophysical_units"] = _serialize_for_json(
            biophysical_analysis_metadata(
                step_duration=float(experiment_config.time.step_duration),
                step_unit=str(experiment_config.time.step_unit),
                resolved_metadata=resolved_metadata,
            )
        )
    except Exception:
        pass
    zero_term = None
    if getattr(experiment_config, "rewards", None) is not None:
        zero_term = experiment_config.rewards.terms.get("zero_bistable_control")
    initial_alive_meta = _extract_initial_alive_metadata(
        training_outputs.get("runner_state"),
        zero_bistable_term=zero_term,
    )
    if initial_alive_meta:
        metadata["environment"]["initial_alive"] = _serialize_for_json(initial_alive_meta)
    if reward_summary is not None:
        metadata["performance"] = {"reward": reward_summary.to_dict()}
    if checkpoint_rel is not None:
        metadata["checkpoint"] = {
            "latest": checkpoint_rel,
            "step": int(num_updates or 0),
            "format": "orbax.PyTreeCheckpointer",
            "payload": (
                "trainer_owned_runner_state"
                if training_outputs.get("checkpoint_state") is not None
                else "legacy_train_state_by_type"
            ),
            "trainer": str(getattr(training_config, "algorithm", "mappo")),
        }
    merged_extra = dict(extra_metadata or {})
    if hasattr(env_adapter, "biophysical_resolution_metadata"):
        try:
            biophysics_resolved = env_adapter.biophysical_resolution_metadata()
        except Exception:
            biophysics_resolved = None
        if biophysics_resolved is not None:
            biophysics_meta = dict(merged_extra.get("biophysics") or {})
            biophysics_meta["resolved"] = _serialize_for_json(biophysics_resolved)
            merged_extra["biophysics"] = biophysics_meta
    if merged_extra:
        metadata["extra"] = _serialize_for_json(merged_extra)

    with _atomic_output(artifact_dir / "metadata.json", "w", encoding="utf-8") as handle:
        json.dump(_serialize_for_json(metadata), handle, indent=2, sort_keys=False)
    # Keep the previously published checkpoint until its replacement is visible.
    if checkpoint_rel is not None and not keep_all_checkpoints:
        _prune_stale_checkpoints(checkpoints_dir, Path(checkpoint_rel).name)

    return TrainingArtifact(
        path=artifact_dir,
        metadata=metadata,
        experiment_config=experiment_config,
        training_config=training_config,
        reward_summary=reward_summary,
        params_by_type=params_by_type if save_npz_params else None,
        train_state_state_dict=train_state_state_dict,
        metrics={},
        compatibility=ArtifactCompatibility(),
        owner_token=reservation.owner_token,
    )


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _coerce_complete_type_order(value: Any, types_dict: Mapping[str, Any]) -> Optional[list[str]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    order: list[str] = []
    seen: set[str] = set()
    for item in value:
        type_name = str(item)
        if type_name in types_dict and type_name not in seen:
            order.append(type_name)
            seen.add(type_name)
    if set(order) != set(types_dict):
        return None
    return order


def _iter_biophysics_applied_type_orders(metadata: Mapping[str, Any]) -> Iterator[Any]:
    containers = (
        metadata.get("extra", {}).get("biophysics", {}).get("resolved", {}),
        metadata.get("environment", {}).get("biophysical_units", {}).get("resolved", {}),
    )
    for container in containers:
        constraints = container.get("constraints") if isinstance(container, Mapping) else None
        if not isinstance(constraints, Sequence) or isinstance(constraints, (str, bytes)):
            continue
        for constraint in constraints:
            if isinstance(constraint, Mapping):
                yield constraint.get("applied_types")


def _resolve_saved_type_order(
    metadata: Mapping[str, Any],
    training_cfg_dict: Mapping[str, Any],
    experiment_cfg_dict: Mapping[str, Any],
) -> Optional[list[str]]:
    types_dict = experiment_cfg_dict.get("types")
    if not isinstance(types_dict, Mapping) or not types_dict:
        return None

    wandb_config = training_cfg_dict.get("wandb_config")
    if not isinstance(wandb_config, Mapping):
        wandb_config = {}

    candidates: list[Any] = [
        metadata.get("environment", {}).get("type_order"),
        metadata.get("extra", {}).get("environment", {}).get("type_order"),
        wandb_config.get("experiment", {}).get("type_order"),
        experiment_cfg_dict.get("type_order"),
    ]
    candidates.extend(_iter_biophysics_applied_type_orders(metadata))
    for candidate in candidates:
        order = _coerce_complete_type_order(candidate, types_dict)
        if order is not None:
            return order
    return None


def _provider_compatibility_reason(
    *,
    provider_name: str,
    installed: Any,
    recorded: Mapping[str, Any] | None,
    recorded_rewards: Sequence[Mapping[str, Any]],
) -> str | None:
    if provider_name == "biomarl" and recorded is None:
        return None
    if recorded is None:
        return (
            f"artifact has no recorded implementation identity for reward provider "
            f"'{provider_name}'"
        )
    current = reward_provider_provenance(installed)
    comparisons = (
        ("api_version", "provider API version"),
        ("version", "provider version"),
        ("implementation_digest", "provider implementation digest"),
    )
    for field_name, label in comparisons:
        expected = recorded.get(field_name)
        actual = current.get(field_name)
        if expected is None:
            return f"artifact does not record {label} for '{provider_name}'"
        if str(expected) != str(actual):
            return (
                f"{label} mismatch for '{provider_name}': artifact={expected}, installed={actual}"
            )

    current_semantics = current.get("reward_semantic_versions", {})
    for reward in recorded_rewards:
        if str(reward.get("provider")) != provider_name:
            continue
        kind = str(reward.get("kind"))
        expected_semantic = reward.get("semantic_version")
        actual_semantic = current_semantics.get(kind)
        if expected_semantic is None:
            return f"artifact does not record reward semantic version for '{kind}'"
        if str(expected_semantic) != str(actual_semantic):
            return (
                f"reward semantic version mismatch for '{kind}': "
                f"artifact={expected_semantic}, installed={actual_semantic}"
            )
    return None


def _mappo_optimizer_semantics_reason(
    *,
    training_config: TrainerConfig,
    metadata: Mapping[str, Any],
) -> str | None:
    """Reject optimizer resume when recorded MAPPO target semantics disagree."""
    if str(getattr(training_config, "algorithm", "mappo")).lower() != "mappo":
        return None
    configured_mode = str(
        getattr(training_config, "global_credit_mode", "env_shared")
        or "env_shared"
    ).strip().lower()
    configured_input_profile = str(
        getattr(training_config, "agent_global_critic_input_profile", "existing")
        or "existing"
    ).strip().lower()
    configured_individual_profile = str(
        getattr(training_config, "individual_critic_input_profile", "existing")
        or "existing"
    ).strip().lower()
    trainer_metadata = metadata.get("trainer")
    if not isinstance(trainer_metadata, Mapping):
        if configured_individual_profile == "compact_state":
            return (
                "MAPPO optimizer metadata is missing for compact individual "
                "critic input"
            )
        if configured_mode == "agent_life_gae":
            return (
                "MAPPO optimizer metadata is missing for agent_life_gae; "
                "resume cannot verify target semantics"
            )
        return None
    individual_critic = trainer_metadata.get("individual_critic")
    if configured_individual_profile == "compact_state":
        if not isinstance(individual_critic, Mapping):
            return (
                "MAPPO optimizer compact individual-critic metadata is missing"
            )
        recorded_individual_profile = str(
            individual_critic.get("input_profile", "")
        ).strip().lower()
        if recorded_individual_profile != configured_individual_profile:
            return (
                "MAPPO optimizer individual critic input-profile mismatch: "
                f"training config={configured_individual_profile!r}, checkpoint "
                f"metadata={recorded_individual_profile!r}"
            )
        recorded_individual_objective = individual_critic.get(
            "objective_version"
        )
        if recorded_individual_objective != "individual_gae_compact_state_v1":
            return (
                "MAPPO optimizer individual critic objective mismatch: compact "
                "input requires 'individual_gae_compact_state_v1', checkpoint "
                f"metadata records {recorded_individual_objective!r}"
            )
    elif isinstance(individual_critic, Mapping):
        recorded_individual_profile = str(
            individual_critic.get("input_profile", "existing")
        ).strip().lower()
        if recorded_individual_profile != configured_individual_profile:
            return (
                "MAPPO optimizer individual critic input-profile mismatch: "
                f"training config={configured_individual_profile!r}, checkpoint "
                f"metadata={recorded_individual_profile!r}"
            )
    global_credit = trainer_metadata.get("global_credit")
    if not isinstance(global_credit, Mapping):
        if configured_mode == "agent_life_gae":
            return (
                "MAPPO optimizer global-credit metadata is missing for "
                "agent_life_gae"
            )
        return None
    recorded_mode_raw = global_credit.get("mode")
    if recorded_mode_raw is None and configured_mode == "agent_life_gae":
        return (
            "MAPPO optimizer global-credit mode metadata is missing for "
            "agent_life_gae"
        )
    if recorded_mode_raw is not None:
        recorded_mode = str(recorded_mode_raw).strip().lower()
        if recorded_mode != configured_mode:
            return (
                "MAPPO optimizer global-credit mode mismatch: "
                f"training config={configured_mode!r}, checkpoint metadata="
                f"{recorded_mode!r}"
            )
    recorded_input_profile = global_credit.get(
        "agent_global_critic_input_profile"
    )
    if recorded_input_profile is None:
        if configured_input_profile == "compact_state":
            return (
                "MAPPO optimizer compact critic input metadata is missing"
            )
    elif str(recorded_input_profile).strip().lower() != configured_input_profile:
        return (
            "MAPPO optimizer agent-global critic input-profile mismatch: "
            f"training config={configured_input_profile!r}, checkpoint metadata="
            f"{str(recorded_input_profile).strip().lower()!r}"
        )

    expected_target = (
        "life_safe_agent_td_lambda_return"
        if configured_mode == "agent_life_gae"
        else "environment_global_td_lambda_return"
    )
    recorded_target = global_credit.get("target")
    if recorded_target is None and configured_mode == "agent_life_gae":
        return (
            "MAPPO optimizer global-credit target metadata is missing for "
            "agent_life_gae"
        )
    if recorded_target is not None and str(recorded_target) != expected_target:
        return (
            "MAPPO optimizer global-credit target mismatch: "
            f"mode={configured_mode!r} expects {expected_target!r}, checkpoint "
            f"metadata records {recorded_target!r}"
        )
    if configured_mode == "agent_life_gae":
        recorded_version = global_credit.get("objective_version")
        if recorded_version is None:
            return (
                "MAPPO optimizer global-credit objective metadata is missing "
                "for agent_life_gae"
            )
        expected_version = (
            "agent_life_gae_compact_state_v1"
            if configured_input_profile == "compact_state"
            else "agent_life_gae_v1"
        )
        if str(recorded_version) != expected_version:
            return (
                "MAPPO optimizer global-credit objective mismatch: "
                f"agent_life_gae with input profile "
                f"{configured_input_profile!r} requires {expected_version!r}, checkpoint "
                f"metadata records {recorded_version!r}"
            )
    return None


def _first_dense_kernel_input_width(params: Any) -> int | None:
    """Return the input width of the first named dense kernel in a subtree."""

    candidates: list[tuple[tuple[str, ...], int]] = []

    def visit(node: Any, path: tuple[str, ...]) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                visit(value, path + (str(key),))
            return
        array = np.asarray(node)
        if path and path[-1] == "kernel" and array.ndim == 2:
            candidates.append((path, int(array.shape[0])))

    visit(params, ())
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _mappo_compact_contract_reason(
    *,
    training_config: TrainerConfig,
    metadata: Mapping[str, Any],
    experiment_config: ExperimentCfg,
    params_by_type: Optional[Mapping[str, Any]],
    reward_registry: RewardRegistry,
) -> str | None:
    """Verify a compact critic's saved feature contract before model apply."""

    if str(getattr(training_config, "algorithm", "mappo")).lower() != "mappo":
        return None
    profile = str(
        getattr(training_config, "agent_global_critic_input_profile", "existing")
        or "existing"
    ).strip().lower()
    trainer = metadata.get("trainer")
    global_credit = trainer.get("global_credit") if isinstance(trainer, Mapping) else None
    recorded_profile = (
        global_credit.get("agent_global_critic_input_profile")
        if isinstance(global_credit, Mapping)
        else None
    )
    if profile != "compact_state":
        if recorded_profile is not None and str(recorded_profile).strip().lower() != profile:
            return (
                "agent-global critic input-profile mismatch: training config="
                f"{profile!r}, metadata={str(recorded_profile).strip().lower()!r}"
            )
        return None
    configured_mode = str(
        getattr(training_config, "global_credit_mode", "env_shared")
    ).strip().lower()
    if configured_mode not in {"agent_conditioned", "agent_life_gae"}:
        return (
            "compact_state checkpoint requires global_credit_mode="
            "'agent_conditioned' or 'agent_life_gae'"
        )
    if not isinstance(global_credit, Mapping):
        return "compact_state checkpoint is missing trainer global-credit metadata"
    if str(recorded_profile or "").strip().lower() != "compact_state":
        return "compact_state checkpoint is missing matching input-profile metadata"
    recorded_specs = global_credit.get("agent_global_critic_features")
    if not isinstance(recorded_specs, Mapping) or not recorded_specs:
        return "compact_state checkpoint is missing ordered feature specifications"

    try:
        from biomarl.envs.adapter.critic_features import (
            build_agent_critic_feature_spec,
        )
        from biomarl.envs.adapter.marl_env import BioMAREnv

        resolved_biophysics = (
            metadata.get("extra", {}).get("biophysics", {}).get("resolved")
            if isinstance(metadata.get("extra"), Mapping)
            else None
        )
        env = BioMAREnv(
            experiment_config,
            resolved_biophysics=resolved_biophysics,
            reward_registry=reward_registry,
        )
        trainable_types = tuple(
            name
            for name in env.types
            if bool(env.type_static[name].trainable)
        )
        env.enable_agent_critic_contact_geometry(trainable_types)
        if set(recorded_specs) != set(trainable_types):
            return (
                "compact_state feature type set mismatch: metadata="
                f"{sorted(recorded_specs)}, reconstructed={sorted(trainable_types)}"
            )
        for type_name in trainable_types:
            reconstructed = build_agent_critic_feature_spec(env, type_name)
            recorded = recorded_specs[type_name]
            if not isinstance(recorded, Mapping):
                return f"compact_state feature metadata for {type_name!r} is malformed"
            recorded_fingerprint = str(recorded.get("fingerprint", ""))
            if recorded_fingerprint != reconstructed.fingerprint:
                return (
                    f"compact_state feature fingerprint mismatch for {type_name!r}: "
                    f"metadata={recorded_fingerprint!r}, reconstructed="
                    f"{reconstructed.fingerprint!r}"
                )
            recorded_width = int(recorded.get("width", -1))
            if recorded_width != reconstructed.width:
                return (
                    f"compact_state feature width mismatch for {type_name!r}: "
                    f"metadata={recorded_width}, reconstructed={reconstructed.width}"
                )
            ts = env.type_static[type_name]
            existing_width = (
                int(ts.obs_dim)
                + int(ts.tf_dim)
                + int(getattr(env, "population_feature_dim", 0))
                + (1 if bool(ts.has_policy_mutation) else 0)
            )
            effective_width = existing_width + int(ts.R) + reconstructed.width + 1
            recorded_effective_width = int(
                recorded.get("effective_global_input_width", -1)
            )
            if recorded_effective_width != effective_width:
                return (
                    f"compact_state global-head input width mismatch for {type_name!r}: "
                    f"metadata={recorded_effective_width}, reconstructed={effective_width}"
                )
            if params_by_type is not None and type_name in params_by_type:
                params = params_by_type[type_name]
                if isinstance(params, Mapping) and "params" in params:
                    params = params["params"]
                global_params = (
                    params.get("global_value_fn")
                    if isinstance(params, Mapping)
                    else None
                )
                if global_params is None:
                    return (
                        f"compact_state parameters for {type_name!r} are missing "
                        "global_value_fn"
                    )
                parameter_width = _first_dense_kernel_input_width(global_params)
                if parameter_width is None:
                    return (
                        f"compact_state parameters for {type_name!r} have no "
                        "global-value dense input kernel"
                    )
                if parameter_width != effective_width:
                    return (
                        f"compact_state parameter input width mismatch for {type_name!r}: "
                        f"parameters={parameter_width}, reconstructed={effective_width}"
                    )
    except Exception as exc:
        return f"compact_state feature contract reconstruction failed: {exc}"
    return None


def _mappo_individual_compact_contract_reason(
    *,
    training_config: TrainerConfig,
    metadata: Mapping[str, Any],
    experiment_config: ExperimentCfg,
    params_by_type: Optional[Mapping[str, Any]],
    reward_registry: RewardRegistry,
) -> str | None:
    """Verify compact individual-critic metadata and value-head geometry."""

    if str(getattr(training_config, "algorithm", "mappo")).lower() != "mappo":
        return None
    profile = str(
        getattr(training_config, "individual_critic_input_profile", "existing")
        or "existing"
    ).strip().lower()
    trainer = metadata.get("trainer")
    individual = (
        trainer.get("individual_critic")
        if isinstance(trainer, Mapping)
        else None
    )
    recorded_profile = (
        individual.get("input_profile")
        if isinstance(individual, Mapping)
        else None
    )
    if profile != "compact_state":
        if (
            recorded_profile is not None
            and str(recorded_profile).strip().lower() != profile
        ):
            return (
                "individual critic input-profile mismatch: training config="
                f"{profile!r}, metadata="
                f"{str(recorded_profile).strip().lower()!r}"
            )
        return None
    if not isinstance(individual, Mapping):
        return "compact individual critic is missing trainer metadata"
    if str(recorded_profile or "").strip().lower() != "compact_state":
        return "compact individual critic is missing matching input-profile metadata"
    if individual.get("target") != "individual_gae_return":
        return "compact individual critic is missing its individual-GAE target metadata"
    if individual.get("objective_version") != "individual_gae_compact_state_v1":
        return "compact individual critic has incompatible objective metadata"
    recorded_specs = individual.get("agent_critic_features")
    if not isinstance(recorded_specs, Mapping) or not recorded_specs:
        return "compact individual critic is missing ordered feature specifications"

    try:
        from biomarl.envs.adapter.critic_features import (
            build_agent_critic_feature_spec,
        )
        from biomarl.envs.adapter.marl_env import BioMAREnv

        resolved_biophysics = (
            metadata.get("extra", {}).get("biophysics", {}).get("resolved")
            if isinstance(metadata.get("extra"), Mapping)
            else None
        )
        env = BioMAREnv(
            experiment_config,
            resolved_biophysics=resolved_biophysics,
            reward_registry=reward_registry,
        )
        trainable_types = tuple(
            name
            for name in env.types
            if bool(env.type_static[name].trainable)
        )
        env.enable_agent_critic_contact_geometry(trainable_types)
        if set(recorded_specs) != set(trainable_types):
            return (
                "compact individual feature type set mismatch: metadata="
                f"{sorted(recorded_specs)}, reconstructed={sorted(trainable_types)}"
            )
        for type_name in trainable_types:
            reconstructed = build_agent_critic_feature_spec(env, type_name)
            recorded = recorded_specs[type_name]
            if not isinstance(recorded, Mapping):
                return (
                    "compact individual feature metadata for "
                    f"{type_name!r} is malformed"
                )
            recorded_fingerprint = str(recorded.get("fingerprint", ""))
            if recorded_fingerprint != reconstructed.fingerprint:
                return (
                    "compact individual feature fingerprint mismatch for "
                    f"{type_name!r}: metadata={recorded_fingerprint!r}, "
                    f"reconstructed={reconstructed.fingerprint!r}"
                )
            recorded_width = int(recorded.get("width", -1))
            if recorded_width != reconstructed.width:
                return (
                    f"compact individual feature width mismatch for {type_name!r}: "
                    f"metadata={recorded_width}, reconstructed={reconstructed.width}"
                )
            ts = env.type_static[type_name]
            existing_width = (
                int(ts.obs_dim)
                + int(ts.tf_dim)
                + int(getattr(env, "population_feature_dim", 0))
                + (1 if bool(ts.has_policy_mutation) else 0)
            )
            effective_width = (
                existing_width + int(ts.R) + reconstructed.width + 1
            )
            recorded_effective_width = int(
                recorded.get("effective_individual_input_width", -1)
            )
            if recorded_effective_width != effective_width:
                return (
                    "compact individual-head input width mismatch for "
                    f"{type_name!r}: metadata={recorded_effective_width}, "
                    f"reconstructed={effective_width}"
                )
            if params_by_type is not None and type_name in params_by_type:
                params = params_by_type[type_name]
                if isinstance(params, Mapping) and "params" in params:
                    params = params["params"]
                value_params = (
                    params.get("value_fn")
                    if isinstance(params, Mapping)
                    else None
                )
                if value_params is None:
                    return (
                        f"compact individual parameters for {type_name!r} are "
                        "missing value_fn"
                    )
                parameter_width = _first_dense_kernel_input_width(value_params)
                if parameter_width is None:
                    return (
                        f"compact individual parameters for {type_name!r} have "
                        "no value dense input kernel"
                    )
                if parameter_width != effective_width:
                    return (
                        "compact individual parameter input width mismatch for "
                        f"{type_name!r}: parameters={parameter_width}, "
                        f"reconstructed={effective_width}"
                    )
    except Exception as exc:
        return f"compact individual feature contract reconstruction failed: {exc}"
    return None


def load_training_artifact(
    artifact_path: PathLike,
    *,
    load_params: bool = True,
    load_train_state: bool = False,
    reward_registry: RewardRegistry | None = None,
    compatibility_level: str = "inspect",
    allow_framework_mismatch: bool = False,
) -> TrainingArtifact:
    """Load a training artifact from disk.

    ``allow_framework_mismatch`` permits an explicitly requested continuation
    after a code change. Provider, capability and optimizer checks still apply.
    """
    if compatibility_level not in {"inspect", "reconstruct", "replay", "resume"}:
        raise ValueError(f"Unknown compatibility_level '{compatibility_level}'")
    artifact_dir = Path(artifact_path)
    metadata = _load_json(artifact_dir / "metadata.json")
    artifact_version = str(metadata.get("artifact_version", "1.0"))

    configs_dir = artifact_dir / metadata["paths"]["configs"]
    experiment_cfg_dict = migrate_experiment_config(
        _load_json(configs_dir / "experiment.json"),
        artifact_version=artifact_version,
    )
    training_cfg_dict = migrate_training_config(
        _load_json(configs_dir / "training.json"),
        artifact_version=artifact_version,
    )

    type_order = _resolve_saved_type_order(metadata, training_cfg_dict, experiment_cfg_dict)
    types_dict = experiment_cfg_dict.get("types")
    if isinstance(types_dict, dict) and type_order is not None:
        ordered_types = {
            str(type_name): types_dict[str(type_name)]
            for type_name in type_order
            if str(type_name) in types_dict
        }
        for type_name, type_cfg in types_dict.items():
            if type_name not in ordered_types:
                ordered_types[type_name] = type_cfg
        experiment_cfg_dict["types"] = ordered_types

    saved_policy = metadata.get("extra", {}).get("policy") or {}
    legacy_policy = str(saved_policy.get("kind", "")).lower() in {"bio", "biopolicy"}
    try:
        experiment_config = ExperimentCfg(**experiment_cfg_dict)
    except (TypeError, ValueError) as exc:
        if legacy_policy:
            raise ValueError("This BioPolicy experiment schema requires the recorded framework revision.") from exc
        raise
    algorithm = str(training_cfg_dict.get("algorithm", "mappo")).strip().lower()
    if algorithm == "grpo":
        training_config = LegacyGRPOConfig(**training_cfg_dict)
    else:
        training_config = MAPPOConfig(**training_cfg_dict)

    reward_summary = None
    performance = metadata.get("performance", {})
    reward_meta = performance.get("reward") or performance.get("episode_score")
    if reward_meta is not None:
        reward_summary = RewardSummary(
            mean=float(reward_meta["mean"]),
            ci_lower=float(reward_meta["ci_lower"]),
            ci_upper=float(reward_meta["ci_upper"]),
            confidence_level=float(reward_meta["confidence_level"]),
            num_envs=int(reward_meta["num_envs"]),
            num_types=int(reward_meta["num_types"]),
            num_updates=int(reward_meta["num_updates"]),
            sample_axis=reward_meta.get("sample_axis", "env"),
        )

    params_by_type = None
    if load_params and metadata["paths"].get("params"):
        params_dir = artifact_dir / metadata["paths"]["params"]
        params_by_type = load_saved_params(params_dir)

    train_state_state_dict = None
    if load_train_state and metadata.get("checkpoint"):
        checkpoint_rel = metadata["checkpoint"]["latest"]
        checkpoint_dir = artifact_dir / checkpoint_rel
        checkpointer = ocp.PyTreeCheckpointer()
        train_state_state_dict = checkpointer.restore(str(checkpoint_dir))

    metrics: Dict[str, Dict[str, np.ndarray]] = {}
    for key, rel_path in metadata.get("metrics", {}).items():
        metrics_path = artifact_dir / rel_path
        if metrics_path.exists():
            metrics[key] = dict(np.load(metrics_path))

    requested_providers = set(
        str(name) for name in getattr(experiment_config.rewards, "providers", ())
    )
    effective_registry = reward_registry or builtin_reward_registry
    provider_load_errors: dict[str, str] = {}
    if compatibility_level != "inspect":
        for provider_name in sorted(requested_providers):
            if provider_name == "biomarl" or effective_registry.has_provider(provider_name):
                continue
            try:
                effective_registry = effective_registry.extend(load_reward_provider(provider_name))
            except Exception as exc:
                provider_load_errors[provider_name] = str(exc)
    provided_names = set(effective_registry.provider_names())
    missing_providers = sorted(requested_providers - provided_names)
    reasons: Dict[str, str] = {}
    incompatibilities: list[str] = []
    recorded_provider_records = {
        str(record.get("name")): record
        for record in metadata.get("providers", [])
        if isinstance(record, Mapping) and record.get("name")
    }
    recorded_rewards = tuple(
        record
        for record in metadata.get("reward_definitions", [])
        if isinstance(record, Mapping)
    )
    for provider_name in sorted(requested_providers & provided_names):
        provider = effective_registry.providers[provider_name]
        reason = _provider_compatibility_reason(
            provider_name=provider_name,
            installed=provider,
            recorded=recorded_provider_records.get(provider_name),
            recorded_rewards=recorded_rewards,
        )
        if reason:
            incompatibilities.append(reason)

    if not missing_providers:
        compact_contract_reason = _mappo_compact_contract_reason(
            training_config=training_config,
            metadata=metadata,
            experiment_config=experiment_config,
            params_by_type=params_by_type,
            reward_registry=effective_registry,
        )
        if compact_contract_reason:
            incompatibilities.append(compact_contract_reason)
        individual_compact_reason = _mappo_individual_compact_contract_reason(
            training_config=training_config,
            metadata=metadata,
            experiment_config=experiment_config,
            params_by_type=params_by_type,
            reward_registry=effective_registry,
        )
        if individual_compact_reason:
            incompatibilities.append(individual_compact_reason)

    recorded_framework = metadata.get("provenance", {}).get("framework", {})
    if isinstance(recorded_framework, Mapping) and recorded_framework.get("package_digest"):
        current_framework_digest = capsule_source_digest(Path(__file__).resolve().parents[1], version=1)
        if (
            str(recorded_framework["package_digest"]) != current_framework_digest
            and not allow_framework_mismatch
        ):
            incompatibilities.append(
                "BioMARL implementation digest differs from the artifact's recorded framework"
            )
    required_capabilities = set()
    recorded_task = metadata.get("provenance", {}).get("task")
    if isinstance(recorded_task, Mapping):
        required_capabilities.update(str(item) for item in recorded_task.get("required_capabilities", []))
    missing_capabilities = sorted(required_capabilities - set(BIOMARL_CAPABILITIES))
    if missing_capabilities:
        incompatibilities.append(
            "BioMARL is missing required capabilities: " + ", ".join(missing_capabilities)
        )

    reconstruct = not missing_providers and not incompatibilities
    replay = reconstruct
    checkpoint_meta = metadata.get("checkpoint") or {}
    checkpoint_rel = checkpoint_meta.get("latest") if isinstance(checkpoint_meta, Mapping) else None
    checkpoint_available = bool(
        checkpoint_rel and (artifact_dir / str(checkpoint_rel)).exists()
    )
    optimizer_semantics_reason = _mappo_optimizer_semantics_reason(
        training_config=training_config,
        metadata=metadata,
    )
    resume = (
        reconstruct
        and checkpoint_available
        and optimizer_semantics_reason is None
    )
    if missing_providers:
        details = "; ".join(
            f"{name}: {provider_load_errors[name]}"
            for name in missing_providers
            if name in provider_load_errors
        )
        if compatibility_level == "inspect":
            action = "request reconstruct/replay/resume verification or pass a compatible RewardRegistry"
        else:
            action = "install them or pass a compatible RewardRegistry"
        reason = "missing reward provider(s) " + ", ".join(missing_providers) + f"; {action}"
        if details:
            reason += f" ({details})"
        reasons["reconstruct"] = reason
        reasons["replay"] = reason
        reasons["resume"] = reason
    elif incompatibilities:
        reason = "; ".join(incompatibilities)
        reasons["reconstruct"] = reason
        reasons["replay"] = reason
        reasons["resume"] = reason
    elif not checkpoint_available:
        reasons["resume"] = "the artifact does not contain an optimizer checkpoint"
    elif optimizer_semantics_reason is not None:
        reasons["resume"] = optimizer_semantics_reason
    if algorithm == "grpo":
        resume = False
        reasons["resume"] = "GRPO training requires the recorded framework revision"
    if legacy_policy:
        replay = resume = False
        reasons["replay"] = reasons["resume"] = "BioPolicy requires the recorded framework revision"
    compatibility = ArtifactCompatibility(
        inspect=True,
        reconstruct=reconstruct,
        replay=replay,
        resume=resume,
        reasons=reasons,
    )

    return TrainingArtifact(
        path=artifact_dir,
        metadata=metadata,
        experiment_config=experiment_config,
        training_config=training_config,
        reward_summary=reward_summary,
        params_by_type=params_by_type,
        train_state_state_dict=train_state_state_dict,
        metrics=metrics,
        compatibility=compatibility,
    )


__all__ = [
    "TrainingArtifact",
    "ArtifactCompatibility",
    "RewardSummary",
    "compute_reward_summary",
    "create_training_artifact",
    "generate_run_id",
    "load_training_artifact",
    "GLOBAL_TRAIN_STATE_KEY",
]
