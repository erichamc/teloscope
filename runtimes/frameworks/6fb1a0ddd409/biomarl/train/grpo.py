# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Global episodic grouped policy optimization for BioMARL.

This trainer is deliberately parallel to MAPPO.  It uses complete matched
environment trajectories as comparison-group members, reduces the final
composed global reward stream to one outcome per trajectory, and optimizes only
decentralized actor parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
import re
import time
import warnings

import jax
import jax.numpy as jnp
from jax.experimental import io_callback as jax_io_callback
import jax.lax as lax
import numpy as np
import optax
from flax import serialization, struct, traverse_util
from flax.core import FrozenDict, freeze, unfreeze
from flax.training.train_state import TrainState as FlaxTrainState

from biomarl.agents.policies.biopolicy import (
    BioPolicy,
    GenericPolicy,
    resolve_generic_compute_dtype,
    resolve_generic_dot_precision,
)
from biomarl.agents.policies.constructor import build_policy_ctor
from biomarl.agents.policies.packer import RATE_ORDER
from biomarl.agents.policies.rollout import (
    build_batched_actor_sampler,
    build_rollout_ops,
    build_static_action_score_mask,
    execute_batched_policy_step,
)
from biomarl.envs.core.action_scoring import (
    LIFECYCLE_BIRTH_BIT,
    LIFECYCLE_DEATH_BIT,
    LIFECYCLE_DIFFERENTIATE_BIT,
)
from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.rewards.registry import (
    RewardRegistry,
    builtin_reward_registry,
    resolve_reward_registry,
)
from biomarl.utils.schedules import scheduled_scalar

from .mappo import (
    _StreamingMetricLogger,
    _TensorBoardLogger,
    _WandbLogger,
    _coerce_and_merge_frozen_init_params,
    _coerce_and_validate_init_params,
    _resolve_type_init_overrides,
    _should_log_direct_wandb_metrics,
)
from .rollout_buffers import GRPOGlobalBuffers, GRPOTypeBuffers


GRPO_OBJECTIVE_VERSION = "1"
SUPPORTED_ADVANTAGE_ESTIMATORS = frozenset(
    {"grpo_standardized", "rloo_centered"}
)
SUPPORTED_DECISION_WEIGHTINGS = frozenset(
    {
        "per_type_trajectory_mean",
        "per_type_decision_mean",
        "per_type_trajectory_sum",
    }
)
GRPO_TYPE_METRIC_NAMES = (
    "policy_loss",
    "entropy",
    "entropy_coef",
    "total_loss",
    "behavior_kl",
    "reference_kl",
    "clip_fraction",
    "task_trajectories",
    "aux_trajectories",
    "task_decisions",
    "aux_decisions",
    "grad_norm",
    "learning_rate",
    "applied_updates",
    "kl_stop",
    "evaluated_minibatches",
    "active_scoreable_coordinates",
)


@dataclass
class GRPOConfig:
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
    episode_reward_fn: Optional[Callable[[Any, Any, Any], Tuple[Any, Any]]] = None

    log_dir: Optional[str] = None
    log_to_tensorboard: bool = False
    log_to_wandb: bool = False
    wandb_project: Optional[str] = None
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_notes: Optional[str] = None
    wandb_tags: Optional[Tuple[str, ...]] = None
    wandb_config: Optional[Dict[str, Any]] = None
    wandb_mode: Optional[str] = None
    wandb_sync_tensorboard: bool = False
    log_flush_interval: int = 10


@dataclass(frozen=True)
class GRPOEligibility:
    physical_trajectories: int
    group_size: int
    base_groups: int
    global_terms: Tuple[str, ...]
    minimum_horizon_by_term: Mapping[str, int]
    potentially_scoreable_types: Tuple[str, ...]


@struct.dataclass
class GroupAdvantageResult:
    advantage: jnp.ndarray
    admissible: jnp.ndarray
    signal: jnp.ndarray
    mean: jnp.ndarray
    std: jnp.ndarray
    value_range: jnp.ndarray
    rank_count: jnp.ndarray
    tie_count: jnp.ndarray


@struct.dataclass
class GRPOTrainState(FlaxTrainState):
    lr_schedule: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = struct.field(
        pytree_node=False,
        default=None,
    )
    actor_eval_method: Optional[Callable[..., Any]] = struct.field(
        pytree_node=False,
        default=None,
    )


@struct.dataclass
class GRPORunnerState:
    """Exact outer-update continuation state; no terminal env state is needed."""

    train_state_by_type: Dict[str, GRPOTrainState]
    rng_key: jax.Array
    update_count: jnp.ndarray


@dataclass
class GRPOCompiledRunner:
    run_steps: Callable[
        [GRPORunnerState, int],
        Tuple[GRPORunnerState, Dict[str, jnp.ndarray], Dict[str, Any]],
    ]
    initial_state: GRPORunnerState
    trainer_metadata: Mapping[str, Any]

    def checkpoint_state(self, state: GRPORunnerState) -> Dict[str, Any]:
        """Return the trainer-owned state dictionary saved by artifacts."""
        return serialization.to_state_dict(state)

    def restore_state(self, payload: Mapping[str, Any]) -> GRPORunnerState:
        """Hydrate a saved state against this runner's executable template."""
        return serialization.from_state_dict(self.initial_state, dict(payload))


def _resolve_policy_precision(
    config: GRPOConfig,
) -> Tuple[str, jnp.dtype, str, Any]:
    compute_name = config.policy_compute_dtype
    legacy = config.use_bfloat16
    if compute_name is None:
        if legacy is None:
            compute_name = "fp32"
        else:
            compute_name = "bf16" if bool(legacy) else "fp16"
            warnings.warn(
                "GRPOConfig.use_bfloat16 is deprecated; set "
                f"policy_compute_dtype={compute_name!r} explicitly.",
                DeprecationWarning,
                stacklevel=3,
            )
    else:
        compute_name = str(compute_name).strip().lower()
        if legacy is not None:
            legacy_name = "bf16" if bool(legacy) else "fp16"
            if compute_name != legacy_name:
                raise ValueError(
                    "Conflicting policy precision settings: "
                    f"policy_compute_dtype={compute_name!r} but "
                    f"use_bfloat16={legacy!r} means {legacy_name!r}."
                )
    dot_name = str(config.policy_dot_precision).strip().lower()
    return (
        compute_name,
        resolve_generic_compute_dtype(compute_name),
        dot_name,
        resolve_generic_dot_precision(dot_name),
    )


def _merge_schedule_cfg(
    schedule_cfg: Optional[Mapping[str, Any]],
    *,
    base_value: float,
    default_end: float,
    default_steps: int,
) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "enabled": True,
        "kind": "linear",
        "start": float(base_value),
        "end": float(default_end),
        "steps": max(int(default_steps), 1),
        "midpoint": 0.5,
        "steepness": 3.0,
    }
    if schedule_cfg is not None:
        if not isinstance(schedule_cfg, Mapping):
            raise ValueError(
                f"Schedule config must be a mapping, got {type(schedule_cfg)!r}"
            )
        for key, value in schedule_cfg.items():
            if key == "enabled" or value is not None:
                merged[key] = value
    return merged


def _build_schedule(
    base_value: float,
    schedule_cfg: Optional[Mapping[str, Any]],
    *,
    default_end: float,
    default_steps: int,
    name: str,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    merged = _merge_schedule_cfg(
        schedule_cfg,
        base_value=base_value,
        default_end=default_end,
        default_steps=default_steps,
    )
    scheduled_scalar(
        jnp.asarray(base_value, dtype=jnp.float32),
        merged,
        jnp.asarray(0, dtype=jnp.int32),
        schedule_name=name,
    )

    def _schedule(step: jnp.ndarray) -> jnp.ndarray:
        return scheduled_scalar(
            jnp.asarray(base_value, dtype=jnp.float32),
            merged,
            step,
            schedule_name=name,
        )

    return _schedule


def _global_norm(tree: Any) -> jnp.ndarray:
    leaves = [leaf for leaf in jax.tree_util.tree_leaves(tree) if leaf is not None]
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)
    return jnp.sqrt(
        sum(jnp.sum(jnp.square(leaf.astype(jnp.float32))) for leaf in leaves)
        + jnp.asarray(1.0e-16, dtype=jnp.float32)
    )


def _apply_optimizer_step(
    state: GRPOTrainState,
    grads: Any,
    learning_rate: jnp.ndarray,
) -> GRPOTrainState:
    updates, opt_state = state.tx.update(grads, state.opt_state, state.params)
    learning_rate = jnp.asarray(learning_rate, dtype=jnp.float32)
    updates = jax.tree_util.tree_map(
        lambda update: -learning_rate.astype(update.dtype) * update,
        updates,
    )
    return state.replace(
        step=state.step + jnp.asarray(1, dtype=state.step.dtype),
        params=optax.apply_updates(state.params, updates),
        opt_state=opt_state,
    )


def _actor_frozen_param_labels(params: Any) -> Tuple[Any, bool]:
    is_frozen = isinstance(params, FrozenDict)
    flat = traverse_util.flatten_dict(unfreeze(params), keep_empty_nodes=False)
    has_value = False
    labels = {}
    for path in flat:
        if path and path[0] in {"value_fn", "global_value_fn"}:
            labels[path] = "frozen"
            has_value = True
        else:
            labels[path] = "actor"
    result = traverse_util.unflatten_dict(labels)
    return (freeze(result) if is_frozen else result), has_value


def replicate_group_pytree(base_state: Any, group_size: int) -> Any:
    """Replicate complete reset-state leaves in physical ``b * G + g`` order."""
    group_size = int(group_size)
    if group_size < 1:
        raise ValueError("group_size must be positive")
    return jax.tree_util.tree_map(
        lambda leaf: jnp.repeat(leaf, group_size, axis=0),
        base_state,
    )


def derive_policy_action_keys(
    policy_root_key: jax.Array,
    *,
    step_index: jnp.ndarray,
    type_index: int,
    num_envs: int,
) -> jax.Array:
    """Derive reproducible, distinct keys for every physical policy decision batch."""
    step_key = jax.random.fold_in(policy_root_key, step_index.astype(jnp.uint32))
    type_key = jax.random.fold_in(step_key, jnp.uint32(type_index))
    return jax.random.split(type_key, int(num_envs))


def reduce_episode_scores(
    rewards: jnp.ndarray,
    *,
    group_size: int,
    score_discount: float,
) -> jnp.ndarray:
    """Reduce ``[T,E]`` final global rewards to ``[B,G]`` trajectory scores."""
    rewards = jnp.asarray(rewards, dtype=jnp.float32)
    if rewards.ndim != 2:
        raise ValueError(f"Expected rewards [T,E], got {rewards.shape}")
    if rewards.shape[1] % int(group_size) != 0:
        raise ValueError(
            f"Physical environment axis {rewards.shape[1]} is not divisible by "
            f"group_size={group_size}"
        )
    discounts = jnp.power(
        jnp.asarray(score_discount, dtype=jnp.float32),
        jnp.arange(rewards.shape[0], dtype=jnp.float32),
    )
    flat = jnp.sum(rewards * discounts[:, None], axis=0, dtype=jnp.float32)
    return flat.reshape((rewards.shape[1] // int(group_size), int(group_size)))


def compute_group_advantages(
    score: jnp.ndarray,
    *,
    estimator: str = "grpo_standardized",
    epsilon: float = 1.0e-6,
) -> GroupAdvantageResult:
    """Compute sanitized group-relative advantages and diagnostic moments."""
    score = jnp.asarray(score, dtype=jnp.float32)
    if score.ndim != 2 or score.shape[1] < 2:
        raise ValueError(f"Expected score [B,G] with G>=2, got {score.shape}")
    if estimator not in SUPPORTED_ADVANTAGE_ESTIMATORS:
        raise ValueError(
            f"Unsupported advantage_estimator={estimator!r}; expected one of "
            f"{sorted(SUPPORTED_ADVANTAGE_ESTIMATORS)}"
        )
    eps = jnp.asarray(epsilon, dtype=jnp.float32)
    finite = jnp.all(jnp.isfinite(score), axis=1)
    clean = jnp.where(finite[:, None], score, jnp.zeros_like(score))
    mean = lax.stop_gradient(jnp.mean(clean, axis=1, dtype=jnp.float32))
    centered = clean - mean[:, None]
    std = jnp.sqrt(jnp.mean(jnp.square(centered), axis=1, dtype=jnp.float32))
    value_range = jnp.max(clean, axis=1) - jnp.min(clean, axis=1)
    admissible = finite & jnp.isfinite(mean) & jnp.isfinite(std)

    if estimator == "grpo_standardized":
        signal = admissible & (std > eps)
        safe_score = jnp.where(signal[:, None], clean, jnp.zeros_like(clean))
        safe_mean = jnp.where(signal, mean, jnp.zeros_like(mean))
        safe_std = jnp.where(signal, std, jnp.ones_like(std))
        advantage = (safe_score - safe_mean[:, None]) / safe_std[:, None]
    else:
        group_size = jnp.asarray(score.shape[1], dtype=jnp.float32)
        others_mean = (jnp.sum(clean, axis=1, keepdims=True) - clean) / (
            group_size - jnp.asarray(1.0, dtype=jnp.float32)
        )
        raw_advantage = clean - others_mean
        signal = admissible & (
            jnp.max(jnp.abs(raw_advantage), axis=1) > eps
        )
        advantage = jnp.where(
            signal[:, None],
            raw_advantage,
            jnp.zeros_like(raw_advantage),
        )

    sorted_score = jnp.sort(clean, axis=1)
    distinct_adjacent = (
        jnp.abs(jnp.diff(sorted_score, axis=1)) > eps
    ).astype(jnp.int32)
    rank_count = jnp.where(
        admissible,
        jnp.asarray(1, dtype=jnp.int32) + jnp.sum(distinct_adjacent, axis=1),
        jnp.asarray(0, dtype=jnp.int32),
    )
    tie_count = jnp.where(
        admissible,
        jnp.asarray(score.shape[1], dtype=jnp.int32) - rank_count,
        jnp.asarray(0, dtype=jnp.int32),
    )
    advantage = lax.stop_gradient(
        jnp.where(admissible[:, None], advantage, jnp.zeros_like(advantage))
    )
    return GroupAdvantageResult(
        advantage=advantage.astype(jnp.float32),
        admissible=admissible,
        signal=signal,
        mean=jnp.where(admissible, mean, jnp.zeros_like(mean)),
        std=jnp.where(admissible, std, jnp.zeros_like(std)),
        value_range=jnp.where(
            admissible,
            value_range,
            jnp.zeros_like(value_range),
        ),
        rank_count=rank_count,
        tie_count=tie_count,
    )


def aggregate_decision_values(
    values: jnp.ndarray,
    decision_mask: jnp.ndarray,
    trajectory_mask: jnp.ndarray,
    *,
    weighting: str,
    trajectory_sum_normalizer: Optional[float] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Aggregate ``[...,T,N]`` values under the declared per-type contract.

    Returns ``(mean, eligible_trajectory_count, eligible_decision_count)``.
    """
    if weighting not in SUPPORTED_DECISION_WEIGHTINGS:
        raise ValueError(
            f"Unsupported decision_weighting={weighting!r}; expected one of "
            f"{sorted(SUPPORTED_DECISION_WEIGHTINGS)}"
        )
    values = jnp.asarray(values, dtype=jnp.float32)
    mask = jnp.asarray(decision_mask, dtype=jnp.bool_)
    trajectory_mask = jnp.asarray(trajectory_mask, dtype=jnp.bool_)
    if values.shape != mask.shape or values.shape[:-2] != trajectory_mask.shape:
        raise ValueError(
            "values/decision_mask must share [...,T,N] and trajectory_mask must "
            f"match the leading trajectory axes; got {values.shape}, {mask.shape}, "
            f"{trajectory_mask.shape}"
        )
    safe_values = jnp.where(mask, values, jnp.zeros_like(values))
    count = jnp.sum(mask.astype(jnp.float32), axis=(-2, -1))
    eligible = trajectory_mask & (count > 0.0)
    eligible_f = eligible.astype(jnp.float32)
    decision_count = jnp.sum(count * trajectory_mask.astype(jnp.float32))
    trajectory_count = jnp.sum(eligible_f)

    if weighting == "per_type_decision_mean":
        numerator = jnp.sum(
            safe_values * trajectory_mask[..., None, None].astype(jnp.float32)
        )
        denominator = jnp.maximum(decision_count, jnp.asarray(1.0, dtype=jnp.float32))
        mean_value = jnp.where(decision_count > 0.0, numerator / denominator, 0.0)
        return mean_value, trajectory_count, decision_count

    if weighting == "per_type_trajectory_sum":
        if trajectory_sum_normalizer is None or float(trajectory_sum_normalizer) <= 0.0:
            raise ValueError(
                "per_type_trajectory_sum requires trajectory_sum_normalizer > 0"
            )
        per_trajectory = jnp.sum(safe_values, axis=(-2, -1)) / jnp.asarray(
            trajectory_sum_normalizer,
            dtype=jnp.float32,
        )
    else:
        safe_count = jnp.maximum(count, jnp.asarray(1.0, dtype=jnp.float32))
        per_trajectory = jnp.sum(safe_values, axis=(-2, -1)) / safe_count

    numerator = jnp.sum(per_trajectory * eligible_f)
    denominator = jnp.maximum(trajectory_count, jnp.asarray(1.0, dtype=jnp.float32))
    mean_value = jnp.where(trajectory_count > 0.0, numerator / denominator, 0.0)
    return mean_value, trajectory_count, decision_count


def _potentially_scoreable_type(type_static: Any) -> bool:
    mask = np.asarray(build_static_action_score_mask(type_static), dtype=bool)
    return bool(mask.size and np.any(mask))


def validate_grpo_config(
    config: GRPOConfig,
    experiment: Any,
    *,
    env: Any = None,
    reward_registry: Optional[RewardRegistry] = None,
) -> GRPOEligibility:
    """Reject scientifically unsupported GRPO configurations before tracing."""
    if str(config.algorithm).strip().lower() != "grpo":
        raise ValueError(
            f"GRPOConfig.algorithm must be 'grpo', got {config.algorithm!r}"
        )
    if config.variant != "episodic_grpo":
        raise ValueError(
            f"Unsupported GRPO variant {config.variant!r}; expected 'episodic_grpo'"
        )
    group_size = int(config.group_size)
    num_envs = int(config.num_envs)
    if group_size < 2:
        raise ValueError(f"GRPO group_size must be >=2, got {group_size}")
    if num_envs < group_size or num_envs % group_size != 0:
        raise ValueError(
            f"GRPO compute.num_envs={num_envs} must be >= group_size={group_size} "
            "and exactly divisible by it (for example compute.num_envs=8)."
        )
    base_groups = num_envs // group_size
    minibatch_groups = int(config.minibatch_groups)
    if minibatch_groups < 1 or base_groups % minibatch_groups != 0:
        raise ValueError(
            f"GRPO minibatch_groups={minibatch_groups} must be >=1 and divide "
            f"the derived base-group count B={base_groups}."
        )
    horizon = int(config.horizon)
    if horizon <= 0:
        raise ValueError(f"GRPO horizon must be positive, got {horizon}")
    if not np.isfinite(float(config.score_discount)) or float(config.score_discount) < 0.0:
        raise ValueError("GRPO score_discount must be finite and non-negative")
    if config.advantage_estimator not in SUPPORTED_ADVANTAGE_ESTIMATORS:
        raise ValueError(
            f"Unsupported advantage_estimator={config.advantage_estimator!r}; "
            f"expected one of {sorted(SUPPORTED_ADVANTAGE_ESTIMATORS)}"
        )
    if not np.isfinite(float(config.advantage_epsilon)) or float(
        config.advantage_epsilon
    ) < 0.0:
        raise ValueError("GRPO advantage_epsilon must be finite and non-negative")
    if config.decision_weighting not in SUPPORTED_DECISION_WEIGHTINGS:
        raise ValueError(
            f"Unsupported decision_weighting={config.decision_weighting!r}; "
            f"expected one of {sorted(SUPPORTED_DECISION_WEIGHTINGS)}"
        )
    if config.decision_weighting == "per_type_trajectory_sum":
        if (
            config.trajectory_sum_normalizer is None
            or not np.isfinite(float(config.trajectory_sum_normalizer))
            or float(config.trajectory_sum_normalizer) <= 0.0
        ):
            raise ValueError(
                "per_type_trajectory_sum requires a finite "
                "trajectory_sum_normalizer > 0"
            )
    if not np.isfinite(float(config.clip_eps)) or not (
        0.0 <= float(config.clip_eps) < 1.0
    ):
        raise ValueError("GRPO clip_eps must be finite and in [0, 1)")
    if int(config.epochs) < 1:
        raise ValueError(f"GRPO epochs must be >=1, got {config.epochs}")
    if not np.isfinite(float(config.learning_rate)) or float(
        config.learning_rate
    ) <= 0.0:
        raise ValueError("GRPO learning_rate must be finite and positive")
    if not np.isfinite(float(config.max_grad_norm)) or float(
        config.max_grad_norm
    ) <= 0.0:
        raise ValueError("GRPO max_grad_norm must be finite and positive")
    if not np.isfinite(float(config.entropy_coef)) or float(
        config.entropy_coef
    ) < 0.0:
        raise ValueError("GRPO entropy_coef must be finite and non-negative")
    for type_name, coefficient in (config.entropy_coef_by_type or {}).items():
        if not np.isfinite(float(coefficient)) or float(coefficient) < 0.0:
            raise ValueError(
                "GRPO entropy_coef_by_type must contain finite non-negative "
                f"coefficients; got {type_name}={coefficient!r}"
            )
    if config.target_kl is not None and (
        not np.isfinite(float(config.target_kl))
        or float(config.target_kl) <= 0.0
    ):
        raise ValueError("GRPO target_kl must be finite and positive when set")
    if config.entropy_reduction != "joint_scoreable_action":
        raise ValueError(
            "GRPO entropy_reduction must be 'joint_scoreable_action'"
        )
    if config.environment_rng_mode != "shared_within_group":
        raise ValueError(
            "GRPO initially supports only environment_rng_mode='shared_within_group'"
        )
    if not np.isfinite(float(config.reference_kl_coef)) or float(
        config.reference_kl_coef
    ) < 0.0:
        raise ValueError("GRPO reference_kl_coef must be finite and non-negative")
    if float(config.reference_kl_coef) > 0.0:
        if not config.reference_policy_artifact:
            raise ValueError(
                "Positive reference_kl_coef requires reference_policy_artifact"
            )
        if not Path(str(config.reference_policy_artifact)).expanduser().exists():
            raise ValueError(
                "GRPO reference_policy_artifact does not exist: "
                f"{config.reference_policy_artifact}"
            )

    rewards_cfg = getattr(experiment, "rewards", None)
    terms = getattr(rewards_cfg, "terms", None)
    if not isinstance(terms, dict) or not terms:
        raise ValueError(
            "GRPO requires at least one resolved reward term with scope='global'"
        )
    registry = resolve_reward_registry(
        rewards_cfg,
        reward_registry=reward_registry or getattr(env, "reward_registry", None) or builtin_reward_registry,
    )
    global_terms = []
    minimum_horizon_by_term: Dict[str, int] = {}
    for term_name in sorted(terms):
        term = terms[term_name]
        scope = registry.resolve_scope(
            term_name,
            term,
            context=f"GRPO reward term '{term_name}'",
        )
        if scope != "global":
            raise ValueError(
                f"GRPO reward term '{term_name}' has scope={scope!r}; all resolved "
                "reward terms must use scope='global'."
            )
        global_terms.append(term_name)
        definition = registry.resolve(term_name, term)
        required = definition.minimum_horizon_for(experiment, term)
        if required is not None:
            minimum_horizon_by_term[term_name] = int(required)
            if horizon < required:
                raise ValueError(
                    f"GRPO horizon={horizon} is shorter than reward term "
                    f"'{term_name}' provider minimum history {required}."
                )

    potentially_scoreable = []
    if env is not None:
        trainable = [
            name
            for name in env.types
            if bool(getattr(env.type_static[name], "trainable", True))
        ]
        for type_name in trainable:
            if _potentially_scoreable_type(env.type_static[type_name]):
                potentially_scoreable.append(type_name)
        if not potentially_scoreable:
            detail = ", ".join(trainable) if trainable else "none"
            raise ValueError(
                "GRPO requires at least one trainable type with a potentially "
                f"scoreable policy-controlled action; trainable types: {detail}."
            )

    return GRPOEligibility(
        physical_trajectories=num_envs,
        group_size=group_size,
        base_groups=base_groups,
        global_terms=tuple(global_terms),
        minimum_horizon_by_term=minimum_horizon_by_term,
        potentially_scoreable_types=tuple(potentially_scoreable),
    )


def build_decision_metadata(
    alive: jnp.ndarray,
    *,
    action_dims: Mapping[str, int],
    static_score_mask: jnp.ndarray,
    lifecycle_score_bits: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return causal decision validity and active packed-coordinate counts."""
    alive = jnp.asarray(alive, dtype=jnp.bool_)
    mask = jnp.asarray(static_score_mask, dtype=jnp.bool_)
    expected = int(sum(int(width) for width in action_dims.values()))
    if mask.shape != (expected,):
        raise ValueError(
            f"static_score_mask has shape {mask.shape}, expected {(expected,)}"
        )
    lifecycle_start = sum(int(action_dims.get(name, 0)) for name in RATE_ORDER)
    birth_width = int(action_dims.get("p_birth", 0))
    differentiate_width = int(action_dims.get("p_differentiate", 0))
    death_width = int(action_dims.get("p_die", 0))
    lifecycle_stop = (
        lifecycle_start + birth_width + differentiate_width + death_width
    )
    non_lifecycle_count = (
        jnp.sum(mask[:lifecycle_start].astype(jnp.float32))
        + jnp.sum(mask[lifecycle_stop:].astype(jnp.float32))
    )
    bits = jnp.asarray(lifecycle_score_bits, dtype=jnp.uint8)
    active_count = jnp.full(
        alive.shape,
        non_lifecycle_count,
        dtype=jnp.float32,
    )
    for bit, width in (
        (LIFECYCLE_BIRTH_BIT, birth_width),
        (LIFECYCLE_DIFFERENTIATE_BIT, differentiate_width),
        (LIFECYCLE_DEATH_BIT, death_width),
    ):
        if width > 0:
            active = jnp.bitwise_and(bits, jnp.uint8(bit)) != 0
            active_count = active_count + active.astype(jnp.float32) * float(width)
    active_count = jnp.where(alive, active_count, jnp.zeros_like(active_count))
    return alive & (active_count > 0.0), active_count


def _schedule_cfg_in_optimizer_slots(
    schedule_cfg: Optional[Mapping[str, Any]],
    *,
    slots_per_update: int,
) -> Optional[Mapping[str, Any]]:
    if schedule_cfg is None or not isinstance(schedule_cfg, Mapping):
        return schedule_cfg
    if schedule_cfg.get("enabled") is False or schedule_cfg.get("steps") is None:
        return schedule_cfg
    result = dict(schedule_cfg)
    result["steps"] = max(int(result["steps"]), 1) * max(int(slots_per_update), 1)
    return result


def _sanitize_metric_name(name: str) -> str:
    sanitized = re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_")
    return sanitized or "term"


def _resolved_entropy_coefficients(
    config: GRPOConfig,
    trainable_types: Sequence[str],
) -> Dict[str, float]:
    overrides = dict(config.entropy_coef_by_type or {})
    unknown = sorted(set(overrides) - set(trainable_types))
    if unknown:
        raise ValueError(
            "GRPO entropy_coef_by_type names non-trainable or unknown types: "
            + ", ".join(unknown)
        )
    return {
        type_name: float(overrides.get(type_name, config.entropy_coef))
        for type_name in trainable_types
    }


def _load_reference_params(
    config: GRPOConfig,
    expected_params: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Optional[Mapping[str, Any]]]:
    if float(config.reference_kl_coef) <= 0.0:
        return {}, None
    # Local import avoids an import cycle: artifact loading discriminates this
    # trainer's config type.
    from biomarl.utils.io import load_training_artifact

    artifact = load_training_artifact(
        str(config.reference_policy_artifact),
        load_params=True,
        load_train_state=False,
        compatibility_level="reconstruct",
    )
    artifact.require("reconstruct")
    if artifact.params_by_type is None:
        raise ValueError("Reference policy artifact contains no parameter files")
    reference: Dict[str, Any] = {}
    for type_name, expected in expected_params.items():
        if type_name not in artifact.params_by_type:
            raise ValueError(
                f"Reference policy artifact is missing trainable type '{type_name}'"
            )
        reference[type_name] = _coerce_and_validate_init_params(
            expected,
            artifact.params_by_type[type_name],
            type_name=type_name,
            source_desc=f"reference artifact '{artifact.path}'",
        )
    identity = {
        "path": str(artifact.path.resolve()),
        "run_id": artifact.metadata.get("run_id"),
        "artifact_version": artifact.metadata.get("artifact_version"),
        "framework": artifact.metadata.get("framework"),
    }
    return reference, identity


def build_runner(
    env: Any,
    exp_cfg: Any,
    steps: int = 256,
    config: Optional[GRPOConfig] = None,
    rng_key: Optional[jax.Array] = None,
    log_callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None,
    log_seed: Optional[jax.Array] = None,
) -> GRPOCompiledRunner:
    """Construct a reusable actor-only grouped episodic GRPO runner."""
    config = config or GRPOConfig()
    eligibility = validate_grpo_config(
        config,
        exp_cfg,
        env=env,
        reward_registry=getattr(env, "reward_registry", None),
    )
    group_size = int(config.group_size)
    base_groups = int(eligibility.base_groups)
    num_envs = int(config.num_envs)
    horizon = int(config.horizon)
    minibatch_groups = int(config.minibatch_groups)
    num_minibatches = base_groups // minibatch_groups
    slots_per_update = int(config.epochs) * num_minibatches
    (
        policy_compute_name,
        dtype_in,
        policy_dot_name,
        _policy_dot_precision,
    ) = _resolve_policy_precision(config)

    if rng_key is None:
        seed = int(config.seed) if config.seed is not None else 0
        key = jax.random.PRNGKey(seed)
    else:
        key = rng_key
    log_seed_array = (
        None if log_seed is None else jnp.asarray(log_seed, dtype=jnp.int32)
    )
    log_every = max(int(config.log_flush_interval or 1), 1)

    types_all = tuple(env.types)
    init_override_params, init_source_meta = _resolve_type_init_overrides(
        exp_cfg,
        types_all,
        config.init_params_base_dir,
    )
    trainable_types = tuple(
        type_name
        for type_name in types_all
        if bool(env.type_static[type_name].trainable)
    )
    if not trainable_types:
        raise ValueError("No trainable agent types configured (trainable=True).")
    frozen_policy_types = tuple(
        type_name
        for type_name in types_all
        if not bool(env.type_static[type_name].trainable)
        and type_name in init_override_params
    )
    policy_action_types = trainable_types + frozen_policy_types
    type_action_dims = {
        type_name: int(sum(env.type_static[type_name].action_dims.values()))
        for type_name in types_all
    }
    resolved_entropy = _resolved_entropy_coefficients(config, trainable_types)

    episode_reward_fn = config.episode_reward_fn
    if episode_reward_fn is not None:
        episode_reward_fn = jax.tree_util.Partial(episode_reward_fn)

    policy_ctor = config.policy_ctor or build_policy_ctor(
        kind="generic",
        params={
            "compute_dtype": policy_compute_name,
            "dot_precision": policy_dot_name,
        },
    )
    policies: Dict[str, Any] = {}
    policy_apply_fns: Dict[str, Callable[..., Any]] = {}
    params_by_type_initial: Dict[str, Any] = {}
    frozen_policy_params: Dict[str, Any] = {}
    train_states: Dict[str, GRPOTrainState] = {}
    generic_trainable_types = []
    generic_static_score_masks: Dict[str, jnp.ndarray] = {}

    lr_schedule_cfg = _schedule_cfg_in_optimizer_slots(
        config.learning_rate_schedule,
        slots_per_update=slots_per_update,
    )
    lr_schedule = _build_schedule(
        float(config.learning_rate),
        lr_schedule_cfg,
        default_end=float(config.learning_rate) / 10.0,
        default_steps=max(int(steps) * slots_per_update, 1),
        name="learning_rate_schedule",
    )

    for type_name in policy_action_types:
        type_static = env.type_static[type_name]
        policy = policy_ctor(env, type_name)
        if isinstance(policy, BioPolicy) and policy.move_dim and getattr(type_static, "so2_layout", None):
            raise ValueError(f"Type '{type_name}' uses SO(2) steering, which requires GenericPolicy")
        if isinstance(policy, GenericPolicy):
            policy = policy.clone(
                steering_layout=getattr(type_static, "so2_layout", None) if policy.move_dim else None,
                compute_dtype=policy_compute_name,
                dot_precision=policy_dot_name,
            )
        if type_static.has_policy_mutation and not isinstance(policy, GenericPolicy):
            raise ValueError(
                f"GRPO type '{type_name}' enables policy mutation, which requires "
                "GenericPolicy."
            )
        if (
            type_static.has_policy_mutation
            and isinstance(policy, GenericPolicy)
            and len(tuple(policy.policy_hidden)) == 0
        ):
            raise ValueError(
                f"GRPO type '{type_name}' enables policy mutation but "
                "GenericPolicy.policy_hidden is empty."
            )

        static_score_mask = build_static_action_score_mask(type_static)
        if type_static.trainable and isinstance(policy, BioPolicy):
            lifecycle_width = sum(
                int(type_static.action_dims.get(name, 0))
                for name in ("p_birth", "p_differentiate", "p_die")
            )
            if lifecycle_width > 0 or not bool(
                np.all(np.asarray(static_score_mask, dtype=bool))
            ):
                raise ValueError(
                    f"GRPO BioPolicy type '{type_name}' cannot represent the required "
                    "causal action mask (lifecycle or static/random overrides are "
                    "configured); use GenericPolicy."
                )

        num_agents = int(type_static.N)
        obs_dim = len(type_static.obs_spec)
        tf_dim = int(type_static.tf_dim)
        rec_dim = int(type_static.R)
        obs0 = jnp.zeros((num_agents, obs_dim), dtype=dtype_in)
        tf0 = jnp.zeros((num_agents, tf_dim), dtype=dtype_in)
        rec0 = jnp.zeros((num_agents, rec_dim), dtype=dtype_in)
        pop0 = jnp.zeros((env.population_feature_dim,), dtype=dtype_in)
        mutation0 = PolicyMutationState(
            active=jnp.zeros((num_agents,), dtype=jnp.bool_),
            seed=jnp.zeros((num_agents,), dtype=jnp.int32),
            scale=jnp.zeros((num_agents,), dtype=dtype_in),
        )
        key, init_key = jax.random.split(key)
        variables = policy.init(
            init_key,
            obs0,
            tf0,
            rec0,
            population_vec=pop0,
            policy_mutation=mutation0 if type_static.has_policy_mutation else None,
            rng=init_key,
        )
        params = variables["params"]
        if type_name in init_override_params:
            source_info = init_source_meta[type_name]
            source_desc = (
                f"path='{source_info['path']}', "
                f"source_type='{source_info['source_type']}'"
            )
            if type_static.trainable:
                params = _coerce_and_validate_init_params(
                    params,
                    init_override_params[type_name],
                    type_name=type_name,
                    source_desc=source_desc,
                )
            else:
                params = _coerce_and_merge_frozen_init_params(
                    params,
                    init_override_params[type_name],
                    type_name=type_name,
                    source_desc=source_desc,
                )
        policies[type_name] = policy
        policy_apply_fns[type_name] = policy.apply
        if not type_static.trainable:
            frozen_policy_params[type_name] = params
            continue

        params_by_type_initial[type_name] = params
        if isinstance(policy, GenericPolicy):
            generic_trainable_types.append(type_name)
            generic_static_score_masks[type_name] = static_score_mask
        labels, has_value = _actor_frozen_param_labels(params)
        transformations: Dict[str, optax.GradientTransformation] = {
            "actor": optax.chain(
                optax.clip_by_global_norm(float(config.max_grad_norm)),
                optax.scale_by_adam(),
            )
        }
        if has_value:
            transformations["frozen"] = optax.set_to_zero()
        tx = optax.multi_transform(transformations, labels)
        train_states[type_name] = GRPOTrainState.create(
            apply_fn=policy.apply,
            params=params,
            tx=tx,
            lr_schedule=lr_schedule,
            actor_eval_method=type(policy).actor_entropy_and_log_prob,
        )

    generic_trainable_types = tuple(generic_trainable_types)
    generic_trainable_set = frozenset(generic_trainable_types)
    generic_dynamic_lifecycle_types = tuple(
        type_name
        for type_name in generic_trainable_types
        if (
            int(env.type_static[type_name].action_dims.get("p_birth", 0)) > 0
            or (
                int(env.type_static[type_name].action_dims.get("p_differentiate", 0)) > 0
                and not bool(env.type_static[type_name].static_differentiate_mask)
            )
            or (
                int(env.type_static[type_name].action_dims.get("p_die", 0)) > 0
                and (
                    float(env.type_static[type_name].min_death_time) > 0.0
                    or bool(env.type_static[type_name].has_lifecycle_mutation)
                )
            )
        )
    )
    generic_dynamic_lifecycle_set = frozenset(generic_dynamic_lifecycle_types)
    generic_default_lifecycle_score_bits = {
        type_name: (
            LIFECYCLE_DEATH_BIT
            if (
                int(env.type_static[type_name].action_dims.get("p_die", 0)) > 0
                and float(env.type_static[type_name].min_death_time) <= 0.0
                and not bool(env.type_static[type_name].has_lifecycle_mutation)
            )
            else 0
        )
        for type_name in generic_trainable_types
    }

    reference_params, reference_identity = _load_reference_params(
        config,
        params_by_type_initial,
    )

    def _reset_one(reset_key: jax.Array) -> Any:
        _, state = env.reset(reset_key)
        return state

    reset_base_batched = jax.jit(jax.vmap(_reset_one))
    rollout_ops = build_rollout_ops(
        env,
        all_types=types_all,
        sampled_types=policy_action_types,
        lifecycle_score_types=generic_dynamic_lifecycle_types,
    )
    reward_stream_packs_batched = jax.jit(
        jax.vmap(
            lambda state, schedule_step: env._compute_reward_stream_packs(
                state,
                schedule_step_idx=schedule_step,
            ),
            in_axes=(0, None),
        )
    )
    get_life_id = {
        type_name: jax.jit(
            jax.vmap(lambda state, _type=type_name: state.pops[_type].life_id)
        )
        for type_name in trainable_types
    }

    actor_samplers = {}
    for type_name in policy_action_types:
        policy = policies[type_name]
        actor_samplers[type_name] = build_batched_actor_sampler(
            policy.apply,
            type(policy).actor_sample,
            use_policy_mutation=bool(env.type_static[type_name].has_policy_mutation),
            deterministic_birth_death=bool(config.deterministic_birth_death),
            use_action_scoring=type_name in generic_trainable_set,
            action_score_mask=generic_static_score_masks.get(type_name),
        )

    global_term_names = tuple(eligibility.global_terms)

    def _gather_global_terms(term_values: Mapping[str, jnp.ndarray]) -> jnp.ndarray:
        return jnp.stack(
            [term_values[name] for name in global_term_names],
            axis=1,
        ).astype(jnp.float32)

    gather_global_terms = jax.jit(_gather_global_terms)

    def _run_rollout(
        policy_root_key: jax.Array,
        env_state: Any,
        params_by_type: Mapping[str, Any],
        schedule_step: jnp.ndarray,
    ) -> Tuple[Any, Dict[str, GRPOTypeBuffers], GRPOGlobalBuffers]:
        def _collect_step(state: Any, step_index: jnp.ndarray):
            keys_by_type = {
                type_name: derive_policy_action_keys(
                    policy_root_key,
                    step_index=step_index,
                    type_index=type_index,
                    num_envs=num_envs,
                )
                for type_index, type_name in enumerate(policy_action_types)
            }
            rollout_step = execute_batched_policy_step(
                state,
                ops=rollout_ops,
                types_all=types_all,
                sampled_types=policy_action_types,
                action_dims=type_action_dims,
                samplers=actor_samplers,
                params_by_type=params_by_type,
                keys_by_type=keys_by_type,
                dtype=dtype_in,
                action_scoring_types=generic_trainable_types,
                lifecycle_score_types=generic_dynamic_lifecycle_types,
                default_lifecycle_score_bits=generic_default_lifecycle_score_bits,
            )
            next_state = rollout_step["next_state"]
            (
                individual_rewards,
                individual_terms,
                global_reward,
                global_terms,
            ) = reward_stream_packs_batched(next_state, schedule_step)
            global_term_pack = gather_global_terms(global_terms)
            alive_next_all = {
                type_name: rollout_ops.get_alive_all[type_name](next_state)
                for type_name in types_all
            }
            alive_any = jnp.zeros((num_envs,), dtype=jnp.bool_)
            alive_any_next = jnp.zeros((num_envs,), dtype=jnp.bool_)
            for type_name in types_all:
                alive_any = alive_any | jnp.any(
                    rollout_step["alive_now_all"][type_name], axis=1
                )
                alive_any_next = alive_any_next | jnp.any(
                    alive_next_all[type_name], axis=1
                )
            is_last = step_index == jnp.asarray(horizon - 1, dtype=step_index.dtype)
            done_env = jnp.broadcast_to(is_last, alive_any_next.shape)

            type_step = {}
            for type_name in trainable_types:
                sampled = rollout_step["sampled"][type_name]
                alive = sampled["alive"].astype(jnp.bool_)
                if type_name in generic_trainable_set:
                    if type_name in generic_dynamic_lifecycle_set:
                        dynamic_lifecycle_bits = sampled[
                            "lifecycle_score_bits"
                        ].astype(jnp.uint8)
                    else:
                        dynamic_lifecycle_bits = jnp.zeros_like(
                            alive,
                            dtype=jnp.uint8,
                        )
                    default_lifecycle_bits = jnp.where(
                        alive,
                        jnp.asarray(
                            generic_default_lifecycle_score_bits[type_name],
                            dtype=jnp.uint8,
                        ),
                        jnp.asarray(0, dtype=jnp.uint8),
                    )
                    lifecycle_bits = jnp.bitwise_or(
                        dynamic_lifecycle_bits,
                        default_lifecycle_bits,
                    )
                    decision_mask, active_count = build_decision_metadata(
                        alive,
                        action_dims=env.type_static[type_name].action_dims,
                        static_score_mask=generic_static_score_masks[type_name],
                        lifecycle_score_bits=lifecycle_bits,
                    )
                else:
                    lifecycle_bits = jnp.zeros_like(alive, dtype=jnp.uint8)
                    active_count = alive.astype(jnp.float32) * float(
                        type_action_dims[type_name]
                    )
                    decision_mask = alive & (active_count > 0.0)
                type_step[type_name] = {
                    "obs": sampled["obs"],
                    "tf": sampled["tf"],
                    "rec": sampled["rec"],
                    "pop": rollout_step["pop_vec_env"].astype(dtype_in),
                    "policy_mutation": sampled["policy_mutation"],
                    "actions": sampled["actions"],
                    "logp": sampled["logp"].astype(jnp.float32),
                    "entropy": sampled["entropy"].astype(jnp.float32),
                    "lifecycle_score_bits": lifecycle_bits,
                    "values": jnp.zeros_like(sampled["logp"], dtype=jnp.float32),
                    "rewards": individual_rewards[type_name].astype(jnp.float32),
                    "reward_terms": individual_terms[type_name].astype(jnp.float32),
                    "alive": alive,
                    "alive_count": jnp.sum(
                        alive_next_all[type_name].astype(jnp.float32), axis=1
                    ),
                    "terminals": alive & done_env[:, None],
                    "life_id": get_life_id[type_name](state).astype(jnp.int32),
                    "decision_mask": decision_mask,
                    "active_scoreable_coordinates": active_count,
                }
            global_step = {
                "pop": rollout_step["pop_vec_env"].astype(dtype_in),
                "field_means": rollout_step["field_means_env"].astype(jnp.float32),
                "values": jnp.zeros((num_envs,), dtype=jnp.float32),
                "rewards": global_reward.astype(jnp.float32),
                "reward_terms": global_term_pack,
                "done_env": done_env,
                "alive_any": alive_any,
            }
            return next_state, (type_step, global_step)

        final_state, (type_steps, global_steps) = lax.scan(
            _collect_step,
            env_state,
            jnp.arange(horizon, dtype=jnp.int32),
            length=horizon,
        )
        if rollout_ops.population_pack_with_field_means_batched is not None:
            _, field_means_last = rollout_ops.population_pack_with_field_means_batched(
                final_state
            )
        else:
            field_means_last = jnp.zeros((num_envs, 0), dtype=jnp.float32)
        type_buffers: Dict[str, GRPOTypeBuffers] = {}
        for type_name in trainable_types:
            alive_last = rollout_ops.get_alive_all[type_name](final_state)
            life_id_last = get_life_id[type_name](final_state).astype(jnp.int32)
            step = type_steps[type_name]
            type_buffers[type_name] = GRPOTypeBuffers(
                obs=step["obs"],
                tf=step["tf"],
                rec=step["rec"],
                pop=step["pop"],
                policy_mutation=step["policy_mutation"],
                actions=step["actions"],
                logp=step["logp"],
                entropy=step["entropy"],
                lifecycle_score_bits=step["lifecycle_score_bits"],
                values=step["values"],
                rewards=step["rewards"],
                reward_terms=step["reward_terms"],
                alive=step["alive"],
                alive_count=step["alive_count"],
                terminals=step["terminals"],
                life_id=step["life_id"],
                value_last=jnp.zeros_like(alive_last, dtype=jnp.float32),
                alive_last=alive_last,
                life_id_last=life_id_last,
                decision_mask=step["decision_mask"],
                active_scoreable_coordinates=step[
                    "active_scoreable_coordinates"
                ],
            )
        global_buffer = GRPOGlobalBuffers(
            pop=global_steps["pop"],
            field_means=global_steps["field_means"],
            values=global_steps["values"],
            rewards=global_steps["rewards"],
            reward_terms=global_steps["reward_terms"],
            done_env=global_steps["done_env"],
            alive_any=global_steps["alive_any"],
            value_last=jnp.zeros((num_envs,), dtype=jnp.float32),
            field_means_last=field_means_last.astype(jnp.float32),
        )
        return final_state, type_buffers, global_buffer

    run_rollout = jax.jit(_run_rollout)

    entropy_schedules = {
        type_name: _build_schedule(
            resolved_entropy[type_name],
            config.entropy_coef_schedule,
            default_end=0.0,
            default_steps=max(int(steps) - 1, 1),
            name=f"entropy_coef_schedule[{type_name}]",
        )
        for type_name in trainable_types
    }

    def _group_agent_axis(value: jnp.ndarray) -> jnp.ndarray:
        # [T,E,N,...] -> [B,G,T,N,...]
        reshaped = value.reshape(
            (value.shape[0], base_groups, group_size) + value.shape[2:]
        )
        axes = (1, 2, 0) + tuple(range(3, reshaped.ndim))
        return jnp.transpose(reshaped, axes)

    def _group_shared_axis(value: jnp.ndarray) -> jnp.ndarray:
        # [T,E,...] -> [B,G,T,...]
        reshaped = value.reshape(
            (value.shape[0], base_groups, group_size) + value.shape[2:]
        )
        axes = (1, 2, 0) + tuple(range(3, reshaped.ndim))
        return jnp.transpose(reshaped, axes)

    def make_update_one_type(type_name: str):
        type_static = env.type_static[type_name]
        use_policy_mutation = bool(type_static.has_policy_mutation)
        use_generic_action_scoring = type_name in generic_trainable_set
        action_score_mask = generic_static_score_masks.get(type_name)
        reference_params_type = reference_params.get(type_name)
        entropy_schedule = entropy_schedules[type_name]

        def _update_one_type(
            state: GRPOTrainState,
            trajectory: GRPOTypeBuffers,
            advantages: GroupAdvantageResult,
            rng: jax.Array,
            outer_update_index: jnp.ndarray,
        ) -> Tuple[GRPOTrainState, Dict[str, jnp.ndarray]]:
            grouped = {
                "obs": _group_agent_axis(trajectory.obs).astype(rollout_ops.observation_dtype(type_name, dtype_in)),
                "tf": _group_agent_axis(trajectory.tf).astype(dtype_in),
                "rec": _group_agent_axis(trajectory.rec).astype(dtype_in),
                "actions": _group_agent_axis(trajectory.actions),
                "old_logp": _group_agent_axis(trajectory.logp).astype(jnp.float32),
                "decision_mask": _group_agent_axis(trajectory.decision_mask),
                "lifecycle_score_bits": _group_agent_axis(
                    trajectory.lifecycle_score_bits
                ).astype(jnp.uint8),
                "population": _group_shared_axis(trajectory.pop).astype(dtype_in),
                "mutation": PolicyMutationState(
                    active=_group_agent_axis(
                        trajectory.policy_mutation.active
                    ).astype(jnp.bool_),
                    seed=_group_agent_axis(
                        trajectory.policy_mutation.seed
                    ).astype(jnp.int32),
                    scale=_group_agent_axis(
                        trajectory.policy_mutation.scale
                    ).astype(dtype_in),
                ),
            }
            entropy_coef = jnp.maximum(
                entropy_schedule(outer_update_index).astype(jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
            )

            def _run_epoch(carry, epoch_index):
                state_epoch, rng_epoch, keep_going = carry
                rng_epoch, permutation_key = jax.random.split(rng_epoch)
                permutation = jax.random.permutation(
                    permutation_key,
                    base_groups,
                    independent=True,
                )

                def _run_minibatch(minibatch_carry, minibatch_index):
                    state_mb, keep_mb = minibatch_carry
                    start = minibatch_index * minibatch_groups
                    group_indices = lax.dynamic_slice_in_dim(
                        permutation,
                        start,
                        minibatch_groups,
                        axis=0,
                    )
                    obs = grouped["obs"][group_indices]
                    tf = grouped["tf"][group_indices]
                    rec = grouped["rec"][group_indices]
                    actions = grouped["actions"][group_indices]
                    old_logp = grouped["old_logp"][group_indices]
                    decision_mask = grouped["decision_mask"][group_indices]
                    lifecycle_bits = grouped["lifecycle_score_bits"][group_indices]
                    population = grouped["population"][group_indices]
                    population = jnp.broadcast_to(
                        population[..., None, :],
                        population.shape[:-1]
                        + (obs.shape[-2], population.shape[-1]),
                    )
                    mutation = PolicyMutationState(
                        active=grouped["mutation"].active[group_indices],
                        seed=grouped["mutation"].seed[group_indices],
                        scale=grouped["mutation"].scale[group_indices],
                    )
                    advantage_mb = advantages.advantage[group_indices]
                    admissible_mb = advantages.admissible[group_indices]
                    signal_mb = advantages.signal[group_indices]
                    leading_shape = decision_mask.shape

                    def _flat(value: jnp.ndarray) -> jnp.ndarray:
                        row_count = int(np.prod(value.shape[:4], dtype=np.int64))
                        return value.reshape((row_count,) + value.shape[4:])

                    obs_flat = _flat(obs)
                    tf_flat = _flat(tf)
                    rec_flat = _flat(rec)
                    actions_flat = _flat(actions)
                    population_flat = _flat(population)
                    old_logp_flat = old_logp.reshape((-1,))
                    lifecycle_flat = lifecycle_bits.reshape((-1,))
                    mutation_flat = PolicyMutationState(
                        active=mutation.active.reshape((-1,)),
                        seed=mutation.seed.reshape((-1,)),
                        scale=mutation.scale.reshape((-1,)),
                    )
                    advantage_rows = jnp.broadcast_to(
                        advantage_mb[..., None, None],
                        leading_shape,
                    )
                    task_trajectory_mask = jnp.broadcast_to(
                        signal_mb[:, None],
                        signal_mb.shape + (group_size,),
                    )
                    auxiliary_trajectory_mask = jnp.broadcast_to(
                        admissible_mb[:, None],
                        admissible_mb.shape + (group_size,),
                    )
                    auxiliary_rows = (
                        decision_mask
                        & auxiliary_trajectory_mask[..., None, None]
                    ).reshape((-1,))

                    eval_key = jax.random.fold_in(
                        rng_epoch,
                        (
                            epoch_index * jnp.asarray(num_minibatches, jnp.int32)
                            + minibatch_index
                        ).astype(jnp.uint32),
                    )

                    def _loss_fn(params: Any):
                        kwargs: Dict[str, Any] = {
                            "rng": eval_key,
                            "method": state_mb.actor_eval_method,
                        }
                        if use_policy_mutation:
                            kwargs["policy_mutation"] = mutation_flat
                        if use_generic_action_scoring:
                            kwargs["action_score_mask"] = action_score_mask
                            kwargs["lifecycle_score_bits"] = lifecycle_flat
                        new_logp_raw, entropy_raw = state_mb.apply_fn(
                            {"params": params},
                            obs_flat,
                            tf_flat,
                            rec_flat,
                            population_flat,
                            actions_flat,
                            **kwargs,
                        )
                        new_finite = jnp.isfinite(new_logp_raw)
                        entropy_finite = jnp.isfinite(entropy_raw)
                        old_finite = jnp.isfinite(old_logp_flat)
                        relevant_finite = jnp.all(
                            jnp.where(
                                auxiliary_rows,
                                new_finite & entropy_finite & old_finite,
                                jnp.ones_like(auxiliary_rows),
                            )
                        )
                        new_logp = jnp.where(
                            new_finite,
                            new_logp_raw.astype(jnp.float32),
                            jnp.zeros_like(new_logp_raw, dtype=jnp.float32),
                        )
                        old_logp_safe = jnp.where(
                            old_finite,
                            old_logp_flat,
                            jnp.zeros_like(old_logp_flat),
                        )
                        entropy_safe = jnp.where(
                            entropy_finite,
                            entropy_raw.astype(jnp.float32),
                            jnp.zeros_like(entropy_raw, dtype=jnp.float32),
                        )
                        log_ratio = jnp.where(
                            auxiliary_rows,
                            new_logp - old_logp_safe,
                            jnp.zeros_like(new_logp),
                        )
                        ratio = jnp.exp(jnp.clip(log_ratio, -80.0, 80.0))
                        clipped_ratio = jnp.clip(
                            ratio,
                            1.0 - float(config.clip_eps),
                            1.0 + float(config.clip_eps),
                        )
                        advantage_flat = advantage_rows.reshape((-1,))
                        surrogate_flat = jnp.minimum(
                            ratio * advantage_flat,
                            clipped_ratio * advantage_flat,
                        )
                        surrogate = surrogate_flat.reshape(leading_shape)
                        entropy_values = entropy_safe.reshape(leading_shape)
                        behavior_kl_values = (
                            (ratio - 1.0) - log_ratio
                        ).reshape(leading_shape)
                        clip_values = (
                            jnp.abs(ratio - 1.0) > float(config.clip_eps)
                        ).astype(jnp.float32).reshape(leading_shape)

                        policy_objective, task_trajectories, task_decisions = (
                            aggregate_decision_values(
                                surrogate,
                                decision_mask,
                                task_trajectory_mask,
                                weighting=config.decision_weighting,
                                trajectory_sum_normalizer=config.trajectory_sum_normalizer,
                            )
                        )
                        entropy_value, aux_trajectories, aux_decisions = (
                            aggregate_decision_values(
                                entropy_values,
                                decision_mask,
                                auxiliary_trajectory_mask,
                                weighting=config.decision_weighting,
                                trajectory_sum_normalizer=config.trajectory_sum_normalizer,
                            )
                        )
                        behavior_kl, _, _ = aggregate_decision_values(
                            behavior_kl_values,
                            decision_mask,
                            auxiliary_trajectory_mask,
                            weighting=config.decision_weighting,
                            trajectory_sum_normalizer=config.trajectory_sum_normalizer,
                        )
                        clip_fraction, _, _ = aggregate_decision_values(
                            clip_values,
                            decision_mask,
                            auxiliary_trajectory_mask,
                            weighting=config.decision_weighting,
                            trajectory_sum_normalizer=config.trajectory_sum_normalizer,
                        )

                        reference_kl = jnp.asarray(0.0, dtype=jnp.float32)
                        if reference_params_type is not None:
                            reference_logp_raw, _ = state_mb.apply_fn(
                                {"params": reference_params_type},
                                obs_flat,
                                tf_flat,
                                rec_flat,
                                population_flat,
                                actions_flat,
                                **kwargs,
                            )
                            reference_finite = jnp.isfinite(reference_logp_raw)
                            relevant_finite = relevant_finite & jnp.all(
                                jnp.where(
                                    auxiliary_rows,
                                    reference_finite,
                                    jnp.ones_like(auxiliary_rows),
                                )
                            )
                            reference_logp = jnp.where(
                                reference_finite,
                                reference_logp_raw.astype(jnp.float32),
                                jnp.zeros_like(reference_logp_raw, dtype=jnp.float32),
                            )
                            ref_log_ratio = jnp.where(
                                auxiliary_rows,
                                reference_logp - new_logp,
                                jnp.zeros_like(new_logp),
                            )
                            reference_kl_values = (
                                jnp.exp(jnp.clip(ref_log_ratio, -80.0, 80.0))
                                - ref_log_ratio
                                - 1.0
                            ).reshape(leading_shape)
                            reference_kl, _, _ = aggregate_decision_values(
                                reference_kl_values,
                                decision_mask,
                                auxiliary_trajectory_mask,
                                weighting=config.decision_weighting,
                                trajectory_sum_normalizer=config.trajectory_sum_normalizer,
                            )

                        policy_loss = -policy_objective
                        entropy_loss = -entropy_coef * entropy_value
                        reference_loss = (
                            jnp.asarray(config.reference_kl_coef, dtype=jnp.float32)
                            * reference_kl
                        )
                        total_loss = policy_loss + entropy_loss + reference_loss
                        has_aux_objective = (
                            aux_decisions > 0.0
                        ) & (
                            (entropy_coef > 0.0)
                            | (
                                jnp.asarray(
                                    config.reference_kl_coef,
                                    dtype=jnp.float32,
                                )
                                > 0.0
                            )
                        )
                        has_objective = (task_decisions > 0.0) | has_aux_objective
                        metrics = {
                            "policy_loss": policy_loss,
                            "entropy": entropy_value,
                            "entropy_coef": entropy_coef,
                            "total_loss": total_loss,
                            "behavior_kl": behavior_kl,
                            "reference_kl": reference_kl,
                            "clip_fraction": clip_fraction,
                            "task_trajectories": task_trajectories,
                            "aux_trajectories": aux_trajectories,
                            "task_decisions": task_decisions,
                            "aux_decisions": aux_decisions,
                            "has_objective": has_objective.astype(jnp.float32),
                            "relevant_finite": relevant_finite.astype(jnp.float32),
                        }
                        return total_loss, metrics

                    def _evaluate(_):
                        (loss, metrics), grads = jax.value_and_grad(
                            _loss_fn,
                            has_aux=True,
                        )(state_mb.params)
                        return loss, metrics, grads

                    def _skip(_):
                        zero = jnp.asarray(0.0, dtype=jnp.float32)
                        metrics = {
                            "policy_loss": zero,
                            "entropy": zero,
                            "entropy_coef": entropy_coef,
                            "total_loss": zero,
                            "behavior_kl": zero,
                            "reference_kl": zero,
                            "clip_fraction": zero,
                            "task_trajectories": zero,
                            "aux_trajectories": zero,
                            "task_decisions": zero,
                            "aux_decisions": zero,
                            "has_objective": zero,
                            "relevant_finite": jnp.asarray(1.0, dtype=jnp.float32),
                        }
                        return zero, metrics, jax.tree_util.tree_map(
                            jnp.zeros_like,
                            state_mb.params,
                        )

                    loss, metrics, grads = lax.cond(
                        keep_mb,
                        _evaluate,
                        _skip,
                        operand=None,
                    )
                    grad_norm = _global_norm(grads)
                    metrics_finite = jnp.all(
                        jnp.stack(
                            [
                                jnp.isfinite(value)
                                for name, value in metrics.items()
                                if name not in {"relevant_finite", "has_objective"}
                            ]
                        )
                    )
                    update_finite = (
                        jnp.isfinite(loss)
                        & jnp.isfinite(grad_norm)
                        & metrics_finite
                        & (metrics["relevant_finite"] > 0.0)
                    )
                    if config.target_kl is None:
                        exceeds_target = jnp.asarray(False)
                    else:
                        exceeds_target = (
                            keep_mb
                            & (
                                metrics["behavior_kl"]
                                > jnp.asarray(config.target_kl, dtype=jnp.float32)
                            )
                        )
                    has_objective = metrics["has_objective"] > 0.0
                    apply_update = (
                        keep_mb
                        & has_objective
                        & update_finite
                        & ~exceeds_target
                    )
                    planned_step = (
                        outer_update_index
                        * jnp.asarray(slots_per_update, dtype=jnp.int32)
                        + epoch_index
                        * jnp.asarray(num_minibatches, dtype=jnp.int32)
                        + minibatch_index
                    )
                    learning_rate = state_mb.lr_schedule(planned_step)
                    state_next = lax.cond(
                        apply_update,
                        lambda current: _apply_optimizer_step(
                            current,
                            grads,
                            learning_rate,
                        ),
                        lambda current: current,
                        state_mb,
                    )
                    stop_now = keep_mb & (~update_finite | exceeds_target)
                    keep_next = keep_mb & update_finite & ~exceeds_target
                    clean_metrics = {
                        name: jnp.where(jnp.isfinite(value), value, 0.0)
                        for name, value in metrics.items()
                    }
                    clean_metrics.update(
                        {
                            "grad_norm": jnp.where(
                                jnp.isfinite(grad_norm), grad_norm, 0.0
                            ),
                            "learning_rate": learning_rate,
                            "applied_update": apply_update.astype(jnp.float32),
                            "kl_stop": stop_now.astype(jnp.float32),
                            "evaluated": keep_mb.astype(jnp.float32),
                        }
                    )
                    return (state_next, keep_next), clean_metrics

                (state_next, keep_next), minibatch_metrics = lax.scan(
                    _run_minibatch,
                    (state_epoch, keep_going),
                    jnp.arange(num_minibatches, dtype=jnp.int32),
                )
                return (state_next, rng_epoch, keep_next), minibatch_metrics

            (state_out, _rng_out, _keep), epoch_metrics = lax.scan(
                _run_epoch,
                (state, rng, jnp.asarray(True)),
                jnp.arange(int(config.epochs), dtype=jnp.int32),
            )
            evaluated = epoch_metrics["evaluated"]
            evaluated_count = jnp.sum(evaluated)
            denominator = jnp.maximum(evaluated_count, 1.0)
            final_metrics = {}
            for name, values in epoch_metrics.items():
                if name in {"applied_update", "kl_stop", "evaluated"}:
                    continue
                final_metrics[name] = jnp.sum(values * evaluated) / denominator
            final_metrics["applied_updates"] = jnp.sum(
                epoch_metrics["applied_update"]
            )
            final_metrics["kl_stop"] = jnp.max(epoch_metrics["kl_stop"])
            final_metrics["evaluated_minibatches"] = evaluated_count
            return state_out, final_metrics

        return jax.jit(_update_one_type)

    update_type_fns = {
        type_name: make_update_one_type(type_name)
        for type_name in trainable_types
    }

    type_metric_names = GRPO_TYPE_METRIC_NAMES

    def _one_update(
        state: GRPORunnerState,
        _unused: None,
    ) -> Tuple[GRPORunnerState, Dict[str, jnp.ndarray]]:
        next_key, reset_root, policy_root, optimizer_root = jax.random.split(
            state.rng_key,
            4,
        )
        base_reset_keys = jax.random.split(reset_root, base_groups)
        base_reset_state = reset_base_batched(base_reset_keys)
        env_state = replicate_group_pytree(base_reset_state, group_size)
        params_for_rollout = {
            type_name: state.train_state_by_type[type_name].params
            for type_name in trainable_types
        }
        params_for_rollout.update(frozen_policy_params)
        final_env_state, trajectories, global_trajectory = run_rollout(
            policy_root,
            env_state,
            params_for_rollout,
            state.update_count + jnp.asarray(1, dtype=jnp.int32),
        )
        if episode_reward_fn is not None:
            trajectories, global_trajectory = episode_reward_fn(
                trajectories,
                global_trajectory,
                final_env_state,
            )

        episode_score = reduce_episode_scores(
            global_trajectory.rewards,
            group_size=group_size,
            score_discount=float(config.score_discount),
        )
        advantages = compute_group_advantages(
            episode_score,
            estimator=config.advantage_estimator,
            epsilon=float(config.advantage_epsilon),
        )
        discounts = jnp.power(
            jnp.asarray(config.score_discount, dtype=jnp.float32),
            jnp.arange(horizon, dtype=jnp.float32),
        )
        term_score_flat = jnp.sum(
            global_trajectory.reward_terms.astype(jnp.float32)
            * discounts[:, None, None],
            axis=0,
        )
        term_score = term_score_flat.reshape(
            (base_groups, group_size, len(global_term_names))
        )

        new_states: Dict[str, GRPOTrainState] = {}
        type_metrics = {
            name: jnp.zeros((len(trainable_types),), dtype=jnp.float32)
            for name in type_metric_names
        }
        optimizer_keys = jax.random.split(optimizer_root, len(trainable_types))
        for type_index, type_name in enumerate(trainable_types):
            updated, metrics = update_type_fns[type_name](
                state.train_state_by_type[type_name],
                trajectories[type_name],
                advantages,
                optimizer_keys[type_index],
                state.update_count,
            )
            new_states[type_name] = updated
            for metric_name in type_metric_names:
                if metric_name == "active_scoreable_coordinates":
                    admissible_rows = jnp.broadcast_to(
                        advantages.admissible[None, :, None],
                        (
                            horizon,
                            base_groups,
                            group_size,
                        ),
                    ).reshape((horizon, num_envs))
                    decision_mask = trajectories[type_name].decision_mask
                    coordinate_sum = jnp.sum(
                        trajectories[type_name].active_scoreable_coordinates
                        * admissible_rows[..., None].astype(jnp.float32)
                    )
                    decision_count = jnp.sum(
                        decision_mask.astype(jnp.float32)
                        * admissible_rows[..., None].astype(jnp.float32)
                    )
                    metric_value = jnp.where(
                        decision_count > 0.0,
                        coordinate_sum / jnp.maximum(decision_count, 1.0),
                        0.0,
                    )
                else:
                    metric_value = metrics[metric_name]
                type_metrics[metric_name] = type_metrics[metric_name].at[
                    type_index
                ].set(metric_value)

        update_metrics: Dict[str, jnp.ndarray] = dict(type_metrics)
        for name, values in global_trajectory.episode_diagnostics.items():
            values = jnp.asarray(values, dtype=jnp.float32)
            if values.shape != (num_envs,):
                raise ValueError(f"Episode diagnostic '{name}' must have shape ({num_envs},)")
            update_metrics[f"episode_diagnostic/{name}"] = values.reshape(
                (base_groups, group_size)
            )
        update_metrics["episode_score"] = episode_score
        for term_index, term_name in enumerate(global_term_names):
            update_metrics[
                f"episode_score_term/{_sanitize_metric_name(term_name)}"
            ] = term_score[..., term_index]
        update_metrics.update(
            {
                "group_mean": advantages.mean,
                "group_std": advantages.std,
                "group_range": advantages.value_range,
                "group_rank_count": advantages.rank_count.astype(jnp.float32),
                "group_tie_count": advantages.tie_count.astype(jnp.float32),
                "group_zero_signal": (
                    advantages.admissible & ~advantages.signal
                ).astype(jnp.float32),
                "group_numerically_rejected": (
                    ~advantages.admissible
                ).astype(jnp.float32),
            }
        )

        update_count = state.update_count + jnp.asarray(1, dtype=jnp.int32)
        if log_callback is not None:
            logging_metrics = dict(type_metrics)
            broadcast_shape = (len(trainable_types),)
            for name, values in global_trajectory.episode_diagnostics.items():
                logging_metrics[f"episode_diagnostic/{name}"] = jnp.broadcast_to(
                    jnp.mean(values).astype(jnp.float32), broadcast_shape
                )
            for metric_name, value in (
                ("episode_score", jnp.mean(episode_score)),
                ("group_std", jnp.mean(advantages.std)),
                (
                    "zero_signal_fraction",
                    jnp.mean(
                        (advantages.admissible & ~advantages.signal).astype(
                            jnp.float32
                        )
                    ),
                ),
                (
                    "numerically_rejected_fraction",
                    jnp.mean((~advantages.admissible).astype(jnp.float32)),
                ),
            ):
                logging_metrics[metric_name] = jnp.broadcast_to(
                    value.astype(jnp.float32),
                    broadcast_shape,
                )
            logging_metrics["_step"] = update_count
            logging_metrics["_seed"] = (
                log_seed_array
                if log_seed_array is not None
                else jnp.asarray(-1, dtype=jnp.int32)
            )
            should_log = (update_count == 1) | (update_count % log_every == 0)

            def _log(_):
                jax_io_callback(log_callback, None, logging_metrics)
                return jnp.asarray(0, dtype=jnp.int32)

            _ = lax.cond(
                should_log,
                _log,
                lambda _: jnp.asarray(0, dtype=jnp.int32),
                operand=None,
            )

        return (
            GRPORunnerState(
                train_state_by_type=new_states,
                rng_key=next_key,
                update_count=update_count,
            ),
            update_metrics,
        )

    def _run_steps(
        runner_state: GRPORunnerState,
        steps_run: int,
    ) -> Tuple[GRPORunnerState, Dict[str, jnp.ndarray], Dict[str, Any]]:
        state_out, metrics = lax.scan(
            _one_update,
            runner_state,
            None,
            length=int(steps_run),
        )
        params = {
            type_name: state_out.train_state_by_type[type_name].params
            for type_name in trainable_types
        }
        params.update(frozen_policy_params)
        return state_out, metrics, params

    run_steps = jax.jit(_run_steps, static_argnums=(1,))
    initial_state = GRPORunnerState(
        train_state_by_type=train_states,
        rng_key=key,
        update_count=jnp.asarray(0, dtype=jnp.int32),
    )
    reference_parameter_bytes = int(
        sum(
            np.asarray(leaf).nbytes
            for leaf in jax.tree_util.tree_leaves(reference_params)
        )
    )
    trainer_metadata = {
        "kind": "grpo",
        "variant": config.variant,
        "objective_version": GRPO_OBJECTIVE_VERSION,
        "physical_trajectories": num_envs,
        "group_size": group_size,
        "base_groups": base_groups,
        "axis_order": "time,base_group,replica,type,slot",
        "physical_axis_order": "e=b*group_size+replica",
        "episode_horizon": horizon,
        "episode_duration_source": "training.horizon",
        "score_reducer": "discounted_sum",
        "score_discount": float(config.score_discount),
        "advantage_estimator": config.advantage_estimator,
        "advantage_epsilon": float(config.advantage_epsilon),
        "decision_mask": "alive_before_transition_and_any_causally_scoreable_coordinate",
        "decision_weighting": config.decision_weighting,
        "trajectory_sum_normalizer": config.trajectory_sum_normalizer,
        "entropy_reduction": config.entropy_reduction,
        "entropy_coef_by_type": resolved_entropy,
        "reference_kl": {
            "coefficient": float(config.reference_kl_coef),
            "enabled": bool(float(config.reference_kl_coef) > 0.0),
            "artifact": reference_identity,
            "parameter_bytes": reference_parameter_bytes,
        },
        "environment_rng": {
            "mode": config.environment_rng_mode,
            "semantics": "complete reset state and future environment key stream shared within group",
        },
        "policy_key_derivation": (
            "split outer trainer key into policy_root; fold_in(step_index); "
            "fold_in(policy_type_index); split over physical e=b*G+g"
        ),
        "global_reward_terms": list(global_term_names),
        "provider_minimum_horizon_by_term": dict(
            eligibility.minimum_horizon_by_term
        ),
        "trainable_types": list(trainable_types),
        "frozen_policy_types": list(frozen_policy_types),
        "parameter_semantics_by_type": {
            type_name: {
                "actor": "optimized",
                "value_fn": (
                    "retained_but_frozen"
                    if any(
                        path and path[0] == "value_fn"
                        for path in traverse_util.flatten_dict(
                            unfreeze(params_by_type_initial[type_name]),
                            keep_empty_nodes=False,
                        )
                    )
                    else "absent"
                ),
                "global_value_fn": (
                    "retained_but_frozen"
                    if any(
                        path and path[0] == "global_value_fn"
                        for path in traverse_util.flatten_dict(
                            unfreeze(params_by_type_initial[type_name]),
                            keep_empty_nodes=False,
                        )
                    )
                    else "absent"
                ),
                "optimizer": "clipped_adam_actor_only",
            }
            for type_name in trainable_types
        },
    }
    return GRPOCompiledRunner(
        run_steps=run_steps,
        initial_state=initial_state,
        trainer_metadata=trainer_metadata,
    )


def train(
    env: Any,
    exp_cfg: Any,
    steps: int = 256,
    config: Optional[GRPOConfig] = None,
    rng_key: Optional[jax.Array] = None,
    return_runner_state: bool = True,
    return_log_dir: bool = True,
) -> Dict[str, Any]:
    """Train BioMARL policies with global episodic GRPO."""
    train_config = config or GRPOConfig()
    trainable_types = tuple(
        type_name
        for type_name in env.types
        if bool(getattr(env.type_static[type_name], "trainable", True))
    )
    needs_tensorboard = train_config.log_to_tensorboard or (
        train_config.log_to_wandb and train_config.wandb_sync_tensorboard
    )
    resolved_log_dir: Optional[Path] = None
    if train_config.log_dir is not None:
        resolved_log_dir = Path(train_config.log_dir)
    elif needs_tensorboard:
        resolved_log_dir = Path("runs") / "grpo" / time.strftime("%Y%m%d-%H%M%S")

    tensorboard_logger: Optional[_TensorBoardLogger] = None
    wandb_logger: Optional[_WandbLogger] = None
    log_buffer: Optional[_StreamingMetricLogger] = None
    log_callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None
    wandb_run_dir: Optional[str] = None
    log_seed_value: Optional[jax.Array] = None

    seed_for_wandb: Optional[int] = None
    if train_config.seed is not None:
        seed_for_wandb = int(train_config.seed)
    elif rng_key is not None:
        try:
            seed_for_wandb = int(
                np.asarray(jax.random.key_data(rng_key)[1]).astype(np.uint32).item()
            )
        except Exception:
            seed_for_wandb = None

    if train_config.log_to_wandb:
        wandb_logger = _WandbLogger(
            project=train_config.wandb_project,
            entity=train_config.wandb_entity,
            run_name=train_config.wandb_run_name,
            notes=train_config.wandb_notes,
            tags=train_config.wandb_tags,
            mode=train_config.wandb_mode,
            config=train_config.wandb_config,
            seed=seed_for_wandb,
            sync_tensorboard=train_config.wandb_sync_tensorboard,
            tensorboard_log_dir=resolved_log_dir,
        )
        wandb_run_dir = wandb_logger.run_dir

    if rng_key is not None:
        log_seed_value = jax.random.key_data(rng_key)[1].astype(jnp.int32)
    elif train_config.seed is not None:
        log_seed_value = jnp.asarray(train_config.seed, dtype=jnp.int32)

    if needs_tensorboard and resolved_log_dir is not None:
        tensorboard_logger = _TensorBoardLogger(resolved_log_dir)
    direct_wandb_logger = (
        wandb_logger
        if _should_log_direct_wandb_metrics(
            wandb_logger,
            tensorboard_logger,
            sync_tensorboard=train_config.wandb_sync_tensorboard,
        )
        else None
    )
    if tensorboard_logger is not None or wandb_logger is not None:
        log_buffer = _StreamingMetricLogger(
            tb_logger=tensorboard_logger,
            wandb_logger=direct_wandb_logger,
            type_names=trainable_types,
            flush_interval=1,
        )

        def _host_log_callback(
            metrics: Dict[str, jnp.ndarray],
            buffer: Optional[_StreamingMetricLogger] = log_buffer,
        ) -> None:
            if buffer is None:
                return
            host = {name: np.asarray(value) for name, value in metrics.items()}
            step_value = host.pop("_step", None)
            if step_value is None:
                raise ValueError("Streaming GRPO metrics are missing '_step'")
            seed_value = host.pop("_seed", None)
            seed_label = None
            if seed_value is not None:
                candidate = int(np.asarray(seed_value).item())
                if candidate >= 0:
                    seed_label = candidate
            buffer.on_step(seed_label, int(np.asarray(step_value).item()), host)

        log_callback = _host_log_callback

    runner_state: Optional[GRPORunnerState] = None
    metrics: Dict[str, jnp.ndarray] = {}
    params_by_type: Dict[str, Any] = {}
    runner: Optional[GRPOCompiledRunner] = None
    elapsed = 0.0
    try:
        runner = build_runner(
            env,
            exp_cfg,
            steps=steps,
            config=train_config,
            rng_key=rng_key,
            log_callback=log_callback,
            log_seed=log_seed_value,
        )
        start = time.perf_counter()
        runner_state, metrics, params_by_type = runner.run_steps(
            runner.initial_state,
            int(steps),
        )
        elapsed = time.perf_counter() - start
        if log_buffer is not None:
            log_buffer.flush()
        if int(steps) > 0 and elapsed > 0.0:
            performance = {
                "performance/steps_per_second": float(int(steps) / elapsed),
                "performance/seconds_per_step": float(elapsed / int(steps)),
            }
            if tensorboard_logger is not None:
                tensorboard_logger.log_scalars(int(steps), performance)
            if direct_wandb_logger is not None:
                direct_wandb_logger.log_scalars(int(steps), performance)
    finally:
        if log_buffer is not None:
            log_buffer.close()
        if tensorboard_logger is not None:
            tensorboard_logger.close()
        if wandb_logger is not None:
            wandb_logger.close()

    metrics_time_env = {
        name: metrics[name][:, None, :]
        for name in GRPO_TYPE_METRIC_NAMES
        if name in metrics
    }
    output: Dict[str, Any] = {
        "metrics_time_env": metrics_time_env,
        "metrics_time_group": metrics,
        "params_by_type": params_by_type,
        "updates_completed": int(steps),
    }
    if runner is not None:
        output["trainer_metadata"] = dict(runner.trainer_metadata)
    if runner_state is not None:
        output["train_state_by_type"] = runner_state.train_state_by_type
        output["checkpoint_state"] = (
            runner.checkpoint_state(runner_state) if runner is not None else None
        )
        if return_runner_state:
            output["runner_state"] = runner_state
    if return_log_dir and wandb_run_dir is not None:
        output["wandb_run_dir"] = wandb_run_dir
    if return_log_dir and resolved_log_dir is not None:
        output["log_dir"] = str(resolved_log_dir)
    return output


def train_multi_seed(
    env: Any,
    exp_cfg: Any,
    steps: int,
    config: GRPOConfig,
    rng_keys: jax.Array,
) -> list[Dict[str, Any]]:
    """Run independent GRPO seeds while retaining each named runner state."""
    if rng_keys.ndim != 2 or rng_keys.shape[1] != 2:
        raise ValueError("rng_keys must be an array of PRNG keys [S,2]")
    return [
        train(
            env,
            exp_cfg,
            steps=steps,
            config=config,
            rng_key=rng_keys[index],
            return_runner_state=True,
            return_log_dir=False,
        )
        for index in range(int(rng_keys.shape[0]))
    ]


__all__ = [
    "GRPOCompiledRunner",
    "GRPOConfig",
    "GRPOEligibility",
    "GRPORunnerState",
    "GRPOTrainState",
    "GroupAdvantageResult",
    "aggregate_decision_values",
    "build_decision_metadata",
    "build_runner",
    "compute_group_advantages",
    "derive_policy_action_keys",
    "reduce_episode_scores",
    "replicate_group_pytree",
    "train",
    "train_multi_seed",
    "validate_grpo_config",
]
