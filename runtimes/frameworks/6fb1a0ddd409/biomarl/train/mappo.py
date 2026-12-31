# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

# Fast MAPPO trainer (JAX/Flax/Optax) with env batching and compile-time/runtime optimizations.
# Public API:
#   train(env, exp_cfg, steps=256, config: Optional[MAPPOConfig]=None, rng_key=None, return_runner_state: bool=True)
#   train_multi_seed(env, exp_cfg, steps, config, rng_keys) # warning, may be deprecated

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Callable, Tuple, List, Set, Iterable, Sequence
from collections import defaultdict
import time
import warnings
import threading
import re
import numpy as np

import jax
import jax.numpy as jnp
import jax.lax as lax
from jax.experimental import io_callback as jax_io_callback
import optax
from flax import serialization, struct, traverse_util
from flax.training.train_state import TrainState as FlaxTrainState
from flax.core import FrozenDict, freeze, unfreeze

# Optional: persistent XLA cache (helps when re-running with same shapes)
try:
    from jax.experimental import compilation_cache as _cc
except Exception:  # pragma: no cover
    _cc = None

from ..agents.policies.constructor import build_policy_ctor
from ..agents.policies.biopolicy import (
    BioPolicy,
    GenericPolicy,
    resolve_generic_compute_dtype,
    resolve_generic_dot_precision,
)
from ..agents.policies import blocks as policy_blocks
from ..agents.policies.rollout import (
    build_batched_mappo_critic,
    build_batched_policy_sampler,
    build_rollout_ops,
    build_static_action_score_mask,
    execute_batched_policy_step,
)
from ..envs.core.action_scoring import LIFECYCLE_DEATH_BIT
from ..envs.core.perturbations import PolicyMutationState
from ..envs.adapter.critic_features import (
    AgentCriticFeatureSpec,
    build_agent_critic_feature_packer,
    build_agent_critic_feature_spec,
    estimate_agent_critic_resources,
)
from ..rewards.terms.common import term_scope
from ..utils.schedules import scheduled_scalar
from ..utils.init_params import load_init_params_for_type

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

@dataclass
class MAPPOConfig:
    algorithm: str = "mappo"
    gamma: float = 0.99
    # Optional discount for the global reward stream. ``None`` preserves the
    # historical behavior of sharing ``gamma`` with individual returns.
    global_return_gamma: Optional[float] = None
    lam: float = 0.95
    clip_eps: float = 0.2
    value_clip_eps: Optional[float] = 0.2
    entropy_coef: float = 0.02
    entropy_coef_schedule: Optional[Dict[str, Any]] = None
    value_coef: float = 0.5
    learning_rate: float = 3e-4
    learning_rate_schedule: Optional[Dict[str, Any]] = None
    max_grad_norm: float = 0.5
    horizon: int = 128
    minibatch_size: int = 1024
    epochs: int = 4
    target_kl: Optional[float] = None
    terminate_dead: bool = False
    mask_alive: bool = True
    normalize_advantages: bool = True
    policy_compute_dtype: Optional[str] = None
    policy_dot_precision: str = "highest"
    # Deprecated compatibility field for configs/artifacts created before
    # explicit policy precision. ``False`` retains its historical FP16 meaning.
    use_bfloat16: Optional[bool] = None
    deterministic_birth_death: bool = False
    reset_zero: bool = True
    seed: Optional[int] = None
    use_value_normalization: bool = True
    value_norm_beta: float = 0.99999
    value_norm_epsilon: float = 1e-5
    value_norm_min_variance: float = 1e-2
    value_norm_per_element_update: bool = False
    value_norm_algorithm: str = "centered"

    # Two-stream rewards + GAE
    use_two_stream_rewards: bool = True
    wG: float = 0.5
    wG_schedule: Optional[Dict[str, Any]] = None
    c_I: Optional[float] = None
    c_G: Optional[float] = None
    value_clip_eps_individual: Optional[float] = None
    value_clip_eps_global: Optional[float] = None
    normalize_advantages_individual: Optional[bool] = None
    normalize_advantages_global: Optional[bool] = None
    actor_advantage_mode: str = "split_loss"  # "split_loss" or "fused"
    global_critic_hidden: Sequence[int] = (128, 128)
    global_credit_mode: str = "env_shared"
    agent_global_critic_hidden: Optional[Sequence[int]] = None
    agent_global_critic_input_profile: str = "existing"
    individual_critic_input_profile: str = "existing"

    # Number of vectorised environments via vmap
    num_envs: int = 1

    # Optional policy ctor (per-type)
    policy_ctor: Optional[Callable[..., Any]] = None
    init_params_base_dir: Optional[str] = None

    # --- New optional toggles (do not affect API) ---
    # Directory for XLA persistent cache (speeds up repeated runs with identical shapes)
    persistent_cache_dir: Optional[str] = None
    # Donate large buffers to XLA to reduce copies
    donate_env_state: bool = True
    donate_trainstate: bool = True

    # Optional episode-level reward override applied after rollout and before GAE.
    episode_reward_fn: Optional[
        Callable[
            [Dict[str, "TypeBuffers"], "GlobalBuffers", Any],
            Tuple[Dict[str, "TypeBuffers"], "GlobalBuffers"],
        ]
    ] = None

    # Logging options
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


# --------------------------------------------------------------------------------------
# Utilities
# --------------------------------------------------------------------------------------

def _merge_schedule_cfg(
    schedule_cfg: Optional[Mapping[str, Any]],
    *,
    default_enabled: bool,
    default_kind: str,
    default_start: Optional[float],
    default_end: Optional[float],
    default_steps: int,
    default_midpoint: float = 0.5,
    default_steepness: float = 3.0,
) -> Dict[str, Any]:
    merged: Dict[str, Any] = {
        "enabled": default_enabled,
        "kind": default_kind,
        "start": default_start,
        "end": default_end,
        "steps": default_steps,
        "midpoint": default_midpoint,
        "steepness": default_steepness,
    }
    if schedule_cfg is None:
        return merged
    if not isinstance(schedule_cfg, Mapping):
        raise ValueError(f"Schedule config must be a mapping, got {type(schedule_cfg)!r}")
    for key, value in schedule_cfg.items():
        if key == "enabled" or value is not None:
            merged[key] = value
    return merged


def _resolve_policy_precision(
    config: MAPPOConfig,
) -> Tuple[str, jnp.dtype, str, Any]:
    """Resolve explicit GenericPolicy precision and legacy compatibility."""

    compute_name = config.policy_compute_dtype
    legacy = config.use_bfloat16
    if compute_name is None:
        if legacy is None:
            compute_name = "fp32"
        else:
            compute_name = "bf16" if bool(legacy) else "fp16"
            warnings.warn(
                "MAPPOConfig.use_bfloat16 is deprecated; set "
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
                    f"use_bfloat16={legacy!r} historically means {legacy_name!r}."
                )
            warnings.warn(
                "MAPPOConfig.use_bfloat16 is deprecated; remove it and keep "
                "policy_compute_dtype.",
                DeprecationWarning,
                stacklevel=3,
            )

    dot_name = str(config.policy_dot_precision).strip().lower()
    compute_dtype = resolve_generic_compute_dtype(compute_name)
    dot_precision = resolve_generic_dot_precision(dot_name)
    return compute_name, compute_dtype, dot_name, dot_precision


def generic_policy_params_for_training(
    config: MAPPOConfig,
    params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Return GenericPolicy params with the effective training precision."""

    compute_name, _, dot_name, _ = _resolve_policy_precision(config)
    resolved = dict(params or {})
    # MAPPO applies training precision to every GenericPolicy instance, so the
    # saved training config is authoritative when reconstructing an artifact.
    resolved["compute_dtype"] = compute_name
    resolved["dot_precision"] = dot_name
    return resolved


GLOBAL_CREDIT_MODES = frozenset(
    {"env_shared", "agent_conditioned", "agent_life_gae"}
)
AGENT_GLOBAL_CREDIT_MODES = frozenset(
    {"agent_conditioned", "agent_life_gae"}
)
AGENT_GLOBAL_CRITIC_INPUT_PROFILES = frozenset(
    {"existing", "compact_state"}
)
INDIVIDUAL_CRITIC_INPUT_PROFILES = AGENT_GLOBAL_CRITIC_INPUT_PROFILES


def _resolved_global_return_gamma(config: MAPPOConfig) -> float:
    configured = getattr(config, "global_return_gamma", None)
    value = config.gamma if configured is None else configured
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            "global_return_gamma must be a finite number in [0, 1], not a boolean."
        )
    try:
        gamma = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "global_return_gamma must be a finite number in [0, 1]."
        ) from exc
    if not np.isfinite(gamma) or gamma < 0.0 or gamma > 1.0:
        raise ValueError(
            "global_return_gamma must be a finite number in [0, 1]; "
            f"got {value!r}."
        )
    return gamma


def _resolved_global_credit_mode(config: MAPPOConfig) -> str:
    mode = str(getattr(config, "global_credit_mode", "env_shared")).strip().lower()
    if mode not in GLOBAL_CREDIT_MODES:
        raise ValueError(
            f"Unsupported MAPPO global_credit_mode={mode!r}; expected one of "
            f"{sorted(GLOBAL_CREDIT_MODES)}."
        )
    return mode


def _resolved_agent_global_critic_input_profile(config: MAPPOConfig) -> str:
    profile = str(
        getattr(config, "agent_global_critic_input_profile", "existing")
        or "existing"
    ).strip().lower()
    if profile not in AGENT_GLOBAL_CRITIC_INPUT_PROFILES:
        raise ValueError(
            "Unsupported MAPPO agent_global_critic_input_profile="
            f"{profile!r}; expected one of "
            f"{sorted(AGENT_GLOBAL_CRITIC_INPUT_PROFILES)}."
        )
    return profile


def _resolved_individual_critic_input_profile(config: MAPPOConfig) -> str:
    profile = str(
        getattr(config, "individual_critic_input_profile", "existing")
        or "existing"
    ).strip().lower()
    if profile not in INDIVIDUAL_CRITIC_INPUT_PROFILES:
        raise ValueError(
            "Unsupported MAPPO individual_critic_input_profile="
            f"{profile!r}; expected one of "
            f"{sorted(INDIVIDUAL_CRITIC_INPUT_PROFILES)}."
        )
    return profile


def compact_time_to_go_from_flat_indices(
    flat_indices: jnp.ndarray,
    *,
    time_steps: int,
    num_envs: int,
    num_agents: int,
    dtype: jnp.dtype = jnp.float32,
) -> jnp.ndarray:
    """Recover ``(T-t)/T`` from time-major flattened focal-sample indices."""

    if int(time_steps) <= 0 or int(num_envs) <= 0 or int(num_agents) <= 0:
        raise ValueError("time_steps, num_envs, and num_agents must be positive.")
    indices = jnp.asarray(flat_indices)
    time_index = indices // jnp.asarray(
        int(num_envs) * int(num_agents),
        dtype=indices.dtype,
    )
    target_dtype = jnp.dtype(dtype)
    return (
        jnp.asarray(int(time_steps), dtype=target_dtype)
        - time_index.astype(target_dtype)
    )[..., None] / jnp.asarray(int(time_steps), dtype=target_dtype)


def _has_resolved_global_reward_term(exp_cfg: Any) -> bool:
    rewards_cfg = getattr(exp_cfg, "rewards", None)
    terms = getattr(rewards_cfg, "terms", None)
    if not isinstance(terms, Mapping):
        return False
    return any(term_scope(term) == "global" for term in terms.values())


def validate_mappo_config(
    config: MAPPOConfig,
    exp_cfg: Any,
    *,
    policy_kind: Optional[str] = None,
) -> str:
    """Validate global-credit settings before any JAX policy initialization."""
    _resolved_global_return_gamma(config)
    mode = _resolved_global_credit_mode(config)
    input_profile = _resolved_agent_global_critic_input_profile(config)
    individual_input_profile = _resolved_individual_critic_input_profile(config)
    hidden = getattr(config, "agent_global_critic_hidden", None)
    if hidden is not None:
        if isinstance(hidden, (str, bytes)):
            raise ValueError(
                "agent_global_critic_hidden must be a sequence of positive integers."
            )
        for width in hidden:
            if isinstance(width, (bool, np.bool_)) or not isinstance(
                width, (int, np.integer)
            ) or int(width) <= 0:
                raise ValueError(
                    "agent_global_critic_hidden must contain only positive integers; "
                    f"got {width!r}."
                )
    if mode in AGENT_GLOBAL_CREDIT_MODES:
        if not bool(getattr(config, "use_two_stream_rewards", False)):
            raise ValueError(
                f"global_credit_mode={mode!r} requires "
                "use_two_stream_rewards=true."
            )
        if not bool(getattr(config, "mask_alive", False)):
            raise ValueError(
                f"global_credit_mode={mode!r} requires mask_alive=true."
            )
        if not _has_resolved_global_reward_term(exp_cfg):
            raise ValueError(
                f"global_credit_mode={mode!r} requires at least one "
                "resolved reward term with scope='global'."
            )
        if policy_kind is not None and str(policy_kind).strip().lower() not in {
            "generic",
            "genericpolicy",
        }:
            raise ValueError(
                f"global_credit_mode={mode!r} requires policy.kind=generic."
            )
    if input_profile == "compact_state" and mode not in AGENT_GLOBAL_CREDIT_MODES:
        raise ValueError(
            "agent_global_critic_input_profile='compact_state' requires "
            "global_credit_mode='agent_conditioned' or 'agent_life_gae'."
        )
    if (
        individual_input_profile == "compact_state"
        and policy_kind is not None
        and str(policy_kind).strip().lower() not in {"generic", "genericpolicy"}
    ):
        raise ValueError(
            "individual_critic_input_profile='compact_state' requires "
            "policy.kind=generic."
        )
    if individual_input_profile == "compact_state" and not bool(
        getattr(config, "mask_alive", False)
    ):
        raise ValueError(
            "individual_critic_input_profile='compact_state' requires "
            "mask_alive=true so the focal-state liveness contract matches "
            "the individual return mask."
        )
    return mode


def configure_generic_policy_for_mappo(
    policy: GenericPolicy,
    config: MAPPOConfig,
) -> GenericPolicy:
    """Clone a GenericPolicy with MAPPO-owned precision and optional value head."""
    compute_name, _, dot_name, _ = _resolve_policy_precision(config)
    mode = _resolved_global_credit_mode(config)
    input_profile = _resolved_agent_global_critic_input_profile(config)
    _resolved_individual_critic_input_profile(config)
    if input_profile == "compact_state" and mode not in AGENT_GLOBAL_CREDIT_MODES:
        raise ValueError(
            "agent_global_critic_input_profile='compact_state' requires "
            "global_credit_mode='agent_conditioned' or 'agent_life_gae'."
        )
    global_hidden = None
    if mode in AGENT_GLOBAL_CREDIT_MODES:
        configured = getattr(config, "agent_global_critic_hidden", None)
        global_hidden = tuple(
            policy.value_hidden if configured is None else configured
        )
    return policy.clone(
        compute_dtype=compute_name,
        dot_precision=dot_name,
        global_value_hidden=global_hidden,
    )


def _build_scalar_schedule(
    *,
    base_value: float,
    schedule_cfg: Optional[Mapping[str, Any]],
    default_enabled: bool,
    default_kind: str,
    default_start: Optional[float],
    default_end: Optional[float],
    default_steps: int,
    schedule_name: str,
) -> Tuple[Callable[[jnp.ndarray], jnp.ndarray], Dict[str, Any]]:
    merged = _merge_schedule_cfg(
        schedule_cfg,
        default_enabled=default_enabled,
        default_kind=default_kind,
        default_start=default_start,
        default_end=default_end,
        default_steps=default_steps,
    )
    scheduled_scalar(
        jnp.asarray(base_value, dtype=jnp.float32),
        merged,
        jnp.asarray(0, dtype=jnp.int32),
        schedule_name=schedule_name,
    )

    def _schedule(step_idx: jnp.ndarray) -> jnp.ndarray:
        return scheduled_scalar(
            jnp.asarray(base_value, dtype=jnp.float32),
            merged,
            step_idx,
            schedule_name=schedule_name,
        )

    return _schedule, merged


def _schedule_steps_as_optimizer_updates(
    schedule_cfg: Optional[Mapping[str, Any]],
    *,
    optimizer_updates_per_ppo_update: int,
    schedule_name: str,
) -> Optional[Mapping[str, Any]]:
    """Convert PPO-update counts to planned optimizer-slot schedule spans."""
    if schedule_cfg is None or not isinstance(schedule_cfg, Mapping):
        return schedule_cfg
    steps_raw = schedule_cfg.get("steps", None)
    if steps_raw is None or schedule_cfg.get("enabled") is False:
        return schedule_cfg
    try:
        ppo_steps = int(steps_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{schedule_name} 'steps' must be an integer PPO update count, got {steps_raw!r}"
        ) from exc
    scaled_cfg = dict(schedule_cfg)
    scaled_cfg["steps"] = max(ppo_steps, 1) * max(int(optimizer_updates_per_ppo_update), 1)
    return scaled_cfg


@struct.dataclass
class TypeBuffers:
    """Rollout buffers for one agent type (time-major with env batching)."""
    obs: jnp.ndarray         # [T, E, N, width], optionally SO(2) sources during training
    tf: jnp.ndarray          # [T, E, N, K]
    rec: jnp.ndarray         # [T, E, N, R]
    pop: jnp.ndarray         # [T, E, P] shared population vector
    policy_mutation: PolicyMutationState  # [T, E, N] policy mutation state
    actions: jnp.ndarray     # [T, E, N, A]
    logp: jnp.ndarray        # [T, E, N]
    entropy: jnp.ndarray     # [T, E, N]
    lifecycle_score_bits: Optional[jnp.ndarray]  # optional dynamic [T, E, N] uint8
    values: jnp.ndarray      # [T, E, N]
    global_values: Optional[jnp.ndarray]  # [T, E, N] in agent-global modes
    critic_extras: Optional[jnp.ndarray]  # [T, E, N, F] in compact-state mode
    global_value_last: Optional[jnp.ndarray]  # [E, N] only in agent-life-GAE mode
    rewards: jnp.ndarray     # [T, E, N]
    reward_terms: jnp.ndarray  # [T, E, N, R]
    alive: jnp.ndarray       # [T, E, N] mask of agents alive at time t (before transition)
    alive_count: jnp.ndarray # [T, E] number of alive agents per env at time t
    terminals: jnp.ndarray   # [T, E, N] True if agent terminates at t (dies before t+1)
    life_id: jnp.ndarray     # [T, E, N] int32 life identifier per slot at time t
    value_last: jnp.ndarray  # [E, N] value bootstrap at T
    alive_last: jnp.ndarray  # [E, N]
    life_id_last: jnp.ndarray  # [E, N] life id at bootstrap time
    post_pos: Optional[jnp.ndarray] = None  # [T, E, N, D], episode reward geometry


@struct.dataclass
class GlobalBuffers:
    """Rollout buffers for env-level rewards/values (time-major with env batching)."""
    pop: jnp.ndarray        # [T, E, P] env-level features
    field_means: jnp.ndarray  # [T, E, F] float32 world-field means before transition
    values: jnp.ndarray     # [T, E]
    rewards: jnp.ndarray    # [T, E]
    reward_terms: jnp.ndarray  # [T, E, G]
    done_env: jnp.ndarray   # [T, E] episode boundary after transition at t
    alive_any: jnp.ndarray  # [T, E] any agent alive at time t
    value_last: jnp.ndarray # [E]
    field_means_last: jnp.ndarray  # [E, F] float32 world-field means at bootstrap time
    episode_diagnostics: Dict[str, jnp.ndarray] = struct.field(default_factory=dict)  # each [E]

@struct.dataclass
class ValueNormState:
    """Running statistics for scalar value normalization."""
    running_mean: jnp.ndarray
    running_mean_sq: jnp.ndarray
    debiasing_term: jnp.ndarray
    algorithm: str = struct.field(pytree_node=False, default="centered")

    @classmethod
    def create(cls,
               dtype: jnp.dtype = jnp.float32,
               unique_offset: float = 0.0,
               algorithm: str = "centered") -> "ValueNormState":
        normalized_algorithm = str(algorithm).strip().lower()
        if normalized_algorithm not in {"centered", "raw_moments"}:
            raise ValueError(
                "value_norm_algorithm must be 'centered' or 'raw_moments', "
                f"got {algorithm!r}."
            )
        zeros = jnp.zeros((), dtype=dtype)
        offset = jnp.asarray(unique_offset, dtype=dtype)
        return cls(
            running_mean=zeros,
            running_mean_sq=zeros,
            debiasing_term=offset,
            algorithm=normalized_algorithm,
        )


def _value_norm_running_stats(state: ValueNormState,
                              epsilon: float,
                              min_variance: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    denom = jnp.maximum(state.debiasing_term, epsilon)
    mean = state.running_mean / denom
    if state.algorithm == "centered":
        var = jnp.maximum(state.running_mean_sq / denom, min_variance)
    else:
        mean_sq = state.running_mean_sq / denom
        var = jnp.maximum(mean_sq - jnp.square(mean), min_variance)
    return mean, var


def _value_norm_normalize(state: ValueNormState,
                          values: jnp.ndarray,
                          epsilon: float,
                          min_variance: float) -> jnp.ndarray:
    values = values.astype(jnp.float32)
    mean, var = _value_norm_running_stats(state, epsilon, min_variance)
    return (values - mean) / jnp.sqrt(var)


def _value_norm_denormalize(state: ValueNormState,
                            values: jnp.ndarray,
                            epsilon: float,
                            min_variance: float) -> jnp.ndarray:
    values = values.astype(jnp.float32)
    mean, var = _value_norm_running_stats(state, epsilon, min_variance)
    return values * jnp.sqrt(var) + mean


def _value_norm_update(state: ValueNormState,
                       values: jnp.ndarray,
                       mask: jnp.ndarray,
                       beta: float,
                       per_element_update: bool) -> ValueNormState:
    values = values.astype(jnp.float32)
    mask = mask.astype(jnp.float32)
    mask_sum = jnp.sum(mask)

    def _do_update(_):
        safe = jnp.maximum(mask_sum, 1.0)
        batch_mean = jnp.sum(values * mask) / safe
        weight = jnp.power(beta, mask_sum) if per_element_update else beta
        debiasing_term = state.debiasing_term * weight + (1.0 - weight)
        running_mean = state.running_mean * weight + batch_mean * (1.0 - weight)
        if state.algorithm == "centered":
            centered = jnp.where(
                mask.astype(jnp.bool_),
                values - batch_mean,
                jnp.zeros_like(values),
            )
            batch_variance = jnp.sum(jnp.square(centered)) / safe
            old_denom = jnp.maximum(
                state.debiasing_term,
                jnp.asarray(1e-30, dtype=values.dtype),
            )
            old_mean = state.running_mean / old_denom
            old_weight = state.debiasing_term * weight
            batch_weight = 1.0 - weight
            new_denom = jnp.maximum(
                debiasing_term,
                jnp.asarray(1e-30, dtype=values.dtype),
            )
            new_mean = running_mean / new_denom
            running_mean_sq = (
                state.running_mean_sq * weight
                + old_weight * jnp.square(old_mean - new_mean)
                + batch_weight
                * (batch_variance + jnp.square(batch_mean - new_mean))
            )
        else:
            batch_sq_mean = jnp.sum(jnp.square(values) * mask) / safe
            running_mean_sq = (
                state.running_mean_sq * weight
                + batch_sq_mean * (1.0 - weight)
            )
        return ValueNormState(
            running_mean=running_mean,
            running_mean_sq=running_mean_sq,
            debiasing_term=debiasing_term,
            algorithm=state.algorithm,
        )

    return lax.cond(mask_sum > 0.0, _do_update, lambda _: state, operand=None)


def _global_norm(tree) -> jnp.ndarray:
    leaves = jax.tree_util.tree_leaves(tree)
    sq_sum = sum(jnp.sum(jnp.square(x)) for x in leaves if x is not None)
    return jnp.sqrt(sq_sum + 1e-16)


def compute_gae(rewards: jnp.ndarray,
                values: jnp.ndarray,
                value_last: jnp.ndarray,
                terminals: jnp.ndarray,
                life_ids: jnp.ndarray,
                life_id_last: jnp.ndarray,
                gamma: float,
                lam: float,
                terminate_dead: bool) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute GAE(λ) advantages and returns. Shapes: rewards/values/terminals [T,N]."""
    T = rewards.shape[0]
    v_tp1 = jnp.concatenate([values[1:], value_last[None, :]], axis=0)  # [T, N]
    base_not_done = 1.0 - terminals.astype(jnp.float32)
    if not terminate_dead:
        base_not_done = jnp.ones_like(base_not_done)
    life_ids = life_ids.astype(jnp.int32)
    life_id_tp1 = jnp.concatenate([life_ids[1:], life_id_last[None, :]], axis=0)
    continuity = jnp.equal(life_ids, life_id_tp1).astype(jnp.float32)
    not_done = base_not_done * continuity
    deltas = rewards + gamma * v_tp1 * not_done - values  # [T,N]

    def scan_fn(carry, t):
        gae_next = carry
        dt = deltas[T - 1 - t]
        nd = not_done[T - 1 - t]
        gae = dt + gamma * lam * nd * gae_next
        return (gae, gae)

    _, gae_rev = lax.scan(scan_fn, jnp.zeros_like(value_last, dtype=jnp.float32), jnp.arange(T))
    advantages = jnp.flip(gae_rev, axis=0)
    returns = advantages + values
    return advantages, returns


def compute_gae_batched(rewards: jnp.ndarray,
                        values: jnp.ndarray,
                        value_last: jnp.ndarray,
                        terminals: jnp.ndarray,
                        life_ids: jnp.ndarray,
                        life_id_last: jnp.ndarray,
                        gamma: float,
                        lam: float,
                        terminate_dead: bool) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Batched across envs (and any extra axes merged to feature dim)."""
    T, E, N = rewards.shape
    r = jnp.reshape(rewards, (T, E * N))
    v = jnp.reshape(values, (T, E * N))
    d = jnp.reshape(terminals, (T, E * N))
    vl = jnp.reshape(value_last, (E * N,))
    li = jnp.reshape(life_ids, (T, E * N))
    li_last = jnp.reshape(life_id_last, (E * N,))
    adv, ret = compute_gae(r, v, vl, d, li, li_last, gamma, lam, terminate_dead)  # [T, E*N]
    adv = jnp.reshape(adv, (T, E, N))
    ret = jnp.reshape(ret, (T, E, N))
    return adv, ret


def compute_gae_global(rewards: jnp.ndarray,
                       values: jnp.ndarray,
                       value_last: jnp.ndarray,
                       done_env: jnp.ndarray,
                       gamma: float,
                       lam: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """GAE for env-level rewards. Shapes: rewards/values [T,E], done_env [T,E]."""
    T = rewards.shape[0]
    rewards = rewards.astype(jnp.float32)
    values = values.astype(jnp.float32)
    value_last = value_last.astype(jnp.float32)
    not_done = 1.0 - done_env.astype(jnp.float32)
    v_tp1 = jnp.concatenate([values[1:], value_last[None, :]], axis=0)  # [T, E]
    deltas = rewards + gamma * not_done * v_tp1 - values  # [T, E]

    def scan_fn(carry, t):
        gae_next = carry
        dt = deltas[T - 1 - t]
        nd = not_done[T - 1 - t]
        gae = dt + gamma * lam * nd * gae_next
        return (gae, gae)

    _, gae_rev = lax.scan(scan_fn, jnp.zeros_like(value_last, dtype=jnp.float32), jnp.arange(T))
    advantages = jnp.flip(gae_rev, axis=0)
    returns = advantages + values
    return advantages, returns


def compute_fixed_horizon_global_returns(
    rewards: jnp.ndarray,
    done_env: jnp.ndarray,
    gamma: float,
) -> jnp.ndarray:
    """Discounted realized global return with no learned-value bootstrap."""
    rewards = rewards.astype(jnp.float32)
    done_env = done_env.astype(jnp.float32)

    def scan_fn(carry, inputs):
        reward_t, done_t = inputs
        return_t = reward_t + gamma * (1.0 - done_t) * carry
        return return_t, return_t

    _, returns_reversed = lax.scan(
        scan_fn,
        jnp.zeros_like(rewards[-1], dtype=jnp.float32),
        (jnp.flip(rewards, axis=0), jnp.flip(done_env, axis=0)),
    )
    return jnp.flip(returns_reversed, axis=0)


def _per_environment_value_diagnostics(
    predictions: jnp.ndarray,
    targets: jnp.ndarray,
    mask: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return per-environment masked MSE and explained variance."""
    predictions = predictions.astype(jnp.float32)
    targets = targets.astype(jnp.float32)
    mask = mask.astype(jnp.float32)
    count = jnp.sum(mask, axis=(0, 2))
    safe_count = jnp.maximum(count, 1.0)
    residual = targets - predictions
    mse = jnp.sum(mask * jnp.square(residual), axis=(0, 2)) / safe_count
    target_mean = (
        jnp.sum(mask * targets, axis=(0, 2)) / safe_count
    )[None, :, None]
    residual_mean = (
        jnp.sum(mask * residual, axis=(0, 2)) / safe_count
    )[None, :, None]
    target_var = (
        jnp.sum(mask * jnp.square(targets - target_mean), axis=(0, 2))
        / safe_count
    )
    residual_var = (
        jnp.sum(mask * jnp.square(residual - residual_mean), axis=(0, 2))
        / safe_count
    )
    explained_variance = jnp.where(
        (count > 0.0) & (target_var > 1e-8),
        1.0 - residual_var / jnp.maximum(target_var, 1e-8),
        0.0,
    )
    return jnp.where(count > 0.0, mse, 0.0), explained_variance


def compute_gae_individual(rewards: jnp.ndarray,
                           values: jnp.ndarray,
                           value_last: jnp.ndarray,
                           alive: jnp.ndarray,
                           alive_last: jnp.ndarray,
                           life_ids: jnp.ndarray,
                           life_id_last: jnp.ndarray,
                           done_env: jnp.ndarray,
                           gamma: float,
                           lam: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """GAE for per-slot rewards with termination on death/slot reuse and env end."""
    T = rewards.shape[0]
    rewards = rewards.astype(jnp.float32)
    values = values.astype(jnp.float32)
    value_last = value_last.astype(jnp.float32)
    alive = alive.astype(jnp.float32)
    alive_last = alive_last.astype(jnp.float32)
    life_ids = life_ids.astype(jnp.int32)
    life_id_last = life_id_last.astype(jnp.int32)
    done_env = done_env.astype(jnp.float32)

    v_tp1 = jnp.concatenate([values[1:], value_last[None, :]], axis=0)  # [T, E, N]
    alive_tp1 = jnp.concatenate([alive[1:], alive_last[None, :]], axis=0)
    life_id_tp1 = jnp.concatenate([life_ids[1:], life_id_last[None, :]], axis=0)
    continuity = jnp.equal(life_ids, life_id_tp1).astype(jnp.float32)
    survive = alive_tp1 * continuity
    not_done = survive * (1.0 - done_env[..., None])
    deltas = rewards + gamma * not_done * v_tp1 - values

    def scan_fn(carry, t):
        gae_next = carry
        dt = deltas[T - 1 - t]
        nd = not_done[T - 1 - t]
        gae = dt + gamma * lam * nd * gae_next
        return (gae, gae)

    _, gae_rev = lax.scan(scan_fn, jnp.zeros_like(value_last, dtype=jnp.float32), jnp.arange(T))
    advantages = jnp.flip(gae_rev, axis=0)
    returns = advantages + values
    return advantages, returns


def compute_life_safe_agent_gae(
    individual_rewards: jnp.ndarray,
    individual_values: jnp.ndarray,
    individual_value_last: jnp.ndarray,
    alive: jnp.ndarray,
    alive_last: jnp.ndarray,
    life_ids: jnp.ndarray,
    life_id_last: jnp.ndarray,
    global_rewards: jnp.ndarray,
    global_agent_values: jnp.ndarray,
    global_agent_value_last: jnp.ndarray,
    environment_values: jnp.ndarray,
    environment_value_last: jnp.ndarray,
    environment_advantages_raw: jnp.ndarray,
    done_env: jnp.ndarray,
    individual_gamma: float,
    global_gamma: float,
    lam: float,
) -> Tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    Mapping[str, jnp.ndarray],
]:
    """Compute individual and life-safe global GAE in one reverse scan.

    Living rows recurse through the successor agent-global value only while
    ``life_id`` is continuous.  Death, differentiation, and slot reuse route
    the old life into the environment critic's raw GAE lane.  The scan carries
    a compact pair of next-step GAE rows. Continuity is precomputed as a
    boolean mask rather than a shifted life-id history, and no historical-life
    axis or persistent shifted rollout buffer is created.
    """
    expected_slot_shape = individual_values.shape
    if individual_rewards.shape != expected_slot_shape:
        raise ValueError(
            "individual_rewards and individual_values must share [T,E,N] "
            f"shape; got {individual_rewards.shape} and {expected_slot_shape}."
        )
    for name, value in (
        ("alive", alive),
        ("life_ids", life_ids),
        ("global_agent_values", global_agent_values),
    ):
        if value.shape != expected_slot_shape:
            raise ValueError(
                f"{name} must have shape {expected_slot_shape}, got {value.shape}."
            )
    time_steps, env_count, slot_count = expected_slot_shape
    if individual_value_last.shape != (env_count, slot_count):
        raise ValueError(
            "individual_value_last must have shape [E,N]; got "
            f"{individual_value_last.shape}."
        )
    for name, value in (
        ("alive_last", alive_last),
        ("life_id_last", life_id_last),
        ("global_agent_value_last", global_agent_value_last),
    ):
        if value.shape != (env_count, slot_count):
            raise ValueError(
                f"{name} must have shape {(env_count, slot_count)}, got "
                f"{value.shape}."
            )
    for name, value in (
        ("global_rewards", global_rewards),
        ("environment_values", environment_values),
        ("environment_advantages_raw", environment_advantages_raw),
        ("done_env", done_env),
    ):
        if value.shape != (time_steps, env_count):
            raise ValueError(
                f"{name} must have shape {(time_steps, env_count)}, got "
                f"{value.shape}."
            )
    if environment_value_last.shape != (env_count,):
        raise ValueError(
            "environment_value_last must have shape [E]; got "
            f"{environment_value_last.shape}."
        )

    individual_rewards = individual_rewards.astype(jnp.float32)
    individual_values = individual_values.astype(jnp.float32)
    individual_value_last = individual_value_last.astype(jnp.float32)
    alive = alive.astype(jnp.bool_)
    alive_last = alive_last.astype(jnp.bool_)
    life_ids = life_ids.astype(jnp.int32)
    life_id_last = life_id_last.astype(jnp.int32)
    global_rewards = global_rewards.astype(jnp.float32)
    global_agent_values = global_agent_values.astype(jnp.float32)
    global_agent_value_last = global_agent_value_last.astype(jnp.float32)
    environment_values = environment_values.astype(jnp.float32)
    environment_value_last = environment_value_last.astype(jnp.float32)
    environment_advantages_raw = environment_advantages_raw.astype(jnp.float32)
    done_env = done_env.astype(jnp.bool_)
    gamma_i = jnp.asarray(individual_gamma, dtype=jnp.float32)
    gamma_g = jnp.asarray(global_gamma, dtype=jnp.float32)
    lambda_value = jnp.asarray(lam, dtype=jnp.float32)

    environment_continues = jnp.logical_not(done_env)
    alive_next = jnp.concatenate((alive[1:], alive_last[None, ...]), axis=0)
    life_id_matches = jnp.concatenate(
        (
            jnp.equal(life_ids[:-1], life_ids[1:]),
            jnp.equal(life_ids[-1], life_id_last)[None, ...],
        ),
        axis=0,
    )
    individual_not_done = (
        environment_continues[..., None] & alive_next & life_id_matches
    ).astype(jnp.float32)
    individual_value_next = jnp.concatenate(
        (individual_values[1:], individual_value_last[None, ...]), axis=0
    )
    individual_deltas = (
        individual_rewards
        + gamma_i * individual_not_done * individual_value_next
        - individual_values
    )

    same_life = alive & alive_next & life_id_matches
    global_live_value_next = jnp.concatenate(
        (global_agent_values[1:], global_agent_value_last[None, ...]), axis=0
    )
    environment_value_next = jnp.concatenate(
        (environment_values[1:], environment_value_last[None, ...]), axis=0
    )
    global_not_done = environment_continues[..., None].astype(jnp.float32)
    next_global_value = jnp.where(
        same_life,
        global_live_value_next,
        environment_value_next[..., None],
    )
    global_deltas = (
        global_rewards[..., None]
        + gamma_g * global_not_done * next_global_value
        - global_agent_values
    )
    environment_advantage_next = jnp.concatenate(
        (
            environment_advantages_raw[1:],
            jnp.zeros_like(environment_value_last)[None, ...],
        ),
        axis=0,
    )
    global_recursion_scale = gamma_g * lambda_value * global_not_done
    global_alive = alive.astype(jnp.float32)
    same_life_float = same_life.astype(jnp.float32)
    global_scan_base = global_alive * (
        global_deltas
        + global_recursion_scale
        * (1.0 - same_life_float)
        * environment_advantage_next[..., None]
    )
    # Retain the explicit alive factor even though same_life implies it.  This
    # form consistently fuses with the interleaved scan inputs on CPU; the
    # algebraically shorter expression regressed the 24-case estimator matrix.
    global_recursion_weight = (
        global_alive * global_not_done * same_life_float
    )
    scan_bases = jnp.stack((individual_deltas, global_scan_base), axis=-1)
    scan_weights = jnp.stack(
        (individual_not_done, global_recursion_weight), axis=-1
    )
    scan_discount = jnp.asarray(
        (gamma_i * lambda_value, gamma_g * lambda_value),
        dtype=jnp.float32,
    )

    def _scan_step(gae_next, inputs):
        base_t, weight_t = inputs
        gae = base_t + scan_discount * weight_t * gae_next
        return gae, gae

    _, gae_outputs = lax.scan(
        _scan_step,
        jnp.zeros((env_count, slot_count, 2), dtype=jnp.float32),
        (scan_bases, scan_weights),
        reverse=True,
    )
    individual_advantages = gae_outputs[..., 0]
    global_life_advantages = gae_outputs[..., 1]

    living_mask = alive & environment_continues[..., None]
    count_dtype = jnp.float32

    def _add_counts(left, right):
        return tuple(a + b for a, b in zip(left, right))

    living_count, same_count, reuse_count = lax.reduce(
        (
            living_mask.astype(count_dtype),
            (living_mask & same_life).astype(count_dtype),
            (
                living_mask
                & alive_next
                & jnp.logical_not(life_id_matches)
            ).astype(count_dtype),
        ),
        (
            jnp.asarray(0.0, dtype=count_dtype),
            jnp.asarray(0.0, dtype=count_dtype),
            jnp.asarray(0.0, dtype=count_dtype),
        ),
        _add_counts,
        dimensions=(0, 1, 2),
    )
    fallback_count = living_count - same_count
    safe_living_count = jnp.maximum(living_count, 1.0)
    safe_fallback_count = jnp.maximum(fallback_count, 1.0)
    diagnostics = {
        "global_living_continuation_count": living_count,
        "global_same_life_fraction": same_count / safe_living_count,
        "global_env_fallback_fraction": fallback_count / safe_living_count,
        "global_slot_reuse_fraction": reuse_count / safe_living_count,
        "global_slot_reuse_among_fallback_fraction": (
            reuse_count / safe_fallback_count
        ),
    }
    individual_returns = individual_advantages + individual_values
    # Dead rows are masked from every agent-global loss and actor statistic.
    # Leaving their frozen target equal to the rollout-old value gives a zero
    # residual without another full-tensor mask; living rows retain R=A+V.
    global_life_returns = global_life_advantages + global_agent_values
    individual_advantages = lax.stop_gradient(individual_advantages)
    individual_returns = lax.stop_gradient(individual_returns)
    global_life_advantages = lax.stop_gradient(global_life_advantages)
    global_life_returns = lax.stop_gradient(global_life_returns)
    diagnostics = jax.tree_util.tree_map(lax.stop_gradient, diagnostics)
    return (
        individual_advantages,
        individual_returns,
        global_life_advantages,
        global_life_returns,
        diagnostics,
    )


def _value_loss(values_pred: jnp.ndarray,
                values_old: jnp.ndarray,
                returns: jnp.ndarray,
                mask: jnp.ndarray,
                clip_eps: Optional[float]) -> jnp.ndarray:
    if clip_eps is None:
        v_loss = 0.5 * jnp.square(returns - values_pred)
        return jnp.sum(mask * v_loss) / (jnp.sum(mask) + 1e-8)
    
    v_pred_clipped = values_old + jnp.clip(values_pred - values_old, -clip_eps, clip_eps)
    v_loss1 = jnp.square(returns - values_pred)
    v_loss2 = jnp.square(returns - v_pred_clipped)
    v_loss = 0.5 * jnp.maximum(v_loss1, v_loss2)
    return jnp.sum(v_loss * mask) / (jnp.sum(mask) + 1e-8)


def _normalize_advantages_masked(
    advantages: jnp.ndarray,
    alive: jnp.ndarray,
    *,
    normalize: bool,
    mask_alive: bool,
) -> jnp.ndarray:
    advantages = advantages.astype(jnp.float32)
    if not normalize:
        return advantages
    mask = alive.astype(jnp.float32)
    if not mask_alive:
        mask = jnp.ones_like(mask)
    weight = jnp.sum(mask)
    mean = jnp.sum(advantages * mask) / (weight + 1e-8)
    var = jnp.sum(((advantages - mean) ** 2) * mask) / (weight + 1e-8)
    return (advantages - mean) / (jnp.sqrt(var) + 1e-8)


def _fuse_actor_advantages(
    adv_i: jnp.ndarray,
    adv_g: jnp.ndarray,
    alive: jnp.ndarray,
    wG: jnp.ndarray,
    *,
    normalize: bool,
    mask_alive: bool,
) -> jnp.ndarray:
    adv_i = adv_i.astype(jnp.float32)
    adv_g = adv_g.astype(jnp.float32)
    adv_g_bcast = (
        jnp.broadcast_to(adv_g[:, :, None], adv_i.shape)
        if adv_g.ndim == 2
        else jnp.broadcast_to(adv_g, adv_i.shape)
    )
    wG = jnp.asarray(wG, dtype=jnp.float32)
    adv_actor = (1.0 - wG) * adv_i + wG * adv_g_bcast
    return _normalize_advantages_masked(
        adv_actor,
        alive,
        normalize=normalize,
        mask_alive=mask_alive,
    )


def build_agent_conditioned_global_targets(
    global_returns: jnp.ndarray,
    global_values: jnp.ndarray,
    alive: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Broadcast env-global returns and form per-decision residuals.

    No temporal recursion follows a slot: the target depends only on the
    environment trajectory.  Dead rows are zeroed in the residual so their
    payload cannot affect diagnostics or actor inputs.
    """
    if global_returns.ndim != 2:
        raise ValueError(
            f"global_returns must have shape [T,E], got {global_returns.shape}."
        )
    if global_values.shape != alive.shape:
        raise ValueError(
            "global_values and alive must have matching [T,E,N] shapes; "
            f"got {global_values.shape} and {alive.shape}."
        )
    targets = jnp.broadcast_to(
        global_returns.astype(jnp.float32)[:, :, None],
        global_values.shape,
    )
    targets = lax.stop_gradient(targets)
    residuals = lax.stop_gradient(targets - global_values.astype(jnp.float32))
    residuals = jnp.where(alive.astype(jnp.bool_), residuals, jnp.zeros_like(residuals))
    return residuals, targets


def _ppo_policy_loss_from_advantage(
    ratio: jnp.ndarray,
    clipped_ratio: jnp.ndarray,
    advantage: jnp.ndarray,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    surr = jnp.minimum(ratio * advantage, clipped_ratio * advantage)
    return -jnp.sum(mask * surr) / (jnp.sum(mask) + 1e-8)


def _resolve_type_init_overrides(exp_cfg, type_names: Tuple[str, ...], base_dir: Optional[str]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]]]:
    params_by_type: Dict[str, Any] = {}
    source_meta: Dict[str, Dict[str, str]] = {}
    cache: Dict[str, Tuple[Mapping[str, Any], str]] = {}
    cfg_types = getattr(exp_cfg, "types", {}) or {}
    for t in type_names:
        cfg_t = cfg_types.get(t)
        if cfg_t is None:
            continue
        init_path = getattr(cfg_t, "init_params_path", None)
        if init_path is None:
            continue
        init_source_type = getattr(cfg_t, "init_params_type", None)
        params_by_type[t] = load_init_params_for_type(
            target_type=t,
            init_params_path=init_path,
            init_params_type=init_source_type,
            base_dir=base_dir,
            cache=cache,
        )
        source_meta[t] = {
            "path": str(init_path),
            "source_type": str(init_source_type or t),
        }
    return params_by_type, source_meta


def _coerce_and_validate_init_params(expected: Any, loaded: Any, *, type_name: str, source_desc: str) -> Any:
    expected_flat = traverse_util.flatten_dict(unfreeze(expected), keep_empty_nodes=False)
    loaded_flat = traverse_util.flatten_dict(unfreeze(loaded), keep_empty_nodes=False)

    expected_keys = set(expected_flat.keys())
    loaded_keys = set(loaded_flat.keys())
    missing = sorted(expected_keys - loaded_keys)
    extra = sorted(loaded_keys - expected_keys)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing={missing[:5]}")
        if extra:
            parts.append(f"extra={extra[:5]}")
        detail = ", ".join(parts)
        raise ValueError(
            f"Loaded init params for type '{type_name}' from {source_desc} are structurally incompatible with "
            f"the current policy architecture ({detail})."
        )

    coerced_flat = {}
    for key in sorted(expected_flat.keys()):
        expected_arr = jnp.asarray(expected_flat[key])
        loaded_arr = jnp.asarray(loaded_flat[key])
        if expected_arr.shape != loaded_arr.shape:
            raise ValueError(
                f"Loaded init params for type '{type_name}' from {source_desc} have shape mismatch at leaf {key}: "
                f"expected {expected_arr.shape}, got {loaded_arr.shape}"
            )
        coerced_flat[key] = jnp.asarray(loaded_arr, dtype=expected_arr.dtype)

    return freeze(traverse_util.unflatten_dict(coerced_flat))


def _is_critic_param_leaf(path: Tuple[Any, ...]) -> bool:
    return bool(path) and path[0] in {"value_fn", "global_value_fn"}


def _coerce_and_merge_frozen_init_params(expected: Any, loaded: Any, *, type_name: str, source_desc: str) -> Any:
    """Copy actor-compatible leaves for frozen policies and tolerate critic drift.

    Frozen untrainable policies still execute the policy module's value head in the
    current sampler, but the value is not used for PPO updates.  This lets old
    actor weights survive environment changes that only affect population-feature
    input width for the value function. Compatible value_fn leaves are still
    copied so exact frozen-policy loads preserve the original full tree.
    """
    expected_flat = traverse_util.flatten_dict(unfreeze(expected), keep_empty_nodes=False)
    loaded_flat = traverse_util.flatten_dict(unfreeze(loaded), keep_empty_nodes=False)

    expected_actor_keys = {key for key in expected_flat if not _is_critic_param_leaf(key)}
    loaded_actor_keys = {key for key in loaded_flat if not _is_critic_param_leaf(key)}
    missing = sorted(expected_actor_keys - loaded_actor_keys)
    extra = sorted(loaded_actor_keys - expected_actor_keys)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing_actor={missing[:5]}")
        if extra:
            parts.append(f"extra_actor={extra[:5]}")
        detail = ", ".join(parts)
        raise ValueError(
            f"Loaded frozen init params for type '{type_name}' from {source_desc} are actor-incompatible "
            f"with the current policy architecture ({detail}). Frozen partial loading only ignores "
            "value_fn/global_value_fn critic drift."
        )

    coerced_flat = {}
    for key in sorted(expected_flat.keys()):
        expected_arr = jnp.asarray(expected_flat[key])
        if _is_critic_param_leaf(key):
            loaded_value = loaded_flat.get(key)
            if loaded_value is not None:
                loaded_arr = jnp.asarray(loaded_value)
                if expected_arr.shape == loaded_arr.shape:
                    coerced_flat[key] = jnp.asarray(loaded_arr, dtype=expected_arr.dtype)
                    continue
            coerced_flat[key] = expected_arr
            continue

        loaded_arr = jnp.asarray(loaded_flat[key])
        if expected_arr.shape != loaded_arr.shape:
            raise ValueError(
                f"Loaded frozen init params for type '{type_name}' from {source_desc} have actor shape "
                f"mismatch at leaf {key}: expected {expected_arr.shape}, got {loaded_arr.shape}. "
                "Frozen partial loading only ignores value_fn/global_value_fn critic drift."
            )
        coerced_flat[key] = jnp.asarray(loaded_arr, dtype=expected_arr.dtype)

    return freeze(traverse_util.unflatten_dict(coerced_flat))



# --------------------------------------------------------------------------------------
# Parameter labelling for optax multi-transform
# --------------------------------------------------------------------------------------

def _actor_critic_param_labels(params: Any) -> Tuple[Any, bool, bool]:
    """Give both critic heads independent optimizer and clipping groups."""
    is_frozen = isinstance(params, FrozenDict)
    params_dict = unfreeze(params)
    flat = traverse_util.flatten_dict(params_dict, keep_empty_nodes=False)
    labels_flat = {}
    has_individual_critic = False
    has_global_agent_critic = False
    for path in flat:
        if path and path[0] == "value_fn":
            label = "critic_individual"
            has_individual_critic = True
        elif path and path[0] == "global_value_fn":
            label = "critic_global_agent"
            has_global_agent_critic = True
        else:
            label = "actor"
        labels_flat[path] = label
    labels_dict = traverse_util.unflatten_dict(labels_flat)
    if is_frozen:
        labels_dict = freeze(labels_dict)
    return labels_dict, has_individual_critic, has_global_agent_critic


# --------------------------------------------------------------------------------------
# TrainState wrapper (per-type)
# --------------------------------------------------------------------------------------

@struct.dataclass
class TypeTrainState(FlaxTrainState):
    # Optional per-type learning-rate schedule (not a pytree node)
    lr_schedule: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = struct.field(pytree_node=False, default=None)
    value_entropy_method: Optional[Callable[..., Any]] = struct.field(pytree_node=False, default=None)
    value_norm_state: ValueNormState = struct.field(default_factory=ValueNormState.create)
    global_value_norm_state: Optional[ValueNormState] = None


@struct.dataclass
class GlobalTrainState(FlaxTrainState):
    lr_schedule: Optional[Callable[[jnp.ndarray], jnp.ndarray]] = struct.field(pytree_node=False, default=None)
    value_norm_state: ValueNormState = struct.field(default_factory=ValueNormState.create)


def _apply_optimizer_step(
    state: FlaxTrainState,
    *,
    grads: Any,
    learning_rate: jnp.ndarray,
) -> FlaxTrainState:
    """Apply clipped Adam updates at an outer-PPO-clocked learning rate."""

    updates, new_opt_state = state.tx.update(grads, state.opt_state, state.params)
    learning_rate = jnp.asarray(learning_rate, dtype=jnp.float32)
    updates = jax.tree_util.tree_map(
        lambda update: -learning_rate.astype(update.dtype) * update,
        updates,
    )
    new_params = optax.apply_updates(state.params, updates)
    return state.replace(
        step=state.step + 1,
        params=new_params,
        opt_state=new_opt_state,
    )


class _TensorBoardLogger:
    """Minimal TensorBoard logger that writes scalar summaries."""

    def __init__(self, log_dir: Path):
        self._writer = None
        self._event_pb = None
        self._summary_pb = None
        self._log_dir = log_dir
        try:
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
            from tensorboard.compat.proto import event_pb2, summary_pb2
        except Exception as exc:  # pragma: no cover - import path issues
            warnings.warn(f"TensorBoard logging disabled: {exc}", stacklevel=2)
            return

        log_dir.mkdir(parents=True, exist_ok=True)
        self._event_pb = event_pb2
        self._summary_pb = summary_pb2
        self._writer = EventFileWriter(str(log_dir))

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        if self._writer is None:
            return

        values = []
        for tag, value in scalars.items():
            if not np.isfinite(value):
                continue
            values.append(self._summary_pb.Summary.Value(tag=tag, simple_value=float(value)))

        if not values:
            return

        event = self._event_pb.Event(
            wall_time=time.time(),
            step=int(step),
            summary=self._summary_pb.Summary(value=values),
        )
        self._writer.add_event(event)

    def flush(self) -> None:
        if self._writer is not None:
            self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class _WandbLogger:
    """Thin wrapper around wandb logging with graceful degradation."""

    def __init__(
        self,
        *,
        project: Optional[str],
        entity: Optional[str],
        run_name: Optional[str],
        notes: Optional[str],
        tags: Optional[Tuple[str, ...]],
        mode: Optional[str],
        config: Optional[Dict[str, Any]],
        seed: Optional[int] = None,
        sync_tensorboard: bool,
        tensorboard_log_dir: Optional[Path],
    ):
        self._wandb = None
        self._run = None
        self._run_dir: Optional[str] = None
        try:
            import wandb  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            warnings.warn(f"W&B logging disabled: {exc}", stacklevel=2)
            return

        init_kwargs: Dict[str, Any] = {}
        if project:
            init_kwargs["project"] = project
        if entity:
            init_kwargs["entity"] = entity
        if run_name:
            init_kwargs["name"] = run_name
        if notes:
            init_kwargs["notes"] = notes
        resolved_tags: List[str] = []
        if tags:
            resolved_tags.extend([str(t) for t in tags if t is not None])
        if seed is not None:
            seed_tag = f"seed={int(seed)}"
            if seed_tag not in resolved_tags:
                resolved_tags.append(seed_tag)
        if resolved_tags:
            init_kwargs["tags"] = resolved_tags
        if mode:
            init_kwargs["mode"] = mode
        if config:
            init_config: Dict[str, Any] = dict(config)
        else:
            init_config = {}
        if seed is not None:
            run_cfg = init_config.get("run")
            if run_cfg is None or isinstance(run_cfg, dict):
                run_cfg = dict(run_cfg) if isinstance(run_cfg, dict) else {}
                run_cfg.setdefault("seed", int(seed))
                init_config["run"] = run_cfg
            else:
                init_config.setdefault("run_seed", int(seed))
        if init_config:
            init_kwargs["config"] = init_config
        sync_tb = bool(sync_tensorboard and tensorboard_log_dir is not None)
        if sync_tb:
            assert tensorboard_log_dir is not None  # mypy guard
            try:
                wandb.tensorboard.patch(root_logdir=str(tensorboard_log_dir))
            except Exception as exc:  # pragma: no cover - optional feature
                warnings.warn(f"W&B TensorBoard sync disabled: {exc}", stacklevel=2)
                sync_tb = False

        if sync_tb:
            init_kwargs["sync_tensorboard"] = True

        try:
            self._run = wandb.init(**init_kwargs)
            self._wandb = wandb
            self._prefix_to_step: Dict[str, str] = {}
            self._defined_metrics: Set[str] = set()
            self._defined_step_metrics: Set[str] = set()
            run_dir = getattr(self._run, "dir", None)
            if not run_dir:
                settings = getattr(self._run, "settings", None)
                if settings is not None:
                    run_dir = getattr(settings, "files_dir", None) or getattr(settings, "run_dir", None)
            if run_dir:
                try:
                    self._run_dir = str(Path(run_dir))
                except TypeError:
                    self._run_dir = str(run_dir)
        except Exception as exc:  # pragma: no cover - runtime init failure
            warnings.warn(f"W&B logging disabled: {exc}", stacklevel=2)
            self._run = None
            self._wandb = None
            self._prefix_to_step = {}
            self._defined_metrics = set()
            self._defined_step_metrics = set()
            self._run_dir = None

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        if self._wandb is None:
            return
        filtered = {k: float(v) for k, v in scalars.items() if np.isfinite(v)}
        if not filtered:
            return
        self._wandb.log(filtered, step=int(step))

    def ensure_step_metric(self, prefix: str, step_key: str) -> None:
        if self._run is None:
            return
        previous = self._prefix_to_step.get(prefix)
        if previous == step_key:
            return
        if previous is not None and previous != step_key:
            warnings.warn(
                f"W&B metric prefix '{prefix}' already registered with step '{previous}', skipping remap to '{step_key}'.",
                stacklevel=2,
            )
            return
        if step_key not in self._defined_step_metrics:
            try:
                self._run.define_metric(step_key, summary="last")
            except Exception as exc:  # pragma: no cover - optional feature
                warnings.warn(f"W&B step metric definition failed for '{step_key}': {exc}", stacklevel=2)
            finally:
                self._defined_step_metrics.add(step_key)
        self._prefix_to_step[prefix] = step_key

    def ensure_series_metrics(self, prefix: str, step_key: str, metric_names: Iterable[str]) -> None:
        if self._run is None:
            return
        self.ensure_step_metric(prefix, step_key)
        for name in metric_names:
            if name == step_key or name == "global_step":
                continue
            if prefix and not name.startswith(prefix):
                continue
            if name in self._defined_metrics:
                continue
            try:
                self._run.define_metric(name, step_metric=step_key)
            except Exception as exc:  # pragma: no cover - optional feature
                warnings.warn(f"W&B metric definition failed for '{name}': {exc}", stacklevel=2)
            finally:
                self._defined_metrics.add(name)

    def close(self) -> None:
        if self._run is not None:
            try:
                self._run.finish()
            finally:
                self._run = None
                self._wandb = None

    @property
    def run_dir(self) -> Optional[str]:
        return self._run_dir


class _StreamingMetricLogger:
    """Buffers per-step scalars and forwards to configured loggers (thread-safe)."""

    def __init__(
        self,
        *,
        tb_logger: Optional[_TensorBoardLogger],
        wandb_logger: Optional[_WandbLogger],
        type_names: Tuple[str, ...],
        flush_interval: int,
        initial_step: int = 0,
    ):
        self._tb_logger = tb_logger
        self._wandb_logger = wandb_logger
        self._type_names = type_names
        self._flush_interval = max(1, int(flush_interval) if flush_interval else 1)
        self._lock = threading.Lock()
        self._pending: Dict[int, List[Tuple[int, Dict[str, float]]]] = defaultdict(list)
        self._step_offsets: Dict[int, int] = defaultdict(int)
        self._default_seed_key = -1
        if initial_step:
            self._step_offsets[self._default_seed_key] = int(initial_step)

    def on_step(self, seed_label: Optional[int], step: int, metrics_by_type: Dict[str, Any]) -> None:
        scalars = self._format_scalars(metrics_by_type)
        if not scalars:
            return

        seed_key = self._default_seed_key if seed_label is None else int(seed_label)
        to_flush: Optional[List[Tuple[int, Dict[str, float]]]] = None
        with self._lock:
            bucket = self._pending[seed_key]
            bucket.append((step, scalars))
            if len(bucket) >= self._flush_interval:
                to_flush = list(bucket)
                bucket.clear()
        if to_flush:
            self._emit(seed_key, to_flush)

    def _format_scalars(self, metrics_by_type: Dict[str, Any]) -> Dict[str, float]:
        scalars: Dict[str, float] = {}
        for metric_name, values in metrics_by_type.items():
            arr = np.asarray(values)
            if arr.ndim != 1:
                continue
            count_types = min(arr.shape[0], len(self._type_names))
            for idx in range(count_types):
                val = arr[idx]
                if np.isfinite(val):
                    scalars[f"{metric_name}/{self._type_names[idx]}"] = float(val)
            finite = arr[np.isfinite(arr)]
            if finite.size:
                scalars[f"{metric_name}/mean"] = float(finite.mean())
        return scalars

    def flush(self) -> None:
        with self._lock:
            pending_copy = {
                seed_key: list(items)
                for seed_key, items in self._pending.items()
                if items
            }
            for bucket in self._pending.values():
                bucket.clear()
        for seed_key, items in pending_copy.items():
            self._emit(seed_key, items)

    def close(self) -> None:
        self.flush()

    def set_step_offset(self, offset: int, seed_label: Optional[int] = None) -> None:
        seed_key = self._default_seed_key if seed_label is None else int(seed_label)
        with self._lock:
            self._step_offsets[seed_key] = int(offset)

    def _emit(self, seed_key: int, items: List[Tuple[int, Dict[str, float]]]) -> None:
        if not items:
            return
        items.sort(key=lambda x: x[0])
        offset = self._step_offsets.get(seed_key, 0)
        for step, scalars in items:
            eff_step = int(step + offset)
            scalars = dict(scalars)
            scalars.setdefault("global_step", float(eff_step))
            if self._wandb_logger is not None:
                self._wandb_logger.ensure_series_metrics("", "global_step", tuple(scalars.keys()))
            if self._tb_logger is not None:
                self._tb_logger.log_scalars(eff_step, scalars)
            if self._wandb_logger is not None:
                self._wandb_logger.log_scalars(eff_step, scalars)
        if self._tb_logger is not None:
            self._tb_logger.flush()


def _should_log_direct_wandb_metrics(
    wandb_logger: Optional[_WandbLogger],
    tb_logger: Optional[_TensorBoardLogger],
    *,
    sync_tensorboard: bool,
) -> bool:
    """Avoid duplicate W&B metric streams when TensorBoard sync is active."""
    return wandb_logger is not None and not (bool(sync_tensorboard) and tb_logger is not None)


def _log_training_metrics(
    metrics_time_env: Dict[str, Any],
    type_names: Tuple[str, ...],
    *,
    tb_logger: Optional[_TensorBoardLogger],
    wandb_logger: Optional[_WandbLogger],
    step_offset: int = 0,
) -> None:
    """Emit per-step scalar metrics to configured loggers (mean over envs)."""
    if tb_logger is None and wandb_logger is None:
        return

    # Host-side copy (dict[str, np.ndarray] with shape [steps, envs, n_types])
    metrics_host = jax.device_get(metrics_time_env)
    if not metrics_host:
        return

    sample = next(iter(metrics_host.values()))
    if sample.size == 0:
        return

    num_steps = sample.shape[0]
    for step_idx in range(num_steps):
        scalars: Dict[str, float] = {}
        for metric_name, values in metrics_host.items():
            if values.ndim == 3:
                row = np.mean(values, axis=1)[step_idx]
            elif values.ndim == 2:
                row = values[step_idx]
            else:
                continue
            for type_idx, tname in enumerate(type_names):
                if type_idx >= row.shape[0]:
                    continue
                val = row[type_idx]
                if np.isfinite(val):
                    scalars[f"{metric_name}/{tname}"] = float(val)
            finite = row[np.isfinite(row)]
            if finite.size:
                scalars[f"{metric_name}/mean"] = float(finite.mean())

        global_step = step_offset + step_idx + 1
        if tb_logger is not None and scalars:
            tb_logger.log_scalars(global_step, scalars)
        if wandb_logger is not None and scalars:
            wandb_logger.log_scalars(global_step, scalars)

    if tb_logger is not None:
        tb_logger.flush()

# Runner state carries per-type train states, batched env state, cached observations, rng key, and global critic state
RunnerState = Tuple[Dict[str, TypeTrainState], Any, Any, jax.Array, GlobalTrainState, jnp.ndarray]


@dataclass
class MAPPOCompiledRunner:
    """Reusable compiled runner produced by `build_runner`.

    `run_steps` executes training updates on a provided runner state without
    re-instantiating or recompiling the underlying jitted functions. Callers can
    chain multiple invocations to measure warmed-step performance.
    """

    run_steps: Callable[[RunnerState, int], Tuple[RunnerState, Dict[str, jnp.ndarray], Dict[str, Any]]]
    initial_state: RunnerState
    trainer_metadata: Mapping[str, Any]
    collect_diagnostic_rollout: Callable[
        [RunnerState], Tuple[Dict[str, TypeBuffers], GlobalBuffers]
    ]

    def checkpoint_state(self, state: RunnerState) -> Dict[str, Any]:
        """Save update-boundary state, retaining the legacy optimizer layout.

        Each update resets the environment, so only the optimizer states, RNG
        and update count are needed to reproduce the next update.
        """
        payload = {name: serialization.to_state_dict(ts) for name, ts in state[0].items()}
        payload["__global__"] = serialization.to_state_dict(state[4])
        payload["__runner__"] = {"rng_key": state[3], "update_count": state[5]}
        return payload

    def restore_state(
        self, payload: Mapping[str, Any], *, updates_completed: Optional[int] = None,
    ) -> RunnerState:
        """Restore optimizer state, including legacy checkpoints without RNG."""
        states, env_state, observations, key, global_state, count = self.initial_state
        expected = set(states) | {"__global__"}
        if set(payload) - {"__runner__"} != expected:
            raise ValueError("MAPPO checkpoint has incompatible type/global optimizer states")
        states = {
            name: serialization.from_state_dict(ts, payload[name])
            for name, ts in states.items()
        }
        global_state = serialization.from_state_dict(global_state, payload["__global__"])
        continuation = payload.get("__runner__")
        if continuation is None:
            if updates_completed is None:
                raise ValueError("Legacy MAPPO checkpoint requires updates_completed")
            warnings.warn(
                "Legacy MAPPO checkpoint has no RNG state; optimizer and update "
                "counts are restored, but stochastic continuation is not exact.",
                stacklevel=2,
            )
            count = jnp.asarray(updates_completed, dtype=jnp.int32)
        else:
            key = jnp.asarray(continuation["rng_key"])
            count = jnp.asarray(continuation["update_count"], dtype=jnp.int32)
        return states, env_state, observations, key, global_state, count


# --------------------------------------------------------------------------------------
# Trainer (env-batched: always keep [E] axis, even when E=1)
# --------------------------------------------------------------------------------------

def build_runner(env, exp_cfg, steps: int = 256, config: Optional[MAPPOConfig] = None,
                 rng_key: Optional[jax.Array] = None,
                 log_callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None,
                 log_seed: Optional[jax.Array] = None) -> MAPPOCompiledRunner:
    """Construct a reusable MAPPO runner for repeated warmed executions."""
    # ---------- Config ----------
    if config is None:
        config = MAPPOConfig()
    global_credit_mode = validate_mappo_config(config, exp_cfg)
    agent_global_critic_input_profile = (
        _resolved_agent_global_critic_input_profile(config)
    )
    individual_critic_input_profile = (
        _resolved_individual_critic_input_profile(config)
    )
    global_return_gamma = _resolved_global_return_gamma(config)
    use_agent_global_credit = global_credit_mode in AGENT_GLOBAL_CREDIT_MODES
    use_agent_life_gae = global_credit_mode == "agent_life_gae"
    use_compact_agent_global_critic = (
        use_agent_global_credit
        and agent_global_critic_input_profile == "compact_state"
    )
    use_compact_individual_critic = (
        individual_critic_input_profile == "compact_state"
    )
    use_any_compact_agent_critic = (
        use_compact_agent_global_critic or use_compact_individual_critic
    )
    use_compact_bootstrap_critic = (
        use_compact_individual_critic
        or (use_agent_life_gae and use_compact_agent_global_critic)
    )

    # Optional persistent XLA cache (helps across program runs with identical shapes)
    # Persistent cache disabled (removed to avoid static attribute issues across JAX versions)
    # if desired, re-enable with version-specific guards outside static analysis.

    if rng_key is None:
        seed = int(config.seed) if config.seed is not None else 0
        key = jax.random.PRNGKey(seed)
    else:
        key = rng_key
    log_seed_array: Optional[jax.Array] = None
    if log_seed is not None:
        log_seed_array = jnp.asarray(log_seed, dtype=jnp.int32)
    # Logging inside `lax.scan` uses a host callback which synchronizes the device.
    # Throttle callbacks to the same cadence as the metric buffer flush interval.
    log_every = int(getattr(config, "log_flush_interval", 1) or 1)
    if log_every < 1:
        log_every = 1

    horizon = int(config.horizon if config.horizon is not None else 128)
    (
        policy_compute_name,
        dtype_in,
        policy_dot_name,
        policy_dot_precision,
    ) = _resolve_policy_precision(config)
    dtype_calc = jnp.float32  # always compute losses/GAE in fp32
    use_two_stream = bool(getattr(config, "use_two_stream_rewards", False))
    actor_advantage_mode = getattr(config, "actor_advantage_mode", "split_loss")
    if actor_advantage_mode not in ("split_loss", "fused"):
        raise ValueError(
            f"Unsupported MAPPO actor_advantage_mode={actor_advantage_mode!r}; "
            "expected 'split_loss' or 'fused'."
        )
    use_fused_actor_advantages = use_two_stream and actor_advantage_mode == "fused"
    normalize_adv_i = (
        config.normalize_advantages_individual
        if config.normalize_advantages_individual is not None
        else config.normalize_advantages
    )
    normalize_adv_g = (
        config.normalize_advantages_global
        if config.normalize_advantages_global is not None
        else config.normalize_advantages
    )
    value_clip_eps_ind = (
        config.value_clip_eps_individual
        if config.value_clip_eps_individual is not None
        else config.value_clip_eps
    )
    value_clip_eps_g = (
        config.value_clip_eps_global
        if config.value_clip_eps_global is not None
        else config.value_clip_eps
    )
    c_I = config.c_I if config.c_I is not None else config.value_coef
    c_G = config.c_G if config.c_G is not None else config.value_coef
    wG_base = jnp.asarray(config.wG, dtype=dtype_calc)

    wg_schedule_cfg = config.wG_schedule or {}
    wg_schedule_enabled = bool(wg_schedule_cfg.get("enabled", False))
    if wg_schedule_enabled:
        scheduled_scalar(
            wG_base,
            wg_schedule_cfg,
            jnp.asarray(0, dtype=jnp.int32),
            schedule_name="wG_schedule",
        )

    def _has_global_reward_terms(cfg: Any) -> bool:
        rewards_cfg = getattr(cfg, "rewards", None)
        terms = getattr(rewards_cfg, "terms", None)
        if not isinstance(terms, dict) or not terms:
            return False
        for term in terms.values():
            scope = getattr(term, "scope", None)
            if scope is None and isinstance(term, dict):
                scope = term.get("scope")
            if scope == "global":
                return True
        return False

    def _split_reward_terms(cfg_terms: Dict[str, Any]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
        individual_terms: List[str] = []
        global_terms: List[str] = []
        for name in sorted(cfg_terms.keys()):
            scope = term_scope(cfg_terms[name])
            if scope == "global":
                global_terms.append(name)
            else:
                individual_terms.append(name)
        return tuple(individual_terms), tuple(global_terms)

    def _sanitize_metric_name(name: str) -> str:
        sanitized = re.sub(r"[^0-9a-zA-Z]+", "_", str(name))
        sanitized = sanitized.strip("_")
        return sanitized if sanitized else "term"

    def _dedupe_metric_names(names: Iterable[str]) -> Tuple[str, ...]:
        seen: Dict[str, int] = {}
        out: List[str] = []
        for name in names:
            if name not in seen:
                seen[name] = 1
                out.append(name)
                continue
            seen[name] += 1
            out.append(f"{name}_{seen[name]}")
        return tuple(out)

    rewards_cfg = getattr(exp_cfg, "rewards", None)
    cfg_terms = getattr(rewards_cfg, "terms", None)
    cfg_terms = cfg_terms if isinstance(cfg_terms, dict) else {}
    term_names_individual, term_names_global = _split_reward_terms(cfg_terms)
    sanitized_individual = _dedupe_metric_names(_sanitize_metric_name(n) for n in term_names_individual)
    sanitized_global = _dedupe_metric_names(_sanitize_metric_name(n) for n in term_names_global)
    term_metric_names = tuple(f"reward_term/{name}" for name in sanitized_individual)
    global_term_metric_names = tuple(f"global_reward_term/{name}" for name in sanitized_global)

    if use_two_stream:
        has_global_reward_fn = hasattr(env, "_compute_global_reward") or hasattr(env, "_compute_reward_streams")
        has_global_reward_terms = _has_global_reward_terms(exp_cfg)
        wg_max = 0.0
        try:
            if wg_schedule_enabled:
                wg_start_f = float(wg_schedule_cfg.get("start", 0.0))
                wg_end_f = float(wg_schedule_cfg.get("end", 0.0))
                wg_max = max(wg_start_f, wg_end_f)
            else:
                wg_max = float(config.wG)
        except (TypeError, ValueError):
            wg_max = 0.0
        if wg_max > 0.0 and (not has_global_reward_fn or not has_global_reward_terms):
            missing = []
            if not has_global_reward_terms:
                missing.append("reward terms with scope='global'")
            if not has_global_reward_fn:
                missing.append("env global reward hook")
            missing_str = " and ".join(missing) if missing else "global reward setup"
            warnings.warn(
                "MAPPO two-stream is enabled with wG>0, but the experiment is missing "
                f"{missing_str}; the global stream will be zero and actor gradients will be scaled by (1-wG). "
                "Add `scope: global` to the desired reward terms (and implement a global reward hook on the env), "
                "or set wG=0 / disable two-stream.",
                stacklevel=2,
            )

    def _wg_at(step_idx: jnp.ndarray) -> jnp.ndarray:
        if not use_two_stream:
            return jnp.asarray(0.0, dtype=dtype_calc)
        if not wg_schedule_enabled:
            return jnp.clip(wG_base, 0.0, 1.0)
        w = scheduled_scalar(
            wG_base,
            wg_schedule_cfg,
            step_idx,
            schedule_name="wG_schedule",
        )
        return jnp.clip(w, 0.0, 1.0)
    E = int(getattr(config, "num_envs", 1) or 1)

    types_all = tuple(env.types)
    init_override_params, init_source_meta = _resolve_type_init_overrides(
        exp_cfg,
        types_all,
        config.init_params_base_dir,
    )
    trainable_types = tuple(t for t in types_all if env.type_static[t].trainable)
    if len(trainable_types) == 0:
        raise ValueError("No trainable agent types configured (trainable=True).")
    frozen_policy_types = tuple(
        t for t in types_all if (not env.type_static[t].trainable) and (t in init_override_params)
    )
    policy_action_types = tuple(trainable_types) + tuple(frozen_policy_types)
    types = trainable_types
    n_types = len(types)
    n_policy_action_types = len(policy_action_types)
    type_index_by_name = {t: idx for idx, t in enumerate(types)}
    type_action_dims = {
        t: int(sum(env.type_static[t].action_dims.values()))
        for t in types_all
    }
    agent_critic_feature_specs: Dict[str, AgentCriticFeatureSpec] = {}
    agent_critic_feature_packers: Dict[str, Callable[[Any], jnp.ndarray]] = {}
    if use_any_compact_agent_critic:
        if not hasattr(env, "enable_agent_critic_contact_geometry"):
            raise ValueError(
                "compact_state requires an environment adapter that exposes "
                "enable_agent_critic_contact_geometry()."
            )
        env.enable_agent_critic_contact_geometry(trainable_types)
        for type_name in trainable_types:
            spec = build_agent_critic_feature_spec(env, type_name)
            agent_critic_feature_specs[type_name] = spec
            agent_critic_feature_packers[type_name] = (
                build_agent_critic_feature_packer(env, spec, dtype_in)
            )

    episode_reward_fn = config.episode_reward_fn
    if episode_reward_fn is not None:
        episode_reward_fn = jax.tree_util.Partial(episode_reward_fn)

    # ---------- Build policies & per-type TrainStates ----------
    policy_ctor = config.policy_ctor or build_policy_ctor(
        kind="generic",
        params={
            "compute_dtype": policy_compute_name,
            "dot_precision": policy_dot_name,
        },
    )
    policy_apply_fns: Dict[str, Callable[..., Any]] = {}
    apply_fns: Dict[str, Callable[..., Any]] = {}
    frozen_policy_params: Dict[str, Any] = {}
    states: Dict[str, TypeTrainState] = {}
    t_sizes: Dict[str, Tuple[int, int, int, int]] = {}  # N, obs_dim, K, R
    lr_optimizer_updates_per_ppo_update: Dict[str, int] = {}
    generic_policy_types: List[str] = []
    generic_static_score_masks: Dict[str, Optional[jnp.ndarray]] = {}
    policy_rollout_methods: Dict[str, Optional[Callable[..., Any]]] = {}
    agent_global_hidden_by_type: Dict[str, Tuple[int, ...]] = {}
    individual_hidden_by_type: Dict[str, Tuple[int, ...]] = {}

    for t in policy_action_types:
        ts = env.type_static[t]
        pol = policy_ctor(env, t)
        if isinstance(pol, BioPolicy) and pol.move_dim and getattr(ts, "so2_layout", None):
            raise ValueError(f"Type '{t}' uses SO(2) steering, which requires GenericPolicy")
        if isinstance(pol, GenericPolicy):
            if ts.trainable:
                individual_hidden_by_type[t] = tuple(
                    int(width) for width in pol.value_hidden
                )
            global_value_hidden = None
            if use_agent_global_credit and ts.trainable:
                configured_hidden = config.agent_global_critic_hidden
                global_value_hidden = tuple(
                    pol.value_hidden
                    if configured_hidden is None
                    else configured_hidden
                )
                agent_global_hidden_by_type[t] = tuple(
                    int(width) for width in global_value_hidden
                )
            pol = pol.clone(
                steering_layout=getattr(ts, "so2_layout", None) if pol.move_dim else None,
                compute_dtype=policy_compute_name,
                dot_precision=policy_dot_name,
                global_value_hidden=global_value_hidden,
            )
        elif (
            use_agent_global_credit or use_compact_individual_critic
        ) and ts.trainable:
            if use_agent_global_credit:
                raise ValueError(
                    f"global_credit_mode={global_credit_mode!r} requires every "
                    f"trainable policy to be GenericPolicy; type '{t}' "
                    f"constructed {type(pol).__name__}."
                )
            raise ValueError(
                "individual_critic_input_profile='compact_state' requires every "
                f"trainable policy to be GenericPolicy; type '{t}' constructed "
                f"{type(pol).__name__}."
            )
        if ts.has_policy_mutation and not isinstance(pol, GenericPolicy):
            raise ValueError(
                f"Type '{t}' enables perturbations.mutations.policy_mutation, "
                f"but policy kind '{type(pol).__name__}' is not supported. Use GenericPolicy."
            )
        if ts.has_policy_mutation and isinstance(pol, GenericPolicy) and len(tuple(pol.policy_hidden)) == 0:
            raise ValueError(
                f"Type '{t}' enables perturbations.mutations.policy_mutation, "
                "but GenericPolicy.policy_hidden is empty."
            )
        N, obs_dim, K, R = ts.N, len(ts.obs_spec), ts.tf_dim, ts.R
        if ts.trainable:
            t_sizes[t] = (N, obs_dim, K, R)

        # shape dummies (single env; policy is batch-agnostic)
        obs0 = jnp.zeros((N, obs_dim), dtype=dtype_in)
        tf0 = jnp.zeros((N, K), dtype=dtype_in)
        rec0 = jnp.zeros((N, R), dtype=dtype_in)
        critic_extras0 = (
            jnp.zeros(
                (N, agent_critic_feature_specs[t].width),
                dtype=dtype_in,
            )
            if use_any_compact_agent_critic and ts.trainable
            else None
        )
        time_to_go0 = (
            jnp.ones((N, 1), dtype=dtype_in)
            if use_any_compact_agent_critic and ts.trainable
            else None
        )
        critic_alive0 = (
            jnp.ones((N,), dtype=jnp.bool_)
            if use_any_compact_agent_critic and ts.trainable
            else None
        )
        key, k_t = jax.random.split(key)
        # population vector dummy (global, shared per agent)
        pop_dummy = jnp.zeros((env.population_feature_dim,), dtype=dtype_in) if hasattr(env, 'population_feature_dim') else None
        if ts.has_policy_mutation:
            policy_mutation0 = PolicyMutationState(
                active=jnp.zeros((N,), dtype=jnp.bool_),
                seed=jnp.zeros((N,), dtype=jnp.int32),
                scale=jnp.zeros((N,), dtype=dtype_in),
            )
        else:
            policy_mutation0 = None
        init_method = (
            type(pol).mappo_sample
            if (
                (use_agent_global_credit or use_compact_individual_critic)
                and ts.trainable
            )
            else None
        )
        if pop_dummy is not None:
            init_kwargs = dict(
                population_vec=pop_dummy,
                policy_mutation=policy_mutation0,
                rng=k_t,
            )
            if init_method is not None:
                init_kwargs["method"] = init_method
            if critic_extras0 is not None:
                init_kwargs["critic_extras"] = critic_extras0
                init_kwargs["time_to_go"] = time_to_go0
                init_kwargs["critic_alive"] = critic_alive0
                init_kwargs["individual_critic_compact"] = (
                    use_compact_individual_critic
                )
                init_kwargs["global_critic_compact"] = (
                    use_compact_agent_global_critic
                )
            variables = pol.init(k_t, obs0, tf0, rec0, **init_kwargs)
        else:
            init_kwargs = dict(
                policy_mutation=policy_mutation0,
                rng=k_t,
            )
            if init_method is not None:
                init_kwargs["method"] = init_method
            if critic_extras0 is not None:
                init_kwargs["critic_extras"] = critic_extras0
                init_kwargs["time_to_go"] = time_to_go0
                init_kwargs["critic_alive"] = critic_alive0
                init_kwargs["individual_critic_compact"] = (
                    use_compact_individual_critic
                )
                init_kwargs["global_critic_compact"] = (
                    use_compact_agent_global_critic
                )
            variables = pol.init(k_t, obs0, tf0, rec0, **init_kwargs)
        params_t = variables["params"]
        if t in init_override_params:
            source_info = init_source_meta[t]
            source_desc = (
                f"path='{source_info['path']}', source_type='{source_info['source_type']}'"
            )
            if ts.trainable:
                params_t = _coerce_and_validate_init_params(
                    params_t,
                    init_override_params[t],
                    type_name=t,
                    source_desc=source_desc,
                )
            else:
                params_t = _coerce_and_merge_frozen_init_params(
                    params_t,
                    init_override_params[t],
                    type_name=t,
                    source_desc=source_desc,
                )
        policy_apply_fns[t] = pol.apply
        policy_rollout_methods[t] = init_method
        if not ts.trainable:
            frozen_policy_params[t] = params_t
            continue

        apply_fns[t] = pol.apply
        if isinstance(pol, GenericPolicy):
            generic_policy_types.append(t)
            static_score_mask = build_static_action_score_mask(ts)
            generic_static_score_masks[t] = (
                None
                if bool(np.all(np.asarray(static_score_mask)))
                else static_score_mask
            )

        # Represent PPO-update schedule progress in planned optimizer slots.
        # Applied-step counts may lag after KL stops, so they are never used
        # as the schedule clock.
        B = horizon * N * E  # env-batched
        num_mb = max(1, B // int(config.minibatch_size))
        optimizer_updates_per_ppo_update = int(config.epochs) * int(num_mb)
        lr_optimizer_updates_per_ppo_update[t] = optimizer_updates_per_ppo_update
        transition_steps = int(steps) * int(config.epochs) * int(num_mb)
        lr_schedule_cfg_t = _schedule_steps_as_optimizer_updates(
            config.learning_rate_schedule,
            optimizer_updates_per_ppo_update=optimizer_updates_per_ppo_update,
            schedule_name="learning_rate_schedule",
        )
        lr_sched_t, _ = _build_scalar_schedule(
            base_value=float(config.learning_rate),
            schedule_cfg=lr_schedule_cfg_t,
            default_enabled=True,
            default_kind="linear",
            default_start=float(config.learning_rate),
            default_end=float(config.learning_rate) / 10.0,
            default_steps=transition_steps if transition_steps > 0 else 1,
            schedule_name="learning_rate_schedule",
        )
        (
            param_labels,
            has_individual_critic,
            has_global_agent_critic,
        ) = _actor_critic_param_labels(params_t)
        actor_tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.scale_by_adam(),
        )
        critic_individual_tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.scale_by_adam(),
        )
        critic_global_agent_tx = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm),
            optax.scale_by_adam(),
        )
        tx_map = {'actor': actor_tx}
        if has_individual_critic:
            tx_map['critic_individual'] = critic_individual_tx
        if has_global_agent_critic:
            tx_map['critic_global_agent'] = critic_global_agent_tx
        tx_t = optax.multi_transform(tx_map, param_labels)
        type_index = type_index_by_name[t]
        states[t] = TypeTrainState.create(
            apply_fn=pol.apply,
            params=params_t,
            tx=tx_t,
            lr_schedule=lr_sched_t,
            value_entropy_method=(
                type(pol).mappo_value_entropy_and_log_prob
                if use_agent_global_credit or use_compact_individual_critic
                else type(pol).value_entropy_and_log_prob
            ),
            value_norm_state=ValueNormState.create(
                dtype=dtype_calc,
                unique_offset=float(type_index) * 1e-8,
                algorithm=config.value_norm_algorithm,
            ),
            global_value_norm_state=(
                ValueNormState.create(
                    dtype=dtype_calc,
                    unique_offset=float(n_types + type_index + 2) * 1e-8,
                    algorithm=config.value_norm_algorithm,
                )
                if use_agent_global_credit
                else None
            ),
        )

    generic_policy_types = tuple(generic_policy_types)
    generic_policy_type_set = frozenset(generic_policy_types)
    generic_dynamic_lifecycle_types = tuple(
        t
        for t in generic_policy_types
        if (
            int(env.type_static[t].action_dims.get("p_birth", 0)) > 0
            or (
                int(env.type_static[t].action_dims.get("p_differentiate", 0)) > 0
                and not bool(env.type_static[t].static_differentiate_mask)
            )
            or (
                int(env.type_static[t].action_dims.get("p_die", 0)) > 0
                and (
                    float(env.type_static[t].min_death_time) > 0.0
                    or bool(env.type_static[t].has_lifecycle_mutation)
                )
            )
        )
    )
    generic_dynamic_lifecycle_type_set = frozenset(generic_dynamic_lifecycle_types)
    generic_default_lifecycle_score_bits = {
        t: (
            LIFECYCLE_DEATH_BIT
            if (
                int(env.type_static[t].action_dims.get("p_die", 0)) > 0
                and float(env.type_static[t].min_death_time) <= 0.0
                and not bool(env.type_static[t].has_lifecycle_mutation)
            )
            else 0
        )
        for t in generic_policy_types
    }

    # ---------- Env wrappers (always E-batched) ----------
    def _reset_one(k):
        _, s = env.reset(k)
        return s

    keys_env = jax.random.split(jax.random.split(key)[0], E)
    reset_batched = jax.jit(jax.vmap(_reset_one))
    env_state_E = reset_batched(keys_env)  # [E] pytree

    rollout_ops = build_rollout_ops(
        env,
        all_types=types_all,
        sampled_types=policy_action_types,
        lifecycle_score_types=generic_dynamic_lifecycle_types,
        agent_critic_feature_packers=agent_critic_feature_packers,
    )
    observe_pack_batched = rollout_ops.observe_pack_batched
    population_pack_with_field_means_batched = rollout_ops.population_pack_with_field_means_batched
    reward_packs_batched = jax.jit(
        jax.vmap(
            lambda s, schedule_step_idx: env._compute_reward_packs(
                s,
                schedule_step_idx=schedule_step_idx,
            ),
            in_axes=(0, None),
        )
    )
    reward_stream_packs_batched = None
    if use_two_stream:
        reward_stream_packs_batched = jax.jit(
            jax.vmap(
                lambda s, schedule_step_idx: env._compute_reward_stream_packs(
                    s,
                    schedule_step_idx=schedule_step_idx,
                ),
                in_axes=(0, None),
            )
        )

    # ---------- Global critic ----------
    if population_pack_with_field_means_batched is not None:
        pop_vec0, _ = population_pack_with_field_means_batched(env_state_E)
    else:
        pop_vec0 = jnp.zeros((E, 1), dtype=dtype_in)
    pop_dummy = pop_vec0[0:1].astype(dtype_in)
    global_value_net = policy_blocks.ValueFn(
        hidden=config.global_critic_hidden,
        compute_dtype=dtype_in,
        dot_precision=policy_dot_precision,
    )
    key, k_g = jax.random.split(key)
    global_vars = global_value_net.init(k_g, pop_dummy)
    global_params = global_vars["params"]
    global_apply = global_value_net.apply
    B_g = horizon * E
    num_mb_g = max(1, B_g // int(config.minibatch_size))
    optimizer_updates_per_ppo_update_g = int(config.epochs) * int(num_mb_g)
    transition_steps_g = int(steps) * int(config.epochs) * int(num_mb_g)
    lr_schedule_cfg_g = _schedule_steps_as_optimizer_updates(
        config.learning_rate_schedule,
        optimizer_updates_per_ppo_update=optimizer_updates_per_ppo_update_g,
        schedule_name="learning_rate_schedule",
    )
    lr_sched_g, _ = _build_scalar_schedule(
        base_value=float(config.learning_rate),
        schedule_cfg=lr_schedule_cfg_g,
        default_enabled=True,
        default_kind="linear",
        default_start=float(config.learning_rate),
        default_end=float(config.learning_rate) / 10.0,
        default_steps=transition_steps_g if transition_steps_g > 0 else 1,
        schedule_name="learning_rate_schedule",
    )
    global_tx = optax.chain(
        optax.clip_by_global_norm(config.max_grad_norm),
        optax.scale_by_adam(),
    )
    global_state = GlobalTrainState.create(
        apply_fn=global_apply,
        params=global_params,
        tx=global_tx,
        lr_schedule=lr_sched_g,
        value_norm_state=ValueNormState.create(
            dtype=dtype_calc,
            unique_offset=float(n_types + 1) * 1e-8,
            algorithm=config.value_norm_algorithm,
        ),
    )

    # Per-type getters (pre-jitted vmaps to avoid rebuilding lambdas)
    get_alive = {}
    get_life_id = {}
    for t in types:
        get_alive[t] = jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].alive))
        get_life_id[t] = jax.jit(jax.vmap(lambda s, _t=t: s.pops[_t].life_id))

    # Per-type actor (vmapped over env axis E), pre-jitted
    actor_vmapped = {}
    for t in policy_action_types:
        actor_vmapped[t] = build_batched_policy_sampler(
            policy_apply_fns[t],
            use_policy_mutation=bool(env.type_static[t].has_policy_mutation),
            deterministic_birth_death=config.deterministic_birth_death,
            use_action_scoring=t in generic_policy_type_set,
            action_score_mask=generic_static_score_masks.get(t),
            actor_critic_method=policy_rollout_methods[t],
            use_agent_critic_compact_input=(
                use_any_compact_agent_critic and t in trainable_types
            ),
            use_individual_critic_compact_input=(
                use_compact_individual_critic and t in trainable_types
            ),
            use_agent_global_critic_compact_input=(
                use_compact_agent_global_critic and t in trainable_types
            ),
            include_agent_global_value=(
                use_agent_global_credit and t in trainable_types
            ),
        )

    bootstrap_critic_vmapped = {}
    if use_agent_life_gae or use_compact_individual_critic:
        for t in types:
            bootstrap_critic_vmapped[t] = build_batched_mappo_critic(
                policy_apply_fns[t],
                GenericPolicy.mappo_critic_values,
                use_policy_mutation=bool(env.type_static[t].has_policy_mutation),
                use_agent_critic_compact_input=(
                    use_compact_bootstrap_critic
                ),
                use_individual_critic_compact_input=(
                    use_compact_individual_critic
                ),
                use_agent_global_critic_compact_input=(
                    use_compact_agent_global_critic
                ),
            )

    # Global term gatherer: dict term -> [E] -> [E, G]
    if not use_two_stream or len(term_names_global) == 0:
        def gather_global_term_rewards(
            _term_dict_b,
            *,
            _E=E,
            _G=len(term_names_global),
            _dtype=dtype_calc,
        ):
            return jnp.zeros((_E, _G), dtype=_dtype)
    else:
        def gather_global_term_rewards(term_dict_b, *, _term_names=term_names_global):
            return jnp.stack([term_dict_b[name] for name in _term_names], axis=1)
    gather_global_term_rewards = jax.jit(gather_global_term_rewards)

    # Episode reward hooks receive dense trajectories and may replace their observations.
    replay_specs = {}
    if episode_reward_fn is None:
        for t in types:
            layout = getattr(env.type_static[t], "so2_layout", None)
            dtype = rollout_ops.observation_dtype(t, dtype_in)
            if layout and layout.saves_replay_bytes(dtype):
                replay_specs[t] = (layout, dtype)

    # ---------- Rollout collector (jit) ----------
    def _run_rollout(rng, env_state_E, params_by_t, global_params, train_step_idx, *, diagnostic=False):
        """Collect one horizon of experience; return next env state and per-type traj buffers.

        Change: params_by_t is now loop-invariant and captured from the enclosing scope
                inside the scan body, so it is NOT part of the scan carry.
        """
        def _collect_step(carry, step_idx):
            key_in, env_s, reset_key = carry
            # loop-invariant handle to params (not carried)
            p_by_t = params_by_t
            p_g = global_params

            # Sample from the dense observations in either storage mode.
            obs_pack, replay_sources = None, {}
            if replay_specs and not diagnostic:
                obs_pack, replay_sources = jax.vmap(
                    lambda s: env._observe_pack_with_sources(s, replay_types=tuple(replay_specs))
                )(env_s)
            rollout_step = execute_batched_policy_step(
                env_s,
                ops=rollout_ops,
                obs_pack=obs_pack,
                types_all=types_all,
                sampled_types=policy_action_types,
                action_dims=type_action_dims,
                samplers=actor_vmapped,
                params_by_type=p_by_t,
                keys_by_type={t: jax.random.split(k, E) for t, k in zip(policy_action_types, jax.random.split(key_in, n_policy_action_types + 1)[1:])},
                dtype=dtype_in,
                action_scoring_types=generic_policy_types,
                lifecycle_score_types=generic_dynamic_lifecycle_types,
                default_lifecycle_score_bits=generic_default_lifecycle_score_bits,
                agent_critic_time_to_go=(
                    (
                        jnp.asarray(horizon, dtype=dtype_calc)
                        - step_idx.astype(dtype_calc)
                    )
                    / jnp.asarray(horizon, dtype=dtype_calc)
                    if use_any_compact_agent_critic
                    else None
                ),
            )
            obs_pack = rollout_step["obs_pack"]  # {t: [E, N, obs_dim]}
            alive_now_all = rollout_step["alive_now_all"]  # {t: [E, N]}
            life_id_now = {t: get_life_id[t](env_s).astype(jnp.int32) for t in types}  # {t: [E, N]}
            pop_vec_env = rollout_step["pop_vec_env"]
            field_means_env = rollout_step["field_means_env"]

            keys_types = jax.random.split(key_in, n_policy_action_types + 1)
            key_next = keys_types[0]

            step_buf = {}
            alive_any_env = jnp.zeros((E,), dtype=jnp.bool_)
            for t_all in types_all:
                alive_any_env = jnp.logical_or(alive_any_env, jnp.any(alive_now_all[t_all], axis=1))
            if use_two_stream:
                v_g = global_apply({'params': p_g}, pop_vec_env.astype(dtype_in)).astype(dtype_calc)
            else:
                v_g = jnp.zeros((E,), dtype=dtype_calc)

            actions_pack_E = rollout_step["actions_pack"]
            env_state2_E = rollout_step["next_state"]
            for t in types:
                sampled_t = rollout_step["sampled"][t]
                step_buf[t] = dict(
                    obs=replay_sources.get(t, sampled_t["obs"]),
                    tf=sampled_t["tf"],
                    rec=sampled_t["rec"],
                    pop=pop_vec_env.astype(dtype_in),
                    policy_mutation=sampled_t["policy_mutation"],
                    actions=sampled_t["actions"],
                    logp=sampled_t["logp"].astype(dtype_calc),
                    entropy=sampled_t["entropy"].astype(dtype_calc),
                    values=sampled_t["values"].astype(dtype_calc),
                    alive=sampled_t["alive"].astype(jnp.bool_),
                    alive_count=jnp.sum(sampled_t["alive"].astype(dtype_calc), axis=1),
                    life_id=life_id_now[t],
                    post_pos=(env_state2_E.pops[t].pos if hasattr(env_state2_E, "pops") else None),
                )
                if use_agent_global_credit:
                    step_buf[t]["global_values"] = sampled_t[
                        "global_values"
                    ].astype(dtype_calc)
                if use_any_compact_agent_critic:
                    step_buf[t]["critic_extras"] = sampled_t[
                        "critic_extras"
                    ].astype(dtype_in)
                if t in generic_dynamic_lifecycle_type_set:
                    step_buf[t]["lifecycle_score_bits"] = sampled_t[
                        "lifecycle_score_bits"
                    ].astype(jnp.uint8)

            # Rewards and next-alive
            if use_two_stream:
                rewards_pack, reward_terms_pack, rewards_global, global_term_rewards_b = (
                    reward_stream_packs_batched(env_state2_E, train_step_idx)
                )
                rewards_global = rewards_global.astype(dtype_calc)
            else:
                rewards_pack, reward_terms_pack = reward_packs_batched(
                    env_state2_E,
                    train_step_idx,
                )
                rewards_global = jnp.zeros((E,), dtype=dtype_calc)
                global_term_rewards_b = {}
            global_term_rewards_pack = gather_global_term_rewards(global_term_rewards_b)    # [E, G]
            alive_next_all = {t: rollout_ops.get_alive_all[t](env_state2_E) for t in types_all}       # {t: [E, N]}
            alive_next = {t: alive_next_all[t] for t in types}

            # Finalize per-type step buffers
            alive_any_next_env = jnp.zeros((E,), dtype=jnp.bool_)
            for t_all in types_all:
                alive_any_next_env = jnp.logical_or(alive_any_next_env, jnp.any(alive_next_all[t_all], axis=1))
            for t in types:
                step_buf[t]["rewards"] = rewards_pack[t].astype(dtype_calc)  # [E, N]
                step_buf[t]["reward_terms"] = reward_terms_pack[t].astype(dtype_calc)  # [E, N, R]
                step_buf[t]["alive_count"] = jnp.sum(alive_next[t].astype(dtype_calc), axis=1)

            is_last_step = step_idx == jnp.asarray(horizon - 1, dtype=step_idx.dtype)
            done_env = jnp.broadcast_to(is_last_step, alive_any_next_env.shape)
            global_step_buf = dict(
                pop=pop_vec_env.astype(dtype_in),
                field_means=field_means_env.astype(jnp.float32),
                values=v_g.astype(dtype_calc),
                rewards=rewards_global.astype(dtype_calc),
                reward_terms=global_term_rewards_pack.astype(dtype_calc),
                done_env=done_env.astype(jnp.bool_),
                alive_any=alive_any_env.astype(jnp.bool_),
            )

            for t in types:
                # Fixed-horizon episodes: mark terminal at the last rollout step.
                terminal_env = jnp.broadcast_to(done_env[:, None], step_buf[t]["alive"].shape)
                step_buf[t]["terminals"] = jnp.logical_and(step_buf[t]["alive"], terminal_env)

            reset_key_out = reset_key

            # Note: carry no longer includes params
            return (key_next, env_state2_E, reset_key_out), (step_buf, global_step_buf)

        # Scan over horizon with carry: (rng, env_state_E, reset_key)
        rollout_key, reset_key0 = jax.random.split(rng)
        (carry_out, (steps_buf, steps_buf_g)) = lax.scan(
            _collect_step, (rollout_key, env_state_E, reset_key0), jnp.arange(horizon), length=horizon
        )
        key_out, state_T_E, _ = carry_out

        # Bootstrap values at T
        traj_by_t: Dict[str, TypeBuffers] = {}
        obs_T_pack = observe_pack_batched(state_T_E)  # {t: [E, N, obs_dim]}
        # compute population vector at bootstrap time once
        if population_pack_with_field_means_batched is not None:
            pop_vec_T_env, field_means_T_env = population_pack_with_field_means_batched(state_T_E)
            pop_vec_T_env = pop_vec_T_env.astype(dtype_in)
            field_means_T_env = field_means_T_env.astype(jnp.float32)
        else:
            pop_vec_T_env = jnp.zeros((E, 1), dtype=dtype_in)
            field_means_T_env = jnp.zeros((E, 0), dtype=jnp.float32)
        for t in types:
            use_policy_mutation = bool(env.type_static[t].has_policy_mutation)
            O_T = obs_T_pack[t].astype(rollout_ops.observation_dtype(t, dtype_in))
            tf_T = rollout_ops.get_tf[t](state_T_E).astype(dtype_in)
            rec_T = rollout_ops.get_rec[t](state_T_E).astype(dtype_in)
            policy_mutation_T = rollout_ops.get_policy_mutation[t](state_T_E)
            policy_mutation_T = policy_mutation_T.replace(
                active=policy_mutation_T.active.astype(jnp.bool_),
                seed=policy_mutation_T.seed.astype(jnp.int32),
                scale=policy_mutation_T.scale.astype(dtype_in),
            )
            if population_pack_with_field_means_batched is not None:
                # Broadcast instead of repeat to avoid allocation
                pop_vec_T_exp = jnp.broadcast_to(pop_vec_T_env[:, None, :], (pop_vec_T_env.shape[0], O_T.shape[1], pop_vec_T_env.shape[-1]))
            else:
                pop_vec_T_exp = jnp.zeros((O_T.shape[0], O_T.shape[1], 0), dtype=O_T.dtype)
            global_v_T = None
            alive_last = get_alive[t](state_T_E)
            life_id_last = get_life_id[t](state_T_E).astype(jnp.int32)
            if use_agent_life_gae or use_compact_individual_critic:
                if use_compact_bootstrap_critic:
                    critic_extras_T = rollout_ops.get_agent_critic_extras[t](
                        state_T_E
                    ).astype(dtype_in)
                    critic_extras_T = jnp.where(
                        alive_last[..., None],
                        critic_extras_T,
                        jnp.zeros_like(critic_extras_T),
                    )
                    time_to_go_T = jnp.zeros(
                        alive_last.shape + (1,),
                        dtype=dtype_in,
                    )
                    v_T, evaluated_global_v_T = bootstrap_critic_vmapped[t](
                        params_by_t[t],
                        O_T,
                        tf_T,
                        rec_T,
                        pop_vec_T_exp,
                        policy_mutation_T,
                        critic_extras_T,
                        time_to_go_T,
                        alive_last,
                    )
                else:
                    v_T, evaluated_global_v_T = bootstrap_critic_vmapped[t](
                        params_by_t[t],
                        O_T,
                        tf_T,
                        rec_T,
                        pop_vec_T_exp,
                        policy_mutation_T,
                    )
                v_T = v_T.astype(dtype_calc)
                if use_agent_life_gae:
                    global_v_T = evaluated_global_v_T.astype(dtype_calc)
            else:
                # Preserve the historical bootstrap path byte-for-byte for the
                # legacy individual-critic profile. Compact individual critics
                # and agent_life_gae use the actor-free evaluator above.
                k_dummy = jax.random.split(jax.random.PRNGKey(0), E)

                def _fwd_v(params, o, tf1, rc, pv, policy_mutation, k):
                    if use_policy_mutation:
                        _, v, _ = apply_fns[t](
                            {'params': params},
                            o,
                            tf1,
                            rc,
                            population_vec=pv,
                            policy_mutation=policy_mutation,
                            rng=k,
                        )
                    else:
                        _, v, _ = apply_fns[t](
                            {'params': params},
                            o,
                            tf1,
                            rc,
                            population_vec=pv,
                            rng=k,
                        )
                    return v

                v_T = jax.vmap(
                    _fwd_v,
                    in_axes=(None, 0, 0, 0, 0, 0, 0),
                )(
                    params_by_t[t],
                    O_T,
                    tf_T,
                    rec_T,
                    pop_vec_T_exp,
                    policy_mutation_T,
                    k_dummy,
                ).astype(dtype_calc)
            traj_by_t[t] = TypeBuffers(
                obs=steps_buf[t]["obs"],
                tf=steps_buf[t]["tf"],
                rec=steps_buf[t]["rec"],
                pop=steps_buf[t]["pop"],
                policy_mutation=steps_buf[t]["policy_mutation"],
                actions=steps_buf[t]["actions"],
                logp=steps_buf[t]["logp"],
                entropy=steps_buf[t]["entropy"],
                lifecycle_score_bits=(
                    steps_buf[t]["lifecycle_score_bits"]
                    if t in generic_dynamic_lifecycle_type_set
                    else None
                ),
                values=steps_buf[t]["values"],
                global_values=(
                    steps_buf[t]["global_values"]
                    if use_agent_global_credit
                    else None
                ),
                critic_extras=(
                    steps_buf[t]["critic_extras"]
                    if use_any_compact_agent_critic
                    else None
                ),
                global_value_last=global_v_T,
                rewards=steps_buf[t]["rewards"],
                reward_terms=steps_buf[t]["reward_terms"],
                alive=steps_buf[t]["alive"],
                alive_count=steps_buf[t]["alive_count"],
                terminals=steps_buf[t]["terminals"],
                life_id=steps_buf[t]["life_id"],
                value_last=v_T,
                alive_last=alive_last,
                life_id_last=life_id_last,
                post_pos=steps_buf[t]["post_pos"],
            )
        if use_two_stream:
            v_g_T = global_apply({'params': global_params}, pop_vec_T_env.astype(dtype_in)).astype(dtype_calc)
        else:
            v_g_T = jnp.zeros((E,), dtype=dtype_calc)
        traj_global = GlobalBuffers(
            pop=steps_buf_g["pop"].astype(dtype_in),
            field_means=steps_buf_g["field_means"].astype(jnp.float32),
            values=steps_buf_g["values"].astype(dtype_calc),
            rewards=steps_buf_g["rewards"].astype(dtype_calc),
            reward_terms=steps_buf_g["reward_terms"].astype(dtype_calc),
            done_env=steps_buf_g["done_env"].astype(jnp.bool_),
            alive_any=steps_buf_g["alive_any"].astype(jnp.bool_),
            value_last=v_g_T,
            field_means_last=field_means_T_env,
        )
        return (key_out, state_T_E), traj_by_t, traj_global

    # Donate env state buffers during rollout if requested
    _run_rollout_jit = jax.jit(
        _run_rollout,
        donate_argnums=(1,) if config.donate_env_state else (),
    )

    # ---------- Per-type update (jit) ----------

    def _compute_returns_adv(tbuf: TypeBuffers,
                             values_for_adv: jnp.ndarray,
                             value_last_for_adv: jnp.ndarray,
                             done_env: jnp.ndarray,
                             normalize_advantage: bool):
        if use_two_stream:
            adv, ret = compute_gae_individual(
                tbuf.rewards.astype(dtype_calc),
                values_for_adv,
                value_last_for_adv,
                tbuf.alive,
                tbuf.alive_last,
                tbuf.life_id,
                tbuf.life_id_last,
                done_env,
                config.gamma,
                config.lam,
            )
        else:
            adv, ret = compute_gae_batched(
                tbuf.rewards.astype(dtype_calc),
                values_for_adv,
                value_last_for_adv,
                tbuf.terminals,
                tbuf.life_id,
                tbuf.life_id_last,
                config.gamma,
                config.lam,
                config.terminate_dead,
            )
        if normalize_advantage:
            adv = _normalize_advantages_masked(
                adv,
                tbuf.alive,
                normalize=True,
                mask_alive=config.mask_alive,
            )
        return adv.astype(dtype_calc), ret.astype(dtype_calc)

    def _flatten(tbuf: TypeBuffers, obs_dtype):
        T, E_local, N = tbuf.values.shape
        B = T * E_local * N

        def flat(x):  # x has shape [T, E, N, ...] or [T, E, N]
            return jnp.reshape(x, (B,) + x.shape[3:]) if x.ndim >= 3 else jnp.reshape(x, (B,))

        batch = dict(
            obs=flat(tbuf.obs).astype(obs_dtype),
            tf=flat(tbuf.tf).astype(dtype_in),
            rec=flat(tbuf.rec).astype(dtype_in),
            policy_mutation=PolicyMutationState(
                active=flat(tbuf.policy_mutation.active).astype(jnp.bool_),
                seed=flat(tbuf.policy_mutation.seed).astype(jnp.int32),
                scale=flat(tbuf.policy_mutation.scale).astype(dtype_in),
            ),
            actions=flat(tbuf.actions),
            logp_old=flat(tbuf.logp).astype(dtype_calc),
            values_old=flat(tbuf.values).astype(dtype_calc),
            mask=flat(tbuf.alive.astype(jnp.float32)),
        )
        if use_agent_global_credit:
            if tbuf.global_values is None:
                raise ValueError(
                    "Agent-global MAPPO rollout is missing global_values."
                )
            batch["global_values_old"] = flat(tbuf.global_values).astype(dtype_calc)
        if use_any_compact_agent_critic:
            if tbuf.critic_extras is None:
                raise ValueError(
                    "Compact MAPPO critic rollout is missing critic_extras."
                )
            batch["critic_extras"] = flat(tbuf.critic_extras).astype(dtype_in)
        shared_pop = jnp.reshape(
            tbuf.pop,
            (T * E_local, tbuf.pop.shape[-1]),
        ).astype(dtype_in)
        return batch, shared_pop, (T, E_local, N, B)

    def make_update_one_type(tname: str):
        target_kl = config.target_kl
        use_policy_mutation = bool(env.type_static[tname].has_policy_mutation)
        use_generic_action_scoring = tname in generic_policy_type_set
        action_score_mask = generic_static_score_masks.get(tname)
        default_lifecycle_score_bits = int(
            generic_default_lifecycle_score_bits.get(tname, 0)
        )

        def _update_one_type(
            state_t: TypeTrainState,
            traj_t: TypeBuffers,
            adv_g: jnp.ndarray,
            returns_g: jnp.ndarray,
            mc_returns_g: jnp.ndarray,
            global_rewards: jnp.ndarray,
            environment_values: jnp.ndarray,
            environment_value_last: jnp.ndarray,
            done_env: jnp.ndarray,
            wG: jnp.ndarray,
            rng,
            entropy_coef,
            ppo_update_index: jnp.ndarray,
        ):
            # Compute returns & advantages
            eps_vn = config.value_norm_epsilon
            min_var_vn = config.value_norm_min_variance
            use_value_norm = config.use_value_normalization
            values_for_adv = traj_t.values.astype(dtype_calc)
            value_last_for_adv = traj_t.value_last.astype(dtype_calc)
            life_metric_zeros = {
                "global_living_continuation_count": jnp.asarray(
                    0.0, dtype=dtype_calc
                ),
                "global_same_life_fraction": jnp.asarray(0.0, dtype=dtype_calc),
                "global_env_fallback_fraction": jnp.asarray(
                    0.0, dtype=dtype_calc
                ),
                "global_slot_reuse_fraction": jnp.asarray(
                    0.0, dtype=dtype_calc
                ),
                "global_slot_reuse_among_fallback_fraction": jnp.asarray(
                    0.0, dtype=dtype_calc
                ),
            }
            life_metrics = life_metric_zeros
            adv_g_life_raw = jnp.zeros_like(values_for_adv, dtype=dtype_calc)
            returns_g_life = jnp.zeros_like(values_for_adv, dtype=dtype_calc)
            if use_agent_life_gae:
                if traj_t.global_values is None or traj_t.global_value_last is None:
                    raise ValueError(
                        "Life-safe MAPPO rollout is missing agent-global values or "
                        "its bootstrap value."
                    )
                (
                    adv_i_raw,
                    ret,
                    adv_g_life_raw,
                    returns_g_life,
                    life_metrics,
                ) = compute_life_safe_agent_gae(
                    traj_t.rewards,
                    values_for_adv,
                    value_last_for_adv,
                    traj_t.alive,
                    traj_t.alive_last,
                    traj_t.life_id,
                    traj_t.life_id_last,
                    global_rewards,
                    traj_t.global_values,
                    traj_t.global_value_last,
                    environment_values,
                    environment_value_last,
                    adv_g,
                    done_env,
                    config.gamma,
                    global_return_gamma,
                    config.lam,
                )
                adv = _normalize_advantages_masked(
                    adv_i_raw,
                    traj_t.alive,
                    normalize=bool(
                        normalize_adv_i and not use_fused_actor_advantages
                    ),
                    mask_alive=config.mask_alive,
                )
            else:
                adv, ret = _compute_returns_adv(
                    traj_t,
                    values_for_adv,
                    value_last_for_adv,
                    done_env,
                    normalize_advantage=bool(
                        normalize_adv_i and not use_fused_actor_advantages
                    ),
                )
            wG_local = jnp.asarray(wG, dtype=dtype_calc)
            obs_dtype = jnp.float32 if tname in replay_specs else rollout_ops.observation_dtype(tname, dtype_in)
            batch, shared_pop, (T_local, E_local, N, B) = _flatten(traj_t, obs_dtype)
            diagnostic_zeros = jnp.zeros((adv.shape[1],), dtype=dtype_calc)
            if use_agent_global_credit:
                if traj_t.global_values is None:
                    raise ValueError(
                        "Agent-global MAPPO rollout is missing global_values."
                    )
                if use_agent_life_gae:
                    adv_g_raw_agent = adv_g_life_raw
                    returns_g_agent = returns_g_life
                else:
                    adv_g_raw_agent, returns_g_agent = (
                        build_agent_conditioned_global_targets(
                            returns_g,
                            traj_t.global_values,
                            traj_t.alive,
                        )
                    )
                adv_g_actor_agent = _normalize_advantages_masked(
                    adv_g_raw_agent,
                    traj_t.alive,
                    normalize=bool(
                        normalize_adv_g and not use_fused_actor_advantages
                    ),
                    mask_alive=config.mask_alive,
                )
                adv_g_env_matched_raw = jnp.where(
                    traj_t.alive,
                    jnp.broadcast_to(adv_g[:, :, None], adv.shape),
                    jnp.zeros_like(adv),
                )
                adv_g_env_matched_actor = _normalize_advantages_masked(
                    adv_g_env_matched_raw,
                    traj_t.alive,
                    normalize=bool(
                        normalize_adv_g and not use_fused_actor_advantages
                    ),
                    mask_alive=config.mask_alive,
                )
                global_advantage_for_actor = (
                    adv_g_raw_agent
                    if use_fused_actor_advantages
                    else adv_g_actor_agent
                )
                env_values = (
                    environment_values
                    if use_agent_life_gae
                    else returns_g - adv_g
                )
                env_values_broadcast = jnp.broadcast_to(
                    env_values[:, :, None], traj_t.global_values.shape
                )
                td_targets = jnp.broadcast_to(
                    returns_g_agent, traj_t.global_values.shape
                )
                mc_targets = jnp.broadcast_to(
                    mc_returns_g[:, :, None], traj_t.global_values.shape
                )
                (
                    heldout_global_agent_td_mse,
                    heldout_global_agent_td_explained_variance,
                ) = _per_environment_value_diagnostics(
                    traj_t.global_values,
                    td_targets,
                    traj_t.alive,
                )
                (
                    heldout_global_env_td_mse,
                    heldout_global_env_td_explained_variance,
                ) = _per_environment_value_diagnostics(
                    env_values_broadcast,
                    td_targets,
                    traj_t.alive,
                )
                (
                    heldout_global_agent_mc_mse,
                    heldout_global_agent_mc_explained_variance,
                ) = (
                    _per_environment_value_diagnostics(
                        traj_t.global_values,
                        mc_targets,
                        traj_t.alive,
                    )
                )
                heldout_global_env_mc_mse, _ = (
                    _per_environment_value_diagnostics(
                        env_values_broadcast,
                        mc_targets,
                        traj_t.alive,
                    )
                )
            else:
                adv_g_raw_agent = jnp.zeros_like(adv)
                adv_g_actor_agent = jnp.zeros_like(adv)
                adv_g_env_matched_raw = jnp.zeros_like(adv)
                adv_g_env_matched_actor = jnp.zeros_like(adv)
                returns_g_agent = jnp.zeros_like(adv)
                global_advantage_for_actor = adv_g
                heldout_global_agent_td_mse = diagnostic_zeros
                heldout_global_agent_td_explained_variance = diagnostic_zeros
                heldout_global_env_td_mse = diagnostic_zeros
                heldout_global_env_td_explained_variance = diagnostic_zeros
                heldout_global_agent_mc_mse = diagnostic_zeros
                heldout_global_agent_mc_explained_variance = diagnostic_zeros
                heldout_global_env_mc_mse = diagnostic_zeros
            if use_agent_life_gae:
                advantage_global_life_raw = adv_g_raw_agent
                advantage_global_life_actor = adv_g_actor_agent
                global_life_return_target = returns_g_agent
                heldout_global_life_td_mse = heldout_global_agent_td_mse
                heldout_global_life_td_explained_variance = (
                    heldout_global_agent_td_explained_variance
                )
                heldout_global_life_mc_mse = heldout_global_agent_mc_mse
                heldout_global_life_mc_explained_variance = (
                    heldout_global_agent_mc_explained_variance
                )
            else:
                advantage_global_life_raw = jnp.zeros_like(adv)
                advantage_global_life_actor = jnp.zeros_like(adv)
                global_life_return_target = jnp.zeros_like(adv)
                heldout_global_life_td_mse = diagnostic_zeros
                heldout_global_life_td_explained_variance = diagnostic_zeros
                heldout_global_life_mc_mse = diagnostic_zeros
                heldout_global_life_mc_explained_variance = diagnostic_zeros
            if use_generic_action_scoring:
                if tname in generic_dynamic_lifecycle_type_set:
                    dynamic_lifecycle_score_bits = jnp.reshape(
                        traj_t.lifecycle_score_bits,
                        (B,),
                    ).astype(jnp.uint8)
                else:
                    dynamic_lifecycle_score_bits = jnp.zeros(
                        (B,),
                        dtype=jnp.uint8,
                    )
                alive_default_bits = jnp.where(
                    batch["mask"] > 0.0,
                    jnp.asarray(default_lifecycle_score_bits, dtype=jnp.uint8),
                    jnp.asarray(0, dtype=jnp.uint8),
                )
                batch["lifecycle_score_bits"] = jnp.bitwise_or(
                    dynamic_lifecycle_score_bits,
                    alive_default_bits,
                )
            batch['returns'] = jnp.reshape(ret, (B,))
            batch['adv_i_actor'] = jnp.reshape(adv, (B,))
            batch['adv_g_agent_raw'] = jnp.reshape(adv_g_raw_agent, (B,))
            batch['adv_g_agent_actor'] = jnp.reshape(adv_g_actor_agent, (B,))
            batch['adv_g_env_matched_raw'] = jnp.reshape(
                adv_g_env_matched_raw, (B,)
            )
            batch['adv_g_env_matched_actor'] = jnp.reshape(
                adv_g_env_matched_actor, (B,)
            )
            if use_agent_life_gae:
                batch['adv_g_life_raw'] = jnp.reshape(
                    advantage_global_life_raw, (B,)
                )
                batch['adv_g_life_actor'] = jnp.reshape(
                    advantage_global_life_actor, (B,)
                )
                batch['returns_g_life'] = jnp.reshape(
                    global_life_return_target, (B,)
                )
            if use_fused_actor_advantages:
                adv_actor = _fuse_actor_advantages(
                    adv,
                    global_advantage_for_actor,
                    traj_t.alive,
                    wG_local,
                    normalize=bool(config.normalize_advantages),
                    mask_alive=config.mask_alive,
                )
                batch['adv_actor'] = jnp.reshape(adv_actor, (B,))
            else:
                batch['adv_i'] = jnp.reshape(adv, (B,))
            if not use_fused_actor_advantages:
                if use_agent_global_credit:
                    adv_g_bcast = global_advantage_for_actor
                elif use_two_stream:
                    adv_g_bcast = jnp.broadcast_to(adv_g[:, :, None], adv.shape)
                else:
                    adv_g_bcast = jnp.zeros_like(adv)
                batch['adv_g'] = jnp.reshape(adv_g_bcast, (B,))
            mask_for_norm = jnp.where(
                config.mask_alive,
                batch['mask'],
                jnp.ones_like(batch['mask']),
            )
            if use_value_norm:
                value_norm_state = _value_norm_update(
                    state_t.value_norm_state,
                    batch['returns'],
                    mask_for_norm,
                    config.value_norm_beta,
                    config.value_norm_per_element_update,
                )
                batch['returns_norm'] = _value_norm_normalize(
                    value_norm_state,
                    batch['returns'],
                    eps_vn,
                    min_var_vn,
                )
                batch['values_old_norm'] = _value_norm_normalize(
                    value_norm_state,
                    batch['values_old'],
                    eps_vn,
                    min_var_vn,
                )
                state_t = state_t.replace(value_norm_state=value_norm_state)
            else:
                batch['returns_norm'] = batch['returns']
                batch['values_old_norm'] = batch['values_old']

            if use_agent_global_credit:
                batch['returns_global_agent'] = jnp.reshape(
                    returns_g_agent, (B,)
                )
                if state_t.global_value_norm_state is None:
                    raise ValueError(
                        "Agent-conditioned MAPPO state is missing its global "
                        "value normalizer."
                    )
                if use_value_norm:
                    global_value_norm_state = _value_norm_update(
                        state_t.global_value_norm_state,
                        batch['returns_global_agent'],
                        mask_for_norm,
                        config.value_norm_beta,
                        config.value_norm_per_element_update,
                    )
                    batch['returns_global_agent_norm'] = _value_norm_normalize(
                        global_value_norm_state,
                        batch['returns_global_agent'],
                        eps_vn,
                        min_var_vn,
                    )
                    batch['global_values_old_norm'] = _value_norm_normalize(
                        global_value_norm_state,
                        batch['global_values_old'],
                        eps_vn,
                        min_var_vn,
                    )
                    state_t = state_t.replace(
                        global_value_norm_state=global_value_norm_state
                    )
                else:
                    batch['returns_global_agent_norm'] = batch[
                        'returns_global_agent'
                    ]
                    batch['global_values_old_norm'] = batch[
                        'global_values_old'
                    ]

            # Minibatch schedule (ensure divisibility)
            mb_size_cfg = int(config.minibatch_size)
            num_mb = max(1, B // mb_size_cfg)
            mb_size = B // num_mb

            def run_epoch(carry, epoch_idx):
                st_e, rng_e, keep_going_in = carry
                rng_e, k_perm = jax.random.split(rng_e)
                perm = jax.random.permutation(k_perm, B, independent=True)

                def run_minibatch(carry2, mb_idx):
                    st_mb, rng_mb, keep_going = carry2
                    start = mb_idx * mb_size
                    idx = lax.dynamic_slice_in_dim(perm, start, mb_size, axis=0)
                    mb = {
                        k: (
                            jax.tree_util.tree_map(lambda x: x[idx], v)
                            if k == 'policy_mutation'
                            else v[idx]
                        )
                        for k, v in batch.items()
                    }
                    if tname in replay_specs:
                        layout, dtype = replay_specs[tname]
                        # Dense replay rounds the features before policy evaluation.
                        decoded = layout.encode_sources(mb["obs"]).astype(dtype)
                        mb["obs"] = lax.optimization_barrier(decoded)
                    pop_rows = shared_pop[idx // jnp.asarray(N, dtype=idx.dtype)]
                    mb["pop"] = jnp.where(
                        mb["mask"][:, None] > 0.0,
                        pop_rows,
                        jnp.zeros_like(pop_rows),
                    )
                    if use_any_compact_agent_critic:
                        mb["time_to_go"] = compact_time_to_go_from_flat_indices(
                            idx,
                            time_steps=T_local,
                            num_envs=E_local,
                            num_agents=N,
                            dtype=dtype_in,
                        )
                        mb["time_to_go"] = jnp.where(
                            mb["mask"][:, None] > 0.0,
                            mb["time_to_go"],
                            jnp.zeros_like(mb["time_to_go"]),
                        )
                        mb["critic_alive"] = mb["mask"] > 0.0

                    def loss_fn(p_local):
                        variables = {'params': p_local}
                        rng_act = jax.random.fold_in(rng_mb, jnp.uint32(mb_idx + epoch_idx * 10000))
                        eval_kwargs = {
                            "rng": rng_act,
                            "method": state_t.value_entropy_method,
                        }
                        if use_policy_mutation:
                            eval_kwargs["policy_mutation"] = mb["policy_mutation"]
                        if use_generic_action_scoring:
                            eval_kwargs["action_score_mask"] = action_score_mask
                            eval_kwargs["lifecycle_score_bits"] = mb[
                                "lifecycle_score_bits"
                            ]
                        if use_any_compact_agent_critic:
                            eval_kwargs["critic_extras"] = mb[
                                "critic_extras"
                            ]
                            eval_kwargs["time_to_go"] = mb["time_to_go"]
                            eval_kwargs["critic_alive"] = mb[
                                "critic_alive"
                            ]
                            eval_kwargs["individual_critic_compact"] = (
                                use_compact_individual_critic
                            )
                            eval_kwargs["global_critic_compact"] = (
                                use_compact_agent_global_critic
                            )
                        eval_outputs = state_t.apply_fn(
                            variables,
                            mb['obs'],
                            mb['tf'],
                            mb['rec'],
                            mb['pop'],
                            mb['actions'],
                            **eval_kwargs,
                        )
                        if use_agent_global_credit:
                            v_new, v_global_agent_new, logp_new, entropy = (
                                eval_outputs
                            )
                        else:
                            v_new, logp_new, entropy = eval_outputs
                            v_global_agent_new = jnp.zeros_like(v_new)
                        if use_generic_action_scoring:
                            score_alive = mb["mask"] > 0.0
                            logp_new = jnp.where(
                                score_alive,
                                logp_new,
                                jnp.zeros_like(logp_new),
                            )
                            entropy = jnp.where(
                                score_alive,
                                entropy,
                                jnp.zeros_like(entropy),
                            )
                        log_ratio = logp_new - mb['logp_old']
                        mb_mask = jnp.where(config.mask_alive, mb['mask'], jnp.ones_like(mb['mask']))

                        ratio = jnp.exp(jnp.clip(log_ratio, -80.0, 80.0))
                        ratio_unmasked_mean = jnp.mean(ratio)
                        ratio_flat = ratio.reshape(-1)
                        mask_flat = mb_mask.reshape(-1)
                        mask_sum = jnp.sum(mask_flat)
                        ratio_masked_mean = (
                            jnp.sum(mask_flat * ratio_flat) / (mask_sum + 1e-8)
                        )
                        ratio_mean = jnp.where(mask_sum > 0.0, ratio_masked_mean, ratio_unmasked_mean)
                        has_alive = jnp.any(mask_flat > 0.0)
                        first_alive_idx = jnp.argmax(mask_flat > 0.0)
                        ratio0_mean = jnp.where(has_alive, ratio_flat[first_alive_idx], ratio_flat[0])
                        ppo_warning = 0.0
                        clip_trig = jnp.abs(ratio - 1.0) > config.clip_eps

                        clipped = jnp.clip(ratio, 1.0 - config.clip_eps, 1.0 + config.clip_eps)
                        if use_fused_actor_advantages:
                            policy_loss = _ppo_policy_loss_from_advantage(
                                ratio,
                                clipped,
                                mb['adv_actor'],
                                mb_mask,
                            )
                        else:
                            policy_loss_i = _ppo_policy_loss_from_advantage(
                                ratio,
                                clipped,
                                mb['adv_i'],
                                mb_mask,
                            )
                            policy_loss_g = _ppo_policy_loss_from_advantage(
                                ratio,
                                clipped,
                                mb['adv_g'],
                                mb_mask,
                            )
                            policy_loss = (1.0 - wG_local) * policy_loss_i + wG_local * policy_loss_g

                        # Value loss + entropy
                        values_pred = v_new.astype(dtype_calc)
                        returns_mb = mb['returns'].astype(dtype_calc)
                        returns_norm_mb = mb['returns_norm'].astype(dtype_calc)
                        values_old_norm_mb = mb['values_old_norm'].astype(dtype_calc)
                        values_old_mb = mb['values_old'].astype(dtype_calc)
                        if use_value_norm:
                            values_pred_norm = _value_norm_normalize(
                                st_mb.value_norm_state,
                                values_pred,
                                eps_vn,
                                min_var_vn,
                            )
                            returns_for_loss = returns_norm_mb
                            values_old_for_loss = values_old_norm_mb
                        else:
                            values_pred_norm = values_pred
                            returns_for_loss = returns_mb
                            values_old_for_loss = values_old_mb
                        v_loss_individual = _value_loss(
                            values_pred_norm,
                            values_old_for_loss,
                            returns_for_loss,
                            mb_mask,
                            value_clip_eps_ind,
                        )
                        if use_agent_global_credit:
                            if st_mb.global_value_norm_state is None:
                                raise ValueError(
                                    "Agent-global MAPPO state is missing its "
                                    "global value normalizer."
                                )
                            global_values_pred = v_global_agent_new.astype(dtype_calc)
                            global_returns_mb = mb[
                                'returns_global_agent'
                            ].astype(dtype_calc)
                            global_returns_norm_mb = mb[
                                'returns_global_agent_norm'
                            ].astype(dtype_calc)
                            global_values_old_mb = mb[
                                'global_values_old'
                            ].astype(dtype_calc)
                            global_values_old_norm_mb = mb[
                                'global_values_old_norm'
                            ].astype(dtype_calc)
                            if use_value_norm:
                                global_values_pred_for_loss = _value_norm_normalize(
                                    st_mb.global_value_norm_state,
                                    global_values_pred,
                                    eps_vn,
                                    min_var_vn,
                                )
                                global_returns_for_loss = global_returns_norm_mb
                                global_values_old_for_loss = (
                                    global_values_old_norm_mb
                                )
                            else:
                                global_values_pred_for_loss = global_values_pred
                                global_returns_for_loss = global_returns_mb
                                global_values_old_for_loss = global_values_old_mb
                            v_loss_global_agent = _value_loss(
                                global_values_pred_for_loss,
                                global_values_old_for_loss,
                                global_returns_for_loss,
                                mb_mask,
                                value_clip_eps_g,
                            )
                        else:
                            global_values_pred = jnp.zeros_like(values_pred)
                            global_returns_mb = jnp.zeros_like(returns_mb)
                            v_loss_global_agent = jnp.asarray(
                                0.0, dtype=dtype_calc
                            )
                        ent_loss = -entropy_coef * (jnp.sum(mb_mask * entropy) / (jnp.sum(mb_mask) + 1e-8))

                        def _masked_mean(x_flat):
                            return jnp.sum(mask_flat * x_flat) / (mask_sum + 1e-8)

                        returns_flat = returns_mb.reshape(-1)
                        values_flat = values_pred.reshape(-1)
                        residual_flat = returns_flat - values_flat
                        target_mean = _masked_mean(returns_flat)
                        target_var = _masked_mean((returns_flat - target_mean) ** 2)
                        resid_mean = _masked_mean(residual_flat)
                        resid_var = _masked_mean((residual_flat - resid_mean) ** 2)
                        explained_variance_individual = jnp.where(
                            target_var > 1e-8,
                            1.0 - (resid_var / target_var),
                            0.0,
                        )

                        global_returns_flat = global_returns_mb.reshape(-1)
                        global_values_flat = global_values_pred.reshape(-1)
                        global_residual_flat = (
                            global_returns_flat - global_values_flat
                        )
                        global_target_mean = _masked_mean(global_returns_flat)
                        global_target_var = _masked_mean(
                            (global_returns_flat - global_target_mean) ** 2
                        )
                        global_residual_mean = _masked_mean(
                            global_residual_flat
                        )
                        global_residual_var = _masked_mean(
                            (global_residual_flat - global_residual_mean) ** 2
                        )
                        explained_variance_global_agent = jnp.where(
                            global_target_var > 1e-8,
                            1.0 - global_residual_var / global_target_var,
                            0.0,
                        )

                        def _masked_std(values):
                            values = values.reshape(-1)
                            mean = _masked_mean(values)
                            variance = _masked_mean((values - mean) ** 2)
                            return mean, jnp.sqrt(jnp.maximum(variance, 0.0))

                        advantage_individual_mean, advantage_individual_std = (
                            _masked_std(mb['adv_i_actor'])
                        )
                        (
                            advantage_global_agent_raw_mean,
                            advantage_global_agent_raw_std,
                        ) = _masked_std(mb['adv_g_agent_raw'])
                        (
                            advantage_global_agent_actor_mean,
                            advantage_global_agent_actor_std,
                        ) = _masked_std(mb['adv_g_agent_actor'])
                        (
                            advantage_global_env_matched_raw_mean,
                            advantage_global_env_matched_raw_std,
                        ) = _masked_std(mb['adv_g_env_matched_raw'])
                        (
                            advantage_global_env_matched_actor_mean,
                            advantage_global_env_matched_actor_std,
                        ) = _masked_std(mb['adv_g_env_matched_actor'])
                        approx_kl_mb = (ratio - 1.0) - log_ratio
                        approx_kl = jnp.sum(mb_mask * approx_kl_mb) / (jnp.sum(mb_mask) + 1e-8)
                        clip_frac = jnp.sum(mb_mask * clip_trig.astype(mb_mask.dtype)) / (jnp.sum(mb_mask) + 1e-8)

                        total = (
                            policy_loss
                            + c_I * v_loss_individual
                            + c_G * v_loss_global_agent
                            + ent_loss
                        )
                        metrics = dict(policy_loss=policy_loss,
                                       value_loss=v_loss_individual,
                                       value_loss_individual=v_loss_individual,
                                       value_loss_global_agent=v_loss_global_agent,
                                       entropy=jnp.mean(entropy),
                                       total_loss=total,
                                       ppo_warning=ppo_warning,
                                       ratio_mean=ratio_mean,
                                       ratio0_mean=ratio0_mean,
                                       approx_kl=approx_kl,
                                       clip_frac=clip_frac,
                                       explained_variance=explained_variance_individual,
                                       explained_variance_individual=explained_variance_individual,
                                       explained_variance_global_agent=explained_variance_global_agent,
                                       advantage_individual_mean=advantage_individual_mean,
                                       advantage_individual_std=advantage_individual_std,
                                       advantage_global_agent_raw_mean=advantage_global_agent_raw_mean,
                                       advantage_global_agent_raw_std=advantage_global_agent_raw_std,
                                       advantage_global_agent_actor_mean=advantage_global_agent_actor_mean,
                                       advantage_global_agent_actor_std=advantage_global_agent_actor_std,
                                       advantage_global_env_matched_raw_mean=advantage_global_env_matched_raw_mean,
                                       advantage_global_env_matched_raw_std=advantage_global_env_matched_raw_std,
                                       advantage_global_env_matched_actor_mean=advantage_global_env_matched_actor_mean,
                                       advantage_global_env_matched_actor_std=advantage_global_env_matched_actor_std,
                                       global_agent_value_mean=_masked_mean(global_values_flat),
                                       global_return_target_mean=global_target_mean)
                        if use_agent_life_gae:
                            (
                                advantage_global_life_raw_mean,
                                advantage_global_life_raw_std,
                            ) = _masked_std(mb['adv_g_life_raw'])
                            (
                                advantage_global_life_actor_mean,
                                advantage_global_life_actor_std,
                            ) = _masked_std(mb['adv_g_life_actor'])
                            metrics.update(
                                advantage_global_life_raw_mean=(
                                    advantage_global_life_raw_mean
                                ),
                                advantage_global_life_raw_std=(
                                    advantage_global_life_raw_std
                                ),
                                advantage_global_life_actor_mean=(
                                    advantage_global_life_actor_mean
                                ),
                                advantage_global_life_actor_std=(
                                    advantage_global_life_actor_std
                                ),
                                global_life_return_target_mean=_masked_mean(
                                    mb['returns_g_life']
                                ),
                            )
                        return total, metrics

                    def evaluate_loss_and_grad(_):
                        (loss_value, metric_values), grad_values = jax.value_and_grad(
                            loss_fn,
                            has_aux=True,
                        )(st_mb.params)
                        metric_values = jax.tree_util.tree_map(
                            lambda value: jnp.asarray(value, dtype=dtype_calc),
                            metric_values,
                        )
                        return (
                            jnp.asarray(loss_value, dtype=dtype_calc),
                            metric_values,
                        ), grad_values

                    def skip_loss_and_grad(_):
                        zero = jnp.asarray(0.0, dtype=dtype_calc)
                        skip_metric_names = (
                            "policy_loss",
                            "value_loss",
                            "value_loss_individual",
                            "value_loss_global_agent",
                            "entropy",
                            "total_loss",
                            "ppo_warning",
                            "ratio_mean",
                            "ratio0_mean",
                            "approx_kl",
                            "clip_frac",
                            "explained_variance",
                            "explained_variance_individual",
                            "explained_variance_global_agent",
                            "advantage_individual_mean",
                            "advantage_individual_std",
                            "advantage_global_agent_raw_mean",
                            "advantage_global_agent_raw_std",
                            "advantage_global_agent_actor_mean",
                            "advantage_global_agent_actor_std",
                            "advantage_global_env_matched_raw_mean",
                            "advantage_global_env_matched_raw_std",
                            "advantage_global_env_matched_actor_mean",
                            "advantage_global_env_matched_actor_std",
                            "global_agent_value_mean",
                            "global_return_target_mean",
                        )
                        if use_agent_life_gae:
                            skip_metric_names += (
                                "advantage_global_life_raw_mean",
                                "advantage_global_life_raw_std",
                                "advantage_global_life_actor_mean",
                                "advantage_global_life_actor_std",
                                "global_life_return_target_mean",
                            )
                        metric_values = {
                            name: zero
                            for name in skip_metric_names
                        }
                        grad_values = jax.tree_util.tree_map(
                            jnp.zeros_like,
                            st_mb.params,
                        )
                        return (zero, metric_values), grad_values

                    (loss, metrics), grads = lax.cond(
                        keep_going,
                        evaluate_loss_and_grad,
                        skip_loss_and_grad,
                        operand=None,
                    )
                    evaluated = keep_going.astype(dtype_calc)
                    grad_norm = _global_norm(grads)
                    approx_kl = metrics["approx_kl"]
                    metrics_array = jnp.stack(tuple(metrics.values()))
                    metrics_finite = jnp.all(jnp.isfinite(metrics_array))
                    loss_finite = jnp.isfinite(loss)
                    grad_norm_finite = jnp.isfinite(grad_norm)
                    update_finite = metrics_finite & loss_finite & grad_norm_finite
                    # Preserve the historical within-update interpolation,
                    # but anchor it to the outer PPO update so KL-skipped
                    # minibatches cannot stall future schedule progress.
                    planned_optimizer_step = (
                        ppo_update_index
                        * jnp.asarray(
                            int(config.epochs) * int(num_mb),
                            dtype=jnp.int32,
                        )
                        + epoch_idx * jnp.asarray(num_mb, dtype=jnp.int32)
                        + mb_idx
                    )
                    learning_rate = st_mb.lr_schedule(planned_optimizer_step)

                    if target_kl is not None:
                        exceeds = jnp.logical_and(
                            keep_going,
                            approx_kl > target_kl,
                        )
                    else:
                        exceeds = jnp.bool_(False)

                    apply_update = (
                        keep_going
                        & update_finite
                        & jnp.logical_not(exceeds)
                    )
                    st_mb2 = lax.cond(
                        apply_update,
                        lambda st: _apply_optimizer_step(
                            st,
                            grads=grads,
                            learning_rate=learning_rate,
                        ),
                        lambda st: st,
                        st_mb,
                    )

                    keep_going_next = (
                        keep_going
                        & update_finite
                        & jnp.logical_not(exceeds)
                    )
                    stop_now = keep_going & (
                        exceeds | jnp.logical_not(update_finite)
                    )

                    metrics_clean = {}
                    for name, value in metrics.items():
                        metrics_clean[name] = jnp.where(jnp.isfinite(value), value, jnp.float32(0.0))
                    metrics_clean["ppo_warning"] = jnp.where(update_finite, metrics_clean["ppo_warning"], jnp.float32(1.0))
                    grad_norm_safe = jnp.where(grad_norm_finite, grad_norm, jnp.float32(0.0))

                    metrics = dict(**metrics_clean,
                                   grad_norm=grad_norm_safe,
                                   kl_stop=stop_now.astype(jnp.float32))
                    return (
                        st_mb2,
                        rng_mb,
                        keep_going_next,
                    ), (metrics, evaluated)

                (
                    st_e2,
                    rng_e2,
                    keep_going_epoch,
                ), (mb_metrics, mb_evaluated) = lax.scan(
                    run_minibatch, (st_e, rng_e, keep_going_in), jnp.arange(num_mb)
                )
                epoch_metric_sums = {
                    name: jnp.sum(
                        values * mb_evaluated.astype(values.dtype)
                    )
                    for name, values in mb_metrics.items()
                }
                return (
                    st_e2,
                    rng_e2,
                    keep_going_epoch,
                ), (epoch_metric_sums, jnp.sum(mb_evaluated))

            (
                state_out,
                rng_out,
                _,
            ), (epoch_metric_sums, epoch_evaluated) = lax.scan(
                run_epoch, (state_t, rng, jnp.bool_(True)), jnp.arange(config.epochs)
            )
            evaluated_total = jnp.maximum(
                jnp.sum(epoch_evaluated),
                jnp.asarray(1.0, dtype=dtype_calc),
            )
            final_metrics = jax.tree.map(
                lambda values: jnp.sum(values) / evaluated_total,
                epoch_metric_sums,
            )
            final_metrics = dict(final_metrics)
            final_metrics.update(
                heldout_global_agent_td_mse=heldout_global_agent_td_mse,
                heldout_global_env_td_mse=heldout_global_env_td_mse,
                heldout_global_agent_td_explained_variance=(
                    heldout_global_agent_td_explained_variance
                ),
                heldout_global_env_td_explained_variance=(
                    heldout_global_env_td_explained_variance
                ),
                heldout_global_agent_mc_mse=heldout_global_agent_mc_mse,
                heldout_global_env_mc_mse=heldout_global_env_mc_mse,
            )
            if use_agent_life_gae:
                final_metrics.update(
                    heldout_global_life_td_mse=heldout_global_life_td_mse,
                    heldout_global_life_td_explained_variance=(
                        heldout_global_life_td_explained_variance
                    ),
                    heldout_global_life_mc_mse=heldout_global_life_mc_mse,
                    heldout_global_life_mc_explained_variance=(
                        heldout_global_life_mc_explained_variance
                    ),
                    **life_metrics,
                )
            return (state_out, rng_out), final_metrics

        # Note: value normalization shares buffers across the update path; disable TrainState donation.
        return jax.jit(
            _update_one_type,
            donate_argnums=(),
        )

    update_fns = {t: make_update_one_type(t) for t in types}

    def make_update_global():
        def _update_global(state_g: GlobalTrainState, traj_g: GlobalBuffers,
                           returns_g: jnp.ndarray, rng,
                           ppo_update_index: jnp.ndarray):
            eps_vn = config.value_norm_epsilon
            min_var_vn = config.value_norm_min_variance
            use_value_norm = config.use_value_normalization

            values_old = traj_g.values.astype(dtype_calc)
            returns = returns_g.astype(dtype_calc)
            post_extinction_mask = jnp.logical_not(traj_g.alive_any).astype(
                jnp.float32
            )
            if use_agent_life_gae:
                # The environment critic is the explicit absorbing value lane
                # after death, so every fixed-horizon row is a valid target.
                mask = jnp.ones_like(traj_g.done_env, dtype=jnp.float32)
                post_extinction_count = jnp.sum(post_extinction_mask)
                post_extinction_fraction = jnp.mean(post_extinction_mask)
                post_extinction_value_loss = (
                    0.5
                    * jnp.sum(
                        post_extinction_mask
                        * jnp.square(returns - values_old)
                    )
                    / jnp.maximum(post_extinction_count, 1.0)
                )
            else:
                mask = traj_g.alive_any.astype(jnp.float32)
                post_extinction_count = jnp.asarray(0.0, dtype=dtype_calc)
                post_extinction_fraction = jnp.asarray(0.0, dtype=dtype_calc)
                post_extinction_value_loss = jnp.asarray(0.0, dtype=dtype_calc)
            T_g, E_g = values_old.shape
            B_g = T_g * E_g

            def _flat(x):
                return jnp.reshape(x, (B_g,) + x.shape[2:]) if x.ndim >= 3 else jnp.reshape(x, (B_g,))

            batch = dict(
                pop=_flat(traj_g.pop).astype(dtype_in),
                values_old=_flat(values_old).astype(dtype_calc),
                returns=_flat(returns).astype(dtype_calc),
                mask=_flat(mask).astype(jnp.float32),
            )

            if use_value_norm:
                value_norm_state = _value_norm_update(
                    state_g.value_norm_state,
                    batch['returns'],
                    batch['mask'],
                    config.value_norm_beta,
                    config.value_norm_per_element_update,
                )
                batch['returns_norm'] = _value_norm_normalize(
                    value_norm_state,
                    batch['returns'],
                    config.value_norm_epsilon,
                    config.value_norm_min_variance,
                )
                batch['values_old_norm'] = _value_norm_normalize(
                    value_norm_state,
                    batch['values_old'],
                    config.value_norm_epsilon,
                    config.value_norm_min_variance,
                )
                state_g = state_g.replace(value_norm_state=value_norm_state)
            else:
                batch['returns_norm'] = batch['returns']
                batch['values_old_norm'] = batch['values_old']

            mb_size_cfg = int(config.minibatch_size)
            num_mb = max(1, B_g // mb_size_cfg)
            mb_size = B_g // num_mb

            def run_epoch(carry, epoch_idx):
                st_e, rng_e, keep_going_in = carry
                rng_e, k_perm = jax.random.split(rng_e)
                perm = jax.random.permutation(k_perm, B_g, independent=True)

                def run_minibatch(carry2, mb_idx):
                    st_mb, rng_mb, keep_going = carry2
                    start = mb_idx * mb_size
                    idx = lax.dynamic_slice_in_dim(perm, start, mb_size, axis=0)
                    mb = {k: v[idx] for k, v in batch.items()}

                    def loss_fn(p_local):
                        variables = {'params': p_local}
                        values_pred = st_mb.apply_fn(variables, mb['pop']).astype(dtype_calc)
                        returns_mb = mb['returns'].astype(dtype_calc)
                        returns_norm_mb = mb['returns_norm'].astype(dtype_calc)
                        values_old_norm_mb = mb['values_old_norm'].astype(dtype_calc)
                        values_old_mb = mb['values_old'].astype(dtype_calc)
                        if use_value_norm:
                            values_pred_norm = _value_norm_normalize(
                                st_mb.value_norm_state,
                                values_pred,
                                config.value_norm_epsilon,
                                config.value_norm_min_variance,
                            )
                            returns_for_loss = returns_norm_mb
                            values_old_for_loss = values_old_norm_mb
                        else:
                            values_pred_norm = values_pred
                            returns_for_loss = returns_mb
                            values_old_for_loss = values_old_mb

                        mb_mask = mb['mask']
                        v_loss = _value_loss(
                            values_pred_norm,
                            values_old_for_loss,
                            returns_for_loss,
                            mb_mask,
                            value_clip_eps_g,
                        )
                        total = c_G * v_loss

                        mask_flat = mb_mask.reshape(-1)
                        mask_sum = jnp.sum(mask_flat)
                        returns_flat = returns_mb.reshape(-1)
                        values_flat = values_pred.reshape(-1)
                        residual_flat = returns_flat - values_flat
                        target_mean = jnp.sum(mask_flat * returns_flat) / (mask_sum + 1e-8)
                        target_var = jnp.sum(mask_flat * (returns_flat - target_mean) ** 2) / (mask_sum + 1e-8)
                        resid_mean = jnp.sum(mask_flat * residual_flat) / (mask_sum + 1e-8)
                        resid_var = jnp.sum(mask_flat * (residual_flat - resid_mean) ** 2) / (mask_sum + 1e-8)
                        explained_variance = jnp.where(
                            target_var > 1e-8,
                            1.0 - (resid_var / target_var),
                            0.0,
                        )

                        metrics = dict(
                            value_loss=v_loss,
                            total_loss=total,
                            explained_variance=explained_variance,
                        )
                        return total, metrics

                    (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(st_mb.params)
                    grad_norm = _global_norm(grads)
                    metrics_array = jnp.stack((
                        metrics["value_loss"],
                        metrics["total_loss"],
                        metrics["explained_variance"],
                        grad_norm,
                    ))
                    metrics_finite = jnp.all(jnp.isfinite(metrics_array))
                    loss_finite = jnp.isfinite(loss)
                    grad_norm_finite = jnp.isfinite(grad_norm)
                    update_finite = metrics_finite & loss_finite & grad_norm_finite
                    planned_optimizer_step = (
                        ppo_update_index
                        * jnp.asarray(
                            int(config.epochs) * int(num_mb),
                            dtype=jnp.int32,
                        )
                        + epoch_idx * jnp.asarray(num_mb, dtype=jnp.int32)
                        + mb_idx
                    )
                    learning_rate = st_mb.lr_schedule(planned_optimizer_step)

                    st_mb2 = lax.cond(
                        jnp.logical_and(keep_going, update_finite),
                        lambda st: _apply_optimizer_step(
                            st,
                            grads=grads,
                            learning_rate=learning_rate,
                        ),
                        lambda st: st,
                        st_mb,
                    )

                    metrics_clean = {}
                    for name, value in metrics.items():
                        metrics_clean[name] = jnp.where(jnp.isfinite(value), value, jnp.float32(0.0))
                    grad_norm_safe = jnp.where(grad_norm_finite, grad_norm, jnp.float32(0.0))
                    metrics_clean["grad_norm"] = grad_norm_safe
                    return (st_mb2, rng_mb, update_finite), metrics_clean

                (st_e2, rng_e2, keep_going_epoch), mb_metrics = lax.scan(
                    run_minibatch, (st_e, rng_e, keep_going_in), jnp.arange(num_mb)
                )
                epoch_metrics = {k: jnp.mean(mb_metrics[k]) for k in mb_metrics}
                return (st_e2, rng_e2, keep_going_epoch), epoch_metrics

            (state_out, rng_out, _), epoch_metrics = lax.scan(
                run_epoch, (state_g, rng, jnp.bool_(True)), jnp.arange(config.epochs)
            )
            final_metrics = jax.tree.map(lambda x: x.mean(), epoch_metrics)
            if use_agent_life_gae:
                final_metrics = dict(final_metrics)
                final_metrics.update(
                    global_post_extinction_value_count=post_extinction_count,
                    global_post_extinction_value_fraction=(
                        post_extinction_fraction
                    ),
                    global_post_extinction_value_loss=(
                        post_extinction_value_loss
                    ),
                )
            return (state_out, rng_out), final_metrics

        return jax.jit(
            _update_global,
            donate_argnums=(),
        )

    update_global_fn = make_update_global()

    total_updates = max(int(steps), 1)
    entropy_sched, _ = _build_scalar_schedule(
        base_value=float(config.entropy_coef),
        schedule_cfg=config.entropy_coef_schedule,
        default_enabled=True,
        default_kind="linear",
        default_start=float(config.entropy_coef),
        default_end=0.0,
        default_steps=max(total_updates - 1, 1),
        schedule_name="entropy_coef_schedule",
    )

    # metrics recorded per update, per type (broadcast scalar metrics over envs where needed)
    # Added 'reward' (average rollout reward) and 'alive_agents' (average alive agents per type).
    heldout_global_metric_names = (
        "heldout_global_agent_td_mse",
        "heldout_global_env_td_mse",
        "heldout_global_agent_td_explained_variance",
        "heldout_global_env_td_explained_variance",
        "heldout_global_agent_mc_mse",
        "heldout_global_env_mc_mse",
    )
    life_heldout_metric_names = (
        (
            "heldout_global_life_td_mse",
            "heldout_global_life_td_explained_variance",
            "heldout_global_life_mc_mse",
            "heldout_global_life_mc_explained_variance",
        )
        if use_agent_life_gae
        else ()
    )
    heldout_global_metric_names = (
        heldout_global_metric_names + life_heldout_metric_names
    )
    life_scalar_metric_names = (
        (
            "advantage_global_life_raw_mean",
            "advantage_global_life_raw_std",
            "advantage_global_life_actor_mean",
            "advantage_global_life_actor_std",
            "global_life_return_target_mean",
        )
        if use_agent_life_gae
        else ()
    )
    life_mechanic_metric_names = (
        (
            "global_living_continuation_count",
            "global_same_life_fraction",
            "global_env_fallback_fraction",
            "global_slot_reuse_fraction",
            "global_slot_reuse_among_fallback_fraction",
        )
        if use_agent_life_gae
        else ()
    )
    post_extinction_metric_names = (
        (
            "global_post_extinction_value_count",
            "global_post_extinction_value_fraction",
            "global_post_extinction_value_loss",
        )
        if use_agent_life_gae
        else ()
    )
    metric_names = ("policy_loss", "value_loss", "value_loss_individual",
                    "value_loss_global_agent", "entropy", "total_loss",
                    "reward", "global_reward", "grad_norm", "approx_kl", "kl_stop",
                    "ppo_warning", "ratio_mean", "ratio0", "clip_frac",
                    "explained_variance", "explained_variance_individual",
                    "explained_variance_global_agent",
                    "advantage_individual_mean", "advantage_individual_std",
                    "advantage_global_agent_raw_mean", "advantage_global_agent_raw_std",
                    "advantage_global_agent_actor_mean", "advantage_global_agent_actor_std",
                    "advantage_global_env_matched_raw_mean", "advantage_global_env_matched_raw_std",
                    "advantage_global_env_matched_actor_mean", "advantage_global_env_matched_actor_std",
                    "global_agent_value_mean", "global_return_target_mean",
                    "lr", "entropy_coef", "alive_agents",
                    "value_loss_global", "total_loss_global",
                    "explained_variance_global", "grad_norm_global",
                    "value_loss_global_env", "total_loss_global_env",
                    "explained_variance_global_env", "grad_norm_global_env",
                    "wG") + heldout_global_metric_names + life_scalar_metric_names + life_mechanic_metric_names + post_extinction_metric_names + term_metric_names + global_term_metric_names

    def _zeros_step_metrics(E_: int):
        z = {name: jnp.zeros((E_, n_types), dtype=jnp.float32) for name in metric_names}
        # Some metrics initialized as NaN to distinguish missing/unused values
        z["ratio_mean"] = jnp.full((E_, n_types), jnp.nan, dtype=jnp.float32)
        z["ratio0"]     = jnp.full((E_, n_types), jnp.nan, dtype=jnp.float32)
        return z

    def _one_update(carry, _):
        """One training update: rollout -> per-type optimization -> metrics."""
        key_in, env_s, states_dict, global_state_in, step_counter = carry
        step_current = step_counter + jnp.int32(1)

        # Force each update to start from a fresh environment reset to avoid
        # carrying terminal states across updates (keeps per-update rollouts episodic).
        key_in, key_reset = jax.random.split(key_in)
        env_s = reset_batched(jax.random.split(key_reset, E))

        # Rollout under current params (pass params explicitly; no closure)
        params_by_t = {t: states_dict[t].params for t in types}
        for t in frozen_policy_types:
            params_by_t[t] = frozen_policy_params[t]
        (key_out, env_s2), traj_by_t, traj_global = _run_rollout_jit(
            key_in, env_s, params_by_t, global_state_in.params, step_current
        )

        if episode_reward_fn is not None:
            traj_by_t, traj_global = episode_reward_fn(traj_by_t, traj_global, env_s2)

        done_env = traj_global.done_env
        if use_two_stream:
            adv_g_raw, ret_g = compute_gae_global(
                traj_global.rewards,
                traj_global.values,
                traj_global.value_last,
                done_env,
                global_return_gamma,
                config.lam,
            )
            adv_g = adv_g_raw
            mc_ret_g = compute_fixed_horizon_global_returns(
                traj_global.rewards,
                done_env,
                global_return_gamma,
            )
            if (
                normalize_adv_g
                and not use_fused_actor_advantages
                and not use_agent_global_credit
            ):
                mask_g = traj_global.alive_any.astype(jnp.float32)
                w_g = jnp.sum(mask_g)
                mean_g = jnp.sum(adv_g * mask_g) / (w_g + 1e-8)
                var_g = jnp.sum(((adv_g - mean_g) ** 2) * mask_g) / (w_g + 1e-8)
                adv_g = (adv_g - mean_g) / (jnp.sqrt(var_g) + 1e-8)
        else:
            adv_g = jnp.zeros_like(traj_global.rewards, dtype=dtype_calc)
            adv_g_raw = adv_g
            ret_g = jnp.zeros_like(traj_global.rewards, dtype=dtype_calc)
            mc_ret_g = jnp.zeros_like(traj_global.rewards, dtype=dtype_calc)

        wG_now = _wg_at(step_current)
        global_state_out = global_state_in
        if use_two_stream:
            key_out, kg = jax.random.split(key_out)
            (global_state_out, _), global_metrics = update_global_fn(
                global_state_in,
                traj_global,
                ret_g,
                kg,
                step_counter,
            )
        else:
            global_metrics = dict(
                value_loss=jnp.asarray(0.0, dtype=dtype_calc),
                total_loss=jnp.asarray(0.0, dtype=dtype_calc),
                explained_variance=jnp.asarray(0.0, dtype=dtype_calc),
                grad_norm=jnp.asarray(0.0, dtype=dtype_calc),
            )

        # Per-type optimization and metric packing
        step_metrics_E = _zeros_step_metrics(E)
        entropy_coef_now = jnp.maximum(
            entropy_sched(step_counter).astype(dtype_calc),
            jnp.asarray(0.0, dtype=dtype_calc),
        )
        new_states = {}
        for i, t in enumerate(types):
            key_out, kt = jax.random.split(key_out)
            (st_t, _), mets_t = update_fns[t](
                states_dict[t],
                traj_by_t[t],
                adv_g_raw if use_agent_global_credit else adv_g,
                ret_g,
                mc_ret_g,
                traj_global.rewards,
                traj_global.values,
                traj_global.value_last,
                done_env,
                wG_now,
                kt,
                entropy_coef_now,
                step_counter,
            )
            new_states[t] = st_t

            # Broadcast scalar metrics over envs for symmetry
            for name in ("policy_loss", "value_loss", "value_loss_individual",
                         "value_loss_global_agent", "entropy", "total_loss",
                         "grad_norm", "approx_kl", "kl_stop", "ppo_warning",
                         "clip_frac", "explained_variance",
                         "explained_variance_individual",
                         "explained_variance_global_agent",
                         "advantage_individual_mean", "advantage_individual_std",
                         "advantage_global_agent_raw_mean", "advantage_global_agent_raw_std",
                         "advantage_global_agent_actor_mean", "advantage_global_agent_actor_std",
                         "advantage_global_env_matched_raw_mean", "advantage_global_env_matched_raw_std",
                         "advantage_global_env_matched_actor_mean", "advantage_global_env_matched_actor_std",
                         "global_agent_value_mean", "global_return_target_mean",
                         *life_scalar_metric_names,
                         *life_mechanic_metric_names):
                step_metrics_E[name] = step_metrics_E[name].at[:, i].set(mets_t[name])

            for name in heldout_global_metric_names:
                step_metrics_E[name] = step_metrics_E[name].at[:, i].set(
                    mets_t[name]
                )

            step_metrics_E["ratio_mean"] = step_metrics_E["ratio_mean"].at[:, i].set(mets_t["ratio_mean"])
            step_metrics_E["ratio0"]     = step_metrics_E["ratio0"].at[:, i].set(mets_t["ratio0_mean"])

            # Per-env average reward over the rollout horizon.
            # rewards shape: [T, E, N]
            rewards_t = traj_by_t[t].rewards.astype(jnp.float32)
            alive_t = traj_by_t[t].alive.astype(jnp.float32)
            alive_counts_step = traj_by_t[t].alive_count.astype(jnp.float32)
            step_metrics_E["alive_agents"] = step_metrics_E["alive_agents"].at[:, i].set(
                jnp.mean(alive_counts_step, axis=0)
            )
            # Average reward per alive agent across the rollout horizon.
            reward_sum = jnp.sum(rewards_t * alive_t, axis=(0, 2))
            alive_count = jnp.sum(alive_t, axis=(0, 2))
            denom = jnp.maximum(alive_count, 1.0)
            alive_mask = (alive_count > 0).astype(jnp.float32)
            reward_env = (reward_sum / denom) * alive_mask
            step_metrics_E["reward"] = step_metrics_E["reward"].at[:, i].set(reward_env)

            if len(term_metric_names) > 0:
                term_rewards_t = traj_by_t[t].reward_terms.astype(jnp.float32)  # [T, E, N, R]
                term_sum = jnp.sum(term_rewards_t * alive_t[..., None], axis=(0, 2))  # [E, R]
                term_env = (term_sum / denom[:, None]) * alive_mask[:, None]  # [E, R]
                for k, metric_name in enumerate(term_metric_names):
                    step_metrics_E[metric_name] = step_metrics_E[metric_name].at[:, i].set(term_env[:, k])

            lr_schedule_step = (
                step_current
                * jnp.asarray(
                    lr_optimizer_updates_per_ppo_update[t],
                    dtype=jnp.int32,
                )
            )
            lr_now = st_t.lr_schedule(lr_schedule_step)
            step_metrics_E["lr"] = step_metrics_E["lr"].at[:, i].set(lr_now)

            entropy_coef_env = jnp.broadcast_to(entropy_coef_now.astype(dtype_calc), (E,))
            step_metrics_E["entropy_coef"] = step_metrics_E["entropy_coef"].at[:, i].set(entropy_coef_env)

        global_reward_env = jnp.mean(traj_global.rewards.astype(jnp.float32), axis=0)
        if len(global_term_metric_names) > 0:
            global_term_env = jnp.mean(traj_global.reward_terms.astype(jnp.float32), axis=0)  # [E, G]
        if n_types > 0:
            global_shape = (E, n_types)
            step_metrics_E["global_reward"] = jnp.broadcast_to(
                global_reward_env[:, None], global_shape
            )
            if len(global_term_metric_names) > 0:
                for k, metric_name in enumerate(global_term_metric_names):
                    step_metrics_E[metric_name] = jnp.broadcast_to(
                        global_term_env[:, k][:, None], global_shape
                    )
            step_metrics_E["value_loss_global"] = jnp.broadcast_to(
                global_metrics["value_loss"].astype(jnp.float32), global_shape
            )
            step_metrics_E["total_loss_global"] = jnp.broadcast_to(
                global_metrics["total_loss"].astype(jnp.float32), global_shape
            )
            step_metrics_E["explained_variance_global"] = jnp.broadcast_to(
                global_metrics["explained_variance"].astype(jnp.float32), global_shape
            )
            step_metrics_E["grad_norm_global"] = jnp.broadcast_to(
                global_metrics["grad_norm"].astype(jnp.float32), global_shape
            )
            for metric_name in post_extinction_metric_names:
                step_metrics_E[metric_name] = jnp.broadcast_to(
                    global_metrics[metric_name].astype(jnp.float32),
                    global_shape,
                )
            step_metrics_E["value_loss_global_env"] = step_metrics_E[
                "value_loss_global"
            ]
            step_metrics_E["total_loss_global_env"] = step_metrics_E[
                "total_loss_global"
            ]
            step_metrics_E["explained_variance_global_env"] = step_metrics_E[
                "explained_variance_global"
            ]
            step_metrics_E["grad_norm_global_env"] = step_metrics_E[
                "grad_norm_global"
            ]
            step_metrics_E["wG"] = jnp.broadcast_to(
                wG_now.astype(jnp.float32), global_shape
            )
        else:
            step_metrics_E["global_reward"] = jnp.zeros((E, 0), dtype=jnp.float32)
            if len(global_term_metric_names) > 0:
                for metric_name in global_term_metric_names:
                    step_metrics_E[metric_name] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["value_loss_global"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["total_loss_global"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["explained_variance_global"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["grad_norm_global"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["value_loss_global_env"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["total_loss_global_env"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["explained_variance_global_env"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["grad_norm_global_env"] = jnp.zeros((E, 0), dtype=jnp.float32)
            step_metrics_E["wG"] = jnp.zeros((E, 0), dtype=jnp.float32)

        for name, values in traj_global.episode_diagnostics.items():
            values = jnp.asarray(values, dtype=jnp.float32)
            if values.shape != (E,):
                raise ValueError(f"Episode diagnostic '{name}' must have shape ({E},)")
            step_metrics_E[f"episode_diagnostic/{name}"] = jnp.broadcast_to(
                values[:, None], (E, n_types)
            )

        if log_callback is not None:
            metrics_for_logging = {
                name: jnp.mean(values, axis=0)
                for name, values in step_metrics_E.items()
            }
            metrics_for_logging["_step"] = step_current.astype(jnp.int32)
            metrics_for_logging["_seed"] = (
                log_seed_array if log_seed_array is not None else jnp.asarray(-1, dtype=jnp.int32)
            )
            do_log = (step_current == jnp.int32(1)) | (step_current % jnp.int32(log_every) == jnp.int32(0))
            def _log(_):
                jax_io_callback(log_callback, None, metrics_for_logging)
                return jnp.int32(0)
            _ = lax.cond(do_log, _log, lambda _: jnp.int32(0), operand=None)

        return (key_out, env_s2, new_states, global_state_out, step_current), step_metrics_E

    def _run_steps(runner_state: RunnerState, steps_run: int):
        states_in, env_state_in, _last_obs_pack, key_in, global_state_in, update_count_in = runner_state
        carry_in = (key_in, env_state_in, states_in, global_state_in, update_count_in)
        (carry_out, metrics_time_env) = jax.lax.scan(_one_update, carry_in, None, length=int(steps_run))
        key_out, env_state_out, states_out, global_state_out, update_count_out = carry_out
        last_obs_pack_out = observe_pack_batched(env_state_out)
        runner_state_out: RunnerState = (
            states_out,
            env_state_out,
            last_obs_pack_out,
            key_out,
            global_state_out,
            update_count_out,
        )
        params_by_type = {t: states_out[t].params for t in types}
        params_by_type.update(frozen_policy_params)
        return runner_state_out, metrics_time_env, params_by_type

    run_steps = jax.jit(
        _run_steps,
        static_argnums=(1,),
        donate_argnums=(),
    )

    def _collect_diagnostic_rollout(
        runner_state: RunnerState,
    ) -> Tuple[Dict[str, TypeBuffers], GlobalBuffers]:
        """Collect a fresh frozen-policy rollout without applying an update."""
        (
            states_in,
            _env_state_in,
            _last_obs_pack,
            key_in,
            global_state_in,
            update_count_in,
        ) = runner_state
        key_rollout, key_reset = jax.random.split(key_in)
        env_state_fresh = reset_batched(jax.random.split(key_reset, E))
        params_by_t = {t: states_in[t].params for t in types}
        params_by_t.update(frozen_policy_params)
        (_, env_state_after), trajectories, global_trajectory = _run_rollout(
            key_rollout,
            env_state_fresh,
            params_by_t,
            global_state_in.params,
            update_count_in + jnp.int32(1),
            diagnostic=True,
        )
        if episode_reward_fn is not None:
            trajectories, global_trajectory = episode_reward_fn(
                trajectories,
                global_trajectory,
                env_state_after,
            )
        return trajectories, global_trajectory

    collect_diagnostic_rollout = jax.jit(_collect_diagnostic_rollout)

    last_obs_pack0 = observe_pack_batched(env_state_E)
    runner_state0: RunnerState = (
        states,
        env_state_E,
        last_obs_pack0,
        key,
        global_state,
        jnp.asarray(0, dtype=jnp.int32),
    )

    agent_critic_feature_metadata: Dict[str, Any] = {}
    if use_any_compact_agent_critic:
        for name, spec in agent_critic_feature_specs.items():
            compact_first_hidden_width = 0
            if use_compact_individual_critic:
                individual_hidden = individual_hidden_by_type[name]
                compact_first_hidden_width += (
                    int(individual_hidden[0]) if individual_hidden else 1
                )
            if use_compact_agent_global_critic:
                global_hidden = agent_global_hidden_by_type[name]
                compact_first_hidden_width += (
                    int(global_hidden[0]) if global_hidden else 1
                )
            resource_estimate = estimate_agent_critic_resources(
                spec,
                horizon=horizon,
                num_envs=E,
                num_agents=int(env.type_static[name].N),
                storage_dtype=dtype_in,
                receptor_dim=int(env.type_static[name].R),
                first_hidden_width=compact_first_hidden_width,
                geometry_cache_delta_bytes=0,
            )
            existing_input_width = (
                int(env.type_static[name].obs_dim)
                + int(env.type_static[name].tf_dim)
                + int(getattr(env, "population_feature_dim", 0))
                + (1 if bool(env.type_static[name].has_policy_mutation) else 0)
            )
            metadata = spec.to_metadata()
            metadata["resource_estimate"] = resource_estimate
            if use_compact_agent_global_critic:
                metadata.update(
                    existing_global_input_width=existing_input_width,
                    effective_global_input_width=(
                        existing_input_width
                        + int(env.type_static[name].R)
                        + spec.width
                        + 1
                    ),
                )
            if use_compact_individual_critic:
                metadata.update(
                    existing_individual_input_width=existing_input_width,
                    effective_individual_input_width=(
                        existing_input_width
                        + int(env.type_static[name].R)
                        + spec.width
                        + 1
                    ),
                )
            agent_critic_feature_metadata[name] = metadata
    global_credit_metadata = {
        "mode": global_credit_mode,
        "target": "environment_global_td_lambda_return",
        "return_gamma": global_return_gamma,
        "environment_global_critic_role": "lambda_return_generator",
        "agent_global_critic_hidden_by_type": {
            name: list(widths)
            for name, widths in agent_global_hidden_by_type.items()
        },
    }
    if global_credit_mode == "agent_conditioned" or use_compact_agent_global_critic:
        global_credit_metadata["agent_global_critic_input_profile"] = (
            agent_global_critic_input_profile
        )
    objective_version = "agent_conditioned_global_credit_v1"
    if use_compact_agent_global_critic:
        objective_version = (
            "agent_life_gae_compact_state_v1"
            if use_agent_life_gae
            else "agent_conditioned_global_credit_compact_state_v1"
        )
        global_credit_metadata.update(
            objective_version=objective_version,
            agent_global_critic_features=agent_critic_feature_metadata,
            geometry_cache_delta_bytes=int(
                getattr(
                    env,
                    "_agent_critic_geometry_cache_delta_bytes",
                    0,
                )
            ),
            geometry_overflow_diagnostic="StepCache.geometry_overflow",
        )
    if use_agent_life_gae:
        objective_version = (
            "agent_life_gae_compact_state_v1"
            if use_compact_agent_global_critic
            else "agent_life_gae_v1"
        )
        global_credit_metadata.update(
            target="life_safe_agent_td_lambda_return",
            post_death_lane="environment_global_critic",
            environment_value_mask="fixed_horizon_valid",
            objective_version=objective_version,
            environment_global_critic_role=(
                "lambda_return_generator_and_post_death_bootstrap"
            ),
        )
        global_credit_metadata["lambda"] = float(config.lam)
    trainer_metadata = {
        "kind": "mappo",
        "variant": global_credit_mode,
        "objective_version": objective_version,
        "global_credit": global_credit_metadata,
    }
    if use_compact_individual_critic:
        trainer_metadata["individual_critic"] = {
            "input_profile": individual_critic_input_profile,
            "target": "individual_gae_return",
            "objective_version": "individual_gae_compact_state_v1",
            "hidden_by_type": {
                name: list(widths)
                for name, widths in individual_hidden_by_type.items()
            },
            "agent_critic_features": agent_critic_feature_metadata,
            "geometry_cache_delta_bytes": int(
                getattr(
                    env,
                    "_agent_critic_geometry_cache_delta_bytes",
                    0,
                )
            ),
            "geometry_overflow_diagnostic": "StepCache.geometry_overflow",
        }
    return MAPPOCompiledRunner(
        run_steps=run_steps,
        initial_state=runner_state0,
        trainer_metadata=trainer_metadata,
        collect_diagnostic_rollout=collect_diagnostic_rollout,
    )


def train(env, exp_cfg, steps: int = 256, config: Optional[MAPPOConfig] = None,
          rng_key: Optional[jax.Array] = None, return_runner_state: bool = True,
          return_log_dir: bool = True):
    """Train MAPPO on BioMARL env (env batching via vmap; compile/runtime optimized)."""
    train_config = config or MAPPOConfig()
    type_names_all = tuple(env.types)
    trainable_type_names = tuple(
        t for t in type_names_all if bool(getattr(env.type_static.get(t), "trainable", True))
    )

    needs_tensorboard = (
        train_config.log_to_tensorboard
        or (train_config.log_to_wandb and train_config.wandb_sync_tensorboard)
    )

    resolved_log_dir: Optional[Path] = None
    if train_config.log_dir is not None:
        resolved_log_dir = Path(train_config.log_dir)
    elif needs_tensorboard:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        resolved_log_dir = Path("runs") / "mappo" / timestamp

    tensorboard_logger: Optional[_TensorBoardLogger] = None
    wandb_logger: Optional[_WandbLogger] = None
    log_buffer: Optional[_StreamingMetricLogger] = None
    log_callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None
    log_seed_value: Optional[jax.Array] = None
    wandb_run_dir: Optional[str] = None

    seed_for_wandb: Optional[int] = None
    if train_config.seed is not None:
        seed_for_wandb = int(train_config.seed)
    elif rng_key is not None:
        try:
            key_data = jax.random.key_data(rng_key)
            seed_for_wandb = int(np.asarray(key_data[1]).astype(np.uint32).item())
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
        key_data = jax.random.key_data(rng_key)
        log_seed_value = key_data[1].astype(jnp.int32)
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
        # Callback cadence already throttles logs; flush immediately to avoid squaring the interval.
        flush_interval = 1
        log_buffer = _StreamingMetricLogger(
            tb_logger=tensorboard_logger,
            wandb_logger=direct_wandb_logger,
            type_names=trainable_type_names,
            flush_interval=flush_interval,
        )

        def _host_log_callback(metrics: Dict[str, jnp.ndarray], buffer=log_buffer):
            if buffer is None:
                return
            numpy_metrics = {k: np.asarray(v) for k, v in metrics.items()}
            step_arr = numpy_metrics.pop("_step", None)
            if step_arr is None:
                raise ValueError("Streaming metric callback missing '_step' value.")
            step = int(np.asarray(step_arr).item())
            seed_arr = numpy_metrics.pop("_seed", None)
            seed_label: Optional[int] = None
            if seed_arr is not None:
                seed_val = int(np.asarray(seed_arr).item())
                if seed_val >= 0:
                    seed_label = seed_val
            buffer.on_step(seed_label, step, numpy_metrics)

        log_callback = _host_log_callback

    runner_state: Optional[RunnerState] = None
    metrics_time_env: Dict[str, jnp.ndarray] = {}
    params_by_type: Dict[str, Any] = {}
    run_elapsed = 0.0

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
        run_start = time.perf_counter()
        runner_state, metrics_time_env, params_by_type = runner.run_steps(
            runner.initial_state, int(steps)
        )
        run_elapsed = time.perf_counter() - run_start

        if log_buffer is not None:
            log_buffer.flush()

        perf_scalars: Dict[str, float] = {}
        total_steps = int(steps)
        if total_steps > 0 and run_elapsed > 0.0:
            perf_scalars["performance/steps_per_second"] = float(total_steps / run_elapsed)
            perf_scalars["performance/seconds_per_step"] = float(run_elapsed / total_steps)
        if perf_scalars:
            if tensorboard_logger is not None:
                tensorboard_logger.log_scalars(total_steps, perf_scalars)
            if direct_wandb_logger is not None:
                direct_wandb_logger.log_scalars(total_steps, perf_scalars)
    finally:
        if log_buffer is not None:
            log_buffer.close()
        if tensorboard_logger is not None:
            tensorboard_logger.close()
        if wandb_logger is not None:
            wandb_logger.close()

    if resolved_log_dir is None and train_config.log_dir:
        resolved_log_dir = Path(train_config.log_dir)

    out = {
        "metrics_time_env": metrics_time_env,
        "params_by_type": params_by_type,
        "trainer_metadata": dict(runner.trainer_metadata),
    }
    if return_log_dir and wandb_run_dir is None and wandb_logger is not None:
        wandb_run_dir = wandb_logger.run_dir
    if return_log_dir and wandb_run_dir is not None:
        out["wandb_run_dir"] = wandb_run_dir
    if return_log_dir and resolved_log_dir is not None:
        out["log_dir"] = str(resolved_log_dir)
    if return_runner_state and runner_state is not None:
        out["runner_state"] = runner_state
        # Expose the per-type TrainState mapping directly for checkpointing utilities.
        out["train_state_by_type"] = runner_state[0]
        out["checkpoint_state"] = runner.checkpoint_state(runner_state)
    return out


# --------------------------------------------------------------------------------------
# Optional helper: run independent seeds in parallel (vmap over rng keys)
# --------------------------------------------------------------------------------------
def train_multi_seed(env, exp_cfg, steps: int, config: MAPPOConfig, rng_keys: jax.Array):
    """Run *independent* MAPPO trainings in parallel across seeds via `vmap` (runner_state preserved)."""
    assert rng_keys.ndim == 2 and rng_keys.shape[1] == 2, "rng_keys must be an array of PRNG keys [S, 2]."
    def _one_seed(k):
        out = train(
            env,
            exp_cfg,
            steps=steps,
            config=config,
            rng_key=k,
            return_runner_state=True,
            return_log_dir=False,
        )
        # Trainer provenance is static Python metadata, not a vmappable array.
        out.pop("trainer_metadata", None)
        return out
    vmapped_out = jax.vmap(_one_seed)(rng_keys)
    return vmapped_out
