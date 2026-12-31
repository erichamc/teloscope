# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Diagnostics for MAPPO's optional agent-conditioned global baseline."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import jax
import jax.numpy as jnp
from flax import traverse_util
from flax.core import unfreeze

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.train.mappo import (
    _normalize_advantages_masked,
    build_agent_conditioned_global_targets,
    compute_fixed_horizon_global_returns,
    compute_gae_global,
    compute_life_safe_agent_gae,
)


def compare_agent_global_credit_estimators(
    trajectory: Any,
    global_trajectory: Any,
    *,
    individual_gamma: float,
    global_gamma: float,
    lam: float,
    normalize_actor_advantages: bool,
) -> Mapping[str, Any]:
    """Evaluate both agent-global estimators on one frozen rollout.

    The environment return generator is computed exactly once.  Returned
    arrays remain aligned to the common ``[T,E,N]`` living-decision rows, so
    callers can use complete environments as paired diagnostic shards.
    """
    if trajectory.global_values is None:
        raise ValueError("Frozen trajectory has no agent-global rollout values.")
    if trajectory.global_value_last is None:
        raise ValueError(
            "Frozen trajectory has no agent-global bootstrap value; collect it "
            "with global_credit_mode='agent_life_gae'."
        )
    environment_advantages, environment_returns = compute_gae_global(
        global_trajectory.rewards,
        global_trajectory.values,
        global_trajectory.value_last,
        global_trajectory.done_env,
        global_gamma,
        lam,
    )
    realized_returns = compute_fixed_horizon_global_returns(
        global_trajectory.rewards,
        global_trajectory.done_env,
        global_gamma,
    )
    agent_conditioned_advantages, agent_conditioned_returns = (
        build_agent_conditioned_global_targets(
            environment_returns,
            trajectory.global_values,
            trajectory.alive,
        )
    )
    (
        individual_advantages,
        individual_returns,
        life_advantages,
        life_returns,
        mechanics,
    ) = compute_life_safe_agent_gae(
        trajectory.rewards,
        trajectory.values,
        trajectory.value_last,
        trajectory.alive,
        trajectory.alive_last,
        trajectory.life_id,
        trajectory.life_id_last,
        global_trajectory.rewards,
        trajectory.global_values,
        trajectory.global_value_last,
        global_trajectory.values,
        global_trajectory.value_last,
        environment_advantages,
        global_trajectory.done_env,
        individual_gamma,
        global_gamma,
        lam,
    )
    environment_matched_advantages = jnp.where(
        trajectory.alive,
        jnp.broadcast_to(
            environment_advantages[:, :, None],
            trajectory.global_values.shape,
        ),
        jnp.zeros_like(trajectory.global_values, dtype=jnp.float32),
    )

    def _actor(values):
        return _normalize_advantages_masked(
            values,
            trajectory.alive,
            normalize=normalize_actor_advantages,
            mask_alive=True,
        )

    return {
        "individual_advantages": individual_advantages,
        "individual_returns": individual_returns,
        "environment_advantages_raw": environment_advantages,
        "environment_returns": environment_returns,
        "environment_matched_advantages_raw": environment_matched_advantages,
        "environment_matched_advantages_actor": _actor(
            environment_matched_advantages
        ),
        "agent_conditioned_advantages_raw": agent_conditioned_advantages,
        "agent_conditioned_advantages_actor": _actor(
            agent_conditioned_advantages
        ),
        "agent_conditioned_returns": agent_conditioned_returns,
        "agent_life_advantages_raw": life_advantages,
        "agent_life_advantages_actor": _actor(life_advantages),
        "agent_life_returns": life_returns,
        "realized_environment_returns": realized_returns,
        "mechanics": mechanics,
    }


def gradient_sample_signal_to_noise(
    gradient_samples: jnp.ndarray,
) -> Mapping[str, jnp.ndarray]:
    """Estimate mean-gradient SNR across independent trajectory shards.

    ``gradient_samples`` has shape ``[shards, flattened_actor_parameters]``.
    Noise is the estimated standard error of the mean gradient, so the ratio is
    comparable across diagnostics with the same shard count.
    """
    samples = jnp.asarray(gradient_samples, dtype=jnp.float32)
    if samples.ndim != 2 or samples.shape[0] < 2:
        raise ValueError(
            "gradient_samples must have shape [shards, parameters] with at "
            f"least two shards; got {samples.shape}."
        )
    shard_count = samples.shape[0]
    mean_gradient = jnp.mean(samples, axis=0)
    centered = samples - mean_gradient[None, :]
    sample_variance = jnp.sum(jnp.square(centered), axis=0) / float(
        shard_count - 1
    )
    signal_norm = jnp.linalg.norm(mean_gradient)
    noise_standard_error = jnp.sqrt(
        jnp.sum(sample_variance) / float(shard_count)
    )
    snr = signal_norm / jnp.maximum(noise_standard_error, 1e-12)
    return {
        "signal_norm": signal_norm,
        "noise_standard_error": noise_standard_error,
        "snr": snr,
        "shard_gradient_norm_mean": jnp.mean(
            jnp.linalg.norm(samples, axis=1)
        ),
    }


def estimate_generic_actor_gradient_snr(
    policy: GenericPolicy,
    params: Any,
    trajectory: Any,
    advantages: jnp.ndarray,
    *,
    rng: jax.Array,
    use_policy_mutation: bool,
    action_score_mask: Optional[jnp.ndarray] = None,
) -> Mapping[str, jnp.ndarray]:
    """Estimate policy-gradient SNR using environments as trajectory shards.

    The actor parameters, actions, masks, and trajectories are frozen.  Only
    the supplied advantage baseline changes between paired calls.
    """
    advantages = jnp.asarray(advantages, dtype=jnp.float32)
    if advantages.shape != trajectory.alive.shape:
        raise ValueError(
            "advantages and trajectory.alive must share [T,E,N] shape; "
            f"got {advantages.shape} and {trajectory.alive.shape}."
        )
    time_steps, env_count, slot_count = advantages.shape
    if env_count < 2:
        raise ValueError("Actor-gradient SNR requires at least two environments.")
    rows_per_env = time_steps * slot_count

    def _env_major_rows(values):
        values = jnp.swapaxes(values, 0, 1)
        return jnp.reshape(
            values,
            (env_count, rows_per_env) + values.shape[3:],
        )

    obs = _env_major_rows(trajectory.obs)
    tf = _env_major_rows(trajectory.tf)
    rec = _env_major_rows(trajectory.rec)
    actions = _env_major_rows(trajectory.actions)
    mask = _env_major_rows(trajectory.alive.astype(jnp.float32))
    advantage_rows = _env_major_rows(advantages)
    population = jnp.broadcast_to(
        trajectory.pop[:, :, None, :],
        (
            time_steps,
            env_count,
            slot_count,
            trajectory.pop.shape[-1],
        ),
    )
    population = _env_major_rows(population)
    policy_mutation = PolicyMutationState(
        active=_env_major_rows(trajectory.policy_mutation.active),
        seed=_env_major_rows(trajectory.policy_mutation.seed),
        scale=_env_major_rows(trajectory.policy_mutation.scale),
    )
    if trajectory.lifecycle_score_bits is None:
        lifecycle_score_bits = jnp.zeros(
            (env_count, rows_per_env), dtype=jnp.uint8
        )
    else:
        lifecycle_score_bits = _env_major_rows(
            trajectory.lifecycle_score_bits
        ).astype(jnp.uint8)
    keys = jax.random.split(rng, env_count)

    def _trajectory_objective(
        params_local,
        obs_local,
        tf_local,
        rec_local,
        population_local,
        mutation_local,
        actions_local,
        mask_local,
        advantages_local,
        lifecycle_bits_local,
        key_local,
    ):
        kwargs = {
            "rng": key_local,
            "method": GenericPolicy.actor_entropy_and_log_prob,
            "action_score_mask": action_score_mask,
            "lifecycle_score_bits": lifecycle_bits_local,
        }
        if use_policy_mutation:
            kwargs["policy_mutation"] = mutation_local
        log_probability, _ = policy.apply(
            {"params": params_local},
            obs_local,
            tf_local,
            rec_local,
            population_local,
            actions_local,
            **kwargs,
        )
        denominator = jnp.maximum(jnp.sum(mask_local), 1.0)
        return -jnp.sum(
            mask_local * log_probability * advantages_local
        ) / denominator

    gradient_tree = jax.vmap(
        jax.grad(_trajectory_objective),
        in_axes=(None, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
    )(
        params,
        obs,
        tf,
        rec,
        population,
        policy_mutation,
        actions,
        mask,
        advantage_rows,
        lifecycle_score_bits,
        keys,
    )
    flat_gradients = traverse_util.flatten_dict(
        unfreeze(gradient_tree),
        keep_empty_nodes=False,
    )
    actor_rows = [
        jnp.reshape(value, (env_count, -1))
        for path, value in sorted(flat_gradients.items())
        if path and path[0] not in {"value_fn", "global_value_fn"}
    ]
    if not actor_rows:
        raise ValueError("GenericPolicy has no actor parameters to diagnose.")
    gradient_samples = jnp.concatenate(actor_rows, axis=1)
    diagnostics = dict(gradient_sample_signal_to_noise(gradient_samples))
    diagnostics["gradient_samples"] = gradient_samples
    return diagnostics


__all__ = [
    "compare_agent_global_credit_estimators",
    "estimate_generic_actor_gradient_snr",
    "gradient_sample_signal_to_noise",
]
