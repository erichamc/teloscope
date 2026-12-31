# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Utilities for probing BioMARL reward signals over scalar sweeps."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence, Tuple

import jax
import jax.numpy as jnp

from .compose import compose_global_reward, compose_rewards
from .registry import RewardRegistry, builtin_reward_registry

RewardMap = Mapping[str, jax.Array]
SignalBuilder = Callable[[jax.Array], Tuple[Mapping[str, Mapping[str, jax.Array]], Sequence[str], Sequence[str]]]
Reducer = Callable[[RewardMap, Sequence[str]], jax.Array]

__all__ = [
    "RewardProfile",
    "characterize_scalar_term",
    "plot_reward_profile",
]


@dataclass
class RewardProfile:
    """Scalar sweep record containing values, rewards, and gradients."""

    values: jax.Array
    rewards: jax.Array
    gradients: jax.Array


def _sum_rewards(rewards: RewardMap, agents: Sequence[str]) -> jax.Array:
    """Default reducer that sums per-agent rewards into a scalar."""
    stacked = jnp.stack([jnp.asarray(rewards[a]) for a in agents])
    return jnp.sum(stacked)


def _alive_agent_count(signals: Mapping[str, Mapping[str, jax.Array]], agents: Sequence[str]) -> jax.Array:
    """Aggregate the alive signal for the provided agents.

    Falls back to counting all agents when no alive information is available.
    """
    alive_signals = signals.get("alive")
    agent_names = signals.get("agent_names")

    if not isinstance(alive_signals, Mapping) or not isinstance(agent_names, Mapping):
        return jnp.asarray(len(agents), dtype=jnp.float32)

    alive_arrays = []
    for agent_type, names in agent_names.items():
        if agent_type not in alive_signals:
            continue
        alive_arrays.append(jnp.asarray(alive_signals[agent_type], dtype=jnp.float32))

    if not alive_arrays:
        return jnp.asarray(len(agents), dtype=jnp.float32)

    stacked = jnp.concatenate(alive_arrays, axis=0)
    return jnp.sum(stacked)

def characterize_scalar_term(
    cfg_terms: Mapping[str, object],
    *,
    values: Sequence[float] | jax.Array,
    signal_builder: SignalBuilder,
    reducer: Reducer | None = None,
    jit: bool = True,
    reward_registry: RewardRegistry = builtin_reward_registry,
) -> RewardProfile:
    """Evaluate a composed reward and its gradient across a scalar sweep.

    Parameters
    ----------
    cfg_terms:
        Mapping of reward term names to configuration objects compatible with
        :func:`compose_rewards`.
    values:
        Scalar inputs to sweep over. Cast to a 1-D JAX array internally.
    signal_builder:
        Callable receiving a single scalar value and returning ``(signals,
        types, agents)`` exactly as expected by :func:`compose_rewards`.
        Implementations must produce consistent structures for every call so the
        JAX tracer observes a stable pytree.
    reducer:
        Optional callable that reduces the per-agent reward mapping into a
        scalar suitable for differentiation. Defaults to summing per-agent
        rewards using the agent ordering returned by ``signal_builder``. The
        resulting scalar is normalized by the alive agent count.
    jit:
        When True, jit-compile the vectorized reward and gradient evaluators for
        faster sweeps.
    """
    sweep = jnp.asarray(values, dtype=jnp.float32)
    reduce_fn = reducer or _sum_rewards

    def scalar_reward(value: jax.Array) -> jax.Array:
        signals, types, agents = signal_builder(value)
        reward_map, _ = compose_rewards(
            cfg_terms,
            signals,
            types,
            agents,
            reward_registry=reward_registry,
        )
        total_reward = jnp.asarray(reduce_fn(reward_map, agents))

        alive_total = _alive_agent_count(signals, agents).astype(total_reward.dtype)
        alive_mask = alive_total > 0
        safe_denominator = jnp.where(alive_mask, alive_total, jnp.ones_like(alive_total))
        average_reward = total_reward / safe_denominator
        individual_reward = jnp.where(
            alive_mask,
            average_reward,
            jnp.zeros_like(total_reward),
        )
        global_reward, _ = compose_global_reward(
            cfg_terms,
            signals,
            types,
            agents,
            reward_registry=reward_registry,
        )
        return individual_reward + jnp.asarray(
            global_reward,
            dtype=individual_reward.dtype,
        )

    grad_fn = jax.grad(scalar_reward)
    reward_vec = jax.vmap(scalar_reward)
    grad_vec = jax.vmap(grad_fn)

    if jit:
        reward_vec = jax.jit(reward_vec)
        grad_vec = jax.jit(grad_vec)

    rewards = reward_vec(sweep)
    gradients = grad_vec(sweep)
    return RewardProfile(values=sweep, rewards=rewards, gradients=gradients)


def plot_reward_profile(
    profile: RewardProfile,
    *,
    ax=None,
    reward_label: str = "reward",
    gradient_label: str = "gradient",
    colors: Tuple[str, str] = ("C0", "C1"),
):
    """Plot reward and gradient curves using Matplotlib.

    Returns the primary reward axis and the secondary gradient axis so callers
    can further customize the figure.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.asarray(profile.values)
    y_reward = np.asarray(profile.rewards)
    y_grad = np.asarray(profile.gradients)

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.figure

    reward_line, = ax.plot(x, y_reward, color=colors[0], label=reward_label)
    ax.set_xlabel("value")
    ax.set_ylabel(reward_label, color=reward_line.get_color())
    ax.tick_params(axis="y", labelcolor=reward_line.get_color())

    grad_ax = ax.twinx()
    grad_line, = grad_ax.plot(x, y_grad, color=colors[1], label=gradient_label)
    grad_ax.set_ylabel(gradient_label, color=grad_line.get_color())
    grad_ax.tick_params(axis="y", labelcolor=grad_line.get_color())

    if reward_label:
        ax.legend(handles=[reward_line], loc="upper left")
    if gradient_label:
        grad_ax.legend(handles=[grad_line], loc="upper right")

    fig.tight_layout()
    return ax, grad_ax
