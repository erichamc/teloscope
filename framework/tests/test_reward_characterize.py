# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import matplotlib
import pytest

from biomarl.config.schemas import RewardsTermCfg
from biomarl.rewards.characterize import RewardProfile, characterize_scalar_term, plot_reward_profile


matplotlib.use("Agg", force=True)


@pytest.fixture
def proliferation_term():
    return RewardsTermCfg(weight=1.0, target={"A": 4.0}, scope="global")


@pytest.fixture
def proliferation_signal_builder():
    agent_type = "A"
    max_agents = 6
    agent_names = tuple(f"{agent_type}:{i:05d}" for i in range(max_agents))
    types = (agent_type,)

    def builder(value: jax.Array):
        alive_value = value / max_agents
        alive = jnp.full((max_agents,), alive_value, dtype=jnp.float32)
        zeros = jnp.zeros((max_agents,), dtype=jnp.float32)
        signals = {
            "agent_names": {agent_type: agent_names},
            "alive": {agent_type: alive},
            "birth_parent": {agent_type: zeros},
            "self_destruct": {agent_type: zeros},
        }
        return signals, types, agent_names

    return builder, max_agents


def _analytic_reward(
    values: jax.Array,
    *,
    target: float,
    weight: float,
    permissivity: float = 2.0,
) -> jax.Array:
    return weight * jnp.exp(-jnp.abs(values - target) / permissivity)


def _analytic_gradient(
    values: jax.Array,
    *,
    target: float,
    weight: float,
    permissivity: float = 2.0,
) -> jax.Array:
    reward_fn = lambda value: weight * jnp.exp(
        -jnp.abs(value - target) / permissivity
    )
    return jax.vmap(jax.grad(reward_fn))(values)


def test_characterize_proliferation_reward_matches_formula(proliferation_term, proliferation_signal_builder):
    builder, max_agents = proliferation_signal_builder
    values = jnp.linspace(0.0, float(max_agents), num=7, dtype=jnp.float32)

    profile = characterize_scalar_term(
        {"proliferation": proliferation_term},
        values=values,
        signal_builder=builder,
    )

    expected_rewards = _analytic_reward(values, target=4.0, weight=1.0)
    expected_gradients = _analytic_gradient(values, target=4.0, weight=1.0)

    assert jnp.allclose(profile.values, values)
    assert jnp.allclose(profile.rewards, expected_rewards, atol=1e-5)
    assert jnp.allclose(profile.gradients, expected_gradients, atol=1e-5)


def test_plot_reward_profile_returns_axes():
    values = jnp.array([0.0, 1.0], dtype=jnp.float32)
    rewards = jnp.array([0.0, 0.5], dtype=jnp.float32)
    gradients = jnp.array([0.25, 0.25], dtype=jnp.float32)
    profile = RewardProfile(values=values, rewards=rewards, gradients=gradients)

    ax, grad_ax = plot_reward_profile(profile)

    assert ax is not None
    assert grad_ax is not None
    assert ax.figure is grad_ax.figure

    import matplotlib.pyplot as plt

    plt.close(ax.figure)
