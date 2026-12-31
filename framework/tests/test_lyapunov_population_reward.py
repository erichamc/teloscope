# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import jax.numpy as jnp

from biomarl.config.schemas import (
    AgentTypeCfg,
    ExperimentCfg,
    RewardsCfg,
    RewardsTermCfg,
    WorldCfg,
)
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.rewards.terms.global_reward.lyapunov import (
    estimate_rolling_lyapunov,
    make_lyapunov_population_episode_reward,
)
from biomarl.train.mappo import GlobalBuffers
from biomarl.utils.validate import validate_experiment


ESTIMATOR_KWARGS = dict(
    window=96,
    embedding_dim=3,
    delay=2,
    prediction_horizon=4,
    theiler_window=8,
    top_k=4,
    eps=1.0e-8,
)


def _rk4(f, x0, *, dt: float, steps: int) -> np.ndarray:
    xs = np.zeros((steps, len(x0)), dtype=np.float64)
    x = np.asarray(x0, dtype=np.float64)
    for idx in range(steps):
        xs[idx] = x
        k1 = f(x)
        k2 = f(x + 0.5 * dt * k1)
        k3 = f(x + 0.5 * dt * k2)
        k4 = f(x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return xs


def _positive_counts_from_state(states: np.ndarray, *, total: float = 120.0) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    lo = np.min(states, axis=0, keepdims=True)
    hi = np.max(states, axis=0, keepdims=True)
    scaled = (states - lo) / np.maximum(hi - lo, 1.0e-12)
    counts = 5.0 + scaled * (total / states.shape[1])
    return counts.astype(np.float32)


def _lorenz_counts(T: int = 320) -> jnp.ndarray:
    def _lorenz(x):
        sigma = 10.0
        rho = 28.0
        beta = 8.0 / 3.0
        return np.asarray(
            [
                sigma * (x[1] - x[0]),
                x[0] * (rho - x[2]) - x[1],
                x[0] * x[1] - beta * x[2],
            ],
            dtype=np.float64,
        )

    states = _rk4(_lorenz, np.asarray([1.0, 1.0, 1.0]), dt=0.01, steps=T + 600)[600:]
    return jnp.asarray(_positive_counts_from_state(states), dtype=jnp.float32)


def _limit_cycle_counts(T: int = 320) -> jnp.ndarray:
    theta = 2.0 * np.pi * np.arange(T, dtype=np.float64) / 32.0
    states = np.stack(
        [
            0.45 + 0.18 * np.cos(theta),
            0.35 + 0.18 * np.sin(theta),
            0.30 + 0.08 * np.cos(theta + np.pi / 3.0),
        ],
        axis=1,
    )
    return jnp.asarray(80.0 * states, dtype=jnp.float32)


def _stable_attractor_counts(T: int = 320) -> jnp.ndarray:
    target = np.asarray([0.18, 0.32, 0.50], dtype=np.float64)
    initial = np.asarray([0.80, 0.15, 0.05], dtype=np.float64)
    steps = np.arange(T, dtype=np.float64)[:, None]
    fractions = target + (initial - target) * np.exp(-0.045 * steps)
    return jnp.asarray(120.0 * fractions, dtype=jnp.float32)


def _lambda_series(counts: jnp.ndarray) -> jnp.ndarray:
    return estimate_rolling_lyapunov(counts[:, None, :], **ESTIMATOR_KWARGS)[:, 0]


def _tail_mean(values: jnp.ndarray, n: int = 96) -> float:
    return float(jnp.mean(values[-n:]))


def _global_buffers(T: int, E: int = 1, G: int = 1) -> GlobalBuffers:
    return GlobalBuffers(
        pop=jnp.zeros((T, E, 1), dtype=jnp.float16),
        field_means=jnp.zeros((T, E, 0), dtype=jnp.float32),
        values=jnp.zeros((T, E), dtype=jnp.float32),
        rewards=jnp.zeros((T, E), dtype=jnp.float32),
        reward_terms=jnp.zeros((T, E, G), dtype=jnp.float32),
        done_env=jnp.zeros((T, E), dtype=jnp.bool_),
        alive_any=jnp.ones((T, E), dtype=jnp.bool_),
        value_last=jnp.zeros((E,), dtype=jnp.float32),
        field_means_last=jnp.zeros((E, 0), dtype=jnp.float32),
    )


def _traj_by_type(counts: jnp.ndarray):
    return {
        type_name: SimpleNamespace(alive_count=counts[:, None, idx])
        for idx, type_name in enumerate(("A", "B", "C"))
    }


def _episode_reward_mean(counts: jnp.ndarray, objective: str) -> float:
    hook = make_lyapunov_population_episode_reward(
        selected_types=("A", "B", "C"),
        objective=objective,
        weight=1.0,
        target=0.0,
        permissivity=0.025,
        lambda_clip=5.0,
        term_index=0,
        **ESTIMATOR_KWARGS,
    )
    _traj_by_t, traj_global = hook(_traj_by_type(counts), _global_buffers(counts.shape[0]), None)
    return _tail_mean(traj_global.rewards[:, 0])


def test_lyapunov_estimator_orders_lorenz_limit_cycle_and_stable_attractor():
    lorenz_lambda = _tail_mean(_lambda_series(_lorenz_counts()))
    cycle_lambda = _tail_mean(_lambda_series(_limit_cycle_counts()))
    stable_lambda = _tail_mean(_lambda_series(_stable_attractor_counts()))

    assert lorenz_lambda > 0.01
    assert abs(cycle_lambda) < 0.025
    assert stable_lambda < -0.01
    assert lorenz_lambda > cycle_lambda > stable_lambda


def test_lyapunov_reward_objectives_rank_expected_dynamics():
    lorenz = _lorenz_counts()
    cycle = _limit_cycle_counts()
    stable = _stable_attractor_counts()

    assert _episode_reward_mean(lorenz, "divergent") > _episode_reward_mean(cycle, "divergent")
    assert _episode_reward_mean(cycle, "steady") > _episode_reward_mean(lorenz, "steady")
    assert _episode_reward_mean(cycle, "steady") > _episode_reward_mean(stable, "steady")
    assert _episode_reward_mean(stable, "convergent") > _episode_reward_mean(cycle, "convergent")


def test_build_episode_reward_fn_writes_dense_global_reward_and_term_slot():
    term = RewardsTermCfg(
        scope="global",
        types=["A", "B", "C"],
        objective="steady",
        window=48,
        embedding_dim=2,
        delay=1,
        prediction_horizon=2,
        theiler_window=4,
        top_k=2,
        permissivity=0.05,
    )
    exp_cfg = SimpleNamespace(
        rewards=SimpleNamespace(terms={"lyapunov_population": term}, burn_in_steps=0),
        types={
            "A": SimpleNamespace(trainable=True),
            "B": SimpleNamespace(trainable=True),
            "C": SimpleNamespace(trainable=True),
        },
    )

    reward_fn = build_episode_reward_fn(exp_cfg)
    assert reward_fn is not None

    counts = _limit_cycle_counts(T=160)
    _traj_by_t, traj_global = reward_fn(_traj_by_type(counts), _global_buffers(counts.shape[0]), None)

    assert traj_global.rewards.shape == (counts.shape[0], 1)
    assert traj_global.reward_terms.shape == (counts.shape[0], 1, 1)
    np.testing.assert_allclose(
        np.asarray(traj_global.rewards),
        np.asarray(traj_global.reward_terms[..., 0]),
        atol=1.0e-6,
    )
    assert float(jnp.mean(traj_global.rewards[-32:])) > 0.01


def _valid_experiment_with_term(term: RewardsTermCfg) -> ExperimentCfg:
    return ExperimentCfg(
        world=WorldCfg(dim=0),
        types={
            "A": AgentTypeCfg(name="A", max_agents=24),
            "B": AgentTypeCfg(name="B", max_agents=24),
            "C": AgentTypeCfg(name="C", max_agents=24),
        },
        rewards=RewardsCfg(terms={"lyapunov_population": term}),
    )


def test_lyapunov_population_validation_accepts_valid_config():
    cfg = _valid_experiment_with_term(
        RewardsTermCfg(
            scope="global",
            types=["A", "B", "C"],
            objective="divergent",
            window=48,
            embedding_dim=2,
            delay=1,
            prediction_horizon=2,
            theiler_window=4,
            top_k=2,
            normalization="total_live",
            lambda_clip=5.0,
            eps=1.0e-8,
        )
    )

    assert validate_experiment(cfg) is cfg


@pytest.mark.parametrize(
    ("term", "match"),
    [
        (
            RewardsTermCfg(scope="individual", types=["A", "B"]),
            "scope='individual' is not supported",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "Z"]),
            "types references unknown agent types",
        ),
        (
            RewardsTermCfg(scope="global", types=["A"]),
            "types must include at least two trainable types",
        ),
        (
            RewardsTermCfg(
                scope="global",
                types=["A", "B"],
                window=8,
                embedding_dim=3,
                delay=2,
                prediction_horizon=3,
                theiler_window=1,
            ),
            "window must leave at least two comparable anchors",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "B"], objective="oscillate"),
            "objective must be one of",
        ),
    ],
)
def test_lyapunov_population_validation_rejects_invalid_configs(term, match):
    cfg = _valid_experiment_with_term(term)

    with pytest.raises(ValueError, match=match):
        validate_experiment(cfg)


def test_lyapunov_population_validation_rejects_non_trainable_selected_type():
    cfg = ExperimentCfg(
        world=WorldCfg(dim=0),
        types={
            "A": AgentTypeCfg(name="A", max_agents=24),
            "B": AgentTypeCfg(name="B", max_agents=24, trainable=False),
        },
        rewards=RewardsCfg(
            terms={
                "lyapunov_population": RewardsTermCfg(
                    scope="global",
                    types=["A", "B"],
                )
            }
        ),
    )

    with pytest.raises(ValueError, match="types must all be trainable"):
        validate_experiment(cfg)
