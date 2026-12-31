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
from biomarl.rewards.terms.global_reward.population_correlation import (
    estimate_rolling_population_correlations,
    make_population_correlation_episode_reward,
)
from biomarl.train.mappo import GlobalBuffers
from biomarl.utils.validate import validate_experiment


def _correlated_counts(T: int = 80) -> jnp.ndarray:
    steps = np.arange(T, dtype=np.float32)
    counts = np.stack(
        [
            10.0 + steps,
            30.0 + 2.0 * steps,
            200.0 - steps,
        ],
        axis=1,
    )
    return jnp.asarray(counts, dtype=jnp.float32)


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


def _valid_experiment_with_term(term: RewardsTermCfg) -> ExperimentCfg:
    return ExperimentCfg(
        world=WorldCfg(dim=0),
        types={
            "A": AgentTypeCfg(name="A", max_agents=24),
            "B": AgentTypeCfg(name="B", max_agents=24),
            "C": AgentTypeCfg(name="C", max_agents=24),
        },
        rewards=RewardsCfg(terms={"population_correlation": term}),
    )


def test_population_correlation_estimator_recovers_positive_and_negative_pairs():
    correlations = estimate_rolling_population_correlations(
        _correlated_counts()[:, None, :],
        window=16,
        pair_indices=((0, 1), (0, 2), (1, 2)),
        eps=1.0e-8,
    )

    np.testing.assert_allclose(
        np.asarray(correlations[-1, 0]),
        np.asarray([1.0, -1.0, -1.0], dtype=np.float32),
        atol=1.0e-5,
    )
    np.testing.assert_allclose(
        np.asarray(correlations[:15, 0]),
        np.zeros((15, 3), dtype=np.float32),
        atol=1.0e-6,
    )


def test_population_correlation_reward_proximity_uses_signed_pair_targets():
    counts = _correlated_counts()
    matched_hook = make_population_correlation_episode_reward(
        selected_types=("A", "B", "C"),
        pair_targets={"A:B": 1.0, "A:C": -1.0},
        window=16,
        permissivity=0.05,
        eps=1.0e-8,
        term_index=0,
    )
    mismatched_hook = make_population_correlation_episode_reward(
        selected_types=("A", "B", "C"),
        pair_targets={"A:B": -1.0, "A:C": 1.0},
        window=16,
        permissivity=0.05,
        eps=1.0e-8,
        term_index=0,
    )

    _traj_by_t, matched = matched_hook(_traj_by_type(counts), _global_buffers(counts.shape[0]), None)
    _traj_by_t, mismatched = mismatched_hook(_traj_by_type(counts), _global_buffers(counts.shape[0]), None)

    assert float(matched.rewards[-1, 0]) == pytest.approx(1.0, rel=1.0e-5)
    assert float(mismatched.rewards[-1, 0]) < 1.0e-8


def test_build_episode_reward_fn_writes_dense_population_correlation_reward_and_term_slot():
    term = RewardsTermCfg(
        scope="global",
        types=["A", "B", "C"],
        pair_targets={"A:B": 1.0, "A:C": -1.0},
        window=16,
        permissivity=0.05,
        eps=1.0e-8,
    )
    exp_cfg = SimpleNamespace(
        rewards=SimpleNamespace(terms={"population_correlation": term}, burn_in_steps=0),
        types={
            "A": SimpleNamespace(trainable=True),
            "B": SimpleNamespace(trainable=True),
            "C": SimpleNamespace(trainable=True),
        },
    )

    reward_fn = build_episode_reward_fn(exp_cfg)
    assert reward_fn is not None

    counts = _correlated_counts()
    _traj_by_t, traj_global = reward_fn(_traj_by_type(counts), _global_buffers(counts.shape[0]), None)

    assert traj_global.rewards.shape == (counts.shape[0], 1)
    assert traj_global.reward_terms.shape == (counts.shape[0], 1, 1)
    np.testing.assert_allclose(
        np.asarray(traj_global.rewards),
        np.asarray(traj_global.reward_terms[..., 0]),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(traj_global.rewards[:15, 0]),
        np.zeros((15,), dtype=np.float32),
        atol=1.0e-6,
    )
    assert float(traj_global.rewards[-1, 0]) == pytest.approx(1.0, rel=1.0e-5)


def test_population_correlation_validation_accepts_valid_config():
    cfg = _valid_experiment_with_term(
        RewardsTermCfg(
            scope="global",
            types=["A", "B", "C"],
            pair_targets={"A:B": 0.75, "A:C": -0.25},
            window=16,
            normalization="none",
            permissivity=0.05,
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
            RewardsTermCfg(scope="global", types=["A", "B"], window=1),
            "window must be >= 2",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "B"], normalization="zscore"),
            "normalization must be 'none' or 'total_live'",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "B"], pair_targets={"A:B": 1.5}),
            "must be in \\[-1, 1\\]",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "B"], pair_targets={"A-B": 0.0}),
            "keys must use one of",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "B"], pair_targets={"A:B": 0.0, "B:A": 0.1}),
            "duplicate unordered pairs",
        ),
        (
            RewardsTermCfg(scope="global", types=["A", "B"], pair_targets={"A:C": 0.0}),
            "must reference selected types",
        ),
    ],
)
def test_population_correlation_validation_rejects_invalid_configs(term, match):
    cfg = _valid_experiment_with_term(term)

    with pytest.raises(ValueError, match=match):
        validate_experiment(cfg)


def test_population_correlation_validation_rejects_non_trainable_selected_type():
    cfg = ExperimentCfg(
        world=WorldCfg(dim=0),
        types={
            "A": AgentTypeCfg(name="A", max_agents=24),
            "B": AgentTypeCfg(name="B", max_agents=24, trainable=False),
        },
        rewards=RewardsCfg(
            terms={
                "population_correlation": RewardsTermCfg(
                    scope="global",
                    types=["A", "B"],
                    pair_targets={"A:B": 0.0},
                    window=16,
                )
            }
        ),
    )

    with pytest.raises(ValueError, match="types must all be trainable in v1"):
        validate_experiment(cfg)
