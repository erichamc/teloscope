# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from teloscope_group_sizing.rewards import (
    TASK_KIND,
    TASK_PROVIDER,
    SizeLimitedGroupParams,
    _components,
    _global_handler,
    _individual_handler,
    reward_provider,
)


TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG = (
    TASK_ROOT / "configs" / "group_sizing_basic_environment.yaml"
)
POLICY_CAPS = {
    "rate_cap": 1.0,
    "production_cap": 1.0,
    "secreted_release_cap": 1.0,
}


def _term() -> SimpleNamespace:
    return SimpleNamespace(
        weight=1.0,
        params=SizeLimitedGroupParams(
            types=("A",),
            core_radius=0.83333334,
            isolation_radius=1.66666668,
            smooth_width=0.10416667,
            target_size=6.0,
            error_scale=1.5,
        ),
    )


def _signals(positions: jnp.ndarray, alive: jnp.ndarray | None = None):
    count = int(positions.shape[0])
    alive_array = jnp.ones((count,), dtype=jnp.bool_) if alive is None else alive
    return {
        "pos": {"A": positions},
        "alive": {"A": alive_array},
        "agent_names": {"A": tuple(f"A:{index:05d}" for index in range(count))},
        "world_size": (10.0, 10.0),
        "world_boundary": "wrap",
    }


def _compact_six() -> jnp.ndarray:
    angles = jnp.arange(5, dtype=jnp.float32) * (2.0 * jnp.pi / 5.0)
    ring = jnp.asarray([5.0, 5.0]) + 0.475 * jnp.stack(
        (jnp.cos(angles), jnp.sin(angles)), axis=1
    )
    return jnp.concatenate((jnp.asarray([[5.0, 5.0]]), ring), axis=0)


def test_source_config_registers_the_task_owned_reward() -> None:
    registry = builtin_reward_registry.extend(reward_provider())
    loaded = load_experiment(SOURCE_CONFIG, reward_registry=registry)
    individual = loaded.config.rewards.terms["size_limited_group_individual"]
    global_term = loaded.config.rewards.terms["size_limited_group_global"]
    assert loaded.config.rewards.providers == [TASK_PROVIDER]
    assert individual.kind == TASK_KIND
    assert global_term.kind == TASK_KIND
    assert individual.scope == "individual"
    assert global_term.scope == "global"
    assert individual.weight == global_term.weight == 1.0
    assert loaded.config.world.grid == [64, 64]
    assert loaded.config.world.boundary == "wrap"
    assert loaded.config.world.field_solver.method == "spectral_wrap"
    np.testing.assert_allclose(
        loaded.config.world.fields["secA"].diffusion,
        0.02,
        rtol=1.0e-7,
    )


def test_finite_six_cell_groups_outscore_dense_or_dispersed_arrangements() -> None:
    compact = _components(_term(), _signals(_compact_six()))["score"]
    dense = _components(
        _term(),
        _signals(jnp.repeat(_compact_six(), 2, axis=0)),
    )["score"]
    dispersed = _components(
        _term(),
        _signals(
            jnp.asarray(
                [[0.5, 0.5], [3.0, 0.5], [6.0, 0.5], [9.0, 0.5]],
                dtype=jnp.float32,
            )
        ),
    )["score"]
    assert float(jnp.mean(compact)) > 0.65
    assert float(jnp.mean(dense)) < 0.05
    assert float(jnp.mean(dispersed)) < 0.10


def test_self_count_is_exact_and_not_smoothed() -> None:
    one_cell = _components(
        _term(), _signals(jnp.asarray([[5.0, 5.0]], dtype=jnp.float32))
    )
    expected = jnp.exp(-jnp.asarray(5.0 / 1.5, dtype=jnp.float32))
    np.testing.assert_allclose(np.asarray(one_cell["core_count"]), [1.0])
    np.testing.assert_allclose(np.asarray(one_cell["isolation_count"]), [1.0])
    np.testing.assert_allclose(np.asarray(one_cell["score"]), [expected])


def test_periodic_geometry_alive_masking_and_global_mean() -> None:
    positions = _compact_six()
    translated = jnp.mod(positions + jnp.asarray([5.25, 6.5]), 10.0)
    base = _components(_term(), _signals(positions))["score"]
    shifted = _components(_term(), _signals(translated))["score"]
    np.testing.assert_allclose(np.asarray(base), np.asarray(shifted), atol=1.0e-6)

    opposite_edges = jnp.asarray([[0.1, 5.0], [9.9, 5.0]], dtype=jnp.float32)
    edge_counts = _components(_term(), _signals(opposite_edges))["core_count"]
    assert bool(jnp.all(edge_counts > 1.99))

    alive = jnp.asarray([True, True, True, False, False, False])
    signals = _signals(positions, alive=alive)
    individual = _individual_handler(_term(), signals, None)[0][1]
    global_score = _global_handler(_term(), signals, None)
    assert jnp.all(individual[~alive] == 0.0)
    np.testing.assert_allclose(
        float(global_score), float(jnp.mean(individual[alive])), atol=1.0e-6
    )


def test_reward_components_run_under_jit() -> None:
    term = _term()

    @jax.jit
    def score(positions: jnp.ndarray) -> jnp.ndarray:
        return _components(term, _signals(positions))["score"]

    result = score(_compact_six())
    assert result.shape == (6,)
    assert bool(jnp.all(jnp.isfinite(result)))


def test_configured_reward_runs_during_a_jitted_environment_reset() -> None:
    registry = builtin_reward_registry.extend(reward_provider())
    loaded = load_experiment(SOURCE_CONFIG, reward_registry=registry)
    env = BioMAREnv(
        loaded.config,
        reward_registry=loaded.reward_registry,
        policy_params=POLICY_CAPS,
    )
    np.testing.assert_allclose(
        np.asarray(env.world_static.diffusion_internal),
        [0.8192, 0.8192, 8.192, 8.192],
        rtol=1.0e-6,
    )
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(2))
    individual, _ = jax.jit(env._compute_rewards)(state)
    global_score = jax.jit(env._compute_global_reward)(state)
    assert bool(jnp.isfinite(global_score))
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in individual.values())
