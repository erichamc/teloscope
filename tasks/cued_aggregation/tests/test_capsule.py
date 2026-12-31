# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from biomarl.workspace import load_framework_lock, load_task_manifest
from teloscope_cued_aggregation.rewards import (
    TASK_KIND,
    TASK_PROVIDER,
    CueGatedConnectivityParams,
    _components,
    _global_handler,
    _individual_handler,
    reward_provider,
)
TASK_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG = (
    TASK_ROOT
    / "configs"
    / "cued_aggregation_basic_environment.yaml"
)
PACKAGED_CONFIG = (
    TASK_ROOT
    / "src"
    / "teloscope_cued_aggregation"
    / "conf"
    / "experiment"
    / "teloscope"
    / "cued_aggregation.yaml"
)
POLICY_CAPS = {
    "rate_cap": 1.0,
    "production_cap": 1.0,
    "secreted_release_cap": 1.0,
}
def _loaded():
    registry = builtin_reward_registry.extend(reward_provider())
    return load_experiment(PACKAGED_CONFIG, reward_registry=registry)
def _zero_actions(env: BioMAREnv) -> dict[str, jnp.ndarray]:
    return {
        name: jnp.zeros(
            (static.N, int(sum(static.action_dims.values()))), dtype=jnp.float32
        )
        for name, static in env.type_static.items()
    }
def _term() -> SimpleNamespace:
    return SimpleNamespace(
        weight=1.0,
        params=CueGatedConnectivityParams(
            types=("A",),
            cue_field="cue",
            edge_center=0.85,
            edge_width=0.05,
            on_scale=1.50,
            off_scale=0.25,
        ),
    )
def _signals(
    positions: jnp.ndarray,
    *,
    cue: float,
    alive: jnp.ndarray | None = None,
) -> dict[str, object]:
    count = int(positions.shape[0])
    alive_array = jnp.ones((count,), dtype=jnp.bool_) if alive is None else alive
    fields = jnp.stack(
        (
            jnp.full((24, 24), cue, dtype=jnp.float32),
            jnp.zeros((24, 24), dtype=jnp.float32),
        )
    )
    return {
        "pos": {"A": positions},
        "alive": {"A": alive_array},
        "agent_names": {"A": tuple(f"A:{i:05d}" for i in range(count))},
        "fields": fields,
        "field_names": ("cue", "secA"),
        "world_size": (24.0, 24.0),
    }
def _compact_hexagon(spacing: float = 0.70) -> jnp.ndarray:
    angles = jnp.arange(6, dtype=jnp.float32) * (jnp.pi / 3.0)
    ring = jnp.asarray([12.0, 12.0]) + spacing * jnp.stack(
        (jnp.cos(angles), jnp.sin(angles)), axis=1
    )
    return jnp.concatenate((jnp.asarray([[12.0, 12.0]]), ring), axis=0)
def test_capsule_manifest_and_framework_lock_are_self_consistent() -> None:
    manifest = load_task_manifest(TASK_ROOT / "task.yaml")
    lock = load_framework_lock(TASK_ROOT / "framework.lock.json", task_root=TASK_ROOT)
    assert manifest.task_id == "teloscope.cued_aggregation"
    assert manifest.providers == (TASK_PROVIDER,)
    assert manifest.hydra_choices == (
        "teloscope/cued_aggregation",
    )
    assert set(manifest.required_capabilities) <= set(lock.capabilities)
    assert manifest.data_manifest.exists()
    assert manifest.evidence_manifest is not None
    assert manifest.evidence_manifest.exists()
def test_source_and_packaged_configs_are_semantically_identical() -> None:
    registry = builtin_reward_registry.extend(reward_provider())
    source = load_experiment(SOURCE_CONFIG, reward_registry=registry)
    packaged = load_experiment(PACKAGED_CONFIG, reward_registry=registry)
    assert asdict(source.config) == asdict(packaged.config)
def test_baseline_has_no_passive_adhesion_or_production_constraint() -> None:
    cfg = _loaded().config
    assert cfg.biophysics.constraints == []
    assert cfg.biophysics.k_adhesion == 0.0
    assert not cfg.biophysics.surface_mechanics.enabled
    assert cfg.biophysics.surface_mechanics.molecules == []
    actions = cfg.types["A"].actions
    assert actions.velocity
    assert actions.surface_prod_channels == ["surfA", "surfB"]
    assert actions.surface_decay_channels == ["surfA", "surfB"]
    assert actions.secreted_prod_channels == ["secA", "secB", "secC", "secD"]
    assert actions.secreted_decay_channels == ["secA", "secB", "secC", "secD"]
    assert actions.secreted_release_channels == ["secA", "secB", "secC", "secD"]
    assert not actions.proliferation.enabled
    assert not actions.death.enabled
def test_reward_definition_identity_and_validation() -> None:
    loaded = _loaded()
    definition = loaded.reward_registry.resolve(
        "cue_gated_connectivity_individual",
        loaded.config.rewards.terms["cue_gated_connectivity_individual"],
    )
    assert definition.kind == TASK_KIND
    assert definition.provider == TASK_PROVIDER
    assert definition.semantic_version == "1"
    assert definition.requirements_for(
        loaded.config.rewards.terms["cue_gated_connectivity_individual"]
    ) == frozenset()
def test_cue_endpoints_select_compact_or_dispersed_outcomes() -> None:
    compact = _components(_term(), _signals(_compact_hexagon(), cue=1.0))["score"]
    dispersed_positions = jnp.stack(
        (jnp.arange(6, dtype=jnp.float32) * 3.0 + 3.0, jnp.full((6,), 12.0)),
        axis=1,
    )
    dispersed_on = _components(
        _term(), _signals(dispersed_positions, cue=1.0)
    )["score"]
    dispersed_off = _components(
        _term(), _signals(dispersed_positions, cue=0.0)
    )["score"]
    compact_off = _components(_term(), _signals(_compact_hexagon(), cue=0.0))[
        "score"
    ]
    assert float(jnp.mean(compact)) > 0.85
    assert float(jnp.mean(dispersed_on)) < 1.0e-4
    assert float(jnp.mean(dispersed_off)) > 0.999
    assert float(jnp.mean(compact_off)) < 1.0e-3
def test_periodic_geometry_is_translation_and_quarter_turn_invariant() -> None:
    points = jnp.asarray([[23.70, 12.0], [0.30, 12.0]], dtype=jnp.float32)
    translated = jnp.mod(points + jnp.asarray([4.25, 7.50]), 24.0)
    rotated = jnp.mod(jnp.stack((-points[:, 1], points[:, 0]), axis=1), 24.0)
    base = _components(_term(), _signals(points, cue=1.0))["score"]
    shifted = _components(_term(), _signals(translated, cue=1.0))["score"]
    quarter_turned = _components(_term(), _signals(rotated, cue=1.0))["score"]
    np.testing.assert_allclose(np.asarray(base), np.asarray(shifted), atol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(base), np.asarray(quarter_turned), atol=1.0e-6
    )
def test_alive_masking_and_global_individual_equality() -> None:
    positions = _compact_hexagon()
    alive = jnp.asarray([True, True, True, True, False, False, False])
    signals = _signals(positions, cue=0.75, alive=alive)
    outputs = _individual_handler(_term(), signals, None)
    individual = outputs[0][1]
    global_score = _global_handler(_term(), signals, None)
    assert jnp.all(individual[~alive] == 0.0)
    np.testing.assert_allclose(
        float(global_score), float(jnp.mean(individual[alive])), atol=1.0e-6
    )
def test_reward_components_run_under_jit() -> None:
    term = _term()
    positions = _compact_hexagon()
    @jax.jit
    def score(pos: jnp.ndarray, cue: jnp.ndarray) -> jnp.ndarray:
        return _components(term, _signals(pos, cue=cue))["score"]
    result = score(positions, jnp.asarray(0.8, dtype=jnp.float32))
    assert result.shape == (7,)
    assert bool(jnp.all(jnp.isfinite(result)))
def test_jitted_reset_reward_and_step_are_finite_and_surfaces_are_learnable() -> None:
    loaded = _loaded()
    env = BioMAREnv(
        loaded.config,
        reward_registry=loaded.reward_registry,
        policy_params=POLICY_CAPS,
    )
    observations, state = jax.jit(env.reset)(jax.random.PRNGKey(1001))
    global_reward = jax.jit(env._compute_global_reward)(state)
    individual_rewards, _ = jax.jit(env._compute_rewards)(state)
    next_state = jax.jit(env.step_core)(state, _zero_actions(env))
    alive = state.pops["A"].alive
    surfaces = state.pops["A"].biochem.surf
    assert int(jnp.sum(alive)) == 24
    np.testing.assert_allclose(np.asarray(surfaces[alive]), 0.0, atol=2.0e-6)
    assert observations["A:00000"].shape == (19,)
    assert env.type_static["A"].action_dims["surf_prod"] == 2
    assert bool(jnp.isfinite(global_reward))
    assert all(bool(jnp.all(jnp.isfinite(value))) for value in individual_rewards.values())
    assert int(next_state.step_idx) == 1
    assert bool(jnp.all(jnp.isfinite(next_state.fields)))
    assert bool(jnp.all(jnp.isfinite(next_state.pops["A"].pos)))
def test_inert_marker_cannot_change_mechanics() -> None:
    loaded = _loaded()
    env = BioMAREnv(
        loaded.config,
        reward_registry=loaded.reward_registry,
        policy_params=POLICY_CAPS,
    )
    _, state = env.reset(jax.random.PRNGKey(9))
    population = state.pops["A"]
    marker_one = population.biochem.replace(
        surf=jnp.ones_like(population.biochem.surf)
    )
    marker_zero = population.biochem.replace(
        surf=jnp.zeros_like(population.biochem.surf)
    )
    state_one = state.replace(
        pops={**state.pops, "A": population.replace(biochem=marker_one)}, cache=None
    )
    state_zero = state.replace(
        pops={**state.pops, "A": population.replace(biochem=marker_zero)}, cache=None
    )
    actions = _zero_actions(env)
    next_one = env.step_core(state_one, actions)
    next_zero = env.step_core(state_zero, actions)
    np.testing.assert_allclose(
        np.asarray(next_one.pops["A"].pos),
        np.asarray(next_zero.pops["A"].pos),
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(next_one.pops["A"].vel),
        np.asarray(next_zero.pops["A"].vel),
        atol=1.0e-6,
    )
