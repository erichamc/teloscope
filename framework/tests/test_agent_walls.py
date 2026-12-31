# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Finite-radius wall collisions and environment integration regressions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.agents.policies.packer import pack_actions
from biomarl.config.schemas import (
    ActionsCfg, AgentTypeCfg, BiochemChannelsCfg, BiophysicsCfg, ContactCfg,
    ExperimentCfg, InitialPlacementCfg, ObservablesCfg, PhysicsCfg, RewardsCfg,
    TypePerturbationsCfg, WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv, _advance_cell_positions


def _env(boundary, *, dim=2, mechanics=False, stationary=False, radius=0.5, births=False):
    cell = AgentTypeCfg(
        name="cell", max_agents=2, init_count=1 if births else 2,
        physics=PhysicsCfg(stationary=stationary, vmax=100.0, dt=1.0, cell_radius=radius),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(velocity=True, proliferation=births, death=False),
        perturbations=TypePerturbationsCfg(),
        initial_placement=InitialPlacementCfg(mode="point", point=[0.0] * dim),
    )
    return BioMAREnv(ExperimentCfg(
        world=WorldCfg(dim=dim, size=[4.0, 6.0][:dim], grid=[4, 6][:dim], boundary=boundary, fields={}),
        biophysics=BiophysicsCfg(k_repulsion=1.0 if mechanics else 0.0, k_adhesion=0.0, adhesion_pad=0.0),
        types={"cell": cell}, rewards=RewardsCfg(terms={}),
    ))


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
@pytest.mark.parametrize("mechanics", [False, True])
def test_wall_collision_uses_runtime_radii_in_both_mechanics_paths(boundary, mechanics):
    env = _env(boundary, mechanics=mechanics)
    assert env._mechanics_geometry_needed == mechanics
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["cell"].replace(
        pos=jnp.array([[0.6, 1.0], [3.0, 5.0]]),
        cell_radius=jnp.array([0.5, 0.75]),
    )
    state = state.replace(pops={"cell": pop})
    vel = jnp.array([[-0.4, 0.2], [0.5, -0.2]])
    actions = {"cell": pack_actions({"vel": vel}, env.type_static["cell"].action_dims)}
    result = jax.jit(env.step_core)(state, actions)
    expected_pos = [[0.5, 1.2], [3.25, 4.8]] if boundary == "clamp" else [[0.8, 1.2], [3.0, 4.8]]
    expected_vel = [[0.0, 0.2], [0.0, -0.2]] if boundary == "clamp" else [[0.4, 0.2], [-0.5, -0.2]]
    np.testing.assert_allclose(result.pops["cell"].pos, expected_pos, atol=1e-6)
    np.testing.assert_allclose(result.pops["cell"].vel, expected_vel, atol=1e-6)
    # The action/energy signal remains the commanded velocity before mechanics.
    np.testing.assert_allclose(result.active_vel["cell"], vel, atol=1e-6)
    # Both walls release immediately when commanded inward, including trusted steps.
    inward = jnp.array([[0.2, 0.0], [-0.2, 0.0]])
    actions = {"cell": pack_actions({"vel": inward}, env.type_static["cell"].action_dims)}
    released = jax.jit(env.step_core_trusted)(result, actions)
    np.testing.assert_allclose(released.pops["cell"].pos, np.asarray(expected_pos) + inward, atol=1e-6)


@pytest.mark.parametrize(
    "velocity, expected_pos, expected_vel",
    [(-0.75, 1.25, 0.75), (3.0, 3.5, -3.0), (6.0, 0.5, 6.0),
     (9.5, 3.0, -9.5), (-9.5, 3.0, -9.5), (12.25, 0.75, 12.25)],
)
def test_reflect_multiple_crossings_and_exact_impacts(velocity, expected_pos, expected_vel):
    advance = jax.jit(lambda pos, vel: _advance_cell_positions(
        pos, vel, jnp.array([0.5]), jnp.array([4.0]), "reflect", 1.0,
    ))
    pos, vel = advance(jnp.array([[0.5]]), jnp.array([[velocity]]))
    np.testing.assert_allclose(pos, [[expected_pos]], atol=1e-6)
    np.testing.assert_allclose(vel, [[expected_vel]], atol=1e-6)


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
def test_corner_collision_and_collapsed_axis(boundary):
    pos, vel = _advance_cell_positions(
        jnp.array([[1.0, 0.5, 3.5]]), jnp.array([[10.0, -0.25, 0.25]]),
        jnp.array([0.5]), jnp.array([1.0, 4.0, 4.0]), boundary, 1.0,
    )
    expected = [[0.5, 0.5, 3.5]] if boundary == "clamp" else [[0.5, 0.75, 3.25]]
    expected_vel = [[0, 0, 0]] if boundary == "clamp" else [[0, 0.25, -0.25]]
    np.testing.assert_allclose(pos, expected, atol=1e-6)
    np.testing.assert_allclose(vel, expected_vel, atol=1e-6)
    assert np.isfinite(np.asarray(vel)).all()


@pytest.mark.parametrize("boundary", ["clamp", "reflect", "wrap"])
@pytest.mark.parametrize("mechanics", [False, True])
def test_stationary_and_dead_positions_are_preserved(boundary, mechanics):
    env = _env(boundary, mechanics=mechanics, stationary=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    np.testing.assert_array_equal(state.pops["cell"].pos, 0.0)
    pop = state.pops["cell"].replace(pos=jnp.array([[0.0, 6.0], [-2.0, -3.0]]), alive=jnp.array([True, False]))
    state = env.rebuild_step_cache(state.replace(pops={"cell": pop}))
    result = env._apply_mechanics_step(state.pops, {"cell": jnp.ones((2, 2))}, state.cache)
    np.testing.assert_array_equal(result["cell"].pos, pop.pos)
    np.testing.assert_array_equal(result["cell"].vel, 0.0)
    # Repeat with a mobile type to exercise the independent dead-slot mask.
    env = _env(boundary, mechanics=mechanics)
    state = env.rebuild_step_cache(state)
    result = env._apply_mechanics_step(state.pops, {"cell": jnp.ones((2, 2))}, state.cache)
    np.testing.assert_array_equal(result["cell"].pos[1], pop.pos[1])
    np.testing.assert_array_equal(result["cell"].vel[1], 0.0)


def test_wrap_ignores_radius_and_keeps_velocity():
    pos, vel = _advance_cell_positions(
        jnp.array([[3.8, 0.2]]), jnp.array([[0.4, -0.4]]),
        jnp.array([0.75]), jnp.array([4.0, 6.0]), "wrap", 1.0,
    )
    np.testing.assert_allclose(pos, [[0.2, 5.8]], atol=1e-6)
    np.testing.assert_array_equal(vel, jnp.array([[0.4, -0.4]]))


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
def test_pair_repulsion_obeys_wall_response(boundary):
    env = _env(boundary, dim=1, mechanics=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["cell"].replace(pos=jnp.array([[0.5], [1.0]]))
    actions = {"cell": pack_actions({"vel": jnp.zeros((2, 1))}, env.type_static["cell"].action_dims)}
    result = jax.jit(env.step_core)(state.replace(pops={"cell": pop}), actions)
    expected_pos = [[0.5], [1.5]] if boundary == "clamp" else [[1.0], [1.5]]
    expected_vel = [[0.0], [0.5]] if boundary == "clamp" else [[0.5], [0.5]]
    np.testing.assert_allclose(result.pops["cell"].pos, expected_pos, atol=1e-6)
    np.testing.assert_allclose(result.pops["cell"].vel, expected_vel, atol=1e-6)


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
def test_uniform_reset_and_spontaneous_births_do_not_pile_up_on_walls(boundary):
    cfg = _env(boundary).cfg
    cfg.types["cell"].initial_placement = InitialPlacementCfg(mode="uniform")
    cfg.types["cell"].max_agents = 64
    cfg.types["cell"].init_count = 32
    env = BioMAREnv(cfg)
    _, state = env.reset(jax.random.PRNGKey(0))
    pop, _, _, _, _ = env._realize_spawns(
        state.pops["cell"], state.freelist["cell"], jnp.asarray(32),
        jax.random.PRNGKey(1), env.type_static["cell"], state.tf_type_init["cell"],
        state.next_life_id, state.next_clone_id,
    )
    assert int(pop.alive.sum()) == 64
    assert np.all(np.asarray(pop.pos) > 0.5)
    assert np.all(np.asarray(pop.pos) < np.array([4.0, 6.0]) - 0.5)


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
@pytest.mark.parametrize("dim", [1, 2])
def test_reset_and_births_keep_mobile_centers_inside_radius_bounds(boundary, dim):
    env = _env(boundary, dim=dim, births=True)
    _, state = env.reset(jax.random.PRNGKey(0))
    np.testing.assert_array_equal(state.pops["cell"].pos[0], 0.5)
    # In 1-D half of birth displacements are directly toward the lower wall.
    actions = {"cell": pack_actions({"p_birth": jnp.ones((2, 1)), "vel": jnp.zeros((2, dim))}, env.type_static["cell"].action_dims)}
    step = jax.jit(env.step_core)
    for seed in range(4):
        result = step(state.replace(rng_key=jax.random.PRNGKey(seed)), actions)
        pop = result.pops["cell"]
        assert int(pop.alive.sum()) == 2
        assert np.all(np.asarray(pop.pos) >= 0.5)
        assert np.all(np.asarray(pop.pos) <= np.array([4.0, 6.0][:dim]) - 0.5)


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
def test_mobile_radius_must_fit_nonwrap_world(boundary):
    with pytest.raises(ValueError, match="cell_radius.*fit"):
        _env(boundary, radius=2.1)
    _env(boundary, radius=2.0)  # Exact fit is a fixed coordinate, not an error.
    _env(boundary, radius=2.1, stationary=True)
    _env("wrap", radius=2.1)


@pytest.mark.parametrize("boundary", ["clamp", "reflect"])
def test_wall_repair_rebuilds_geometry_for_mobile_cells_without_velocity_actions(boundary):
    cfg = _env(boundary, dim=1).cfg
    cfg.types["cell"].actions.velocity = False
    cfg.types["cell"].biochem.surface = ["signal"]
    cfg.types["cell"].observables.features = ["contact:signal:sum"]
    env = BioMAREnv(cfg)
    assert env._geometry_cache_reusable
    _, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["cell"].replace(pos=jnp.array([[0.0], [1.2]]))
    actions = {"cell": jnp.zeros((2, sum(env.type_static["cell"].action_dims.values())))}
    result = jax.jit(env.step_core)(state.replace(pops={"cell": pop}), actions)
    np.testing.assert_allclose(result.pops["cell"].pos, [[0.5], [1.2]], atol=1e-6)
    expected = env.rebuild_step_cache(result)
    assert np.asarray(expected.cache.geometry_mask).any()
    np.testing.assert_array_equal(result.cache.geometry_mask, expected.cache.geometry_mask)
    np.testing.assert_allclose(result.cache.geometry_weight, expected.cache.geometry_weight, atol=1e-6)
