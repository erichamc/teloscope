# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Contact gates active velocity, independently of sensing and passive forces."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.config.schemas import (
    ActionsCfg, AgentTypeCfg, BiochemChannelsCfg, BiophysicsCfg, ContactCfg,
    ExperimentCfg, ObservablesCfg, PhysicsCfg, RewardsCfg, StaticActionsCfg,
    WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv


def scene(positions, *, gate=True, boundary="wrap", adhesion=0.0, random=0.0,
          features=()):
    dim = len(positions["A"][0])
    types = {}
    for name, points in positions.items():
        types[name] = AgentTypeCfg(
            name=name, max_agents=len(points), init_count=len(points),
            physics=PhysicsCfg(stationary=name == "Base", vmax=1.0, cell_radius=0.25),
            biochem=BiochemChannelsCfg(surface=["lig"], tf_dim=1,
                                       tf_init_mode="random_by_agent"),
            contact=ContactCfg(radius=0.0, neighbor_limit=1),
            observables=ObservablesCfg(features=list(features)),
            actions=ActionsCfg(velocity=name == "A", velocity_requires_contact=gate),
            static_actions=StaticActionsCfg(random_move_scale=random),
        )
    env = BioMAREnv(ExperimentCfg(
        world=WorldCfg(dim=dim, size=[10.0] * dim, grid=[10] * dim, boundary=boundary),
        types=types, rewards=RewardsCfg(),
        biophysics=BiophysicsCfg(k_repulsion=0.0, k_adhesion=adhesion, adhesion_pad=0.2),
    ))
    _, state = env.reset(jax.random.PRNGKey(0))
    pops = {
        name: pop.replace(pos=jnp.asarray(positions[name], dtype=pop.pos.dtype),
                          biochem=pop.biochem.replace(surf=jnp.zeros_like(pop.biochem.surf)))
        for name, pop in state.pops.items()
    }
    return env, state.replace(pops=pops, cache=None)


def commands(env, velocity):
    return {
        name: (jnp.broadcast_to(jnp.asarray(velocity, dtype=jnp.float32), (ts.N, ts.D))
               if ts.action_dims["vel"] else jnp.zeros((ts.N, 0), dtype=jnp.float32))
        for name, ts in env.type_static.items()
    }


@pytest.mark.parametrize("dim", [1, 2])
def test_isolation_gate_is_opt_in(dim):
    for gate in (False, True):
        env, state = scene({"A": [[5.0] * dim]}, gate=gate)
        action = commands(env, [0.125] * dim)
        nxt = jax.jit(env.step_core)(state, action)
        expected = np.zeros((1, dim)) if gate else np.full((1, dim), 0.125)
        np.testing.assert_array_equal(nxt.active_vel["A"], expected)
        np.testing.assert_allclose(nxt.pops["A"].pos, state.pops["A"].pos + expected)
        assert env._geometry_cache_needed == gate
    assert ActionsCfg().velocity_requires_contact is False


@pytest.mark.parametrize("distance,allowed", [(0.375, True), (0.5, True), (0.625, False)])
def test_physical_contact_enables_arbitrary_velocity_even_without_ligand(distance, allowed):
    env, state = scene({"A": [[5.0, 5.0]], "Base": [[5.0 - distance, 5.0]]},
                       features=["contactdir:lig:x", "contactdir:lig:y"])
    assert np.all(np.asarray(env._observe_pack(state)["A"]) == 0)
    # Tangential command is allowed even though the only neighbor lies vertically.
    action = commands(env, [0.0, 0.125])
    nxt = jax.jit(env.step_core)(state, action)
    expected = action["A"] if allowed else np.zeros((1, 2))
    np.testing.assert_array_equal(nxt.active_vel["A"], expected)
    np.testing.assert_array_equal(nxt.pops["Base"].pos, state.pops["Base"].pos)


def test_cancelling_ligand_contact_directions_do_not_close_gate():
    env, state = scene({"A": [[5.0, 5.0], [4.5, 5.0], [5.5, 5.0]]},
                       features=["contactdir:lig:x", "contactdir:lig:y"])
    pop = state.pops["A"]
    state = state.replace(pops={"A": pop.replace(
        biochem=pop.biochem.replace(surf=jnp.ones_like(pop.biochem.surf)))})
    np.testing.assert_array_equal(env._observe_pack(state)["A"][0], [0.0, 0.0])
    action = commands(env, [0.0, 0.125])
    nxt = jax.jit(env.step_core)(state, action)
    np.testing.assert_array_equal(nxt.active_vel["A"], action["A"])


def test_dead_neighbor_and_self_do_not_enable_movement():
    env, state = scene({"A": [[5.0, 5.0], [5.0, 5.0]]})
    pop = state.pops["A"]
    state = state.replace(pops={"A": pop.replace(
        alive=jnp.array([True, False]), alive_count=jnp.int32(1))})
    nxt = jax.jit(env.step_core)(state, commands(env, [0.125, 0.125]))
    np.testing.assert_array_equal(nxt.active_vel["A"], np.zeros((2, 2)))


@pytest.mark.parametrize("boundary,allowed", [("wrap", True), ("reflect", False)])
def test_contact_respects_periodic_boundary(boundary, allowed):
    env, state = scene({"A": [[0.25, 5.0]], "Base": [[9.75, 5.0]]}, boundary=boundary)
    action = commands(env, [0.0, 0.125])
    nxt = jax.jit(env.step_core)(state, action)
    np.testing.assert_array_equal(nxt.active_vel["A"], action["A"] if allowed else 0.0)


def test_contact_is_rechecked_after_detachment_and_reattachment():
    env, state = scene({"A": [[5.0, 5.0]], "Base": [[4.5, 5.0]]})
    action = commands(env, [0.25, 0.0])
    step = jax.jit(env.step_core)
    attached = step(state, action)
    np.testing.assert_array_equal(attached.active_vel["A"], action["A"])
    detached = step(attached, action)
    np.testing.assert_array_equal(detached.active_vel["A"], 0.0)
    np.testing.assert_array_equal(detached.pops["A"].pos, attached.pops["A"].pos)
    # External reattachment invalidates geometry just as a changed state must.
    reattached = detached.replace(pops={**detached.pops, "A": detached.pops["A"].replace(
        pos=state.pops["A"].pos)}, cache=None)
    np.testing.assert_array_equal(step(reattached, action).active_vel["A"], action["A"])


def test_passive_adhesion_still_moves_cell_while_active_gate_is_closed():
    env, state = scene({"A": [[5.0, 5.0]], "Base": [[4.375, 5.0]]}, adhesion=0.2)
    nxt = jax.jit(env.step_core)(state, commands(env, [0.125, 0.125]))
    np.testing.assert_array_equal(nxt.active_vel["A"], 0.0)
    assert float(nxt.pops["A"].pos[0, 0]) < 5.0
    np.testing.assert_array_equal(nxt.pops["Base"].pos, state.pops["Base"].pos)


def test_configured_random_motion_obeys_same_contact_gate():
    positions = {"A": [[5.0, 5.0], [8.0, 8.0]], "Base": [[4.5, 5.0]]}
    env, state = scene(positions, random=0.5)
    control, control_state = scene(positions, gate=False, random=0.5)
    nxt = jax.jit(env.step_core)(state, commands(env, [0.0, 0.0]))
    unrestricted = jax.jit(control.step_core)(control_state, commands(control, [0.0, 0.0]))
    np.testing.assert_array_equal(nxt.active_vel["A"][0], unrestricted.active_vel["A"][0])
    assert np.linalg.norm(nxt.active_vel["A"][0]) > 0
    np.testing.assert_array_equal(nxt.active_vel["A"][1], 0.0)


def test_contact_uses_each_cells_current_radius():
    env, state = scene({"A": [[5.0, 5.0]], "Base": [[4.625, 5.0]]})
    pop = state.pops["A"]
    state = state.replace(pops={**state.pops, "A": pop.replace(cell_radius=jnp.array([0.0625]))})
    nxt = jax.jit(env.step_core)(state, commands(env, [0.0, 0.125]))
    np.testing.assert_array_equal(nxt.active_vel["A"], 0.0)
