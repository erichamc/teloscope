# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Force opt-out is symmetric and does not remove biochemical contact sensing."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.config.schemas import (
    ActionsCfg, AgentTypeCfg, BiochemChannelsCfg, BiophysicsCfg, ContactCfg,
    ExperimentCfg, ObservablesCfg, PhysicsCfg, RewardsCfg, SurfaceMechanicsCfg,
    WorldCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv


@pytest.mark.parametrize('enabled', [(True, True), (True, False), (False, True), (False, False)])
@pytest.mark.parametrize('mechanism', ['repulsion', 'adhesion', 'surface_adhesion', 'surface_repulsion'])
def test_contact_force_opt_out_is_symmetric_and_preserves_sensing(enabled, mechanism):
    surface = mechanism.startswith('surface')
    repulsive = mechanism.endswith('repulsion')
    types = {}
    for i, name in enumerate(('A', 'B')):
        physics = PhysicsCfg(vmax=1., cell_radius=.5)
        if not enabled[i]:
            physics.contact_forces = False
        types[name] = AgentTypeCfg(
            name=name, max_agents=1, init_count=1, physics=physics,
            biochem=BiochemChannelsCfg(surface=['cad'], tf_dim=2),
            contact=ContactCfg(neighbor_limit=2),
            observables=ObservablesCfg(features=['contact:cad:sum']),
            actions=ActionsCfg(velocity=True),
        )
    env = BioMAREnv(ExperimentCfg(
        time={'step_duration': .1, 'step_unit': 'hour'},
        world=WorldCfg(dim=1, size=[10.], grid=[10], fields={}),
        types=types, rewards=RewardsCfg(terms={}),
        biophysics=BiophysicsCfg(
            k_repulsion=1. if mechanism == 'repulsion' else 0.,
            k_adhesion=1. if mechanism == 'adhesion' else 0., adhesion_pad=.5,
            surface_mechanics=SurfaceMechanicsCfg(
                enabled=surface, molecules=['cad'],
                adhesion_affinity={'cad': {'cad': 2.}} if mechanism == 'surface_adhesion' else {},
                repulsion_affinity={'cad': {'cad': 2.}} if mechanism == 'surface_repulsion' else {},
            ),
        ),
    ))
    _, state = env.reset(jax.random.PRNGKey(0))
    positions = (4., 4.75 if repulsive else 5.25)
    pops = {name: state.pops[name].replace(
        pos=jnp.array([[positions[i]]]),
        biochem=state.pops[name].biochem.replace(surf=jnp.ones((1, 1))),
    ) for i, name in enumerate(env.types)}
    state = env.rebuild_step_cache(state.replace(pops=pops, cache=None))
    assert np.asarray(state.cache.geometry_mask).any()
    observations = env._observe_pack(state)
    # Shared contact geometry still exposes the other cell's surface molecule.
    assert all(np.asarray(value).max() > 0 for value in observations.values())
    velocities = {'A': jnp.array([[.1]]), 'B': jnp.array([[-.1]])}
    out = jax.jit(env._apply_mechanics_step)(pops, velocities, state.cache)
    for name in env.types:
        if all(enabled):
            assert not np.allclose(out[name].vel, velocities[name])
        else:
            np.testing.assert_allclose(out[name].vel, velocities[name], atol=1e-7)
            np.testing.assert_allclose(out[name].pos, pops[name].pos + .1 * velocities[name], atol=1e-6)
