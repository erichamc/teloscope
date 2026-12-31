# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.config.schemas import (
    ExperimentCfg,
    WorldCfg,
    AgentTypeCfg,
    PhysicsCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ObservablesCfg,
    ActionsCfg,
    TypePerturbationsCfg,
    RewardsCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import compute_gae


def _assert_alive_metadata(pop) -> None:
    alive = np.array(pop.alive, dtype=bool)
    alive_count = int(np.array(pop.alive_count))
    alive_idx = np.array(pop.alive_idx, dtype=np.int32)
    assert alive_count == int(alive.sum())
    assert np.all(alive[alive_idx[:alive_count]])
    assert np.unique(alive_idx[:alive_count]).size == alive_count
    assert np.array_equal(np.sort(alive_idx[:alive_count]), np.flatnonzero(alive).astype(np.int32))
    if alive_count < alive_idx.shape[0]:
        assert np.all((alive_idx[alive_count:] >= 0) & (alive_idx[alive_count:] < alive_idx.shape[0]))


def _build_minimal_env() -> BioMAREnv:
    """Utility: construct a tiny env with deterministic birth/death controls."""
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=3, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=True,
            death=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(exp)


def _action_offsets(ts):
    order = [
        "surf_prod",
        "surf_decay",
        "sec_prod",
        "sec_decay",
        "sec_release",
        "field_endocytosis",
        "rec_prod",
        "rec_decay",
        "p_birth",
        "p_die",
        "vel",
    ]
    ofs = 0
    spans = {}
    for key in order:
        dim = ts.action_dims.get(key, 0)
        spans[key] = slice(ofs, ofs + dim)
        ofs += dim
    return spans, ofs


def test_reset_assigns_root_clone_and_parent_ids():
    env = _build_minimal_env()
    _, state = env.reset(jax.random.PRNGKey(3))
    pop = state.pops["A"]
    _assert_alive_metadata(pop)

    alive = np.array(pop.alive, dtype=bool)
    life_ids = np.array(pop.life_id, dtype=np.int32)
    clone_ids = np.array(pop.clone_id, dtype=np.int32)
    parent_ids = np.array(pop.parent_id, dtype=np.int32)

    assert np.all(parent_ids[alive] == -1)
    assert np.all(clone_ids[~alive] == -1)
    assert np.all(parent_ids[~alive] == -1)

    alive_life = life_ids[alive]
    alive_clone = clone_ids[alive]
    assert np.unique(alive_life).size == alive_life.size
    assert np.unique(alive_clone).size == alive_clone.size
    assert int(np.array(state.next_life_id)) == int(alive.sum())
    assert int(np.array(state.next_clone_id)) == int(alive.sum())


def test_life_id_increments_when_slot_is_reused():
    env = _build_minimal_env()
    _, state = env.reset(jax.random.PRNGKey(0))
    ts = env.type_static["A"]

    spans, total_dim = _action_offsets(ts)
    actions = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    certain_probability = jnp.asarray(1.0, dtype=jnp.float32)
    actions = actions.at[0, spans["p_die"]].set(certain_probability)
    actions = actions.at[1, spans["p_birth"]].set(certain_probability)

    next_state = env.step_core(state, {"A": actions})
    _assert_alive_metadata(next_state.pops["A"])
    life_before = state.pops["A"].life_id
    life_after = next_state.pops["A"].life_id
    clone_before = state.pops["A"].clone_id
    clone_after = next_state.pops["A"].clone_id
    parent_after = next_state.pops["A"].parent_id

    assert int(life_after[0]) == int(np.array(state.next_life_id))
    assert int(life_after[1]) == int(life_before[1])
    assert int(clone_after[0]) == int(clone_before[1])
    assert int(parent_after[0]) == int(life_before[1])
    assert bool(next_state.pops["A"].alive[0])
    assert bool(next_state.pops["A"].alive[1])
    assert int(np.array(next_state.next_life_id)) == int(np.array(state.next_life_id)) + 1
    assert int(np.array(next_state.next_clone_id)) == int(np.array(state.next_clone_id))


def test_life_id_stable_on_death_without_birth():
    env = _build_minimal_env()
    _, state = env.reset(jax.random.PRNGKey(1))
    ts = env.type_static["A"]

    spans, total_dim = _action_offsets(ts)
    actions = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions = actions.at[0, spans["p_die"]].set(1.0)

    next_state = env.step_core(state, {"A": actions})
    _assert_alive_metadata(next_state.pops["A"])
    life_before = state.pops["A"].life_id
    life_after = next_state.pops["A"].life_id

    assert int(life_after[0]) == int(life_before[0])
    assert not bool(next_state.pops["A"].alive[0])
    assert int(np.array(next_state.next_life_id)) == int(np.array(state.next_life_id))
    assert int(np.array(next_state.next_clone_id)) == int(np.array(state.next_clone_id))


def test_compute_gae_breaks_chain_on_life_id_change():
    rewards = jnp.array([[0.0], [1.0]], dtype=jnp.float32)
    values = jnp.array([[0.0], [10.0]], dtype=jnp.float32)
    value_last = jnp.array([0.0], dtype=jnp.float32)
    terminals = jnp.zeros((2, 1), dtype=jnp.bool_)
    life_ids = jnp.array([[0], [1]], dtype=jnp.int32)
    life_id_last = jnp.array([1], dtype=jnp.int32)

    adv, ret = compute_gae(
        rewards,
        values,
        value_last,
        terminals,
        life_ids,
        life_id_last,
        gamma=0.99,
        lam=0.95,
        terminate_dead=False,
    )
    assert jnp.allclose(adv[0, 0], 0.0, atol=1e-6)
    assert adv[1, 0] < 0.0
    assert jnp.allclose(ret[0, 0], values[0, 0], atol=1e-6)

    adv_same, _ = compute_gae(
        rewards,
        values,
        value_last,
        terminals,
        jnp.array([[0], [0]], dtype=jnp.int32),
        jnp.array([0], dtype=jnp.int32),
        gamma=0.99,
        lam=0.95,
        terminate_dead=False,
    )
    assert adv_same[0, 0] > 0.0
