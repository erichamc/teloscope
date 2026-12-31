# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import jax
import jax.numpy as jnp
import yaml

import biomarl.envs.adapter.marl_env as marl_env_module
from biomarl.envs.adapter.marl_env import (
    BioMAREnv,
    _RECEPTOR_INIT_EPS,
    _RECEPTOR_INIT_JITTER,
    _maximally_spaced_tf_means,
    _mutation_value_bounds,
    _neighbors_alive_0d,
    _sample_pinned_lifecycle_event,
)
from biomarl.envs.core.biochem_update import update_surface, update_secreted_internal, update_receptors
from biomarl.envs.core.exogenous import (
    _convolve_circular_1d_grouped,
    _convolve_circular_1d_roll,
    abs_deviation,
    compute_surface_density,
    time_signal,
)
from biomarl.envs.core.perturbations import apply_action_scale_mutations
from biomarl.config.schemas import (
    SpontaneousBirthCfg,
    IntRangeCfg,
    AliveClampCfg,
    TransientPopulationPulseCfg,
    WorldFieldPerturbationCfg,
    ExperimentCfg,
    BiophysicsCfg,
    SurfaceMechanicsCfg,
    WorldCfg,
    WorldFieldCfg,
    WorldFieldSolverCfg,
    AgentTypeCfg,
    InitialPlacementCfg,
    BiochemChannelsCfg,
    ContactCfg,
    ActionsCfg,
    ObservablesCfg,
    SusceptibilityCfg,
    SigmoidCfg,
    RewardsCfg,
    RewardsTermCfg,
    PhysicsCfg,
    TypePerturbationsCfg,
    StaticActionsCfg,
    ActionScaleMutationCfg,
    ExogenousCfg,
    ExogenousFunctionCfg,
    ExogenousSurfaceDensityCfg,
)
from biomarl.agents.policies.packer import RATE_ORDER, pack_actions
from biomarl.rewards.compose import compose_global_reward
from biomarl.utils.validate import validate_experiment

from ._config_utils import CONFIG_DIR, load_experiment_cfg

DEFAULT_SEED = 0
CERTAIN_PROBABILITY = 1.0


def _build_zero_actions(env: BioMAREnv):
    zero_actions = {}
    for t_name, ts in env.type_static.items():
        total_dim = int(sum(ts.action_dims.values()))
        zero_actions[t_name] = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    return zero_actions


def _action_spans(ts):
    order = [*RATE_ORDER, "p_birth", "p_differentiate", "p_die", "vel"]
    ofs = 0
    spans = {}
    for key in order:
        dim = int(ts.action_dims.get(key, 0))
        spans[key] = slice(ofs, ofs + dim)
        ofs += dim
    return spans, ofs


@pytest.mark.parametrize("cfg_name", ["quorum.yaml", "proliferation.yaml", "population_ratio_basic_environment.yaml"])
def test_environment_reset_and_step(cfg_name):
    exp_cfg = load_experiment_cfg(cfg_name)
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    obs_dict, state = env.reset(key)

    # Environment static checks
    assert env.world_static.dim == exp_cfg.world.dim
    assert env.types == list(exp_cfg.types.keys())
    assert set(obs_dict.keys()) == set(env.agents)

    for t_name, type_cfg in exp_cfg.types.items():
        ts = env.type_static[t_name]
        pop_state = state.pops[t_name]
        alive_mask = np.array(pop_state.alive)
        alive_count = int(alive_mask.sum())

        if type_cfg.min_initial is not None and type_cfg.max_initial is not None:
            low = type_cfg.min_initial
            high = type_cfg.max_initial
        elif type_cfg.init_count is not None:
            low = high = type_cfg.init_count
        else:
            low, high = 0, type_cfg.max_agents

        # Counts and shapes agree with config
        assert ts.N == type_cfg.max_agents
        assert low <= alive_count <= high
        if low == high:
            assert alive_count == low
        assert pop_state.biochem.tf.shape == (ts.N, type_cfg.biochem.tf_dim)

        # TF initialization matches per-type orthogonal basis
        tf_alive = np.array(pop_state.biochem.tf[alive_mask])
        expected_tf = np.array(env._type_tf_init[t_name])
        assert tf_alive.shape[0] == alive_count
        assert np.allclose(tf_alive, expected_tf, atol=1e-6)

        # Positions are within world bounds when spatial dimensions are present
        if ts.D > 0:
            world_size = np.array(env.world_static.size[:ts.D], dtype=np.float32)
            pos_alive = np.array(pop_state.pos[alive_mask])
            assert pos_alive.shape == (alive_count, ts.D)
            assert np.all(pos_alive >= 0.0)
            assert np.all(pos_alive <= world_size + 1e-5)

    # Construct zero actions and advance one step
    zero_actions = {}
    for t_name, ts in env.type_static.items():
        total_dim = int(sum(ts.action_dims.values()))
        zero_actions[t_name] = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)

    next_state = env.step_core(state, zero_actions)

    # Step index advances and state stays finite
    assert int(next_state.step_idx) == 1
    for t_name in env.types:
        pop_next = next_state.pops[t_name]
        for arr in (
            pop_next.pos,
            pop_next.vel,
            pop_next.biochem.surf,
            pop_next.biochem.sec,
            pop_next.biochem.rec,
            pop_next.biochem.rec_act,
            pop_next.biochem.tf,
        ):
            np_arr = np.array(arr)
            assert np.all(np.isfinite(np_arr)), f"Non-finite values in {t_name} state"

    fields = np.array(next_state.fields)
    assert np.all(np.isfinite(fields))

    pop_features = np.array(env.population_pack(next_state))
    assert pop_features.ndim == 1
    assert np.all(np.isfinite(pop_features))


def test_reset_randomizes_initial_renewal_timers_within_refractory_window():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 6
    type_cfg.min_initial = 6
    type_cfg.max_initial = 6
    type_cfg.init_count = None
    type_cfg.actions.proliferation.min_division_time = 12.0
    type_cfg.actions.proliferation.min_division_time_unit = "hour"
    type_cfg.actions.death.min_death_time = 5.0
    type_cfg.actions.death.min_death_time_unit = "hour"

    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)
    _, state_same = env.reset(key)
    _, state_other = env.reset(jax.random.PRNGKey(DEFAULT_SEED + 1))

    pop = state.pops["A"]
    alive = np.array(pop.alive, dtype=bool)
    division_elapsed = np.array(pop.division_elapsed)[alive]
    death_elapsed = np.array(pop.death_elapsed)[alive]

    assert division_elapsed.shape == (6,)
    assert death_elapsed.shape == (6,)
    assert np.all(division_elapsed >= 0.0)
    assert np.all(division_elapsed < 12.0 + 1e-6)
    assert np.all(death_elapsed >= 0.0)
    assert np.all(death_elapsed < 5.0 + 1e-6)
    assert float(division_elapsed.max() - division_elapsed.min()) > 1e-6
    assert float(death_elapsed.max() - death_elapsed.min()) > 1e-6

    np.testing.assert_allclose(
        np.array(state_same.pops["A"].division_elapsed),
        np.array(pop.division_elapsed),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(state_same.pops["A"].death_elapsed),
        np.array(pop.death_elapsed),
        atol=1e-6,
    )
    assert not np.allclose(
        np.array(state_other.pops["A"].division_elapsed)[alive],
        division_elapsed,
    )
    assert not np.allclose(
        np.array(state_other.pops["A"].death_elapsed)[alive],
        death_elapsed,
    )


def _build_tf_update_env(*, tf_update_alpha: float) -> BioMAREnv:
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
            tf_update_alpha=tf_update_alpha,
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(velocity=False, proliferation=False, death=False),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(validate_experiment(exp_cfg))


def _build_initial_placement_env(
    placement: InitialPlacementCfg,
    *,
    world_size=(4.0, 4.0),
    max_agents: int = 4,
    initial_agents: int | None = None,
) -> BioMAREnv:
    initial_agents = max_agents if initial_agents is None else initial_agents
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=max_agents,
        min_initial=initial_agents,
        max_initial=initial_agents,
        initial_placement=placement,
        physics=PhysicsCfg(stationary=False, vmax=10.0, drag=0.0, cell_radius=0.1),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(velocity=True, proliferation=False, death=False),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        biophysics=BiophysicsCfg(k_repulsion=0.0, k_adhesion=0.0, adhesion_pad=0.0),
        world=WorldCfg(dim=2, size=list(world_size), grid=[4, 4], boundary="clamp", fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(validate_experiment(exp_cfg))


def test_reset_respects_box_initial_placement():
    env = _build_initial_placement_env(
        InitialPlacementCfg(mode="box", min=[1.0, 0.5], max=[3.0, 2.5]),
    )

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pos = np.asarray(pop.pos)[np.asarray(pop.alive, dtype=bool)]

    assert np.all(pos[:, 0] >= 1.0)
    assert np.all(pos[:, 0] <= 3.0)
    assert np.all(pos[:, 1] >= 0.5)
    assert np.all(pos[:, 1] <= 2.5)


def test_reset_respects_point_initial_placement():
    env = _build_initial_placement_env(
        InitialPlacementCfg(mode="point", point=[2.0, 3.5]),
        max_agents=2,
    )

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pos = np.asarray(pop.pos)[np.asarray(pop.alive, dtype=bool)]

    np.testing.assert_allclose(pos, np.array([[2.0, 3.5], [2.0, 3.5]], dtype=np.float32), atol=1e-6)


def test_reset_respects_annulus_initial_placement():
    env = _build_initial_placement_env(
        InitialPlacementCfg(
            mode="annulus",
            center=[2.0, 2.0],
            radius_min=0.5,
            radius_max=1.5,
        ),
        max_agents=16,
    )

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pos = np.asarray(pop.pos)[np.asarray(pop.alive, dtype=bool)]
    dist = np.linalg.norm(pos - np.array([2.0, 2.0], dtype=np.float32), axis=1)

    assert np.all(dist >= 0.5 - 1e-5)
    assert np.all(dist <= 1.5 + 1e-5)


def test_reset_equal_box_initial_placement_uses_even_line_spacing():
    env = _build_initial_placement_env(
        InitialPlacementCfg(mode="box", min=[0.0, 0.5], max=[4.0, 0.5], spacing="equal"),
        max_agents=4,
    )

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pos = np.asarray(pop.pos)[np.asarray(pop.alive, dtype=bool)]

    expected = np.array(
        [[0.5, 0.5], [1.5, 0.5], [2.5, 0.5], [3.5, 0.5]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(pos, expected, atol=1e-6)


def test_reset_equal_annulus_initial_placement_uses_even_ring_spacing():
    env = _build_initial_placement_env(
        InitialPlacementCfg(
            mode="annulus",
            center=[2.0, 2.0],
            radius_min=1.0,
            radius_max=1.0,
            spacing="equal",
        ),
        max_agents=4,
    )

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pos = np.asarray(pop.pos)[np.asarray(pop.alive, dtype=bool)]
    dist = np.linalg.norm(pos - np.array([2.0, 2.0], dtype=np.float32), axis=1)

    np.testing.assert_allclose(dist, np.ones((4,), dtype=np.float32), atol=1e-6)
    assert len({tuple(np.round(row, 6)) for row in pos}) == 4


def test_reset_hex_annulus_initial_placement_is_closed_packed_disk_with_random_rotation():
    env = _build_initial_placement_env(
        InitialPlacementCfg(
            mode="annulus",
            center=[2.0, 2.0],
            radius_min=0.0,
            radius_max=1.5,
            spacing="hex",
        ),
        max_agents=37,
    )

    _, state_a = env.reset(jax.random.PRNGKey(0))
    _, state_b = env.reset(jax.random.PRNGKey(1))
    pos_a = np.asarray(state_a.pops["A"].pos)
    pos_b = np.asarray(state_b.pops["A"].pos)
    center = np.asarray([2.0, 2.0], dtype=np.float32)
    radii = np.linalg.norm(pos_a - center, axis=1)
    pairwise = np.linalg.norm(pos_a[:, None, :] - pos_a[None, :, :], axis=-1)
    nearest = np.partition(pairwise + np.eye(37, dtype=np.float32) * 100.0, 0, axis=1)[:, 0]

    assert np.sum(radii < 1.0e-6) == 1
    np.testing.assert_allclose(radii.max(), 1.5, atol=2.0e-6)
    np.testing.assert_allclose(nearest, np.full(37, 0.5), atol=2.0e-5)
    np.testing.assert_allclose(
        np.sort(np.linalg.norm(pos_b - center, axis=1)),
        np.sort(radii),
        atol=2.0e-6,
    )
    assert not np.allclose(pos_a, pos_b)


def test_reset_multiple_initial_placements_allocate_by_initialized_count_fraction():
    env = _build_initial_placement_env(
        InitialPlacementCfg(
            placements=[
                {
                    "mode": "box",
                    "min": [0.0, 0.5],
                    "max": [1.0, 0.5],
                    "fraction": 0.5,
                    "spacing": "equal",
                },
                {
                    "mode": "box",
                    "min": [3.0, 0.5],
                    "max": [4.0, 0.5],
                    "fraction": 0.5,
                    "spacing": "equal",
                },
            ],
        ),
        max_agents=8,
        initial_agents=6,
    )

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pos = np.asarray(pop.pos)[np.asarray(pop.alive, dtype=bool)]

    assert pos.shape[0] == 6
    assert np.sum(pos[:, 0] < 2.0) == 3
    assert np.sum(pos[:, 0] > 2.0) == 3
    np.testing.assert_allclose(pos[:, 1], np.full((6,), 0.5, dtype=np.float32), atol=1e-6)


def _build_point_type_cfg(name: str, point: list[float]) -> AgentTypeCfg:
    return AgentTypeCfg(
        name=name,
        max_agents=1,
        min_initial=1,
        max_initial=1,
        initial_placement=InitialPlacementCfg(mode="point", point=point),
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, cell_radius=0.1),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(velocity=False, proliferation=False, death=False),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )


def _build_point_symmetry_env(
    *,
    symmetry: str,
    points: dict[str, list[float]],
    world_size: list[float],
) -> BioMAREnv:
    dim = len(world_size)
    exp_cfg = ExperimentCfg(
        biophysics=BiophysicsCfg(k_repulsion=0.0, k_adhesion=0.0, adhesion_pad=0.0),
        world=WorldCfg(
            dim=dim,
            size=world_size,
            grid=[int(v) for v in world_size],
            boundary="clamp",
            fields={},
            symmetry=symmetry,
        ),
        types={name: _build_point_type_cfg(name, point) for name, point in points.items()},
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(validate_experiment(exp_cfg))


def _position_key(state, names: tuple[str, ...]) -> tuple[tuple[object, ...], ...]:
    positions = []
    for name in names:
        pop = state.pops[name]
        coords = tuple(float(np.asarray(pop.pos[0, axis])) for axis in range(pop.pos.shape[1]))
        positions.append((name, *coords))
    return tuple(sorted(positions))


def test_reset_symmetry_x_mirrors_all_initial_positions_consistently():
    env = _build_point_symmetry_env(
        symmetry="x",
        world_size=[4.0, 5.0],
        points={"A": [1.0, 1.0], "B": [2.0, 3.0]},
    )

    original = {
        ("A", 1.0, 1.0),
        ("B", 2.0, 3.0),
    }
    mirrored = {
        ("A", 1.0, 4.0),
        ("B", 2.0, 2.0),
    }
    expected = {tuple(sorted(original)), tuple(sorted(mirrored))}
    seen = set()
    for seed in range(16):
        _, state = env.reset(jax.random.PRNGKey(seed))
        positions_key = _position_key(state, ("A", "B"))
        assert positions_key in expected
        seen.add(positions_key)

    assert tuple(sorted(original)) in seen
    assert tuple(sorted(mirrored)) in seen


def test_reset_symmetry_y_mirrors_all_initial_positions_consistently():
    env = _build_point_symmetry_env(
        symmetry="y",
        world_size=[4.0, 5.0],
        points={"A": [1.0, 1.0], "B": [0.5, 3.0]},
    )

    original = {
        ("A", 1.0, 1.0),
        ("B", 0.5, 3.0),
    }
    mirrored = {
        ("A", 3.0, 1.0),
        ("B", 3.5, 3.0),
    }
    expected = {tuple(sorted(original)), tuple(sorted(mirrored))}
    seen = set()
    for seed in range(16):
        _, state = env.reset(jax.random.PRNGKey(seed))
        positions_key = _position_key(state, ("A", "B"))
        assert positions_key in expected
        seen.add(positions_key)

    assert tuple(sorted(original)) in seen
    assert tuple(sorted(mirrored)) in seen


def test_reset_symmetry_all_mirrors_each_dimension_independently():
    env = _build_point_symmetry_env(
        symmetry="all",
        world_size=[4.0, 5.0],
        points={"A": [1.0, 1.0], "B": [0.5, 3.0]},
    )

    expected = {
        tuple(sorted({("A", 1.0, 1.0), ("B", 0.5, 3.0)})),
        tuple(sorted({("A", 1.0, 4.0), ("B", 0.5, 2.0)})),
        tuple(sorted({("A", 3.0, 1.0), ("B", 3.5, 3.0)})),
        tuple(sorted({("A", 3.0, 4.0), ("B", 3.5, 2.0)})),
    }
    seen = set()
    for seed in range(64):
        _, state = env.reset(jax.random.PRNGKey(seed))
        positions_key = _position_key(state, ("A", "B"))
        assert positions_key in expected
        seen.add(positions_key)

    assert seen == expected


@pytest.mark.parametrize(
    "cfg_name",
    [
        "collective_chemo_gradient_directional_center_corner_environment.yaml",
        "collective_chemo_gradient_nondirectional_center_corner_environment.yaml",
    ],
)
def test_collective_chemo_center_corner_config_resets_as_intended(cfg_name):
    env = BioMAREnv(load_experiment_cfg(cfg_name))
    expected_boxes = {
        ("low", "low"),
        ("low", "high"),
        ("high", "low"),
        ("high", "high"),
    }
    seen_boxes = set()

    for seed in range(64):
        _, state = env.reset(jax.random.PRNGKey(seed))
        target_pop = state.pops["target"]
        target_pos = np.asarray(target_pop.pos)[np.asarray(target_pop.alive, dtype=bool)][0]
        target_key = tuple(float(round(value, 6)) for value in target_pos)
        assert target_key == (16.0, 16.0)

        nc_pop = state.pops["NC"]
        nc_pos = np.asarray(nc_pop.pos)[np.asarray(nc_pop.alive, dtype=bool)]
        coord_labels = []
        for axis in range(2):
            values = nc_pos[:, axis]
            if np.all(values >= 2.0) and np.all(values <= 8.0):
                coord_labels.append("low")
            elif np.all(values >= 24.0) and np.all(values <= 30.0):
                coord_labels.append("high")
            else:
                raise AssertionError(f"NC coordinate axis {axis} was not in an inset corner box: {values}")
        seen_boxes.add(tuple(coord_labels))

    assert seen_boxes == expected_boxes


def test_reset_symmetry_all_and_x_are_synonymous_in_1d():
    points = {"A": [2.0], "B": [3.0]}
    env_all = _build_point_symmetry_env(symmetry="all", world_size=[8.0], points=points)
    env_x = _build_point_symmetry_env(symmetry="x", world_size=[8.0], points=points)
    expected = {
        tuple(sorted({("A", 2.0), ("B", 3.0)})),
        tuple(sorted({("A", 6.0), ("B", 5.0)})),
    }

    seen = set()
    for seed in range(16):
        key = jax.random.PRNGKey(seed)
        _, state_all = env_all.reset(key)
        _, state_x = env_x.reset(key)
        all_key = _position_key(state_all, ("A", "B"))
        x_key = _position_key(state_x, ("A", "B"))
        assert all_key == x_key
        assert all_key in expected
        seen.add(all_key)

    assert seen == expected


def test_clamp_boundary_prevents_velocity_wraparound():
    env = _build_initial_placement_env(
        InitialPlacementCfg(mode="point", point=[2.0, 3.8]),
        max_agents=1,
    )
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    ts = env.type_static["A"]
    spans, total_dim = _action_spans(ts)
    actions = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions = actions.at[0, spans["vel"]].set(jnp.array([0.0, 10.0], dtype=jnp.float32))

    next_state = env.step_core(state, {"A": actions})
    pos = np.asarray(next_state.pops["A"].pos[0])

    np.testing.assert_allclose(pos, np.array([2.0, 3.9], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(next_state.pops["A"].vel[0], [0.0, 0.0], atol=1e-6)


def test_tf_update_alpha_actions_drive_tf_state_and_respect_pinning():
    env = _build_tf_update_env(tf_update_alpha=0.25)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    ts = env.type_static["A"]
    pop = state.pops["A"]
    alive_idx = int(np.flatnonzero(np.asarray(pop.alive))[0])
    dead_idx = int(np.flatnonzero(~np.asarray(pop.alive))[0])

    tf = pop.biochem.tf.at[:, :].set(jnp.array([[0.5, 0.5], [0.5, 0.5]], dtype=pop.biochem.tf.dtype))
    mutation = pop.mutation.replace(
        tf_mask=pop.mutation.tf_mask.at[alive_idx].set(jnp.array([False, True])),
        tf_val=pop.mutation.tf_val.at[alive_idx].set(jnp.array([0.0, 0.9], dtype=pop.mutation.tf_val.dtype)),
    )
    pop = pop.replace(biochem=pop.biochem.replace(tf=tf), mutation=mutation)
    state = state.replace(pops={"A": pop})

    spans, total_dim = _action_spans(ts)
    actions = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions = actions.at[alive_idx, spans["tf_dt"]].set(jnp.array([0.8, -0.8], dtype=jnp.float32))
    actions = actions.at[dead_idx, spans["tf_dt"]].set(jnp.array([0.8, 0.8], dtype=jnp.float32))
    actions = actions.at[dead_idx, spans["tf_sigma"]].set(jnp.array([1.0], dtype=jnp.float32))

    next_state = env.step_core(state, {"A": actions})
    tf_next = np.asarray(next_state.pops["A"].biochem.tf)
    np.testing.assert_allclose(tf_next[alive_idx], np.array([0.75, 0.9], dtype=np.float16), atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(tf_next[dead_idx], np.array([0.5, 0.5], dtype=np.float16), atol=1e-3, rtol=1e-3)


def test_tf_update_alpha_noise_uses_env_rng_scaled_by_alpha_cap():
    env = _build_tf_update_env(tf_update_alpha=0.25)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED + 1))
    ts = env.type_static["A"]
    pop = state.pops["A"]
    alive_idx = int(np.flatnonzero(np.asarray(pop.alive))[0])

    tf = pop.biochem.tf.at[:, :].set(jnp.array([[0.5, 0.5], [0.5, 0.5]], dtype=pop.biochem.tf.dtype))
    pop = pop.replace(biochem=pop.biochem.replace(tf=tf))
    state = state.replace(pops={"A": pop})

    spans, total_dim = _action_spans(ts)
    actions = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions = actions.at[alive_idx, spans["tf_sigma"]].set(jnp.array([1.0], dtype=jnp.float32))

    key_for_tf_noise, _ = jax.random.split(state.rng_key)
    tf_noise_key = jax.random.split(key_for_tf_noise, len(env.types))[0]
    expected_noise = np.asarray(jax.random.normal(tf_noise_key, (ts.N, ts.tf_dim), dtype=pop.biochem.tf.dtype))

    next_state = env.step_core(state, {"A": actions})
    tf_next = np.asarray(next_state.pops["A"].biochem.tf)
    expected_alive = np.clip(0.5 + 0.25 * expected_noise[alive_idx], 0.0, 1.0)
    np.testing.assert_allclose(tf_next[alive_idx], expected_alive, atol=1e-3, rtol=1e-3)


def test_tf_update_alpha_zero_preserves_internal_pack_tf_next_path():
    env = _build_tf_update_env(tf_update_alpha=0.0)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED + 2))
    ts = env.type_static["A"]
    pop = state.pops["A"]
    alive_idx = int(np.flatnonzero(np.asarray(pop.alive))[0])

    internal_tf = pop.biochem.tf.at[alive_idx].set(jnp.array([0.2, 0.8], dtype=pop.biochem.tf.dtype))
    actions = jnp.zeros((ts.N, int(sum(ts.action_dims.values()))), dtype=jnp.float32)

    next_state = env.step_core(
        state,
        {"A": actions},
        internal_pack={"A": {"tf_next": internal_tf, "rec_act": pop.biochem.rec_act}},
    )
    tf_next = np.asarray(next_state.pops["A"].biochem.tf)
    np.testing.assert_allclose(tf_next[alive_idx], np.array([0.2, 0.8], dtype=np.float16), atol=1e-3, rtol=1e-3)


def test_tf_update_alpha_zero_ignores_mismatched_internal_pack_tf_next_shape():
    env = _build_tf_update_env(tf_update_alpha=0.0)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED + 3))
    ts = env.type_static["A"]
    pop = state.pops["A"]
    alive_idx = int(np.flatnonzero(np.asarray(pop.alive))[0])

    bad_internal_tf = jnp.ones((ts.N, ts.tf_dim + 1), dtype=pop.biochem.tf.dtype)
    actions = jnp.zeros((ts.N, int(sum(ts.action_dims.values()))), dtype=jnp.float32)

    next_state = env.step_core(
        state,
        {"A": actions},
        internal_pack={"A": {"tf_next": bad_internal_tf, "rec_act": pop.biochem.rec_act}},
    )
    tf_next = np.asarray(next_state.pops["A"].biochem.tf)
    tf_prev = np.asarray(pop.biochem.tf)
    np.testing.assert_allclose(tf_next[alive_idx], tf_prev[alive_idx], atol=1e-3, rtol=1e-3)


def test_reward_signals_include_clone_ids_for_clone_rewards():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    signals = env._build_reward_signals(state)

    assert "clone_id" in signals
    for type_name in env.types:
        assert np.array_equal(
            np.array(signals["clone_id"][type_name]),
            np.array(state.pops[type_name].clone_id),
        )

    term = RewardsTermCfg(weight=1.0, scope="global", types=list(env.types))
    reward, _ = compose_global_reward({"clonal_diversity": term}, signals, env.types, env.agents)
    assert np.isfinite(float(reward))


def test_full_field_exponential_aggregation_is_a_jittable_global_environment_reward():
    exp_cfg = load_experiment_cfg("multicellular_plasticity_population_control_reference_environment.yaml")
    term = exp_cfg.rewards.terms["field_exponential"]
    term.scope = "global"
    term.field_aggregation = "full"
    term.weight = 2.0
    term.target = 0.0
    term.permissivity = 0.5
    exp_cfg.rewards.terms["proliferation"].weight = 0.0
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    stress_idx = env.world_static.field_names.index("stress")
    stress = jnp.concatenate(
        (
            jnp.zeros((5, 10), dtype=state.fields.dtype),
            jnp.ones((5, 10), dtype=state.fields.dtype),
        ),
        axis=0,
    )
    state = state.replace(fields=state.fields.at[stress_idx].set(stress))

    reward = jax.jit(lambda env_state: env._compute_global_reward(env_state))(state)
    expected = 2.0 * jnp.exp(-0.5 / 0.5)

    assert env._has_global_reward_terms
    assert jnp.allclose(reward, expected)


@pytest.mark.parametrize(
    "timing, expect_reset_any, expect_step_change",
    [
        ("initialized", True, False),
        ("during", False, True),
    ],
)
def test_mutation_timing_modes(timing, expect_reset_any, expect_step_change):
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    rec_group = exp_cfg.types["A"].perturbations.mutations.receptors
    assert rec_group is not None
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.timing = timing

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    def _select(mask_arr):
        return np.array(mask_arr)[:, candidate_idx]

    mask_reset = _select(state.pops["A"].mutation.rec_mask)
    assert bool(mask_reset.any()) == expect_reset_any

    next_state = env.step_core(state, zero_actions)
    mask_next = _select(next_state.pops["A"].mutation.rec_mask)
    changed = np.any(mask_next != mask_reset)

    assert changed == expect_step_change
    assert bool(mask_next.any()) == (expect_reset_any or expect_step_change)


@pytest.mark.parametrize(
    ("mode", "lower_scale", "upper_scale"),
    [
        ("lower quintile", 0.0, 0.2),
        ("upper quintile", 0.8, 1.0),
    ],
)
def test_mutation_quintile_modes(mode, lower_scale, upper_scale):
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    rec_group = exp_cfg.types["A"].perturbations.mutations.receptors
    assert rec_group is not None
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.mode = mode
    rec_group.timing = "during"

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    pop = state.pops["A"]
    alive_mask = pop.alive.astype(jnp.bool_)
    vmin, vmax = _mutation_value_bounds(pop.biochem.rec, ts.mut_rec_idx, alive_mask, True)
    vmin_np = np.array(vmin)
    vmax_np = np.array(vmax)

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    mask = np.array(next_pop.mutation.rec_mask)[:, candidate_idx]
    agent_idx, chan_pos = np.nonzero(mask)
    assert agent_idx.size > 0, "expected receptors to mutate under deterministic probabilities"

    rec_val = np.array(next_pop.mutation.rec_val)
    mutated_vals = rec_val[agent_idx, candidate_idx[chan_pos]]

    span = vmax_np - vmin_np
    lower_expected = vmin_np + lower_scale * span
    upper_expected = vmin_np + upper_scale * span

    # Allow small numerical slack due to floating point jitter.
    atol = 1e-6
    assert np.all(mutated_vals >= lower_expected[chan_pos] - atol)
    assert np.all(mutated_vals <= upper_expected[chan_pos] + atol)
    assert np.all(mutated_vals >= vmin_np[chan_pos] - atol)
    assert np.all(mutated_vals <= vmax_np[chan_pos] + atol)


def test_mutation_sampled_mode_respects_configured_min_max_range():
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    rec_group = exp_cfg.types["A"].perturbations.mutations.receptors
    assert rec_group is not None
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.mode = "sampled"
    rec_group.timing = "during"
    rec_group.min_value = 0.2
    rec_group.max_value = 0.35

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    mask = np.array(next_pop.mutation.rec_mask)[:, candidate_idx]
    agent_idx, chan_pos = np.nonzero(mask)
    assert agent_idx.size > 0, "expected receptors to mutate under deterministic probabilities"

    rec_val = np.array(next_pop.mutation.rec_val)
    mutated_vals = rec_val[agent_idx, candidate_idx[chan_pos]]
    assert np.all(mutated_vals >= 0.2 - 1e-6)
    assert np.all(mutated_vals <= 0.35 + 1e-6)


def test_mutation_event_assigns_new_clone_ids():
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 2
    type_cfg.max_initial = 2
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None

    rec_group = type_cfg.perturbations.mutations.receptors
    assert rec_group is not None
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.timing = "during"
    rec_group.proliferation_only = False

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    pop_before = state.pops["A"]
    clone_before = np.array(pop_before.clone_id)
    alive_before = np.array(pop_before.alive, dtype=bool)
    mask_before = np.array(pop_before.mutation.rec_mask)[:, candidate_idx]
    clone_start = int(np.array(state.next_clone_id))

    next_state = env.step_core(state, zero_actions)
    pop_after = next_state.pops["A"]
    clone_after = np.array(pop_after.clone_id)
    mask_after = np.array(pop_after.mutation.rec_mask)[:, candidate_idx]

    mutated_agents = np.logical_and(alive_before, np.any(mask_after & ~mask_before, axis=1))
    assert mutated_agents.any(), "expected deterministic receptor mutation events"

    assert np.all(clone_after[mutated_agents] != clone_before[mutated_agents])
    assert np.all(clone_after[mutated_agents] >= clone_start)
    assert np.unique(clone_after[mutated_agents]).size == int(mutated_agents.sum())
    assert int(np.array(next_state.next_clone_id)) == clone_start + int(mutated_agents.sum())


def test_mutation_proliferation_only_targets_newborns():
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 2
    type_cfg.max_initial = 2
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = CERTAIN_PROBABILITY

    rec_group = type_cfg.perturbations.mutations.receptors
    if rec_group is None:
        pytest.skip("configuration without receptor mutation channels")
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.proliferation_only = True

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    mask_before = np.array(pop.mutation.rec_mask)[:, candidate_idx]

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    mask_after = np.array(next_pop.mutation.rec_mask)[:, candidate_idx]

    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.any(), "expected proliferation births to occur with probability 1.0"
    assert np.all(mask_after[newborn_mask].any(axis=1)), "newborn agents should mutate deterministically"

    survivors = alive_before & alive_after
    if survivors.any():
        assert np.all(mask_after[survivors] == mask_before[survivors]), "pre-existing agents should not gain mutations"

    inactive = ~alive_after
    if inactive.any():
        assert not np.any(mask_after[inactive]), "dead or unused slots must remain unmutated"


def test_newborn_position_is_one_parent_radius_away():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=3, reducers=["mean"]),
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
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=2, size=[10.0, 10.0], grid=[1, 1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    ts = env.type_static["A"]

    pop = state.pops["A"]
    center = jnp.asarray([5.0, 5.0], dtype=pop.pos.dtype)
    pos = pop.pos.at[0].set(center).at[1].set(center + 1.0)
    pop = pop.replace(pos=pos)
    pops = dict(state.pops)
    pops["A"] = pop
    state = state.replace(pops=pops, cache=None)

    spans, total_dim = _action_spans(ts)
    actions = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions = actions.at[0, spans["p_birth"]].set(CERTAIN_PROBABILITY)

    next_state = env.step_core(state, {"A": actions})
    pop_next = next_state.pops["A"]

    alive_before = np.array(pop.alive, dtype=bool)
    alive_after = np.array(pop_next.alive, dtype=bool)
    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.sum() == 1

    child_idx = int(np.flatnonzero(newborn_mask)[0])
    parent_pos = np.array(pop.pos[0])
    child_pos = np.array(pop_next.pos[child_idx])
    expected_distance = float(np.array(pop.cell_radius[0]))
    world_size = np.asarray(exp_cfg.world.size[:2], dtype=np.float32)
    delta = (child_pos - parent_pos + 0.5 * world_size) % world_size - 0.5 * world_size
    distance = float(np.linalg.norm(delta))
    assert np.isclose(distance, expected_distance, atol=1e-6)


def test_same_type_newborn_position_clamps_at_nonwrapping_boundary():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(proliferation=True),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=2,
            size=[10.0, 10.0],
            boundary="clamp",
            grid=[1, 1],
            fields={},
            field_solver=WorldFieldSolverCfg(method="spectral_neumann"),
        ),
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"].replace(
        pos=state.pops["A"].pos.at[0].set(jnp.asarray([0.0, 5.0], dtype=jnp.float32))
    )

    pop_next, _, _, _ = env._realize_births_from_indices(
        pop,
        state.freelist["A"],
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
        jax.random.PRNGKey(1),
        state.next_life_id,
    )

    newborn_mask = np.asarray(pop_next.alive) & ~np.asarray(pop.alive)
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    child_pos = np.asarray(pop_next.pos[child_idx])
    assert child_pos[0] == pytest.approx(0.0)
    assert np.all(child_pos >= 0.0)
    assert np.all(child_pos <= np.asarray(exp_cfg.world.size))


@pytest.mark.parametrize(
    ("child_tf_mode", "child_state_count", "child_state_std", "expected_child_tf"),
    [
        ("random_by_agent", None, None, None),
        ("maximally_spaced_by_agent", 1, 0.0, np.array([0.5, 0.5])),
        ("orthogonal_by_type", None, None, "type_template"),
        ("random_by_type", None, None, "type_template"),
    ],
)
def test_differentiation_birth_creates_child_type(
    child_tf_mode,
    child_state_count,
    child_state_std,
    expected_child_tf,
):
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    type_a = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=True,
            differentiate=True,
            differentiate_targets=["B"],
            stem=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    type_b = AgentTypeCfg(
        name="B",
        max_agents=2,
        init_count=0,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode=child_tf_mode,
            tf_init_state_count=child_state_count,
            tf_init_state_std=child_state_std,
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_a, "B": type_b},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]

    components = {
        "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
        "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
    }
    actions = {"A": pack_actions(components, ts_a.action_dims)}

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_tf = jnp.asarray([2.0, 3.0], dtype=state.pops["A"].biochem.tf.dtype)
    parent_life_id = int(np.array(state.pops["A"].life_id[0]))
    parent_clone_id = int(np.array(state.pops["A"].clone_id[0]))
    pop_a = state.pops["A"]
    pop_a = pop_a.replace(biochem=pop_a.biochem.replace(tf=pop_a.biochem.tf.at[0].set(parent_tf)))
    state = state.replace(pops={**state.pops, "A": pop_a})

    next_state = env.step_core(state, actions)

    alive_a = np.array(next_state.pops["A"].alive, dtype=bool)
    alive_b_before = np.array(state.pops["B"].alive, dtype=bool)
    alive_b = np.array(next_state.pops["B"].alive, dtype=bool)
    assert alive_a.sum() == 1
    assert alive_b.sum() == 1
    assert np.array(next_state.birth_parent["A"]).sum() == 1
    child_idx = int(np.flatnonzero(alive_b & ~alive_b_before)[0])
    child_tf = np.array(next_state.pops["B"].biochem.tf[child_idx])
    assert np.all(child_tf >= 0.0)
    assert np.all(child_tf <= 1.0)
    assert not np.allclose(child_tf, np.array(parent_tf), atol=1e-6)
    if isinstance(expected_child_tf, str):
        assert expected_child_tf == "type_template"
        np.testing.assert_allclose(
            child_tf,
            np.array(state.tf_type_init["B"]),
            atol=1e-6,
        )
    elif expected_child_tf is not None:
        np.testing.assert_allclose(child_tf, expected_child_tf, atol=1e-3)
    assert int(np.array(next_state.pops["B"].clone_id[child_idx])) == parent_clone_id
    assert int(np.array(next_state.pops["B"].parent_id[child_idx])) == parent_life_id
    assert int(np.array(next_state.pops["B"].life_id[child_idx])) != parent_life_id
    assert int(np.array(next_state.next_life_id)) == int(np.array(state.next_life_id)) + 1
    assert int(np.array(next_state.next_clone_id)) == int(np.array(state.next_clone_id))


def test_perturbation_cross_type_birth_uses_target_type_template():
    type_a = _make_differentiate_test_type(
        "A",
        init_count=1,
        max_agents=1,
        proliferation=True,
        differentiate=True,
        differentiate_targets=["B"],
        stem=True,
    )
    type_a.perturbations.proliferation_prob = CERTAIN_PROBABILITY
    type_a.static_actions = StaticActionsCfg(differentiate={"B": 1.0})
    type_b = _make_differentiate_test_type("B", init_count=0, max_agents=1)
    type_b.biochem.tf_init_mode = "random_by_type"
    env = BioMAREnv(
        ExperimentCfg(
            world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
            types={"A": type_a, "B": type_b},
            rewards=RewardsCfg(terms={}),
        )
    )
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    next_state = env.step_core(state, _build_zero_actions(env))

    assert int(np.asarray(next_state.pops["B"].alive, dtype=bool).sum()) == 1
    np.testing.assert_allclose(
        np.asarray(next_state.pops["B"].biochem.tf[0]),
        np.asarray(state.tf_type_init["B"]),
        atol=1e-6,
    )


def test_cross_type_stem_birth_is_one_parent_radius_away():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[1, 1], fields={})
    type_a = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=True,
            differentiate=True,
            differentiate_targets=["B"],
            stem=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    type_b = AgentTypeCfg(
        name="B",
        max_agents=2,
        init_count=0,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_a, "B": type_b},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]

    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_pos = jnp.asarray([3.5, 7.25], dtype=state.pops["A"].pos.dtype)
    pop_a = state.pops["A"].replace(pos=state.pops["A"].pos.at[0].set(parent_pos))
    state = state.replace(pops={**state.pops, "A": pop_a})

    next_state = env.step_core(state, actions)

    alive_b_before = np.array(state.pops["B"].alive, dtype=bool)
    alive_b = np.array(next_state.pops["B"].alive, dtype=bool)
    child_idx = int(np.flatnonzero(alive_b & ~alive_b_before)[0])
    child_pos = np.array(next_state.pops["B"].pos[child_idx])
    expected_distance = float(np.array(state.pops["A"].cell_radius[0]))
    world_size = np.asarray(exp_cfg.world.size[:2], dtype=np.float32)
    delta = (child_pos - np.array(parent_pos) + 0.5 * world_size) % world_size - 0.5 * world_size
    distance = float(np.linalg.norm(delta))
    assert np.isclose(distance, expected_distance, atol=1e-6)


@pytest.mark.parametrize("split_parent_state", [False, True])
def test_cross_type_stem_newborn_position_clamps_at_nonwrapping_boundary(
    split_parent_state,
):
    shared_fields = (
        {"shared": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")}
        if split_parent_state
        else {}
    )
    parent_secreted = ["shared"] if split_parent_state else []
    child_secreted = ["shared"] if split_parent_state else []
    world = WorldCfg(
        dim=2,
        size=[10.0, 10.0],
        boundary="clamp",
        grid=[1, 1],
        fields=shared_fields,
        field_solver=WorldFieldSolverCfg(method="spectral_neumann"),
    )
    type_a = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=parent_secreted,
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=True,
            differentiate=True,
            differentiate_targets=["B"],
            secreted_release_channels=parent_secreted,
            stem=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    type_b = AgentTypeCfg(
        name="B",
        max_agents=1,
        init_count=0,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=child_secreted,
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(secreted_release_channels=child_secreted),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    env = BioMAREnv(
        ExperimentCfg(
            world=world,
            types={"A": type_a, "B": type_b},
            rewards=RewardsCfg(terms={}),
        )
    )
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop_parent = state.pops["A"].replace(
        pos=state.pops["A"].pos.at[0].set(jnp.asarray([0.0, 5.0], dtype=jnp.float32))
    )
    parent_idx = jnp.asarray([0], dtype=jnp.int32)
    parent_count = jnp.asarray(1, dtype=jnp.int32)
    rng = jax.random.PRNGKey(3)

    if split_parent_state:
        pop_next, _, _, _, _ = env._realize_cross_type_births_with_parent_split_from_indices(
            state.pops["B"],
            state.freelist["B"],
            pop_parent,
            parent_idx,
            parent_count,
            rng,
            state.next_life_id,
            parent_type="A",
            child_type="B",
            tf_type_init=state.tf_type_init["B"],
        )
    else:
        pop_next, _, _, _ = env._realize_cross_type_births_from_indices(
            state.pops["B"],
            state.freelist["B"],
            pop_parent,
            parent_idx,
            parent_count,
            rng,
            state.next_life_id,
            child_type="B",
            tf_type_init=state.tf_type_init["B"],
        )

    child_idx = int(np.flatnonzero(np.asarray(pop_next.alive))[0])
    child_pos = np.asarray(pop_next.pos[child_idx])
    assert child_pos[0] == pytest.approx(0.0)
    assert np.all(child_pos >= 0.0)
    assert np.all(child_pos <= np.asarray(world.size))


def _make_differentiate_test_type(
    name: str,
    *,
    init_count: int,
    max_agents: int = 3,
    proliferation: bool = False,
    differentiate: bool = False,
    differentiate_targets=None,
    stem: bool = False,
):
    return AgentTypeCfg(
        name=name,
        max_agents=max_agents,
        init_count=init_count,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=3),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=proliferation,
            differentiate=differentiate,
            differentiate_targets=list(differentiate_targets or ()),
            stem=stem,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )


def _make_observation_test_type(
    name: str,
    *,
    init_count: int,
    max_agents: int,
    observables,
    proliferation: bool = False,
    death: bool = False,
    differentiate: bool = False,
    differentiate_targets=None,
    stem: bool = False,
    perturbation_proliferation_prob: float = 0.0,
    sensing_noise=None,
    observation_mutation=None,
    policy_mutation=None,
    lifecycle_mutation=None,
):
    perturbation_kwargs = {
        "death_prob": 0.0,
        "proliferation_prob": perturbation_proliferation_prob,
    }
    if sensing_noise is not None:
        perturbation_kwargs["sensing_noise"] = {
            "feature_scales": dict(sensing_noise),
        }
    if observation_mutation is not None:
        perturbation_kwargs["mutations"] = {
            "observations": dict(observation_mutation),
        }
    if policy_mutation is not None:
        mutation_cfg = dict(perturbation_kwargs.get("mutations", {}))
        mutation_cfg["policy_mutation"] = dict(policy_mutation)
        perturbation_kwargs["mutations"] = mutation_cfg
    if lifecycle_mutation is not None:
        mutation_cfg = dict(perturbation_kwargs.get("mutations", {}))
        mutation_cfg["lifecycle"] = dict(lifecycle_mutation)
        perturbation_kwargs["mutations"] = mutation_cfg
    return AgentTypeCfg(
        name=name,
        max_agents=max_agents,
        init_count=init_count,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=max(2, max_agents)),
        observables=ObservablesCfg(features=list(observables)),
        actions=ActionsCfg(
            proliferation=proliferation,
            death=death,
            differentiate=differentiate,
            differentiate_targets=list(differentiate_targets or ()),
            stem=stem,
        ),
        perturbations=TypePerturbationsCfg(**perturbation_kwargs),
    )


def _make_action_scale_test_type(
    name: str,
    *,
    init_count: int,
    max_agents: int,
    action_scale=None,
    proliferation: bool = False,
    differentiate: bool = False,
    differentiate_targets=None,
    stem: bool = False,
    perturbation_proliferation_prob: float = 0.0,
):
    perturbation_kwargs = {
        "death_prob": 0.0,
        "proliferation_prob": perturbation_proliferation_prob,
    }
    if action_scale is not None:
        perturbation_kwargs["mutations"] = {"action_scale": dict(action_scale)}
    return AgentTypeCfg(
        name=name,
        max_agents=max_agents,
        init_count=init_count,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=["ligA"],
            secreted=[],
            receptors=[],
            tf_dim=2,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=max(2, max_agents)),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            surface_prod_channels=["ligA"],
            proliferation=proliferation,
            differentiate=differentiate,
            differentiate_targets=list(differentiate_targets or ()),
            stem=stem,
        ),
        perturbations=TypePerturbationsCfg(**perturbation_kwargs),
    )


def test_stem_mode_differentiate_uses_local_child_order_and_excludes_forbidden_types():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_differentiate_test_type(
                "A",
                init_count=1,
                proliferation=True,
                differentiate=True,
                differentiate_targets=["C"],
                stem=True,
            ),
            "B": _make_differentiate_test_type("B", init_count=0),
            "C": _make_differentiate_test_type("C", init_count=0),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    assert ts_a.action_dims["p_differentiate"] == 2
    assert ts_a.differentiate_child_types == ("A", "C")
    np.testing.assert_array_equal(np.asarray(ts_a.differentiate_child_indices), np.array([0, 2], dtype=np.int32))

    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, actions)

    assert int(np.asarray(next_state.pops["A"].alive, dtype=bool).sum()) == 1
    assert int(np.asarray(next_state.pops["B"].alive, dtype=bool).sum()) == 0
    assert int(np.asarray(next_state.pops["C"].alive, dtype=bool).sum()) == 1


def test_stem_mode_differentiate_zero_mass_falls_back_to_self_birth():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_differentiate_test_type(
                "A",
                init_count=1,
                proliferation=True,
                differentiate=True,
                differentiate_targets=["C"],
                stem=True,
            ),
            "B": _make_differentiate_test_type("B", init_count=0),
            "C": _make_differentiate_test_type("C", init_count=0),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 0.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, actions)

    assert int(np.asarray(next_state.pops["A"].alive, dtype=bool).sum()) == 2
    assert int(np.asarray(next_state.pops["B"].alive, dtype=bool).sum()) == 0
    assert int(np.asarray(next_state.pops["C"].alive, dtype=bool).sum()) == 0


def test_replacement_differentiate_nonself_removes_source_and_sets_signal():
    type_c = _make_differentiate_test_type("C", init_count=1, max_agents=2)
    type_c.biochem.tf_init_mode = "random_by_type"
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=2, size=[10.0, 10.0], grid=[1, 1], fields={}),
        types={
            "A": _make_differentiate_test_type(
                "A",
                init_count=1,
                max_agents=1,
                differentiate=True,
                differentiate_targets=["C"],
                stem=False,
            ),
            "B": _make_differentiate_test_type("B", init_count=0),
            "C": type_c,
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    assert ts_a.differentiate_child_types == ("A", "C")
    assert ts_a.differentiate_self_local_idx == 0

    actions = {
        "A": pack_actions(
            {
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_pos = jnp.asarray([3.5, 7.25], dtype=state.pops["A"].pos.dtype)
    pop_a = state.pops["A"].replace(pos=state.pops["A"].pos.at[0].set(parent_pos))
    state = state.replace(pops={**state.pops, "A": pop_a})
    alive_c_before = np.asarray(state.pops["C"].alive, dtype=bool)
    next_state = env.step_core(state, actions)

    assert int(np.asarray(next_state.pops["A"].alive, dtype=bool).sum()) == 0
    assert int(np.asarray(next_state.pops["B"].alive, dtype=bool).sum()) == 0
    assert int(np.asarray(next_state.pops["C"].alive, dtype=bool).sum()) == 2
    assert int(np.asarray(next_state.birth_parent["A"]).sum()) == 0
    assert int(np.asarray(next_state.differentiate_parent["A"]).sum()) == 1
    alive_c = np.asarray(next_state.pops["C"].alive, dtype=bool)
    child_idx = int(np.flatnonzero(alive_c & ~alive_c_before)[0])
    np.testing.assert_array_equal(
        np.asarray(next_state.pops["C"].pos[child_idx]),
        np.asarray(parent_pos),
    )
    np.testing.assert_allclose(
        np.asarray(next_state.pops["C"].biochem.tf[child_idx]),
        np.asarray(state.tf_type_init["C"]),
        atol=1e-6,
    )


def test_replacement_differentiate_self_choice_is_noop():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_differentiate_test_type(
                "A",
                init_count=1,
                max_agents=1,
                differentiate=True,
                differentiate_targets=["C"],
                stem=False,
            ),
            "C": _make_differentiate_test_type("C", init_count=0, max_agents=1),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    actions = {"A": pack_actions({"p_differentiate": jnp.array([[0.0, 0.0]], dtype=jnp.float32)}, ts_a.action_dims)}

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, actions)

    assert int(np.asarray(next_state.pops["A"].alive, dtype=bool).sum()) == 1
    assert int(np.asarray(next_state.pops["C"].alive, dtype=bool).sum()) == 0
    assert int(np.asarray(next_state.differentiate_parent["A"]).sum()) == 0


def test_birth_wins_over_replacement_differentiate():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_differentiate_test_type(
                "A",
                init_count=1,
                max_agents=2,
                proliferation=True,
                differentiate=True,
                differentiate_targets=["C"],
                stem=False,
            ),
            "C": _make_differentiate_test_type("C", init_count=0, max_agents=1),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, actions)

    assert int(np.asarray(next_state.pops["A"].alive, dtype=bool).sum()) == 2
    assert int(np.asarray(next_state.pops["C"].alive, dtype=bool).sum()) == 0
    assert int(np.asarray(next_state.birth_parent["A"]).sum()) == 1
    assert int(np.asarray(next_state.differentiate_parent["A"]).sum()) == 0


def test_replacement_differentiate_is_noop_when_target_is_full():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_differentiate_test_type(
                "A",
                init_count=1,
                max_agents=1,
                differentiate=True,
                differentiate_targets=["C"],
                stem=False,
            ),
            "C": _make_differentiate_test_type("C", init_count=1, max_agents=1),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    actions = {"A": pack_actions({"p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32)}, ts_a.action_dims)}

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, actions)

    assert int(np.asarray(next_state.pops["A"].alive, dtype=bool).sum()) == 1
    assert int(np.asarray(next_state.pops["C"].alive, dtype=bool).sum()) == 1
    assert int(np.asarray(next_state.differentiate_parent["A"]).sum()) == 0


def test_environment_noise_applies_per_grid_value_and_changes_each_step():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=2,
            size=[4.0, 4.0],
            grid=[4, 4],
            fields={
                "secA": WorldFieldCfg(
                    diffusion=0.0,
                    decay=0.0,
                    init="one",
                    environment_noise={"scale": 1.0},
                )
            },
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=1,
                observables=["field:secA"],
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    fields0 = np.array(state.fields[0], dtype=np.float32)
    assert np.all(fields0 >= 0.0)
    assert np.std(fields0) > 0.0

    _, state_repeat = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    np.testing.assert_allclose(fields0, np.array(state_repeat.fields[0], dtype=np.float32))

    next_state = env.step_core(state, zero_actions)
    fields1 = np.array(next_state.fields[0], dtype=np.float32)
    assert np.all(fields1 >= 0.0)
    assert not np.allclose(fields1, fields0)


def test_spatial_field_noise_is_reset_sampled_and_step_persistent():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=2,
            size=[8.0, 8.0],
            grid=[8, 8],
            fields={
                "secA": WorldFieldCfg(
                    diffusion=0.0,
                    decay=0.0,
                    init="one",
                    spatial_noise={"scale": 0.25, "kernel_size": 5},
                )
            },
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=1,
                observables=["field:secA"],
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    fields0 = np.array(state.fields[0], dtype=np.float32)
    factor0 = np.array(state.field_spatial_noise_factor[0], dtype=np.float32)
    assert np.mean(factor0) == pytest.approx(1.0, abs=0.01)
    assert np.std(factor0) == pytest.approx(0.25, abs=0.02)
    assert np.std(fields0) > 0.0
    np.testing.assert_allclose(fields0, factor0, rtol=1e-3, atol=1e-3)

    _, state_repeat = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    np.testing.assert_allclose(fields0, np.array(state_repeat.fields[0], dtype=np.float32))
    np.testing.assert_allclose(factor0, np.array(state_repeat.field_spatial_noise_factor[0], dtype=np.float32))

    _, state_other = env.reset(jax.random.PRNGKey(DEFAULT_SEED + 1))
    assert not np.allclose(fields0, np.array(state_other.fields[0], dtype=np.float32))

    next_state = state
    for _ in range(3):
        next_state = env.step_core(next_state, zero_actions)
    fields1 = np.array(next_state.fields[0], dtype=np.float32)
    factor1 = np.array(next_state.field_spatial_noise_factor[0], dtype=np.float32)
    np.testing.assert_allclose(factor1, factor0)
    np.testing.assert_allclose(fields1, fields0)


def test_spatial_field_noise_path_is_skipped_when_unconfigured(monkeypatch):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=2,
            size=[4.0, 4.0],
            grid=[4, 4],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=1,
                observables=["field:secA"],
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    assert env.world_static.has_spatial_noise is False

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("spatial noise path should be skipped")

    monkeypatch.setattr(env, "_sample_field_spatial_noise_factor", fail_if_called)
    monkeypatch.setattr(marl_env_module, "_apply_spatial_field_noise", fail_if_called)
    monkeypatch.setattr(marl_env_module, "_remove_spatial_field_noise", fail_if_called)

    zero_actions = _build_zero_actions(env)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    np.testing.assert_allclose(np.array(state.fields[0], dtype=np.float32), 1.0)
    np.testing.assert_allclose(np.array(state.field_spatial_noise_factor[0], dtype=np.float32), 1.0)

    next_state = env.step_core(state, zero_actions)
    np.testing.assert_allclose(np.array(next_state.fields[0], dtype=np.float32), 1.0)


def test_sensing_noise_is_deterministic_per_state_and_targets_configured_features():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=8,
                max_agents=8,
                observables=["field:secA", "population:count"],
                sensing_noise={"field:secA": 2.0},
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    obs1 = np.array(env._observe_pack(state)["A"], dtype=np.float32)
    obs2 = np.array(env._observe_pack(state)["A"], dtype=np.float32)
    np.testing.assert_allclose(obs1, obs2)
    assert np.std(obs1[:, 0]) > 0.0
    assert np.all(obs1[:, 0] >= 0.0)
    assert np.allclose(obs1[:, 1], 8.0)

    next_state = env.step_core(state, zero_actions)
    obs_next = np.array(env._observe_pack(next_state)["A"], dtype=np.float32)
    assert not np.allclose(obs_next[:, 0], obs1[:, 0])
    assert np.all(obs_next[:, 0] >= 0.0)
    assert np.allclose(obs_next[:, 1], obs1[:, 1])


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
def test_lognormal_observation_mutation_gain_distribution(dtype):
    sampler = marl_env_module._observation_mutation_sampler(
        "lognormal",
        jnp.array([0.4, 0.0, 1.0]),
        jnp.array([2, 0, 1]),
        dtype,
    )
    sample = jax.jit(lambda key: sampler(key, (100_000, 3)))
    key = jax.random.PRNGKey(DEFAULT_SEED)
    deltas = sample(key)
    np.testing.assert_array_equal(deltas, sample(key))
    gains = 1.0 + np.asarray(deltas, dtype=np.float32)
    assert np.all(np.isfinite(gains))
    assert np.all(gains > 0.0)
    np.testing.assert_allclose(gains.mean(axis=0), 1.0, atol=0.005)
    np.testing.assert_allclose(gains.std(axis=0), [0.5, 0.2, 0.0], atol=0.005)
    np.testing.assert_array_equal(gains[:, 2], 1.0)
    # Verify the intended right tail, beyond just a matching mean and variance.
    low, high = np.quantile(gains[:, 1], [0.025, 0.975])
    np.testing.assert_allclose([low, high], [0.66513, 1.44564], atol=0.01)
    assert abs(np.corrcoef(gains[:, 0], gains[:, 1])[0, 1]) < 0.02


@pytest.mark.parametrize("mode", ["gaussian", "lognormal", "scale"])
def test_observation_mutation_signed_features_and_disabled_channels(mode):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=1,
            size=[1.0],
            grid=[8],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=4,
                max_agents=4,
                observables=["self:vel:x", "field:secA", "population:count"],
                observation_mutation={
                    "mode": mode,
                    "feature_scales": {"self:vel:x": 0.4, "field:secA": 0.0},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            ),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pop = pop.replace(vel=jnp.array([[-2.0], [-1.0], [0.0], [1.0]], dtype=pop.vel.dtype))
    state = state.replace(pops={"A": pop}, cache=None)
    observe = jax.jit(env._observe_pack)
    obs = np.asarray(observe(state)["A"], dtype=np.float32)
    np.testing.assert_array_equal(obs, observe(state)["A"])
    gain = 1.0 + np.asarray(pop.mutation.obs_val[:, 0], dtype=np.float32)
    expected = np.array([-2.0, -1.0, 0.0, 1.0]) * gain
    if mode != "lognormal":
        expected = np.maximum(expected, 0.0)
    np.testing.assert_allclose(obs[:, 0], expected, rtol=0.001)
    np.testing.assert_allclose(obs[:, 1], 0.0 if mode == "scale" else 1.0)
    np.testing.assert_allclose(obs[:, 2], 4.0)
    np.testing.assert_array_equal(pop.mutation.obs_mask[:, 0], True)
    np.testing.assert_array_equal(pop.mutation.obs_mask[:, 1], mode == "scale")
    np.testing.assert_array_equal(pop.mutation.obs_mask[:, 2], False)


def test_observation_mutation_scale_mode_applies_knockout_and_fixed_scaling():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={
                "secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one"),
                "secB": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one"),
            },
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=8,
                max_agents=8,
                observables=["field:secA", "field:secB", "population:count"],
                observation_mutation={
                    "mode": "scale",
                    "feature_scales": {
                        "field:secA": 0.0,
                        "population:count": 0.5,
                    },
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    obs = np.array(env._observe_pack(state)["A"], dtype=np.float32)
    np.testing.assert_allclose(obs[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(obs[:, 1], 1.0, atol=1e-6)
    np.testing.assert_allclose(obs[:, 2], 4.0, atol=1e-6)

    obs_mask = np.array(state.pops["A"].mutation.obs_mask, dtype=bool)
    assert np.all(obs_mask[:, 0])
    assert not np.any(obs_mask[:, 1])
    assert np.all(obs_mask[:, 2])

    obs_val = np.array(state.pops["A"].mutation.obs_val, dtype=np.float32)
    np.testing.assert_allclose(obs_val[:, 0], -1.0, atol=1e-3)
    np.testing.assert_allclose(obs_val[:, 2], -0.5, atol=1e-3)


@pytest.mark.parametrize("mode", ["gaussian", "lognormal"])
def test_observation_mutation_during_assigns_new_clone_ids(mode):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=2,
                max_agents=2,
                observables=["field:secA"],
                observation_mutation={
                    "mode": mode,
                    "feature_scales": {"field:secA": 0.8},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "during",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    clone_before = np.array(state.pops["A"].clone_id)
    next_clone_before = int(np.array(state.next_clone_id))

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    obs_mask = np.array(next_pop.mutation.obs_mask)
    assert obs_mask.any()
    mutated_agents = np.any(obs_mask, axis=1)
    assert mutated_agents.any()
    assert np.all(np.array(next_pop.clone_id)[mutated_agents] != clone_before[mutated_agents])
    assert int(np.array(next_state.next_clone_id)) == next_clone_before + int(mutated_agents.sum())


def test_observation_mutation_scale_mode_during_assigns_new_clone_ids_and_updates_observations():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=2,
                max_agents=2,
                observables=["field:secA", "population:count"],
                observation_mutation={
                    "mode": "scale",
                    "feature_scales": {"field:secA": 0.0, "population:count": 0.5},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "during",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    clone_before = np.array(state.pops["A"].clone_id)
    next_clone_before = int(np.array(state.next_clone_id))

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    obs_mask = np.array(next_pop.mutation.obs_mask, dtype=bool)
    mutated_agents = np.any(obs_mask, axis=1)
    assert mutated_agents.any()
    assert np.all(np.array(next_pop.clone_id)[mutated_agents] != clone_before[mutated_agents])
    assert int(np.array(next_state.next_clone_id)) == next_clone_before + int(mutated_agents.sum())

    obs_next = np.array(env._observe_pack(next_state)["A"], dtype=np.float32)
    np.testing.assert_allclose(obs_next[:, 0], 0.0, atol=1e-6)
    np.testing.assert_allclose(obs_next[:, 1], 1.0, atol=1e-6)


@pytest.mark.parametrize("mode", ["gaussian", "lognormal"])
def test_observation_mutation_initialized_inherits_across_same_type_birth(mode):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=["field:secA"],
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                observation_mutation={
                    "mode": mode,
                    "feature_scales": {"field:secA": 1.0},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    parent_val = float(np.array(pop.mutation.obs_val[parent_idx, 0]))
    parent_clone = int(np.array(pop.clone_id[parent_idx]))
    assert bool(np.array(pop.mutation.obs_mask[parent_idx, 0]))

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.sum() == 1

    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop.mutation.obs_mask[child_idx, 0]))
    child_val = float(np.array(next_pop.mutation.obs_val[child_idx, 0]))
    assert np.isclose(child_val, parent_val, atol=1e-6)
    assert int(np.array(next_pop.clone_id[child_idx])) == parent_clone


def test_observation_mutation_scale_mode_initialized_inherits_and_resets_on_cross_type_birth():
    same_type_exp = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=["field:secA"],
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                observation_mutation={
                    "mode": "scale",
                    "feature_scales": {"field:secA": 0.0},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env_same = BioMAREnv(same_type_exp)
    zero_actions_same = _build_zero_actions(env_same)
    _, state_same = env_same.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop_same = state_same.pops["A"]
    parent_idx = int(np.flatnonzero(np.array(pop_same.alive, dtype=bool))[0])
    parent_val = float(np.array(pop_same.mutation.obs_val[parent_idx, 0]))
    parent_clone = int(np.array(pop_same.clone_id[parent_idx]))
    assert np.isclose(parent_val, -1.0, atol=1e-6)

    next_state_same = env_same.step_core(state_same, zero_actions_same)
    next_pop_same = next_state_same.pops["A"]
    newborn_mask = np.array(next_pop_same.alive, dtype=bool) & ~np.array(pop_same.alive, dtype=bool)
    assert newborn_mask.sum() == 1
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop_same.mutation.obs_mask[child_idx, 0]))
    assert np.isclose(float(np.array(next_pop_same.mutation.obs_val[child_idx, 0])), parent_val, atol=1e-6)
    assert int(np.array(next_pop_same.clone_id[child_idx])) == parent_clone

    cross_type_exp = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=1,
                observables=["field:secA"],
                proliferation=True,
                differentiate=True,
                differentiate_targets=["B"],
                stem=True,
                observation_mutation={
                    "mode": "scale",
                    "feature_scales": {"field:secA": 0.0},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            ),
            "B": _make_observation_test_type(
                "B",
                init_count=0,
                max_agents=1,
                observables=["field:secA"],
            ),
        },
        rewards=RewardsCfg(terms={}),
    )
    env_cross = BioMAREnv(cross_type_exp)
    ts_a = env_cross.type_static["A"]
    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }
    _, state_cross = env_cross.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_idx = int(np.flatnonzero(np.array(state_cross.pops["A"].alive, dtype=bool))[0])
    parent_clone = int(np.array(state_cross.pops["A"].clone_id[parent_idx]))
    assert bool(np.array(state_cross.pops["A"].mutation.obs_mask[parent_idx, 0]))

    next_state_cross = env_cross.step_core(state_cross, actions)
    child_idx = int(np.flatnonzero(np.array(next_state_cross.pops["B"].alive, dtype=bool))[0])
    assert int(np.array(next_state_cross.pops["B"].clone_id[child_idx])) == parent_clone
    assert not bool(np.array(next_state_cross.pops["B"].mutation.obs_mask[child_idx, 0]))
    assert np.isclose(float(np.array(next_state_cross.pops["B"].mutation.obs_val[child_idx, 0])), 0.0, atol=1e-6)


@pytest.mark.parametrize("mode", ["gaussian", "lognormal"])
def test_observation_mutation_resets_on_cross_type_birth(mode):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=1,
                observables=["field:secA"],
                proliferation=True,
                differentiate=True,
                differentiate_targets=["B"],
                stem=True,
                observation_mutation={
                    "mode": mode,
                    "feature_scales": {"field:secA": 1.0},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            ),
            "B": _make_observation_test_type(
                "B",
                init_count=0,
                max_agents=1,
                observables=["field:secA"],
            ),
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_idx = int(np.flatnonzero(np.array(state.pops["A"].alive, dtype=bool))[0])
    parent_clone = int(np.array(state.pops["A"].clone_id[parent_idx]))
    assert bool(np.array(state.pops["A"].mutation.obs_mask[parent_idx, 0]))

    next_state = env.step_core(state, actions)
    child_idx = int(np.flatnonzero(np.array(next_state.pops["B"].alive, dtype=bool))[0])
    assert int(np.array(next_state.pops["B"].clone_id[child_idx])) == parent_clone
    assert not bool(np.array(next_state.pops["B"].mutation.obs_mask[child_idx, 0]))
    assert np.isclose(float(np.array(next_state.pops["B"].mutation.obs_val[child_idx, 0])), 0.0, atol=1e-6)


@pytest.mark.parametrize(
    "allow_remutation, expect_new_clone",
    [
        (False, False),
        (True, True),
    ],
)
def test_observation_mutation_scale_mode_growth_timing_respects_allow_remutation(allow_remutation, expect_new_clone):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=["field:secA"],
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                observation_mutation={
                    "mode": "scale",
                    "feature_scales": {"field:secA": 0.2},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "growth",
                    "allow_remutation": allow_remutation,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    inherited_val = np.asarray(-0.8, dtype=np.array(pop.mutation.obs_val).dtype)
    parent_clone = int(np.array(pop.clone_id[parent_idx]))

    pop = pop.replace(
        mutation=pop.mutation.replace(
            obs_mask=pop.mutation.obs_mask.at[parent_idx, 0].set(True),
            obs_val=pop.mutation.obs_val.at[parent_idx, 0].set(inherited_val),
        ),
    )
    state = state.replace(pops={**state.pops, "A": pop})

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    newborn_mask = np.array(next_pop.alive, dtype=bool) & ~alive_before
    assert newborn_mask.sum() == 1
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop.mutation.obs_mask[child_idx, 0]))
    assert np.isclose(float(np.array(next_pop.mutation.obs_val[child_idx, 0])), -0.8, atol=1e-3)
    child_clone = int(np.array(next_pop.clone_id[child_idx]))
    if expect_new_clone:
        assert child_clone != parent_clone
    else:
        assert child_clone == parent_clone


def test_policy_mutation_initialized_assigns_seed_and_scale():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=2,
                max_agents=2,
                observables=[],
                policy_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.2,
                    "scale_max": 0.2,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive = np.array(pop.alive, dtype=bool)
    assert alive.any()
    assert np.all(np.array(pop.mutation.policy.active)[alive])
    assert np.all(np.array(pop.mutation.policy.seed)[alive] > 0)
    np.testing.assert_allclose(np.array(pop.mutation.policy.scale)[alive], 0.2, atol=1e-4)


def test_action_scale_mutation_initialized_assigns_multiplier():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_action_scale_test_type(
                "A",
                init_count=2,
                max_agents=2,
                action_scale={
                    "targets": {"surface_prod": ["ligA"]},
                    "std": 0.0,
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive = np.array(pop.alive, dtype=bool)
    assert alive.any()
    action_scale = pop.mutation.action_scale
    assert np.all(np.array(action_scale.surface_prod_mask)[alive, 0])
    np.testing.assert_allclose(
        np.array(action_scale.surface_prod_val)[alive, 0],
        1.0,
        atol=1e-4,
    )


def test_action_scale_mutation_scales_static_field_endocytosis():
    exp_cfg = load_experiment_cfg("endocytosis.yaml")
    exp_cfg.types["cell"].static_actions = StaticActionsCfg(field_endocytosis={"chemo": 0.5})
    exp_cfg.types["cell"].perturbations.mutations.action_scale = ActionScaleMutationCfg(
        targets={"field_endocytosis": ["chemo"]},
        std=0.2,
        per_agent_prob=1.0,
        per_step_prob=1.0,
        timing="initialized",
    )
    exp_cfg = validate_experiment(exp_cfg)
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)
    ts = env.type_static["cell"]
    pop = state.pops["cell"]
    alive = np.array(pop.alive, dtype=bool)
    first_alive = int(np.flatnonzero(alive)[0])
    multiplier = float(np.array(pop.mutation.action_scale.field_endocytosis_val[first_alive, 0]))
    assert bool(np.array(pop.mutation.action_scale.field_endocytosis_mask[first_alive, 0]))

    initial_value = 5.0
    state = state.replace(fields=jnp.full_like(state.fields, initial_value))
    next_state = env.step_core(state, _build_zero_actions(env))

    expected_rate = max(0.0, 0.5 * multiplier)
    expected_field = max(0.0, initial_value - expected_rate * initial_value * ts.dt)
    assert float(next_state.endocytosis_rates["cell"][first_alive, 0]) == pytest.approx(expected_rate, rel=1e-3)
    assert float(next_state.fields[0]) == pytest.approx(expected_field, rel=1e-3)


def test_action_scale_mutation_initialized_inherits_same_type_birth_and_resets_on_cross_type_birth():
    action_scale_cfg = {
        "targets": {"surface_prod": ["ligA"]},
        "std": 0.0,
        "per_agent_prob": 1.0,
        "per_step_prob": 1.0,
        "timing": "initialized",
    }
    same_type_exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_action_scale_test_type(
                "A",
                init_count=1,
                max_agents=2,
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                action_scale=action_scale_cfg,
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env_same = BioMAREnv(same_type_exp)
    zero_actions_same = _build_zero_actions(env_same)
    _, state_same = env_same.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop_same = state_same.pops["A"]
    parent_idx = int(np.flatnonzero(np.array(pop_same.alive, dtype=bool))[0])
    parent_val = float(np.array(pop_same.mutation.action_scale.surface_prod_val[parent_idx, 0]))
    parent_clone = int(np.array(pop_same.clone_id[parent_idx]))

    next_state_same = env_same.step_core(state_same, zero_actions_same)
    next_pop_same = next_state_same.pops["A"]
    newborn_mask = np.array(next_pop_same.alive, dtype=bool) & ~np.array(pop_same.alive, dtype=bool)
    assert newborn_mask.sum() == 1
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop_same.mutation.action_scale.surface_prod_mask[child_idx, 0]))
    assert float(np.array(next_pop_same.mutation.action_scale.surface_prod_val[child_idx, 0])) == pytest.approx(parent_val)
    assert int(np.array(next_pop_same.clone_id[child_idx])) == parent_clone

    cross_type_exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_action_scale_test_type(
                "A",
                init_count=1,
                max_agents=1,
                proliferation=True,
                differentiate=True,
                differentiate_targets=["B"],
                stem=True,
                action_scale=action_scale_cfg,
            ),
            "B": _make_action_scale_test_type(
                "B",
                init_count=0,
                max_agents=1,
            ),
        },
        rewards=RewardsCfg(terms={}),
    )
    env_cross = BioMAREnv(cross_type_exp)
    ts_a = env_cross.type_static["A"]
    actions = {
        "A": pack_actions(
            {
                "surf_prod": jnp.zeros((1, 1), dtype=jnp.float32),
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }
    _, state_cross = env_cross.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_idx = int(np.flatnonzero(np.array(state_cross.pops["A"].alive, dtype=bool))[0])
    parent_clone = int(np.array(state_cross.pops["A"].clone_id[parent_idx]))
    assert bool(np.array(state_cross.pops["A"].mutation.action_scale.surface_prod_mask[parent_idx, 0]))

    next_state_cross = env_cross.step_core(state_cross, actions)
    child_idx = int(np.flatnonzero(np.array(next_state_cross.pops["B"].alive, dtype=bool))[0])
    assert int(np.array(next_state_cross.pops["B"].clone_id[child_idx])) == parent_clone
    assert next_state_cross.pops["B"].mutation.action_scale.surface_prod_mask.shape[1] == 0
    assert next_state_cross.pops["B"].mutation.action_scale.surface_prod_val.shape[1] == 0


def test_action_scale_mutation_during_assigns_new_clone_ids():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_action_scale_test_type(
                "A",
                init_count=2,
                max_agents=2,
                action_scale={
                    "targets": {"surface_prod": ["ligA"]},
                    "std": 0.0,
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "during",
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    clone_before = np.array(state.pops["A"].clone_id)
    next_clone_before = int(np.array(state.next_clone_id))

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    mutated_agents = np.array(next_pop.mutation.action_scale.surface_prod_mask[:, 0], dtype=bool)
    assert mutated_agents.any()
    assert np.all(np.array(next_pop.clone_id)[mutated_agents] != clone_before[mutated_agents])
    assert int(np.array(next_state.next_clone_id)) == next_clone_before + int(mutated_agents.sum())


@pytest.mark.parametrize(
    "allow_remutation, expect_remutation",
    [
        (False, False),
        (True, True),
    ],
)
def test_action_scale_mutation_growth_timing_can_remutate_inherited_state(allow_remutation, expect_remutation):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_action_scale_test_type(
                "A",
                init_count=1,
                max_agents=2,
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                action_scale={
                    "targets": {"surface_prod": ["ligA"]},
                    "std": 0.0,
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "growth",
                    "allow_remutation": allow_remutation,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    parent_clone = int(np.array(pop.clone_id[parent_idx]))
    inherited_val = np.asarray(0.9, dtype=np.array(pop.mutation.action_scale.surface_prod_val).dtype)
    pop = pop.replace(
        mutation=pop.mutation.replace(
            action_scale=pop.mutation.action_scale.replace(
                surface_prod_mask=pop.mutation.action_scale.surface_prod_mask.at[parent_idx, 0].set(True),
                surface_prod_val=pop.mutation.action_scale.surface_prod_val.at[parent_idx, 0].set(inherited_val),
            )
        )
    )
    state = state.replace(pops={**state.pops, "A": pop})

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    newborn_mask = np.array(next_pop.alive, dtype=bool) & ~alive_before
    assert newborn_mask.sum() == 1
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    child_val = float(np.array(next_pop.mutation.action_scale.surface_prod_val[child_idx, 0]))
    child_clone = int(np.array(next_pop.clone_id[child_idx]))
    assert bool(np.array(next_pop.mutation.action_scale.surface_prod_mask[child_idx, 0]))
    if expect_remutation:
        assert child_val == pytest.approx(1.0, abs=1e-4)
        assert child_clone != parent_clone
    else:
        assert child_val == pytest.approx(float(inherited_val), abs=1e-6)
        assert child_clone == parent_clone


def test_action_scale_mutation_allow_remutation_draws_independent_channels():
    mask = jnp.ones((128, 3), dtype=jnp.bool_)
    vals = jnp.ones((128, 3), dtype=jnp.float16)

    _, _, hits = apply_action_scale_mutations(
        jax.random.PRNGKey(DEFAULT_SEED),
        mask,
        vals,
        jnp.arange(3, dtype=jnp.int32),
        std=0.0,
        per_step_prob=1.0,
        per_agent_prob=0.5,
        allow_remutation=True,
    )

    hits_np = np.array(hits, dtype=bool)
    assert hits_np.shape == (128, 3)
    assert np.any(hits_np[:, 0] != hits_np[:, 1])


def test_lifecycle_mutation_initialized_pins_birth_and_death_actions():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=[],
                proliferation=True,
                death=True,
                lifecycle_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "p_birth": 1.0,
                    "p_die": 0.0,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["A"]
    actions = _build_zero_actions(env)
    spans, _ = _action_spans(ts)
    actions["A"] = actions["A"].at[:, spans["p_die"]].set(CERTAIN_PROBABILITY)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    np.testing.assert_array_equal(
        np.array(pop.mutation.lifecycle_mask[parent_idx], dtype=bool),
        np.array([True, True], dtype=bool),
    )
    np.testing.assert_allclose(
        np.array(pop.mutation.lifecycle_val[parent_idx], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )

    next_state = env.step_core(state, actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    assert alive_after.sum() == 2
    assert alive_after[parent_idx]

    child_idx = int(np.flatnonzero(alive_after & ~alive_before)[0])
    np.testing.assert_array_equal(
        np.array(next_pop.mutation.lifecycle_mask[child_idx], dtype=bool),
        np.array([True, True], dtype=bool),
    )
    np.testing.assert_allclose(
        np.array(next_pop.mutation.lifecycle_val[child_idx], dtype=np.float32),
        np.array([1.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    assert int(np.array(next_pop.clone_id[child_idx])) == int(np.array(pop.clone_id[parent_idx]))


def test_fractional_lifecycle_pin_samples_probability_only_for_mutants():
    mutant_count = 8192
    actions = jnp.concatenate(
        (
            jnp.full((mutant_count,), 0.25, dtype=jnp.float32),
            jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        )
    )
    lifecycle_mask = jnp.concatenate(
        (
            jnp.ones((mutant_count,), dtype=jnp.bool_),
            jnp.zeros((2,), dtype=jnp.bool_),
        )
    )

    events = np.asarray(
        _sample_pinned_lifecycle_event(
            actions,
            lifecycle_mask,
            jax.random.PRNGKey(DEFAULT_SEED),
        ),
        dtype=bool,
    )

    assert events[:mutant_count].mean() == pytest.approx(0.25, abs=0.02)
    np.testing.assert_array_equal(events[-2:], np.asarray([False, True]))


def test_fractional_lifecycle_birth_pin_drives_eligible_environment_births():
    initial_count = 128
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=initial_count,
                max_agents=2 * initial_count,
                observables=[],
                proliferation=True,
                lifecycle_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "p_birth": 0.25,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    assert env._lifecycle_mutation_rng_types == ("A",)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, _build_zero_actions(env))
    births = int(np.asarray(next_state.pops["A"].alive_count)) - initial_count

    assert births / initial_count == pytest.approx(0.25, abs=0.12)


def test_fractional_lifecycle_death_pin_supports_death_only_types():
    initial_count = 128
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=initial_count,
                max_agents=initial_count,
                observables=[],
                death=True,
                lifecycle_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "p_die": 0.25,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    assert env._policy_lifecycle_rng_types == ()
    assert env._lifecycle_mutation_rng_types == ("A",)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, _build_zero_actions(env))
    deaths = initial_count - int(np.asarray(next_state.pops["A"].alive_count))

    assert deaths / initial_count == pytest.approx(0.25, abs=0.12)


def test_lifecycle_mutation_zero_death_action_preserves_susceptibility_death():
    sus = SusceptibilityCfg(field={"tox": SigmoidCfg(midpoint=-10.0, steepness=10.0)})
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"tox": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=[],
                proliferation=True,
                death=True,
                lifecycle_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "p_birth": 1.0,
                    "p_die": 0.0,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    exp_cfg.types["A"].susceptibility = sus
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["A"]
    actions = _build_zero_actions(env)
    spans, _ = _action_spans(ts)
    actions["A"] = actions["A"].at[:, spans["p_die"]].set(CERTAIN_PROBABILITY)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = env.step_core(state, actions)

    alive_after = np.array(next_state.pops["A"].alive, dtype=bool)
    assert alive_after.sum() == 0


def test_policy_mutation_during_assigns_new_clone_ids():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=2,
                max_agents=2,
                observables=[],
                policy_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "during",
                    "scale_min": 0.3,
                    "scale_max": 0.3,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    clone_before = np.array(state.pops["A"].clone_id)
    next_clone_before = int(np.array(state.next_clone_id))

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    mutated_agents = np.array(next_pop.mutation.policy.active, dtype=bool)
    assert mutated_agents.any()
    assert np.all(np.array(next_pop.clone_id)[mutated_agents] != clone_before[mutated_agents])
    assert int(np.array(next_state.next_clone_id)) == next_clone_before + int(mutated_agents.sum())


def test_policy_mutation_initialized_inherits_same_type_birth_and_resets_on_cross_type_birth():
    same_type_exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=[],
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                policy_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.4,
                    "scale_max": 0.4,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env_same = BioMAREnv(same_type_exp)
    zero_actions_same = _build_zero_actions(env_same)
    _, state_same = env_same.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop_same = state_same.pops["A"]
    parent_idx = int(np.flatnonzero(np.array(pop_same.alive, dtype=bool))[0])
    parent_seed = int(np.array(pop_same.mutation.policy.seed[parent_idx]))
    parent_scale = float(np.array(pop_same.mutation.policy.scale[parent_idx]))
    parent_clone = int(np.array(pop_same.clone_id[parent_idx]))

    next_state_same = env_same.step_core(state_same, zero_actions_same)
    next_pop_same = next_state_same.pops["A"]
    newborn_mask = np.array(next_pop_same.alive, dtype=bool) & ~np.array(pop_same.alive, dtype=bool)
    assert newborn_mask.sum() == 1
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop_same.mutation.policy.active[child_idx]))
    assert int(np.array(next_pop_same.mutation.policy.seed[child_idx])) == parent_seed
    assert np.isclose(float(np.array(next_pop_same.mutation.policy.scale[child_idx])), parent_scale, atol=1e-6)
    assert int(np.array(next_pop_same.clone_id[child_idx])) == parent_clone

    cross_type_exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=1,
                observables=[],
                proliferation=True,
                differentiate=True,
                differentiate_targets=["B"],
                stem=True,
                policy_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.4,
                    "scale_max": 0.4,
                },
            ),
            "B": _make_observation_test_type(
                "B",
                init_count=0,
                max_agents=1,
                observables=[],
            ),
        },
        rewards=RewardsCfg(terms={}),
    )
    env_cross = BioMAREnv(cross_type_exp)
    ts_a = env_cross.type_static["A"]
    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }
    _, state_cross = env_cross.reset(jax.random.PRNGKey(DEFAULT_SEED))
    parent_idx = int(np.flatnonzero(np.array(state_cross.pops["A"].alive, dtype=bool))[0])
    parent_clone = int(np.array(state_cross.pops["A"].clone_id[parent_idx]))
    assert bool(np.array(state_cross.pops["A"].mutation.policy.active[parent_idx]))

    next_state_cross = env_cross.step_core(state_cross, actions)
    child_idx = int(np.flatnonzero(np.array(next_state_cross.pops["B"].alive, dtype=bool))[0])
    assert int(np.array(next_state_cross.pops["B"].clone_id[child_idx])) == parent_clone
    assert not bool(np.array(next_state_cross.pops["B"].mutation.policy.active[child_idx]))
    assert int(np.array(next_state_cross.pops["B"].mutation.policy.seed[child_idx])) == 0
    assert np.isclose(float(np.array(next_state_cross.pops["B"].mutation.policy.scale[child_idx])), 0.0, atol=1e-6)


@pytest.mark.parametrize(
    "allow_remutation, expect_remutation",
    [
        (False, False),
        (True, True),
    ],
)
def test_policy_mutation_growth_timing_can_remutate_inherited_state(allow_remutation, expect_remutation):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=[],
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                policy_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "growth",
                    "allow_remutation": allow_remutation,
                    "scale_min": 0.2,
                    "scale_max": 0.2,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    inherited_seed = np.asarray(17, dtype=np.array(pop.mutation.policy.seed).dtype)
    inherited_scale = np.asarray(0.9, dtype=np.array(pop.mutation.policy.scale).dtype)
    parent_clone = int(np.array(pop.clone_id[parent_idx]))

    pop = pop.replace(
        mutation=pop.mutation.replace(
            policy=pop.mutation.policy.replace(
                active=pop.mutation.policy.active.at[parent_idx].set(True),
                seed=pop.mutation.policy.seed.at[parent_idx].set(inherited_seed),
                scale=pop.mutation.policy.scale.at[parent_idx].set(inherited_scale),
            ),
        ),
    )
    state = state.replace(pops={**state.pops, "A": pop})

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    newborn_mask = np.array(next_pop.alive, dtype=bool) & ~alive_before
    assert newborn_mask.sum() == 1
    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop.mutation.policy.active[child_idx]))
    child_seed = int(np.array(next_pop.mutation.policy.seed[child_idx]))
    child_scale = float(np.array(next_pop.mutation.policy.scale[child_idx]))
    child_clone = int(np.array(next_pop.clone_id[child_idx]))
    if expect_remutation:
        assert child_seed != int(inherited_seed)
        assert np.isclose(child_scale, 0.2, atol=1e-4)
        assert child_clone != parent_clone
    else:
        assert child_seed == int(inherited_seed)
        assert np.isclose(child_scale, float(inherited_scale), atol=1e-6)
        assert child_clone == parent_clone

def test_mutation_growth_timing_targets_newborns():
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 2
    type_cfg.max_initial = 2
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = CERTAIN_PROBABILITY

    rec_group = type_cfg.perturbations.mutations.receptors
    if rec_group is None:
        pytest.skip("configuration without receptor mutation channels")
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.timing = "growth"
    rec_group.proliferation_only = False

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    mask_before = np.array(pop.mutation.rec_mask)[:, candidate_idx]

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    mask_after = np.array(next_pop.mutation.rec_mask)[:, candidate_idx]

    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.any(), "expected proliferation births to occur with probability 1.0"
    assert np.all(mask_after[newborn_mask].any(axis=1)), "newborn agents should mutate deterministically"

    survivors = alive_before & alive_after
    if survivors.any():
        assert np.all(mask_after[survivors] == mask_before[survivors]), "pre-existing agents should not gain mutations"

    inactive = ~alive_after
    if inactive.any():
        assert not np.any(mask_after[inactive]), "dead or unused slots must remain unmutated"


def test_mutation_growth_timing_targets_policy_newborns():
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 2
    type_cfg.max_initial = 2
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None

    rec_group = type_cfg.perturbations.mutations.receptors
    if rec_group is None:
        pytest.skip("configuration without receptor mutation channels")
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.timing = "growth"
    rec_group.proliferation_only = False
    rec_group.mode = "sampled"
    rec_group.min_value = 0.1
    rec_group.max_value = 0.2

    env = BioMAREnv(exp_cfg)
    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    spans, total_dim = _action_spans(ts)
    actions_arr = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions_arr = actions_arr.at[:, spans["p_birth"]].set(CERTAIN_PROBABILITY)
    actions = {"A": actions_arr}
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    mask_before = np.array(pop.mutation.rec_mask)[:, candidate_idx]

    next_state = env.step_core(state, actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.any(), "expected policy proliferation births to occur"

    mask_after = np.array(next_pop.mutation.rec_mask)[:, candidate_idx]
    vals_after = np.array(next_pop.mutation.rec_val)[:, candidate_idx]
    assert np.all(mask_after[newborn_mask].any(axis=1)), "policy newborn agents should mutate deterministically"
    assert np.all(vals_after[newborn_mask] >= 0.1 - 1e-6)
    assert np.all(vals_after[newborn_mask] <= 0.2 + 1e-6)

    survivors = alive_before & alive_after
    if survivors.any():
        assert np.all(mask_after[survivors] == mask_before[survivors]), "pre-existing agents should not gain growth mutations"


@pytest.mark.parametrize(
    ("apply_at_initialization", "expect_mutated"),
    [
        (False, False),
        (True, True),
    ],
)
def test_mutation_growth_timing_can_apply_at_initialization(apply_at_initialization, expect_mutated):
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 2
    type_cfg.max_initial = 2
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None
    type_cfg.perturbations.mutations.apply_at_initialization = apply_at_initialization

    rec_group = type_cfg.perturbations.mutations.receptors
    if rec_group is None:
        pytest.skip("configuration without receptor mutation channels")
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.timing = "growth"
    rec_group.proliferation_only = False
    rec_group.mode = "sampled"
    rec_group.min_value = 0.1
    rec_group.max_value = 0.2

    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")
    assert ts.mut_rec_initialization_p_agent == pytest.approx(rec_group.per_agent_prob)
    assert ts.mut_rec_initialization_p_step == pytest.approx(rec_group.per_step_prob)

    pop = state.pops["A"]
    alive = np.array(pop.alive, dtype=bool)
    mask = np.array(pop.mutation.rec_mask)[:, candidate_idx]
    vals = np.array(pop.mutation.rec_val)[:, candidate_idx]

    assert bool(mask[alive].any()) == expect_mutated
    if expect_mutated:
        assert np.all(mask[alive].any(axis=1))
        assert np.all(vals[alive][mask[alive]] >= 0.1 - 1e-6)
        assert np.all(vals[alive][mask[alive]] <= 0.2 + 1e-6)
    inactive = ~alive
    if inactive.any():
        assert not np.any(mask[inactive])


@pytest.mark.parametrize(
    (
        "initialization_per_agent_prob",
        "initialization_per_step_prob",
        "growth_per_agent_prob",
        "growth_per_step_prob",
        "expect_initial_mutation",
        "expect_growth_mutation",
    ),
    [
        (0.0, 1.0, 1.0, 1.0, False, True),
        (1.0, 1.0, 0.0, 1.0, True, False),
        (1.0, 0.0, 1.0, 1.0, False, True),
        (1.0, 1.0, 1.0, 0.0, True, False),
    ],
)
def test_mutation_growth_timing_supports_distinct_initialization_and_growth_probabilities(
    initialization_per_agent_prob,
    initialization_per_step_prob,
    growth_per_agent_prob,
    growth_per_step_prob,
    expect_initial_mutation,
    expect_growth_mutation,
):
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 2
    type_cfg.max_initial = 2
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None
    type_cfg.perturbations.mutations.apply_at_initialization = True

    rec_group = type_cfg.perturbations.mutations.receptors
    if rec_group is None:
        pytest.skip("configuration without receptor mutation channels")
    rec_group.per_agent_prob = growth_per_agent_prob
    rec_group.per_step_prob = growth_per_step_prob
    rec_group.initialization_per_agent_prob = initialization_per_agent_prob
    rec_group.initialization_per_step_prob = initialization_per_step_prob
    rec_group.timing = "growth"
    rec_group.proliferation_only = False
    rec_group.mode = "sampled"
    rec_group.min_value = 0.1
    rec_group.max_value = 0.2

    env = BioMAREnv(exp_cfg)
    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    assert ts.mut_rec_initialization_p_agent == initialization_per_agent_prob
    assert ts.mut_rec_initialization_p_step == initialization_per_step_prob
    assert ts.mut_rec_p_agent == growth_per_agent_prob
    assert ts.mut_rec_p_step == growth_per_step_prob

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    initial_mask = np.array(pop.mutation.rec_mask)[:, candidate_idx]
    assert np.all(initial_mask[alive_before].any(axis=1) == expect_initial_mutation)

    # Remove any reset-time mutation metadata before proliferation so inherited
    # mutations cannot be mistaken for new growth-time events.
    pop = pop.replace(
        mutation=pop.mutation.replace(
            rec_mask=jnp.zeros_like(pop.mutation.rec_mask),
            rec_val=jnp.zeros_like(pop.mutation.rec_val),
        )
    )
    state = state.replace(pops={**state.pops, "A": pop})

    spans, total_dim = _action_spans(ts)
    actions_arr = jnp.zeros((ts.N, total_dim), dtype=jnp.float32)
    actions_arr = actions_arr.at[:, spans["p_birth"]].set(CERTAIN_PROBABILITY)
    next_state = env.step_core(state, {"A": actions_arr})
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.any(), "expected policy proliferation births to occur"

    growth_mask = np.array(next_pop.mutation.rec_mask)[:, candidate_idx]
    assert np.all(growth_mask[newborn_mask].any(axis=1) == expect_growth_mutation)


def test_policy_mutation_growth_timing_can_apply_at_initialization():
    exp_cfg = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=2,
                max_agents=2,
                observables=[],
                policy_mutation={
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "growth",
                    "scale_min": 0.2,
                    "scale_max": 0.2,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    exp_cfg.types["A"].perturbations.mutations.apply_at_initialization = True
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive = np.array(pop.alive, dtype=bool)

    assert alive.any()
    assert np.all(np.array(pop.mutation.policy.active)[alive])
    assert np.all(np.array(pop.mutation.policy.seed)[alive] > 0)
    np.testing.assert_allclose(np.array(pop.mutation.policy.scale)[alive], 0.2, atol=1e-4)


@pytest.mark.parametrize(
    "allow_remutation, expect_remutation",
    [
        (False, False),
        (True, True),
    ],
)
def test_mutation_growth_timing_can_remutate_inherited_channel(allow_remutation, expect_remutation):
    exp_cfg = load_experiment_cfg("proliferation_mutation_receptor.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 2
    type_cfg.min_initial = 1
    type_cfg.max_initial = 1
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = CERTAIN_PROBABILITY

    rec_group = type_cfg.perturbations.mutations.receptors
    if rec_group is None:
        pytest.skip("configuration without receptor mutation channels")
    rec_group.per_agent_prob = 1.0
    rec_group.per_step_prob = 1.0
    rec_group.timing = "growth"
    rec_group.proliferation_only = False
    rec_group.mode = "sampled"
    rec_group.min_value = 0.1
    rec_group.max_value = 0.2
    rec_group.allow_remutation = allow_remutation

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    candidate_idx = np.array(ts.mut_rec_idx)
    if candidate_idx.size == 0:
        pytest.skip("configuration without receptor mutation channels")

    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    channel_idx = int(candidate_idx[0])
    inherited_val = np.asarray(0.9, dtype=np.array(pop.mutation.rec_val).dtype)
    parent_clone = int(np.array(pop.clone_id[parent_idx]))

    pop = pop.replace(
        biochem=pop.biochem.replace(rec=pop.biochem.rec.at[parent_idx, channel_idx].set(inherited_val)),
        mutation=pop.mutation.replace(
            rec_mask=pop.mutation.rec_mask.at[parent_idx, channel_idx].set(True),
            rec_val=pop.mutation.rec_val.at[parent_idx, channel_idx].set(inherited_val),
        ),
    )
    state = state.replace(pops={**state.pops, "A": pop})

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.sum() == 1

    child_idx = int(np.flatnonzero(newborn_mask)[0])
    child_mask = bool(np.array(next_pop.mutation.rec_mask[child_idx, channel_idx]))
    assert child_mask, "newborn should inherit parent mutation mask"

    child_val = float(np.array(next_pop.mutation.rec_val[child_idx, channel_idx]))
    child_clone = int(np.array(next_pop.clone_id[child_idx]))
    if expect_remutation:
        assert 0.1 - 1e-6 <= child_val <= 0.2 + 1e-6
        assert not np.isclose(child_val, float(inherited_val), atol=1e-6)
        assert child_clone != parent_clone
    else:
        assert np.isclose(child_val, float(inherited_val), atol=1e-6)
        assert child_clone == parent_clone


@pytest.mark.parametrize(
    "allow_remutation, expect_remutation",
    [
        (False, False),
        (True, True),
    ],
)
@pytest.mark.parametrize("mode", ["gaussian", "lognormal"])
def test_observation_mutation_growth_timing_can_remutate_inherited_feature(allow_remutation, expect_remutation, mode):
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
        ),
        types={
            "A": _make_observation_test_type(
                "A",
                init_count=1,
                max_agents=2,
                observables=["field:secA"],
                perturbation_proliferation_prob=CERTAIN_PROBABILITY,
                observation_mutation={
                    "mode": mode,
                    "feature_scales": {"field:secA": 0.4},
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "growth",
                    "allow_remutation": allow_remutation,
                },
            )
        },
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    alive_before = np.array(pop.alive, dtype=bool)
    parent_idx = int(np.flatnonzero(alive_before)[0])
    inherited_val = np.asarray(0.9, dtype=np.array(pop.mutation.obs_val).dtype)
    parent_clone = int(np.array(pop.clone_id[parent_idx]))

    pop = pop.replace(
        mutation=pop.mutation.replace(
            obs_mask=pop.mutation.obs_mask.at[parent_idx, 0].set(True),
            obs_val=pop.mutation.obs_val.at[parent_idx, 0].set(inherited_val),
        ),
    )
    state = state.replace(pops={**state.pops, "A": pop})

    next_state = env.step_core(state, zero_actions)
    next_pop = next_state.pops["A"]
    alive_after = np.array(next_pop.alive, dtype=bool)
    newborn_mask = alive_after & ~alive_before
    assert newborn_mask.sum() == 1

    child_idx = int(np.flatnonzero(newborn_mask)[0])
    assert bool(np.array(next_pop.mutation.obs_mask[child_idx, 0]))
    child_val = float(np.array(next_pop.mutation.obs_val[child_idx, 0]))
    child_clone = int(np.array(next_pop.clone_id[child_idx]))
    if expect_remutation:
        assert not np.isclose(child_val, float(inherited_val), atol=1e-6)
        assert child_clone != parent_clone
    else:
        assert np.isclose(child_val, float(inherited_val), atol=1e-6)
        assert child_clone == parent_clone


def test_receptor_initialization_randomness():
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    pop = state.pops["A"]
    rec_alive = np.array(pop.biochem.rec)[np.array(pop.alive)]
    alive_count = rec_alive.shape[0]
    if alive_count < 2:
        pytest.skip("requires at least two alive agents to assess receptor randomness")

    spread = float(rec_alive.max() - rec_alive.min())
    assert spread > 1e-6, "alive agents should not share identical receptor values"

    base = float(_RECEPTOR_INIT_EPS)
    jitter = float(_RECEPTOR_INIT_JITTER)
    lower = max(0.0, base - jitter - 1e-6)
    upper = base + jitter + 1e-6
    assert np.all(rec_alive >= lower)
    assert np.all(rec_alive <= upper)

    key_same = jax.random.PRNGKey(DEFAULT_SEED)
    _, state_same = env.reset(key_same)
    pop_same = state_same.pops["A"]
    alive_same = np.array(pop_same.alive)
    np.testing.assert_array_equal(alive_same, np.array(pop.alive))
    rec_same = np.array(pop_same.biochem.rec)[alive_same]
    np.testing.assert_allclose(rec_same, rec_alive, atol=1e-6)


def test_tf_init_random_by_type_shares_vector_across_agents():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 4
    type_cfg.max_initial = 4
    type_cfg.init_count = None
    type_cfg.biochem.tf_init_mode = "random_by_type"
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None

    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(11))
    pop = state.pops["A"]
    tf_alive = np.array(pop.biochem.tf)[np.array(pop.alive, dtype=bool)]

    assert tf_alive.shape[0] == 4
    assert np.all(tf_alive >= 0.0)
    assert np.all(tf_alive <= 1.0)
    assert np.allclose(tf_alive, tf_alive[0], atol=1e-6)
    assert np.allclose(np.array(state.tf_type_init["A"]), tf_alive[0], atol=1e-6)


def test_tf_init_random_by_agent_draws_per_agent_values():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = 4
    type_cfg.max_initial = 4
    type_cfg.init_count = None
    type_cfg.biochem.tf_init_mode = "random_by_agent"
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None

    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(13))
    pop = state.pops["A"]
    tf_alive = np.array(pop.biochem.tf)[np.array(pop.alive, dtype=bool)]

    assert tf_alive.shape[0] == 4
    assert np.all(tf_alive >= 0.0)
    assert np.all(tf_alive <= 1.0)
    per_agent_delta = np.abs(tf_alive - tf_alive[0:1]).sum(axis=1)
    assert np.any(per_agent_delta > 1e-3)


@pytest.mark.parametrize(
    ("state_count", "tf_dim"),
    [(2, 1), (3, 2), (4, 3), (4, 5)],
)
def test_maximally_spaced_tf_means_form_regular_simplex_when_feasible(
    state_count,
    tf_dim,
):
    means = np.asarray(_maximally_spaced_tf_means(state_count, tf_dim))
    assert means.shape == (state_count, tf_dim)
    np.testing.assert_allclose(means.mean(axis=0), np.full((tf_dim,), 0.5), atol=1e-6)
    assert np.all(means > 0.0)
    assert np.all(means < 1.0)

    pairwise = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=-1)
    pairwise = pairwise[np.triu_indices(state_count, k=1)]
    np.testing.assert_allclose(pairwise, np.full_like(pairwise, pairwise[0]), atol=1e-6)

    boundary_clearance = np.minimum(means, 1.0 - means).min()
    assert boundary_clearance == pytest.approx(0.5 * pairwise.min(), abs=1e-6)


def test_maximally_spaced_tf_means_use_symmetric_fallback_when_simplex_cannot_fit():
    means = np.asarray(_maximally_spaced_tf_means(state_count=5, tf_dim=2))
    np.testing.assert_allclose(means.mean(axis=0), np.array([0.5, 0.5]), atol=1e-6)

    pairwise = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=-1)
    pairwise_without_self = np.where(np.eye(5, dtype=bool), np.inf, pairwise)
    nearest_neighbor_distance = pairwise_without_self.min(axis=1)
    np.testing.assert_allclose(
        nearest_neighbor_distance,
        np.full((5,), nearest_neighbor_distance[0]),
        atol=1e-6,
    )

    boundary_clearance = np.minimum(means, 1.0 - means).min()
    assert boundary_clearance == pytest.approx(
        0.5 * nearest_neighbor_distance.min(),
        abs=1e-6,
    )


def test_tf_init_maximally_spaced_by_agent_balances_gaussian_states():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 12
    type_cfg.min_initial = 12
    type_cfg.max_initial = 12
    type_cfg.init_count = None
    type_cfg.biochem.tf_init_mode = "maximally_spaced_by_agent"
    type_cfg.biochem.tf_init_state_count = 3
    type_cfg.biochem.tf_init_state_std = 0.005
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None

    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(41)
    _, state = env.reset(key)
    pop = state.pops["A"]
    tf_alive = np.asarray(pop.biochem.tf)[np.asarray(pop.alive, dtype=bool)].astype(np.float32)
    means = np.asarray(env._tf_state_means["A"])

    distances = np.linalg.norm(tf_alive[:, None, :] - means[None, :, :], axis=-1)
    assignments = np.argmin(distances, axis=1)
    np.testing.assert_array_equal(np.bincount(assignments, minlength=3), np.array([4, 4, 4]))
    assert np.all(tf_alive >= 0.0)
    assert np.all(tf_alive <= 1.0)
    assert np.all(np.min(distances, axis=1) < 0.03)

    _, same_state = env.reset(key)
    np.testing.assert_array_equal(
        np.asarray(same_state.pops["A"].biochem.tf),
        np.asarray(state.pops["A"].biochem.tf),
    )
    _, other_state = env.reset(jax.random.PRNGKey(42))
    assert not np.array_equal(
        np.asarray(other_state.pops["A"].biochem.tf),
        np.asarray(state.pops["A"].biochem.tf),
    )


def test_tf_init_maximally_spaced_by_agent_clips_gaussian_samples():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 32
    type_cfg.min_initial = 32
    type_cfg.max_initial = 32
    type_cfg.init_count = None
    type_cfg.biochem.tf_init_mode = "maximally_spaced_by_agent"
    type_cfg.biochem.tf_init_state_count = 2
    type_cfg.biochem.tf_init_state_std = 10.0
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = None

    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(43))
    tf_alive = np.asarray(state.pops["A"].biochem.tf)[
        np.asarray(state.pops["A"].alive, dtype=bool)
    ]

    assert np.all(tf_alive >= 0.0)
    assert np.all(tf_alive <= 1.0)
    assert np.any(tf_alive == 0.0)
    assert np.any(tf_alive == 1.0)


def _make_proportional_tf_exp(source_value: float, *, init_max: float = 2.0, mutations=None) -> ExperimentCfg:
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={
            "target": WorldFieldCfg(
                diffusion=0.0,
                decay=0.0,
                init="zero",
                init_min=0.0,
                init_max=init_max,
            )
        },
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=4,
        min_initial=4,
        max_initial=4,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=3,
            tf_init_mode="proportional",
            tf_init_field="target",
        ),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
        perturbations=TypePerturbationsCfg(mutations=mutations or {}),
    )
    return ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(),
        exogenous=ExogenousCfg(
            functions=[
                ExogenousFunctionCfg(
                    name="time_signal",
                    output_field="target",
                    mode="set",
                    params={"mode": "constant", "value": float(source_value)},
                )
            ]
        ),
    )


def test_tf_init_proportional_broadcasts_normalized_source_field():
    exp_cfg = _make_proportional_tf_exp(1.0, init_max=2.0)
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    tf_alive = np.array(pop.biochem.tf)[np.array(pop.alive, dtype=bool)]

    np.testing.assert_allclose(np.array(state.initial_field_values), np.array([1.0]), atol=1e-6)
    np.testing.assert_allclose(np.array(state.tf_type_init["A"]), np.array([0.5, 0.5, 0.5]), atol=1e-3)
    np.testing.assert_allclose(tf_alive, np.full((4, 3), 0.5), atol=1e-3)


def test_cross_type_birth_uses_target_proportional_tf_template():
    type_a = _make_differentiate_test_type(
        "A",
        init_count=1,
        max_agents=1,
        proliferation=True,
        differentiate=True,
        differentiate_targets=["B"],
        stem=True,
    )
    type_b = _make_differentiate_test_type("B", init_count=0, max_agents=1)
    type_b.biochem.tf_init_mode = "proportional"
    type_b.biochem.tf_init_field = "target"
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields={
                "target": WorldFieldCfg(
                    diffusion=0.0,
                    decay=0.0,
                    init="zero",
                    init_min=0.0,
                    init_max=2.0,
                )
            },
        ),
        types={"A": type_a, "B": type_b},
        rewards=RewardsCfg(terms={}),
        exogenous=ExogenousCfg(
            functions=[
                ExogenousFunctionCfg(
                    name="time_signal",
                    output_field="target",
                    mode="set",
                    params={"mode": "constant", "value": 1.0},
                )
            ]
        ),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    actions = {
        "A": pack_actions(
            {
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }

    next_state = env.step_core(state, actions)

    np.testing.assert_allclose(
        np.asarray(state.tf_type_init["B"]),
        np.full((2,), 0.5),
        atol=1e-3,
    )
    np.testing.assert_allclose(
        np.asarray(next_state.pops["B"].biochem.tf[0]),
        np.asarray(state.tf_type_init["B"]),
        atol=1e-3,
    )


def test_tf_init_proportional_clips_source_field_to_unit_interval():
    high_env = BioMAREnv(_make_proportional_tf_exp(4.0, init_max=2.0))
    _, high_state = high_env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    high_tf = np.array(high_state.pops["A"].biochem.tf)[np.array(high_state.pops["A"].alive, dtype=bool)]
    np.testing.assert_allclose(high_tf, np.ones((4, 3)), atol=1e-3)

    low_env = BioMAREnv(_make_proportional_tf_exp(-1.0, init_max=2.0))
    _, low_state = low_env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    low_tf = np.array(low_state.pops["A"].biochem.tf)[np.array(low_state.pops["A"].alive, dtype=bool)]
    np.testing.assert_allclose(low_tf, np.zeros((4, 3)), atol=1e-3)


def test_tf_init_proportional_runs_before_initialized_tf_mutations():
    exp_cfg = _make_proportional_tf_exp(
        1.0,
        init_max=2.0,
        mutations={
            "tf": {
                "channels": ["TF0"],
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "mode": "knockout",
                "timing": "initialized",
            }
        },
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    tf_alive = np.array(pop.biochem.tf)[np.array(pop.alive, dtype=bool)]

    np.testing.assert_allclose(np.array(state.tf_type_init["A"]), np.array([0.5, 0.5, 0.5]), atol=1e-3)
    np.testing.assert_allclose(tf_alive[:, 0], np.zeros((4,)), atol=1e-6)
    np.testing.assert_allclose(tf_alive[:, 1:], np.full((4, 2), 0.5), atol=1e-3)


def test_random_by_agent_proliferation_birth_inherits_parent_tf():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=3,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(proliferation=True),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["A"]

    _, state = env.reset(jax.random.PRNGKey(17))
    parent_tf = jnp.asarray([0.1, 0.6, 0.9], dtype=state.pops["A"].biochem.tf.dtype)
    pop = state.pops["A"]
    pop = pop.replace(biochem=pop.biochem.replace(tf=pop.biochem.tf.at[0].set(parent_tf)))
    state = state.replace(pops={**state.pops, "A": pop})

    components = {"p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32)}
    actions = {"A": pack_actions(components, ts.action_dims)}
    next_state = env.step_core(state, actions)

    alive_before = np.array(state.pops["A"].alive, dtype=bool)
    alive_after = np.array(next_state.pops["A"].alive, dtype=bool)
    child_idx = int(np.flatnonzero(alive_after & ~alive_before)[0])
    child_tf = np.array(next_state.pops["A"].biochem.tf[child_idx])
    assert np.allclose(child_tf, np.array(parent_tf), atol=1e-6)


def test_proliferation_birth_halves_parent_internal_biochemistry_and_copies_to_child():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=["ligA", "ligB"],
            secreted=["secA"],
            receptors=["recA"],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=True,
            secreted_release_channels=["secA"],
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["A"]

    _, state = env.reset(jax.random.PRNGKey(23))
    pop = state.pops["A"]
    parent_surf = jnp.asarray([4.0, 8.0], dtype=pop.biochem.surf.dtype)
    parent_sec = jnp.asarray([6.0], dtype=pop.biochem.sec.dtype)
    parent_rec = jnp.asarray([10.0], dtype=pop.biochem.rec.dtype)
    pop = pop.replace(
        biochem=pop.biochem.replace(
            surf=pop.biochem.surf.at[0].set(parent_surf),
            sec=pop.biochem.sec.at[0].set(parent_sec),
            rec=pop.biochem.rec.at[0].set(parent_rec),
        )
    )
    state = state.replace(pops={**state.pops, "A": pop})

    zero_release = jnp.zeros((ts.N, ts.action_dims["sec_release"]), dtype=jnp.float32)
    zero_actions = {
        "A": pack_actions(
            {
                "sec_release": zero_release,
                "p_birth": jnp.zeros((ts.N, ts.action_dims["p_birth"]), dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }
    baseline_state = env.step_core(state, zero_actions)

    actions = {
        "A": pack_actions(
            {
                "sec_release": zero_release,
                "p_birth": jnp.array([[CERTAIN_PROBABILITY], [0.0]], dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }
    next_state = env.step_core(state, actions)

    alive_before = np.array(state.pops["A"].alive, dtype=bool)
    alive_after = np.array(next_state.pops["A"].alive, dtype=bool)
    child_idx = int(np.flatnonzero(alive_after & ~alive_before)[0])

    baseline_surf = np.array(baseline_state.pops["A"].biochem.surf[0])
    parent_surf_after = np.array(next_state.pops["A"].biochem.surf[0])
    child_surf = np.array(next_state.pops["A"].biochem.surf[child_idx])
    np.testing.assert_allclose(parent_surf_after, baseline_surf * 0.5, atol=1e-6)
    np.testing.assert_allclose(child_surf, baseline_surf * 0.5, atol=1e-6)
    np.testing.assert_allclose(parent_surf_after + child_surf, baseline_surf, atol=1e-6)

    baseline_sec = np.array(baseline_state.pops["A"].biochem.sec[0])
    parent_sec_after = np.array(next_state.pops["A"].biochem.sec[0])
    child_sec = np.array(next_state.pops["A"].biochem.sec[child_idx])
    np.testing.assert_allclose(parent_sec_after, baseline_sec * 0.5, atol=1e-6)
    np.testing.assert_allclose(child_sec, baseline_sec * 0.5, atol=1e-6)
    np.testing.assert_allclose(parent_sec_after + child_sec, baseline_sec, atol=1e-6)

    baseline_rec = np.array(baseline_state.pops["A"].biochem.rec[0])
    parent_rec_after = np.array(next_state.pops["A"].biochem.rec[0])
    child_rec = np.array(next_state.pops["A"].biochem.rec[child_idx])
    np.testing.assert_allclose(parent_rec_after, baseline_rec * 0.5, atol=1e-6)
    np.testing.assert_allclose(child_rec, baseline_rec * 0.5, atol=1e-6)
    np.testing.assert_allclose(parent_rec_after + child_rec, baseline_rec, atol=1e-6)


def test_stem_cross_type_birth_halves_matching_internal_biochemistry_and_copies_to_child():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={
            "sharedSec": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "secOnlyB": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_a = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=["ligA", "sharedSurf"],
            secreted=["sharedSec"],
            receptors=["sharedRec", "recOnlyA"],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=True,
            differentiate=True,
            differentiate_targets=["B"],
            secreted_release_channels=["sharedSec"],
            stem=True,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    type_b = AgentTypeCfg(
        name="B",
        max_agents=1,
        init_count=0,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=["sharedSurf", "ligB"],
            secreted=["sharedSec", "secOnlyB"],
            receptors=["recOnlyB", "sharedRec"],
            tf_dim=1,
            tf_init_mode="random_by_type",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(secreted_release_channels=["sharedSec", "secOnlyB"]),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_a, "B": type_b},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    ts_a = env.type_static["A"]

    _, state = env.reset(jax.random.PRNGKey(29))
    pop_a = state.pops["A"]
    parent_surf = jnp.asarray([4.0, 9.0], dtype=pop_a.biochem.surf.dtype)
    parent_sec = jnp.asarray([6.0], dtype=pop_a.biochem.sec.dtype)
    parent_rec = jnp.asarray([7.0, 11.0], dtype=pop_a.biochem.rec.dtype)
    pop_a = pop_a.replace(
        biochem=pop_a.biochem.replace(
            surf=pop_a.biochem.surf.at[0].set(parent_surf),
            sec=pop_a.biochem.sec.at[0].set(parent_sec),
            rec=pop_a.biochem.rec.at[0].set(parent_rec),
        )
    )
    state = state.replace(pops={**state.pops, "A": pop_a})

    zero_release = jnp.zeros((ts_a.N, ts_a.action_dims["sec_release"]), dtype=jnp.float32)
    zero_actions = {
        "A": pack_actions(
            {
                "sec_release": zero_release,
                "p_birth": jnp.zeros((ts_a.N, ts_a.action_dims["p_birth"]), dtype=jnp.float32),
                "p_differentiate": jnp.zeros((ts_a.N, ts_a.action_dims["p_differentiate"]), dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }
    baseline_state = env.step_core(state, zero_actions)

    actions = {
        "A": pack_actions(
            {
                "sec_release": zero_release,
                "p_birth": jnp.array([[CERTAIN_PROBABILITY]], dtype=jnp.float32),
                "p_differentiate": jnp.array([[0.0, 1.0]], dtype=jnp.float32),
            },
            ts_a.action_dims,
        )
    }
    next_state = env.step_core(state, actions)

    baseline_surf = np.array(baseline_state.pops["A"].biochem.surf[0])
    parent_surf_after = np.array(next_state.pops["A"].biochem.surf[0])
    child_surf = np.array(next_state.pops["B"].biochem.surf[0])
    np.testing.assert_allclose(
        parent_surf_after,
        np.array([baseline_surf[0], baseline_surf[1] * 0.5], dtype=parent_surf_after.dtype),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        child_surf,
        np.array([baseline_surf[1] * 0.5, 0.0], dtype=child_surf.dtype),
        atol=1e-6,
    )

    baseline_sec = np.array(baseline_state.pops["A"].biochem.sec[0])
    parent_sec_after = np.array(next_state.pops["A"].biochem.sec[0])
    child_sec = np.array(next_state.pops["B"].biochem.sec[0])
    np.testing.assert_allclose(parent_sec_after, baseline_sec * 0.5, atol=1e-6)
    np.testing.assert_allclose(
        child_sec,
        np.array([baseline_sec[0] * 0.5, 0.0], dtype=child_sec.dtype),
        atol=1e-6,
    )

    baseline_rec = np.array(baseline_state.pops["A"].biochem.rec[0])
    parent_rec_after = np.array(next_state.pops["A"].biochem.rec[0])
    child_rec = np.array(next_state.pops["B"].biochem.rec[0])
    np.testing.assert_allclose(
        parent_rec_after,
        np.array([baseline_rec[0] * 0.5, baseline_rec[1]], dtype=parent_rec_after.dtype),
        atol=1e-6,
    )
    np.testing.assert_allclose(child_rec[1], baseline_rec[0] * 0.5, atol=1e-6)
    np.testing.assert_allclose(parent_rec_after[0] + child_rec[1], baseline_rec[0], atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(next_state.pops["B"].biochem.tf[0]),
        np.asarray(state.tf_type_init["B"]),
        atol=1e-6,
    )


def test_field_endocytosis_depletes_field():
    exp_cfg = load_experiment_cfg("endocytosis.yaml")
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["cell"]
    assert ts.field_endocytosis_fidx.shape[0] == 1

    initial_value = 5.0
    fields = jnp.full_like(state.fields, initial_value)
    state = state.replace(fields=fields)

    def build_actions(rate_value):
        rates = jnp.zeros((ts.N, ts.field_endocytosis_fidx.shape[0]), dtype=state.fields.dtype)
        rates = rates.at[0, 0].set(rate_value)
        components = {}
        for name, dim in ts.action_dims.items():
            if dim == 0:
                continue
            if name == "field_endocytosis":
                components[name] = rates
            else:
                components[name] = jnp.zeros((ts.N, dim), dtype=state.fields.dtype)
        return pack_actions(components, ts.action_dims)

    actions = {"cell": build_actions(0.5)}
    next_state = env.step_core(state, actions)

    expected_first = initial_value - 0.5 * initial_value * ts.dt
    assert float(next_state.fields[0]) == pytest.approx(expected_first)
    assert float(next_state.endocytosis_rates["cell"][0, 0]) == pytest.approx(0.5)
    assert float(next_state.endocytosis_rates["cell"][1:, 0].sum()) == pytest.approx(0.0)

    actions_high = {"cell": build_actions(10.0)}
    final_state = env.step_core(next_state, actions_high)
    assert float(final_state.fields[0]) == pytest.approx(0.0)


def test_static_field_endocytosis_overrides_zero_action():
    exp_cfg = load_experiment_cfg("endocytosis.yaml")
    exp_cfg.types["cell"].static_actions = StaticActionsCfg(field_endocytosis={"chemo": 0.5})
    exp_cfg = validate_experiment(exp_cfg)
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)
    ts = env.type_static["cell"]

    initial_value = 5.0
    state = state.replace(fields=jnp.full_like(state.fields, initial_value))

    next_state = env.step_core(state, _build_zero_actions(env))

    expected_first = initial_value - 0.5 * initial_value * ts.dt
    assert float(next_state.fields[0]) == pytest.approx(expected_first)
    assert float(next_state.endocytosis_rates["cell"][0, 0]) == pytest.approx(0.5)
    assert float(next_state.endocytosis_rates["cell"][1:, 0].sum()) == pytest.approx(0.0)


def _build_field_substep_0d_env(*, exogenous=None, secreted=True, endocytosis=True):
    actions = ActionsCfg(
        velocity=False,
        surface_prod_channels=[],
        surface_decay_channels=[],
        secreted_prod_channels=["signal"] if secreted else [],
        secreted_decay_channels=["signal"] if secreted else [],
        secreted_release_channels=["signal"] if secreted else [],
        field_endocytosis_channels=["signal"] if endocytosis else [],
        receptor_prod_channels=[],
        receptor_decay_channels=[],
        proliferation=False,
        death=False,
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=["signal"] if secreted else [],
            receptors=[],
            tf_dim=1,
        ),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=actions,
        static_actions=StaticActionsCfg(),
    )
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"signal": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
        field_solver=WorldFieldSolverCfg(
            method="explicit",
            substep_duration=0.5,
            substep_unit="hour",
        ),
    )
    return BioMAREnv(
        ExperimentCfg(
            time={"step_duration": 1.0, "step_unit": "hour"},
            world=world,
            types={"cell": type_cfg},
            rewards=RewardsCfg(),
            exogenous=exogenous or ExogenousCfg(),
        )
    )


def test_field_substeps_apply_exogenous_before_endocytosis_each_substep():
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="time_signal",
                output_field="signal",
                mode="set",
                params={"mode": "constant", "value": 4.0},
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(),
    )
    env = _build_field_substep_0d_env(exogenous=exo, secreted=False, endocytosis=True)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    state = state.replace(fields=jnp.zeros_like(state.fields), step_idx=jnp.asarray(0, dtype=jnp.int32))
    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {"field_endocytosis": jnp.asarray([[0.5]], dtype=jnp.float32)},
            ts.action_dims,
        )
    }

    next_state = jax.jit(env.step_core)(state, actions)

    assert float(next_state.fields[0]) == pytest.approx(3.0, abs=1e-6)
    assert float(next_state.field_decay[0]) == pytest.approx(2.0, abs=1e-6)


def test_field_substeps_substep_secreted_release_and_write_back_internal_state():
    env = _build_field_substep_0d_env(secreted=True, endocytosis=False)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["cell"]
    pop = pop.replace(
        biochem=pop.biochem.replace(sec=jnp.asarray([[1.0]], dtype=pop.biochem.sec.dtype))
    )
    state = state.replace(
        fields=jnp.zeros_like(state.fields),
        pops={"cell": pop},
        step_idx=jnp.asarray(0, dtype=jnp.int32),
    )
    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {
                "sec_prod": jnp.asarray([[0.0]], dtype=jnp.float32),
                "sec_decay": jnp.asarray([[0.0]], dtype=jnp.float32),
                "sec_release": jnp.asarray([[1.0]], dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }

    next_state = env.step_core(state, actions)
    sec_after_first, released_first = update_secreted_internal(
        jnp.asarray([[1.0]], dtype=jnp.float16),
        jnp.asarray([[0.0]], dtype=jnp.float16),
        jnp.asarray([[0.0]], dtype=jnp.float16),
        jnp.asarray([[1.0]], dtype=jnp.float16),
        0.5,
    )
    sec_expected, released_second = update_secreted_internal(
        sec_after_first,
        jnp.asarray([[0.0]], dtype=jnp.float16),
        jnp.asarray([[0.0]], dtype=jnp.float16),
        jnp.asarray([[1.0]], dtype=jnp.float16),
        0.5,
    )

    assert float(next_state.fields[0]) == pytest.approx(float(released_first[0, 0] + released_second[0, 0]), abs=2e-3)
    assert float(next_state.pops["cell"].biochem.sec[0, 0]) == pytest.approx(float(sec_expected[0, 0]), abs=2e-3)


def _build_stable_field_solver_env(
    *,
    boundary: str,
    solver: str,
    diffusion: float,
    dim: int = 2,
    world_length: float = 8.0,
    grid_count: int = 8,
) -> BioMAREnv:
    if dim == 1:
        size = [world_length]
        grid = [grid_count]
    else:
        size = [world_length, world_length]
        grid = [grid_count, grid_count]
    world = WorldCfg(
        dim=dim,
        size=size,
        grid=grid,
        boundary=boundary,
        fields={"chemo": WorldFieldCfg(diffusion=diffusion, decay=0.0, init="zero")},
        field_solver=WorldFieldSolverCfg(method=solver),
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=0,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(proliferation=False, death=False),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    return BioMAREnv(ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg()))


def test_field_solver_precomputes_coefficients_for_substep_dt():
    world = WorldCfg(
        dim=2,
        size=[8.0, 8.0],
        grid=[8, 8],
        boundary="wrap",
        fields={"chemo": WorldFieldCfg(diffusion=1.0, decay=0.1, init="zero")},
        field_solver=WorldFieldSolverCfg(
            method="spectral_wrap",
            substep_duration=0.25,
            substep_unit="hour",
        ),
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=0,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(proliferation=False, death=False),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )

    env = BioMAREnv(
        ExperimentCfg(
            time={"step_duration": 1.0, "step_unit": "hour"},
            world=world,
            types={"A": type_cfg},
            rewards=RewardsCfg(),
        )
    )

    assert env._field_substeps == 4
    assert env._field_solver_dt == pytest.approx(0.25)
    assert env._field_solver_precomputed is not None


def test_field_solver_derives_grid_coefficient_from_physical_diffusion():
    env = _build_stable_field_solver_env(
        boundary="wrap",
        solver="spectral_wrap",
        diffusion=0.5,
        world_length=8.0,
        grid_count=16,
    )

    assert env.world_static.grid_spacing == pytest.approx(0.5)
    assert env.world_static.voxel_measure == pytest.approx(0.25)
    assert float(env.world_static.diffusion[0]) == pytest.approx(0.5)
    assert float(env.world_static.diffusion_internal[0]) == pytest.approx(2.0)


def test_spectral_diffusion_converges_under_grid_refinement_at_fixed_world_size():
    world_length = 8.0
    diffusion = 0.3
    dt = 0.4
    wave_number = 2.0 * np.pi / world_length

    def solve(grid_count):
        env = _build_stable_field_solver_env(
            boundary="wrap",
            solver="spectral_wrap",
            diffusion=diffusion,
            world_length=world_length,
            grid_count=grid_count,
        )
        spacing = world_length / grid_count
        x = (np.arange(grid_count, dtype=np.float32) + 0.5) * spacing
        initial_x = 1.0 + 0.25 * np.cos(wave_number * x)
        initial = np.broadcast_to(initial_x[None, :], (grid_count, grid_count)).copy()
        next_fields, _ = env._world_step_with_decay(jnp.asarray(initial[None, :, :]), dt=dt)
        expected_x = 1.0 + 0.25 * np.exp(-diffusion * wave_number**2 * dt) * np.cos(
            wave_number * x
        )
        expected = np.broadcast_to(expected_x[None, :], (grid_count, grid_count))
        return float(np.sqrt(np.mean((np.asarray(next_fields[0]) - expected) ** 2)))

    coarse_error = solve(16)
    fine_error = solve(32)

    assert fine_error < coarse_error / 3.5
    assert fine_error < 5e-5


@pytest.mark.parametrize("grid_count", [8, 16])
def test_spatial_deposition_and_uptake_conserve_physical_amount(grid_count):
    env = _build_stable_field_solver_env(
        boundary="wrap",
        solver="explicit",
        diffusion=0.0,
        world_length=4.0,
        grid_count=grid_count,
    )
    fields = jnp.zeros((1, grid_count, grid_count), dtype=jnp.float32)
    position = jnp.array([[2.1, 2.3]], dtype=jnp.float32)
    released = jnp.array([[0.7]], dtype=jnp.float32)

    deposited = env._deposit_outflux(fields, jnp.array([0], dtype=jnp.int32), position, released)
    deposited_mass = float(np.asarray(deposited[0]).sum() * env.world_static.voxel_measure)

    assert deposited_mass == pytest.approx(0.7, abs=2e-6)

    uniform = jnp.full_like(fields, 3.0)
    sampled = env._sample_field_values(uniform, jnp.array([0], dtype=jnp.int32), position)
    assert float(sampled[0, 0]) == pytest.approx(3.0, abs=1e-6)

    uptake_demand = jnp.array([[0.1]], dtype=jnp.float32)
    after_uptake, removed = env._apply_endocytosis_with_decay(
        uniform,
        jnp.array([0], dtype=jnp.int32),
        position,
        uptake_demand,
    )
    mass_before = float(np.asarray(uniform[0]).sum() * env.world_static.voxel_measure)
    mass_after = float(np.asarray(after_uptake[0]).sum() * env.world_static.voxel_measure)

    assert float(removed[0]) == pytest.approx(0.1, abs=2e-6)
    assert mass_before - mass_after == pytest.approx(0.1, abs=2e-5)


def test_spectral_wrap_field_solver_stays_stable_above_explicit_cfl():
    env = _build_stable_field_solver_env(boundary="wrap", solver="spectral_wrap", diffusion=10.0)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    fields = jnp.zeros_like(state.fields).at[0, 4, 4].set(1.0)

    next_fields, basal_decay = env._world_step_with_decay(fields, dt=1.0)
    arr = np.asarray(next_fields[0], dtype=np.float32)

    assert np.all(np.isfinite(arr))
    assert np.all(arr >= 0.0)
    assert arr.sum() == pytest.approx(1.0, abs=2e-3)
    assert arr.std() < 5e-3
    assert float(np.asarray(basal_decay[0])) == pytest.approx(0.0, abs=1e-6)


def test_implicit_lod_field_solver_stays_stable_for_no_flux_boundary():
    env = _build_stable_field_solver_env(boundary="reflect", solver="implicit_lod", diffusion=10.0)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    fields = jnp.zeros_like(state.fields).at[0, 0, 0].set(1.0)

    next_fields, basal_decay = env._world_step_with_decay(fields, dt=1.0)
    arr = np.asarray(next_fields[0], dtype=np.float32)

    assert np.all(np.isfinite(arr))
    assert np.all(arr >= 0.0)
    assert arr.sum() == pytest.approx(1.0, abs=3e-3)
    assert arr[0, 0] > arr[-1, -1]
    assert float(np.asarray(basal_decay[0])) == pytest.approx(0.0, abs=1e-6)


def test_spectral_neumann_field_solver_stays_stable_for_no_flux_boundary():
    env = _build_stable_field_solver_env(boundary="reflect", solver="spectral_neumann", diffusion=10.0)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    fields = jnp.zeros_like(state.fields).at[0, 0, 0].set(1.0)

    next_fields, basal_decay = env._world_step_with_decay(fields, dt=1.0)
    arr = np.asarray(next_fields[0], dtype=np.float32)

    assert np.all(np.isfinite(arr))
    assert np.all(arr >= 0.0)
    assert arr.sum() == pytest.approx(1.0, abs=3e-3)
    assert arr[0, 0] > arr[-1, -1]
    assert float(np.asarray(basal_decay[0])) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    ("boundary", "solver", "source_idx"),
    [
        ("wrap", "spectral_wrap", 4),
        ("reflect", "implicit_lod", 0),
        ("reflect", "spectral_neumann", 0),
    ],
)
def test_stable_field_solvers_support_1d_worlds(boundary, solver, source_idx):
    env = _build_stable_field_solver_env(boundary=boundary, solver=solver, diffusion=10.0, dim=1)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    fields = jnp.zeros_like(state.fields).at[0, source_idx].set(1.0)

    next_fields, basal_decay = env._world_step_with_decay(fields, dt=1.0)
    arr = np.asarray(next_fields[0], dtype=np.float32)

    assert np.all(np.isfinite(arr))
    assert np.all(arr >= 0.0)
    assert arr.sum() == pytest.approx(1.0, abs=2e-3)
    if solver == "spectral_wrap":
        assert arr.std() < 5e-3
    else:
        assert arr[0] > arr[-1]
    assert float(np.asarray(basal_decay[0])) == pytest.approx(0.0, abs=1e-6)


def test_world_to_grid_mapping_respects_world_size_for_field_paths():
    world = WorldCfg(
        dim=2,
        size=[10.0, 10.0],
        grid=[20, 20],
        fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=["secA"], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=["field:secA:mean", "grad:secA:x", "grad:secA:y"]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=["secA"],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"cell": type_cfg},
        rewards=RewardsCfg(terms={"chemotaxis": RewardsTermCfg(scope="individual", types=["cell"])}),
    )
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["cell"]
    pos = jnp.array([[7.6, 6.4]], dtype=pop.pos.dtype)
    sec = pop.biochem.sec.at[0, 0].set(jnp.asarray(1.0, dtype=pop.biochem.sec.dtype))
    state = state.replace(
        pops={
            "cell": pop.replace(
                pos=pos,
                biochem=pop.biochem.replace(sec=sec),
            )
        },
        fields=jnp.zeros_like(state.fields),
        cache=None,
    )

    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {"sec_release": jnp.array([[1.0]], dtype=jnp.float32)},
            ts.action_dims,
        )
    }
    next_state = env.step_core(state, actions).replace(cache=None)
    _, expected_released = update_secreted_internal(
        jnp.array([[1.0]], dtype=pop.biochem.sec.dtype),
        jnp.zeros((1, ts.P), dtype=pop.biochem.sec.dtype),
        jnp.zeros((1, ts.P), dtype=pop.biochem.sec.dtype),
        jnp.array([[1.0]], dtype=pop.biochem.sec.dtype),
        ts.step_duration,
    )
    expected_released = float(np.array(expected_released)[0, 0])

    spacing = world.size[0] / world.grid[0]
    voxel_area = spacing**2
    gy = 7.6 / spacing - 0.5
    gx = 6.4 / spacing - 0.5
    y0, x0 = int(np.floor(gy)), int(np.floor(gx))
    y1, x1 = y0 + 1, x0 + 1
    fy, fx = gy - y0, gx - x0
    weights = np.array(
        [(1.0 - fy) * (1.0 - fx), (1.0 - fy) * fx, fy * (1.0 - fx), fy * fx],
        dtype=np.float32,
    )
    iy = np.array([y0, y0, y1, y1])
    ix = np.array([x0, x1, x0, x1])
    field_after_release = np.asarray(next_state.fields[0], dtype=np.float32)
    expected_field = np.zeros_like(field_after_release)
    expected_field[iy, ix] = expected_released * weights / voxel_area
    np.testing.assert_allclose(field_after_release, expected_field, atol=5e-3)
    assert field_after_release.sum() * voxel_area == pytest.approx(expected_released, abs=5e-3)

    obs = np.asarray(env._observe_pack(next_state)["cell"][0], dtype=np.float32)
    expected_sample = float(np.sum(expected_field[iy, ix] * weights))
    assert obs[0] == pytest.approx(expected_sample, abs=5e-3)

    y_centers = (jnp.arange(world.grid[0], dtype=jnp.float32) + 0.5) * spacing
    x_centers = (jnp.arange(world.grid[1], dtype=jnp.float32) + 0.5) * spacing
    gradient_fields = (5.0 + 3.0 * y_centers[:, None] + 2.0 * x_centers[None, :])[None, :, :]
    grad_state = next_state.replace(fields=gradient_fields, cache=None)

    grad_obs = np.asarray(env._observe_pack(grad_state)["cell"][0], dtype=np.float32)
    assert grad_obs[1] == pytest.approx(2.0, abs=5e-3)
    assert grad_obs[2] == pytest.approx(3.0, abs=5e-3)

    reward_signals = env._build_reward_signals(grad_state)
    grad_signal = np.asarray(reward_signals["grad"]["cell"][0], dtype=np.float32)
    np.testing.assert_allclose(grad_signal, np.array([3.0, 2.0], dtype=np.float32), atol=5e-3)


def test_update_secreted_internal_matches_closed_form_integrated_release():
    conc = jnp.array([[1.5, 0.75]], dtype=jnp.float32)
    prod = jnp.array([[0.2, 0.05]], dtype=jnp.float32)
    decay = jnp.array([[0.3, 0.4]], dtype=jnp.float32)
    release = jnp.array([[0.7, 0.2]], dtype=jnp.float32)
    dt = jnp.asarray(1.25, dtype=jnp.float32)

    next_c, released_amount = update_secreted_internal(conc, prod, decay, release, dt)

    total_decay = np.array(decay + release, dtype=np.float32)
    exp_term = np.exp(-total_decay * float(dt))
    expected_next = (
        np.array(conc, dtype=np.float32) * exp_term
        + (np.array(prod, dtype=np.float32) / total_decay) * (1.0 - exp_term)
    )
    expected_released = np.array(release, dtype=np.float32) * (
        np.array(conc, dtype=np.float32) * (1.0 - exp_term) / total_decay
        + (np.array(prod, dtype=np.float32) / total_decay)
        * (float(dt) - (1.0 - exp_term) / total_decay)
    )

    np.testing.assert_allclose(np.array(next_c, dtype=np.float32), expected_next, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.array(released_amount, dtype=np.float32), expected_released, rtol=1e-5, atol=1e-6)


def test_population_pack_appends_shared_field_mean_efflux_and_decay():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"chemo": WorldFieldCfg(diffusion=0.0, decay=float(np.log(2.0)), init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=["chemo"], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=["chemo"],
            field_endocytosis_channels=["chemo"],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"cell": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(7))
    pop = state.pops["cell"]
    pop = pop.replace(
        biochem=pop.biochem.replace(sec=pop.biochem.sec.at[0, 0].set(jnp.asarray(2.0, dtype=pop.biochem.sec.dtype)))
    )
    state = state.replace(
        pops={**state.pops, "cell": pop},
        fields=jnp.asarray([5.0], dtype=state.fields.dtype),
    )

    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {
                "sec_release": jnp.array([[0.5]], dtype=jnp.float32),
                "field_endocytosis": jnp.array([[0.5]], dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }
    next_state = env.step_core(state, actions)
    _, expected_released = update_secreted_internal(
        jnp.array([[2.0]], dtype=pop.biochem.sec.dtype),
        jnp.zeros((1, ts.P), dtype=pop.biochem.sec.dtype),
        jnp.zeros((1, ts.P), dtype=pop.biochem.sec.dtype),
        jnp.array([[0.5]], dtype=pop.biochem.sec.dtype),
        ts.step_duration,
    )
    expected_released = float(np.array(expected_released)[0, 0])
    decay_scale = float(np.exp(-np.log(2.0) * ts.step_duration))
    field_after_release = 5.0 + expected_released
    field_after_endo = field_after_release - 0.5 * field_after_release * ts.step_duration
    expected_next_field = field_after_endo * decay_scale
    expected_field_decay = field_after_release - expected_next_field

    assert float(next_state.fields[0]) == pytest.approx(expected_next_field, abs=2e-2)
    assert float(next_state.field_efflux["cell"][0, 0]) == pytest.approx(expected_released, abs=2e-2)
    assert float(next_state.field_decay[0]) == pytest.approx(expected_field_decay, abs=3e-2)

    pop_vec = np.array(env.population_pack(next_state), dtype=np.float32)
    assert pop_vec.shape == (env.population_feature_dim,)

    shared_layout = env.population_shared_feature_layout()
    assert shared_layout is not None
    assert shared_layout.start_index == env.population_feature_dim - 3

    assert pop_vec[shared_layout.feature_slice("field_mean:chemo")][0] == pytest.approx(expected_next_field, abs=2e-2)
    assert pop_vec[shared_layout.feature_slice("field_efflux:chemo")][0] == pytest.approx(expected_released, abs=2e-2)
    assert pop_vec[shared_layout.feature_slice("field_decay:chemo")][0] == pytest.approx(expected_field_decay, abs=3e-2)


def _build_inert_0d_cell_env(fields):
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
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
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields=fields,
        ),
        types={"cell": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(exp_cfg)


def test_population_pack_with_field_means_returns_float32_field_means_once():
    env = _build_inert_0d_cell_env(
        {
            "hormone": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one"),
        }
    )

    _, state = env.reset(jax.random.PRNGKey(17))
    precise_value = np.float32(1.0001)
    state = state.replace(fields=jnp.asarray([precise_value], dtype=jnp.float32))

    pop_vec, field_means = env.population_pack_with_field_means(state)
    np.testing.assert_allclose(np.array(pop_vec), np.array(env.population_pack(state)))
    assert field_means.dtype == jnp.float32
    assert np.array(field_means)[0] == pytest.approx(float(precise_value), abs=1e-7)


def test_population_pack_with_field_means_returns_empty_float32_for_no_fields():
    env = _build_inert_0d_cell_env({})
    _, state = env.reset(jax.random.PRNGKey(19))

    pop_vec, field_means = env.population_pack_with_field_means(state)

    assert np.array(pop_vec).shape == (env.population_feature_dim,)
    assert field_means.shape == (0,)
    assert field_means.dtype == jnp.float32


def test_secreted_release_conserves_mass_against_internal_loss_without_other_processes():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=["secA"], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=["secA"],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(terms={}))
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(19))
    pop = state.pops["cell"]
    pop = pop.replace(
        biochem=pop.biochem.replace(sec=pop.biochem.sec.at[0, 0].set(jnp.asarray(1.0, dtype=pop.biochem.sec.dtype)))
    )
    state = state.replace(
        pops={**state.pops, "cell": pop},
        fields=jnp.asarray([0.0], dtype=state.fields.dtype),
    )

    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {"sec_release": jnp.array([[1.0]], dtype=jnp.float32)},
            ts.action_dims,
        )
    }
    next_state = env.step_core(state, actions)

    internal_before = float(state.pops["cell"].biochem.sec[0, 0])
    internal_after = float(next_state.pops["cell"].biochem.sec[0, 0])
    field_gain = float(next_state.fields[0])
    efflux = float(next_state.field_efflux["cell"][0, 0])

    assert field_gain == pytest.approx(efflux, abs=2e-2)
    assert field_gain == pytest.approx(internal_before - internal_after, abs=2e-2)


def test_field_efflux_and_decay_account_for_next_field_value_with_multiple_agents():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"chemo": WorldFieldCfg(diffusion=0.0, decay=float(np.log(2.0)), init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=["chemo"], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=["chemo"],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"cell": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)

    _, state = env.reset(jax.random.PRNGKey(11))
    pop = state.pops["cell"]
    pop = pop.replace(
        biochem=pop.biochem.replace(
            sec=jnp.asarray([[2.0], [3.0]], dtype=pop.biochem.sec.dtype)
        )
    )
    state = state.replace(
        pops={**state.pops, "cell": pop},
        fields=jnp.asarray([0.0], dtype=state.fields.dtype),
    )

    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {
                "sec_release": jnp.array([[0.5], [0.25]], dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }
    next_state = env.step_core(state, actions)
    _, expected_released = update_secreted_internal(
        jnp.array([[2.0], [3.0]], dtype=pop.biochem.sec.dtype),
        jnp.zeros((ts.N, ts.P), dtype=pop.biochem.sec.dtype),
        jnp.zeros((ts.N, ts.P), dtype=pop.biochem.sec.dtype),
        jnp.array([[0.5], [0.25]], dtype=pop.biochem.sec.dtype),
        ts.step_duration,
    )
    total_expected_efflux = float(np.array(expected_released).sum())
    decay_scale = float(np.exp(-np.log(2.0) * ts.step_duration))
    expected_next_field = total_expected_efflux * decay_scale
    expected_total_decay = total_expected_efflux - expected_next_field

    total_efflux = float(next_state.field_efflux["cell"][:, 0].sum())
    total_decay = float(next_state.field_decay[0])
    next_field = float(next_state.fields[0])
    internal_before = float(np.array(state.pops["cell"].biochem.sec[:, 0]).sum())
    internal_after = float(np.array(next_state.pops["cell"].biochem.sec[:, 0]).sum())

    assert total_efflux == pytest.approx(total_expected_efflux, abs=2e-2)
    assert total_decay == pytest.approx(expected_total_decay, abs=2e-2)
    # field_decay is stored as a positive removed amount, so the conservation check subtracts it.
    assert total_efflux - total_decay == pytest.approx(next_field, abs=2e-2)
    assert next_field == pytest.approx(expected_next_field, abs=2e-2)
    assert total_efflux == pytest.approx(internal_before - internal_after, abs=2e-2)


def test_action_unpack_order_keeps_endocytosis_after_receptor_heads():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=["r1"], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=["field:secA"]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=["r1"],
            receptor_decay_channels=["r1"],
            field_endocytosis_channels=["secA"],
            proliferation=False,
            death=False,
            differentiate=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]

    components = {
        "rec_prod": jnp.array([[1.5]], dtype=jnp.float32),
        "rec_decay": jnp.array([[0.5]], dtype=jnp.float32),
        "field_endocytosis": jnp.array([[0.25]], dtype=jnp.float32),
    }
    actions = {"cell": pack_actions(components, ts.action_dims)}

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    initial_fields = jnp.array([8.0], dtype=state.fields.dtype)
    state = state.replace(fields=initial_fields)

    next_state = env.step_core(state, actions)

    expected_field = np.array([6.0], dtype=np.float32)
    expected_rec = np.array(
        update_receptors(
            state.pops["cell"].biochem.rec,
            jnp.array([[1.5]], dtype=next_state.pops["cell"].biochem.rec.dtype),
            jnp.array([[0.5]], dtype=next_state.pops["cell"].biochem.rec.dtype),
            ts.dt,
        )
    )

    np.testing.assert_allclose(np.array(next_state.fields), expected_field, atol=1e-3)
    np.testing.assert_allclose(np.array(next_state.pops["cell"].biochem.rec), expected_rec, atol=1e-3)


@pytest.mark.parametrize(
    ("initial_count", "spawn_count", "expected_alive"),
    [
        (0, 3, 3),
        (3, 3, 4),
    ],
)
def test_spontaneous_births(initial_count, spawn_count, expected_alive):
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 4
    type_cfg.min_initial = initial_count
    type_cfg.max_initial = initial_count
    type_cfg.init_count = None
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = SpontaneousBirthCfg(probability=1.0, count=spawn_count)

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(123)
    _, state = env.reset(key)

    pop_before = state.pops["A"]
    freelist_before = int(state.freelist["A"].top)
    assert int(np.array(pop_before.alive).sum()) == initial_count

    next_state = env.step_core(state, zero_actions)
    pop_after = next_state.pops["A"]
    freelist_after = int(next_state.freelist["A"].top)

    alive_before = np.array(pop_before.alive, dtype=bool)
    alive_after = np.array(pop_after.alive, dtype=bool)
    spawned_idx = np.flatnonzero(~alive_before & alive_after)

    expected_spawned = expected_alive - initial_count
    assert alive_after.sum() == expected_alive
    assert spawned_idx.size == expected_spawned
    assert freelist_before - freelist_after == expected_spawned

    life_before = np.array(pop_before.life_id)
    life_after = np.array(pop_after.life_id)
    if expected_spawned > 0:
        clone_after = np.array(pop_after.clone_id)
        parent_after = np.array(pop_after.parent_id)
        life_start = int(np.array(state.next_life_id))
        clone_start = int(np.array(state.next_clone_id))
        assert np.all(life_after[spawned_idx] >= life_start)
        assert np.unique(life_after[spawned_idx]).size == expected_spawned
        assert np.all(clone_after[spawned_idx] >= clone_start)
        assert np.unique(clone_after[spawned_idx]).size == expected_spawned
        assert np.all(parent_after[spawned_idx] == -1)
        assert int(np.array(next_state.next_life_id)) == life_start + expected_spawned
        assert int(np.array(next_state.next_clone_id)) == clone_start + expected_spawned

    mutation_masks = (
        pop_after.mutation.surf_mask,
        pop_after.mutation.sec_mask,
        pop_after.mutation.rec_mask,
        pop_after.mutation.tf_mask,
        pop_after.mutation.obs_mask,
    )
    for mask in mutation_masks:
        mask_np = np.array(mask)
        if mask_np.size:
            assert not mask_np[spawned_idx].any()

    mutation_vals = (
        pop_after.mutation.surf_val,
        pop_after.mutation.sec_val,
        pop_after.mutation.rec_val,
        pop_after.mutation.tf_val,
        pop_after.mutation.obs_val,
    )
    for vals in mutation_vals:
        vals_np = np.array(vals)
        if vals_np.size:
            assert np.allclose(vals_np[spawned_idx], 0.0)

    surf = np.array(pop_after.biochem.surf)
    sec = np.array(pop_after.biochem.sec)
    if surf.size:
        assert np.allclose(surf[spawned_idx], 0.0)
    if sec.size:
        assert np.allclose(sec[spawned_idx], 0.0)

    tf = np.array(pop_after.biochem.tf)
    if tf.shape[1] > 0 and expected_spawned > 0:
        tf_expected = np.array(env._type_tf_init["A"])
        assert np.allclose(tf[spawned_idx], tf_expected, atol=1e-6)


def test_maximally_spaced_tf_mode_applies_to_fresh_spontaneous_births():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    type_cfg = exp_cfg.types["A"]
    type_cfg.max_agents = 3
    type_cfg.min_initial = 0
    type_cfg.max_initial = 0
    type_cfg.init_count = None
    type_cfg.biochem.tf_init_mode = "maximally_spaced_by_agent"
    type_cfg.biochem.tf_init_state_count = 3
    type_cfg.biochem.tf_init_state_std = 0.0
    type_cfg.perturbations.death_prob = 0.0
    type_cfg.perturbations.proliferation_prob = 0.0
    type_cfg.perturbations.spontaneous_births = SpontaneousBirthCfg(probability=1.0, count=3)

    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    _, state = env.reset(jax.random.PRNGKey(44))
    next_state = env.step_core(state, zero_actions)
    pop = next_state.pops["A"]
    tf_alive = np.asarray(pop.biochem.tf)[np.asarray(pop.alive, dtype=bool)].astype(np.float32)
    means = np.asarray(env._tf_state_means["A"])

    assert tf_alive.shape == (3, 4)
    np.testing.assert_allclose(
        np.sort(tf_alive, axis=0),
        np.sort(means, axis=0),
        atol=1e-3,
    )
    distances = np.linalg.norm(tf_alive[:, None, :] - means[None, :, :], axis=-1)
    np.testing.assert_array_equal(
        np.bincount(np.argmin(distances, axis=1), minlength=3),
        np.ones((3,), dtype=np.int64),
    )


def test_perturbation_proliferation_respects_min_division_time():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation={"enabled": False, "min_division_time": 3.0, "min_division_time_unit": "hour"},
            death=False,
        ),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=CERTAIN_PROBABILITY),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    blocked_pop = pop.replace(
        division_elapsed=jnp.where(pop.alive, jnp.zeros_like(pop.division_elapsed), pop.division_elapsed)
    )
    blocked_state = state.replace(pops={**state.pops, "A": blocked_pop}, cache=None)
    blocked_next = env.step_core(blocked_state, zero_actions)
    assert int(np.array(blocked_next.pops["A"].alive).sum()) == 1

    ready_pop = pop.replace(
        division_elapsed=jnp.where(pop.alive, jnp.full_like(pop.division_elapsed, 3.0), pop.division_elapsed)
    )
    ready_state = state.replace(pops={**state.pops, "A": ready_pop}, cache=None)
    ready_next = env.step_core(ready_state, zero_actions)
    assert int(np.array(ready_next.pops["A"].alive).sum()) == 2


def test_perturbation_death_respects_min_death_time():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation=False,
            death={"enabled": False, "min_death_time": 3.0, "min_death_time_unit": "hour"},
        ),
        perturbations=TypePerturbationsCfg(death_prob=CERTAIN_PROBABILITY, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(terms={}),
    )
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    blocked_pop = pop.replace(
        death_elapsed=jnp.where(pop.alive, jnp.zeros_like(pop.death_elapsed), pop.death_elapsed)
    )
    blocked_state = state.replace(pops={**state.pops, "A": blocked_pop}, cache=None)
    blocked_next = env.step_core(blocked_state, zero_actions)
    assert int(np.array(blocked_next.pops["A"].alive).sum()) == 1

    ready_pop = pop.replace(
        death_elapsed=jnp.where(pop.alive, jnp.full_like(pop.death_elapsed, 3.0), pop.death_elapsed)
    )
    ready_state = state.replace(pops={**state.pops, "A": ready_pop}, cache=None)
    ready_next = env.step_core(ready_state, zero_actions)
    assert int(np.array(ready_next.pops["A"].alive).sum()) == 0


def test_dead_agents_have_zero_state_and_observation():
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    ts = env.type_static["A"]
    pop = state.pops["A"]
    alive_mask = np.array(pop.alive)
    dead_indices = np.where(~alive_mask)[0]
    assert dead_indices.size > 0  # configuration keeps some slots unused at reset

    obs_pack = env._observe_pack(state)

    def _assert_zero_state(pop_state, idx):
        for arr in (
            pop_state.pos,
            pop_state.vel,
            pop_state.biochem.surf,
            pop_state.biochem.sec,
            pop_state.biochem.rec,
            pop_state.biochem.rec_act,
            pop_state.biochem.tf,
        ):
            np_arr = np.array(arr[idx])
            assert np.allclose(np_arr, 0.0), f"Expected zeros for agent {idx}, found {np_arr}"

    for idx in dead_indices:
        _assert_zero_state(pop, idx)
        assert np.allclose(np.array(obs_pack["A"][idx]), 0.0)

    # Dead agents ignore non-zero action inputs
    dead_idx = int(dead_indices[0])
    components = {}
    for name, dim in ts.action_dims.items():
        if dim == 0:
            continue
        arr = jnp.zeros((ts.N, dim), dtype=jnp.float32)
        arr = arr.at[dead_idx, :].set(1.0)
        components[name] = arr
    dead_action = pack_actions(components, ts.action_dims)
    state_after_dead_action = env.step_core(state, {"A": dead_action})
    pop_dead = state_after_dead_action.pops["A"]
    assert not bool(pop_dead.alive[dead_idx])
    _assert_zero_state(pop_dead, dead_idx)

    # Force an alive agent to die and ensure its state is zeroed afterwards
    alive_indices = np.where(alive_mask)[0]
    assert alive_indices.size > 0
    kill_idx = int(alive_indices[0])
    kill_components = {}
    for name, dim in ts.action_dims.items():
        if dim == 0:
            continue
        arr = jnp.zeros((ts.N, dim), dtype=jnp.float32)
        if name == "p_die":
            arr = arr.at[kill_idx, :].set(1.0)
        kill_components[name] = arr
    kill_action = pack_actions(kill_components, ts.action_dims)
    killed_state = env.step_core(state, {"A": kill_action})
    pop_killed = killed_state.pops["A"]
    assert not bool(pop_killed.alive[kill_idx])
    _assert_zero_state(pop_killed, kill_idx)
    obs_pack_killed = env._observe_pack(killed_state)
    assert np.allclose(np.array(obs_pack_killed["A"][kill_idx]), 0.0)


def test_zero_dim_world_field_observable():
    exp_cfg = load_experiment_cfg("proliferation_mutation.yaml")
    env = BioMAREnv(exp_cfg)

    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    field_value = jnp.array([3.5], dtype=state.fields.dtype)
    state = state.replace(fields=field_value)

    obs = env.observe_dict(state)
    pop = state.pops["A"]
    alive_mask = np.array(pop.alive)

    for idx, alive in enumerate(alive_mask):
        agent_id = f"A:{idx:05d}"
        agent_obs = np.array(obs[agent_id])
        if alive:
            assert agent_obs.size > 0
            assert agent_obs[0] == pytest.approx(float(field_value[0]))
        elif agent_obs.size > 0:
            assert np.allclose(agent_obs, 0.0)


def test_zero_dim_contact_observable_uses_neighbors():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["ligB"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean", "count"]),
        observables=ObservablesCfg(features=["contact:ligB:mean"]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(3)
    _, state = env.reset(key)

    pop = state.pops["A"]
    surf = pop.biochem.surf.at[0, 0].set(6.0).at[1, 0].set(0.0)
    pop = pop.replace(biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop})

    obs_pack = env._observe_pack(state.replace(cache=None))
    obs = np.array(obs_pack["A"])

    # In 0D, each agent's contact mean sees the other alive agent only.
    assert obs.shape == (2, 1)
    assert np.isclose(obs[0, 0], 0.0, atol=1e-5)
    assert np.isclose(obs[1, 0], 6.0, atol=1e-5)


def test_spatial_contact_mean_uses_adhesion_weighted_exposure():
    world = WorldCfg(dim=1, size=[8.0], grid=[8], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=3, reducers=["mean", "count"]),
        observables=ObservablesCfg(features=["contact:lig:mean"]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=1.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    pos = jnp.array([[0.0], [1.0], [2.5]], dtype=pop.pos.dtype)
    surf = pop.biochem.surf.at[1, 0].set(6.0)
    pop = pop.replace(pos=pos, biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop}, cache=None)

    obs = np.array(env._observe_pack(state)["A"])
    expected = ((2.0 / 3.0) * 6.0) / ((2.0 / 3.0) + (1.0 / 6.0))
    assert obs.shape == (3, 1)
    assert obs[0, 0] == pytest.approx(expected, abs=1e-5)


def test_spatial_contact_sum_uses_adhesion_weighted_sum():
    world = WorldCfg(dim=1, size=[8.0], grid=[8], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=3, reducers=["sum", "count"]),
        observables=ObservablesCfg(features=["contact:lig:sum"]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=1.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    pos = jnp.array([[0.0], [1.0], [2.5]], dtype=pop.pos.dtype)
    surf = pop.biochem.surf.at[1, 0].set(6.0)
    pop = pop.replace(pos=pos, biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop}, cache=None)

    obs = np.array(env._observe_pack(state)["A"])
    expected = (2.0 / 3.0) * 6.0
    assert obs.shape == (3, 1)
    assert obs[0, 0] == pytest.approx(expected, abs=1e-5)


def test_spatial_contactdir_uses_ligand_weighted_displacement():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[10, 10], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=3, reducers=["mean", "count"]),
        observables=ObservablesCfg(features=["contactdir:lig:x", "contactdir:lig:y"]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=1.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    pos = jnp.array([[5.0, 5.0], [5.0, 6.0], [6.0, 5.0]], dtype=pop.pos.dtype)
    surf = pop.biochem.surf.at[1, 0].set(2.0).at[2, 0].set(1.0)
    pop = pop.replace(pos=pos, biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop}, cache=None)

    obs = np.array(env._observe_pack(state)["A"])
    assert obs.shape == (3, 2)
    assert obs[0, 0] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert obs[0, 1] == pytest.approx(1.0 / 3.0, abs=1e-5)


def test_spatial_contact_features_batch_multiple_surface_channels_without_semantic_change():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[10, 10], fields={})
    features = [
        "contact:ligA:mean",
        "contact:ligB:mean",
        "contact:ligA:sum",
        "contact:ligB:sum",
        "contactdir:ligA:x",
        "contactdir:ligA:y",
        "contactdir:ligB:x",
        "contactdir:ligB:y",
    ]
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(
            surface=["ligA", "ligB"],
            secreted=[],
            receptors=[],
            tf_dim=1,
        ),
        contact=ContactCfg(radius=2.0, neighbor_limit=3, reducers=["mean"]),
        observables=ObservablesCfg(features=features),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    env = BioMAREnv(
        ExperimentCfg(
            world=world,
            biophysics=BiophysicsCfg(
                adhesion_pad=1.0,
                k_repulsion=0.0,
                k_adhesion=0.0,
            ),
            types={"A": type_cfg},
            rewards=RewardsCfg(),
        )
    )
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    pop = state.pops["A"]
    pop = pop.replace(
        pos=jnp.array(
            [[5.0, 5.0], [5.0, 6.0], [6.0, 5.0]],
            dtype=pop.pos.dtype,
        ),
        biochem=pop.biochem.replace(
            surf=jnp.array(
                [[0.0, 0.0], [2.0, 0.0], [0.0, 3.0]],
                dtype=pop.biochem.surf.dtype,
            )
        ),
    )
    state = state.replace(pops={"A": pop}, cache=None)

    obs = np.asarray(jax.jit(env._observe_pack)(state)["A"], dtype=np.float32)

    np.testing.assert_allclose(
        obs[0],
        np.array([1.0, 1.5, 4.0 / 3.0, 2.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32),
        atol=1e-3,
    )


def test_neighbors_alive_0d_truncates_by_smallest_global_index():
    all_alive = jnp.array([True, True, True, True, False], dtype=jnp.bool_)

    idx, mask = _neighbors_alive_0d(
        all_alive,
        start=1,
        count=3,
        neighbor_limit=2,
    )

    np.testing.assert_array_equal(
        np.array(idx),
        np.array(
            [
                [0, 2],
                [0, 1],
                [0, 1],
            ],
            dtype=np.int32,
        ),
    )
    np.testing.assert_array_equal(
        np.array(mask),
        np.array(
            [
                [True, True],
                [True, True],
                [True, True],
            ],
            dtype=bool,
        ),
    )


def test_zero_dim_unused_contact_skips_neighbor_cache():
    exp_cfg = load_experiment_cfg("population_ratio_basic_environment.yaml")
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    for type_name in env.types:
        ts = env.type_static[type_name]
        assert ts.D == 0
        assert ts.contact_radius > 0.0
        assert ts.neighbor_limit > 0
        assert env._type_0d_neighbor_cache_needed[type_name] is False
        assert state.cache.neighbors_idx[type_name].shape == (ts.N, 0)
        assert state.cache.neighbors_mask[type_name].shape == (ts.N, 0)

    next_state = env.step_core(state, _build_zero_actions(env))
    for type_name in env.types:
        ts = env.type_static[type_name]
        assert next_state.prev_neighbors_idx[type_name].shape == (ts.N, 0)
        assert next_state.prev_neighbors_mask[type_name].shape == (ts.N, 0)
        assert next_state.cache.neighbors_idx[type_name].shape == (ts.N, 0)
        assert next_state.cache.neighbors_mask[type_name].shape == (ts.N, 0)


def test_zero_dim_neighbor_reward_uses_all_to_all_without_neighbor_cache():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean", "count"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    rewards = RewardsCfg(terms={"quorum": RewardsTermCfg(weight=1.0, types=["A"], scope="individual")})
    env = BioMAREnv(ExperimentCfg(world=world, types={"A": type_cfg}, rewards=rewards))

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    assert env._type_0d_neighbor_cache_needed["A"] is False
    assert state.cache.neighbors_idx["A"].shape == (2, 0)
    assert state.cache.neighbors_mask["A"].shape == (2, 0)

    rewards_dict, _term_rewards = env._compute_rewards(state)
    assert float(rewards_dict["A:00000"]) == pytest.approx(1.0)
    assert float(rewards_dict["A:00001"]) == pytest.approx(1.0)


def test_zero_dim_prev_neighbor_reward_uses_all_to_all_without_neighbor_cache():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={
            "secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "secB": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=["secA", "secB"], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2, reducers=["mean", "count"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=["secA", "secB"],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    rewards = RewardsCfg(
        terms={
            "global_ratio": RewardsTermCfg(
                weight=2.0,
                scope="global",
                target=0.5,
                permissivity=0.2,
                types=["A"],
                state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
                state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
            )
        }
    )
    env = BioMAREnv(ExperimentCfg(world=world, types={"A": type_cfg}, rewards=rewards))

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    assert env._type_0d_neighbor_cache_needed["A"] is False
    assert state.cache.neighbors_idx["A"].shape == (2, 0)
    assert state.prev_neighbors_idx["A"].shape == (2, 0)

    pop = state.pops["A"]
    sec = pop.biochem.sec.at[0, 0].set(1.0).at[1, 1].set(1.0)
    state = state.replace(pops={**state.pops, "A": pop.replace(biochem=pop.biochem.replace(sec=sec))})

    reward = env._compute_global_reward(state)
    assert np.isfinite(float(reward))


def test_spatial_prev_neighbor_reward_uses_geometry_without_duplicate_cache_rows():
    world = WorldCfg(
        dim=2,
        size=[8.0, 8.0],
        grid=[8, 8],
        fields={
            "secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "secB": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=["secA", "secB"],
            receptors=[],
            tf_dim=2,
        ),
        contact=ContactCfg(radius=2.0, neighbor_limit=3, reducers=["mean", "count"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            secreted_release_channels=["secA", "secB"],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    rewards = RewardsCfg(
        terms={
            "global_ratio": RewardsTermCfg(
                weight=1.0,
                scope="global",
                target=0.5,
                permissivity=0.2,
                types=["A"],
                state_a={"species": "secA", "group": "secreted", "threshold": 1.0},
                state_b={"species": "secB", "group": "secreted", "threshold": 1.0},
            )
        }
    )
    env = BioMAREnv(ExperimentCfg(world=world, types={"A": type_cfg}, rewards=rewards))

    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    next_state = jax.jit(lambda s: env.step_core(s, _build_zero_actions(env)))(state)

    assert state.cache.geometry_idx.shape == (3, 3)
    assert state.cache.neighbors_idx["A"].shape == (3, 0)
    assert state.prev_neighbors_idx["A"].shape == (3, 3)
    assert next_state.prev_neighbors_idx["A"].shape == (3, 3)
    assert np.isfinite(float(env._compute_global_reward(next_state)))


def test_susceptibility_field_kills_agents():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"tox": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
    )
    sus = SusceptibilityCfg(field={"tox": SigmoidCfg(midpoint=0.1, steepness=10.0)})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=8,
        init_count=8,
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=4),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        susceptibility=sus,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)

    # Set a high field concentration to saturate the sigmoid.
    state = state.replace(fields=jnp.array([10.0], dtype=state.fields.dtype))
    zero_actions = _build_zero_actions(env)

    next_state = env.step_core(state, zero_actions)
    alive_after = np.array(next_state.pops["A"].alive)
    assert alive_after.sum() == 0, "all agents should die under extreme susceptibility exposure"


def test_susceptibility_surface_neighbor_kills_target_0d():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    sus = SusceptibilityCfg(surface={"lig": SigmoidCfg(midpoint=5.0, steepness=10.0)})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        susceptibility=sus,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(9)
    _, state = env.reset(key)

    pop = state.pops["A"]
    surf = pop.biochem.surf.at[0, 0].set(10.0).at[1, 0].set(0.0)
    pop = pop.replace(biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop})
    zero_actions = _build_zero_actions(env)

    next_state = env.step_core(state, zero_actions)
    alive_after = np.array(next_state.pops["A"].alive)
    assert alive_after[0] and not alive_after[1], "0D neighbor exposure should kill target but spare source"


def test_susceptibility_surface_neighbor_kills_target():
    world = WorldCfg(
        dim=1,
        size=[2.0],
        grid=[2],
        fields={},
    )
    sus = SusceptibilityCfg(surface={"lig": SigmoidCfg(midpoint=0.1, steepness=10.0)})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=4),
        contact=ContactCfg(radius=2.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        susceptibility=sus,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(1)
    _, state = env.reset(key)

    pop = state.pops["A"]
    pos = jnp.array([[0.0], [0.5]], dtype=pop.pos.dtype)
    surf = pop.biochem.surf.at[0, 0].set(10.0)
    pop = pop.replace(pos=pos, biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop})
    zero_actions = _build_zero_actions(env)

    next_state = env.step_core(state, zero_actions)
    alive_after = np.array(next_state.pops["A"].alive)
    assert alive_after[0] and not alive_after[1], "neighbor exposure should kill the susceptible agent but not the source"


def test_susceptibility_surface_uses_weighted_exposure():
    world = WorldCfg(dim=1, size=[8.0], grid=[8], fields={})
    sus = SusceptibilityCfg(surface={"lig": SigmoidCfg(midpoint=5.0, steepness=100.0)})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=3),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        susceptibility=sus,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=1.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["A"]
    pos = jnp.array([[0.0], [1.0], [2.5]], dtype=pop.pos.dtype)
    surf = pop.biochem.surf.at[1, 0].set(6.0)
    pop = pop.replace(pos=pos, biochem=pop.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop}, cache=None)

    next_state = env.step_core(state, _build_zero_actions(env))
    np.testing.assert_array_equal(np.array(next_state.pops["A"].alive), np.array([True, True, True]))


def _susceptibility_surface_reducer_env(reducer: str):
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    a_sus = SusceptibilityCfg(
        surface={"lig": SigmoidCfg(midpoint=6.5, steepness=100.0, reducer=reducer)}
    )
    type_a = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=3.0, neighbor_limit=4),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        susceptibility=a_sus,
        perturbations=TypePerturbationsCfg(),
    )
    type_b = AgentTypeCfg(
        name="B",
        max_agents=2,
        init_count=2,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["lig"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=3.0, neighbor_limit=4),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=1.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"A": type_a, "B": type_b},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_a = state.pops["A"]
    pop_b = state.pops["B"]
    pop_a = pop_a.replace(pos=jnp.array([[0.0]], dtype=pop_a.pos.dtype))
    pop_b = pop_b.replace(
        pos=jnp.array([[1.0], [1.2]], dtype=pop_b.pos.dtype),
        biochem=pop_b.biochem.replace(surf=jnp.full((2, 1), 6.0, dtype=pop_b.biochem.surf.dtype)),
    )
    state = state.replace(pops={**state.pops, "A": pop_a, "B": pop_b}, cache=None)
    return env, state


def test_susceptibility_surface_reducer_mean_keeps_weighted_average():
    env, state = _susceptibility_surface_reducer_env("mean")
    cache = env.rebuild_step_cache(state).cache

    prob = env._susceptibility_prob(
        env.type_static["A"],
        state.fields,
        state.pops["A"],
        state,
        cache,
    )

    assert float(prob[0]) < 1e-4


def test_susceptibility_surface_reducer_sum_uses_weighted_sum():
    env, state = _susceptibility_surface_reducer_env("sum")
    cache = env.rebuild_step_cache(state).cache

    prob = env._susceptibility_prob(
        env.type_static["A"],
        state.fields,
        state.pops["A"],
        state,
        cache,
    )

    assert float(prob[0]) > 0.999


def test_untrainable_static_actions_and_random_motion():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[10, 10], fields={"c1": WorldFieldCfg()})
    static_cfg = StaticActionsCfg(
        surface_prod={"s1": 1.0},
        surface_decay={"s1": 0.2},
        secreted_prod={"c1": 0.5},
        secreted_decay={"c1": 0.1},
        secreted_release={"c1": 0.05},
        random_move_scale=0.5,
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=3,
        init_count=3,
        trainable=False,
        physics=PhysicsCfg(stationary=False, vmax=2.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["s1"], secreted=["c1"], receptors=[], tf_dim=4),
        contact=ContactCfg(radius=1.0, neighbor_limit=4),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["s1"],
            surface_decay_channels=["s1"],
            secreted_prod_channels=["c1"],
            secreted_decay_channels=["c1"],
            secreted_release_channels=["c1"],
        ),
        static_actions=static_cfg,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)

    next_state = env.step_core(state, {})
    pop_next = next_state.pops["A"]

    surf_vals = np.array(pop_next.biochem.surf)
    sec_vals = np.array(pop_next.biochem.sec)
    # Static production/decay should yield positive concentrations.
    assert np.all(surf_vals > 0.0)
    assert np.all(sec_vals > 0.0)

    vel = np.array(pop_next.vel)
    vmax_scaled = static_cfg.random_move_scale * type_cfg.physics.vmax + 1e-6
    assert np.all(np.abs(vel) <= vmax_scaled)
    # Random walk should usually move at least one agent (extremely low probability of all zeros).
    assert np.any(np.abs(vel) > 0.0)

def test_trainable_static_actions_override_policy():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={"c1": WorldFieldCfg()})
    static_cfg = StaticActionsCfg(
        surface_prod={"s1": 1.0},
        secreted_prod={"c1": 0.5},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["s1", "s2"], secreted=["c1"], receptors=[], tf_dim=2),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["s1", "s2"],
            surface_decay_channels=["s1", "s2"],
            secreted_prod_channels=["c1"],
            secreted_decay_channels=["c1"],
            secreted_release_channels=["c1"],
        ),
        static_actions=static_cfg,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]

    components = {
        "surf_prod": jnp.array([[0.0, 0.2]], dtype=jnp.float32),
        "surf_decay": jnp.full((1, 2), 0.1, dtype=jnp.float32),
        "sec_prod": jnp.array([[0.1]], dtype=jnp.float32),
        "sec_decay": jnp.array([[0.1]], dtype=jnp.float32),
        "sec_release": jnp.array([[0.0]], dtype=jnp.float32),
    }
    actions = {"cell": pack_actions(components, ts.action_dims)}

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    next_state = env.step_core(state, actions)
    pop_next = next_state.pops["cell"]

    surf_dtype = pop_next.biochem.surf.dtype
    sec_dtype = pop_next.biochem.sec.dtype
    expected_surf = np.array(
        update_surface(
            jnp.zeros((1, ts.L), dtype=surf_dtype),
            jnp.array([[1.0, 0.2]], dtype=surf_dtype),
            jnp.full((1, ts.L), 0.1, dtype=surf_dtype),
            ts.dt,
        )
    )
    expected_sec, _ = update_secreted_internal(
        jnp.zeros((1, ts.P), dtype=sec_dtype),
        jnp.array([[0.5]], dtype=sec_dtype),
        jnp.full((1, ts.P), 0.1, dtype=sec_dtype),
        jnp.zeros((1, ts.P), dtype=sec_dtype),
        ts.dt,
    )

    surf_vals = np.array(pop_next.biochem.surf)
    sec_vals = np.array(pop_next.biochem.sec)
    assert np.allclose(surf_vals, expected_surf, atol=1e-3)
    assert np.allclose(sec_vals, np.array(expected_sec), atol=1e-3)
    # Static override should leave policy-driven channels (s2) unchanged relative to provided policy value.
    assert surf_vals[0, 1] > 0.0


def test_trainable_random_move_scale_overrides_velocity_actions():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[10, 10], fields={})
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=4,
        init_count=4,
        trainable=True,
        physics=PhysicsCfg(stationary=False, vmax=2.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=True,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(random_move_scale=0.5),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]

    commanded_vel = jnp.full((ts.N, ts.D), 0.75, dtype=jnp.float32)
    actions = {"cell": pack_actions({"vel": commanded_vel}, ts.action_dims)}

    _, state = env.reset(jax.random.PRNGKey(0))
    state_a = state.replace(rng_key=jax.random.PRNGKey(1))
    state_b = state.replace(rng_key=jax.random.PRNGKey(2))

    next_a = env.step_core(state_a, actions)
    next_b = env.step_core(state_b, actions)

    vel_a = np.array(next_a.pops["cell"].vel)
    vel_b = np.array(next_b.pops["cell"].vel)
    vmax_scaled = type_cfg.static_actions.random_move_scale * type_cfg.physics.vmax + 1e-6

    assert np.all(np.abs(vel_a) <= vmax_scaled)
    assert np.all(np.abs(vel_b) <= vmax_scaled)
    assert not np.allclose(vel_a, vel_b, atol=1e-6)


def test_machinery_production_capacity_reweights_all_production_and_sets_surface_stress():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["lig", "stress"], secreted=["secA"], receptors=["rec"], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["lig"],
            surface_decay_channels=["lig"],
            secreted_prod_channels=["secA"],
            secreted_decay_channels=["secA"],
            secreted_release_channels=["secA"],
            receptor_prod_channels=["rec"],
            receptor_decay_channels=["rec"],
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
        biophysics=BiophysicsCfg(
            machinery={
                "production": {
                    "enabled": True,
                    "capacity": 2.0,
                    "sharpness": 2.0,
                    "interference_strength": 1.0,
                },
                "stress": {"cell": {"family": "surface", "channel": "stress"}},
            }
        ),
    )
    validate_experiment(exp_cfg)
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {
                "surf_prod": jnp.array([[2.0]], dtype=jnp.float32),
                "surf_decay": jnp.zeros((1, 1), dtype=jnp.float32),
                "sec_prod": jnp.array([[2.0]], dtype=jnp.float32),
                "sec_decay": jnp.zeros((1, 1), dtype=jnp.float32),
                "sec_release": jnp.zeros((1, 1), dtype=jnp.float32),
                "rec_prod": jnp.array([[2.0]], dtype=jnp.float32),
                "rec_decay": jnp.zeros((1, 1), dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }
    _, state = env.reset(jax.random.PRNGKey(0))
    next_state = env.step_core(state, actions)

    diversity_adjusted_total = 1.0 + 1.0 + 2.0
    scale = (1.0 + (diversity_adjusted_total / 2.0) ** 2.0) ** -0.5
    expected_total = diversity_adjusted_total * scale
    expected_stress = expected_total / 2.0
    assert float(next_state.production_rates["cell"][0]) == pytest.approx(expected_total, rel=2e-3)
    assert next_state.secreted_production_rates["cell"].shape == (1, 1)
    assert float(next_state.secreted_production_rates["cell"][0, 0]) == pytest.approx(
        scale,
        rel=2e-3,
    )
    assert float(next_state.pops["cell"].biochem.surf[0, 1]) == pytest.approx(expected_stress, rel=2e-3)


def test_machinery_endocytosis_capacity_reports_effective_rate():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            field_endocytosis_channels=["secA"],
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
        biophysics=BiophysicsCfg(
            machinery={"endocytosis": {"enabled": True, "capacity": 0.5, "sharpness": 2.0}}
        ),
    )
    validate_experiment(exp_cfg)
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {"field_endocytosis": jnp.array([[2.0]], dtype=jnp.float32)},
            ts.action_dims,
        )
    }
    _, state = env.reset(jax.random.PRNGKey(0))
    next_state = env.step_core(state, actions)

    expected = 2.0 * (1.0 + (2.0 / 0.5) ** 2.0) ** -0.5
    assert float(next_state.endocytosis_rates["cell"][0, 0]) == pytest.approx(expected, rel=2e-3)


def test_machinery_secreted_stress_fixed_release_uses_effective_secretion_capacity():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={
            "secA": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "stress": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=["secA", "stress"], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            secreted_prod_channels=["secA"],
            secreted_decay_channels=["secA"],
            secreted_release_channels=["secA"],
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
        biophysics=BiophysicsCfg(
            machinery={
                "production": {"enabled": True, "capacity": 10.0, "sharpness": 2.0},
                "secretion": {"enabled": True, "capacity": 1.0, "sharpness": 2.0},
                "stress": {
                    "cell": {
                        "family": "secreted",
                        "channel": "stress",
                        "release_rate": 3.0,
                        "field": "stress",
                    }
                },
            }
        ),
    )
    validate_experiment(exp_cfg)
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]
    actions = {
        "cell": pack_actions(
            {
                "sec_prod": jnp.array([[10.0]], dtype=jnp.float32),
                "sec_decay": jnp.zeros((1, 1), dtype=jnp.float32),
                "sec_release": jnp.array([[3.0]], dtype=jnp.float32),
            },
            ts.action_dims,
        )
    }
    _, state = env.reset(jax.random.PRNGKey(0))
    next_state = env.step_core(state, actions)

    production_scale = (1.0 + (10.0 / 10.0) ** 2.0) ** -0.5
    expected_stress = (10.0 * production_scale) / 10.0
    secretion_scale = (1.0 + ((3.0 + 3.0) / 1.0) ** 2.0) ** -0.5
    expected_stress_efflux = expected_stress * (3.0 * secretion_scale) * ts.step_duration
    stress_field_idx = env.world_static.field_names.index("stress")
    assert float(next_state.pops["cell"].biochem.sec[0, 1]) == pytest.approx(expected_stress, rel=2e-3)
    assert float(next_state.field_efflux["cell"][0, stress_field_idx]) == pytest.approx(
        expected_stress_efflux,
        rel=2e-3,
    )


def test_active_drift_updates_position_without_contacts():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[10, 10], fields={})
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=2.0, dt=1.0, cell_radius=0.4),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=0.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=True,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["cell"]
    pos = jnp.array([[5.0, 5.0]], dtype=pop.pos.dtype)
    state = state.replace(pops={**state.pops, "cell": pop.replace(pos=pos)}, cache=None)

    assert pop.pos.dtype == jnp.float32
    assert pop.vel.dtype == jnp.float32
    assert pop.cell_radius.dtype == jnp.float32
    assert state.active_vel["cell"].dtype == jnp.float32
    np.testing.assert_array_equal(
        np.asarray(pop.cell_radius),
        np.full((1,), np.float32(0.4), dtype=np.float32),
    )

    commanded_vel = jnp.array([[0.123456, -0.234567]], dtype=jnp.float32)
    actions = {"cell": pack_actions({"vel": commanded_vel}, ts.action_dims)}
    next_state = env.step_core(state, actions)

    next_pop = next_state.pops["cell"]
    assert next_pop.pos.dtype == jnp.float32
    assert next_pop.vel.dtype == jnp.float32
    assert next_pop.cell_radius.dtype == jnp.float32
    assert next_state.active_vel["cell"].dtype == jnp.float32
    np.testing.assert_array_equal(
        np.asarray(next_state.active_vel["cell"]),
        np.asarray(commanded_vel),
    )
    np.testing.assert_array_equal(
        np.asarray(next_pop.vel),
        np.asarray(commanded_vel),
    )
    np.testing.assert_array_equal(
        np.asarray(next_pop.pos),
        np.asarray(pos + commanded_vel),
    )


def test_zero_dimensional_spatial_state_uses_fp32_empty_leaves():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    for type_name in env.types:
        pop = state.pops[type_name]
        assert pop.pos.dtype == jnp.float32
        assert pop.vel.dtype == jnp.float32
        assert pop.cell_radius.dtype == jnp.float32
        assert state.active_vel[type_name].dtype == jnp.float32


def test_active_velocity_action_is_clamped_by_vmax_per_axis_without_contacts():
    world = WorldCfg(dim=2, size=[10.0, 10.0], grid=[10, 10], fields={})
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=1.0, dt=1.0, cell_radius=0.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=0.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=True,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop = state.pops["cell"]
    pos = jnp.array([[5.0, 5.0]], dtype=pop.pos.dtype)
    state = state.replace(pops={**state.pops, "cell": pop.replace(pos=pos)}, cache=None)

    commanded_vel = jnp.array([[3.0, 4.0]], dtype=jnp.float32)
    actions = {"cell": pack_actions({"vel": commanded_vel}, ts.action_dims)}
    next_state = env.step_core(state, actions)

    next_vel = np.array(next_state.pops["cell"].vel[0], dtype=np.float32)
    next_pos = np.array(next_state.pops["cell"].pos[0], dtype=np.float32)
    np.testing.assert_allclose(next_vel, np.array([1.0, 1.0], dtype=np.float32), atol=2e-3)
    np.testing.assert_allclose(next_pos, np.array([6.0, 6.0], dtype=np.float32), atol=2e-3)
    assert np.all(np.abs(next_vel) <= ts.vmax + 2e-3)


def test_active_velocity_cap_does_not_limit_neighbor_forces():
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    obstacle_cfg = AgentTypeCfg(
        name="obstacle",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    mover_cfg = AgentTypeCfg(
        name="mover",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=1.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(velocity=True),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=1.0, k_adhesion=0.0),
        types={"obstacle": obstacle_cfg, "mover": mover_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_obstacle = state.pops["obstacle"].replace(pos=jnp.array([[5.0]], dtype=state.pops["obstacle"].pos.dtype))
    pop_mover = state.pops["mover"].replace(pos=jnp.array([[4.5]], dtype=state.pops["mover"].pos.dtype))
    state = state.replace(
        pops={**state.pops, "obstacle": pop_obstacle, "mover": pop_mover},
        cache=None,
    )

    ts = env.type_static["mover"]
    actions = _build_zero_actions(env)
    actions["mover"] = pack_actions({"vel": jnp.array([[5.0]], dtype=jnp.float32)}, ts.action_dims)
    next_state = env.step_core(state, actions)

    mover_pos = float(np.array(next_state.pops["mover"].pos[0, 0]))
    mover_vel = float(np.array(next_state.pops["mover"].vel[0, 0]))
    assert mover_vel == pytest.approx(-1.5, abs=1e-5)
    assert mover_pos == pytest.approx(3.0, abs=1e-5)


def test_surface_molecule_adhesion_adds_attractive_force():
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    obstacle_cfg = AgentTypeCfg(
        name="obstacle",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["cad"], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    mover_cfg = AgentTypeCfg(
        name="mover",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["cad"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(
            adhesion_pad=1.0,
            k_repulsion=0.0,
            k_adhesion=0.0,
            surface_mechanics=SurfaceMechanicsCfg(
                enabled=True,
                molecules=["cad"],
                adhesion_affinity={"cad": {"cad": 3.0}},
            ),
        ),
        types={"obstacle": obstacle_cfg, "mover": mover_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_obstacle = state.pops["obstacle"].replace(
        pos=jnp.array([[4.5]], dtype=state.pops["obstacle"].pos.dtype),
        biochem=state.pops["obstacle"].biochem.replace(
            surf=jnp.array([[1.0]], dtype=state.pops["obstacle"].biochem.surf.dtype)
        ),
    )
    pop_mover = state.pops["mover"].replace(
        pos=jnp.array([[2.0]], dtype=state.pops["mover"].pos.dtype),
        biochem=state.pops["mover"].biochem.replace(
            surf=jnp.array([[1.0]], dtype=state.pops["mover"].biochem.surf.dtype)
        ),
    )
    state = state.replace(pops={**state.pops, "obstacle": pop_obstacle, "mover": pop_mover}, cache=None)

    next_state = jax.jit(env.step_core)(state, _build_zero_actions(env))

    mover_pos = float(np.array(next_state.pops["mover"].pos[0, 0]))
    mover_vel = float(np.array(next_state.pops["mover"].vel[0, 0]))
    assert mover_vel == pytest.approx(0.5, abs=1e-5)
    assert mover_pos == pytest.approx(2.5, abs=1e-5)


def test_surface_molecule_adhesion_cannot_override_physical_overlap_repulsion():
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    obstacle_cfg = AgentTypeCfg(
        name="obstacle",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["cad"], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    mover_cfg = AgentTypeCfg(
        name="mover",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["cad"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(
            adhesion_pad=1.0,
            k_repulsion=1.0,
            k_adhesion=0.0,
            surface_mechanics=SurfaceMechanicsCfg(
                enabled=True,
                molecules=["cad"],
                adhesion_affinity={"cad": {"cad": 10.0}},
            ),
        ),
        types={"obstacle": obstacle_cfg, "mover": mover_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_obstacle = state.pops["obstacle"].replace(
        pos=jnp.array([[5.0]], dtype=state.pops["obstacle"].pos.dtype),
        biochem=state.pops["obstacle"].biochem.replace(
            surf=jnp.array([[1.0]], dtype=state.pops["obstacle"].biochem.surf.dtype)
        ),
    )
    pop_mover = state.pops["mover"].replace(
        pos=jnp.array([[4.0]], dtype=state.pops["mover"].pos.dtype),
        biochem=state.pops["mover"].biochem.replace(
            surf=jnp.array([[1.0]], dtype=state.pops["mover"].biochem.surf.dtype)
        ),
    )
    state = state.replace(pops={**state.pops, "obstacle": pop_obstacle, "mover": pop_mover}, cache=None)

    next_state = jax.jit(env.step_core)(state, _build_zero_actions(env))

    mover_pos = float(np.array(next_state.pops["mover"].pos[0, 0]))
    mover_vel = float(np.array(next_state.pops["mover"].vel[0, 0]))
    assert mover_vel == pytest.approx(-1.0, abs=1e-5)
    assert mover_pos == pytest.approx(3.0, abs=1e-5)


def test_surface_molecule_repulsion_adds_repulsive_force():
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    obstacle_cfg = AgentTypeCfg(
        name="obstacle",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["eph"], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    mover_cfg = AgentTypeCfg(
        name="mover",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=["eph"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(
            adhesion_pad=0.0,
            k_repulsion=0.0,
            k_adhesion=0.0,
            surface_mechanics=SurfaceMechanicsCfg(
                enabled=True,
                molecules=["eph"],
                repulsion_affinity={"eph": {"eph": 0.5}},
            ),
        ),
        types={"obstacle": obstacle_cfg, "mover": mover_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_obstacle = state.pops["obstacle"].replace(
        pos=jnp.array([[5.0]], dtype=state.pops["obstacle"].pos.dtype),
        biochem=state.pops["obstacle"].biochem.replace(
            surf=jnp.array([[1.0]], dtype=state.pops["obstacle"].biochem.surf.dtype)
        ),
    )
    pop_mover = state.pops["mover"].replace(
        pos=jnp.array([[4.0]], dtype=state.pops["mover"].pos.dtype),
        biochem=state.pops["mover"].biochem.replace(
            surf=jnp.array([[1.0]], dtype=state.pops["mover"].biochem.surf.dtype)
        ),
    )
    state = state.replace(pops={**state.pops, "obstacle": pop_obstacle, "mover": pop_mover}, cache=None)

    next_state = env.step_core(state, _build_zero_actions(env))

    mover_pos = float(np.array(next_state.pops["mover"].pos[0, 0]))
    mover_vel = float(np.array(next_state.pops["mover"].vel[0, 0]))
    assert mover_vel == pytest.approx(-0.5, abs=1e-5)
    assert mover_pos == pytest.approx(3.5, abs=1e-5)


def test_energy_reward_penalizes_active_velocity_not_neighbor_forces():
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    obstacle_cfg = AgentTypeCfg(
        name="obstacle",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    mover_cfg = AgentTypeCfg(
        name="mover",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=1.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(velocity=True),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=1.0, k_adhesion=0.0),
        types={"obstacle": obstacle_cfg, "mover": mover_cfg},
        rewards=RewardsCfg(
            terms={"energy": RewardsTermCfg(weight=1.0, types=["mover"], scope="global")}
        ),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_obstacle = state.pops["obstacle"].replace(pos=jnp.array([[5.0]], dtype=state.pops["obstacle"].pos.dtype))
    pop_mover = state.pops["mover"].replace(pos=jnp.array([[4.5]], dtype=state.pops["mover"].pos.dtype))
    state = state.replace(
        pops={**state.pops, "obstacle": pop_obstacle, "mover": pop_mover},
        cache=None,
    )

    ts = env.type_static["mover"]
    actions = _build_zero_actions(env)
    actions["mover"] = pack_actions({"vel": jnp.array([[5.0]], dtype=jnp.float32)}, ts.action_dims)
    next_state = env.step_core(state, actions)

    active_vel = float(np.array(next_state.active_vel["mover"][0, 0]))
    net_vel = float(np.array(next_state.pops["mover"].vel[0, 0]))
    reward = float(env._compute_global_reward(next_state))
    assert active_vel == pytest.approx(1.0, abs=1e-5)
    assert net_vel == pytest.approx(-1.5, abs=1e-5)
    assert reward == pytest.approx(-1.0, abs=1e-5)


def test_stationary_agents_exert_forces_without_moving():
    world = WorldCfg(dim=1, size=[10.0], grid=[10], fields={})
    obstacle_cfg = AgentTypeCfg(
        name="obstacle",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    mover_cfg = AgentTypeCfg(
        name="mover",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=False, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=1.0, k_adhesion=0.0),
        types={"obstacle": obstacle_cfg, "mover": mover_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))

    pop_obstacle = state.pops["obstacle"].replace(pos=jnp.array([[5.0]], dtype=state.pops["obstacle"].pos.dtype))
    pop_mover = state.pops["mover"].replace(pos=jnp.array([[4.5]], dtype=state.pops["mover"].pos.dtype))
    state = state.replace(
        pops={**state.pops, "obstacle": pop_obstacle, "mover": pop_mover},
        cache=None,
    )

    next_state = env.step_core(state, _build_zero_actions(env))
    obstacle_pos = float(np.array(next_state.pops["obstacle"].pos[0, 0]))
    mover_pos = float(np.array(next_state.pops["mover"].pos[0, 0]))

    assert obstacle_pos == pytest.approx(5.0, abs=1e-5)
    assert mover_pos == pytest.approx(3.0, abs=1e-5)


def test_trainable_static_receptor_override():
    world = WorldCfg(dim=0, size=[1.0], grid=[1])
    static_cfg = StaticActionsCfg(
        receptor_prod={"r1": 1.5},
        receptor_decay={"r1": 0.05},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=["r1", "r2"], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=2),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=["r1", "r2"],
            receptor_decay_channels=["r1", "r2"],
        ),
        static_actions=static_cfg,
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    ts = env.type_static["cell"]

    components = {
        "rec_prod": jnp.array([[0.2, 0.3]], dtype=jnp.float32),
        "rec_decay": jnp.array([[0.1, 0.1]], dtype=jnp.float32),
    }
    actions = {"cell": pack_actions(components, ts.action_dims)}

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)
    pop = state.pops["cell"]

    next_state = env.step_core(state, actions)
    pop_next = next_state.pops["cell"]

    rec_dtype = pop_next.biochem.rec.dtype
    expected = np.array(
        update_receptors(
            pop.biochem.rec,
            jnp.array([[1.5, 0.3]], dtype=rec_dtype),
            jnp.array([[0.05, 0.1]], dtype=rec_dtype),
            ts.dt,
        )
    )

    rec_vals = np.array(pop_next.biochem.rec)
    assert np.allclose(rec_vals, expected, atol=1e-2)
    # Static override should only affect r1; r2 follows the policy-provided action.
    assert rec_vals[0, 1] > 0.0


def test_exogenous_abs_deviation_multi_input_mean():
    world = WorldCfg(
        dim=0,
        fields={
            "a": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one"),
            "b": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "out": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="abs_deviation",
                input_fields=["a", "b"],
                output_field="out",
                mode="set",
                params={"mode": "constant", "value": 0.0, "reducer": "mean"},
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)
    env = BioMAREnv(exp_cfg)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)
    out_idx = env.world_static.field_names.index("out")
    out_val = np.array(state.fields[out_idx])
    assert np.isclose(out_val, 0.5, atol=1e-3)


def test_exogenous_abs_deviation_can_use_target_input_field():
    world = WorldCfg(
        dim=0,
        fields={
            "ligH_mean": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one"),
            "ligH_target": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "deviation": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        static_actions=StaticActionsCfg(),
    )
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="time_signal",
                output_field="ligH_target",
                mode="set",
                params={"mode": "constant", "value": 3.0},
            ),
            ExogenousFunctionCfg(
                name="abs_deviation",
                input_fields=["ligH_mean", "ligH_target"],
                output_field="deviation",
                mode="set",
                params={"target_field": "ligH_target", "reducer": "first"},
            ),
        ],
        surface_density=ExogenousSurfaceDensityCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    deviation_idx = env.world_static.field_names.index("deviation")

    assert np.isclose(np.array(state.fields[deviation_idx]), 2.0, atol=1e-3)


def test_exogenous_abs_deviation_random_steps_series_and_hold():
    world = WorldCfg(
        dim=0,
        fields={
            "secH": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "out": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    params = {
        "mode": "random_steps",
        "k": 4,
        "min_value": 0.0,
        "max_value": 5.0,
        "min_interval": 2,
        "max_interval": 4,
        "seed": 17,
        "reducer": "mean",
    }
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="abs_deviation",
                input_fields=["secH"],
                output_field="out",
                mode="set",
                params=params,
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    rollout_steps = 25
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)
    out_idx = env.world_static.field_names.index("out")

    observed = []
    for _ in range(rollout_steps):
        observed.append(float(np.array(state.fields[out_idx])))
        state = env.step_core(state, zero_actions)
    observed = np.asarray(observed, dtype=np.float32)

    k = int(params["k"])
    min_value = float(params["min_value"])
    max_value = float(params["max_value"])
    min_interval = int(params["min_interval"])
    max_interval = int(params["max_interval"])
    seed = int(params["seed"])
    k_val, k_interval = jax.random.split(jax.random.PRNGKey(seed), 2)
    values = np.asarray(
        jax.random.uniform(
            k_val,
            shape=(k,),
            minval=jnp.asarray(min_value, dtype=jnp.float32),
            maxval=jnp.asarray(max_value, dtype=jnp.float32),
            dtype=jnp.float32,
        )
    )
    intervals = np.asarray(
        jax.random.randint(
            k_interval,
            shape=(k,),
            minval=min_interval,
            maxval=max_interval + 1,
            dtype=jnp.int32,
        )
    )
    cumulative = np.cumsum(intervals)
    steps = np.arange(rollout_steps, dtype=np.int32)
    idx = np.searchsorted(cumulative, steps, side="right")
    idx = np.clip(idx, 0, k - 1)
    expected = values[idx]

    assert np.allclose(observed, expected, atol=3e-2)
    assert np.all(observed >= min_value - 1e-3)
    assert np.all(observed <= max_value + 1e-3)
    total_duration = int(cumulative[-1])
    if total_duration < rollout_steps:
        held = observed[total_duration:]
        assert np.allclose(held, observed[total_duration - 1], atol=1e-4)


def test_exogenous_abs_deviation_random_steps_uses_env_key_when_seed_unspecified():
    world = WorldCfg(
        dim=0,
        fields={
            "secH": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
            "out": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    params = {
        "mode": "random_steps",
        "k": 4,
        "min_value": 0.0,
        "max_value": 5.0,
        "min_interval": 2,
        "max_interval": 4,
        "reducer": "mean",
    }
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="abs_deviation",
                input_fields=["secH"],
                output_field="out",
                mode="set",
                params=params,
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    out_idx = env.world_static.field_names.index("out")

    def rollout(seed: int, steps: int = 20) -> np.ndarray:
        key = jax.random.PRNGKey(seed)
        _, state = env.reset(key)
        observed = []
        for _ in range(steps):
            observed.append(float(np.array(state.fields[out_idx])))
            state = env.step_core(state, zero_actions)
        return np.asarray(observed, dtype=np.float32)

    series_a = rollout(11)
    series_a_repeat = rollout(11)
    series_b = rollout(19)

    assert np.allclose(series_a, series_a_repeat, atol=1e-5)
    assert not np.allclose(series_a, series_b, atol=1e-5)


def test_exogenous_time_signal_random_steps_series_and_hold():
    world = WorldCfg(
        dim=2,
        size=[4.0, 4.0],
        grid=[4, 4],
        fields={
            "drug": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=1.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    params = {
        "mode": "random_steps",
        "k": 2,
        "min_value": 20.0,
        "max_value": 100.0,
        "min_interval": 96,
        "max_interval": 96,
        "seed": 17,
    }
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="time_signal",
                input_fields=[],
                output_field="drug",
                mode="set",
                params=params,
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    drug_idx = env.world_static.field_names.index("drug")

    rollout_steps = 120
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)

    observed = []
    for _ in range(rollout_steps):
        observed.append(np.array(state.fields[drug_idx], dtype=np.float32))
        state = env.step_core(state, zero_actions)
    observed = np.asarray(observed, dtype=np.float32)

    k_val, _k_interval = jax.random.split(jax.random.PRNGKey(int(params["seed"])), 2)
    values = np.asarray(
        jax.random.uniform(
            k_val,
            shape=(2,),
            minval=jnp.asarray(params["min_value"], dtype=jnp.float32),
            maxval=jnp.asarray(params["max_value"], dtype=jnp.float32),
            dtype=jnp.float32,
        )
    )
    cumulative = np.array([96, 192], dtype=np.int32)
    steps = np.arange(rollout_steps, dtype=np.int32)
    idx = np.searchsorted(cumulative, steps, side="right")
    idx = np.clip(idx, 0, 1)
    expected = values[idx][:, None, None]
    atol = 5e-2  # fields are stored on the grid in float16, so exact raw samples are quantized

    assert np.allclose(observed, expected, atol=atol)
    assert np.allclose(observed[:96], values[0], atol=atol)
    assert np.allclose(observed[96:], values[1], atol=atol)


def test_exogenous_time_signal_sine_daily_noise_holds_noise_within_day():
    params = {
        "mode": "sine_daily_noise",
        "base": 1.0,
        "amp": 0.2,
        "period": 360.0,
        "phase": 0.0,
        "noise_scale": 1.0,
        "noise_interval": 1.0,
        "noise_seed": 13,
    }
    cfg = SimpleNamespace(params=params)

    def observed(step):
        return float(
            np.asarray(
                time_signal(
                    jnp.asarray(step, dtype=jnp.float32),
                    jnp.zeros((0,), dtype=jnp.float32),
                    None,
                    cfg,
                    exogenous_key=None,
                    world_static=None,
                    spatial_shape=(),
                    dtype=jnp.float32,
                )
            )
        )

    def seasonal(step):
        omega = 2.0 * np.pi / params["period"]
        return params["base"] + params["amp"] * np.sin(omega * step + params["phase"])

    noise_start = observed(3.0) - seasonal(3.0)
    noise_substep = observed(3.75) - seasonal(3.75)
    noise_next_day = observed(4.0) - seasonal(4.0)

    assert np.isclose(noise_start, noise_substep, atol=1e-6)
    assert not np.isclose(noise_start, noise_next_day, atol=1e-4)

    no_noise_cfg = SimpleNamespace(params={**params, "noise_scale": 0.0})
    no_noise = time_signal(
        jnp.asarray(3.75, dtype=jnp.float32),
        jnp.zeros((0,), dtype=jnp.float32),
        None,
        no_noise_cfg,
        exogenous_key=None,
        world_static=None,
        spatial_shape=(),
        dtype=jnp.float32,
    )
    assert np.isclose(float(np.asarray(no_noise)), seasonal(3.75), atol=1e-6)


def test_exogenous_surface_density_gaussian_preserves_mass():
    world = WorldCfg(
        dim=2,
        size=[8.0, 8.0],
        grid=[16, 16],
        fields={
            "dens": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["ligA"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=2.0, neighbor_limit=4, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["ligA"],
            surface_decay_channels=["ligA"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(
            surface_prod={"ligA": 1.0},
            surface_decay={"ligA": 0.0},
        ),
    )
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="surface_density",
                input_fields=[],
                output_field="dens",
                mode="set",
                surface_ligands=["ligA"],
                params={"reducer": "mean"},
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(gaussian_sigma_scale=0.5, normalize_kernel=True),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)
    key = jax.random.PRNGKey(DEFAULT_SEED)
    _, state = env.reset(key)
    next_state = env.step_core(state, zero_actions)
    pop = next_state.pops["cell"]
    expected_mass = np.array(pop.biochem.surf[:, 0] * pop.alive.astype(pop.biochem.surf.dtype)).sum()
    dens_idx = env.world_static.field_names.index("dens")
    actual_mass = np.array(next_state.fields[dens_idx]).sum() * env.world_static.voxel_measure
    assert np.isclose(actual_mass, expected_mass, atol=1e-2)


@pytest.mark.parametrize(
    ("shape", "axis"),
    [
        ((3, 11), 1),
        ((3, 7, 11), 1),
        ((3, 7, 11), 2),
    ],
)
def test_grouped_circular_convolution_matches_roll_definition(shape, axis):
    values = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) / 17.0
    kernel = jnp.array([0.05, 0.15, 0.4, 0.3, 0.1], dtype=jnp.float32)

    expected = _convolve_circular_1d_roll(values, kernel, axis)
    actual = _convolve_circular_1d_grouped(values, kernel, axis)

    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=1e-6, atol=1e-6)


def test_grouped_circular_convolution_falls_back_when_kernel_exceeds_axis():
    values = jnp.arange(9, dtype=jnp.float32).reshape((3, 3))
    kernel = jnp.arange(9, dtype=jnp.float32) / 36.0

    expected = _convolve_circular_1d_roll(values, kernel, axis=1)
    actual = _convolve_circular_1d_grouped(values, kernel, axis=1)

    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_grouped_circular_convolution_handles_empty_channel_axis():
    values = jnp.zeros((0, 5), dtype=jnp.float32)
    kernel = jnp.array([0.25, 0.5, 0.25], dtype=jnp.float32)

    actual = _convolve_circular_1d_grouped(values, kernel, axis=1)

    assert actual.shape == values.shape


def test_exogenous_surface_density_kernel_uses_cell_radius_not_contact_radius():
    world = WorldCfg(
        dim=2,
        size=[16.0, 16.0],
        grid=[16, 16],
        fields={
            "dens": WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero"),
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, cell_radius=1.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["ligA"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=8.0, neighbor_limit=4, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
    )
    exo = ExogenousCfg(
        functions=[
            ExogenousFunctionCfg(
                name="surface_density",
                input_fields=[],
                output_field="dens",
                mode="set",
                surface_ligands=["ligA"],
                params={"reducer": "mean"},
            )
        ],
        surface_density=ExogenousSurfaceDensityCfg(gaussian_sigma_scale=1.0, normalize_kernel=True),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg(), exogenous=exo)

    env = BioMAREnv(exp_cfg)

    assert env.type_static["cell"].cell_radius == pytest.approx(1.0)
    assert env.type_static["cell"].contact_radius == pytest.approx(8.0)
    assert env._exo_kernel_y is not None
    assert env._exo_kernel_x is not None
    assert env._exo_kernel_y.shape == (7,)
    assert env._exo_kernel_x.shape == (7,)


def test_compute_surface_density_normalize_by_occupancy_returns_cell_mean():
    pos = jnp.array([[0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    alive = jnp.array([True, True])
    ligand_values = jnp.array([[1.0], [3.0]], dtype=jnp.float32)

    summed = compute_surface_density(
        pos,
        alive,
        ligand_values,
        world_dim=2,
        grid=(4, 4),
        size=(4.0, 4.0),
        kernel_y=None,
        kernel_x=None,
        normalize_by_occupancy=False,
    )
    averaged = compute_surface_density(
        pos,
        alive,
        ligand_values,
        world_dim=2,
        grid=(4, 4),
        size=(4.0, 4.0),
        kernel_y=None,
        kernel_x=None,
        normalize_by_occupancy=True,
    )

    assert np.isclose(float(np.array(summed[0, 0, 0])), 4.0, atol=1e-6)
    assert np.isclose(float(np.array(averaged[0, 0, 0])), 2.0, atol=1e-6)
    assert np.isclose(float(np.array(averaged[0, 0, 1])), 0.0, atol=1e-6)


def test_exogenous_abs_deviation_can_mask_unoccupied_grid_cells():
    input_fields = jnp.array([[[0.0, 2.0], [1.0, 0.0]]], dtype=jnp.float32)
    occupancy = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float32)
    cfg = SimpleNamespace(
        params={
            "mode": "constant",
            "value": 1.0,
            "reducer": "first",
            "mask_unoccupied": True,
        }
    )

    stress = abs_deviation(
        jnp.asarray(0),
        input_fields,
        None,
        cfg,
        surface_occupancy=occupancy,
        world_static=None,
        spatial_shape=(2, 2),
        dtype=jnp.float32,
    )

    np.testing.assert_allclose(
        np.array(stress),
        np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float32),
        atol=1e-6,
    )


def test_compute_surface_density_scales_positions_by_world_size():
    pos = jnp.array([[2.5, 7.5]], dtype=jnp.float32)
    alive = jnp.array([True])
    ligand_values = jnp.array([[7.0]], dtype=jnp.float32)

    density = compute_surface_density(
        pos,
        alive,
        ligand_values,
        world_dim=2,
        grid=(2, 4),
        size=(10.0, 20.0),
        kernel_y=None,
        kernel_x=None,
        normalize_by_occupancy=False,
    )

    assert np.isclose(float(np.array(density[0, 0, 1])), 7.0, atol=1e-6)
    assert np.isclose(float(np.array(density[0, 0, 3])), 0.0, atol=1e-6)


def test_learn_to_learn_config_uses_occupancy_normalized_ligh_mean():
    cfg_path = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "experiment_configs"
        / "learn_to_learn_basic_environment.yaml"
    )
    with cfg_path.open("r", encoding="utf-8") as handle:
        exp_cfg = yaml.safe_load(handle)

    assert exp_cfg["exogenous"]["surface_density"]["normalize_by_occupancy"] is True


def test_initial_field_values_extract_uniform_scalar():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={"target": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    idx = env.world_static.field_names.index("target")
    assert state.initial_field_values.shape == (1,)
    assert np.isclose(float(np.array(state.initial_field_values[idx])), 1.0, atol=1e-6)


def test_initial_field_values_nonuniform_field_maps_to_zero():
    world = WorldCfg(
        dim=2,
        size=[8.0, 8.0],
        grid=[8, 8],
        fields={"target": WorldFieldCfg(diffusion=0.0, decay=0.0, init="random")},
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    idx = env.world_static.field_names.index("target")
    assert np.isclose(float(np.array(state.initial_field_values[idx])), 0.0, atol=1e-6)


def test_world_field_ranged_integer_init_broadcasts_scalar():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={
            "target": WorldFieldCfg(
                diffusion=0.0,
                decay=0.0,
                init="zero",
                init_min=4,
                init_max=16,
                init_integer=True,
            )
        },
    )
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        min_initial=1,
        max_initial=1,
        trainable=False,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=[],
            surface_decay_channels=[],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            field_endocytosis_channels=[],
            proliferation=False,
            death=False,
        ),
        static_actions=StaticActionsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"cell": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(DEFAULT_SEED))
    idx = env.world_static.field_names.index("target")
    sampled = float(np.array(state.initial_field_values[idx]))
    assert sampled.is_integer()
    assert 4.0 <= sampled <= 16.0
    assert np.isclose(float(np.array(state.fields[idx])), sampled, atol=1e-6)


def test_untrainable_requires_static_values():
    world = WorldCfg(dim=0, size=[1.0], grid=[1])
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        trainable=False,
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=["s1"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(surface_prod_channels=["s1"]),
        static_actions=StaticActionsCfg(surface_prod={}),  # missing value for s1
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    with pytest.raises(ValueError):
        validate_experiment(exp_cfg)


def test_untrainable_with_policy_init_allows_missing_static_values():
    world = WorldCfg(dim=0, size=[1.0], grid=[1])
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        trainable=False,
        init_params_path="runs/artifacts/some_artifact",
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=["s1"], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(surface_prod_channels=["s1"]),
        static_actions=StaticActionsCfg(surface_prod={}),  # missing value for s1
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    validate_experiment(exp_cfg)


def test_untrainable_with_policy_init_allows_policy_driven_lifecycle_actions():
    world = WorldCfg(dim=0, size=[1.0], grid=[1])
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        trainable=False,
        init_params_path="runs/artifacts/some_artifact",
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation={"enabled": True, "min_division_time": 1.0},
            death={"enabled": True, "min_death_time": 1.0},
        ),
        static_actions=StaticActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    validate_experiment(exp_cfg)


def test_init_params_type_requires_init_params_path():
    world = WorldCfg(dim=0, size=[1.0], grid=[1])
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        trainable=True,
        init_params_type="sourceA",
        physics=PhysicsCfg(),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        static_actions=StaticActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    with pytest.raises(ValueError):
        validate_experiment(exp_cfg)


def test_transient_population_pulse_kill_clamps_to_min_alive():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    pulse = TransientPopulationPulseCfg(
        enabled=True,
        delta=IntRangeCfg(min=-3, max=-3),
        interval_steps=IntRangeCfg(min=1, max=1),
        clamp_after=AliveClampCfg(min_alive=2, max_alive=8),
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=8,
        init_count=5,
        physics=PhysicsCfg(stationary=True, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(transient_population_pulse=pulse),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)

    s1 = env.step_core(state, zero_actions)
    assert int(np.array(s1.pops["A"].alive).sum()) == 5  # pulse scheduled for step_idx==1

    s2 = env.step_core(s1, zero_actions)
    assert int(np.array(s2.pops["A"].alive).sum()) == 2  # kill 3, clamped at min_alive=2


def test_transient_population_pulse_reschedules_with_fixed_interval():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    pulse = TransientPopulationPulseCfg(
        enabled=True,
        delta=IntRangeCfg(min=-1, max=-1),
        interval_steps=IntRangeCfg(min=2, max=2),
        clamp_after=AliveClampCfg(min_alive=0, max_alive=10),
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=10,
        init_count=5,
        physics=PhysicsCfg(stationary=True, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(transient_population_pulse=pulse),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)

    # interval=2 => initial next pulse at step_idx==2, then 4, ...
    s1 = env.step_core(state, zero_actions)  # step_idx 0 -> 1
    s2 = env.step_core(s1, zero_actions)     # step_idx 1 -> 2
    assert int(np.array(s2.pops["A"].alive).sum()) == 5

    s3 = env.step_core(s2, zero_actions)     # pulse fires at step_idx==2
    assert int(np.array(s3.pops["A"].alive).sum()) == 4

    s4 = env.step_core(s3, zero_actions)     # step_idx==3 no pulse
    assert int(np.array(s4.pops["A"].alive).sum()) == 4

    s5 = env.step_core(s4, zero_actions)     # pulse fires at step_idx==4
    assert int(np.array(s5.pops["A"].alive).sum()) == 3


def test_nonrepeating_introduction_pulse_mutates_spawned_agent_on_same_step():
    world = WorldCfg(dim=0, size=[1.0], grid=[1], fields={})
    pulse = TransientPopulationPulseCfg(
        enabled=True,
        delta=IntRangeCfg(min=1, max=1),
        interval_steps=IntRangeCfg(min=1, max=1),
        clamp_after=AliveClampCfg(min_alive=0, max_alive=4),
        repeat=False,
    )
    type_cfg = AgentTypeCfg(
        name="B",
        max_agents=4,
        init_count=0,
        physics=PhysicsCfg(stationary=True, dt=1.0),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
        ),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            proliferation={"enabled": True, "min_division_time": 100.0},
            death={"enabled": True, "min_death_time": 100.0},
        ),
        perturbations=TypePerturbationsCfg(
            mutations={
                "lifecycle": {
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "introduction",
                    "p_birth": 0.1,
                    "p_die": 0.0,
                }
            },
            transient_population_pulse=pulse,
        ),
    )
    exp_cfg = ExperimentCfg(world=world, types={"B": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    _, state = env.reset(jax.random.PRNGKey(0))
    s1 = env.step_core(state, zero_actions)
    assert int(np.asarray(s1.pops["B"].alive).sum()) == 0

    s2 = env.step_core(s1, zero_actions)
    pop = s2.pops["B"]
    alive = np.asarray(pop.alive, dtype=bool)
    assert int(alive.sum()) == 1
    np.testing.assert_array_equal(
        np.asarray(pop.mutation.lifecycle_mask)[alive],
        np.asarray([[True, True]]),
    )
    np.testing.assert_allclose(
        np.asarray(pop.mutation.lifecycle_val)[alive],
        np.asarray([[0.1, 0.0]]),
        atol=1e-3,
    )
    assert int(np.asarray(s2.pulse_next_step["B"])) == 2147483647

    later = s2
    for _ in range(3):
        later = env.step_core(later, zero_actions)
    assert int(np.asarray(later.pops["B"].alive).sum()) == 1


def test_world_field_perturbation_reschedules_and_tracks_field_loss():
    world = WorldCfg(
        dim=0,
        size=[1.0],
        grid=[1],
        fields={
            "chemo": WorldFieldCfg(diffusion=0.0, decay=0.0, init="one"),
        },
        field_perturbation=WorldFieldPerturbationCfg(
            enabled=True,
            interval_steps=IntRangeCfg(min=2, max=2),
            field_scales={"chemo": 0.5},
        ),
    )
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, dt=1.0),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=2),
        contact=ContactCfg(),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(death_prob=0.0, proliferation_prob=0.0),
    )
    exp_cfg = ExperimentCfg(world=world, types={"A": type_cfg}, rewards=RewardsCfg())
    env = BioMAREnv(exp_cfg)
    zero_actions = _build_zero_actions(env)

    key = jax.random.PRNGKey(0)
    _, state = env.reset(key)

    assert float(np.array(state.fields[0])) == pytest.approx(1.0)

    s1 = env.step_core(state, zero_actions)  # step_idx 0 -> 1
    assert float(np.array(s1.fields[0])) == pytest.approx(1.0)
    assert float(np.array(s1.field_decay[0])) == pytest.approx(0.0)

    s2 = env.step_core(s1, zero_actions)     # step_idx 1 -> 2
    assert float(np.array(s2.fields[0])) == pytest.approx(1.0)
    assert float(np.array(s2.field_decay[0])) == pytest.approx(0.0)

    s3 = env.step_core(s2, zero_actions)     # perturbation fires at step_idx==2
    assert float(np.array(s3.fields[0])) == pytest.approx(0.5)
    assert float(np.array(s3.field_decay[0])) == pytest.approx(0.5)

    s4 = env.step_core(s3, zero_actions)     # step_idx==3 no perturbation
    assert float(np.array(s4.fields[0])) == pytest.approx(0.5)
    assert float(np.array(s4.field_decay[0])) == pytest.approx(0.0)

    s5 = env.step_core(s4, zero_actions)     # perturbation fires again at step_idx==4
    assert float(np.array(s5.fields[0])) == pytest.approx(0.25)
    assert float(np.array(s5.field_decay[0])) == pytest.approx(0.25)
