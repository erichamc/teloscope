# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import matplotlib.pyplot as plt
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from flax.errors import ScopeParamShapeError

from pathlib import Path
from types import SimpleNamespace

from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.utils.trajectory import _aggregate_rewards_by_type, build_frame_spec, load_experiment_cfg, run_trajectory
from biomarl.viz import trajectory_summary as ts
from biomarl.config.schemas import (
    ActionsCfg,
    ActionScaleMutationCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    BiophysicsCfg,
    ContactCfg,
    ExperimentCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    StaticActionsCfg,
    TypeMutationsCfg,
    TypePerturbationsCfg,
    WorldCfg,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "experiment"


def test_run_trajectory_produces_renderer_inputs():
    exp = load_experiment_cfg(CONFIG_DIR / "quorum.yaml")
    seed = 0
    env = BioMAREnv(exp)

    traj = run_trajectory(env, steps=3, rng=jax.random.PRNGKey(seed))

    assert len(traj.snapshots) == 4
    assert len(traj.actions) == 3
    assert traj.metadata["time"]["step_duration"] == pytest.approx(float(env.step_duration))
    assert traj.metadata["time"]["step_unit"] == str(env.step_unit)
    assert traj.metadata["biophysics"]["time"]["elapsed_time_unit"] == str(env.step_unit)
    assert traj.metadata["biophysics"]["time"]["elapsed_time_per_step"] == pytest.approx(float(env.step_duration))
    assert "geometry" in traj.metadata
    assert set(traj.metadata["geometry"]["cell_radius"].keys()) == set(env.types)
    assert set(traj.metadata["geometry"]["interaction_radius"].keys()) == set(env.types)

    populations, biochem, fields = traj.summary_inputs()
    assert len(populations) == len(biochem) == len(fields) == 4
    assert all(set(step.keys()) == set(env.types) for step in populations)
    first_type = env.types[0]
    assert {"pos", "vel", "alive", "life_id", "clone_id", "parent_id", "birth_parent", "differentiate_parent", "self_destruct", "prev_alive"}.issubset(
        populations[0][first_type].keys()
    )
    for key in ("birth_parent", "differentiate_parent", "self_destruct", "prev_alive"):
        assert populations[0][first_type][key].dtype == np.bool_
        assert populations[0][first_type][key].shape == populations[0][first_type]["alive"].shape
    assert populations[0][first_type]["mutation_lifecycle_mask"].dtype == np.bool_
    assert populations[0][first_type]["action_scale_surface_prod_mask"].dtype == np.bool_

    counts = ts.compute_alive_counts(traj)
    assert set(counts.keys()) == set(env.types)

    fig, ax = ts.plot_alive_counts(traj)
    plt.close(fig)

    reward_entries = [entry for entry in traj.reward_records if entry is not None]
    if reward_entries:
        fig, ax = ts.plot_reward_timeseries(traj)
        plt.close(fig)

    if traj.fields[0] is not None and np.asarray(traj.fields[0]).size > 0:
        fig, ax = ts.plot_field_mass(traj)
        plt.close(fig)

    try:
        fig, axes = ts.plot_random_agent_biochem(traj, env.types[0], pop_sequence=traj)
    except ValueError:
        pytest.skip("Biochemical channels missing for selected configuration")
    else:
        plt.close(fig)


def test_aggregate_rewards_masks_dead_agents():
    class DummyEnv:
        types = ["A", "B"]

    env = DummyEnv()
    agent_rewards = {
        "A:00000": 1.5,
        "A:00001": -2.0,
        "B:00000": 3.0,
    }
    alive_mask = {
        "A": np.array([True, False], dtype=bool),
        "B": np.array([False], dtype=bool),
    }

    rewards = _aggregate_rewards_by_type(env, agent_rewards, alive_mask)

    assert rewards.per_type["A"] == pytest.approx(1.5)
    assert rewards.per_type["B"] == pytest.approx(0.0)
    assert rewards.alive_counts is not None
    assert rewards.alive_counts["A"] == pytest.approx(1.0)
    assert rewards.alive_counts["B"] == pytest.approx(0.0)


def test_build_frame_spec_uses_cell_and_interaction_radii():
    world = WorldCfg(dim=2, size=[12.0, 12.0], grid=[12, 12], fields={})
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.5),
        biochem=BiochemChannelsCfg(surface=[], secreted=[], receptors=[], tf_dim=1, tf_init_mode="random_by_agent"),
        contact=ContactCfg(radius=3.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(),
        perturbations=TypePerturbationsCfg(),
    )
    exp = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.25, k_repulsion=0.0, k_adhesion=0.0),
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp)

    spec = build_frame_spec(env, exp)

    assert spec.body_radii["cell"] == pytest.approx(1.5)
    assert spec.interaction_radii["cell"] == pytest.approx(1.75)
    assert spec.contact_radii["cell"] == pytest.approx(1.75)


def test_build_frame_spec_marks_learnable_and_static_surface_production_channels():
    world = WorldCfg(dim=2, size=[12.0, 12.0], grid=[12, 12], fields={})
    type_cfg = AgentTypeCfg(
        name="cell",
        max_agents=1,
        init_count=1,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=1.0),
        biochem=BiochemChannelsCfg(
            surface=["learned", "static", "hidden"],
            secreted=[],
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=2.0, neighbor_limit=1),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(surface_prod_channels=["learned"]),
        static_actions=StaticActionsCfg(surface_prod={"static": 1.0}),
        perturbations=TypePerturbationsCfg(),
    )
    exp = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"cell": type_cfg},
        rewards=RewardsCfg(),
    )
    env = SimpleNamespace(
        types=["cell"],
        world_static=SimpleNamespace(size=(12.0, 12.0), dim=2, field_names=()),
        type_static={"cell": SimpleNamespace(cell_radius=1.0)},
        _adhesion_pad=0.0,
    )

    spec = build_frame_spec(env, exp)

    assert spec.surface_channels["cell"] == ("learned", "static", "hidden")
    assert spec.surface_production_channels["cell"] == ("learned", "static")


def test_run_trajectory_snapshots_include_action_scale_mutations():
    world = WorldCfg(dim=2, size=[4.0, 4.0], grid=[4, 4], fields={})
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=4,
        init_count=4,
        physics=PhysicsCfg(stationary=True, vmax=0.0, dt=1.0, cell_radius=0.5),
        biochem=BiochemChannelsCfg(
            surface=["ligX"],
            secreted=[],
            receptors=[],
            tf_dim=1,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=1.0, neighbor_limit=3),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(surface_prod_channels=["ligX"]),
        perturbations=TypePerturbationsCfg(
            mutations=TypeMutationsCfg(
                action_scale=ActionScaleMutationCfg(
                    targets={"surface_prod": ["ligX"]},
                    std=1.0,
                    per_agent_prob=1.0,
                    per_step_prob=1.0,
                    timing="initialized",
                )
            )
        ),
    )
    exp = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(adhesion_pad=0.0, k_repulsion=0.0, k_adhesion=0.0),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp)

    traj = run_trajectory(env, steps=0, rng=jax.random.PRNGKey(7))
    pop = traj.snapshots[0].populations["A"]

    assert pop["action_scale_surface_prod_mask"].shape == (4, 1)
    assert pop["action_scale_surface_prod_val"].shape == (4, 1)
    assert np.all(pop["action_scale_surface_prod_mask"][pop["alive"], 0])


def test_summary_plots_handle_policy_rollout():
    exp = load_experiment_cfg(CONFIG_DIR / "quorum.yaml")
    seed = 11
    env = BioMAREnv(exp)

    class DummyPolicy:
        def __init__(self, total_dim: int):
            self._total_dim = total_dim

        def apply(self, variables, obs_vec, tf, rec, population_vec, rng):  # pylint: disable=unused-argument
            batch = obs_vec.shape[0]
            actions = jnp.zeros((batch, self._total_dim), dtype=jnp.float32)
            values = jnp.zeros((batch,), dtype=jnp.float32)
            return actions, values, {}

    def policy_ctor(env_obj, type_name: str):
        dims = env_obj.type_static[type_name].action_dims
        total = int(sum(dims.values()))
        return DummyPolicy(total)

    policy_params = {t: {"dummy": jnp.array(0.0)} for t in env.types}

    traj = run_trajectory(
        env,
        steps=5,
        policy_ctor=policy_ctor,
        policy_params=policy_params,
        rng=jax.random.PRNGKey(seed),
    )

    # ensure summary helpers accept trajectories produced with policy actions
    fig, ax = ts.plot_alive_counts(traj)
    plt.close(fig)

    fig, ax = ts.plot_reward_timeseries(traj)
    plt.close(fig)

    try:
        fig, axes = ts.plot_random_agent_biochem(traj, env.types[0], pop_sequence=traj)
    except ValueError:
        pytest.skip("Biochemical channels missing for selected configuration")
    else:
        plt.close(fig)

    first_fields = traj.fields[0]
    if first_fields is not None and np.asarray(first_fields).size > 0:
        fig, ax = ts.plot_field_mass(traj, field_names=env.world_static.field_names)
        plt.close(fig)


def test_run_trajectory_applies_policy_to_untrainable_type_when_params_present():
    type_cfg = AgentTypeCfg(
        name="U",
        max_agents=1,
        init_count=1,
        trainable=False,
        init_params_path="dummy_params_source",
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["s1"], secreted=[], receptors=[], tf_dim=1),
        contact=ContactCfg(radius=0.0, neighbor_limit=1, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["s1"],
            surface_decay_channels=["s1"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(),
    )
    exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"U": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp)

    class ConstantPolicy:
        def apply(self, variables, obs_vec, tf, rec, population_vec, rng):  # pylint: disable=unused-argument
            batch = obs_vec.shape[0]
            actions = jnp.ones((batch, 1), dtype=jnp.float32)
            values = jnp.zeros((batch,), dtype=jnp.float32)
            return actions, values, {}

    def policy_ctor(env_obj, type_name: str):  # pylint: disable=unused-argument
        return ConstantPolicy()

    traj = run_trajectory(
        env,
        steps=2,
        policy_ctor=policy_ctor,
        policy_params={"U": {"dummy": jnp.array(0.0)}},
        rng=jax.random.PRNGKey(0),
    )

    applied_actions = np.asarray(traj.actions[0]["U"])
    assert applied_actions.shape == (1, 1)
    np.testing.assert_allclose(applied_actions[0], np.array([1.0], dtype=np.float32))

    surf_after_step = np.asarray(traj.biochem[1]["U"]["surf"][0, 0])
    assert surf_after_step > 0.0


def test_run_trajectory_supports_generic_policy_with_policy_mutation():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["s1"], secreted=[], receptors=["r1"], tf_dim=2),
        contact=ContactCfg(radius=0.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["s1"],
            surface_decay_channels=["s1"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
            mutations={
                "policy_mutation": {
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.2,
                    "scale_max": 0.2,
                }
            },
        ),
    )
    exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp)

    def policy_ctor(env_obj, type_name: str):
        ts = env_obj.type_static[type_name]
        dims = dict(ts.action_dims)
        return GenericPolicy(
            dims=dims,
            tf_dim=ts.tf_dim,
            rec_dim=ts.R,
            move_dim=dims.get("vel", 0),
            spatial_dim=ts.D,
            policy_hidden=(16, 16),
            value_hidden=(8, 8),
            vmax=float(ts.vmax),
        )

    ts = env.type_static["A"]
    policy = policy_ctor(env, "A")
    obs0 = jnp.zeros((ts.N, len(ts.obs_spec)), dtype=jnp.float32)
    tf0 = jnp.zeros((ts.N, ts.tf_dim), dtype=jnp.float32)
    rec0 = jnp.zeros((ts.N, ts.R), dtype=jnp.float32)
    _, init_state = env.reset(jax.random.PRNGKey(1))
    pop0 = env.population_pack(init_state)
    variables = policy.init(
        jax.random.PRNGKey(2),
        obs0,
        tf0,
        rec0,
        population_vec=pop0,
        policy_mutation=PolicyMutationState(
            active=jnp.zeros((ts.N,), dtype=jnp.bool_),
            seed=jnp.zeros((ts.N,), dtype=jnp.int32),
            scale=jnp.zeros((ts.N,), dtype=jnp.float32),
        ),
        rng=jax.random.PRNGKey(3),
    )

    traj = run_trajectory(
        env,
        steps=2,
        policy_ctor=policy_ctor,
        policy_params={"A": variables["params"]},
        rng=jax.random.PRNGKey(4),
    )

    assert len(traj.snapshots) == 3
    assert len(traj.actions) == 2


def test_run_trajectory_fails_when_generic_value_head_shape_mismatches():
    type_cfg = AgentTypeCfg(
        name="A",
        max_agents=2,
        init_count=2,
        trainable=True,
        physics=PhysicsCfg(stationary=True, vmax=0.0, drag=0.0, dt=1.0),
        biochem=BiochemChannelsCfg(surface=["s1"], secreted=[], receptors=["r1"], tf_dim=2),
        contact=ContactCfg(radius=0.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=ActionsCfg(
            velocity=False,
            surface_prod_channels=["s1"],
            surface_decay_channels=["s1"],
            secreted_prod_channels=[],
            secreted_decay_channels=[],
            secreted_release_channels=[],
            field_endocytosis_channels=[],
            receptor_prod_channels=[],
            receptor_decay_channels=[],
            proliferation=False,
            death=False,
        ),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
            mutations={
                "policy_mutation": {
                    "per_agent_prob": 1.0,
                    "per_step_prob": 1.0,
                    "timing": "initialized",
                    "scale_min": 0.2,
                    "scale_max": 0.2,
                }
            },
        ),
    )
    exp = ExperimentCfg(
        world=WorldCfg(dim=0, size=[1.0], grid=[1], fields={}),
        types={"A": type_cfg},
        rewards=RewardsCfg(),
    )
    env = BioMAREnv(exp)

    def policy_ctor(env_obj, type_name: str):
        ts = env_obj.type_static[type_name]
        dims = dict(ts.action_dims)
        return GenericPolicy(
            dims=dims,
            tf_dim=ts.tf_dim,
            rec_dim=ts.R,
            move_dim=dims.get("vel", 0),
            spatial_dim=ts.D,
            policy_hidden=(16, 16),
            value_hidden=(8, 8),
            vmax=float(ts.vmax),
        )

    ts = env.type_static["A"]
    policy = policy_ctor(env, "A")
    obs0 = jnp.zeros((ts.N, len(ts.obs_spec)), dtype=jnp.float32)
    tf0 = jnp.zeros((ts.N, ts.tf_dim), dtype=jnp.float32)
    rec0 = jnp.zeros((ts.N, ts.R), dtype=jnp.float32)
    _, init_state = env.reset(jax.random.PRNGKey(10))
    pop0 = env.population_pack(init_state)
    variables = policy.init(
        jax.random.PRNGKey(11),
        obs0,
        tf0,
        rec0,
        population_vec=pop0,
        rng=jax.random.PRNGKey(12),
    )

    with pytest.raises(ScopeParamShapeError):
        policy.apply(
            {"params": variables["params"]},
            obs0,
            tf0,
            rec0,
            population_vec=pop0,
            policy_mutation=PolicyMutationState(
                active=jnp.ones((ts.N,), dtype=jnp.bool_),
                seed=jnp.arange(ts.N, dtype=jnp.int32),
                scale=jnp.full((ts.N,), 0.2, dtype=jnp.float32),
            ),
            rng=jax.random.PRNGKey(13),
        )

    with pytest.raises(ScopeParamShapeError):
        run_trajectory(
            env,
            steps=2,
            policy_ctor=policy_ctor,
            policy_params={"A": variables["params"]},
            rng=jax.random.PRNGKey(14),
        )

    actor_only = run_trajectory(
        env,
        steps=2,
        policy_ctor=policy_ctor,
        policy_params={"A": variables["params"]},
        rng=jax.random.PRNGKey(14),
        actor_only_policy_eval=True,
    )
    assert len(actor_only.snapshots) == 3
    assert len(actor_only.actions) == 2
