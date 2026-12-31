# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.analysis.policy_probe import prepare_env_and_adapters
from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    BiophysicsCfg,
    ContactCfg,
    ExperimentCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    RewardsTermCfg,
    TypePerturbationsCfg,
    WorldCfg,
)
from biomarl.envs.adapter import critic_features
from biomarl.envs.adapter.critic_features import (
    assert_complete_state_inventory,
    build_agent_critic_feature_packer,
    build_agent_critic_feature_spec,
    estimate_agent_critic_resources,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.envs.core.perturbations import PolicyMutationState
from biomarl.perf.agent_critic import (
    AgentCriticBenchmarkConfig,
    benchmark_agent_critic_predictive_ablation,
)
from biomarl.train.mappo import (
    MAPPOConfig,
    build_runner,
    compact_time_to_go_from_flat_indices,
)
from biomarl.utils.io import create_training_artifact, load_training_artifact


def _actions(*, dynamic: bool, lifecycle: bool) -> ActionsCfg:
    return ActionsCfg(
        velocity=dynamic,
        surface_prod_channels=["s0"] if dynamic else [],
        surface_decay_channels=[],
        secreted_prod_channels=[],
        secreted_decay_channels=[],
        secreted_release_channels=["q0"] if dynamic else [],
        field_endocytosis_channels=[],
        receptor_prod_channels=[],
        receptor_decay_channels=[],
        proliferation=(
            {
                "enabled": True,
                "min_division_time": 2.0,
                "min_division_time_unit": "hour",
            }
            if lifecycle
            else False
        ),
        death=(
            {
                "enabled": True,
                "min_death_time": 4.0,
                "min_death_time_unit": "hour",
            }
            if lifecycle
            else False
        ),
    )


def _compact_experiment(
    *,
    boundary: str = "reflect",
    max_agents_a: int = 3,
    world_size: float = 10.0,
) -> ExperimentCfg:
    type_a = AgentTypeCfg(
        name="A",
        max_agents=max_agents_a,
        init_count=2,
        physics=PhysicsCfg(
            stationary=False,
            vmax=2.0,
            dt=1.0,
            cell_radius=1.0,
        ),
        biochem=BiochemChannelsCfg(
            surface=["s0", "s1"],
            secreted=["q0"],
            receptors=["r0"],
            tf_dim=2,
        ),
        contact=ContactCfg(
            radius=2.0,
            neighbor_limit=max_agents_a + 2,
            reducers=["mean"],
        ),
        observables=ObservablesCfg(features=["population:count"]),
        actions=_actions(dynamic=True, lifecycle=True),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
            mutations={
                "surface": {
                    "channels": ["s1"],
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                },
                "secreted": {
                    "channels": ["q0"],
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                },
                "receptors": {
                    "channels": ["r0"],
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                },
                "tf": {
                    "channels": ["TF0"],
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                },
                "observations": {
                    "feature_scales": {"population:count": 2.0},
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                },
                "policy_mutation": {
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                    "scale_min": 0.1,
                    "scale_max": 0.2,
                },
                "lifecycle": {
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                    "p_birth": 0.25,
                    "p_die": 0.75,
                },
                "action_scale": {
                    "targets": {"surface_prod": ["s0"]},
                    "std": 0.5,
                    "per_agent_prob": 0.0,
                    "per_step_prob": 0.0,
                },
            },
        ),
    )
    type_b = AgentTypeCfg(
        name="B",
        max_agents=2,
        init_count=1,
        physics=PhysicsCfg(
            stationary=True,
            vmax=0.0,
            dt=1.0,
            cell_radius=1.0,
        ),
        biochem=BiochemChannelsCfg(
            surface=[],
            secreted=[],
            receptors=[],
            tf_dim=2,
        ),
        contact=ContactCfg(radius=2.0, neighbor_limit=2, reducers=["mean"]),
        observables=ObservablesCfg(features=[]),
        actions=_actions(dynamic=False, lifecycle=False),
        perturbations=TypePerturbationsCfg(
            death_prob=0.0,
            proliferation_prob=0.0,
        ),
        trainable=False,
    )
    return ExperimentCfg(
        world=WorldCfg(
            dim=2,
            size=[world_size, world_size],
            grid=[16, 16],
            fields={"q0": {"diffusion": 0.0, "decay": 0.0, "init": "zero"}},
            boundary=boundary,
        ),
        biophysics=BiophysicsCfg(
            adhesion_pad=0.0,
            k_repulsion=0.0,
            k_adhesion=0.0,
        ),
        types={"A": type_a, "B": type_b},
        rewards=RewardsCfg(
            terms={
                "energy": RewardsTermCfg(
                    weight=0.1,
                    types=["A"],
                    scope="individual",
                ),
                "proliferation": RewardsTermCfg(
                    weight=1.0,
                    target={"A": 2.0, "B": 1.0},
                    scope="global",
                ),
            }
        ),
    )


def _block_slice(spec, name: str) -> slice:
    offset = 0
    for block in spec.blocks:
        if block.name == name:
            return slice(offset, offset + block.width)
        offset += block.width
    raise KeyError(name)


def _prepared_state(env: BioMAREnv):
    env.enable_agent_critic_contact_geometry(("A",))
    _, state = env.reset(jax.random.PRNGKey(4))
    pop_a = state.pops["A"]
    pop_b = state.pops["B"]
    n_a = pop_a.alive.shape[0]
    pos_a = jnp.zeros((n_a, 2), dtype=jnp.float32)
    pos_a = pos_a.at[0].set(jnp.array([1.0, 1.0]))
    pos_a = pos_a.at[1].set(jnp.array([2.0, 1.0]))
    if n_a > 2:
        pos_a = pos_a.at[2:].set(jnp.array([9.0, 9.0]))
    vel_a = jnp.zeros_like(pos_a).at[0].set(jnp.array([0.5, -0.25]))
    division_elapsed = pop_a.division_elapsed.at[0].set(
        0.5 * env.type_static["A"].min_division_time
    )
    death_elapsed = pop_a.death_elapsed.at[0].set(
        0.25 * env.type_static["A"].min_death_time
    )
    biochem = pop_a.biochem.replace(
        surf=pop_a.biochem.surf.at[0].set(jnp.array([1.5, 2.5])),
        sec=pop_a.biochem.sec.at[0].set(jnp.array([3.5])),
        rec_act=pop_a.biochem.rec_act.at[0].set(jnp.array([0.75])),
    )
    mutation = pop_a.mutation.replace(
        surf_mask=pop_a.mutation.surf_mask.at[0, 1].set(True),
        surf_val=pop_a.mutation.surf_val.at[0, 1].set(4.0),
        sec_mask=pop_a.mutation.sec_mask.at[0, 0].set(True),
        sec_val=pop_a.mutation.sec_val.at[0, 0].set(5.0),
        rec_mask=pop_a.mutation.rec_mask.at[0, 0].set(True),
        rec_val=pop_a.mutation.rec_val.at[0, 0].set(6.0),
        tf_mask=pop_a.mutation.tf_mask.at[0, 0].set(True),
        tf_val=pop_a.mutation.tf_val.at[0, 0].set(7.0),
        obs_mask=pop_a.mutation.obs_mask.at[0, 0].set(True),
        obs_val=pop_a.mutation.obs_val.at[0, 0].set(1.0),
        lifecycle_mask=pop_a.mutation.lifecycle_mask.at[0].set(
            jnp.array([True, True])
        ),
        lifecycle_val=pop_a.mutation.lifecycle_val.at[0].set(
            jnp.array([0.25, 0.75])
        ),
        action_scale=pop_a.mutation.action_scale.replace(
            surface_prod_mask=(
                pop_a.mutation.action_scale.surface_prod_mask.at[0, 0].set(True)
            ),
            surface_prod_val=(
                pop_a.mutation.action_scale.surface_prod_val.at[0, 0].set(1.5)
            ),
        ),
    )
    pop_a = pop_a.replace(
        pos=pos_a,
        vel=vel_a,
        division_elapsed=division_elapsed,
        death_elapsed=death_elapsed,
        biochem=biochem,
        mutation=mutation,
    )
    pop_b = pop_b.replace(
        pos=pop_b.pos.at[0].set(jnp.array([1.0, 2.5])).at[1].set(
            jnp.array([8.0, 8.0])
        )
    )
    state = state.replace(pops={"A": pop_a, "B": pop_b})
    return env.rebuild_step_cache(state)


def test_state_inventory_is_explicit_and_detects_an_unreviewed_leaf(monkeypatch):
    assert_complete_state_inventory()
    incomplete = dict(critic_features._STATE_LEAF_DECISIONS)
    incomplete.pop("PopulationState.pos")
    monkeypatch.setattr(critic_features, "_STATE_LEAF_DECISIONS", incomplete)
    with pytest.raises(RuntimeError, match="unclassified leaves.*PopulationState.pos"):
        assert_complete_state_inventory()


def test_compact_packer_order_scaling_contacts_mutations_and_dead_rows():
    env = BioMAREnv(_compact_experiment())
    state = _prepared_state(env)
    spec = build_agent_critic_feature_spec(env, "A")
    pack = build_agent_critic_feature_packer(env, spec, jnp.float16)
    extras = np.asarray(pack(state), dtype=np.float32)

    assert extras.shape == (env.type_static["A"].N, spec.width)
    assert extras.dtype == np.float32  # host conversion above; storage is checked below
    assert pack(state).dtype == jnp.float16
    assert tuple(block.name for block in spec.blocks) == (
        "position",
        "velocity",
        "division_progress",
        "death_progress",
        "surface_concentrations",
        "secreted_concentrations",
        "stored_receptor_activations",
        "surface_mutation",
        "secreted_mutation",
        "receptor_mutation",
        "tf_mutation",
        "observation_mutation",
        "lifecycle_mutation",
        "action_scale_mutation:surface_prod",
        "typed_contacts",
    )

    np.testing.assert_allclose(
        extras[0, _block_slice(spec, "position")],
        [-0.8, -0.8],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        extras[0, _block_slice(spec, "velocity")],
        [0.25, -0.125],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        extras[0, _block_slice(spec, "division_progress")],
        [0.5],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        extras[0, _block_slice(spec, "death_progress")],
        [0.25],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        extras[0, _block_slice(spec, "surface_concentrations")],
        [1.5, 2.5],
        atol=2e-3,
    )
    contact = extras[0, _block_slice(spec, "typed_contacts")]
    # Per type: normalized count, normalized mean distance, mean direction[D].
    np.testing.assert_allclose(
        contact[:4],
        [1.0 / env.type_static["A"].N, 0.5, 1.0, 0.0],
        atol=2e-3,
    )
    np.testing.assert_allclose(
        contact[4:],
        [0.5, 0.75, 0.0, 1.0],
        atol=2e-3,
    )
    np.testing.assert_array_equal(extras[2:], np.zeros_like(extras[2:]))
    assert spec.fingerprint.startswith("sha256:")
    assert spec.geometry_mode == "dense"
    assert "overflow" in json.dumps(spec.to_metadata()).lower() or (
        spec.contact_semantics.endswith("shared overflow semantics")
    )


def test_dead_payload_perturbation_cannot_change_compact_pack():
    env = BioMAREnv(_compact_experiment())
    state = _prepared_state(env)
    spec = build_agent_critic_feature_spec(env, "A")
    pack = build_agent_critic_feature_packer(env, spec, jnp.float32)
    baseline = pack(state)
    pop = state.pops["A"]

    def poison(leaf):
        leaf = jnp.asarray(leaf)
        if leaf.ndim == 0 or leaf.shape[0] != pop.alive.shape[0]:
            return leaf
        value = True if leaf.dtype == jnp.bool_ else 999
        return leaf.at[2].set(jnp.full(leaf.shape[1:], value, dtype=leaf.dtype))

    poisoned = pop.replace(
        pos=poison(pop.pos),
        vel=poison(pop.vel),
        cell_radius=poison(pop.cell_radius),
        division_elapsed=poison(pop.division_elapsed),
        death_elapsed=poison(pop.death_elapsed),
        biochem=jax.tree_util.tree_map(poison, pop.biochem),
        mutation=jax.tree_util.tree_map(poison, pop.mutation),
    )
    poisoned = poisoned.replace(alive=pop.alive)
    poisoned_state = env.rebuild_step_cache(
        state.replace(pops={**state.pops, "A": poisoned})
    )
    np.testing.assert_array_equal(np.asarray(pack(poisoned_state)), np.asarray(baseline))


def test_enabling_compact_geometry_is_idempotent_and_transition_invariant():
    experiment = _compact_experiment()
    existing_env = BioMAREnv(experiment)
    compact_env = BioMAREnv(experiment)
    compact_env.enable_agent_critic_contact_geometry(("A",))
    first_delta = compact_env._agent_critic_geometry_cache_delta_bytes
    compact_env.enable_agent_critic_contact_geometry(("A",))
    assert compact_env._agent_critic_geometry_cache_delta_bytes == first_delta

    key = jax.random.PRNGKey(73)
    _, existing_state = existing_env.reset(key)
    _, compact_state = compact_env.reset(key)
    actions = {
        name: jnp.zeros(
            (
                existing_env.type_static[name].N,
                sum(existing_env.type_static[name].action_dims.values()),
            ),
            dtype=jnp.float32,
        )
        for name in existing_env.types
    }
    existing_next = existing_env.step_core(existing_state, actions)
    compact_next = compact_env.step_core(compact_state, actions)
    existing_payload = existing_next.replace(cache=None)
    compact_payload = compact_next.replace(cache=None)
    for existing_leaf, compact_leaf in zip(
        jax.tree_util.tree_leaves(existing_payload),
        jax.tree_util.tree_leaves(compact_payload),
    ):
        np.testing.assert_array_equal(
            np.asarray(existing_leaf),
            np.asarray(compact_leaf),
        )


def test_wrapped_position_is_continuous_and_periodic_contact_direction_is_minimum_image():
    env = BioMAREnv(_compact_experiment(boundary="wrap"))
    state = _prepared_state(env)
    spec = build_agent_critic_feature_spec(env, "A")
    pack = build_agent_critic_feature_packer(env, spec, jnp.float32)
    position_slice = _block_slice(spec, "position")

    at_zero = state.replace(
        pops={
            **state.pops,
            "A": state.pops["A"].replace(
                pos=state.pops["A"].pos.at[0].set(jnp.array([0.0, 5.0]))
            ),
        }
    )
    near_period = at_zero.replace(
        pops={
            **at_zero.pops,
            "A": at_zero.pops["A"].replace(
                pos=at_zero.pops["A"].pos.at[0].set(jnp.array([9.99999, 5.0]))
            ),
        }
    )
    at_zero = env.rebuild_step_cache(at_zero)
    near_period = env.rebuild_step_cache(near_period)
    np.testing.assert_allclose(
        np.asarray(pack(at_zero)[0, position_slice]),
        np.asarray(pack(near_period)[0, position_slice]),
        atol=1e-5,
    )

    periodic = state.replace(
        pops={
            "A": state.pops["A"].replace(
                pos=state.pops["A"].pos.at[0].set(jnp.array([0.1, 5.0])).at[1].set(
                    jnp.array([5.0, 5.0])
                )
            ),
            "B": state.pops["B"].replace(
                pos=state.pops["B"].pos.at[0].set(jnp.array([9.9, 5.0]))
            ),
        }
    )
    periodic = env.rebuild_step_cache(periodic)
    contact = np.asarray(pack(periodic)[0, _block_slice(spec, "typed_contacts")])
    np.testing.assert_allclose(contact[4:], [0.5, 0.1, -1.0, 0.0], atol=2e-4)


def test_binned_geometry_uses_the_same_typed_contact_reduction():
    env = BioMAREnv(
        _compact_experiment(
            boundary="reflect",
            max_agents_a=140,
            world_size=100.0,
        )
    )
    state = _prepared_state(env)
    spec = build_agent_critic_feature_spec(env, "A")
    assert spec.geometry_mode == "binned"
    assert not bool(np.asarray(state.cache.geometry_overflow))
    extras = build_agent_critic_feature_packer(env, spec, jnp.float32)(state)
    contact = np.asarray(extras[0, _block_slice(spec, "typed_contacts")])
    np.testing.assert_allclose(contact[0], 1.0 / 140.0, atol=1e-7)
    np.testing.assert_allclose(contact[1:4], [0.5, 1.0, 0.0], atol=1e-6)


def _policy_values(
    module,
    obs,
    tf,
    rec,
    population,
    mutation,
    extras,
    time_to_go,
    critic_alive=None,
):
    existing = module._value_input(
        obs,
        tf,
        population,
        policy_mutation=mutation,
    )
    individual = module.value_fn(existing)
    global_input = module._agent_global_value_input(
        existing,
        rec,
        critic_extras=extras,
        time_to_go=time_to_go,
        critic_alive=critic_alive,
    )
    return individual, module._agent_global_value(
        global_input,
        time_to_go=time_to_go,
        critic_alive=critic_alive,
    )


def test_compact_inputs_change_only_the_global_head_and_dead_context_is_masked():
    policy = GenericPolicy(
        dims={"surf_prod": 1, "p_birth": 1},
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        spatial_dim=2,
        policy_hidden=(8,),
        value_hidden=(8,),
        global_value_hidden=(8,),
    )
    key = jax.random.PRNGKey(9)
    obs = jax.random.normal(key, (3, 2))
    tf = jax.random.normal(jax.random.fold_in(key, 1), (3, 2))
    rec = jax.random.normal(jax.random.fold_in(key, 2), (3, 1))
    population = jnp.array([0.2, 0.4], dtype=jnp.float32)
    mutation = PolicyMutationState(
        active=jnp.zeros((3,), dtype=jnp.bool_),
        seed=jnp.zeros((3,), dtype=jnp.int32),
        scale=jnp.zeros((3,), dtype=jnp.float32),
    )
    extras_a = jnp.zeros((3, 4), dtype=jnp.float32)
    extras_b = extras_a.at[:, 0].set(jnp.array([1.0, 2.0, 3.0]))
    time = jnp.ones((3, 1), dtype=jnp.float32)
    variables = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=population,
        policy_mutation=mutation,
        critic_extras=extras_a,
        time_to_go=time,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )
    values_a = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population,
        mutation,
        extras_a,
        time,
        method=_policy_values,
    )
    values_b = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population,
        mutation,
        extras_b,
        time,
        method=_policy_values,
    )
    np.testing.assert_array_equal(np.asarray(values_a[0]), np.asarray(values_b[0]))
    assert not np.allclose(np.asarray(values_a[1]), np.asarray(values_b[1]))

    sample_a = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        policy_mutation=mutation,
        critic_extras=extras_a,
        time_to_go=time,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )
    sample_b = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        policy_mutation=mutation,
        critic_extras=extras_b,
        time_to_go=time,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )
    np.testing.assert_array_equal(np.asarray(sample_a[0]), np.asarray(sample_b[0]))
    np.testing.assert_array_equal(np.asarray(sample_a[1]), np.asarray(sample_b[1]))
    for key_name in ("logp", "entropy"):
        np.testing.assert_array_equal(
            np.asarray(sample_a[2][key_name]),
            np.asarray(sample_b[2][key_name]),
        )

    individual_grad = jax.grad(
        lambda value: jnp.sum(
            policy.apply(
                variables,
                obs,
                tf,
                rec,
                population,
                mutation,
                value,
                time,
                method=_policy_values,
            )[0]
        )
    )(extras_a)
    global_grad = jax.grad(
        lambda value: jnp.sum(
            policy.apply(
                variables,
                obs,
                tf,
                rec,
                population,
                mutation,
                value,
                time,
                method=_policy_values,
            )[1]
        )
    )(extras_a)
    np.testing.assert_array_equal(np.asarray(individual_grad), np.zeros_like(individual_grad))
    assert np.any(np.asarray(global_grad) != 0.0)

    dead_time = jnp.zeros_like(time)
    dead_a = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population,
        mutation,
        extras_a,
        dead_time,
        method=_policy_values,
    )
    dead_b = policy.apply(
        variables,
        obs,
        tf,
        rec * 999.0,
        population,
        mutation,
        extras_b * 999.0,
        dead_time,
        method=_policy_values,
    )
    np.testing.assert_array_equal(np.asarray(dead_a[0]), np.asarray(dead_b[0]))
    np.testing.assert_array_equal(np.asarray(dead_a[1]), np.asarray(dead_b[1]))
    dead_global_grad = jax.grad(
        lambda value: jnp.sum(
            policy.apply(
                variables,
                obs,
                tf,
                rec,
                population,
                mutation,
                value,
                dead_time,
                method=_policy_values,
            )[1]
        )
    )(extras_b)
    np.testing.assert_array_equal(
        np.asarray(dead_global_grad),
        np.zeros_like(dead_global_grad),
    )


def test_compact_inputs_can_target_only_the_individual_critic():
    policy = GenericPolicy(
        dims={"surf_prod": 1, "p_birth": 1},
        tf_dim=2,
        rec_dim=1,
        move_dim=0,
        spatial_dim=2,
        policy_hidden=(8,),
        value_hidden=(8,),
        global_value_hidden=(8,),
    )
    key = jax.random.PRNGKey(91)
    obs = jax.random.normal(key, (3, 2))
    tf = jax.random.normal(jax.random.fold_in(key, 1), (3, 2))
    rec = jax.random.normal(jax.random.fold_in(key, 2), (3, 1))
    population = jnp.array([0.2, 0.4], dtype=jnp.float32)
    extras_a = jnp.zeros((3, 4), dtype=jnp.float32)
    extras_b = extras_a.at[:, 0].set(jnp.array([1.0, 2.0, 3.0]))
    time = jnp.ones((3, 1), dtype=jnp.float32)
    alive = jnp.ones((3,), dtype=jnp.bool_)
    variables = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras_a,
        time_to_go=time,
        critic_alive=alive,
        individual_critic_compact=True,
        global_critic_compact=False,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )

    sample_a = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras_a,
        time_to_go=time,
        critic_alive=alive,
        individual_critic_compact=True,
        global_critic_compact=False,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )
    sample_b = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras_b,
        time_to_go=time,
        critic_alive=alive,
        individual_critic_compact=True,
        global_critic_compact=False,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )

    np.testing.assert_array_equal(np.asarray(sample_a[0]), np.asarray(sample_b[0]))
    assert not np.allclose(np.asarray(sample_a[1]), np.asarray(sample_b[1]))
    np.testing.assert_array_equal(
        np.asarray(sample_a[2]["global_value"]),
        np.asarray(sample_b[2]["global_value"]),
    )
    for name in ("logp", "entropy"):
        np.testing.assert_array_equal(
            np.asarray(sample_a[2][name]),
            np.asarray(sample_b[2][name]),
        )

    individual_grad = jax.grad(
        lambda value: jnp.sum(
            policy.apply(
                variables,
                obs,
                tf,
                rec,
                population_vec=population,
                critic_extras=value,
                time_to_go=time,
                critic_alive=alive,
                individual_critic_compact=True,
                global_critic_compact=False,
                method=GenericPolicy.mappo_critic_values,
            )[0]
        )
    )(extras_a)
    global_grad = jax.grad(
        lambda value: jnp.sum(
            policy.apply(
                variables,
                obs,
                tf,
                rec,
                population_vec=population,
                critic_extras=value,
                time_to_go=time,
                critic_alive=alive,
                individual_critic_compact=True,
                global_critic_compact=False,
                method=GenericPolicy.mappo_critic_values,
            )[1]
        )
    )(extras_a)
    assert np.any(np.asarray(individual_grad) != 0.0)
    np.testing.assert_array_equal(np.asarray(global_grad), np.zeros_like(global_grad))

    zero_time = jnp.zeros_like(time)
    bootstrap_alive = jnp.array([True, False, True])
    individual_bootstrap, _global_bootstrap = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras_b,
        time_to_go=zero_time,
        critic_alive=bootstrap_alive,
        individual_critic_compact=True,
        global_critic_compact=False,
        method=GenericPolicy.mappo_critic_values,
    )
    assert np.any(
        np.asarray(individual_bootstrap)[np.asarray(bootstrap_alive)] != 0.0
    )
    assert float(individual_bootstrap[1]) == 0.0


def test_compact_zero_time_context_uses_explicit_alive_mask():
    policy = GenericPolicy(
        dims={"surf_prod": 1},
        tf_dim=1,
        rec_dim=1,
        move_dim=0,
        policy_hidden=(8,),
        value_hidden=(8,),
        global_value_hidden=(8,),
    )
    key = jax.random.PRNGKey(10)
    obs = jax.random.normal(key, (3, 2))
    tf = jax.random.normal(jax.random.fold_in(key, 1), (3, 1))
    rec = jax.random.normal(jax.random.fold_in(key, 2), (3, 1))
    population = jnp.array([0.2, 0.4], dtype=jnp.float32)
    extras = jax.random.normal(jax.random.fold_in(key, 3), (3, 2))
    time_at_bootstrap = jnp.zeros((3, 1), dtype=jnp.float32)
    alive = jnp.array([True, False, True])
    variables = policy.init(
        key,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras,
        time_to_go=time_at_bootstrap,
        critic_alive=alive,
        rng=key,
        method=GenericPolicy.mappo_sample,
    )

    _individual, explicit_values = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras,
        time_to_go=time_at_bootstrap,
        critic_alive=alive,
        method=GenericPolicy.mappo_critic_values,
    )
    _individual, compatibility_values = policy.apply(
        variables,
        obs,
        tf,
        rec,
        population_vec=population,
        critic_extras=extras,
        time_to_go=time_at_bootstrap,
        method=GenericPolicy.mappo_critic_values,
    )

    assert np.any(np.asarray(explicit_values)[np.asarray(alive)] != 0.0)
    assert float(explicit_values[1]) == 0.0
    np.testing.assert_array_equal(
        np.asarray(compatibility_values),
        np.zeros((3,), dtype=np.asarray(compatibility_values).dtype),
    )

    perturbed_rec = rec.at[1].set(999.0)
    perturbed_extras = extras.at[1].set(999.0)
    _individual, perturbed_values = policy.apply(
        variables,
        obs,
        tf,
        perturbed_rec,
        population_vec=population,
        critic_extras=perturbed_extras,
        time_to_go=time_at_bootstrap,
        critic_alive=alive,
        method=GenericPolicy.mappo_critic_values,
    )
    np.testing.assert_array_equal(
        np.asarray(explicit_values),
        np.asarray(perturbed_values),
    )


def _small_generic_policy(env: BioMAREnv, type_name: str) -> GenericPolicy:
    ts = env.type_static[type_name]
    return GenericPolicy(
        dims=dict(ts.action_dims),
        tf_dim=ts.tf_dim,
        rec_dim=ts.R,
        move_dim=ts.action_dims.get("vel", 0),
        spatial_dim=ts.D,
        vmax=float(ts.vmax),
        tf_update_alpha=float(ts.tf_update_alpha),
        policy_hidden=(8,),
        value_hidden=(8,),
    )


def _compact_config(**overrides) -> MAPPOConfig:
    values = dict(
        horizon=3,
        minibatch_size=3,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
        donate_env_state=False,
        donate_trainstate=False,
        use_two_stream_rewards=True,
        global_credit_mode="agent_conditioned",
        agent_global_critic_input_profile="compact_state",
        agent_global_critic_hidden=(8,),
        entropy_coef=0.0,
    )
    values.update(overrides)
    return MAPPOConfig(**values)


def test_compact_rollout_replay_alignment_and_no_legacy_allocation():
    experiment = _compact_experiment()
    env = BioMAREnv(experiment)
    config = _compact_config()
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=config,
        rng_key=jax.random.PRNGKey(12),
    )
    trajectory, _ = runner.collect_diagnostic_rollout(runner.initial_state)
    traj = trajectory["A"]
    spec_meta = runner.trainer_metadata["global_credit"][
        "agent_global_critic_features"
    ]["A"]
    assert traj.critic_extras is not None
    assert traj.critic_extras.shape == (
        config.horizon,
        config.num_envs,
        env.type_static["A"].N,
        spec_meta["width"],
    )
    estimate = spec_meta["resource_estimate"]
    assert estimate["rollout_extras_bytes"] == traj.critic_extras.nbytes
    assert estimate["receptor_rollout_increment_bytes"] == 0
    assert estimate["time_to_go_rollout_increment_bytes"] == 0

    t, e, n = traj.values.shape
    flat_size = t * e * n
    indices = jnp.arange(flat_size, dtype=jnp.int32)
    time = compact_time_to_go_from_flat_indices(
        indices,
        time_steps=t,
        num_envs=e,
        num_agents=n,
    )
    expected_time = np.repeat(
        np.array([(t - step) / t for step in range(t)], dtype=np.float32),
        e * n,
    )[:, None]
    np.testing.assert_allclose(np.asarray(time), expected_time)
    time = jnp.where(
        traj.alive.reshape((flat_size, 1)),
        time,
        jnp.zeros_like(time),
    )

    params = runner.initial_state[0]["A"].params
    flat_obs = traj.obs.reshape((flat_size, -1))
    flat_tf = traj.tf.reshape((flat_size, -1))
    flat_rec = traj.rec.reshape((flat_size, -1))
    flat_extras = traj.critic_extras.reshape((flat_size, -1))
    flat_mutation = jax.tree_util.tree_map(
        lambda value: value.reshape((flat_size,) + value.shape[3:]),
        traj.policy_mutation,
    )
    flat_pop = jnp.repeat(
        traj.pop.reshape((t * e, -1)),
        n,
        axis=0,
    )
    _individual, recomputed_global = runner.initial_state[0]["A"].apply_fn(
        {"params": params},
        flat_obs,
        flat_tf,
        flat_rec,
        flat_pop,
        flat_mutation,
        flat_extras,
        time,
        traj.alive.reshape((flat_size,)),
        method=_policy_values,
    )
    np.testing.assert_allclose(
        np.asarray(recomputed_global).reshape(traj.global_values.shape),
        np.asarray(traj.global_values),
        rtol=2e-3,
        atol=2e-3,
    )
    _state, metrics, _params = runner.run_steps(runner.initial_state, 1)
    assert np.all(np.isfinite(np.asarray(metrics["value_loss_global_agent"])))

    existing_env = BioMAREnv(experiment)
    existing = build_runner(
        existing_env,
        experiment,
        steps=1,
        config=_compact_config(agent_global_critic_input_profile="existing"),
        rng_key=jax.random.PRNGKey(12),
    )
    existing_traj, _ = existing.collect_diagnostic_rollout(existing.initial_state)
    assert existing_traj["A"].critic_extras is None
    assert not hasattr(existing_env, "_agent_critic_contact_geometry_types")


def test_compact_individual_rollout_replay_bootstrap_and_update():
    experiment = _compact_experiment()
    config = _compact_config(
        global_credit_mode="env_shared",
        agent_global_critic_input_profile="existing",
        individual_critic_input_profile="compact_state",
    )
    env = BioMAREnv(experiment)
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=config,
        rng_key=jax.random.PRNGKey(121),
    )
    trajectories, global_trajectory = runner.collect_diagnostic_rollout(
        runner.initial_state
    )
    trajectory = trajectories["A"]

    assert trajectory.critic_extras is not None
    assert trajectory.global_values is None
    individual_metadata = runner.trainer_metadata["individual_critic"]
    assert individual_metadata == {
        "input_profile": "compact_state",
        "target": "individual_gae_return",
        "objective_version": "individual_gae_compact_state_v1",
        "hidden_by_type": {"A": [8]},
        "agent_critic_features": individual_metadata["agent_critic_features"],
        "geometry_cache_delta_bytes": individual_metadata[
            "geometry_cache_delta_bytes"
        ],
        "geometry_overflow_diagnostic": "StepCache.geometry_overflow",
    }
    feature_metadata = individual_metadata["agent_critic_features"]["A"]
    assert feature_metadata["effective_individual_input_width"] > (
        feature_metadata["existing_individual_input_width"]
    )
    assert "effective_global_input_width" not in feature_metadata

    time_steps, env_count, agent_count = trajectory.values.shape
    flat_size = time_steps * env_count * agent_count
    indices = jnp.arange(flat_size, dtype=jnp.int32)
    time_to_go = compact_time_to_go_from_flat_indices(
        indices,
        time_steps=time_steps,
        num_envs=env_count,
        num_agents=agent_count,
    )
    flat_alive = trajectory.alive.reshape((flat_size,))
    time_to_go = jnp.where(
        flat_alive[:, None],
        time_to_go,
        jnp.zeros_like(time_to_go),
    )
    flat_mutation = jax.tree_util.tree_map(
        lambda value: value.reshape((flat_size,) + value.shape[3:]),
        trajectory.policy_mutation,
    )
    flat_pop = jnp.repeat(
        trajectory.pop.reshape((time_steps * env_count, -1)),
        agent_count,
        axis=0,
    )
    replayed_values, replayed_global = runner.initial_state[0]["A"].apply_fn(
        {"params": runner.initial_state[0]["A"].params},
        trajectory.obs.reshape((flat_size, -1)),
        trajectory.tf.reshape((flat_size, -1)),
        trajectory.rec.reshape((flat_size, -1)),
        population_vec=flat_pop,
        policy_mutation=flat_mutation,
        critic_extras=trajectory.critic_extras.reshape((flat_size, -1)),
        time_to_go=time_to_go,
        critic_alive=flat_alive,
        individual_critic_compact=True,
        global_critic_compact=False,
        method=GenericPolicy.mappo_critic_values,
    )
    np.testing.assert_allclose(
        np.asarray(replayed_values).reshape(trajectory.values.shape),
        np.asarray(trajectory.values),
        rtol=2e-3,
        atol=2e-3,
    )
    np.testing.assert_array_equal(
        np.asarray(replayed_global),
        np.zeros_like(np.asarray(replayed_global)),
    )
    np.testing.assert_array_equal(
        np.asarray(trajectory.value_last)[~np.asarray(trajectory.alive_last)],
        np.zeros_like(
            np.asarray(trajectory.value_last)[~np.asarray(trajectory.alive_last)]
        ),
    )
    assert np.any(
        np.asarray(trajectory.value_last)[np.asarray(trajectory.alive_last)]
        != 0.0
    )

    existing_env = BioMAREnv(experiment)
    existing_runner = build_runner(
        existing_env,
        experiment,
        steps=1,
        config=_compact_config(
            global_credit_mode="env_shared",
            agent_global_critic_input_profile="existing",
            individual_critic_input_profile="existing",
        ),
        rng_key=jax.random.PRNGKey(121),
    )
    compact_params = runner.initial_state[0]["A"].params
    existing_params = existing_runner.initial_state[0]["A"].params
    compact_actor = {
        name: value for name, value in compact_params.items() if name != "value_fn"
    }
    existing_actor = {
        name: value for name, value in existing_params.items() if name != "value_fn"
    }
    for compact_leaf, existing_leaf in zip(
        jax.tree_util.tree_leaves(compact_actor),
        jax.tree_util.tree_leaves(existing_actor),
    ):
        np.testing.assert_array_equal(
            np.asarray(compact_leaf),
            np.asarray(existing_leaf),
        )
    assert compact_params["value_fn"]["Dense_0"]["kernel"].shape[0] == (
        feature_metadata["effective_individual_input_width"]
    )
    assert existing_params["value_fn"]["Dense_0"]["kernel"].shape[0] == (
        feature_metadata["existing_individual_input_width"]
    )
    for compact_leaf, existing_leaf in zip(
        jax.tree_util.tree_leaves(runner.initial_state[4].params),
        jax.tree_util.tree_leaves(existing_runner.initial_state[4].params),
    ):
        np.testing.assert_array_equal(
            np.asarray(compact_leaf),
            np.asarray(existing_leaf),
        )
    existing_global_trajectory = existing_runner.collect_diagnostic_rollout(
        existing_runner.initial_state
    )[1]
    np.testing.assert_array_equal(
        np.asarray(global_trajectory.pop),
        np.asarray(existing_global_trajectory.pop),
    )

    runner_state, metrics, _ = runner.run_steps(runner.initial_state, 1)
    assert np.all(np.isfinite(np.asarray(metrics["value_loss_individual"])))
    for leaf in jax.tree_util.tree_leaves(runner_state[0]["A"].params):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_four_per_agent_critic_profiles_widen_only_selected_heads():
    experiment = _compact_experiment()
    runners = {}
    for individual_profile in ("existing", "compact_state"):
        for global_profile in ("existing", "compact_state"):
            env = BioMAREnv(experiment)
            runners[(individual_profile, global_profile)] = build_runner(
                env,
                experiment,
                steps=1,
                config=_compact_config(
                    individual_critic_input_profile=individual_profile,
                    agent_global_critic_input_profile=global_profile,
                ),
                rng_key=jax.random.PRNGKey(122),
            )

    baseline = runners[("existing", "existing")]
    baseline_params = baseline.initial_state[0]["A"].params
    baseline_individual_width = baseline_params["value_fn"]["Dense_0"][
        "kernel"
    ].shape[0]
    baseline_global_width = baseline_params["global_value_fn"]["Dense_0"][
        "kernel"
    ].shape[0]
    baseline_actor = {
        name: value
        for name, value in baseline_params.items()
        if name not in {"value_fn", "global_value_fn"}
    }
    baseline_environment_params = baseline.initial_state[4].params

    both_compact = runners[("compact_state", "compact_state")]
    shared_features = both_compact.trainer_metadata["individual_critic"][
        "agent_critic_features"
    ]["A"]
    compact_individual_width = shared_features[
        "effective_individual_input_width"
    ]
    compact_global_width = shared_features["effective_global_input_width"]
    assert both_compact.trainer_metadata["global_credit"][
        "agent_global_critic_features"
    ]["A"]["fingerprint"] == shared_features["fingerprint"]

    for (individual_profile, global_profile), runner in runners.items():
        params = runner.initial_state[0]["A"].params
        expected_individual_width = (
            compact_individual_width
            if individual_profile == "compact_state"
            else baseline_individual_width
        )
        expected_global_width = (
            compact_global_width
            if global_profile == "compact_state"
            else baseline_global_width
        )
        assert params["value_fn"]["Dense_0"]["kernel"].shape[0] == (
            expected_individual_width
        )
        assert params["global_value_fn"]["Dense_0"]["kernel"].shape[0] == (
            expected_global_width
        )

        actor = {
            name: value
            for name, value in params.items()
            if name not in {"value_fn", "global_value_fn"}
        }
        for actual, expected in zip(
            jax.tree_util.tree_leaves(actor),
            jax.tree_util.tree_leaves(baseline_actor),
        ):
            np.testing.assert_array_equal(
                np.asarray(actual),
                np.asarray(expected),
            )
        for actual, expected in zip(
            jax.tree_util.tree_leaves(runner.initial_state[4].params),
            jax.tree_util.tree_leaves(baseline_environment_params),
        ):
            np.testing.assert_array_equal(
                np.asarray(actual),
                np.asarray(expected),
            )

    trajectories, _ = both_compact.collect_diagnostic_rollout(
        both_compact.initial_state
    )
    trajectory = trajectories["A"]
    assert trajectory.critic_extras is not None
    assert trajectory.critic_extras.shape[-1] == shared_features["width"]
    assert trajectory.global_values is not None


def test_compact_life_gae_uses_focal_state_for_live_lane_only():
    experiment = _compact_experiment()
    config = _compact_config(global_credit_mode="agent_life_gae")
    env = BioMAREnv(experiment)
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=config,
        rng_key=jax.random.PRNGKey(13),
    )

    metadata = runner.trainer_metadata
    global_credit = metadata["global_credit"]
    assert metadata["objective_version"] == "agent_life_gae_compact_state_v1"
    assert global_credit["objective_version"] == (
        "agent_life_gae_compact_state_v1"
    )
    assert global_credit["agent_global_critic_input_profile"] == "compact_state"
    assert global_credit["target"] == "life_safe_agent_td_lambda_return"
    assert global_credit["post_death_lane"] == "environment_global_critic"
    assert global_credit["environment_global_critic_role"] == (
        "lambda_return_generator_and_post_death_bootstrap"
    )

    trajectories, global_trajectory = runner.collect_diagnostic_rollout(
        runner.initial_state
    )
    trajectory = trajectories["A"]
    assert trajectory.critic_extras is not None
    assert trajectory.global_value_last is not None
    assert trajectory.global_value_last.shape == trajectory.alive_last.shape
    np.testing.assert_array_equal(
        np.asarray(trajectory.global_value_last)[~np.asarray(trajectory.alive_last)],
        np.zeros_like(
            np.asarray(trajectory.global_value_last)[
                ~np.asarray(trajectory.alive_last)
            ]
        ),
    )
    assert np.any(
        np.asarray(trajectory.global_value_last)[
            np.asarray(trajectory.alive_last)
        ]
        != 0.0
    )

    existing_env = BioMAREnv(experiment)
    existing_runner = build_runner(
        existing_env,
        experiment,
        steps=1,
        config=_compact_config(
            global_credit_mode="agent_life_gae",
            agent_global_critic_input_profile="existing",
        ),
        rng_key=jax.random.PRNGKey(13),
    )
    compact_env_params = jax.tree_util.tree_leaves(runner.initial_state[4].params)
    existing_env_params = jax.tree_util.tree_leaves(
        existing_runner.initial_state[4].params
    )
    assert [leaf.shape for leaf in compact_env_params] == [
        leaf.shape for leaf in existing_env_params
    ]
    for compact_leaf, existing_leaf in zip(
        compact_env_params,
        existing_env_params,
    ):
        np.testing.assert_array_equal(
            np.asarray(compact_leaf),
            np.asarray(existing_leaf),
        )
    np.testing.assert_array_equal(
        np.asarray(global_trajectory.pop),
        np.asarray(
            existing_runner.collect_diagnostic_rollout(
                existing_runner.initial_state
            )[1].pop
        ),
    )

    runner_state, metrics, _ = runner.run_steps(runner.initial_state, 1)
    assert np.all(np.isfinite(np.asarray(metrics["value_loss_global_agent"])))
    assert np.all(np.isfinite(np.asarray(metrics["value_loss_global_env"])))
    for leaf in jax.tree_util.tree_leaves(runner_state[0]["A"].params):
        assert np.all(np.isfinite(np.asarray(leaf)))


def test_resource_estimator_matches_allocation():
    env = BioMAREnv(_compact_experiment())
    env.enable_agent_critic_contact_geometry(("A",))
    spec = build_agent_critic_feature_spec(env, "A")
    estimate = estimate_agent_critic_resources(
        spec,
        horizon=5,
        num_envs=3,
        num_agents=env.type_static["A"].N,
        storage_dtype=jnp.float16,
        receptor_dim=env.type_static["A"].R,
        first_hidden_width=8,
    )
    actual = jnp.zeros(
        (5, 3, env.type_static["A"].N, spec.width),
        dtype=jnp.float16,
    )
    assert estimate["rollout_extras_bytes"] == actual.nbytes
    assert estimate["added_global_head_input_width"] == (
        env.type_static["A"].R + spec.width + 1
    )


def test_compact_artifact_roundtrip_and_fingerprint_rejection(tmp_path):
    experiment = _compact_experiment()
    env = BioMAREnv(experiment)
    # Use the repository-default constructor so the persisted config contains no
    # callable; no optimizer update is needed to test the feature contract.
    config = _compact_config(policy_ctor=None, horizon=2, minibatch_size=2)
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=config,
        rng_key=jax.random.PRNGKey(21),
    )
    outputs = {
        "params_by_type": {
            name: state.params for name, state in runner.initial_state[0].items()
        },
        "trainer_metadata": dict(runner.trainer_metadata),
        "metrics_time_env": {},
        "updates_completed": 0,
    }
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=env,
        experiment_config=experiment,
        training_config=config,
        training_outputs=outputs,
        run_id="compact-contract",
        save_train_state=False,
    )
    loaded = load_training_artifact(artifact.path, load_params=True)
    assert loaded.training_config.agent_global_critic_input_profile == "compact_state"
    assert loaded.compatibility.reconstruct is True

    metadata_path = artifact.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_metadata = metadata["trainer"]["global_credit"][
        "agent_global_critic_features"
    ]["A"]
    original_width = feature_metadata["effective_global_input_width"]
    feature_metadata["effective_global_input_width"] = original_width + 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    wrong_width = load_training_artifact(artifact.path, load_params=True)
    assert wrong_width.compatibility.reconstruct is False
    assert "input width mismatch" in wrong_width.compatibility.reasons["reconstruct"]

    feature_metadata["effective_global_input_width"] = original_width
    feature_metadata["fingerprint"] = "sha256:corrupt"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    incompatible = load_training_artifact(artifact.path, load_params=True)
    assert incompatible.compatibility.reconstruct is False
    assert "fingerprint mismatch" in incompatible.compatibility.reasons["reconstruct"]


def test_compact_individual_artifact_roundtrip_and_contract_rejection(tmp_path):
    experiment = _compact_experiment()
    # The generic policy-probe bootstrap expects saved parameters for every
    # configured type, so make the otherwise frozen helper type trainable in
    # this artifact-focused fixture.
    experiment.types["B"].trainable = True
    env = BioMAREnv(experiment)
    config = _compact_config(
        policy_ctor=None,
        horizon=2,
        minibatch_size=2,
        global_credit_mode="env_shared",
        agent_global_critic_input_profile="existing",
        individual_critic_input_profile="compact_state",
    )
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=config,
        rng_key=jax.random.PRNGKey(23),
    )
    outputs = {
        "params_by_type": {
            name: state.params for name, state in runner.initial_state[0].items()
        },
        "trainer_metadata": dict(runner.trainer_metadata),
        "metrics_time_env": {},
        "updates_completed": 0,
    }
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=env,
        experiment_config=experiment,
        training_config=config,
        training_outputs=outputs,
        run_id="compact-individual-contract",
        save_train_state=False,
    )
    loaded = load_training_artifact(artifact.path, load_params=True)

    assert loaded.training_config.individual_critic_input_profile == (
        "compact_state"
    )
    assert loaded.compatibility.reconstruct is True
    reconstructed_env, adapters, params_by_type, _, _ = prepare_env_and_adapters(
        loaded
    )
    ts = reconstructed_env.type_static["A"]
    batch_size = 2
    obs = jnp.zeros((batch_size, ts.obs_dim), dtype=jnp.float32)
    tf = jnp.zeros((batch_size, ts.tf_dim), dtype=jnp.float32)
    rec = jnp.zeros((batch_size, ts.R), dtype=jnp.float32)
    pop = jnp.zeros(
        (reconstructed_env.population_feature_dim,),
        dtype=jnp.float32,
    )
    feature_metadata = loaded.metadata["trainer"]["individual_critic"][
        "agent_critic_features"
    ]["A"]
    extras = jnp.zeros(
        (batch_size, feature_metadata["width"]),
        dtype=jnp.float32,
    )
    alive = jnp.array([True, False])
    policy_mutation = PolicyMutationState(
        active=jnp.zeros((batch_size,), dtype=jnp.bool_),
        seed=jnp.zeros((batch_size,), dtype=jnp.int32),
        scale=jnp.zeros((batch_size,), dtype=jnp.float32),
    )
    values = adapters["A"].individual_value(
        params_by_type["A"],
        obs,
        tf,
        population_vec=pop,
        policy_mutation=policy_mutation,
        rec_conc=rec,
        critic_extras=extras,
        time_to_go=jnp.zeros((batch_size, 1), dtype=jnp.float32),
        critic_alive=alive,
    )
    assert values.shape == (batch_size,)
    assert float(values[1]) == 0.0
    actor_probe = adapters["A"].sample_actions(
        params_by_type["A"],
        obs,
        tf,
        rec,
        population_vec=pop,
        policy_mutation=policy_mutation,
        rng=jax.random.PRNGKey(24),
    )
    assert actor_probe["packed_action"].shape[0] == batch_size

    metadata_path = artifact.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    recorded = metadata["trainer"]["individual_critic"][
        "agent_critic_features"
    ]["A"]
    original_width = recorded["effective_individual_input_width"]
    recorded["effective_individual_input_width"] = original_width + 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    wrong_width = load_training_artifact(artifact.path, load_params=True)
    assert wrong_width.compatibility.reconstruct is False
    assert "input width mismatch" in wrong_width.compatibility.reasons[
        "reconstruct"
    ]

    recorded["effective_individual_input_width"] = original_width
    recorded["fingerprint"] = "sha256:corrupt"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    incompatible = load_training_artifact(artifact.path, load_params=True)
    assert incompatible.compatibility.reconstruct is False
    assert "fingerprint mismatch" in incompatible.compatibility.reasons[
        "reconstruct"
    ]


def test_compact_life_gae_artifact_roundtrip(tmp_path):
    experiment = _compact_experiment()
    env = BioMAREnv(experiment)
    config = _compact_config(
        policy_ctor=None,
        horizon=2,
        minibatch_size=2,
        global_credit_mode="agent_life_gae",
    )
    runner = build_runner(
        env,
        experiment,
        steps=1,
        config=config,
        rng_key=jax.random.PRNGKey(22),
    )
    outputs = {
        "params_by_type": {
            name: state.params for name, state in runner.initial_state[0].items()
        },
        "trainer_metadata": dict(runner.trainer_metadata),
        "metrics_time_env": {},
        "updates_completed": 0,
    }
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=env,
        experiment_config=experiment,
        training_config=config,
        training_outputs=outputs,
        run_id="compact-life-contract",
        save_train_state=False,
    )
    loaded = load_training_artifact(artifact.path, load_params=True)

    assert loaded.compatibility.reconstruct is True
    global_credit = loaded.metadata["trainer"]["global_credit"]
    assert global_credit["mode"] == "agent_life_gae"
    assert global_credit["agent_global_critic_input_profile"] == "compact_state"
    assert global_credit["objective_version"] == (
        "agent_life_gae_compact_state_v1"
    )
    assert global_credit["post_death_lane"] == "environment_global_critic"


@pytest.mark.parametrize(
    ("mode", "profile"),
    [
        ("env_shared", "compact_state"),
        ("agent_conditioned", "unknown"),
    ],
)
def test_compact_profile_validation_rejects_unsupported_combinations(mode, profile):
    experiment = _compact_experiment()
    env = BioMAREnv(experiment)
    with pytest.raises(ValueError, match="agent_global_critic_input_profile"):
        build_runner(
            env,
            experiment,
            steps=1,
            config=_compact_config(
                global_credit_mode=mode,
                agent_global_critic_input_profile=profile,
            ),
            rng_key=jax.random.PRNGKey(2),
        )


def test_predictive_ablation_uses_shared_complete_episode_split():
    result = benchmark_agent_critic_predictive_ablation(
        AgentCriticBenchmarkConfig(
            horizon=2,
            num_envs=1,
            slots=3,
            hidden_dim=8,
            minibatch_size=6,
            measure_updates=1,
            microbenchmark_calls=1,
            predictive_train_envs=1,
            predictive_heldout_envs=1,
            predictive_steps=2,
            predictive_repeats=1,
        )
    )
    assert result["split"]["actor_and_trajectory_shared_across_profiles"] is True
    assert result["split"]["train_environment_indices"] == [0]
    assert result["split"]["heldout_environment_indices"] == [1]
    by_profile = {item["profile"]: item for item in result["profiles"]}
    assert by_profile["compact_state"]["input_width"] > by_profile["existing"][
        "input_width"
    ]
    for profile in by_profile.values():
        assert profile["hidden_widths"] == [8, 8]
        assert profile["training_steps_per_repeat"] == 2
        for metric in profile["aggregate"].values():
            assert np.isfinite(metric["mean"])
