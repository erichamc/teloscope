# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from dataclasses import replace

import jax
import jax.numpy as jnp
import pytest

from biomarl.perf import (
    DEFAULT_MARL_ENV_RUNTIME_CASES,
    DEFAULT_MARL_ENV_REGRESSION_CASES,
    MarlEnvCompiledCost,
    MarlEnvCostBudget,
    MarlEnvRegressionCase,
    build_marl_env_regression_env,
    collect_marl_env_compiled_cost,
    collect_marl_env_runtime,
    evaluate_marl_env_compiled_cost,
    get_default_marl_env_cost_budget,
)


def test_collect_marl_env_compiled_cost_smoke():
    case = MarlEnvRegressionCase(
        name="smoke",
        num_types=1,
        max_agents_per_type=16,
        init_alive_per_type=8,
        enable_differentiate=False,
        death_prob=0.1,
        proliferation_prob=0.1,
        neighbor_limit=16,
    )

    cost = collect_marl_env_compiled_cost(case)

    assert cost.case_name == "smoke"
    assert cost.backend
    assert cost.flops > 0.0
    assert cost.bytes_accessed > 0.0
    assert cost.bytes_accessed_out > 0.0
    assert cost.temp_size_in_bytes >= 0
    assert cost.lower_time_ms > 0.0
    assert cost.compile_time_ms > 0.0


def test_collect_marl_env_runtime_smoke():
    case = MarlEnvRegressionCase(
        name="runtime_smoke",
        num_types=2,
        max_agents_per_type=8,
        init_alive_per_type=8,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=16,
        world_dim=2,
        world_size=32.0,
        grid_size=32,
        enable_contact_observables=True,
        adhesion_pad=1.0,
        k_repulsion=1.0,
        k_adhesion=0.1,
        runtime_layout="clustered",
        warmup_steps=1,
        measure_steps=2,
    )

    measurement = collect_marl_env_runtime(case)

    assert measurement.case_name == "runtime_smoke"
    assert measurement.backend
    assert measurement.mean_step_time_ms > 0.0
    assert measurement.measured_steps == 2
    assert measurement.initial_alive_agents == 16
    assert measurement.final_alive_agents == 16


def test_spatial_radius_without_signals_skips_geometry_cache():
    case = MarlEnvRegressionCase(
        name="radius_without_signals",
        num_types=2,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=64,
        world_dim=2,
        enable_contact_observables=False,
        adhesion_pad=0.0,
        k_repulsion=0.0,
        k_adhesion=0.0,
    )

    env = build_marl_env_regression_env(case)

    assert env._geometry_cache_needed is False
    assert env._geometry_cache is None
    assert all(needed is False for needed in env._type_neighbor_cache_needed.values())


def test_disabled_policy_lifecycle_is_specialized_out():
    case = MarlEnvRegressionCase(
        name="fixed_population",
        num_types=2,
        max_agents_per_type=16,
        init_alive_per_type=8,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        neighbor_limit=16,
    )

    env = build_marl_env_regression_env(case)

    assert env._policy_birth_types == ()
    assert env._policy_death_types == ()
    assert env._policy_replacement_differentiation_types == ()
    assert env._policy_lifecycle_rng_types == ()
    assert env._lifecycle_mutation_rng_types == ()
    assert all(needed is False for needed in env._type_susceptibility_needed.values())
    assert all(needed is False for needed in env._type_step_mutations_needed.values())


def test_spatial_contact_observables_keep_geometry_cache():
    env = build_marl_env_regression_env(DEFAULT_MARL_ENV_RUNTIME_CASES["custom_geometry_2x32_heavy_contact"])
    _obs, state = env.reset(jax.random.PRNGKey(0))

    assert env._geometry_cache_needed is True
    assert env._geometry_cache is not None
    assert all(env._type_neighbor_cache_needed.values())
    assert state.cache.geometry_dx is not None
    assert state.cache.geometry_d is not None
    assert state.cache.geometry_weight is not None
    assert state.cache.geometry_overlap is not None


def test_static_spatial_geometry_is_reused_between_steps():
    case = MarlEnvRegressionCase(
        name="static_contact_geometry",
        num_types=2,
        max_agents_per_type=16,
        init_alive_per_type=16,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=32,
        world_dim=2,
        enable_contact_observables=True,
        adhesion_pad=0.0,
        k_repulsion=0.0,
        k_adhesion=0.0,
    )
    env = build_marl_env_regression_env(case)
    _obs, state = env.reset(jax.random.PRNGKey(0))
    actions = {
        type_name: jnp.zeros((ts.N, int(sum(ts.action_dims.values()))), dtype=jnp.float32)
        for type_name, ts in env.type_static.items()
    }

    assert env._geometry_cache_reusable is True
    assert all(indices.shape[1] == 0 for indices in state.prev_neighbors_idx.values())
    assert all(mask.shape[1] == 0 for mask in state.prev_neighbors_mask.values())
    assert all(indices.shape[1] == 0 for indices in state.cache.neighbors_idx.values())
    assert all(mask.shape[1] == 0 for mask in state.cache.neighbors_mask.values())

    next_state = env.step_core_trusted(state, actions)

    for field_name in ("geometry_idx", "geometry_mask", "geometry_weight", "geometry_dx"):
        assert jnp.array_equal(
            getattr(next_state.cache, field_name),
            getattr(state.cache, field_name),
        )


def test_static_spatial_geometry_rebuilds_after_external_geometry_edit():
    case = MarlEnvRegressionCase(
        name="static_contact_geometry_external_edit",
        num_types=1,
        max_agents_per_type=4,
        init_alive_per_type=4,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=4,
        world_dim=2,
        world_size=32.0,
        grid_size=32,
        enable_contact_observables=True,
        adhesion_pad=0.0,
        k_repulsion=0.0,
        k_adhesion=0.0,
    )
    env = build_marl_env_regression_env(case)
    _obs, state = env.reset(jax.random.PRNGKey(0))
    pop = state.pops["T0"]
    clustered = jnp.array(
        [[4.0, 4.0], [4.5, 4.0], [4.0, 4.5], [4.5, 4.5]],
        dtype=pop.pos.dtype,
    )
    state = env.rebuild_step_cache(
        state.replace(pops={"T0": pop.replace(pos=clustered)})
    )
    assert bool(jnp.any(state.cache.geometry_mask))

    separated = jnp.array(
        [[2.0, 2.0], [10.0, 2.0], [2.0, 10.0], [10.0, 10.0]],
        dtype=pop.pos.dtype,
    )
    externally_edited = state.replace(
        pops={"T0": state.pops["T0"].replace(pos=separated)}
    )
    actions = {
        "T0": jnp.zeros(
            (env.type_static["T0"].N, sum(env.type_static["T0"].action_dims.values())),
            dtype=jnp.float32,
        )
    }

    next_state = jax.jit(env.step_core)(externally_edited, actions)

    assert not bool(jnp.any(next_state.cache.geometry_mask))

    externally_edited_alive = state.replace(
        pops={
            "T0": state.pops["T0"].replace(
                alive=jnp.array([True, False, False, False], dtype=jnp.bool_)
            )
        }
    )
    next_alive_state = env.step_core(externally_edited_alive, actions)
    assert not bool(jnp.any(next_alive_state.cache.geometry_mask))

    externally_edited_radius = state.replace(
        pops={
            "T0": state.pops["T0"].replace(
                cell_radius=jnp.full_like(state.pops["T0"].cell_radius, 0.1)
            )
        }
    )
    next_radius_state = env.step_core(externally_edited_radius, actions)
    assert not bool(jnp.any(next_radius_state.cache.geometry_mask))


def test_spatial_surface_susceptibility_uses_weight_only_cache():
    case = MarlEnvRegressionCase(
        name="surface_sus_weight_only",
        num_types=2,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        enable_surface_susceptibility=True,
        susceptibility_midpoint=1000.0,
        contact_radius=2.0,
        neighbor_limit=64,
        world_dim=2,
        enable_contact_observables=False,
        adhesion_pad=0.0,
        k_repulsion=0.0,
        k_adhesion=0.0,
    )

    env = build_marl_env_regression_env(case)
    _obs, state = env.reset(jax.random.PRNGKey(0))
    cache = state.cache

    assert env._geometry_cache_needed is True
    assert cache.geometry_idx is not None
    assert cache.geometry_mask is not None
    assert cache.geometry_weight is not None
    assert cache.geometry_dx is None
    assert cache.geometry_d is None
    assert cache.geometry_overlap is None


def test_mechanics_only_does_not_carry_geometry_cache():
    case = MarlEnvRegressionCase(
        name="mechanics_only",
        num_types=2,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=64,
        world_dim=2,
        enable_contact_observables=False,
        adhesion_pad=1.0,
        k_repulsion=1.0,
        k_adhesion=0.1,
    )

    env = build_marl_env_regression_env(case)
    _obs, state = env.reset(jax.random.PRNGKey(0))
    assert env._geometry_cache_needed is True
    assert env._mechanics_geometry_needed is True
    assert state.cache.geometry_idx is None

    actions = {
        type_name: jnp.zeros((ts.N, int(sum(ts.action_dims.values()))), dtype=jnp.float32)
        for type_name, ts in env.type_static.items()
    }
    next_state = env.step_core(state, actions)

    assert next_state.cache.geometry_idx is None


def test_collect_secreted_release_compiled_cost_smoke():
    case = MarlEnvRegressionCase(
        name="secreted_compiled_smoke",
        num_types=1,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        contact_radius=0.0,
        neighbor_limit=32,
        world_dim=0,
    )

    cost = collect_marl_env_compiled_cost(case)

    assert cost.case_name == "secreted_compiled_smoke"
    assert cost.backend
    assert cost.flops > 0.0
    assert cost.bytes_accessed > 0.0
    assert cost.bytes_accessed_out > 0.0
    assert cost.transcendentals > 0.0
    assert cost.temp_size_in_bytes >= 0


def test_collect_field_perturbation_compiled_cost_smoke():
    case = MarlEnvRegressionCase(
        name="field_perturb_compiled_smoke",
        num_types=1,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        enable_field_perturbation=True,
        field_perturb_scale=0.5,
        field_perturb_interval_steps=1,
        contact_radius=0.0,
        neighbor_limit=32,
        world_dim=0,
    )

    cost = collect_marl_env_compiled_cost(case)

    assert cost.case_name == "field_perturb_compiled_smoke"
    assert cost.backend
    assert cost.flops > 0.0
    assert cost.bytes_accessed > 0.0
    assert cost.bytes_accessed_out > 0.0
    assert cost.temp_size_in_bytes >= 0


def test_collect_field_substep_runtime_smoke():
    case = MarlEnvRegressionCase(
        name="field_substep_runtime_smoke",
        num_types=1,
        max_agents_per_type=64,
        init_alive_per_type=64,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        field_endocytosis_value=0.1,
        field_substep_duration=5.0,
        field_substep_unit="minute",
        contact_radius=0.0,
        neighbor_limit=64,
        world_dim=0,
        warmup_steps=1,
        measure_steps=2,
    )

    measurement = collect_marl_env_runtime(case)

    assert measurement.case_name == "field_substep_runtime_smoke"
    assert measurement.backend
    assert measurement.mean_step_time_ms > 0.0
    assert measurement.measured_steps == 2
    assert measurement.initial_alive_agents == 64
    assert measurement.final_alive_agents == 64


def test_field_substeps_compiled_cost_scales_close_to_base_release_endo_case():
    base = MarlEnvRegressionCase(
        name="base_release_endo_0d",
        num_types=1,
        max_agents_per_type=128,
        init_alive_per_type=128,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        field_endocytosis_value=0.1,
        contact_radius=0.0,
        neighbor_limit=128,
        world_dim=0,
    )
    substep = replace(
        base,
        name="substep288_release_endo_0d",
        field_substep_duration=5.0,
        field_substep_unit="minute",
    )

    base_cost = collect_marl_env_compiled_cost(base)
    substep_cost = collect_marl_env_compiled_cost(substep)

    assert substep_cost.flops < base_cost.flops * 20.0
    assert substep_cost.bytes_accessed < base_cost.bytes_accessed * 20.0
    # The specialized base path has a tiny working set; the loop carry still stays small.
    assert substep_cost.temp_size_in_bytes < base_cost.temp_size_in_bytes * 5.0


@pytest.mark.perf_regression
@pytest.mark.parametrize("case_name", sorted(DEFAULT_MARL_ENV_RUNTIME_CASES))
def test_collect_default_runtime_cases(case_name: str):
    measurement = collect_marl_env_runtime(DEFAULT_MARL_ENV_RUNTIME_CASES[case_name])

    assert measurement.case_name == case_name
    assert measurement.mean_step_time_ms > 0.0
    assert measurement.initial_alive_agents > 0
    assert measurement.final_alive_agents > 0
    if case_name == "proliferation_heavy_surface_0d":
        assert measurement.final_alive_agents > measurement.initial_alive_agents
    if case_name == "secreted_release_0d":
        assert measurement.final_alive_agents == measurement.initial_alive_agents
    if case_name == "field_perturb_release_0d":
        assert measurement.final_alive_agents == measurement.initial_alive_agents
    if case_name == "field_substeps_release_endo_0d":
        assert measurement.final_alive_agents == measurement.initial_alive_agents


def test_evaluate_marl_env_compiled_cost_classifies_warn_and_fail():
    budget = MarlEnvCostBudget(
        case_name="demo",
        backend="cpu",
        expected_metrics={
            "flops": 100.0,
            "bytes_accessed": 200.0,
            "bytes_accessed_out": 80.0,
            "transcendentals": 10.0,
            "temp_size_in_bytes": 40.0,
        },
        warn_ratio=0.05,
        fail_ratio=0.10,
    )
    baseline = MarlEnvCompiledCost(
        case_name="demo",
        backend="cpu",
        flops=100.0,
        bytes_accessed=200.0,
        bytes_accessed_out=80.0,
        transcendentals=10.0,
        temp_size_in_bytes=40,
        argument_size_in_bytes=1,
        output_size_in_bytes=1,
    )

    passed = evaluate_marl_env_compiled_cost(baseline, budget)
    warned = evaluate_marl_env_compiled_cost(replace(baseline, flops=106.0), budget)
    failed = evaluate_marl_env_compiled_cost(replace(baseline, temp_size_in_bytes=45), budget)

    assert passed.status == "pass"
    assert warned.status == "warn"
    assert failed.status == "fail"
    assert "flops" in warned.summary()
    assert "temp_size_in_bytes" in failed.summary()


@pytest.mark.perf_regression
@pytest.mark.parametrize("case_name", sorted(DEFAULT_MARL_ENV_REGRESSION_CASES))
def test_marl_env_compiled_cost_regression(case_name: str):
    budget = get_default_marl_env_cost_budget(case_name)
    if budget is None:
        pytest.skip("no compiled-cost budget recorded for the current backend")

    cost = collect_marl_env_compiled_cost(DEFAULT_MARL_ENV_REGRESSION_CASES[case_name])
    evaluation = evaluate_marl_env_compiled_cost(cost, budget)

    if evaluation.status == "warn":
        warnings.warn(evaluation.summary(), stacklevel=1)
    if evaluation.status == "fail":
        pytest.fail(evaluation.summary())
