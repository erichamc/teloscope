# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import importlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biomarl.agents.policies import biopolicy as policy_defs
from biomarl.agents.policies import blocks as policy_blocks
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.envs.adapter.marl_env import BioMAREnv, _mutation_value_bounds
from biomarl.envs.core.biochem_update import (
    update_secreted_internal,
    update_surface,
)
from biomarl.envs.core.contacts import reduce_neighbors
from biomarl.train.mappo import (
    MAPPOConfig,
    ValueNormState,
    _resolve_policy_precision,
    _value_norm_running_stats,
    _value_norm_update,
    generic_policy_params_for_training,
)

from ._config_utils import load_experiment_cfg


def test_small_biochemical_steps_promote_and_remain_nonzero_in_fp32():
    conc = jnp.zeros((1, 1), dtype=jnp.float16)
    prod = jnp.full((1, 1), 1e-3, dtype=jnp.float16)
    decay = jnp.full((1, 1), 0.1, dtype=jnp.float16)

    next_surface = update_surface(conc, prod, decay, 1e-3)

    assert next_surface.dtype == jnp.float32
    assert float(next_surface[0, 0]) > 0.0
    assert float(next_surface[0, 0]) == pytest.approx(1e-6, rel=2e-3)


def test_small_integrated_release_matches_float64_reference():
    conc = jnp.asarray([[2e-4]], dtype=jnp.float16)
    prod = jnp.asarray([[1e-3]], dtype=jnp.float16)
    decay = jnp.asarray([[0.1]], dtype=jnp.float16)
    release = jnp.asarray([[2e-3]], dtype=jnp.float16)
    dt = 1e-3

    next_conc, released = update_secreted_internal(
        conc,
        prod,
        decay,
        release,
        dt,
    )

    conc64 = np.asarray(conc, dtype=np.float64)
    prod64 = np.asarray(prod, dtype=np.float64)
    decay64 = np.asarray(decay, dtype=np.float64)
    release64 = np.asarray(release, dtype=np.float64)
    total_decay = np.maximum(decay64 + release64, 1e-2)
    one_minus = -np.expm1(-total_decay * dt)
    steady = prod64 / total_decay
    expected_next = conc64 * np.exp(-total_decay * dt) + steady * one_minus
    expected_release = release64 * (
        conc64 * one_minus / total_decay
        + steady * (dt - one_minus / total_decay)
    )

    assert next_conc.dtype == jnp.float32
    assert released.dtype == jnp.float32
    assert float(released[0, 0]) > 0.0
    np.testing.assert_allclose(
        np.asarray(next_conc),
        expected_next,
        rtol=2e-5,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(released),
        expected_release,
        rtol=2e-4,
        atol=1e-14,
    )


def test_zero_duration_biochemical_step_is_finite_and_has_no_release():
    conc = jnp.asarray([[0.25]], dtype=jnp.float16)
    prod = jnp.asarray([[0.1]], dtype=jnp.float16)
    decay = jnp.asarray([[0.2]], dtype=jnp.float16)
    release = jnp.asarray([[0.3]], dtype=jnp.float16)

    next_conc, released = update_secreted_internal(
        conc,
        prod,
        decay,
        release,
        0.0,
    )

    np.testing.assert_array_equal(np.asarray(next_conc), np.asarray(conc, dtype=np.float32))
    np.testing.assert_array_equal(
        np.asarray(released),
        np.zeros_like(np.asarray(released)),
    )


def test_empty_contact_reducers_return_finite_neutral_values():
    values = jnp.asarray([[2.0], [3.0]], dtype=jnp.float32)
    idx = jnp.zeros((2, 2), dtype=jnp.int32)
    mask = jnp.zeros((2, 2), dtype=jnp.bool_)

    for reducer in ("mean", "sum", "count", "max", "quantile"):
        reduced = reduce_neighbors(values, idx, mask, reducer=reducer)
        assert reduced.dtype == jnp.float32
        np.testing.assert_array_equal(
            np.asarray(reduced),
            np.zeros((2, 1), dtype=np.float32),
        )


def test_contact_quantile_uses_each_rows_live_neighbor_count():
    values = jnp.asarray([[1.0], [3.0], [9.0]], dtype=jnp.float32)
    idx = jnp.asarray([[0, 1, 2], [0, 1, 2]], dtype=jnp.int32)
    mask = jnp.asarray([[True, True, False], [True, True, True]])

    median = reduce_neighbors(
        values,
        idx,
        mask,
        reducer="quantile",
        quantile=0.5,
    )

    np.testing.assert_array_equal(
        np.asarray(median[:, 0]),
        np.asarray([1.0, 3.0], dtype=np.float32),
    )


def test_mutation_bounds_ignore_dead_rows_without_inf_arithmetic():
    values = jnp.asarray([[0.2], [0.4], [0.8], [100.0]], dtype=jnp.float32)
    alive = jnp.asarray([True, True, True, False])

    vmin, vmax = _mutation_value_bounds(
        values,
        jnp.asarray([0], dtype=jnp.int32),
        alive,
        nonneg=False,
    )

    np.testing.assert_allclose(np.asarray(vmin), np.asarray([0.2], dtype=np.float32))
    np.testing.assert_allclose(np.asarray(vmax), np.asarray([0.8], dtype=np.float32))


def test_environment_retains_biochemistry_and_population_reductions_in_fp32():
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    for type_cfg in exp_cfg.types.values():
        type_cfg.max_agents = 4
        type_cfg.min_initial = 4
        type_cfg.max_initial = 4
        type_cfg.init_count = None
    env = BioMAREnv(exp_cfg)
    _, state = env.reset(jax.random.PRNGKey(5))

    for pop in state.pops.values():
        assert pop.biochem.surf.dtype == jnp.float32
        assert pop.biochem.sec.dtype == jnp.float32
        assert pop.biochem.rec.dtype == jnp.float32
        assert pop.biochem.rec_act.dtype == jnp.float32
        assert pop.biochem.tf.dtype == jnp.float32

    pop_a = state.pops["A"]
    surf = pop_a.biochem.surf.at[:, 0].set(
        jnp.asarray([100.0, 200.0, 300.0, 400.0], dtype=jnp.float32)
    )
    pop_a = pop_a.replace(biochem=pop_a.biochem.replace(surf=surf))
    state = state.replace(pops={**state.pops, "A": pop_a})

    population = env.population_pack(state)
    layout = env.population_feature_layout("A")

    assert population.dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(population[layout.mean_slice("surf")]),
        np.asarray([250.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(population[layout.var_slice("surf")]),
        np.asarray([12_500.0], dtype=np.float32),
    )


def test_explicit_diffusion_warns_above_dimension_specific_cfl_limit():
    exp_cfg = load_experiment_cfg("quorum.yaml")
    exp_cfg.world.size = [4.0, 4.0]
    exp_cfg.world.grid = [4, 4]
    exp_cfg.world.fields["secA"].diffusion = 1.0
    for type_cfg in exp_cfg.types.values():
        type_cfg.max_agents = 1
        type_cfg.min_initial = 1
        type_cfg.max_initial = 1

    with pytest.warns(RuntimeWarning, match="CFL stability limit"):
        BioMAREnv(exp_cfg)


@pytest.mark.parametrize("compute_dtype", ("fp32", "bf16", "fp16"))
def test_generic_policy_distribution_outputs_and_parameters_stay_fp32(
    compute_dtype,
):
    policy = GenericPolicy(
        dims={"surf_prod": 1, "p_birth": 1, "vel": 1},
        tf_dim=1,
        rec_dim=0,
        move_dim=1,
        policy_hidden=(4,),
        value_hidden=(4,),
        compute_dtype=compute_dtype,
        dot_precision="highest",
    )
    obs = jnp.asarray([[0.2, -0.4], [0.7, 0.1]], dtype=jnp.float32)
    tf = jnp.asarray([[0.3], [0.8]], dtype=jnp.float32)
    rec = jnp.zeros((2, 0), dtype=jnp.float32)
    key_init, key_sample = jax.random.split(jax.random.PRNGKey(7))
    variables = policy.init(key_init, obs, tf, rec, rng=key_sample)

    actions, values, aux = policy.apply(
        variables,
        obs,
        tf,
        rec,
        rng=key_sample,
    )

    assert all(
        leaf.dtype == jnp.float32
        for leaf in jax.tree_util.tree_leaves(variables["params"])
    )
    assert variables["params"]["rates_logstd"].dtype == jnp.float32
    assert variables["params"]["move_logstd"].dtype == jnp.float32
    assert actions.dtype == jnp.float32
    assert values.dtype == jnp.float32
    assert aux["logp"].dtype == jnp.float32
    assert aux["entropy"].dtype == jnp.float32
    assert np.all(np.isfinite(np.asarray(actions)))
    assert np.all(np.isfinite(np.asarray(aux["logp"])))
    assert np.all(np.isfinite(np.asarray(aux["entropy"])))


def test_precision_resolution_is_explicit_and_legacy_mapping_is_unambiguous():
    default = _resolve_policy_precision(MAPPOConfig())
    assert default[0] == "fp32"
    assert default[2] == "highest"

    with pytest.warns(DeprecationWarning):
        legacy_fp16 = _resolve_policy_precision(MAPPOConfig(use_bfloat16=False))
    assert legacy_fp16[0] == "fp16"

    with pytest.warns(DeprecationWarning):
        legacy_bf16 = _resolve_policy_precision(MAPPOConfig(use_bfloat16=True))
    assert legacy_bf16[0] == "bf16"

    with pytest.raises(ValueError, match="Conflicting policy precision"):
        _resolve_policy_precision(
            MAPPOConfig(
                policy_compute_dtype="fp32",
                use_bfloat16=False,
            )
        )


def test_artifact_policy_reconstruction_uses_effective_training_precision():
    resolved = generic_policy_params_for_training(
        MAPPOConfig(
            policy_compute_dtype="bf16",
            policy_dot_precision="high",
        ),
        {
            "policy_hidden": (8,),
            "compute_dtype": "fp32",
            "dot_precision": "highest",
        },
    )

    assert resolved["policy_hidden"] == (8,)
    assert resolved["compute_dtype"] == "bf16"
    assert resolved["dot_precision"] == "high"


def test_symbolic_import_does_not_mutate_policy_dtype_globals():
    blocks_dtype = policy_blocks.POLICY_DTYPE
    policy_dtype = policy_defs.POLICY_DTYPE

    import biomarl.analysis.symbolic as symbolic

    importlib.reload(symbolic)
    assert policy_blocks.POLICY_DTYPE is blocks_dtype
    assert policy_defs.POLICY_DTYPE is policy_dtype


def test_centered_value_normalization_preserves_variance_at_large_offset():
    state = ValueNormState.create(algorithm="centered")
    values = jnp.asarray([999_999.0, 1_000_001.0], dtype=jnp.float32)
    updated = _value_norm_update(
        state,
        values,
        jnp.ones_like(values),
        beta=0.0,
        per_element_update=False,
    )

    mean, variance = _value_norm_running_stats(
        updated,
        epsilon=1e-5,
        min_variance=0.0,
    )

    assert float(mean) == pytest.approx(1_000_000.0)
    assert float(variance) == pytest.approx(1.0)
