# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Numerical contracts for the standalone performance-review prototypes."""
import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import benchmark_core_acceleration as bench
from biomarl.envs.core import fields

_SPEC = importlib.util.spec_from_file_location(
    'core_acceleration_gae_oracle', Path(__file__).with_name('test_two_stream_rewards_and_gae.py'))
_ORACLE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ORACLE)


@pytest.mark.parametrize('name', [
    'test_life_safe_agent_gae_matches_explicit_life_keyed_oracle',
    'test_life_safe_agent_gae_slot_reuse_uses_environment_fallback',
    'test_life_safe_agent_gae_lambda_one_equals_realized_global_return',
    'test_life_safe_agent_gae_lambda_zero_selects_live_or_environment_value',
    'test_life_safe_agent_gae_no_death_reduces_to_ordinary_agent_gae',
])
def test_parallel_life_gae_existing_semantic_oracles(monkeypatch,name):
    monkeypatch.setattr(_ORACLE,'compute_life_safe_agent_gae',bench.life_gae_candidate())
    getattr(_ORACLE,name)()


@pytest.mark.parametrize('seed',range(5))
def test_parallel_life_gae_random_lifecycles(monkeypatch,seed):
    monkeypatch.setattr(_ORACLE,'compute_life_safe_agent_gae',bench.life_gae_candidate())
    _ORACLE.test_life_safe_agent_gae_matches_oracle_on_random_lifecycle_traces(seed)


def test_parallel_life_gae_stop_gradient():
    fn=bench.life_gae_candidate()
    inputs=_ORACLE._life_safe_inputs(lam=.5)
    def loss(v):
        out=fn(**(inputs|dict(global_agent_values=v)))
        return out[2].sum()+out[3].sum()
    grad=jax.grad(loss)(inputs['global_agent_values'])
    np.testing.assert_array_equal(grad,np.zeros(grad.shape))


@pytest.mark.parametrize('shape',[(2,1,7),(2,7,11),(2,32,64)])
@pytest.mark.parametrize('dt',[0.,.1,10.])
def test_neumann_semigroup_output_mass_and_gradient(shape,dt):
    rng=np.random.default_rng(42)
    f=jnp.asarray(rng.uniform(.1,2.,shape).astype('float32'))
    d=jnp.array([0.,3.]);decay=jnp.array([.1,0.])
    old=fields.spectral_neumann_coefficients_2d(shape,d,decay,dt)
    new=bench.neumann_propagators(shape,d,decay,dt)
    baseline=lambda x:fields.spectral_neumann_decay_2d_with_coefficients(x,old)
    candidate=lambda x:bench.neumann_apply(x,new)
    result=jax.jit(candidate)(f)
    np.testing.assert_allclose(result,jax.jit(baseline)(f),rtol=2e-5,atol=2e-5)
    np.testing.assert_allclose(result.sum((1,2)),f.sum((1,2))*jnp.exp(-dt*decay),rtol=2e-5,atol=2e-5)
    np.testing.assert_allclose(jax.grad(lambda x:jnp.square(candidate(x)).sum())(f),
                               jax.grad(lambda x:jnp.square(baseline(x)).sum())(f),rtol=3e-5,atol=3e-5)
    assert bool(jnp.all(result>=0))


@pytest.mark.parametrize('shape',[(2,7,11),(2,32,64)])
@pytest.mark.parametrize('dt',[0.,.1,10.])
def test_wrap_semigroup_preserves_periodic_operator_and_mass(shape,dt):
    rng=np.random.default_rng(21)
    f=jnp.asarray(rng.uniform(.1,2.,shape).astype('float32'))
    d=jnp.array([0.,3.]);decay=jnp.array([.1,0.])
    old=fields.spectral_wrap_kernel_2d(shape,d,decay,dt)
    new=bench.wrap_propagators(shape,d,decay,dt)
    baseline=lambda x:fields.spectral_wrap_decay_2d_with_kernel(x,old)
    candidate=lambda x:bench.separable_highest(x,new)
    result=jax.jit(candidate)(f)
    np.testing.assert_allclose(result,jax.jit(baseline)(f),rtol=2e-5,atol=2e-5)
    np.testing.assert_allclose(result.sum((1,2)),f.sum((1,2))*jnp.exp(-dt*decay),rtol=2e-5,atol=2e-5)
    np.testing.assert_allclose(jax.grad(lambda x:jnp.square(candidate(x)).sum())(f),
                               jax.grad(lambda x:jnp.square(baseline(x)).sum())(f),rtol=3e-5,atol=3e-5)
