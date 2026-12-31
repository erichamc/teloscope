# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from teloscope_scale_dependent_gradient.rewards import GradientParams, components


def synthetic(length=4., profile='ideal', capacity=8):
    x = (jnp.arange(64) + .5) * 10 / 64
    field = jnp.broadcast_to(1 - (x - .5) / length, (64, 64))
    # Affine extension outside the scored interval isolates interpolation accuracy.
    if profile == 'uniform': field = jnp.full_like(field, .5)
    if profile == 'zero': field = jnp.zeros_like(field)
    if profile == 'reverse': field = 1 - field
    if profile == 'wrong_length': field = jnp.broadcast_to(1 - (x - .5) / 2., (64, 64))
    if profile == 'transverse': field = field + .3 * jnp.sin(jnp.arange(64)[:, None] * 2 * jnp.pi / 64)
    if profile == 'curved': field = field**2
    pos = jnp.zeros((capacity, 2)).at[0].set(jnp.array([5., .5 + length]))
    return {'fields': field[None], 'field_names': ('secA',), 'world_size': (10., 10.),
            'pos': {'S': jnp.array([[5., .5]]), 'A': pos},
            'alive': {'S': jnp.array([True]), 'A': jnp.arange(capacity) == 0}}


@pytest.mark.parametrize('length', [.85, 2., 4., 8.])
def test_affine_profile_is_exact_at_every_tissue_length(length):
    state = synthetic(length)
    dynamic = {k: v for k, v in state.items() if k not in ('field_names', 'world_size')}
    result = jax.jit(lambda s: components(GradientParams(), {
        **s, 'field_names': ('secA',), 'world_size': (10., 10.)}))(dynamic)
    assert float(result['score']) == pytest.approx(1., abs=1e-6)
    assert float(result['sheet_length']) == pytest.approx(length, abs=1e-6)
    assert float(result['source_mean']) == pytest.approx(1., abs=1e-6)
    assert float(result['edge_mean']) == pytest.approx(0., abs=1e-6)


@pytest.mark.parametrize('profile', ['uniform', 'zero', 'reverse', 'wrong_length', 'transverse', 'curved'])
def test_bad_profiles_lose_to_ideal(profile):
    assert float(components(GradientParams(), synthetic(profile=profile))['score']) < .9


def test_dead_slots_padding_and_transverse_reflection_do_not_change_reward():
    s = synthetic(profile='transverse')
    score = components(GradientParams(), s)['score']
    s['pos']['A'] = s['pos']['A'].at[1:, 1].set(jnp.nan)
    s['fields'] = s['fields'][:, ::-1, :]
    assert float(components(GradientParams(), s)['score']) == pytest.approx(float(score))
    assert float(components(GradientParams(), synthetic(capacity=90))['score']) == 1.


@pytest.mark.parametrize('case', ['no_a', 'no_s', 'zero_length'])
def test_degenerate_tissue_is_finite_and_zero(case):
    s = synthetic(length=0. if case == 'zero_length' else 4.)
    s['fields'] = jnp.zeros((1, 64, 64))
    if case == 'no_a': s['alive']['A'] = jnp.zeros_like(s['alive']['A'])
    if case == 'no_s': s['alive']['S'] = jnp.zeros_like(s['alive']['S'])
    result = components(GradientParams(), s)
    assert float(result['score']) == 0.
    assert all(np.isfinite(float(v)) for v in result.values())


def test_batched_jit_and_quadrature_convergence():
    states = [synthetic(length=x, profile='curved') for x in (1., 3., 7.)]
    batched = jax.tree_util.tree_map(lambda *x: jnp.stack(x),
        *[{k: v for k, v in s.items() if k not in ('field_names', 'world_size')} for s in states])
    fn = lambda s: components(GradientParams(), {**s, 'field_names': ('secA',), 'world_size': (10., 10.)})['score']
    result = jax.jit(jax.vmap(fn))(batched)
    assert np.all(np.isfinite(np.asarray(result)))
    for state in states:
        base = components(GradientParams(), state)['score']
        finer = components(replace(GradientParams(), longitudinal_samples=128), state)['score']
        assert abs(float(base - finer)) < .01
