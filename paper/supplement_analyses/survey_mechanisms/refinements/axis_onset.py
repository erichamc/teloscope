# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Axis recruitment during D accumulation, followed by mature pole maintenance."""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key, *, boost_response=True, boost_source=True):
    contact_a, contact_b, a, _, c, d = obs.T
    source_key, marker_key = jax.random.split(key)
    contact = (contact_a - contact_b) / jnp.maximum(contact_a + contact_b, 1.e-6)
    # Recruitment is strongest at intermediate D. The same gain increases
    # sensitivity to a local imbalance and the available source range.
    recruitment = (d**3 / (1.1**3 + d**3)) / (1 + (d/4.)**4)
    gain = 1 + 1.4*recruitment
    response_gain = gain if boost_response else 1.
    source_gain = gain if boost_source else 1.
    drive = response_gain*(a - 1.9*c + 2.52*contact)
    noise = (.28 + jnp.exp(-d)) * jax.random.normal(source_key, a.shape)
    active = sigmoid(.8*drive + noise)
    initial_marker = sigmoid(2*jax.random.normal(marker_key, a.shape))
    marker = jnp.where(contact_a + contact_b > 0, active, initial_marker)
    # A young sheet can seed D before appreciable A accumulates. Later,
    # positive feedback from D itself maintains competence to polarize.
    competence = sigmoid(10*(d-.50))
    d_source = .001 + .48*sigmoid(6*(.55-a)) + .35*competence
    # A first packet can be amplified while local A is scarce. After A builds
    # up, continued contrast requires the D-supported source state.
    responsive = competence + (1-competence)*jnp.exp(-a/.4)
    source = .14 + (.02 + .36*source_gain*active - .14)*(.25 + .75*responsive)
    soluble = jnp.stack((source, jnp.zeros_like(a), source, d_source), axis=1)
    surface = jnp.stack((marker, 1-marker), axis=1)
    return dict(surf_prod=surface, surf_decay=jnp.ones_like(surface),
                sec_prod=soluble, sec_decay=jnp.zeros_like(soluble).at[:,3].set(1.), sec_release=jnp.ones_like(soluble))
