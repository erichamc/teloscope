# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A C-dependent threshold couples local A availability to wave timing."""
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    a, c, d = obs[:, 6], obs[:, 12], obs[:, 15]
    slope = .556*obs[:, 17] - .831*obs[:, 16]
    effective_a = a + 75*jnp.maximum(c-.84, 0.)
    level = (effective_a-5)/6.5
    a_source = sigmoid(6*(1.15*slope-level+.30))
    a_export = sigmoid(4*(.85*slope+level-.05))
    c_export = sigmoid(1.1*(4.7-a))
    d_export = sigmoid(2.5*(effective_a-6))
    zero = jnp.zeros_like(a)
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    return dict(
        surf_prod=surface, surf_decay=surface,
        sec_prod=jnp.stack((a_source, zero, .24*(.75+.5*c_export), .43+zero), axis=1),
        sec_decay=jnp.stack((.002+zero, zero, .2+zero, .08+zero), axis=1),
        sec_release=jnp.stack((a_export, zero, c_export, d_export), axis=1),
        field_endocytosis=jnp.stack((zero, zero, .008+zero, .04*sigmoid(2*(d-7.2))), axis=1),
    )
