# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Traveling waves: the rule of aligned_traveling_waves.py with a graded D export. Tested and not adopted.

D export is 0.6 sigmoid(A - 7) in place of the switch sigmoid(2.5 (A - 6)). The ceiling 0.6 and the midpoint 7
are read from the neural response to sensed A at zero D slope (0.07 at A = 4, 0.32 at A = 7, 0.6 at saturation).
The neural steepness is 0.7 to 0.8 per A unit. With 0.8 the wave of the rule has the neural period and wavelength
(11.8 h and 4.9 units on development world 79301, neural 12.0 h and 5.0) but stops when sensed A is hidden from
A export, where the neural wave persists, so 1 was used. Results and the reasons for not adopting this rule are
in refinements/aligned_traveling_waves.md. This file is not registered.
"""
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    a, d = obs[:, 6], obs[:, 15]
    slope = .556*obs[:, 17] - .831*obs[:, 16]
    level = (a-5)/6.5
    a_source = sigmoid(6*(1.15*slope-level+.30))
    a_export = sigmoid(4*(.85*slope+level-.05))
    d_export = .6*sigmoid(a-7)
    zero = jnp.zeros_like(a)
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    return dict(
        surf_prod=surface, surf_decay=surface,
        sec_prod=jnp.stack((a_source, zero, zero, .43+zero), axis=1),
        sec_decay=jnp.stack((.002+zero, zero, zero, .08+zero), axis=1),
        sec_release=jnp.stack((a_export, zero, zero, d_export), axis=1),
        field_endocytosis=jnp.stack((zero, zero, zero, .04*sigmoid(2*(d-7.2))), axis=1),
    )
