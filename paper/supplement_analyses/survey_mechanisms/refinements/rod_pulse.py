# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Autonomous rod growth from delayed, spatially selective death and local regrowth."""
import jax
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key):
    # The registered SO(2) encoder orders the six vectors as surface 1, surface 2, A, B, C, D.
    b, c, d = obs[:, 3], obs[:, 4], obs[:, 5]
    a_slope, a_dot_d = obs[:, 8], obs[:, 23]
    a_cross_b, b_cross_d = obs[:, 36], obs[:, 40]

    support = jnp.maximum(3.3 * c, .235 * b)
    stress = d - support - 7. - .4 * a_slope
    turn = b_cross_d - .3 * a_cross_b
    death = .65 * jax.nn.sigmoid(2. * stress) * jax.nn.sigmoid(-1.5 * turn)

    growth = a_dot_d - 2. - .5 * (b - 22.) - .4 * b_cross_d
    division = .01 + .97 * jax.nn.sigmoid(growth / 2.)
    divide_key, die_key = jax.random.split(key)

    def rates(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(b), len(values)))

    return dict(surf_prod=rates((0., 0.)), surf_decay=rates((1., 1.)),
                sec_prod=rates((.54, .42, .5, .5)), sec_decay=rates((.5,) * 4),
                sec_release=rates((.5,) * 4),
                p_birth=jax.random.bernoulli(divide_key, division)[:, None],
                p_die=jax.random.bernoulli(die_key, death)[:, None])
