# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rod formation and maintenance through neighborhood thinning and gradient geometry."""
import jax
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key):
    # Native rotation-invariant encoding of surface cues 1, 2 and ligands A–D.
    b, c, d = obs[:, 3], obs[:, 4], obs[:, 5]
    a_slope, c_slope = obs[:, 8], obs[:, 10]
    a_dot_b, a_dot_d = obs[:, 21], obs[:, 23]
    a_cross_b, b_cross_d = obs[:, 36], obs[:, 40]
    thinning = jax.nn.sigmoid((b - 8. * c - 3.) / 2.)

    support = jnp.maximum(3.8 * c, .425 * b)
    stress = d - support - 4.8 - .35 * a_slope + .22 * a_cross_b - 1.6 * b_cross_d
    death = thinning * (.38 * jax.nn.sigmoid(2. * stress))
    growth = a_dot_d - 2. - .5 * (b - 22.) - .4 * b_cross_d
    division = .005 + .975 * jax.nn.sigmoid((growth + .22 * (a_dot_b - 20.)) / 2.)

    # Where B persists after C falls, relative gradient direction also biases ligand supply.
    turn = jnp.tanh((a_cross_b - 2. * b_cross_d) / 12.)
    local_supply = jnp.stack((
        .48 + .07 * turn + .07 * jnp.tanh((c_slope - 1.) / .65),
        .44 - .0525 * turn,
        .48 - .035 * turn,
        .49 + .05 * turn + .055 * jnp.tanh((c - 2.6) / 1.1) - .04 * jnp.tanh((d - 12.) / 3.),
    ), axis=-1)
    baseline = jnp.asarray((.54, .42, .5, .47), dtype=obs.dtype)
    production = baseline + thinning[:, None] * (local_supply - baseline)
    induction = jax.nn.sigmoid(2. * (b - 2.3))
    basal_fraction = jnp.asarray((.035, .20, .04, .10), dtype=obs.dtype)
    production *= basal_fraction + induction[:, None] * (1. - basal_fraction)

    def rates(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(b), len(values)))

    divide_key, die_key = jax.random.split(key)
    return dict(surf_prod=rates((0., 0.)), surf_decay=rates((1., 1.)),
                sec_prod=production, sec_decay=rates((.5,) * 4), sec_release=rates((.5,) * 4),
                p_birth=jax.random.bernoulli(divide_key, division)[:, None],
                p_die=jax.random.bernoulli(die_key, death)[:, None])
