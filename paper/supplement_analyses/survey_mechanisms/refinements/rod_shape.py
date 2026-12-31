# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Autonomous rod growth from selective erosion of exposed neighborhoods."""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    # Native SO(2) ordering: two surface signals, then secreted ligands A through D.
    contact, imbalance = obs[:, 0], obs[:, 6]
    b, c, d = obs[:, 3], obs[:, 4], obs[:, 5]
    contact_dot_d, a_dot_b = obs[:, 16], obs[:, 21]
    turn = obs[:, 36] - 2. * obs[:, 40]  # (A × B) − 2(B × D)
    local_slope = obs[:, 9] - 7. * obs[:, 11] + 5.
    thinning = sigmoid((b - 8. * c - 3.) / 2.)

    # A relatively steep B field protects a growing region and favors replacement.
    division = .005 + .975 * sigmoid((.35 * a_dot_b + 1.1 * local_slope - 2.) / 2.)
    division *= .13 + .87 * thinning

    # Slow ligands persist after C falls. Balanced contacts protect a supported link.
    no_contact = contact < 1.e-5
    exposure = jnp.where(no_contact, 1., imbalance)
    death = .65 * thinning * sigmoid((.32 * turn - .75 * local_slope) / .8)
    death *= sigmoid((d - 3.8 * c - 2.) / .75)
    death *= .05 + .95 * sigmoid((exposure - .5) / .13)
    death = jnp.minimum(1., death + .22 * no_contact * thinning)
    death *= sigmoid((d - 10.5) / 1.5)

    # Relative gradient direction shifts source activity between A and B/C.
    # D production responds to the direction of neighbors relative to rising D.
    bias = jnp.tanh(turn / 10.)
    production = jnp.stack((.54 + .15*bias, .43 - .15*bias, .50 - .09*bias,
                            .49 + .09*jnp.tanh(contact_dot_d - .5)), axis=-1)
    basal = jnp.asarray((.035, .20, .04, .10), dtype=obs.dtype)
    production *= basal + sigmoid(2. * (b - 2.3))[:, None] * (1. - basal)

    def rates(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(b), len(values)))

    divide_key, die_key = jax.random.split(key)
    return dict(surf_prod=rates((.5, 0.)), surf_decay=rates((.5, 1.)),
                sec_prod=production, sec_decay=rates((.5,) * 4), sec_release=rates((.5,) * 4),
                p_birth=jax.random.bernoulli(divide_key, division)[:, None],
                p_die=jax.random.bernoulli(die_key, death)[:, None])
