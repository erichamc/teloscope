# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A cue-written chemical ridge with intermittent uptake of flank reporters."""
import jax
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key):
    b, slope, cue = obs[:, 9], obs[:, 10], obs[:, 15]
    cued = cue > .1
    written = jnp.where(cue > 2/3, 0, jnp.where(cue > 8/15, 1, 2))
    c = jnp.maximum(obs[:, 12], 0.)
    h = jnp.maximum(obs[:, 0] + obs[:, 3], 0.)
    contact = h / (.45 + h)
    right = c - .05 * slope + .4 * (1. - contact) > .14
    recalled = jnp.where(b >= 12., 1, jnp.where(right, 2, 0))
    zone = jnp.where(cued, written, recalled)
    selected = jax.nn.one_hot(zone, 3)
    production = selected * jnp.array([.9, .825, .9])
    decay = 1. - .9 * selected
    release = selected

    left = ~cued & (zone == 0)
    production = production.at[:, 0].set(jnp.where(left, .72 + .24*contact, production[:, 0]))
    decay = decay.at[:, 0].set(jnp.where(left, .23 - .13*contact, decay[:, 0]))
    release = release.at[:, 0].set(jnp.where(left, .80 + .20*contact, release[:, 0]))
    b_sink = jnp.where(zone == 1, .009, jnp.where(left, .09 + .58*contact, .5))

    # Each cell can leave some newly exported material outside during low-uptake hours.
    noise = jax.random.normal(key, (len(obs), 2))
    c_bias = -2.2 + 1.6 * c / (.2 + c)
    bias = jnp.column_stack((-.55 * selected[:, 0], c_bias))
    reporter_sink = jax.nn.sigmoid(bias + 1.85 * noise)
    return dict(surf_prod=jnp.broadcast_to(jnp.array([.48, .47]), (len(obs), 2)),
                surf_decay=jnp.broadcast_to(jnp.array([.44, .49]), (len(obs), 2)),
                sec_prod=production, sec_decay=decay, sec_release=release,
                field_endocytosis=jnp.column_stack((reporter_sink[:, 0], b_sink, reporter_sink[:, 1])))
