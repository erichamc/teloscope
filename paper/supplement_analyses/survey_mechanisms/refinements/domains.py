# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cue-selected extracellular identities maintained by local marker feedback."""
import jax
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key):
    fields = obs[:, [6, 9, 12]]
    cue = obs[:, 15]
    instructed = jnp.where(cue > 2/3, 0, jnp.where(cue > 8/15, 1, 2))
    # A rising C field identifies the middle as the inner edge of the C band.
    permitted = fields.at[:, 1].set(jnp.where(obs[:, 13] > .025, fields[:, 1], -1.))
    recalled = jnp.argmax(permitted, axis=1)
    # A released by neighbors can recruit a C cell. A resolved C gradient
    # protects the C program; a flat slope alone never recruits a cell.
    a, c = fields[:, 0], fields[:, 2]
    opposition = 0.1 * c + 4.0 * jnp.abs(obs[:, 13])
    probability = (1.0 / 6.0) * a / jnp.maximum(a + opposition, 1e-8)
    recruit = jax.random.uniform(key, a.shape) < probability
    recalled = jnp.where((recalled == 2) & recruit, 0, recalled)
    identity = jax.nn.one_hot(jnp.where(cue > .1, instructed, recalled), 3)
    # Concentrations and the target are in native field units.
    synthesis = identity * jnp.clip(jnp.array([.22, .22, .48]) * (1.12 - fields), 0., 1.)
    return dict(sec_prod=synthesis, sec_decay=1.-identity, sec_release=identity,
                field_endocytosis=.65*(1.-identity),
                surf_prod=jnp.full((len(obs),2), .5), surf_decay=jnp.full((len(obs),2), .5))
