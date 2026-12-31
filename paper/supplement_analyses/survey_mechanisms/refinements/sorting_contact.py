# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Contact weakens attraction to the preferred recruitant in partner sorting."""
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key, *, contact_scale=3., free_gain=1.5, shared_repulsion=.25):
    # The simulator stores positions and velocity as (y,x); gradient observations are (x,y).
    a_cell = cell_type == "A"
    own = 16 if a_cell else 19
    recruitant = obs[:, own-1:own]
    preferred_gradient = obs[:, [own+1, own]]
    short_gradient = obs[:, [11, 10]]
    contact = obs[:, [0, 1, 6]].mean(axis=1, keepdims=True)
    gain = free_gain / (1 + contact/contact_scale)
    direction = gain*preferred_gradient - shared_repulsion*short_gradient
    if a_cell:
        direction = direction - .4*obs[:, [20, 19]]
    sensitivity = 1 / (1 + (recruitant/(3. if a_cell else 8.))**1.4)
    heading = jnp.array([.64, -.4]) * (1. if a_cell else -.75)
    # Basal motion and chemotaxis share the local recruitant-dependent gain.
    velocity = (5/24)*jnp.tanh(sensitivity*(2*direction + heading))
    def rates(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(obs),len(values)))
    production = rates((.25,0.,0.,0.)).at[:, 2 if a_cell else 3].set(1.)
    return dict(vel=velocity, surf_prod=rates((1,1,1)), surf_decay=rates((1,1,1)),
                sec_prod=production, sec_decay=rates((.2,.2,.2,.2)), sec_release=rates((.5,.5,.5,.5)))
