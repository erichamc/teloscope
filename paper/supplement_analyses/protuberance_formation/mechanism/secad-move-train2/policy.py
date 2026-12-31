# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Weight-free Protuberance formation controller for secA/secD signaling and contact motility."""
import jax
import jax.numpy as jnp


def slope_gain(d):
    """Response to relative secD slope after an extracellular field has formed."""
    occupancy = d**4 / (10.**4 + d**4)
    return 32. * occupancy / (5. + d)


def death_probability(obs):
    """Hourly loss hazard combining broad-field exposure and local support."""
    a, d, _, grad_d, dot, _ = obs.T
    broad = jnp.minimum(d, 32.) - jnp.sqrt(10.) * grad_d
    burden = broad + slope_gain(d) * dot
    return jax.nn.sigmoid((burden - 5. - 9.5*a) / (1. + .6*a))


def actions(obs, key, cell_type):
    """Return native action rows for a population, using one PRNG key per hour."""
    if cell_type == "Base":
        # One-hour store relaxation. Half of synthesis becomes steady efflux.
        rates = jnp.array([1., 1., .36, .72, .5, .5, .5, .5])
        return jnp.broadcast_to(rates, (len(obs), 8))
    if cell_type != "A":
        raise ValueError(f"Unknown cell type {cell_type}")

    a, _, ga, gd, dot, cross = obs.T
    length = jnp.maximum(jnp.maximum(ga, gd), 1e-8)
    # Components of grad(secA) - grad(secD) in the stronger gradient's frame.
    parallel = jnp.where(ga >= gd, ga - dot/length, dot/length - gd)
    transverse = -cross / length
    speed = .09 / jnp.maximum(1.5, jnp.hypot(parallel, transverse))

    core = 1. / (1. + (jnp.maximum(dot, 0.) / 9.)**2)
    # Local secA suppresses further production at fixed field geometry.
    flux_a = jnp.minimum(.5, (.04 + .30*core)*12./(8. + a))
    flux_d = .28 + .30*core
    birth_key, death_key = jax.random.split(key)
    divide = jax.random.bernoulli(birth_key, .8, (len(obs),))
    die = jax.random.bernoulli(death_key, death_probability(obs))
    unit = jnp.ones_like(ga)
    return jnp.column_stack((
        unit, unit, unit, unit, 2.*flux_a, flux_d/.75,
        .5*unit, .25*unit, .5*unit, .75*unit, divide, die,
        speed*parallel, speed*transverse,
    ))
