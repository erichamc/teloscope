# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Weight-free controller for the Protuberance formation two-signal growing bud.

Each growing cell reads local concentrations and gradients and sets the
synthesis, degradation and release rates of its short-range signal. Actual
release, the cell cycle, diffusion and contact forces use the native dynamics.
"""
import jax
import jax.numpy as jnp

from policy import actions as original_actions, slope_gain


def occupancy(value, half, power):
    return value**power / (half**power + value**power)


def adjust(rate, drive):
    """Move a bounded rate toward zero or one by a fraction of available range."""
    drive = jnp.clip(drive, -1., 1.)
    return rate + drive * jnp.where(drive > 0., 1. - rate, rate)


def short_rates(obs):
    """Return growing-cell synthesis, intracellular decay and release per hour."""
    short, broad, short_slope, broad_slope, dot, _ = obs.T
    deficiency = 1. - occupancy(short, 3., 4)
    mature = occupancy(broad, 10., 4)
    open_side = 1. / (1. + (jnp.maximum(dot, 0.) / 9.)**2)
    broad_edge = occupancy(broad_slope, 1., 4)

    # A deficient cell in an established field with little directional evidence
    # of nearby tissue retains its stock. An aligned margin has a separate gate.
    withheld = mature * deficiency * open_side * (1. - broad_edge)
    p0 = 2. * jnp.minimum(.5, (.04 + .30 * open_side) * 12. / (8. + short))
    resting_production = p0 * (1. - .35 * withheld)
    resting_release = .5 * (1. - .96 * withheld) * (1. - .5 * deficiency * (1. - open_side))

    # A steep short gradient makes secretion sensitive to local concentration.
    # Positive reinforcement fades as the local neighborhood becomes replete.
    supplied = occupancy(short, 3., 3)
    relay = occupancy(short_slope, 2., 2) * (supplied - .5)
    relay = jnp.minimum(relay, 0.) + 2. * (1. - supplied) * jnp.maximum(relay, 0.)
    production = (resting_production / p0) * adjust(p0, relay)
    release = (resting_release / .5) * adjust(.5, relay)
    return jnp.column_stack((production, jnp.full_like(short, .5), release))


def source_actions(obs, key, cell_type):
    """Use the revised short source with the original recipient response."""
    commands = original_actions(obs, key, cell_type)
    if cell_type != "A":
        return commands
    return commands.at[:, jnp.array([4, 6, 8])].set(short_rates(obs))


def death_probability(obs):
    """Short signal present across a cell's radius supplies additional protection."""
    short, broad, short_slope, broad_slope, dot, _ = obs.T
    far_side = jnp.maximum(short - .25 * short_slope, 0.)
    protection = short + .5 * far_side * occupancy(far_side, 2., 2)
    stress = jnp.minimum(broad, 32.) - jnp.sqrt(10.) * broad_slope + slope_gain(broad) * dot
    return jax.nn.sigmoid((stress - 5. - 9.5 * protection) / (1. + .6 * short))


def actions(obs, key, cell_type):
    """Run both cell types through the native action interface."""
    commands = source_actions(obs, key, cell_type)
    if cell_type != "A":
        return commands
    _, death_key = jax.random.split(key)
    deaths = jax.random.bernoulli(death_key, death_probability(obs))
    return commands.at[:, 11].set(deaths)
