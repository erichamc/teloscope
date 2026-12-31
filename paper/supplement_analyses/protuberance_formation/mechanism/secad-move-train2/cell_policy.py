# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Executable two-signal bud policy. There are no weights or global tissue inputs.

Each row of obs is (short level, broad level, short slope, broad slope,
gradient dot product, signed gradient cross product). One native step is one hour.
The native environment applies contact mechanics, store kinetics, diffusion,
death, and cell-cycle/space limits on division.
"""
import jax
import jax.numpy as jnp


def hill(value, half, power):
    return value**power / (half**power + value**power)


def alignment(dot):
    return 1. / (1. + (jnp.maximum(dot, 0.) / 9.)**2)


def adjust_rate(rate, drive):
    drive = jnp.clip(drive, -1., 1.)
    return rate + drive * jnp.where(drive > 0., 1. - rate, rate)


def short_rates(obs):
    """Synthesis, intracellular decay and export coefficient of the short signal."""
    short, broad, short_slope, broad_slope, dot, _ = obs.T

    # A broad slope of given size conveys less relative contrast at high background.
    confidence = hill(jnp.sqrt(10.) * broad_slope, jnp.maximum(broad, 1.) * (1./3.), 4)
    effective_slope = broad_slope * confidence
    available = alignment(dot * confidence)
    deficiency = 1. - hill(short, 3., 4)
    mature = hill(broad, 10., 4)
    withheld = mature * deficiency * available * (1. - hill(effective_slope, 1., 4))

    # At a steep short gradient, modest changes in local supply alter relaying.
    supplied = hill(short, 3., 3)
    relay = hill(short_slope, 2., 2) * (supplied - .5)
    relay = jnp.minimum(relay, 0.) + 2. * (1. - supplied) * jnp.maximum(relay, 0.)

    baseline = 2. * jnp.minimum(.5, (.04 + .30 * available) * 12. / (8. + short))
    resting_production = baseline * (1. - .35 * withheld)
    regulated_release = .5 * (1. - .96 * withheld) * (1. - .5 * deficiency * (1. - available))
    production = (resting_production / baseline) * adjust_rate(baseline, relay)
    regulated_release = (regulated_release / .5) * adjust_rate(.5, relay)
    release = .75 * regulated_release + .25 * .5
    return jnp.column_stack((production, jnp.full_like(short, .5), release))


def death_probability(obs):
    """Hourly probability of death given broad exposure and short-range protection."""
    short, broad, short_slope, broad_slope, dot, _ = obs.T
    far_side = jnp.maximum(short - .25 * short_slope, 0.)
    support = short + .5 * far_side * hill(far_side, 2., 2)
    alignment_gain = 32. * hill(broad, 10., 4) / (5. + broad)
    stress = jnp.minimum(broad, 32.) - jnp.sqrt(10.) * broad_slope + alignment_gain * dot
    return jax.nn.sigmoid((stress - 5. - 9.5 * support) / (1. + .6 * short))


def movement(obs):
    """Steer up the short field and down the broad field in the native sensory frame."""
    _, _, short_slope, broad_slope, dot, cross = obs.T
    length = jnp.maximum(jnp.maximum(short_slope, broad_slope), 1.e-8)
    parallel = jnp.where(short_slope >= broad_slope, short_slope - dot/length, dot/length - broad_slope)
    transverse = -cross / length
    gain = .09 / jnp.maximum(1.5, jnp.hypot(parallel, transverse))
    return gain * parallel, gain * transverse


def actions(obs, key, cell_type):
    """Native ordered action vector for each living or padded cell slot."""
    if cell_type == "Base":
        return jnp.broadcast_to(jnp.array([1., 1., .36, .72, .5, .5, .5, .5]), (len(obs), 8))
    if cell_type != "A":
        raise ValueError(f"Unknown cell type {cell_type}")
    production, decay, release = short_rates(obs).T
    broad_output = .28 + .30 * alignment(obs[:,4])
    birth_key, death_key = jax.random.split(key)
    divide = jax.random.bernoulli(birth_key, .8, (len(obs),))
    die = jax.random.bernoulli(death_key, death_probability(obs))
    parallel, transverse = movement(obs)
    unit = jnp.ones_like(production)
    return jnp.column_stack((
        unit, unit, unit, unit, production, broad_output/.75,
        decay, .25*unit, release, .75*unit, divide, die, parallel, transverse,
    ))
