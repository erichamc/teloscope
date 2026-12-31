# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Symbolic Protuberance formation policy for a moving, renewing multicellular bud.

The six inputs are extracellular short and broad concentrations, the magnitudes
of their gradients, and the dot and signed cross products of the gradients.
All adjustments are per cell. Intracellular stores, contact mechanics and the
cell cycle advance in the native simulator. No learned parameters are loaded.
"""
import jax.numpy as jnp

from policy import actions as published_actions


def occupancy(level, half, exponent=2):
    return level**exponent / (level**exponent + half**exponent)


def bounded_adjustment(resting, drive):
    drive = jnp.clip(drive, -1., 1.)
    room = jnp.where(drive > 0., 1. - resting, resting)
    return resting + drive * room


def short_rates(obs):
    """Return synthesis, intracellular degradation and release for each local cell."""
    a, _, grad_a, grad_d, dot, cross = obs.T
    supplied = occupancy(a, 3., 3)
    short = occupancy(grad_a, 2.)
    broad = occupancy(grad_d, 3.)

    # The long field defines the local axis. A weak broad profile gives an
    # uncertain direction and a correspondingly weaker inhibition of synthesis.
    length = jnp.maximum(grad_d, 1.e-6)
    positive_axial = jnp.maximum(dot, 0.) / jnp.sqrt(grad_d**2 + 9.)
    available = 1. - occupancy(positive_axial, 2.)
    lateral = occupancy(jnp.abs(cross) / length, 2.)
    axial = occupancy(jnp.abs(dot) / length, 2.)
    spatial = available * (1. - lateral) - (1. - available)

    # A short gradient can reinforce a local source. Broad exposure assigns
    # compensation in a shortage and can additionally mobilize an axial reserve.
    relay = short * (supplied - .5)
    shortage = broad * (1. - supplied)
    allocated = shortage * spatial
    resting = jnp.minimum(1., 2. * (.04 + .30*available) * 12. / (8. + a))
    synthesis = bounded_adjustment(resting, relay + allocated)
    release = bounded_adjustment(.5, relay + 1.5*allocated + shortage*axial)
    return jnp.column_stack((synthesis, jnp.full_like(a, .5), release))


def source_actions(obs, key, cell_type):
    """Use the spatial source with the published movement and fate rules."""
    commands = published_actions(obs, key, cell_type)
    if cell_type != "A":
        return commands
    return commands.at[:, jnp.array([4, 6, 8])].set(short_rates(obs))


def actions(obs, key, cell_type):
    """Run both the spatial source and enhanced turning toward nearby cells."""
    commands = source_actions(obs, key, cell_type)
    if cell_type != "A":
        return commands
    grad_a, grad_d = obs[:, 2], obs[:, 3]
    original = commands[:, -2:]
    rotated = original.at[:, 1].multiply(jnp.where(grad_d > grad_a, 3., 1.))
    speed = jnp.linalg.norm(original, axis=1)
    rotated *= (speed / jnp.maximum(jnp.linalg.norm(rotated, axis=1), 1.e-9))[:, None]
    return commands.at[:, -2:].set(rotated)
