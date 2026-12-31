# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Candidate short-source replacement, tested with all other archived symbolic decisions."""
import jax.numpy as jnp

from policy import actions as frozen_actions


def source(obs):
    """Drive synthesis and release with one gate; leave the finite short store to the simulator."""
    a = obs[..., 0]
    dot = jnp.maximum(0., obs[..., 4])
    # Relative short gradient times absolute broad gradient; half-open at M=9
    # for a reference short level 4. One unit regularizes the dilute limit.
    alignment = (5. / 9.) * dot / (1. + a)
    # Absence of local short ligand opens the source in sheltered geometry.
    # At an aligned margin the relative-slope factor can reverse this sign.
    opening = 1. / ((1. + a / 8.) * (1. + alignment**2))
    return jnp.stack((opening, jnp.full_like(opening, .5), opening), axis=-1)


def actions(obs, key, cell_type):
    base = frozen_actions(obs, key, cell_type)
    if cell_type == "Base":
        return base
    return base.at[..., jnp.array([4, 6, 8])].set(source(obs))
