# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A proposed local source with short-gradient reinforcement and broad-gradient compensation."""
from functools import partial

import jax.numpy as jnp

from policy import actions as published_actions


MODES = {
    "regulated": (True, True),
    "no_broad": (True, False),
    "no_short": (False, True),
    "published": (False, False),
}


def adjust(channel, signed_fraction):
    """Use a signed fraction of the distance from a control to its nearest bound in that direction."""
    room = jnp.where(signed_fraction >= 0., 1.-channel, channel)
    return channel + signed_fraction*room


def actions(obs, key, cell_type, *, short_feedback=True, broad_feedback=True):
    native = published_actions(obs,key,cell_type)
    if cell_type=="Base" or not (short_feedback or broad_feedback):
        return native
    a, _, short_slope, broad_slope, _, _ = obs.T
    contrast = (a-4.)/(a+4.)
    short = short_slope**2/(4.+short_slope**2) if short_feedback else 0.
    broad = broad_slope**2/(9.+broad_slope**2) if broad_feedback else 0.
    mixture = contrast*(short-.5*broad)
    # A cell can adjust the material in production and the release from its
    # existing store. The historical intracellular loss coefficient is preserved.
    for channel in (4,8):
        native=native.at[:,channel].set(adjust(native[:,channel],mixture))
    return native


def controller(mode):
    short,broad=MODES[mode]
    return partial(actions,short_feedback=short,broad_feedback=broad)
