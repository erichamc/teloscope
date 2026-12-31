# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A single secreted field couples recruitment, incumbent protection and withdrawal."""
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    d, slope = obs[:, 5], obs[:, 11]
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    soluble = jnp.zeros((len(obs), 4), dtype=obs.dtype)
    if cell_type == "A":
        source = .005
        switch = .012 / (1 + (d / .14)**3)
    else:
        source = .48
        tilt = slope / (1 + 3*d)
        switch = .014 + .55 * sigmoid((tilt - .030) / .0054)
    return dict(surf_prod=surface, surf_decay=surface,
                sec_prod=soluble.at[:, 3].set(source), sec_decay=soluble,
                sec_release=soluble.at[:, 3].set(.8),
                field_endocytosis=soluble.at[:, 3].set(.02),
                p_differentiate=jnp.stack((1-switch, switch), axis=1))
