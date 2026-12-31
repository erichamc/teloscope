# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Synchronized oscillation: the pulse rule revised to match the trained policy's responses.

The rule in words. A cell senses the local extracellular levels A and D and sets five rates.

    A synthesis   = s[40 (1.42 - D) + 3.4 xi]            D above about 1.4 switches A synthesis off
    D synthesis   = 0.75 s[0.9 (A - 6.6) - 4.6 (D - 1.42)]   A raises D synthesis, D lowers it
    D release     = 0.85 s[0.9 (A - 5.1)]                 A opens release from the D store
    D uptake      = 0.62 s[3 (2.2 - A)]                   A closes D uptake
    D store loss  = 0.2 per hour, A release = 1 per hour, every other output zero

s is the logistic function and xi an independent standard normal draw per cell-hour. The rule reads no
position, identity, phase or clock.

Changes from the previous rule (the guide policy `pulse` in feedback/clocks.py: D synthesis 0.35 H,
D uptake 0.75 (1 - H), H = s[4 (A - 3)], D release 1, D store loss 0.3), each with its evidence. Probes
replace sensed A, sensed D or both on 2,000 recorded cell states of the trained policy. Cuts are closed-loop
runs of the trained policy on eight development worlds (seeds 79301 to 79308). The record is in
aligned_synchronized_oscillation.md.

1. D synthesis is graded in A and lowered by D. The trained policy's D synthesis rises from 0.03 to 0.30
   between A = 2 and A = 6 without a step at 3, and falls from 0.34 to 0.01 between D = 0.9 and D = 2.0.
   Hiding D from D synthesis lengthens the trained sheet's period from 12.0 to 13.8 h. The previous rule had
   no D term. The four constants are a least-squares fit to the two-input probe of the trained policy.
2. D release is opened by A. The trained policy's D release rises from 0.03 to 0.63 between A = 0 and A = 6.
   Holding the A reading of D release at its median (3.76) cuts the trained sheet's pulse size from 0.89 to
   0.41. The previous rule released D at a constant rate of 1. Constants from the same probe, with the
   ceiling set to the largest probed release.
3. D uptake closes at lower A and has a lower ceiling: half-closed at A = 2.2 against 3, ceiling 0.62
   against 0.75. Constants from the same probe.
4. The D store is degraded at 0.2 per hour, the trained policy's mean over the probed states, against 0.3.

The A synthesis switch is unchanged. It matched the trained policy within 0.04 at every probed D.
"""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid

A, D = 6, 15                     # sensed extracellular levels in the observation
SWITCH = 1.42                    # D level at which A synthesis switches


def actions(cell_type, obs, tf, rec, key):
    a, d = obs[:, A], obs[:, D]
    new_a = sigmoid(40.*(SWITCH - d) + 3.4*jax.random.normal(key, d.shape))
    new_d = .75*sigmoid(.9*(a - 6.6) - 4.6*(d - SWITCH))
    release_d = .85*sigmoid(.9*(a - 5.1))
    uptake_d = .62*sigmoid(3.*(2.2 - a))
    z = jnp.zeros((obs.shape[0], 4), dtype=obs.dtype)
    surface = jnp.zeros((obs.shape[0], 2), dtype=obs.dtype)
    return dict(surf_prod=surface, surf_decay=surface,
                sec_prod=z.at[:, 0].set(new_a).at[:, 3].set(new_d),
                sec_decay=z.at[:, 3].set(.2),
                sec_release=z.at[:, 0].set(1.).at[:, 3].set(release_d),
                field_endocytosis=z.at[:, 3].set(uptake_d))
