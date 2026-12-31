# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Core-shell assembly: the guide rule revised toward the trained policy.

The rule in words. Every cell senses the level and the slope of four ligands and sets a velocity each hour.

Core cells make C (medium range), D (long range) and A (short range). They move up the C slope with a
small sideways turn and carry a constant travel bias.

Shell cells make D and A. A shell cell
  - moves up the D slope along the axis of the C slope (toward the tissue) and down D across it,
  - moves down the C slope (away from the core), with the same small turn and a travel bias,
  - moves down the A slope in every direction (away from the core cells and from its ring neighbors),
  - adds a drift of fixed direction that is zero when its own A level is 3.1, points one way when A is
    lower and the opposite way when A is higher.

Changes from the previous rule (feedback/other_models.py `_shell` on clean-core_shell_assembly/work/candidate.py), each with
the measurement on the trained policy that it answers. Probes are the response panels of the task page
(2,000 recorded shell states). Cuts are closed-loop from hour 96 in 12 worlds.

1. The A level is a two-sided set point. Before: drift = w clip((3.1 - A)/2.84, -0.25, 1). Now the lower
   limit is -1. The trained policy's drift is linear in A from 0 to 6 and reverses above 3 (probe), and its
   shell travels 3.1 and 9.4 units in 96 h when A is held at 4 and 5 (0.9 intact). The previous rule had
   no response above A = 3.8.
2. The A slope is read in every direction, with a linear response. Before: -0.035 g/(1 + |g|) with g the part
   of the A slope across the C slope. Now -0.015 times the whole A slope. The trained policy moves down A
   outward as well as along the ring, nearly linearly over slopes of -4 to 4, and its ring shrinks from 1.91
   to 1.75 when the A slope is hidden. The previous rule had no outward response. The trained policy's gains
   are -0.016 (outward) and -0.017 (along the ring) by least squares over the probed range, and -0.015 and
   -0.019 by central difference at the recorded states (pages/analysis/align_core_shell_assembly.py). The rule takes 0.015,
   the outward gain at the recorded states. It is below 0.019, the gain at which a cell that moves down the
   A it leaves behind would propel itself (math/core_shell_assembly.md).
3. The gain on the C slope is 0.145 instead of 0.16. The A slope now supplies 0.015 x 1.21 per hour of the
   outward push at the ring, where the C slope is 1.25 (slopes sensed by shell cells in the previous
   symbolic tissue), so the C gain is lowered by 0.015 x 1.21/1.25 and the ring stays where it was. The
   constant was computed from these slopes and not adjusted afterwards.

Everything else is the previous rule, including its release rates. Departures that remain are listed in
aligned_core_shell_assembly.md.

Observation columns: 9 A level, 10-11 A slope (x, y), 15 C level, 16-17 C slope, 18 D level, 19-20 D slope.
Velocities are (y, x).
"""
import jax
import jax.numpy as jnp

CAP = .1714285714                     # largest speed along one axis (world units per hour)
DRIFT = (.048, .038)                  # drift of a shell cell that reads no A (y, x)
A_SET, A_SPAN = 3.1, 2.84             # A level at which the drift is zero, and the level change per full drift
A_GAIN = .015                         # speed down the A slope per unit slope
C_GAIN = .145                         # speed of a shell cell down the C slope per unit slope
D_GAIN = .18                          # speed of a shell cell up the D slope per unit slope


def actions(cell, obs, tf, rec, key):
    cells = obs.shape[0]
    slope_a = obs[:, jnp.array([11, 10])]
    slope_c = obs[:, jnp.array([17, 16])]
    slope_d = obs[:, jnp.array([20, 19])]
    turn = jnp.stack((slope_c[:, 1], -slope_c[:, 0]), axis=-1)
    if cell == "A":                                                         # core cell
        drive = .12*slope_c - .02*turn + jnp.array([.14, 0.])
        production = jnp.array([.39, 0., 1., .3])
    else:                                                                   # shell cell
        strength = jnp.sum(slope_c*slope_c, axis=-1, keepdims=True)
        scale = (.2*obs[:, 18:19])**2
        clear = strength/(strength + scale + 1e-12)
        axis = slope_c/jnp.sqrt(strength + scale + 1e-12)
        along_axis = axis*jnp.sum(axis*slope_d, axis=-1, keepdims=True)
        drive = (D_GAIN*(2*along_axis + (1 - 2*clear)*slope_d) - C_GAIN*slope_c + .02*turn
                 + jnp.array([.04, 0.]))
        production = jnp.array([.76, 0., 0., .3])
    velocity = jnp.clip(drive + .01*jax.random.normal(key, (cells, 2)), -CAP, CAP)
    if cell != "A":
        set_point = jnp.clip((A_SET - obs[:, 9:10])/A_SPAN, -1., 1.)
        velocity = jnp.clip(velocity + set_point*jnp.array(DRIFT) - A_GAIN*slope_a, -CAP, CAP)
    # Stores decay and release at 0.5 per hour each, so half of the production is released.
    return dict(vel=velocity, surf_prod=jnp.zeros((cells, 3)), surf_decay=jnp.ones((cells, 3)),
                sec_prod=jnp.broadcast_to(production, (cells, 4)), sec_decay=jnp.full((cells, 4), .5),
                sec_release=jnp.full((cells, 4), .5))
