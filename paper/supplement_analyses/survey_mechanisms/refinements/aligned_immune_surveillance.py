# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Immune surveillance: the sentinel rule, revised to align with the trained neural policy.

The rule in words. A sentinel senses its contact with targets c and the direction to them, its contact
with healthy cells h and the direction to them, and the slopes of two ligands that every sentinel
secretes, B (range 1.0) and D (range 3.2).

    Effector production   q = 0.085/(1 + h) + 0.35 max(c - 0.5 - 0.4 h, 0)
    Division              P = 0.2 max(c - 0.5 - 1.4 h, 0) per hour
    Movement, c > 0       v = 0.21 x direction to the target (pursuit)
    Movement, c = 0       v = m(h) [v0 - 0.25 grad D - 0.045 n (n . grad B)] - 0.105 n (n . dir. healthy)

with v0 = (0.16, -0.04) in (y, x) a heading common to all sentinels, n the unit vector across that heading,
m(h) = 0.55 + 0.45 min(h, 1), and a velocity noise of 0.02 per axis. Healthy contact restrains the
effector twice: it lowers the resting production, and it raises the target contact needed to arm.

Changes from the previous rule (the guide policy other_models._patrol on the base candidate.py), each set
from an open-loop probe of the neural policy on recorded sentinel states and not from the task score.

1. Arming threshold. Previous 0.3 max(c - 0.5, 0). The neural production rises with c above a threshold
   that moves with healthy contact: 0.49, 0.65, 0.85, 0.98 and 1.31 at h = 0, 0.5, 1, 1.27 and 2
   (extrapolated from the steepest part of each curve), which is 0.5 + 0.4 h. Slope 0.35 by least squares
   over the same 65 points with the resting term fixed.
2. Resting production. Previous 0.1/(1 + h). The neural response to h alone is 0.087/(1 + h) by least
   squares (0.080 at h = 0, 0.039 at h = 1.27). Patrol effector 10 q = 0.37, as in the neural tissue.
3. Division. Previous 0.1 per hour if c > 1. The neural probability is graded in c and falls with h:
   least squares 0.19 max(c - 0.53 - 1.42 h, 0), rounded.
4. Pursuit speed 0.21 (previous 0.23): neural mean 0.21 over c = 0.25 to 3 at a unit direction.
5. Patrol steering. Previous -0.5 grad D/(0.1 + D), with D the only ligand made. The neural velocity
   across the heading changes by -0.25 per unit slope of D at half, natural and double the D level, so
   the gain is 0.25 with no division by the level. It changes by -0.05 per unit slope of B across the
   heading and not at all with the slope of B along the heading. Sentinels now make B as they make D and
   sidestep down its slope. Along the heading the neural response to the slope of D is -0.09 per unit,
   weaker than across. The rule keeps one gain for both directions, as before.
6. Slowing where healthy cells are missing. Previous m = 0.25 + 0.75 min(h, 1). Neural patrol speed at
   h = 0 is 0.57 of its natural value: least-squares floor 0.54.

Unchanged: the shared heading, the turn away from healthy contact, the noise, secretion of D.

Tried and not adopted (development worlds 79301 to 79324, see the record): steering only across the
heading for D as well as B; lower secretion of B and D during target contact, which the neural policy
shows; lower effector production in contact with other sentinels, which the neural policy also shows.
Record: refinements/aligned_immune_surveillance.md.
"""
import jax
import jax.numpy as jnp

HEADING = (.16, -.04)                       # common patrol velocity, (y, x)
REST, ARM, ARM_AT, ARM_HEALTHY = .085, .35, .5, .4
DIVIDE, DIVIDE_AT, DIVIDE_HEALTHY = .2, .5, 1.4
PURSUIT = .21
STEER_B, STEER_D = .045, .25
SLOW_FLOOR = .55
HEALTHY_TURN = .105
NOISE = .02


def actions(type_name, obs, tf, rec, rng):
    n = obs.shape[0]
    km, kb = jax.random.split(rng)
    c = jnp.maximum(obs[:, 21:22], 0.)                 # target contact
    h = jnp.maximum(obs[:, 24:25], 0.)                 # healthy contact
    to_target = obs[:, jnp.array([23, 22])]            # native action coordinates are (y, x)
    to_healthy = obs[:, jnp.array([26, 25])]
    slope_b = obs[:, jnp.array([11, 10])]
    slope_d = obs[:, jnp.array([17, 16])]

    heading = jnp.array(HEADING)
    along = heading/jnp.linalg.norm(heading)
    across = jnp.array([-along[1], along[0]])
    steer = -STEER_D*slope_d - STEER_B*(slope_b@across)[:, None]*across
    patrol = (heading + steer)*(SLOW_FLOOR + (1. - SLOW_FLOOR)*jnp.clip(h, 0., 1.))
    velocity = jnp.where(c > 0., PURSUIT*to_target, patrol)
    velocity = jnp.clip(velocity + NOISE*jax.random.normal(km, (n, 2)), -.25, .25)
    turn = -HEALTHY_TURN*(to_healthy@across)[:, None]*across
    velocity = jnp.clip(velocity + jnp.where(c > 0., 0., turn), -.25, .25)

    effector = jnp.clip(REST/(1. + h) + ARM*jnp.maximum(c - ARM_AT - ARM_HEALTHY*h, 0.), 0., 1.)
    divide = jnp.clip(DIVIDE*jnp.maximum(c - DIVIDE_AT - DIVIDE_HEALTHY*h, 0.), 0., 1.)
    z1 = jnp.zeros((n, 1))
    return {"vel": velocity,
            "surf_prod": jnp.concatenate([z1, z1, effector], axis=1),
            "surf_decay": jnp.ones((n, 3)),
            "sec_prod": jnp.broadcast_to(jnp.array([0., .2, 0., .2]), (n, 4)),
            "sec_decay": jnp.full((n, 4), .1),
            "sec_release": jnp.broadcast_to(jnp.array([0., 1., 0., 1.]), (n, 4)),
            "p_birth": jax.random.bernoulli(kb, divide).astype(jnp.float32),
            "p_die": z1}
