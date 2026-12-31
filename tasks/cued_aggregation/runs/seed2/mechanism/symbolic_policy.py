# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cued aggregation: symbolic policy revised to work the way the trained policy works.

The rule. A cell senses the cue u, the local level c of ligand C and the gradients of C and D.

1. Every cell releases C at 0.55 and D at 0.33 per hour, at any cue.
2. The cue sets the steering. Above 0.5 the cell climbs C, with a sensitivity that rises in proportion to
   the cue. Below 0.5 it descends D and, more weakly, C.
3. Steering is proportional to the gradient up to a top speed, T(g; chi, V) = V tanh(chi |g| / V) along g.
       u >= 0.5:  s =  T(grad C; 0.39 (2u - 1) / (1 + (c/2)^2), 0.13)
       u <  0.5:  s = -T(grad D; 0.062, 0.09) - T(grad C; 0.057, 0.035)
4. High local C lowers the sensitivity of the climb (the factor 1 / (1 + (c/2)^2)).
5. A cell that senses little gradient drifts at 0.08 per hour in a fixed direction, and steering replaces
   the drift: v = (1 - |s| / 0.13) b + s + jitter. Lone cells therefore roam and groups stay.

Changes from the guide rule (feedback/motion.py, `cued`), each set from a probe of the trained policy on
recorded cell states and tested in closed loop (refinements/aligned_cued_aggregation.md gives the numbers):

- Drift added. With no C or D gradient the trained policy commands 0.073 (cue 1) and 0.089 (cue 0) per hour
  in one direction, (y, x) = (0.035, -0.064) and (0.057, -0.068). The rule uses their mean. A steep C
  gradient replaces the drift in the trained policy too. Removing the drift from the trained motor cost
  0.22 to 0.29 high-cue neighbors and raising it by half added 0.39.
- The climb of C is graded by the cue (linear from 0.5 to 1) and no longer a step. The trained response
  to a C gradient of 0.2 rises linearly from 0.005 at cue 0.5 to 0.052 at cue 1.
- The climb is proportional to the gradient up to the top speed (tanh) in place of g/(k + |g|), with
  sensitivity 0.39 at cue 1 for local C below about 1, falling as 1/(1 + (c/2)^2). The guide rule had
  0.13/(0.14 + 0.45c/(0.40 + c)), which is 0.93 at c = 0 and 0.28 at c = 1.
- The pull of D at high cue is removed. Hiding the D gradient from the motor at high cue changed neither
  the size nor the speed of gathering in the trained tissue.
- Low cue: sensitivities 0.062 (D) and 0.057 (C) from the probes, where the guide rule had 0.118 and 0.13.
- Release: C 0.55 and D 0.33 per hour (the trained policy releases C at 0.42 to 0.69 and D at 0.32 to 0.34),
  where the guide rule had 0.36 for both.
- Jitter 0.016 per axis (the spread of the trained policy's sampled velocity), where the guide rule had 0.012.

No constant was set against the task score.
"""
import jax
import jax.numpy as jnp

TOP = .13                       # top steering speed (length per hour)
CLIMB = .39                     # sensitivity of the climb of C at cue 1 and low local C (speed per unit gradient)
C_HALF = 2.                     # local C at which the climb has half its sensitivity
THRESHOLD = .5                  # cue at which steering changes sign
DOWN_D, TOP_D = .062, .09       # low cue: sensitivity and top speed of the descent of D
DOWN_C, TOP_C = .057, .035      # low cue: the same for C
DRIFT = (.046, -.066)           # velocity (y, x) of a cell that senses no gradient: 0.08 per hour
JITTER = .016
CAP = .1458333333               # the simulator's limit on each velocity component
RELEASE_C, RELEASE_D = .55, .33  # per cell per hour
STORE_DECAY, EXPORT = .4, .6    # flux = EXPORT * synthesis / (STORE_DECAY + EXPORT)


def gradient(obs, xcol):
    """Gradient in the order of the velocity command, (y, x)."""
    return obs[:, [xcol + 1, xcol]]


def steer(g, sensitivity, top):
    """Velocity along g: sensitivity times the gradient, levelling off at the top speed."""
    size = jnp.linalg.norm(g, axis=1, keepdims=True)
    return top*jnp.tanh(sensitivity*size/top)*g/jnp.maximum(size, 1e-9)


def steering(cue, c, grad_c, grad_d):
    """The steering velocity s of the rule, without drift and jitter."""
    high = steer(grad_c, CLIMB*(2*cue - 1)/(1 + (c/C_HALF)**2), TOP)
    low = -steer(grad_d, DOWN_D, TOP_D) - steer(grad_c, DOWN_C, TOP_C)
    return jnp.where(cue >= THRESHOLD, high, low)


def matrix(obs, values):
    return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(obs), len(values)))


def actions(cell_type, obs, tf, rec, key):
    cue, c = obs[:, :1], jnp.maximum(obs[:, 7:8], 0.)
    s = steering(cue, c, gradient(obs, 8), gradient(obs, 11))
    free = 1 - jnp.clip(jnp.linalg.norm(s, axis=1, keepdims=True)/TOP, 0., 1.)
    v = free*jnp.asarray(DRIFT, dtype=obs.dtype) + s + JITTER*jax.random.normal(key, s.shape)
    surface = matrix(obs, (0, 0))
    scale = (STORE_DECAY + EXPORT)/EXPORT
    return dict(surf_prod=surface, surf_decay=surface,
                sec_prod=matrix(obs, (0, 0, RELEASE_C*scale, RELEASE_D*scale)),
                sec_decay=matrix(obs, (0, 0, STORE_DECAY, STORE_DECAY)),
                sec_release=matrix(obs, (0, 0, EXPORT, EXPORT)),
                vel=jnp.clip(v, -CAP, CAP))
