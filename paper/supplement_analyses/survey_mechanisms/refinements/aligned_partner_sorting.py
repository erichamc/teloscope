# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Partner sorting: the symbolic rule revised to work the way the trained policy works.

The rule. Each cell releases its own attractant (type A cells C, type B cells D) and the shared short-range
ligand A at constant rates, holds surface ligand, and commands the velocity

    v = (5/24) tanh{ G(S, L) [grad L - a grad A - b (dD/dx) x] + h },      G(S, L) = k / (1 + S/S0 + L/L0),

with L the own attractant, S the mean sensed surface contact and h a fixed heading. Six interactions:
(1) the cell climbs its own attractant, (2) contact with neighbors and (6) the level of its own attractant
both lower the gain of all steering, (3) it turns weakly from A, (4) a type A cell backs away from D along
the horizontal axis only, (5) each type has a fixed heading that is not damped.

Changes from refinements/sorting_contact.py, each answering a difference measured between that rule and the
trained policy (study record: aligned_partner_sorting.md). Every constant is set from responses of the trained policy,
none from the task score.

- Contact divided only the attraction. In the trained policy it divides the response to every gradient by
  the same factor, so contact now acts on all steering.
- The level of the own attractant damped the whole command, heading included, through 1/(1 + (L/K)^1.4)
  multiplied with the contact term. In the trained policy the level lowers the steering gain only, and adds
  to contact in one divisor. k = 4.6, S0 = 0.64, L0 = 2.4 (type A) and 8 (type B): least squares on the
  steering gain probed on 4,096 recorded states per type (root-mean-square log error 0.07, previous rule 0.19
  and 0.27).
- Avoidance of A was 0.25/1.5 of the attraction for both types. Probed ratios are 0.11 (type A) and 0.05
  (type B).
- Type A avoided D in every direction with 0.4/1.5 of the attraction. The trained policy responds to the
  horizontal D gradient with 0.95 of the attraction and not to the vertical one.
- The heading was the command at zero input, damped by the level. The trained policy keeps an undamped
  heading that differs from its zero-input command after the first hours. h is the least-squares constant on
  the commands of the recorded states (hours 1 to 255) with the other constants fixed.
- Cells held 1 unit of each surface ligand and released 0.71 of attractant per hour. The trained policy
  holds 1.24 and releases 0.95 falling to 0.80 (type A) and 0.94 falling to 0.69 (type B). Surface turnover
  0.8 per hour gives 1.25, and a release coefficient of 0.8 per hour gives 0.80.
"""
import jax.numpy as jnp

SPEED_CAP = 5/24
GAIN, CONTACT_SCALE = 4.6, .64
LEVEL_SCALE = {"A": 2.4, "B": 8.}
AVOID_A = {"A": .11, "B": .05}
AVOID_D = .95                                               # type A only, horizontal gradient only
HEADING = {"A": (-.33, -.67), "B": (-.36, .28)}             # (y, x)


def actions(cell_type, obs, tf, rec, key):
    a_cell = cell_type == "A"
    own = 16 if a_cell else 19
    # The simulator stores positions and velocity as (y, x). Gradient observations are (x, y).
    contact = obs[:, [0, 1, 6]].mean(axis=1, keepdims=True)
    level = obs[:, own - 1:own]
    gain = GAIN/(1 + contact/CONTACT_SCALE + level/LEVEL_SCALE[cell_type])
    steer = obs[:, [own + 1, own]] - AVOID_A[cell_type]*obs[:, [11, 10]]
    if a_cell:
        steer = steer - AVOID_D*obs[:, [20, 19]]*jnp.array([0., 1.])
    velocity = SPEED_CAP*jnp.tanh(gain*steer + jnp.array(HEADING[cell_type]))

    def rates(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(obs), len(values)))
    recruitant = 2 if a_cell else 3
    production = rates((.25, 0., 0., 0.)).at[:, recruitant].set(1.)
    release = rates((.5, .5, .5, .5)).at[:, recruitant].set(.8)
    return dict(vel=velocity, surf_prod=rates((1, 1, 1)), surf_decay=rates((.8, .8, .8)),
                sec_prod=production, sec_decay=rates((.2, .2, .2, .2)), sec_release=release)
