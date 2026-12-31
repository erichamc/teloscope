# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Developmental zonation: symbolic policy aligned with the trained policy.

Cell types: S (base cells, fixed), SC1 (basal stems), SC2 (mobile stems), A (far fate), B (near fate).
A cell senses the ligands B (local) and D (broad), the slope of B along the base-to-far axis x, and the
surface contact C with its neighbors. Below, B and D are the sensed levels and B' the sensed slope.

The rule in words

1. Release. Every cell releases B and D from stores with a turnover of 1 per hour. The release per cell
   and hour interpolates between a value at D <= 2 and a value at D >= 14 (SOURCES).
2. Basal stem, division. A ready stem divides with probability sigma[(6.8 - 2.9 C - D)/1.0] per hour.
   D from the progeny stops division, and contact lowers the D level at which it stops.
3. Basal stem, daughter. A mobile stem with probability 0.085, otherwise a terminal cell that takes the far
   fate with probability sigma[-1.94 + 0.77 D - 0.36 B - 0.59 B'] and the near fate otherwise.
4. Mobile stem. Moves away from the base at 0.21 per hour. Divides with probability
   sigma[(4.3 + 0.065 D^2 - B)/1.5], that is, where the B around it is low, and D raises the B level that
   it tolerates. Daughters are mobile stem, far fate and near fate with probabilities 0.20, 0.65 and 0.15.
   Dies with probability 1 - (1 - 0.13 sigma[(D - 11.5)/1.1]) (1 - 0.3 sigma[(C - 1.6)/0.15]) per hour.

Changes from the previous rule (the guide policy, group "lineage" of the mechanism-browser guide, which
extends the public rule clean-developmental_zonation/work/candidate.py), each with the measurement on the trained policy that
it answers. Every constant is a fit to actions of the trained policy on its recorded states
(refinements/aligned_developmental_zonation.md gives the procedure and the tables). None was set against the task score.

a. Terminal cells release D at 0.19 to 0.28 per hour, rising with D. The previous rule fixed 0.29 "to
   retain the original arrest". Trained terminal cells release 0.18 to 0.27 in the tissue. With 0.29, D at
   the basal stems reached 6 after 61 h, against 75 h in the trained tissue (75 h now).
b. Basal stems halve their division at D = 6.8 - 2.9 C, which is 5.1 at a contact of 0.6. The previous
   rule halved it at D = 9 and switched it off above a contact of 0.8. On the recorded states in which
   stems still divide the trained policy halves division at D = 5.0, and its division falls from 0.80 to
   0.11 as contact rises from 0 to 1.6. Hiding contact from the division decision adds 13 cells to the
   trained tissue, 1 under the previous rule and 5 now.
c. Mobile stems divide where B is low for the prevailing D. In the previous rule they followed the basal
   law, braked by D and by contact. Trained mobile stems divide more as D rises (0.16 at D = 0, 0.90 at
   D = 16), less as B rises (1.00 at B = 0, 0.01 at B = 16) and do not respond to contact. When their
   division reads B = 16 they make 14 fewer terminal cells in the trained tissue (0 under the previous
   rule, 28 now), and 5 fewer when it reads D = 1 (1 more under the previous rule, 12 fewer now).
d. Fate constants refitted on the states in which stems still divide: D 0.77 (0.578), B 0.36 (0.35), slope
   of B 0.59 (0.32), intercept -1.94 (-1.09). Hiding the slope lowers the far-fate share of the middle zone
   by 0.32 in the trained tissue, by 0.20 under the previous rule and by 0.31 now.
e. Mobile stems: daughters 0.20, 0.65, 0.15 (0.10, 0.75, 0.15), speed 0.21 (0.23), death at up to 0.13 per
   hour above D = 11.5 (0.2 above 10), B release rising with D from 0.125 to 0.56 (0.138 at any D), D
   release 0.11 (0.081). A basal stem makes a mobile stem in 0.085 of divisions (0.075). Base cells
   release B at 0.10 at high D (0.154).

Not adopted. Trained basal stems divide more at high B in the open-loop probe, but hiding B from their
division changes the trained tissue by -3 cells (95% interval -6 to 1), and a rule with that term loses 16
basal daughters under the same cut. Trained basal stems renew themselves in 1 to 2% of divisions, and
trained mobile stems renew themselves more as D rises and slow down where B is low. The rule has none of
these.
"""
import jax
import jax.numpy as jnp

CONTACT, B, SLOPE, D, D_LATERAL = 0, 9, 10, 15, 17

# Release of (B, D) per cell and hour at sensed D <= 2 and at D >= 14, linear in between.
SOURCES = {"S": ((.306, .231), (.10, .223)), "SC1": ((.468, .183), (.261, .286)),
           "SC2": ((.125, .11), (.56, .11)), "A": ((.249, .187), (.352, .264)),
           "B": ((.325, .197), (.312, .282))}
MOBILE_SHARE = .085                      # daughters of a basal stem that become mobile stems
MOBILE_DAUGHTERS = (.20, .65, .15)       # mobile stem, far fate, near fate
SPEED = .21


def basal_division(d, contact):
    return jax.nn.sigmoid((6.8 - 2.9*contact - d)/1.0)


def far_fate(d, b, slope):
    return jax.nn.sigmoid(-1.94 + .77*d - .36*b - .59*slope)


def mobile_division(d, b):
    return jax.nn.sigmoid((4.3 + .065*d**2 - b)/1.5)


def mobile_death(d, contact):
    return 1. - (1. - .13*jax.nn.sigmoid((d - 11.5)/1.1))*(1. - .3*jax.nn.sigmoid((contact - 1.6)/.15))


def actions(cell_type, obs, tf, rec, key):
    n = obs.shape[0]
    constant = lambda v: jnp.broadcast_to(jnp.asarray(v, dtype=jnp.float32), (n, len(v)))
    draw = lambda k, p: jax.random.bernoulli(k, p)[:, None].astype(jnp.float32)
    d, b, contact = jnp.maximum(obs[:, D], 0.), jnp.maximum(obs[:, B], 0.), jnp.maximum(obs[:, CONTACT], 0.)
    low, high = (jnp.asarray(v) for v in SOURCES[cell_type])
    source = low + jnp.clip((d - 2.)/12., 0., 1.)[:, None]*(high - low)
    zero = jnp.zeros(n)
    # Equal decay and release of 0.5 per hour: the long-time release is half the synthesis.
    out = {"surf_prod": constant([.5, 0.]), "surf_decay": constant([.5, 1.]),
           "sec_prod": jnp.stack([zero, 2.*source[:, 0], zero, 2.*source[:, 1]], axis=1),
           "sec_decay": constant([1., .5, 1., .5]), "sec_release": constant([0., .5, 0., .5])}
    kb, kd, kv = jax.random.split(key, 3)
    if cell_type == "SC1":
        out["p_birth"] = draw(kb, basal_division(d, contact))
        a = far_fate(d, obs[:, B], obs[:, SLOPE])
        terminal = 1. - MOBILE_SHARE
        out["p_differentiate"] = jnp.stack([zero, jnp.full(n, MOBILE_SHARE), terminal*a, terminal*(1. - a)], axis=1)
    elif cell_type == "SC2":
        out["p_birth"] = draw(kb, mobile_division(d, b))
        out["p_differentiate"] = constant(MOBILE_DAUGHTERS)
        out["p_die"] = draw(kd, mobile_death(d, contact))
        lateral = -.15*jnp.tanh(obs[:, D_LATERAL]/.3) + .04*jax.random.normal(kv, (n,))
        out["vel"] = jnp.stack([jnp.clip(lateral, -.25, .25), jnp.full(n, SPEED)], axis=1)
    elif cell_type in ("A", "B"):
        out["p_die"] = constant([0.])
    return out
