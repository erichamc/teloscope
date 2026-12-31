# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Spot spacing: the symbolic rule revised to follow the trained policy's responses.

The rule. A cell reads two contact sums over its neighbors once per hour: a, the non-spot marker, and b,
the spot marker (the task makes each marker grow with the time a neighbor has held its fate).

    Non-spot   claims the spot fate with probability c0(a) when b < 0.1 and 0.0013 otherwise, where
               c0(a) = 0.25 + 0.25 a^2 / (4.8^2 + a^2)         claim of a non-spot with no spot neighbor
    Spot       withdraws with probability q0(a) + [0.99363 - q0(a)] b^n / (K(a)^n + b^n), n = 3.1935, where
               q0(a) = 0.0014 + 0.1625 / (1 + (a/1.1)^1.5)     withdrawal of a spot with no spot neighbor
               K(a)  = 0.68 + 0.009 a                          spot marker that evicts with probability one half

All chemical outputs are zero. The inputs and the action heads are those of the registered rule
(feedback/symmetry.py, `_spots`), from which this module starts. Non-spot marker, which measures how long
the neighbors of a cell have been non-spots, now acts three times: it protects a lone spot, it raises the
spot marker needed to evict a spot, and it speeds the claim of a free non-spot.

Changes from the registered rule. Every new constant is set from a least-squares fit to an open-loop probe
of the trained policy on recorded cell states of six neural worlds (pages/analysis/study_spot_spacing.py, `probe`),
rounded to two figures. None was tuned on a tissue quantity or on the task score.

1. The eviction half-point rises with the non-spot marker, K(a) = 0.68 + 0.009 a. The registered rule had
   K = 1.8899 for every spot. The neural half-point is 0.57 at a = 0, 0.80 at a = 13, 1.37 at a = 80 and 2.20
   at a = 150 (1,000 recorded spots beside a spot, both readings replaced). The exponent n is unchanged.
   Holding a at 100 for spots that read spot marker delays pruning in the neural sheet (36 to 53 spots at
   hour 3, 12 worlds) and did nothing to the registered rule (53 to 54). This answers the largest tissue
   difference of the page: the neural sheet pruned touching spots three hours before the registered rule.
2. Protection of a lone spot falls off as a power of the non-spot marker, 0.1625 / (1 + (a/1.1)^1.5). The
   registered rule had 0.1625 exp(-a). The neural response keeps a tail (0.012 at a = 7.6, 0.005 at a = 15,
   where the exponential gives 0.0015 and 0.0014). Scale and exponent are fitted to the logarithm of the
   response of 2,000 recorded lone spots. The amplitude and the floor are unchanged, because hiding the
   marker gave the same loss of lone spots in both sheets (16% per hour).
3. A non-spot with no spot neighbor claims faster as non-spot marker builds up, from 0.25 to 0.50 per hour,
   half-way at a = 4.8. The registered rule had 0.25 throughout. The neural response rises from 0.23 to
   0.50, half-way at a = 5.0 (2,000 recorded free non-spots). The floor stays at 0.25. Hiding the marker from claims halves the claims of free cells in the
   neural sheet (0.52 to 0.26 per hour). It leaves the undisturbed pattern nearly unchanged, and costs 2.8
   isolated spots when lone spots are made to withdraw at 5% per hour, where the registered rule lost them.

Not changed: the step that blocks claims at b >= 0.1, and all four constants of the registered rule that
the probes confirmed (0.25, 0.0013, 0.99363, 3.1935). Record: refinements/aligned_spot_spacing.md.
"""
import jax.numpy as jnp

CLAIM, BOOST, EAGER = .25, .25, 4.8            # claim of a free non-spot: floor, rise, non-spot marker at half rise
RARE, VISIBLE = .0013, .1                      # claim beside a spot, and the spot reading that marks one
BASAL, LIFT, GUARD, FALL = .0014, .1625, 1.1, 1.5
TOP, POWER = .99363, 3.1935
HALF_BARE, HALF_SLOPE = .68, .009


def claim(a):
    """Claim probability of a non-spot that reads no spot marker."""
    return CLAIM + BOOST*a**2/(EAGER**2 + a**2)


def lone(a):
    """Withdrawal probability of a spot that reads no spot marker."""
    return BASAL + LIFT/(1. + (a/GUARD)**FALL)


def half(a):
    """Spot marker reading at which a spot withdraws with probability one half."""
    return HALF_BARE + HALF_SLOPE*a


def switch(cell_type, a, b):
    if cell_type == "A":
        return jnp.where(b >= VISIBLE, RARE, claim(a))
    hill = jnp.maximum(b, 0.)**POWER
    hill = hill/(half(a)**POWER + hill)
    return lone(a) + (TOP - lone(a))*hill


def actions(cell_type, obs, tf, rec, key):
    a = jnp.maximum(obs[:, 0], 0.)
    turn = switch(cell_type, a, obs[:, 1])
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    soluble = jnp.zeros((len(obs), 4), dtype=obs.dtype)
    return dict(surf_prod=surface, surf_decay=surface, sec_prod=soluble, sec_decay=soluble, sec_release=soluble,
                field_endocytosis=soluble, p_differentiate=jnp.stack((1. - turn, turn), axis=1))
