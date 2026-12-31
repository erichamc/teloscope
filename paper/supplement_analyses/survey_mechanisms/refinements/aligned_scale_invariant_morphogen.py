# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Scale-invariant morphogen: the symbolic policy revised to work as the trained (neural) policy does.

The rule, for every cell and every hour. The cell senses the levels A, B, C, D and the slopes of B and D.

Relay. Sensed D raises the secretion of B and of D along saturating curves,
qB = 0.004 + 0.212 D/(D + 0.70) + e and qD0 = 0.0004 + 0.214 D/(D + 1.35) + e, with the small term
e = 0.010 clip(C - 1.5, -1, 1) D/(D + 3). C is secreted at 0.15 per hour.

A decision. Before the relay has taken off (D < 0.5) every cell holds A near 1.1 as before,
qA = clip[0.066 + 0.35 (1.1 - A), 0, 1]/1.01. Afterwards the cell weighs its inputs in one balance,

    u = B + 4.2 C - 2.2 D - 1.8 |grad B| - 8.5 |grad D|,     T = 1/(1 + exp(-(u + 5)/5)),

and secretes qA = 0.16 T max(0, 1 - A/1.6). B and C raise A secretion, D and steep slopes of B or D lower
it, and A lowers its own secretion in proportion.

D secretion in the patch. The same T lowers D secretion, qD = qD0 (1 - 0.35 T) once D >= 0.5, so cells
that make A make a third less D.

Every secretion q is released from a store with a fixed supply (release + decay = 1 per hour,
release = q/supply), so the amount released follows q within the hour.

Changes from the previous rule (the guide policy `_patch` in feedback/other_models.py), each with the
measurement on the neural policy that it answers. Constants marked "fit" come from one least-squares fit of
qA to the mean neural A secretion on 30,000 recorded cell-hours and on two-input probe grids (B, D, C and A
readings and the two slopes) of 6,000 mature cell-hours. None was set against the task score.

1. A linear balance replaces the B:D ratio discounted by normalized slopes. With B, D and their slopes all
   multiplied by 0.25, 0.5, 1, 2 and 4, cells 1.0 to 1.5 from the center secrete 0.200, 0.092, 0.025,
   0.009 and 0.005 A per hour in the neural policy. A ratio rule gives the same secretion at every factor.
   Weights and switch (4.2, 2.2, 1.8, 8.5, half point -5, width 5): fit.
2. C enters the A decision. Neural A secretion rises from 0.009 to 0.073 as sensed C goes from 0 to 5, and
   with C hidden from the A decision the neural patch radius falls from 1.31 to 0.72. The previous rule did
   not read C (radius 1.30 in both cases).
3. Weaker, proportional feedback after take-off. Neural A secretion falls from 0.163 to 0.051 as A goes
   from 0 to 1 in mature core cells (slope 0.11, previous rule 0.35), and its slope scales with the output.
   Amplitude 0.16 and intercept 1.6: fit. The early branch keeps the previous gain, which matches the
   neural response of cells that sense D < 0.3 (0.27, 0.12 and 0.05 at A = 0.8, 1.0 and 1.2, rule 0.17,
   0.10 and 0.03).
4. A is released from a kept store, as B, C and D already were. The neural policy holds A production near
   0.1 to 0.17 and store decay near 0.5 to 0.8, and sets secretion by the release fraction (0.03 outside the
   patch, 0.27 in its core). The previous rule emptied the store every hour, which delayed its response and
   contributed to the overshoot after a washout (peak 1.69, neural 1.04).
5. Cells that make A make less D. Neural D secretion is 0.13 per hour in the patch core and 0.19 outside,
   and falls from 0.20 to 0.09 as the B reading of patch cells goes from 0.5 to 2 times the sensed value.
   When the D secretion decision reads half the B, the neural patch radius falls from 1.31 to 0.99.
   Relative to the previous relay it is 1.07 (1 - 0.35 T) on recorded cell-hours, which sets 0.214 and
   0.35. The previous rule secreted D uniformly.
"""

RELEASE_SUPPLY = (.8, .42, .35, .42)        # store supply of A, B, C, D
AMPLITUDE, CEILING = .16, 1.6                # mature A secretion at T = 1 and A = 0, and the A level that stops it
C_WEIGHT, D_WEIGHT, B_SLOPE_WEIGHT, D_SLOPE_WEIGHT = 4.2, 2.2, 1.8, 8.5
HALF, WIDTH = -5., 5.                        # balance at which T = 1/2, and the scale of the switch
DENT = .35                                   # fraction by which a cell with T = 1 lowers its D secretion
RELAY_START = .5                             # D level above which the balance is used


def _release(flux, stocks):
    """Secretion q per hour from a store with fixed supply: release + decay = 1, release = q/supply."""
    import jax.numpy as jnp
    flux = jnp.stack(flux, axis=1)
    supply = jnp.broadcast_to(jnp.asarray(stocks), flux.shape)
    release = jnp.clip(flux/supply, 0., 1.)
    surface = jnp.zeros((flux.shape[0], 2), dtype=flux.dtype)
    return dict(surf_prod=surface, surf_decay=jnp.ones_like(surface),
                sec_prod=supply, sec_decay=1. - release, sec_release=release)


def balance(b, c, d, slope_b, slope_d):
    """What favors A secretion (B, C) minus what opposes it (D, steep slopes of B and D)."""
    return b + C_WEIGHT*c - D_WEIGHT*d - B_SLOPE_WEIGHT*slope_b - D_SLOPE_WEIGHT*slope_d


def actions(cell_type, obs, tf, rec, key):
    import jax.numpy as jnp
    a, b, c, d = (jnp.maximum(obs[:, i], 0.) for i in (6, 9, 12, 15))
    slope_b = jnp.linalg.norm(obs[:, 10:12], axis=1)
    slope_d = jnp.linalg.norm(obs[:, 16:18], axis=1)
    started = d >= RELAY_START
    permit = 1./(1. + jnp.exp(-(balance(b, c, d, slope_b, slope_d) - HALF)/WIDTH))
    # Relay: sensed D raises B and D secretion. Cells that make A lower their D secretion.
    mature_c = jnp.clip(c - 1.5, -1., 1.)*d/(d + 3.)
    qb = .004 + .212*d/(d + .70) + .010*mature_c
    qd = (.0004 + .214*d/(d + 1.35) + .010*mature_c)*(1. - DENT*jnp.where(started, permit, 0.))
    qc = jnp.full_like(c, .15)
    # A secretion: a fixed target with strong feedback before the relay, the balance with proportional feedback after.
    early = jnp.clip(.06*1.1 + .35*(1.1 - a), 0., 1.)/1.01
    mature = AMPLITUDE*permit*jnp.clip(1. - a/CEILING, 0., 1.)
    qa = jnp.where(started, mature, early)
    return _release((qa, qb, qc, qd), RELEASE_SUPPLY)
