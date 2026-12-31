# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Scale-dependent gradient: the guide rule with its gains set from the probed responses of the trained policy.

The rule in words. A growing cell releases the four ligands at hourly rates that are linear in what it senses.
D above a threshold level raises the release of D and of A. A steeper fall of D away from the wall lowers both.
A lowers both, and its own release most. C raises A release. B, which builds up as the sheet ages, lowers D
release, so a young sheet releases more D. B is released at a constant rate and C mostly by young cells. The
source cells at the wall release A, less when A is high, and a little D.

    Dt  = max(D, 7)
    qA  = 0.081 + 0.027 (Dt - 10.2) + 0.045 (Dx + 1) - 0.154 (A - 0.73) + 0.021 (C - 1.1)
    qD  = 0.159 + 0.0215 (Dt - 10.2) + 0.074 (Dx + 1) - 0.069 (A - 0.73) + 0.45 / (1 + (B/4)^2)
    qB  = 0.225,   qC = 0.19 + 0.42 / (1 + (B/4)^2)
    source cell: qA = 0.130 - 0.09 (A - 1.2) + 0.035 / (1 + (B/4)^2),  qB = 0.04,  qC = 0.27,
                 qD = 0.095 + 0.26 / (1 + D^2)

Dx is the D slope along the growth axis. Each release is clipped to [0, p] with store production
p = (0.7, 0.5, 0.8, 0.8) for the growing cell and (0.7, 0.4, 0.75, 0.8) for the source cell. The store decays
at 1 - q/p, so the amount released in an hour is q.

Changes from the guide rule (other_models._sheet), each with the measured departure that it answers. Gains are
set so that the mean release of the rule, probed like the trained policy on 2,000 recorded states of growing
cells (hours 96 to 256) with one input replaced, has the slope of the trained policy over the natural range of
that input. Intercepts give the rule the mean release of the trained policy on the same states. No constant was
set against the task score. refinements/aligned_scale_dependent_gradient.md gives the numbers.

1. A release per unit D, 0.014 to 0.027, and per unit A, -0.0875 to -0.154 (probed slopes 0.024 and -0.117;
   the coefficients are larger because release is clipped at zero in part of the states). With the
   feedback cut, the profile error of the trained policy rose from 0.11 to 0.26 and that of the guide rule from
   0.14 to 0.15. The revised rule gives 0.14 to 0.22.
2. D release per unit D, 0.014 to 0.0215, and per unit A, -0.065 to -0.069.
3. The slope relative to C, clip(Dx/(C + 0.2), -3, 1), is removed from both releases. The slope response of
   the trained policy does not change with C (0.047 and 0.049 per unit slope at C = 0.6 and 2.6 for A release).
   One linear slope term remains in each release, 0.045 and 0.074, and C adds to A release at 0.021.
4. The two terms that raised A release in a young sheet are removed. A release of the trained policy does not
   respond to B (0.082 to 0.085 over B from 0 to 16).
5. The D level acts above a threshold of 7. Below it the probed D release of the trained policy is flat, and a
   floor-and-ramp fit to its D responses puts the threshold at 6.75 (A release) and 7.5 (D release). Without
   the threshold a young sheet, where D is below 7, would release no A at the corrected gain.
6. The young-sheet term of D release, 0.08/(1 + (B/4)^2) - 0.004 (B - 13.3), becomes 0.45/(1 + (B/4)^2). The
   amplitude gives the rule the mean D release of the trained policy on recorded young states (hours 16 to
   48, 0.40 per hour, guide rule 0.26). Its slope over B from 8 to 15 is then -0.0083 (trained policy -0.0081).
7. Source cells: A release per unit A, -0.035 to -0.09 (probed slope over A from 0.9 to 1.5).
"""
import jax.numpy as jnp

D_THRESHOLD = 7.
SUPPLY = {"A": (.7, .5, .8, .8), "S": (.7, .4, .75, .8)}


def _rate_actions(flux, stocks):
    """Release each ligand at the given hourly amount from a store held at its production rate."""
    flux = jnp.stack(flux, axis=1)
    supply = jnp.broadcast_to(jnp.asarray(stocks), flux.shape)
    release = jnp.clip(flux/supply, 0., 1.)
    surface = jnp.zeros((flux.shape[0], 2), dtype=flux.dtype)
    return dict(surf_prod=surface, surf_decay=jnp.ones_like(surface),
                sec_prod=supply, sec_decay=1. - release, sec_release=release)


def actions(cell_type, obs, tf, rec, key):
    a, b, c, d = (jnp.maximum(obs[:, i], 0.) for i in (6, 9, 12, 15))
    slope = obs[:, 16]                      # D slope along the growth axis
    young = 1./(1. + (b/4.)**2)             # 1 in a new sheet, 0.08 once B has built up
    if cell_type == "S":
        release_a = .130 - .09*(a - 1.2) + .035*young
        release_d = .095 + .26/(1. + d**2)
        return _rate_actions((release_a, jnp.full_like(d, .04), jnp.full_like(d, .27), release_d), SUPPLY["S"])
    level = jnp.maximum(d, D_THRESHOLD) - 10.2
    release_a = .081 + .027*level + .045*(slope + 1.) - .154*(a - .73) + .021*(c - 1.1)
    release_d = .159 + .0215*level + .074*(slope + 1.) - .069*(a - .73) + .45*young
    return _rate_actions((release_a, jnp.full_like(d, .225), .19 + .42*young, release_d), SUPPLY["A"])
