# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Stem proportioning, rule aligned with the trained policy: a fast inhibitor C joins the slow pair B and D.

The rule in words. Every cell supplies three ligands. B is local and long-lived, D is broad and long-lived,
and C is local and short-lived (it is cleared in 5 h, B and D in 50 h). A stem commands division with a
probability that local B raises and that D and C lower. One unit of B offsets 0.235 units of D, and one
unit of C counts as 0.9 units of D. The daughter is a stem with a probability that falls as D rises, and
otherwise takes either terminal fate with equal odds. Supply of every ligand falls as D rises.

    P(division) = sigmoid[(4.4 + 0.235 B - D - 0.9 C)/(0.28 + 0.007 B)]
    P(stem daughter) = 0.05 + 0.75/[1 + (D/2.6)^3]
    supply: synthesis, degradation and export of B, C and D interpolated between a low-D and a high-D set
            by the maturity m = clip((D - 2)/10, 0, 1)

Changes from the guide rule (feedback/lineage.py, `_stems`), each with the departure it answers.

1. Cells supply C, and C lowers the division probability (new term). The guide rule made no C. In the
   trained policy the division logit of mature stems falls by 2.3 per unit of C and by 2.4 per unit of D
   (open-loop, 12 recorded native worlds). Hiding C from the division command raises the trained tissue from
   95 to 127 terminal cells, and stopping C release does the same (12 worlds). C at stems falls from 2.1
   to 1.4 within 16 h of the loss of half the terminal cells, when D has fallen from 12.9 to 11.4. Holding
   the C read by division at its level before the loss lengthens the recovery of the trained tissue from 39
   to 59 h, close to the 65 h of the guide rule. The fast inhibitor is what made the trained tissue recover
   faster.
   Supply constants are the mean native commands for C of each cell type in hours 0-63 and 256-511 of the
   12 recorded worlds, the same statistic that the guide rule uses for B and D.
2. Threshold and width of the division response (constants). With B, C and D of each recorded stem state
   replaced independently by the values of other recorded states, a least-squares fit of the law above to
   the division probability of the trained policy (72,000 states, exchange rate of B held at the bath value
   0.235) gives 4.38, 0.92, 0.275 and 0.007, rounded here. At the C of mature tissue (1.95) the threshold
   is 2.6 + 0.235 B, against 2.35 + 0.235 B in the guide rule. The guide rule's width, 0.50 + 0.006 B, was
   measured across stems in a bath and included their spread in C.

Nothing is tuned against the task score. The renewal curve, the fair fate choice, the supply of B and D,
and the inputs the rule ignores (contact, ligand A, gradients) are unchanged.
"""
import jax
import jax.numpy as jnp

B, C, D = 9, 12, 15
# (synthesis, degradation, export) of B, of C and of D: at low D, then at high D.
SOURCES = {
    "SC": ((.63, .40, .68, .53, .42, .58, .57, .58, .66), (.68, .43, .70, .47, .50, .56, .56, .62, .61)),
    "A": ((.74, .27, .64, .50, .55, .42, .56, .50, .61), (.53, .36, .53, .40, .52, .36, .43, .53, .51)),
    "B": ((.63, .35, .54, .53, .50, .54, .46, .62, .44), (.57, .37, .49, .48, .45, .49, .39, .60, .41)),
}


def division(b, c, d):
    return jax.nn.sigmoid((4.4 + .235*b - d - .9*c)/(.28 + .007*b))


def stem_share(d):
    return .05 + .75/(1. + (d/2.6)**3)


def actions(cell_type, obs, tf, rec, key):
    b, c, d = (jnp.maximum(obs[:, j], 0.) for j in (B, C, D))
    maturity = jnp.clip((d - 2.)/10., 0., 1.)
    low, high = (jnp.asarray(v, dtype=obs.dtype) for v in SOURCES[cell_type])
    rates = low + maturity[:, None]*(high - low)
    empty = jnp.zeros_like(d)
    tile = lambda values: jnp.tile(jnp.asarray(values, dtype=obs.dtype), (len(obs), 1))
    result = {"surf_prod": tile([0., 0.]), "surf_decay": tile([1., 1.])}
    for i, name in enumerate(("sec_prod", "sec_decay", "sec_release")):
        result[name] = jnp.stack((empty, rates[:, i], rates[:, i + 3], rates[:, i + 6]), axis=1)
    if cell_type == "SC":
        share = stem_share(d)
        terminal = (1. - share)/2.
        result.update(p_birth=jax.random.bernoulli(key, division(b, c, d))[:, None].astype(jnp.float32),
                      p_die=empty[:, None], p_differentiate=jnp.stack((share, terminal, terminal), axis=1))
    return result
