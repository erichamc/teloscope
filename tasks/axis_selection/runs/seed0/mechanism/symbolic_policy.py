# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Axis selection: the onset rule with the contact reading of the neural policy.

A cell senses A, C and D and the contact sums of two surface markers on the cells it touches. A switch
reads F(D) (A - 1.9 C + 2.52 (1 - 2 f)), where f is the share of the neighbors' surface that shows the
inactive state. The switch sets the co-release of A and C. Every cell displays the first marker at a
constant level, so its contact sum counts the neighbors. A cell displays the second marker when its
switch is off. D is released fastest while A is scarce and sustains itself.

Changes from refinements/axis_onset.py, each answering a departure measured on the neural policy
(study record: aligned_axis_selection.md).

1. The first marker no longer reports the active state. It is displayed at a constant level. In the
   neural policy its level varies less than twofold with A (0.98 to 1.88), while the second marker falls
   sixfold (24.7 to 4.4), and the pole survives when every cell reads the tissue-mean first marker (late
   contrast 2.60 against 2.81) but not the tissue-mean second marker (0.20).
2. The state of the neighbors is read from the second marker alone, as its share f = V / (2 U) of the
   neighbor count U. 2 is the ratio of the two displays, so f is the true inactive share.

With markers at steady state the contact term equals that of the previous rule. The random first-hour
marker of the previous rule is gone: before any marker is displayed the contact term is zero. Everything
else (the D window F, the weight of C, the release law, the D supply, the noise) is unchanged.
"""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid

COUNT = .5                 # display of the first marker, per hour (level 0.5)


def actions(cell_type, obs, tf, rec, key):
    count, inactive, a, _, c, d = obs.T
    # Share of the neighbors' surface that shows the inactive state. Zero before any marker is displayed.
    share = inactive / jnp.maximum(count/COUNT, 1.e-6)
    contact = jnp.where(count > 0, 2.52*(1 - 2*share), 0.)
    # Recruitment is strongest at intermediate D. The same gain increases
    # sensitivity to a local imbalance and the available source range.
    recruitment = (d**3 / (1.1**3 + d**3)) / (1 + (d/4.)**4)
    gain = 1 + 1.4*recruitment
    drive = gain*(a - 1.9*c + contact)
    noise = (.28 + jnp.exp(-d)) * jax.random.normal(key, a.shape)
    active = sigmoid(.8*drive + noise)
    # A young sheet can seed D before appreciable A accumulates. Later,
    # positive feedback from D itself maintains competence to polarize.
    competence = sigmoid(10*(d-.50))
    d_source = .001 + .48*sigmoid(6*(.55-a)) + .35*competence
    # A first packet can be amplified while local A is scarce. After A builds
    # up, continued contrast requires the D-supported source state.
    responsive = competence + (1-competence)*jnp.exp(-a/.4)
    source = .14 + (.02 + .36*gain*active - .14)*(.25 + .75*responsive)
    soluble = jnp.stack((source, jnp.zeros_like(a), source, d_source), axis=1)
    surface = jnp.stack((COUNT*jnp.ones_like(a), 1 - active), axis=1)
    return dict(surf_prod=surface, surf_decay=jnp.ones_like(surface),
                sec_prod=soluble, sec_decay=jnp.zeros_like(soluble).at[:,3].set(1.), sec_release=jnp.ones_like(soluble))
