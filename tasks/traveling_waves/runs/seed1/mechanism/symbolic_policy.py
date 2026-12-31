# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Traveling waves: a store with two gates timed by the D slope, and D exported at high A.

The rule in words. Each cell loads an internal A store and exports it. Local A, which reports the cell's own
recent output, lowers loading and raises export. The slope of D along one fixed axis of the sheet raises both.
A cell exports D when local A is above 6, so each A pulse leaves D behind, and D is higher on the side from
which a crest approaches. That slope fires the next cells. D is loaded at a constant rate and taken up above a
D level of 7.2. The rule reads sensed A, sensed D and the D gradient.

Change from refinements/wave.py, with the evidence on the trained (neural) policy.

The C threshold is removed, and with it the C store. The earlier rule exported C when A was scarce and counted
C above 0.84 as extra A at A loading, A export and D export. The neural policy has no such threshold: over
sensed C from 0 to 1.6 its A export rises smoothly from 0.34 to 0.52 and its A loading rises from 0.64 to 0.84,
where the earlier rule stepped export up and loading down. Holding its C reading at those actions changes its
period by 0.25 h intact and by 0.20 h at 60% A supply, against 0 h and 6.6 h in the earlier rule (12 matched
worlds). No action of the revised rule reads C, so the rule no longer makes C. Without the threshold the intact
wave and every cut of the D slope and of A are as before. At reduced A supply, a condition outside the task,
the rule now slows where the neural policy speeds up.

The gates of the A store and the D store are unchanged. A graded D export fitted to the neural response was
tested and not adopted (refinements/aligned_traveling_waves_graded_D.py, record in refinements/aligned_traveling_waves.md).
"""
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    a, d = obs[:, 6], obs[:, 15]
    slope = .556*obs[:, 17] - .831*obs[:, 16]
    level = (a-5)/6.5
    a_source = sigmoid(6*(1.15*slope-level+.30))
    a_export = sigmoid(4*(.85*slope+level-.05))
    d_export = sigmoid(2.5*(a-6))
    zero = jnp.zeros_like(a)
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    return dict(
        surf_prod=surface, surf_decay=surface,
        sec_prod=jnp.stack((a_source, zero, zero, .43+zero), axis=1),
        sec_decay=jnp.stack((.002+zero, zero, zero, .08+zero), axis=1),
        sec_release=jnp.stack((a_export, zero, zero, d_export), axis=1),
        field_endocytosis=jnp.stack((zero, zero, zero, .04*sigmoid(2*(d-7.2))), axis=1),
    )
