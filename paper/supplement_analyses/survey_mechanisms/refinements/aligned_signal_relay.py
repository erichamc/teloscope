# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Signal relay: the relay rule with the resting response of the trained policy.

The rule. A cell senses the inlet cue I (0 or 1, zero outside the first row) and the slope g of
extracellular A along the inlet-to-outlet axis (g < 0: more A behind the cell than ahead of it). One gate
sets the cell's A rates for the next hour:

    e = max(-g, 0)                      excess of A behind the cell over A ahead of it, per row spacing
    H = e^3/(0.05^3 + e^3)              closed at balance, half open at an excess of 0.05
    export    = I + (1 - I) H
    synthesis = I + (1 - I) (0.32 + 0.68 H)
    store decay = 0.62 per hour

The cue opens the first row. An excess of A behind a cell opens it. The gate reads the difference, so A
from the row ahead, or the cell's own A held by the outlet wall, offsets the A behind and closes it.

Two changes from the guide rule (feedback/clocks.py, `relay`, H = sigmoid((-g - 0.048)/0.025), basal
synthesis 0.18). Both constants come from the open-loop probe of the trained policy on recorded resting
cell states (A level below 0.5, the A slope replaced, the other inputs as recorded: panel D of the task
page). Neither was set against the task score.

1. Shape of the gate. The trained policy's mean export is 0.94, 0.77, 0.30, 0.07 and 0.02 at slopes of
   -0.2, -0.08, -0.04, -0.02 and 0. The guide rule's logistic gate left export 0.13 open at zero slope.
   That made the resting sheet unstable (loop gain 3.1, against 0.40 for the trained policy): it fired
   fronts every 23 h with no cue and scored the same with the cue hidden. A Hill function of the excess
   is closed at balance, so the resting sheet has zero loop gain. A least-squares fit to the probe gives
   a half-opening excess of 0.053 and a Hill coefficient of 2.7 (0.052 and 3.1 with a free ceiling of
   0.96). The rule uses 0.05 and 3.
2. Basal synthesis 0.18 -> 0.32, the trained policy's synthesis at zero slope in the same states. The
   resting store rises from 0.38 to 0.52 (trained sheet with no cue: 0.49), so a row releases sooner once
   its gate opens.

Unchanged: store decay 0.62 per hour (probed 0.57 at zero slope in the same states).

Left out on purpose (see aligned_signal_relay.md): the trained policy also reads the A level. A cell that has
released keeps its export partly open until the slope turns positive, and lowers its synthesis. Adding
the first response alone made corner cells of the first row lock on and start second fronts. Adding both
took nine constants and still did not reproduce the effect of hiding positive slopes. In the trained
sheet that effect acts on release driven by the other ligands, which this rule does not have.
"""
import jax.numpy as jnp

HALF, HILL, BASAL, STORE_DECAY = .05, 3, .32, .62


def actions(cell_type, obs, tf, rec, key):
    cue = jnp.clip(obs[:, 18], 0., 1.)
    excess = jnp.maximum(-obs[:, 8], 0.)
    gate = excess**HILL/(HALF**HILL + excess**HILL)
    synthesis = cue + (1. - cue)*(BASAL + (1. - BASAL)*gate)
    export = cue + (1. - cue)*gate
    n = obs.shape[0]
    zero = jnp.zeros((n, 4), dtype=obs.dtype)
    surface = jnp.zeros((n, 2), dtype=obs.dtype)
    return dict(surf_prod=surface, surf_decay=surface, sec_prod=zero.at[:, 0].set(synthesis),
                sec_decay=zero.at[:, 0].set(STORE_DECAY), sec_release=zero.at[:, 0].set(export))
