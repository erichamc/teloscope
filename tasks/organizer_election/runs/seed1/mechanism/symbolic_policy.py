# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Organizer election, revised to work the way the trained policy works.

The rule. Organizers make D, which spreads through the niche. Non-organizers take D up. A non-organizer claims
rarely, a little less often where D is high. An organizer withdraws when the D slope where it sits exceeds a
threshold, and the threshold rises with the surface ligand on the two cells it touches. Non-organizers make that
surface ligand and lose it fast, unless they sit next to an organizer: there D is high and steep and the ligand
they touch is one-sided, because organizers carry none, and they lose it slowly. An organizer that has held its
place for some hours is therefore flanked by ligand-rich neighbors and stays. A newcomer is not, and withdraws on
the slope of the incumbent's D.

    non-organizer   claim            c = 0.0014 + 0.005/(1 + D/0.09) per hour
                    D                synthesis 0.005, release 0.8, uptake 0.43
                    surface ligand   synthesis 0.5, decay k = 0.55 - 0.43 S[(D + 2.6 g + 1.9 n - 1.47)/0.58]
    organizer       withdraw         q = S[(g - 0.007 - 0.50 C)/0.020] per hour
                    D                synthesis 0.48, release 0.8, no uptake
                    surface ligand   none

D is the sensed level and g the magnitude of its gradient. C is the surface ligand summed over touching cells
(mean of the two ligand channels) and n how one-sided that contact is (0 even, 1 one neighbor only). S is the
logistic function. Both surface channels carry the same ligand.

Changes from refinements/organizer.py, each with the measurement on the trained policy that prompted it.
Constants come from the trained policy's recorded decisions (development worlds 79301 to 79312) or from probes
of it. None was set against the task score. Details in aligned_organizer_election.md.

1. Withdrawal no longer divides the slope by 1 + 3 D. At a slope of 0.08 the trained policy withdraws at 16%
   per hour at D = 0.1 and 13% at D = 0.7, where the old rule gave 56% and 19%.
2. Withdrawal reads contact. A newcomer given the incumbent's contact reading withdraws at 28% instead of 58%
   per hour, and holding contact at an incumbent's value lowers one-organizer niche-hours from 62% to 46%.
   Threshold and width are the logistic regression of the recorded withdrawal probability on slope and contact
   (9,135 organizer-hours). There is no floor and no plateau.
3. Non-organizers make the surface ligand and keep it next to an organizer. Synthesis is the recorded mean.
   Decay is fitted to the trained policy's ratio of decay to synthesis over a grid of D level, D slope and
   one-sidedness of contact. Organizers make none (the trained organizer holds ligand A at a tenth of a
   non-organizer's level and ligand B at the resting level).
4. The claim probability falls from 0.64% to 0.19% per hour with D instead of from 1.2% to 0.01%. Fitted to the
   recorded claim probability by sensed D (156,753 cell-hours).
5. Non-organizers take D up at 0.43 (recorded mean) and organizers not at all (recorded median 0.001), in place
   of 0.02 for both. The D level around an established organizer then falls from 0.55 to 0.12 across the ring
   (trained policy 0.54 to 0.10, old rule 0.51 to 0.20).
"""
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    d, slope = obs[:, 5], obs[:, 11]
    contact, onesided = (obs[:, 0] + obs[:, 1])/2, obs[:, 6]
    surface = jnp.zeros((len(obs), 2), dtype=obs.dtype)
    soluble = jnp.zeros((len(obs), 4), dtype=obs.dtype)
    if cell_type == "A":
        source, uptake = .005, .43
        switch = .0014 + .005/(1 + d/.09)
        lose = .55 - .43*sigmoid((d + 2.6*slope + 1.9*onesided - 1.47)/.58)
        made, lost = surface + .5, surface + lose[:, None]
    else:
        source, uptake = .48, 0.
        switch = sigmoid((slope - .007 - .50*contact)/.020)
        made, lost = surface, surface
    return dict(surf_prod=made, surf_decay=lost,
                sec_prod=soluble.at[:, 3].set(source), sec_decay=soluble,
                sec_release=soluble.at[:, 3].set(.8),
                field_endocytosis=soluble.at[:, 3].set(uptake),
                p_differentiate=jnp.stack((1-switch, switch), axis=1))
