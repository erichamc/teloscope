# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Positional domains: a cue read once, a leading ligand that is spared from uptake, and C from every cell.

The rule, for one cell and one hourly decision. The cell senses the local levels a, b, c of A, B and C, the
axial slope of C, and the D cue.

1. Program. While the medium is still empty (a + b + c < 0.2) and the cue is present, the cue level picks the
   program: A above 2/3, B between 8/15 and 2/3, C below. At every later decision the leading ligand picks
   it: the largest of a, b and c, where B may compete only if C rises toward the right (slope above 0.025).
   A cell whose leading ligand is C runs program A for the hour with probability
   (1/6) a / (a + 0.1 c + 4 |slope|).
2. Uptake. The cell takes up the two ligands that are not its program at rate 0.65, and none of its own.
3. Release of A and B. Only the program's ligand is made, toward a set level of 1.12 (gain 0.22 per hour),
   and all of it is released. The other of the two is not made and its store is degraded.
4. Release of C. Every cell makes and releases C whatever its program: toward the set level where C is the
   program (gain 0.48 per hour), and at a fixed 0.2 per hour elsewhere.

Changes from refinements/domains.py, each answering a departure measured on the trained policy
(pages/task_positional_domains.py, panels C to M, and refinements/aligned_positional_domains.md):

- The cue is read at the first decision only. domains.py followed the cue for as long as it was present. The
  trained policy answers the cue only while its other inputs are empty: from hour 1 no mean action changes by
  more than 0.05 across the cue range, and raising the sensed cue by 0.08 moves the A to B boundary when
  applied at hour 0 (3.29 to 4.12) and not when applied from hour 1 (3.33). The trained policy has lost half
  of its cue response at a summed level of 0.15 and two thirds at the limit used here, 0.2. Any limit between
  zero and what one hour of this rule's release leaves around a cell (0.4 or more) gives the same tissue.
- C is made by every cell. domains.py made C only where C led. The trained policy releases 0.20, 0.17 and
  0.21 C per cell-hour in the left, middle and right bands and removes it by uptake outside the C band, so
  that without uptake the whole tissue turns to C. The fixed rate 0.2 per hour is that measured release. The
  set level stays inside the C band because a fixed release with no limit fills that band to more than
  twice its target.

Not changed, although the trained policy differs: A and B are still released only where they lead (the
trained policy releases A in the left and middle bands alike). Releasing A from every cell was tested and
rejected, because the right band then falls to A within 20 h of losing the C slope (trained policy: 100 h).

Score it with refinements/aligned_positional_domains_replay.py. pages/tools/score.py does not cover this task.
"""
import jax
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key):
    fields = obs[:, [6, 9, 12]]
    a, b, c = fields[:, 0], fields[:, 1], fields[:, 2]
    slope, cue = obs[:, 13], obs[:, 15]
    instructed = jnp.where(cue > 2/3, 0, jnp.where(cue > 8/15, 1, 2))
    # A rising C field identifies the middle as the inner edge of the C band.
    permitted = fields.at[:, 1].set(jnp.where(slope > .025, b, -1.))
    recalled = jnp.argmax(permitted, axis=1)
    # A released by neighbors can recruit a C cell. A resolved C gradient protects the C program.
    probability = (1.0 / 6.0) * a / jnp.maximum(a + 0.1 * c + 4.0 * jnp.abs(slope), 1e-8)
    recruit = jax.random.uniform(key, a.shape) < probability
    recalled = jnp.where((recalled == 2) & recruit, 0, recalled)
    # The cue writes the pattern into an empty medium. Afterwards the medium is the memory.
    empty = (a + b + c) < .2
    program = jax.nn.one_hot(jnp.where(empty & (cue > .1), instructed, recalled), 3)
    # Concentrations and the set level are in native field units.
    toward = jnp.clip(jnp.array([.22, .22, .48]) * (1.12 - fields), 0., 1.)
    made = program.at[:, 2].set(1.)
    synthesis = (program * toward).at[:, 2].set(jnp.where(program[:, 2] > 0, toward[:, 2], .2))
    return dict(sec_prod=synthesis, sec_decay=1. - made, sec_release=made,
                field_endocytosis=.65 * (1. - program),
                surf_prod=jnp.full((len(obs), 2), .5), surf_decay=jnp.full((len(obs), 2), .5))
