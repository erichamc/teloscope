# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rod growth: selective erosion of exposed neighborhoods, with the division decision of the trained policy.

The rule in words. Every cell makes four ligands (A most local, D broadest) and shifts production from B and C
toward A where its B gradient is turned clockwise from its A gradient. Broad, long-lived D permits death and
short-lived C from neighbors opposes it. Among permitted cells, death falls on those with a steep A gradient
(neighbors on one side), is offset by a steep B gradient, and is raised where the B gradient is turned
clockwise from the A gradient. A cell proposes division when its A gradient points along a steep B gradient.
A D gradient along the B gradient and a high B level oppose the proposal.

Change from the previous rule (rod_gradient.py). Only the division decision changed. Death and production
are the previous rule's, line for line.

    previous  p_div = (0.13 + 0.87 m) [0.005 + 0.975 s((0.35 A.B + 1.1 (b - 7 g + 5) - 2)/2)],  m = s((B - 8 C - 3)/2)
    revised   p_div = s(0.12 A.B - 0.071 B.D + 0.115 b - 0.103 B - 0.256)

with s the logistic function, A.B and B.D the dot products of the A and B and of the B and D gradients, b and g
the sizes of the B and D gradients, and B, C levels. Each difference answers a response measured on the neural
policy (pages/analysis/study_protuberance_formation.py, 6,000 recorded states with one input replaced):

- B level. The previous proposal rose with B through m (11% at B = 8, 79% at B = 44). The neural proposal
  falls (72% to 25%). The factor m is removed and B enters with a negative weight.
- A gradient. The neural policy proposes division only at a steep A gradient (0.5% at size 0, 73% at 7). The
  previous proposal stayed between 54% and 65% because its constant offset saturated the logistic. The offset
  is removed, so the alignment term A.B carries the response.
- D gradient. The previous rule subtracted 7 g whatever the direction of the D gradient. The neural policy
  responds to the component of the D gradient along the B gradient (B.D).
- C level. The previous proposal fell from 79% to 10% over C = 0.5 to 6 through m. The neural proposal falls
  from 47% to 33%. No C term remains.

The five constants are the maximum-likelihood logistic fit to the exact division probability of the neural
policy on 80,000 states: 20,000 recorded states from each of the neural tissue and the tissue of the previous
rule (worlds 67201 to 67212, hours 24 to 255), and the same states with every level and every gradient size
and direction perturbed (pages/analysis/fit_protuberance_formation.py). They were fixed before any tissue was simulated and were
not tuned against the task score. Record: aligned_protuberance_formation.md.
"""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid


def actions(cell_type, obs, tf, rec, key):
    # Native SO(2) ordering: two surface signals, then secreted ligands A through D.
    contact, imbalance = obs[:, 0], obs[:, 6]
    b, c, d = obs[:, 3], obs[:, 4], obs[:, 5]
    contact_dot_d, a_dot_b, b_dot_d = obs[:, 16], obs[:, 21], obs[:, 25]
    turn = obs[:, 36] - 2. * obs[:, 40]  # (A × B) − 2(B × D)
    gradient_a, gradient_b = obs[:, 8], obs[:, 9]
    local_slope = gradient_b - 7. * obs[:, 11] + 5.
    thinning = sigmoid((b - 8. * c - 3.) / 2.)

    # Division: the A gradient along a steep B gradient permits it. The D gradient along the
    # B gradient and the B level oppose it. Constants from the neural policy (see the docstring).
    division = sigmoid(.12 * a_dot_b - .071 * b_dot_d + .115 * gradient_b - .103 * b - .256)

    # Short-range A gradients cancel when neighboring sources surround a cell.
    no_contact = contact < 1.e-5
    exposure = jnp.where(no_contact, 1., imbalance)
    chemical_license = sigmoid((d - 3.8 * c - 2.) / .75)
    directional_loss = .65 * thinning * sigmoid((.32 * turn - .75 * local_slope) / .8)
    directional_loss *= chemical_license
    contact_gate = sigmoid((exposure - .5) / .13)
    slope_gate = sigmoid((gradient_a - 3.) / .55)
    flank_loss = directional_loss * (.08 + .92 * contact_gate) * (.08 + .92 * slope_gate)

    # A steep short-range gradient against a shallow B background can also
    # expose a cell to death when the fast protective field has receded.
    expected_slope = .22 * gradient_b + 2.05
    excess_slope = sigmoid((gradient_a - expected_slope) / .32)
    death = flank_loss + .46 * thinning * chemical_license * excess_slope
    death = jnp.minimum(1., death + .22 * no_contact * thinning)
    death *= sigmoid((d - 10.5) / 1.5)

    # Relative gradient direction shifts source activity between A and B/C.
    # D production responds to the direction of neighbors relative to rising D.
    bias = jnp.tanh(turn / 10.)
    production = jnp.stack((.54 + .15*bias, .43 - .15*bias, .50 - .09*bias,
                            .49 + .09*jnp.tanh(contact_dot_d - .5)), axis=-1)
    basal = jnp.asarray((.035, .20, .04, .10), dtype=obs.dtype)
    production *= basal + sigmoid(2. * (b - 2.3))[:, None] * (1. - basal)

    def rates(values):
        return jnp.broadcast_to(jnp.asarray(values, dtype=obs.dtype), (len(b), len(values)))

    divide_key, die_key = jax.random.split(key)
    return dict(surf_prod=rates((.5, 0.)), surf_decay=rates((.5, 1.)),
                sec_prod=production, sec_decay=rates((.5,) * 4), sec_release=rates((.5,) * 4),
                p_birth=jax.random.bernoulli(divide_key, division)[:, None],
                p_die=jax.random.bernoulli(die_key, death)[:, None])
