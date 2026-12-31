# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Group sizing: the symbolic rule revised to follow the trained policy's motor.

The rule. A cell senses the levels and gradients of three released ligands: A (range 0.3), C (range 1) and D
(range 3.2). It releases A at a constant rate. The levels of C and D form one crowding variable
z = (C/1.1 + D/2)/2, which closes a gate h = 1/(1 + (z/0.95)^4) on the synthesis and export of C and D and
opens their store turnover, so a crowded cell releases less of both. The cell moves up the summed gradient
u = grad D + grad C + 0.1 grad A at a speed 0.2 G |u|/(0.4 + |u|), where the brake G = 1/(1 + (z/1.3)^4)
slows it where C and D are high.

Changes from the previous rule (finite_groups in the guide's feedback/motion.py). The release gate is
unchanged. Every motor constant is set from one probe: the velocity command of the trained policy on 3,000
recorded cell states, averaged over the eight symmetries of the square (which leaves its tissue unchanged)
with the contact inputs at zero, as they are for a cell of this rule (R^2 = 0.97; the previous motor 0.92).
No constant was set against the task score.

1. One saturating response to the summed gradient, half-maximal at 0.4 per length. The previous rule
   saturated each gradient separately at 0.1, so a distant cell approached a group about twice as fast as a
   cell of the trained policy.
2. No handover of steering from the D gradient to the C gradient as C rises. The trained policy shifts the
   other way (the C share of its steering falls as C rises).
3. The brake is a Hill function of z with threshold 1.3, in place of 2/(1 + z): the trained policy's climb
   falls about fourfold from its peak over the probed range of C, and the previous brake less than twofold.
4. No random component of velocity. The sampled command of the trained policy varies by 0.0004 length per
   hour between draws, against the 0.012 of the previous rule.
5. Ligand A: released at 0.09 per hour (the mean commands of the trained policy) and climbed with a tenth
   of the weight of C and D. The previous rule released and read only C and D.

Record: refinements/aligned_group_sizing.md.
"""
import jax.numpy as jnp


def actions(cell_type, obs, tf, rec, key):
    c, d = jnp.maximum(obs[:, 6], 0.), jnp.maximum(obs[:, 9], 0.)
    gradient = lambda x: obs[:, [x + 1, x]]              # observations are (x, y), velocity is (y, x)
    z = (c/1.1 + d/2.)/2
    h = 1/(1 + (z/.95)**4)
    one, zero = jnp.ones_like(c), jnp.zeros_like(c)
    rates = lambda a, c_, d_: jnp.stack((a*one, zero, c_, d_), axis=1)       # ligands A, B, C, D
    synthesis = rates(.25, .07 + .90*h, .02 + .83*h**1.25)
    turnover = rates(.53, .52 - .38*h, .68 - .43*h)
    export = rates(.29, .03 + .82*h, .015 + .69*h**1.5)
    u = gradient(10) + gradient(7) + .1*gradient(1)
    brake = (1/(1 + (z/1.3)**4))[:, None]
    velocity = jnp.clip(.2*brake*u/(.4 + jnp.linalg.norm(u, axis=1, keepdims=True)), -.1458333333, .1458333333)
    surface = jnp.zeros((len(obs), 2), obs.dtype)
    return dict(surf_prod=surface, surf_decay=surface, sec_prod=synthesis, sec_decay=turnover, sec_release=export,
                vel=velocity)
