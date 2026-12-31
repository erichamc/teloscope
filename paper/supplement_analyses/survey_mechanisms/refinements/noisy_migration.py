# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Noisy migration: the symbolic policy, two soluble guidance signals with regulated synthesis and local recapture.

The rule. A cell senses the steady attractant of the source (A), the ligands B and D that the group itself releases,
and surface contact.

1. Switches. The local A level h, raised by the variation of A over one grid cell, drives two saturating switches:
   F = s^n / (s^n + (K + k d)^n), s = h + basal + g b, with b and d the levels of B and D.
2. Recapture. Endocytosis of B and D is high where the switch is off and low where it is on, so B and D accumulate
   near the source. B further lowers its own uptake. A is taken up at a fixed rate.
3. Chemistry. Synthesis, decay and release of B and D are linear in the switches and in the saturated levels of B and D.
4. Steering. The cell climbs D and, more weakly, B, each with a saturating response, and backs away from contacts.

The equations and constants are in math/noisy_migration.md. Every constant is fixed. The revisions tested for this
rule were rejected (aligned_noisy_migration.md).
"""
import jax
import jax.numpy as jnp

# Switch and uptake of B and D: basal drive, gain of B, half point, gain of D, exponent; uptake baseline, gain of the
# switch, gain of B; spread of the uptake drive.
B_SWITCH = [.217, .124, .266, .765, 2.663, .64, 4.886, 1.054, 1.594]
D_SWITCH = [.002, 0., .243, .405, 1.526, -.768, 3.62, 0., 2.574]
STORAGE = {
    "B_synthesis": {"baseline": .422, "F_B": .216, "B": .047, "D": -.015},
    "D_synthesis": {"baseline": .497, "F_D": .161},
    "B_decay": {"baseline": .441, "F_B": -.2, "B": -.029, "D": .166},
    "D_decay": {"baseline": .408, "F_D": -.169, "B": .065, "D": .13},
    "B_release": {"baseline": .498, "F_D": .179, "D": -.029},
    "D_release": {"baseline": .502, "F_D": .132, "B": .046, "D": 0.},
}


def switch(h, b, d, parameters):
    basal, b_gain, half, d_gain, exponent = parameters[:5]
    stimulus = (h + basal + b_gain*b)**exponent
    return stimulus / (stimulus + (half + d_gain*d)**exponent)


def uptake_center(gate, b, parameters):
    baseline, gate_gain, b_gain = parameters[5:8]
    return baseline - gate_gain*gate - b_gain*b/(1+b)


def chemistry(obs):
    # The variation of A over one grid cell also reports how close the source is.
    h = obs[:, 6] + (10/64) * jnp.linalg.norm(obs[:, 7:9], axis=1)
    b, d = obs[:, 9], obs[:, 15]
    fb, fd = switch(h, b, d, B_SWITCH), switch(h, b, d, D_SWITCH)
    centers = jnp.column_stack((uptake_center(fb, b, B_SWITCH), uptake_center(fd, b, D_SWITCH)))
    cues = {"F_B": fb, "F_D": fd, "B": b/(1+b), "D": d/(1+d)}

    def rates(kind):
        values = []
        for ligand in ("B", "D"):
            terms = STORAGE[ligand + "_" + kind]
            values.append(terms["baseline"] + sum(gain*cues[name] for name, gain in terms.items() if name != "baseline"))
        return jnp.column_stack((values[0], jnp.zeros_like(b), values[1]))

    return centers, rates("synthesis"), rates("decay"), rates("release")


def velocity(obs):
    # The sensor reports x, y. The simulator takes velocity as y, x.
    grad_b, grad_d, contact = obs[:, [11, 10]], obs[:, [17, 16]], obs[:, [2, 1]]

    def respond(gradient, half):
        return gradient/(half + jnp.linalg.norm(gradient, axis=1, keepdims=True))

    drive = .15*(respond(grad_d, .025) + .65*respond(grad_b, .10)) - .04*contact
    return drive/jnp.maximum(1., jnp.linalg.norm(drive, axis=1, keepdims=True)/.15)


def actions(type_name, obs, tf, rec, key):
    eta, synthesis, decay, release = chemistry(obs)
    noise = jax.random.normal(key, eta.shape)*jnp.array([B_SWITCH[8], D_SWITCH[8]])
    uptake = jax.nn.sigmoid(eta + noise)
    zero = jnp.zeros(len(obs), obs.dtype)
    return {
        "vel": velocity(obs),
        "surf_prod": jnp.column_stack((zero + .62, zero)),
        "surf_decay": jnp.column_stack((zero + .22, zero)),
        "sec_prod": synthesis, "sec_decay": decay, "sec_release": release,
        "field_endocytosis": jnp.column_stack((zero + .45, uptake[:, 0], zero, uptake[:, 1])),
    }
