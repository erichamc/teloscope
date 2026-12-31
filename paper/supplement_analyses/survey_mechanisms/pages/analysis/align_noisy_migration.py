# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Noisy migration: tests of whether the symbolic rule can be brought closer to the neural policy.

The result is that it was left unchanged (refinements/aligned_noisy_migration.md). This file keeps the evidence
reproducible. The first command below and six conditions of the third, run in other worlds, also feed panels E and K
of the task page (pages/analysis/model_noisy_migration.py axis). It is a study file for pages/tools/sim.py (hooks) and also a policy file (`actions`), so that
the rejected candidates can be replayed:

    python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py --probe --out <raw>
    python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py --policy pages/analysis/align_noisy_migration.py \
        --probe --out <raw>/graded
    python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py --arm neural --conditions native \
        no_grad_D no_grad_B no_grad_Dx no_grad_Dy no_contact_dir no_contact_sum uptake_no_Dy chem_no_y chem_no_x \
        --seeds $(seq 79301 79312) --out <raw>/dev
    ALIGN109=graded python pages/tools/sim.py 109 --study pages/analysis/align_noisy_migration.py \
        --policy pages/analysis/align_noisy_migration.py --arm symbolic --conditions native ... --out <raw>/dev/graded
    ALIGN109=graded python pages/tools/score.py 109 --policy pages/analysis/align_noisy_migration.py --out <raw>/score

with <raw> a folder for the replays. measure.py runs the ones that the task page uses. ALIGN109 names the
candidate: graded (default), graded_k27 or d_refit.

Observation columns and packed actions as in study_noisy_migration.py. Velocity is (y, x) and gradients are (x, y).
"""
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_noisy_migration as base                                  # noqa: E402

measure = base.measure
VEL = jnp.array([17, 18])
SINKS = jnp.array([base.UP_B, base.UP_D])
# Inputs hidden from the velocity command only.
STEERING = {"no_grad_Dx": [16], "no_grad_Dy": [17], "no_contact_dir": [1, 2], "no_contact_sum": [0]}
# Inputs hidden from the B and D uptake commands only, or from every command except velocity.
UPTAKE = {"uptake_no_Dy": [17], "uptake_no_Dx": [16]}
CHEMISTRY = {"chem_no_y": [11, 17], "chem_no_x": [10, 16]}


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    for cuts, heads in ((STEERING, VEL), (UPTAKE, SINKS)):
        if condition in cuts:
            changed = action(obs.at[:, jnp.array(cuts[condition])].set(0.), tf, rec, key)
            return out.at[:, heads].set(changed[:, heads])
    if condition in CHEMISTRY:
        changed = action(obs.at[:, jnp.array(CHEMISTRY[condition])].set(0.), tf, rec, key)
        return changed.at[:, VEL].set(out[:, VEL])
    return base.intervene(kind, obs, tf, rec, key, action, condition)


def probe(ctx):
    """The page's probe, and responses along each axis: velocity to gradients and contacts, D uptake to gradients."""
    np = ctx.np
    out = base.probe(ctx)
    obs = jnp.asarray(out["natural_obs"])                  # the same 2,000 recorded states as the page
    ref = ctx.reference()
    tf = jnp.tile(jnp.asarray(np.asarray(ref["inputs/A/tf"]).reshape(-1, 2)[:1]), (len(obs), 1))
    rec = jnp.zeros((len(obs), 0))
    keys = [jax.random.PRNGKey(k) for k in range(6)]
    g_grid, c_grid = out["g_grid"], np.array([-1., -.5, -.25, 0., .25, .5, 1.])
    out["c_grid"] = c_grid
    touching = np.asarray(obs[:, 0] > 0)
    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        act = lambda o: np.asarray(jnp.stack([policy(o, tf, rec, k) for k in keys]))      # (keys, cells, actions)
        for name, (column, other) in (("gradDx", (16, 17)), ("gradDy", (17, 16)), ("gradBx", (10, 11)), ("gradBy", (11, 10))):
            acts = [act(obs.at[:, column].set(float(g)).at[:, other].set(0.)) for g in g_grid]
            out[f"{arm}_velocity_by_{name}"] = np.stack([a[..., 17:19].mean(axis=(0, 1)) for a in acts])      # (g, 2)
            out[f"{arm}_closed_by_{name}"] = np.stack([(a[..., [14, 16]] < .06).mean(axis=(0, 1)) for a in acts])
        for name, (column, other) in (("contactx", (1, 2)), ("contacty", (2, 1))):
            acts = [act(obs.at[:, column].set(float(c)).at[:, other].set(0.)) for c in c_grid]
            out[f"{arm}_velocity_by_{name}"] = np.stack([a[..., 17:19].mean(axis=0)[touching].mean(axis=0) for a in acts])
        # Velocity with every direction hidden (gradients and contact directions), by whether the cell touches another.
        blank = act(obs.at[:, jnp.array([1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17])].set(0.))[..., 17:19].mean(axis=0)
        out[f"{arm}_undirected_velocity"] = np.stack([blank[~touching].mean(axis=0), blank[touching].mean(axis=0)])
    return out


# Candidate rules ------------------------------------------------------------------------------------
# Chemistry of the registered rule (feedback/evidence/guidance/kinetics_v2.json).
B_SWITCH = (0.217, 0.124, 0.266, 0.765, 2.663, 0.64, 4.886, 1.054, 1.594)
D_SWITCH = (0.002, 0.0, 0.243, 0.405, 1.526, -0.768, 3.62, 0.0, 2.574)
# D uptake switch refitted to the neural policy's D uptake on the page's 2,000 probe states (rms 0.14 to 0.015).
D_REFIT = (0.12, 0.0, 0.185, 0.473, 1.384, -1.69, 2.95, 0.0, 2.233)
STORAGE = {
    "B_synthesis": {"baseline": 0.422, "F_B": 0.216, "B": 0.047, "D": -0.015},
    "D_synthesis": {"baseline": 0.497, "F_D": 0.161},
    "B_decay": {"baseline": 0.441, "F_B": -0.2, "B": -0.029, "D": 0.166},
    "D_decay": {"baseline": 0.408, "F_D": -0.169, "B": 0.065, "D": 0.13},
    "B_release": {"baseline": 0.498, "F_D": 0.179, "D": -0.029},
    "D_release": {"baseline": 0.502, "F_D": 0.132, "B": 0.046},
}
V0 = .15
# graded: v = v0 tanh(1.13 grad D + 0.12 grad B - 0.48 contact direction), each axis. The gains are a least-squares
#   fit to the neural velocity along x on 43,008 recorded states (12 development worlds, hours 17 to 128, R^2 0.64).
# graded_k27: the same with the contact gain of the registered rule (0.04/0.15), which is what the neural
#   response to an imposed contact direction supports.
# d_refit: the registered steering with the refitted D uptake switch.
CANDIDATE = os.environ.get("ALIGN109", "graded")
STEER = {"graded": (1.13, .12, .48), "graded_k27": (1.13, .12, .04/V0)}


def switch(h, b, d, p):
    stimulus = (h + p[0] + p[1]*b)**p[4]
    return stimulus/(stimulus + (p[2] + p[3]*d)**p[4])


def velocity(obs):
    grad_b, grad_d, contact = obs[:, [11, 10]], obs[:, [17, 16]], obs[:, [2, 1]]
    if CANDIDATE in STEER:
        gain_d, gain_b, gain_c = STEER[CANDIDATE]
        return V0*jnp.tanh(gain_d*grad_d + gain_b*grad_b - gain_c*contact)
    respond = lambda g, half: g/(half + jnp.linalg.norm(g, axis=1, keepdims=True))        # registered steering
    drive = V0*(respond(grad_d, .025) + .65*respond(grad_b, .10)) - .04*contact
    return drive/jnp.maximum(1., jnp.linalg.norm(drive, axis=1, keepdims=True)/V0)


def actions(cell_type, obs, tf, rec, key):
    d_switch = D_REFIT if CANDIDATE == "d_refit" else D_SWITCH
    h = obs[:, 6] + (10/64)*jnp.linalg.norm(obs[:, 7:9], axis=1)
    b, d = obs[:, 9], obs[:, 15]
    fb, fd = switch(h, b, d, B_SWITCH), switch(h, b, d, d_switch)
    eta = jnp.column_stack((B_SWITCH[5] - B_SWITCH[6]*fb - B_SWITCH[7]*b/(1 + b), d_switch[5] - d_switch[6]*fd))
    cues = {"F_B": fb, "F_D": fd, "B": b/(1 + b), "D": d/(1 + d)}

    def rates(kind):
        values = [c["baseline"] + sum(gain*cues[name] for name, gain in c.items() if name != "baseline")
                  for c in (STORAGE[f"B_{kind}"], STORAGE[f"D_{kind}"])]
        return jnp.column_stack((values[0], jnp.zeros_like(b), values[1]))

    uptake = jax.nn.sigmoid(eta + jax.random.normal(key, eta.shape)*jnp.array([B_SWITCH[8], d_switch[8]]))
    zero = jnp.zeros(len(obs), obs.dtype)
    return {"vel": velocity(obs),
            "surf_prod": jnp.column_stack((zero + .62, zero)), "surf_decay": jnp.column_stack((zero + .22, zero)),
            "sec_prod": rates("synthesis"), "sec_decay": rates("decay"), "sec_release": rates("release"),
            "field_endocytosis": jnp.column_stack((zero + .45, uptake[:, 0], zero, uptake[:, 1]))}
