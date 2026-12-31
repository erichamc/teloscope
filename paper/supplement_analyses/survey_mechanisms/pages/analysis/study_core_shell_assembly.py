# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Core-shell assembly: tracks, sensed inputs, movement commands, closed-loop cuts and open-loop probes.

Observation columns (both types): 9 A level, 10-11 A gradient (x, y), 12-14 B, 15-17 C, 18-20 D.
Packed action: 6-9 production, 10-13 store decay, 14-17 release (A, B, C, D), 18-19 velocity (y, x).
Positions and velocities are ordered (y, x). Gradients are stored (x, y) and flipped where needed.

A condition is "native" or tokens joined by "+". Every token acts from hour 96, after ordinary assembly.

    S_noAlevel            shell movement reads A level 0
    S_holdA<a>            shell movement reads A level a (likewise S_holdB<b>, S_holdC<c>, S_holdD<d>)
    S_noAgrad             shell movement reads no A gradient (likewise S_noBgrad, S_noCgrad, S_noDgrad)
    S_Cgradx<s>           shell movement reads the C gradient multiplied by s (likewise S_Dgradx<s>)
    S_meanB               shell movement reads the mean B level of the shell (likewise S_meanA)
    S_meanBgrad           shell movement reads the mean B gradient of the shell (likewise S_meanAgrad)
    C_noCgrad             core movement reads no C gradient (likewise C_noDgrad)
    S_noCrelease          shell cells release no C (likewise S_noBrelease, C_noBrelease)
    S_push<u>             a common velocity u is added to every shell cell along (0.048, 0.038)
    gap                   at hour 96 shell cells are turned into two 120 degree sectors at their radii
    radius<r>             at hour 96 every shell cell is set at distance r from the core center, at its angle
"""
import re

import jax
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal

L, ONSET, CAP = 10., 96, .1714285714
A_LEVEL, GRAD = 9, {"A": slice(10, 12), "B": slice(13, 15), "C": slice(16, 18), "D": slice(19, 21)}
LEVEL = {"A": 9, "B": 12, "C": 15, "D": 18}
PROD, DECAY, RELEASE, VEL = slice(6, 10), slice(10, 14), slice(14, 18), slice(18, 20)
DRIFT = jnp.array([.048, .038])
RADII = jnp.arange(0., 5.01, .125)
NOW = None                       # the hour of the step being traced; set in transform, read in intervene


def wrap(x):
    return x - L*jnp.round(x/L)


def center(pos):
    """Centroid on the periodic world."""
    phase = pos*(2*jnp.pi/L)
    return jnp.arctan2(jnp.sin(phase).mean(0), jnp.cos(phase).mean(0))*L/(2*jnp.pi)


def number(token, prefix):
    return float(token[len(prefix):])


def transform(env, state, time, condition):
    global NOW
    NOW = time
    tokens = condition.split("+")
    shell = state.pops["B"]
    rel = wrap(shell.pos - center(state.pops["A"].pos))
    radius = jnp.linalg.norm(rel, axis=1, keepdims=True)
    theta = jnp.arctan2(rel[:, 1], rel[:, 0])
    new = None
    if "gap" in tokens:
        turned = jnp.mod(theta, 2*jnp.pi)
        turned = jnp.floor(turned/jnp.pi)*jnp.pi + jnp.pi/6 + (2/3)*jnp.mod(turned, jnp.pi)
        new = radius*jnp.stack([jnp.cos(turned), jnp.sin(turned)], 1)
    for token in tokens:
        if token.startswith("radius"):
            new = number(token, "radius")*rel/jnp.maximum(radius, 1e-6)
    if new is None:
        return state

    def move(st):
        pos = jnp.mod(center(st.pops["A"].pos) + new, L)
        return env.rebuild_step_cache(st.replace(pops={**st.pops, "B": st.pops["B"].replace(pos=pos)}))

    return jax.lax.cond(time == ONSET, move, lambda st: st, state)


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    changed, push = obs, jnp.zeros(2)
    role = "S" if kind == "B" else "C"
    for token in condition.split("+"):
        if "_" not in token or token[0] != role:
            continue
        name = token[2:]
        if name == "noAlevel":
            changed = changed.at[:, A_LEVEL].set(0.)
        elif re.fullmatch("hold[ABCD].*", name):
            changed = changed.at[:, LEVEL[name[4]]].set(number(name, name[:5]))
        elif re.fullmatch("mean[ABCD]", name):
            column = LEVEL[name[4]]
            changed = changed.at[:, column].set(changed[:, column].mean())
        elif re.fullmatch("mean[ABCD]grad", name):
            changed = changed.at[:, GRAD[name[4]]].set(changed[:, GRAD[name[4]]].mean(0, keepdims=True))
        elif name.endswith("release"):
            continue                                             # handled in post_actions
        elif re.fullmatch("no[ABCD]grad", name):
            changed = changed.at[:, GRAD[name[2]]].set(0.)
        elif re.fullmatch("[ABCD]gradx.*", name):
            changed = changed.at[:, GRAD[name[0]]].multiply(number(name, name[0] + "gradx"))
        elif name.startswith("push"):
            push = number(name, "push")*DRIFT/jnp.linalg.norm(DRIFT)
        else:
            raise ValueError(token)
    velocity = jnp.clip(action(changed, tf, rec, key)[:, VEL] + push, -CAP, CAP)
    return out.at[:, VEL].set(jnp.where(NOW >= ONSET, velocity, out[:, VEL]))


def post_actions(env, state, obs, actions, key, time, condition):
    """Close the release gate of one ligand in one cell type from the onset hour."""
    out = dict(actions)
    for token in condition.split("+"):
        if re.fullmatch("[SC]_no[ABCD]release", token):
            kind = "B" if token[0] == "S" else "A"
            column = RELEASE.start + "ABCD".index(token[4])
            out[kind] = out[kind].at[:, column].set(jnp.where(time >= ONSET, 0., out[kind][:, column]))
    return out


def measure(env, state, nxt, obs, actions):
    out = {}
    middle = center(state.pops["A"].pos)
    for kind, role in (("A", "core"), ("B", "shell")):
        pop, act = state.pops[kind], actions[kind]
        _, flux = update_secreted_internal(pop.biochem.sec, act[:, PROD], act[:, DECAY], act[:, RELEASE], 1.)
        out[f"{role}_pos"] = pop.pos
        out[f"{role}_step"] = wrap(nxt.pops[kind].pos - pop.pos)
        out[f"{role}_vel"] = act[:, VEL]
        out[f"{role}_obs"] = obs[kind][:, 9:]
        out[f"{role}_release"] = flux.mean(0)
    # Ligand level against distance from the core center (mean over each ring of grid cells).
    grid = (jnp.arange(64) + .5)*L/64
    offset = wrap(jnp.stack(jnp.meshgrid(grid, grid, indexing="ij"), -1) - middle)
    ring = jnp.clip(jnp.round(jnp.linalg.norm(offset, axis=-1)/.125).astype(int), 0, len(RADII) - 1).ravel()
    count = jnp.zeros(len(RADII)).at[ring].add(1.)
    out["profile"] = jnp.stack([jnp.zeros(len(RADII)).at[ring].add(f.ravel())/jnp.maximum(count, 1.)
                                for f in state.fields])
    return out


def probe(ctx):
    """Movement of shell and core cells against one sensed input, the others as recorded.

    Recorded states are hours 120-191 of eight native neural worlds. A gradient is replaced along the
    outward radial axis from the core center (or along the ring for the tangential probes) and the
    component across it is kept. The movement command is projected on the same axis.
    """
    np = ctx.np
    obs, tf, pos = {"A": [], "B": []}, {"A": [], "B": []}, {"A": [], "B": []}
    radial = {"A": [], "B": []}
    for seed in RECORDED:
        z = ctx.reference(seed)
        phase = z["populations/A/pos"][120:192]*(2*np.pi/L)
        middle = np.arctan2(np.sin(phase).mean(1), np.cos(phase).mean(1))*L/(2*np.pi)
        for kind in "AB":
            rel = z[f"populations/{kind}/pos"][120:192] - middle[:, None]
            rel = rel - L*np.round(rel/L)
            obs[kind].append(z[f"inputs/{kind}/obs"][120:192].reshape(-1, 21))
            tf[kind].append(z[f"inputs/{kind}/tf"][120:192].reshape(-1, 2))
            radial[kind].append(rel.reshape(-1, 2))
    out = {}
    rng = np.random.default_rng(4)
    for kind, role in (("B", "shell"), ("A", "core")):
        o, t, rel = np.concatenate(obs[kind]), np.concatenate(tf[kind]), np.concatenate(radial[kind])
        dist = np.linalg.norm(rel, axis=1)
        keep = (dist > 1.2) & (dist < 2.6) if kind == "B" else dist > .3
        pick = rng.choice(np.flatnonzero(keep), 2000, replace=False)
        o, t, rel, dist = jnp.asarray(o[pick]), jnp.asarray(t[pick]), rel[pick], dist[pick]
        unit = jnp.asarray(rel/dist[:, None])                       # outward, (y, x)
        along = jnp.stack([-unit[:, 1], unit[:, 0]], 1)             # counterclockwise along the ring
        rec = jnp.zeros((len(pick), 0))
        out[f"{role}_distance"] = dist
        out[f"{role}_natural_obs"] = np.asarray(o)
        policies = (("neural", ctx.neural(kind)), ("symbolic", ctx.symbolic(kind)))

        def mean_velocity(policy, changed):
            return jnp.stack([policy(changed, t, rec, jax.random.PRNGKey(k))[:, VEL] for k in range(4)]).mean(0)

        for arm, policy in policies:
            natural = mean_velocity(policy, o)
            out[f"{arm}_{role}_natural_vel"] = np.asarray(natural)
            out[f"{arm}_{role}_natural_radial"] = np.asarray((natural*unit).sum(1))
            for ligand in "ABCD":
                g = o[:, GRAD[ligand]][:, ::-1]                      # (y, x)
                out[f"{role}_natural_radial_grad_{ligand}"] = np.asarray((g*unit).sum(1))
                out[f"{role}_natural_ring_grad_{ligand}"] = np.asarray((g*along).sum(1))
                for axis_name, axis in (("radial", unit), ("ring", along)):
                    rows = []
                    for value in GRID[ligand]:
                        new = g + (float(value) - (g*axis).sum(1, keepdims=True))*axis
                        velocity = mean_velocity(policy, o.at[:, GRAD[ligand]].set(new[:, ::-1]))
                        rows.append(np.asarray((velocity*axis).sum(1).mean()))
                    out[f"{arm}_{role}_{axis_name}_by_grad_{ligand}"] = np.stack(rows)
            rows, spread = [], []
            for value in GRID["level"]:
                velocity = mean_velocity(policy, o.at[:, A_LEVEL].set(float(value)))
                change = velocity - natural
                rows.append(np.asarray(velocity.mean(0)))
                spread.append(np.asarray(jnp.linalg.norm(change.mean(0))/jnp.maximum(jnp.linalg.norm(change, axis=1).mean(), 1e-9)))
            out[f"{arm}_{role}_vel_by_A_level"] = np.stack(rows)
            out[f"{arm}_{role}_common_by_A_level"] = np.stack(spread)
            for ligand, column in (("B", 12), ("C", 15), ("D", 18)):
                rows = [np.asarray(mean_velocity(policy, o.at[:, column].set(float(v))).mean(0)) for v in GRID["level"]]
                out[f"{arm}_{role}_vel_by_{ligand}_level"] = np.stack(rows)
    for name, values in GRID.items():
        out[f"grid_{name}"] = values
    return out


import numpy as _np
RECORDED = (10, 11, 12, 13, 14, 15, 8, 9)      # recorded worlds, in the order in which the states are drawn
GRID = {"A": _np.linspace(-4, 4, 17), "B": _np.linspace(-6, 6, 17), "C": _np.linspace(-2, 2, 17),
        "D": _np.linspace(-2, 2, 17), "level": _np.linspace(0, 6, 25)}
