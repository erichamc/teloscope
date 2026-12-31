# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Noisy migration: per-cell records, closed-loop cuts and open-loop responses.

Observation columns: 0-5 contact, 6-8 emitter ligand A and its gradient (x, y), 9-11 B, 12-14 C, 15-17 D.
Packed action: 0-3 surface, 4-6 synthesis (B, C, D), 7-9 store decay, 10-12 release, 13-16 uptake
(A, B, C, D), 17-18 velocity (y, x).
"""
import jax
import jax.numpy as jnp
from biomarl.envs.adapter.marl_env import _world_pos_to_grid_stencil

SOURCE, B, D = slice(6, 9), 9, 15
GRAD_B, GRAD_D = slice(10, 12), slice(16, 18)
UP_B, UP_D, VEL = 14, 16, slice(17, 19)
RELAY = jnp.array([1, 3])                      # field indices of B and D
VOXEL = 10/64

UPTAKE = {f"uptake_x{s:g}": s for s in (0., .003, .01, .03, .1, .3, 3., 10., 30.)}
READING = {f"source_x{s:g}": s for s in (0., .1, .25, .5, 2., 4., 8.)}
CONDITIONS = ("native", "relocate", "blind_uptake", "low_D_uptake", "high_D_uptake", "no_B_uptake",
              "no_grad_D", "no_grad_B", "no_grad", "no_A_uptake", *UPTAKE, *READING)


def evidence(obs):
    """Source evidence: the local level of A plus its variation over one grid cell."""
    return obs[:, 6] + VOXEL*jnp.linalg.norm(obs[:, 7:9], axis=1)


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)

    def heads(changed_obs, columns):
        changed = action(changed_obs, tf, rec, key)
        return out.at[:, columns].set(changed[:, columns])

    sinks = jnp.array([UP_B, UP_D])
    if condition in UPTAKE:              # uptake commands of B and D multiplied, within the cap of 1
        return out.at[:, sinks].set(jnp.clip(out[:, sinks]*UPTAKE[condition], 0., 1.))
    if condition in READING:             # every action reads the emitter ligand multiplied
        return action(obs.at[:, SOURCE].multiply(READING[condition]), tf, rec, key)
    if condition == "relocate":          # the same uptake commands, given to the next cell
        return out.at[:, sinks].set(jnp.roll(out[:, sinks], 1, axis=0))
    if condition == "blind_uptake":      # B and D uptake read no emitter ligand
        return heads(obs.at[:, SOURCE].set(0.), sinks)
    if condition == "low_D_uptake":      # B and D uptake read D = 0.15
        return heads(obs.at[:, D].set(.15), sinks)
    if condition == "high_D_uptake":     # B and D uptake read D = 1.9
        return heads(obs.at[:, D].set(1.9), sinks)
    if condition == "no_B_uptake":       # B uptake reads B = 0
        return heads(obs.at[:, B].set(0.), jnp.array([UP_B]))
    if condition == "no_A_uptake":       # cells do not take up the emitter ligand
        return out.at[:, 13].set(0.)
    if condition == "no_grad_D":
        return heads(obs.at[:, GRAD_D].set(0.), jnp.array([17, 18]))
    if condition == "no_grad_B":
        return heads(obs.at[:, GRAD_B].set(0.), jnp.array([17, 18]))
    if condition == "no_grad":
        return heads(obs.at[:, GRAD_B].set(0.).at[:, GRAD_D].set(0.), jnp.array([17, 18]))
    raise ValueError(condition)


def budget(env, state, nxt):
    """Amount of B and D each cell released and actually removed in the hour (the simulator's capped uptake)."""
    p = nxt.pops["A"].pos              # release and uptake happen where the cell is after it moved
    (iy, ix), w = _world_pos_to_grid_stencil(p, env.cfg.world.grid, env.world_static.grid_over_size,
                                             boundary=env.cfg.world.boundary)
    out = nxt.field_efflux["A"][:, RELAY]
    v = env.world_static.voxel_measure
    h, k = state.fields.shape[1:]
    index = iy*k + ix

    def scatter(amount):
        return jnp.zeros((h*k, amount.shape[1]), amount.dtype).at[index].add(
            w[:, :, None]*amount[:, None, :]).reshape(h, k, -1)

    before = state.fields[RELAY].transpose(1, 2, 0)*v + scatter(out)
    local = jnp.sum(w[:, :, None]*before[iy, ix], axis=1)/v
    requested = nxt.endocytosis_rates["A"][:, RELAY]*local*env.step_duration
    demand = scatter(requested)
    success = jnp.minimum(1, before/jnp.maximum(demand, 1e-20))
    removed = requested*jnp.sum(w[:, :, None]*success[iy, ix], axis=1)
    return out, removed


def measure(env, state, nxt, obs, actions):
    released, removed = budget(env, state, nxt)
    return {"pos": state.pops["A"].pos, "moved": nxt.pops["A"].pos, "emitter": state.pops["emitter"].pos[0],
            "obs": obs["A"], "act": actions["A"], "released": released, "removed": removed,
            "store": state.pops["A"].biochem.sec, "field_mean": state.fields.mean(axis=(1, 2)),
            "emitter_release": nxt.field_efflux["emitter"][0, 0]}


def probe(ctx):
    """Mean action against one sensed input, every other input as recorded in native worlds."""
    np = ctx.np
    ref = ctx.reference()
    hours = slice(16, 128)
    obs = np.asarray(ref["inputs/A/obs"][hours]).reshape(-1, 18)
    tf = np.asarray(ref["inputs/A/tf"][hours]).reshape(len(obs), -1)
    rec = np.asarray(ref["inputs/A/rec"][hours]).reshape(len(obs), -1)
    pick = np.random.default_rng(109).choice(len(obs), 2000, replace=False)
    obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
    keys = [jax.random.PRNGKey(k) for k in range(6)]
    out = {"natural_obs": np.asarray(obs)}
    h_grid = np.array([0., .05, .1, .2, .3, .45, .6, .8, 1., 1.3, 1.6, 2.2, 3.])
    d_grid = np.array([0., .15, .3, .5, .75, 1., 1.3, 1.6, 1.9, 2.4, 3.])
    b_grid = np.array([0., .1, .25, .5, 1., 1.5, 2., 3., 4.])
    g_grid = np.array([-.6, -.3, -.15, -.08, -.04, -.02, -.01, 0., .01, .02, .04, .08, .15, .3, .6])
    out.update(h_grid=h_grid, d_grid=d_grid, b_grid=b_grid, g_grid=g_grid)
    # Source evidence is imposed with the native split between level and variation: among recorded states
    # with A > 0 the variation term carries this share of h.
    natural_h = np.asarray(evidence(obs))
    share = float(np.sum(natural_h - np.asarray(obs[:, 6]))/np.sum(natural_h))
    out["variation_share"] = share
    angle = np.random.default_rng(1).uniform(0, 2*np.pi, len(obs))
    unit = jnp.asarray(np.column_stack([np.cos(angle), np.sin(angle)]))

    def with_evidence(o, h):
        return o.at[:, 6].set(h*(1 - share)).at[:, 7:9].set(unit*h*share/VOXEL)

    def mean_action(policy, o):
        acts = jnp.stack([policy(o, tf, rec, k) for k in keys])
        return acts

    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        rows = {}
        # Uptake and storage against source evidence, at the recorded B and D and at fixed D levels.
        for name, fixed in (("h", None), ("h_lowD", .15), ("h_highD", 1.9)):
            stack = []
            for h in h_grid:
                o = with_evidence(obs, float(h))
                if fixed is not None:
                    o = o.at[:, D].set(fixed).at[:, B].set(0.)
                stack.append(np.asarray(mean_action(policy, o)))
            rows[name] = np.stack(stack)                      # (h, keys, cells, actions)
        rows["D"] = np.stack([np.asarray(mean_action(policy, obs.at[:, D].set(float(d)))) for d in d_grid])
        rows["B"] = np.stack([np.asarray(mean_action(policy, obs.at[:, B].set(float(b)))) for b in b_grid])
        # Velocity against an imposed gradient of one ligand along x (the other inputs as recorded).
        for name, columns in (("gradD", (16, 17)), ("gradB", (10, 11))):
            stack = []
            for g in g_grid:
                o = obs.at[:, columns[0]].set(float(g)).at[:, columns[1]].set(0.)
                stack.append(np.asarray(mean_action(policy, o))[..., 17:19].mean(axis=(0, 1)))
            rows[name] = np.stack(stack)                      # (g, 2): velocity (y, x)
        rows["natural"] = np.asarray(mean_action(policy, obs))
        for name, values in rows.items():
            if values.ndim == 4:      # keep the uptake commands per cell draw, and mean storage actions
                out[f"{arm}_{name}_uptake"] = values[..., [UP_B, UP_D]].astype(np.float32)
                out[f"{arm}_{name}_mean"] = values.mean(axis=(1, 2))
            elif values.ndim == 3:
                out[f"{arm}_{name}_uptake"] = values[..., [UP_B, UP_D]].astype(np.float32)
                out[f"{arm}_{name}_mean"] = values.mean(axis=(0, 1))
            else:
                out[f"{arm}_{name}"] = values
    return out
