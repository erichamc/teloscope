# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Scale-invariant morphogen: per-cell records, radial profiles, closed-loop cuts and open-loop probes.

Observation columns: 6 A, 9 B, 12 C, 15 D, each followed by its x and y slope. Action columns: 4-7
production, 8-11 store decay, 12-15 release of A, B, C, D. The A decision is columns 4, 8 and 12.
"""
import jax
import jax.numpy as jnp

A, B, C, D = 6, 9, 12, 15
A_HEADS = (4, 8, 12)
AUX_HEADS = (5, 6, 7, 9, 10, 11, 13, 14, 15)       # B, C and D production, decay and release
BD_HEADS = (5, 7, 9, 11, 13, 15)
D_HEADS = (7, 11, 15)
SIDE, GRID, BINS, WIDTH = 10., 64, 40, .125
CAPS = {f"cap_{n}": n for n in (8, 16, 24, 32, 48, 64, 96)}
B_SCALES = {f"B_x{s:g}": s for s in (.6, .8, .9, 1.1, 1.25, 1.5, 2.)}
D_SCALES = {f"D_x{s:g}": s for s in (.5, .7, .8, .9, 1.1, 1.25, 1.5)}
SLOPE_SCALES = {f"slope_x{s:g}": s for s in (0., .5, 2.)}
C_SCALES = {f"C_x{s:g}": s for s in (0., .5, 2.)}


def a_decision(out, changed):
    for head in A_HEADS:
        out = out.at[:, head].set(changed[:, head])
    return out


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition in CAPS or condition == "wash_A":
        return out
    if condition in B_SCALES:        # the A decision reads B and its slope multiplied by s
        return a_decision(out, action(obs.at[:, B:B + 3].multiply(B_SCALES[condition]), tf, rec, key))
    if condition in D_SCALES:
        return a_decision(out, action(obs.at[:, D:D + 3].multiply(D_SCALES[condition]), tf, rec, key))
    if condition in C_SCALES:        # the A decision reads C and its slope multiplied by s
        return a_decision(out, action(obs.at[:, C:C + 3].multiply(C_SCALES[condition]), tf, rec, key))
    if condition in SLOPE_SCALES:    # B and D slopes only, levels as sensed
        s = SLOPE_SCALES[condition]
        changed = obs.at[:, B + 1:B + 3].multiply(s).at[:, D + 1:D + 3].multiply(s)
        return a_decision(out, action(changed, tf, rec, key))
    if condition == "hide_B":
        return a_decision(out, action(obs.at[:, B:B + 3].set(0.), tf, rec, key))
    if condition == "hide_D":
        return a_decision(out, action(obs.at[:, D:D + 3].set(0.), tf, rec, key))
    if condition in ("hold_A", "wash_hold_A"):   # the A decision reads A = 1 everywhere
        return a_decision(out, action(obs.at[:, A].set(1.).at[:, A + 1:A + 3].set(0.), tf, rec, key))
    if condition == "D_half_B":      # the D secretion decision reads half the B level and slope
        changed = action(obs.at[:, B:B + 3].multiply(.5), tf, rec, key)
        for head in D_HEADS:
            out = out.at[:, head].set(changed[:, head])
        return out
    if condition == "relay_off":     # B and D release decisions read no D
        changed = action(obs.at[:, D:D + 3].set(0.), tf, rec, key)
        for head in BD_HEADS:
            out = out.at[:, head].set(changed[:, head])
        return out
    if condition == "C_fixed":       # every decision reads C = 1.5 with no slope
        return action(obs.at[:, C].set(1.5).at[:, C + 1:C + 3].set(0.), tf, rec, key)
    if condition == "hide_C":
        return action(obs.at[:, C:C + 3].set(0.), tf, rec, key)
    raise ValueError(condition)


def transform(env, state, time, condition):
    pop = state.pops["A"]
    if condition in CAPS:            # no division once the colony holds the stated number of cells
        full = pop.alive.sum() >= CAPS[condition]
        timer = jnp.where(full, jnp.zeros_like(pop.division_elapsed), pop.division_elapsed)
        return state.replace(pops={"A": pop.replace(division_elapsed=timer)})
    if condition in ("wash_A", "wash_hold_A"):   # remove extracellular A before the decision at hour 128
        from biomarl.envs.adapter.marl_env import _build_step_cache

        def washed(s):
            s = s.replace(fields=s.fields.at[0].set(0.))
            return s.replace(cache=_build_step_cache(env, s))
        return jax.lax.cond(time == 128, washed, lambda s: s, state)
    return state


def rings(field, center):
    """Mean of a field in rings about a center (y, x) on the periodic world."""
    grid = (jnp.arange(GRID) + .5)*SIDE/GRID
    dy = (grid[:, None] - center[0] + SIDE/2) % SIDE - SIDE/2
    dx = (grid[None, :] - center[1] + SIDE/2) % SIDE - SIDE/2
    index = jnp.clip((jnp.sqrt(dy**2 + dx**2)/WIDTH).astype(int), 0, BINS - 1).ravel()
    return jnp.zeros(BINS).at[index].add(field.ravel())/jnp.maximum(jnp.zeros(BINS).at[index].add(1.), 1.)


def measure(env, state, nxt, obs, actions):
    pop, o, act = state.pops["A"], obs["A"], actions["A"]
    live = pop.alive
    count = jnp.maximum(live.sum(), 1)
    center = (live[:, None]*pop.pos).sum(0)/count
    radius = jnp.sqrt((live*((pop.pos - center)**2).sum(1)).sum()/count)
    after = nxt.pops["A"]
    center2 = (after.alive[:, None]*after.pos).sum(0)/jnp.maximum(after.alive.sum(), 1)
    fields = nxt.fields.astype(jnp.float32)
    grid = (jnp.arange(GRID) + .5)*SIDE/GRID
    world = (grid[:, None] - 5.)**2 + (grid[None, :] - 5.)**2 <= .85**2
    half = lambda v: v.astype(jnp.float16)
    return {"obs": half(o), "act": half(act), "pos": pop.pos, "alive": live, "efflux": half(nxt.field_efflux["A"]),
            "profile": jnp.stack([rings(f, center2) for f in fields]), "center": center, "gyration": radius,
            "r50": jnp.sqrt((fields[0] > .5).sum()*SIDE**2/GRID**2/jnp.pi),
            "core_A": (fields[0]*world).sum()/world.sum(),
            "outside_A": jnp.sqrt((fields[0]**2*~world).sum()/(~world).sum()),
            "field_mean": fields.mean(axis=(1, 2))}


def steady(act, ligand):
    """Secretion per hour that a cell reaches if it holds this action: p r / (decay + r)."""
    p, decay, r = act[..., 4 + ligand], act[..., 8 + ligand], act[..., 12 + ligand]
    return p*r/jnp.maximum(decay + r, .01)


def probe(ctx):
    """Mean steady secretion against one sensed input, with every other input as recorded.

    States are cell-hours of the recorded reference episode (reset 0). Relay: hours 40-72,
    when D first accumulates. Patch: hours 160-256, cells within 1.6 of the colony center. Core: the same
    hours, cells within 0.8. Edge: the same hours, cells 1.0 to 1.5 from the center. Early: cells that sense
    D < 0.3 after hour 8. Up to 2,000 cell-hours each, four action samples per state.
    """
    np = ctx.np
    ref = ctx.reference()
    alive = np.asarray(ref["populations/A/alive"][:256])
    pos = np.asarray(ref["populations/A/pos"][:256])
    center = (alive[..., None]*pos).sum(1)/np.maximum(alive.sum(1), 1)[:, None]
    distance = np.hypot(*np.moveaxis(pos - center[:, None], -1, 0))
    hours = np.arange(256)[:, None]
    sensed_d = np.asarray(ref["inputs/A/obs"][:256])[..., D]
    sets = {"relay": alive & (hours >= 40) & (hours < 72),
            "patch": alive & (hours >= 160) & (distance < 1.6),
            "core": alive & (hours >= 160) & (distance < .8),
            "edge": alive & (hours >= 160) & (distance >= 1.) & (distance < 1.5),
            "early": alive & (hours >= 8) & (sensed_d < .3)}
    scans = {"relay": {"D_level": np.linspace(0., 4., 21), "C_level": np.linspace(0., 4., 21)},
             "patch": {"B": np.linspace(0., 2., 21), "D": np.linspace(0., 2., 21), "slope": np.linspace(0., 3., 16),
                       "C_level": np.linspace(0., 5., 21)},
             "core": {"A": np.linspace(0., 2., 21)},
             "edge": {"joint": np.array([.25, .35, .5, .7, 1., 1.4, 2., 2.8, 4.])},
             "early": {"A": np.linspace(0., 2., 21)}}
    policies = {"neural": ctx.neural("A"), "symbolic": ctx.symbolic("A")}
    keys = [jax.random.PRNGKey(k) for k in range(4)]
    out = {}

    def secretion(policy, obs, tf, rec):
        acts = jnp.stack([policy(obs, tf, rec, k) for k in keys]).mean(axis=0)
        return np.asarray(jnp.stack([steady(acts, i) for i in range(4)], axis=1).mean(axis=0))

    for name, mask in sets.items():
        take = lambda key: np.asarray(ref[f"inputs/A/{key}"])[mask]
        obs, tf, rec = take("obs"), take("tf"), take("rec")
        pick = np.random.default_rng(23).choice(len(obs), min(2000, len(obs)), replace=False)
        obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
        out[f"{name}_obs"] = np.asarray(obs)
        for scan, grid in scans[name].items():
            out[f"{name}_grid_{scan}"] = grid
            for arm, policy in policies.items():
                rows = []
                for value in grid:
                    value = float(value)
                    if scan == "A":            # absolute level of A
                        changed = obs.at[:, A].set(value)
                    elif scan == "D_level":    # absolute level of D, slopes as recorded
                        changed = obs.at[:, D].set(value)
                    elif scan == "C_level":
                        changed = obs.at[:, C].set(value)
                    elif scan == "B":          # B level and slope multiplied together
                        changed = obs.at[:, B:B + 3].multiply(value)
                    elif scan == "D":
                        changed = obs.at[:, D:D + 3].multiply(value)
                    elif scan == "joint":      # B, D and their slopes multiplied together
                        changed = obs.at[:, B:B + 3].multiply(value).at[:, D:D + 3].multiply(value)
                    else:                      # B and D slopes multiplied, levels as recorded
                        changed = obs.at[:, B + 1:B + 3].multiply(value).at[:, D + 1:D + 3].multiply(value)
                    rows.append(secretion(policy, changed, tf, rec))
                out[f"{name}_{arm}_by_{scan}"] = np.stack(rows)
        for arm, policy in policies.items():
            out[f"{name}_{arm}_natural"] = secretion(policy, obs, tf, rec)
    return out
