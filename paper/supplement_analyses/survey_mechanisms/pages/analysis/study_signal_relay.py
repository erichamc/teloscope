# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Signal relay: per-cell series, cuts of the sensed A slope, and open-loop responses of A export.

Observation columns: 6 extracellular A, 8 its slope along the inlet-to-outlet axis (position component 0),
18 the inlet cue. Action columns: 4 A synthesis, 8 A store decay, 12 A export.

A condition is "native" or a list of tokens joined by "+". Sensory edits act on the three A rate heads
only, with the same random key as the intact call.

    Cue schedule     early     one cue during hours 2-13 instead of the random schedule
                     cue<T>    one cue of T hours from hour 2 (early is cue12)
                     quiet     no cue at all
                     no_cue    the random schedule runs but the inlet cells do not sense it
    Silenced rows    mute<k>   rows k to 10 export no A (their other rates are untouched)
    Sensory edit     x<s>      the A slope is multiplied by s
                     no_return positive slopes read zero (A returning from downstream or from the outlet wall)
                     no_arrival negative slopes read zero (A arriving from upstream)
                     outlet_no_return positive slopes read zero in the ten outlet cells only
                     only_A    every input except A, its axial slope and the cue is held at its native mean
                     level_A   the A level reads zero
                     level_export  the A level reads zero for A export only
                     level_store   the A level reads zero for A synthesis and store decay only
                     return_export, return_store   as no_return, for A export only or for synthesis and decay only

Edits compose in the order given, for example early+only_A+x0.4. An edit limited to some heads composes
with the others on those heads only, for example no_return+level_export.
"""
import jax
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal

A, SLOPE, CUE = 6, 8, 18
HEADS = (4, 8, 12)
# Edits that reach only some of the three A rate heads.
SUBSET = {"level_export": (12,), "level_store": (4, 8), "return_export": (12,), "return_store": (4, 8)}
EARLY = (2, 14)
FINE_LEVELS = (.1, 4.)
NOW = {}
# Mean of each observation over cue-off cell-hours of the 16 recorded native worlds.
NATIVE_MEAN = (.124, 0., -.011, .123, .004, -.011, 1.153, -.004, -.001, 11.281, -.001, .009, .574, 0., -.023,
               7.926, .019, -.088, 0.)


def transform(env, state, time, condition):
    """Remember the hour and the axial positions, so that a condition can impose its own cue schedule."""
    NOW["time"], NOW["pos"] = time, state.pops["A"].pos[:, 0]
    return state


def edit(obs, name):
    g = obs[:, SLOPE]
    if name.startswith("x"):
        return obs.at[:, SLOPE].set(g*float(name[1:]))
    if name in ("no_return", "outlet_no_return", "return_export", "return_store"):
        return obs.at[:, SLOPE].set(jnp.minimum(g, 0.))
    if name == "no_arrival":
        return obs.at[:, SLOPE].set(jnp.maximum(g, 0.))
    if name == "only_A":
        held = jnp.asarray(NATIVE_MEAN, obs.dtype)
        keep = jnp.zeros(obs.shape[1], bool).at[jnp.array([A, SLOPE, CUE])].set(True)
        return jnp.where(keep[None, :], obs, held[None, :])
    if name in ("level_A", "level_export", "level_store"):
        return obs.at[:, A].set(0.)
    raise ValueError(name)


def intervene(kind, obs, tf, rec, key, action, condition):
    tokens = condition.split("+")
    schedule = [name for name in tokens if name in ("early", "quiet") or name.startswith("cue")]
    if schedule:
        # Only the first row ever reads the cue.
        length = {"early": EARLY[1] - EARLY[0], "quiet": 0}.get(schedule[0]) if schedule[0] in ("early", "quiet") else int(schedule[0][3:])
        on = (NOW["time"] >= EARLY[0]) & (NOW["time"] < EARLY[0] + length)
        obs = obs.at[:, CUE].set(jnp.where((NOW["pos"] < 1.) & on, 1., 0.))
    if "no_cue" in tokens:
        obs = obs.at[:, CUE].set(0.)
    out = action(obs, tf, rec, key)
    muted = [name for name in tokens if name.startswith("mute")]
    edits = [name for name in tokens if name not in ("no_cue", *schedule, *muted)]
    if edits:
        out = edited(out, edits, obs, tf, rec, key, action)
    if muted:                               # rows k to 10 export nothing
        out = out.at[:, HEADS[2]].set(jnp.where(NOW["pos"] >= int(muted[0][4:]) - 1., 0., out[:, HEADS[2]]))
    return out


def edited(out, edits, obs, tf, rec, key, action):
    where = NOW["pos"] >= 9. if "outlet_no_return" in edits else jnp.ones(obs.shape[0], bool)
    if not any(name in SUBSET for name in edits):
        changed = obs
        for name in edits:                  # edits compose, in the order given
            changed = edit(changed, name)
        changed = action(changed, tf, rec, key)
        for head in HEADS:
            out = out.at[:, head].set(jnp.where(where, changed[:, head], out[:, head]))
        return out
    for head in HEADS:                      # each head sees the edits that reach it
        changed = obs
        for name in edits:
            if head in SUBSET.get(name, HEADS):
                changed = edit(changed, name)
        out = out.at[:, head].set(jnp.where(where, action(changed, tf, rec, key)[:, head], out[:, head]))
    return out


def measure(env, state, nxt, obs, actions):
    act, pop, o = actions["A"], state.pops["A"], obs["A"]
    store, flux = update_secreted_internal(pop.biochem.sec, act[:, 4:8], act[:, 8:12], act[:, 12:16], 1.)
    return {"cue": o[:, CUE].max(), "cell_flux": flux[:, 0], "cell_slope": o[:, SLOPE], "cell_A": o[:, A],
            "cell_store": pop.biochem.sec[:, 0], "cell_synthesis": act[:, 4], "cell_decay": act[:, 8],
            "cell_export": act[:, 12], "cell_y": pop.pos[:, 0], "cell_x": pop.pos[:, 1],
            "sensed_B": o[:, 9].mean(), "sensed_D": o[:, 15].mean()}


def probe(ctx):
    """Mean A rates against the sensed A slope, the A level or the cue, on cell states recorded in native worlds.

    Resting states have an A level below 0.5 (the cell has released little in the last hours) and releasing
    states an A level above 2. The surfaces replace the slope and the A level together, with the other
    inputs as recorded ("natural") or held at their native means ("held", the only_A condition).
    """
    np = ctx.np
    ref = ctx.reference()
    obs = np.asarray(ref["inputs/A/obs"]).reshape(-1, 19)
    tf = np.asarray(ref["inputs/A/tf"]).reshape(len(obs), -1)
    rec = np.asarray(ref["inputs/A/rec"]).reshape(len(obs), -1)
    off = np.flatnonzero(obs[:, CUE] < .5)
    pick = np.random.default_rng(110).choice(off, 3000, replace=False)
    out = {"natural_slope": obs[off, SLOPE], "natural_A": obs[off, A], "native_mean": obs[off].mean(axis=0)}
    grid = np.linspace(-.2, .2, 41)
    wide = np.r_[-.6, -.5, -.4, -.3, np.linspace(-.2, .2, 21), .3, .4, .5, .6]
    levels = np.array([0., .1, .3, 1., 2., 3., 4., 5., 6., 7., 8.])
    fine = np.linspace(-.2, .2, 81)
    o, t, r = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
    held = edit(o, "only_A")
    groups = {"all": np.ones(len(pick), bool), "resting": obs[pick, A] < .5, "releasing": obs[pick, A] > 2.}
    out["group_sizes"] = np.array([g.sum() for g in groups.values()])
    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        def per_state(changed):
            return np.asarray(jnp.stack([policy(changed, t, r, jax.random.PRNGKey(k)) for k in range(4)]).mean(axis=0))

        def mean_action(changed):
            return per_state(changed).mean(axis=0)
        # Slope replaced, every other input as recorded.
        by_slope = np.stack([per_state(o.at[:, SLOPE].set(float(g))) for g in grid])
        for name, members in groups.items():
            out[f"{arm}_by_slope" + ("" if name == "all" else "_" + name)] = by_slope[:, members].mean(axis=1)
        out[f"{arm}_by_cue"] = np.stack([mean_action(o.at[:, CUE].set(c)) for c in (0., 1.)])
        for name, base in (("natural", o), ("held", held)):
            out[f"{arm}_surface_{name}"] = np.stack([
                np.stack([mean_action(base.at[:, SLOPE].set(float(g)).at[:, A].set(float(a))) for g in wide])
                for a in levels])
        out[f"{arm}_cue_held"] = np.stack([mean_action(held.at[:, CUE].set(1.).at[:, A].set(float(a))) for a in levels])
        # Other inputs held, on a fine slope grid at a resting and a releasing A level (FINE_LEVELS).
        out[f"{arm}_held_fine"] = np.stack([
            np.stack([mean_action(held.at[:, SLOPE].set(float(g)).at[:, A].set(a)) for g in fine]) for a in FINE_LEVELS])
    out["grid_slope"], out["grid_wide"], out["grid_A"] = grid, wide, levels
    out["grid_fine"], out["fine_levels"] = fine, np.array(FINE_LEVELS)
    return out
