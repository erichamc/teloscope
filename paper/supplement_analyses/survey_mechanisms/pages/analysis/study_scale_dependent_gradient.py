# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Scale-dependent gradient: longitudinal profiles, cell fluxes, cuts, pulses, placements and dose responses.

The symbolic arm is the revised rule refinements/aligned_scale_dependent_gradient.py.

Cell types: "A" is the growing tissue, "S" the ten stationary source cells at the wall. Packed action:
surface production 0-1 and decay 2-3, then secreted production 4-7, store decay 8-11 and release 12-15 for
ligands A, B, C, D. Observation columns: level, slope along x, slope along y for A (6-8), B (9-11),
C (12-14), D (15-17). Positions are (y, x) and the tissue grows along x from the wall at x = 0.
"""
import jax
import jax.numpy as jnp

A, B, C, D, DX = 6, 9, 12, 15, 16
HEADS = {"A": jnp.array([4, 8, 12]), "D": jnp.array([7, 11, 15])}
A_REF = .73                        # reference A level of the symbolic rule
SCALES = {"fbA_x0": 0., "fbA_x0.5": .5, "fbA_x2": 2.}
PLACES = {"place_0.5": .5, "place_1": 1., "place_1.5": 1.5, "place_2": 2., "place_2.5": 2.5}
PULSE_HOUR = 128


def steady_flux(action):
    """Release per hour of a store at steady state under held rates: r p / max(decay + r, 0.01)."""
    p, k, r = action[..., 4:8], action[..., 8:12], action[..., 12:16]
    return r*p/jnp.maximum(k + r, .01)


def _live_mean(values, live):
    return jnp.sum(jnp.where(live[:, None], values, 0.), axis=0)/jnp.maximum(jnp.sum(live), 1)


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    live = jnp.any(tf != 0, axis=-1)
    if condition.startswith("source_"):
        if kind != "S":
            return out
        columns = {"source_A_off": [12], "source_D_off": [15], "source_off": [12, 13, 14, 15]}[condition]
        return out.at[:, jnp.array(columns)].set(0.)
    if kind != "A" or condition in ("pulse_A", "pulse_D") or condition in PLACES:
        return out
    if condition.removesuffix("_pulse") in SCALES:
        # The A release decision reads a_ref + s (a - a_ref). s = 0 holds the reading.
        s = SCALES[condition.removesuffix("_pulse")]
        level = A_REF + s*(obs[:, A] - A_REF)
        changed = action(obs.at[:, A].set(level).at[:, A + 1:A + 3].multiply(s), tf, rec, key)
        return out.at[:, HEADS["A"]].set(changed[:, HEADS["A"]])
    # Flatten: one decision reads the mean over living tissue cells instead of the local value.
    flat = {"flat_D_to_D": ("D", slice(D, D + 3)), "flat_D_to_A": ("A", slice(D, D + 3)),
            "flat_Dlevel_to_D": ("D", slice(D, D + 1)), "flat_Dslope_to_D": ("D", slice(DX, DX + 2)),
            "flat_Dlevel_to_A": ("A", slice(D, D + 1)), "flat_Dslope_to_A": ("A", slice(DX, DX + 2)),
            "flat_A_to_D": ("D", slice(A, A + 3)), "flat_Bslope_to_D": ("D", slice(B + 1, B + 3))}
    if condition in ("flat_B", "flat_C", "flat_BC"):
        # The A and D release decisions read the tissue-mean B or C (level and slopes): age without position.
        changed_obs = obs
        for name, start in (("B", B), ("C", C)):
            if name in condition[5:]:
                mean = _live_mean(obs[:, start:start + 3], live)
                changed_obs = changed_obs.at[:, start:start + 3].set(jnp.broadcast_to(mean, (obs.shape[0], 3)))
        changed = action(changed_obs, tf, rec, key)
        both = jnp.concatenate([HEADS["A"], HEADS["D"]])
        return out.at[:, both].set(changed[:, both])
    if condition in ("old_B", "old_C"):
        # The A and D release decisions read the level of B (13.3) or C (1.1) of an old sheet at every age.
        # The slopes stay as sensed.
        start, level = (B, 13.3) if condition == "old_B" else (C, 1.1)
        changed = action(obs.at[:, start].set(level), tf, rec, key)
        both = jnp.concatenate([HEADS["A"], HEADS["D"]])
        return out.at[:, both].set(changed[:, both])
    head, columns = flat[condition]
    mean = _live_mean(obs[:, columns], live)
    changed = action(obs.at[:, columns].set(jnp.broadcast_to(mean, obs[:, columns].shape)), tf, rec, key)
    return out.at[:, HEADS[head]].set(changed[:, HEADS[head]])


def transform(env, state, time, condition):
    if condition in ("pulse_A", "pulse_D") or condition.endswith("_pulse"):
        index, dose = (3, 3.) if condition == "pulse_D" else (0, .4)
        add = lambda s: env.rebuild_step_cache(s.replace(fields=s.fields.at[index].add(dose)))
        return jax.lax.cond(time == PULSE_HOUR, add, lambda s: s, state)
    if condition in PLACES:
        start = PLACES[condition]

        def impose(s):     # hold a seven-unit sheet with its source cells at x = start
            tissue, source = s.pops["A"], s.pops["S"]
            old = source.pos[:, 1].mean()
            x = tissue.pos[:, 1]
            span = jnp.max(jnp.where(tissue.alive, x - old, 0.))
            moved = start + (x - old)*7./jnp.maximum(span, .01)
            tissue = tissue.replace(pos=tissue.pos.at[:, 1].set(jnp.where(tissue.alive, moved, x)))
            source = source.replace(pos=source.pos.at[:, 1].set(start))
            return env.rebuild_step_cache(s.replace(pops={**s.pops, "A": tissue, "S": source}))
        return jax.lax.cond(time >= PULSE_HOUR, impose, lambda s: s, state)
    return state


def measure(env, state, nxt, obs, actions):
    from teloscope_scale_dependent_gradient.rewards import GradientParams, components
    signals = dict(pos={t: p.pos for t, p in nxt.pops.items()}, alive={t: p.alive for t, p in nxt.pops.items()},
                   fields=nxt.fields, field_names=env.world_static.field_names, world_size=env.world_static.size)
    score = components(GradientParams(), signals)
    tissue, source = state.pops["A"], state.pops["S"]
    flux = nxt.field_efflux
    out = {("hour_score" if k == "score" else k): score[k] for k in ("score", "rmse", "sheet_length", "source_x", "edge_x", "source_mean", "edge_mean",
                                 "transverse_variance")}
    out.update(
        profile=nxt.fields.mean(axis=1),                       # (ligand, x): mean across the sheet width
        profile_sd_A=nxt.fields[0].std(axis=0),
        cell_x=tissue.pos[:, 1], cell_y=tissue.pos[:, 0], cell_alive=tissue.alive,
        cell_next_x=nxt.pops["A"].pos[:, 1], cell_next_alive=nxt.pops["A"].alive,
        cell_obs=obs["A"][:, jnp.array([A, B, C, D, DX, D + 2, A + 1, C + 1])],
        cell_flux=flux["A"], cell_store=tissue.biochem.sec, cell_steady=steady_flux(actions["A"]),
        source_flux=flux["S"], source_obs=obs["S"][:, jnp.array([A, B, C, D, DX])],
        source_steady=steady_flux(actions["S"]), world=nxt.fields.mean(axis=(1, 2)))
    return out


def probe(ctx):
    """Mean steady release against one sensed input, every other input at its recorded natural value."""
    np = ctx.np
    ref = ctx.reference()
    out = {}
    grids = {"A": np.linspace(0., 1.6, 17), "D": np.linspace(3., 14.5, 24), "DX": np.linspace(-2.6, .6, 17),
             "C": np.linspace(.4, 2.6, 12), "B": np.linspace(0., 16., 17), "BX": np.linspace(-3., 2.25, 8)}
    columns = {"A": A, "D": D, "DX": DX, "C": C, "B": B, "BX": B + 1}
    steps = {"A": .2, "D": 1.5, "DX": .4, "C": .3, "B": 2., "BX": 1.}
    c_levels = np.array([.6, 2.6])
    for kind, stage, hours in (("A", "mature", slice(96, 256)), ("A", "early", slice(16, 48)),
                               ("S", "mature", slice(96, 256))):
        alive = np.asarray(ref[f"populations/{kind}/alive"][:-1][hours]).astype(bool).reshape(-1)
        obs = np.asarray(ref[f"inputs/{kind}/obs"][hours]).reshape(-1, 18)[alive]
        tf = np.asarray(ref[f"inputs/{kind}/tf"][hours]).reshape(len(alive), -1)[alive]
        rec = np.asarray(ref[f"inputs/{kind}/rec"][hours]).reshape(len(alive), -1)[alive]
        pick = np.random.default_rng(104).choice(len(obs), min(2000, len(obs)), replace=False)
        obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
        tag = f"{kind}_{stage}"
        out[f"{tag}_natural"] = np.asarray(obs[:, np.array([A, B, C, D, DX])])
        for arm, policy in (("neural", ctx.neural(kind)), ("symbolic", ctx.symbolic(kind))):
            def mean_flux(o):
                acts = jnp.stack([policy(o, tf, rec, jax.random.PRNGKey(k)) for k in range(4)])
                return np.asarray(steady_flux(acts).mean(axis=(0, 1))), np.asarray(acts.mean(axis=(0, 1)))
            out[f"{arm}_{tag}_flux"], out[f"{arm}_{tag}_action"] = mean_flux(obs)
            # Per-state steady flux, for the natural relation between release and position cues.
            acts = jnp.stack([policy(obs, tf, rec, jax.random.PRNGKey(k)) for k in range(4)])
            out[f"{arm}_{tag}_state_flux"] = np.asarray(steady_flux(acts).mean(axis=0))
            for name, column in columns.items():
                rows = [mean_flux(obs.at[:, column].set(float(level))) for level in grids[name]]
                out[f"{arm}_{tag}_by_{name}"] = np.stack([r[0] for r in rows])
                out[f"{arm}_{tag}_action_by_{name}"] = np.stack([r[1] for r in rows])
                # Increment probe: mean change of release per unit of the input, shifted on each recorded state.
                up, down = mean_flux(obs.at[:, column].add(steps[name]))[0], mean_flux(obs.at[:, column].add(-steps[name]))[0]
                out[f"{arm}_{tag}_gain_{name}"] = (up - down)/(2*steps[name])
            # Slope response at a low and a high C level: does the slope act relative to C?
            out[f"{arm}_{tag}_by_DX_at_C"] = np.stack([np.stack([mean_flux(obs.at[:, C].set(float(c)).at[:, DX].set(float(v)))[0]
                                                                  for v in grids["DX"]]) for c in c_levels])
    for name, grid in grids.items():
        out[f"grid_{name}"] = grid
    out["c_levels"] = c_levels
    return out
