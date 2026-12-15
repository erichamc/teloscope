# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Population control: colony series, cuts of single inputs, D supply scaling and open-loop responses.

Packed action: surface production 0-1, surface decay 2-3, synthesis 4-7 (A, B, C, D), store decay 8-11,
release 12-15, division command 16, death command 17. Observation: contact 0-5, then level and gradient
(x, y) of A 6-8, B 9-11, C 12-14, D 15-17.

Set STUDY_032_CELLS=1 to record per-cell inputs and decisions as well (used for the native replays).
Raw output of the page lives in analysis_outputs/survey_mechanism_pages/032/aligned (the symbolic arm is the
revised rule, refinements/aligned_population_control.py).
"""
import os
from pathlib import Path

import jax
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal

CELLS = os.environ.get("STUDY_032_CELLS") == "1"
RAW = Path(os.environ.get("BIOMARL_CHECKOUT", Path(__file__).resolve().parents[6] / "biomarl")) / "analysis_outputs/survey_mechanism_pages/032/aligned"
A, B, C, D = 6, 9, 12, 15
SYN_D, DECAY_D, RELEASE_D, BIRTH, DEATH = 7, 11, 15, 16, 17
MATURE_D = 4.90
SUPPLY = {f"supply_x{s:g}": s for s in (.25, .5, .75, 1.25, 1.5, 2.)}


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition in SUPPLY:                       # D synthesis scaled: the store and its release scale with it
        return out.at[:, SYN_D].multiply(SUPPLY[condition])
    if condition == "D_release_off":
        return out.at[:, RELEASE_D].set(0.)
    if condition == "death_off":
        return out.at[:, DEATH].set(0.)
    if condition == "hold_D_release":             # the release decision reads the mature D level
        held = action(obs.at[:, D].set(MATURE_D), tf, rec, key)
        return out.at[:, RELEASE_D].set(held[:, RELEASE_D])
    if condition == "hold_D_synthesis":
        held = action(obs.at[:, D].set(MATURE_D), tf, rec, key)
        return out.at[:, SYN_D].set(held[:, SYN_D])
    name, head = condition.rsplit("_", 1)         # hide_<input>_<birth|death>
    columns = {"hide_D": slice(15, 18), "hide_A": slice(6, 9), "hide_B": slice(9, 12), "hide_C": slice(12, 15),
               "hide_contact": slice(0, 6), "hide_Dlevel": slice(15, 16)}[name]
    index = {"birth": BIRTH, "death": DEATH}[head]
    changed = action(obs.at[:, columns].set(0.), tf, rec, key)
    return out.at[:, index].set(changed[:, index])


def measure(env, state, nxt, obs, actions):
    pop, act, o = state.pops["A"], actions["A"], obs["A"]
    live = pop.alive
    n = jnp.maximum(live.sum(), 1)
    mean = lambda x: (x*live).sum()/n
    store, flux = update_secreted_internal(pop.biochem.sec, act[:, 4:8], act[:, 8:12], act[:, 12:16], 1.)
    eligible = live & (pop.division_elapsed >= 21.)
    young = live & (pop.death_elapsed < 5.)       # daughters and added cells in their first five hours
    out = {"before": live.sum(), "eligible": eligible.sum(), "young": young.sum(),
           "births": nxt.birth_parent["A"].sum(), "deaths": nxt.self_destruct["A"].sum(),
           "birth_commands": (live*act[:, BIRTH]).sum(), "death_commands": (live*act[:, DEATH]).sum(),
           "young_death_commands": (young*act[:, DEATH]).sum(),
           "eligible_birth_commands": (eligible*act[:, BIRTH]).sum(),
           "pulse_next": state.pulse_next_step["A"],
           "field": state.fields.mean(axis=(-2, -1)), "field_next": nxt.fields.mean(axis=(-2, -1)),
           "efflux": (flux*live[:, None]).sum(axis=0), "store": (pop.biochem.sec*live[:, None]).sum(axis=0),
           "sensed": (o*live[:, None]).sum(axis=0)/n,
           "synthesis": (act[:, 4:8]*live[:, None]).sum(axis=0)/n,
           "decay": (act[:, 8:12]*live[:, None]).sum(axis=0)/n,
           "release": (act[:, 12:16]*live[:, None]).sum(axis=0)/n,
           "surface": (pop.biochem.surf*live[:, None]).sum(axis=0)/n}
    if CELLS:
        out.update({"cell/alive": live, "cell/obs": o, "cell/act": act, "cell/age": pop.death_elapsed,
                    "cell/clock": pop.division_elapsed, "cell/parent": pop.parent_id, "cell/life": pop.life_id,
                    "cell/pos": pop.pos, "cell/store": pop.biochem.sec, "cell/flux": flux,
                    "cell/surface": pop.biochem.surf})
    return out


def probe(ctx):
    """Mean decision against one sensed input on recorded states of the neural tissue, other inputs as recorded.

    Classes: cells free to divide (clock at or past 21 h), daughters at their first decision, residents (at
    least 24 h old), all after hour 96; founding cells (hours 0-41) and mature cells (hours 128-255).
    """
    np = ctx.np
    tf_row = np.asarray(ctx.reference()["inputs/A/tf"])[0, 0]
    rows = {name: [] for name in ("free", "daughter", "resident", "founding", "mature")}
    for seed in range(67201, 67217):
        with np.load(RAW/f"neural-native-{seed}.npz") as z:
            alive, age, parent, clock = z["cell/alive"], z["cell/age"], z["cell/parent"], z["cell/clock"]
            obs, store = z["cell/obs"], z["cell/store"][..., 3]
        hour = np.arange(len(alive))[:, None]*np.ones((1, alive.shape[1]))
        masks = {"free": alive & (clock >= 21) & (hour >= 96), "daughter": alive & (age == 0) & (parent >= 0) & (hour >= 96),
                 "resident": alive & (age >= 24) & (hour >= 96), "founding": alive & (hour < 42),
                 "mature": alive & (hour >= 128)}
        for name, mask in masks.items():
            rows[name].append(np.column_stack([obs[mask], store[mask]]))
    rng = np.random.default_rng(32)
    out = {}
    grids = {("free", "D"): np.linspace(2.5, 6.5, 33), ("free", "C"): np.linspace(0., .5, 26),
             ("free", "B"): np.linspace(3., 12., 19), ("daughter", "D"): np.linspace(3., 8., 41),
             ("resident", "D"): np.linspace(3., 8., 41), ("daughter", "A"): np.linspace(0., 2.5, 21),
             ("daughter", "B"): np.linspace(3., 11., 17), ("daughter", "H"): np.linspace(0., 2., 21),
             ("daughter", "C"): np.linspace(0., .8, 17), ("resident", "C"): np.linspace(0., .8, 17),
             ("founding", "D"): np.linspace(0., 6., 25), ("mature", "D"): np.linspace(0., 6., 25)}
    column = {"A": A, "B": B, "C": C, "D": D}
    policies = {"neural": ctx.neural("A"), "symbolic": ctx.symbolic("A")}
    for name, parts in rows.items():
        table = np.concatenate(parts)
        pick = rng.choice(len(table), min(2000, len(table)), replace=False)
        obs, store = jnp.asarray(table[pick, :18]), jnp.asarray(table[pick, 18])
        tf = jnp.tile(jnp.asarray(tf_row), (len(obs), 1))
        rec = jnp.zeros((len(obs), 0))
        out[f"{name}/natural"] = np.asarray(obs).mean(axis=0)
        out[f"{name}/natural_sd"] = np.asarray(obs).std(axis=0)
        for (kind, variable), grid in grids.items():
            if kind != name:
                continue
            out[f"{name}/grid_{variable}"] = grid
            for arm, policy in policies.items():
                curve, efflux = [], []
                for level in grid:
                    if variable == "H":     # scale both contact sums to the stated total
                        total = jnp.maximum(obs[:, 0] + obs[:, 3], 1e-6)
                        changed = obs.at[:, 0].multiply(level/total).at[:, 3].multiply(level/total)
                    else:
                        changed = obs.at[:, column[variable]].set(float(level))
                    acts = jnp.stack([policy(changed, tf, rec, jax.random.PRNGKey(k)) for k in range(8)])
                    curve.append(np.asarray(acts.mean(axis=(0, 1))))
                    # D released in the hour from the recorded store under the changed rates
                    flux = update_secreted_internal(store[None], acts[..., SYN_D], acts[..., DECAY_D],
                                                    acts[..., RELEASE_D], 1.)[1]
                    efflux.append(float(flux.mean()))
                out[f"{name}/{arm}_by_{variable}"] = np.stack(curve)
                out[f"{name}/{arm}_efflux_by_{variable}"] = np.asarray(efflux)
    return out
