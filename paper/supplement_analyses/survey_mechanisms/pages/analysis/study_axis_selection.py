# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Axis selection: cell-resolved series, cuts of one sensed input, and open-loop responses.

Closed-loop conditions (each changes what the cells read, never the medium, except the two D conditions):

    flat_<input>          every cell reads the tissue mean of <input> (A, C, contact, D)
    <input>_x<k>          the difference between a cell's reading and the tissue mean is multiplied by k
    hold_<input>_<level>  every cell reads <input> = <level> (A, B, C or D)
    scale_D_<k>           every cell reads k times the true D
    D_off_early           D release is zero during hours 0-7 
    D_rescue8             the same, then a centered D pulse without direction at hour 8

    dsource_<condition>   the same alteration, seen only by the three D commands
    only_<heads>_<condition>  the same alteration, seen only by one group of commands: surface (the two
                          markers), release (the A and C commands) or B (the soluble B commands)

The altered reading reaches every action except the three D commands, which keep the true reading,
so the D supply is untouched by a cut of the switch. The prefix dsource_ makes the opposite cut.
"""

import jax
import jax.numpy as jnp

import endpoints

COLUMNS = {"contact": (0, 1), "contactA": (0,), "contactB": (1,), "A": (2,), "B": (3,), "C": (4,), "D": (5,)}
D_HEADS = jnp.array([7, 11, 15])
HEADS = {"surface": jnp.array([0, 1, 2, 3]), "release": jnp.array([4, 6, 8, 10, 12, 14]), "B": jnp.array([5, 9, 13])}
POLARITY = endpoints.study("009").measure


def altered(obs, condition):
    if condition.startswith("flat_"):
        name, scale = condition[5:], 0.
    elif condition.startswith("hold_"):
        _, name, level = condition.split("_")
        return obs.at[:, COLUMNS[name][0]].set(float(level))
    elif condition.startswith("scale_D_"):
        return obs.at[:, 5].multiply(float(condition[8:]))
    else:
        name, scale = condition.split("_x")
        scale = float(scale)
    columns = jnp.array(COLUMNS[name])
    values = obs[:, columns]
    mean = values.mean(axis=0, keepdims=True)
    return obs.at[:, columns].set(jnp.maximum(mean + scale*(values - mean), 0.))


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition in ("D_off_early", "D_rescue8"):
        return out
    if condition.startswith("dsource_"):          # only the three D commands read the altered input
        changed = action(altered(obs, condition[8:]), tf, rec, key)
        return out.at[:, D_HEADS].set(changed[:, D_HEADS])
    if condition.startswith("only_"):             # only one group of commands reads the altered input
        _, group, rest = condition.split("_", 2)
        changed = action(altered(obs, rest), tf, rec, key)
        return out.at[:, HEADS[group]].set(changed[:, HEADS[group]])
    changed = action(altered(obs, condition), tf, rec, key)
    return changed.at[:, D_HEADS].set(out[:, D_HEADS])


def post_actions(env, state, obs, actions, key, time, condition):
    if condition not in ("D_off_early", "D_rescue8"):
        return actions
    a = actions["A"]
    return {"A": a.at[:, 15].set(jnp.where(time < 8, 0., a[:, 15]))}


def transform(env, state, time, condition):
    if condition != "D_rescue8":
        return state
    coordinate = (jnp.arange(64) + .5)*(10/64) - 5
    pulse = 4*jnp.exp(-(coordinate[:, None]**2 + coordinate[None, :]**2)/(2*1.5**2))
    add = lambda s: env.rebuild_step_cache(s.replace(fields=s.fields.at[3].add(pulse)))
    return jax.lax.cond(time == 8, add, lambda s: s, state)


def measure(env, state, nxt, obs, actions):
    pop = state.pops["A"]
    return {**POLARITY(env, state, nxt, obs, actions), "obs": obs["A"], "flux": nxt.field_efflux["A"],
            "surface": nxt.pops["A"].biochem.surf, "pos": pop.pos}


def probe(ctx):
    """Mean response to one sensed input, every other input as recorded in that policy's own tissue.

    States are cell-hours 2-24 (and 96-191) of worlds 81125-81148, replayed with this study in condition
    "native" before the probe. Derived outputs are computed
    per cell and then averaged: the release a constant command sustains, p r/(d + r), and the surface
    level it sustains, p/d. The symbolic policy is also evaluated on the neural states ("shared").
    The two policies display their markers at different levels, so each contact reading is probed over that
    policy's own range: 0 to the 99th percentile of the reading in its tissue (saved as <arm>_scale_<input>).
    """
    np = ctx.np
    tf_one = ctx.reference()["biochem/A/tf"][0, 0]

    def states(tissue, hours):
        rows = []
        for seed in range(81125, 81149):
            with np.load(ctx.replays/f"{tissue}-native-{seed}.npz") as z:
                rows.append(z["obs"][hours].reshape(-1, 6))
        rows = np.concatenate(rows)
        return rows[np.random.default_rng(9).choice(len(rows), 3000, replace=False)]

    def outputs(a):
        steady = lambda i: a[..., 4 + i]*a[..., 12 + i]/jnp.maximum(a[..., 8 + i] + a[..., 12 + i], .01)
        level = lambda i: a[..., i]/jnp.maximum(a[..., 2 + i], .01)
        return jnp.stack([steady(0), steady(1), steady(2), steady(3), level(0), level(1)], axis=-1)

    grids = {"contactA": (0, np.linspace(0, 1, 21)), "contactB": (1, np.linspace(0, 1, 21)),
             "A": (2, np.linspace(0, 8, 25)), "B": (3, np.linspace(0, 8, 17)), "C": (4, np.linspace(0, 3, 25)),
             "D": (5, np.linspace(0, 10, 26))}
    out = {"outputs": np.array(["release_A", "release_B", "release_C", "release_D", "surface_A", "surface_B"])}
    scale = {}
    for tissue in ("neural", "symbolic"):
        pooled = np.concatenate([states(tissue, slice(2, 25)), states(tissue, slice(96, 192))])
        scale[tissue] = {"contactA": float(np.quantile(pooled[:, 0], .99)), "contactB": float(np.quantile(pooled[:, 1], .99))}
    for window, hours in (("onset", slice(2, 25)), ("late", slice(96, 192))):
        for arm, tissue, policy in (("neural", "neural", ctx.neural("A")), ("symbolic", "symbolic", ctx.symbolic("A")),
                                    ("shared", "neural", ctx.symbolic("A"))):
            obs = jnp.asarray(states(tissue, hours))
            tf = jnp.broadcast_to(jnp.asarray(tf_one), (len(obs), len(tf_one)))
            rec = jnp.zeros((len(obs), 0))

            def mean(o):
                acts = jnp.stack([policy(o, tf, rec, jax.random.PRNGKey(k)) for k in range(4)])
                return np.asarray(outputs(acts).mean(axis=(0, 1)))

            out[f"{arm}_{window}_states"] = np.asarray(obs)
            out[f"{arm}_{window}_natural"] = mean(obs)
            for name, (column, grid) in grids.items():
                unit = scale[tissue].get(name, 1.)
                out[f"grid_{name}"], out[f"{arm}_scale_{name}"] = grid, unit
                out[f"{arm}_{window}_by_{name}"] = np.stack([mean(obs.at[:, column].set(float(v)*unit)) for v in grid])
            # The gain of the switch: release against sensed A with D held at each level of a grid.
            out["grid_gain_D"], out["grid_gain_A"] = np.linspace(0, 10, 21), np.linspace(0, 8, 9)
            out[f"{arm}_{window}_by_D_and_A"] = np.stack([np.stack(
                [mean(obs.at[:, 5].set(float(level)).at[:, 2].set(float(v))) for v in out["grid_gain_A"]])
                for level in out["grid_gain_D"]])
    return out
