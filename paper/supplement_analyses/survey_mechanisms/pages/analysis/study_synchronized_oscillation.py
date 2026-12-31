# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Synchronized oscillation: sheet-level series, closed-loop cuts and open-loop dose responses."""
import jax
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal

A, D = 6, 15                       # sensed extracellular levels
PROD, DECAY, RELEASE, UPTAKE = (slice(4, 8), slice(8, 12), slice(12, 16), slice(16, 20))
SCALES = {f"uptake_x{s:g}": s for s in (0., .02, .05, .1, .25, .5, .75, 1.25)}
# A cut hides one sensed level from one action: that action reads the median of the recorded states
# (A = 3.76, D = 1.42, which is also the switch level of A synthesis) and every other action reads the real level.
CUTS = {"hold_D_at_A": (D, 1.42, 4),             # A synthesis does not see D
        "hold_A_at_D_synthesis": (A, 3.76, 7),   # D synthesis does not see A
        "hold_D_at_D_synthesis": (D, 1.42, 7),   # D synthesis does not see D
        "hold_A_at_D_release": (A, 3.76, 15),    # D release does not see A
        "hold_A_at_D_uptake": (A, 3.76, 19)}     # D uptake does not see A
# Recorded medians of the inputs that the symbolic rule does not read: the contact sums, the levels of the
# other two ligands, and every gradient and contact direction.
OTHER = {0: .33, 3: .53, 9: .15, 12: .09, **{c: 0. for c in (1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17)}}


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition in SCALES:
        return out.at[:, 19].multiply(SCALES[condition])
    if condition == "only_A_and_D":      # every action reads the levels of A and D and nothing else
        for column, value in OTHER.items():
            obs = obs.at[:, column].set(value)
        return action(obs, tf, rec, key)
    column, value, head = CUTS[condition]
    held = action(obs.at[:, column].set(value), tf, rec, key)
    return out.at[:, head].set(held[:, head])


def measure(env, state, nxt, obs, actions):
    act, pop, o = actions["A"], state.pops["A"], obs["A"]
    store, flux = update_secreted_internal(pop.biochem.sec, act[:, PROD], act[:, DECAY], act[:, RELEASE], 1.)
    left = pop.pos[:, 1] < 5.
    return {"sensed_A": o[:, A].mean(), "sensed_D": o[:, D].mean(), "efflux_A": flux[:, 0].mean(),
            "efflux_D": flux[:, 3].mean(), "store_A": pop.biochem.sec[:, 0].mean(),
            "store_D": pop.biochem.sec[:, 3].mean(), "synthesis_A": act[:, 4].mean(),
            "synthesis_D": act[:, 7].mean(), "uptake_D": act[:, 19].mean(), "release_A": act[:, 12].mean(),
            "release_D": act[:, 15].mean(), "decay_A": act[:, 8].mean(), "decay_D": act[:, 11].mean(),
            "cell_efflux_A": flux[:, 0], "cell_sensed_D": o[:, D], "cell_sensed_A": o[:, A],
            "field_A": nxt.fields[0].mean(), "field_D": nxt.fields[3].mean(),
            "efflux_A_left": jnp.where(left, flux[:, 0], 0.).sum()/left.sum(),
            "efflux_A_right": jnp.where(~left, flux[:, 0], 0.).sum()/(~left).sum()}


def probe(ctx):
    """Mean action against one sensed level, with every other input at its recorded natural value, and
    against A and D together (the surface from which the constants of the revised rule were fitted)."""
    np = ctx.np
    ref = ctx.reference()
    obs = np.asarray(ref["inputs/A/obs"][64:160]).reshape(-1, 18)
    tf = np.asarray(ref["inputs/A/tf"][64:160]).reshape(len(obs), -1)
    rec = np.asarray(ref["inputs/A/rec"][64:160]).reshape(len(obs), -1)
    pick = np.random.default_rng(105).choice(len(obs), 2000, replace=False)
    obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
    out = {"natural_A": np.asarray(obs[:, A]), "natural_D": np.asarray(obs[:, D])}
    grids = {"D": np.linspace(.9, 2.0, 23), "A": np.linspace(0., 6., 25)}
    surface = {"A": np.linspace(0., 7., 15), "D": np.linspace(.9, 2.2, 14)}
    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        def mean(changed, keys=4):
            acts = jnp.stack([policy(changed, tf, rec, jax.random.PRNGKey(k)) for k in range(keys)])
            return np.asarray(acts.mean(axis=(0, 1)))

        for name, column in (("D", D), ("A", A)):
            out[f"{arm}_by_{name}"] = np.stack([mean(obs.at[:, column].set(float(level))) for level in grids[name]])
        out[f"{arm}_by_AD"] = np.stack([np.stack([mean(obs.at[:, A].set(float(a)).at[:, D].set(float(d)), 3)
                                                  for d in surface["D"]]) for a in surface["A"]])
        acts = jnp.stack([policy(obs, tf, rec, jax.random.PRNGKey(k)) for k in range(4)]).mean(axis=0)
        out[f"{arm}_natural"] = np.asarray(acts)
    out["grid_D"], out["grid_A"] = grids["D"], grids["A"]
    out["surface_A"], out["surface_D"] = surface["A"], surface["D"]
    return out
