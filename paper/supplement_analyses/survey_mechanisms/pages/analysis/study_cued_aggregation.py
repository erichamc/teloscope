# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cued aggregation: per-cell series, motor cuts, gain and speed scaling, and open-loop steering probes.

The symbolic arm is the revised rule refinements/aligned_cued_aggregation.py.

Observation columns: 0 cue, 7 C level, 8-9 C gradient (x, y), 10 D level, 11-12 D gradient (x, y).
Packed action: 4-7 synthesis, 8-11 store decay, 12-15 release (ligands A-D), 16-17 velocity (y, x).
"""
import jax
import jax.numpy as jnp
from biomarl.envs.core.biochem_update import update_secreted_internal

CUE, C, D = 0, 7, 10
GC, GD = (8, 9), (11, 12)
VEL = slice(16, 18)
DIRECTIONS = (2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18)     # every gradient and contact direction
SPEED = {f"speed_x{s:g}": s for s in (.25, .5, .75)}
GAIN = {f"{name}gain_x{s:g}": (cols, s) for name, cols in (("C", GC), ("D", GD)) for s in (.1, .25, .5, 2., 4.)}
DRIFT = {"no_drift": 0., "drift_x0.5": .5, "drift_x1.5": 1.5}
PERIOD = 64          # hours per half cycle of the imposed square cue


def schedule(name, hour, cue):
    """The cue every action reads: the world's own (natural), a square wave, or a constant level."""
    if name == "natural":
        return cue
    if name == "square":            # high for 64 h, low for 64 h, twice
        return jnp.where((hour // PERIOD) % 2 == 0, 1., 0.) + 0.*cue
    if name.startswith("level"):
        return float(name[5:]) + 0.*cue
    raise ValueError(name)


def transform(env, state, time, condition):
    """Pass the hour to intervene through the second entry of the constant policy vector (natively 0)."""
    if condition == "native":
        return state
    pop = state.pops["A"]
    tf = pop.biochem.tf.at[:, 1].set(jnp.asarray(time, pop.biochem.tf.dtype) + 1.)
    return state.replace(pops={**state.pops, "A": pop.replace(biochem=pop.biochem.replace(tf=tf))})


def intervene(kind, obs, tf, rec, key, action, condition):
    """condition is "<schedule>" or "<schedule>+<cut>" or "<cut>" (natural schedule).

    Every cut changes what the velocity head reads or commands, or stops a release. Other actions are native.
    """
    hour, tf = tf[:, 1] - 1., tf.at[:, 1].set(0.)
    first, _, cut = condition.partition("+")
    if not first.startswith(("natural", "square", "level")):
        first, cut = "natural", condition
    obs = obs.at[:, CUE].set(schedule(first, hour, obs[:, CUE]))
    out = action(obs, tf, rec, key)
    if not cut:
        return out
    if cut in SPEED:
        return out.at[:, VEL].multiply(SPEED[cut])
    if cut in GAIN:
        cols, scale = GAIN[cut]
        changed = obs.at[:, jnp.asarray(cols)].multiply(scale)
    elif cut == "hide_C_motor":
        changed = obs.at[:, jnp.asarray(GC)].set(0.)
    elif cut == "hide_D_motor":
        changed = obs.at[:, jnp.asarray(GD)].set(0.)
    elif cut == "hide_D_high_motor":    # the motor reads no D gradient while the cue is above 0.5
        changed = obs.at[:, jnp.asarray(GD)].multiply((obs[:, CUE:CUE + 1] < .5).astype(obs.dtype))
    elif cut == "hide_C_low_motor":     # the motor reads no C gradient while the cue is below 0.5
        changed = obs.at[:, jnp.asarray(GC)].multiply((obs[:, CUE:CUE + 1] >= .5).astype(obs.dtype))
    elif cut == "step_cue_motor":       # the motor reads the cue as 1 above 0.5 and as 0 below
        changed = obs.at[:, CUE].set((obs[:, CUE] >= .5).astype(obs.dtype))
    elif cut == "hide_AB_motor":        # the motor reads no A or B (levels and gradients). The rule has neither
        changed = obs.at[:, 1:7].set(0.)
    elif cut == "hide_CD_motor":
        changed = obs.at[:, jnp.asarray(GC + GD)].set(0.)
    elif cut == "flip_cue_motor":
        changed = obs.at[:, CUE].set(1. - obs[:, CUE])
    elif cut == "C_level_0_motor":      # the motor reads no local C, so C cannot damp the climb
        changed = obs.at[:, C].set(0.)
    elif cut in ("chem_cue_low", "chem_cue_high"):   # secretion reads a fixed cue, the motor the real one
        fixed = action(obs.at[:, CUE].set(0. if cut == "chem_cue_low" else 1.), tf, rec, key)
        return out.at[:, :16].set(fixed[:, :16])
    elif cut == "undamp_D_motor":       # the pull of the D gradient is taken as if local C were zero
        def pull(o):
            return action(o, tf, rec, key)[:, VEL] - action(o.at[:, jnp.asarray(GD)].set(0.), tf, rec, key)[:, VEL]
        return out.at[:, VEL].add(pull(obs.at[:, C].set(0.)) - pull(obs))
    elif cut in DRIFT:
        # Scale the drift: the part of the velocity that stays the same when every sensed direction is reversed.
        mirror = obs.at[:, jnp.asarray(DIRECTIONS)].multiply(-1.)
        even = jnp.stack([(action(obs, tf, rec, k)[:, VEL] + action(mirror, tf, rec, k)[:, VEL])/2
                          for k in jax.random.split(key, 4)]).mean(axis=0)
        return out.at[:, VEL].add((DRIFT[cut] - 1.)*even)
    elif cut == "release_off":
        return out.at[:, 12:16].set(0.)
    elif cut == "release_C_off":
        return out.at[:, 14].set(0.)
    elif cut == "release_D_off":
        return out.at[:, 15].set(0.)
    else:
        raise ValueError(condition)
    return out.at[:, VEL].set(action(changed, tf, rec, key)[:, VEL])


def measure(env, state, nxt, obs, actions):
    act, pop = actions["A"], state.pops["A"]
    _, flux = update_secreted_internal(pop.biochem.sec, act[:, 4:8], act[:, 8:12], act[:, 12:16], 1.)
    names = env.world_static.field_names
    return {"cue": nxt.fields[names.index("cue")].mean(), "pos": nxt.pops["A"].pos, "obs": obs["A"],
            "start": pop.pos,
            "vel": act[:, VEL], "flux": flux, "store": pop.biochem.sec,
            "field_C": nxt.fields[names.index("secC")].mean(), "field_D": nxt.fields[names.index("secD")].mean()}


def probe(ctx):
    """Mean velocity along an imposed gradient, with every other input at its recorded natural value.

    The gradient of one ligand is replaced by a vector of the given size along +x, -x, +y and -y in turn, and
    the velocity component along that vector is averaged over the four directions, recorded states and keys.
    """
    np = ctx.np
    ref = ctx.reference()
    obs = np.asarray(ref["inputs/A/obs"][24:]).reshape(-1, 19)
    tf = np.asarray(ref["inputs/A/tf"][24:]).reshape(len(obs), -1)
    rec = np.asarray(ref["inputs/A/rec"][24:]).reshape(len(obs), -1)
    rng = np.random.default_rng(1)
    out = {"natural_cue": obs[:, CUE], "natural_C": obs[:, C], "natural_D": obs[:, D],
           "natural_gC": np.hypot(obs[:, 8], obs[:, 9]), "natural_gD": np.hypot(obs[:, 11], obs[:, 12])}
    sets = {"high": np.flatnonzero(obs[:, CUE] >= .65), "low": np.flatnonzero(obs[:, CUE] <= .35)}
    sets = {k: rng.choice(v, min(1500, len(v)), replace=False) for k, v in sets.items()}
    out.update({f"n_{k}": len(v) for k, v in sets.items()})
    first = np.asarray(ref["inputs/A/obs"])
    assert first[3:25, :, CUE].min() >= .65
    count = 22*first.shape[1]
    obs = np.concatenate([obs, first[3:25].reshape(count, 19)])
    tf = np.concatenate([tf, np.asarray(ref["inputs/A/tf"][3:25]).reshape(count, -1)])
    rec = np.concatenate([rec, np.asarray(ref["inputs/A/rec"][3:25]).reshape(count, rec.shape[1])])
    early = np.arange(len(obs) - count, len(obs))
    out.update(early_C=obs[early, C], early_D=obs[early, D], n_early=len(early))
    directions = ((1., 0.), (-1., 0.), (0., 1.), (0., -1.))          # (x, y)
    keys = [jax.random.PRNGKey(k) for k in range(3)]

    def along(policy, rows, cols, size, edit=None, states=None):
        """Mean velocity component along an imposed gradient of the ligand in `cols`."""
        o, t, r = (jnp.asarray(x) for x in (states or (obs[rows], tf[rows], rec[rows])))
        if edit is not None:
            o = edit(o)
        total = 0.
        for ex, ey in directions:
            changed = o.at[:, cols[0]].set(size*ex).at[:, cols[1]].set(size*ey)
            v = jnp.stack([policy(changed, t, r, k)[:, VEL] for k in keys]).mean(axis=0)   # (y, x)
            total = total + (v[:, 1]*ex + v[:, 0]*ey).mean()
        return float(total/4)

    grids = {"gradient": np.r_[0., .01, .02, .04, .07, .1, .15, .2, .3, .45, .7, 1., 1.5],
             "cue": np.linspace(0, 1, 21), "C": np.r_[0., .05, .1, .2, .3, .45, .6, .8, 1., 1.3, 1.6, 2.],
             "C_wide": np.r_[0., .25, .5, .75, 1., 1.5, 2., 2.5, 3., 3.5, 4.]}
    out.update({f"grid_{k}": v for k, v in grids.items()})
    both = np.r_[sets["high"][:750], sets["low"][:750]]
    out["natural_C_both"] = obs[both, C]

    def drift(policy, rows, size, cue):
        """Size of the mean velocity over cells and over the four directions of an imposed C gradient.

        The D gradient is removed, so this is the part of the velocity that does not follow a gradient.
        """
        o, t, r = jnp.asarray(obs[rows]), jnp.asarray(tf[rows]), jnp.asarray(rec[rows])
        o = o.at[:, CUE].set(cue).at[:, jnp.asarray(GD)].set(0.)
        total = 0.
        for ex, ey in directions:
            changed = o.at[:, GC[0]].set(size*ex).at[:, GC[1]].set(size*ey)
            total = total + jnp.stack([policy(changed, t, r, k)[:, VEL] for k in keys]).mean(axis=(0, 1))
        return np.asarray(total/4)                                    # (y, x)
    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        for ligand, cols in (("C", GC), ("D", GD)):
            for phase in ("high", "low"):
                out[f"{arm}_{ligand}_{phase}"] = np.array(
                    [along(policy, sets[phase], cols, g) for g in grids["gradient"]])
            # Steering against the cue level, at a fixed imposed gradient of 0.2.
            out[f"{arm}_{ligand}_by_cue"] = np.array(
                [along(policy, both, cols, .2, lambda o, c=c: o.at[:, CUE].set(float(c))) for c in grids["cue"]])
        # Pull of a D gradient of 0.1 at high cue against the local C level, and the reverse.
        out[f"{arm}_D_by_C"] = np.array(
            [along(policy, sets["high"], GD, .1, lambda o, c=c: o.at[:, C].set(float(c))) for c in grids["C"]])
        out[f"{arm}_D_by_C_noCgrad"] = np.array(
            [along(policy, sets["high"], GD, .1,
                   lambda o, c=c: o.at[:, C].set(float(c)).at[:, jnp.asarray(GC)].set(0.)) for c in grids["C"]])
        # The same on early high-cue states (hours 3-24 of the first recorded world, cue 0.99), where C is
        # still scarce. The damping of the symbolic policy was calibrated on such states.
        out[f"{arm}_D_by_C_early"] = np.array(
            [along(policy, early, GD, .1, lambda o, c=c: o.at[:, C].set(float(c))) for c in grids["C"]])
        out[f"{arm}_C_by_C"] = np.array(
            [along(policy, sets["high"], GC, .1, lambda o, c=c: o.at[:, C].set(float(c))) for c in grids["C"]])
        # Climb of a C gradient of 0.1 at cue 1 against the local C level, and the full curves at cue 1 and 0.
        out[f"{arm}_C_by_C_cue1"] = np.array(
            [along(policy, both, GC, .1, lambda o, c=c: o.at[:, CUE].set(1.).at[:, C].set(float(c)))
             for c in grids["C_wide"]])
        for ligand, cols in (("C", GC), ("D", GD)):
            for cue in (1., 0.):
                out[f"{arm}_{ligand}_cue{cue:g}"] = np.array(
                    [along(policy, both, cols, g, lambda o, cue=cue: o.at[:, CUE].set(cue)) for g in grids["gradient"]])
        # The first hours of the recorded world, before ligand has accumulated: speed per unit gradient at cue 1
        # (gradient 0.05), for C and D, and for C with the cell's own ligand B (column 4) set to a later level.
        for a, b in ((1, 3), (3, 6), (6, 12), (12, 24)):
            states = tuple(np.asarray(ref[f"inputs/A/{k}"][a:b]).reshape((b - a)*first.shape[1], -1) for k in ("obs", "tf", "rec"))
            for ligand, cols in (("C", GC), ("D", GD)):
                out[f"{arm}_first_{ligand}_{a}_{b}"] = along(policy, None, cols, .05, lambda o: o.at[:, CUE].set(1.), states)/.05
            out[f"{arm}_first_C_{a}_{b}_B4"] = along(policy, None, GC, .05, lambda o: o.at[:, CUE].set(1.).at[:, 4].set(4.), states)/.05
            out[f"first_B_{a}_{b}"] = float(states[0][:, 4].mean())
        # Drift: the velocity that remains when the C gradient is imposed in the four directions in turn.
        for cue in (1., 0.):
            out[f"{arm}_drift_cue{cue:g}"] = np.stack([drift(policy, both, g, cue) for g in grids["gradient"]])
        # Secretion actions on natural states, by cue phase, and against the cue level.
        for phase in ("high", "low"):
            o, t, r = (jnp.asarray(x[sets[phase]]) for x in (obs, tf, rec))
            out[f"{arm}_actions_{phase}"] = np.asarray(jnp.stack([policy(o, t, r, k) for k in keys]).mean(axis=(0, 1)))
            # Spread of the sampled velocity around its mean at fixed inputs (per axis, over 8 keys).
            sampled = jnp.stack([policy(o, t, r, jax.random.PRNGKey(100 + k))[:, VEL] for k in range(8)])
            out[f"{arm}_motor_sd_{phase}"] = np.asarray(sampled.std(axis=0, ddof=1).mean())
            out[f"{arm}_motor_mean_{phase}"] = np.asarray(jnp.linalg.norm(sampled.mean(axis=0), axis=1).mean())
        o, t, r = (jnp.asarray(x[both]) for x in (obs, tf, rec))
        out[f"{arm}_actions_by_cue"] = np.stack(
            [np.asarray(jnp.stack([policy(o.at[:, CUE].set(float(c)), t, r, k) for k in keys]).mean(axis=(0, 1)))
             for c in grids["cue"]])
    return out
