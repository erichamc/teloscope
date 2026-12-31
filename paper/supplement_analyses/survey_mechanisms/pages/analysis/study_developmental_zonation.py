# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Developmental zonation: hooks for pages/tools/sim.py (hourly tissue series, cuts, perturbations, probes).

Cell types of the task: S (base cells, fixed), SC1 (basal stems), SC2 (mobile stems), A (far fate) and
B (near fate). Positions are (y, x). The base-to-far axis is x. Ligands are sensed at observation
columns 6 (A), 9 (B), 12 (C), 15 (D), each followed by its x and y slopes. Columns 0 and 3 are the contact
readings of the two surface ligands. The trained cells carry both, so a contact probe or cut sets both.
"""
import jax
import jax.numpy as jnp
from biomarl.envs.adapter.marl_env import _build_step_cache
from biomarl.envs.core.biochem_update import update_secreted_internal

CONTACT, B, DBX, DBY, D = 0, 9, 10, 11, 15
PROD, DECAY, RELEASE = slice(4, 8), slice(8, 12), slice(12, 16)
BIRTH = 16
# Daughter-type shares in the packed action: basal stems (self, mobile, far, near), mobile stems (self, far, near).
FAR = {"SC1": 19, "SC2": 18}
NEAR = {"SC1": 20, "SC2": 19}
DIE_SC2, VEL_X = 20, 22
EDGES = jnp.linspace(0., 10., 21)
SCALES = {f"dprod_x{s:g}": s for s in (.5, .7, 1.4, 2.)}
WHEN = 256
MOBILE_READS = {"mobile_D1": (D, 1.), "mobile_B2": (B, 2.), "mobile_B16": (B, 16.)}


def set_far_share(action, kind, share):
    """Give the far fate the fraction `share` of the terminal daughters, keeping their total."""
    total = action[:, FAR[kind]] + action[:, NEAR[kind]]
    return action.at[:, FAR[kind]].set(total*share).at[:, NEAR[kind]].set(total*(1. - share))


def far_share(action, kind):
    return action[:, FAR[kind]]/jnp.maximum(action[:, FAR[kind]] + action[:, NEAR[kind]], 1e-8)


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition in SCALES:                       # progeny make more or less D
        return out.at[:, 7].multiply(SCALES[condition]) if kind in ("A", "B") else out
    if condition.startswith("fate_") and kind == "SC1":
        # Only the choice between the two terminal fates reads the replaced input.
        changed = {"fate_D1": obs.at[:, D].set(1.), "fate_D10": obs.at[:, D].set(10.),
                   "fate_B2": obs.at[:, B].set(2.), "fate_B16": obs.at[:, B].set(16.),
                   "fate_flat": obs.at[:, DBX].set(0.).at[:, DBY].set(0.)}[condition]
        return set_far_share(out, kind, far_share(action(changed, tf, rec, key), kind))
    if condition == "divide_D5" and kind in ("SC1", "SC2"):   # only the division decision reads D = 5
        return out.at[:, BIRTH].set(action(obs.at[:, D].set(5.), tf, rec, key)[:, BIRTH])
    if condition == "divide_D5_basal" and kind == "SC1":
        return out.at[:, BIRTH].set(action(obs.at[:, D].set(5.), tf, rec, key)[:, BIRTH])
    if condition == "divide_B6" and kind == "SC1":             # only the division of basal stems reads B = 6
        return out.at[:, BIRTH].set(action(obs.at[:, B].set(6.), tf, rec, key)[:, BIRTH])
    if condition == "divide_C0" and kind == "SC1":             # only the division of basal stems reads no contact
        return out.at[:, BIRTH].set(action(obs.at[:, CONTACT].set(0.).at[:, 3].set(0.), tf, rec, key)[:, BIRTH])
    if condition in MOBILE_READS and kind == "SC2":            # only the division of mobile stems reads the level
        column, level = MOBILE_READS[condition]
        return out.at[:, BIRTH].set(action(obs.at[:, column].set(level), tf, rec, key)[:, BIRTH])
    if condition == "no_outward" and kind == "SC2":            # mobile stems keep every action but outward motion
        return out.at[:, VEL_X].set(0.)
    if condition == "no_mobile" and kind == "SC1":             # basal stems make no mobile stems
        share = out[:, 18]
        total = jnp.maximum(out[:, 19] + out[:, 20], 1e-8)
        return out.at[:, 18].set(0.).at[:, 19].multiply(1. + share/total).at[:, 20].multiply(1. + share/total)
    return out


def transform(env, state, time, condition):
    """At hour 256: remove the terminal cells with even life numbers, wash out the D field, or both."""
    if condition not in ("injury", "wash", "injury_wash"):
        return state

    def challenge(s):
        if condition in ("injury", "injury_wash"):
            pops, free = dict(s.pops), dict(s.freelist)
            for kind in ("A", "B"):
                p = pops[kind]
                pops[kind], free[kind], _ = env._remove_population_slots(p, free[kind], p.alive & (p.life_id % 2 == 0))
            s = s.replace(pops=pops, freelist=free)
        if condition in ("wash", "injury_wash"):
            s = s.replace(fields=s.fields.at[3].set(0))
        return s.replace(cache=_build_step_cache(env, s))

    return jax.lax.cond(time == WHEN, challenge, lambda s: s, state)


def _mean(values, mask):
    return jnp.sum(jnp.where(mask, values, 0.))/jnp.maximum(mask.sum(), 1)


def measure(env, state, nxt, obs, actions):
    out = {}
    # Fields before the decision, averaged across the tissue width.
    out["profile_B"], out["profile_D"] = state.fields[1].mean(axis=0), state.fields[3].mean(axis=0)
    for kind in ("S", "SC1", "SC2", "A", "B"):
        pop, act = state.pops[kind], actions[kind]
        alive = pop.alive
        _, flux = update_secreted_internal(pop.biochem.sec, act[:, PROD], act[:, DECAY], act[:, RELEASE], 1.)
        out[f"{kind}/efflux_B"], out[f"{kind}/efflux_D"] = _mean(flux[:, 1], alive), _mean(flux[:, 3], alive)
        out[f"{kind}/x"] = _mean(pop.pos[:, 1], alive)
        out[f"{kind}/density"] = jnp.histogram(jnp.where(alive, pop.pos[:, 1], -1.), EDGES)[0]
        for name, column in (("contact", CONTACT), ("B", B), ("dBx", DBX), ("D", D)):
            out[f"{kind}/sensed_{name}"] = _mean(obs[kind][:, column], alive)
    for kind in ("SC1", "SC2"):
        pop, act = state.pops[kind], actions[kind]
        out[f"{kind}/divide"] = _mean(act[:, BIRTH], pop.alive)
        out[f"{kind}/far_share"] = _mean(far_share(act, kind), pop.alive)
        out[f"{kind}/cell_D"] = jnp.where(pop.alive, obs[kind][:, D], jnp.nan)
        out[f"{kind}/cell_divide"] = act[:, BIRTH]
        out[f"{kind}/cell_far_share"] = far_share(act, kind)
        out[f"{kind}/cell_x"] = jnp.where(pop.alive, pop.pos[:, 1], jnp.nan)
        out[f"{kind}/cell_ready"] = pop.division_elapsed >= 12.
    out["SC1/mobile_share"] = _mean(actions["SC1"][:, 18], state.pops["SC1"].alive)
    out["SC2/self_share"] = _mean(actions["SC2"][:, 17], state.pops["SC2"].alive)
    out["SC2/die"] = _mean(actions["SC2"][:, DIE_SC2], state.pops["SC2"].alive)
    out["SC2/vx"] = _mean(actions["SC2"][:, VEL_X], state.pops["SC2"].alive)
    # Births in this hour by parent type, with the parent's position, and zone counts of each fate.
    for child in ("A", "B", "SC2"):
        old, new = state.pops[child], nxt.pops[child]
        born = new.alive & (~old.alive | (new.life_id != old.life_id))
        zone = jnp.clip(jnp.floor(.3*new.pos[:, 1]).astype(int), 0, 2)
        if child != "SC2":
            out[f"zone_{child}"] = jnp.stack([jnp.sum(new.alive & (zone == k)) for k in range(3)])
        for parent in ("SC1", "SC2"):
            dad = state.pops[parent]
            match = (new.parent_id[:, None] == dad.life_id[None, :]) & dad.alive[None, :]
            mine = born & jnp.any(match, axis=1)
            out[f"born/{parent}_{child}"] = mine.sum()
            out[f"born_x/{parent}_{child}"] = jnp.sum(jnp.where(mine, jnp.sum(match*dad.pos[None, :, 1], axis=1), 0.))
            out[f"born_D/{parent}_{child}"] = jnp.sum(jnp.where(mine, jnp.sum(match*obs[parent][None, :, D], axis=1), 0.))
    for kind in ("A", "B", "SC2"):
        old, new = state.pops[kind], nxt.pops[kind]
        out[f"died/{kind}"] = jnp.sum(old.alive & (~new.alive | (new.life_id != old.life_id)))
    return out


def probe(ctx):
    """Mean action against one sensed input, with every other input at its recorded natural value.

    Basal stems are also probed on the states in which the decision is live: recorded D below 9, the period
    in which they divide ("dividing"), and there also against D with contact set to 0.2 and to 1. Mobile stems
    are probed against B with D set to 2 and to 10.
    """
    np = ctx.np
    ref = ctx.reference()
    out = {}
    grids = {"D": np.linspace(0., 18., 37), "B": np.linspace(0., 24., 25), "dBx": np.linspace(-8., 8., 17),
             "contact": np.linspace(0., 1.6, 17)}
    columns = {"D": D, "B": B, "dBx": DBX, "contact": CONTACT}

    def replace(obs, name, value):
        obs = obs.at[:, columns[name]].set(float(value))
        return obs.at[:, 3].set(float(value)) if name == "contact" else obs

    for kind, hours in (("SC1", (0, 192)), ("SC2", (0, 192)), ("A", (32, 512)), ("B", (32, 512)), ("S", (0, 512))):
        obs = np.asarray(ref[f"inputs/{kind}/obs"][hours[0]:hours[1]])
        tf = np.asarray(ref[f"inputs/{kind}/tf"][hours[0]:hours[1]])
        rec = np.asarray(ref[f"inputs/{kind}/rec"][hours[0]:hours[1]])
        alive = np.asarray(ref[f"populations/{kind}/alive"][hours[0]:hours[1]]).astype(bool)
        obs, tf, rec = obs[alive], tf[alive], rec[alive]
        pick = np.random.default_rng(101).choice(len(obs), min(1500, len(obs)), replace=False)
        obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
        out[f"{kind}/natural_obs"] = np.asarray(obs)
        for arm, policy in (("neural", ctx.neural(kind)), ("symbolic", ctx.symbolic(kind))):
            keys = range(8 if kind in ("SC1", "SC2") else 2)
            mean = lambda o: np.asarray(jnp.stack([policy(o, tf, rec, jax.random.PRNGKey(k)) for k in keys]).mean(axis=0))
            natural = mean(obs)
            out[f"{kind}/{arm}_natural"] = natural
            for name, values in grids.items():
                if kind not in ("SC1", "SC2") and name != "D":
                    continue
                rows = [mean(replace(obs, name, v)).mean(axis=0) for v in values]
                out[f"{kind}/{arm}_by_{name}"] = np.stack(rows)
            if kind == "SC1":
                # States in which basal stems still divide (sensed D below 9).
                live = np.asarray(obs[:, D]) < 9.
                for name in grids:
                    rows = [mean(replace(obs, name, v))[live].mean(axis=0) for v in grids[name]]
                    out[f"{kind}/{arm}_dividing_by_{name}"] = np.stack(rows)
                for level in (.2, 1.):                       # division against D at a low and a high contact
                    rows = [mean(replace(replace(obs, "contact", level), "D", v))[live].mean(axis=0) for v in grids["D"]]
                    out[f"{kind}/{arm}_dividing_by_D_contact{level:g}"] = np.stack(rows)
            if kind == "SC2":
                for level in (2., 10.):
                    rows = [mean(obs.at[:, D].set(level).at[:, B].set(float(v))).mean(axis=0) for v in grids["B"]]
                    out[f"{kind}/{arm}_by_B_D{level:g}"] = np.stack(rows)
    for name, values in grids.items():
        out[f"grid_{name}"] = values
    return out
