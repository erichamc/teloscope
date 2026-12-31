# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Stem proportioning: stem inputs and commands, ligand supply, input scaling, cell removal, dose responses.

Hooks for pages/tools/sim.py. Cell types are SC (stem) and the two terminal fates, named A and B in the task
configuration. Ligands sensed by every cell: B at observation column 9, C at column 12, D at column 15. The
stem action is [... 16 chemical rates ..., division command (16), daughter weights stem / fate A / fate B
(17:20), death (20)]. Rates 12:16 are the export coefficients of ligands A, B, C, D.

Conditions
    hide_B_div, hide_C_div, hide_D_div   the division command reads B = 0, C = 0 or D = 0
    Bx<g>_div, Cx<g>_div, Dx<g>_div      the division command reads g times the sensed B, C or D
    fate_D0, fate_D13            the daughter choice reads D = 0 or D = 13 (the mature level)
    remove_half                  at hour 256 a random half of each terminal fate is removed
    remove_half_hold_C           the same, and from hour 256 the division command reads C = 2 (the level
                                 at stems before the removal)
    remove_A24, remove_B24       at hour 256, 24 cells of one terminal fate are removed
    pulse_B, pulse_D, pulse_pair at hour 160, 10 B, 2.35 D or both are added uniformly to the medium
    terminal_B_off, terminal_D_off, stem_B_off, stem_D_off   those cells stop releasing that ligand
    all_C_off                    no cell releases C
    wave                         at hour 160, 10 B and 2.35 D are added, each times 1 + cos(4 pi x / 10)
"""
import jax
import jax.numpy as jnp
from biomarl.envs.adapter.marl_env import _build_step_cache

B, C, D = 9, 12, 15
COLUMN = {"B": B, "C": C, "D": D}
BIRTH, FATES = 16, slice(17, 20)
REMOVE_AT, PULSE_AT = 256, 160
HELD_C = 2.
SOURCES = {"terminal_B_off": (("A", "B"), 13), "terminal_D_off": (("A", "B"), 15), "stem_B_off": (("SC",), 13),
           "stem_D_off": (("SC",), 15), "all_C_off": (("SC", "A", "B"), 14)}
PULSES = {"pulse_B": (10., 0.), "pulse_D": (0., 2.35), "pulse_pair": (10., 2.35), "wave": (10., 2.35)}
CLOCK = {}


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition in SOURCES:                     # release coefficient of one ligand set to zero in some cells
        who, column = SOURCES[condition]
        return out.at[:, column].set(0.) if kind in who else out
    if condition == "remove_half_hold_C":        # sim.py does not pass the hour, so transform keeps it
        if kind != "SC":
            return out
        changed = action(obs.at[:, C].set(HELD_C), tf, rec, key)
        return out.at[:, BIRTH].set(jnp.where(CLOCK["hour"] >= REMOVE_AT, changed[:, BIRTH], out[:, BIRTH]))
    if kind != "SC" or condition.startswith("remove_") or condition in PULSES:
        return out
    name, target = condition.rsplit("_", 1)
    if target == "div":
        ligand = name[-1] if name.startswith("hide") else name[0]
        gain = 0. if name.startswith("hide") else float(name[2:])
        changed = action(obs.at[:, COLUMN[ligand]].multiply(gain), tf, rec, key)
        return out.at[:, BIRTH].set(changed[:, BIRTH])
    if name == "fate":
        changed = action(obs.at[:, D].set(float(target[1:])), tf, rec, key)
        return out.at[:, FATES].set(changed[:, FATES])
    raise ValueError(condition)


def transform(env, state, time, condition):
    CLOCK["hour"] = time
    if condition in PULSES:
        b, d = PULSES[condition]
        nx = state.fields.shape[-1]
        shape = 1 + jnp.cos(4*jnp.pi*(jnp.arange(nx) + .5)/nx) if condition == "wave" else jnp.ones((nx,))

        def add(s):
            s = s.replace(fields=s.fields.at[1].add(b*shape).at[3].add(d*shape))
            return s.replace(cache=_build_step_cache(env, s)) if s.cache is not None else s

        return jax.lax.cond(time == PULSE_AT, add, lambda s: s, state)
    if not condition.startswith("remove_"):
        return state
    what = condition.split("_")[1]

    def remove(s):
        for kind in ("A", "B"):
            pop = s.pops[kind]
            alive = pop.alive
            number = alive.sum()//2 if what == "half" else (24 if what == kind + "24" else 0)
            score = jax.random.uniform(jax.random.fold_in(s.rng_key, 2500 + ord(kind)), alive.shape)
            rank = jnp.argsort(jnp.argsort(jnp.where(alive, score, jnp.inf)))
            mask = alive & (rank < number)
            survivor, free, _ = env._remove_population_slots(pop, s.freelist[kind], mask)
            s = s.replace(pops={**s.pops, kind: survivor}, freelist={**s.freelist, kind: free})
        if s.cache is not None:
            s = s.replace(cache=_build_step_cache(env, s))
        return s

    return jax.lax.cond(time == REMOVE_AT, remove, lambda s: s, state)


def measure(env, state, nxt, obs, actions):
    stem, act, o = state.pops["SC"], actions["SC"], obs["SC"]
    alive = stem.alive
    # Cells of any type within one length unit of each stem (a measure of how deep in a colony it sits).
    others = jnp.concatenate([state.pops[k].pos for k in ("SC", "A", "B")])
    living = jnp.concatenate([state.pops[k].alive for k in ("SC", "A", "B")])
    gap = jnp.abs(stem.pos[:, None, :] - others[None, :, :])
    gap = jnp.minimum(gap, 10. - gap)
    near = ((jnp.sum(gap**2, axis=-1) < 1.) & living[None, :]).sum(axis=1) - 1
    out = {"stem_alive": alive, "stem_B": o[:, B], "stem_C": o[:, C], "stem_D": o[:, D], "stem_command": act[:, BIRTH],
           "stem_weights": act[:, FATES], "stem_elapsed": stem.division_elapsed, "stem_near": near,
           "stem_pos": stem.pos, "field_B": state.fields[1].mean(), "field_C": state.fields[2].mean(),
           "field_D": state.fields[3].mean()}
    for kind in ("SC", "A", "B"):
        before, after = state.pops[kind], nxt.pops[kind]
        out["new/" + kind] = (after.alive & (~before.alive | (before.life_id != after.life_id))).sum()
        out["before/" + kind] = before.alive.sum()
        out["efflux_B/" + kind] = nxt.field_efflux[kind][:, 1].sum()
        out["efflux_C/" + kind] = nxt.field_efflux[kind][:, 2].sum()
        out["efflux_D/" + kind] = nxt.field_efflux[kind][:, 3].sum()
        out["sensed_D/" + kind] = jnp.where(before.alive, obs[kind][:, D], 0.).sum()
    return out


def probe(ctx):
    """Mean stem commands against sensed B, C or D, and mean ligand supply of each cell type against sensed D.

    Every other input keeps its recorded natural value. Stem states are drawn from all 512 hours of the
    recorded worlds, so they span founding and mature tissue.
    """
    np = ctx.np
    rng = np.random.default_rng(25)
    ref = ctx.reference()
    out = {"grid_B": np.linspace(0., 60., 25), "grid_C": np.linspace(0., 4., 17), "grid_D": np.linspace(0., 20., 41)}

    def states(kind, number, hours=slice(None)):
        alive = np.asarray(ref[f"populations/{kind}/alive"][:512][hours]).astype(bool)
        pick = np.flatnonzero(alive.ravel())
        pick = rng.choice(pick, min(number, len(pick)), replace=False)
        take = lambda name: jnp.asarray(np.asarray(ref[f"inputs/{kind}/{name}"][hours]).reshape(alive.size, -1)[pick])
        return take("obs"), take("tf"), take("rec")

    def mean_action(policy, obs, tf, rec, keys=4):
        return np.asarray(jnp.stack([policy(obs, tf, rec, jax.random.PRNGKey(k)) for k in range(keys)]).mean(axis=(0, 1)))

    for arm, make in (("neural", ctx.neural), ("symbolic", ctx.symbolic)):
        policy = make("SC")
        for label, hours in (("all", slice(None)), ("early", slice(0, 48)), ("late", slice(256, 512))):
            obs, tf, rec = states("SC", 2000, hours)
            for name, column in COLUMN.items():
                out[f"natural_{name}_{label}"] = np.asarray(obs[:, column])
                out[f"{arm}_SC_{label}_by_{name}"] = np.stack(
                    [mean_action(policy, obs.at[:, column].set(float(v)), tf, rec) for v in out["grid_" + name]])
            out[f"{arm}_SC_{label}_natural"] = mean_action(policy, obs, tf, rec)
        # Division probability on a grid of B and D, late stem states (the open-loop analogue of the bath assay).
        obs, tf, rec = states("SC", 1000, slice(256, 512))
        levels_b, levels_d = np.array([0., 10., 25., 40., 60.]), np.arange(0., 24.1, 1.)
        out["map_B"], out["map_D"] = levels_b, levels_d
        out[f"{arm}_map"] = np.array([[mean_action(policy, obs.at[:, B].set(float(b)).at[:, D].set(float(d)), tf, rec, 2)[BIRTH]
                                       for d in levels_d] for b in levels_b])
        for kind in ("A", "B", "SC"):
            policy = make(kind)
            obs, tf, rec = states(kind, 2000)
            out[f"{arm}_{kind}_supply_by_D"] = np.stack(
                [mean_action(policy, obs.at[:, D].set(float(v)), tf, rec)[4:16] for v in out["grid_D"]])
            out[f"{arm}_{kind}_supply_by_B"] = np.stack(
                [mean_action(policy, obs.at[:, B].set(float(v)), tf, rec)[4:16] for v in out["grid_B"]])
            out[f"natural_D_{kind}"] = np.asarray(obs[:, D])
    return out
