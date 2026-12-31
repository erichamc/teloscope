# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Immune surveillance: per-cell records, closed-loop cuts and open-loop responses of the sentinels.

Sentinel observation columns (interface.json): 9 sensed B, 10-11 its slope (x, y), 15 sensed D, 16-17 its
slope (x, y), 21 target contact, 22-23 its direction (x, y), 24 healthy contact, 25-26 its direction (x, y). Packed sentinel action:
0-2 surface production (2 is the effector), 3-5 surface decay, 6-9 secreted production, 10-13 secreted
decay, 14-17 release, 18 division, 19 death, 20-21 velocity in (y, x).
"""
import jax
import jax.numpy as jnp

D, D_SLOPE, TARGET, TARGET_DIR, HEALTHY, HEALTHY_DIR = 15, slice(16, 18), 21, slice(22, 24), 24, slice(25, 27)
EFFECTOR, BIRTH, DEATH, VEL = 2, 18, 19, slice(20, 22)
SECRETION = slice(6, 18)
SPEEDS = {f"patrol_x{s:g}": s for s in (0., .25, .5, .75, 1.5)}
EFFECTORS = {f"effector_x{s:g}": s for s in (.5, .75, 1.25, 1.5, 2., 3.)}
HEALTHY_LEVELS = (0., .5, 1., 1.27, 2.)     # healthy contact held at these values in the arming probe


def blind(obs, *columns):
    for column in columns:
        obs = obs.at[:, column].set(0.)
    return obs


def intervene(kind, obs, tf, rec, key, action, condition):
    """Each cut hides one input from one action head and leaves every other head as the policy set it."""
    out = action(obs, tf, rec, key)
    if condition.startswith("exchange"):   # handled after sampling, in post_actions
        return out
    if condition in SPEEDS:            # patrol speed: velocity scaled while no target is in contact
        factor = jnp.where(obs[:, TARGET:TARGET + 1] > 0., 1., SPEEDS[condition])
        return out.at[:, VEL].multiply(factor)
    if condition in EFFECTORS:         # effector production scaled in every state
        return out.at[:, EFFECTOR].multiply(EFFECTORS[condition])
    if condition == "no_pursuit":      # movement does not see the target
        changed = action(blind(obs, TARGET, TARGET_DIR), tf, rec, key)
        return out.at[:, VEL].set(changed[:, VEL])
    if condition == "no_arming":       # effector production does not see the target
        changed = action(blind(obs, TARGET, TARGET_DIR), tf, rec, key)
        return out.at[:, EFFECTOR].set(changed[:, EFFECTOR])
    if condition == "no_restraint":    # effector production does not see healthy cells
        changed = action(blind(obs, HEALTHY, HEALTHY_DIR), tf, rec, key)
        return out.at[:, EFFECTOR].set(changed[:, EFFECTOR])
    if condition == "arming_free":     # the response to a target does not see healthy cells, the resting production does
        rest = action(blind(obs, TARGET, TARGET_DIR), tf, rec, key)[:, EFFECTOR]
        free = action(obs.at[:, HEALTHY].set(0.), tf, rec, key)[:, EFFECTOR]
        zero = action(blind(obs, TARGET, TARGET_DIR).at[:, HEALTHY].set(0.), tf, rec, key)[:, EFFECTOR]
        return out.at[:, EFFECTOR].set(jnp.where(obs[:, TARGET] > 0., jnp.clip(rest + free - zero, 0., 1.), out[:, EFFECTOR]))
    if condition == "no_silencing":    # secretion (production, decay and release of A to D) does not see the target
        changed = action(blind(obs, TARGET, TARGET_DIR), tf, rec, key)
        return out.at[:, SECRETION].set(changed[:, SECRETION])
    if condition == "no_division":     # sentinels never divide
        return out.at[:, BIRTH].set(0.)
    if condition == "no_spacing":      # movement does not see the slope of the sentinels' own ligand D
        changed = action(blind(obs, D_SLOPE), tf, rec, key)
        return out.at[:, VEL].set(changed[:, VEL])
    if condition == "no_slopes":       # movement sees no slope of any secreted ligand
        changed = action(blind(obs, slice(7, 9), slice(10, 12), slice(13, 15), D_SLOPE), tf, rec, key)
        return out.at[:, VEL].set(changed[:, VEL])
    if condition.startswith(("no_slope_", "only_slope_")):   # movement does not see the named slopes, or sees only those
        first = {"A": 7, "B": 10, "C": 13, "D": 16}
        named = condition.rsplit("_", 1)[1]
        hidden = [k for k in first if (k in named) == condition.startswith("no_")]
        changed = action(blind(obs, *(slice(first[k], first[k] + 2) for k in hidden)), tf, rec, key)
        return out.at[:, VEL].set(changed[:, VEL])
    if condition == "no_healthy_turn":  # movement does not see the direction of healthy contact
        changed = action(blind(obs, HEALTHY_DIR), tf, rec, key)
        return out.at[:, VEL].set(changed[:, VEL])
    raise ValueError(condition)


def post_actions(env, state, observations, actions, key, time, condition):
    """Headings exchanged among living sentinels, in patrol only or in pursuit only."""
    if not condition.startswith("exchange"):
        return actions
    command = actions["B"]
    velocity = command[:, VEL]
    mask = state.pops["B"].alive
    count = jnp.maximum(mask.sum(), 1)
    speed = jnp.linalg.norm(velocity, axis=1, keepdims=True)
    unit = velocity/jnp.maximum(speed, 1e-8)
    living = jnp.nonzero(mask, size=len(mask), fill_value=0)[0]
    donor = living[jnp.mod(jnp.cumsum(mask.astype(int)) - 2, count)]
    engaged = observations["B"][:, TARGET:TARGET + 1] > 0.
    where = {"exchange_heading": mask[:, None], "exchange_patrol": mask[:, None] & ~engaged,
             "exchange_pursuit": mask[:, None] & engaged}[condition]
    return {**actions, "B": command.at[:, VEL].set(jnp.where(where, speed*unit[donor], velocity))}


def measure(env, state, nxt, obs, actions):
    a, b, c = (state.pops[k] for k in "ABC")
    an, bn, cn = (nxt.pops[k] for k in "ABC")
    o, act = obs["B"], actions["B"]
    return {
        "B_pos": b.pos, "B_alive": b.alive, "B_life": b.life_id, "B_K": b.biochem.surf[:, 2],
        "B_pos_next": bn.pos, "B_alive_next": bn.alive, "B_K_next": bn.biochem.surf[:, 2],
        "B_target": o[:, TARGET], "B_target_dir": o[:, TARGET_DIR], "B_healthy": o[:, HEALTHY],
        "B_healthy_dir": o[:, HEALTHY_DIR], "B_D": o[:, D], "B_D_slope": o[:, D_SLOPE],
        "B_vel": act[:, VEL], "B_q": act[:, EFFECTOR], "B_birth": act[:, BIRTH], "B_die": act[:, DEATH],
        "B_sec_prod": act[:, 6:10], "B_sec_release": act[:, 14:18],
        "A_pos": a.pos, "A_alive": a.alive, "A_life": a.life_id,
        "A_lost": a.alive & ~(an.alive & (a.life_id == an.life_id)),
        "C_pos": c.pos, "C_alive": c.alive, "C_life": c.life_id, "C_clone": c.clone_id, "C_surf": c.biochem.surf[:, 1],
        "C_lost": c.alive & ~(cn.alive & (c.life_id == cn.life_id)),
        "C_pos_next": cn.pos, "C_alive_next": cn.alive,
    }


def probe(ctx):
    """Mean action against one sensed input, with every other input at its recorded natural value."""
    np = ctx.np
    ref = ctx.reference()
    alive = np.asarray(ref["populations/B/alive"][:-1])
    obs = np.asarray(ref["inputs/B/obs"])[alive]
    tf = np.asarray(ref["inputs/B/tf"])[alive]
    rec = np.asarray(ref["inputs/B/rec"])[alive]
    rng = np.random.default_rng(123)
    free = np.flatnonzero(obs[:, TARGET] == 0.)
    engaged = np.flatnonzero(obs[:, TARGET] > 0.)
    pick = {"patrol": rng.choice(free, 1500, replace=False),
            "engaged": rng.choice(engaged, min(1500, len(engaged)), replace=False)}
    out = {"n_free": len(free), "n_engaged": len(engaged), "natural_target": obs[engaged, TARGET],
           "healthy_levels": np.array(HEALTHY_LEVELS),
           "natural_healthy": obs[free, HEALTHY], "natural_D": obs[free, D]}
    grids = {"target": np.linspace(0., 3., 25), "healthy": np.linspace(0., 3., 25),
             "angle": np.linspace(-np.pi, np.pi, 25), "slope": np.linspace(-1.5, 1.5, 13),
             "z": np.linspace(-3., 3., 13)}
    out.update({f"grid_{k}": v for k, v in grids.items()})

    def mean(policy, o, t, r, keys=4):
        acts = jnp.stack([policy(o, t, r, jax.random.PRNGKey(k)) for k in range(keys)])
        return np.asarray(acts.mean(axis=0))

    for arm, policy in (("neural", ctx.neural("B")), ("symbolic", ctx.symbolic("B"))):
        o, t, r = (jnp.asarray(x[pick["patrol"]]) for x in (obs, tf, rec))
        out[f"{arm}_natural_patrol"] = mean(policy, o, t, r)
        out["patrol_obs"] = np.asarray(o)
        # Target contact of a given strength placed on patrolling cells, at a random direction.
        angle = rng.uniform(-np.pi, np.pi, len(o))
        unit = jnp.asarray(np.column_stack([np.cos(angle), np.sin(angle)]))       # (x, y)
        rows = []
        for level in grids["target"]:
            changed = o.at[:, TARGET].set(float(level))
            if level > 0:
                changed = changed.at[:, TARGET_DIR].set(unit)
            act = mean(policy, changed, t, r)
            along = act[:, 21]*np.cos(angle) + act[:, 20]*np.sin(angle)           # velocity toward the target
            rows.append(np.r_[act.mean(axis=0), along.mean()])
        out[f"{arm}_by_target"] = np.stack(rows)
        # The same with healthy contact held at a set value: the arming threshold against healthy contact.
        family = []
        for healthy in HEALTHY_LEVELS:
            held = o.at[:, HEALTHY].set(healthy)
            family.append(np.stack([mean(policy, held.at[:, TARGET].set(float(level)).at[:, TARGET_DIR].set(unit)
                                         if level > 0 else held, t, r).mean(axis=0) for level in grids["target"]]))
        out[f"{arm}_by_target_healthy"] = np.stack(family)
        # Healthy contact level on patrolling cells (direction kept as recorded).
        out[f"{arm}_by_healthy"] = np.stack(
            [mean(policy, o.at[:, HEALTHY].set(float(level)), t, r).mean(axis=0) for level in grids["healthy"]])
        # Slope of D along x and along y, on patrolling cells.
        for axis, column in (("x", 16), ("y", 17), ("A_x", 7), ("B_x", 10), ("C_x", 13)):
            out[f"{arm}_by_slope_{axis}"] = np.stack(
                [mean(policy, o.at[:, column].set(float(s)), t, r).mean(axis=0) for s in grids["slope"]])
        # Slope along x of each secreted ligand, in units of its natural standard deviation.
        for ligand, column in (("A", 7), ("B", 10), ("C", 13), ("D", 16)):
            sd = float(np.std(np.asarray(o[:, column])))
            out[f"slope_sd_{ligand}"] = sd
            out[f"{arm}_by_z_{ligand}"] = np.stack(
                [mean(policy, o.at[:, column].set(float(z*sd)), t, r).mean(axis=0) for z in grids["z"]])
            # The slope along y, close to the patrol heading, over the same range.
            out[f"{arm}_by_zy_{ligand}"] = np.stack(
                [mean(policy, o.at[:, column + 1].set(float(z*sd)), t, r).mean(axis=0) for z in grids["z"]])
            # The slope along x with the level of the ligand halved or doubled.
            for name, factor in (("half", .5), ("double", 2.)):
                scaled = o.at[:, column - 1].multiply(factor)
                out[f"{arm}_by_z_{ligand}_{name}"] = np.stack(
                    [mean(policy, scaled.at[:, column].set(float(z*sd)), t, r).mean(axis=0) for z in grids["z"]])
        # Direction of healthy contact rotated to a set angle (norm kept), on patrolling cells.
        norm = jnp.linalg.norm(o[:, HEALTHY_DIR], axis=1)
        rows = []
        for phi in grids["angle"]:
            changed = o.at[:, 25].set(norm*float(np.cos(phi))).at[:, 26].set(norm*float(np.sin(phi)))
            rows.append(mean(policy, changed, t, r).mean(axis=0))
        out[f"{arm}_by_healthy_angle"] = np.stack(rows)
        # Engaged cells with their recorded inputs: velocity along the recorded target direction.
        o, t, r = (jnp.asarray(x[pick["engaged"]]) for x in (obs, tf, rec))
        act = mean(policy, o, t, r)
        direction = np.asarray(o[:, TARGET_DIR])
        direction = direction/np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-6)
        out[f"{arm}_engaged"] = act
        out[f"{arm}_engaged_along"] = act[:, 21]*direction[:, 0] + act[:, 20]*direction[:, 1]
        out["engaged_obs"] = np.asarray(o)
    return out
