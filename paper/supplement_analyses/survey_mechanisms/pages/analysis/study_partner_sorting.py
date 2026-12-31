# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Partner sorting: hourly cell records, movement-only cuts and open-loop steering responses.

Every cut changes only what the two movement outputs read. Secretion, surface ligand and the physics keep
the unmodified inputs. Conditions

    native                    the ordinary policy
    contact_x<c>              from hour 48, movement reads the three contact amounts multiplied by c
    hide_A                    from hour 48, movement reads no gradient of A (shared short-range ligand)
    hide_A_at_cyan, _mauve    the same for one cell type
    A_x<f>_contact_x<c>       from hour 48, movement reads the A gradient times f and contact times c
    hide_pref                 from reset, movement reads no gradient of the cell's own attractant
    hide_D_at_cyan            from reset, movement of cyan (type A) cells reads no gradient of D
    hide_Dx_at_cyan, _Dy_     the same for the horizontal or the vertical component alone
    hide_C_at_mauve           from reset, movement of mauve (type B) cells reads no gradient of C
    level_x0                  from hour 48, movement reads an own-attractant level of zero
    no_heading                from reset, the undirected part of the command is removed inside the speed cap:
                              v = cap tanh[atanh(v/cap) - atanh(v0/cap)], v0 the command with every direction hidden
    no_drift                  from reset, v0 is subtracted from the command itself (removes more than the heading
                              where the command is near the cap; kept for the record, not used on the page)

Cuts from hour 48 are compared with contact_x1 of the same world, which runs the same compiled graph and
so shares the path to hour 48 exactly (the deterministic symbolic tissue amplifies rounding differences
between graphs within about 40 hours). sim.py does not pass the hour to intervene, so transform keeps it.

Observation columns (both types): contact amounts 0, 1, 6; contact bearings 2-5, 7-8; then for ligands
A, B, C, D the level and the gradient (x, y) at 9-11, 12-14, 15-17, 18-20. The velocity is (y, x).
"""
import jax
import jax.numpy as jnp

CONTACT = jnp.array([0, 1, 6])
BEARINGS = jnp.array([2, 3, 4, 5, 7, 8])
LEVEL = {"A": 15, "B": 18}                 # own attractant: C for type A, D for type B
OWN = {"A": 16, "B": 19}                   # its gradient (x, y)
CROSS = {"A": 19, "B": 16}                 # the other type's attractant gradient
SHORT = 10                                 # gradient of ligand A
GRADIENTS = jnp.array([10, 11, 13, 14, 16, 17, 19, 20])
CAP = 5/24
CLOCK = {}


def transform(env, state, time, condition):
    """Runs before each decision. Keeps the hour for cuts that start at hour 48."""
    CLOCK["hour"], CLOCK["condition"] = time, condition
    return state


def _swap_motor(out, changed, late):
    motor = changed[:, -2:]
    if late:
        motor = jnp.where(CLOCK["hour"] >= 48, motor, out[:, -2:])
    return out.at[:, -2:].set(motor)


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition.startswith("A_x"):          # A_x<f>_contact_x<c>: from hour 48, both scalings at movement
        first, second = condition.split("_contact_x")
        changed = obs.at[:, SHORT:SHORT + 2].multiply(float(first[3:])).at[:, CONTACT].multiply(float(second))
        return _swap_motor(out, action(changed, tf, rec, key), True)
    if condition.startswith("contact_x"):
        scale = float(condition[len("contact_x"):])
        return _swap_motor(out, action(obs.at[:, CONTACT].multiply(scale), tf, rec, key), True)
    if condition == "hide_A":
        return _swap_motor(out, action(obs.at[:, SHORT:SHORT + 2].set(0.), tf, rec, key), True)
    if condition == "hide_pref":
        k = OWN[kind]
        return _swap_motor(out, action(obs.at[:, k:k + 2].set(0.), tf, rec, key), False)
    if condition == "hide_D_at_cyan":
        if kind != "A":
            return out
        return _swap_motor(out, action(obs.at[:, 19:21].set(0.), tf, rec, key), False)
    if condition in ("hide_Dx_at_cyan", "hide_Dy_at_cyan"):
        if kind != "A":
            return out
        return _swap_motor(out, action(obs.at[:, 19 if "Dx" in condition else 20].set(0.), tf, rec, key), False)
    if condition == "hide_C_at_mauve":
        if kind != "B":
            return out
        return _swap_motor(out, action(obs.at[:, 16:18].set(0.), tf, rec, key), False)
    if condition in ("hide_A_at_cyan", "hide_A_at_mauve"):
        if kind != ("A" if condition.endswith("cyan") else "B"):
            return out
        return _swap_motor(out, action(obs.at[:, SHORT:SHORT + 2].set(0.), tf, rec, key), True)
    if condition == "no_heading":
        blind = obs.at[:, GRADIENTS].set(0.).at[:, BEARINGS].set(0.)
        keys = jax.random.split(jax.random.fold_in(key, 3), 8)
        drift = jnp.stack([action(blind, tf, rec, k)[:, -2:] for k in keys]).mean(axis=0)
        argument = lambda v: jnp.arctanh(jnp.clip(v/CAP, -.999, .999))
        return out.at[:, -2:].set(CAP*jnp.tanh(argument(out[:, -2:]) - argument(drift)))
    if condition == "level_x0":
        return _swap_motor(out, action(obs.at[:, LEVEL[kind]].set(0.), tf, rec, key), True)
    if condition == "no_drift":
        blind = obs.at[:, GRADIENTS].set(0.).at[:, BEARINGS].set(0.)
        keys = jax.random.split(jax.random.fold_in(key, 3), 8)
        drift = jnp.stack([action(blind, tf, rec, k)[:, -2:] for k in keys]).mean(axis=0)
        return out.at[:, -2:].set(jnp.clip(out[:, -2:] - drift, -CAP, CAP))
    raise ValueError(condition)


def measure(env, state, nxt, obs, actions):
    out = {}
    full = CLOCK.get("condition") in ("native", "contact_x1")
    for kind in ("A", "B"):
        pop, o = state.pops[kind], obs[kind]
        out[f"pos_{kind}"] = pop.pos                      # (cells, 2) in (y, x), when the decision was made
        out[f"vel_{kind}"] = actions[kind][:, -2:]        # commanded velocity (y, x)
        out[f"end_{kind}"] = nxt.pops[kind].pos           # after movement
        out[f"contact_{kind}"] = o[:, CONTACT].mean(axis=1)
        out[f"level_{kind}"] = o[:, LEVEL[kind]]
        out[f"own_gradient_{kind}"] = o[:, OWN[kind]:OWN[kind] + 2]
        out[f"rates_{kind}"] = actions[kind][:, :18].mean(axis=0)
        if full:
            out[f"obs_{kind}"] = o
            out[f"surf_{kind}"] = pop.biochem.surf
            out[f"store_{kind}"] = pop.biochem.sec
    return out


def probe(ctx):
    """Steering along one sensed gradient, on recorded natural states with every other input as recorded.

    The gradient is set to magnitude m along its recorded direction u and then along -u. Half the
    difference of the two commands, projected on u, is the steering along the gradient. This removes the
    part of the command that does not depend on that gradient (basal drift, the other cues).
    """
    np = ctx.np
    ref = ctx.reference()
    out = {}
    grids = {"own": np.linspace(0., 2.5, 11), "short": np.linspace(0., 4., 9), "cross": np.linspace(0., 1.6, 9),
             "contact": np.linspace(0., 9., 10), "level": np.linspace(0., 1., 9),
             "scale": np.array([0., .25, .5, 1., 2., 4.])}
    for kind in ("A", "B"):
        obs = np.asarray(ref[f"inputs/{kind}/obs"][48:]).reshape(-1, 21)
        tf = np.asarray(ref[f"inputs/{kind}/tf"][48:]).reshape(len(obs), -1)
        rec = np.asarray(ref[f"inputs/{kind}/rec"][48:]).reshape(len(obs), -1)
        pick = np.random.default_rng(3).choice(len(obs), 1500, replace=False)
        obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
        early = jnp.asarray(np.asarray(ref[f"inputs/{kind}/obs"][:1]).reshape(-1, 21))
        own, cross, level = OWN[kind], CROSS[kind], LEVEL[kind]
        out[f"natural_{kind}"] = np.asarray(obs)
        for arm, policy in (("neural", ctx.neural(kind)), ("symbolic", ctx.symbolic(kind))):
            def motor(o, keys=4):
                return jnp.stack([policy(o, tf, rec, jax.random.PRNGKey(k))[:, -2:] for k in range(keys)]).mean(axis=0)

            def steering(base, column, magnitude):
                """Odd response to the gradient at `column` set to `magnitude` along its recorded direction."""
                g = obs[:, column:column + 2]
                unit = g/jnp.maximum(jnp.linalg.norm(g, axis=1, keepdims=True), 1e-6)
                magnitude = jnp.reshape(jnp.asarray(magnitude), (-1, 1))
                plus = motor(base.at[:, column:column + 2].set(magnitude*unit))
                minus = motor(base.at[:, column:column + 2].set(-magnitude*unit))
                return np.asarray(((plus - minus)/2*unit[:, ::-1]).sum(axis=1))      # velocity is (y, x)

            tag = f"{arm}_{kind}"
            out[f"{tag}_own"] = np.stack([steering(obs, own, m) for m in grids["own"]])
            out[f"{tag}_short"] = np.stack([steering(obs, SHORT, m) for m in grids["short"]])
            out[f"{tag}_cross"] = np.stack([steering(obs, cross, m) for m in grids["cross"]])
            # Contact: steering along the recorded own-attractant gradient with all contact amounts set to S.
            natural = jnp.linalg.norm(obs[:, own:own + 2], axis=1)
            out[f"{tag}_contact"] = np.stack([
                steering(obs.at[:, CONTACT].set(float(s)), own, natural) for s in grids["contact"]])
            # Own-attractant level, as a multiple of the type's 95th percentile recorded level.
            top = float(np.percentile(np.asarray(obs[:, level]), 95))
            out[f"{tag}_level"] = np.stack([
                steering(obs.at[:, level].set(float(f)*top), own, natural) for f in grids["level"]])
            out[f"{kind}_level_top"] = top
            # Contact multiplied by c, as in the closed-loop cut: steering along the recorded own gradient,
            # and the response to a small extra gradient (0.3 per length, random direction) added to it.
            # The second is how strongly a cell held in its group still answers a distant group.
            angle = jnp.asarray(np.random.default_rng(5).random(len(obs))*2*np.pi)
            extra = .3*jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=1)                  # (x, y)

            def mobility(base):
                plus = motor(base.at[:, own:own + 2].add(extra))
                minus = motor(base.at[:, own:own + 2].add(-extra))
                return np.asarray(((plus - minus)/2*extra[:, ::-1]).sum(axis=1)/.09)        # per unit gradient

            scaled = [obs.at[:, CONTACT].multiply(float(c)) for c in grids["scale"]]
            out[f"{tag}_steering_by_scale"] = np.stack([steering(o, own, natural) for o in scaled])
            out[f"{tag}_mobility_by_scale"] = np.stack([mobility(o) for o in scaled])
            short = jnp.linalg.norm(obs[:, SHORT:SHORT + 2], axis=1)
            out[f"{tag}_short_by_scale"] = np.stack([steering(o, SHORT, short) for o in scaled])
            out[f"{tag}_short_x3_by_scale"] = np.stack([steering(o, SHORT, 3*short) for o in scaled])
            # Speed of the undirected command (every direction hidden) against the own-attractant level.
            blind = obs.at[:, GRADIENTS].set(0.).at[:, BEARINGS].set(0.)
            out[f"{tag}_drift_by_level"] = np.stack([
                np.asarray(motor(blind.at[:, level].set(float(f)*top), keys=8)) for f in grids["level"]])
            out[f"{tag}_drift_natural"] = np.asarray(motor(blind, keys=8))
            # Spread of the sampled command around its mean at one state (zero for the symbolic rule).
            draws = jnp.stack([policy(obs, tf, rec, jax.random.PRNGKey(100 + k))[:, -2:] for k in range(16)])
            out[f"{tag}_motor_sd"] = np.asarray(draws.std(axis=0).mean(axis=0))
            # D gradient set along one axis of the sheet: response of the same velocity component.
            for axis, name in ((0, "x"), (1, "y")):
                rows = []
                for m in grids["cross"]:
                    plus = motor(obs.at[:, cross + axis].set(float(m)))
                    minus = motor(obs.at[:, cross + axis].set(-float(m)))
                    rows.append(np.asarray((plus - minus)/2)[:, 1 - axis])
                out[f"{tag}_cross_{name}"] = np.stack(rows)

            # Steering gain in the argument of the speed cap, d atanh(v/cap) / d gradient, isotropic part.
            def argument(o):
                return jnp.arctanh(jnp.clip(motor(o)/CAP, -.999, .999))

            def gain(base, column=own, m=.5):
                parts = [(argument(base.at[:, column + axis].set(m)) - argument(base.at[:, column + axis].set(-m)))[:, 1 - axis]
                         for axis in (0, 1)]
                return np.asarray((parts[0] + parts[1])/(4*m))

            # A cell with no other signal: own level raised, contact zero or raised.
            empty = obs*0.
            out[f"{tag}_lone_gain_by_level"] = np.stack([gain(empty.at[:, level].set(float(f)*top)) for f in grids["level"]])
            out[f"{tag}_lone_gain_by_contact"] = np.stack([gain(empty.at[:, CONTACT].set(float(c))) for c in grids["contact"]])
            # Every recorded state of the reference world (all hours): command, and gain with directions hidden.
            every = jnp.asarray(np.asarray(ref[f"inputs/{kind}/obs"]).reshape(-1, 21))
            tf_all = jnp.asarray(np.asarray(ref[f"inputs/{kind}/tf"]).reshape(len(every), -1))
            rec_all = jnp.asarray(np.asarray(ref[f"inputs/{kind}/rec"]).reshape(len(every), -1))

            def motor_all(o, keys=4):
                return jnp.stack([policy(o, tf_all, rec_all, jax.random.PRNGKey(k))[:, -2:] for k in range(keys)]).mean(axis=0)

            hidden = every.at[:, GRADIENTS].set(0.).at[:, BEARINGS].set(0.)
            squash = lambda v: jnp.arctanh(jnp.clip(v/CAP, -.999, .999))
            parts = [(squash(motor_all(hidden.at[:, own + axis].set(.5))) - squash(motor_all(hidden.at[:, own + axis].set(-.5))))[:, 1 - axis]
                     for axis in (0, 1)]
            out[f"{tag}_every_command"] = np.asarray(motor_all(every))
            out[f"{tag}_every_gain"] = np.asarray((parts[0] + parts[1])/2)
            out[f"{tag}_every_undirected"] = np.asarray(squash(motor_all(hidden)))
            out[f"every_{kind}"] = np.asarray(every)
            # With no signal at all (the first hour of an episode).
            zero_tf, zero_rec = tf[:len(early)], rec[:len(early)]
            out[f"{tag}_rest"] = np.asarray(jnp.stack([
                policy(early*0., zero_tf, zero_rec, jax.random.PRNGKey(k))[:, -2:] for k in range(16)]).mean(axis=(0, 1)))
            out[f"{tag}_natural_rates"] = np.asarray(jnp.stack([
                policy(obs, tf, rec, jax.random.PRNGKey(k)) for k in range(2)]).mean(axis=(0, 1)))
    for name, grid in grids.items():
        out[f"grid_{name}"] = grid
    return out
