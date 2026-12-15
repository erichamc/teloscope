# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Spot spacing: site histories, cuts of each contact reading, imposed switching rates and dose responses.

Cells do not move, so the 127 lattice sites are followed by clone identity through every change of fate.
Every hour the study stores, per site, the fate after the step, the two contact readings and the sampled
probability of switching fate. Conditions (all but "native" change one thing):

    claim_blind       non-spots decide with the spot-marker reading and its direction terms removed
    withdraw_blind    spots decide with the spot-marker reading and its direction terms removed
    support_x<s>      spots decide with the non-spot marker reading multiplied by s (s = 0 removes it)
    boost_blind       non-spots decide with the non-spot marker reading and its direction terms removed
    evict_mature      spots that read spot marker decide with the non-spot marker reading set to 100
    q0_<v>            a spot with no spot neighbor withdraws with probability v per hour
    blindq0_<v>       q0_<v> and boost_blind together
    claim_x<s>        the claim probability of a non-spot with no spot neighbor is multiplied by s
    late_no_claim     after hour 128 a non-spot beside a spot cannot claim
    no_secretion      every release of a secreted ligand is set to zero

Set STUDY017_OBS=1 to store the full observations as well (used once, for the open-loop probes).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np

SITES, REACH = 127, .81
MATURE = 100.                                          # non-spot marker reading of a spot in the mature sheet
A_READ, B_READ = 0, 1                                  # contact:surfA:sum, contact:surfB:sum
B_SIDE = 8                                             # norm:contactdir:surfB, the length of the mean direction of spot marker
# Rotation-invariant terms built from the contact direction of each marker (norm, dot and cross products).
A_TERMS = jnp.asarray([0, 7, 13, 14, 15, 16, 17, 28, 29, 30, 31, 32])
B_TERMS = jnp.asarray([1, 8, 13, 18, 19, 20, 21, 28, 33, 34, 35, 36])
RELEASE = slice(12, 16)
STORE_OBS = os.environ.get("STUDY017_OBS") == "1"


def value(condition):
    return float(condition.rsplit("_", 1)[1].lstrip("x"))


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if condition == "claim_blind" and kind == "A":
        return out.at[:, -2:].set(action(obs.at[:, B_TERMS].set(0.), tf, rec, key)[:, -2:])
    if condition == "withdraw_blind" and kind == "B":
        return out.at[:, -2:].set(action(obs.at[:, B_TERMS].set(0.), tf, rec, key)[:, -2:])
    if condition.startswith("support_x") and kind == "B":
        scale = value(condition)
        changed = obs.at[:, A_TERMS].set(0.) if scale == 0 else obs.at[:, A_READ].multiply(scale)
        return out.at[:, -2:].set(action(changed, tf, rec, key)[:, -2:])
    if condition.startswith(("boost_blind", "blindq0_")) and kind == "A":
        return out.at[:, -2:].set(action(obs.at[:, A_TERMS].set(0.), tf, rec, key)[:, -2:])
    if condition == "evict_mature" and kind == "B":
        changed = jnp.where((obs[:, B_READ] > 0)[:, None], obs.at[:, A_READ].set(MATURE), obs)
        return out.at[:, -2:].set(action(changed, tf, rec, key)[:, -2:])
    if condition == "no_secretion":
        return out.at[:, RELEASE].set(0.)
    return out


def touching(first, second):
    """Which living cells of `first` have a living cell of `second` within contact reach."""
    delta = first.pos[:, None, :] - second.pos[None, :, :]
    delta = delta - 10*jnp.round(delta/10)
    d = jnp.linalg.norm(delta, axis=-1)
    return ((d > 1e-5) & (d <= REACH) & first.alive[:, None] & second.alive[None, :]).any(axis=1)


def post_actions(env, state, obs, actions, key, time, condition):
    a, b = state.pops["A"], state.pops["B"]
    result = dict(actions)
    stay = jnp.array([1., 0.])
    if condition.startswith(("q0_", "blindq0_")):
        rate = value(condition)
        alone = b.alive & ~touching(b, b)
        result["B"] = actions["B"].at[:, -2:].set(jnp.where(alone[:, None], jnp.array([1. - rate, rate]), actions["B"][:, -2:]))
    elif condition.startswith("claim_x"):
        scale = value(condition)
        free = a.alive & ~touching(a, b)
        pair = actions["A"][:, -2:]
        turn = jnp.clip(scale*pair[:, 1]/jnp.maximum(pair.sum(axis=1), 1e-12), 0., 1.)
        result["A"] = actions["A"].at[:, -2:].set(jnp.where(free[:, None], jnp.stack([1. - turn, turn], axis=1), pair))
    elif condition == "late_no_claim":
        blocked = a.alive & touching(a, b) & (time >= 128)
        result["A"] = actions["A"].at[:, -2:].set(jnp.where(blocked[:, None], stay, actions["A"][:, -2:]))
    return result


def by_site(pop, values):
    return jnp.zeros(SITES, jnp.float32).at[jnp.clip(pop.clone_id, 0, SITES - 1)].add(
        jnp.where(pop.alive, values, 0.).astype(jnp.float32))


def measure(env, state, nxt, obs, actions):
    out = {"spot": by_site(nxt.pops["B"], jnp.ones(SITES)),
           "was_spot": by_site(state.pops["B"], jnp.ones(SITES))}
    for name, column in (("read_A", A_READ), ("read_B", B_READ)):
        out[name] = sum(by_site(state.pops[t], obs[t][:, column]) for t in ("A", "B"))
    out["switch"] = sum(by_site(state.pops[t], actions[t][:, -1]/jnp.maximum(actions[t][:, -2:].sum(axis=1), 1e-12))
                        for t in ("A", "B"))
    out["release"] = sum(by_site(state.pops[t], actions[t][:, RELEASE].sum(axis=1)) for t in ("A", "B")).mean()
    out["field"] = nxt.fields[1:5].mean(axis=(-2, -1))
    position = sum(jnp.zeros((SITES, 2)).at[jnp.clip(nxt.pops[t].clone_id, 0, SITES - 1)].add(
        jnp.where(nxt.pops[t].alive[:, None], nxt.pops[t].pos, 0.)) for t in ("A", "B"))
    out["position"] = position
    if STORE_OBS:
        for t in ("A", "B"):
            out[f"obs_{t}"], out[f"alive_{t}"] = obs[t], state.pops[t].alive
    return out


def probe(ctx):
    """Mean probability of switching fate against one contact reading, other inputs as recorded.

    Recorded states come from the neural tissue of world 67201 (run with STUDY017_OBS=1). A contact
    direction is a marker-weighted mean of unit vectors, so replacing the summed reading alone is what a
    cell would sense if every neighbor carrying that marker displayed a different amount of it.
    """
    from pathlib import Path
    raw = Path(os.environ.get("BIOMARL_CHECKOUT", Path(__file__).resolve().parents[6] / "biomarl"))/"analysis_outputs/survey_mechanism_pages/017/obs"
    obs, alive, hours = {"A": [], "B": []}, {"A": [], "B": []}, []
    for path in sorted(raw.glob("neural-native-*.npz")):
        with np.load(path) as z:
            for t in "AB":
                obs[t].append(z[f"obs_{t}"])
                alive[t].append(z[f"alive_{t}"])
            hours.append(np.broadcast_to(np.arange(len(z["obs_A"]))[:, None], z["alive_A"].shape))
    obs = {t: np.concatenate(v) for t, v in obs.items()}
    alive = {t: np.concatenate(v) for t, v in alive.items()}
    hours = np.concatenate(hours)
    rng = np.random.default_rng(17)

    def take(kind, mask, n=2000):
        rows = obs[kind][mask]
        return jnp.asarray(rows[rng.choice(len(rows), min(n, len(rows)), replace=False)])

    wide = np.r_[0., np.geomspace(.03, 300., 33)]
    sets = {
        # Non-spots beside a spot, spots beside a spot, and spots with no spot neighbor (late and early).
        "claim": ("A", take("A", alive["A"] & (obs["A"][..., B_READ] > 0)), B_READ, np.r_[0., np.geomspace(.01, 30., 29)]),
        "withdraw": ("B", take("B", alive["B"] & (obs["B"][..., B_READ] > 0)), B_READ, np.linspace(0., 8., 33)),
        "support": ("B", take("B", alive["B"] & (obs["B"][..., B_READ] == 0) & (hours >= 32)), A_READ, wide),
        "support_early": ("B", take("B", alive["B"] & (obs["B"][..., B_READ] == 0) & (hours < 8)), A_READ, wide),
        # Non-spots with no spot neighbor, against the non-spot marker they read.
        "boost": ("A", take("A", alive["A"] & (obs["A"][..., B_READ] == 0)), A_READ, np.r_[0., np.geomspace(.1, 300., 25)]),
    }
    out = {"worlds": len(list(raw.glob("neural-native-*.npz")))}
    for name, (kind, rows, column, grid) in sets.items():
        tf = jnp.asarray(np.tile(np.eye(2, dtype=np.float32)[0 if kind == "A" else 1], (len(rows), 1)))
        rec = jnp.zeros((len(rows), 0), jnp.float32)
        out[f"{name}_grid"] = grid
        out[f"{name}_natural_A"], out[f"{name}_natural_B"] = np.asarray(rows[:, A_READ]), np.asarray(rows[:, B_READ])
        out[f"{name}_natural_side"] = np.asarray(rows[:, B_SIDE])       # 1 when all spot marker comes from one side
        for arm, policy in (("neural", ctx.neural(kind)), ("symbolic", ctx.symbolic(kind))):
            def turn(states):
                acts = jnp.stack([policy(states, tf, rec, jax.random.PRNGKey(k)) for k in range(8)])
                return np.asarray((acts[..., -1]/jnp.maximum(acts[..., -2:].sum(axis=-1), 1e-12)).mean(axis=0))
            # One row per grid level, one column per recorded state.
            out[f"{name}_{arm}"] = np.stack([turn(rows.at[:, column].set(float(level))) for level in grid])
            out[f"{name}_{arm}_asrecorded"] = turn(rows)
    # Withdrawal of spots beside a spot against both readings: one row per non-spot level, one column per
    # spot level, averaged over the recorded states.
    kind, rows = "B", sets["withdraw"][1][:1000]
    tf = jnp.asarray(np.tile(np.eye(2, dtype=np.float32)[1], (len(rows), 1)))
    rec = jnp.zeros((len(rows), 0), jnp.float32)
    out["evict_a"], out["evict_b"] = np.array([0., 1, 2, 3, 5, 8, 13, 22, 40, 60, 80, 100, 125, 150]), np.linspace(0., 6., 25)
    for arm, policy in (("neural", ctx.neural(kind)), ("symbolic", ctx.symbolic(kind))):
        def leave(states):
            acts = jnp.stack([policy(states, tf, rec, jax.random.PRNGKey(k)) for k in range(4)])
            return float((acts[..., -1]/jnp.maximum(acts[..., -2:].sum(axis=-1), 1e-12)).mean())
        out[f"evict_{arm}"] = np.array([[leave(rows.at[:, A_READ].set(float(a)).at[:, B_READ].set(float(b)))
                                         for b in out["evict_b"]] for a in out["evict_a"]])
    return out
