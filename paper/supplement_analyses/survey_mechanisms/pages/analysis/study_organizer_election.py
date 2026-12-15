# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Organizer election: per-cell records, closed-loop cuts and open-loop dose responses.

Conditions (closed loop, pages/tools/sim.py --conditions ...):

    slope_x<g>        the withdrawal decision of organizers reads the D gradient multiplied by g
                      (slope_x0 hides it). Every other action reads the real gradient.
    claim_D0          the claim decision of non-organizers reads D = 0 (level only)
    claim_noD         the claim decision reads neither the D level nor the D gradient
    source_x<s>       D synthesis of organizers multiplied by s
    fate_blind_<X>    both fate decisions read no ligand X (A, B or C) or no contact (X = contact)
    release_only_D    both types release only D (ligands A, B, C are not released)
    quit_hold_contact the withdrawal decision reads the two contact sums held at the mean of an established
                      organizer (0.26 and 0.28)
    keep_noD          the surface-ligand actions of non-organizers read no D (level and gradient)
    keep_even         the surface-ligand actions of non-organizers read contact as even (one-sidedness capped
                      at 0.25, the resting value)
    keep_blind        both of the above: a non-organizer cannot tell that it sits next to an organizer
    uptake_low        non-organizers take D up at 0.02

Set PAGE014_FULL=1 to record complete observations and actions (used for the probes) and PAGE014_FIELD=1
to record the D field each hour (used to check the medium).
"""
import os
from pathlib import Path

import jax
import jax.numpy as jnp

RAW = Path(os.environ.get("BIOMARL_CHECKOUT", Path(__file__).resolve().parents[6] / "biomarl")) / "analysis_outputs/survey_mechanism_pages/014"
FULL = bool(os.environ.get("PAGE014_FULL"))
FIELD = bool(os.environ.get("PAGE014_FIELD"))
NAMES = ("contact:surfA:sum contact:surfB:sum field:secA:mean field:secB:mean field:secC:mean field:secD:mean "
         "norm:contactdir:surfA norm:contactdir:surfB norm:grad:secA norm:grad:secB norm:grad:secC norm:grad:secD "
         "dot:contactdir:surfA|contactdir:surfB dot:contactdir:surfA|grad:secA dot:contactdir:surfA|grad:secB "
         "dot:contactdir:surfA|grad:secC dot:contactdir:surfA|grad:secD dot:contactdir:surfB|grad:secA "
         "dot:contactdir:surfB|grad:secB dot:contactdir:surfB|grad:secC dot:contactdir:surfB|grad:secD "
         "dot:grad:secA|grad:secB dot:grad:secA|grad:secC dot:grad:secA|grad:secD dot:grad:secB|grad:secC "
         "dot:grad:secB|grad:secD dot:grad:secC|grad:secD cross:contactdir:surfA|contactdir:surfB "
         "cross:contactdir:surfA|grad:secA cross:contactdir:surfA|grad:secB cross:contactdir:surfA|grad:secC "
         "cross:contactdir:surfA|grad:secD cross:contactdir:surfB|grad:secA cross:contactdir:surfB|grad:secB "
         "cross:contactdir:surfB|grad:secC cross:contactdir:surfB|grad:secD cross:grad:secA|grad:secB "
         "cross:grad:secA|grad:secC cross:grad:secA|grad:secD cross:grad:secB|grad:secC cross:grad:secB|grad:secD "
         "cross:grad:secC|grad:secD").split()
LEVEL, SLOPE = 5, 11                                   # sensed D and the magnitude of its gradient
CONTACT = (0, 1)                                       # the two surface ligands summed over touching neighbors
LEAN = (6, 7)                                          # how one-sided each contact reading is (0 even, 1 one side only)
GRAD_D = jnp.array([i for i, n in enumerate(NAMES) if "grad:secD" in n])
# Packed action: surface make (2), surface decay (2), synthesis (4), store decay (4), release (4), uptake (4), fate (2)
SYNTHESIS, DECAY, RELEASE, UPTAKE, SWITCH = 7, 11, 15, 19, 21      # ligand D, and the probability of changing fate
FATE = jnp.array([20, 21])
SURFACE = jnp.array([0, 1, 2, 3])                      # synthesis and decay of the two surface ligands
LEAN_A = jnp.array([i for i, n in enumerate(NAMES) if "contactdir:surfA" in n])
LEAN_B = jnp.array([i for i, n in enumerate(NAMES) if "contactdir:surfB" in n])
EVEN = .25                                             # one-sidedness of contact between two resting neighbors
CENTERS = jnp.array([[2.5, 5.], [7.5, 5.]])


def columns(group):
    if group == "contact":
        return jnp.array([i for i, n in enumerate(NAMES) if "contact" in n])
    return jnp.array([i for i, n in enumerate(NAMES) if "sec" + group in n])


def even(obs):
    """The same inputs with one-sided contact made even: every feature built on a contact direction is scaled
    so that the direction's length is at most EVEN."""
    for cols, norm in ((LEAN_A, 6), (LEAN_B, 7)):
        obs = obs.at[:, cols].multiply(jnp.minimum(1., EVEN/jnp.maximum(obs[:, norm:norm + 1], 1e-6)))
    return obs


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)

    def surface_from(changed):
        return out.at[:, SURFACE].set(action(changed, tf, rec, key)[:, SURFACE])

    if condition.startswith("keep_"):
        if kind != "A":
            return out
        hidden = obs.at[:, columns("D")].set(0.)
        return surface_from({"keep_noD": hidden, "keep_even": even(obs), "keep_blind": even(hidden)}[condition])
    if condition == "uptake_low":
        return out.at[:, UPTAKE].set(.02) if kind == "A" else out

    def fate_from(changed):
        return out.at[:, FATE].set(action(changed, tf, rec, key)[:, FATE])

    if condition.startswith("slope_x"):
        if kind != "B":
            return out
        return fate_from(obs.at[:, GRAD_D].multiply(float(condition[7:])))
    if condition == "claim_D0":
        return fate_from(obs.at[:, LEVEL].set(0.)) if kind == "A" else out
    if condition == "claim_noD":
        return fate_from(obs.at[:, columns("D")].set(0.)) if kind == "A" else out
    if condition.startswith("source_x"):
        return out.at[:, SYNTHESIS].multiply(float(condition[8:])) if kind == "B" else out
    if condition.startswith("fate_blind_"):
        return fate_from(obs.at[:, columns(condition[11:])].set(0.))
    if condition == "release_only_D":
        return out.at[:, jnp.array([12, 13, 14])].set(0.)
    if condition == "quit_hold_contact":
        return fate_from(obs.at[:, 0].set(.26).at[:, 1].set(.28)) if kind == "B" else out
    raise ValueError(condition)


def measure(env, state, nxt, obs, actions):
    out = {}
    for kind in ("A", "B"):
        pop = state.pops[kind]
        out.update({f"{kind}_alive": pop.alive, f"{kind}_pos": pop.pos, f"{kind}_id": pop.life_id,
                    f"{kind}_clone": pop.clone_id, f"{kind}_flux": nxt.field_efflux[kind][:, 3],
                    f"{kind}_store": pop.biochem.sec[:, 3],
                    f"{kind}_read": obs[kind][:, jnp.array([LEVEL, SLOPE])],
                    f"{kind}_touch": obs[kind][:, jnp.array(CONTACT)], f"{kind}_lean": obs[kind][:, jnp.array(LEAN)],
                    f"{kind}_surface": pop.biochem.surf,
                    f"{kind}_keep": actions[kind][:, jnp.array([0, 1, 2, 3])],
                    f"{kind}_rates": actions[kind][:, jnp.array([SYNTHESIS, DECAY, RELEASE, UPTAKE, SWITCH])]})
        if FULL:
            out.update({f"{kind}_obs": obs[kind], f"{kind}_act": actions[kind], f"{kind}_tf": pop.biochem.tf})
    after = nxt.pops["B"]
    delta = after.pos[:, None, :] - CENTERS[None]
    delta = delta - 10.*jnp.round(delta/10.)
    member = (jnp.linalg.norm(delta, axis=-1) <= 2.) & after.alive[:, None]
    counts = member.sum(0)
    ids = jnp.max(jnp.where(member, after.life_id[:, None], -1), axis=0)
    out.update({"ring_n": counts, "ring_id": jnp.where(counts == 1, ids, -1)})
    if FIELD:
        out["field_D"] = state.fields[3]
    return out


def natural(np, kind, seeds=range(67201, 67207)):
    """Recorded native inputs of living cells of one type, from the neural replays written with PAGE014_FULL=1."""
    rows, tf = [], None
    for seed in seeds:
        with np.load(RAW / f"neural-native-{seed}.npz") as z:
            rows.append(z[f"{kind}_obs"][z[f"{kind}_alive"]])
            tf = z[f"{kind}_tf"][z[f"{kind}_alive"]][0]
    return np.concatenate(rows), tf


def site(np, pos):
    """Index of a cell's place in its niche: 18 per ring, counted around the ring."""
    ring = (pos[..., 0] > 5.).astype(int)
    angle = np.arctan2(pos[..., 0] - np.where(ring, 7.5, 2.5), pos[..., 1] - 5.)
    return ring*18 + np.round(angle/(2*np.pi/18)).astype(int) % 18


def contests(np, seeds=range(67201, 67225)):
    """Inputs of the newcomer and of the incumbent in the first hour of each tie between one established
    organizer and one new claimant, from the neural replays. Returns (newcomer, incumbent, ring separation)."""
    new, old, apart = [], [], []
    for seed in seeds:
        with np.load(RAW / f"neural-native-{seed}.npz") as z:
            alive, pos, ids, obs = z["B_alive"], z["B_pos"], z["B_id"], z["B_obs"]
        hours = len(alive)
        life = np.full((hours, 36), -1)
        row = np.zeros((hours, 36, obs.shape[-1]), np.float32)
        t, slot = np.nonzero(alive)
        where = site(np, pos[t, slot])
        life[t, where], row[t, where] = ids[t, slot], obs[t, slot]
        for ring in range(2):
            o = life[:, ring*18:(ring + 1)*18]
            n = (o >= 0).sum(1)
            for t in range(1, hours):
                if n[t - 1] == 1 and n[t] == 2:
                    j = np.flatnonzero(o[t - 1] >= 0)[0]
                    if o[t, j] != o[t - 1, j]:
                        continue
                    m = [k for k in np.flatnonzero(o[t] >= 0) if k != j][0]
                    new.append(row[t, ring*18 + m])
                    old.append(row[t, ring*18 + j])
                    apart.append(min(abs(m - j), 18 - abs(m - j)))
    return np.stack(new), np.stack(old), np.array(apart)


def beside(np, seeds=range(67201, 67213), count=400):
    """Recorded inputs of non-organizers in three situations around a lone organizer: far from it (seven or nine
    places away, organizer at most 3 h old), touching a young organizer (at most 3 h old) and touching an
    established one (30 h or older). Returns {situation: observations}."""
    out = {"far": [], "young": [], "old": []}
    for seed in seeds:
        with np.load(RAW / f"neural-native-{seed}.npz") as z:
            alive_a, alive_b = z["A_alive"], z["B_alive"]
            pos_a, pos_b, obs_a, ids = z["A_pos"], z["B_pos"], z["A_obs"], z["B_id"]
        hours = len(alive_a)
        life = np.full((hours, 36), -1)
        row = np.zeros((hours, 36, obs_a.shape[-1]), np.float32)
        t, slot = np.nonzero(alive_b)
        life[t, site(np, pos_b[t, slot])] = ids[t, slot]
        t, slot = np.nonzero(alive_a)
        row[t, site(np, pos_a[t, slot])] = obs_a[t, slot]
        for ring in range(2):
            o = life[:, ring*18:(ring + 1)*18]
            age = np.zeros(o.shape, int)
            for t in range(hours):
                same = (o[t] == o[t - 1]) if t else np.zeros(18, bool)
                age[t] = np.where(o[t] >= 0, np.where(same, age[t - 1] + 1, 1), 0)
                if (o[t] >= 0).sum() != 1:
                    continue
                j = np.flatnonzero(o[t] >= 0)[0]
                if age[t, j] <= 3:
                    out["young"] += [row[t, ring*18 + (j + k) % 18] for k in (-1, 1)]
                    out["far"] += [row[t, ring*18 + (j + k) % 18] for k in (7, 9)]
                elif age[t, j] >= 30:
                    out["old"] += [row[t, ring*18 + (j + k) % 18] for k in (-1, 1)]
    rng = np.random.default_rng(3)
    return {k: np.stack(v)[rng.choice(len(v), min(count, len(v)), replace=False)] for k, v in out.items()}


def probe(ctx):
    """Mean action against one sensed input, every other input as recorded, and the mean action in recorded
    states. Fate columns of the packed action are probabilities per hour."""
    np = ctx.np
    rng = np.random.default_rng(14)
    out = {}
    states, tf = {}, {}
    for kind, count in (("A", 3000), ("B", 3000)):
        obs, vector = natural(np, kind)
        tf[kind] = jnp.tile(jnp.asarray(vector)[None], (count, 1))
        if kind == "B":
            obs = obs[obs[:, SLOPE] > 1e-4]
        states[kind] = jnp.asarray(obs[rng.choice(len(obs), min(count, len(obs)), replace=False)])
        # Sensed D level, D slope, the two contact sums and the one-sidedness of contact, for each state.
        out[f"natural_{kind}"] = np.asarray(states[kind][:, np.array([LEVEL, SLOPE, 0, 1, 6, 7])])
    empty = jnp.zeros((3000, 0))

    def each(policy, kind, obs, keys=6):
        return jnp.stack([policy(obs, tf[kind][:len(obs)], empty[:len(obs)], jax.random.PRNGKey(k))
                          for k in range(keys)]).mean(axis=0)

    def mean(policy, kind, obs, keys=6):
        return np.asarray(each(policy, kind, obs, keys).mean(axis=0))

    levels = np.linspace(0., .8, 21)
    slopes = np.linspace(0., .2, 26)
    contacts = np.linspace(0., .4, 17)
    leans = np.linspace(0., 1., 11)
    fixed = np.array([.1, .3, .5, .7])
    held = np.array([.1, .2, .3])
    out.update(grid_level=levels, grid_slope=slopes, grid_contact=contacts, grid_lean=leans, fixed_level=fixed,
               fixed_contact=held)
    situations = {k: jnp.asarray(v) for k, v in beside(np).items()}
    for arm in ("neural", "symbolic"):
        claim, quit = getattr(ctx, arm)("A"), getattr(ctx, arm)("B")
        a, b = states["A"], states["B"]
        out[f"{arm}_natural_A"], out[f"{arm}_natural_B"] = mean(claim, "A", a), mean(quit, "B", b)
        # The same per recorded state: the response of each policy over the states the trained tissue visits.
        out[f"{arm}_states_A"] = np.asarray(each(claim, "A", a, 8))
        out[f"{arm}_states_B"] = np.asarray(each(quit, "B", b, 8)[:, SWITCH])
        # Every action of a non-organizer against the D level it reads, and against the D slope.
        out[f"{arm}_claim_by_level"] = np.stack([mean(claim, "A", a.at[:, LEVEL].set(float(v))) for v in levels])
        out[f"{arm}_claim_by_slope"] = np.stack([
            mean(claim, "A", a.at[:, GRAD_D].multiply(jnp.where(a[:, SLOPE:SLOPE + 1] > 1e-6,
                                                               float(v)/jnp.maximum(a[:, SLOPE:SLOPE + 1], 1e-6), 0.)))
            for v in slopes])
        # ... and against how one-sided its contact is.
        out[f"{arm}_keep_by_lean"] = np.stack([mean(claim, "A", a.at[:, 6].set(float(v))) for v in leans])
        # Non-organizers far from an organizer, touching a young one and touching an established one.
        for name, obs in situations.items():
            acts = np.asarray(jnp.stack([claim(obs, tf["A"][:len(obs)], empty[:len(obs)], jax.random.PRNGKey(k))
                                         for k in range(8)]).mean(axis=0))
            out[f"{arm}_beside_{name}"] = acts[:, np.array([0, 1, 2, 3, UPTAKE, SWITCH])]
        # Withdrawal against the D slope (the whole D gradient vector rescaled), D level as recorded.
        unit = b.at[:, GRAD_D].divide(b[:, SLOPE:SLOPE + 1])
        out[f"{arm}_quit_by_slope"] = np.stack([mean(quit, "B", unit.at[:, GRAD_D].multiply(float(v))) for v in slopes])
        # The same with the D level also set, to test whether the level shifts the slope response.
        out[f"{arm}_quit_by_slope_level"] = np.stack([
            np.stack([mean(quit, "B", unit.at[:, GRAD_D].multiply(float(v)).at[:, LEVEL].set(float(d)), keys=3)
                      for v in slopes]) for d in fixed])
        out[f"{arm}_quit_by_level"] = np.stack([mean(quit, "B", b.at[:, LEVEL].set(float(v))) for v in levels])
        # Withdrawal against contact (both surface-ligand sums set), and against the slope at fixed contact.
        out[f"{arm}_quit_by_contact"] = np.stack([mean(quit, "B", b.at[:, 0].set(float(v)).at[:, 1].set(float(v)))
                                                  for v in contacts])
        out[f"{arm}_quit_by_slope_contact"] = np.stack([
            np.stack([mean(quit, "B", unit.at[:, GRAD_D].multiply(float(v)).at[:, 0].set(float(c)).at[:, 1].set(float(c)),
                           keys=3) for v in slopes]) for c in held])
        # Which sensed inputs each fate decision uses: mean switch probability with one input group removed.
        for kind, policy, obs in (("A", claim, a), ("B", quit, b)):
            out[f"{arm}_blind_{kind}"] = np.array([
                mean(policy, kind, obs.at[:, columns(group)].set(0.))[SWITCH] for group in ("A", "B", "C", "D", "contact")])
    out.update({f"beside_{name}": np.asarray(obs[:, np.array([LEVEL, SLOPE, 0, 1, 6, 7])]) for name, obs in situations.items()})

    # What tells a newcomer from an incumbent: the newcomer's withdrawal probability in the first hour of a tie
    # after one group of its inputs is replaced by the incumbent's, and the reverse.
    new, old, apart = contests(np)
    out["contest_new"] = new[:, np.array([LEVEL, SLOPE, 0, 1])]
    out["contest_old"] = old[:, np.array([LEVEL, SLOPE, 0, 1])]
    new, old = jnp.asarray(new), jnp.asarray(old)
    tf_b, none = jnp.tile(tf["B"][:1], (len(new), 1)), jnp.zeros((len(new), 0))
    groups = {"none": jnp.array([], int), "level": jnp.array([LEVEL]), "slope": GRAD_D, "contact": columns("contact"),
              "touch": jnp.array(CONTACT), "ligand_B": columns("B")}
    out["contest_apart"] = apart
    for arm in ("neural", "symbolic"):
        policy = getattr(ctx, arm)("B")

        def switch(obs):
            return np.asarray(jnp.stack([policy(obs, tf_b, none, jax.random.PRNGKey(k))[:, SWITCH]
                                         for k in range(8)]).mean(0))

        for name, cols in groups.items():
            out[f"{arm}_newcomer_with_{name}"] = switch(new.at[:, cols].set(old[:, cols]))
            out[f"{arm}_incumbent_with_{name}"] = switch(old.at[:, cols].set(new[:, cols]))
    return out
