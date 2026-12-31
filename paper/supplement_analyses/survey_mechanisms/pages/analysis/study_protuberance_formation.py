# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rod growth: per-cell records, cuts of single inputs at single fate decisions, and open-loop probes.

Observation columns (SO(2) encoding): 0-1 contact totals, 2-5 levels of A-D, 6-7 norms of the two contact
directions, 8-11 gradient norms of A-D, 12-26 dot products and 27-41 cross products of the six vectors
(contact A, contact B, grad A, grad B, grad C, grad D) in the pair order of itertools.combinations.
Packed action: 0-3 surface rates, 4-7 production of A-D, 8-11 store decay, 12-15 release, 16 divide, 17 die.

Conditions (the named input is changed only for the named fate decision, for the whole episode):

    D_x<g>_death        D level, D gradient norm and every product with the D gradient times g
    C_x<g>_death        the same for C
    gradA_x<g>_death    A gradient norm and every product with the A gradient times g
    gradB_x<g>_death    the same for the B gradient
    noturn_death        B gradient reflected across the A gradient wherever A x B > 0
    noalign_birth       B gradient reflected across the normal of the A gradient wherever A . B > 0
    levelB_x<g>_<fate>  B level alone times g, at death or at birth
    late_sham_death, late_shuffleLevelA_death, late_shuffleA_death
                        from hour 160 the death decision reads its own inputs (sham), or the A level or the
                        A gradient size of another living cell with the same number of neighbors within 0.55

A positive A x B is a clockwise turn from the A gradient to the B gradient as the rollouts are drawn
(the encoder orders vector components (x, y), and y increases downward on the screen).
"""
from itertools import combinations
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp

PAIRS = tuple(combinations(range(6), 2))
VECTOR = {"cA": 0, "cB": 1, "A": 2, "B": 3, "C": 4, "D": 5}
LEVEL = {"A": 2, "B": 3, "C": 4, "D": 5}
BIRTH, DIE = 16, 17
RAW = Path(os.environ.get("ROD_RAW", Path(os.environ.get("BIOMARL_CHECKOUT", Path(__file__).resolve().parents[6] / "biomarl"))/"analysis_outputs/survey_mechanism_pages/102"))


def scale_vector(obs, name, factor):
    """Multiply one sensed vector by a factor (scalar or per cell), with every SO(2) feature consistent."""
    i = VECTOR[name]
    factor = jnp.broadcast_to(jnp.asarray(factor, obs.dtype), obs.shape[:1])
    obs = obs.at[:, 6 + i].multiply(factor)
    cols = jnp.array([off + k for off in (12, 27) for k, pair in enumerate(PAIRS) if i in pair])
    return obs.at[:, cols].multiply(factor[:, None])


def vectors(obs):
    """The six sensed vectors in the frame whose first axis is the A gradient. Valid where |grad A| > 0."""
    norm = jnp.maximum(obs[:, 8], 1e-6)
    out = []
    for i in range(6):
        if i == 2:
            out.append(jnp.stack([obs[:, 8], jnp.zeros_like(norm)], -1))
            continue
        k = PAIRS.index(tuple(sorted((2, i))))
        sign = 1. if i > 2 else -1.
        out.append(jnp.stack([obs[:, 12 + k], sign*obs[:, 27 + k]], -1)/norm[:, None])
    return jnp.stack(out, 1)                                   # cells, 6, 2


def encode(obs, vec):
    """Rewrite norms, dot and cross products of obs from the six vectors."""
    obs = obs.at[:, 6:12].set(jnp.linalg.norm(vec, axis=-1))
    for k, (i, j) in enumerate(PAIRS):
        obs = obs.at[:, 12 + k].set((vec[:, i]*vec[:, j]).sum(-1))
        obs = obs.at[:, 27 + k].set(vec[:, i, 0]*vec[:, j, 1] - vec[:, i, 1]*vec[:, j, 0])
    return obs


def set_turn(obs, angle):
    """Rotate the B gradient to a given angle from the A gradient (radians, positive = positive A x B)."""
    vec = vectors(obs)
    b = jnp.linalg.norm(vec[:, 3], axis=-1)
    vec = vec.at[:, 3].set(jnp.stack([b*jnp.cos(angle), b*jnp.sin(angle)], -1))
    return jnp.where((obs[:, 8] > 1e-6)[:, None], encode(obs, vec), obs)


def reflect(obs, birth):
    vec = vectors(obs)
    bx, by = vec[:, 3, 0], vec[:, 3, 1]
    vec = vec.at[:, 3].set(jnp.stack([-jnp.abs(bx), by] if birth else [bx, -jnp.abs(by)], -1))
    return jnp.where((obs[:, 8] > 1e-6)[:, None], encode(obs, vec), obs)


CLOCK = {}


def transform(env, state, time, condition):
    """Runs before each decision. Keeps the hour and the cell positions for the cuts that start at hour 160."""
    CLOCK.update(hour=time, pos=state.pops["A"].pos, alive=state.pops["A"].alive)
    return state


def shuffled(obs, mode, key):
    """Exchange one A reading among living cells with equal neighbor counts (as refinements/rod_probes.py)."""
    if mode == "sham":
        return obs
    pos, alive = CLOCK["pos"], CLOCK["alive"]
    distance2 = jnp.square(pos[:, None, :] - pos[None, :, :]).sum(-1)
    degree = ((distance2 <= .55**2) & alive[None, :]).sum(1) - 1
    valid = alive & (obs[:, 8] > 1.e-7)
    group = jnp.where(valid, degree, len(degree) + 1)
    recipients = jnp.argsort(group, stable=True)
    donors = jnp.lexsort((jax.random.uniform(jax.random.fold_in(key, 103), group.shape), group))
    donor = donors[jnp.argsort(recipients)]
    if mode == "shuffleLevelA":
        changed = obs.at[:, 2].set(obs[donor, 2])
    else:
        changed = scale_vector(obs, "A", obs[donor, 8]/jnp.maximum(obs[:, 8], 1.e-7))
    return jnp.where(valid[:, None], changed, obs)


def changed_input(obs, condition):
    name, *rest = condition.split("_")
    if name == "levelB":
        return obs.at[:, LEVEL["B"]].multiply(float(rest[0][1:]))
    if name == "noturn":
        return reflect(obs, False)
    if name == "noalign":
        return reflect(obs, True)
    factor = float(rest[0][1:])
    if name.startswith("grad"):
        return scale_vector(obs, name[4:], factor)
    if name in LEVEL:                                           # level and gradient together
        return scale_vector(obs.at[:, LEVEL[name]].multiply(factor), name, factor)
    raise ValueError(condition)


def intervene(kind, obs, tf, rec, key, action, condition):
    """Change one input for one fate decision. Every other action reads the real observation."""
    out = action(obs, tf, rec, key)
    if condition.startswith("late_"):
        changed = action(shuffled(obs, condition.split("_")[1], key), tf, rec, key)
        return out.at[:, DIE].set(jnp.where(CLOCK["hour"] >= 160, changed[:, DIE], out[:, DIE]))
    changed = action(changed_input(obs, condition), tf, rec, key)
    column = BIRTH if condition.endswith("_birth") else DIE
    return out.at[:, column].set(changed[:, column])


def measure(env, state, nxt, obs, actions):
    from teloscope_protuberance_formation.rewards import RodParams, _components
    from types import SimpleNamespace
    pop, new = state.pops["A"], nxt.pops["A"]
    shape = _components(SimpleNamespace(params=RodParams()),
                        dict(pos={"A": new.pos}, alive={"A": new.alive}, world_size=env.world_static.size))
    out = {k: shape[k] for k in ("aspect", "length", "width", "span_fraction", "connected_fraction")}
    survived = new.alive & (new.life_id == pop.life_id)
    out.update(obs=obs["A"].astype(jnp.float16), pos=pop.pos, alive=pop.alive, life_id=pop.life_id,
               died=pop.alive & ~survived, die_command=actions["A"][:, DIE] > .5,
               divide_command=actions["A"][:, BIRTH] > .5, division_elapsed=pop.division_elapsed,
               pos_after=new.pos, alive_after=new.alive, life_after=new.life_id, parent_after=new.parent_id,
               rates=actions["A"][:, :16].astype(jnp.float16), store=pop.biochem.sec.astype(jnp.float16),
               surface=pop.biochem.surf.astype(jnp.float16),
               deaths=jnp.sum(pop.alive & ~survived), births=jnp.sum(new.alive & ~survived))
    return out


GRIDS = {"D": jnp.linspace(4., 24., 21), "gradA": jnp.linspace(0., 7., 15), "turn": jnp.linspace(-180., 180., 25),
         "C": jnp.linspace(.5, 6., 12), "B": jnp.linspace(8., 44., 13), "gradB": jnp.linspace(0., 24., 13),
         "gradD": jnp.linspace(0., 5., 11), "imbalance": jnp.linspace(0., 1., 11), "A": jnp.linspace(0., 8., 9)}


def probe_input(obs, name, value):
    if name in LEVEL:
        return obs.at[:, LEVEL[name]].set(value)
    if name.startswith("grad"):
        i = VECTOR[name[4:]]
        return scale_vector(obs, name[4:], value/jnp.maximum(obs[:, 6 + i], 1e-6))
    if name == "imbalance":
        return scale_vector(obs, "cA", value/jnp.maximum(obs[:, 6], 1e-6))
    if name == "turn":
        return set_turn(obs, jnp.deg2rad(value))
    raise ValueError(name)


def probe(ctx):
    """Death and division probabilities against one sensed input, every other input as recorded.

    States: living cells of the neural replays (ROD_RAW/neural-native-<seed>.npz), hours 128-255.
    The neural probabilities are exact (the Bernoulli heads of the actor). The symbolic ones are means
    over 48 draws of the registered policy.
    """
    import numpy as np
    sim, worker = sys.modules["__main__"], sys.modules["page_worker"]
    info = sim.read(sim.AUDIT/"checkpoints.json")["clean-102"]
    art = worker.load_training_artifact(info["artifact"], load_params=True, load_train_state=False,
                                        compatibility_level="replay")
    train, options = art.training_config, art.metadata["extra"]["policy"]
    assert not train.deterministic_birth_death
    ctor = worker.build_policy_ctor(kind=options["kind"],
                                    params=worker.generic_policy_params_for_training(train, options["params"]))
    actor = worker.configure_generic_policy_for_mappo(ctor(ctx.env, "A"), train)
    tf0 = ctx.env.reset(jax.random.PRNGKey(0))[1].pops["A"].biochem.tf[0]

    rows, phase = [], []
    for seed in range(67201, 67213):
        with np.load(RAW/f"neural-native-{seed}.npz") as run:
            for hour in range(128, 256):
                o = run["obs"][hour][run["alive"][hour]].astype(np.float32)
                rows.append(o)
                phase.append(np.full(len(o), hour))
    obs, hour = np.concatenate(rows), np.concatenate(phase)
    pick = np.random.default_rng(102).choice(len(obs), 6000, replace=False)
    obs, hour = jnp.asarray(obs[pick]), hour[pick]
    tf = jnp.broadcast_to(tf0, (len(obs), tf0.shape[-1]))
    rec = jnp.zeros((len(obs), 0))

    @jax.jit
    def neural(o):
        packet = jnp.full((len(o), 18), .5).at[:, -2:].set(1.)
        return jnp.stack([jnp.exp(actor.apply({"params": art.params_by_type["A"]}, o, tf, rec, packet,
                                              method=worker.GenericPolicy.log_prob,
                                              action_score_mask=jnp.arange(18) == head)) for head in (BIRTH, DIE)], -1)

    policy = ctx.symbolic("A")

    @jax.jit
    def symbolic(o):
        keys = jax.random.split(jax.random.PRNGKey(7), 48)
        return jnp.mean(jax.vmap(lambda k: policy(o, tf, rec, k)[:, BIRTH:])(keys), axis=0)

    out = {"obs": np.asarray(obs), "hour": hour, "neural_natural": np.asarray(neural(obs)),
           "symbolic_natural": np.asarray(symbolic(obs))}
    sampled = jnp.stack([ctx.neural("A")(obs, tf, rec, jax.random.PRNGKey(k))[:, BIRTH:] for k in range(64)])
    out["neural_sampled_mean"] = np.asarray(sampled.mean(axis=(0, 1)))
    for name, grid in GRIDS.items():
        out["grid_" + name] = np.asarray(grid)
        for arm, f in (("neural", neural), ("symbolic", symbolic)):
            out[f"{arm}_by_{name}"] = np.stack([np.asarray(f(probe_input(obs, name, v))).mean(0) for v in grid])
    # Death against the A slope at a shallow and a steep B slope, and the turn at fixed slopes.
    for b in (4., 8., 16.):
        fixed = probe_input(obs, "gradB", b)
        for arm, f in (("neural", neural), ("symbolic", symbolic)):
            out[f"{arm}_by_gradA_at_gradB{b:g}"] = np.stack(
                [np.asarray(f(probe_input(fixed, "gradA", v))).mean(0) for v in GRIDS["gradA"]])
    return out
