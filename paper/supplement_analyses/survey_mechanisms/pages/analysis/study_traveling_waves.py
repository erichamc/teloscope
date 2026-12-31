# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Traveling waves: cell-resolved series, input cuts at single action heads, forcing and dose responses.

Observation columns: 6 sensed A, 12 sensed C, 15 sensed D, 16 and 17 the D gradient along the horizontal
and vertical world axes. The slope cue is g = 0.556*obs[17] - 0.831*obs[16].
Packed action heads: 4 A synthesis, 6 C synthesis, 7 D synthesis, 8 A store loss, 11 D store loss,
12 A export, 14 C export, 15 D export, 18 C uptake, 19 D uptake.
"""
import jax
import jax.numpy as jnp
from jax.nn import sigmoid
from biomarl.envs.core.biochem_update import update_secreted_internal

A, C, D, DX, DY = 6, 12, 15, 16, 17
NORMAL = jnp.array([.556, -.831])            # (vertical, horizontal): phase increases along it
SYNTH_A, EXPORT_A, EXPORT_D = 4, 12, 15
A_HEADS, D_HEADS = (4, 8, 12), (7, 11, 15)
SUPPLY = {f"supply_x{s:g}": s for s in (.5, .6, .7, .8, .9)}


# Each cut replaces what the named action heads read. Cuts joined by "+" act together.
CUTS = {
    "cut_Dg_P": ((SYNTH_A,), "flat_D"),          # A synthesis reads a flat D field
    "cut_Dg_R": ((EXPORT_A,), "flat_D"),         # A export reads a flat D field
    "cut_Dg_PR": ((SYNTH_A, EXPORT_A), "flat_D"),
    "cut_Dg_D": (D_HEADS, "flat_D"),             # the D store reads a flat D field
    "hold_A_at_D": (D_HEADS, "steady_A"),        # the D store never sees the A pulse
    "hold_A_at_Dall": ((*D_HEADS, 19), "steady_A"),  # nor does D uptake
    "hold_A_at_Dup": ((19,), "steady_A"),        # only D uptake reads a steady A
    "hold_A_at_P": ((SYNTH_A,), "steady_A"),     # A synthesis reads a steady A
    "hold_A_at_R": ((EXPORT_A,), "steady_A"),    # A export reads a steady A
    "hold_C": ((*A_HEADS, *D_HEADS), "steady_C"),  # A and D stores read a steady, low C
    "flat_A_at_Dall": ((*D_HEADS, 19), "flat_A"),  # D store and D uptake read a flat A field
    "flat_D_at_Dall": ((*D_HEADS, 19), "flat_D"),  # D store and D uptake read a flat D field
    "hold_C_at_Dall": ((*D_HEADS, 19), "steady_C"),
    "hold_D_at_Dall": ((*D_HEADS, 19), "steady_D"),
    # Cuts made for the revision of the rule (refinements/aligned_traveling_waves.md).
    "flat_A_at_P": ((SYNTH_A,), "flat_A"),       # A loading reads a flat A field
    "flat_A_at_R": ((EXPORT_A,), "flat_A"),      # A export reads a flat A field
    "flat_A_at_PR": ((SYNTH_A, EXPORT_A), "flat_A"),
    "floor_A_at_R": ((EXPORT_A,), "floor_A"),    # A export reads max(A, 4): no rise of export at low A
    "cut_Dg_Dup": ((19,), "flat_D"),             # D uptake reads a flat D field
}
# Action heads held at a constant after sampling: "zero_uD" removes D uptake.
CONSTANT = {"zero_uD": (19, 0.), "const_pD": (7, .44)}
EDIT = {"flat_D": lambda o: o.at[:, jnp.array([DX, DY])].set(0.), "steady_A": lambda o: o.at[:, A].set(5.35),
        "steady_C": lambda o: o.at[:, C].set(.4), "flat_A": lambda o: o.at[:, jnp.array([7, 8])].set(0.),
        "steady_D": lambda o: o.at[:, D].set(7.2), "floor_A": lambda o: o.at[:, A].set(jnp.maximum(o[:, A], 4.))}


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    edits = {}
    for part in condition.split("+"):
        if part in CUTS:
            heads, edit = CUTS[part]
            for head in heads:
                edits.setdefault(head, []).append(edit)
    for names in {tuple(v) for v in edits.values()}:
        changed = obs
        for name in names:
            changed = EDIT[name](changed)
        alternative = action(changed, tf, rec, key)
        for head, listed in edits.items():
            if tuple(listed) == names:
                out = out.at[:, head].set(alternative[:, head])
    return out


def post_actions(env, state, obs, actions, key, time, condition):
    a = actions["A"]
    for part in condition.split("+"):
        if part == "supply":                             # A synthesis at 60% from hour 72
            a = a.at[:, SYNTH_A].multiply(jnp.where(time >= 72, .6, 1.))
        elif part in SUPPLY:                             # A synthesis scaled from hour 0
            a = a.at[:, SYNTH_A].multiply(SUPPLY[part])
        elif part.startswith("imprint_"):                # force a plane wave of given spacing for 72 h
            spacing = float(part.split("_")[1])
            s = (state.pops["A"].pos - 5) @ NORMAL
            gate = sigmoid(5*jnp.sin(2*jnp.pi*(time/12 + s/spacing)))
            driven = (a.at[:, 4].set(.70).at[:, 8].set(.01).at[:, 12].set(.01 + .98*gate)
                      .at[:, 7].set(.40).at[:, 11].set(.14).at[:, 15].set(.01 + .95*gate))
            a = jnp.where(time < 72, driven, a)
        elif part in CONSTANT:
            head, value = CONSTANT[part]
            a = a.at[:, head].set(value)
    return {"A": a}


def measure(env, state, nxt, obs, actions):
    act, pop, o = actions["A"], state.pops["A"], obs["A"]
    store, flux = update_secreted_internal(pop.biochem.sec, act[:, 4:8], act[:, 8:12], act[:, 12:16], 1.)
    return {"pos": pop.pos, "obs": o[:, jnp.array([A, C, D, DX, DY, 7, 8])], "flux": flux[:, jnp.array([0, 2, 3])],
            "store": pop.biochem.sec[:, jnp.array([0, 2, 3])],
            "act": act[:, jnp.array([4, 8, 12, 6, 14, 7, 11, 15, 19])],
            "field_mean": nxt.fields.mean(axis=(-2, -1))}


def probe(ctx):
    """Mean action against one sensed input, with every other input at its recorded natural value."""
    np = ctx.np
    ref = ctx.reference()
    obs = np.asarray(ref["inputs/A/obs"][96:192]).reshape(-1, 18)
    tf = np.asarray(ref["inputs/A/tf"][96:192]).reshape(len(obs), -1)
    rec = np.asarray(ref["inputs/A/rec"][96:192]).reshape(len(obs), -1)
    pick = np.random.default_rng(108).choice(len(obs), 2000, replace=False)
    obs, tf, rec = jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])
    slope = .556*obs[:, DY] - .831*obs[:, DX]
    out = {"natural": np.asarray(obs), "natural_slope": np.asarray(slope)}
    grids = {"A": np.linspace(0., 14., 29), "g": np.linspace(-2., 2., 33), "C": np.linspace(0., 1.6, 33),
             "D": np.linspace(4., 10., 25)}

    def replaced(name, level):
        if name == "g":      # move the gradient along the read direction, keep the transverse part
            shift = float(level) - slope
            return obs.at[:, DY].add(.556*shift).at[:, DX].add(-.831*shift)
        return obs.at[:, {"A": A, "C": C, "D": D}[name]].set(float(level))

    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        for name, grid in grids.items():
            rows = []
            for level in grid:
                changed = replaced(name, level)
                acts = jnp.stack([policy(changed, tf, rec, jax.random.PRNGKey(k)) for k in range(4)])
                rows.append(np.asarray(acts.mean(axis=(0, 1))))
            out[f"{arm}_by_{name}"] = np.stack(rows)
        # A synthesis and A export over the plane of sensed A and slope cue.
        plane = []
        for level in grids["A"][::2]:
            row = []
            for cue in grids["g"][::4]:
                shift = float(cue) - slope
                changed = obs.at[:, A].set(float(level)).at[:, DY].add(.556*shift).at[:, DX].add(-.831*shift)
                acts = jnp.stack([policy(changed, tf, rec, jax.random.PRNGKey(k)) for k in range(2)])
                row.append(np.asarray(acts.mean(axis=(0, 1)))[jnp.array([SYNTH_A, EXPORT_A, EXPORT_D])])
            plane.append(row)
        out[f"{arm}_plane"] = np.asarray(plane)
        acts = jnp.stack([policy(obs, tf, rec, jax.random.PRNGKey(k)) for k in range(4)]).mean(axis=0)
        out[f"{arm}_natural"] = np.asarray(acts)
    for name, grid in grids.items():
        out[f"grid_{name}"] = grid
    return out
