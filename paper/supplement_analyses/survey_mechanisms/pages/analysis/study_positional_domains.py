# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Positional domains: per-cell records, cue and uptake variations, slope masks and open-loop probes.

Observation columns: 6, 9, 12 sensed A, B, C. 13 axial C slope. 15 the D cue, 16 its axial slope.
Action columns: 4:7 synthesis, 7:10 store decay, 10:13 release, 13:16 uptake (A, B, C).
Conditions (all leave the physics unchanged and edit what the policy reads or commands):

    cue_shift_<d>      sensed cue D + d while the cue is present (bands move by 10 d)
    cue_first_<d>      the same shift at the first decision only (hour 0)
    cue_later_<d>      the same shift from hour 1 until withdrawal
    cue_off_<h>        the cue and its slopes read as zero from hour h
    cue_flip_<h>       the cue read mirrored about the tissue center (1.2 - D) from hour h until withdrawal
    cue_gain_<a>       sensed cue 0.6 + a (D - 0.6) while present (middle band 4/(3a) wide)
    uptake_x<s>        every uptake command multiplied by s after the cue is withdrawn
    late_A, late_B, late_C   that ligand's level and slopes read as zero after withdrawal
    mask_all, mask_middle, mask_right   axial C slope read as zero after withdrawal, by all cells or by
                       the cells now in the middle or right third
    mask_block_A       mask_all, and the cells now in the middle third release no A from hour 64
    block_A            those cells release no A from hour 64, slope intact

measure records, every hour, each cell's position, gross release and sensed levels, the fraction of correct
cells by third, and the A, B, C profiles along the axis averaged over the central strip of the tissue. Unless
PAGE_020_LIGHT is set it also records each cell's inputs, actions and stores, which the probes read, and the
whole C field, from which model_positional_domains.py measures the removal of C by uptake.

probe returns, for each sweep, the 16 mean action heads and then three derived columns (16:19): the steady
release of A, B and C per cell-hour that the commanded rates sustain, synthesis x release / (decay + release).
The two policies split a store's turnover differently between release and decay, so the steady release is
the quantity that compares.
"""
import os
from pathlib import Path

import jax
import jax.numpy as jnp

A, B, C, SLOPE, CUE = 6, 9, 12, 13, 15
UPTAKE, RELEASE_A = slice(13, 16), 10
ROWS = slice(26, 38)                       # grid rows 4.1 < y < 5.9, the central strip of the tissue
LATE = {"late_A": [6, 7, 8], "late_B": [9, 10, 11], "late_C": [12, 13, 14]}
LIGHT = bool(os.environ.get("PAGE_020_LIGHT"))     # leave out per-cell inputs and actions
NOW = {}                                 # the hour and each cell's third, set by transform in the same trace


def transform(env, state, time, condition):
    NOW["hour"] = time
    NOW["zone"] = zone_of(state.pops["Tissue"].pos[:, 1])
    return state


def zone_of(x):
    return jnp.clip(jnp.floor((x - 2)*.75).astype(int), 0, 2)


def intervene(kind, obs, tf, rec, key, action, condition):
    cue = obs[:, CUE]
    on = cue > .1
    if condition.startswith(("cue_shift_", "cue_first_", "cue_later_")):
        shift = float(condition.rsplit("_", 1)[1])
        when = {"shift": True, "first": NOW["hour"] == 0, "later": NOW["hour"] >= 1}[condition.split("_")[1]]
        return action(obs.at[:, CUE].set(jnp.where(on & when, cue + shift, cue)), tf, rec, key)
    if condition.startswith("cue_off_"):
        late = NOW["hour"] >= int(condition.rsplit("_", 1)[1])
        return action(jnp.where(late, obs.at[:, CUE:CUE + 3].set(0.), obs), tf, rec, key)
    if condition.startswith("cue_flip_"):
        late = (NOW["hour"] >= int(condition.rsplit("_", 1)[1])) & on
        changed = obs.at[:, CUE].set(jnp.where(late, 1.2 - cue, cue))
        changed = changed.at[:, CUE + 1].set(jnp.where(late, -obs[:, CUE + 1], obs[:, CUE + 1]))
        return action(changed, tf, rec, key)
    if condition.startswith("cue_gain_"):
        gain = float(condition.rsplit("_", 1)[1])
        changed = obs.at[:, CUE].set(jnp.where(on, .6 + gain*(cue - .6), cue))
        changed = changed.at[:, CUE + 1].set(jnp.where(on, gain*obs[:, CUE + 1], obs[:, CUE + 1]))
        return action(changed, tf, rec, key)
    if condition.startswith("uptake_x"):
        out = action(obs, tf, rec, key)
        scale = jnp.where(on, 1., float(condition[8:]))
        return out.at[:, UPTAKE].multiply(scale[:, None])
    if condition in LATE:
        columns = jnp.array(LATE[condition])
        return action(jnp.where(on[:, None], obs, obs.at[:, columns].set(0.)), tf, rec, key)
    if condition in ("mask_all", "mask_block_A"):
        return action(obs.at[:, SLOPE].set(jnp.where(on, obs[:, SLOPE], 0.)), tf, rec, key)
    if condition in ("mask_middle", "mask_right"):
        here = NOW["zone"] == (1 if condition == "mask_middle" else 2)
        return action(obs.at[:, SLOPE].set(jnp.where(on | ~here, obs[:, SLOPE], 0.)), tf, rec, key)
    if condition == "block_A":
        return action(obs, tf, rec, key)
    raise ValueError(condition)


def post_actions(env, state, obs, actions, key, time, condition):
    if condition not in ("mask_block_A", "block_A"):
        return actions
    packed = actions["Tissue"]
    middle = zone_of(state.pops["Tissue"].pos[:, 1]) == 1
    shut = middle & (time >= 64)
    return {"Tissue": packed.at[:, RELEASE_A].set(jnp.where(shut, 0., packed[:, RELEASE_A]))}


def measure(env, state, nxt, obs, actions):
    pop, after = state.pops["Tissue"], nxt.pops["Tissue"]
    zone = zone_of(after.pos[:, 1])
    target = jax.nn.one_hot(zone, 3)
    indices = jnp.array([env.world_static.field_names.index("sec" + c) for c in "ABC"])
    fields = env._sample_field_values(nxt.fields, indices, after.pos)
    wanted = (fields*target).sum(-1)
    correct = (wanted >= .5) & (wanted > jnp.where(target > 0, -jnp.inf, fields).max(-1))
    count = jnp.maximum(target.sum(0), 1)
    out = dict(pos=pop.pos, efflux=nxt.field_efflux["Tissue"][:, indices], sensed=fields, cell_correct=correct,
               correct=correct.mean(), regions=(target.T @ correct.astype(float))/count,
               concentrations=(target.T @ fields)/count[:, None],
               strip=nxt.fields[indices][:, ROWS, :].mean(axis=1))
    if not LIGHT:
        out.update(obs=obs["Tissue"], act=actions["Tissue"], store=pop.biochem.sec, tf=pop.biochem.tf,
                   field_C=nxt.fields[indices[2]])
    return out


def probe(ctx):
    """Mean action against one sensed input, every other input as recorded in native neural worlds.

    Reads <out>/neural-native-<seed>.npz (written by a closed-loop run with this study) for the states.
    """
    np = ctx.np
    raw = Path(os.environ.get("PAGE_020_RAW", Path(os.environ.get("BIOMARL_CHECKOUT", Path(__file__).resolve().parents[6] / "biomarl"))/"analysis_outputs/survey_mechanism_pages/020"))
    runs = [np.load(raw/f"neural-native-{seed}.npz") for seed in range(67201, 67205)]

    def states(hours, zone=None):
        obs = np.concatenate([r["obs"][hours].reshape(-1, 18) for r in runs])
        x = np.concatenate([r["pos"][hours][..., 1].reshape(-1) for r in runs])
        if zone is not None:
            keep = np.clip(np.floor((x - 2)*.75).astype(int), 0, 2) == zone
            obs, x = obs[keep], x[keep]
        return obs, x

    policies = {"neural": ctx.neural("Tissue"), "symbolic": ctx.symbolic("Tissue")}
    tf_row = runs[0]["tf"][0, 0]

    def mean_action(policy, obs, keys=4):
        obs = jnp.asarray(obs)
        tfs = jnp.tile(jnp.asarray(tf_row)[None], (len(obs), 1))
        rec = jnp.zeros((len(obs), 0))
        rows = []
        for k in range(keys):
            act = policy(obs, tfs, rec, jax.random.PRNGKey(k))
            steady = act[:, 4:7]*act[:, 10:13]/jnp.maximum(act[:, 7:10] + act[:, 10:13], 1e-6)
            rows.append(jnp.concatenate([act, steady], axis=1))
        return np.asarray(jnp.stack(rows).mean(axis=0))

    def sweep(obs, column, grid, also=None):
        out = {}
        for arm, policy in policies.items():
            rows = []
            for level in grid:
                changed = np.array(obs)
                changed[:, column] = level
                if also:
                    for c, v in also.items():
                        changed[:, c] = v
                rows.append(mean_action(policy, changed).mean(axis=0))
            out[arm] = np.stack(rows)
        return out

    rng = np.random.default_rng(20)
    out = {}

    def pick(obs, n=1500):
        return obs[rng.choice(len(obs), min(n, len(obs)), replace=False)]

    # 1. The cue selects the program: all cells, the cue level replaced, at the first decision (empty
    #    medium), at hours 1-3 and at hours 8-63 (established bands).
    grid = np.linspace(.35, .85, 51)
    out["grid_cue"] = grid
    for name, hours in (("start", slice(0, 1)), ("early", slice(1, 4)), ("held", slice(8, 64))):
        obs, _ = states(hours)
        for arm, values in sweep(pick(obs), CUE, grid).items():
            out[f"{arm}_by_cue_{name}"] = values
    # The cue is read in an empty medium only: cells at the first decision, with the A, B and C levels and
    # slopes that the same cells sense one hour later written in at a fraction f. Contrast: mean steady A
    # release at D above 0.7 minus that at D below 0.6.
    first = np.concatenate([r["obs"][0] for r in runs])
    second = np.concatenate([r["obs"][1] for r in runs])
    fractions = np.array([0., .05, .1, .15, .2, .25, .3, .4, .5, .75, 1.])
    grid = np.linspace(.35, .85, 26)
    out["gate_fraction"] = fractions
    out["gate_level"] = fractions*second[:, [A, B, C]].sum(axis=1).mean()
    for arm, policy in policies.items():
        contrast = []
        for f in fractions:
            filled = np.array(first)
            filled[:, 6:15] = f*second[:, 6:15]
            response = []
            for level in grid:
                changed = np.array(filled)
                changed[:, CUE] = level
                response.append(mean_action(policy, changed).mean(axis=0)[16])
            response = np.array(response)
            contrast.append(response[grid > .7].mean() - response[grid < .6].mean())
        out[f"{arm}_gate"] = np.array(contrast)
    # 2. After withdrawal each ligand sustains its own release: cells of its band, its level replaced.
    grid = np.linspace(0., 1.6, 33)
    out["grid_level"] = grid
    for zone, (name, column) in enumerate((("A", A), ("B", B), ("C", C))):
        obs, _ = states(slice(96, 256), zone)
        for arm, values in sweep(pick(obs), column, grid).items():
            out[f"{arm}_{name}_by_own"] = values
        out[f"natural_{name}"] = obs[:, [A, B, C]].mean(axis=0)
    # 3. The C slope permits B: middle cells, the slope replaced.
    obs, _ = states(slice(96, 256), 1)
    grid = np.linspace(-.6, 1.2, 37)
    out["grid_slope"] = grid
    sample = pick(obs)
    for arm, values in sweep(sample, SLOPE, grid).items():
        out[f"{arm}_middle_by_slope"] = values
    out["natural_middle_slope"] = np.percentile(obs[:, SLOPE], [10, 50, 90])
    # 5. Incoming A recruits right-band cells, and the C slope opposes it.
    obs, _ = states(slice(96, 256), 2)
    grid = np.linspace(0., 1.2, 25)
    out["grid_A"] = grid
    sample = pick(obs)
    for arm, values in sweep(sample, A, grid).items():
        out[f"{arm}_right_by_A"] = values
    for arm, values in sweep(sample, A, grid, also={SLOPE: 0.}).items():
        out[f"{arm}_right_by_A_flat"] = values
    out["natural_right_slope"] = np.percentile(obs[:, SLOPE], [10, 50, 90])
    # The same in tissues whose middle cells cannot read the slope, where A reaches the right band:
    # right-third cells that sense A above 0.05, with the slope as sensed or replaced.
    relay = [np.load(raw/f"neural-mask_middle-{seed}.npz") for seed in (67201, 67202)]
    obs = np.concatenate([r["obs"][72:256].reshape(-1, 18) for r in relay])
    x = np.concatenate([r["pos"][72:256][..., 1].reshape(-1) for r in relay])
    obs = obs[(x > 2 + 8/3) & (obs[:, A] > .05)]
    sample = pick(obs)
    out["relay_states"] = np.array([len(obs), *np.percentile(obs[:, A], [10, 50, 90]), *np.percentile(obs[:, SLOPE], [10, 50, 90]),
                                    *np.percentile(obs[:, C], [10, 50, 90])])
    grid = np.linspace(-.2, 1., 25)
    out["grid_relay_slope"] = grid
    for arm, values in sweep(sample, SLOPE, grid).items():
        out[f"{arm}_relay_by_slope"] = values
    grid = np.linspace(0., .8, 17)
    out["grid_relay_A"] = grid
    for arm, values in sweep(sample, A, grid).items():
        out[f"{arm}_relay_by_A"] = values
    for arm, values in sweep(sample, A, grid, also={SLOPE: 0.}).items():
        out[f"{arm}_relay_by_A_flat"] = values
    return out
