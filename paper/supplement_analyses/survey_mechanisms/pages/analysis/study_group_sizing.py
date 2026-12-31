# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Group sizing: per-cell records, input cuts, release and reading scales, static groups, open-loop probes.

Observation columns: A level 0 and gradient (x, y) 1 and 2, B 3 to 5, C level 6 and gradient 7 and 8, D level 9
and gradient 10 and 11, contact sums and directions of the two surface ligands 12 to 17. Packed action:
surface 0:4, synthesis 4:8, store decay 8:12, release 12:16 (A is 12, C is 14, D is 15), velocity 16:18 as (y, x).

Conditions
    release_off, release_AB_off, release_CD_off, release_A_off, release_B_off
                            release of all four ligands, or of the named ones, set to zero
    no_grad_A, no_grad_B, no_grad_AB, no_grad_C, no_grad_D, no_grad_CD
                            the motor reads a zero gradient of those ligands
    chem_hold               synthesis, decay and release read C = 1.1 and D = 2.0 (registered medians)
    motor_hold              the motor reads C = 1.1 and D = 2.0, gradients intact
    chem_A_hold, motor_A_hold   the same for the A level, held at 1.1
    no_contact              the motor reads zero contact sums and directions
    release_x<s>            C and D release commands multiplied by s
    read_x<s>               synthesis, decay and release read s times the true C and D levels
    motor_isotropic         the velocity command averaged over the eight symmetries of the square: each
                            symmetry transforms the directional inputs and its inverse is applied to the
                            command. This removes the part of the trained policy's motor that has a fixed
                            direction or handedness. motor_rotations and motor_odd average over the four
                            rotations, or over the identity and the half turn
    iso_<cut>               a cut made on the averaged motor (release_A_off, release_CD_off, no_grad_A,
                            no_grad_C, no_grad_D, no_grad_CD, motor_A_hold, motor_hold, no_contact)
    CDoff_<cut>             a motor cut (no_grad_A, no_grad_B, no_grad_AB, no_contact) with C and D release off
    static_N<n>             cells held in compact groups of n on a lattice
    pull_N<n>               four held groups of n, with four silent test cells held 1.0 to 2.5 from a group
    isopull_N<n>            the same with the velocity command averaged as in motor_isotropic
    pair_N<n>_d<d>          four held groups of n in two pairs with centres d apart

In held runs the positions are reset every hour and the velocity command is multiplied by HOLD, so cells stay
in place and the record "vel" is HOLD times the command the policy issued.
"""
import jax
import jax.numpy as jnp
import numpy as np

C, GC, D, GD = 6, (7, 8), 9, (10, 11)
CHEM, VEL = slice(4, 16), slice(16, 18)
MEDIAN = (1.1, 2.0)
MEDIAN_A = 1.1
SPACING = .45                       # centre distance inside a held group (cell diameter .5, native about .43)
PULL_R = (1.0, 1.5, 2.0, 2.5)
SLOTS = 48
HOLD = 1e-3


def hexagon(n):
    """n points of a hexagonal packing, nearest to the origin first, centred on their mean."""
    pts = [(SPACING*(i + .5*j), SPACING*np.sqrt(3)/2*j) for i in range(-8, 9) for j in range(-8, 9)]
    pts = np.array(sorted(pts, key=lambda p: (round(p[0]**2 + p[1]**2, 6), np.arctan2(p[1], p[0]))))[:n]
    return pts - pts.mean(axis=0)


def lattice(count):
    """count sites spread over the periodic 10 x 10 world on a rectangular lattice."""
    nx = int(np.ceil(np.sqrt(count)))
    ny = int(np.ceil(count/nx))
    return np.array([((j + .5)*10/ny, (i + .5)*10/nx) for j in range(ny) for i in range(nx)])[:count]


def static_layout(n):
    """Slot i sits in group i // n. Groups fill a lattice sized for 42 cells."""
    sites = lattice(int(np.ceil(42/n)))
    shape = hexagon(n)
    pos = np.zeros((SLOTS, 2))
    for i in range(SLOTS):
        g = i//n
        pos[i] = (sites[g] if g < len(sites) else np.array([0., 0.])) + shape[i % n]
    return pos % 10


def pull_layout(n):
    """Slots 0-3 are test cells. Slots 4 to 4 + 4n - 1 form four groups on a 2 x 2 lattice. Others are parked
    in the gaps, silent and unused."""
    sites = lattice(4)
    shape = hexagon(n)
    pos = np.zeros((SLOTS, 2))
    angle = .6                         # off the lattice axes
    for k in range(4):
        pos[k] = sites[k] + PULL_R[k]*np.array([np.sin(angle), np.cos(angle)])
    for i in range(4, SLOTS):
        g, m = (i - 4)//n, (i - 4) % n
        pos[i] = sites[g] + shape[m] if g < 4 else np.array([0., 0.])
    return pos % 10


def pair_layout(n, d):
    """Slots 0 to 4n - 1 form four groups: two pairs along x with centres d apart, the pairs 5 apart in y."""
    sites = np.array([(2.5, 5 - d/2), (2.5, 5 + d/2), (7.5, 5 - d/2), (7.5, 5 + d/2)])
    shape = hexagon(n)
    pos = np.zeros((SLOTS, 2))
    for i in range(SLOTS):
        g, m = i//n, i % n
        pos[i] = sites[g] + shape[m] if g < 4 else np.array([0., 0.])
    return pos % 10


def layout_np(condition):
    kind, rest = condition.split("_N")
    if kind == "pair":
        n, d = rest.split("_d")
        return pair_layout(int(n), float(d))
    return (static_layout if kind == "static" else pull_layout)(int(rest))            # pull and isopull


def layout(condition):
    return jnp.asarray(layout_np(condition), jnp.float32)


def releasing(condition):
    """Slots allowed to release in a held run."""
    kind, rest = condition.split("_N")
    slots = np.arange(SLOTS)
    if kind in ("pull", "isopull"):
        return (slots >= 4) & (slots < 4 + 4*int(rest))
    if kind == "pair":
        return slots < 4*int(rest.split("_d")[0])
    return np.ones(SLOTS, bool)


def held(condition):
    return condition.startswith(("static_N", "pull_N", "isopull_N", "pair_N"))


def transform(env, state, time, condition):
    if not held(condition):
        return state
    p = state.pops["A"]
    return env.rebuild_step_cache(state.replace(pops={"A": p.replace(pos=layout(condition))}))


def post_actions(env, state, obs, actions, key, time, condition):
    if not held(condition):
        return actions
    a = actions["A"]
    a = a.at[:, 12:16].set(jnp.where(jnp.asarray(releasing(condition))[:, None], a[:, 12:16], 0.))
    return {"A": a.at[:, VEL].multiply(HOLD)}


def intervene(kind, obs, tf, rec, key, action, condition):
    out = action(obs, tf, rec, key)
    if held(condition):
        return EXTRA["motor_isotropic"](out, obs, tf, rec, key, action) if condition.startswith("iso") else out
    if condition in EXTRA:
        return EXTRA[condition](out, obs, tf, rec, key, action)
    if condition == "release_CD_off":
        return out.at[:, 14:16].set(0.)
    if condition == "release_off":
        return out.at[:, 12:16].set(0.)
    if condition == "release_AB_off":
        return out.at[:, 12:14].set(0.)
    if condition.startswith("release_x"):
        return out.at[:, 14:16].multiply(float(condition.removeprefix("release_x")))
    if condition.startswith("no_grad_"):
        columns = jnp.asarray([c for name, pair in (("C", GC), ("D", GD)) if name in condition[8:] for c in pair])
        return out.at[:, VEL].set(action(obs.at[:, columns].set(0.), tf, rec, key)[:, VEL])
    levels = jnp.asarray([C, D])
    if condition == "chem_hold":
        return out.at[:, CHEM].set(action(obs.at[:, levels].set(jnp.asarray(MEDIAN)), tf, rec, key)[:, CHEM])
    if condition == "motor_hold":
        return out.at[:, VEL].set(action(obs.at[:, levels].set(jnp.asarray(MEDIAN)), tf, rec, key)[:, VEL])
    if condition.startswith("read_x"):
        s = float(condition.removeprefix("read_x"))
        return out.at[:, CHEM].set(action(obs.at[:, levels].multiply(s), tf, rec, key)[:, CHEM])
    raise ValueError(condition)


def _swap(head, columns, values=0.):
    """A cut that lets one action head read replaced observation columns."""
    columns = jnp.asarray(columns)
    return lambda out, obs, tf, rec, key, action: out.at[:, head].set(
        action(obs.at[:, columns].set(jnp.asarray(values)), tf, rec, key)[:, head])


def _silence(columns, then=None):
    """Release of the given ligands (packed columns) set to zero, optionally after another cut."""
    def cut(out, obs, tf, rec, key, action):
        out = then(out, obs, tf, rec, key, action) if then else out
        return out.at[:, jnp.asarray(columns)].set(0.)
    return cut


VECTORS = ((1, 2), (4, 5), (7, 8), (10, 11), (13, 14), (16, 17))      # (x, y) columns of the directional inputs
# The eight symmetries of the square as 2 x 2 matrices acting on (x, y).
SQUARE = [np.array(m, float) for m in ([[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]],
                                       [[1, 0], [0, -1]], [[-1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1], [-1, 0]])]


def turned(obs, m):
    """Observations with every directional input transformed by the 2 x 2 matrix m."""
    for x, y in VECTORS:
        vx, vy = obs[:, x], obs[:, y]
        obs = obs.at[:, x].set(m[0, 0]*vx + m[0, 1]*vy).at[:, y].set(m[1, 0]*vx + m[1, 1]*vy)
    return obs


def _symmetric(group, columns=None, values=0.):
    """The velocity command averaged over a group of symmetries: each element transforms the directional
    inputs, and its inverse is applied to the command. With `group` = the rotations and reflections of the
    square, this leaves the part of the motor that has no preferred direction or handedness. columns and
    values replace inputs that the motor reads, as in _swap."""
    def cut(out, obs, tf, rec, key, action):
        if columns is not None:
            obs = obs.at[:, jnp.asarray(columns)].set(jnp.asarray(values))
        total = 0.
        for m in group:
            v = action(turned(obs, m), tf, rec, key)[:, VEL][:, ::-1]           # (x, y)
            total = total + v @ jnp.asarray(m)                                 # rows v m = (m^T v): the inverse of m
        return out.at[:, VEL].set((total/len(group))[:, ::-1])
    return cut


CONTACT = (12, 13, 14, 15, 16, 17)
EXTRA = {
    "motor_isotropic": _symmetric(SQUARE),
    "motor_rotations": _symmetric(SQUARE[:4]),
    "motor_odd": _symmetric(SQUARE[::2][:2]),
    "iso_release_A_off": _silence([12], _symmetric(SQUARE)),
    "iso_release_CD_off": _silence([14, 15], _symmetric(SQUARE)),
    "iso_no_grad_A": _symmetric(SQUARE, [1, 2]),
    "iso_no_grad_C": _symmetric(SQUARE, [7, 8]),
    "iso_no_grad_D": _symmetric(SQUARE, [10, 11]),
    "iso_no_grad_CD": _symmetric(SQUARE, [7, 8, 10, 11]),
    "iso_motor_A_hold": _symmetric(SQUARE, [0], MEDIAN_A),
    "iso_motor_hold": _symmetric(SQUARE, [C, D], MEDIAN),
    "iso_no_contact": _symmetric(SQUARE, CONTACT),
    "release_A_off": _silence([12]),
    "release_B_off": _silence([13]),
    "chem_A_hold": _swap(CHEM, [0], MEDIAN_A),
    "motor_A_hold": _swap(VEL, [0], MEDIAN_A),
    "no_grad_A": _swap(VEL, [1, 2]),
    "no_grad_B": _swap(VEL, [4, 5]),
    "no_grad_AB": _swap(VEL, [1, 2, 4, 5]),
    "no_contact": _swap(VEL, CONTACT),
    "CDoff_no_grad_A": _silence([14, 15], _swap(VEL, [1, 2])),
    "CDoff_no_grad_B": _silence([14, 15], _swap(VEL, [4, 5])),
    "CDoff_no_grad_AB": _silence([14, 15], _swap(VEL, [1, 2, 4, 5])),
    "CDoff_no_contact": _silence([14, 15], _swap(VEL, CONTACT)),
}


def measure(env, state, nxt, obs, actions):
    o, a, pop = obs["A"], actions["A"], state.pops["A"]
    return {"pos": pop.pos, "alive": pop.alive, "pos_next": nxt.pops["A"].pos, "alive_next": nxt.pops["A"].alive,
            "C": o[:, C], "D": o[:, D], "grad_C": o[:, jnp.asarray([8, 7])], "grad_D": o[:, jnp.asarray([11, 10])],
            "level_AB": o[:, jnp.asarray([0, 3])], "grad_A": o[:, jnp.asarray([2, 1])], "vel": a[:, VEL], "moved": nxt.active_vel["A"],
            "efflux": nxt.field_efflux["A"], "store": pop.biochem.sec[:, 2:4],
            "synthesis": a[:, 6:8], "decay": a[:, 10:12], "release": a[:, 14:16],
            "field_mean": nxt.fields.mean(axis=(1, 2))}


def probe(ctx):
    """Open-loop responses of both policies on recorded cell states of a native neural world (hours 24-111,
    2,000 states, four action samples each), with chosen inputs replaced.

    q_by_<X>            steady release per cell of A to D, p r/(k + r) from the commands, against the sensed
                        level of X (A, C or D), or against C = 1.1 z and D = 2 z moved together ("crowd").
                        Every other input as recorded.

    Motor probes describe a free cell: the contact inputs are zero, as they are for every cell of the
    symbolic rule, and every gradient is zero except the one set. The response is the velocity along the
    imposed gradient, averaged over the four axis directions, which removes the direction-specific part of
    the trained policy's motor.

    steer_<X>           against the gradient of X: A on grid_gradient_A, C and D on grid_gradient
    steer_<X>_touching  the same with the contact inputs as recorded
    pull_<X>_by_<Y>     at a gradient of 0.3 of X (C or D), against the sensed level of Y (A, C or D)
    free_velocity       the whole velocity command (x, y) on states of hours 8-111 with their recorded
                        gradients (fit_obs), contact inputs zero, averaged over the eight symmetries of the
                        square. The motor constants of the revised rule were fitted to neural_free_velocity.
    velocity_sd         standard deviation of the sampled velocity command between draws
    """
    np_ = ctx.np
    ref = ctx.reference()

    def states(hours, count):
        alive = np_.asarray(ref["populations/A/alive"][hours]).reshape(-1)
        grab = lambda name: np_.asarray(ref[f"inputs/A/{name}"][hours]).reshape(len(alive), -1)[alive]
        obs, tf, rec = grab("obs"), grab("tf"), grab("rec")
        pick = np_.random.default_rng(2).choice(len(obs), count, replace=False)
        return jnp.asarray(obs[pick]), jnp.asarray(tf[pick]), jnp.asarray(rec[pick])

    obs, tf, rec = states(slice(24, 112), 2000)
    fit_obs, fit_tf, fit_rec = states(slice(8, 112), 3000)
    keys = [jax.random.PRNGKey(k) for k in range(4)]
    grids = {"A": np_.linspace(0., 3., 16), "C": np_.linspace(0., 2.4, 25), "D": np_.linspace(0., 4.8, 25),
             "crowd": np_.linspace(0., 2., 21), "gradient": np_.r_[0., .02, .05, .1, .15, .2, .3, .45, .6, .8],
             "gradient_A": np_.r_[0., .1, .25, .5, 1., 1.5, 2., 3.]}
    out = {"natural_obs": np_.asarray(obs), "fit_obs": np_.asarray(fit_obs), **{f"grid_{k}": v for k, v in grids.items()}}
    level = {"A": 0, "C": C, "D": D}
    slope = {"A": (1, 2), "C": GC, "D": GD}
    directional = jnp.asarray([c for pair in VECTORS for c in pair])
    free = obs.at[:, directional].set(0.).at[:, jnp.asarray(CONTACT)].set(0.)
    touching = obs.at[:, jnp.asarray([c for pair in VECTORS[:4] for c in pair])].set(0.)

    def actions(policy, o):
        return jnp.stack([policy(o, tf, rec, k) for k in keys])

    def steady(policy, o):
        a = actions(policy, o)
        q = a[..., 4:8]*a[..., 12:16]/jnp.maximum(a[..., 8:12] + a[..., 12:16], .01)
        return np_.asarray(q.mean(axis=(0, 1)))

    def along(policy, o, ligand, g):
        """Mean velocity along a gradient of size g of one ligand, over the directions +x, -x, +y, -y."""
        x, y = slope[ligand]
        v = lambda column, sign, head: sign*actions(policy, o.at[:, column].set(sign*g))[..., head].mean()
        return float(v(x, 1., 17) + v(x, -1., 17) + v(y, 1., 16) + v(y, -1., 16))/4

    for arm, policy in (("neural", ctx.neural("A")), ("symbolic", ctx.symbolic("A"))):
        a = actions(policy, obs)
        out[f"{arm}_natural"] = np_.asarray(a.mean(axis=0))
        out[f"{arm}_velocity_sd"] = np_.asarray(a[..., VEL].std(axis=0).mean())
        out[f"{arm}_q_natural"] = steady(policy, obs)
        for name in "ACD":
            out[f"{arm}_q_by_{name}"] = np_.stack([steady(policy, obs.at[:, level[name]].set(float(v))) for v in grids[name]])
        out[f"{arm}_q_by_crowd"] = np_.stack([steady(policy, obs.at[:, C].set(1.1*float(z)).at[:, D].set(2.*float(z)))
                                             for z in grids["crowd"]])
        for ligand in "ACD":
            grid = grids["gradient_A" if ligand == "A" else "gradient"]
            out[f"{arm}_steer_{ligand}"] = np_.asarray([along(policy, free, ligand, float(g)) for g in grid])
            out[f"{arm}_steer_{ligand}_touching"] = np_.asarray([along(policy, touching, ligand, float(g)) for g in grid])
        for ligand in "CD":
            for name in "ACD":
                out[f"{arm}_pull_{ligand}_by_{name}"] = np_.asarray(
                    [along(policy, free.at[:, level[name]].set(float(v)), ligand, .3) for v in grids[name]])
        total = 0.
        bare = fit_obs.at[:, jnp.asarray(CONTACT)].set(0.)
        for m in SQUARE:
            total = total + policy(turned(bare, m), fit_tf, fit_rec, keys[0])[:, VEL][:, ::-1] @ jnp.asarray(m)
        out[f"{arm}_free_velocity"] = np_.asarray(total/len(SQUARE))
    return out
