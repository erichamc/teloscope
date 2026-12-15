# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of group sizing and the measurements drawn on its page.

Level 1, the cell. The symbolic rule reads the local levels of C and D as one crowding variable
z = (C/1.1 + D/2)/2 and a gate h = 1/(1 + (z/0.95)^4). The gate sets synthesis p, store turnover k and export
r of C and D, so a cell in steady state releases q = p r/(k + r) per hour. A is released at a constant 0.088
per hour. The motor climbs the summed gradient u = grad D + grad C + 0.1 grad A at a speed
0.2 G |u|/(0.4 + |u|), with the brake G = 1/(1 + (z/1.3)^4).

Level 2, the medium. Ligand is deposited once per hour, then diffuses and decays for whole hours before it
is sensed. The level at displacement x from a cell that releases one unit per hour is therefore
K(x) = sum over tau >= 1 of the kernel of tau hours of transport, on the periodic world. A has a range of 0.3,
C of 1 and D of 3.2 lengths, so A reports the cell's nearest neighbors, C its group and D the whole tissue.
The range of A is two spacings of the simulator's lattice, so K is computed for that lattice (its five-point
Laplacian and its deposit, sensing and gradient stencils), averaged over the position of the cells relative
to the lattice.

Level 3, the tissue. For cells at given positions the fields and the release rates fix each other:
C_i = sum_j K_C(x_i - x_j) q_C(z_j), and the same for D. Solving this for compact groups of N cells gives the
crowding in a group, the release per cell, the total release of the group and the pull on a cell outside it.
Letting the cells move by the motor law and the simulator's contact forces, with the fields re-solved every
hour, gives a closed system in the positions alone (particles). It predicts the growth of neighborhoods and
the field levels that the tissue settles to, also with the release or the reading scaled.

Nothing here is fitted to a tissue. The motor constants of the rule were fitted to the open-loop velocity
command of the trained policy (section motor_fit repeats that fit from the probe). Run after
pages/tools/sim.py has written the replays (see the page docstring): writes pages/data/002.json and
pages/data/002_worlds.csv. Section names on the command line (responses, tissues, medium, held) rebuild
only those sections.
"""
import os
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/002"
SEEDS = range(67201, 67213)
HELD_SEEDS = range(67201, 67207)
SIDE, TABLE, GRID = 10., 512, 64             # world side, points per side of the kernel table and of the lattice
FIELD = {"A": (.02, .2), "C": (.2, .2), "D": (.2, .02)}      # diffusion (length^2/h), decay (1/h)
CORE, OUTER = .83333334, 1.66666668
LATE, HELD_HOURS = slice(224, 256), slice(80, 112)

spec = importlib.util.spec_from_file_location("study_group_sizing", HERE/"study_group_sizing.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


# Level 1: the symbolic rule ---------------------------------------------------------------------

def gate(c, d, read=1.):
    z = read*(c/1.1 + d/2.)/2
    return 1/(1 + (z/.95)**4)


def release(c, d, read=1., scale=1.):
    """Steady release per cell per hour of C and D: q = p r/(k + r), with the export command times scale."""
    h = gate(c, d, read)
    p = np.stack([.07 + .90*h, .02 + .83*h**1.25])
    k = np.stack([.52 - .38*h, .68 - .43*h])
    r = np.minimum(scale*np.stack([.03 + .82*h, .015 + .69*h**1.5]), 1.)
    return p*r/(k + r)


RELEASE_A = .25*.29/(.53 + .29)              # steady release of A per cell per hour (constant commands)
WEIGHT_A, TOP, HALF, BRAKE = .1, .2, .4, 1.3


def motor(c, d, grad_c, grad_d, grad_a=0., weight_a=WEIGHT_A):
    """Velocity command of the symbolic rule. Gradients are (..., 2)."""
    u = grad_d + grad_c + weight_a*grad_a
    z = (c/1.1 + d/2.)/2
    brake = (1/(1 + (z/BRAKE)**4))[..., None]
    return np.clip(TOP*brake*u/(HALF + np.linalg.norm(u, axis=-1, keepdims=True)), -.1458333333, .1458333333)


# Level 2: the medium ----------------------------------------------------------------------------

def kernel(ligand, lattice=True):
    """K(x) on the periodic world and its two gradient components, tabulated on a TABLE x TABLE lattice.

    One unit released per hour, deposited at the hour and sensed after 1, 2, ... whole hours of diffusion
    and decay: each Fourier mode is multiplied by f per hour, and sums to f/(1 - f). With lattice, f is that
    of the simulator's five-point Laplacian on its GRID x GRID lattice, the deposit and the sensed level use
    its bilinear stencil, and the gradient is its central difference. The stencils are averaged over the
    position of the cell relative to the lattice, which makes K a function of the displacement alone.
    Without lattice, K is the continuum kernel of the mathematical section.
    """
    diffusion, decay = FIELD[ligand]
    k = 2*np.pi*np.fft.fftfreq(TABLE, SIDE/TABLE)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    if lattice:
        h = SIDE/GRID
        f = np.exp(-(diffusion/h**2*(4 - 2*np.cos(ky*h) - 2*np.cos(kx*h)) + decay))
        stencil = (np.sinc(ky*h/(2*np.pi))*np.sinc(kx*h/(2*np.pi)))**4       # bilinear deposit and bilinear reading
        spectrum, slope_y, slope_x = f/(1 - f)/SIDE**2*stencil, 1j*np.sin(ky*h)/h, 1j*np.sin(kx*h)/h
    else:
        f = np.exp(-(diffusion*(ky**2 + kx**2) + decay))
        spectrum, slope_y, slope_x = f/(1 - f)/SIDE**2, 1j*ky, 1j*kx
    to_table = lambda s: np.real(np.fft.ifft2(s))*TABLE**2
    return to_table(spectrum), to_table(slope_y*spectrum), to_table(slope_x*spectrum)


KERNELS = {}


def look(table, delta):
    """Bilinear lookup of a periodic table at displacements delta (..., 2)."""
    g = (delta % SIDE)/(SIDE/TABLE)
    low = np.floor(g).astype(int)
    f = g - low
    out = 0.
    for dy in (0, 1):
        for dx in (0, 1):
            weight = (f[..., 0] if dy else 1 - f[..., 0])*(f[..., 1] if dx else 1 - f[..., 1])
            out = out + weight*table[(low[..., 0] + dy) % TABLE, (low[..., 1] + dx) % TABLE]
    return out


def couplings(positions, sources=None):
    """Level and gradient that each cell senses per unit release of every source cell, for A, C and D."""
    if not KERNELS:
        KERNELS.update({name: kernel(name) for name in FIELD})
    sources = positions if sources is None else sources
    delta = positions[:, None, :] - sources[None, :, :]
    return {name: (look(K, delta), np.stack([look(Ky, delta), look(Kx, delta)], axis=-1))
            for name, (K, Ky, Kx) in KERNELS.items()}


# Level 3: fields and release fix each other ---------------------------------------------------------

def settle(positions, emits=None, read=1., scale=1., fixed=None, steps=4000):
    """Steady state of cells held at positions (n, 2). emits masks the cells that release.

    fixed = (q_C, q_D) replaces the gate by a constant release per cell (crowding hidden from the chemistry).
    Returns the sensed levels, gradients, release per cell and motor command of every cell.
    """
    n = len(positions)
    emits = np.ones(n, bool) if emits is None else emits
    link = couplings(positions, positions[emits])
    q = np.full((2, emits.sum()), .1)
    for _ in range(steps):
        c, d = link["C"][0] @ q[0], link["D"][0] @ q[1]
        target = release(c, d, read, scale)[:, emits] if fixed is None else np.broadcast_to(np.asarray(fixed)[:, None], q.shape)
        step = target - q
        q = q + .05*step
        if np.abs(step).max() < 1e-9:
            break
    c, d = link["C"][0] @ q[0], link["D"][0] @ q[1]
    grad_c, grad_d = (np.einsum("ijk,j->ik", link[name][1], rate) for name, rate in zip("CD", q))
    a, grad_a = RELEASE_A*link["A"][0].sum(axis=1), RELEASE_A*link["A"][1].sum(axis=1)
    full = np.zeros((2, n))
    full[:, emits] = q
    return dict(A=a, C=c, D=d, grad_A=grad_a, grad_C=grad_c, grad_D=grad_d, q=full, vel=motor(c, d, grad_c, grad_d, grad_a))


# Level 3, in motion: cells that carry their quasi-steady fields with them ------------------------------

def census(positions, alive):
    """Cells within the inner and outer task radius of each cell (itself included), and the size of the
    group it is linked to through centre distances below 0.75."""
    from scipy.sparse.csgraph import connected_components
    delta = positions[:, None] - positions[None]
    delta -= SIDE*np.round(delta/SIDE)
    r = np.linalg.norm(delta, axis=-1)
    pair = alive[:, None] & alive[None, :]
    _, label = connected_components(pair & (r < .75))
    return (pair & (r <= CORE)).sum(1), (pair & (r <= OUTER)).sum(1), np.bincount(label)[label]


def mechanics(positions, velocity):
    """One hour of the simulator's overdamped motion: soft repulsion between overlapping cells (radius 0.25,
    stiffness 0.3), and loss of the part of a cell's own velocity that points into an overlapping neighbor."""
    delta = positions[None, :, :] - positions[:, None, :]            # from i to j
    delta -= SIDE*np.round(delta/SIDE)
    dist = np.linalg.norm(delta, axis=-1) + np.eye(len(positions))
    unit = delta/dist[..., None]
    overlap = np.maximum(.5 - dist, 0.)*(1 - np.eye(len(positions)))
    into = np.maximum(np.einsum("ik,ijk->ij", velocity, unit), 0.)*(overlap > 0)
    return (positions + velocity - np.einsum("ij,ijk->ik", .3*overlap + into, unit)) % SIDE


def particles(run, hours=256, read=1., scale=1., fixed=None, motor_levels=None, weight_a=WEIGHT_A):
    """The symbolic rule with fields and stores eliminated. Each hour the release rates and the C field are
    in steady state with the current positions, as is the spatial pattern of D. Only the tissue mean of D
    keeps its own slow balance, mean' = (mean + sum q_D / area) exp(-mu). Cells start where the replay `run`
    started and gain or lose the same cells at the same hours (the task's population pulse).

    fixed = (q_C, q_D) holds release constant. motor_levels = (C, D) is what the motor reads as levels.
    weight_a = 0 removes the A gradient from the motor, which is also what stopping A release does.
    """
    if not KERNELS:
        KERNELS.update({name: kernel(name) for name in FIELD})
    alive = run["alive"][0].copy()
    positions = run["pos"][0].astype(float)
    mean_d, pool = 0., 1/(SIDE**2*(np.exp(FIELD["D"][1]) - 1))       # tissue mean of D per unit steady release
    q = np.full((2, len(alive)), .3)
    rows = []
    for t in range(hours):
        now = run["alive"][t]
        born = now & ~alive
        positions[born] = run["pos"][t][born]
        alive = now.copy()
        x = positions[alive]
        link = couplings(x)
        rate = q[:, alive]
        for _ in range(400):
            c = link["C"][0] @ rate[0]
            d = np.maximum(mean_d + (link["D"][0] - pool) @ rate[1], 0.)
            target = release(c, d, read, scale) if fixed is None else np.broadcast_to(np.asarray(fixed)[:, None], rate.shape)
            change = target - rate
            rate = rate + .1*change
            if np.abs(change).max() < 1e-7:
                break
        q[:, alive] = rate
        grad_c, grad_d = (np.einsum("ijk,j->ik", link[name][1], r_) for name, r_ in zip("CD", rate))
        levels = (c, d) if motor_levels is None else (np.full_like(c, motor_levels[0]), np.full_like(d, motor_levels[1]))
        velocity = motor(*levels, grad_c, grad_d, RELEASE_A*link["A"][1].sum(axis=1), weight_a)
        core, outer, size = census(x, np.ones(len(x), bool))
        rows.append(dict(core=core.mean(), outer=outer.mean(), group=size.mean(), C=c.mean(), D=d.mean(),
                         q_C=rate[0].mean(), q_D=rate[1].mean(), speed=np.linalg.norm(velocity, axis=1).mean(),
                         cells=dict(size=size, C=c, D=d, q_C=rate[0].copy(), q_D=rate[1].copy()) if t % 4 == 0 else None))
        positions[alive] = mechanics(x, velocity)
        mean_d = (mean_d + rate[1].sum()/SIDE**2)*np.exp(-FIELD["D"][1])
    return rows


# Measurements on the replays ------------------------------------------------------------------------

FREE = ["native", "release_off", "release_AB_off", "release_CD_off", "release_A_off", "no_grad_A", "no_grad_C", "no_grad_D",
        "no_grad_CD", "chem_hold",
        "motor_hold", "release_x0.25", "release_x0.5", "release_x0.75", "release_x1.5", "read_x0.5", "read_x0.75",
        "read_x1.5", "read_x2"]
# Cuts made on the trained policy alone. motor_isotropic averages its velocity command over the eight symmetries
# of the square, and the iso_ conditions make a further cut on that motor.
NEURAL_ONLY = ["motor_isotropic", "iso_release_A_off", "iso_release_CD_off", "iso_no_grad_A", "iso_no_grad_C", "iso_no_grad_D",
               "iso_no_grad_CD", "iso_no_contact", "iso_motor_hold", "iso_motor_A_hold", "no_contact", "chem_A_hold", "motor_A_hold"]
MODELED = {"native": {}, "release_A_off": dict(weight_a=0.), "chem_hold": dict(fixed=tuple(release(np.array(1.1), np.array(2.)))),
           "motor_hold": dict(motor_levels=(1.1, 2.)),
           **{f"release_x{s:g}": dict(scale=s) for s in (.25, .5, .75, 1.5)},
           **{f"read_x{s:g}": dict(read=s) for s in (.5, .75, 1.5, 2.)}}
HELD_N = (1, 2, 3, 4, 6, 8, 12, 20)
PULL_N = (1, 2, 3, 4, 6, 8, 10)
PAIRS = [(n, d) for n in (4, 6, 8) for d in ("1.6", "2", "2.5", "3")]
SIZES = np.arange(1, 13)
EARLY = range(24, 112, 4)


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def hourly(run):
    """Per-hour means over living cells of a replay: censuses, sensed levels and release."""
    rows = []
    for t in range(len(run["alive"])):
        alive = run["alive"][t]
        core, outer, size = census(run["pos"][t].astype(float), alive)
        rows.append(dict(core=core[alive].mean(), outer=outer[alive].mean(), group=size[alive].mean(),
                         C=run["C"][t][alive].mean(), D=run["D"][t][alive].mean(),
                         q_C=run["efflux"][t][alive, 2].mean(), q_D=run["efflux"][t][alive, 3].mean()))
    return pd.DataFrame(rows)


def by_size(cells):
    """Mean release per cell against the size of the cell's group, for one world. cells yields dicts with
    size, q_C and q_D per cell."""
    table = pd.concat([pd.DataFrame({k: c[k] for k in ("size", "q_C", "q_D", "C", "D")}) for c in cells])
    means = table.groupby("size").mean().reindex(SIZES)
    return means


def replay_cells(run):
    for t in EARLY:
        alive = run["alive"][t]
        _, _, size = census(run["pos"][t].astype(float), alive)
        yield dict(size=size[alive], q_C=run["efflux"][t][alive, 2], q_D=run["efflux"][t][alive, 3],
                   C=run["C"][t][alive], D=run["D"][t][alive])


def steady_release(actions):
    return actions[..., 4:8]*actions[..., 12:16]/np.maximum(actions[..., 8:12] + actions[..., 12:16], .01)


def free_motor(obs, q):
    """The steering law on recorded observations (columns as in study_group_sizing), in (x, y): constants
    q = (weight of the A gradient, weight of the C gradient, top speed, half-saturation, brake threshold)."""
    u = obs[:, [10, 11]] + q[1]*obs[:, [7, 8]] + q[0]*obs[:, [1, 2]]
    z = (obs[:, 6]/1.1 + obs[:, 9]/2.)/2
    return (q[2]/(1 + (z/q[4])**4))[:, None]*u/(q[3] + np.linalg.norm(u, axis=1, keepdims=True))


def nrms(symbolic, neural):
    """Root-mean-square difference of two responses over the probed range, over the range of the neural one."""
    symbolic, neural = np.asarray(symbolic, float), np.asarray(neural, float)
    return float(np.sqrt(np.mean((symbolic - neural)**2))/(neural.max() - neural.min()))


def responses():
    """Open-loop responses of both policies, from the probe, and the fit that set the motor constants."""
    from scipy.optimize import least_squares
    probe = np.load(RAW/"probe.npz")
    dose = {name: probe[f"grid_{name}"].tolist() for name in ("A", "C", "D", "crowd", "gradient", "gradient_A")}
    for arm in ("neural", "symbolic"):
        for ligand in "ACD":
            dose[f"{arm}_steer_{ligand}"] = probe[f"{arm}_steer_{ligand}"].tolist()
            dose[f"{arm}_steer_{ligand}_touching"] = probe[f"{arm}_steer_{ligand}_touching"].tolist()
        for j, out in ((0, "A"), (2, "C"), (3, "D")):
            for name in ("A", "C", "D", "crowd"):
                dose[f"{arm}_q{out}_by_{name}"] = probe[f"{arm}_q_by_{name}"][:, j].tolist()
        for name in "ACD":
            pull_c, pull_d = probe[f"{arm}_pull_C_by_{name}"], probe[f"{arm}_pull_D_by_{name}"]
            dose[f"{arm}_pull_C_by_{name}"], dose[f"{arm}_pull_D_by_{name}"] = pull_c.tolist(), pull_d.tolist()
            dose[f"{arm}_weight_by_{name}"] = (pull_c/(pull_c + pull_d)).tolist()
        dose[f"{arm}_q_natural"] = probe[f"{arm}_q_natural"].tolist()
        dose[f"{arm}_velocity_sd"] = float(probe[f"{arm}_velocity_sd"])
    obs = probe["natural_obs"]
    dose["natural"] = {name: np.percentile(obs[:, column], [5, 50, 95]).tolist() for name, column in (("A", 0), ("C", 6), ("D", 9))}
    for name, column in (("A", 1), ("C", 7), ("D", 10)):
        dose["natural"]["grad_" + name] = np.percentile(np.hypot(obs[:, column], obs[:, column + 1]), [5, 50, 95]).tolist()
    dose["natural"]["contact"] = float((obs[:, 12] + obs[:, 15] > 0).mean())

    # The whole velocity command of a free cell: the rule against the trained policy, and the least-squares
    # constants beside the rounded ones that the rule uses.
    states, target = probe["fit_obs"], probe["neural_free_velocity"]
    r2 = lambda v: float(1 - ((v - target)**2).sum()/(target**2).sum())
    rule = (WEIGHT_A, 1., TOP, HALF, BRAKE)
    best = least_squares(lambda q: (free_motor(states, q) - target).ravel(), rule).x
    pick = np.random.default_rng(0).choice(len(states), 400, replace=False)
    fit = dict(names=["weight of A gradient", "weight of C gradient", "top speed", "half-saturation", "brake threshold"],
               rule=list(rule), least_squares=best.round(3).tolist(), r2_rule=r2(probe["symbolic_free_velocity"]),
               r2_least_squares=r2(free_motor(states, best)), r2_without_A=r2(free_motor(states, (0., *rule[1:]))),
               speed_neural=float(np.linalg.norm(target, axis=1).mean()),
               speed_rule=float(np.linalg.norm(probe["symbolic_free_velocity"], axis=1).mean()),
               sample=dict(neural=target[pick].round(4).tolist(), symbolic=probe["symbolic_free_velocity"][pick].round(4).tolist()))
    assert np.allclose(free_motor(states, rule), probe["symbolic_free_velocity"], atol=2e-4), "model motor differs from the policy file"

    share = lambda arm, name: np.array(dose[f"{arm}_weight_by_{name}"])
    panels = {"climb D gradient": ("steer_D",), "climb C gradient": ("steer_C",), "climb A gradient": ("steer_A",),
              "D release by sensed C": ("qD_by_C",), "C release by sensed D": ("qC_by_D",),
              "C and D release by crowding": ("qC_by_crowd", "qD_by_crowd"), "climb D by sensed C": ("pull_D_by_C",),
              "climb D by sensed D": ("pull_D_by_D",), "climb C by sensed C": ("pull_C_by_C",),
              "A release by sensed C": ("qA_by_C",), "C release by sensed A": ("qC_by_A",), "climb D by sensed A": ("pull_D_by_A",),
              "climb D gradient, touching": ("steer_D_touching",), "climb A gradient, touching": ("steer_A_touching",)}
    alignment = {name: nrms(np.r_[tuple(dose["symbolic_" + k] for k in keys)], np.r_[tuple(dose["neural_" + k] for k in keys)])
                 for name, keys in panels.items()}
    print("motor fit", {k: v for k, v in fit.items() if k != "sample"})
    print("alignment", {k: round(v, 3) for k, v in alignment.items()})
    print("C share of steering by C: neural", share("neural", "C")[[0, 12, 24]].round(2), "rule", share("symbolic", "C")[[0, 12, 24]].round(2))
    return {"dose": dose, "motor_fit": fit, "alignment": alignment}


KEYS = ("core", "outer", "group", "C", "D", "q_C", "q_D")


def tissues():
    """Free tissues: the replays, and the particle model from the same starting worlds."""
    rows, course, sizes = [], {}, {}
    for arm in ("neural", "symbolic", "model"):
        for condition in {"neural": FREE + NEURAL_ONLY, "symbolic": FREE, "model": MODELED}[arm]:
            series, binned = [], []
            for seed in SEEDS:
                if arm == "model":
                    made = particles(load("symbolic", "native", seed), **MODELED[condition])
                    table = pd.DataFrame([{k: row[k] for k in KEYS} for row in made])
                    score = np.nan
                    if condition == "native":
                        binned.append(by_size(made[t]["cells"] for t in EARLY))
                else:
                    run = load(arm, condition, seed)
                    table, score = hourly(run), float(run["score"])
                    if condition == "native":
                        binned.append(by_size(replay_cells(run)))
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=score, **table[LATE].mean().to_dict()))
                series.append(table["outer"].to_numpy()[::4])
            if condition in ("native", "chem_hold"):
                course[f"{arm}/{condition}"] = np.round(series, 3).tolist()
            if binned:
                # Release of a whole group of each size: size times the release per cell, one row per world.
                sizes[arm] = {k: [(b[k]*(SIZES if k.startswith("q") else 1)).tolist() for b in binned] for k in ("q_C", "q_D", "C", "D")}
            print(arm, condition, flush=True)
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/002_worlds.csv", index=False, float_format="%.4f")
    print(worlds.groupby(["arm", "condition"])[["score", *KEYS]].mean().round(3).to_string())
    return {"worlds": {f"{arm}/{condition}": {k: group[k].round(4).tolist() for k in ("score", *KEYS)}
                       for (arm, condition), group in worlds.groupby(["arm", "condition"])},
            "course": dict(hours=list(range(0, 256, 4)), **course), "sizes": dict(size=SIZES.tolist(), **sizes)}


def medium():
    couplings(np.zeros((1, 2)))
    r = np.linspace(0, 5, 101)
    line = np.stack([np.zeros_like(r), r], axis=-1)
    smooth = {name: kernel(name, lattice=False)[0] for name in FIELD}
    return {"kernel": dict(r=r.tolist(), **{name: look(KERNELS[name][0], line).tolist() for name in FIELD},
                           mean={name: float(KERNELS[name][0].mean()) for name in FIELD},
                           continuum={name: look(smooth[name], line).tolist() for name in FIELD})}


def held_groups():
    """Held configurations: crowding and release in groups of N, pull on test cells, approach of group pairs."""
    held = {"N": list(HELD_N)}
    for n in HELD_N:
        for arm in ("neural", "symbolic"):
            sim, model = [], []
            for seed in HELD_SEEDS:
                run = load(arm, f"static_N{n}", seed)
                alive, pos = run["alive"][100], run["pos"][100].astype(float)
                group = np.arange(len(alive))//n
                full = alive & (np.bincount(group[alive], minlength=len(alive))[group] == n)
                sim.append([run["C"][HELD_HOURS][:, full].mean(), run["D"][HELD_HOURS][:, full].mean(),
                            run["efflux"][HELD_HOURS][:, full, 2].mean(), run["efflux"][HELD_HOURS][:, full, 3].mean(),
                            run["level_AB"][HELD_HOURS][:, full, 0].mean(), run["efflux"][HELD_HOURS][:, full, 0].mean()])
                if arm == "neural":
                    s = settle(pos[alive])
                    f = full[alive]
                    model.append([s["C"][f].mean(), s["D"][f].mean(), s["q"][0][f].mean(), s["q"][1][f].mean(),
                                  s["A"][f].mean(), RELEASE_A])
            for j, name in enumerate(("C", "D", "q_C", "q_D", "A", "q_A")):
                held.setdefault(f"{arm}_{name}", []).append(np.array(sim)[:, j].tolist())
                if model:
                    held.setdefault(f"model_{name}", []).append(float(np.mean(model, axis=0)[j]))

    sites = study.lattice(4)
    pull = {"N": list(PULL_N), "r": list(study.PULL_R)}
    mean = lambda rows: [None if np.isnan(v) else float(v) for v in
                         [np.nan if np.all(np.isnan(c)) else np.nanmean(c) for c in np.array(rows, float).T]]
    for n in PULL_N:
        condition = f"pull_N{n}"
        # neural: its velocity command averaged over the symmetries of the square (isopull), which removes the
        # drift along fixed axes that a lone test cell of the trained policy otherwise has. neural_native: as is.
        for arm in ("neural", "symbolic", "neural_native"):
            sim, model, bare, grads = [], [], [], []
            for seed in HELD_SEEDS:
                run = load(*{"neural": ("neural", "iso" + condition), "neural_native": ("neural", condition)}.get(arm, (arm, condition)), seed)
                alive, pos = run["alive"][100], run["pos"][100].astype(float)
                emits = study.releasing(condition) & alive
                unit = sites - pos[:4]
                unit -= SIDE*np.round(unit/SIDE)
                unit /= np.linalg.norm(unit, axis=1, keepdims=True)
                whole = np.array([emits[4 + k*n:4 + (k + 1)*n].sum() == n for k in range(4)])
                inward = (run["vel"][HELD_HOURS][:, :4]/study.HOLD*unit[None]).sum(-1).mean(0)
                sim.append(np.where(whole, inward, np.nan))
                grads.append(np.where(whole, ((run["grad_C"][HELD_HOURS][:, :4] + run["grad_D"][HELD_HOURS][:, :4])*unit[None]).sum(-1).mean(0), np.nan))
                if arm == "neural":
                    gated = settle(pos[alive], emits=emits[alive])
                    model.append(np.where(whole, (gated["vel"][:4]*unit).sum(-1), np.nan))
                    lone = settle(study.layout_np("pull_N1")[alive], emits=(study.releasing("pull_N1") & alive)[alive])["q"][:, 4]
                    fixed = settle(pos[alive], emits=emits[alive], fixed=lone)
                    bare.append(np.where(whole, (fixed["vel"][:4]*unit).sum(-1), np.nan))
            pull.setdefault(arm, []).append([[None if np.isnan(v) else float(v) for v in row] for row in sim])
            pull.setdefault(f"{arm}_gradient", []).append(mean(grads))
            if model:
                pull.setdefault("model", []).append(mean(model))
                pull.setdefault("model_fixed", []).append(mean(bare))

    pair = {"N": [n for n, _ in PAIRS], "d": [float(d) for _, d in PAIRS]}
    for n, d in PAIRS:
        condition = f"pair_N{n}_d{d}"
        sign = np.where((np.arange(4*n)//n) % 2 == 0, 1., -1.)
        for arm in ("neural", "symbolic"):
            sim, model = [], []
            for seed in HELD_SEEDS:
                run = load(arm, condition, seed)
                alive, pos = run["alive"][100], run["pos"][100].astype(float)
                sim.append(float((run["vel"][HELD_HOURS][:, :4*n, 1].mean(0)/study.HOLD*sign).mean()))
                if arm == "neural":
                    s = settle(pos[alive], emits=(study.releasing(condition) & alive)[alive])
                    model.append(float((s["vel"][:4*n, 1]*sign).mean()))
            pair.setdefault(arm, []).append(sim)
            if model:
                pair.setdefault("model", []).append(float(np.mean(model)))
    table = lambda block: {k: np.round(np.mean(np.array(v, float), axis=-1) if np.ndim(v) > 1 else v, 4) for k, v in block.items()}
    print("held", table(held))
    print("pull", {k: np.round(np.nanmean(np.array(v, float), axis=1) if np.ndim(v) == 3 else np.array(v, float), 3)
                   for k, v in pull.items()})
    print("pair", table(pair))
    return {"held": held, "pull": pull, "pair": pair}


SECTIONS = {"responses": responses, "tissues": tissues, "medium": medium, "held": held_groups}


def main(names):
    """Rebuild every section, or only those named on the command line (the others are kept from the file)."""
    path = HERE.parent/"data/002.json"
    data = json.loads(path.read_text()) if names and path.exists() else {}
    for name in names or SECTIONS:
        data.update(SECTIONS[name]())
    path.write_text(json.dumps(data, indent=1).replace("NaN", "null") + "\n")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
