# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of noisy migration and the measurements drawn on its page.

Level 1, the cell. Every hour a cell reads source evidence h = A + (10/64)|grad A| and the relay ligands B
and D. The symbolic rule sets B and D uptake from two saturating switches in h whose thresholds rise with D,
and steers up the gradients of D and B at a speed that saturates at small gradients.

Level 2, the medium. The emitter ligand A spreads 3.2 length units and is multiplied by fresh noise in every
grid cell every hour, so one reading of its gradient carries no direction. A cell deposits its release on
the four grid cells under it and then takes up from the same grid cells, at most what they hold. Its net
release is q (1 - rho(u)) - kappa(u) c: an uptake command u above about 0.02-0.1 recaptures the release
(rho = 1) and clears the 0.098 area units under the cell, a smaller command lets the release escape.

Level 3, the group. Thirty-two cells are held as a close-packed disc (spacing one cell diameter) that moves
as one body. Each cell follows the symbolic chemistry on the simulation grid. The disc moves at the mean
commanded velocity times a transmission T = (edge fraction)/2, which follows from the simulator's contact
rule (a cell's velocity toward an overlapping neighbor is cancelled). The model has one degree of freedom,
the position of the disc.

Nothing here is fitted to the trained policy. Run after pages/tools/sim.py has written the replays (see
measure.py): writes pages/data/109.json and pages/data/109_worlds.csv.

    python pages/analysis/model_noisy_migration.py          # everything (about 15 minutes)
    python pages/analysis/model_noisy_migration.py axis     # only the block "axis" of 109.json (steering along each arena axis)

The block "axis" reads the probe and the replays made with pages/analysis/align_noisy_migration.py in RAW/axis.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.fft import dctn, idctn
from scipy.special import expit, k0, ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "refinements"))
from sim import REPLAYS
import noisy_migration as policy
RAW = REPLAYS / "109"
B_SWITCH, D_SWITCH = np.array(policy.B_SWITCH), np.array(policy.D_SWITCH)

# Task configuration of the trained run.
SIDE, GRID, CELLS, RADIUS, VMAX, NEAR = 10., 64, 32, .25, .15, 2.
H = SIDE/GRID
VOXEL = H*H
FIELD = {"A": (.2, .02), "B": (.02, .02), "D": (.2, .02)}      # diffusion (length^2/h), decay (1/h)
EMITTER = dict(production=1., decay=.02, release=1.)
NOISE, SPECKLE = 1., 1.                    # sd of the hourly and of the fixed multiplicative noise on A
SEEDS = range(67201, 67213)
UPTAKE_SCALES = (0., .003, .01, .03, .1, .3, 1., 3., 10., 30.)
READING_SCALES = (0., .1, .25, .5, 1., 2., 4., 8.)


# Level 1: the symbolic rule -----------------------------------------------------------------------

def switch(h, b, d, p):
    basal, b_gain, half, d_gain, exponent = p[:5]
    stimulus = (h + basal + b_gain*b)**exponent
    return stimulus/(stimulus + (half + d_gain*d)**exponent)


def centers(h, b, d):
    """Centers (logit scale) of the B and D uptake commands, and the two switches."""
    fb, fd = switch(h, b, d, B_SWITCH), switch(h, b, d, D_SWITCH)
    eta_b = B_SWITCH[5] - B_SWITCH[6]*fb - B_SWITCH[7]*b/(1 + b)
    eta_d = D_SWITCH[5] - D_SWITCH[6]*fd - D_SWITCH[7]*b/(1 + b)
    return eta_b, eta_d, fb, fd


def closed(h, b, d, level=.06):
    """Probability that the B and the D uptake command fall below `level`."""
    eta_b, eta_d, *_ = centers(h, b, d)
    cut = np.log(level/(1 - level))
    return ndtr((cut - eta_b)/B_SWITCH[8]), ndtr((cut - eta_d)/D_SWITCH[8])


def storage(fb, fd, b, d):
    """Synthesis, store decay and release rates of B and D (per hour)."""
    cues = {"F_B": fb, "F_D": fd, "B": b/(1 + b), "D": d/(1 + d)}
    out = {}
    for kind in ("synthesis", "decay", "release"):
        for ligand in "BD":
            c = policy.STORAGE[f"{ligand}_{kind}"]
            out[ligand, kind] = c["baseline"] + sum(g*cues[k] for k, g in c.items() if k != "baseline")
    return out


def steady_release(h, b, d):
    """Release per hour of a store at steady state, q = p r/(delta + r), for B and D."""
    _, _, fb, fd = centers(h, b, d)
    s = storage(fb, fd, b, d)
    return tuple(s[x, "synthesis"]*s[x, "release"]/(s[x, "decay"] + s[x, "release"]) for x in "BD")


def motor(grad_b, grad_d):
    """Commanded velocity (same axes as the gradients), without the contact term."""
    def respond(g, half):
        return g/(half + np.linalg.norm(g, axis=-1, keepdims=True))
    drive = VMAX*(respond(grad_d, .025) + .65*respond(grad_b, .10))
    return drive/np.maximum(1., np.linalg.norm(drive, axis=-1, keepdims=True)/VMAX)


def store_step(store, production, loss, release):
    """Exact hourly update of ds/dt = p - (loss + release) s, and the amount released in the hour."""
    k = np.maximum(loss + release, .01)
    decay = np.exp(-k)
    steady = production/k
    phi1 = (1 - decay)/k
    return store*decay + steady*(1 - decay), release*(store*phi1 + steady*(1 - phi1))


# Level 2: the medium ------------------------------------------------------------------------------

THETA = np.pi*np.arange(GRID)/GRID
LAPLACE = (4 - 2*np.cos(THETA[:, None]) - 2*np.cos(THETA[None, :]))/VOXEL
STEP = {k: np.exp(-(d*LAPLACE + mu)) for k, (d, mu) in FIELD.items()}


def transport(field, ligand):
    """One hour of diffusion and decay on the walled grid (the simulator's exact step)."""
    return np.maximum(idctn(dctn(field, type=2, norm="ortho")*STEP[ligand], type=2, norm="ortho"), 0.)


def stencil(pos):
    """Grid indices and bilinear weights of the four grid cells under each position (y, x)."""
    g = np.clip(pos/H - .5, 0, GRID - 1)
    low = np.minimum(np.floor(g).astype(int), GRID - 2)
    f = g - low
    iy = np.stack([low[:, 0], low[:, 0], low[:, 0] + 1, low[:, 0] + 1], axis=1)
    ix = np.stack([low[:, 1], low[:, 1] + 1, low[:, 1], low[:, 1] + 1], axis=1)
    w = np.stack([(1 - f[:, 0])*(1 - f[:, 1]), (1 - f[:, 0])*f[:, 1], f[:, 0]*(1 - f[:, 1]), f[:, 0]*f[:, 1]], axis=1)
    return iy, ix, w


def sense(field, marks):
    """Level and gradient (y, x) of a field at the cells, as the simulator reads them."""
    iy, ix, w = marks
    padded = np.pad(field, 1, mode="edge")
    gy = (padded[2:, 1:-1] - padded[:-2, 1:-1])/(2*H)
    gx = (padded[1:-1, 2:] - padded[1:-1, :-2])/(2*H)
    read = lambda f: np.sum(w*f[iy, ix], axis=1)
    return read(field), np.column_stack([read(gy), read(gx)])


def exchange(field, marks, released, uptake):
    """Deposit each cell's release, then take up u x local level, capped by what each grid cell holds.

    Returns the new field and the amount each cell removed."""
    iy, ix, w = marks
    mass = field*VOXEL
    np.add.at(mass, (iy, ix), w*released[:, None])
    local = np.sum(w*mass[iy, ix], axis=1)/VOXEL
    requested = uptake*local
    demand = np.zeros_like(mass)
    np.add.at(demand, (iy, ix), w*requested[:, None])
    success = np.minimum(1., mass/np.maximum(demand, 1e-20))
    removed = requested*np.sum(w*success[iy, ix], axis=1)
    return np.maximum(mass - demand, 0.)/VOXEL, removed


def recapture(u, ambient=0., released=.27, samples=4000, seed=7):
    """What one isolated cell at uptake command u does in an hour, averaged over positions on the grid.

    rho: share of its own fresh release that it takes back. kappa: area of ambient field that it clears."""
    f = np.random.default_rng(seed).random((samples, 2))
    w = np.stack([(1 - f[:, 0])*(1 - f[:, 1]), (1 - f[:, 0])*f[:, 1], f[:, 0]*(1 - f[:, 1]), f[:, 0]*f[:, 1]], axis=1)
    u = np.asarray(u, float)[..., None, None]
    own, around = released*w, ambient*VOXEL*np.ones_like(w)
    local = ((own + around)*w).sum(axis=-1, keepdims=True)/VOXEL
    fraction = np.minimum(1., u*w*local/np.maximum(own + around, 1e-20))
    rho = (fraction*own).sum(axis=-1).mean(axis=-1)/released
    kappa = (fraction*VOXEL).sum(axis=-1).mean(axis=-1)
    return rho, kappa


def speckle(rng):
    """The fixed multiplicative pattern on A: smoothed white noise of unit sd, clipped at zero, mean one."""
    kernel = np.exp(-.5*(np.arange(-2, 3)/(4/6))**2)
    kernel /= kernel.sum()
    white = rng.standard_normal((GRID, GRID))
    for axis in (0, 1):
        white = sum(k*np.roll(white, i - 2, axis=axis) for i, k in enumerate(kernel))
    white = (white - white.mean())/white.std()
    factor = np.maximum(1 + SPECKLE*white, 1e-6)
    return factor/factor.mean()


def hourly_noise(rng):
    return np.maximum(1 + NOISE*rng.standard_normal((GRID, GRID)), 0.)/1.0833155


# Level 3: the group -------------------------------------------------------------------------------

def lattice(n=CELLS, spacing=2*RADIUS):
    """Close-packed disc of n cells one diameter apart, centered on its centroid, and its edge cells."""
    i, j = np.meshgrid(np.arange(-6, 7), np.arange(-6, 7))
    points = np.column_stack([(j*np.sqrt(3)/2).ravel(), (i + j/2).ravel()])*spacing
    points = points[np.argsort(np.linalg.norm(points, axis=1), kind="stable")[:n]]
    d = np.linalg.norm(points[:, None] - points[None], axis=-1)
    neighbors = ((d > 0) & (d < 1.01*spacing)).sum(axis=1)
    return points - points.mean(axis=0), neighbors < 6


OFFSETS, EDGE = lattice()
TRANSMISSION = EDGE.mean()/2


def simulate(hours=256, seed=0, uptake=1., reading=1., emitter=None, relocate=False, blind=False,
             hold_d=None, noise=True, transmission=TRANSMISSION, a_uptake=.45, steer=motor):
    """The disc of cells following the symbolic chemistry on the grid.

    uptake multiplies the B and D uptake commands (cap 1). reading multiplies the emitter reading.
    relocate gives each cell the uptake commands of the next cell. blind hides the emitter from uptake.
    hold_d fixes the D level that the uptake switches read. a_uptake is the uptake command for A.
    Returns hourly per-cell records under the names that pages/analysis/study_noisy_migration.py writes for a replay.
    """
    rng = np.random.default_rng(seed)
    if emitter is None:                       # the task places the emitter 3.5 to 4 from the middle
        angle, radius = rng.uniform(0, 2*np.pi), np.sqrt(rng.uniform(3.5**2, 4.**2))
        emitter = 5 + radius*np.array([np.sin(angle), np.cos(angle)])
    emitter = np.asarray(emitter, float)
    spin = rng.uniform(0, 2*np.pi)
    turn = np.array([[np.cos(spin), -np.sin(spin)], [np.sin(spin), np.cos(spin)]])
    offsets = OFFSETS @ turn.T
    center = np.array([5., 5.])
    fields = {k: np.zeros((GRID, GRID)) for k in "ABD"}
    pattern = speckle(rng) if noise else np.ones((GRID, GRID))
    stores = np.zeros((CELLS, 2))
    emitter_store = 0.
    emitter_mark = stencil(emitter[None])
    record = {k: [] for k in ("pos", "moved", "obs", "act", "released", "removed")}
    for _ in range(hours):
        pos = np.clip(center + offsets, RADIUS, SIDE - RADIUS)
        marks = stencil(pos)
        a, grad_a = sense(fields["A"]*pattern, marks)
        b, grad_b = sense(fields["B"], marks)
        d, grad_d = sense(fields["D"], marks)
        h = reading*(a + H*np.linalg.norm(grad_a, axis=1))
        eta_b, eta_d, _, _ = centers(np.zeros_like(h) if blind else h, b, d if hold_d is None else np.full_like(d, hold_d))
        _, _, fb, fd = centers(h, b, d)
        u = expit(np.column_stack([eta_b, eta_d]) + rng.standard_normal((CELLS, 2))*np.array([B_SWITCH[8], D_SWITCH[8]]))
        u = np.clip(u*uptake, 0., 1.)
        if relocate:
            u = np.roll(u, 1, axis=0)
        rates = storage(fb, fd, b, d)
        velocity = steer(grad_b, grad_d)
        # Move, then release and take up at the new position, as the simulator does.
        center = center + transmission*velocity.mean(axis=0)
        moved = np.clip(center + offsets, RADIUS, SIDE - RADIUS)
        marks = stencil(moved)
        released, removed = np.zeros((CELLS, 2)), np.zeros((CELLS, 2))
        for k, ligand in enumerate("BD"):
            stores[:, k], released[:, k] = store_step(stores[:, k], rates[ligand, "synthesis"], rates[ligand, "decay"],
                                                      rates[ligand, "release"])
            fields[ligand], removed[:, k] = exchange(fields[ligand], marks, released[:, k], u[:, k])
        emitter_store, out = store_step(emitter_store, EMITTER["production"], EMITTER["decay"], EMITTER["release"])
        np.add.at(fields["A"], (emitter_mark[0], emitter_mark[1]), emitter_mark[2]*out/VOXEL)
        fields["A"], _ = exchange(fields["A"], marks, np.zeros(CELLS), np.full(CELLS, a_uptake))
        for ligand in "ABD":
            fields[ligand] = transport(fields[ligand], ligand)
        if noise:
            fields["A"] = fields["A"]*hourly_noise(rng)
        obs, act = np.zeros((CELLS, 18)), np.zeros((CELLS, 19))
        obs[:, 6], obs[:, 7:9] = a, grad_a[:, ::-1]
        obs[:, 9], obs[:, 10:12] = b, grad_b[:, ::-1]
        obs[:, 15], obs[:, 16:18] = d, grad_d[:, ::-1]
        act[:, 14], act[:, 16], act[:, 17:19] = u[:, 0], u[:, 1], velocity
        for k, v in (("pos", pos), ("moved", moved), ("obs", obs), ("act", act), ("released", released), ("removed", removed)):
            record[k].append(v)
    out = {k: np.array(v) for k, v in record.items()}
    out["emitter"] = np.tile(emitter, (hours, 1))
    out["fields"] = fields
    return out


# Measurements shared by the replays and the model ----------------------------------------------------

MIGRATION = slice(16, 96)                # hours in which the group travels
LATE = slice(128, 256)                   # hours scored for near-source occupancy


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in ("pos", "moved", "emitter", "obs", "act", "released", "removed", "score") if k in z.files}


def summarize(run):
    """Group-level measurements of one world (a replay or a model run)."""
    pos, emitter, obs, act = run["pos"], run["emitter"], run["obs"], run["act"]
    to_source = emitter[:, None] - pos
    distance = np.linalg.norm(to_source, axis=2)
    unit = to_source/np.maximum(distance, 1e-9)[..., None]
    w = MIGRATION
    net = (run["released"] - run["removed"])[w]
    rank = np.argsort(np.argsort(distance[w], axis=1), axis=1)
    front, rear = rank < 11, rank >= 21
    gap = float((distance[w]*rear).sum()/rear.sum() - (distance[w]*front).sum()/front.sum())
    h = obs[..., 6] + H*np.linalg.norm(obs[..., 7:9], axis=2)
    heading = emitter[w] - pos[w].mean(axis=1)                 # from the middle of the group to the source
    heading /= np.linalg.norm(heading, axis=1, keepdims=True)
    grad = {k: obs[..., [c + 1, c]] for k, c in (("A", 7), ("B", 10), ("D", 16))}
    out = dict(late=float((distance[LATE] < NEAR).mean()),
               near=(distance < NEAR).mean(axis=1), distance=np.median(distance, axis=1), gap=gap,
               closed_B=float((act[w][..., 14] < .06).mean()), closed_D=float((act[w][..., 16] < .06).mean()),
               h=float(h[w].mean()), h_front=float(h[w][front].mean()), h_rear=float(h[w][rear].mean()),
               level_B=float(obs[w][..., 9].mean()), level_D=float(obs[w][..., 15].mean()),
               released_B=float(run["released"][w][..., 0].mean()), released_D=float(run["released"][w][..., 1].mean()),
               command=float((np.clip(act[w][..., 17:19], -VMAX, VMAX).mean(axis=1)*heading).sum(-1).mean()),
               step=float(((run["moved"] - pos)[w].mean(axis=1)*heading).sum(-1).mean()),
               radius=float(1.5*np.linalg.norm(pos[w] - pos[w].mean(axis=1, keepdims=True), axis=2).mean()))
    for k, ligand in enumerate("BD"):
        out[f"net_{ligand}_front"] = float(net[..., k][front].mean())
        out[f"net_{ligand}_rear"] = float(net[..., k][rear].mean())
        out[f"net_{ligand}"] = float(net[..., k].mean())
    far = distance[w] > NEAR
    for ligand, g in grad.items():
        size = np.linalg.norm(g[w], axis=-1)
        toward = (g[w]*unit[w]).sum(-1)
        ok = far & (size > 1e-6)
        out[f"cosine_{ligand}"] = float((toward[ok]/size[ok]).mean()) if ok.any() else np.nan
        out[f"slope_{ligand}"] = float((g[w].mean(axis=1)*heading).sum(-1).mean())      # group mean, along the heading
        out[f"steepness_{ligand}"] = float(size.mean())
    # Overlapping neighbors and the share of the commanded velocity that moves the group.
    sep = np.linalg.norm(pos[w][:, :, None] - pos[w][:, None], axis=-1)
    out["overlaps"] = float(((sep < 2*RADIUS).sum(-1) - 1).mean())
    out["transmission"] = out["step"]/out["command"] if out["command"] else np.nan
    # Levels of D and B along the line to the source, relative to the middle of the group.
    hours = slice(32, 96)
    middle = np.median(distance[hours], axis=1, keepdims=True)
    along = middle - distance[hours]                       # positive toward the source
    edges = np.linspace(-2.25, 2.25, 10)
    index = np.digitize(along, edges) - 1
    travelling = np.broadcast_to(middle > NEAR, along.shape)
    for ligand, column in (("B", 9), ("D", 15)):
        level = obs[hours][..., column]
        out[f"profile_{ligand}"] = [float(level[(index == i) & travelling].mean()) if ((index == i) & travelling).sum() > 20
                                    else np.nan for i in range(len(edges) - 1)]
    out["profile_x"] = (.5*(edges[1:] + edges[:-1])).tolist()
    return out


def graded(grad_b, grad_d):
    """Steering with the neural policy's open-loop response to D and B gradients (calibrated on the probe)."""
    def respond(g, half):
        return g/(half + np.linalg.norm(g, axis=-1, keepdims=True))
    drive = VMAX*(respond(grad_d, GRADED["half_D"]) + GRADED["weight_B"]*respond(grad_b, GRADED["half_B"]))
    return drive/np.maximum(1., np.linalg.norm(drive, axis=-1, keepdims=True)/VMAX)


GRADED = dict(half_D=.556, weight_B=.3, half_B=1.)


def fit_graded(probe):
    """Saturating fit v = VMAX w g/(k + |g|) to the neural policy's mean velocity along an imposed gradient."""
    from scipy.optimize import curve_fit
    g = probe["g_grid"]
    out = {}
    for ligand in "DB":
        v = probe[f"neural_grad{ligand}"][:, 1]
        odd = .5*(v - v[::-1])                       # the part that reverses with the gradient
        (w, k), _ = curve_fit(lambda x, w, k: VMAX*w*x/(k + np.abs(x)), g, odd, p0=(1., .3), bounds=([0, 1e-3], [5, 10]))
        out[ligand] = (float(w), float(k))
    return dict(half_D=out["D"][1], weight_D=out["D"][0], weight_B=out["B"][0], half_B=out["B"][1])


def axis():
    """Steering along each arena axis, measured on both policies (study file pages/analysis/align_noisy_migration.py).

    Responses: mean velocity along x against a D gradient imposed along x, and along y against one imposed
    along y (the part that reverses with the gradient). Cuts: cells near the source with one input hidden."""
    raw = RAW/"axis"
    probe = np.load(raw/"probe.npz")
    odd = lambda v: .5*(v - v[::-1])
    out = dict(g_grid=probe["g_grid"].tolist(), worlds={})
    for arm in ("neural", "symbolic"):
        out[f"{arm}_x"] = odd(probe[f"{arm}_velocity_by_gradDx"][:, 1]).tolist()
        out[f"{arm}_y"] = odd(probe[f"{arm}_velocity_by_gradDy"][:, 0]).tolist()
        out[f"{arm}_B_x"] = odd(probe[f"{arm}_velocity_by_gradBx"][:, 1]).tolist()
        out[f"{arm}_contact"] = [float(odd(probe[f"{arm}_velocity_by_contact{a}"][:, i])[0]) for a, i in (("x", 1), ("y", 0))]
        out[f"{arm}_closed_D_by_gradDy"] = probe[f"{arm}_closed_by_gradDy"][:, 1].tolist()
        out[f"{arm}_closed_D_by_gradDx"] = probe[f"{arm}_closed_by_gradDx"][:, 1].tolist()
        out[f"{arm}_undirected_velocity"] = probe[f"{arm}_undirected_velocity"].tolist()      # (alone, touching) x (y, x)
        for condition in ("no_grad_Dx", "no_grad_Dy", "no_contact_sum", "no_contact_dir", "uptake_no_Dy", "chem_no_y"):
            if (raw/f"{arm}-{condition}-{SEEDS[0]}.npz").exists():
                late = []
                for seed in SEEDS:
                    with np.load(raw/f"{arm}-{condition}-{seed}.npz") as z:
                        late.append(float((np.linalg.norm(z["emitter"][:, None] - z["pos"], axis=2)[LATE] < NEAR).mean()))
                out["worlds"][f"{arm}/{condition}"] = np.round(late, 4).tolist()
    # Neural cells that end away from the source in unchanged worlds.
    end, never, above = [], [], []
    for seed in SEEDS:
        run = load("neural", "native", seed)
        offset = run["pos"] - run["emitter"][:, None]
        distance = np.linalg.norm(offset, axis=2)
        far = distance[-1] > NEAR
        end.append(far.mean())
        never.extend(distance[:, far].min(axis=0) > 1.5)
        above.extend(offset[-1][far][:, 0] > 0)
    out["stragglers"] = dict(share=float(np.mean(end)), never_arrived=float(np.mean(never)), toward_plus_y=float(np.mean(above)))
    return out


def main():
    data = {}
    probe = np.load(RAW/"probe.npz")
    shut = lambda u: (u < .06).mean(axis=tuple(range(1, u.ndim - 1)))        # (grid, ligand)
    data["dose"] = {f"{name}_grid": probe[f"{name}_grid"].tolist() for name in "hdbg"}
    for arm in ("neural", "symbolic"):
        for name in ("h", "h_lowD", "h_highD", "D", "B"):
            frac = shut(probe[f"{arm}_{name}_uptake"])
            data["dose"][f"{arm}_closed_B_by_{name}"] = frac[:, 0].tolist()
            data["dose"][f"{arm}_closed_D_by_{name}"] = frac[:, 1].tolist()
            data["dose"][f"{arm}_release_by_{name}"] = {}
            mean = probe[f"{arm}_{name}_mean"]
            for k, ligand in ((0, "B"), (2, "D")):       # steady release p r/(delta + r) from the mean rates
                data["dose"][f"{arm}_release_by_{name}"][ligand] = (
                    mean[:, 4 + k]*mean[:, 10 + k]/(mean[:, 7 + k] + mean[:, 10 + k])).tolist()
        for ligand in "DB":
            v = probe[f"{arm}_grad{ligand}"][:, 1]
            data["dose"][f"{arm}_velocity_by_grad{ligand}"] = (.5*(v - v[::-1])).tolist()
    data["dose"]["variation_share"] = float(probe["variation_share"])
    natural = probe["natural_obs"]
    data["dose"]["natural"] = dict(B=np.percentile(natural[:, 9], [5, 50, 95]).tolist(),
                                   D=np.percentile(natural[:, 15], [5, 50, 95]).tolist(),
                                   h=np.percentile(natural[:, 6] + H*np.linalg.norm(natural[:, 7:9], axis=1), [5, 50, 95]).tolist())
    GRADED.update(fit_graded(probe))
    data["graded_motor"] = dict(GRADED)

    # Replays of the neural and symbolic policies -------------------------------------------------
    conditions = ["native", "relocate", "blind_uptake", "low_D_uptake", "high_D_uptake", "no_B_uptake", "no_grad_D",
                  "no_grad_B", "no_grad", "no_A_uptake",
                  *(f"uptake_x{s:g}" for s in UPTAKE_SCALES if s != 1), *(f"source_x{s:g}" for s in READING_SCALES if s != 1)]
    scalars = ("late", "score", "closed_B", "closed_D", "h", "h_front", "h_rear", "level_B", "level_D", "released_B",
               "released_D", "net_B", "net_D", "net_B_front", "net_B_rear", "net_D_front", "net_D_rear", "gap",
               "cosine_A", "cosine_B", "cosine_D", "slope_B", "slope_D", "steepness_B", "steepness_D", "command", "step",
               "radius", "overlaps", "transmission")
    rows, series, profiles, emitters = [], {}, {}, {}
    for arm in ("neural", "symbolic"):
        for condition in conditions:
            for seed in SEEDS:
                run = load(arm, condition, seed)
                s = summarize(run)
                s["score"] = float(run["score"])
                rows.append(dict(arm=arm, condition=condition, seed=seed, **{k: s[k] for k in scalars}))
                if condition == "native":
                    series.setdefault(arm, []).append((s["near"], s["distance"]))
                    profiles.setdefault(arm, []).append((s["profile_B"], s["profile_D"]))
                    emitters[seed] = run["emitter"][0]
    # The reduced model in the same worlds (each world's emitter position), with its own noise.
    def model(condition, **kwargs):
        out = []
        for seed in SEEDS:
            s = summarize(simulate(seed=seed, emitter=emitters[seed], **kwargs))
            s["score"] = np.nan
            rows.append(dict(arm="model", condition=condition, seed=seed, **{k: s[k] for k in scalars}))
            out.append(s)
        return out

    native = model("native")
    series["model"] = [(s["near"], s["distance"]) for s in native]
    profiles["model"] = [(s["profile_B"], s["profile_D"]) for s in native]
    for condition, kwargs in (("relocate", dict(relocate=True)), ("blind_uptake", dict(blind=True)),
                              ("low_D_uptake", dict(hold_d=.15)), ("high_D_uptake", dict(hold_d=1.9)),
                              ("no_A_uptake", dict(a_uptake=0.)), ("no_noise", dict(noise=False))):
        model(condition, **kwargs)
    fine_u = [0., .003, .01, .02, .03, .05, .07, .1, .15, .2, .3, .5, 1., 2., 3., 5., 10., 20., 30.]
    fine_r = [0., .05, .1, .15, .2, .25, .35, .5, .7, 1., 1.5, 2., 3., 4., 6., 8.]
    for s in fine_u:
        if s != 1:
            model(f"uptake_x{s:g}", uptake=s)
    for s in fine_r:
        if s != 1:
            model(f"source_x{s:g}", reading=s)
    worlds = pd.DataFrame(rows)
    # The same model with the neural policy's graded steering and the looser packing of the neural group.
    loose = float(worlds.query("arm == 'neural' and condition == 'native'").transmission.mean())
    data["graded_motor"]["transmission"] = loose
    graded_scan = []
    for s in fine_u:
        late = [summarize(simulate(seed=seed, emitter=emitters[seed], uptake=s, steer=graded, transmission=loose))["late"]
                for seed in SEEDS]
        graded_scan.append(float(np.mean(late)))
    worlds.to_csv(HERE.parent/"data/109_worlds.csv", index=False, float_format="%.4g")
    grouped = worlds.groupby(["arm", "condition"])
    drawn = ("late", "h_front", "h_rear", "net_B_front", "net_B_rear", "net_D_front", "net_D_rear", "cosine_A", "cosine_B",
             "cosine_D")                                   # the page reads these. The CSV holds every measurement
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].round(4).tolist() for k in drawn} for (arm, condition), group in grouped}
    mean = grouped[list(scalars)].mean()
    data["scan"] = dict(
        uptake=fine_u, reading=fine_r,
        model_uptake=[float(mean.loc[("model", "native" if s == 1 else f"uptake_x{s:g}"), "late"]) for s in fine_u],
        model_reading=[float(mean.loc[("model", "native" if s == 1 else f"source_x{s:g}"), "late"]) for s in fine_r],
        graded_uptake=graded_scan, tested_uptake=list(UPTAKE_SCALES), tested_reading=list(READING_SCALES))
    data["time"] = {arm: dict(near=np.mean([a for a, _ in v], axis=0).round(4).tolist(),
                              distance=np.array([b for _, b in v])[:, ::2].round(3).tolist()) for arm, v in series.items()}
    data["time"]["hours"] = list(range(0, 256, 2))
    data["profile"] = {"x": native[0]["profile_x"],
                       **{arm: dict(B=np.nanmean([a for a, _ in v], axis=0).tolist(), D=np.nanmean([b for _, b in v], axis=0).tolist(),
                                    D_worlds=np.array([b for _, b in v]).tolist())
                          for arm, v in profiles.items()}}

    # The medium: what an uptake command does to a cell's own release and to the field around it.
    u = np.geomspace(.001, 1, 61)
    rho, kappa = recapture(u, ambient=.6)
    rho0, kappa0 = recapture(u, ambient=0.)
    data["medium"] = dict(u=u.tolist(), rho=rho.tolist(), kappa=kappa.tolist(), rho_empty=rho0.tolist(),
                          cleared_area=4*VOXEL, threshold=[VOXEL, 4*VOXEL], emitter_release=EMITTER["release"]/1.02,
                          free_level={str(r): float(EMITTER["release"]/1.02/(2*np.pi*FIELD["A"][0])
                                                    * k0(r/np.sqrt(FIELD["A"][0]/FIELD["A"][1]))) for r in (1., 2., 3.75)})

    # Numbers quoted in the mathematical section.
    slope = {}
    for arm in ("model", "symbolic", "neural"):
        r = mean.loc[(arm, "native")]
        change = (r.net_D_front - r.net_D_rear)/r.gap              # net release per cell per unit length
        slope[arm] = dict(change=float(change), dipole=float(CELLS*change/(8*np.pi*FIELD["D"][0])),
                          measured=float(r.slope_D), mean_net=float(r.net_D),
                          inward_edge=float(CELLS*r.net_D/(2*np.pi*r.radius*FIELD["D"][0])))
    half = lambda v: float(np.argmax(np.mean([a for a, _ in v], axis=0) >= .5))
    speed = lambda v: float(-np.polyfit(np.arange(32, 97), np.mean([b for _, b in v], axis=0)[32:97], 1)[0])
    data["model"] = dict(edge_fraction=float(EDGE.mean()), transmission=float(TRANSMISSION),
                         radius=float(1.5*np.linalg.norm(OFFSETS, axis=1).mean()), slope=slope,
                         half_time={arm: half(v) for arm, v in series.items()},
                         speed={arm: speed(v) for arm, v in series.items()})

    # The trained policy with ligand tagged by the cell that released it (tags_noisy_migration.py).
    data["tags"] = {}
    for c in ("native", "others_all", "self_all"):
        with np.load(RAW/f"tags/{c}.npz") as z:
            data["tags"][c] = z["near"][:, 128:].mean(axis=1).tolist()
    data["axis"] = axis()
    (HERE.parent/"data/109.json").write_text(json.dumps(data, indent=1) + "\n")

    pd.set_option("display.width", 250)
    show = ["late", "closed_B", "closed_D", "level_D", "net_D_front", "net_D_rear", "net_B_front", "net_B_rear",
            "cosine_A", "cosine_B", "cosine_D", "slope_D", "command", "step", "radius", "overlaps", "transmission"]
    print(mean.loc[[(a, c) for a in ("neural", "symbolic", "model") for c in
                    ("native", "relocate", "blind_uptake", "low_D_uptake", "high_D_uptake", "no_A_uptake")], show].round(3))
    print(mean.loc[[(a, c) for a in ("neural", "symbolic") for c in ("no_B_uptake", "no_grad_D", "no_grad_B", "no_grad")], show].round(3))
    for name, scales, key in (("uptake", UPTAKE_SCALES, "uptake_x"), ("reading", READING_SCALES, "source_x")):
        for s in scales:
            c = "native" if s == 1 else f"{key}{s:g}"
            print(name, s, {a: round(float(mean.loc[(a, c), "late"]), 3) for a in ("model", "symbolic", "neural")})
    print("graded", dict(zip(fine_u, np.round(graded_scan, 2))), data["graded_motor"])
    print("model", data["model"])
    print("medium", {k: v for k, v in data["medium"].items() if k not in ("u", "rho", "kappa", "rho_empty")})
    print("tags", {k: np.mean(v).round(3) for k, v in data["tags"].items()})


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["axis"]:
        path = HERE.parent/"data/109.json"
        data = json.loads(path.read_text())
        data["axis"] = axis()
        path.write_text(json.dumps(data, indent=1) + "\n")
        print({k: (np.round(np.mean(v), 3) if k == "worlds" else v) for k, v in data["axis"].items() if k in ("stragglers", "neural_contact")},
              {k: round(float(np.mean(v)), 3) for k, v in data["axis"]["worlds"].items()})
    else:
        main()
