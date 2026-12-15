# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of partner sorting and the measurements drawn on its page.

Level 1, the cell. The symbolic rule (refinements/aligned_partner_sorting.py): each cell releases its own attractant
(cyan cells C, mauve cells D) and the shared short-range ligand A at constant rates, and commands the velocity

    v = (5/24) tanh{ G(S, L) [grad L - a grad A - b (dD/dx) x] + h },     G(S, L) = k/(1 + S/S0 + L/L0),

with L the own attractant, S the sensed surface contact and h a fixed type-specific heading. k = 4.6,
S0 = 0.64, L0 = 2.4 (cyan) and 8 (mauve), a = 0.11 and 0.05, b = 0.95 for cyan cells and 0 for mauve cells.

Level 2, the medium. Cells move slowly compared with the relaxation of C and A (5 h), so each field is
replaced by its steady state around the present cell positions. The level and gradient a cell senses are
then sums over cells of pair kernels G(r) and Gamma(r), computed once from deposition, hourly transport
and sensing on the simulation grid. Contact is the sum over neighbors of 1.25 (1 - d/0.917).

Level 3, the tissue. Thirty-two particles on the periodic sheet follow the rule with these kernels and the
simulator's contact mechanics (overlap repulsion 0.3 per unit overlap per hour, and no active motion into
an overlapping neighbor). This gives the time course of the like-pair distance, the spacing of like
neighbors as a function of sensed contact, the merger of groups and the stand-off between the two types.
In a packed group the mean overlap of nearest neighbors is proportional to the mean commanded speed,
a = 2r - tau w, because the contact rule is homogeneous of degree one in commands and overlaps. A cyan
group stops where the D gradient of the mauve group balances its heading, G b |dD/dx| = |h_x|.

Nothing here is fitted to either tissue. Run after pages/tools/sim.py has written the replays and the
probe (see the page docstring): writes pages/data/003.json and pages/data/003_worlds.csv.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import k0, k1
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
FIGURE = HERE.parents[1]
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/003/aligned"
SEEDS = range(67201, 67225)
SHEET, GRID = 10., 64
VOXEL = SHEET/GRID
FIELD = {"A": (.02, .2), "C": (.2, .2), "D": (.2, .02)}          # diffusion (length^2/h), decay (1/h)
REACH, RADIUS, K_REP, V_MAX = .5 + .41666667, .25, .3, 5/24      # contact reach, cell radius, repulsion, speed cap
Q_OWN, Q_SHORT = .8*1./1., .5*.25/.7                             # steady release r p/(delta + r), per hour
SURFACE = 1/.8                                                   # surface ligand a cell holds, production/turnover
GAIN, CONTACT_HALF = 4.6, .64                                    # k and S0 of the steering gain
LEVEL_HALF = np.array([2.4, 8.])                                 # L0 for cyan (type A) and mauve (type B)
AVOID_A = np.array([.11, .05])
AVOID_D = .95                                                    # cyan cells, horizontal D gradient only
HEADING = np.array([[-.33, -.67], [-.36, .28]])                  # (y, x) for cyan and mauve
SCALES = (0., .25, .5, 1., 2., 4.)
RADII = np.r_[0., np.linspace(.02, 1.5, 75), np.linspace(1.55, 7.2, 114)]
CONDITIONS = ("native", "contact_x1", "contact_x0", "contact_x0.25", "contact_x0.5", "contact_x2", "contact_x4",
              "hide_A", "hide_A_at_cyan", "hide_A_at_mauve", "hide_pref", "hide_D_at_cyan", "hide_Dx_at_cyan",
              "hide_Dy_at_cyan", "hide_C_at_mauve", "level_x0", "no_heading")


# The medium -----------------------------------------------------------------------------------

def stencil(points):
    """Bilinear weights of points (y, x) on the four grid cells under each (deposition and sensing)."""
    g = points/VOXEL - .5
    low = np.floor(g).astype(int)
    f = g - low
    for dy in (0, 1):
        for dx in (0, 1):
            yield ((low[..., 0] + dy) % GRID, (low[..., 1] + dx) % GRID,
                   (f[..., 0] if dy else 1 - f[..., 0])*(f[..., 1] if dx else 1 - f[..., 1]))


def kernel(ligand, radii, samples=600, seed=0):
    """Steady level and inward gradient sensed at distance r from a cell at rest that releases one unit per
    hour: the sum over past hours of deposition, transport on the periodic grid and sensing. Also the level
    the cell senses from its own release."""
    diffusion, decay = FIELD[ligand]
    theta = 2*np.pi*np.fft.fftfreq(GRID)
    factor = np.exp(-(diffusion/VOXEL**2*(4 - 2*np.cos(theta[:, None]) - 2*np.cos(theta[None, :])) + decay))
    steady = factor/(1 - factor)                      # sum over lags of one hour or more
    rng = np.random.default_rng(seed)
    level, gradient, own = np.zeros(len(radii)), np.zeros(len(radii)), 0.
    for _ in range(samples):
        source = rng.random(2)*SHEET
        deposit = np.zeros((GRID, GRID))
        for iy, ix, w in stencil(source[None]):
            deposit[iy[0], ix[0]] += w[0]/VOXEL**2
        c = np.fft.ifft2(np.fft.fft2(deposit)*steady).real
        slopes = [(np.roll(c, -1, axis) - np.roll(c, 1, axis))/(2*VOXEL) for axis in (0, 1)]
        angle = rng.random(len(radii))*2*np.pi
        unit = np.stack([np.sin(angle), np.cos(angle)], axis=1)
        marks = list(stencil((source + radii[:, None]*unit) % SHEET))
        level += sum(w*c[iy, ix] for iy, ix, w in marks)
        sensed = np.stack([sum(w*s[iy, ix] for iy, ix, w in marks) for s in slopes], axis=1)
        gradient += -(sensed*unit).sum(axis=1)        # positive when the gradient points at the source
        own += sum(w*c[iy, ix] for iy, ix, w in stencil(source[None]))[0]
    return level/samples, gradient/samples, own/samples


def continuum(ligand, radii):
    """The same kernels for point cells in a continuous medium, with release once per hour."""
    diffusion, decay = FIELD[ligand]
    length = np.sqrt(diffusion/decay)
    lump = decay/np.expm1(decay)
    return lump/(2*np.pi*diffusion)*k0(radii/length), lump/(2*np.pi*diffusion*length)*k1(radii/length)


_TABLES = {}


def tables():
    if not _TABLES:
        for ligand in FIELD:
            level, gradient, own = kernel(ligand, RADII[1:])
            _TABLES[ligand] = (np.r_[own, level], np.r_[0., gradient])
    return _TABLES


# The cell and the contact mechanics -----------------------------------------------------------

def geometry(pos):
    offset = pos[None, :, :] - pos[:, None, :]                   # from cell i to cell j
    offset = (offset + SHEET/2) % SHEET - SHEET/2
    distance = np.sqrt((offset**2).sum(axis=-1))
    return distance, offset/np.maximum(distance, 1e-9)[..., None], ~np.eye(len(pos), dtype=bool)


def command(pos, kinds, contact_scale=1., heading=True, avoid_a=1., avoid_d=True, level_scale=1.):
    """The symbolic rule on quasi-steady fields. kinds: 0 cyan (type A), 1 mauve (type B). Vectors are (y, x)."""
    table = tables()
    distance, unit, other = geometry(pos)
    sensed = {}
    for ligand, source, rate in (("C", kinds == 0, Q_OWN), ("D", kinds == 1, Q_OWN), ("A", kinds >= 0, Q_SHORT)):
        level = np.interp(distance, RADII, table[ligand][0])*source[None, :]
        slope = np.interp(distance, RADII, table[ligand][1])*(source[None, :] & other)
        sensed[ligand] = rate*level.sum(axis=1), rate*(slope[..., None]*unit).sum(axis=1)
    contact = SURFACE*(np.clip(1 - distance/REACH, 0, None)*other).sum(axis=1)
    cyan = kinds == 0
    level = np.where(cyan, sensed["C"][0], sensed["D"][0])
    own = np.where(cyan[:, None], sensed["C"][1], sensed["D"][1])
    gain = GAIN/(1 + contact_scale*contact/CONTACT_HALF + level_scale*level/LEVEL_HALF[kinds])
    barrier = np.where(cyan[:, None], sensed["D"][1], 0.)*np.array([0., 1.]) if avoid_d else 0.
    steer = own - avoid_a*AVOID_A[kinds][:, None]*sensed["A"][1] - AVOID_D*barrier
    velocity = V_MAX*np.tanh(gain[:, None]*steer + (HEADING[kinds] if heading else 0.))
    return velocity, (distance, unit, other), dict(contact=contact, level=level, own=np.linalg.norm(own, axis=1),
                                                   gain=gain, barrier=np.where(cyan, sensed["D"][1][:, 1], np.nan))


def move(pos, velocity, distance, unit, other):
    """One hour of the simulator's movement: overlap repulsion, and no active motion into an overlap."""
    overlap = np.clip(2*RADIUS - distance, 0, None)*other
    inward = np.einsum("id,ijd->ij", velocity, unit)
    strength = -K_REP*overlap - np.where((overlap > 0) & (inward > 0), inward, 0.)
    return (pos + velocity + (strength[..., None]*unit).sum(axis=1)) % SHEET


def particles(seed, hours=256, cells=16, start=48, late=None, **rule):
    """Thirty-two particles from random positions in the central 8 x 8 box, as in the task. `rule` changes the
    rule from the start and `late` from hour `start` (as the cuts of the simulated tissues do)."""
    rng = np.random.default_rng(seed)
    pos = 1 + 8*rng.random((2*cells, 2))
    kinds = np.r_[np.zeros(cells, int), np.ones(cells, int)]
    rows = []
    for hour in range(hours):
        velocity, pairs, info = command(pos, kinds, **{**rule, **(late or {} if hour >= start else {})})
        rows.append(dict(pos=pos.copy(), vel=velocity, **info))
        pos = move(pos, velocity, *pairs)
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def barrier_profile(offsets, cells=16):
    """Horizontal D gradient sensed at a horizontal distance from `cells` mauve cells at one point of the
    periodic sheet, each releasing Q_OWN per hour (steady state on the simulation grid, images included)."""
    diffusion, decay = FIELD["D"]
    theta = 2*np.pi*np.fft.fftfreq(GRID)
    factor = np.exp(-(diffusion/VOXEL**2*(4 - 2*np.cos(theta[:, None]) - 2*np.cos(theta[None, :])) + decay))
    deposit = np.zeros((GRID, GRID))
    source = np.array([[SHEET/2, SHEET/2]])
    for iy, ix, w in stencil(source):
        deposit[iy[0], ix[0]] += cells*Q_OWN*w[0]/VOXEL**2
    c = np.fft.ifft2(np.fft.fft2(deposit)*factor/(1 - factor)).real
    slope = (np.roll(c, -1, 1) - np.roll(c, 1, 1))/(2*VOXEL)
    points = source + np.column_stack([np.zeros(len(offsets)), offsets])
    return -sum(w*slope[iy, ix] for iy, ix, w in stencil(points % SHEET))        # positive: D falls with distance


def packed_group(speed, cells=16, hours=400, seed=0):
    """Mean nearest-neighbor distance of one group whose cells are commanded toward its center at a fixed
    speed. Gives the packing time tau in a = 2r - tau w."""
    rng = np.random.default_rng(seed)
    pos = 5 + .9*rng.standard_normal((cells, 2))
    nearest = []
    for hour in range(hours):
        distance, unit, other = geometry(pos)
        inward = pos.mean(axis=0) - pos
        velocity = speed*inward/np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
        if hour >= hours//2:
            nearest.append(np.where(other, distance, 99).min(axis=1).mean())
        pos = move(pos, velocity, distance, unit, other)
    return float(np.mean(nearest))


# Measurements, the same for the particles and the simulated tissues ----------------------------

def periodic(offset):
    return offset - SHEET*np.round(offset/SHEET)


def measures(pos_a, pos_b, vel_a, vel_b):
    """pos: (hours, 16, 2) at each decision. Late means hours 128-255."""
    pos = np.concatenate([pos_a, pos_b], axis=1)
    kinds = np.r_[np.zeros(16, int), np.ones(16, int)]
    distance = np.linalg.norm(periodic(pos[:, None] - pos[:, :, None]), axis=-1)
    eye = np.eye(32, dtype=bool)
    same = (kinds[:, None] == kinds[None, :]) & ~eye
    weight = np.exp(-np.maximum(distance - .5, 0)/.5)*~eye
    out = dict(pair=distance[:, same].mean(axis=1),                                   # hourly like-pair distance
               nearest=np.where(same, distance, 99).min(axis=2)[128:].mean(),
               unlike=np.where(~same & ~eye, distance, 99).min(axis=2)[128:].mean(),
               purity=100*((weight*same).sum(axis=2)/weight.sum(axis=2))[128:].mean(),
               speed=np.mean([np.linalg.norm(v[128:], axis=-1).mean() for v in (vel_a, vel_b)]))
    largest, cross, joined = [], [], []
    for cells in (slice(0, 16), slice(16, 32)):
        linked = distance[:, cells, cells] < .92
        for i in range(16):
            linked |= linked[:, :, i, None] & linked[:, None, i, :]
        largest.append(linked.sum(axis=2)[128:].max(axis=1).mean()/16)
        # The two largest groups at hour 48, if each has three cells or more (as in the archived study).
        _, first = np.unique(linked[48], axis=0, return_index=True)
        groups = sorted((np.flatnonzero(linked[48, i]) for i in first), key=lambda g: (-len(g), g[0]))
        if len(groups) >= 2 and len(groups[1]) >= 3:
            big, small = groups[:2]
            both = ((linked[:, big].mean(axis=1) >= .75) & (linked[:, small].mean(axis=1) >= .75)).any(axis=1)
            joined.append(float(np.any(np.convolve(both[48:].astype(int), np.ones(4), "valid") == 4)))
            cross.append(linked[128:][:, big][:, :, small].mean())
    angle = 2*np.pi*pos[128:]/SHEET                                 # centers of the two types on the periodic sheet
    center = [np.arctan2(np.sin(angle[:, c]).mean(axis=1), np.cos(angle[:, c]).mean(axis=1))*SHEET/(2*np.pi)
              for c in (slice(0, 16), slice(16, 32))]
    offset = np.median(periodic(center[0] - center[1]), axis=0)      # cyan minus mauve, (y, x)
    like = [distance[128:, c, c][:, ~np.eye(16, dtype=bool)].mean() for c in (slice(0, 16), slice(16, 32))]
    out.update(largest=100*np.mean(largest), cross=100*np.mean(cross) if cross else np.nan,
               joined=100*np.mean(joined) if joined else np.nan, offset_x=offset[1], offset_y=offset[0],
               pair_cyan=like[0], pair_mauve=like[1])
    return out


def interval(values):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    half = student.ppf(.975, len(values) - 1)*values.std(ddof=1)/np.sqrt(len(values))
    return [float(values.mean()), float(values.mean() - half), float(values.mean() + half), len(values)]


def nrms(neural, other):
    """Root-mean-square difference from the neural response, as a share of the range of the neural response."""
    return float(np.sqrt(np.mean((np.asarray(other) - np.asarray(neural))**2))/np.ptp(neural))


RESPONSES = (("C own gradient", "own", "AB"), ("D contact", "contact", "AB"), ("E A gradient", "short", "AB"),
             ("F D gradient along x, cyan", "cross_x", "A"), ("F D gradient along y, cyan", "cross_y", "A"),
             ("H own level, lone cell", "lone_gain_by_level", "AB"), ("Contact, lone cell", "lone_gain_by_contact", "AB"),
             ("Own level at recorded contact", "level", "AB"), ("A steering against contact", "short_by_scale", "AB"),
             ("Extra own gradient against contact", "mobility_by_scale", "AB"))
BINS = ((1, 4), (4, 24), (24, 48), (48, 256), (1, 256))


def alignment(probe):
    """Agreement of one probe file's symbolic arm with its neural arm."""
    out = {}
    for label, name, kinds in RESPONSES:
        curve = lambda arm: np.mean([probe[f"{arm}_{k}_{name}"].mean(axis=1) for k in kinds], axis=0)
        neural = curve("neural")
        # A neural response that is flat within noise has no range to normalize by: report the largest difference.
        out[label] = nrms(neural, curve("symbolic")) if np.ptp(neural) > .005 else float(np.abs(curve("symbolic") - neural).max())
    for kind, name in (("A", "cyan"), ("B", "mauve")):
        neural = probe[f"neural_{kind}_every_command"].reshape(256, 16, 2)
        rule = probe[f"symbolic_{kind}_every_command"].reshape(256, 16, 2)
        for lo, hi in BINS:
            n, r = neural[lo:hi].reshape(-1, 2), rule[lo:hi].reshape(-1, 2)
            out[f"command R2, {name}, hours {lo}-{hi - 1}"] = float(1 - ((n - r)**2).sum()/((n - n.mean(axis=0))**2).sum())
        gain = [np.log(np.clip(probe[f"{arm}_{kind}_every_gain"], 1e-3, None)) for arm in ("neural", "symbolic")]
        out[f"gain rms log error, {name}"] = float(np.sqrt(np.mean((gain[1] - gain[0])**2)))
        drift = [probe[f"{arm}_{kind}_drift_natural"].mean(axis=0) for arm in ("neural", "symbolic")]
        out[f"undirected command, {name}"] = float(np.linalg.norm(drift[1] - drift[0])/np.linalg.norm(drift[0]))
        rest = [probe[f"{arm}_{kind}_rest"] for arm in ("neural", "symbolic")]
        out[f"zero-input command, {name}"] = float(np.linalg.norm(rest[1] - rest[0])/np.linalg.norm(rest[0]))
    return out


CUTS = (("I hide own gradient: largest like group (%)", "largest", "native", "hide_pref"),
        ("J contact x 0.5: spacing", "nearest", "contact_x1", "contact_x0.5"),
        ("J contact x 2: spacing", "nearest", "contact_x1", "contact_x2"),
        ("K hide A: joined pairs (points)", "cross", "contact_x1", "hide_A"),
        ("K hide A: score", "score", "contact_x1", "hide_A"),
        ("L hide D at cyan: like neighbors (%)", "purity", "native", "hide_D_at_cyan"),
        ("L hide D at cyan: x offset of cyan", "offset_x", "native", "hide_D_at_cyan"),
        ("hide D along y at cyan: like neighbors (%)", "purity", "native", "hide_Dy_at_cyan"),
        ("M no heading: x offset of cyan", "offset_x", "native", "no_heading"),
        ("M no heading: nearest unlike cell", "unlike", "native", "no_heading"),
        ("M no heading: score", "score", "native", "no_heading"),
        ("N hide own level: spacing", "nearest", "contact_x1", "level_x0"),
        ("N hide own level: score", "score", "contact_x1", "level_x0"),
        ("S contact x 0.5: joined pairs (points)", "cross", "contact_x1", "contact_x0.5"),
        ("S contact x 2: joined pairs (points)", "cross", "contact_x1", "contact_x2"),
        ("S contact x 4: joined pairs (points)", "cross", "contact_x1", "contact_x4"))


def replay(folder, arm, condition, seed):
    with np.load(folder/f"{arm}-{condition}-{seed}.npz") as z:
        m = measures(z["pos_A"], z["pos_B"], z["vel_A"], z["vel_B"])
        m["pair_late"] = float(m.pop("pair")[128:].mean())
        return dict(score=float(z["score"]), **{k: float(v) for k, v in m.items()})


def previous_cuts():
    """The same cuts under the previous rule (refinements/sorting_contact.py), from its archived replays."""
    out = {}
    for label, key, base, cut in CUTS:
        folders = [RAW.parent if (RAW.parent/f"symbolic-{c}-67201.npz").exists() else RAW/"previous" for c in (base, cut)]
        if not all((f/f"symbolic-{c}-67201.npz").exists() for f, c in zip(folders, (base, cut))):
            continue
        out[label] = interval([replay(folders[1], "symbolic", cut, seed)[key] - replay(folders[0], "symbolic", base, seed)[key]
                               for seed in SEEDS])
    return out


def main():
    data = {}

    # Open-loop responses (one recorded world: 1,500 cell states per type from hours 48-255, and all 4,096) ----
    probe = np.load(RAW/"probe.npz")
    dose = {}
    for name in ("own", "short", "cross", "contact", "level", "scale"):
        dose[f"grid_{name}"] = probe[f"grid_{name}"].tolist()
    for arm in ("neural", "symbolic"):
        for name in ("own", "short", "cross", "contact", "level", "steering_by_scale", "short_by_scale", "mobility_by_scale",
                     "cross_x", "cross_y", "lone_gain_by_level", "lone_gain_by_contact"):
            per_type = [probe[f"{arm}_{kind}_{name}"].mean(axis=1) for kind in "AB"]
            dose[f"{arm}_{name}"] = np.mean(per_type, axis=0).tolist()
            dose[f"{arm}_{name}_cyan"], dose[f"{arm}_{name}_mauve"] = per_type[0].tolist(), per_type[1].tolist()
        dose[f"{arm}_rest"] = {"cyan": probe[f"{arm}_A_rest"].tolist(), "mauve": probe[f"{arm}_B_rest"].tolist()}
        dose[f"{arm}_undirected"] = {name: probe[f"{arm}_{kind}_drift_natural"].mean(axis=0).tolist()
                                     for kind, name in (("A", "cyan"), ("B", "mauve"))}
        dose[f"{arm}_motor_sd"] = float(np.mean([probe[f"{arm}_{kind}_motor_sd"] for kind in "AB"]))
        dose[f"{arm}_rates"] = {kind: probe[f"{arm}_{kind}_natural_rates"][:18].tolist() for kind in "AB"}
        # Steering gain and undirected argument on every recorded state, by time of the episode.
        dose[f"{arm}_gain_by_time"] = {name: [float(probe[f"{arm}_{kind}_every_gain"].reshape(256, 16)[lo:hi].mean()) for lo, hi in BINS[:4]]
                                       for kind, name in (("A", "cyan"), ("B", "mauve"))}
        dose[f"{arm}_heading_by_time"] = {name: [probe[f"{arm}_{kind}_every_undirected"].reshape(256, 16, 2)[lo:hi].mean(axis=(0, 1)).tolist()
                                                 for lo, hi in BINS[:4]] for kind, name in (("A", "cyan"), ("B", "mauve"))}
    dose["level_top"] = {"cyan": float(probe["A_level_top"]), "mauve": float(probe["B_level_top"])}
    natural = {kind: probe[f"natural_{kind}"] for kind in "AB"}
    dose["natural"] = {
        kind: dict(contact=float(np.median(natural[kind][:, [0, 1, 6]].mean(axis=1))),
                   level=float(np.median(natural[kind][:, 15 if kind == "A" else 18])),
                   own=float(np.median(np.linalg.norm(natural[kind][:, 16:18] if kind == "A" else natural[kind][:, 19:21], axis=1))),
                   short=float(np.median(np.linalg.norm(natural[kind][:, 10:12], axis=1))))
        for kind in "AB"}
    data["dose"] = dose
    data["alignment"] = {"revised": alignment(probe)}
    if (RAW/"previous/probe.npz").exists():
        data["alignment"]["previous"] = alignment(np.load(RAW/"previous/probe.npz"))

    # Closed-loop replays: 24 matched worlds per condition ---------------------------------------
    rows, course, extra = [], {}, {}
    for arm in ("neural", "symbolic"):
        for condition in CONDITIONS:
            for seed in SEEDS:
                with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
                    m = measures(z["pos_A"], z["pos_B"], z["vel_A"], z["vel_B"])
                    pair = m.pop("pair")
                    if condition == "native":
                        course.setdefault(arm, []).append(pair)
                        extra.setdefault(arm, []).append(dict(
                            surface=float(np.mean([z["surf_A"][128:].mean(), z["surf_B"][128:].mean()])),
                            level_cyan=float(z["level_A"][128:].mean()), level_mauve=float(z["level_B"][128:].mean()),
                            own_cyan=float(np.linalg.norm(z["own_gradient_A"][128:], axis=-1).mean()),
                            own_mauve=float(np.linalg.norm(z["own_gradient_B"][128:], axis=-1).mean()),
                            release_cyan_early=float((z["rates_A"][:24, 16]*z["rates_A"][:24, 8]/(z["rates_A"][:24, 12] + z["rates_A"][:24, 16])).mean()),
                            release_cyan_late=float((z["rates_A"][128:, 16]*z["rates_A"][128:, 8]/(z["rates_A"][128:, 12] + z["rates_A"][128:, 16])).mean()),
                            release_mauve_early=float((z["rates_B"][:24, 17]*z["rates_B"][:24, 9]/(z["rates_B"][:24, 13] + z["rates_B"][:24, 17])).mean()),
                            release_mauve_late=float((z["rates_B"][128:, 17]*z["rates_B"][128:, 9]/(z["rates_B"][128:, 13] + z["rates_B"][128:, 17])).mean())))
                    rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(z["score"]),
                                     pair_late=float(pair[128:].mean()),
                                     contact=float(np.mean([z["contact_A"][128:].mean(), z["contact_B"][128:].mean()])),
                                     **{k: float(v) for k, v in m.items()}))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/003_worlds.csv", index=False)
    keys = ["score", "pair_late", "contact", "nearest", "unlike", "purity", "speed", "largest", "cross", "joined",
            "offset_x", "offset_y", "pair_cyan", "pair_mauve"]
    data["worlds"] = {f"{arm}/{condition}": {k: [None if np.isnan(v) else v for v in group[k]] for k in keys}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}
    data["native"] = {arm: {k: float(np.mean([e[k] for e in extra[arm]])) for k in extra[arm][0]} for arm in extra}

    # Every cut as a paired change, for the neural tissue, the revised rule and the previous rule ----
    get = lambda arm, condition, key: np.array(data["worlds"][f"{arm}/{condition}"][key], float)
    data["cuts"] = {arm: {label: interval(get(arm, cut, key) - get(arm, base, key)) for label, key, base, cut in CUTS}
                    for arm in ("neural", "symbolic")}
    data["cuts"]["previous"] = previous_cuts()

    # Archived 64-world study of sensed contact and of the A gradient in the neural tissue (hour-48 branches) --
    table = pd.read_csv(FIGURE/"refinements/sorting_contact_worlds.csv")
    assert sorted(table.seed.unique()) == list(range(84201, 84265))
    part = table[table.controller == "network"]
    archived = {}
    for metric in ("nearest", "cross_connected"):
        wide = part.groupby(["seed", "condition"])[metric].mean().unstack("condition").dropna()
        archived[f"neural_{metric}"] = {c: wide[c].tolist() for c in ("half_ABC", "intact", "double_ABC", "short_off")}
        archived[f"neural_{metric}_change"] = {c: interval(wide[c] - wide["intact"]) for c in ("half_ABC", "double_ABC", "short_off")}
    data["archived"] = archived

    # The medium ----------------------------------------------------------------------------------
    table = tables()
    radii = np.linspace(.05, 4., 80)
    data["kernels"] = dict(
        radius=radii.tolist(), release=dict(A=Q_SHORT, C=Q_OWN, D=Q_OWN),
        **{f"gradient_{l}": np.interp(radii, RADII, table[l][1]).tolist() for l in FIELD},
        **{f"level_{l}": np.interp(radii, RADII, table[l][0]).tolist() for l in FIELD},
        **{f"continuum_gradient_{l}": continuum(l, radii)[1].tolist() for l in FIELD},
        own={l: float(table[l][0][0]) for l in FIELD},
        length={l: float(np.sqrt(d/mu)) for l, (d, mu) in FIELD.items()},
        peak={l: [float(RADII[np.argmax(table[l][1])]), float(table[l][1].max())] for l in FIELD},
        slope_at_origin={l: float(table[l][1][5]/RADII[5]) for l in FIELD})

    # The tissue: particles ------------------------------------------------------------------------
    def run(seed, **options):
        r = particles(seed, **options)
        m = measures(r["pos"][:, :16], r["pos"][:, 16:], r["vel"][:, :16], r["vel"][:, 16:])
        return r, m.pop("pair"), m

    model_rows, model_course, state = [], [], []
    for scale in SCALES:
        for seed in range(48):
            r, pair, m = run(seed, late=dict(contact_scale=scale))
            if scale == 1.:
                model_course.append(pair)
                state.append({k: [float(r[k][128:, :16].mean()), float(r[k][128:, 16:].mean())]
                              for k in ("contact", "level", "own", "gain")})
                state[-1]["barrier"] = float(np.mean(r["barrier"][128:, :16]))
            model_rows.append(dict(scale=scale, seed=seed, pair_late=float(pair[128:].mean()),
                                   **{k: float(v) for k, v in m.items()}))
    model = pd.DataFrame(model_rows)
    names = ("nearest", "speed", "cross", "joined", "pair_late", "largest", "purity", "unlike", "offset_x", "pair_cyan", "pair_mauve")
    wide = {k: model.pivot(index="seed", columns="scale", values=k) for k in names}
    data["model"] = dict(
        scale=list(SCALES),
        **{k: [interval(wide[k][s]) for s in SCALES] for k in wide},
        cross_change=[interval(wide["cross"][s] - wide["cross"][1.]) for s in SCALES],
        offsets=wide["offset_x"][1.].tolist(),
        state={k: np.mean([s[k] for s in state], axis=0).tolist() for k in state[0]})
    # The same particles with one interaction removed, as in the cuts of the simulated tissues.
    cuts = {}
    for name, options in (("hide_A", dict(late=dict(avoid_a=0.))), ("level_x0", dict(late=dict(level_scale=0.))),
                          ("no_heading", dict(heading=False)), ("hide_D_at_cyan", dict(avoid_d=False))):
        rows = [run(seed, **options)[2] for seed in range(48)]
        cuts[name] = {k: interval([row[k] for row in rows]) for k in names if k != "pair_late"}
        cuts[name].update({f"{k}_change": interval(np.array([row[k] for row in rows]) - wide[k][1.].values)
                           for k in names if k != "pair_late"})
        cuts[name]["offsets"] = [row["offset_x"] for row in rows]
    data["model"]["cuts"] = cuts

    hours = np.arange(256)
    def band(rows):                              # mean and pointwise 95% interval across worlds
        rows = np.asarray(rows)
        half = student.ppf(.975, len(rows) - 1)*rows.std(axis=0, ddof=1)/np.sqrt(len(rows))
        return [np.round(v, 4).tolist() for v in (rows.mean(axis=0), rows.mean(axis=0) - half, rows.mean(axis=0) + half)]

    data["course"] = dict(hours=hours.tolist(), model=np.round(np.mean(model_course, axis=0), 4).tolist(),
                          **{arm: band(course[arm]) for arm in course})
    half = lambda series: int(np.argmax(np.asarray(series) < (series[0] + series[-1])/2))
    data["course"]["half_time"] = {k: half(v if k == "model" else v[0]) for k, v in data["course"].items() if k != "hours"}

    # Linear growth of a like-cell density wave from the uniform mixed state (continuous medium, steady fields,
    # no contact): rate(p) = v_max c G1 n0 p^2 [q_L/(mu_L + D_L p^2) - a q_A/(mu_A + D_A p^2)], with G1 the gain
    # of a lone cell at the level of its own release and c the mean slope of the speed cap at the heading.
    wave = np.linspace(.05, 12., 2400)
    density = 16/SHEET**2
    linear = {}
    for kind, ligand in enumerate(("C", "D")):
        (d_l, mu_l), (d_a, mu_a) = FIELD[ligand], FIELD["A"]
        lone = Q_OWN*float(table[ligand][0][0])
        gain = GAIN/(1 + lone/LEVEL_HALF[kind])
        cap = float(np.mean(1/np.cosh(HEADING[kind])**2))
        rate = V_MAX*cap*gain*density*wave**2*(Q_OWN/(mu_l + d_l*wave**2) - AVOID_A[kind]*Q_SHORT/(mu_a + d_a*wave**2))
        best = int(np.argmax(rate))
        linear[ligand] = dict(rate=float(rate[best]), wavelength=float(2*np.pi/wave[best]), short_limit=float(rate[-1]),
                              lone_level=lone, gain=float(gain), cap=cap)
    data["linear"] = linear

    # The contact scan in the simulated tissues, paired with the scale-1 branch of the same world -
    scan = {}
    for arm in ("neural", "symbolic"):
        at = lambda s, k: get(arm, f"contact_x{s:g}", k)
        scan[arm] = dict(nearest=[interval(at(s, "nearest")) for s in SCALES],
                         speed=[interval(at(s, "speed")) for s in SCALES],
                         contact=[interval(at(s, "contact")) for s in SCALES],
                         cross=[interval(at(s, "cross")) for s in SCALES],
                         cross_change=[interval(at(s, "cross") - at(1., "cross")) for s in SCALES],
                         nearest_change=[interval(at(s, "nearest") - at(1., "nearest")) for s in SCALES],
                         pair_change=[interval(at(s, "pair_late") - at(1., "pair_late")) for s in SCALES])
    data["scan"] = scan

    # Packing: overlap against commanded speed --------------------------------------------------
    speeds = np.array([.05, .1, .15, .2, .25])
    packed = {n: [float(np.mean([packed_group(w, n, seed=s) for s in range(6)])) for w in speeds] for n in (8, 16)}
    slope = {n: float(np.sum((2*RADIUS - np.array(v))*speeds)/np.sum(speeds**2)) for n, v in packed.items()}
    # The chain of the mathematical section: contact -> gain -> command -> spacing, with the in-group
    # state of the particle model and tau from the packed group of 16.
    s = data["model"]["state"]
    chain = []
    for scale in SCALES:
        speed = np.mean([V_MAX*np.tanh(GAIN/(1 + scale*s["contact"][k]/CONTACT_HALF + s["level"][k]/LEVEL_HALF[k])*s["own"][k])
                         for k in (0, 1)])
        chain.append([float(speed), float(2*RADIUS - slope[16]*speed)])
    data["packing"] = dict(speed=speeds.tolist(), nearest=packed, constant=slope, chain=chain,
                           tissue_constant={arm: [(2*RADIUS - n[0])/w[0] for n, w in zip(scan[arm]["nearest"], scan[arm]["speed"])]
                                            for arm in scan},
                           model_constant=[(2*RADIUS - n[0])/w[0] for n, w in zip(data["model"]["nearest"], data["model"]["speed"])])

    # The stand-off: a cyan group stops where G b |dD/dx| = |h_x| -------------------------------
    offsets = np.linspace(.5, 5., 451)
    profile = barrier_profile(offsets)
    needed = abs(HEADING[0, 1])/(s["gain"][0]*AVOID_D)
    falling = offsets > offsets[np.argmax(profile)]
    crossing = offsets[falling][np.argmax(profile[falling] < needed)] if np.any(profile[falling] < needed) else float("nan")
    data["standoff"] = dict(offset=offsets[::10].tolist(), gradient=profile[::10].tolist(), needed=float(needed),
                            gain=float(s["gain"][0]), predicted=float(crossing),
                            **{arm: get(arm, "native", "offset_x").tolist() for arm in ("neural", "symbolic")},
                            model=data["model"]["offsets"],
                            share={arm: float(np.mean(np.abs(np.array(v) - crossing) < 1.)) for arm, v in
                                   (("neural", get("neural", "native", "offset_x")), ("symbolic", get("symbolic", "native", "offset_x")),
                                    ("model", np.array(data["model"]["offsets"])))})

    (HERE.parent/"data/003.json").write_text(json.dumps(data, indent=1) + "\n")

    np.set_printoptions(precision=4, suppress=True, linewidth=200)
    pd.set_option("display.width", 250)
    print(worlds.groupby(["arm", "condition"], sort=False)[keys].mean().round(4))
    print("kernels", {k: data["kernels"][k] for k in ("own", "length", "peak", "slope_at_origin", "release")})
    print("model state", data["model"]["state"])
    for k in ("nearest", "speed", "cross", "cross_change", "pair_late", "purity", "offset_x"):
        print("model", k, np.round([v[0] for v in data["model"][k]], 4))
    for name, cut in cuts.items():
        print("model cut", name, {k: np.round(v[0], 3) for k, v in cut.items() if k.endswith("_change")})
    for arm in scan:
        for k in ("nearest", "speed", "cross_change", "nearest_change", "pair_change"):
            print(arm, k, np.round(scan[arm][k], 4).tolist())
    print("packing", data["packing"])
    print("course at 0, 48, 128, 255 h", {k: np.round(np.atleast_2d(v)[0][[0, 48, 128, 255]], 3)
                                           for k, v in data["course"].items() if k not in ("hours", "half_time")})
    print("native", data["native"])
    print("linear", data["linear"], "half times", data["course"]["half_time"])
    print("standoff", {k: data["standoff"][k] for k in ("needed", "gain", "predicted", "share")})
    print("archived neural", {k: v for k, v in archived.items() if k.endswith("_change")})
    print(f"{'response':44s}{'previous':>10s}{'revised':>10s}")
    for label, value in data["alignment"]["revised"].items():
        print(f"{label:44s}{data['alignment'].get('previous', {}).get(label, float('nan')):10.3f}{value:10.3f}")
    print(f"{'cut (paired change, 24 worlds)':46s}{'neural':>26s}{'previous':>26s}{'revised':>26s}")
    for label, *_ in CUTS:
        cell = lambda v: "".rjust(26) if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]".rjust(26)
        print(f"{label:46s}" + cell(data["cuts"]["neural"][label]) + cell(data["cuts"]["previous"].get(label)) + cell(data["cuts"]["symbolic"][label]))


if __name__ == "__main__":
    main()
