# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of the scale-dependent gradient and the measurements drawn on its page.

Level 1, the cell. A growing cell and a source cell release A and D at the hourly rates of the symbolic
rule (refinements/aligned_scale_dependent_gradient.py): D release rises with the D level above a threshold and with the D slope
along the growth axis, and falls with A and with B, which accumulates as the sheet ages. A release rises
with the D level and slope and with C and falls with A. Stores are taken at steady state, so the amount
released in an hour equals the commanded release.

Level 2, the medium. Fields are averaged across the sheet width and resolved along the growth axis on the
simulation grid, with reflecting walls: each hour the release is deposited at the cells' positions, then
every field diffuses and decays. A cell reads the width-averaged C and D at its position. A is
short-range (0.32 length units, less than a cell spacing), so a cell reads the width-averaged A plus an
autocrine excess: a kernel times its own recent A release. The kernel is the Green's function of
diffusion and decay on the two-dimensional grid for the recorded cell positions. The same computation
gives the variation of A across the width, which the task score includes. B is released at a constant
rate, so its field does not depend on any decision: it is computed once per world in two dimensions from
the recorded positions, and a cell reads it at its own position, where it is higher than the width average.

Level 3, the tissue. Cell positions over time are an input: growth and packing are set by the task and are
identical for the neural and symbolic policies. The model gives the D and A profiles at every tissue
length, their error against the target, the loss of the D difference and of the A gradient when a release
decision cannot read D, the cost of removing the B clock in a young sheet, the relaxation of a uniform
pulse with and without A feedback, the change of the profile with the gain of the A feedback, and the
reversal of the D difference when the sheet is moved toward the far wall.

Nothing is fitted to either policy. Run after pages/tools/sim.py has written the replays (see the page
docstring): writes pages/data/104.json and pages/data/104_worlds.csv.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dct, dctn, idct, idctn

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/104/aligned"
SEEDS = range(67201, 67213)
SHEET, GRID, HOURS = 10., 64, 256
H = SHEET/GRID
VOXEL = H*H
FIELD = {"A": (.02, .2), "B": (.02, .02), "C": (.2, .2), "D": (.2, .02)}   # diffusion (length^2/h), decay (1/h)
LIGANDS = "ABCD"
SOURCE_X, PULSE_HOUR, LAGS = .5, 128, 12
SUPPLY = {"A": (.7, .5, .8, .8), "S": (.7, .4, .75, .8)}                 # store production of the symbolic rule
A_REF, D_THRESHOLD = .73, 7.
GAIN = dict(A_by_D=.027, A_by_DX=.045, A_by_A=.154, A_by_C=.021, D_by_D=.0215, D_by_DX=.074, D_by_A=.069, young=.45)
XC = (np.arange(GRID) + .5)*H
LENGTHS = (2, 3, 4, 5, 6, 7)
RELATIVE = np.linspace(0., 1., 32)
LATE = slice(128, 256)


# The medium ------------------------------------------------------------------------------------

def factor1(ligand):
    """Hourly multiplier of each cosine mode along the growth axis (exact for the simulator's solver)."""
    diffusion, decay = FIELD[ligand]
    theta = np.pi*np.arange(GRID)/GRID
    return np.exp(-(diffusion*(2 - 2*np.cos(theta))/VOXEL + decay))


def factor2(ligand):
    diffusion, decay = FIELD[ligand]
    c = 2 - 2*np.cos(np.pi*np.arange(GRID)/GRID)
    return np.exp(-(diffusion*(c[:, None] + c[None, :])/VOXEL + decay))


FACTOR = {ligand: factor1(ligand) for ligand in LIGANDS}


def transport(fields):
    """One hour of diffusion and decay of the four width-averaged fields."""
    return np.stack([np.maximum(idct(dct(fields[i], type=2, norm="ortho")*FACTOR[l], type=2, norm="ortho"), 0.)
                     for i, l in enumerate(LIGANDS)])


def weights(x):
    """Lower grid column and bilinear weight of each position along one axis (deposition and sensing)."""
    g = np.clip(np.asarray(x, float)/H - .5, 0, GRID - 1)
    low = np.minimum(np.floor(g).astype(int), GRID - 2)
    return low, g - low


def sense(profile, x):
    low, f = weights(x)
    return profile[..., low]*(1 - f) + profile[..., low + 1]*f


def slope(profile):
    """Central difference with replicated edges, as the simulator computes a gradient."""
    padded = np.concatenate([profile[..., :1], profile, profile[..., -1:]], axis=-1)
    return (padded[..., 2:] - padded[..., :-2])/(2*H)


def deposit(x, amount):
    """Width-averaged concentration added by cells at x that each release `amount` (cells, ligands)."""
    low, f = weights(x)
    out = np.zeros((amount.shape[1], GRID))
    for i in range(amount.shape[1]):
        np.add.at(out[i], low, amount[:, i]*(1 - f))
        np.add.at(out[i], low + 1, amount[:, i]*f)
    return out/(H*SHEET)


def footprint(y, x):
    """Two-dimensional concentration deposited by one unit released from each cell."""
    (iy, fy), (ix, fx) = weights(y), weights(x)
    field = np.zeros((GRID, GRID))
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            np.add.at(field, (iy + dy, ix + dx), wy*wx/VOXEL)
    return field


def read2(field, y, x):
    (iy, fy), (ix, fx) = weights(y), weights(x)
    return sum(field[iy + dy, ix + dx]*wy*wx for dy, wy in ((0, 1 - fy), (1, fy)) for dx, wx in ((0, 1 - fx), (1, fx)))


def autocrine(y, x, lags=None):
    """A read by each cell beyond the width average, per unit released hourly by every cell.

    Steady state (lags None): sum over all earlier hours. Also returns the standard deviation of A across
    the width in each grid column per unit release. With lags, the excess is resolved by hours since release.
    """
    start = dctn(footprint(y, x), type=2, norm="ortho")
    step = factor2("A")
    if lags is None:
        field = idctn(start*step/(1 - step), type=2, norm="ortho")
        return read2(field, y, x) - sense(field.mean(axis=0), x), field.std(axis=0)
    rows = []
    for _ in range(lags):
        start = start*step
        field = idctn(start, type=2, norm="ortho")
        rows.append(np.mean(read2(field, y, x) - sense(field.mean(axis=0), x)))
    return np.array(rows)


# The cell --------------------------------------------------------------------------------------

def tissue_rule(a, b, c, d, dx, gain=1., flat=None, old=None):
    """Release per hour of A, B, C, D by a growing cell: refinements/aligned_scale_dependent_gradient.py, cell type "A".

    gain scales the A feedback on A release. flat = "A" or "D" makes that release read the tissue-mean D
    level and slope instead of the local ones. old = "B" or "C" makes the A and D releases read the level
    of that ligand in an old sheet (13.3 or 1.1) at every age.
    """
    release_c = .19 + .42/(1 + (b/4)**2)
    if old == "B":
        b = np.full_like(b, 13.3)
    if old == "C":
        c = np.full_like(c, 1.1)
    young = 1/(1 + (b/4)**2)
    read = A_REF + gain*(a - A_REF)
    cue = {"A": (d, dx), "D": (d, dx)}
    if flat:
        cue[flat] = (np.full_like(d, d.mean()), np.full_like(dx, dx.mean()))
    (da, dxa), (dd, dxd) = cue["A"], cue["D"]
    g = GAIN
    qa = (.081 + g["A_by_D"]*(np.maximum(da, D_THRESHOLD) - 10.2) + g["A_by_DX"]*(dxa + 1) - g["A_by_A"]*(read - A_REF)
          + g["A_by_C"]*(c - 1.1))
    qd = (.159 + g["D_by_D"]*(np.maximum(dd, D_THRESHOLD) - 10.2) + g["D_by_DX"]*(dxd + 1) - g["D_by_A"]*(a - A_REF)
          + g["young"]*young)
    flux = np.stack([qa, np.full_like(d, .225), release_c, qd], axis=1)
    return np.clip(flux, 0., SUPPLY["A"])


def source_rule(a, b, c, d):
    young = 1/(1 + (b/4)**2)
    flux = np.stack([.130 - .09*(a - 1.2) + .035*young, np.full_like(d, .04), np.full_like(d, .27),
                     .095 + .26/(1 + d**2)], axis=1)
    return np.clip(flux, 0., SUPPLY["S"])


# The tissue ------------------------------------------------------------------------------------

def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def geometry(run):
    """Cell positions of one replay by hour, with the autocrine excess and width variation they imply.

    Growth and packing do not depend on the policy, so the positions of a neural replay serve every arm.
    """
    alive = run["cell_alive"].astype(bool)
    x, nxt, y = run["cell_x"].astype(float), run["cell_next_x"].astype(float), run["cell_y"].astype(float)
    source = run["source_x"].astype(float)
    source_y = (np.arange(10) + .5)*SHEET/10
    excess, excess_s, spread = np.zeros(x.shape), np.zeros((HOURS, 10)), np.zeros((HOURS, GRID))
    b_read, b_read_s, b_field, step_b = np.zeros(x.shape), np.zeros((HOURS, 10)), np.zeros((GRID, GRID)), factor2("B")
    for t in range(HOURS):
        live = alive[t]
        e, spread[t] = autocrine(np.r_[y[t][live], source_y], np.r_[x[t][live], np.full(10, source[t])])
        excess[t, live], excess_s[t] = e[:live.sum()], e[live.sum():]
        # B in two dimensions: every growing cell releases 0.225 and every source cell 0.04 per hour.
        b_read[t, live], b_read_s[t] = read2(b_field, y[t][live], x[t][live]), read2(b_field, source_y, np.full(10, source[t]))
        next_y = y[min(t + 1, HOURS - 1)][live]
        b_field = b_field + .225*footprint(next_y, nxt[t][live]) + .04*footprint(source_y, np.full(10, source[t]))
        b_field = np.maximum(idctn(dctn(b_field, type=2, norm="ortho")*step_b, type=2, norm="ortho"), 0.)
    return dict(alive=alive, x=x, next_x=nxt, y=y, excess=excess, excess_s=excess_s, spread=spread, source_x=source,
                b_read=b_read, b_read_s=b_read_s)


def simulate(geo, kernel, *, gain=1., pulse=None, source_a=True, flat=None, old=None):
    """The symbolic rule on width-averaged fields for the recorded cell positions of one world.

    kernel is the share of the autocrine excess contributed by release 1, 2, ... hours earlier.
    pulse = (ligand index, dose) adds a uniform dose at hour 128. Returns hourly profiles after transport,
    cell fluxes and the task's profile measurements.
    """
    fields = np.zeros((4, GRID))
    slots = geo["x"].shape[1]
    history, history_s = np.zeros((slots, len(kernel))), np.zeros((10, len(kernel)))
    out = {k: [] for k in ("profile", "flux", "source_flux", "world", "rmse", "rmse_mean", "source_mean",
                           "edge_mean", "D_contrast", "length", "relative_A", "relative_D", "score")}
    for t in range(HOURS):
        if pulse and t == PULSE_HOUR:
            fields[pulse[0]] += pulse[1]
        live = geo["alive"][t]
        x = geo["x"][t][live]
        a, _, c, d = sense(fields, x)
        b = geo["b_read"][t][live]
        dx = sense(slope(fields[3]), x)
        a = a + geo["excess"][t][live]*(history[live] @ kernel)
        flux = np.zeros((slots, 4))
        flux[live] = tissue_rule(a, b, c, d, dx, gain=gain, flat=flat, old=old)
        xs = np.full(10, geo["source_x"][t])
        sa, _, sc, sd = sense(fields, xs)
        flux_s = source_rule(sa + geo["excess_s"][t]*(history_s @ kernel), geo["b_read_s"][t], sc, sd)
        if not source_a:
            flux_s[:, 0] = 0.
        history = np.concatenate([flux[:, :1], history[:, :-1]], axis=1)*live[:, None]
        history_s = np.concatenate([flux_s[:, :1], history_s[:, :-1]], axis=1)
        placed = geo["next_x"][t][live]
        fields = transport(fields + deposit(placed, flux[live]) + deposit(xs, flux_s))
        # The task's measurement: 32 points from the source cells to the furthest growing cell.
        length = placed.max() - xs[0]
        at = xs[0] + length*RELATIVE
        rel_a, rel_d = sense(fields[0], at), sense(fields[3], at)
        local = deposit(placed, flux[live, :1])[0]/np.maximum(deposit(placed, np.ones((live.sum(), 1)))[0], 1e-9)
        mse_mean = np.mean((rel_a - (1 - RELATIVE))**2)
        mse = mse_mean + sense((geo["spread"][t]*local)**2, at).mean()     # plus variation across the width
        for k, v in dict(profile=fields.copy(), flux=flux, source_flux=flux_s.mean(axis=0), world=fields.mean(axis=1),
                         rmse=np.sqrt(mse), rmse_mean=np.sqrt(mse_mean), source_mean=rel_a[0], edge_mean=rel_a[-1],
                         D_contrast=rel_d[0] - rel_d[-1], length=length, relative_A=rel_a, relative_D=rel_d,
                         score=1/(1 + mse/.2**2)).items():
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def measurements(run):
    """The same quantities from a replay of the neural or symbolic policy."""
    start, length = run["source_x"].astype(float), run["sheet_length"].astype(float)
    at = start[:, None] + length[:, None]*RELATIVE
    rel_a = np.stack([sense(run["profile"][t, 0], at[t]) for t in range(HOURS)])
    rel_d = np.stack([sense(run["profile"][t, 3], at[t]) for t in range(HOURS)])
    return dict(relative_A=rel_a, relative_D=rel_d, length=length, rmse=run["rmse"].astype(float),
                rmse_mean=np.sqrt(np.mean((rel_a - (1 - RELATIVE))**2, axis=1)), source_mean=rel_a[:, 0],
                edge_mean=rel_a[:, -1], D_contrast=rel_d[:, 0] - rel_d[:, -1], score=run["hour_score"].astype(float),
                world=run["world"].astype(float), profile=run["profile"].astype(float),
                flux=run["cell_flux"].astype(float), commanded=run["cell_steady"].astype(float),
                source_flux=run["source_flux"].astype(float).mean(axis=1))


def at_length(series, length, target):
    """Value of an hourly series at the first upward crossing of a sheet length (linear interpolation)."""
    above = np.flatnonzero(length >= target)
    if not len(above) or above[0] == 0:
        return np.full(np.shape(series)[1:], np.nan)
    j = above[0]
    w = (target - length[j - 1])/(length[j] - length[j - 1])
    return (1 - w)*series[j - 1] + w*series[j]


def half_position(profile):
    """Relative position where A first falls to the midpoint of its two end values."""
    mid = (profile[0] + profile[-1])/2
    below = np.flatnonzero(profile <= mid)
    if not len(below) or below[0] == 0:
        return float("nan")
    j = below[0]
    return float(RELATIVE[j - 1] + (RELATIVE[j] - RELATIVE[j - 1])*(profile[j - 1] - mid)/(profile[j - 1] - profile[j]))


def passive_contrast(start, length=7., flux=18., width=SHEET):
    """D at the near end minus D at the far end of a uniform sheet of sources between reflecting walls."""
    diffusion, decay = FIELD["D"]
    ell = np.sqrt(diffusion/decay)
    a, b, q = start, start + length, flux/(length*SHEET)
    s, c = np.sinh, np.cosh
    return q/(decay*s(width/ell))*(c(a/ell)*(s((width - a)/ell) - s((width - b)/ell))
                                   - c((width - b)/ell)*(s(b/ell) - s(a/ell)))


NEAR, FAR = (RELATIVE >= .15) & (RELATIVE <= .35), (RELATIVE >= .65) & (RELATIVE <= .85)


def summarize(m):
    """Per-world summaries over the final 128 h, and over the final 32 h (suffix _end)."""
    out = {"score": float(np.mean(m["score"])), "rmse_at_2": float(at_length(m["rmse"], m["length"], 2.)),
           "world_D_at_2": float(at_length(m["world"][:, 3], m["length"], 2.))}
    for name, window in (("", LATE), ("_end", slice(HOURS - 32, HOURS))):
        for k in ("rmse", "rmse_mean", "source_mean", "edge_mean", "D_contrast", "length"):
            out[k + name] = float(np.mean(m[k][window]))
        profile = m["relative_A"][window].mean(axis=0)
        out["half" + name] = half_position(profile)
        out["interior_drop" + name] = float(profile[NEAR].mean() - profile[FAR].mean())
        out["tissue_D_release" + name] = float(m["flux"][window][..., 3].sum(axis=1).mean())
        out["tissue_A_release" + name] = float(m["flux"][window][..., 0].sum(axis=1).mean())
    return out


def linear_d(density, source_d, a_coupling=True, uniform=None):
    """Steady D of the linearized rule on the grid: D d'' + n g_x d' - (mu - n g_d) d + n q0 + source = 0.

    Coefficients are the symbolic rule at its mature reference state (A 0.73, B 13.3, C 1.1), above the D
    threshold. With a_coupling, A is eliminated through its local balance, which lowers both gains (see the
    math section). uniform = release per cell gives the passive case: every cell releases that amount
    whatever it senses.
    """
    diffusion, decay = FIELD["D"]
    young = 1/(1 + (13.3/4)**2)
    g_d, g_x = GAIN["D_by_D"], GAIN["D_by_DX"]
    q0 = .159 + GAIN["young"]*young - g_d*10.2 + g_x
    if a_coupling:
        # a - a_ref = G (qA_open - qA_ref)/(1 + g G), with G = kappa n + E the A read per unit release.
        kappa, excess, g = np.exp(-.2)/(1 - np.exp(-.2)), 2.7, GAIN["A_by_A"]
        gain = kappa*np.mean(density[density > .5]) + excess
        share = GAIN["D_by_A"]*gain/(1 + g*gain)
        ga_d, ga_x = GAIN["A_by_D"], GAIN["A_by_DX"]
        g_d, g_x = g_d - share*ga_d, g_x - share*ga_x
        q0 = q0 + share*ga_d*10.2 - share*ga_x
    if uniform is not None:
        g_d, g_x, q0 = 0., 0., uniform
    lap = np.zeros((GRID, GRID))
    grad = np.zeros((GRID, GRID))
    for j in range(GRID):
        left, right = max(j - 1, 0), min(j + 1, GRID - 1)
        lap[j, left] += 1/VOXEL; lap[j, right] += 1/VOXEL; lap[j, j] -= 2/VOXEL
        grad[j, right] += 1/(2*H); grad[j, left] -= 1/(2*H)
    operator = diffusion*lap - decay*np.eye(GRID) + density[:, None]*(g_d*np.eye(GRID) + g_x*grad)
    return np.linalg.solve(operator, -(density*q0 + source_d)), dict(g_d=g_d, g_x=g_x, q0=q0)


def main():
    data = {}

    # Dose responses of the growing cell (open loop) ---------------------------------------------
    probe = np.load(RAW/"probe.npz")
    names = ("A", "D", "DX", "C", "B", "BX")
    data["dose"] = {name: probe[f"grid_{name}"].tolist() for name in names}
    for arm in ("neural", "symbolic"):
        for name in names:
            for tag, label in (("A_mature", ""), ("A_early", "early_"), ("S_mature", "source_")):
                rows = probe[f"{arm}_{tag}_by_{name}"]
                data["dose"][f"{arm}_{label}A_by_{name}"] = rows[:, 0].tolist()
                data["dose"][f"{arm}_{label}D_by_{name}"] = rows[:, 3].tolist()
    data["dose"]["natural"] = {name: np.percentile(probe["A_mature_natural"][:, i], [5, 50, 95]).tolist()
                               for i, name in enumerate(("A", "B", "C", "D", "DX"))}
    data["dose"]["C_levels"] = probe["c_levels"].tolist()
    for arm in ("neural", "symbolic"):
        data["dose"][f"{arm}_A_by_DX_at_C"] = probe[f"{arm}_A_mature_by_DX_at_C"][:, :, 0].tolist()
        data["dose"][f"{arm}_D_by_DX_at_C"] = probe[f"{arm}_A_mature_by_DX_at_C"][:, :, 3].tolist()

    def alignment(out, name, low, high, label=""):
        """Root-mean-square difference of the two mean responses over a range, over the range of the neural response."""
        grid = np.array(data["dose"][name])
        pick = (grid >= low) & (grid <= high)
        neural, rule = (np.array(data["dose"][f"{arm}_{label}{out}_by_{name}"])[pick] for arm in ("neural", "symbolic"))
        return float(np.sqrt(np.mean((rule - neural)**2))/np.ptp(neural))

    def slope_at(arm, out, name, low, high, label=""):
        grid, values = np.array(data["dose"][name]), np.array(data["dose"][f"{arm}_{label}{out}_by_{name}"])
        pick = (grid >= low) & (grid <= high)
        return float(np.polyfit(grid[pick], values[pick], 1)[0])
    slope_c = lambda arm, out, i: float(np.polyfit(np.array(data["dose"]["DX"]), np.array(data["dose"][f"{arm}_{out}_by_DX_at_C"][i]), 1)[0])
    data["gains"] = {arm: {"A_by_A": slope_at(arm, "A", "A", .3, 1.2), "D_by_A": slope_at(arm, "D", "A", .3, 1.2),
                           "A_by_D": slope_at(arm, "A", "D", 7., 13.), "D_by_D": slope_at(arm, "D", "D", 7., 13.),
                           "A_by_DX": slope_at(arm, "A", "DX", -1.8, -.2), "D_by_DX": slope_at(arm, "D", "DX", -1.8, -.2),
                           "D_by_B": slope_at(arm, "D", "B", 8., 15.), "A_by_B": slope_at(arm, "A", "B", 8., 15.),
                           "A_by_B_full": slope_at(arm, "A", "B", 0., 16.),
                           "A_by_C": slope_at(arm, "A", "C", .6, 2.2), "D_by_C": slope_at(arm, "D", "C", .6, 2.2),
                           "early_D_by_B": slope_at(arm, "D", "B", 1., 6., "early_"),
                           "D_by_BX": slope_at(arm, "D", "BX", -3., 2.25), "A_by_BX": slope_at(arm, "A", "BX", -3., 2.25),
                           "A_by_DX_low_C": slope_c(arm, "A", 0), "A_by_DX_high_C": slope_c(arm, "A", 1),
                           "D_by_DX_low_C": slope_c(arm, "D", 0), "D_by_DX_high_C": slope_c(arm, "D", 1),
                           "source_A_by_A": slope_at(arm, "A", "A", .9, 1.5, "source_"),
                           "early_D_release": float(probe[f"{arm}_A_early_flux"][3]), "early_A_release": float(probe[f"{arm}_A_early_flux"][0]),
                           "mature_D_release": float(probe[f"{arm}_A_mature_flux"][3]), "mature_A_release": float(probe[f"{arm}_A_mature_flux"][0]),
                           "source_A_release": float(probe[f"{arm}_S_mature_flux"][0]),
                           # Mean change of release per unit of an input shifted on each recorded state.
                           "local": {f"{out}_by_{name}": float(probe[f"{arm}_A_mature_gain_{name}"][i]) for name in names for out, i in (("A", 0), ("D", 3))},
                           "local_early": {f"{out}_by_{name}": float(probe[f"{arm}_A_early_gain_{name}"][i]) for name in names for out, i in (("A", 0), ("D", 3))},
                           "local_source_A_by_A": float(probe[f"{arm}_S_mature_gain_A"][0])}
                     for arm in ("neural", "symbolic")}
    # Response alignment over the plotted range of each evidence panel (and of the responses not drawn).
    data["alignment"] = {"D_by_D": alignment("D", "D", 4.5, 15.), "A_by_D": alignment("A", "D", 4.5, 15.),
                         "A_by_DX": alignment("A", "DX", -2.8, .8), "D_by_DX": alignment("D", "DX", -2.8, .8),
                         "A_by_A": alignment("A", "A", -.1, 1.7), "D_by_A": alignment("D", "A", -.1, 1.7),
                         "A_by_C": alignment("A", "C", .4, 2.6), "D_by_B": alignment("D", "B", 8., 16.),
                         "early_D_by_B": alignment("D", "B", 1., 6., "early_"), "early_D_by_D": alignment("D", "D", 3., 10., "early_"),
                         "early_A_by_D": alignment("A", "D", 3., 10., "early_"), "early_A_by_A": alignment("A", "A", -.1, 1.7, "early_"),
                         "source_A_by_A": alignment("A", "A", .8, 1.6, "source_")}

    # Replays --------------------------------------------------------------------------------------
    places = {"place_0.5": .5, "place_1": 1., "place_1.5": 1.5, "place_2": 2., "place_2.5": 2.5}
    conditions = ["native", "fbA_x0", "fbA_x0.5", "fbA_x2", "pulse_A", "fbA_x0_pulse", "fbA_x0.5_pulse", "fbA_x2_pulse",
                  "pulse_D", "flat_D_to_D", "flat_D_to_A", "flat_A_to_D", "flat_Dlevel_to_D", "flat_Dslope_to_D",
                  "flat_Dlevel_to_A", "flat_Dslope_to_A", *places, "source_A_off", "source_D_off", "source_off",
                  "flat_B", "flat_C", "flat_BC", "old_B", "old_C", "flat_Bslope_to_D"]
    runs = {(arm, c, s): measurements(load(arm, c, s)) for arm in ("neural", "symbolic") for c in conditions for s in SEEDS}
    rows = [dict(arm=arm, condition=condition, seed=seed, **summarize(m)) for (arm, condition, seed), m in runs.items()]

    # The reduced model on the same twelve worlds -----------------------------------------------------
    native = {s: load("neural", "native", s) for s in SEEDS}
    geo = {s: geometry(native[s]) for s in SEEDS}
    first = native[SEEDS[0]]
    live = first["cell_alive"][200].astype(bool)
    source_y = (np.arange(10) + .5)*SHEET/10
    by_lag = autocrine(np.r_[first["cell_y"][200][live], source_y], np.r_[first["cell_x"][200][live], np.full(10, SOURCE_X)], LAGS)
    kernel = by_lag/by_lag.sum()
    density = np.mean([deposit(g["x"][t][g["alive"][t]], np.ones((g["alive"][t].sum(), 1)))[0]
                       for g in geo.values() for t in range(PULSE_HOUR, HOURS)], axis=0)
    occupied = density > .5
    data["medium"] = dict(
        kernel=kernel.tolist(), excess_by_lag=by_lag.tolist(), x=XC.tolist(), density=density.tolist(),
        density_occupied=float(density[occupied].mean()), occupied_fraction=float(occupied.mean()),
        occupied_to=float(XC[occupied].max() + H/2), kappa_A=float(np.exp(-.2)/(1 - np.exp(-.2))),
        excess_by_hour=np.mean([[g["excess"][t][g["alive"][t]].mean() for t in range(HOURS)] for g in geo.values()], axis=0).tolist(),
        excess_late=float(np.mean([g["excess"][t][g["alive"][t]].mean() for g in geo.values() for t in range(PULSE_HOUR, HOURS)])),
        excess_source=float(np.mean([g["excess_s"][LATE].mean() for g in geo.values()])),
        spread_late=float(np.mean([g["spread"][LATE][:, occupied].mean() for g in geo.values()])),
        cells=np.mean([g["alive"].sum(axis=1) for g in geo.values()], axis=0).tolist(),
        length=np.mean([runs["neural", "native", s]["length"] for s in SEEDS], axis=0).tolist())
    # Check of the medium on the replays: sensed A against the width average at the cell, late hours.
    ratio = {}
    for arm in ("neural", "symbolic"):
        values = []
        for s in SEEDS:
            run = load(arm, "native", s)
            for t in range(160, 256, 8):
                keep = run["cell_alive"][t].astype(bool)
                values.append(run["cell_obs"][t][keep, 0].mean()/sense(run["profile"][t - 1, 0], run["cell_x"][t][keep]).mean())
        ratio[arm] = float(np.mean(values))
    data["medium"]["sensed_over_mean_A"] = ratio

    model = {}
    options = {"native": {}, "fbA_x0": dict(gain=0.), "fbA_x0.5": dict(gain=.5), "fbA_x2": dict(gain=2.),
               "pulse_A": dict(pulse=(0, .4)), "fbA_x0_pulse": dict(gain=0., pulse=(0, .4)),
               "fbA_x0.5_pulse": dict(gain=.5, pulse=(0, .4)), "fbA_x2_pulse": dict(gain=2., pulse=(0, .4)),
               "pulse_D": dict(pulse=(3, 3.)), "source_A_off": dict(source_a=False),
               "flat_D_to_A": dict(flat="A"), "flat_D_to_D": dict(flat="D"),
               "old_B": dict(old="B"), "old_C": dict(old="C")}
    for condition, option in options.items():
        for s in SEEDS:
            model[condition, s] = simulate(geo[s], kernel, **option)
    for condition in places:                      # the placed sheets have their own recorded positions
        for s in SEEDS:
            model[condition, s] = simulate(geometry(load("neural", condition, s)), kernel)
    rows += [dict(arm="model", condition=condition, seed=s, **summarize(m)) for (condition, s), m in model.items()]
    table = pd.DataFrame(rows)
    table.to_csv(HERE.parent/"data/104_worlds.csv", index=False)
    keep = [c for c in table.columns if c not in ("arm", "condition", "seed")]
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in keep}
                      for (arm, condition), group in table.groupby(["arm", "condition"])}

    def get(arm, condition, seed):
        return model[condition, seed] if arm == "model" else runs[arm, condition, seed]
    arms = ("neural", "symbolic", "model")

    # Profiles at matched sheet lengths ---------------------------------------------------------------
    data["by_length"] = {"length": list(LENGTHS), "relative": RELATIVE.tolist()}
    for arm in arms:
        per = {k: np.array([[at_length(get(arm, "native", s)[k], get(arm, "native", s)["length"], L) for L in LENGTHS]
                            for s in SEEDS]) for k in ("relative_A", "relative_D", "rmse", "rmse_mean", "source_mean",
                                                       "edge_mean", "D_contrast")}
        data["by_length"][arm] = {k: np.nanmean(v, axis=0).tolist() for k, v in per.items()}
        data["by_length"][arm]["rmse_worlds"] = per["rmse"].tolist()
        data["by_length"][arm]["half"] = [half_position(p) for p in np.nanmean(per["relative_A"], axis=0)]
        data["by_length"][arm]["hours"] = [float(np.mean([np.flatnonzero(get(arm, "native", s)["length"] >= L)[0]
                                                          for s in SEEDS])) for L in LENGTHS]
        data["by_length"][arm]["D_contrast_blind_worlds"] = [[float(at_length(get(arm, "flat_D_to_D", s)["D_contrast"], get(arm, "flat_D_to_D", s)["length"], L))
                                                               for L in LENGTHS] for s in SEEDS]
        data["by_length"][arm]["D_contrast_worlds"] = per["D_contrast"].tolist()
        # Error added at each length when the A and D release decisions read the B level of an old sheet.
        data["by_length"][arm]["rmse_added_old_B_worlds"] = [[float(at_length(get(arm, "old_B", s)["rmse"], get(arm, "old_B", s)["length"], L)
                                                                   - at_length(get(arm, "native", s)["rmse"], get(arm, "native", s)["length"], L))
                                                             for L in LENGTHS] for s in SEEDS]
        data["by_length"][arm]["world_D"] = [float(np.mean([at_length(get(arm, "native", s)["world"][:, 3],
                                                                      get(arm, "native", s)["length"], L) for s in SEEDS])) for L in LENGTHS]
    data["late"] = {"relative": RELATIVE.tolist(), "x": XC.tolist()}
    for arm in arms:
        data["late"][arm] = {f"relative_{l}": np.mean([get(arm, "native", s)[f"relative_{l}"][LATE].mean(axis=0) for s in SEEDS], axis=0).tolist()
                             for l in "AD"}
        for i, l in ((0, "A"), (3, "D")):
            data["late"][arm][f"profile_{l}"] = np.mean([get(arm, "native", s)["profile"][LATE, i].mean(axis=0) for s in SEEDS], axis=0).tolist()
        for condition in ("fbA_x0", "flat_D_to_A", "flat_D_to_D", "source_A_off", "place_2.5"):
            data["late"][arm][condition] = {l: np.mean([get(arm, condition, s)[f"relative_{l}"][-32:].mean(axis=0) for s in SEEDS], axis=0).tolist()
                                            for l in "AD"}
        data["late"][arm]["place_2.5_profile_D"] = np.mean([get(arm, "place_2.5", s)["profile"][-32:, 3].mean(axis=0) for s in SEEDS], axis=0).tolist()
        data["late"][arm]["tissue_release"] = np.mean([get(arm, "native", s)["flux"][LATE].sum(axis=1).mean(axis=0) for s in SEEDS], axis=0).tolist()
        data["late"][arm]["source_release"] = (10*np.mean([get(arm, "native", s)["source_flux"][LATE].mean(axis=0) for s in SEEDS], axis=0)).tolist()

    # Release per cell against position, late --------------------------------------------------------
    edges = np.linspace(0, 1, 8)
    position = {"relative": ((edges[:-1] + edges[1:])/2).tolist()}
    for arm in arms:
        acc = np.zeros((len(edges) - 1, 2))
        for s in SEEDS:
            m, g = get(arm, "native", s), geo[s]
            keep = g["alive"][LATE]
            u = ((g["x"][LATE] - SOURCE_X)/m["length"][LATE, None])[keep]
            for i in range(len(edges) - 1):
                pick = (u >= edges[i]) & (u < edges[i + 1] + (i == len(edges) - 2))
                acc[i] += [m["flux"][LATE][keep][pick, 0].mean(), m["flux"][LATE][keep][pick, 3].mean()]
        position[arm] = (acc/len(SEEDS)).T.tolist()
    data["release_by_position"] = position

    # Uniform pulses at hour 128: excess over the matched unpulsed world -------------------------------
    hours = np.arange(0, 25)
    pulse = {"hours": hours.tolist(), "passive_A": (.4*np.exp(-.2*hours)).tolist(), "passive_D": (3*np.exp(-.02*hours)).tolist()}
    pairs = (("pulse_A", "native", 0), ("fbA_x0_pulse", "fbA_x0", 0), ("fbA_x0.5_pulse", "fbA_x0.5", 0),
             ("fbA_x2_pulse", "fbA_x2", 0), ("pulse_D", "native", 3))
    for arm in arms:
        for name, base, index in pairs:
            excess = np.array([get(arm, name, s)["world"][PULSE_HOUR - 1:PULSE_HOUR + 24, index]
                               - get(arm, base, s)["world"][PULSE_HOUR - 1:PULSE_HOUR + 24, index] for s in SEEDS])
            excess[:, 0] = .4 if index == 0 else 3.             # hour 0 is the dose itself, before transport
            pulse[f"{arm}_{name}"] = excess.mean(axis=0).tolist()
            pulse[f"{arm}_{name}_worlds"] = excess[:, [5, 8, 20]].tolist()
        for name, index in (("pulse_A", 0), ("pulse_D", 3)):   # first-hour change in total tissue release
            change = [get(arm, name, s)["flux"][PULSE_HOUR].sum(axis=0) - get(arm, "native", s)["flux"][PULSE_HOUR].sum(axis=0)
                      for s in SEEDS]
            pulse[f"{arm}_{name}_release_change"] = np.array(change)[:, [0, 3]].tolist()
            if arm != "model":      # the same for the release that the commanded rates sustain
                change = [get(arm, name, s)["commanded"][PULSE_HOUR].sum(axis=0) - get(arm, "native", s)["commanded"][PULSE_HOUR].sum(axis=0)
                          for s in SEEDS]
                pulse[f"{arm}_{name}_commanded_change"] = np.array(change)[:, [0, 3]].tolist()
    data["pulse"] = pulse

    # Gain of the A feedback: steady profile and pulse relaxation ----------------------------------------
    gains = (0., .25, .5, .75, 1., 1.5, 2., 2.5)
    few = list(SEEDS)[:6]
    scan = {k: [] for k in ("rmse", "score", "source_mean", "edge_mean", "excess_5h")}
    for g in gains:
        base = [simulate(geo[s], kernel, gain=g) for s in few]
        hit = [simulate(geo[s], kernel, gain=g, pulse=(0, .4)) for s in few]
        summaries = [summarize(m) for m in base]
        for k in ("rmse", "score", "source_mean", "edge_mean"):
            scan[k].append(float(np.mean([r[k] for r in summaries])))
        scan["excess_5h"].append(float(np.mean([h["world"][PULSE_HOUR + 4, 0] - b["world"][PULSE_HOUR + 4, 0] for h, b in zip(hit, base)])))
    data["gain_scan"] = {"gain": list(gains), **scan}
    sim_gain = {"gain": [0., .5, 1., 2.]}
    for arm in arms:
        sim_gain[f"{arm}_excess_5h"] = [np.array(pulse[f"{arm}_{name}_worlds"])[:, 0].tolist()
                                        for name in ("fbA_x0_pulse", "fbA_x0.5_pulse", "pulse_A", "fbA_x2_pulse")]
        sim_gain[f"{arm}_rmse"] = [data["worlds"][f"{arm}/{name}"]["rmse"] for name in ("fbA_x0", "fbA_x0.5", "native", "fbA_x2")]
    data["gain_sim"] = sim_gain

    # Closed forms quoted in the mathematical section ---------------------------------------------------
    n, excess, kappa = data["medium"]["density_occupied"], data["medium"]["excess_late"], data["medium"]["kappa_A"]
    phi = data["medium"]["occupied_fraction"]
    analytic = {"n": n, "E": excess, "kappa": kappa, "phi": phi, "read_per_release": kappa*n + excess,
                "feedback_divisor": {arm: 1 + g*(kappa*n + excess) for arm, g in (("symbolic", GAIN["A_by_A"]), ("neural", -data["gains"]["neural"]["local"]["A_by_A"]))}}
    def excess_after(t, g, scale=1.):
        rate = n*scale*g/(1 + scale*g*excess)
        return .4*(phi*np.exp(-(.2 + rate)*t) + (1 - phi)*np.exp(-.2*t))
    analytic["pulse_rate"] = {arm: n*g/(1 + g*excess) for arm, g in (("symbolic", GAIN["A_by_A"]), ("neural", -data["gains"]["neural"]["local"]["A_by_A"]))}
    analytic["excess_5h"] = {"symbolic_gain": float(excess_after(5, GAIN["A_by_A"])), "neural_gain": float(excess_after(5, -data["gains"]["neural"]["local"]["A_by_A"])),
                             "held": float(excess_after(5, 0.)), "by_scale": [float(excess_after(5, GAIN["A_by_A"], s)) for s in gains]}
    analytic["first_hour_release_change"] = {"A_pulse_on_A": -90*GAIN["A_by_A"]*.4, "D_pulse_on_D": 90*GAIN["D_by_D"]*3, "D_pulse_on_A": 90*GAIN["A_by_D"]*3,
                                             "A_pulse_on_D": -90*GAIN["D_by_A"]*.4}
    analytic["passive_contrast"] = {"at_0.5": float(passive_contrast(.5)), "at_2.5": float(passive_contrast(2.5)),
                                    "per_unit_release": float(passive_contrast(.5, flux=1.))}
    source_d = np.zeros(GRID)
    source_d += deposit(np.full(10, SOURCE_X), np.full((10, 1), data["late"]["model"]["source_release"][3]/10))[0]
    for name, coupling in (("with_A", True), ("without_A", False)):
        d, coefficients = linear_d(density, source_d, coupling)
        at = SOURCE_X + data["worlds"]["model/native"]["length"][0]*np.array([0., 1.])
        analytic[f"linear_D_{name}"] = dict(contrast=float(np.diff(sense(d, at))[0]*-1), wall=float(d[0]), profile=d.tolist(), **coefficients)
        v, net = n*coefficients["g_x"], .02 - n*coefficients["g_d"]
        root = np.sqrt(v*v + 4*.2*net)
        analytic[f"linear_D_{name}"].update(drift=float(v), net_decay=float(net), long_length=float(.4/(root - v)), short_length=float(.4/(root + v)))
    per_cell = data["late"]["model"]["tissue_release"][3]/90
    d, _ = linear_d(density, source_d, uniform=per_cell)
    analytic["passive_D_actual"] = dict(contrast=float(-np.diff(sense(d, at))[0]), wall=float(d[0]), release_per_cell=float(per_cell), profile=d.tolist())
    analytic["transverse_variance"] = {arm: float(np.mean([load(arm, "native", s)["transverse_variance"][LATE].mean() for s in SEEDS])) for arm in ("neural", "symbolic")}
    analytic["transverse_variance"]["model"] = float(np.mean([(model["native", s]["rmse"][LATE]**2 - model["native", s]["rmse_mean"][LATE]**2).mean() for s in SEEDS]))
    data["analytic"] = analytic

    # Placement ---------------------------------------------------------------------------------------
    data["placement"] = {"start": list(places.values()),
                         **{f"{arm}_{k}": [data["worlds"][f"{arm}/{c}"][k + "_end"] for c in places]
                            for arm in arms for k in ("D_contrast", "rmse", "edge_mean", "source_mean")},
                         "passive_start": np.linspace(.5, 2.5, 21).tolist(),
                         "passive_D_contrast": [float(passive_contrast(x)) for x in np.linspace(.5, 2.5, 21)]}
    (HERE.parent/"data/104.json").write_text(json.dumps(data, indent=1) + "\n")

    pd.set_option("display.width", 250)
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print("gains", json.dumps(data["gains"], indent=1))
    print("medium", {k: (np.round(v, 3) if not isinstance(v, dict) else v) for k, v in data["medium"].items()
                     if k not in ("x", "density", "excess_by_hour", "cells", "length")})
    print(table.groupby(["condition", "arm"])[["score", "rmse", "source_mean", "edge_mean", "D_contrast", "half", "interior_drop",
                                               "tissue_D_release", "rmse_end", "D_contrast_end", "edge_mean_end", "rmse_at_2", "world_D_at_2"]].mean().round(3).to_string())
    for arm in arms:
        print(arm, "D difference by length, D release blind", np.round(np.mean(data["by_length"][arm]["D_contrast_blind_worlds"], axis=0), 2))
    for arm in arms:
        b = data["by_length"][arm]
        print(arm, "by length: rmse", np.round(b["rmse"], 3), "source", np.round(b["source_mean"], 2), "edge", np.round(b["edge_mean"], 2),
              "half", np.round(b["half"], 2), "D difference", np.round(b["D_contrast"], 2), "world D", np.round(b["world_D"], 2))
    for name, _, _ in pairs:
        print(name, {arm: np.round(np.array(pulse[f"{arm}_{name}"])[[1, 2, 5, 8, 20]], 4).tolist() for arm in arms})
    print("release change (A, D)", {k: np.round(np.mean(v, axis=0), 3).tolist() for k, v in pulse.items() if k.endswith("release_change")})
    print("gain scan", {k: np.round(v, 3).tolist() for k, v in data["gain_scan"].items()})
    print("gain sims", {k: np.round(np.mean(v, axis=1), 4).tolist() for k, v in sim_gain.items() if k != "gain"})
    print("analytic", {k: v for k, v in analytic.items() if not k.startswith("linear")})
    print("linear D", {k: {kk: vv for kk, vv in v.items() if kk != "profile"} for k, v in analytic.items() if k.startswith(("linear", "passive_D", "transverse"))})
    print("placement", {k: np.round(v, 3).tolist() for k, v in data["placement"].items() if "passive_start" not in k})
    print("late release (A, B, C, D)", {arm: (np.round(data["late"][arm]["tissue_release"], 2), np.round(data["late"][arm]["source_release"], 2)) for arm in arms})


if __name__ == "__main__":
    main()
