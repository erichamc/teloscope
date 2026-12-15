# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of axis selection and the measurements drawn on its page.

Level 1, the cell. Hourly rates follow the symbolic rule (refinements/aligned_axis_selection.py): a logistic switch
reads F(D) (A - 1.9 C + 2.52 (1 - 2 f)), with f the share of the touching neighbors' surface that shows the
inactive marker. Every cell shows a count marker at a constant level and shows the inactive marker when its
switch is off. The switch sets the co-release of A and C. D synthesis is highest while A is scarce and
sustains itself. Stores and surface markers integrate exactly within the hour.

Level 2, the medium. The cells sit on a fixed hexagonal disk. A and C reach a cell through the Green's
functions of deposition, diffusion, decay and sensing on the periodic simulation grid, K_A(tau) and
K_C(tau), cell to cell. D outranges the tissue, so every cell reads the tissue mean. Contact couples cells
closer than 0.6 with weight 1 - distance/0.6.

Level 3, the tissue. Linearizing the hourly map about the uniform state gives the return gain and the
hourly growth factor of every spatial mode (which patterns grow, how fast, and what contact and C do to
them). A population of 37 such cells gives onset time, pole contrast and their dependence on the contact
reading, on the D reading and on the timing of D. A front between an active and an inactive domain gives
the saturated pole.

Nothing here is fitted to the trained policy. Run after pages/tools/sim.py has written the replays (see
the page docstring; neural replays under <raw>, symbolic replays under <raw>/aligned): writes
pages/data/009.json and pages/data/009_worlds.csv.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/009"
FOLDER = {"neural": RAW, "symbolic": RAW/"aligned"}          # symbolic replays of refinements/aligned_axis_selection.py
SEEDS = range(81101, 81125)
SIDE, GRID = 10., 64
H = SIDE/GRID
FIELD = {"A": (.02, .2), "C": (.2, .2), "D": (.2, .02)}      # diffusion (length^2/h), decay (1/h)
REACH = .6                                                    # two radii of 0.25 plus a pad of 0.1
E1, E2 = np.exp(-1.), np.exp(-2.)
PHI, PHI2 = 1 - E1, (1 - E2)/2                                # release fraction of a store with loss 1 or 2 per h
WEIGHT_C, WEIGHT_M = 1.9, 2.52
COUNT = .5                                                    # display of the count marker (an inactive cell displays 1)
CONTACT_SCALES = (0., .25, .5, .75, 1., 1.5)
D_SCALES = (.25, .5, 1., 2., 4.)
MARKER_SCALES = (.5, 1.)                                      # D as read by the marker commands


# Level 2: the medium ---------------------------------------------------------------------------

def stencil(positions):
    """Bilinear weights of each cell on the periodic grid (deposition and sensing), cells x grid x grid."""
    g = positions/H - .5
    low = np.floor(g).astype(int)
    f = g - low
    out = np.zeros((len(positions), GRID, GRID))
    for dy in (0, 1):
        for dx in (0, 1):
            w = (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1])
            np.add.at(out, (np.arange(len(positions)), (low[:, 0] + dy) % GRID, (low[:, 1] + dx) % GRID), w)
    return out


def transport(ligand):
    """Fourier multiplier of one hour of diffusion and decay on the grid."""
    diffusion, decay = FIELD[ligand]
    mu = 2 - 2*np.cos(2*np.pi*np.fft.fftfreq(GRID))
    return np.exp(-(diffusion*(mu[:, None] + mu[None, :])/H**2 + decay))


def kernels(positions, ligand, lags):
    """K[tau-1, i, j]: level cell i senses tau hours after cell j released one unit."""
    marks = stencil(positions)
    flat = marks.reshape(len(positions), -1)
    factor = transport(ligand)
    field = np.fft.fft2(marks/H**2)
    out = []
    for _ in range(lags):
        field = field*factor
        out.append(flat @ np.fft.ifft2(field).real.reshape(len(positions), -1).T)
    return np.array(out)


def pulse_levels(positions, hours):
    """Tissue-mean D sensed 0, 1, ... hours after the rescue pulse (peak 4, width 1.5, centered)."""
    coordinate = (np.arange(GRID) + .5)*H - SIDE/2
    field = 4*np.exp(-(coordinate[:, None]**2 + coordinate[None, :]**2)/(2*1.5**2))
    marks, factor, out = stencil(positions), transport("D"), []
    for _ in range(hours):
        out.append(float(np.mean(np.tensordot(marks, field, 2))))
        field = np.fft.ifft2(np.fft.fft2(field)*factor).real
    return np.array(out)


class Medium:
    def __init__(self, positions, lags=60, hours=192):
        self.positions = positions = np.asarray(positions, float)
        self.n = len(positions)
        self.KA, self.KC = kernels(positions, "A", lags), kernels(positions, "C", lags)
        self.kD = kernels(positions, "D", hours).sum(axis=2).mean(axis=1)       # tissue mean per unit from every cell
        distance = np.linalg.norm(positions[:, None] - positions[None], axis=2)
        self.omega = np.where((distance > 0) & (distance < REACH), 1 - distance/REACH, 0.)
        self.W = self.omega/self.omega.sum(axis=1, keepdims=True)
        self.xy = positions - positions.mean(axis=0)
        self.pulse = pulse_levels(positions, hours)


def pole_contrast(xy, values):
    """The task's pole contrast: mean A at the high pole minus the low pole along the fitted axis."""
    n = len(xy)
    covariance = xy.T @ xy/n + .04*np.eye(2)
    centered = values - values.mean()
    axis = np.linalg.solve(covariance, (centered[:, None]*xy).mean(axis=0))
    director = axis/np.sqrt((axis**2).sum() + 1e-4)
    raw = xy @ director
    axial = raw/np.sqrt((raw**2).mean() + .04)
    high, low = expit((axial - .7)/.18), expit((-axial - .7)/.18)
    return max(float((high*values).sum()/high.sum() - (low*values).sum()/low.sum()), 0.)


# Level 1: the cell -----------------------------------------------------------------------------

def gain(d):
    """F(D): the multiplier that D applies to the switch and to the release of an active cell."""
    d = np.asarray(d, float)
    return 1 + 1.4*(d**3/(1.1**3 + d**3))/(1 + (d/4.)**4)


def rule(share, a, c, d, true_a, true_d, xi):
    """Symbolic rule. share (of inactive neighbors), a, c, d are what the switch reads. The D source reads true_a and true_d."""
    f = gain(d)
    active = expit(.8*f*(a - WEIGHT_C*c + WEIGHT_M*(1 - 2*share)) + (.28 + np.exp(-d))*xi)
    competence = expit(10*(d - .5))
    responsive = competence + (1 - competence)*np.exp(-a/.4)
    source = .14 + (.02 + .36*f*active - .14)*(.25 + .75*responsive)
    d_source = .001 + .48*expit(6*(.55 - true_a)) + .35*expit(10*(true_d - .5))
    return active, source, d_source


# Level 3: a population of rule-following cells ---------------------------------------------------

def simulate(medium, hours=192, seed=0, condition="native"):
    """37 cells that follow the rule and exchange A and C through the kernels, D through the tissue mean.

    Conditions are those of pages/analysis/study_axis_selection.py. Returns hourly series: the pole contrast of the A
    the cells sense next, per-cell release, the tissue-mean D and the active fraction.
    """
    rng = np.random.default_rng(seed)
    n, lags = medium.n, len(medium.KA)
    past = np.zeros((lags, n))                    # A (= C) released tau hours ago, newest first
    past_d = np.zeros(len(medium.kD))
    store, store_d = np.zeros(n), 0.
    surface = np.zeros((n, 2))
    rows = []
    kind, _, value = condition.partition("_x") if "_x" in condition else (condition, "", "")
    for t in range(hours):
        a = np.einsum("tij,tj->i", medium.KA, past)
        c = np.einsum("tij,tj->i", medium.KC, past)
        d = float(medium.kD[:len(past_d)] @ past_d)
        if condition == "D_rescue8" and t >= 8:
            d += medium.pulse[t - 8]
        touch = medium.omega @ surface                                  # contact sums: neighbor count, inactive marker
        read = dict(A=a.copy(), C=c.copy(), D=np.full(n, d), contact=touch.copy())
        marker_d = read["D"]                                            # D as read by the marker commands
        if condition.startswith("only_surface_scale_D_"):
            marker_d = read["D"]*float(condition[21:])
        elif condition in ("flat_contactA", "flat_contactB"):
            column = "AB".index(condition[-1])
            read["contact"][:, column] = read["contact"][:, column].mean()
        elif condition.startswith("flat_") or value:
            name = condition[5:] if condition.startswith("flat_") else kind
            scale = float(value) if value else 0.
            mean = read[name].mean(axis=0, keepdims=True)
            read[name] = np.maximum(mean + scale*(read[name] - mean), 0.)
        elif condition.startswith("hold_"):
            _, name, level = condition.split("_")
            if name in read:
                read[name] = np.full(n, float(level))
        elif condition.startswith("scale_D_"):
            read["D"] = read["D"]*float(condition[8:])
        if not condition.startswith("only_surface"):
            marker_d = read["D"]
        count, inactive = read["contact"].T
        share = np.where(count > 0, inactive/np.maximum(count/COUNT, 1e-6), .5)
        xi = rng.standard_normal(n)
        active, source, d_source = rule(share, read["A"], read["C"], read["D"], a, d, xi)
        shown = active                                                  # the state that the marker commands compute
        if condition.startswith("only_surface"):
            shown = rule(share, read["A"], read["C"], marker_d, a, d, xi)[0]
        released = PHI*store + (1 - PHI)*source
        store = store*E1 + source*(1 - E1)
        surface = surface*E1 + np.column_stack([np.full(n, COUNT), 1 - shown])*(1 - E1)
        if condition in ("D_off_early", "D_rescue8") and t < 8:
            released_d, store_d = 0., store_d*E1 + d_source.mean()*(1 - E1)
        else:
            released_d = PHI2*store_d + d_source.mean()/2*(1 - PHI2)
            store_d = store_d*E2 + d_source.mean()/2*(1 - E2)
        past = np.vstack([released, past[:-1]])
        past_d = np.r_[released_d, past_d[:-1]]
        sensed = np.einsum("tij,tj->i", medium.KA, past)
        rows.append(dict(pole_contrast=pole_contrast(medium.xy, sensed), release=released, D=d,
                         active=float(active.mean()), sensed_A=a))
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


# Level 3: linear theory --------------------------------------------------------------------------

def return_operator(medium, growth=1., f=1., active=.5, responsive=1., contact=1., weight_c=WEIGHT_C, noise=.28):
    """Hourly return of a small activity pattern that grows by `growth` per hour (1: steady return).

    A pattern v of activity changes release by 0.36 F P v. The stores pass it on with transfer rho, the
    medium with the discounted Green's functions, the markers with transfer eta, and the switch answers
    with slope 0.8 F a(1-a), softened by the rule's own noise. `contact` scales contact differences.
    """
    eta = (1 - E1)/(growth - E1)
    rho = PHI*eta + 1 - PHI
    discount = growth**-np.arange(1., len(medium.KA) + 1)
    fields = np.tensordot(discount, medium.KA - weight_c*medium.KC, 1)
    slope = .8*f*active*(1 - active)/np.sqrt(1 + np.pi*noise**2/8)
    return slope*(.36*f*(.25 + .75*responsive)*rho*fields + contact*2*WEIGHT_M*eta*medium.W)


def harmonic(medium, vector):
    """Angular order of a mode on the disk: 0 uniform or radial, 1 dipole, 2 quadrupole, ..."""
    angle = np.arctan2(medium.xy[:, 0], medium.xy[:, 1])
    radius = np.linalg.norm(medium.xy, axis=1) > 1e-6
    power = [abs(vector.sum())**2] + [abs(np.sum(vector*np.exp(1j*m*angle)*radius))**2 for m in range(1, 5)]
    return int(np.argmax(power))


def spectrum(medium, **kwargs):
    """Eigenvalues (descending) of the return operator, the angular order of each mode, and the modes."""
    values, vectors = np.linalg.eig(return_operator(medium, **kwargs))
    order = np.argsort(-values.real)
    vectors = vectors.real[:, order]
    return values.real[order], [harmonic(medium, vectors[:, i]) for i in range(len(order))], vectors


def mode_gain(medium, order, **kwargs):
    """Largest return gain among modes of one angular order."""
    values, orders, _ = spectrum(medium, **kwargs)
    return max(v for v, m in zip(values, orders) if m == order)


def growth_factor(medium, order=1, **kwargs):
    """Hourly growth factor of the leading mode of one angular order: the growth at which its return is 1."""
    f = lambda g: mode_gain(medium, order, growth=g, **kwargs) - 1
    if f(.45) < 0:
        return np.nan
    return brentq(f, .45, 8.)


def onset(contrast):
    """First of three consecutive hours with pole contrast of at least 2 (hours counted from 1)."""
    ok = np.asarray(contrast) >= 2
    run = ok[:-2] & ok[1:-1] & ok[2:]
    return float(np.argmax(run) + 1) if run.any() else np.nan


# Measurements and collection -------------------------------------------------------------------

CONDITIONS = ["native", "flat_A", "flat_C", "hold_C_1.5", "hold_C_0", "flat_contact", "flat_contactA", "flat_contactB",
              "flat_D", *(f"contact_x{s:g}" for s in CONTACT_SCALES if s not in (0., 1.)),
              *(f"scale_D_{s:g}" for s in D_SCALES if s != 1.),
              *(f"only_surface_scale_D_{s:g}" for s in MARKER_SCALES if s != 1.), "D_off_early", "D_rescue8",
              "dsource_hold_A_0", "dsource_hold_D_0", "dsource_flat_A", "hold_B_0",
              *(f"hold_D_{s:g}" for s in (.3, 1, 2.5, 5, 8))]
MODEL_CONDITIONS = [c for c in CONDITIONS if not c.startswith(("dsource", "hold_B"))]
MODEL_CONTACT = (0., .25, .5, .625, .75, .875, 1., 1.25, 1.5)
MODEL_D = (.25, .35, .5, .7, 1., 1.4, 2., 2.8, 4.)


def purity(xy, values):
    """The task's dipole share: the first angular harmonic of sensed A against the first three."""
    centered = values - values.mean()
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    scale = np.abs(centered).sum() + 1e-4
    power = [np.abs(np.sum(centered*np.exp(1j*m*angle)))**2/scale**2 for m in (1, 2, 3)]
    return float(power[0]/(sum(power) + .02))


def dipole(xy, release):
    """Dipole amplitude of a per-cell quantity: the length of its first moment along unit-variance axes."""
    unit = xy/np.sqrt((xy**2).mean(axis=0))
    centered = release - release.mean(axis=-1, keepdims=True)
    return np.linalg.norm(centered @ unit/len(unit), axis=-1)


def summary(contrast, share, extra=None):
    row = dict(onset=onset(contrast), early=float(np.mean(contrast[8:24])), late=float(np.mean(contrast[96:])),
               purity=float(np.mean(share[96:])))
    row.update(extra or {})
    return row


def load(arm, condition, seed):
    with np.load(FOLDER[arm]/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def median_onset(values):
    """Median over worlds, counting a world without a pole as later than every other."""
    return float(np.median(np.where(np.isnan(values), np.inf, values)))


FRACTIONS = (.1, .15, .2, .25, .3, .35, .4, .45, .5, .55, .6, .7)


def front(medium):
    """A straight front across the disk: A - 1.9 C on its two sides and the pole contrast per unit release."""
    ga, gc = medium.KA.sum(axis=0), medium.KC.sum(axis=0)
    rows = []
    for fraction in FRACTIONS:
        for angle in np.linspace(0, np.pi, 24, endpoint=False):
            along = medium.xy @ np.array([np.sin(angle), np.cos(angle)])
            cut = np.quantile(along, 1 - fraction)
            on = (along > cut).astype(float)
            drive = (ga - WEIGHT_C*gc) @ on
            near = np.abs(along - cut) < .3
            if (near & (on > 0)).any() and (near & (on == 0)).any():
                rows.append((fraction, on.mean(), pole_contrast(medium.xy, ga @ on), drive[near & (on > 0)].mean(),
                             drive[near & (on == 0)].mean()))
    rows = np.array(rows)
    kept = [f for f in FRACTIONS if (rows[:, 0] == f).any()]       # a cut that leaves no cell beside it is skipped
    out = {k: [float(rows[rows[:, 0] == f][:, i].mean()) for f in kept]
           for i, k in ((1, "fraction"), (2, "contrast_per_unit"), (3, "drive_active_side"), (4, "drive_inactive_side"))}
    # The front rests where the two sides mirror each other: the active fraction at which the sum is zero.
    out["balance"] = (np.array(out["drive_active_side"]) + np.array(out["drive_inactive_side"])).tolist()
    out["resting_fraction"] = float(np.interp(0., -np.array(out["balance"]), out["fraction"]))
    out["gamma"] = float(np.interp(out["resting_fraction"], out["fraction"], out["contrast_per_unit"]))
    return out


def tidy(item):
    """Round numbers to five significant figures to keep the versioned file small."""
    if isinstance(item, dict):
        return {k: tidy(v) for k, v in item.items()}
    if isinstance(item, (list, tuple)):
        return [tidy(v) for v in item]
    if isinstance(item, (float, np.floating)):
        return float(f"{item:.5g}")
    return int(item) if isinstance(item, np.integer) else item


def main():
    data = {}
    probe = np.load(RAW/"aligned/probe.npz")
    names = list(probe["outputs"])
    column = lambda arm, axis, output: probe[f"{arm}_onset_by_{axis}"][:, names.index(output)].tolist()
    gain_a = probe["grid_gain_A"].tolist()
    lo, hi = gain_a.index(1.), gain_a.index(6.)
    data["dose"] = {f"grid_{axis}": probe[f"grid_{axis}"].tolist() for axis in ("A", "C", "D", "B", "contactA", "contactB")}
    data["dose"]["grid_gain_D"] = probe["grid_gain_D"].tolist()
    data["dose"]["contact_scale"] = {arm: {axis: float(probe[f"{arm}_scale_{axis}"]) for axis in ("contactA", "contactB")}
                                     for arm in ("neural", "symbolic")}
    shape = lambda values, i: (np.asarray(values)/np.asarray(values)[i]).tolist()
    for arm in ("neural", "symbolic", "shared"):
        table = probe[f"{arm}_onset_by_D_and_A"][:, :, 0]
        data["dose"][arm] = dict(
            release_by_A=column(arm, "A", "release_A"), release_C_by_A=column(arm, "A", "release_C"),
            release_by_C=column(arm, "C", "release_A"), release_by_contactB=column(arm, "contactB", "release_A"),
            release_by_contactA=column(arm, "contactA", "release_A"), release_by_B=column(arm, "B", "release_A"),
            release_by_D=column(arm, "D", "release_A"), D_release_by_A=column(arm, "A", "release_D"),
            D_release_by_D=column(arm, "D", "release_D"), markerB_level_by_A=column(arm, "A", "surface_B"),
            markerA_by_A=column(arm, "A", "surface_A"), gain_by_D=((table[:, hi] - table[:, lo])/5).tolist(),
            markerB_by_D=shape(column(arm, "D", "surface_B"), 0), markerB_by_A=shape(column(arm, "A", "surface_B"), 0),
            markerA_shape_by_A=shape(column(arm, "A", "surface_A"), 0),
            late_markerB_by_D=shape(probe[f"{arm}_late_by_D"][:, names.index("surface_B")], 0),
            late_release_by_C=probe[f"{arm}_late_by_C"][:, 0].tolist(),
            late_gain_by_D=((probe[f"{arm}_late_by_D_and_A"][:, hi, 0] - probe[f"{arm}_late_by_D_and_A"][:, lo, 0])/5).tolist(),
            natural=probe[f"{arm}_onset_states"].mean(axis=0).tolist())

    # Tissues: one row per arm, condition and world.
    rows, series = [], {}
    medium = None
    for arm in ("neural", "symbolic"):
        for condition in CONDITIONS:
            native = []
            for seed in SEEDS:
                run = load(arm, condition, seed)
                xy = run["pos"][0] - run["pos"][0].mean(axis=0)
                if medium is None:
                    medium = Medium(run["pos"][0])
                obs, flux = run["obs"].astype(float), run["flux"].astype(float)
                release = flux[:, :, 0]
                top = release.max(axis=1, keepdims=True)
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 **summary(run["pole_contrast"], run["purity"], dict(
                                     D_early=float(obs[8:24, :, 5].mean()), D_late=float(obs[96:, :, 5].mean()),
                                     release_late=float(release[96:].mean()),
                                     source_fraction=float((release[96:] > .5*top[96:]).mean())))))
                if condition == "native":
                    native.append(dict(contrast=run["pole_contrast"], purity=run["purity"],
                                       dipole=dipole(xy, release), D=obs[:, :, 5].mean(axis=1),
                                       release=release.mean(axis=1)))
            if condition == "native":
                series[arm] = {k: np.median([w[k] for w in native], axis=0).tolist() for k in native[0]}
    worlds = pd.DataFrame(rows)

    # Level 2 checked on the replays: sensed A and C from the release history, and D as a tissue mean.
    checks = {}
    for arm in ("neural", "symbolic"):
        r2 = dict(A=[], C=[], D=[], D_spread=[])
        for seed in list(SEEDS)[:6]:
            run = load(arm, "native", seed)
            local = Medium(run["pos"][0])
            flux, obs = run["flux"].astype(float), run["obs"].astype(float)
            for name, col, kernel in (("A", 2, local.KA), ("C", 4, local.KC)):
                q = flux[:, :, "ABCD".index(name)]
                pred = np.array([np.einsum("tij,tj->i", kernel[:min(t, len(kernel))], q[t - 1::-1][:len(kernel)])
                                 if t else np.zeros(local.n) for t in range(len(q))])
                r2[name].append(1 - np.var(pred[2:] - obs[2:, :, col])/np.var(obs[2:, :, col]))
            qd = flux[:, :, 3].mean(axis=1)
            pred = np.array([local.kD[:t] @ qd[t - 1::-1][:t] if t else 0. for t in range(len(qd))])
            level = obs[:, :, 5].mean(axis=1)
            r2["D"].append(np.sqrt(np.mean((pred[2:] - level[2:])**2))/level[2:].mean())
            r2["D_spread"].append(np.mean(obs[24:, :, 5].std(axis=1)/obs[24:, :, 5].mean(axis=1)))
        checks[arm] = {k: float(np.mean(v)) for k, v in r2.items()}

    # Level 3: the population of rule-following cells under the same conditions.
    scans = sorted(set(MODEL_CONDITIONS) | {f"contact_x{s:g}" for s in MODEL_CONTACT if s != 1.}
                   | {f"scale_D_{s:g}" for s in MODEL_D if s != 1.})
    native = []
    for condition in scans:
        for seed in range(len(SEEDS)):
            run = simulate(medium, seed=seed, condition=condition)
            share = np.array([purity(medium.xy, a) for a in np.r_[run["sensed_A"][1:], run["sensed_A"][-1:]]])
            rows.append(dict(arm="model", condition=condition, seed=seed, score=np.nan,
                             **summary(run["pole_contrast"], share, dict(
                                 D_early=float(run["D"][8:24].mean()), D_late=float(run["D"][96:].mean()),
                                 release_late=float(run["release"][96:].mean()),
                                 source_fraction=float(run["active"][96:].mean())))))
            if condition == "native":
                native.append(dict(contrast=run["pole_contrast"], purity=share, dipole=dipole(medium.xy, run["release"]),
                                   D=run["D"], release=run["release"].mean(axis=1), active=run["active"]))
    series["model"] = {k: np.median([w[k] for w in native], axis=0).tolist() for k in native[0]}
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/009_worlds.csv", index=False)
    keys = ("score", "onset", "early", "late", "purity", "D_early", "D_late", "release_late", "source_fraction")
    data["worlds"] = {f"{arm}/{condition}": {k: [None if np.isnan(v) else float(v) for v in group[k]] for k in keys}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}
    data["series"] = series

    # Level 3: linear theory at the mature state and along the first hours of the uniform state.
    mature = dict(f=1., active=.5)
    orders = (0, 1, 2, 3)
    theory = dict(
        orders=list(orders),
        gain_A=[mode_gain(medium, m, weight_c=0., contact=0., **mature) for m in orders],
        gain_A_C=[mode_gain(medium, m, contact=0., **mature) for m in orders],
        gain_A_C_contact=[mode_gain(medium, m, **mature) for m in orders],
        gain_A_contact=[mode_gain(medium, m, weight_c=0., **mature) for m in orders],
        uniform_A=float(medium.KA.sum(axis=(0, 2)).mean()), uniform_C=float(medium.KC.sum(axis=(0, 2)).mean()),
        own_A=float(np.diag(medium.KA.sum(axis=0)).mean()),
        contact_scale=list(MODEL_CONTACT),
        dipole_gain_by_contact=[mode_gain(medium, 1, contact=s, **mature) for s in MODEL_CONTACT])
    values, harmonics, vectors = spectrum(medium, **mature)
    basis, _ = np.linalg.qr(medium.xy)
    theory["leading"] = dict(gains=values[:6].tolist(), orders=harmonics[:6],
                             coordinate_share=float(((basis.T @ (vectors[:, 0]/np.linalg.norm(vectors[:, 0])))**2).sum()))
    theory["contact_threshold"] = float(np.interp(1., theory["dipole_gain_by_contact"], MODEL_CONTACT))
    # Growth along the first hours: gain, active fraction and noise from the model's own uniform state.
    d, a = np.array(series["model"]["D"]), np.array(series["model"]["active"])
    hours = range(1, 7)
    theory["growth_hours"] = list(hours)
    theory["growth_F"] = [float(gain(d[t])) for t in hours]
    theory["growth_by_order"] = {str(m): [growth_factor(medium, m, f=float(gain(d[t])), active=float(a[t]),
                                                         noise=float(.28 + np.exp(-d[t]))) for t in hours] for m in orders}
    theory["window"] = {str(m): growth_factor(medium, m, f=float(gain(2.)), active=.4) for m in orders}
    theory["front"] = front(medium)
    late_d = {arm: float(np.mean(data["worlds"][f"{arm}/native"]["D_late"])) for arm in ("neural", "symbolic", "model")}
    theory["late_D"] = late_d
    theory["front_contrast"] = float(.36*gain(late_d["model"])*theory["front"]["gamma"])
    theory["front_contrast_by_D_scale"] = [float(.36*gain(s*late_d["model"])*theory["front"]["gamma"]) for s in MODEL_D]
    theory["D_scale"] = list(MODEL_D)
    data["theory"] = theory
    data["medium"] = dict(checks=checks, cells=medium.n, spacing=float(np.sort(np.linalg.norm(
        medium.positions[:, None] - medium.positions[None], axis=2), axis=1)[:, 1].mean()),
        radius=float(np.linalg.norm(medium.xy, axis=1).max()), contact_weight=float(medium.omega.max()),
        kD=medium.kD[:24].tolist(), pulse=medium.pulse[:24].tolist(),
        lengths={k: float(np.sqrt(v[0]/v[1])) for k, v in FIELD.items()})
    (HERE.parent/"data/009.json").write_text(json.dumps(tidy(data)) + "\n")

    table = worlds.assign(formed=worlds.onset.notna())
    out = table.groupby(["arm", "condition"]).agg(score=("score", "mean"), onset=("onset", median_onset),
                                                    formed=("formed", "sum"), early=("early", "mean"), late=("late", "mean"),
                                                    late_median=("late", "median"), purity=("purity", "mean"),
                                                    D_late=("D_late", "mean"), sources=("source_fraction", "mean"))
    print(out.round(3).to_string())
    print("checks", checks)
    print("theory", {k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in theory.items()})
    for arm in ("neural", "symbolic", "model"):
        amp = np.array(series[arm]["dipole"])
        print(arm, "dipole amplitude h1-h8", np.round(amp[1:9], 4), "factor per hour h1-h4", round((amp[4]/amp[1])**(1/3), 2))


if __name__ == "__main__":
    main()
