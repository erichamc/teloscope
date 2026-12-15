# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of the scale-invariant A patch and the measurements drawn on its page.

Level 1, the cell. Hourly secretion follows the symbolic rule (refinements/aligned_scale_invariant_morphogen.py). Sensed D
raises the secretion of B and of D along saturating curves (the relay). While D < 0.5 every cell secretes
A at clip[0.066 + 0.35 (1.1 - A), 0, 1]/1.01. Afterwards the cell forms the balance
u = B + 4.2 C - 2.2 D - 1.8 |grad B| - 8.5 |grad D| and the switch T = 1/(1 + exp(-(u + 5)/5)), secretes A
at 0.16 T max(0, 1 - A/1.6), and lowers its D secretion by the factor 1 - 0.35 T. Stores release what the
rule prescribes within the hour.

Level 2, the medium. The four ligands diffuse and decay on the periodic 10 x 10 world with the
simulator's exact hourly propagator. B has a range of 1.0, D of 3.2 and A of 0.32. Nothing is taken up.

Level 3, the colony. Cells are replaced by a uniform disk of secreting tissue: N(t) cells within radius
R(t), with R^2 = 2 r_g^2 + r_cell^2 from the recorded radius of gyration. Division and packing do not
depend on the ligands, so N(t) and r_g(t) are the same in every arm and are taken from the replays.
Each grid cell of the disk applies the symbolic rule to the fields it holds. The model gives the hour
and colony size at which D takes off, the B and D profiles, the radius of the A patch, the A level in
its core and the refill after a washout. Steady states at fixed colony size give the size relation.

The reduced model has no parameter of its own. The constants of the symbolic rule were set from probes of
the trained policy's cell-level responses (refinements/aligned_scale_invariant_morphogen.md), not from any tissue. Run after
pages/tools/sim.py has written the replays and the probe (see the page docstring; the symbolic arm is read
import os
from <raw>/aligned): writes pages/data/023.json and pages/data/023_worlds.csv.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import i0, i1, j0, j1, k0, k1

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BIOMARL_CHECKOUT", HERE.parents[5] / "biomarl"))   # the BioMARL checkout, which holds the raw output
RAW = ROOT / "analysis_outputs/survey_mechanism_pages/023"
FOLDER = {"neural": RAW, "symbolic": RAW / "aligned"}       # replays of the trained policy and of the revised rule
SEEDS = range(67201, 67213)
SIDE, GRID = 10., 64
H = SIDE/GRID
FIELD = {"A": (.02, .2), "B": (.02, .02), "C": (.2, .2), "D": (.2, .02)}      # diffusion, decay per hour
CELL_RADIUS, BINS, WIDTH = .25, 40, .125
LATE = slice(208, 256)
CAPS = (8, 16, 24, 32, 48, 64, 96)
B_SCALES = (.6, .8, .9, 1., 1.1, 1.25, 1.5, 2.)
D_SCALES = (.5, .7, .8, .9, 1., 1.1, 1.25, 1.5)
SLOPE_SCALES = (0., .5, 1., 2.)
C_SCALES = (0., .5, 1., 2.)
# Constants of the symbolic rule
AMPLITUDE, CEILING = .16, 1.6
C_WEIGHT, D_WEIGHT, B_SLOPE_WEIGHT, D_SLOPE_WEIGHT = 4.2, 2.2, 1.8, 8.5
SWITCH_HALF, SWITCH_WIDTH, DENT, RELAY_START = -5., 5., .35, .5
RELAY_GAIN = .214/1.35

_theta = 2*np.pi*np.arange(GRID)/GRID
_laplace = (4 - 2*np.cos(_theta)[:, None] - 2*np.cos(_theta)[None, :])/H**2
STEP = {name: np.exp(-(diffusion*_laplace + decay)) for name, (diffusion, decay) in FIELD.items()}
_axis = (np.arange(GRID) + .5)*H
DISTANCE = np.hypot(_axis[:, None] - SIDE/2, _axis[None, :] - SIDE/2)
RING = np.clip((DISTANCE/WIDTH).astype(int), 0, BINS - 1)
RING_AREA = np.bincount(RING.ravel(), minlength=BINS).astype(float)
RADII = (np.arange(BINS) + .5)*WIDTH


def transport(field, ligand):
    """One hour of diffusion and decay on the periodic grid (the simulator's exact step)."""
    return np.maximum(np.fft.ifft2(np.fft.fft2(field)*STEP[ligand]).real, 0.)


def slope(field):
    """Magnitude of the central-difference gradient that a cell senses."""
    dy = (np.roll(field, -1, 0) - np.roll(field, 1, 0))/(2*H)
    dx = (np.roll(field, -1, 1) - np.roll(field, 1, 1))/(2*H)
    return np.hypot(dy, dx)


def rings(field):
    return np.bincount(RING.ravel(), field.ravel(), minlength=BINS)/RING_AREA


def core(profile, bins=7):
    """Area-weighted mean of a ring profile within bins*0.125 of the center."""
    return float((profile[:bins]*RING_AREA[:bins]).sum()/RING_AREA[:bins].sum())


def relay(c, d):
    """Secretion of B and of D per cell-hour against sensed D (and a small C term), before the patch lowers D."""
    mature = np.clip(c - 1.5, -1., 1.)*d/(d + 3.)
    return .004 + .212*d/(d + .70) + .010*mature, .0004 + .214*d/(d + 1.35) + .010*mature


def levels(b, c, d):
    """The part of the balance set by the three levels."""
    return b + C_WEIGHT*c - D_WEIGHT*d


def balance(b, c, d, slope_b, slope_d):
    """What favors A secretion (B and C) minus what opposes it (D and the slopes of B and D)."""
    return levels(b, c, d) - B_SLOPE_WEIGHT*slope_b - D_SLOPE_WEIGHT*slope_d


def switch(u):
    """The fraction of full A secretion that a balance u permits."""
    return 1./(1. + np.exp(-np.clip((u - SWITCH_HALF)/SWITCH_WIDTH, -50., 50.)))


def colony(count, radius, *, read_b=1., read_c=1., read_d=1., read_slope=1., wash=None, relay_on=True, dent=True,
           hours=None):
    """Hourly series of a uniform disk of tissue that follows the symbolic rule.

    count and radius are hourly cell number and disk radius. read_b, read_c and read_d multiply the B, C and
    D readings (level and slope) of the A decision, read_slope multiplies the B and D slopes only. The D
    secretion decision always reads the true fields. wash removes extracellular A before the decision at
    that hour. dent=False leaves D secretion at the relay rate in every cell.
    """
    hours = len(count) if hours is None else hours
    fields = {name: np.zeros((GRID, GRID)) for name in "ABCD"}
    rows = []
    for t in range(hours):
        if wash == t:
            fields["A"][:] = 0.
        inside = np.clip((radius[t] - DISTANCE)/H + .5, 0., 1.)
        density = inside*count[t]/max(inside.sum()*H**2, 1e-9)
        a, b, c, d = (fields[name] for name in "ABCD")
        slope_b, slope_d = slope(b), slope(d)
        u = balance(b, c, d, slope_b, slope_d)
        permit = switch(u)
        read = switch(balance(read_b*b, read_c*c, read_d*d, read_slope*read_b*slope_b, read_slope*read_d*slope_d))
        make_b, make_d = relay(c, d if relay_on else 0.*d)
        if dent and relay_on:
            make_d = make_d*(1. - DENT*np.where(d >= RELAY_START, permit, 0.))
        early = np.clip(.066 + .35*(1.1 - a), 0., 1.)/1.01
        mature = AMPLITUDE*read*np.clip(1. - a/CEILING, 0., 1.)
        release = np.where(read_d*d >= RELAY_START, mature, early)
        for name, amount in (("A", release), ("B", make_b), ("C", .15), ("D", make_d)):
            fields[name] = transport(fields[name] + density*amount, name)
        profile = {name: rings(fields[name]) for name in "ABCD"}
        rows.append(dict(r50=np.sqrt((fields["A"] > .5).sum()*H**2/np.pi), core_A=core(profile["A"]),
                         core_B=core(profile["B"], 4), core_D=core(profile["D"], 4),
                         producers=np.sqrt(((read > .5)*(read_d*d >= RELAY_START)*inside).sum()*H**2/np.pi),
                         secretion_A=float((release*density).sum()/max(density.sum(), 1e-9)),
                         profile_A=profile["A"], profile_B=profile["B"], profile_C=profile["C"], profile_D=profile["D"],
                         profile_T=rings(permit*(inside > .5)), profile_u=rings(u), profile_levels=rings(levels(b, c, d)),
                         profile_slope_B=rings(slope_b), profile_slope_D=rings(slope_d),
                         profile_make_D=rings(make_d*(inside > .5))))
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def steady(count, density, **kwargs):
    """The colony held at a fixed cell number until the fields settle (600 h)."""
    radius = np.sqrt(count/(np.pi*density) + CELL_RADIUS**2)
    run = colony(np.full(600, count), np.full(600, radius), **kwargs)
    return {key: values[-1] for key, values in run.items()} | {"radius": radius}


def disk_profile(r, radius, length):
    """Steady level, per unit of n q / decay, around a uniform disk source in the open plane."""
    r = np.asarray(r, float)
    x = radius/length
    return np.where(r <= radius, 1 - x*k1(x)*i0(np.minimum(r, radius)/length), x*i1(x)*k0(np.maximum(r, radius)/length))


def relay_rate(radius, density, gain=RELAY_GAIN):
    """Growth rate per hour of a small D field fed by a disk of relaying tissue in the open plane.

    Inside the disk dD/dt = D_D lap D + (n g - mu) D, outside dD/dt = D_D lap D - mu D. The fastest radial
    mode is J0(k r) inside and K0(kappa r) outside, matched in value and slope at the disk edge.
    """
    diffusion, decay = FIELD["D"]

    def mismatch(rate):
        k = np.sqrt((density*gain - decay - rate)/diffusion)
        kappa = np.sqrt((decay + rate)/diffusion)
        return k*radius*j1(k*radius)*k0(kappa*radius) - kappa*radius*k1(kappa*radius)*j0(k*radius)

    top = density*gain - decay
    grid = np.linspace(-decay + 1e-6, top - 1e-6, 4000)
    values = np.array([mismatch(rate) for rate in grid])
    change = np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]
    return float(brentq(mismatch, grid[change[-1]], grid[change[-1] + 1])) if len(change) else float(-decay)


def load(arm, condition, seed):
    with np.load(FOLDER[arm]/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def geometry(run):
    """Hourly cell number and disk radius of a replay (state before each decision)."""
    count = run["alive"].sum(axis=1).astype(float)
    return count, np.sqrt(2*run["gyration"].astype(float)**2 + CELL_RADIUS**2)


def summary(run):
    """Late-time and onset measures of one replay or one model run on the same footing."""
    if "profile" in run:
        profile = run["profile"].astype(float)
        a, b, d = profile[:, 0], profile[:, 1], profile[:, 3]
        core_a = (a[:, :7]*RING_AREA[:7]).sum(axis=1)/RING_AREA[:7].sum()
        core_b = (b[:, :4]*RING_AREA[:4]).sum(axis=1)/RING_AREA[:4].sum()
        core_d = (d[:, :4]*RING_AREA[:4]).sum(axis=1)/RING_AREA[:4].sum()
    else:
        core_a, core_b, core_d = run["core_A"], run["core_B"], run["core_D"]
    lit = core_d >= .5
    return dict(r50=float(run["r50"][LATE].mean()), core_A=float(core_a[LATE].mean()),
                core_B=float(core_b[LATE].mean()), core_D=float(core_d[LATE].mean()),
                onset_hour=float(np.argmax(lit)) if lit.any() else np.nan), core_a, core_d


def main():
    data = {}

    # Open-loop responses ---------------------------------------------------------------------
    probe = np.load(FOLDER["symbolic"]/"probe.npz")
    data["dose"] = {}
    for group, scan, name, ligands in (("relay", "D_level", "relay", (1, 2, 3)), ("patch", "B", "B", (0, 3)),
                                       ("patch", "D", "D", (0,)), ("patch", "slope", "slope", (0,)),
                                       ("core", "A", "A", (0,)), ("patch", "C_level", "C", (0, 1, 3)),
                                       ("edge", "joint", "joint", (0,)), ("early", "A", "early_A", (0,))):
        entry = {"x": probe[f"{group}_grid_{scan}"].tolist(), "states": int(len(probe[f"{group}_obs"]))}
        for arm in ("neural", "symbolic"):
            for ligand in ligands:
                entry[f"{arm}_{'ABCD'[ligand]}"] = probe[f"{group}_{arm}_by_{scan}"][:, ligand].tolist()
        data["dose"][name] = entry

    # Replays -----------------------------------------------------------------------------------
    conditions = ["native", "hide_B", "hide_D", "relay_off", "hold_A", "wash_A", "wash_hold_A", "C_fixed", "hide_C",
                  "C_x0", "C_x0.5", "C_x2", "D_half_B",
                  *(f"slope_x{s:g}" for s in SLOPE_SCALES if s != 1), *(f"cap_{n}" for n in CAPS),
                  *(f"B_x{s:g}" for s in B_SCALES if s != 1), *(f"D_x{s:g}" for s in D_SCALES if s != 1)]
    rows, series = [], {}
    for arm in ("neural", "symbolic"):
        for condition in conditions:
            for seed in SEEDS:
                run = load(arm, condition, seed)
                measures, core_a, core_d = summary(run)
                count, radius = geometry(run)
                onset = measures["onset_hour"]
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 late_reward=float(run["global_reward"][LATE].mean()), **measures,
                                 onset_cells=float(count[int(onset)]) if np.isfinite(onset) else np.nan,
                                 cells=float(count[LATE].mean()), radius=float(radius[LATE].mean()),
                                 washed_1h=float(core_a[128]), before_wash=float(core_a[127])))
                series[arm, condition, seed] = dict(r50=run["r50"], core_A=core_a, core_D=core_d, count=count,
                                                    radius=radius, profile=run["profile"] if condition == "native" else None)
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/023_worlds.csv", index=False)
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in
                                             ("score", "late_reward", "r50", "core_A", "core_D", "onset_hour",
                                              "onset_cells", "cells", "radius", "washed_1h", "before_wash")}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # The reduced model on each world's own growth ----------------------------------------------
    def model_runs(condition="native", **kwargs):
        return [colony(*geometry(load("symbolic", condition, seed)), **kwargs) for seed in SEEDS]

    native = model_runs()
    model_rows = [summary(run)[0] | {"onset_cells": float(geometry(load("symbolic", "native", seed))[0][int(summary(run)[0]["onset_hour"])])}
                  for run, seed in zip(native, SEEDS)]
    data["model"] = {k: [row[k] for row in model_rows] for k in model_rows[0]}
    hours = np.arange(256)
    mean = lambda arm, condition, key: np.mean([series[arm, condition, s][key] for s in SEEDS], axis=0)
    data["growth"] = dict(hours=hours.tolist(), cells=mean("neural", "native", "count").tolist(),
                          radius=mean("neural", "native", "radius").tolist(),
                          **{f"{arm}_{key}": mean(arm, "native", key).tolist() for arm in ("neural", "symbolic")
                             for key in ("r50", "core_A", "core_D")},
                          **{f"model_{key}": np.mean([run[key] for run in native], axis=0).tolist()
                             for key in ("r50", "core_A", "core_D")})

    # D against colony size: every world-hour, binned by cell number
    edges = np.array([3, 5, 7, 10, 14, 20, 28, 40, 56, 80, 112, 127.5])
    centers = np.sqrt(edges[:-1]*edges[1:])

    def by_size(count, level):
        count, level = np.concatenate(count), np.concatenate(level)
        index = np.digitize(count, edges) - 1
        return [float(np.median(level[index == i])) if (index == i).any() else None for i in range(len(centers))]

    counts = [series["neural", "native", s]["count"] for s in SEEDS]
    data["onset"] = dict(cells=centers.tolist(),
                         **{arm: by_size(counts, [series[arm, "native", s]["core_D"] for s in SEEDS])
                            for arm in ("neural", "symbolic")},
                         model=by_size(counts, [run["core_D"] for run in native]))
    density = float(np.mean([128/(np.pi*(series["neural", "native", s]["radius"][LATE].mean()**2 - CELL_RADIUS**2))
                             for s in SEEDS]))
    sizes = np.array([2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    data["relay"] = dict(density=density, gain=RELAY_GAIN, cells=sizes.tolist(),
                         rate=[relay_rate(np.sqrt(n/(np.pi*density) + CELL_RADIUS**2), n/(np.pi*(n/(np.pi*density) + CELL_RADIUS**2)))
                               for n in sizes])
    critical = brentq(lambda n: relay_rate(np.sqrt(n/(np.pi*density) + CELL_RADIUS**2),
                                           n/(np.pi*(n/(np.pi*density) + CELL_RADIUS**2))), 1., 20.)
    data["relay"]["critical_cells"] = float(critical)
    # Quasi-static estimate of the take-off: D grows as exp(integral of rate dt) along the mean growth curve,
    # from its level when the colony passes the critical size up to the switch level 0.5.
    cells_t, level_t = np.array(data["growth"]["cells"]), np.array(data["growth"]["model_core_D"])
    start = int(np.argmax(cells_t >= critical))
    rate_t = np.interp(np.log(cells_t), np.log(sizes), data["relay"]["rate"])
    gained = np.cumsum(np.where(np.arange(len(cells_t)) >= start, rate_t, 0.))
    reach = int(np.argmax(gained >= np.log(.5/level_t[start])))
    window = (cells_t > 6) & (cells_t < 60)
    data["relay"].update(seed_level=float(level_t[start]), estimate_cells=float(cells_t[reach]), estimate_hour=reach,
                         growth_rate=float(np.polyfit(np.arange(len(cells_t))[window], np.log(cells_t[window]), 1)[0]),
                         mean_curve_onset_cells=float(cells_t[int(np.argmax(level_t >= .5))]))

    # Mature profiles across the colony -----------------------------------------------------------
    late_profile = lambda arm, ligand: np.mean([series[arm, "native", s]["profile"][LATE, ligand].astype(float).mean(axis=0)
                                                for s in SEEDS], axis=0)
    data["profile"] = dict(r=RADII.tolist(), colony_radius=float(mean("neural", "native", "radius")[LATE].mean()),
                           **{f"{arm}_{name}": late_profile(arm, i).tolist() for arm in ("neural", "symbolic")
                              for name, i in (("A", 0), ("B", 1), ("C", 2), ("D", 3))},
                           **{f"model_{name}": np.mean([run[f"profile_{name}"][LATE].mean(axis=0) for run in native], axis=0).tolist()
                              for name in ("A", "B", "C", "D", "T", "slope_B", "slope_D", "make_D")})
    # The balance that cells compute, against distance from the colony center (rings of 0.25)
    edges = np.arange(0, 3.26, .25)

    def sensed_balance(arm):
        distance, value, flat, made_d = [], [], [], []
        for seed in SEEDS:
            run = load(arm, "native", seed)
            for t in range(208, 256, 4):
                alive = run["alive"][t]
                obs = run["obs"][t][alive].astype(float)
                distance.append(np.hypot(*(run["pos"][t][alive] - run["center"][t]).T))
                value.append(balance(obs[:, 9], obs[:, 12], obs[:, 15], np.hypot(obs[:, 10], obs[:, 11]), np.hypot(obs[:, 16], obs[:, 17])))
                flat.append(levels(obs[:, 9], obs[:, 12], obs[:, 15]))
                act = run["act"][t][alive].astype(float)
                made_d.append(act[:, 7]*act[:, 15]/np.maximum(act[:, 11] + act[:, 15], .01))
        distance, value, flat, made_d = map(np.concatenate, (distance, value, flat, made_d))
        index = np.digitize(distance, edges) - 1
        return [[float(v[index == i].mean()) for i in range(len(edges) - 1)] for v in (value, flat, made_d)]

    late_model = lambda key: np.mean([run[key][LATE].mean(axis=0) for run in native], axis=0)
    data["balance"] = dict(r=((edges[:-1] + edges[1:])/2).tolist(), model_r=RADII[:26].tolist(),
                           model=late_model("profile_u")[:26].tolist(), model_levels=late_model("profile_levels")[:26].tolist(),
                           half=SWITCH_HALF, band=[SWITCH_HALF - 2*SWITCH_WIDTH, SWITCH_HALF + 2*SWITCH_WIDTH])       # T rises from 0.12 to 0.88 across the band
    for arm in ("neural", "symbolic"):
        data["balance"][arm], data["balance"][f"{arm}_levels"], data["balance"][f"{arm}_make_D"] = sensed_balance(arm)
    # The open-plane disk formula against the periodic numerical profile of B
    big = float(data["profile"]["colony_radius"])
    formula = disk_profile(RADII, big, 1.)
    numeric = np.array(data["profile"]["model_B"])
    data["profile"]["bessel_B_shape"] = formula.tolist()
    data["profile"]["bessel_B_error"] = float(np.abs(numeric[:20]/numeric[0] - formula[:20]/formula[0]).max())

    # Patch radius against colony size ------------------------------------------------------------
    cap = dict(cap=[*CAPS, 128])
    for arm in ("neural", "symbolic"):
        for key in ("cells", "radius", "r50", "core_A", "core_D"):
            cap[f"{arm}_{key}"] = [worlds[(worlds.arm == arm) & (worlds.condition == (f"cap_{n}" if n < 128 else "native"))][key].tolist()
                                   for n in cap["cap"]]
    model_cap = [[summary(run)[0] for run in (model_runs(f"cap_{n}") if n < 128 else native)] for n in cap["cap"]]
    for key in ("r50", "core_A", "core_D"):
        cap[f"model_{key}"] = [[row[key] for row in group] for group in model_cap]
    curve = np.array([4, 6, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256])
    states = [steady(n, density) for n in curve]
    cap["curve_cells"] = curve.tolist()
    cap["curve_radius"] = [float(s["radius"]) for s in states]
    cap["curve_r50"] = [float(s["r50"]) for s in states]
    cap["curve_core_A"] = [float(s["core_A"]) for s in states]
    # At r = 1.19, inside the patch edge: the level part of the balance, what the slopes subtract, and the balance
    cap["curve_edge_levels"] = [float(s["profile_levels"][9]) for s in states]
    cap["curve_edge_slopes"] = [float(s["profile_levels"][9] - s["profile_u"][9]) for s in states]
    cap["curve_edge_balance"] = [float(s["profile_u"][9]) for s in states]
    cap["curve_center_levels"] = [float(s["profile_levels"][0]) for s in states]
    cap["density"] = density
    data["cap"] = cap

    # Patch radius against the B and D readings of the A decision, and against the slopes -------------
    def scan(name, scales, keyword):
        out = dict(scale=list(scales))
        for arm in ("neural", "symbolic"):
            out[arm] = [worlds[(worlds.arm == arm) & (worlds.condition == ("native" if s == 1 else f"{name}_x{s:g}"))].r50.tolist()
                        for s in scales]
        fine = np.round(np.linspace(min(scales), max(scales), 25), 4)
        mature = steady(128, density)
        out["model_scale"] = fine.tolist()
        out["model"] = [float(steady(128, density, **{keyword: s})["r50"]) for s in fine]
        out["model_native"] = float(mature["r50"])
        return out

    data["scan_B"] = scan("B", B_SCALES, "read_b")
    data["scan_D"] = scan("D", D_SCALES, "read_d")
    data["scan_slope"] = scan("slope", SLOPE_SCALES, "read_slope")
    data["scan_C"] = scan("C", C_SCALES, "read_c")
    # The mature patch with and without the lowered D secretion of cells that make A
    with_dent, without_dent = steady(128, density), steady(128, density, dent=False)
    data["dent"] = dict(model={"on": float(with_dent["r50"]), "off": float(without_dent["r50"])},
                        model_core_D={"on": float(with_dent["core_D"]), "off": float(without_dent["core_D"])},
                        model_scan_D_off=[float(steady(128, density, dent=False, read_d=x)["r50"]) for x in (.8, 1.25)],
                        model_scan_D_on=[float(steady(128, density, read_d=x)["r50"]) for x in (.8, 1.25)])

    # Refill after washout of extracellular A at hour 128 ----------------------------------------------
    window = slice(126, 139)
    washed = model_runs(wash=128)
    data["wash"] = dict(hours=(np.arange(126, 139) - 127).tolist(),
                        **{f"{arm}_{name}": np.array([series[arm, condition, s]["core_A"][window] for s in SEEDS]).tolist()
                           for arm in ("neural", "symbolic") for name, condition in (("intact", "wash_A"), ("held", "wash_hold_A"))},
                        model=np.mean([run["core_A"][window] for run in washed], axis=0).tolist())

    # The set level of A in the core. A cell of a uniform sheet senses G q with G = n/(exp(mu_A) - 1), and
    # the rule holds q = Q T (1 - A/A0), so A* = Q T G/(1 + Q T G/A0).
    def core_cells(arm):
        sensed, gain = [], []
        for seed in SEEDS:
            run = load(arm, "native", seed)
            for t in range(208, 256, 8):
                alive = run["alive"][t]
                inner = np.hypot(*(run["pos"][t][alive] - run["center"][t]).T) < .6
                sensed.append(run["obs"][t][alive][inner, 6].astype(float).mean())
                gain.append(sensed[-1]/run["efflux"][t][alive][inner, 0].astype(float).mean())
        return float(np.mean(sensed)), float(np.mean(gain))

    sheet_gain = density/(np.exp(FIELD["A"][1]) - 1)
    sensed = {arm: core_cells(arm) for arm in ("neural", "symbolic")}
    a_grid, neural_a = np.array(data["dose"]["A"]["x"]), np.array(data["dose"]["A"]["neural_A"])
    neural_slope = float(-(np.interp(1.2, a_grid, neural_a) - np.interp(.4, a_grid, neural_a))/.8)
    data["set_level"] = dict(sheet_gain=float(sheet_gain), symbolic_core_gain=sensed["symbolic"][1],
                             neural_core_gain=sensed["neural"][1],
                             predicted=float(AMPLITUDE*sheet_gain/(1 + AMPLITUDE*sheet_gain/CEILING)), ceiling=CEILING,
                             sensed_core_A={arm: sensed[arm][0] for arm in sensed},
                             # A deficit x in a uniform sheet with an immediate secretion response of slope k
                             # obeys x' = exp(-mu_A)(1 - n k) x. It overshoots if k > 1/n.
                             critical_slope=float(1/density), symbolic_slope=AMPLITUDE/CEILING, neural_slope=neural_slope,
                             symbolic_refill_factor=float(np.exp(-FIELD["A"][1])*(1 - density*AMPLITUDE/CEILING)),
                             neural_refill_factor=float(np.exp(-FIELD["A"][1])*(1 - density*neural_slope)))

    (HERE.parent/"data/023.json").write_text(json.dumps(data, indent=1) + "\n")

    table = worlds.groupby(["arm", "condition"])[["score", "late_reward", "r50", "core_A", "core_D", "onset_hour",
                                                  "onset_cells", "cells", "radius", "washed_1h"]].mean().round(3)
    print(table.to_string())
    print("model native", {k: np.round(np.mean(v), 3) for k, v in data["model"].items()})
    print("relay", {k: np.round(v, 3) for k, v in data["relay"].items()})
    print("cap curve", list(zip(cap["curve_cells"], np.round(cap["curve_radius"], 2), np.round(cap["curve_r50"], 2),
                                np.round(cap["curve_core_A"], 2), np.round(cap["curve_center_levels"], 1),
                                np.round(cap["curve_edge_levels"], 1), np.round(cap["curve_edge_slopes"], 1),
                                np.round(cap["curve_edge_balance"], 1))))
    for n, model, neural, symbolic in zip(cap["cap"], cap["model_r50"], cap["neural_r50"], cap["symbolic_r50"]):
        print("cap", n, "model %.2f neural %.2f symbolic %.2f" % (np.mean(model), np.mean(neural), np.mean(symbolic)))
    for name in ("scan_B", "scan_D", "scan_slope", "scan_C"):
        s = data[name]
        print(name, [(x, round(float(np.mean(a)), 2), round(float(np.mean(b)), 2)) for x, a, b in zip(s["scale"], s["neural"], s["symbolic"])])
        print("   model", list(zip(s["model_scale"], np.round(s["model"], 2))))
    print("wash", {k: np.round(np.mean(v, axis=0) if np.ndim(v) == 2 else v, 2) for k, v in data["wash"].items()})
    print("neural C response", np.round(data["dose"]["C"]["neural_A"][::4], 3))
    print("set level", data["set_level"])
    print("profile check", data["profile"]["bessel_B_error"], data["profile"]["colony_radius"])
    print("balance", {k: np.round(v, 2) for k, v in data["balance"].items()})
    print("dent", data["dent"])
    for key in ("A", "B", "C", "D", "T", "slope_B", "slope_D", "make_D"):
        print("profile", key, *(np.round(np.array(data["profile"][f"{arm}_{key}"])[[0, 4, 8, 10, 12, 16, 20, 24]], 2)
                                for arm in ("model", "symbolic", "neural") if f"{arm}_{key}" in data["profile"]))


if __name__ == "__main__":
    main()
