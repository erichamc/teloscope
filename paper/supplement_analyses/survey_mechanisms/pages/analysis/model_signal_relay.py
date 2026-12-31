# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of the signal relay and the measurements drawn on its page.

Level 1, the cell. Hourly rates follow the symbolic rule (refinements/aligned_signal_relay.py). With the inlet cue
off, the export gate is H = e^3/(0.05^3 + e^3) of the excess e = max(-g, 0) of A behind the cell, with g the
axial A slope. Synthesis is 0.32 + 0.68 H, the store decays at 0.62 per hour and export is H. The cue sets
synthesis and export to 1. The store integrates exactly within the hour.

Level 2, the medium. A diffuses 0.32 length units before it decays and rows are 1 apart, so a row reads
only its two neighbors and, at a wall, its own reflected plume. The slope at row i is a sum over past
releases q_j of every row, g_i(t) = sum_j sum_tau G_ij(tau) q_j(t - tau), with G the response of the
simulator's deposition, transport and gradient stencils on its 64 x 64 grid with no-flux walls.

Level 3, the sheet. Ten laterally uniform rows that follow the rule and read each other through G. The
model gives the delay per row, the transit time, the duration of the pulse at each row, the resting state
and its stability, how the delay depends on a factor applied to the sensed slope, and how long a row
releases when the rows ahead of it are silenced.

The same sheet can be run with the neural policy's mean rates in place of the rule (probed_rates). That
table comes from single-cell probes with other inputs held at their native means, never from a tissue run.

The gate and the basal synthesis of the rule were read from single-cell probes of the trained policy (see
the policy file).
Nothing in the model is fitted to either tissue. Run after pages/tools/sim.py has written the replays (see
measure.py): writes pages/data/110.json
and pages/data/110_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.fft import dctn, idctn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "110"
SEEDS = range(67201, 67213)
SHEET, GRID, ROWS = 10., 64, 10
H = SHEET/GRID
VOXEL = H**2
DIFFUSION, DECAY = .02, .2                    # A: length^2/h, 1/h
HALF, HILL, BASAL, STORE_DECAY = .05, 3, .32, .62      # the gate is half open at an excess of HALF
STEP = (24, 36)                               # hours of the imposed cue in the step conditions
LAGS = 24                                     # hours of past release kept (A lives 5 h)
LEVEL = .3                                    # a row is on while its mean release is at least this (A per cell per h)

# The medium ------------------------------------------------------------------------------------

_k = np.pi*np.arange(GRID)/GRID
FACTOR = np.exp(-(DIFFUSION/VOXEL*(4 - 2*np.cos(_k)[:, None] - 2*np.cos(_k)[None, :]) + DECAY))


def transport(field):
    """One hour of diffusion and decay on the simulation grid with no-flux walls (exact, as the simulator)."""
    return np.maximum(idctn(dctn(field, type=2, norm="ortho")*FACTOR, type=2, norm="ortho"), 0.)


def stencil(positions):
    """Bilinear weights of each cell on the four grid cells under it. Positions are (y, x)."""
    g = np.clip(np.asarray(positions)/H - .5, 0, GRID - 1)
    low = np.minimum(np.floor(g).astype(int), GRID - 2)
    f = g - low
    return [(low[:, 0] + dy, low[:, 1] + dx, (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1]))
            for dy in (0, 1) for dx in (0, 1)]


def deposit(field, positions, amounts):
    for iy, ix, w in stencil(positions):
        np.add.at(field, (iy, ix), amounts*w/VOXEL)
    return field


def sense(field, positions):
    """A level and axial slope at each cell: central differences with replicated edges, then the stencil."""
    padded = np.pad(field, ((1, 1), (0, 0)), mode="edge")
    slope = (padded[2:] - padded[:-2])/(2*H)
    marks = stencil(positions)
    return (sum(w*field[iy, ix] for iy, ix, w in marks), sum(w*slope[iy, ix] for iy, ix, w in marks))


def lattice():
    """The 100 lattice cells, row by row from the inlet. Four extra interior cells are left out."""
    y, x = np.meshgrid(np.arange(ROWS) + .5, np.arange(ROWS) + .5, indexing="ij")
    return np.column_stack([y.ravel(), x.ravel()])


def kernels(lags=LAGS):
    """G[i, j, tau-1] and K[i, j, tau-1]: slope and level at row i per unit released per cell of row j, tau h ago."""
    cells = lattice()
    row = np.repeat(np.arange(ROWS), ROWS)
    slope, level = np.zeros((ROWS, ROWS, lags)), np.zeros((ROWS, ROWS, lags))
    for j in range(ROWS):
        field = deposit(np.zeros((GRID, GRID)), cells[row == j], np.ones(ROWS))
        for tau in range(lags):
            field = transport(field)
            a, g = sense(field, cells)
            level[:, j, tau] = a.reshape(ROWS, ROWS).mean(axis=1)
            slope[:, j, tau] = g.reshape(ROWS, ROWS).mean(axis=1)
    return slope, level


def continuum(lags, along, across):
    """Slope one row ahead of a row of cells one unit apart, per unit released: Gaussian plumes without walls,
    with variance `along` the slope and `across` it."""
    side = np.arange(-ROWS, ROWS + 1)[:, None]
    lateral = (np.exp(-side**2/(2*across))/np.sqrt(2*np.pi*across)).sum(axis=0)
    return np.exp(-DECAY*lags)*np.exp(-1/(2*along))/np.sqrt(2*np.pi*along)/along*lateral


# The cell --------------------------------------------------------------------------------------

def store_step(store, production, loss, release):
    """Exact hourly update of ds/dt = p - (loss + release) s, and the amount released in the hour."""
    k = np.maximum(loss + release, .01)
    decay = np.exp(-k)
    steady = production/k
    phi = (1 - decay)/k
    return store*decay + steady*(1 - decay), release*(store*phi + steady*(1 - phi))


def gate_of(slope):
    excess = np.maximum(-np.asarray(slope, float), 0.)
    return excess**HILL/(HALF**HILL + excess**HILL)


def symbolic_rates(slope, level, cue):
    gate = gate_of(slope)
    return cue + (1 - cue)*(BASAL + (1 - BASAL)*gate), np.full_like(slope, STORE_DECAY), cue + (1 - cue)*gate


def rest():
    """Release per cell per hour of a sheet in which every slope is zero."""
    p, d, r = symbolic_rates(np.zeros(1), np.zeros(1), np.zeros(1))
    return float(r[0]*p[0]/(d[0] + r[0]))


# The sheet -------------------------------------------------------------------------------------

def simulate(G, K, cue, *, rates=symbolic_rates, scale=1., edit=None, outlet_edit=None, mute=None):
    """Ten rows for len(cue) hours. cue is the hourly inlet cue (0 or 1). Returns release, slope, level (t, row).

    rates(slope, level, cue) gives synthesis, store decay and export. scale multiplies the sensed slope.
    edit maps the sensed slope before the rates are set ("no_return", "no_arrival"), in every row, or in the
    outlet row only (outlet_edit). mute = k sets the export of rows k to 10 to zero. The sheet starts empty,
    as in the simulator.
    """
    cue = np.asarray(cue, float)
    lags = G.shape[2]
    past = np.zeros((ROWS, lags))                   # past[j, tau-1] = release of row j, tau hours ago
    store = np.zeros(ROWS)
    out = {k: np.zeros((len(cue), ROWS)) for k in ("release", "slope", "level", "gate")}
    for t in range(len(cue)):
        slope = np.einsum("ijt,jt->i", G, past)
        level = np.einsum("ijt,jt->i", K, past)
        sensed = scale*slope
        for name, where in ((edit, slice(None)), (outlet_edit, slice(ROWS - 1, ROWS))):
            if name == "no_return":
                sensed[where] = np.minimum(sensed[where], 0.)
            elif name == "no_arrival":
                sensed[where] = np.maximum(sensed[where], 0.)
        inlet = np.zeros(ROWS)
        inlet[0] = cue[t]
        p, d, r = rates(sensed, level, inlet)
        if mute:
            r = np.where(np.arange(ROWS) >= mute - 1, 0., r)
        store, released = store_step(store, p, d, r)
        past = np.column_stack([released, past[:, :-1]])
        for k, v in (("release", released), ("slope", slope), ("level", level), ("gate", r)):
            out[k][t] = v
    return out


# Measurements shared by the model and the replays ----------------------------------------------

def arrivals(release, start, level=LEVEL):
    """First hour at or after `start` at which each row is on for two hours running, as hours after start."""
    out = np.full(release.shape[1], np.nan)
    for b in range(release.shape[1]):
        x = release[:, b]
        hit = np.flatnonzero((x[:-1] >= level) & (x[1:] >= level) & (np.arange(len(x) - 1) >= start))
        if len(hit):
            out[b] = hit[0] - start
    return out


def durations(release, start, level=LEVEL):
    """Hours each row stays on after its arrival (until it is off for two hours running)."""
    arrive = arrivals(release, start, level)
    out = np.full(release.shape[1], np.nan)
    for b, a in enumerate(arrive):
        if np.isnan(a):
            continue
        x = release[:, b]
        first = int(a + start)
        hit = np.flatnonzero((x[:-1] < level) & (x[1:] < level) & (np.arange(len(x) - 1) > first))
        if len(hit):
            out[b] = hit[0] - first
    return out


def row_series(run, key="cell_flux"):
    """Hourly mean over the ten lattice cells of each row (t, row). Cells 100-103 are the extra cells."""
    band = np.floor(run["cell_y"][0][:100]).astype(int)
    values = run[key][:, :100]
    return np.stack([values[:, band == b].mean(axis=1) for b in range(ROWS)], axis=1)


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


# The neural policy's responses, measured in open loop -------------------------------------------

def probed_rates(probe, arm="neural"):
    """Mean synthesis, store decay and export of a policy as functions of the A slope and the A level.

    Read from the probe table in which every other input is held at its native mean. Used to run the same
    row model with the neural policy's own responses. The table comes from single-cell probes only.
    """
    from scipy.interpolate import RegularGridInterpolator
    levels, slopes = probe["grid_A"], probe["grid_wide"]
    table = {h: RegularGridInterpolator((levels, slopes), probe[f"{arm}_surface_held"][:, :, h]) for h in (4, 8, 12)}
    with_cue = probe[f"{arm}_cue_held"]

    def rates(slope, level, cue):
        at = np.column_stack([np.clip(level, levels[0], levels[-1]), np.clip(slope, slopes[0], slopes[-1])])
        off = [table[h](at) for h in (4, 8, 12)]
        on = [np.interp(level, levels, with_cue[:, h]) for h in (4, 8, 12)]
        return tuple(cue*a + (1 - cue)*b for a, b in zip(on, off))
    return rates


# The resting sheet -----------------------------------------------------------------------------

def resting_state(G, K, rates, eps=1e-4, hours=24):
    """Release of a silent interior row, its response to a slope, and the loop gain of the resting sheet.

    A disturbance q_i ~ exp(i k i + i w t) of the releases changes the slope at row i by
    2 i sin(k) Ghat(w) q_i, with Ghat the transform of the neighbor kernel. Each row answers through its
    own response hhat(w) (gate, store and its own A level). The disturbance sustains itself when
    2 i sin(k) Ghat hhat = 1. With sin(k) = -1 (a wave toward the outlet, four rows long) the phase condition
    picks a period, and the rest is unstable when the loop gain there exceeds 1.
    """
    kern = -G[5, 4]
    past, store = np.zeros(K.shape[2]), 0.
    for _ in range(400):
        p, d, r = rates(np.zeros(1), np.array([K[5, 5] @ past]), np.zeros(1))
        store, q = store_step(store, p[0], d[0], r[0])
        past = np.r_[q, past[:-1]]

    def run(bump):
        st, ps, out = store, past.copy(), []
        for t in range(hours):
            p, d, r = rates(np.array([bump if t == 0 else 0.]), np.array([K[5, 5] @ ps]), np.zeros(1))
            st, q = store_step(st, p[0], d[0], r[0])
            ps = np.r_[q, ps[:-1]]
            out.append(q)
        return np.array(out)

    w = np.linspace(.02, np.pi, 4000)
    ghat = np.array([np.sum(kern*np.exp(-1j*x*np.arange(1, len(kern) + 1))) for x in w])

    def loop_gain(h):
        """Largest real loop gain at a frequency that meets the phase condition, and its period."""
        hhat = np.array([np.sum(h*np.exp(-1j*x*np.arange(len(h)))) for x in w])
        loop = -2j*ghat*hhat
        cross = np.flatnonzero((loop.imag[:-1]*loop.imag[1:] < 0) & (loop.real[:-1] > 0))
        if not len(cross):
            return 0., float("nan")
        return float(loop.real[cross[0]]), float(2*np.pi/w[cross[0]])

    h = (run(eps) - run(-eps))/(2*eps)
    gain, period = loop_gain(h)
    # The same loop gain for a disturbance of finite size: an excess of A behind of `size` for one hour.
    sizes = np.round(np.arange(.002, .0601, .002), 3)
    finite = [loop_gain((run(-size) - run(0.))/(-size))[0] for size in sizes]
    above = np.flatnonzero(np.array(finite) >= 1.)
    return dict(release=float(q), level=float(K[5, 5] @ past), static_gain=float(h.sum()), first_hour_gain=float(h[0]),
                loop_gain=gain, period=period, kernel_total=float(kern.sum()), sizes=sizes.tolist(), finite_gain=finite,
                ignition=float(sizes[above[0]]) if len(above) else float("nan"))


def recurrence(series, low=8, high=48):
    """Hours between spontaneous fronts: the first peak of the autocorrelation of an hourly series."""
    x = np.asarray(series, float)
    x = x - x.mean() if x.ndim == 1 else (x - x.mean(axis=-1, keepdims=True))
    if x.ndim == 1:
        x = x[None]
    ac = np.mean([np.correlate(row, row, "full")[len(row) - 1:]/max(np.dot(row, row), 1e-12) for row in x], axis=0)
    peaks = [l for l in range(low, high) if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > .1]
    return float(peaks[0]) if peaks else float("nan")


# Collection ------------------------------------------------------------------------------------

EARLY = 2                                     # hour at which the imposed cue starts (12 h long)
FACTORS = (.1, .15, .2, .25, .3, .4, .5, .7, 1., 1.5, 2., 3.)
HELD_FACTORS = (.15, .2, .4, .7, 1., 2.)
CUE_LENGTHS = (1, 2, 4, 6, 12, 18, 24, 36)       # hours of an imposed cue that starts at hour 2
SHOWN = 48                                    # hours of the imposed-cue runs kept for the time-course panel


def crossing(release, start, level=LEVEL):
    """Hours after `start` at which each row first reaches `level` and holds it the next hour.

    The release of an hour is placed at the middle of that hour and the crossing is interpolated linearly.
    """
    out = np.full(release.shape[1], np.nan)
    for b in range(release.shape[1]):
        x = release[:, b]
        hit = np.flatnonzero((x[:-1] >= level) & (x[1:] >= level) & (np.arange(len(x) - 1) >= start))
        if len(hit):
            t = hit[0]
            before = x[t - 1] if t else 0.
            out[b] = t + .5 - start - (0. if before >= level else (x[t] - level)/(x[t] - before))
    return out


def step_delay(arrive):
    """Hours per row, from the second to the fifth row (the first row is driven by the cue)."""
    return (arrive[..., 4] - arrive[..., 1])/3


def cue_schedule(start=EARLY, hours=96, length=12):
    cue = np.zeros(hours)
    cue[start:start + length] = 1
    return cue


def fidelity(cue, clipped):
    """Terminal fidelity from the cue and the clipped outlet mean, as the task's reward computes it."""
    n, best = len(cue), (0., 0)
    for lag in range(25):
        mask = (np.arange(n) >= lag) & cue[np.maximum(np.arange(n) - lag, 0)]
        if mask.any() and not mask.all():
            score = max(0., clipped[mask].mean() - clipped[~mask].mean())*mask.sum()/max(1, cue.sum())*np.exp(-lag/24)
            if score > best[0]:
                best = (float(score), lag)
    return best


def outlet(run):
    """Hourly release per cell of the ten outlet cells, and its clipped mean as the task scores it."""
    cells = run["cell_y"][0] >= 9.
    flux = run["cell_flux"][:, cells]
    return flux.mean(axis=1), np.clip(flux/.5, 0., 1.).mean(axis=1)


def quartiles(values):
    return [np.nanpercentile(values, q, axis=0).tolist() for q in (25, 50, 75)]


def main():
    data = {}
    probe = np.load(RAW/"probe.npz")
    G, K = kernels()
    neural_rates = probed_rates(probe)
    models = {"rule": symbolic_rates, "probed": neural_rates}

    # Open-loop responses (panels D and F): the slope replaced on recorded cell states.
    def heads(key):
        return {name: probe[key][:, h].tolist() for name, h in (("synthesis", 4), ("decay", 8), ("export", 12))}

    surface = probe["neural_surface_held"]
    data["dose"] = {
        "slope": probe["grid_slope"].tolist(), "wide_slope": probe["grid_wide"].tolist(), "levels": probe["grid_A"].tolist(),
        "states": dict(zip(("all", "resting", "releasing"), probe["group_sizes"].tolist())),
        **{f"{arm}_{group}": heads(f"{arm}_by_slope" + ("" if group == "all" else "_" + group))
           for arm in ("neural", "symbolic") for group in ("all", "resting", "releasing")},
        **{f"{arm}_cue": heads(f"{arm}_by_cue") for arm in ("neural", "symbolic")},
        # Other inputs at their native means: export at A levels 0.1 and 4 (rows 1 and 6 of the table).
        "neural_held_resting": surface[1, :, 12].tolist(), "neural_held_releasing": surface[6, :, 12].tolist(),
        # Other inputs at their native means, slope in steps of 0.005, at A levels 0.1 (resting) and 4 (releasing).
        "fine_slope": probe["grid_fine"].tolist(), "fine_levels": probe["fine_levels"].tolist(),
        **{f"{arm}_fine_{group}": {name: probe[f"{arm}_held_fine"][i, :, h].tolist() for name, h in (("synthesis", 4), ("decay", 8), ("export", 12))}
           for arm in ("neural", "symbolic") for i, group in enumerate(("resting", "releasing"))}}
    # Normalized rms difference between the rule and the neural policy for each probed response.
    def misfit(rule, neural):
        rule, neural = np.asarray(rule), np.asarray(neural)
        return float(np.sqrt(np.mean((rule - neural)**2))/(neural.max() - neural.min()))

    data["alignment"] = {
        **{f"{group}_{head}_recorded": misfit(data["dose"][f"symbolic_{group}"][head], data["dose"][f"neural_{group}"][head])
           for group in ("resting", "releasing") for head in ("export", "synthesis", "decay")},
        **{f"{group}_{head}_held": misfit(data["dose"][f"symbolic_fine_{group}"][head], data["dose"][f"neural_fine_{group}"][head])
           for group in ("resting", "releasing") for head in ("export", "synthesis", "decay")}}

    # The medium (panel I): slope at a row after the row behind, or two behind, switches on.
    plateau = float(simulate(G, K, np.ones(40))["release"][-1, 0])
    # Variance added by the stencils: deposition and read-out h^2/6 each on both axes, the central difference
    # h^2/3 along the slope only.
    v0, v0_lateral = VOXEL*(1/6 + 1/6 + 1/3), VOXEL*(1/6 + 1/6)
    lags = np.arange(1, LAGS + 1)
    spread = 2*DIFFUSION*lags
    smooth, point = continuum(lags, spread + v0, spread + v0_lateral), continuum(lags, spread, spread)
    data["medium"] = dict(
        lags=lags.tolist(), behind=(-G[5, 4]).tolist(), behind_range=[(-G[i, i - 1]).tolist() for i in (1, 2, 5)],
        two_behind=(-G[5, 3]).tolist(), ahead=G[5, 6].tolist(), inlet_self=(-G[0, 0]).tolist(),
        outlet_self=G[9, 9].tolist(), own_level=K[5, 5].tolist(), neighbor_level=K[5, 4].tolist(),
        continuum=smooth.tolist(), continuum_point=point.tolist(),
        stencil_variance=v0, stencil_variance_lateral=v0_lateral, totals=[float(-G[i, i - 1].sum()) for i in range(1, ROWS)],
        plateau=plateau, rest=rest(), threshold=HALF)
    # Check the medium on replays the model never saw: the exact field, and the row approximation.
    checks = {}
    for arm in ("neural", "symbolic"):
        run = load(arm, "native", 67201)
        field, worst = np.zeros((GRID, GRID)), 0.
        for t in range(95):
            a, g = sense(field, np.column_stack([run["cell_y"][t], run["cell_x"][t]]))
            worst = max(worst, float(np.abs(g - run["cell_slope"][t]).max()))
            field = transport(deposit(field, np.column_stack([run["cell_y"][t + 1], run["cell_x"][t + 1]]), run["cell_flux"][t]))
        release, slope = row_series(run), row_series(run, "cell_slope")
        past, rows = np.zeros((ROWS, LAGS)), []
        for t in range(96):
            rows.append(np.einsum("ijt,jt->i", G, past))
            past = np.column_stack([release[t], past[:, :-1]])
        checks[arm] = dict(field_error=worst, row_r2=float(1 - np.sum((np.array(rows) - slope)**2)/np.sum((slope - slope.mean())**2)))
    data["medium"]["checks"] = checks

    # Native schedule: per-world outcomes for the evidence panels and the score.
    rows = []
    for arm in ("neural", "symbolic"):
        for seed in SEEDS:
            base = load(arm, "native", seed)
            cue = base["cue"] > .5
            flux, clipped = outlet(base)
            score, lag = fidelity(cue, clipped)
            on = (np.arange(96) >= lag) & cue[np.maximum(np.arange(96) - lag, 0)]
            for condition in ("native", "no_cue", "no_arrival", "no_return", "outlet_no_return", "only_A"):
                if condition == "only_A" and arm == "symbolic":
                    continue
                run = load(arm, condition, seed)
                flux, clipped = outlet(run)
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 lag=fidelity(cue, clipped)[1], native_lag=lag, on=float(flux[on].mean()),
                                 off=float(flux[~on].mean()), inlet=float(row_series(run)[cue, 0].mean()),
                                 cue_start=int(np.flatnonzero(cue)[0])))
            # The row model on this world's cue schedule.
            for name, rates in models.items():
                out = simulate(G, K, cue.astype(float), rates=rates)["release"][:, -1]
                score, lag = fidelity(cue, np.clip(out/.5, 0, 1))
                rows.append(dict(arm=arm, condition="model_" + name, seed=seed, score=score, lag=lag, native_lag=lag))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/110_worlds.csv", index=False)
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in ("score", "lag", "on", "off", "inlet")}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # One imposed cue (hours 2-13): the front, its speed, pulse duration and the outlet time course.
    def tissue(arm, condition):
        release = np.array([row_series(load(arm, condition, seed)) for seed in SEEDS])
        arrive = np.array([crossing(r, EARLY) for r in release])
        return release, arrive, np.array([durations(r, EARLY) for r in release])

    cue = cue_schedule()
    front = {"hours": (np.arange(SHOWN) + .5 - EARLY).tolist()}
    for name, (arm, condition) in {"neural": ("neural", "early"), "symbolic": ("symbolic", "early"),
                                   "neural_held": ("neural", "early+only_A"),
                                   "neural_level": ("neural", "early+level_A")}.items():
        release, arrive, lasting = tissue(arm, condition)
        front[name] = dict(arrival=quartiles(arrive), duration=quartiles(lasting), reached=(~np.isnan(arrive)).sum(axis=0).tolist(),
                           fifth=release[:, :SHOWN, 4].tolist(), outlet=release[:, :SHOWN, -1].mean(axis=0).tolist(),
                           delay=step_delay(arrive).tolist(), transit=(arrive[:, -1] - arrive[:, 0]).tolist(),
                           peak=release.max(axis=1).mean(axis=0).tolist())
    for name, rates in models.items():
        out = simulate(G, K, cue, rates=rates)
        arrive = crossing(out["release"], EARLY)
        front["model_" + name] = dict(arrival=arrive.tolist(), duration=durations(out["release"], EARLY).tolist(),
                                      fifth=out["release"][:SHOWN, 4].tolist(), outlet=out["release"][:SHOWN, -1].tolist(),
                                      delay=float(step_delay(arrive)), transit=float(arrive[-1] - arrive[0]),
                                      peak=out["release"].max(axis=0).tolist())
    data["front"] = front

    # Delay per row against a factor on the sensed slope (panel K).
    long_cue = cue_schedule(hours=192)
    fine = np.round(np.geomspace(.08, 3.2, 33), 4)
    scan = {"factors": list(FACTORS), "held_factors": list(HELD_FACTORS), "fine": fine.tolist()}
    for name, rates in models.items():
        arrive = np.array([crossing(simulate(G, K, long_cue, rates=rates, scale=s)["release"], EARLY) for s in fine])
        scan["model_" + name] = dict(delay=step_delay(arrive).tolist(), rows_reached=(~np.isnan(arrive)).sum(axis=1).tolist(),
                                     transit=(arrive[:, -1] - arrive[:, 0]).tolist())
    for name, arm, factors, prefix in (("neural", "neural", FACTORS, "early"), ("symbolic", "symbolic", FACTORS, "early"),
                                       ("neural_held", "neural", HELD_FACTORS, "early+only_A")):
        delays, reached, transit = [], [], []
        for s in factors:
            _, arrive, _ = tissue(arm, prefix if s == 1 else f"{prefix}+x{s:g}")
            delays.append(step_delay(arrive).tolist())
            reached.append((~np.isnan(arrive)).sum(axis=1).tolist())
            transit.append((arrive[:, -1] - arrive[:, 0]).tolist())
        scan[name] = dict(delay=delays, rows_reached=reached, transit=transit)
    data["scan"] = scan

    # Cues of other lengths (panel L): how long the pulse lasts at the fifth and the last row.
    def pulses(release):
        """Number of separate pulses at the fifth row."""
        on = release[:, 4] >= LEVEL
        return int(np.sum(on[1:] & ~on[:-1]) + on[0])

    lengths = {"lengths": list(CUE_LENGTHS)}
    for name, rates in models.items():
        runs = [simulate(G, K, cue_schedule(length=n), rates=rates)["release"] for n in CUE_LENGTHS]
        lasting = np.array([durations(r, EARLY) for r in runs])
        lengths["model_" + name] = dict(fifth=lasting[:, 4].tolist(), last=lasting[:, -1].tolist(), first=lasting[:, 0].tolist(),
                                        pulses=[pulses(r) for r in runs])
    for arm in ("neural", "symbolic"):
        fifth, last, first, count = [], [], [], []
        for n in CUE_LENGTHS:
            release, _, lasting = tissue(arm, "early" if n == 12 else f"cue{n}")
            fifth.append(lasting[:, 4].tolist()); last.append(lasting[:, -1].tolist()); first.append(lasting[:, 0].tolist())
            count.append([pulses(r) for r in release])
        lengths[arm] = dict(fifth=fifth, last=last, first=first, pulses=count)
    data["lengths"] = lengths

    # No cue at all: release by row (panel M).
    quiet = {}
    for name, (arm, condition) in {"neural": ("neural", "quiet"), "symbolic": ("symbolic", "quiet"),
                                   "neural_held": ("neural", "quiet+only_A")}.items():
        release = np.array([row_series(load(arm, condition, seed)) for seed in SEEDS])
        quiet[name] = dict(by_row=release.mean(axis=1).tolist(), outlet=release[:, :, -1].tolist(),
                           fronts=[int(np.sum((r[1:, -1] >= LEVEL) & (r[:-1, -1] < LEVEL))) for r in release])
    for name, rates in models.items():
        release = simulate(G, K, np.zeros(96), rates=rates)["release"]
        quiet["model_" + name] = dict(by_row=release.mean(axis=0).tolist(), outlet=release[:, -1].tolist(),
                                      fronts=int(np.sum((release[1:, -1] >= LEVEL) & (release[:-1, -1] < LEVEL))))
    data["quiet"] = quiet

    # Rows 6 to 10 silenced (panels G and H): how long row 5 releases, against the intact sheet and the last row.
    def lasting(arm, condition):
        return np.array([durations(row_series(load(arm, condition, seed)), EARLY) for seed in SEEDS])

    mute = {}
    for name, (arm, prefix) in {"neural": ("neural", "early"), "symbolic": ("symbolic", "early"),
                                "neural_held": ("neural", "early+only_A")}.items():
        intact, cut = lasting(arm, prefix), lasting(arm, prefix + "+mute6")
        mute[name] = dict(intact=intact[:, 4].tolist(), silenced=cut[:, 4].tolist(), last=intact[:, -1].tolist())
        if name != "neural_held":
            mute[name]["seventh"] = [lasting(arm, prefix)[:, 6].tolist(), lasting(arm, prefix + "+mute8")[:, 6].tolist()]
    for name, rates in models.items():
        intact = durations(simulate(G, K, cue, rates=rates)["release"], EARLY)
        cut = durations(simulate(G, K, cue, rates=rates, mute=6)["release"], EARLY)
        mute["model_" + name] = dict(intact=float(intact[4]), silenced=float(cut[4]), last=float(intact[-1]))
    data["mute"] = mute

    # Responses of the neural policy that the rule leaves out: positive slopes and the A level.
    def off_release(arm, condition):
        """Last-row release outside the delayed cue window of the intact run, per world."""
        out = []
        for seed in SEEDS:
            base = load(arm, "native", seed)
            schedule = base["cue"] > .5
            lag = fidelity(schedule, outlet(base)[1])[1]
            on = (np.arange(96) >= lag) & schedule[np.maximum(np.arange(96) - lag, 0)]
            out.append(float(outlet(load(arm, condition, seed))[0][~on].mean()))
        return np.array(out)

    def paired(arm, intact, cut):
        diff = off_release(arm, cut) - off_release(arm, intact)
        half_width = 2.201*diff.std(ddof=1)/np.sqrt(len(diff))            # Student, 11 degrees of freedom
        return dict(mean=float(diff.mean()), low=float(diff.mean() - half_width), high=float(diff.mean() + half_width),
                    intact=float(off_release(arm, intact).mean()), cut=float(off_release(arm, cut).mean()))

    data["positive"] = {
        "neural": paired("neural", "native", "no_return"), "neural_outlet": paired("neural", "native", "outlet_no_return"),
        "neural_level_hidden": paired("neural", "level_export", "no_return+level_export"),
        "neural_outlet_level_hidden": paired("neural", "level_export", "outlet_no_return+level_export"),
        "neural_held": paired("neural", "only_A", "only_A+no_return"),
        "symbolic": paired("symbolic", "native", "no_return"), "symbolic_outlet": paired("symbolic", "native", "outlet_no_return")}
    level = {}
    for name in ("early", "early+level_A", "early+level_export", "early+level_store"):
        release = np.array([row_series(load("neural", name, seed)) for seed in SEEDS])
        arrive = np.array([crossing(r, EARLY) for r in release])
        level[name] = dict(delay=float(np.nanmedian(step_delay(arrive))), duration=np.nanmedian(lasting("neural", name), axis=0).tolist(),
                           peak=release.max(axis=1).mean(axis=0).tolist())
    data["level"] = level

    # Estimates from the kernel alone, for the mathematical section.
    cumulative = np.r_[0., np.cumsum(-G[5, 4])]

    def reach(level):
        return float(np.interp(level, cumulative, np.arange(len(cumulative))))

    def at(hours):
        return np.interp(hours, np.arange(len(cumulative)), cumulative)

    delay = front["model_rule"]["delay"]
    gates = np.linspace(0., 1., 100001)
    half = float(np.interp(LEVEL, gates*(BASAL + (1 - BASAL)*gates)/(STORE_DECAY + gates), gates))
    closing = HALF*(half/(1 - half))**(1/HILL)         # excess at which a row's steady release falls to 0.3
    t = np.arange(4., 23., .05)
    stays = plateau*(at(t + delay) - at(t - delay))    # the row behind keeps releasing
    stops = plateau*(at(t + delay) - at(delay) - at(t - delay))   # the row behind closed one delay earlier
    def sustained(factor):
        """Release that a row keeps up when the row behind releases the same amount and none is ahead."""
        a = plateau
        for _ in range(400):
            gate = float(gate_of(-factor*cumulative[-1]*a))
            a = gate*(BASAL + (1 - BASAL)*gate)/(STORE_DECAY + gate)
        return a

    factors = np.arange(.05, .4, .005)
    data["estimates"] = dict(
        least_factor=float(factors[np.flatnonzero([sustained(f) >= LEVEL for f in factors])[0]]),
        cumulative=cumulative[:13].tolist(), closing_slope=float(closing), closing_gate=half,
        opening_hours={f"{f:g}": reach(HALF/(f*plateau)) for f in (.25, .5, 1., 2., 3.)},
        pulse_if_behind_stays=float(t[np.flatnonzero(stays < closing)[0]]),
        pulse_if_behind_stops=float(t[np.flatnonzero(stops < closing)[0]]))
    # Rows ahead silent: the row closes once the A left by the row behind, which stopped, falls below the closing excess.
    tail = reach(cumulative[-1] - closing/plateau)
    data["estimates"].update(silent_tail=tail, kernel_total=float(cumulative[-1]),
                             pulse_if_ahead_silent=float(front["model_rule"]["duration"][3] - delay + tail))
    data["rest"] = {name: resting_state(G, K, rates) for name, rates in models.items()}
    for name in ("symbolic", "neural", "model_rule"):
        data["rest"][name + "_period"] = recurrence(quiet[name].pop("outlet"))
    for name in ("neural_held", "model_probed"):
        quiet[name].pop("outlet")

    def rounded(value):
        if isinstance(value, dict):
            return {k: rounded(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [rounded(v) for v in value]
        if isinstance(value, float):
            return None if np.isnan(value) else round(value, 4)
        return value

    (HERE.parent/"data/110.json").write_text(json.dumps(rounded(data)) + "\n")
    print("alignment", {k: round(v, 3) for k, v in data["alignment"].items()})
    print("mute", {k: {kk: np.round(np.nanmedian(vv), 1) if kk != "seventh" else np.round(np.nanmedian(vv, axis=1), 1) for kk, vv in v.items()} for k, v in mute.items()})
    print("positive", {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in data["positive"].items()})
    print("level", level)
    print("rest", data["rest"])
    print("estimates", data["estimates"])

    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print("medium", {k: v for k, v in data["medium"].items() if k in ("plateau", "rest", "stencil_variance", "checks", "totals")})
    print("kernel behind", np.round(data["medium"]["behind"][:6], 4), "continuum", np.round(smooth[:6], 4), "point", np.round(data["medium"]["continuum_point"][:6], 5))
    summary = worlds.groupby(["arm", "condition"])[["score", "lag", "on", "off", "inlet"]].mean().round(3)
    print(summary)
    for name in ("neural", "symbolic", "neural_held", "neural_level"):
        f = front[name]
        print(name, "arrival", np.round(f["arrival"][1], 1), "duration", f["duration"][1], "delay", np.round(np.nanmedian(f["delay"]), 2),
              "transit", np.round(np.nanmedian(f["transit"]), 1))
    for name in ("model_rule", "model_probed"):
        f = front[name]
        print(name, "arrival", np.round(f["arrival"], 1), "duration", f["duration"], "delay", round(f["delay"], 2), "transit", round(f["transit"], 1))
    for name in ("neural", "symbolic", "neural_held"):
        print("scan", name, [round(float(np.nanmedian(d)), 2) for d in scan[name]["delay"]], [int(np.median(r)) for r in scan[name]["rows_reached"]])
    for name in ("model_rule", "model_probed"):
        print("scan", name, dict(zip(fine.tolist(), zip(np.round(scan[name]["delay"], 2), scan[name]["rows_reached"]))))
    for name in ("neural", "symbolic", "model_rule", "model_probed"):
        v = lengths[name]
        print("cue lengths", name, "fifth row", np.round(np.nanmedian(np.array(v["fifth"], float).reshape(len(CUE_LENGTHS), -1), axis=1), 1),
              "last row", np.round(np.nanmedian(np.array(v["last"], float).reshape(len(CUE_LENGTHS), -1), axis=1), 1),
              "pulses", np.round(np.mean(np.array(v["pulses"], float).reshape(len(CUE_LENGTHS), -1), axis=1), 1))
    for name, q in quiet.items():
        if "by_row" in q:
            print("quiet", name, np.round(np.mean(q["by_row"], axis=0) if np.ndim(q["by_row"]) == 2 else q["by_row"], 3), "fronts", q["fronts"])


if __name__ == "__main__":
    main()
