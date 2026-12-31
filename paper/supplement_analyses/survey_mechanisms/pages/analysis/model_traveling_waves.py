# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of the traveling wave and the measurements drawn on its page.

Level 1, the cell. Hourly rates follow the symbolic rule (refinements/aligned_traveling_waves.py): A loading (synthesis into
the store) falls and A export rises with sensed A, both rise with the D slope read along one fixed axis of the
sheet, and D export opens above A = 6. Stores integrate exactly within the hour. The rule makes and reads
no C.

Level 2, the medium. A is short-range. A cell reads the A that it released itself (an autocrine kernel
from the diffusion and decay of a point release) plus a small share from its four lattice neighbors.
D is a continuum field that gains n q per hour, diffuses and decays. Uptake acts on the field that
already holds the cell's own fresh deposit, so a cell with uptake rate e removes e (d + K0 q), where K0 is
the concentration that one unit of its own release makes under it before transport.

Level 3, the sheet. A continuum of such cells. On an unbounded sheet the uniform state and its linear
stability give the wave direction, the wavelength and period at onset, and their dependence on D
diffusivity (dispersion). The same equations integrated on the 10 x 10 walled square of the task
(simulate_sheet), or along the read axis alone (simulate_line), give the saturated wave, its response to
cuts of the slope cue, to D diffusivity and to an imposed spacing.

Nothing here is fitted to either simulated tissue. Run after pages/tools/sim.py and pages/analysis/run_traveling_waves.py
have written the replays (see measure.py): writes pages/data/108.json and 108_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.fft import dct, dctn, idct, idctn
from scipy.signal import find_peaks
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
from read_waves import infer
RAW = REPLAYS / "108"
SEEDS = range(67201, 67213)
SHEET, GRID, CELLS = 10., 64, 104
VOXEL = (SHEET/GRID)**2
DENSITY = CELLS/SHEET**2
FIELD = {"A": (.02, .2), "C": (.2, .2), "D": (.2, .02)}      # diffusion (length^2/h), decay (1/h). C: neural only
AXIS = np.array([.556, -.831])                               # (vertical, horizontal) read direction of the slope cue
LAGS = 12
DIFFUSION = (.05, .1, .2, .3, .4)
SUPPLY = (.5, .6, .7, .8, .9, 1.)                            # A loading scaled from hour 0
SUPPLY_CUTS = ("supply+flat_D_at_Dall", "supply+cut_Dg_D", "supply+hold_A_at_Dall")   # neural, at 60% supply from hour 72
CONDITIONS = ("native", "cut_Dg_P", "cut_Dg_R", "cut_Dg_PR", "hold_A_at_D", "hold_A_at_Dall",
              "hold_A_at_Dall+flat_A_at_Dall", "hold_A_at_P",
              "hold_A_at_R", "hold_C", "supply", "supply+hold_C", "imprint_3", "imprint_8",
              *(f"supply_x{f:g}" for f in SUPPLY if f != 1.),
              *(f"diffD_{d:g}" for d in DIFFUSION if d != .2))


# Level 2: the medium ----------------------------------------------------------------------------

def stencil(positions):
    """Bilinear weights of each cell on the four grid cells under it (deposition and sensing)."""
    g = positions/(SHEET/GRID) - .5
    low = np.floor(g).astype(int)
    f = g - low
    for dy in (0, 1):
        for dx in (0, 1):
            yield (np.clip(low[:, 0] + dy, 0, GRID - 1), np.clip(low[:, 1] + dx, 0, GRID - 1),
                   (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1]))


def kernel(positions, ligand, lags=LAGS):
    """Sensed level per unit released tau hours earlier: by the releasing cell itself, and by every cell."""
    diffusion, decay = FIELD[ligand]
    theta = np.pi*np.arange(GRID)/GRID
    rate = diffusion/VOXEL*(4 - 2*np.cos(theta)[:, None] - 2*np.cos(theta)[None, :]) + decay
    factor = np.exp(-rate)
    marks = list(stencil(positions))

    def propagate(field):
        rows = []
        for _ in range(lags):
            field = idctn(dctn(field, type=2, norm="ortho")*factor, type=2, norm="ortho")
            rows.append(field)
        return rows

    everyone = np.zeros((GRID, GRID))
    for iy, ix, w in marks:
        np.add.at(everyone, (iy, ix), w/VOXEL)
    total = np.array([np.mean(sum(w*f[iy, ix] for iy, ix, w in marks)) for f in propagate(everyone)])
    own = []
    for c in range(0, len(positions), 4):
        one = np.zeros((GRID, GRID))
        for iy, ix, w in marks:
            one[iy[c], ix[c]] += w[c]/VOXEL
        own.append([sum(w[c]*f[iy[c], ix[c]] for iy, ix, w in marks) for f in propagate(one)])
    return np.mean(own, axis=0), total


def self_deposit(positions):
    """Concentration under a cell per unit of its own release, before transport: sum of w^2 over a voxel."""
    weights = np.array([w for _, _, w in stencil(positions)])
    return float((weights**2).sum(axis=0).mean()/VOXEL)


# Level 1: the cell ------------------------------------------------------------------------------

def store_step(store, production, loss, release):
    """Exact hourly update of dx/dt = p - (loss + release) x, and the amount released in the hour."""
    k = np.maximum(loss + release, .01)
    decay = np.exp(-k)
    steady = production/k
    phi1 = (1 - decay)/k
    return store*decay + steady*(1 - decay), release*(store*phi1 + steady*(1 - phi1))


def rule(a, d, g, *, synthesis_slope=1.15, export_slope=.85, supply=1., a_at_d=None, a_at_synthesis=None,
         a_at_export=None):
    """Hourly rates of the symbolic rule. Keywords remove one input from one action, as the cuts do."""
    level = lambda value: ((a if value is None else value) - 5)/6.5
    return dict(
        pA=supply*expit(6*(synthesis_slope*g - level(a_at_synthesis) + .30)),
        rA=expit(4*(export_slope*g + level(a_at_export) - .05)),
        rD=expit(2.5*((a if a_at_d is None else a_at_d) - 6)),
        uD=.04*expit(2*(d - 7.2)))


def advance(stores, a, d, g, k0, forced=None, **cuts):
    """One hour of one cell: new stores (A, D), the A released, and the net D added to the medium."""
    act = rule(a, d, g, **cuts)
    drive = dict(pA=act["pA"], dA=.002, rA=act["rA"], pD=.43, dD=.08, rD=act["rD"])
    if forced is not None:
        drive.update(forced)
    store_a, q_a = store_step(stores[0], drive["pA"], drive["dA"], drive["rA"])
    store_d, q_d = store_step(stores[1], drive["pD"], drive["dD"], drive["rD"])
    net_d = q_d - act["uD"]*(d + k0*q_d)
    return (store_a, store_d), q_a, net_d, dict(q_d=q_d, **drive)


def imprint(time, s, spacing):
    """The imposed drive: a plane wave of the given spacing for the first 72 h."""
    gate = expit(5*np.sin(2*np.pi*(time/12 + s/spacing)))
    return dict(pA=.70 + 0*s, dA=.01, rA=.01 + .98*gate, pD=.40 + 0*s, dD=.14, rD=.01 + .95*gate)


# Level 3: the sheet -----------------------------------------------------------------------------

def simulate_sheet(medium, hours=192, n=40, diffusion_d=.2, seed=0, noise=1e-2, spacing=None, supply_from=None,
                   record=False, axis=AXIS, **cuts):
    """A continuum of rule-following cells on the walled square. Returns lattice positions and series.

    Fields are resolved on n x n points with no flux through the walls. A is autocrine with a share from
    the four neighbors one cell spacing away. spacing forces a plane wave for 72 h (imprint). supply_from
    is (hour, factor): A synthesis is scaled by factor from that hour (supply=factor in cuts scales it throughout).
    """
    own, rest, k0 = medium
    ds = SHEET/n
    y, x = np.meshgrid((np.arange(n) + .5)*ds, (np.arange(n) + .5)*ds, indexing="ij")
    s = (y - 5)*axis[0] + (x - 5)*axis[1]
    rng = np.random.default_rng(seed)
    stores = (noise*rng.random((n, n)), np.zeros((n, n)))
    history = np.zeros((n, n, len(own)))
    d = np.zeros((n, n))
    k = np.pi*np.arange(n)/SHEET
    k2 = k[:, None]**2 + k[None, :]**2
    f_d = np.exp(-(diffusion_d*k2 + FIELD["D"][1]))
    m = int(round(1/ds))

    def neighbors(h):
        p = np.pad(h, ((m, m), (m, m), (0, 0)), mode="edge")
        return (p[2*m:, m:-m] + p[:-2*m, m:-m] + p[m:-m, 2*m:] + p[m:-m, :-2*m])/4

    pick = np.arange(10)*n//10 + n//20
    series = {key: [] for key in ("flux", "store", "A", "slope", "flux_D")}
    for time in range(hours):
        a = history @ own + neighbors(history) @ rest
        p = np.pad(d, 1, mode="edge")
        g = axis[0]*(p[2:, 1:-1] - p[:-2, 1:-1])/(2*ds) + axis[1]*(p[1:-1, 2:] - p[1:-1, :-2])/(2*ds)
        extra = dict(cuts)
        if supply_from and time >= supply_from[0]:
            extra["supply"] = supply_from[1]
        forced = imprint(time, s, spacing) if spacing and time < 72 else None
        before = stores[0]
        stores, q_a, net_d, act = advance(stores, a, d, g, k0, forced, **extra)
        d = idctn(dctn(np.maximum(d + DENSITY*net_d, 0), type=2, norm="ortho")*f_d, type=2, norm="ortho")
        history = np.concatenate([q_a[..., None], history[..., :-1]], axis=-1)
        for key, value in (("flux", q_a), ("store", before), ("A", a), ("slope", g), ("flux_D", act["q_d"])):
            if record or key == "flux":
                series[key].append(value[np.ix_(pick, pick)].ravel())
    positions = np.stack([y[np.ix_(pick, pick)].ravel(), x[np.ix_(pick, pick)].ravel()], axis=1)
    return positions, {key: np.array(value) for key, value in series.items() if value}


def simulate_line(medium, hours=400, length=40., ds=.277, diffusion_d=.2, seed=0, noise=1e-2, **cuts):
    """Plane waves along the read axis: the same cells on a line, with fields uniform across it."""
    own, rest, k0 = medium
    n = int(round(length/ds))
    s = (np.arange(n) + .5)*length/n
    rng = np.random.default_rng(seed)
    stores = (noise*rng.random(n), np.zeros(n))
    history = np.zeros((n, len(own)))
    d = np.zeros(n)
    k = np.pi*np.arange(n)/length
    f_d = np.exp(-(diffusion_d*k**2 + FIELD["D"][1]))
    offsets = [int(round(abs(component)/(length/n))) for component in AXIS]
    reach = max(offsets)

    def neighbors(h):
        p = np.pad(h, ((reach, reach), (0, 0)), mode="edge")
        return sum(p[reach + o:reach + o + n] + p[reach - o:reach - o + n] for o in offsets)/4

    flux = []
    for _ in range(hours):
        a = history @ own + neighbors(history) @ rest
        p = np.pad(d, 1, mode="edge")
        g = (p[2:] - p[:-2])/(2*length/n)
        stores, q_a, net_d, _ = advance(stores, a, d, g, k0, **cuts)
        d = idct(dct(np.maximum(d + DENSITY*net_d, 0), type=2, norm="ortho")*f_d, type=2, norm="ortho")
        history = np.concatenate([q_a[:, None], history[:, :-1]], axis=1)
        flux.append(q_a)
    return s, np.array(flux)


def read_line(s, flux, margin=10.):
    """Period and wavelength of a plane wave on the line, away from its ends (as read_waves.infer in 1-D)."""
    keep = (s > margin) & (s < s.max() - margin)
    s, q = s[keep], flux[-72:, keep]
    periods = np.arange(7., 24.0001, .15)
    t = np.arange(len(q), dtype=float) - (len(q) - 1)/2
    x = q - q.mean(axis=0)
    x = x - np.outer(t, t @ x/(t @ t))
    coefficient = 2/len(t)*np.exp(-2j*np.pi*t[None, :]/periods[:, None]) @ x
    total = np.mean(abs(coefficient)**2, axis=1)
    best = int(np.argmax(total))
    z, energy = coefficient[best], max(total[best], 1e-16)
    ks = np.linspace(.05, 2*np.pi/1.8, 3000)
    carrier = np.exp(-1j*np.outer(ks, s - s.mean()))
    power = (abs(carrier @ z/len(z))**2 - abs(carrier.conj() @ z/len(z))**2)/energy
    j = int(np.argmax(power))
    return dict(period=float(periods[best]), wavelength=float(2*np.pi/ks[j]), power=float(power[j]),
                amplitude=float(np.sqrt(energy)))


# Linear theory on an unbounded sheet ------------------------------------------------------------

def uniform_state(medium, hours=3000, **cuts):
    """The state every cell settles to when the D field is flat (slope cue zero)."""
    own, rest, k0 = medium
    stores, history, d = (0., 0.), np.zeros(len(own)), 0.
    for _ in range(hours):
        a = history @ (own + rest)
        stores, q_a, net_d, _ = advance(stores, a, d, 0., k0, **cuts)
        d = (d + DENSITY*net_d)*np.exp(-FIELD["D"][1])
        history = np.r_[q_a, history[:-1]]
    return np.array([*stores, history @ (own + rest), d, 0.]), float(q_a)


def jacobian(state, k0, **cuts):
    """Derivatives of (A store, D store, A release, net D) with respect to (A store, D store, A, D, slope)."""
    def local(x):
        stores, q_a, net_d, _ = advance(tuple(x[:2]), x[2], x[3], x[4], k0, **cuts)
        return np.array([*stores, q_a, DENSITY*net_d])

    columns = []
    for i in range(5):
        up, down = state.copy(), state.copy()
        up[i] += 1e-5
        down[i] -= 1e-5
        columns.append((local(up) - local(down))/2e-5)
    return np.array(columns).T


def growth(k, jac, medium, diffusion_d=.2, every=False):
    """Leading hourly multiplier z of a perturbation exp(i k s) z^t of the uniform state."""
    own, rest, _ = medium
    lags = len(own)
    size = 2 + lags + 1                       # A store, D store, the last A releases, the D field
    sense = np.zeros((5, size), complex)
    sense[0, 0] = sense[1, 1] = 1
    sense[2, 2:2 + lags] = own + rest*(np.cos(AXIS[0]*k) + np.cos(AXIS[1]*k))/2
    sense[3, 2 + lags] = 1
    sense[4, 2 + lags] = 1j*k
    out = jac @ sense
    step = np.zeros((size, size), complex)
    step[:3] = out[:3]
    for lag in range(1, lags):
        step[2 + lag, 1 + lag] = 1
    f_d = np.exp(-(diffusion_d*k**2 + FIELD["D"][1]))
    step[2 + lags] = f_d*out[3]
    step[2 + lags, 2 + lags] += f_d
    z = np.linalg.eigvals(step)
    return z if every else z[np.argmax(abs(z))]


def dispersion(medium, diffusion_d=.2, **cuts):
    state, release = uniform_state(medium, **cuts)
    jac = jacobian(state, medium[2], **cuts)
    ks = np.linspace(.02, 3.2, 637)
    z = np.array([growth(k, jac, medium, diffusion_d) for k in ks])
    best = int(np.argmax(abs(z)))
    # Ripples that travel the other way (toward higher s): the largest multiplier with arg z < 0.
    against = np.array([max(abs(v) for v in growth(k, jac, medium, diffusion_d, every=True) if np.angle(v) < -1e-9)
                        for k in ks])
    cell = growth(1e-6, jac, medium, diffusion_d)
    return dict(k=ks, z=z, against=against, wavelength=float(2*np.pi/ks[best]), rate=float(abs(z[best])),
                period=float(2*np.pi/abs(np.angle(z[best]))), toward_low_s=bool(np.angle(z[best]) > 0),
                x=float(diffusion_d*ks[best]**2), cell_rate=float(abs(cell)),
                cell_period=float(2*np.pi/abs(np.angle(cell))) if abs(np.angle(cell)) > 1e-9 else np.inf,
                state=state, jac=jac, release=release)


def steepest_slope(theta, loss, mu=.02):
    """x = D k^2 at which a D source oscillating at angular rate theta casts the largest slope."""
    x = np.linspace(.01, 2, 2000)
    gain = np.sqrt(x)*np.exp(-x)/abs(np.exp(1j*theta) - (1 - loss)*np.exp(-x - mu))
    return float(x[np.argmax(gain)])


# Readings of the simulated tissues --------------------------------------------------------------

def load(arm, condition, seed):
    """arm "graded": replays of refinements/aligned_traveling_waves_graded_D.py, kept in RAW/graded_D."""
    path = RAW/f"graded_D/symbolic-{condition}-{seed}.npz" if arm == "graded" else RAW/f"{arm}-{condition}-{seed}.npz"
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def reading(infer, positions, flux):
    fit = infer(np.asarray(positions, float), np.asarray(flux[-72:], float))
    return dict(period=float(fit["period"]), wavelength=float(fit["wavelength"]), power=float(fit["directed_power"]),
                angle=float(fit["angle_error_deg"]), amplitude=float(fit["harmonic_amplitude"]))


WINDOWS = list(range(24, 169, 12))


def spacing_course(infer, positions, flux):
    """Wavenumber along the fitted direction in 24 h windows (rad per unit). NaN where no wave is read."""
    out = []
    for start in WINDOWS:
        fit = infer(np.asarray(positions, float), np.asarray(flux[start:start + 24], float))
        out.append(2*np.pi/fit["wavelength"] if fit["directed_power"] > .05 else np.nan)
    return out


def pulses(flux, others, cells, first=96, last=186, reach=6):
    """Average of each series around the release peaks of the chosen cells (lags -reach..reach hours)."""
    rows = {name: [] for name in ("flux", *others)}
    for cell in cells:
        signal = flux[:, cell]
        peaks, _ = find_peaks(signal, distance=5, prominence=max(.05, .2*np.ptp(signal[first:])))
        for peak in peaks[(peaks >= first) & (peaks < last)]:
            rows["flux"].append(signal[peak - reach:peak + reach + 1])
            for name, series in others.items():
                rows[name].append(series[peak - reach:peak + reach + 1, cell])
    return {name: np.mean(value, axis=0).tolist() for name, value in rows.items()}, len(rows["flux"])


def central(positions):
    return np.flatnonzero((abs(positions - 5) <= 2.6).all(axis=1))


def main():
    data = {}

    # Open-loop responses ------------------------------------------------------------------------
    probe = np.load(RAW/"probe.npz")
    heads = dict(synthesis_A=4, export_A=12, export_D=15, synthesis_D=7, export_C=14, synthesis_C=6, uptake_D=19)
    data["dose"] = {f"grid_{axis}": probe[f"grid_{axis}"].tolist() for axis in "AgCD"}
    for arm in ("neural", "symbolic"):
        for axis in "AgCD":
            for name, column in heads.items():
                data["dose"][f"{arm}_{name}_by_{axis}"] = probe[f"{arm}_by_{axis}"][:, column].tolist()
    natural = probe["natural"]
    data["dose"]["natural"] = {name: np.percentile(values, [5, 50, 95]).tolist() for name, values in
                               (("A", natural[:, 6]), ("C", natural[:, 12]), ("D", natural[:, 15]),
                                ("g", probe["natural_slope"]))}

    # Closed-loop worlds -------------------------------------------------------------------------
    rows = []
    for arm in ("neural", "symbolic"):
        for condition in CONDITIONS:
            for seed in SEEDS:
                run = load(arm, condition, seed)
                rows.append(dict(arm=arm, condition=condition, seed=seed,
                                 score=float(run["score"]) if "score" in run else float(run["global_reward"].mean()),
                                 **reading(infer, run["pos"][-72:].mean(axis=0), run["flux"][:, :, 0]),
                                 release=float(run["flux"][-72:, :, 0].mean())))
    worlds = pd.DataFrame(rows)
    worlds["speed"] = worlds.wavelength/worlds.period
    worlds.to_csv(HERE.parent/"data/108_worlds.csv", index=False)
    keys = ("score", "period", "wavelength", "power", "amplitude", "speed", "angle")
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in keys}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # The medium ---------------------------------------------------------------------------------
    positions = load("neural", "native", 67201)["pos"][100]
    own_a, all_a = kernel(positions, "A")
    _, all_d = kernel(positions, "D")
    k0 = self_deposit(positions)
    medium = (own_a, all_a - own_a, k0)
    checks = {}
    distance = np.linalg.norm(positions[:, None] - positions[None], axis=-1)
    nearest = np.argsort(distance, axis=1)[:, 1:5]
    for arm in ("neural", "symbolic"):
        run = load(arm, "native", 67201)
        q, sensed = run["flux"][:, :, 0].astype(float), run["obs"][:, :, 0].astype(float)
        predicted = np.zeros_like(q)
        for lag in range(LAGS):
            predicted[lag + 1:] += own_a[lag]*q[:-lag - 1] + (all_a - own_a)[lag]*q[:-lag - 1][:, nearest].mean(axis=2)
        checks[arm] = dict(A_r2=float(1 - np.var((sensed - predicted)[60:])/np.var(sensed[60:])),
                           A_bias=float((sensed - predicted)[60:].mean()))
        # One step of the sheet-mean D balance with uptake of the cell's own deposit.
        for name, column, flux_column, rate in (("D", 2, 2, 8),):
            level = run["obs"][:, :, column].astype(float)
            flux = run["flux"][:, :, flux_column].astype(float)
            uptake = run["act"][:, :, rate].astype(float)
            mean = run["field_mean"][:, 3].astype(float)
            net = (flux - uptake*(level + k0*flux)).mean(axis=1)
            plain = flux.mean(axis=1) - (uptake*level).mean(axis=1)
            step = (mean[:-1] + DENSITY*net[1:])*np.exp(-FIELD[name][1])
            no_self = (mean[:-1] + DENSITY*plain[1:])*np.exp(-FIELD[name][1])
            checks[arm][f"{name}_step_rms"] = float(np.sqrt(np.mean((step - mean[1:])[60:]**2)))
            checks[arm][f"{name}_step_rms_without_self"] = float(np.sqrt(np.mean((no_self - mean[1:])[60:]**2)))
            checks[arm][f"{name}_mean"] = float(mean[60:].mean())
    data["medium"] = dict(own_A=own_a.tolist(), all_A=all_a.tolist(), all_D=all_d.tolist(),
                          self_deposit=k0, density=DENSITY, checks=checks)

    # Linear theory ------------------------------------------------------------------------------
    base = dispersion(medium)
    state = base["state"]
    rates = rule(state[2], state[3], 0.)
    loss_d = -base["jac"][3, 3]
    data["linear"] = dict(
        wavelength_grid=(2*np.pi/base["k"]).tolist(), rate=abs(base["z"]).tolist(), rate_against=base["against"].tolist(),
        period_grid=(2*np.pi/np.maximum(abs(np.angle(base["z"])), 1e-9)).tolist(),
        wavelength=base["wavelength"], period=base["period"], growth=base["rate"], x=base["x"],
        toward_low_s=base["toward_low_s"], cell_rate=base["cell_rate"], cell_period=base["cell_period"],
        uniform=dict(store_A=state[0], store_D=state[1], A=state[2], D=state[3], release=float(base["release"]),
                     **{k: float(v) for k, v in rates.items()}),
        D_loss=float(loss_d), x_steepest=steepest_slope(2*np.pi/base["period"], loss_d),
        jacobian=base["jac"].round(4).tolist(),
        cuts={name: {k: float(v) for k, v in dispersion(medium, **cut).items() if k in ("wavelength", "period", "rate")}
              for name, cut in (("cut_Dg_P", dict(synthesis_slope=0.)), ("cut_Dg_R", dict(export_slope=0.)),
                                ("cut_Dg_PR", dict(synthesis_slope=0., export_slope=0.)))})

    # A cell without the slope cue: the model cell in a flat D field from empty stores, and one central
    # cell of each simulated sheet with the D slope hidden from both A gates (first world).
    own_k, rest_k, _ = medium
    stores, history, d_flat, trace = (0., 0.), np.zeros(len(own_k)), 0., []
    for _ in range(96):
        stores, q_flat, net_d, _ = advance(stores, history @ (own_k + rest_k), d_flat, 0., k0)
        d_flat = (d_flat + DENSITY*net_d)*np.exp(-FIELD["D"][1])
        history = np.r_[q_flat, history[:-1]]
        trace.append(float(q_flat))
    data["lone"] = dict(hours=list(range(96)), model=trace)
    for arm in ("neural", "symbolic"):
        run = load(arm, "cut_Dg_PR", 67201)
        cell = int(np.argmin(np.linalg.norm(run["pos"][100] - 5, axis=1)))
        data["lone"][arm] = run["flux"][:96, cell, 0].astype(float).tolist()
        data["lone"][f"{arm}_intact"] = load(arm, "native", 67201)["flux"][:96, cell, 0].astype(float).tolist()
    scan = np.round(np.r_[.04, np.arange(.05, .4501, .025)], 3)
    onset = [dispersion(medium, diffusion_d=float(v)) for v in scan]
    data["diffusion"] = dict(scan=scan.tolist(), onset_wavelength=[o["wavelength"] for o in onset],
                             onset_period=[o["period"] for o in onset], onset_x=[o["x"] for o in onset])

    # The saturated wave on the square sheet and on the line -----------------------------------
    cuts = {"native": {}, "cut_Dg_P": dict(synthesis_slope=0.), "cut_Dg_R": dict(export_slope=0.),
            "cut_Dg_PR": dict(synthesis_slope=0., export_slope=0.), "hold_A_at_D": dict(a_at_d=5.35),
            "hold_A_at_P": dict(a_at_synthesis=5.35), "hold_A_at_R": dict(a_at_export=5.35),
            "supply": dict(supply_from=(72, .6)), **{f"supply_x{f:g}": dict(supply=f) for f in SUPPLY if f != 1.}}
    model = {}
    for name, cut in cuts.items():
        runs = [reading(infer, *(lambda p, s: (p, s["flux"]))(*simulate_sheet(medium, seed=seed, **cut))) for seed in range(4)]
        model[name] = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
        model[name]["wavelength_range"] = [float(min(r["wavelength"] for r in runs)), float(max(r["wavelength"] for r in runs))]
        model[name]["period_range"] = [float(min(r["period"] for r in runs)), float(max(r["period"] for r in runs))]
    data["model"] = dict(sheet=model, line={})
    # The rule with a graded D export, 0.6 sigmoid(A - 7), fitted to the neural response (tested, not adopted).
    graded = {}
    for condition in ("native", "cut_Dg_P", "cut_Dg_R"):
        fits = [reading(infer, (run := load("graded", condition, seed))["pos"][-72:].mean(axis=0), run["flux"][:, :, 0]) for seed in SEEDS]
        graded[condition] = {k: float(np.mean([f[k] for f in fits])) for k in ("period", "wavelength", "power", "amplitude")}
    data["graded"] = graded

    # Reduced supply: A released per pulse (mean release x period), and the neural routes tested at 60% supply.
    per_pulse = lambda arm, condition: float((worlds[(worlds.arm == arm) & (worlds.condition == condition)]
                                              .eval("release*period")).mean())
    routes = {}
    for condition in SUPPLY_CUTS:
        periods = [reading(infer, (run := load("neural", condition, seed))["pos"][-72:].mean(axis=0), run["flux"][:, :, 0])["period"]
                   for seed in SEEDS]
        difference = np.array(periods) - worlds[(worlds.arm == "neural") & (worlds.condition == "supply")].sort_values("seed").period.to_numpy()
        half = 2.200985*difference.std(ddof=1)/np.sqrt(len(difference))
        routes[condition.split("+", 1)[1]] = [float(difference.mean()), float(difference.mean() - half), float(difference.mean() + half)]
    data["supply"] = dict(factors=list(SUPPLY), routes=routes,
                          low=dict(neural_full=per_pulse("neural", "native"), neural_low=per_pulse("neural", "supply_x0.6"),
                                   symbolic_full=per_pulse("symbolic", "native"), symbolic_low=per_pulse("symbolic", "supply_x0.6")))
    for name in ("native", "cut_Dg_P", "cut_Dg_R"):
        data["model"]["line"][name] = read_line(*simulate_line(medium, **cuts[name]))
    data["model"]["long_run"] = reading(infer, *(lambda p, s: (p, s["flux"]))(*simulate_sheet(medium, hours=600)))
    # The same rule reading the slope along a side of the square instead of the oblique axis.
    data["model"]["aligned"] = reading(infer, *(lambda p, s: (p, s["flux"]))(*simulate_sheet(medium, axis=np.array([1., 0.]))))
    data["model"]["fine_grid"] = reading(infer, *(lambda p, s: (p, s["flux"]))(*simulate_sheet(medium, n=60)))

    sheet_scan, line_scan = [], []
    for value in scan:
        runs = [reading(infer, *(lambda p, s: (p, s["flux"]))(*simulate_sheet(medium, diffusion_d=float(value), seed=seed)))
                for seed in range(4)]
        sheet_scan.append({k: float(np.median([r[k] for r in runs])) for k in ("period", "wavelength", "power")})
        line_scan.append(read_line(*simulate_line(medium, diffusion_d=float(value))))
    data["diffusion"].update(
        sheet_wavelength=[r["wavelength"] for r in sheet_scan], sheet_period=[r["period"] for r in sheet_scan],
        sheet_power=[r["power"] for r in sheet_scan],
        line_wavelength=[r["wavelength"] for r in line_scan], line_period=[r["period"] for r in line_scan],
        tested=list(DIFFUSION))

    # One pulse: series around release peaks of central cells -----------------------------------
    data["pulse"] = {"lag": list(range(-6, 7))}
    for arm in ("neural", "symbolic"):
        collected = []
        for seed in SEEDS:
            run = load(arm, "native", seed)
            obs = run["obs"].astype(float)
            others = dict(slope=AXIS[0]*obs[:, :, 4] + AXIS[1]*obs[:, :, 3], store=run["store"][:, :, 0].astype(float),
                          A=obs[:, :, 0], flux_D=run["flux"][:, :, 2].astype(float))
            collected.append(pulses(run["flux"][:, :, 0].astype(float), others, central(run["pos"][100])))
        weights = np.array([count for _, count in collected], float)
        data["pulse"][arm] = {name: (np.array([c[name] for c, _ in collected]).T @ weights/weights.sum()).tolist()
                              for name in collected[0][0]}
        data["pulse"][arm]["events"] = int(weights.sum())
    positions_m, series = simulate_sheet(medium, record=True)
    others = {name: series[name] for name in ("slope", "store", "A", "flux_D")}
    data["pulse"]["model"], count = pulses(series["flux"], others, central(positions_m))
    data["pulse"]["model"]["events"] = count

    # Recovery from an imposed spacing -------------------------------------------------------------
    data["imprint"] = {"hours": [start + 12 for start in WINDOWS]}
    for spacing in (3, 8):
        for arm in ("neural", "symbolic"):
            courses = []
            for seed in SEEDS:
                run = load(arm, f"imprint_{spacing}", seed)
                courses.append(spacing_course(infer, run["pos"][72:].mean(axis=0), run["flux"][:, :, 0]))
            data["imprint"][f"{arm}_{spacing}"] = np.array(courses).tolist()
        courses = []
        for seed in range(4):
            positions_m, series = simulate_sheet(medium, spacing=spacing, seed=seed)
            courses.append(spacing_course(infer, positions_m, series["flux"]))
        data["imprint"][f"model_{spacing}"] = np.nanmean(courses, axis=0).tolist()
    for arm in ("neural", "symbolic"):
        data["imprint"][f"{arm}_free"] = np.array(
            [spacing_course(infer, (run := load(arm, "native", seed))["pos"][72:].mean(axis=0), run["flux"][:, :, 0])
             for seed in SEEDS]).tolist()
    positions_m, series = simulate_sheet(medium)
    data["imprint"]["model_free"] = spacing_course(infer, positions_m, series["flux"])

    # Crests in space and time: A release along the read axis, cells within 2.5 units of the midline.
    edges = np.linspace(-5, 5, 17)

    def kymograph(positions_k, flux):
        along = (positions_k - 5) @ AXIS
        across = (positions_k - 5) @ np.array([-AXIS[1], AXIS[0]])
        rows = []
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (along >= low) & (along < high) & (abs(across) <= 2.5)
            rows.append(flux[150:187, mask].mean(axis=1) if mask.any() else np.full(37, np.nan))
        return np.array(rows).tolist()

    data["kymograph"] = dict(edges=edges.tolist(), hours=list(range(37)))
    for arm in ("neural", "symbolic"):
        run = load(arm, "native", 67201)
        data["kymograph"][arm] = kymograph(run["pos"][100].astype(float), run["flux"][:, :, 0].astype(float))
    data["kymograph"]["model"] = kymograph(positions_m, series["flux"])

    # Paired effects of each intervention (mean and 95% interval across 12 matched worlds).
    def effect(arm, condition, reference, key):
        table = worlds[worlds.arm == arm].pivot(index="seed", columns="condition", values=key)
        difference = (table[condition] - table[reference]).to_numpy()
        half = 2.200985*difference.std(ddof=1)/np.sqrt(len(difference))
        return [float(difference.mean()), float(difference.mean() - half), float(difference.mean() + half)]

    data["effects"] = {f"{arm}/{condition}/{key}": effect(arm, condition, reference, key)
                       for arm in ("neural", "symbolic")
                       for condition, reference in (("cut_Dg_P", "native"), ("cut_Dg_R", "native"), ("cut_Dg_PR", "native"),
                                                    ("hold_A_at_D", "native"), ("hold_A_at_Dall", "native"),
                                                    ("hold_A_at_Dall+flat_A_at_Dall", "native"),
                                                    ("hold_A_at_P", "native"), ("hold_A_at_R", "native"),
                                                    ("hold_C", "native"), ("supply", "native"), ("supply+hold_C", "supply"),
                                                    *((f"supply_x{f:g}", "native") for f in SUPPLY if f != 1.))
                       for key in ("period", "wavelength", "score", "power", "amplitude")}

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, (float, np.floating)):
            return None if not np.isfinite(value) else round(float(value), 5)
        if isinstance(value, (np.integer, np.bool_)):
            return value.item()
        return value

    (HERE.parent/"data/108.json").write_text(json.dumps(clean(data), indent=1) + "\n")

    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print("medium own_A", own_a[:6].round(3), "sum", own_a.sum().round(2), "rest sum", (all_a - own_a).sum().round(2), "K0", round(k0, 2))
    print("checks", checks)
    print("linear", {k: v for k, v in data["linear"].items() if k not in ("wavelength_grid", "rate", "rate_against", "period_grid", "jacobian")})
    print("model sheet", json.dumps(model, indent=0)[:3000])
    print("model line", data["model"]["line"], "long", data["model"]["long_run"], "fine", data["model"]["fine_grid"])
    print("diffusion scan", scan, "\n onset", np.round(data["diffusion"]["onset_wavelength"], 2), "\n sheet", np.round(data["diffusion"]["sheet_wavelength"], 2),
          np.round(data["diffusion"]["sheet_period"], 2), "\n line", np.round(data["diffusion"]["line_wavelength"], 2), np.round(data["diffusion"]["line_period"], 2))
    print(worlds.groupby(["arm", "condition"])[["score", "period", "wavelength", "power", "amplitude", "speed"]].mean().round(3).to_string())
    for name, value in data["effects"].items():
        if name.endswith(("period", "score", "wavelength")):
            print("effect", name, np.round(value, 3))
    for key in ("neural_3", "symbolic_3", "model_3", "neural_8", "symbolic_8", "model_8", "neural_free", "symbolic_free", "model_free"):
        value = np.array(data["imprint"][key], float)
        print("imprint", key, np.round(2*np.pi/(np.nanmedian(value, axis=0) if value.ndim == 2 else value), 2))
    print("pulse", {arm: {k: np.round(v, 2) for k, v in data["pulse"][arm].items()} for arm in ("neural", "symbolic", "model")})


if __name__ == "__main__":
    main()
