# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of the synchronized oscillator and the measurements drawn on its page.

Level 1, the cell. Hourly rates follow the symbolic rule (refinements/aligned_synchronized_oscillation.py): A synthesis switches
off above D = 1.42, A raises D synthesis and opens D release, D lowers D synthesis, and A closes D uptake.
Stores integrate exactly within the hour.

Level 2, the medium. A is short-range. A cell reads the A that it released (an autocrine kernel from the
diffusion and decay of a point release) plus a small share from the sheet. D is long-range. Every cell
reads the sheet mean, which gains n q_D and loses n U(e) D per hour, plus the footprint of the amount by
which its own release and removal of D differed from the sheet average. U(e) is the supply-limited uptake
of a cell that can at most empty the grid cells under it.

Level 3, the sheet. A population of such cells sharing D gives the period. Two populations that exchange
D at the rate of the slowest antisymmetric diffusion mode give the recovery of a phase difference.

The constants of the rule were fitted to the probed responses of the trained policy (aligned_synchronized_oscillation.md). Nothing
in the model is fitted to either simulated sheet. Run after pages/tools/sim.py and pages/analysis/run_synchronized_oscillation.py
have written the replays (see measure.py): writes pages/data/105.json and pages/data/105_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.fft import dctn, idctn
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "105"
FILM = REPLAYS / "filmstrips/105-checkpoint.npz"
SEEDS = range(67201, 67213)
SHEET, GRID, CELLS = 10., 64, 104
VOXEL = (SHEET/GRID)**2
DENSITY = CELLS/SHEET**2
FIELD = {"A": (.02, .2), "D": (.2, .02)}      # diffusion (length^2/h), decay (1/h)
SCALES = (0., .02, .05, .1, .25, .5, .75, 1., 1.25)
CUTS = ("hold_D_at_A", "hold_A_at_D_synthesis", "hold_D_at_D_synthesis", "hold_A_at_D_release", "hold_A_at_D_uptake")
TRANSPLANT, COURSE = range(33321, 33333), range(2161, 2173)
MODE_RATE = {"open": .013273, "Dwall": -.000278}      # decay of the lag (1/h), set in a separate transplant three hours apart
MEDIAN = {"A": 3.76, "D": 1.42}               # what a cut action reads in place of the sensed level


def stencil(positions):
    """Bilinear weights of each cell on the four grid cells under it (deposition and sensing)."""
    g = positions/(SHEET/GRID) - .5
    low = np.floor(g).astype(int)
    f = g - low
    for dy in (0, 1):
        for dx in (0, 1):
            yield (np.clip(low[:, 0] + dy, 0, GRID - 1), np.clip(low[:, 1] + dx, 0, GRID - 1),
                   (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1]))


def medium(positions, ligand, lags=24):
    """Sensed level per unit released tau hours earlier: by the releasing cell itself, and by every cell."""
    diffusion, decay = FIELD[ligand]
    # The simulator's exact hourly step: the five-point Laplacian in cosine-mode space, with decay.
    theta = np.pi*np.arange(GRID)/GRID
    factor = np.exp(-(diffusion*(4 - 2*np.cos(theta[:, None]) - 2*np.cos(theta[None, :]))/VOXEL + decay))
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


def uptake_fraction(rate, samples=4000):
    """Area a cell clears per hour at uptake rate e: sum over its four grid cells of min(e w, voxel)."""
    f = np.random.default_rng(7).random((samples, 2))
    w = np.stack([(1 - f[:, 0])*(1 - f[:, 1]), (1 - f[:, 0])*f[:, 1], f[:, 0]*(1 - f[:, 1]), f[:, 0]*f[:, 1]], axis=1)
    return np.minimum(np.asarray(rate, float)[..., None, None]*w, VOXEL).sum(axis=-1).mean(axis=-1)


def store_step(store, production, loss, release):
    """Exact hourly update of dx/dt = p - (loss + release) x, and the amount released in the hour."""
    k = np.maximum(loss + release, .01)
    decay = np.exp(-k)
    steady = production/k
    phi1 = (1 - decay)/k
    return store*decay + steady*(1 - decay), release*(store*phi1 + steady*(1 - phi1))


def simulate(hours, kernels, *, uptake=1., slabs=1, wall=False, offset=0, seed=0, hold=None, warm=240,
             own_d=None, cut=None):
    """Cells sharing D. slabs=1 is a well-mixed sheet. More slabs resolve D along one axis of the sheet.

    hold is the D level that A synthesis reads in place of the sensed one. cut names another cut of
    study_synchronized_oscillation.CUTS: that action reads the median level in place of the sensed one.

    D diffuses between slabs with reflecting ends (exact for cosine modes). wall=True also reflects D at
    the midline. After a common warm-up the right half is held back by `offset` hours: it resumes from its
    own state `offset` hours earlier, which sets the two halves that far apart on the cycle.
    Returns sheet means, and "efflux_A_halves" for the left and right halves.
    """
    own, total = kernels
    shared = total - own
    rng = np.random.default_rng(seed)
    n = CELLS//slabs
    table_e = np.linspace(0, 1, 201)
    table_u = uptake_fraction(table_e)
    own_d = np.zeros(1) if own_d is None else np.asarray(own_d)
    state = dict(a=np.zeros((slabs, n)), d=np.zeros((slabs, n)), level=np.zeros(slabs),
                 history=np.zeros((slabs, n, len(own))), net=np.zeros((slabs, n, len(own_d))))
    diffusion, decay = FIELD["D"]

    def spread(level):
        if len(level) == 1:
            return level
        k = np.pi*np.arange(len(level))/(SHEET*len(level)/slabs)
        return idctn(dctn(level, type=2, norm="ortho")*np.exp(-diffusion*k**2), type=2, norm="ortho")

    def step():
        past = state["history"]
        level_a = past @ own + (past.mean(axis=1) @ shared)[:, None]
        # The sheet mean already holds every cell's release and removal. A cell reads in addition the
        # footprint of the amount by which its own differed from the mean of its slab.
        excess = state["net"] - state["net"].mean(axis=1, keepdims=True)
        sensed_d = np.maximum(state["level"][:, None] + excess @ own_d, 0.)
        read_d = sensed_d if hold is None else hold
        new_a = expit(40*(1.42 - read_d) + 3.4*rng.standard_normal((slabs, n)))
        seen = lambda name, level: MEDIAN[name[5]] if cut == name else level
        new_d = .75*expit(.9*(seen("hold_A_at_D_synthesis", level_a) - 6.6)
                          - 4.6*(seen("hold_D_at_D_synthesis", sensed_d) - 1.42))
        open_d = .85*expit(.9*(seen("hold_A_at_D_release", level_a) - 5.1))
        rate = .62*expit(3*(2.2 - seen("hold_A_at_D_uptake", level_a)))*uptake
        state["a"], released_a = store_step(state["a"], new_a, 0., 1.)
        state["d"], released_d = store_step(state["d"], new_d, .2, open_d)
        net = released_d - np.interp(rate, table_e, table_u)*sensed_d
        state["net"] = np.concatenate([net[..., None], state["net"][..., :-1]], axis=-1)
        level = (state["level"] + DENSITY*net.mean(axis=1))*np.exp(-decay)
        half = slabs//2
        state["level"] = np.r_[spread(level[:half]), spread(level[half:])] if wall and slabs > 1 else spread(level)
        state["history"] = np.concatenate([released_a[..., None], past[..., :-1]], axis=-1)
        return dict(A=level_a.mean(), D=sensed_d.mean(), efflux_A=released_a.mean(), efflux_D=released_d.mean(),
                    uptake=rate.mean(), synthesis_D=np.mean(new_d), release_D=np.mean(open_d),
                    store_D=state["d"].mean(), efflux_A_halves=[released_a[:max(half, 1)].mean(), released_a[half:].mean()])

    saved = []
    for t in range(warm):
        step()
        saved.append({k: v.copy() for k, v in state.items()})
    if offset:
        half = slabs//2
        for k in state:
            state[k][half:] = saved[-1 - offset][k][half:]
    rows = [step() for _ in range(hours)]
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def period(series, low=6, high=40):
    """Dominant period (h) of an hourly series, from its interpolated autocorrelation peak."""
    x = np.asarray(series, float) - np.mean(series)
    if x.std() < 1e-3:
        return np.nan
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac /= ac[0]
    lags = np.arange(low, min(high, len(x)//2))
    peaks = [l for l in lags if ac[l] > ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > .15]
    if not peaks:
        return np.nan
    best = peaks[0]
    y0, y1, y2 = ac[best - 1], ac[best], ac[best + 1]
    return float(best + .5*(y0 - y2)/(y0 - 2*y1 + y2))


def transplant_lags(arm, seam, seed, signed=False):
    """Lag between the halves (h) in successive 12 h windows after the transplant at hour 72: half the
    difference between the two assignments of the donor hours, which cancels a standing lag of the world."""
    wave = np.exp(-2j*np.pi*np.arange(12)/12)
    lags = []
    for order in ("forward", "reversed"):
        with np.load(RAW/f"{arm}-transplant_{seam}_{order}-{seed}.npz") as z:
            halves = [z[k][72:].reshape(-1, 12) @ wave for k in ("half0", "half1")]
        lags.append(np.unwrap(np.angle(halves[0]*halves[1].conj()))*12/(2*np.pi))
    difference = (lags[0] - lags[1])/2
    return difference if signed else np.abs(difference)


def lag(first, second, cycle=12.):
    """Circular time separation (h) of two series from their harmonic at the cycle period."""
    t = np.arange(len(first))
    phase = [np.angle(np.sum((s - np.mean(s))*np.exp(-2j*np.pi*t/cycle))) for s in (first, second)]
    return abs(np.angle(np.exp(1j*(phase[0] - phase[1]))))*cycle/(2*np.pi)


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def main():
    data = {}
    probe = np.load(RAW/"probe.npz")
    data["dose"] = {
        "D": probe["grid_D"].tolist(), "A": probe["grid_A"].tolist(),
        **{f"{arm}_{name}": probe[f"{arm}_by_{axis}"][:, column].tolist()
           for arm in ("neural", "symbolic")
           for name, axis, column in (("synthesis_A_by_D", "D", 4), ("synthesis_D_by_A", "A", 7),
                                      ("uptake_D_by_A", "A", 19), ("release_D_by_A", "A", 15),
                                      ("synthesis_D_by_D", "D", 7), ("release_A_by_D", "D", 12),
                                      ("release_D_by_D", "D", 15), ("uptake_D_by_D", "D", 19),
                                      ("synthesis_A_by_A", "A", 4), ("release_A_by_A", "A", 12))}}
    # Response alignment: rms difference of the mean responses over the probed range, over the neural range.
    dose = data["dose"]
    data["alignment"] = {name: float(np.sqrt(np.mean((np.array(dose["symbolic_" + name]) - dose["neural_" + name])**2))
                                     / np.ptp(dose["neural_" + name]))
                         for name in (k[7:] for k in dose if k.startswith("neural_"))}

    conditions = ["native", *CUTS, *(f"uptake_x{s:g}" for s in SCALES if s != 1.)]
    rows = []
    for arm in ("neural", "symbolic"):
        for condition in conditions:
            for seed in SEEDS:
                run = load(arm, condition, seed)
                late = run["efflux_A"][72:]
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 period=period(late), amplitude=float(np.percentile(late, 95) - np.percentile(late, 5)),
                                 mean_D=float(run["sensed_D"][72:].mean()),
                                 low_D=float(np.percentile(run["sensed_D"][72:], 5)),
                                 high_D=float(np.percentile(run["sensed_D"][72:], 95)),
                                 efflux_D=float(run["efflux_D"][72:].mean()),
                                 store_D=float(run["store_D"][72:].mean()),
                                 uptake_D=float(run["uptake_D"][72:].mean())))
        if arm == "symbolic":       # the rule reads nothing but the levels of A and D
            continue
        for seed in SEEDS:          # the neural policy with every other input held at its recorded median
            run = load(arm, "only_A_and_D", seed)
            late = run["efflux_A"][72:]
            rows.append(dict(arm=arm, condition="only_A_and_D", seed=seed, score=float(run["score"]),
                             period=period(late), amplitude=float(np.percentile(late, 95) - np.percentile(late, 5)),
                             mean_D=float(run["sensed_D"][72:].mean()),
                             low_D=float(np.percentile(run["sensed_D"][72:], 5)),
                             high_D=float(np.percentile(run["sensed_D"][72:], 95)),
                             efflux_D=float(run["efflux_D"][72:].mean()),
                             store_D=float(run["store_D"][72:].mean()),
                             uptake_D=float(run["uptake_D"][72:].mean())))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/105_worlds.csv", index=False)
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in ("score", "period", "amplitude", "mean_D", "low_D", "high_D")}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    with np.load(FILM) as film:
        positions = film["A/pos"][100]
    kernels = medium(positions, "A")
    own_d, total_d = medium(positions, "D", lags=12)
    sim = lambda *a, **k: simulate(*a, own_d=own_d, **k)
    data["medium"] = dict(own_A=kernels[0][:10].tolist(), all_A=kernels[1][:10].tolist(),
                          own_D=own_d.tolist(), all_D=total_d.tolist(), density=DENSITY,
                          cleared_area=float(uptake_fraction(1.)), voxel=VOXEL,
                          uptake_rate=np.linspace(0, 1, 41).tolist(),
                          uptake_fraction=uptake_fraction(np.linspace(0, 1, 41)).tolist())
    # Check the two medium equations on the replays, which the model never saw.
    checks = {}
    for arm in ("neural", "symbolic"):
        run = load(arm, "native", 67201)
        a = np.convolve(run["efflux_A"], np.r_[0, kernels[1]])[:192]
        d = run["sensed_D"].astype(float)
        cleared = uptake_fraction(run["uptake_D"].astype(float))
        nxt = (d[:-1] + DENSITY*(run["efflux_D"][:-1] - cleared[:-1]*d[:-1]))*np.exp(-FIELD["D"][1])
        checks[arm] = dict(A_r2=float(1 - np.var(a[40:] - run["sensed_A"][40:])/np.var(run["sensed_A"][40:])),
                           D_step_rms=float(np.sqrt(np.mean((nxt[60:] - d[61:])**2))),
                           D_swing=float(d[60:].max() - d[60:].min()))
    data["medium"]["checks"] = checks

    model = sim(192, kernels)
    data["cycle"] = {"hours": list(range(0, 37)),
                     **{f"model_{k}": model[k][96:133].tolist() for k in ("A", "D", "efflux_A")},
                     **{f"{arm}_{k}": load(arm, "native", 67201)[name][96:133].astype(float).tolist()
                        for arm in ("neural", "symbolic")
                        for k, name in (("A", "sensed_A"), ("D", "sensed_D"), ("efflux_A", "efflux_A"))}}
    size = lambda run: float(np.percentile(run["efflux_A"][72:], 95) - np.percentile(run["efflux_A"][72:], 5))
    data["model"] = dict(mean_field_period=[period(simulate(192, kernels, seed=s)["efflux_A"]) for s in range(12)],
                         period=[period(sim(192, kernels, seed=s)["efflux_A"]) for s in range(12)],
                         hold_amplitude=size(sim(192, kernels, hold=1.42)), amplitude=size(model),
                         low_D=float(np.percentile(model["D"][72:], 5)), high_D=float(np.percentile(model["D"][72:], 95)),
                         cut_period={c: period(sim(192, kernels, cut=c)["efflux_A"][72:]) for c in CUTS[1:]},
                         cut_amplitude={c: size(sim(192, kernels, cut=c)) for c in CUTS[1:]})
    scan = np.array([0., .01, .02, .035, .05, .075, .1, .15, .25, .5, .75, 1., 1.25])
    data["uptake_scan"] = dict(
        scale=scan.tolist(),
        model_period=[float(np.nanmean([period(sim(360, kernels, uptake=s, seed=k)["efflux_A"])
                                        for k in range(6)])) for s in scan])

    windows = np.arange(0, 121, 12)
    data["phase"] = dict(mode_rate=FIELD["D"][0]*(np.pi/SHEET)**2, elapsed=windows.tolist())
    for name, wall in (("open", False), ("blocked", True)):
        runs = []
        for seed in range(24):
            pair = sim(132, kernels, slabs=10, wall=wall, offset=4, seed=seed)["efflux_A_halves"]
            runs.append([lag(pair[w:w + 12, 0], pair[w:w + 12, 1]) for w in windows])
        data["phase"][f"model_{name}"] = np.mean(runs, axis=0).tolist()
        data["phase"][f"model_{name}_sd"] = np.std(runs, axis=0).tolist()
    # The same transplant in 12 other worlds of the trained policy: median lag against the lag predicted from diffusion.
    data["phase"]["neural"] = neural = []
    for seam, folder_seam, rate in (("open", "shared", MODE_RATE["open"]), ("Dwall", "blocked", MODE_RATE["Dwall"])):
        signed = np.array([transplant_lags("neural", folder_seam, seed, signed=True) for seed in COURSE])
        observed = np.abs(np.median(signed, axis=0))
        for window in (0, 3, 5, 9):
            predicted = float(np.exp(-rate*12*window))
            neural.append(dict(offset=4, seam=seam, n=len(signed), elapsed_h=12*window, observed_h=float(observed[window]),
                               observed_ratio=float(observed[window]/observed[0]), predicted_ratio=predicted,
                               mean_abs_error_h=float(np.abs(signed[:, window] - signed[:, 0]*predicted).mean())))
    # Transplants run with pages/analysis/run_synchronized_oscillation.py: lag in the window 60-72 h after the transplant, and its course.
    data["transplant"] = {arm: {seam: np.array([transplant_lags(arm, seam, seed) for seed in TRANSPLANT]).tolist()
                                for seam in ("blocked", "shared")} for arm in ("neural", "symbolic")}
    (HERE.parent/"data/105.json").write_text(json.dumps(data, indent=1) + "\n")

    print("medium", {k: np.round(v, 3) if isinstance(v, list) else v for k, v in data["medium"].items()
                     if k not in ("uptake_rate", "uptake_fraction")})
    print("model", data["model"])
    print(worlds.groupby(["arm", "condition"])[["score", "period", "amplitude", "mean_D"]].mean().round(3))
    print("scan", dict(zip(scan.tolist(), np.round(data["uptake_scan"]["model_period"], 2))))
    print("phase", {k: np.round(v, 2) for k, v in data["phase"].items() if k.startswith("model")})
    print(pd.DataFrame(neural).to_string())
    print("alignment", {k: round(v, 3) for k, v in data["alignment"].items()})
    print("transplant, lag by window", {f"{arm}/{seam}": np.round(np.mean(v, axis=0), 2)
                                        for arm, seams in data["transplant"].items() for seam, v in seams.items()})


if __name__ == "__main__":
    main()
