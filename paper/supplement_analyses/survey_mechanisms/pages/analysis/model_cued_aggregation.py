# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of cued aggregation and the measurements drawn on its page.

Level 1, the cell. Every cell releases C at 0.55 and D at 0.33 per hour and steers by the revised symbolic
rule (refinements/aligned_cued_aggregation.py): at cue >= 0.5 up the C gradient, with a sensitivity that rises with the cue
and falls with local C, and at cue < 0.5 down the D gradient and, more weakly, down the C gradient. Steering
speed is proportional to the gradient up to a top speed, s = V tanh(chi g/V). A cell that senses little gradient
drifts at 0.08 per hour in a fixed direction, and steering replaces the drift: v = (1 - |s|/V) b + s.

Level 2, the medium. C and D diffuse equally fast (0.2 length^2/h) and decay at 0.2 and 0.02 per hour, so one
cell's C reaches about 1 length and its D about 3.2. The fields are sums over the past positions of every
cell of the Green's function of diffusion and decay on the periodic plane. The model carries them as Fourier
coefficients (no grid) and reads level and gradient at each cell.

Level 3, the tissue. N point cells with a hard core of one cell diameter move by the rule in the fields they
make: the particle form of a Keller-Segel system with two ligands and a cue-set sign. It gives the time
courses of gathering and dispersal, the neighbor count against cue level, motor speed and gradient gain,
the scale of the drift, and the spacing of dispersed cells. The continuum form gives the growth rate of
density modes, and steady kernels give the speed at which one cell draws in or drives off another and the
distance within which a group captures a drifting cell.

Nothing here is fitted to the trained policy. Run after pages/tools/sim.py has written the replays (see
measure.py): writes pages/data/001.json and pages/data/001_worlds.csv.
"""
import os
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import k0, k1

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "001"
SEEDS = range(67201, 67225)
SIDE, CELLS, RADIUS, REPULSION = 10., 24, .25, .3
DENSITY = CELLS/SIDE**2
DIFFUSION, DECAY = .2, {"C": .2, "D": .02}
STORE_LOSS, RELEASE = .4, .6
FLUX = {"C": .55, "D": .33}                           # per cell per hour at a full store
TOP, VMAX, JITTER = .13, .1458333333, .016
CLIMB, C_HALF, THRESHOLD = .39, 2., .5                # the climb of C: sensitivity at cue 1, damping by local C
DOWN_D, TOP_D, DOWN_C, TOP_C = .062, .09, .057, .035  # low cue: sensitivity and top speed for D and for C
DRIFT = np.array([.046, -.066])                       # (y, x), the order of the positions: 0.08 per hour
EDGE, WIDTH = .85, .05                                # the task's soft neighbor: sigmoid((0.85 - r)/0.05)
MODES = 12
SPEEDS, GAINS = (.25, .5, .75, 1.), (.1, .25, .5, 1., 2., 4.)
DRIFTS = (0., .5, 1., 1.5)
LEVELS = (0., .1, .2, .3, .4, .45, .5, .55, .6, .7, .8, .9, 1.)
CUTS = ("hide_C_motor", "hide_D_motor", "hide_CD_motor", "flip_cue_motor", "C_level_0_motor", "undamp_D_motor",
        "release_C_off", "release_D_off", "release_off", "chem_cue_low", "no_drift", "step_cue_motor",
        "hide_D_high_motor", "hide_C_low_motor")
NO_MODEL = ("chem_cue_low", "chem_cue_high")          # the rule's secretion does not read the cue


# The symbolic steering law ------------------------------------------------------------------------

def damping(c):
    """Share of the climb's sensitivity that local C leaves."""
    return 1/(1 + (c/C_HALF)**2)


def steer(g, sensitivity, top):
    """Velocity along g: sensitivity times the gradient, levelling off at the top speed."""
    size = np.linalg.norm(g, axis=-1, keepdims=True)
    return top*np.tanh(sensitivity*size/top)*g/np.maximum(size, 1e-12)


def steering(cue, c, grad_c, grad_d):
    cue, c = np.asarray(cue, float)[..., None], np.maximum(c, 0.)[..., None]
    high = steer(grad_c, CLIMB*(2*cue - 1)*damping(c), TOP)
    low = -steer(grad_d, DOWN_D, TOP_D) - steer(grad_c, DOWN_C, TOP_C)
    return np.where(cue >= THRESHOLD, high, low)


def velocity(cue, c, grad_c, grad_d, drift=1.):
    """Steering plus the drift that it leaves: v = (1 - |s|/V) b + s."""
    s = steering(cue, c, grad_c, grad_d)
    free = 1 - np.clip(np.linalg.norm(s, axis=-1, keepdims=True)/TOP, 0., 1.)
    return drift*free*DRIFT + s


# The medium --------------------------------------------------------------------------------------

WAVE = 2*np.pi*np.arange(-MODES, MODES + 1)/SIDE
KX, KY = (a.ravel() for a in np.meshgrid(WAVE, WAVE, indexing="ij"))
K2 = KX**2 + KY**2
HOUR = {name: np.exp(-(DIFFUSION*K2 + mu)) for name, mu in DECAY.items()}


def simulate(start, cue, *, speed=1., gain_c=1., gain_d=1., level_c=None, release=(1., 1.), flip=False,
             drift=1., step=False, hide_d_high=False, hide_c_low=False, seed=0):
    """Positions (hours, cells, 2) of point cells that follow the rule in the continuum fields they make.

    Order within an hour as in the simulator: sense, move, release at the new position, one hour of
    diffusion and decay. speed scales the velocity command, gain_c and gain_d scale the gradient the
    motor reads, level_c replaces the C level the motor reads, release scales the C and D output, drift
    scales the drift, step makes the motor read the cue as 0 or 1, and hide_d_high and hide_c_low hide one
    gradient from the motor in one cue phase.
    """
    rng = np.random.default_rng(seed)
    x = np.array(start, float)
    field = {name: np.zeros(len(K2), complex) for name in DECAY}
    store, loss = 0., STORE_LOSS + RELEASE
    phi = (1 - np.exp(-loss))/loss
    out = []
    for hour, level in enumerate(cue):
        wave = np.exp(1j*(x[:, :1]*KX + x[:, 1:]*KY))                 # cells x modes
        c = (wave @ field["C"]).real
        grad = {name: np.stack([(wave @ (1j*KX*f)).real, (wave @ (1j*KY*f)).real], axis=1)
                for name, f in field.items()}
        read = 1 - level if flip else float(level >= THRESHOLD) if step else level
        v = velocity(np.full(len(x), read), c if level_c is None else np.full_like(c, level_c),
                     gain_c*grad["C"]*(0. if hide_c_low and level < THRESHOLD else 1.),
                     gain_d*grad["D"]*(0. if hide_d_high and level >= THRESHOLD else 1.), drift)
        v = speed*np.clip(v + JITTER*rng.standard_normal(v.shape), -VMAX, VMAX)
        # Hard core: a cell cannot drive into an overlapping neighbor, and overlap is pushed apart.
        d = x[None] - x[:, None]
        d -= SIDE*np.round(d/SIDE)                                    # from i to j
        r = np.sqrt((d**2).sum(-1)) + np.eye(len(x))
        unit = d/r[..., None]
        overlap = np.maximum(2*RADIUS - r, 0.)*(1 - np.eye(len(x)))
        into = np.maximum((v[:, None]*unit).sum(-1), 0.)
        x = (x + v - ((REPULSION*overlap + (overlap > 0)*into)[..., None]*unit).sum(axis=1)) % SIDE
        released = RELEASE*(store*phi + (1 - phi)/loss)               # per unit of synthesis
        store = store*np.exp(-loss) + (1 - np.exp(-loss))/loss
        deposit = np.exp(-1j*(x[:, :1]*KX + x[:, 1:]*KY)).sum(axis=0)/SIDE**2
        for i, name in enumerate(DECAY):
            synthesis = FLUX[name]*loss/RELEASE
            field[name] = (field[name] + release[i]*synthesis*released*deposit)*HOUR[name]
        out.append(x.copy())
    return np.array(out)


# Readouts ----------------------------------------------------------------------------------------

def separations(pos):
    d = pos[..., :, None, :] - pos[..., None, :, :]
    d -= SIDE*np.round(d/SIDE)
    r = np.sqrt((d**2).sum(-1))
    return r + 1e3*np.eye(pos.shape[-2])


def neighbors(pos):
    """The task's soft neighbor count, averaged over cells: (hours,)."""
    r = separations(pos)
    return (1/(1 + np.exp(np.clip((r - EDGE)/WIDTH, -50, 50)))).sum(-1).mean(-1)


def nearest(pos):
    return separations(pos).min(-1).mean(-1)


def groups(pos):
    """Number of connected groups (links shorter than 0.85) at one hour."""
    link = separations(pos) < EDGE
    label = np.arange(len(pos))
    for _ in range(len(pos)):
        new = np.minimum(label, np.where(link, label[None], len(pos)).min(axis=1))
        if (new == label).all():
            break
        label = new
    return len(np.unique(label))


def drift_speeds(runs):
    """Size of the mean hourly displacement of lone cells and of cells with three or more neighbors.

    Square cue. High phases from 8 h after the cue rises, low phases from 16 h after it falls. A neighbor is a
    cell within 0.85 at the start of the hour.
    """
    moved = {"lone_high": [], "group_high": [], "lone_low": []}
    for pos in runs:
        step = pos[1:] - pos[:-1]
        step -= SIDE*np.round(step/SIDE)
        count = (separations(pos[:-1]) < EDGE).sum(-1)
        hour = np.arange(1, len(pos))[:, None] + 0*count
        high = ((hour % 128) >= 8) & ((hour % 128) < 64)
        low = (hour % 128) >= 80
        moved["lone_high"].append(step[high & (count == 0)])
        moved["group_high"].append(step[high & (count >= 3)])
        moved["lone_low"].append(step[low & (count == 0)])
    return {key: float(np.linalg.norm(np.concatenate(parts).mean(axis=0))) for key, parts in moved.items()}


def half_time(series, rise):
    """Hours until a mean time course has covered half of the way from its start to its last 16 h mean."""
    series = np.asarray(series, float)
    target = (series[0] + series[-16:].mean())/2
    hit = np.flatnonzero(series >= target if rise else series <= target)
    if not len(hit) or abs(series[-16:].mean() - series[0]) < .15:
        return float("nan")
    i = hit[0]
    if i == 0:
        return 0.
    return float(i - 1 + (target - series[i - 1])/(series[i] - series[i - 1]))


def square_summary(n):
    """From a mean neighbor course under the square cue (high 0-63, low 64-127, high 128-191, low 192-255)."""
    return dict(high=float(np.mean([n[48:64].mean(), n[176:192].mean()])),
                low=float(np.mean([n[112:128].mean(), n[240:256].mean()])),
                gather_first=half_time(n[0:64], True), gather=half_time(n[127:192], True),
                disperse=float(np.nanmean([half_time(n[63:128], False), half_time(n[191:256], False)])))


def resampled(n, draws=300, seed=1):
    """95% intervals of the half-times, from resampling worlds (rows of n) with replacement."""
    rng = np.random.default_rng(seed)
    rows = [square_summary(n[rng.integers(0, len(n), len(n))].mean(axis=0)) for _ in range(draws)]
    return {key: np.nanpercentile([row[key] for row in rows], [2.5, 97.5]).tolist()
            for key in ("gather_first", "gather", "disperse")}


def plateau_means(n, cue):
    """Mean neighbors on plateaus at least 24 h old: cue above 0.65 (high), below 0.35 (low), 0.5 to 0.65 (mid)."""
    age = np.zeros(len(cue))
    for t in range(1, len(cue)):
        age[t] = age[t - 1] + 1 if abs(cue[t] - cue[t - 1]) < 1e-6 else 0
    settled = age >= 24
    sets = dict(high=settled & (cue >= .65), low=settled & (cue <= .35), mid=settled & (cue > .5) & (cue < .65))
    return {key: float(n[mask].mean()) if mask.any() else np.nan for key, mask in sets.items()}


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def model_kwargs(cut):
    if cut.startswith("speed_x"):
        return dict(speed=float(cut[7:]))
    if cut.startswith("Cgain_x"):
        return dict(gain_c=float(cut[7:]))
    if cut.startswith("Dgain_x"):
        return dict(gain_d=float(cut[7:]))
    if cut.startswith("drift_x"):
        return dict(drift=float(cut[7:]))
    return {"": {}, "hide_C_motor": dict(gain_c=0.), "hide_D_motor": dict(gain_d=0.),
            "hide_CD_motor": dict(gain_c=0., gain_d=0.), "flip_cue_motor": dict(flip=True),
            "C_level_0_motor": dict(level_c=0.), "undamp_D_motor": {}, "release_C_off": dict(release=(0., 1.)),
            "release_D_off": dict(release=(1., 0.)), "release_off": dict(release=(0., 0.)),
            "no_drift": dict(drift=0.), "step_cue_motor": dict(step=True), "hide_D_high_motor": dict(hide_d_high=True),
            "hide_C_low_motor": dict(hide_c_low=True)}[cut]


# Closed forms --------------------------------------------------------------------------------------

def kernel(r, ligand, cells=1):
    """Steady level and gradient made by a group of cells at distance r (continuum, unbounded plane)."""
    reach = np.sqrt(DIFFUSION/DECAY[ligand])
    amount = cells*FLUX[ligand]/(2*np.pi*DIFFUSION)
    return amount*k0(r/reach), amount/reach*k1(r/reach)


def background(ligand):
    """Level that uniformly spread cells make."""
    return DENSITY*FLUX[ligand]/DECAY[ligand]


def climb(gradient, c, cue=1.):
    """Speed up a C gradient at high cue."""
    return TOP*np.tanh(CLIMB*(2*cue - 1)*damping(c)*gradient/TOP)


def descend(grad_d, grad_c):
    """Speed away from a source of D and C at low cue."""
    return TOP_D*np.tanh(DOWN_D*grad_d/TOP_D) + TOP_C*np.tanh(DOWN_C*grad_c/TOP_C)


def pair_speed(r, high, cells=1):
    """Speed at which a group at distance r draws in (high cue) or drives off (low cue) a cell."""
    c, gc = kernel(r, "C", cells)
    _, gd = kernel(r, "D", cells)
    return climb(gc, c + background("C")) if high else descend(gd, gc)


def capture_radius(cells, drift=1.):
    """Distance within which the pull of a group exceeds the drift it leaves: s = (1 - s/V) b."""
    b = drift*np.linalg.norm(DRIFT)
    r = np.linspace(.3, 8, 3000)
    pull = pair_speed(r, True, cells)
    inside = pull >= b*(1 - pull/TOP)
    return float(r[inside][-1]) if inside.any() else 0.


def growth(high, numbers=np.arange(1, 9), cue=1.):
    """Growth rate (1/h) of a density mode of the uniform tissue, by mode number m (wavelength 10/m).

    Linearized Keller-Segel: s + Dm k^2 = n k^2 sum_X q_X chi_X/(s + mu_X + D k^2). Returns the root with
    the largest real part.
    """
    chi = {"C": CLIMB*(2*cue - 1)*damping(background("C")), "D": 0.} if high else {"C": -DOWN_C, "D": -DOWN_D}
    motility = JITTER**2/2
    roots = []
    for m in numbers:
        k2 = (2*np.pi*m/SIDE)**2
        a, b = DECAY["C"] + DIFFUSION*k2, DECAY["D"] + DIFFUSION*k2
        gc, gd = DENSITY*FLUX["C"]*k2*chi["C"], DENSITY*FLUX["D"]*k2*chi["D"]
        # (s + Dm k2)(s + a)(s + b) = gc (s + b) + gd (s + a)
        cubic = np.polymul(np.polymul([1, motility*k2], [1, a]), [1, b])
        cubic = np.polysub(cubic, np.array([gc + gd, gc*b + gd*a]))
        root = np.roots(cubic)
        roots.append(root[np.argmax(root.real)])
    return np.array(roots)


def rounded(item, digits=5):
    """Floats to five significant digits, to keep the versioned file small."""
    if isinstance(item, dict):
        return {key: rounded(value, digits) for key, value in item.items()}
    if isinstance(item, (list, tuple)):
        return [rounded(value, digits) for value in item]
    if isinstance(item, float) and np.isfinite(item):
        return float(f"{item:.{digits}g}")
    return item


def main():
    data = {}
    probe = np.load(RAW/"probe.npz")
    data["probe"] = {k: probe[k].tolist() for k in probe.files if not k.startswith(("natural", "n_", "early"))
                     and "actions" not in k}
    data["probe"]["states"] = {k[2:]: int(probe[k]) for k in ("n_high", "n_low", "n_early")}
    data["probe"]["early"] = {k[6:]: np.percentile(probe[k], [5, 50, 95]).tolist() for k in ("early_C", "early_D")}
    data["probe"]["natural"] = {k[8:]: np.percentile(probe[k], [5, 25, 50, 75, 95]).tolist()
                                for k in probe.files if k.startswith("natural")}
    # Mean secretion commands of the neural policy by cue phase: synthesis, store decay, release for A-D.
    secretion = {}
    for phase in ("high", "low"):
        act = probe[f"neural_actions_{phase}"]
        p, k, r = act[4:8], act[8:12], act[12:16]
        secretion[phase] = dict(synthesis=p.tolist(), decay=k.tolist(), release=r.tolist(), flux=(r*p/(k + r)).tolist())
    data["secretion"] = secretion
    data["release_by_cue"] = dict(cue=probe["grid_cue"].tolist(), **{
        ligand: (lambda a: (a[:, 12 + i]*a[:, 4 + i]/(a[:, 8 + i] + a[:, 12 + i])).tolist())(probe["neural_actions_by_cue"])
        for i, ligand in enumerate("ABCD")})

    # Natural cue schedule: cuts on the 24 scored worlds ------------------------------------------------
    rows, starts, cues = [], {}, {}
    for arm in ("neural", "symbolic"):
        for condition in ("native", *CUTS):
            for seed in SEEDS:
                run = load(arm, condition, seed)
                n, cue = neighbors(run["pos"]), run["obs"][:, 0, 0]
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 **plateau_means(n, cue),
                                 flux_C=float(run["flux"][64:, :, 2].mean()), flux_D=float(run["flux"][64:, :, 3].mean())))
                if arm == "neural" and condition == "native":
                    starts[seed], cues[seed] = run["start"][0], cue
    for cut in ("", *(c for c in CUTS if c not in NO_MODEL)):
        for seed in SEEDS:
            n = neighbors(simulate(starts[seed], cues[seed], seed=seed, **model_kwargs(cut)))
            rows.append(dict(arm="model", condition=cut or "native", seed=seed, score=np.nan,
                             **plateau_means(n, cues[seed]), flux_C=FLUX["C"], flux_D=FLUX["D"]))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/001_worlds.csv", index=False)
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in ("score", "high", "low", "mid", "flux_C", "flux_D")}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # Neighbor count on each settled plateau of the natural schedule, against its cue level.
    plateaus = {arm: [] for arm in ("neural", "symbolic", "model")}
    for seed in SEEDS:
        cue = cues[seed]
        edges = np.flatnonzero(np.abs(np.diff(cue)) > 1e-6) + 1
        series = {arm: neighbors(load(arm, "native", seed)["pos"]) for arm in ("neural", "symbolic")}
        series["model"] = neighbors(simulate(starts[seed], cue, seed=seed))
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(cue)]):
            if b - a >= 40:
                for arm in plateaus:
                    plateaus[arm].append([float(cue[a]), float(series[arm][a + 24:b].mean())])
    data["plateaus"] = plateaus

    # Square cue: time courses, speed and gain scans ------------------------------------------------------
    square = np.where((np.arange(256)//64) % 2 == 0, 1., 0.)
    cuts = ["", "hide_C_motor", "hide_D_motor", "hide_CD_motor", "C_level_0_motor", "undamp_D_motor",
            "chem_cue_low", "chem_cue_high", "no_drift", "hide_D_high_motor", "drift_x0.5", "drift_x1.5",
            *(f"speed_x{s:g}" for s in SPEEDS if s != 1), *(f"Cgain_x{s:g}" for s in GAINS if s != 1),
            *(f"Dgain_x{s:g}" for s in GAINS if s != 1)]
    courses, summary = {}, {}
    for cut in cuts:
        name = "square" + ("+" + cut if cut else "")
        for arm in ("neural", "symbolic", "model"):
            if arm == "model" and cut in NO_MODEL:
                continue
            if arm == "model":
                runs = [simulate(starts[seed], square, seed=seed, **model_kwargs(cut)) for seed in SEEDS]
            else:
                runs = [load(arm, name, seed)["pos"] for seed in SEEDS]
            n = np.array([neighbors(run) for run in runs])
            summary[f"{arm}/{name}"] = dict(
                **square_summary(n.mean(axis=0)), interval=resampled(n) if arm != "model" else None,
                high_worlds=np.mean([n[:, 48:64].mean(axis=1), n[:, 176:192].mean(axis=1)], axis=0).tolist(),
                low_worlds=np.mean([n[:, 112:128].mean(axis=1), n[:, 240:256].mean(axis=1)], axis=0).tolist(),
                after8_worlds=n[:, [72, 200]].mean(axis=1).tolist(),          # 8 h after the cue falls
                high_first=float(n[:, 48:64].mean()), high_second=float(n[:, 176:192].mean()),
                spacing_high=float(np.mean([nearest(run[[63, 191]]).mean() for run in runs])),
                spacing_low=float(np.mean([nearest(run[[120, 250]]).mean() for run in runs])),
                groups_high=float(np.mean([[groups(run[63]), groups(run[191])] for run in runs])))
            if not cut:
                summary[f"{arm}/{name}"]["moved"] = drift_speeds(runs)
            if cut in ("", "hide_C_motor", "hide_D_motor", "no_drift"):
                courses[f"{arm}/{name}"] = dict(mean=n.mean(axis=0).tolist(), sd=n.std(axis=0).tolist(),
                                                spacing=np.mean([nearest(run) for run in runs], axis=0).tolist())
    # A and B hidden from the neural motor (the rule reads neither).
    n = np.array([neighbors(load("neural", "square+hide_AB_motor", seed)["pos"]) for seed in SEEDS])
    summary["neural/square+hide_AB_motor"] = dict(**square_summary(n.mean(axis=0)), interval=resampled(n),
                                                  after8_worlds=n[:, [72, 200]].mean(axis=1).tolist())
    data["square"] = dict(cue=square.tolist(), courses=courses, summary=summary)

    # Constant cue level: neighbors over hours 128-256 ----------------------------------------------------
    levels = {}
    for arm in ("neural", "symbolic", "model"):
        values = []
        for level in LEVELS:
            if arm == "model":
                runs = [simulate(starts[seed], np.full(256, level), seed=seed) for seed in SEEDS]
            else:
                runs = [load(arm, f"level{level:g}", seed)["pos"] for seed in SEEDS]
            values.append([float(neighbors(run)[128:].mean()) for run in runs])
        levels[arm] = values
    data["levels"] = dict(cue=list(LEVELS), **levels)

    # Closed forms ------------------------------------------------------------------------------------
    r = np.linspace(.5, 5, 46)
    lattice = np.sqrt(2/np.sqrt(3)/DENSITY)
    uniform = {name: DENSITY*FLUX[name]*np.exp(-mu)/(1 - np.exp(-mu)) for name, mu in DECAY.items()}
    checks = {}
    for arm in ("neural", "symbolic"):
        run = load(arm, "native", 67201)
        checks[arm] = dict(field_C=float(run["field_C"][128:].mean()), field_D=float(run["field_D"][200:].mean()),
                           flux=run["flux"][64:].mean(axis=(0, 1)).tolist())
    data["closed"] = dict(
        r=r.tolist(), flux=FLUX, density=DENSITY, lattice_spacing=float(lattice),
        random_spacing=float(.5/np.sqrt(DENSITY)), uniform=uniform, checks=checks,
        reach={name: float(np.sqrt(DIFFUSION/mu)) for name, mu in DECAY.items()},
        gradient={name: kernel(r, name)[1].tolist() for name in DECAY},
        level={name: kernel(r, name)[0].tolist() for name in DECAY},
        approach=pair_speed(r, True).tolist(), retreat=pair_speed(r, False).tolist(),
        approach_group=pair_speed(r, True, 4).tolist(),
        capture={f"{cells}": capture_radius(cells) for cells in (1, 2, 4, 8)},
        capture_by_drift={f"{f:g}": capture_radius(4, f) for f in DRIFTS if f},
        pair_time={f"{start:g}": float(np.trapezoid(1/(2*pair_speed(np.linspace(.5, start, 400), True)),
                                                    np.linspace(.5, start, 400))) for start in (1., 1.5, 2., 3.)},
        sensitivity=dict(high=CLIMB*damping(background("C")), low_C=DOWN_C, low_D=DOWN_D),
        growth_mid=growth(True, cue=.75).real.tolist(),
        growth_high=growth(True).real.tolist(), growth_low=growth(False).real.tolist(),
        growth_low_imag=np.abs(growth(False).imag).tolist(), modes=list(range(1, 9)),
        motility=JITTER**2/2)
    (HERE.parent/"data/001.json").write_text(json.dumps(rounded(data), indent=1) + "\n")

    pd.set_option("display.width", 200)
    print(worlds.groupby(["arm", "condition"])[["score", "high", "low", "mid", "flux_C", "flux_D"]].mean().round(3))
    print("moved", {k: s["moved"] for k, s in summary.items() if "moved" in s})
    print("first hours", {k: round(float(probe[k]), 3) for k in probe.files if "first_" in k})
    print("hide A and B", {k: v for k, v in summary["neural/square+hide_AB_motor"].items() if k != "after8_worlds"})
    print("course at 4 h", {k: round(c["mean"][4], 2) for k, c in courses.items() if k.endswith("/square")})
    table = pd.DataFrame({k: {m: v for m, v in s.items() if not m.endswith("worlds") and m not in ("interval", "moved")}
                          for k, s in summary.items()}).T
    print(table.round(2).to_string())
    print("levels", {arm: np.round(np.mean(levels[arm], axis=1), 2) for arm in levels})
    print({k: (np.round(v, 3) if isinstance(v, list) else v) for k, v in data["closed"].items()
           if k not in ("r", "gradient", "level", "approach", "retreat", "approach_group")})
    from scipy.stats import t as student
    def paired(a, b):
        d = np.subtract(b, a)
        d = d[np.isfinite(d)]
        half = student.ppf(.975, len(d) - 1)*d.std(ddof=1)/np.sqrt(len(d))
        return f"{np.nanmean(a):.2f} -> {np.nanmean(b):.2f}, change {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] n={len(d)}"
    w = data["worlds"]
    for arm in ("neural", "symbolic", "model"):
        for cut, key in (("release_C_off", "high"), ("release_D_off", "low"), ("hide_C_motor", "high"), ("hide_D_motor", "low"),
                         ("hide_D_motor", "high"), ("undamp_D_motor", "high"), ("C_level_0_motor", "high"),
                         ("chem_cue_low", "high"), ("flip_cue_motor", "high"), ("flip_cue_motor", "low"),
                         ("no_drift", "high"), ("step_cue_motor", "high"), ("step_cue_motor", "mid"), ("hide_D_high_motor", "high"),
                         ("hide_C_low_motor", "low"), ("C_level_0_motor", "mid"), ("no_drift", "mid")):
            if f"{arm}/{cut}" in w:
                print(arm, cut, key, paired(w[f"{arm}/native"][key], w[f"{arm}/{cut}"][key]))
        for cut in ("hide_D_motor", "hide_C_motor", "undamp_D_motor", "no_drift", "hide_D_high_motor", "C_level_0_motor"):
            for key in ("after8_worlds", "high_worlds"):
                print(arm, "square", cut, key, paired(summary[f"{arm}/square"][key], summary[f"{arm}/square+{cut}"][key]))
    print("secretion", {p: np.round(s["flux"], 3) for p, s in secretion.items()})


if __name__ == "__main__":
    main()
