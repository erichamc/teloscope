# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of stem proportioning and the measurements drawn on its page.

Level 1, the cell. A stem commands division with probability
sigmoid[(4.4 + 0.235 B - D - 0.9 C)/(0.28 + 0.007 B)] and gives a stem daughter with probability
0.05 + 0.75/[1 + (D/2.6)^3]. The other daughters take either terminal fate with equal probability. Every
cell supplies B, C and D at a rate that falls as D rises from 2 to 12 (the symbolic rule's table of
synthesis, degradation and export, at store steady state). All numbers are those of the symbolic policy
(refinements/aligned_stem_proportioning.py).

Level 2, the medium. B and D decay at 0.02 per hour and C at 0.2 per hour. B diffuses at 0.02 and C and D
at 0.2 length^2 per hour, so a steady source is sensed through the kernels G_B(r), G_C(r) and G_D(r),
computed on the simulation grid. G_B and G_C are local (range 1) and G_D is broad (range 3.2). A level
follows its sources with a lag given by the same kernels resolved in time: about a day for B and D and
two hours for C.

Level 3, the tissue. At most 12 stems, each dividing at most once per 13 h, feed two terminal pools that
lose 0.5% of their cells per hour. A stem senses B_i = sum_j q_B,j G_B(r_ij), and C_i and D_i likewise. The
sums over neighbors are replaced by three geometry curves, Phi_B(N), Phi_C(N) and Phi_D(N) (the kernel
summed over the N cells of the tissue, seen from a stem), a spread of Phi_B among stems, and a rule that a
colony keeps its footprint when cells are lost. These describe where cells sit, which mechanics decides
and the policy does not. They are CALIBRATED on cell positions in 12 recorded native worlds of the neural
policy (seeds 0-8, 10, 13 and 17) and tested on other worlds and on every perturbation. Nothing else is
calibrated and nothing is fitted to a count, a set point or a response of either policy.

Run after pages/tools/sim.py has written the replays (see measure.py):
writes pages/data/025.json and pages/data/025_worlds.csv.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "025"
SEEDS = range(67201, 67213)
BATH = range(2101, 2109)
RECORDED = (*range(9), 10, 13, 17)                                 # recorded worlds that give the geometry curves
SIDE, GRID = 10., 64
H = SIDE/GRID
FIELD = {"B": (.02, .02), "C": (.2, .2), "D": (.2, .02)}          # diffusion (length^2/h), decay (1/h)
LIGANDS = "BCD"
STEMS, SLOTS, REFRACTORY, LOSS, HOURS = 12, 72, 12, .005, 512
LAGS = 400
WORKERS = 6
# Symbolic rule: (synthesis, degradation, export) of B, of C and of D, at low D and at high D.
SOURCES = {"SC": ((.63, .40, .68, .53, .42, .58, .57, .58, .66), (.68, .43, .70, .47, .50, .56, .56, .62, .61)),
           "A": ((.74, .27, .64, .50, .55, .42, .56, .50, .61), (.53, .36, .53, .40, .52, .36, .43, .53, .51)),
           "B": ((.63, .35, .54, .53, .50, .54, .46, .62, .44), (.57, .37, .49, .48, .45, .49, .39, .60, .41))}
D_GAINS = (0., .8, .9, 1., 1.1, 1.25, 1.5)
B_GAINS = (0., .5, .75, .9, 1., 1.1, 1.25)
C_GAINS = (0., .5, 1., 1.5)
HELD_C = 2.                                  # the C that division reads from hour 256 in remove_half_hold_C


# Level 1: the symbolic cell ------------------------------------------------------------------

def division(b, c, d):
    return expit((4.4 + .235*b - d - .9*c)/(.28 + .007*b))


def stem_share(d):
    return .05 + .75/(1. + (np.maximum(d, 0.)/2.6)**3)


def supply(kind, d):
    """Steady efflux (B, C, D) per cell and hour: synthesis x export/(export + degradation)."""
    low, high = (np.array(v) for v in SOURCES[kind])
    p, k, r = (low + np.clip((d - 2.)/10., 0., 1.)*(high - low)).reshape(3, 3).T
    return p*r/(r + k)


# Level 2: the medium -------------------------------------------------------------------------

def propagator(ligand):
    diffusion, decay = FIELD[ligand]
    k = 2*np.pi*np.fft.fftfreq(GRID)
    return np.exp(-(diffusion/H**2*(4 - 2*np.cos(k)[:, None] - 2*np.cos(k)[None, :]) + decay))


def steady_kernel(ligand):
    """Level on the grid per unit released each hour at grid cell (0, 0), sensed at the next decision."""
    f = propagator(ligand)
    return np.real(np.fft.ifft2(f/(1 - f)))/H**2


def lag_kernels(ligand, lags=LAGS):
    f = propagator(ligand)
    return np.stack([np.real(np.fft.ifft2(f**tau))/H**2 for tau in range(1, lags + 1)])


def stencil(points):
    g = points/H - .5
    low = np.floor(g).astype(int)
    f = g - low
    for dy in (0, 1):
        for dx in (0, 1):
            yield ((low[:, 0] + dy) % GRID, (low[:, 1] + dx) % GRID,
                   (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1]))


def sensed(kernel, sources, readers):
    """Level each reader senses per unit released by each source, through both bilinear stencils."""
    out = np.zeros((len(readers), len(sources)))
    for iy, ix, w in stencil(sources):
        for jy, jx, v in stencil(readers):
            out += v[:, None]*w[None, :]*kernel[(jy[:, None] - iy[None, :]) % GRID, (jx[:, None] - ix[None, :]) % GRID]
    return out


def radial(kernel, radii, samples=300, seed=3):
    rng = np.random.default_rng(seed)
    start = rng.random((samples, 2))*SIDE
    angle = rng.random(samples)*2*np.pi
    return np.array([np.mean([sensed(kernel, start[i:i + 1], start[i:i + 1] + r*np.array([[np.cos(angle[i]), np.sin(angle[i])]]))[0, 0]
                              for i in range(samples)]) for r in radii])


# Level 3: where cells sit (calibrated on positions only) --------------------------------------

def occupied(n, footprint, a, scale):
    """Kernel sum over the other cells: a saturating curve of the footprint, thinned by occupancy."""
    return a*(1 - np.exp(-(footprint - 1)/scale))*(n - 1)/np.maximum(footprint - 1, 1e-9)


def geometry():
    """Kernel sums seen from stems in the recorded native worlds, and the curves fitted to them."""
    cache = RAW/"geometry.npz"
    episodes = [RAW/f"reference/{seed}.npz" for seed in RECORDED]
    if cache.exists() and cache.stat().st_mtime > max(p.stat().st_mtime for p in episodes):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    steady = {x: steady_kernel(x) for x in LIGANDS}
    lagged = {x: lag_kernels(x) for x in LIGANDS}
    rows, spread, weights, pairs, check = [], [], {x: [] for x in LIGANDS}, [], []
    for path in episodes:
        with np.load(path) as z:
            alive = {k: z[f"populations/{k}/alive"].astype(bool) for k in ("SC", "A", "B")}
            pos = {k: z[f"populations/{k}/pos"] for k in ("SC", "A", "B")}
            act = {k: z[f"actions/{k}"] for k in ("SC", "A", "B")}
            seen = z["inputs/SC/obs"][:, :, [9, 12, 15]]
        count = sum(alive[k].sum(axis=1) for k in alive)
        footprint = np.maximum.accumulate(count)
        for hour in range(8, 512, 8):
            stems = pos["SC"][hour][alive["SC"][hour]]
            cells = np.concatenate([pos[k][hour][alive[k][hour]] for k in ("SC", "A", "B")])
            if len(cells) < 2:
                continue
            total = {x: sensed(steady[x], cells, stems) for x in LIGANDS}
            own = {x: np.diag(total[x][:, :len(stems)]) for x in LIGANDS}
            rest = {x: total[x].sum(axis=1) - own[x] for x in LIGANDS}
            rows.append([hour, count[hour], footprint[hour], len(stems), *(rest[x].mean() for x in LIGANDS),
                         *(own[x].mean() for x in LIGANDS)])
            if hour >= 256:
                # Check of the medium: steady efflux of every cell (from its recorded rates) through the
                # kernels, against the level each stem sensed.
                flux = np.concatenate([act[k][hour][alive[k][hour]][:, 4:8]*act[k][hour][alive[k][hour]][:, 12:16]
                                       / np.maximum(act[k][hour][alive[k][hour]][:, 8:12] + act[k][hour][alive[k][hour]][:, 12:16], .01)
                                       for k in ("SC", "A", "B")])
                check.append(np.column_stack([*(total[x] @ flux[:, i + 1] for i, x in enumerate(LIGANDS)),
                                              seen[hour][alive["SC"][hour]]]))
                spread.append(np.column_stack([rest[x]/rest[x].mean() - 1 for x in LIGANDS]))
            if hour in (320, 448):
                for x in LIGANDS:
                    weights[x].append([sensed(k, cells, stems).sum(axis=1).mean() for k in lagged[x]])
        # Persistence of a stem's place: correlation of its relative B geometry 96 h apart.
        first, second = (sensed(steady["B"], np.concatenate([pos[k][h][alive[k][h]] for k in ("SC", "A", "B")]),
                                pos["SC"][h]).sum(axis=1) for h in (352, 448))
        both = alive["SC"][352] & alive["SC"][448]
        pairs.append(np.corrcoef(first[both], second[both])[0, 1])
    rows, spread, check = np.array(rows), np.concatenate(spread), np.concatenate(check)
    n, foot = rows[:, 1], rows[:, 2]
    out = dict(rows=rows, own=rows[:, 7:10].mean(axis=0), cv_B=spread[:, 0].std(), persistence=np.mean(pairs),
               radii=np.array([0., .25, .5, .75, 1., 1.5, 2., 3., 4., 5.]))
    residual, checks = [], []
    for i, x in enumerate(LIGANDS):
        # B is fitted without a well-stirred share, as before: its sum over a colony saturates.
        mean = 0. if x == "B" else float(steady[x].mean())
        fit = least_squares(lambda p: occupied(n, foot, *p) + mean*(n - 1) - rows[:, 4 + i], [100., 40.] if x == "B" else [15., 30.]).x
        out["fit_" + x], out["mean_kernel_" + x] = fit, mean
        out["slope_" + x] = np.polyfit(spread[:, 0], spread[:, i], 1)[0]
        residual.append(np.sqrt(np.mean((occupied(n, foot, *fit) + mean*(n - 1) - rows[:, 4 + i])**2)))
        checks += [np.corrcoef(check[:, i], check[:, 3 + i])[0, 1]**2, check[:, i].mean()/check[:, 3 + i].mean()]
        out["weights_" + x] = np.mean(weights[x], axis=0)/np.mean(weights[x], axis=0).sum()
        out["radial_" + x] = radial(steady[x], out["radii"])
    out["residual"], out["check"] = np.array(residual), np.array(checks)
    RAW.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


class Tissue:
    """Geometry of the tissue as a stem sees it. mixed=True replaces it by a well-stirred medium."""

    def __init__(self, geo, mixed=False):
        self.geo, self.mixed = geo, mixed
        self.own = np.zeros(3) if mixed else geo["own"]
        self.cv = 0. if mixed else float(geo["cv_B"])
        # Deviation of a stem's C and D sums per unit deviation of its B sum (1 for B itself).
        self.slope = np.zeros(3) if mixed else np.array([float(geo["slope_" + x]) for x in LIGANDS])
        self.weights = {x: geo[f"weights_{x}"] for x in LIGANDS}
        # Well-stirred share of each ligand: what one cell adds to the mean level of the medium.
        self.stirred = np.array([float(np.exp(-FIELD[x][1])/(1 - np.exp(-FIELD[x][1]))/SIDE**2) for x in LIGANDS])

    def rest(self, n, footprint):
        """Kernel sums (B, C, D) over the other n - 1 cells."""
        g = self.geo
        if self.mixed:
            return self.stirred*n
        return np.array([occupied(n, footprint, *g["fit_" + x]) + g["mean_kernel_" + x]*(n - 1) for x in LIGANDS])


def simulate(tissue, seed=0, hours=HOURS, gain_b=1., gain_c=1., gain_d=1., fate_d=None, remove=None, off=(),
             pulse=None, hold_c=None, founders=None, lagged=True):
    """One model world. Returns hourly series.

    gain_b, gain_c, gain_d scale the B, C or D that the division command reads. fate_d fixes the D that the
    daughter choice reads. remove = (hour, {"A": fraction or count, "B": ...}). off lists (cell class,
    ligand) whose release is zero. pulse = (hour, B, D) adds ligand uniformly to the medium.
    hold_c = (hour, level): from that hour the division command reads that level of C.
    """
    rng = np.random.default_rng(seed)
    stems = int(founders or rng.integers(1, 6))
    elapsed = list(rng.random(stems)*REFRACTORY)
    place = list(tissue.cv*rng.standard_normal(stems))
    count = {"A": 0, "B": 0}
    footprint = stems
    history = np.zeros((3, hours + 1))             # instantaneous steady levels from the other cells (B, C, D)
    out = {k: np.zeros(hours) for k in ("S", "A", "B", "stem_B", "stem_C", "stem_D", "command", "births", "share")}
    level = np.zeros(3)
    for t in range(hours):
        terminal = count["A"] + count["B"]
        n = stems + terminal
        footprint = max(footprint, n)
        d_mean = level[2]
        q = {k: supply(k, d_mean)*np.array([(k if k == "SC" else "T", x) not in off for x in LIGANDS])
             for k in ("SC", "A", "B")}
        q_rest = (q["SC"]*(stems - 1) + q["A"]*count["A"] + q["B"]*count["B"])/max(n - 1, 1)
        history[:, t] = tissue.rest(n, footprint)*q_rest
        if lagged:
            rest = np.array([history[i, max(0, t - LAGS + 1):t + 1][::-1] @ tissue.weights[x][:min(t + 1, LAGS)]
                             for i, x in enumerate(LIGANDS)])
        else:
            rest = history[:, t]
        level = tissue.own*q["SC"] + rest
        spot = np.array(place)
        b, c, d = (tissue.own[i]*q["SC"][i] + rest[i]*(1 + tissue.slope[i]*spot) for i in range(3))
        if pulse and t >= pulse[0]:
            b = b + pulse[1]*np.exp(-FIELD["B"][1]*(t - pulse[0]))
            d = d + pulse[2]*np.exp(-FIELD["D"][1]*(t - pulse[0]))
        read_c = np.full(stems, hold_c[1]) if hold_c and t >= hold_c[0] else c
        chance = division(gain_b*b, gain_c*read_c, gain_d*d)
        command = rng.random(stems) < chance
        share = stem_share(d if fate_d is None else fate_d)
        out["S"][t], out["A"][t], out["B"][t] = stems, count["A"], count["B"]
        out["stem_B"][t], out["stem_C"][t], out["stem_D"][t], out["command"][t] = b.mean(), c.mean(), d.mean(), chance.mean()
        out["share"][t] = np.mean(share)
        for i in range(stems):
            divided = False
            if command[i] and elapsed[i] >= REFRACTORY:
                draw = rng.random()
                pick = share if np.ndim(share) == 0 else share[i]
                if draw < pick:
                    if stems < STEMS:
                        stems += 1
                        elapsed.append(0.)
                        place.append(tissue.cv*rng.standard_normal())
                        divided = True
                else:
                    fate = "A" if draw < pick + (1 - pick)/2 else "B"
                    if count[fate] < SLOTS:
                        count[fate] += 1
                        out["births"][t] += 1
                        divided = True
            elapsed[i] = 0. if divided else elapsed[i] + 1
        for fate in count:
            count[fate] -= rng.binomial(count[fate], LOSS)
        if remove and t == remove[0]:
            for fate, amount in remove[1].items():
                count[fate] -= rng.binomial(count[fate], amount) if amount < 1 else min(int(amount), count[fate])
    out["T"] = out["A"] + out["B"]
    return out


def _world(job):
    tissue, seed, kwargs = job
    return simulate(tissue, seed=seed, **kwargs)


def ensemble(tissue, worlds=200, **kwargs):
    """Model worlds with seeds 0 to worlds - 1, run on a few processes."""
    with ProcessPoolExecutor(WORKERS) as pool:
        runs = list(pool.map(_world, [(tissue, s, kwargs) for s in range(worlds)], chunksize=8))
    return {k: np.array([r[k] for r in runs]) for k in runs[0]}


def set_point(tissue, gain_b=1., gain_c=1., gain_d=1., nodes=41):
    """Deterministic balance: terminal number at which output equals loss, for 12 stems at steady fields."""
    spots = np.polynomial.hermite_e.hermegauss(nodes)
    weight = spots[1]/spots[1].sum()

    def net(terminal):
        own, rest = steady_parts(tissue, terminal)
        b, c, d = (own[i] + rest[i]*(1 + tissue.slope[i]*tissue.cv*spots[0]) for i in range(3))
        chance = division(gain_b*b, gain_c*c, gain_d*d)
        success = chance*(1 - stem_share(d))
        output = STEMS*np.sum(weight/(REFRACTORY + 1/np.maximum(success, 1e-12)))
        return output - LOSS*terminal, b @ weight, c @ weight, d @ weight, chance @ weight

    grid = np.arange(1., 2*SLOTS + .5, .5)
    values = np.array([net(t)[0] for t in grid])
    below = np.flatnonzero(values < 0)
    best = grid[below[0]] if len(below) else 2.*SLOTS
    return (float(best), *map(float, net(best)[1:]))


def steady_parts(tissue, terminal):
    """A stem's own share and the share of the other cells in its B, C and D, long after 12 stems and
    `terminal` cells took their places. Supply depends on D, which depends on supply, so iterate."""
    n, d = STEMS + terminal, 12.
    for _ in range(30):
        q = {k: supply(k, d) for k in SOURCES}
        rest = tissue.rest(n, n)*(q["SC"]*(STEMS - 1) + (q["A"] + q["B"])*terminal/2)/(n - 1)
        d = tissue.own[2]*q["SC"][2] + rest[2]
    return tissue.own*q["SC"], rest


def steady_levels(tissue, terminal):
    """Mean B, C and D at a stem when `terminal` cells and 12 stems have been in place for long."""
    own, rest = steady_parts(tissue, terminal)
    return tuple(map(float, own + rest))


# Measurements --------------------------------------------------------------------------------

LATE = slice(384, 512)
GAINS = {"B": B_GAINS, "C": C_GAINS, "D": D_GAINS}
CONDITIONS = ["native", "hide_B_div", "hide_C_div", "hide_D_div",
              *(f"{x}x{g:g}_div" for x in "DBC" for g in GAINS[x] if g not in (0., 1.)), "fate_D0", "fate_D13",
              "remove_half", "remove_half_hold_C", "remove_A24", "remove_B24", "pulse_B", "pulse_D", "pulse_pair",
              "wave", "terminal_B_off", "terminal_D_off", "stem_B_off", "stem_D_off", "all_C_off"]


def scan_name(ligand, gain):
    return "native" if gain == 1 else f"hide_{ligand}_div" if gain == 0 else f"{ligand}x{gain:g}_div"


def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def half_times(total):
    """Hours after the removal at which each world first holds half of what it lost again."""
    return [float(np.argmax(row[257:] >= .5*(row[250:256].mean() + row[257]))) for row in total]


def interval(values):
    """Mean and 95% t interval across rows."""
    from scipy.stats import t
    values = np.asarray(values, float)
    mean = values.mean(axis=0)
    half = t.ppf(.975, len(values) - 1)*values.std(axis=0, ddof=1)/np.sqrt(len(values))
    return mean.tolist(), (mean - half).tolist(), (mean + half).tolist()


def efflux(rates):
    """Steady efflux of B, C and D from mean (synthesis, degradation, export) of the four ligands."""
    p, k, r = rates[..., 0:4], rates[..., 4:8], rates[..., 8:12]
    q = p*r/np.maximum(r + k, .01)
    return q[..., 1], q[..., 2], q[..., 3]


def main():
    geo = geometry()
    tissue, mixed = Tissue(geo), Tissue(geo, mixed=True)
    data = {}

    # Open-loop responses -------------------------------------------------------------------
    probe = np.load(RAW/"probe.npz")
    dose = {x: probe["grid_" + x].tolist() for x in LIGANDS}
    for arm in ("neural", "symbolic"):
        for x in LIGANDS:
            dose[f"{arm}_division_by_{x}"] = probe[f"{arm}_SC_late_by_{x}"][:, 16].tolist()
        dose[f"{arm}_division_natural"] = float(probe[f"{arm}_SC_late_natural"][16])
        for label in ("early", "late", "all"):
            dose[f"{arm}_share_by_D_{label}"] = probe[f"{arm}_SC_{label}_by_D"][:, 17].tolist()
            dose[f"{arm}_share_by_B_{label}"] = probe[f"{arm}_SC_{label}_by_B"][:, 17].tolist()
            fates = probe[f"{arm}_SC_{label}_by_D"][:, 18:20]
            dose[f"{arm}_fate1_by_D_{label}"] = (fates[:, 0]/fates.sum(axis=1)).tolist()
        for kind in ("SC", "A", "B"):
            for axis in "DB":
                for x, q in zip(LIGANDS, efflux(probe[f"{arm}_{kind}_supply_by_{axis}"])):
                    dose[f"{arm}_{kind}_{x}_by_{axis}"] = q.tolist()
        dose[f"{arm}_map"] = probe[f"{arm}_map"].tolist()
    dose["natural"] = {name: np.percentile(probe[name], [5, 50, 95]).tolist()
                       for name in ("natural_B_late", "natural_C_late", "natural_D_late", "natural_B_early",
                                    "natural_C_early", "natural_D_early", "natural_D_A", "natural_D_B")}
    data["dose"] = dose

    # A bath of B and D imposed on the tissue (bath_stem_proportioning.py, neural policy only): fraction of
    # stems commanding division, over every pair of levels, each visited twice in eight worlds. The
    # symbolic curves are the rule on recorded mature stem states with the same B and D imposed (the rule
    # also reads C, which the bath left as the tissue made it).
    levels, doses = probe["map_B"].tolist(), probe["map_D"].tolist()
    commands, exposed = np.zeros((len(levels), len(doses))), np.zeros((len(levels), len(doses)))
    for seed in BATH:
        run = load("neural", "physical_bath", seed)
        for hour in range(240, 490):
            at = levels.index(round(float(run["B"][hour]))), doses.index(round(float(run["D"][hour])))
            commands[at] += run["commands"][hour]
            exposed[at] += run["before"][hour]
    bath = commands/exposed

    def crossing(curve):
        i = int(np.argmax(np.asarray(curve) < .5))
        return float(doses[i - 1] + (doses[i] - doses[i - 1])*(curve[i - 1] - .5)/(curve[i - 1] - curve[i]))

    data["bath"] = dict(B=levels, D=doses,
                        neural=bath.tolist(), stem_hours=int(exposed.min()),
                        symbolic=probe["symbolic_map"].tolist(), neural_open=probe["neural_map"].tolist(),
                        symbolic_thresholds=[crossing(c) for c in probe["symbolic_map"]],
                        thresholds=[crossing(c) for c in bath])

    # Closed-loop worlds --------------------------------------------------------------------
    rows, runs = [], {}
    for arm in ("neural", "symbolic"):
        for condition in CONDITIONS:
            for seed in SEEDS:
                run = runs[arm, condition, seed] = load(arm, condition, seed)
                alive = run["stem_alive"].astype(bool)
                a, b = run["count/A"].astype(float), run["count/B"].astype(float)
                mean = lambda name, hours: float(run[name][hours][alive[hours]].mean())
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 late_T=float((a + b)[LATE].mean()), late_A=float(a[LATE].mean()),
                                 late_B=float(b[LATE].mean()), abs_gap=float(np.abs(a - b)[LATE].mean()),
                                 stems_64=float(run["count/SC"][64]), command_160=mean("stem_command", slice(160, 161)),
                                 stem_B=mean("stem_B", LATE), stem_C=mean("stem_C", LATE), stem_D=mean("stem_D", LATE),
                                 command=mean("stem_command", LATE)))
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/025_worlds.csv", index=False)
    columns = ("late_T", "abs_gap", "stems_64", "command_160", "stem_B", "stem_C", "stem_D", "command", "score")
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in columns}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # Daughter fate against the composition of the tissue (native worlds, hours 64-511).
    edges = np.arange(-22.5, 23, 5.)
    odds = dict(excess=(.5*(edges[1:] + edges[:-1])).tolist())
    for arm in ("neural", "symbolic"):
        excess, weight = [], []
        for seed in SEEDS:
            run = runs[arm, "native", seed]
            alive = run["stem_alive"][64:].astype(bool)
            w = run["stem_weights"][64:]
            excess.append(np.repeat((run["before/A"] - run["before/B"])[64:, None], alive.shape[1], axis=1)[alive])
            weight.append((w[..., 1]/np.maximum(w[..., 1:].sum(axis=-1), 1e-9))[alive])
        excess, weight = np.concatenate(excess), np.concatenate(weight)
        which = np.digitize(excess, edges) - 1
        odds[arm] = [float(weight[which == i].mean()) if (which == i).sum() > 200 else None for i in range(len(edges) - 1)]
        odds[arm + "_n"] = [int((which == i).sum()) for i in range(len(edges) - 1)]
    data["fate_odds"] = odds

    # Growth of the terminal pool: 24 worlds per policy (seeds 67201-67224).
    hours = np.arange(HOURS)
    growth = dict(hours=hours[::4].tolist())
    counts = {}
    for arm in ("neural", "symbolic"):
        wide = [load(arm, "native", seed) for seed in range(67201, 67225)]
        counts[arm] = (np.array([r["count/A"] for r in wide], float), np.array([r["count/B"] for r in wide], float),
                       np.array([r["count/SC"][0] for r in wide]))
    for arm, (a, b, founders) in counts.items():
        total, gap = a + b, np.abs(a - b)
        growth[arm], growth[arm + "_low"], growth[arm + "_high"] = (v[::4] for v in map(np.array, interval(total)))
        growth[arm + "_late"] = total[:, LATE].mean(axis=1).tolist()
        growth[arm + "_abs_gap"] = gap[:, 256:].mean(axis=1).tolist()
        growth[arm + "_rms_gap"] = float(np.sqrt((gap[:, 256:]**2).mean()))
        growth[arm + "_peak"] = float(total.mean(axis=0).max())
        growth[arm + "_by_founders"] = {str(int(f)): float(total[founders == f][:, LATE].mean()) for f in np.unique(founders)}
    growth = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in growth.items()}
    native = ensemble(tissue, 192)
    growth["model"] = native["T"].mean(axis=0)[::4].tolist()
    growth["model_late"] = native["T"][:, LATE].mean(axis=1).tolist()
    growth["model_peak"] = float(native["T"].mean(axis=0).max())
    growth["model_abs_gap"] = float(np.abs(native["A"] - native["B"])[:, 256:].mean())
    growth["model_rms_gap"] = float(np.sqrt(((native["A"] - native["B"])[:, 256:]**2).mean()))
    growth["model_stems_64"] = float(native["S"][:, 64].mean())
    growth["model_at"] = {str(h): float(native["T"][:, h].mean()) for h in (64, 128, 192)}
    for arm, (a, b, _) in counts.items():
        growth[arm + "_at"] = {str(h): float((a + b)[:, h].mean()) for h in (64, 128, 192)}
    data["growth"] = growth

    # Levels at stems against tissue size: steady model curves, and the late state of every scan condition.
    sizes = np.arange(4., 145., 4.)
    balance = dict(T=sizes.tolist())
    for name, t in (("model", tissue), ("mixed", mixed)):
        levels = np.array([steady_levels(t, n) for n in sizes])
        for i, x in enumerate(LIGANDS):
            balance[f"{name}_{x}"] = levels[:, i].tolist()
    scan_conditions = sorted({scan_name(x, g) for x in LIGANDS for g in GAINS[x]} - {"hide_D_div"})
    for arm in ("neural", "symbolic"):
        picked = worlds[worlds.arm == arm].groupby("condition")[["late_T", "stem_B", "stem_C", "stem_D"]].mean().loc[scan_conditions]
        balance[arm] = {k: picked[k].tolist() for k in picked}
    data["balance"] = balance

    # Set point against the gain of the B, C or D reading at division.
    scan = {f"{x}_gain": list(GAINS[x]) for x in LIGANDS}
    fine = dict(D=np.array([0., .7, .8, .9, 1., 1.1, 1.25, 1.5]), B=np.array([0., .25, .5, .75, .9, 1., 1.1, 1.25]),
                C=np.array([0., .25, .5, .75, 1., 1.25, 1.5]))
    for ligand in LIGANDS:
        scan[f"model_{ligand}_gain"] = fine[ligand].tolist()
        scan[f"model_{ligand}"] = [float(ensemble(tissue, 96, **{f"gain_{ligand.lower()}": g})["T"][:, LATE].mean())
                                   for g in fine[ligand]]
        scan[f"balance_{ligand}"] = [set_point(tissue, **{f"gain_{ligand.lower()}": g})[0] for g in fine[ligand]]
    data["scan"] = scan

    # Other model worlds: a well-stirred medium, fixed fate readings, source cuts, the bolus.
    model = dict(late_T=float(np.mean(growth["model_late"])), late_T_sd=float(np.std(growth["model_late"], ddof=1)),
                 balance=set_point(tissue), mixed_balance=set_point(mixed),
                 mixed_late_T=float(ensemble(mixed, 96)["T"][:, LATE].mean()),
                 unlagged_peak=float(ensemble(tissue, 96, lagged=False)["T"].mean(axis=0).max()),
                 **{f"stem_{x}": float(native["stem_" + x][:, LATE].mean()) for x in LIGANDS},
                 command=float(native["command"][:, LATE].mean()))
    for name, kwargs in (("fate_D13", dict(fate_d=13.)), ("fate_D0", dict(fate_d=0.)),
                         ("terminal_B_off", dict(off=(("T", "B"),))), ("terminal_D_off", dict(off=(("T", "D"),))),
                         ("stem_B_off", dict(off=(("SC", "B"),))), ("stem_D_off", dict(off=(("SC", "D"),))),
                         ("all_C_off", dict(off=(("SC", "C"), ("T", "C")))), ("hide_C_div", dict(gain_c=0.)),
                         ("hide_B_div", dict(gain_b=0.)), ("hide_D_div", dict(gain_d=0.))):
        run = ensemble(tissue, 96, **kwargs)
        model[name] = dict(late_T=float(run["T"][:, LATE].mean()), stems_64=float(run["S"][:, 64].mean()))
    for name, b, d in (("pulse_B", 10., 0.), ("pulse_D", 0., 2.35), ("pulse_pair", 10., 2.35)):
        model[name] = float(ensemble(tissue, 96, hours=162, pulse=(160, b, d))["command"][:, 160].mean())
    model["command_160"] = float(native["command"][:, 160].mean())
    data["model"] = model

    # Recovery after half of each terminal fate is removed at hour 256, with the sensed C and with the C
    # read by division held at its level before the removal.
    window = np.arange(224, 512, 4)
    removal = dict(hours=(window - 256).tolist(), held_level=HELD_C)
    for arm in ("neural", "symbolic"):
        for label, condition in (("", "remove_half"), ("_held", "remove_half_hold_C")):
            runs_ = [runs[arm, condition, s] for s in SEEDS]
            total = np.array([r["count/A"] + r["count/B"] for r in runs_], float)
            name = arm + label
            removal[name], removal[name + "_low"], removal[name + "_high"] = (np.array(v)[window].tolist() for v in interval(total))
            removal[name + "_half_times"] = half_times(total)
            removal[name + "_half_time"] = float(np.mean(removal[name + "_half_times"]))
            removal[name + "_at_96"] = float(total[:, 352].mean())
            # Mean stem readings and division command before the removal and in the 16 h after it.
            for tag, span in (("before", slice(240, 256)), ("after", slice(257, 273))):
                removal[f"{name}_{tag}"] = {key: float(np.mean([r[key][span][r["stem_alive"][span].astype(bool)].mean() for r in runs_]))
                                            for key in ("stem_B", "stem_C", "stem_D", "stem_command")}
    for label, kwargs in (("model", {}), ("model_held", dict(hold_c=(257, HELD_C)))):
        cut = ensemble(tissue, 192, remove=(256, {"A": .5, "B": .5}), **kwargs)
        removal[label] = cut["T"].mean(axis=0)[window].tolist()
        removal[label + "_half_time"] = float(np.mean(half_times(cut["T"])))
        removal[label + "_at_96"] = float(cut["T"][:, 352].mean())
        for tag, span in (("before", slice(240, 256)), ("after", slice(257, 273))):
            removal[f"{label}_{tag}"] = {key: float(cut[key][:, span].mean()) for key in ("stem_B", "stem_C", "stem_D", "command")}
    data["removal"] = removal

    # Gap between the fates after 24 cells of one fate are removed (mirror arms, matched worlds).
    gap = dict(hours=(window - 256).tolist())
    for arm in ("neural", "symbolic"):
        diff = np.array([(runs[arm, "remove_B24", s]["count/A"].astype(float) - runs[arm, "remove_B24", s]["count/B"])
                         - (runs[arm, "remove_A24", s]["count/A"].astype(float) - runs[arm, "remove_A24", s]["count/B"])
                         for s in SEEDS])
        gap[arm], gap[arm + "_low"], gap[arm + "_high"] = (np.array(v)[window].tolist() for v in interval(diff))
        gap[arm + "_at"] = {str(h): float(diff[:, 256 + h].mean()) for h in (120, 240)}
    gap["model"] = np.where(window > 256, 48*np.exp(-LOSS*(window - 257)), 0.).tolist()
    data["gap"] = gap

    # A ripple of B and D that cancels at every position when it is imposed (hour 160).
    k = 4*np.pi/SIDE
    span = np.arange(148, 232)
    bins = span.reshape(-1, 4)
    ripple = dict(hours=(bins.mean(axis=1) - 160).tolist(), wavenumber=k)
    for arm in ("neural", "symbolic"):
        for place, sign in (("crest", 1), ("trough", -1)):
            change = []
            for seed in SEEDS:
                wave, base = runs[arm, "wave", seed], runs[arm, "native", seed]
                row = []
                for chunk in bins:
                    part = []
                    for run in (wave, base):
                        inside = run["stem_alive"][chunk].astype(bool) & (sign*np.cos(k*run["stem_pos"][chunk][..., 1]) > .5)
                        part.append(run["stem_command"][chunk][inside].mean() if inside.any() else np.nan)
                    row.append(part[0] - part[1])
                change.append(row)
            change = np.array(change)
            ripple[f"{arm}_{place}"] = np.nanmean(change, axis=0).tolist()
            ripple[f"{arm}_{place}_sem"] = (np.nanstd(change, axis=0, ddof=1)/np.sqrt(np.sum(~np.isnan(change), axis=0))).tolist()
    # Prediction: the division law applied to the native readings of the same stems, plus what is left of the
    # two ripples after `age` hours of diffusion and decay (the feedback of the changed divisions is ignored).
    for place, sign in (("crest", 1), ("trough", -1)):
        row = []
        for chunk in bins:
            part = []
            for seed in SEEDS:
                run = runs["neural", "native", seed]
                age = np.maximum(chunk - 160, 0)[:, None]
                phase = np.cos(k*run["stem_pos"][chunk][..., 1])
                inside = run["stem_alive"][chunk].astype(bool) & (sign*phase > .5)
                added = [amount*np.exp(-FIELD[x][1]*age)*(1 + np.exp(-FIELD[x][0]*k**2*age)*phase)*(chunk[:, None] >= 160)
                         for x, amount in (("B", 10.), ("D", 2.35))]
                b, c, d = run["stem_B"][chunk], run["stem_C"][chunk], run["stem_D"][chunk]
                part.append((division(b + added[0], c, d + added[1]) - division(b, c, d))[inside])
            row.append(float(np.concatenate(part).mean()))
        ripple["model_" + place] = row
    age = np.arange(0, 72)
    ripple["drive_hours"] = age.tolist()
    ripple["drive"] = (2.35*np.exp(-.02*age)*(np.exp(-.02*k**2*age) - np.exp(-.2*k**2*age))*np.sin(np.pi/3)/(np.pi/3)).tolist()
    data["ripple"] = ripple

    data["geometry"] = dict(own=geo["own"].tolist(), cv_B=float(geo["cv_B"]), persistence=float(geo["persistence"]),
                            residual=geo["residual"].tolist(), check=geo["check"].tolist(), radii=geo["radii"].tolist(),
                            **{f"{name}_{x}": np.asarray(geo[f"{name}_{x}"]).tolist() for x in LIGANDS
                               for name in ("fit", "mean_kernel", "slope", "radial")},
                            stirred=tissue.stirred.tolist(),
                            half_lag={x: int(np.searchsorted(np.cumsum(geo[f"weights_{x}"]), .5) + 1) for x in LIGANDS},
                            most_lag={x: int(np.searchsorted(np.cumsum(geo[f"weights_{x}"]), .9) + 1) for x in LIGANDS},
                            supply={kind: {str(d): supply(kind, d).tolist() for d in (0., 12.)} for kind in SOURCES})
    (HERE.parent/"data/025.json").write_text(json.dumps(data, indent=1, default=float) + "\n")

    table = worlds.groupby(["arm", "condition"])[["late_T", "stems_64", "command_160", "stem_B", "stem_C", "stem_D", "command", "abs_gap"]].mean()
    print(table.round(2).to_string())
    print("model", json.dumps(model, indent=1))
    print("scan", {k: np.round(v, 1).tolist() for k, v in scan.items()})
    print("growth", {k: v for k, v in growth.items() if not isinstance(v, list)},
          {arm: (np.mean(growth[arm + "_late"]), np.mean(growth[arm + "_abs_gap"])) for arm in ("neural", "symbolic")})
    print("removal", {k: v for k, v in removal.items() if not isinstance(v, list)})
    print("gap", {k: v for k, v in gap.items() if k.endswith("_at")})
    print("geometry", {k: v for k, v in data["geometry"].items() if not k.startswith("radi")})


if __name__ == "__main__":
    main()
