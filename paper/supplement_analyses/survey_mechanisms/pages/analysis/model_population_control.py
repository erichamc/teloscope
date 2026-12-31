# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of population control and the measurements drawn on its page.

Level 1, the cell. Hourly rates follow the symbolic rule: twelve store rates from its 14-term table of the
sensed A, B, C, D and contact, a division command with probability
sigmoid[(2.18 + 0.215 B - D)/0.19 + 3 - 20.67 C] once the 21 h clock has run, and a death command with
probability sigmoid[(D + 2.0 (C - 0.16) - theta)/0.16], where theta rises with A, B and their slopes at the
cell and falls with contact. Stores integrate exactly within the hour. The rule is
refinements/aligned_population_control.py.

Level 2, the medium. Space is reduced to a sheet mean per ligand plus each cell's own site. The sheet mean
obeys the exact hourly map X' = (X + released/area) exp(-mu). A cell senses its own past release through
the kernel of diffusion and decay on the simulation grid, and a share c_X of the sheet mean. The share is
what cells scattered at random contribute when none lies within one cell diameter and those that would
are held at one diameter. A daughter is born half a diameter from her mother. Soft repulsion separates
the pair to one diameter (overlap falls by 0.4 per hour) and moves the mother 0.25 off her own footprint.
While the pair overlaps, each senses the other's footprint and its slope above the share, and the two
are in contact. A daughter also overlaps third cells, drawn as a random field outside the mother's
exclusion disc. Added cells land at random.

Level 3, the colony. A population of such cells with the task's basal death, capacity and imposed
additions and removals gives the census, the turnover, the founding overshoot, the recovery from a
disturbance and the dependence of the census on the D supply (simulate). A colony of identical
residents gives the set point in closed form (fixed_point, derived in math/032.md).

Nothing here is fitted to the trained policy. Run after pages/tools/sim.py has written the replays and
the probe (see measure.py): writes pages/data/032.json and pages/data/032_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
sys.path.insert(0, str(HERE.parents[1] / "refinements"))
from sim import REPLAYS
from aligned_population_control import TABLE
RAW = REPLAYS / "032"
SEEDS = range(67201, 67217)
SIDE, GRID, CAP, TARGET = 10., 64, 128, 64
AREA, VOXEL = SIDE**2, (SIDE/GRID)**2
FIELD = {"A": (.02, .2), "B": (.02, .02), "C": (.2, .2), "D": (.2, .02)}      # diffusion (length^2/h), decay (1/h)
LIGANDS = "ABCD"
CLOCK, BASAL, RADIUS, REPULSION = 21., .005, .5, .3
SURFACE = (np.array([.44, .30]), np.array([.47, .39]))                       # surface production and decay
RELAX = 1 - 2*REPULSION                                                      # hourly factor on a pair's overlap
LAGS = 256
SUPPLY = (.25, .5, .75, 1., 1.25, 1.5, 2.)
CUTS = ("native", "hide_D_birth", "hide_C_birth", "hide_B_birth", "hide_D_death", "hide_C_death", "hide_A_death",
        "hide_contact_death", "D_release_off", "hold_D_release", "hold_D_synthesis")
DEATH_C, DEATH_C_REFERENCE = 2.0, .16      # D equivalents per unit C at death, and the C of a daughter


# Level 1: the symbolic rule ------------------------------------------------------------------------

def rates(a, b, c, d, contact, table):
    """Twelve store rates (synthesis, store decay, release of A-D)."""
    c, d = np.minimum(c, .75), np.minimum(d, 5.)
    near_a, near_b = a/(a + 1.), b/(b + 3.)
    maturity = expit((b - 6.)/1.2)
    features = np.column_stack((np.ones_like(a), near_a, near_b, contact/(contact + .45), maturity, c, d,
                                maturity*c, maturity*d, near_a*c, near_a*d, c*d, c/(c + .15), d*(5. - d)/6.25))
    return np.clip(features @ table, .015, .98)


def division(b, c, d):
    return expit((2.18 + .215*b - d)/.19 + 3. - 20.67*c)


def threshold(a, b, contact, slope):
    """D level of half-maximal death, as feedback/lineage.py (colony_heads)."""
    return 5.034 + .32*(a - .62) + .32*(b - 6.292) - (1.66*contact/(.40 + contact) - 1.15) + slope - .618


def death(c, d, theta):
    return expit((d + DEATH_C*(c - DEATH_C_REFERENCE) - theta)/.16)


def store_step(store, production, loss, release):
    """Exact hourly update of ds/dt = p - (loss + release) s, and the amount released in the hour."""
    k = np.maximum(loss + release, .01)
    decay = np.exp(-k)
    steady = production/k
    phi = (1 - decay)/k
    return store*decay + steady*(1 - decay), release*(store*phi + steady*(1 - phi))


# Level 2: the medium -------------------------------------------------------------------------------

def stencil(point):
    """Bilinear weights of a point on the four grid cells under it (periodic)."""
    g = np.asarray(point)/(SIDE/GRID) - .5
    low = np.floor(g).astype(int)
    f = g - low
    return [((low[0] + dy) % GRID, (low[1] + dx) % GRID, (f[0] if dy else 1 - f[0])*(f[1] if dx else 1 - f[1]))
            for dy in (0, 1) for dx in (0, 1)]


def transport(ligand):
    """Hourly multiplier of each Fourier mode: exact exponential of the grid Laplacian and decay."""
    diffusion, decay = FIELD[ligand]
    angle = 2*np.pi*np.arange(GRID)/GRID
    laplacian = (4 - 2*np.cos(angle)[:, None] - 2*np.cos(angle)[None, :])/VOXEL
    return np.exp(-(diffusion*laplacian + decay))


DISTANCES = np.linspace(.25, 1., 7)             # distances from a source at which its footprint is tabulated
SHIFT = REPULSION*RADIUS/(1 - RELAX)             # how far repulsion moves each cell of a newborn pair: 0.25


def medium(samples=24, seed=0):
    """Kernels of the medium, per unit released.

    own[X][tau]     level a cell senses tau hours after its own release (tau = 1 .. LAGS)
    near[X][k]      steady level at DISTANCES[k] from a steady source, as a fraction of the level at the source
    slope[X][k]     steady radial slope there, per unit level at the source
    share[X]        level sensed from the other cells, per unit sheet mean: cells scattered at random, except
                    that none lies within one diameter and those that would are held at one diameter
    mean[X]         steady sheet mean per unit released per hour by one cell
    """
    rng = np.random.default_rng(seed)
    out = dict(own={}, near={}, slope={}, share={}, mean={}, peak={})
    centers = (np.arange(GRID) + .5)*SIDE/GRID
    for ligand in LIGANDS:
        factor = transport(ligand)
        own = np.zeros(LAGS)
        radii = np.r_[DISTANCES[0] - .1, DISTANCES, DISTANCES[-1] + .1]
        profile, inside = np.zeros(len(radii)), 0.
        for _ in range(samples):
            point = rng.random(2)*SIDE
            field = np.zeros((GRID, GRID))
            marks = stencil(point)
            for iy, ix, w in marks:
                field[iy, ix] += w/VOXEL
            modes = np.fft.fft2(field)
            for lag in range(LAGS):
                modes = modes*factor
                own[lag] += sum(w*np.fft.ifft2(modes).real[iy, ix] for iy, ix, w in marks)/samples
            steady = np.fft.ifft2(np.fft.fft2(field)*factor/(1 - factor)).real
            for j, r in enumerate(radii):
                for angle in rng.random(8)*2*np.pi:
                    shifted = (point + r*np.array([np.sin(angle), np.cos(angle)])) % SIDE
                    profile[j] += sum(w*steady[iy, ix] for iy, ix, w in stencil(shifted))/samples/8
            dy = (centers[:, None] - point[0] + SIDE/2) % SIDE - SIDE/2
            dx = (centers[None, :] - point[1] + SIDE/2) % SIDE - SIDE/2
            inside += steady[np.hypot(dy, dx) < 2*RADIUS].sum()/steady.sum()/samples
        mu = FIELD[ligand][1]
        peak = own.sum() + own[-1]*np.exp(-mu)/(1 - np.exp(-mu))
        mean = np.exp(-mu)/(1 - np.exp(-mu))/AREA
        out["own"][ligand], out["peak"][ligand], out["mean"][ligand] = own, peak, mean
        out["near"][ligand] = profile[1:-1]/peak
        out["slope"][ligand] = (profile[:-2] - profile[2:])/.2/peak
        out["share"][ligand] = 1 - inside + np.pi*(2*RADIUS)**2*profile[-2]/(AREA*mean)
    return out


def third_cell_overlap(rng, density, daughter):
    """Summed overlap weight (1 - distance) with cells scattered at random around a newcomer.

    A daughter sits 0.5 from her mother, whose neighbors lie outside one cell diameter of the mother.
    An added cell lands anywhere.
    """
    count = rng.poisson(density*np.pi)
    radius = np.sqrt(rng.random(count))
    angle = rng.random(count)*2*np.pi
    if daughter:
        from_mother = np.hypot(radius*np.cos(angle) + .5, radius*np.sin(angle))
        radius = radius[from_mother > 2*RADIUS]
    return float(np.sum(1 - radius))


# Level 3: the colony -------------------------------------------------------------------------------

def simulate(start, pulses, kernels, table, *, hours=256, seed=0, supply=1., cut=None):
    """A colony of model cells. pulses maps the hour at which an imposed change acts to its size.

    cut names the same single-input interventions as pages/analysis/study_population_control.py.
    Returns hourly series: census before each decision, births, programmed deaths, sensed levels and release.
    """
    rng = np.random.default_rng(seed)
    alive = np.zeros(CAP, bool)
    alive[:start] = True
    clock = np.zeros(CAP)
    clock[:start] = rng.uniform(0, CLOCK, start)
    age = np.zeros(CAP)
    store, surface = np.zeros((CAP, 4)), np.zeros((CAP, 2))
    history = np.zeros((4, CAP, LAGS))           # own release, most recent first
    overlap = np.zeros((CAP, CAP))               # overlap of relatives: 0.5 at birth, relaxing to contact
    kin = np.zeros((CAP, CAP), bool)             # mother-daughter pairs, which stay in contact
    third = np.zeros(CAP)                        # summed overlap with unrelated cells
    for i in range(start):
        third[i] = third_cell_overlap(rng, start/AREA, False)
    sheet = np.zeros(4)
    own = np.stack([kernels["own"][x] for x in LIGANDS])
    share = np.array([kernels["share"][x] for x in LIGANDS])
    decay = np.exp(-np.array([FIELD[x][1] for x in LIGANDS]))
    moved = np.array([np.interp(SHIFT, DISTANCES, kernels["near"][x]) for x in LIGANDS])
    rows = []
    for hour in range(hours):
        n = int(alive.sum())
        live = np.flatnonzero(alive)
        site = np.einsum("xil,xl->ix", history[:, live], own)             # each cell's own footprint
        pairs = kin[np.ix_(live, live)]
        distance = 1 - overlap[np.ix_(live, live)]
        sensed = np.empty((n, 4))
        slopes = []
        for j, x in enumerate(LIGANDS):
            # A newborn pair overlaps: each senses the other's footprint above what a cell at contact gives.
            weight = np.where(pairs, np.interp(distance, DISTANCES, kernels["near"][x]) - kernels["near"][x][-1], 0.)
            sensed[:, j] = share[j]*sheet[j]*max(n - 1, 0)/max(n, 1) + site[:, j] + weight @ site[:, j]
            slopes.append(np.where(pairs, np.interp(distance, DISTANCES, kernels["slope"][x]), 0.)*site[None, :, j])
        a, b, c, d = sensed.T
        # Slopes of A and B from one relative are aligned. Relatives lie in unrelated directions.
        gradient = np.sqrt(((.278*slopes[0] + .118*slopes[1])**2).sum(axis=1))
        gradient_b = np.sqrt(((.118*slopes[1])**2).sum(axis=1))
        total = surface[live].sum(axis=1)
        contact = overlap[np.ix_(live, live)] @ total + third[live]*(total.mean() if n else 0.)
        act = rates(a, b, c, d, contact, table)
        p_birth = division(b, c, d)
        p_death = death(c, d, threshold(a, b, contact, gradient))
        if cut == "hide_D_birth":
            p_birth = division(b, c, 0*d)
        elif cut == "hide_C_birth":
            p_birth = division(b, 0*c, d)
        elif cut == "hide_B_birth":
            p_birth = division(0*b, c, d)
        elif cut == "hide_D_death":
            p_death = death(c, 0*d, threshold(a, b, contact, gradient))
        elif cut == "hide_C_death":
            p_death = death(0*c, d, threshold(a, b, contact, gradient))
        elif cut == "hide_A_death":
            p_death = death(c, d, threshold(0*a, b, contact, gradient_b))
        elif cut == "hide_contact_death":
            p_death = death(c, d, threshold(a, b, 0*contact, gradient))
        elif cut == "D_release_off":
            act[:, 11] = 0.
        elif cut in ("hold_D_release", "hold_D_synthesis"):
            held = rates(a, b, c, np.full_like(d, 4.90), contact, table)
            column = 11 if cut == "hold_D_release" else 3
            act[:, column] = held[:, column]
        act[:, 3] *= supply
        wants_birth = rng.random(n) < p_birth
        wants_death = rng.random(n) < p_death
        young = age[live] < 5
        # Chemistry: stores, release, surface. Release reaches the sheet before fate is applied.
        store[live], released = store_step(store[live], act[:, :4], act[:, 4:8], act[:, 8:12])
        k = np.maximum(SURFACE[1], .01)
        surface[live] = surface[live]*np.exp(-k) + SURFACE[0]/k*(1 - np.exp(-k))
        history = np.roll(history, 1, axis=2)
        history[:, :, 0] = 0.
        history[:, live, 0] = released.T
        # Fate: programmed death, then division where a slot is free.
        dying = live[wants_death]
        alive[dying] = False
        births = 0
        for parent in live[wants_birth]:
            free = np.flatnonzero(~alive)
            if not alive[parent] or clock[parent] < CLOCK or parent in dying:
                continue
            free = free[~np.isin(free, dying)]           # a slot emptied this hour is cleared below
            if not len(free):
                break
            child = free[0]
            alive[child] = True
            store[parent] /= 2
            surface[parent] /= 2
            store[child], surface[child] = store[parent], surface[parent]
            clock[parent] = clock[child] = -1.           # advanced to zero below
            age[child] = -1.
            history[:, child] = 0.
            history[:, parent] *= moved[:, None]         # the mother is pushed off her own footprint
            kin[parent, child] = kin[child, parent] = True
            overlap[parent, child] = overlap[child, parent] = RADIUS/(2*RADIUS)
            third[child] = third_cell_overlap(rng, n/AREA, True)
            births += 1
        clock[alive] += 1
        age[alive] += 1
        overlap *= RELAX
        third *= RELAX
        # Sheet means: deposit, then one hour of decay.
        sheet = (sheet + released.sum(axis=0)/AREA)*decay
        # Events that the policy does not control: basal death, then the imposed change.
        live_now = np.flatnonzero(alive)
        alive[live_now[rng.random(len(live_now)) < BASAL]] = False
        change = pulses.get(hour, 0)
        live_now = np.flatnonzero(alive)
        goal = int(np.clip(len(live_now) + change, 1, CAP))
        if goal < len(live_now):
            alive[rng.choice(live_now, len(live_now) - goal, replace=False)] = False
        dead = ~alive
        store[dead], surface[dead], third[dead], clock[dead], age[dead] = 0., 0., 0., 0., 0.
        history[:, dead] = 0.
        kin[dead], kin[:, dead], overlap[dead], overlap[:, dead] = False, False, 0., 0.
        for child in np.flatnonzero(dead)[:max(goal - len(live_now), 0)]:
            alive[child] = True
            third[child] = third_cell_overlap(rng, len(live_now)/AREA, False)
        rows.append(dict(before=n, births=births, deaths=len(dying), young_deaths=int((wants_death & young).sum()),
                         young=int(young.sum()), birth_commands=int(wants_birth.sum()),
                         sensed=sensed.mean(axis=0) if n else np.zeros(4), efflux=released.sum(axis=0),
                         sheet=sheet.copy(), release_D=act[:, 11].mean() if n else 0.,
                         contact=contact.mean() if n else 0., relatives=pairs.sum()/max(n, 1)))
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def fixed_point(kernels, table, supply=1., free=.8, loss=BASAL):
    """Census at which division balances loss in a colony of identical residents (no contact, no slopes).

    free is the fraction of cells whose clock has run. loss is the hourly loss per cell that division
    must replace. Returns the census and the sensed levels there.
    """
    peak = np.array([kernels["peak"][x] for x in LIGANDS])
    share = np.array([kernels["share"][x] for x in LIGANDS])
    mean = np.array([kernels["mean"][x] for x in LIGANDS])

    def state(n):
        sensed = np.array([1.6, 8., .2, 4.8])
        for _ in range(3000):                      # damped iteration to the self-consistent levels
            act = rates(*[np.array([v]) for v in sensed], np.zeros(1), table)[0]
            act[3] *= supply
            k = np.maximum(act[4:8] + act[8:12], .01)
            efflux = act[:4]*act[8:12]/k
            sensed = .95*sensed + .05*efflux*(peak + share*mean*(n - 1))
        return sensed, efflux

    def surplus(n):
        sensed, _ = state(n)
        return free*division(sensed[1], sensed[2], sensed[3]) - loss

    low, high = 2., 400.
    if surplus(high) > 0:
        return np.inf, state(high)[0], state(high)[1]
    for _ in range(60):
        middle = .5*(low + high)
        low, high = (middle, high) if surplus(middle) > 0 else (low, middle)
    return middle, *state(middle)


# Measurements ----------------------------------------------------------------------------------------

def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files if not k.startswith("cell/")}


def schedule(seed):
    """Starting census and imposed changes of a scored world, read from the neural replay."""
    run = load("neural", "native", seed)
    census, mark = run["before"], run["pulse_next"]
    hours = np.flatnonzero(np.diff(mark) != 0)
    return int(census[0]), {int(mark[h]): int(census[h + 1] - census[h] - run["births"][h] + run["deaths"][h])
                            for h in hours}


def summary(census, births, deaths, young_deaths, first_pulse):
    late = slice(128, 256)
    census = np.asarray(census, float)
    return dict(census=census[late].mean(), births=float(np.mean(births[late])), deaths=float(np.mean(deaths[late])),
                early_deaths=float(np.sum(deaths[:64])),
                overshoot=float(max(census[:first_pulse + 1].max() - TARGET, 0.)),
                young_share=float(np.sum(young_deaths[late])/max(np.sum(deaths[late]), 1)))


def recovery(census, pulses, lags, least=8, established=TARGET - 8):
    """Census relative to the hour before each imposed change of at least `least` cells.

    Only changes imposed on an established colony count (census within 8 of the target, or above).
    """
    rows = []
    for hour, change in pulses.items():
        if abs(change) >= least and hour + 1 + lags[-1] < len(census) and census[hour] >= established:
            rows.append((np.sign(change), change, *(census[hour + 1 + lags] - census[hour])))
    return rows


def medium_check(kernels):
    """Level 2 on the replays: one step of the sheet-mean map, and what cells sense beyond their own site."""
    out = {}
    for arm in ("neural", "symbolic"):
        step, shares = [], []
        for seed in SEEDS:
            with np.load(RAW/f"{arm}-native-{seed}.npz") as z:
                field, after, efflux = z["field"], z["field_next"], z["efflux"]
                alive, life, flux, obs = z["cell/alive"], z["cell/life"], z["cell/flux"], z["cell/obs"]
            decay = np.exp(-np.array([FIELD[x][1] for x in LIGANDS]))
            step.append(((field + efflux/AREA)*decay - after)[64:])
            for hour in range(160, 250, 10):
                for i in np.flatnonzero(alive[hour]):
                    same = (life[:hour, i] == life[hour, i]) & alive[:hour, i]
                    born = hour - int(np.argmin(same[::-1])) if not same.all() else 0
                    if hour - born < 60:
                        continue
                    past = flux[hour - 1:born - 1 if born else None:-1, i]
                    site = np.array([kernels["own"][x][:len(past)] @ past[:, j] for j, x in enumerate(LIGANDS)])
                    shares.append((obs[hour, i, 6:16:3] - site)/field[hour])
        out[arm] = dict(sheet_step_rms=np.sqrt(np.mean(np.concatenate(step)**2, axis=0)).tolist(),
                        share=np.mean(shares, axis=0).tolist(), cells=len(shares))
    return out


def classes():
    """What daughters at their first decision, added cells and residents sense, and how often each dies."""
    out = {}
    for arm in ("neural", "symbolic"):
        rows = {}
        for seed in SEEDS:
            with np.load(RAW/f"{arm}-native-{seed}.npz") as z:
                alive, age, parent, obs, act = z["cell/alive"], z["cell/age"], z["cell/parent"], z["cell/obs"], z["cell/act"]
            hour = np.arange(len(alive))[:, None]*np.ones((1, alive.shape[1]))
            contact = np.maximum(obs[..., 0] + obs[..., 3], 0)
            slope = np.linalg.norm(.278*obs[..., 7:9] + .118*obs[..., 10:12], axis=-1)
            masks = {"daughter": alive & (age == 0) & (parent >= 0) & (hour >= 96),
                     "daughter_3h": alive & (age == 3) & (parent >= 0) & (hour >= 96),
                     "added": alive & (age == 0) & (parent < 0) & (hour > 0), "resident": alive & (age >= 24) & (hour >= 96)}
            for name, mask in masks.items():
                rows.setdefault(name, []).append(np.column_stack([obs[mask][:, 6:16:3], contact[mask], slope[mask], act[mask][:, 17]]))
        for name, parts in rows.items():
            table = np.concatenate(parts)
            out[f"{arm}/{name}"] = dict(decisions=len(table), **dict(zip(("A", "B", "C", "D", "contact", "slope", "death"),
                                                                     table.mean(axis=0).round(4).tolist())))
    return out


def main():
    kernels, table = medium(), np.asarray(TABLE, float)
    data = {"classes": classes()}

    # Open-loop responses (probe.npz from study_population_control.probe).
    probe = np.load(RAW/"probe.npz")
    dose = {}
    for group, variable, name, column in (
            ("free", "D", "division_by_D", 16), ("free", "C", "division_by_C", 16), ("free", "B", "division_by_B", 16),
            ("daughter", "D", "daughter_death_by_D", 17), ("resident", "D", "resident_death_by_D", 17),
            ("daughter", "A", "daughter_death_by_A", 17), ("daughter", "B", "daughter_death_by_B", 17),
            ("daughter", "H", "daughter_death_by_contact", 17),
            ("daughter", "C", "daughter_death_by_C", 17), ("resident", "C", "resident_death_by_C", 17),
            ("founding", "D", "founding_release_by_D", 15), ("mature", "D", "mature_release_by_D", 15),
            ("founding", "D", "founding_synthesis_by_D", 7), ("mature", "D", "mature_synthesis_by_D", 7),
            ("founding", "D", "founding_decay_by_D", 11), ("mature", "D", "mature_decay_by_D", 11)):
        dose[name] = dict(x=probe[f"{group}/grid_{variable}"].tolist(),
                          **{arm: probe[f"{group}/{arm}_by_{variable}"][:, column].tolist() for arm in ("neural", "symbolic")})
    for group in ("founding", "mature"):
        dose[f"{group}_efflux_by_D"] = dict(x=probe[f"{group}/grid_D"].tolist(),
                                            **{arm: probe[f"{group}/{arm}_efflux_by_D"].tolist() for arm in ("neural", "symbolic")})
    dose["natural"] = {group: dict(mean=probe[f"{group}/natural"].tolist(), sd=probe[f"{group}/natural_sd"].tolist())
                       for group in ("free", "daughter", "resident", "founding", "mature")}

    def half(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return float(np.interp(.5, y, x) if y[-1] > y[0] else np.interp(.5, y[::-1], x[::-1]))

    dose["half"] = {f"{name}/{arm}": half(dose[name]["x"], dose[name][arm])
                    for name in ("division_by_D", "daughter_death_by_D", "resident_death_by_D") for arm in ("neural", "symbolic")}
    data["dose"] = dose

    # Closed-loop worlds: the two tissues and the reduced model on the same starting census and imposed changes.
    conditions = [*CUTS, *(f"supply_x{s:g}" for s in SUPPLY if s != 1.)]
    lags = np.arange(0, 33)
    rows, series, events = [], {}, {arm: [] for arm in ("neural", "symbolic", "model")}
    for condition in conditions:
        for seed in SEEDS:
            start, pulses = schedule(seed)
            first = min(pulses)
            for arm in ("neural", "symbolic"):
                run = load(arm, condition, seed)
                rows.append(dict(arm=arm, condition=condition, seed=seed, score=float(run["score"]),
                                 sensed_D=float(run["sensed"][128:, 15].mean()),
                                 sensed_C=float(run["sensed"][128:, 12].mean()),
                                 efflux_D=float((run["efflux"][128:, 3]/np.maximum(run["before"][128:], 1)).mean()),
                                 **summary(run["before"], run["births"], run["deaths"], run["young_death_commands"], first)))
                series.setdefault((arm, condition), []).append(run["before"].astype(float))
                if condition == "native":
                    events[arm] += recovery(run["before"].astype(float), pulses, lags)
            supply = float(condition.split("x")[1]) if condition.startswith("supply") else 1.
            cut = None if condition == "native" or condition.startswith("supply") else condition
            runs = [simulate(start, pulses, kernels, table, seed=10*seed + k, supply=supply, cut=cut) for k in range(4)]
            parts = [summary(r["before"], r["births"], r["deaths"], r["young_deaths"], first) for r in runs]
            rows.append(dict(arm="model", condition=condition, seed=seed, score=np.nan,
                             sensed_D=float(np.mean([r["sensed"][128:, 3].mean() for r in runs])),
                             sensed_C=float(np.mean([r["sensed"][128:, 2].mean() for r in runs])),
                             efflux_D=float(np.mean([(r["efflux"][128:, 3]/np.maximum(r["before"][128:], 1)).mean() for r in runs])),
                             **{k: float(np.mean([part[k] for part in parts])) for k in parts[0]}))
            series.setdefault(("model", condition), []).append(np.mean([r["before"] for r in runs], axis=0))
            if condition == "native":
                for r in runs:
                    events["model"] += recovery(r["before"].astype(float), pulses, lags)
        print(condition, flush=True)
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/032_worlds.csv", index=False)
    keys = ("census", "births", "deaths", "early_deaths", "overshoot", "young_share", "score", "sensed_D", "sensed_C", "efflux_D")
    data["worlds"] = {f"{arm}/{condition}": {k: group[k].tolist() for k in keys}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}
    data["census"] = {}
    for (arm, condition), runs in series.items():
        if condition in ("native", "hide_D_birth", "hide_C_death", "hold_D_release", "D_release_off"):
            runs = np.asarray(runs)
            spread = stats.t.ppf(.975, len(runs) - 1)*runs.std(axis=0, ddof=1)/np.sqrt(len(runs))
            data["census"][f"{arm}/{condition}"] = dict(mean=runs.mean(axis=0).round(2).tolist(),
                                                        half_width=spread.round(2).tolist())
    data["census"]["start"] = [schedule(seed)[0] for seed in SEEDS]
    data["census"]["first_pulse"] = [min(schedule(seed)[1]) for seed in SEEDS]
    data["recovery"] = dict(lags=lags.tolist())
    for arm, found in events.items():
        found = np.array(found)
        for sign, name in ((1, "added"), (-1, "removed")):
            part = found[found[:, 0] == sign]
            data["recovery"][f"{arm}/{name}"] = dict(events=len(part), size=float(part[:, 1].mean()),
                                                     mean=part[:, 2:].mean(axis=0).tolist(),
                                                     sem=(part[:, 2:].std(axis=0)/np.sqrt(len(part))).tolist())

    for arm in events:
        for name in ("added", "removed"):
            entry = data["recovery"][f"{arm}/{name}"]
            mean = np.array(entry["mean"])
            entry["first_hour"] = float(mean[1] - mean[0])
            entry["half_time"] = float(lags[np.argmax(np.abs(mean) <= abs(mean[0])/2)]) if np.any(np.abs(mean) <= abs(mean[0])/2) else None

    # Level 2: kernels, shares and their check on the replays.
    hours = np.arange(1, 121)
    data["medium"] = dict(
        hours=hours.tolist(), density=TARGET/AREA,
        own={x: np.cumsum(kernels["own"][x])[:120].tolist() for x in LIGANDS},
        sheet={x: (TARGET*np.cumsum(np.exp(-FIELD[x][1]*hours))/AREA).tolist() for x in LIGANDS},
        peak={x: float(kernels["peak"][x]) for x in LIGANDS}, share={x: float(kernels["share"][x]) for x in LIGANDS},
        mean={x: float(kernels["mean"][x]) for x in LIGANDS},
        near={x: dict(zip(map(str, DISTANCES.round(3)), kernels["near"][x].tolist())) for x in LIGANDS},
        slope={x: dict(zip(map(str, DISTANCES.round(3)), kernels["slope"][x].tolist())) for x in LIGANDS},
        check=medium_check(kernels))

    # Level 3 in closed form: the set point of identical residents against the D supply.
    scale = np.round(np.arange(.2, 2.11, .05), 2)
    points = [fixed_point(kernels, table, supply=s) for s in scale]
    data["set_point"] = dict(supply=scale.tolist(), census=[min(float(p[0]), CAP) for p in points],
                             sensed=[p[1].tolist() for p in points], efflux=[p[2].tolist() for p in points],
                             native=dict(zip(("census", "sensed", "efflux"),
                                             [float(fixed_point(kernels, table)[0]), *map(np.ndarray.tolist, fixed_point(kernels, table)[1:])])),
                             loss_doubled=float(fixed_point(kernels, table, loss=2*BASAL)[0]),
                             turnover_unbraked=TARGET/(CLOCK + 1))
    (HERE.parent/"data/032.json").write_text(json.dumps(data, indent=1) + "\n")

    table_ = worlds.groupby(["condition", "arm"])[["census", "births", "deaths", "early_deaths", "overshoot", "young_share", "sensed_D", "sensed_C", "efflux_D", "score"]].mean().round(3)
    print(table_.to_string())
    print("half", {k: round(v, 2) for k, v in dose["half"].items()})
    print("medium", {k: data["medium"][k] for k in ("peak", "share", "mean", "check")})
    print("set point", data["set_point"]["native"], data["set_point"]["loss_doubled"],
          dict(zip(scale.tolist(), np.round(data["set_point"]["census"], 1))))
    print("classes", json.dumps(data["classes"], indent=0))
    for key, value in data["recovery"].items():
        if key != "lags":
            print(key, "first hour", round(value["first_hour"], 1), "half time", value["half_time"])
            print(key, value["events"], round(value["size"], 1), np.round(np.array(value["mean"])[[0, 1, 2, 3, 5, 8, 12, 16, 24, 32]], 1))


if __name__ == "__main__":
    main()
