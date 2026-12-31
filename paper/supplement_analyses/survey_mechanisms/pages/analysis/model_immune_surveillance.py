# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of immune surveillance and the measurements drawn on its page.

Level 1, the sentinel. The symbolic rule (refinements/aligned_immune_surveillance.py) sets effector production
q = 0.085/(1 + h) + 0.35 max(c - 0.5 - 0.4 h, 0) from healthy contact h and target contact c, moves at
0.21 toward a target in contact, patrols on a common heading and down the slopes of the sentinels' own
ligands B and D otherwise, and divides with probability 0.2 max(c - 0.5 - 1.4 h, 0) per hour. Surface
effector K turns over at 0.1 per hour, so K relaxes to 10 q with a time constant of 10 h.

Level 2, contact. Every healthy cell and target receives the dose E = sum over sentinels of
(1 - d/rho) K, with reach rho = 1.1 for a healthy cell and 0.7 for a target, and dies in the hour with
probability sigmoid[20 (E - 0.75)]. Targets take a random step every hour and divide with probability
0.1 per hour, which gives a growth rate g = ln 1.1 = 0.095 per hour.

Level 3, the tissue. (a) Patrol effector K0 = 0.85/(1 + h) = 0.37 sits below the killing dose. The healthy
cells that a moving sentinel kills per hour follow from the hazard accumulated by each cell it passes.
(b) A target is first touched after a time set by the area W that a contact disc sweeps: exp(-n W) for
sentinels placed at random (a gas) and 1 - n W for lanes that never overlap. (c) Without killing a
lineage grows as exp(g t). Random touches cannot stop it because they come at a rate below g. A lineage
found after a delay tau has grown to exp(g tau). (d) In intact tissue the arming threshold 0.5 + 0.4 h is
1.01, above the contact of one target, so a sentinel that finds a lone target arms only after the target
has divided.

Nothing here is fitted to either policy. Run after pages/tools/sim.py has written the replays (see
measure.py): writes pages/data/123.json and pages/data/123_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "123"
SEEDS12, SEEDS24 = range(67201, 67213), range(67201, 67225)
ARMS = ("neural", "symbolic")
CUTS = ("no_pursuit", "no_arming", "no_restraint", "arming_free", "no_division", "no_spacing", "no_slopes", "no_healthy_turn",
        "exchange_heading", "exchange_patrol", "exchange_pursuit", "no_slope_A", "no_slope_B", "no_slope_C",
        "no_slope_AB", "no_slope_BD", "only_slope_B", "only_slope_D", "only_slope_BD")
SPEEDS = (0., .25, .5, .75, 1., 1.5)
EFFECTORS = (.5, .75, 1., 1.25, 1.5, 2., 3.)

# Task configuration and symbolic rule (fixed, not fitted).
SIDE, HEALTHY = 10., 100
REACH = {"healthy": 1.1, "target": .7}      # contact reach: radii 0.5 + 0.5 (or 0.1) + pad 0.1
THETA, STEEP = .75, 20.                     # killing dose and steepness of the death probability
TURNOVER = .1                               # effector decay (1/h)
DRIFT = np.array([.16, -.04])               # common patrol velocity of the rule, (y, x)
PURSUIT = .21
REST, ARM, ARM_AT, ARM_HEALTHY = .085, .35, .5, .4      # effector production of the rule
TARGET_STEP = .25                           # target step: uniform in +-0.25 per axis each hour
DIVIDE = .1                                 # target division probability per hour
SENTINELS = np.arange(10, 17)               # initial sentinel number is uniform on 10..16


def wrap(d):
    return d - SIDE*np.round(d/SIDE)


# Level 2 and 3: reduced model ---------------------------------------------------------------------

def growth_rate():
    """Targets divide with probability 0.1 in every hour. Basal division is applied after the division
    timer has advanced, so the one-hour minimum between divisions never delays it (measured: 0.102 births
    per target-hour when nothing is killed)."""
    return float(np.log(1 + DIVIDE))


def healthy_contact(density=HEALTHY/SIDE**2):
    """Mean sensed healthy contact: density x integral of (1 - r/rho) over the contact disc."""
    return float(np.pi*REACH["healthy"]**2/3*density)


def production(healthy, target):
    return np.clip(REST/(1 + healthy) + ARM*np.maximum(target - ARM_AT - ARM_HEALTHY*healthy, 0.), 0., 1.)


def arming_time(target, healthy, closeness):
    """Hours from the patrol level until the dose on a target at the given closeness (1 - d/0.7) reaches the killing dose."""
    start = REST/TURNOVER/(1 + healthy_contact())
    limit = production(healthy, target)/TURNOVER
    need = THETA/closeness
    return float(np.log((limit - start)/(limit - need))/TURNOVER) if limit > need else float("inf")


def store(level, rate, hours=1.):
    """Exact update of dK/dt = q - 0.1 K with q held for the hour."""
    decay = np.exp(-TURNOVER*hours)
    return level*decay + rate/TURNOVER*(1 - decay)


def sweep_loss(level, speed, density=HEALTHY/SIDE**2, points=241):
    """Healthy cells killed per hour by one sentinel that moves in a straight line with effector `level`.

    A healthy cell at lateral offset y accumulates the hazard of every hour that the sentinel spends within
    reach. It dies with probability 1 - exp(-accumulated hazard), so a cell is counted once.
    """
    rho = REACH["healthy"]
    y = np.linspace(-rho, rho, points)
    x = np.linspace(-rho, rho, points)
    distance = np.hypot(x[None, :], y[:, None])
    hazard = expit(STEEP*(level*np.clip(1 - distance/rho, 0, None) - THETA))*(distance < rho)
    accumulated = np.trapezoid(hazard, x, axis=1)/speed
    return float(density*speed*np.trapezoid(1 - np.exp(-accumulated), y))


def healthy_hazard(level, density, samples=200000, seed=1):
    """Chance per hour that a healthy cell dies when sentinels with effector `level` lie at random.

    The dose is level x sum of (1 - d/1.1) over the sentinels within reach.
    """
    rng = np.random.default_rng(seed)
    rho = REACH["healthy"]
    count = rng.poisson(density*np.pi*rho**2, samples)
    dose = np.zeros(samples)
    for k in range(1, count.max() + 1):
        r = rho*np.sqrt(rng.random(samples))
        dose += np.where(count >= k, 1 - r/rho, 0.)
    level = np.atleast_1d(level)
    return expit(STEEP*(level[:, None]*dose[None, :] - THETA)).mean(axis=1)


def swept_area(speed, hours=72, paths=160, grid=160, seed=0):
    """Area covered by the contact disc of one sentinel around a target, in the sentinel's frame.

    The target takes a uniform random step each hour and the sentinel moves at `speed` on a fixed heading.
    Contact is tested at each hourly decision. Returns paths x (hours + 1) areas on the periodic world.
    """
    rng = np.random.default_rng(seed)
    heading = DRIFT/np.linalg.norm(DRIFT)
    x = (np.arange(grid) + .5)*SIDE/grid
    gy, gx = np.meshgrid(x, x, indexing="ij")
    out = np.zeros((paths, hours + 1))
    for p in range(paths):
        steps = rng.uniform(-TARGET_STEP, TARGET_STEP, (hours, 2)) - speed*heading
        path = np.r_[np.zeros((1, 2)), np.cumsum(steps, axis=0)] + SIDE/2
        covered = np.zeros((grid, grid), bool)
        for k, (py, px) in enumerate(path):
            covered |= wrap(gy - py)**2 + wrap(gx - px)**2 < REACH["target"]**2
            out[p, k] = covered.mean()*SIDE**2
    return out


def untouched(area):
    """Fraction of targets not yet touched, among those free at the start: gas and non-overlapping lanes."""
    gas = np.mean([np.mean((1 - area/SIDE**2)**n, axis=0) for n in SENTINELS], axis=0)
    lanes = np.mean([np.clip(1 - n*area.mean(axis=0)/SIDE**2, 0, None) for n in SENTINELS], axis=0)
    return gas/gas[0], lanes/lanes[0]


def mean_delay(curve):
    """Mean first-contact time from a survival curve sampled hourly, with an exponential tail."""
    tail = 0.
    if curve[-1] > 1e-6:
        rate = np.log(curve[-9]/curve[-1])/8
        tail = curve[-1]/rate
    return float(np.sum((curve[:-1] + curve[1:])/2) + tail)


# Measurements on the replays ----------------------------------------------------------------------

def load(arm, condition, seed):
    with np.load(RAW/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def sites(run, hours, window=16):
    """Fraction of 100 grid sites that a sentinel passes within distance one, per window."""
    grid = np.stack(np.meshgrid(np.arange(10) + .5, np.arange(10) + .5, indexing="ij"), -1).reshape(-1, 2)
    out = []
    for start in range(0, hours - window + 1, window):
        seen = np.zeros(100, bool)
        for t in range(start, start + window):
            pos = run["B_pos"][t][run["B_alive"][t]]
            seen |= (np.linalg.norm(wrap(pos[:, None] - grid[None]), axis=2) < 1).any(axis=0)
        out.append(seen.mean())
    return float(np.mean(out))


def world(run):
    """One row per replay."""
    targets = run["C_alive"].sum(axis=1)
    first = int(np.flatnonzero(targets)[0])
    last = int(np.flatnonzero(targets)[-1])
    alive = run["B_alive"]
    engaged = alive & (run["B_target"] > 0)
    patrol = alive & ~engaged
    patrol[first:] = False                          # before the targets arrive,
    patrol[:24] = False                             # after the effector has built up from zero
    speed = np.linalg.norm(run["B_vel"], axis=2)
    lost = run["A_lost"].sum(axis=1)
    cleared = bool(targets[-1] == 0)
    return dict(score=float(run["score"]), first=first, seeds=int(targets[first]),
                healthy_lost=int(lost.sum()), healthy_lost_before=int(lost[:first].sum()),
                healthy_lost_before_48=int(lost[:48].sum()), healthy_lost_24_48=int(lost[24:48].sum()),
                peak_targets=int(targets.max()), final_targets=int(targets[-1]), cleared=cleared,
                clearance_h=float(last + 1 - first) if cleared else np.nan,
                sentinels_start=int(alive[0].sum()), sentinels_end=int(alive[-1].sum()),
                effector_patrol=float(run["B_K"][patrol].mean()), speed_patrol=float(speed[patrol].mean()),
                healthy_contact=float(run["B_healthy"][patrol].mean()),
                order=float(np.mean([np.linalg.norm((run["B_vel"][t][alive[t]]/np.maximum(
                    speed[t][alive[t]][:, None], 1e-8)).mean(axis=0)) for t in range(first)])),
                sites_16=sites(run, 48))


def lineages(run):
    """Each seeded target: delay to the first sentinel contact of its lineage, and lineage size then."""
    alive = run["C_alive"]
    first = int(np.flatnonzero(alive.any(axis=1))[0])
    rows = []
    for slot in np.flatnonzero(alive[first]):
        clone = run["C_clone"][first, slot]
        record = dict(clone=int(clone), delay=np.nan, size=np.nan, own_delay=np.nan, first_kill=np.nan, end=np.nan)
        for t in range(first, len(alive)):
            members = alive[t] & (run["C_clone"][t] == clone)
            if not members.any():
                record["end"] = t - first
                break
            sentinels = run["B_pos"][t][run["B_alive"][t]]
            near = np.linalg.norm(wrap(run["C_pos"][t][members][:, None] - sentinels[None]), axis=2).min(axis=1)
            if np.isnan(record["delay"]) and (near < REACH["target"]).any():
                record.update(delay=t - first, size=int(members.sum()))
            if np.isnan(record["own_delay"]) and members[slot] and run["C_life"][t, slot] == clone and \
                    np.linalg.norm(wrap(run["C_pos"][t, slot] - sentinels), axis=1).min() < REACH["target"]:
                record["own_delay"] = t - first
            if np.isnan(record["first_kill"]) and (run["C_lost"][t] & members).any():
                record["first_kill"] = t - first
        rows.append(record)
    return rows


def target_steps():
    """Hourly displacements of living targets in the native neural replays (hindered by healthy cells)."""
    steps = []
    for seed in SEEDS24:
        run = load("neural", "native", seed)
        for t in range(255):
            same = run["C_alive"][t] & run["C_alive"][t + 1] & (run["C_life"][t] == run["C_life"][t + 1])
            steps.append(wrap(run["C_pos"][t + 1][same] - run["C_pos"][t][same]))
    return np.concatenate(steps)


def walkers(run, steps, start=16, hours=32, count=400, seed=0):
    """First-contact times of virtual targets on the recorded patrol, before the real targets arrive.

    Walkers start at random sites at hour `start`, once the sentinels have spread out, and take steps drawn
    from the recorded target steps. A walker is touched when a living sentinel is within 0.7 at an hourly
    decision. Returns hours to first contact (hours + 1 if none). Every world receives its targets after
    hour 48, so the window holds no real target.
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, SIDE, (count, 2))
    when = np.full(count, hours + 1)
    for t in range(hours + 1):
        sentinels = run["B_pos"][start + t][run["B_alive"][start + t]]
        near = np.linalg.norm(wrap(pos[:, None] - sentinels[None]), axis=2).min(axis=1) < REACH["target"]
        when = np.where(near & (when > hours), t, when)
        pos = (pos + steps[rng.integers(len(steps), size=count)]) % SIDE
    return when


def survival(when, hours=32):
    """Fraction not yet touched, among walkers free at hour 0."""
    free = when > 0
    return np.array([(when[free] > t).mean() for t in range(hours + 1)])


def engagements(run, before=4, after=24):
    """Effector of single sentinels around the end of a target contact, and the rule's prediction.

    An episode ends at the last hour with target contact, followed by `after` hours without contact,
    division or death. The prediction integrates the rule's production on the inputs that the cell
    recorded, starting from the cell's effector `before` hours earlier.
    """
    alive, contact, level = run["B_alive"], run["B_target"] > 0, run["B_K"]
    rows = []
    for slot in range(alive.shape[1]):
        life = run["B_life"][:, slot]
        for t in np.flatnonzero(contact[:, slot] & alive[:, slot]):
            if t < before or t + after + 1 >= len(alive):
                continue
            span = slice(t - before, t + after + 2)
            if contact[t + 1:t + after + 2, slot].any() or not alive[span, slot].all() or len(set(life[span])) > 1:
                continue
            observed = level[span, slot]
            if np.any(np.diff(observed) < -.4*observed[:-1]):      # a division halves the store
                continue
            predicted = [observed[0]]
            for hour in range(t - before, t + after + 1):
                predicted.append(store(predicted[-1], production(run["B_healthy"][hour, slot], run["B_target"][hour, slot])))
            rows.append(np.r_[observed, predicted])
    return np.array(rows).reshape(-1, 2, before + after + 2)


def dose_deaths(run):
    """Dose on each healthy cell (and target) from the sentinels after they moved, and whether it died."""
    out = {"healthy": [], "target": []}
    for t in range(len(run["A_alive"])):
        sentinels = run["B_pos_next"][t][run["B_alive_next"][t]]
        level = run["B_K_next"][t][run["B_alive_next"][t]]
        for name, pos, alive, lost in (("healthy", run["A_pos"][t], run["A_alive"][t], run["A_lost"][t]),
                                       ("target", run["C_pos"][t], run["C_alive"][t], run["C_lost"][t])):
            if alive.any():
                d = np.linalg.norm(wrap(pos[alive][:, None] - sentinels[None]), axis=2)
                dose = (np.clip(1 - d/REACH[name], 0, None)*level[None]).sum(axis=1)
                out[name].append(np.column_stack([dose, lost[alive]]))
    return {k: np.concatenate(v) for k, v in out.items()}


def nrms(neural, rule):
    """Root-mean-square difference between two mean responses, divided by the range of the neural response."""
    neural, rule = np.asarray(neural, float), np.asarray(rule, float)
    return float(np.sqrt(np.mean((neural - rule)**2))/(neural.max() - neural.min()))


# Response panels of the page and the supporting probes: name -> function of (probe file, arm).
RESPONSES = {
    "C pursuit by target contact": lambda z, arm: z[f"{arm}_by_target"][:, 22],
    "D effector by target contact, healthy contact 0, 1 and 2": lambda z, arm: z[f"{arm}_by_target_healthy"][[0, 2, 4], :, 2],
    "effector by target contact, inputs as recorded": lambda z, arm: z[f"{arm}_by_target"][:, 2],
    "E effector by healthy contact": lambda z, arm: z[f"{arm}_by_healthy"][:, 2],
    "F division by target contact, healthy contact 0 and 1": lambda z, arm: z[f"{arm}_by_target_healthy"][[0, 2], :, 18],
    "division by target contact, inputs as recorded": lambda z, arm: z[f"{arm}_by_target"][:, 18],
    "G velocity across the heading by slope of D": lambda z, arm: z[f"{arm}_by_z_D"][:, 21],
    "H velocity across the heading by slope of B": lambda z, arm: z[f"{arm}_by_z_B"][:, 21],
    "patrol speed by healthy contact": lambda z, arm: np.linalg.norm(z[f"{arm}_by_healthy"][:, 20:22], axis=1),
}


def main():
    data = {}
    g = growth_rate()
    h0 = healthy_contact()
    k0 = REST/TURNOVER/(1 + h0)
    data["model"] = dict(growth_rate=g, doubling_h=float(np.log(2)/g), healthy_contact=h0, patrol_effector=k0,
                         turnover=TURNOVER, half_life_h=float(np.log(2)/TURNOVER), killing_dose=THETA,
                         single_dose_hazard=float(expit(STEEP*(k0 - THETA))),
                         safe_scale=THETA/k0, arming_threshold=ARM_AT + ARM_HEALTHY*h0,
                         arming_pair_h=arming_time(2*(1 - .1/.7), h0, 1 - .1/.7),
                         division_wait_h=1/DIVIDE)

    # Open-loop responses -------------------------------------------------------------------------
    probe = np.load(RAW/"probe.npz")
    data["dose"] = {"target": probe["grid_target"].tolist(), "healthy": probe["grid_healthy"].tolist(),
                    "slope": probe["grid_slope"].tolist(), "angle": probe["grid_angle"].tolist(),
                    "z": probe["grid_z"].tolist(), "slope_sd": {k: float(probe[f"slope_sd_{k}"]) for k in "ABCD"},
                    "n_patrol": int(len(probe["patrol_obs"])), "n_engaged": int(len(probe["engaged_obs"])),
                    "natural_target": np.quantile(probe["natural_target"], [.1, .5, .9]).tolist(),
                    "natural_healthy": np.quantile(probe["natural_healthy"], [.1, .5, .9]).tolist(),
                    "healthy_levels": probe["healthy_levels"].tolist()}
    for arm in ARMS:
        by_target, by_healthy = probe[f"{arm}_by_target"], probe[f"{arm}_by_healthy"]
        data["dose"].update({
            f"{arm}_pursuit_by_target": by_target[:, 22].tolist(),
            f"{arm}_effector_by_target": by_target[:, 2].tolist(),
            f"{arm}_division_by_target": by_target[:, 18].tolist(),
            f"{arm}_effector_by_healthy": by_healthy[:, 2].tolist(),
            f"{arm}_speed_by_healthy": np.linalg.norm(by_healthy[:, 20:22], axis=1).tolist(),
            f"{arm}_vx_by_slope_x": probe[f"{arm}_by_slope_x"][:, 21].tolist(),
            **{f"{arm}_vx_by_z_{k}": probe[f"{arm}_by_z_{k}"][:, 21].tolist() for k in "ABCD"},
            **{f"{arm}_vy_by_zy_{k}": probe[f"{arm}_by_zy_{k}"][:, 20].tolist() for k in "ABCD"},
            **{f"{arm}_vx_by_z_{k}_{level}": probe[f"{arm}_by_z_{k}_{level}"][:, 21].tolist()
               for k in "BD" for level in ("half", "double")},
            f"{arm}_effector_by_target_healthy": probe[f"{arm}_by_target_healthy"][:, :, 2].tolist(),
            f"{arm}_division_by_target_healthy": probe[f"{arm}_by_target_healthy"][:, :, 18].tolist(),
            f"{arm}_vy_by_slope_y": probe[f"{arm}_by_slope_y"][:, 20].tolist(),
            f"{arm}_vx_by_healthy_angle": probe[f"{arm}_by_healthy_angle"][:, 21].tolist(),
            f"{arm}_vy_by_healthy_angle": probe[f"{arm}_by_healthy_angle"][:, 20].tolist(),
            f"{arm}_engaged_pursuit": float(probe[f"{arm}_engaged_along"].mean()),
            f"{arm}_patrol_velocity": probe[f"{arm}_natural_patrol"][:, 20:22].mean(axis=0).tolist(),
            f"{arm}_patrol_secretion": (probe[f"{arm}_natural_patrol"][:, 6:10].mean(axis=0)).tolist()})

    # Response alignment --------------------------------------------------------------------------
    data["alignment"] = {name: nrms(f(probe, "neural"), f(probe, "symbolic")) for name, f in RESPONSES.items()}
    # Slopes of the neural responses to the ligand slopes, per unit slope (least squares over the probed range).
    z = probe["grid_z"]
    probes = (("across", "{arm}_by_z_{k}", 21), ("along", "{arm}_by_zy_{k}", 20),
              ("across_half", "{arm}_by_z_{k}_half", 21), ("across_double", "{arm}_by_z_{k}_double", 21))
    gain = lambda arm, k, key, col: float(np.polyfit(z*float(probe[f"slope_sd_{k}"]), probe[key.format(arm=arm, k=k)][:, col], 1)[0])
    data["dose"]["gain"] = {f"{arm}_{k}_{name}": gain(arm, k, key, col) for arm in ARMS for k in "ABCD" for name, key, col in probes}

    # World-level outcomes of every replay ---------------------------------------------------------
    conditions = [("native", SEEDS24), *((c, SEEDS12) for c in CUTS),
                  *((f"patrol_x{s:g}", SEEDS24) for s in SPEEDS if s != 1.),
                  *((f"effector_x{s:g}", SEEDS12) for s in EFFECTORS if s != 1.)]
    rows, found = [], []
    for arm in ARMS:
        for condition, seeds in conditions:
            for seed in seeds:
                run = load(arm, condition, seed)
                rows.append(dict(arm=arm, condition=condition, seed=seed, **world(run)))
                if condition in ("native", "arming_free") or condition.startswith("patrol_x"):
                    found += [dict(arm=arm, condition=condition, seed=seed, **r) for r in lineages(run)]
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/123_worlds.csv", index=False)
    found = pd.DataFrame(found)
    found.to_csv(HERE.parent/"data/123_lineages.csv", index=False)
    keys = ["score", "healthy_lost", "healthy_lost_before_48", "healthy_lost_24_48", "peak_targets", "final_targets", "cleared", "clearance_h",
            "sentinels_start", "sentinels_end", "effector_patrol", "speed_patrol", "healthy_contact", "order", "sites_16"]
    data["worlds"] = {f"{arm}/{condition}": {k: [None if pd.isna(v) else float(v) for v in group[k]] for k in keys}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # First contact to first kill, for lineages of one cell and of more when found ---------------------
    data["kill_delay"] = {}
    for arm in ARMS:
        table = found[(found.arm == arm) & (found.condition == "native")]
        wait = table.first_kill - table.delay
        lone = table["size"] == 1
        data["kill_delay"][arm] = dict(lone=float(wait[lone].mean()), lone_n=int(lone.sum()), group=float(wait[~lone].mean()),
                                       group_n=int((~lone & wait.notna()).sum()), all=float(wait.mean()), median=float(wait.median()))
        # The same wait in the 12 worlds of the cut that hides healthy contact from the response to a target.
        both = found[(found.arm == arm) & found.condition.isin(["native", "arming_free"]) & found.seed.isin(SEEDS12)]
        by_world = (both.first_kill - both.delay).groupby([both.condition, both.seed]).mean().unstack(0)
        data["kill_delay"][arm].update(intact_12=by_world["native"].tolist(), arming_free_12=by_world["arming_free"].tolist())

    # Without arming: effector of sentinels in target contact, from 40 h after the targets arrive ------
    data["no_arming"] = {}
    for arm in ARMS:
        levels, rates = [], []
        for seed in SEEDS12:
            run = load(arm, "no_arming", seed)
            late = np.zeros_like(run["B_alive"])
            late[int(np.flatnonzero(run["C_alive"].any(axis=1))[0]) + 40:] = True
            engaged = run["B_alive"] & (run["B_target"] > 0) & late
            levels.append(run["B_K"][engaged])
            rates.append(run["B_q"][engaged])
        data["no_arming"][arm] = dict(effector=float(np.concatenate(levels).mean()),
                                      production=float(np.concatenate(rates).mean()))

    # Kill rule: death against dose, native replays --------------------------------------------------
    edges = np.array([0, .45, .55, .65, .7, .75, .8, .85, .95, 1.1, 1.5, 4.])
    data["kill"] = {"dose": np.linspace(.3, 1.3, 101).tolist(),
                    "rule": expit(STEEP*(np.linspace(.3, 1.3, 101) - THETA)).tolist()}
    for arm in ARMS:
        pooled = {"healthy": [], "target": []}
        for seed in SEEDS24:
            for name, table in dose_deaths(load(arm, "native", seed)).items():
                pooled[name].append(table)
        for name, tables in pooled.items():
            table = np.concatenate(tables)
            which = np.digitize(table[:, 0], edges)
            data["kill"][f"{arm}_{name}"] = [dict(dose=float(table[which == i, 0].mean()), died=float(table[which == i, 1].mean()),
                                                  n=int((which == i).sum())) for i in range(1, len(edges)) if (which == i).sum() >= 5]
            data["kill"][f"{arm}_{name}_lost"] = float(table[:, 1].sum())
            data["kill"][f"{arm}_{name}_expected"] = float(expit(STEEP*(table[:, 0] - THETA)).sum())

    # Effector around the end of a contact ------------------------------------------------------------
    data["effector"] = {"hours": list(range(-4, 26))}
    for arm in ARMS:
        episodes = np.concatenate([e for seed in SEEDS24 if len(e := engagements(load(arm, "native", seed)))])
        data["effector"][f"{arm}_observed"] = episodes[:, 0].mean(axis=0).tolist()
        data["effector"][f"{arm}_rule"] = episodes[:, 1].mean(axis=0).tolist()
        data["effector"][f"{arm}_n"] = int(len(episodes))
        excess = episodes[:, 0, 5:] - episodes[:, 0, -1:]          # relative to the level 24 h later
        tail = episodes[:, 0, 5:].mean(axis=0)
        base = tail[-4:].mean()
        fit = np.polyfit(np.arange(0, 12), np.log(np.clip(tail[:12] - base, 1e-6, None)), 1)
        data["effector"][f"{arm}_decay_rate"] = float(-fit[0])
        data["effector"][f"{arm}_peak"] = float(tail[0])
        data["effector"][f"{arm}_base"] = float(base)
    start = data["effector"]["neural_peak"] - data["effector"]["neural_base"]
    data["effector"]["model_excess"] = np.exp(-TURNOVER*np.arange(0, 25)).tolist()

    # Collateral loss against effector level ----------------------------------------------------------
    scale = np.linspace(.4, 3.2, 57)
    density = SENTINELS.mean()/SIDE**2
    speed = float(np.linalg.norm(DRIFT))
    data["collateral"] = dict(scale=scale.tolist(), hours=24, measured=list(EFFECTORS),
                              model_sweep=[SENTINELS.mean()*24*sweep_loss(s*k0, speed) for s in scale],
                              model_gas=(HEALTHY*24*healthy_hazard(scale*k0, density)).tolist(),
                              model_native=float(SENTINELS.mean()*24*sweep_loss(k0, speed)))

    # Search: first contact --------------------------------------------------------------------------
    steps = target_steps()
    data["search"] = dict(hours=list(range(33)), target_step_rms=float(np.sqrt((steps**2).mean())),
                          target_step_rule=TARGET_STEP/np.sqrt(3), speeds=list(SPEEDS), start=16)
    speed_grid = np.array([0., .125, .25, .375, .5, .625, .75, .875, 1., 1.25, 1.5])
    rule_speed = float(np.linalg.norm(DRIFT))
    capacity = 256.
    model = {"speed": speed_grid.tolist(), "gas_16": [], "lanes_16": [], "sweep_rate": [], "gas_size": [], "lanes_size": [],
             "gas_rate": []}
    for s in speed_grid:
        area = swept_area(rule_speed*s, hours=160, paths=120)
        gas, lanes = untouched(area)
        model["gas_16"].append(float(gas[16]))
        model["lanes_16"].append(float(lanes[16]))
        model["sweep_rate"].append(float((area.mean(axis=0)[48] - area.mean(axis=0)[8])/40))
        model["gas_rate"].append(float(np.log(gas[8]/gas[40])/32))
        # Mean size of a lineage that grows as exp(g t) until its first contact (capped by the target slots).
        size = np.minimum(np.exp(g*np.arange(len(gas))), capacity)
        for name, curve in (("gas", gas), ("lanes", lanes)):
            found_at = -np.diff(curve)
            model[f"{name}_size"].append(float(np.sum(found_at*size[1:]) + curve[-1]*capacity))
        if s == 1.:
            data["search"].update(model_gas=gas[:33].tolist(), model_lanes=lanes[:33].tolist(),
                                  area=area.mean(axis=0)[:33].tolist())
    data["search"]["model"] = model
    for arm in ARMS:
        for condition in ["native", "no_spacing", "no_slopes", "exchange_patrol", *(c for c in CUTS if "slope_" in c),
                          *(f"patrol_x{s:g}" for s in SPEEDS if s != 1.)]:
            seeds = SEEDS24 if condition == "native" or condition.startswith("patrol") else SEEDS12
            times = [walkers(load(arm, condition, seed), steps, seed=seed) for seed in seeds]
            when = np.concatenate(times)
            free = when > 0
            data["search"][f"{arm}/{condition}"] = dict(
                untouched=survival(when).tolist(), in_contact_at_start=float((~free).mean()),
                rate=float((when[free] <= 32).sum()/np.minimum(when[free], 32).sum()),
                untouched_16=[float((w[w > 0] > 16).mean()) for w in times])
        table = found[(found.arm == arm)]
        data["search"][f"{arm}_seeds"] = {
            condition: dict(n=int(len(group)), delay_mean=float(group["delay"].mean()), own_delay_mean=float(group["own_delay"].mean()),
                            size_mean=float(group["size"].mean()), size_median=float(group["size"].median()),
                            size_by_world=group.groupby("seed")["size"].mean().tolist(),
                            contact_to_kill_median=float((group["first_kill"] - group["delay"]).median()))
            for condition, group in table.groupby("condition")}

    # Growth against clearance -------------------------------------------------------------------------
    hours = np.arange(0, 121)
    data["race"] = dict(hours=hours.tolist(), growth_rate=g)
    for arm in ARMS:
        for condition in ("native", "no_pursuit", "no_arming"):
            seeds = SEEDS24 if condition == "native" else SEEDS12
            curves = []
            for seed in seeds:
                run = load(arm, condition, seed)
                targets = run["C_alive"].sum(axis=1)
                first = int(np.flatnonzero(targets)[0])
                curves.append(np.r_[targets[first:], np.full(max(0, first + 121 - len(targets)), np.nan)][:121])
            stack = np.array(curves, float)
            data["race"][f"{arm}/{condition}"] = dict(mean=np.nanmean(stack, axis=0).tolist(),
                                                     median=np.nanmedian(stack, axis=0).tolist(), worlds=len(stack))
            if condition != "native":
                rates = []
                for c in curves:
                    span = np.flatnonzero((np.asarray(c) >= 8) & (np.asarray(c) <= 128))
                    if len(span) > 5:
                        rates.append(float(np.polyfit(span, np.log(np.asarray(c)[span]), 1)[0]))
                data["race"][f"{arm}/{condition}_rate"] = rates
    seeds_mean = float(worlds[(worlds.arm == "neural") & (worlds.condition == "native")].seeds.mean())
    data["race"]["seeds_mean"] = seeds_mean
    data["race"]["model"] = np.minimum(seeds_mean*np.exp(g*hours), 256).tolist()
    touch = data["search"]["model"]["gas_rate"][data["search"]["model"]["speed"].index(1.)]
    data["race"]["touch_rate_gas"] = touch
    data["race"]["model_touch_kills"] = np.minimum(seeds_mean*np.exp((g - touch)*hours), 256).tolist()

    (HERE.parent/"data/123.json").write_text(json.dumps(data, indent=1) + "\n")

    pd.set_option("display.width", 250)
    print("model", data["model"])
    print("alignment", json.dumps(data["alignment"], indent=1))
    print("gain", {k: round(v, 3) for k, v in data["dose"]["gain"].items()})
    print("kill delay", data["kill_delay"])
    print(worlds.groupby(["arm", "condition"])[["score", "healthy_lost", "healthy_lost_24_48", "peak_targets",
                                                "final_targets", "cleared", "clearance_h", "sentinels_end",
                                                "effector_patrol", "speed_patrol", "sites_16"]].mean().round(3).to_string())
    for arm in ARMS:
        print(arm, "effector decay", data["effector"][f"{arm}_decay_rate"], data["effector"][f"{arm}_peak"],
              data["effector"][f"{arm}_base"], data["effector"][f"{arm}_n"])
        print(arm, "kill", {k: data["kill"][f"{arm}_{k}"] for k in ("healthy_lost", "healthy_expected", "target_lost", "target_expected")})
        for key, value in data["search"].items():
            if key.startswith(arm + "/"):
                print(key, "rate", round(value["rate"], 4), "S(16)", round(value["untouched"][16], 3),
                      "by world", round(float(np.mean(value["untouched_16"])), 3), "start contact", round(value["in_contact_at_start"], 3))
        for condition, group in found[found.arm == arm].groupby("condition"):
            print(arm, condition, "seed delay", group.own_delay.mean().round(1), "lineage delay", group.delay.mean().round(1),
                  "never", int(group.delay.isna().sum()), "size at contact median", group["size"].median(),
                  "mean", group["size"].mean().round(1), "contact to first kill", (group.first_kill - group.delay).median())
        for condition in ("no_pursuit", "no_arming"):
            print(arm, condition, "growth", np.round(np.mean(data["race"][f"{arm}/{condition}_rate"]), 4))
    print("search model", {k: np.round(v, 3) for k, v in data["search"]["model"].items()})
    print("gas S(16)", data["search"]["model_gas"][16], "lanes S(16)", data["search"]["model_lanes"][16])
    print("collateral sweep", dict(zip(np.round(scale[::4], 2), np.round(data["collateral"]["model_sweep"][::4], 2))))
    print("collateral gas", dict(zip(np.round(scale[::4], 2), np.round(data["collateral"]["model_gas"][::4], 2))))


if __name__ == "__main__":
    main()
