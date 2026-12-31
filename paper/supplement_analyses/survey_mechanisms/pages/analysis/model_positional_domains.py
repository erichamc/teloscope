# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Reduced model of the positional domains and the measurements drawn on their page.

Level 1, the cell (refinements/aligned_positional_domains.py). Each hour a cell runs one of three programs, A, B or C.
The cue picks the program while the medium is empty (summed A, B and C below 0.2), which is the first
hour. Afterwards the largest of the sensed A, B and C levels picks it. B may win only where the axial C
slope exceeds 0.025, and a cell that would run C runs A for the hour with probability
(1/6) a / (a + 0.1 c + 4 |slope|). A cell takes up the two ligands that are not its program at rate
0.65. It makes A or B only as its program, toward a set level of 1.12, and releases all of it. Every
cell makes and releases C: toward the set level as its program, and at a fixed 0.2 per hour otherwise.

Level 2, the medium. Along the patterning axis the three ligands diffuse and decay as in the simulator
(same grid spacing, exact hourly transport). Cells are a uniform density of 7.46 per unit area between
the tissue edges. Stores follow the simulator's exact hourly update. A cell that takes up a ligand
clears the grid cells under it, an area kappa(e) per hour, so cells of the other programs remove the
fraction rho kappa of a ligand each hour. That gives each ligand a reach of sqrt(D / (mu + mu_u)) in
the neighboring band. Uptake acts on the grid cells that have just received the cell's own deposit, so
a cell that takes C up also removes the fraction sigma(e) = <min(1, e sum w^2 / h^2)> of the C it
released in that hour. At the native rate sigma is 1: the C of a cell outside the C band never reaches
the medium, and it is uptake alone that confines C to its band.

Level 3, the tissue. The one-dimensional model is iterated from the empty medium. It gives the band
boundaries written by the cue in the first hour, their persistence, the profile of each ligand within
and between bands, the loss of pattern and the spread of C as uptake is weakened, and the sequence of
collapse when the C slope is hidden. Recruitment enters as its mean rate, which makes the model deterministic, or is
drawn once per grid column and hour (seeded runs). Only the drawn form lets A advance into the C band.

Nothing here is fitted to the trained policy. Run after pages/tools/sim.py has written the replays (see
measure.py): writes pages/data/020.json and pages/data/020_worlds.csv.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import REPLAYS
RAW = REPLAYS / "020"
SEEDS = range(67201, 67213)
SIDE, GRID = 10., 64
H = SIDE/GRID
VOXEL = H*H
X = (np.arange(GRID) + .5)*H
SPACING = 2*.196723                                  # cells touch on a hexagonal lattice
DENSITY = 2/(np.sqrt(3)*SPACING**2)                   # 7.46 cells per unit area
EDGES = (4 - 1.88, 4 + 1.88)                          # outermost cell centers plus half a row
FIELD = {"A": (.02, .2), "B": (.02, .02), "C": (.2, .2)}      # diffusion (length^2/h), decay (1/h)
GAIN = np.array([.22, .22, .48])
SET, UPTAKE, SLOPE_MIN = 1.12, .65, .025
C_BASAL, EMPTY = .2, .2                               # C synthesis outside program C (1/h), summed level below which the cue is read
THRESHOLDS = (2/3, 8/15)
CUE_HOURS, HOURS = 64, 256
THIRDS = (2 + 4/3, 2 + 8/3)                           # target boundaries of the task


def cleared_area(rate, samples=20000):
    """Area a cell clears per hour at uptake rate e: sum over its four grid cells of min(e w, voxel)."""
    f = np.random.default_rng(7).random((samples, 2))
    w = np.stack([(1 - f[:, 0])*(1 - f[:, 1]), (1 - f[:, 0])*f[:, 1], f[:, 0]*(1 - f[:, 1]), f[:, 0]*f[:, 1]], axis=1)
    return float(np.minimum(rate*w, VOXEL).sum(axis=1).mean())


def self_removed(rate, samples=20000):
    """Fraction of its own hourly deposit that a cell removes at uptake rate e: min(1, e sum w^2 / voxel)."""
    f = np.random.default_rng(7).random((samples, 2))
    w = np.stack([(1 - f[:, 0])*(1 - f[:, 1]), (1 - f[:, 0])*f[:, 1], f[:, 0]*(1 - f[:, 1]), f[:, 0]*f[:, 1]], axis=1)
    return float(np.minimum(rate*(w**2).sum(axis=1)/VOXEL, 1.).mean())


def reach(ligand, uptake=1.):
    """Decay length of a ligand in a band whose cells take it up: sqrt(D / (mu + mu_u))."""
    diffusion, decay = FIELD[ligand]
    removed = min(DENSITY*cleared_area(UPTAKE*uptake), .999)
    return float(np.sqrt(diffusion/(decay - np.log(1 - removed))))


def plateau(ligand):
    """Level deep inside a wide band: the fixed point of set-point synthesis against decay."""
    gain = DENSITY*GAIN["ABC".index(ligand)]/np.expm1(FIELD[ligand][1])
    return float(SET*gain/(1 + gain))


def lattice_removed(hour=200, uptake=UPTAKE):
    """Fraction of C that the cells left of the C band remove in one hour on the simulated lattice.

    Replays the simulator's uptake rule (demand e c w per grid cell, capped by its content) on the
    recorded symbolic world 67201, and averages over the central strip between positions 3.5 and 4.5.
    """
    with np.load(RAW/"symbolic-native-67201.npz") as world:
        positions, field = world["pos"][hour], world["field_C"][hour - 1]
    g = positions/H - .5
    low = np.floor(g).astype(int)
    f = g - low
    marks = [((low[:, 0] + dy) % GRID, (low[:, 1] + dx) % GRID,
              (f[:, 0] if dy else 1 - f[:, 0])*(f[:, 1] if dx else 1 - f[:, 1])) for dy in (0, 1) for dx in (0, 1)]
    sensed = sum(w*field[iy, ix] for iy, ix, w in marks)
    taking = positions[:, 1] < THIRDS[1]
    demand = np.zeros((GRID, GRID))
    for iy, ix, w in marks:
        np.add.at(demand, (iy[taking], ix[taking]), uptake*sensed[taking]*w[taking])
    taken = np.minimum(demand, field*VOXEL)
    rows, columns = slice(26, 38), (X > 3.5) & (X < 4.5)
    return float(taken[rows][:, columns].sum()/(field[rows][:, columns]*VOXEL).sum())


def simulate(hours=HOURS, *, shift=0., uptake=1., mask=False, block_A=False, seed=None):
    """Iterate the one-dimensional mean-field tissue. Returns profiles (hours, 3, GRID) and programs.

    shift is added to the sensed cue. uptake scales the uptake rate after withdrawal. mask hides the C
    slope after withdrawal. block_A stops A release between the target boundaries after withdrawal.
    With a seed, recruitment is drawn once per grid column and hour instead of entering as its mean.
    The cue is read only where the summed level is below EMPTY, which holds at the first hour.
    """
    rng = None if seed is None else np.random.default_rng(seed)
    theta = np.pi*np.arange(GRID)*2/GRID
    factor = np.stack([np.exp(-(FIELD[c][0]/VOXEL*(2 - 2*np.cos(theta)) + FIELD[c][1])) for c in "ABC"])
    rho = np.where((X > EDGES[0]) & (X < EDGES[1]), DENSITY, 0.)
    cue = 1 - X/SIDE
    middle = (X > THIRDS[0]) & (X < THIRDS[1])
    field = np.zeros((3, GRID))
    store = np.zeros((3, GRID))
    phi1 = 1 - np.exp(-1.)
    fields, programs = [], []
    for hour in range(hours):
        on = hour < CUE_HOURS
        a, b, c = field
        slope = (np.roll(c, -1) - np.roll(c, 1))/(2*H)
        read = np.zeros(GRID) if mask and not on else slope
        allowed = np.stack([a, np.where(read > SLOPE_MIN, b, -1.), c])
        choice = np.argmax(allowed, axis=0)
        program = np.eye(3)[choice].T
        recruit = np.where(choice == 2, a/np.maximum(a + .1*c + 4*np.abs(read), 1e-8)/6, 0.)
        if rng is not None:
            recruit = (rng.random(GRID) < recruit).astype(float)
        program[0] += recruit
        program[2] -= recruit
        sensed = cue + shift
        cued = np.eye(3)[np.where(sensed > THRESHOLDS[0], 0, np.where(sensed > THRESHOLDS[1], 1, 2))].T
        program = np.where(on & (field.sum(axis=0) < EMPTY), cued, program)
        toward = np.clip(GAIN[:, None]*(SET - field), 0., 1.)
        # A and B are made by their program only. C is made by every cell, at C_BASAL outside program C.
        synthesis = np.stack([program[0]*toward[0], program[1]*toward[1], program[2]*toward[2] + (1 - program[2])*C_BASAL])
        release = np.stack([program[0], program[1], np.ones(GRID)])
        if block_A and not on:
            release[0] = np.where(middle, 0., release[0])
        # A store loses at rate 1 either way (release, or decay while its program is off).
        released = release*(store*phi1 + synthesis*(1 - phi1))
        store = store*np.exp(-1.) + synthesis*phi1
        scale = 1. if on else uptake
        removed = np.minimum(rho*cleared_area(UPTAKE*scale), 1.) if scale > 0 else 0.
        own = self_removed(UPTAKE*scale) if scale > 0 else 0.
        # Cells that take a ligand up remove the fraction `own` of what they released in the hour.
        kept = released*(1 - (1 - program)*own)
        field = (field + rho*kept)*(1 - removed*(1 - program))
        field = np.maximum(np.fft.ifft(np.fft.fft(field, axis=1)*factor, axis=1).real, 0.)
        fields.append(field.copy())
        programs.append(program.copy())
    return np.array(fields), np.array(programs)


def crossing(first, second, low=1.5, high=6.5):
    """Position between low and high where profile `first` falls below `second`."""
    d = np.asarray(first) - np.asarray(second)
    for i in np.where((X > low) & (X < high))[0][:-1]:
        if d[i] > 0 >= d[i + 1]:
            return float(X[i] + H*d[i]/(d[i] - d[i + 1]))
    return np.nan


def boundaries(profile):
    """A to B and B to C boundaries of a (3, GRID) profile: where the leading ligand changes."""
    a, b, c = profile
    return crossing(a, np.maximum(b, c)), crossing(np.maximum(a, b), c)


def correct(profile):
    """Fraction of each target third where its ligand is at least 0.5 and above the two others."""
    out = []
    inside = (X > EDGES[0]) & (X < EDGES[1])
    zone = np.clip(np.floor((X - 2)*.75).astype(int), 0, 2)
    for k in range(3):
        others = np.delete(profile, k, axis=0).max(axis=0)
        good = (profile[k] >= .5) & (profile[k] > others)
        out.append(float(good[inside & (zone == k)].mean()))
    return out


def tissue_correct(profile):
    """Fraction of the tissue length where the target ligand is at least 0.5 and above the two others."""
    inside = (X > EDGES[0]) & (X < EDGES[1])
    zone = np.clip(np.floor((X - 2)*.75).astype(int), 0, 2)
    wanted = profile[zone, np.arange(GRID)]
    others = np.where(np.arange(3)[:, None] == zone[None], -np.inf, profile).max(axis=0)
    return float(((wanted >= .5) & (wanted > others))[inside].mean())


def front(profile):
    """Right end of the A domain: where A falls below C. The right tissue edge once A leads everywhere."""
    position = crossing(profile[0], profile[2], 2.5, EDGES[1])
    if np.isnan(position):
        return EDGES[1] if profile[0][np.argmin(abs(X - 5.5))] > profile[2][np.argmin(abs(X - 5.5))] else np.nan
    return position


def half_hour(right):
    """First hour after withdrawal at which the right band is less than half correct. NaN if it never is."""
    below = np.asarray(right) < .5
    return float(64 + np.argmax(below)) if below.any() else np.nan


def speed(fronts, start=80, stop=160):
    """Mean advance of a front per hour between two hours."""
    return float((fronts[stop] - fronts[start])/(stop - start))


def decay_length(profile, start, stop):
    """Length over which a profile falls e-fold, from a line fitted to its logarithm between two positions."""
    low, high = sorted((start, stop))
    keep = (X > low) & (X < high) & (profile > 1e-4)
    slope = np.polyfit(X[keep], np.log(profile[keep]), 1)[0]
    return float(1/abs(slope))


def load(arm, condition, seed, light=True, raw=RAW):
    with np.load(raw/("light" if light else "")/f"{arm}-{condition}-{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def world_row(run):
    """The measurements of one replayed world that the page and the alignment table use."""
    early, late = run["strip"][56:64].mean(axis=0), run["strip"][224:256].mean(axis=0)
    x = run["pos"][128:, :, 1]
    zone = np.clip(np.floor((x - 2)*.75).astype(int), 0, 2)
    below = run["regions"][64:, 2] < .5
    bands = list(enumerate(("left", "middle", "right")))
    return dict(
        score=float(run["score"]), correct=float(run["correct"][128:].mean()),
        **{f"{name}_correct": float(run["regions"][128:, k].mean()) for k, name in bands},
        ab_cue=boundaries(early)[0], bc_cue=boundaries(early)[1],
        ab_late=boundaries(late)[0], bc_late=boundaries(late)[1],
        right_half_hour=float(64 + np.argmax(below)) if below.any() else np.nan,
        **{f"release_{c}_{name}": float(run["efflux"][128:, :, j][zone == k].mean())
           for j, c in enumerate("ABC") for k, name in bands},
        **{f"level_C_{name}": float(run["concentrations"][128:, k, 2].mean()) for k, name in bands})


SHIFTS = (-.08, -.04, 0., .04, .08)
SCALES = (0., .01, .03, .1, .2, .3, .5, 1.)
CONDITIONS = ["native", *(f"cue_shift_{s:g}" for s in SHIFTS if s), "cue_first_0.08", "cue_later_0.08",
              "cue_first_-0.08", "cue_later_-0.08", "cue_off_1", *(f"uptake_x{s:g}" for s in SCALES if s != 1),
              "late_A", "late_B", "late_C", "mask_all", "mask_middle", "mask_right", "mask_block_A"]
ACTION = {"release_A": 10, "release_B": 11, "release_C": 12, "uptake_A": 13, "uptake_B": 14, "uptake_C": 15,
          "steady_A": 16, "steady_B": 17, "steady_C": 18}       # steady: release per cell-hour that the rates sustain
# Windows for the reach of each ligand into the band beside its own (positions along the axis).
WINDOWS = {"A": (3.55, 4.0), "B": (4.85, 5.3), "C": (4.45, 3.65)}


def main():
    data = {"x": X.tolist(), "edges": EDGES, "thirds": THIRDS, "density": DENSITY,
            "cleared_area": cleared_area(UPTAKE), "removed": DENSITY*cleared_area(UPTAKE),
            "lattice_removed": lattice_removed()}

    # Open-loop responses -------------------------------------------------------------------------
    probe = np.load(RAW/"probe.npz")
    dose = {"cue": probe["grid_cue"], "level": probe["grid_level"], "slope": probe["grid_slope"],
            "relay_slope": probe["grid_relay_slope"], "relay_states": probe["relay_states"],
            "middle_slope_range": probe["natural_middle_slope"], "gate_level": probe["gate_level"],
            "neural_gate": probe["neural_gate"], "symbolic_gate": probe["symbolic_gate"]}
    for arm in ("neural", "symbolic"):
        for name, key in (("start", "by_cue_start"), ("early", "by_cue_early"), ("held", "by_cue_held"),
                          ("A_own", "A_by_own"), ("B_own", "B_by_own"), ("C_own", "C_by_own"),
                          ("middle_slope", "middle_by_slope"), ("relay_slope", "relay_by_slope")):
            for action, column in ACTION.items():
                dose[f"{arm}_{name}_{action}"] = probe[f"{arm}_{key}"][:, column]
    data["dose"] = {k: np.asarray(v).round(4).tolist() for k, v in dose.items()}

    # Closed-loop worlds --------------------------------------------------------------------------
    rows, series, strips = [], {}, {}
    for arm in ("neural", "symbolic"):
        for condition in CONDITIONS:
            runs = [load(arm, condition, seed) for seed in SEEDS]
            for seed, run in zip(SEEDS, runs):
                rows.append(dict(arm=arm, condition=condition, seed=seed, **world_row(run)))
            series[f"{arm}/{condition}"] = np.mean([run["regions"] for run in runs], axis=0)
            strips[f"{arm}/{condition}"] = np.array([run["strip"] for run in runs])
    worlds = pd.DataFrame(rows)
    worlds.to_csv(HERE.parent/"data/020_worlds.csv", index=False)
    columns = [c for c in worlds.columns if c not in ("arm", "condition", "seed")]
    data["worlds"] = {f"{arm}/{condition}": {k: [None if np.isnan(v) else round(float(v), 4) for v in group[k]] for k in columns}
                      for (arm, condition), group in worlds.groupby(["arm", "condition"])}

    # Profiles across the axis, 160 h after withdrawal ---------------------------------------------
    model_fields, _ = simulate()
    profile = {"model": model_fields[224:256].mean(axis=0)}
    for arm in ("neural", "symbolic"):
        profile[arm] = strips[f"{arm}/native"][:, 224:256].mean(axis=(0, 1))
    data["profile"] = {k: v.round(4).tolist() for k, v in profile.items()}
    data["plateau"] = {"formula": {c: plateau(c) for c in "ABC"},
                       **{arm: {c: float(profile[arm][k].max()) for k, c in enumerate("ABC")} for arm in profile}}
    data["reach"] = {"formula": {c: reach(c) for c in "ABC"},
                     **{arm: {c: decay_length(profile[arm]["ABC".index(c)], *WINDOWS[c]) for c in "ABC"} for arm in profile}}
    data["boundary"] = {"model_cue": boundaries(model_fields[56:64].mean(axis=0)), "model_late": boundaries(profile["model"])}

    # Boundaries against a cue offset --------------------------------------------------------------
    offsets = np.linspace(-.1, .1, 21)
    shifted = [boundaries(simulate(shift=d)[0][224:256].mean(axis=0)) for d in offsets]
    data["shift"] = {"offset": offsets.round(3).tolist(), "model_ab": [b[0] for b in shifted], "model_bc": [b[1] for b in shifted],
                     "threshold_ab": (SIDE*(1 - THRESHOLDS[0] + offsets)).tolist(),
                     "threshold_bc": (SIDE*(1 - THRESHOLDS[1] + offsets)).tolist()}

    # Pattern against uptake strength ---------------------------------------------------------------
    scan = np.array([0., .003, .006, .01, .02, .03, .06, .1, .2, .3, .5, 1.])
    data["uptake"] = {"scale": scan.tolist(), "sim_scale": list(SCALES),
                      "model_correct": [float(np.mean([tissue_correct(f) for f in simulate(uptake=u)[0][128:]])) for u in scan],
                      "model_reach_C": [reach("C", u) if u else float(np.sqrt(FIELD["C"][0]/FIELD["C"][1])) for u in scan]}

    # Collapse after the C slope is hidden ----------------------------------------------------------
    hours = np.arange(HOURS)
    masked = [simulate(mask=True, seed=k)[0] for k in range(24)]
    mean_field = simulate(mask=True)[0]
    collapse = {"hours": hours.tolist(),
                "model_middle": np.mean([[correct(f[t])[1] for t in hours] for f in masked], axis=0),
                "model_right": np.mean([[correct(f[t])[2] for t in hours] for f in masked], axis=0),
                "model_front": np.nanmedian([[front(f[t]) for t in hours] for f in masked], axis=0),
                "mean_field_front": np.array([front(mean_field[t]) for t in hours]),
                "model_right_half_hour": [half_hour([correct(f[t])[2] for t in hours[64:]]) for f in masked]}
    for arm in ("neural", "symbolic"):
        regions = series[f"{arm}/mask_all"]
        collapse[f"{arm}_middle"], collapse[f"{arm}_right"] = regions[:, 1], regions[:, 2]
        fronts = np.array([[front(world[t]) for t in hours] for world in strips[f"{arm}/mask_all"]])
        collapse[f"{arm}_front"] = np.nanmedian(fronts, axis=0)
    collapse["speed"] = [speed(collapse[f"{arm}_front"]) for arm in ("model", "symbolic", "neural")]
    data["collapse"] = {k: (np.asarray(v, float).round(4).tolist()) for k, v in collapse.items()}
    blocked = [simulate(mask=True, block_A=True, seed=k)[0] for k in range(12)]
    off = simulate(uptake=0.)[0][128:].mean(axis=0)
    data["uptake"]["model_off_level_C"] = [float(off[2][np.argmin(abs(X - at))]) for at in (2.8, 4., 5.3)]
    data["uptake"]["model_off_thirds"] = correct(off)
    data["uptake"]["self_removed"] = [self_removed(UPTAKE*u) for u in scan]
    data["boundary"]["model_drift"] = [float(b - a) for a, b in zip(boundaries(model_fields[64]), boundaries(model_fields[255]))]
    data["model"] = {"block_right": float(np.mean([correct(f[128:].mean(axis=0))[2] for f in blocked])),
                     "right_at_200": float(np.mean([correct(f[200])[2] for f in masked])),
                     "divide": float(np.nanmedian([front(f[66]) for f in masked])),
                     "mask_right": float(np.mean([np.mean([correct(f[t])[2] for t in range(128, 256)]) for f in masked])),
                     "mask_middle": float(np.mean([np.mean([correct(f[t])[1] for t in range(128, 256)]) for f in masked]))}

    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        if isinstance(value, float) and np.isnan(value):
            return None
        return value

    (HERE.parent/"data/020.json").write_text(json.dumps(clean(data), indent=1) + "\n")

    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print("removed per hour", data["removed"], "on the lattice", data["lattice_removed"], "plateau", data["plateau"], "\nreach", data["reach"], "\nboundary", data["boundary"])
    table = worlds.groupby(["arm", "condition"])[["score", "left_correct", "middle_correct", "right_correct", "ab_cue", "bc_cue",
                                                  "ab_late", "bc_late", "right_half_hour", "release_C_left", "release_C_middle",
                                                  "release_C_right"]].mean().round(3)
    print(table.to_string())
    print("shift", np.c_[offsets, data["shift"]["model_ab"], data["shift"]["model_bc"]][::5])
    print("uptake", dict(zip(scan.tolist(), np.round(data["uptake"]["model_correct"], 3))))
    for t in (66, 80, 100, 130, 160, 200):
        print("mask", t, {k: round(float(collapse[k][t]), 3) for k in collapse if k != "hours" and len(collapse[k]) == HOURS})
    print("model right-half hour", np.nanmedian(collapse["model_right_half_hour"]) if np.isfinite(collapse["model_right_half_hour"]).any() else None,
          "speeds (model, symbolic, neural)", collapse["speed"], "model", data["model"], "\nuptake off", data["uptake"]["model_off_level_C"], data["uptake"]["model_off_thirds"])
    for arm in ("neural", "symbolic"):
        late = strips[f"{arm}/native"][:, 224:256].mean(axis=1)
        start = strips[f"{arm}/native"][:, 64:72].mean(axis=1)
        print(arm, "boundaries late", np.nanmean([boundaries(w) for w in late], axis=0), "drift from hours 64-71",
              np.nanmean([np.subtract(boundaries(b), boundaries(a)) for a, b in zip(start, late)], axis=0))
        for key in ("ab_late", "bc_late"):
            y = [worlds[(worlds.arm == arm) & (worlds.condition == ("native" if d == 0 else f"cue_shift_{d:g}"))][key].mean() for d in SHIFTS]
            print("   ", key, "per unit offset, all five offsets", np.polyfit(SHIFTS, y, 1)[0], "inner three", np.polyfit(SHIFTS[1:4], y[1:4], 1)[0], np.round(y, 2))


if __name__ == "__main__":
    main()
