# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""One encounter of a sentinel with pathogens, and the healthy cells lost with and without restraint: panel B of 123.

Both come from the replays of the symbolic policy that model_immune_surveillance.py reads.

Encounter. A run of hours in which one sentinel touches a pathogen, with no gap above 12 h, no pathogen contact in
the 12 h before it or the 24 h after it, and the same sentinel alive throughout. Among the encounters in which the
killing ligand passes the killing dose, the one closest to their medians in peak killing ligand and in duration is
drawn (sum of the two absolute log ratios).

Dose. How often a sentinel is above the killing dose without ever having touched a pathogen, and the highest killing
ligand before any pathogen arrives, over the 24 intact worlds.

Losses. The site and hour at which each healthy cell died, in one world of the intact tissue and in the same world
with healthy contact hidden from killing ligand production. Of the 12 worlds run in both, the one closest to the
two mean numbers of healthy cells lost is drawn.

    python pages/analysis/encounter_immune_surveillance.py        # writes pages/data/123_encounter.json
"""
import json

import numpy as np

from model_immune_surveillance import HERE, SEEDS12, SEEDS24, SIDE, THETA, load, wrap

ARM = "symbolic"
BEFORE, AFTER, GAP = 12, 24, 12         # hours
WINDOW = 1.9                            # half-width of a snapshot, in cell diameters


def encounters(run, seed):
    """Every encounter of one world that meets the definition above."""
    touch, ligand, alive, life = run["B_target"], run["B_K"], run["B_alive"], run["B_life"]
    for i in range(ligand.shape[1]):
        hours = np.flatnonzero(alive[:, i] & (touch[:, i] > 0))
        if not len(hours):
            continue
        for part in np.split(hours, np.flatnonzero(np.diff(hours) > GAP) + 1):
            first, last = int(part[0]), int(part[-1])
            window = slice(first - BEFORE, last + AFTER + 1)
            if first < 2*BEFORE or last + AFTER >= len(ligand) - 1:
                continue
            same = alive[window, i].all() and len(set(life[window, i])) == 1
            quiet = not (touch[first - BEFORE:first, i] > 0).any() and not (touch[last + 1:last + AFTER + 1, i] > 0).any()
            if same and quiet:
                yield dict(seed=seed, sentinel=i, first=first, last=last, duration=last - first + 1,
                           peak=float(ligand[window, i].max()))


def snapshot(run, hour, i):
    """The cells around sentinel i at one hour, relative to it."""
    out = {}
    for kind in "ABC":
        offset = wrap(run[f"{kind}_pos"][hour] - run["B_pos"][hour, i])
        near = run[f"{kind}_alive"][hour] & (np.abs(offset) < WINDOW + .6).all(axis=1)
        if kind == "B":
            near[i] = False
        out[kind] = np.round(offset[near], 3).tolist()
    return out


def deaths(run):
    hour, cell = np.nonzero(run["A_lost"])
    return dict(hours=hour.tolist(), sites=np.round(run["A_pos"][hour, cell] % SIDE, 3).tolist())


def above_dose(runs):
    """Sentinel-hours above the killing dose, and those of sentinels that had touched no pathogen in their life so far."""
    out = dict(hours=0, untouched=0, before_arrival=0.)
    healthy = []
    for run in runs:
        ligand, alive, life, touch = run["B_K"], run["B_alive"], run["B_life"], run["B_target"] > 0
        arrival = int(np.argmax(run["count/C"] > 0))
        out["before_arrival"] = max(out["before_arrival"], float(ligand[:arrival][alive[:arrival]].max()))
        for hour, i in zip(*np.nonzero(alive & (ligand > THETA))):
            out["hours"] += 1
            own = np.flatnonzero(alive[:hour + 1, i] & (life[:hour + 1, i] == life[hour, i]))
            if not touch[own, i].any():
                out["untouched"] += 1
                healthy.append(run["B_healthy"][own[-12:], i].mean())
    return dict(out, healthy_contact=float(np.median(healthy)))      # of the untouched, over the 12 h before


def main():
    found = [e for seed in SEEDS24 for e in encounters(load(ARM, "native", seed), seed)]
    armed = [e for e in found if e["peak"] > THETA]
    middle = {key: float(np.median([e[key] for e in armed])) for key in ("peak", "duration")}
    chosen = min(armed, key=lambda e: sum(abs(np.log(e[key]/middle[key])) for key in middle))
    run, i = load(ARM, "native", chosen["seed"]), chosen["sentinel"]
    window = slice(chosen["first"] - BEFORE, chosen["last"] + AFTER + 1)
    ligand = run["B_K"][window, i]
    peak = int(np.argmax(ligand)) + window.start
    times = dict(patrol=chosen["first"] - 6, contact=peak, after=chosen["last"] + 20)
    encounter = dict(chosen, number=len(found), armed=len(armed), median=middle,
                     hours=(np.arange(window.start, window.stop) - chosen["first"]).tolist(),
                     ligand=np.round(ligand, 4).tolist(), pathogen=np.round(run["B_target"][window, i], 4).tolist(),
                     healthy=np.round(run["B_healthy"][window, i], 4).tolist(),
                     snapshots={name: dict(hour=int(hour - chosen["first"]), **snapshot(run, hour, i))
                                for name, hour in times.items()})

    lost = {c: np.array([load(ARM, c, seed)["A_lost"].sum() for seed in SEEDS12]) for c in ("native", "no_restraint")}
    distance = sum(np.abs(n/n.mean() - 1) for n in lost.values())
    seed = SEEDS12[int(np.argmin(distance))]
    losses = dict(seed=seed, mean={c: float(n.mean()) for c, n in lost.items()},
                  healthy=np.round(load(ARM, "native", seed)["A_pos"][0] % SIDE, 3).tolist(),
                  **{c: deaths(load(ARM, c, seed)) for c in lost})
    dose = above_dose([load(ARM, "native", s) for s in SEEDS24])
    (HERE.parent/"data/123_encounter.json").write_text(json.dumps(dict(encounter=encounter, dose=dose, losses=losses)))
    print({k: v for k, v in encounter.items() if not isinstance(v, (list, dict))}, middle)
    print(dose)
    print("world", seed, {c: (len(losses[c]["hours"]), losses["mean"][c]) for c in lost})


if __name__ == "__main__":
    main()
