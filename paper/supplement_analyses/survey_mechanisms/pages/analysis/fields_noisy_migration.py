# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The signals drawn in the cell-rule panel of the noisy migration page (panel B).

Runs the reduced model of model_noisy_migration.py with the source on the right, once with the symbolic rule and once
with B and D uptake removed (the condition uptake_x0 of panel S), and stores cuts through the middle of the
group along the line to the source: ligand A as the cells of one run sense it at one hour, ligand D as the
mean of 12 runs at the same hour and at a later one, and the direction in which each ligand rises at six
cells of the cut. The run drawn for A is the one closest to the mean of the 12 runs in two measures, each in
units of its standard deviation: how well those directions agree with the direction to the source, and the
level of A beside the source. Nothing is fitted or adjusted for the drawing.

    python pages/analysis/fields_noisy_migration.py          # writes pages/data/109_fields.json (a few seconds)
"""
import json
from pathlib import Path

import numpy as np

import model_noisy_migration as m

OUT = Path(__file__).resolve().parents[1]/"data/109_fields.json"
SOURCE = (5., 8.75)        # (y, x), 3.75 from the middle of the arena, the middle of the task's range
SEEDS = range(12)
HOUR, LATER = 72, 144      # the group is under way (the window of panels D and H), and about to arrive
MIDDLE = slice(m.GRID//2 - 1, m.GRID//2 + 1)       # the two grid rows on either side of the cut
ROW = 2*m.RADIUS*(np.arange(6) - 2.5)              # six cells side by side span the disc of 32
X = (np.arange(m.GRID) + .5)*m.H
BESIDE = np.abs(X - SOURCE[1]) < .5                # the grid cells within one cell diameter of the source


def run(seed, hour, **change):
    """Ligand A as sensed, ligand D, and the middle of the group along the cut, after `hour` hours."""
    out = m.simulate(hours=hour, seed=seed, emitter=SOURCE, **change)
    rng = np.random.default_rng(seed)
    rng.uniform(0, 2*np.pi)                         # simulate() draws the orientation of the disc first,
    seen = out["fields"]["A"]*m.speckle(rng)        # then the fixed pattern that cells see on A
    return seen, out["fields"]["D"], out["pos"][-1].mean(axis=0)[1]


def rises(field, cells):
    """Unit vectors (toward the source, across) along which the field rises at the cells of the cut."""
    _, slope = m.sense(field, m.stencil(np.column_stack([np.full(6, SOURCE[0]), cells])))
    return (slope/np.linalg.norm(slope, axis=1, keepdims=True))[:, ::-1]


def scene(**change):
    seen, d, middle = zip(*(run(seed, HOUR, **change) for seed in SEEDS))
    d, center = np.mean(d, axis=0), float(np.mean(middle))
    directions = [rises(s, c + ROW) for s, c in zip(seen, middle)]
    toward = np.array([v[:, 0].mean() for v in directions])
    level = np.array([s[MIDDLE][0][BESIDE].mean() for s in seen])
    k = int(np.argmin(np.hypot(*((v - v.mean())/v.std() for v in (toward, level)))))      # the most typical run
    later = [run(seed, LATER, **change) for seed in SEEDS]
    return dict(A=seen[k][MIDDLE][0].round(4).tolist(), A_cells=(middle[k] + ROW).round(3).tolist(),
                A_rises=directions[k].round(3).tolist(), A_run=k, A_toward=float(toward.mean()),
                A_level=float(level[k]/level.mean()),
                D=d[MIDDLE].mean(axis=0).round(4).tolist(), D_cells=(center + ROW).round(3).tolist(),
                D_rises=rises(d, center + ROW).round(3).tolist(),
                D_later=np.mean([f[MIDDLE].mean(axis=0) for _, f, _ in later], axis=0).round(4).tolist(),
                center=center, center_later=float(np.mean([c for *_, c in later])))


if __name__ == "__main__":
    out = dict(hour=HOUR, later=LATER, runs=len(SEEDS), source=SOURCE[1], x=X.round(4).tolist(),
               native=scene(), no_uptake=scene(uptake=0.))
    OUT.write_text(json.dumps(out))
    for name in ("native", "no_uptake"):
        s = out[name]
        peak = lambda key: X[int(np.argmax(s[key]))]
        print(f"{name}: A from run {s['A_run']}, cosine to the source {np.mean([v[0] for v in s['A_rises']]):.2f} "
              f"(12 runs {s['A_toward']:.2f}), level at the source {s['A_level']:.2f} of the mean; group {s['center']:.2f} then {s['center_later']:.2f}, "
              f"peak of D {peak('D'):.2f} then {peak('D_later'):.2f}; D rises toward {[round(v[0], 2) for v in s['D_rises']]}")
