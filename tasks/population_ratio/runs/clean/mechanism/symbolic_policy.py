# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Seed-14 no-uptake clean controller and deterministic age-structured reduction."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
# Effective equilibrium concentrations per producer from clean balanced 12:12 donors.
PER_CELL = (0.4882876, 0.4826479)
RETENTION = np.exp(-1.0)
REFRACTORY = 22
CAPACITY = 32
FOLDS = np.array([0.25, 0.5, 1., 2., 4.])


def local_rule(xp, fields, cell):
    """Probabilities per one-hour decision from each cell's two observations."""
    a = fields[..., 0] / PER_CELL[0]
    b = fields[..., 1] / PER_CELL[1]
    scarcity = (b-a if cell == "A" else a-b) / xp.maximum(a+b, 1.e-8)
    birth = xp.minimum(1., 1.5 * xp.maximum(scarcity - .015, 0.))
    death = .25 * xp.maximum(-scarcity - .015, 0.)
    return birth, death


def simulate(a, b, qA, hours):
    """Simulate local updates on expected age-class counts, retaining both endpoints."""
    initial = np.stack(np.broadcast_arrays(a, b), axis=-1).astype(float)
    cohorts = np.repeat(initial[..., None]/REFRACTORY, REFRACTORY, axis=-1)
    mature = np.zeros_like(initial)
    fields = np.zeros_like(initial)
    history = [initial]
    for _ in range(hours):
        counts = mature + cohorts.sum(axis=-1)
        p_birth, p_death = [np.stack(v, axis=-1) for v in zip(
            local_rule(np, fields, "A"), local_rule(np, fields, "B"))]
        # A cohort becomes eligible after its 22nd hourly interval.
        mature += cohorts[..., -1]
        cohorts[..., 1:] = cohorts[..., :-1]
        cohorts[..., 0] = 0.
        mature *= 1. - p_death
        cohorts *= (1. - p_death)[..., None]
        divisions = np.minimum(mature * p_birth, np.maximum(CAPACITY-counts*(1.-p_death), 0.))
        mature -= divisions
        cohorts[..., 0] = 2.*divisions
        fields = RETENTION * fields + (1.-RETENTION) * counts * PER_CELL * [qA, 1.]
        history.append(mature + cohorts.sum(axis=-1))
    return np.stack(history)


def sweep():
    counts = np.arange(1, CAPACITY+1)
    a, b = np.meshgrid(counts, counts, indexing="ij")
    support, final, mean = [], [], []
    for fold in FOLDS:
        h = simulate(a, b, fold, 120)
        rounded = np.rint(h[:-1]).astype(int).reshape(-1, 2)
        bins = np.arange(.5, CAPACITY+1.5)
        occupancy = np.histogram2d(*rounded.T, bins=(bins, bins))[0].astype(int)
        fraction = h[-1,...,0]/h[-1].sum(axis=-1)
        support.append(occupancy)
        final.append(fraction)
        mean.append(fraction.mean())
    np.savez_compressed(HERE/"tuning.npz", qA_fold=FOLDS, support=np.stack(support),
                        final_fraction=np.stack(final), mean_final_fraction=mean)
    return np.array(mean)


if __name__ == "__main__":
    print(sweep())
