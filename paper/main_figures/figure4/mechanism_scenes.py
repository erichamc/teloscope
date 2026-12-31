# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compute the simulated scenes of Figure 4B and C, and the numbers its legend gives (mechanism_scenes.npz).

    uv run --locked --group paper python mechanism_scenes.py            # write
    uv run --locked --group paper python mechanism_scenes.py --check    # recompute and compare with the saved file

Noisy migration   The reduced model of the task page (pages/analysis/model_noisy_migration.py): 32 cells held as a close-packed disc
                  follow the extracted chemistry on the simulation grid. Nothing is fitted here. The cue is one hour of
                  the most typical of 12 runs (fields_noisy_migration.py), as noisy as cells sense it. The signal is the mean of the
                  12 runs, with uptake and without it, and the arrows of a cell show where that field rises.
Spot spacing      A patch of 37 cells from a replay of the trained policy, one hour after the start, late, and late with
                  the inhibition of spots by spots blocked. The patch is the one whose share of spots and of isolated
                  spots in the three states is closest to the means of all worlds, among those in which every late
                  undifferentiated cell touches a spot of the patch. Elsewhere a cell at the edge can touch only a spot
                  outside the patch and look like a place left empty. Two patches tie, and the drawn one was chosen
                  by eye.
Tests             The last drawing of each row, tested on the trained policy: 12 matched worlds, intact and with the key
                  step removed. The replays are those of the survey mechanism pages, which must be there first:
                  python ../../supplement_analyses/survey_mechanisms/pages/analysis/measure.py noisy_migration
                  spot_spacing immune_surveillance
                    noisy migration      uptake_x0       cells never take up the ligands they secrete
                    spot spacing         withdraw_blind  a spot does not sense the spots it touches
                    immune surveillance  no_restraint    production of killing ligand does not sense healthy cells
"""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "mechanism_scenes.npz"
PAGES = HERE.parents[1] / "supplement_analyses/survey_mechanisms/pages"
sys.path[:0] = [str(PAGES / "analysis"), str(PAGES), str(PAGES.parent), str(PAGES / "tools")]
from sim import REPLAYS

SEEDS = range(67201, 67213)
SIDE = 10.                  # Length of the world.
HOUR = 72                   # Of the drawn cue.
LATE = slice(128, 256)      # Hours 129-256.
NEAR = 2.                   # A cell this close to the target cell has reached it (the task's criterion).
REACH = .81                 # Contact reach in the spot sheet.


def unit(v):
    return v/np.linalg.norm(v, axis=1, keepdims=True)


def load(task, condition, seed):
    return np.load(REPLAYS / task / f"neural-{condition}-{seed}.npz")


def isolated(position, spot):
    """Spots that touch no other spot."""
    offset = position[:, None] - position[None]
    distance = np.linalg.norm(offset - SIDE*np.round(offset/SIDE), axis=-1)
    np.fill_diagonal(distance, np.inf)
    return spot & ~((distance < REACH) & spot[None]).any(axis=1)


def migration(out):
    import fields_noisy_migration as f
    import model_noisy_migration as m
    drawn = f.scene()["A_run"]
    for name, change in (("native", {}), ("blocked", dict(uptake=0.))):
        runs = [m.simulate(hours=HOUR, seed=s, emitter=f.SOURCE, **change) for s in f.SEEDS]
        signal = np.mean([r["fields"]["D"] for r in runs], axis=0)
        signal = (signal + signal[::-1])/2                  # The mean field is symmetric about the line to the source.
        center = np.mean([r["pos"][-1].mean(axis=0) for r in runs], axis=0)
        cells = m.OFFSETS + [f.SOURCE[0], center[1]]        # The disc, unrotated, at its mean place.
        _, rise = m.sense(signal, m.stencil(cells))
        out[f"migration/{name}/signal"], out[f"migration/{name}/cells"] = signal, cells
        out[f"migration/{name}/rise"] = unit(rise)
        print(f"{name}: signal peaks at {signal.max():.2f}, x = {f.X[signal.max(axis=0).argmax()]:.2f}, group at "
              f"{center[1]:.2f}, mean cosine to the source {unit(rise)[:, 1].mean():.2f}")
    cue, _, _ = f.run(drawn, HOUR)
    _, rise = m.sense(cue, m.stencil(out["migration/native/cells"]))
    out["migration/cue"], out["migration/cue_rise"] = cue, unit(rise)
    out["migration/source"], out["migration/side"] = np.array(f.SOURCE), m.SIDE
    print(f"cue: mean cosine to the source {unit(rise)[:, 1].mean():.2f}")


def upright(position):
    """The sheet turned so that its rows are level, in units of the distance between neighbors."""
    offset = position - position.mean(axis=0)
    gaps = offset[:, None] - offset[None]
    size = np.linalg.norm(gaps, axis=-1)
    near = (size > 0) & (size < REACH)
    angle = np.angle(np.exp(6j*np.arctan2(gaps[near][:, 0], gaps[near][:, 1])).mean())/6
    c, s = np.cos(angle), np.sin(angle)
    y, x = offset[:, 0]*c - offset[:, 1]*s, offset[:, 0]*s + offset[:, 1]*c
    return np.column_stack([x, y])/np.median(size[near])


def filled(sheet, spot):
    """Whether every undifferentiated cell of a patch touches one of its spots."""
    distance = np.linalg.norm(sheet[:, None] - sheet[None], axis=-1)    # In units of the distance between neighbors.
    return ((distance < 1.2) & spot[None]).any(axis=1).all()


def spots(out):
    states = (("early", "native", 1), ("late", "native", 240), ("blocked", "withdraw_blind", 240))
    found, whole = [], {}
    for seed in SEEDS:
        runs = {c: load("017", c, seed) for c in ("native", "withdraw_blind")}
        sheet = upright(runs["native"]["position"][0])
        on = {key: runs[c]["spot"][hour] > .5 for key, c, hour in states}
        alone = {key: isolated(runs["native"]["position"][0], v) for key, v in on.items()}
        for key in on:
            whole.setdefault(key, []).append((on[key].mean(), alone[key].mean()))
        for center in sheet:
            patch = np.flatnonzero(np.linalg.norm(sheet - center, axis=1) < 3.1)
            if len(patch) == 37 and filled(sheet[patch], on["late"][patch]):
                found.append((seed, center, patch, sheet, on, {k: (on[k][patch].mean(), alone[k][patch].mean()) for k in on}))
    mean = {k: np.mean(v, axis=0) for k, v in whole.items()}
    miss = [sum(np.abs(np.array(shares[k]) - mean[k]).sum() for k in mean) for *_, shares in found]
    best = np.flatnonzero(np.isclose(miss, min(miss), rtol=0, atol=1e-9))
    seed, center, patch, sheet, on, shares = found[best[-1]]            # Two patches tie. The last is the one chosen by eye.
    out["spots/cells"] = sheet[patch] - center
    for key in on:
        out[f"spots/{key}"] = on[key][patch]
    print("spots: world", seed, {k: np.round(v, 2).tolist() for k, v in shares.items()}, "all", {k: v.round(2).tolist() for k, v in mean.items()})


def at_target(run):
    """Fraction of cells near the target cell, averaged over the second half of the run."""
    return float((np.linalg.norm(run["pos"] - run["emitter"][:, None], axis=2)[LATE] < NEAR).mean())


def isolated_spots(run):
    """Isolated spots in the sheet of 127 cells, averaged over the second half of the run."""
    return float(np.mean([isolated(run["position"][t], run["spot"][t] > .5).sum() for t in range(LATE.start, LATE.stop)]))


def healthy_killed(run):
    """Fraction of the 100 healthy cells of the first hour that were ever killed. A replacement takes the index of the
    cell it replaces, so the first death at an index is that of the original cell."""
    assert run["A_alive"][0].all()
    return float((run["A_lost"] > 0).any(axis=0).mean())


def tests(out):
    for name, task, measure, blocked in (("migration", "109", at_target, "uptake_x0"),
                                         ("spots", "017", isolated_spots, "withdraw_blind"),
                                         ("immune", "123", healthy_killed, "no_restraint")):
        out[f"tests/{name}"] = values = np.array([[measure(load(task, c, s)) for s in SEEDS] for c in ("native", blocked)])
        print(f"test of {name}: {values[0].mean():.3g} intact, {values[1].mean():.3g} with {blocked}, "
              f"SD {values[0].std(ddof=1):.2g} and {values[1].std(ddof=1):.2g}, {len(SEEDS)} worlds")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Compare with the saved file instead of writing it")
    check = parser.parse_args().check
    out = {}
    migration(out)
    spots(out)
    tests(out)
    if check:
        with np.load(OUTPUT) as saved:
            assert set(saved) == set(out), set(saved) ^ set(out)
            for key, value in out.items():
                np.testing.assert_allclose(np.asarray(value, float), np.asarray(saved[key], float), rtol=1e-6, atol=1e-9, err_msg=key)
        print("The saved file holds the same numbers")
        return
    np.savez_compressed(OUTPUT, **out)
    print(OUTPUT, f"{OUTPUT.stat().st_size/1e3:.0f} kB")


if __name__ == "__main__":
    main()
