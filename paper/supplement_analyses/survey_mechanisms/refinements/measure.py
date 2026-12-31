# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize intact and challenged physical replays, with worlds as replicates."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from replay import AUDIT, HERE, module


def write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def axis_stats(data):
    xy = data["A_pos"][0].astype(float)
    centered = xy - xy.mean(0)
    moment = data["A_obs"][:, :, 2] @ centered / len(xy)
    def director(window):
        mean = moment[window].mean(axis=0)
        return mean / max(np.linalg.norm(mean), 1.e-12)
    early = director(slice(16, 49))
    late = director(slice(96, 192))
    return dict(early_y=early[0], retention_cosine=early @ late,
                weak_pole=int(data["pole_contrast"][96:].mean() < 1))


def organizer_stats(data):
    # Post-step niche IDs. Slots can be reused after fate changes.
    n = np.stack([data[f"ring_n{i}"] for i in range(2)])
    pre, post = n[:, :-1], n[:, 1:]
    ids = np.stack([data[f"ring_id{i}"] for i in range(2)])
    kept = resolved = 0
    for ring in range(2):
        for time in np.flatnonzero((pre[ring] == 1) & (post[ring] > 1)):
            later = np.flatnonzero(n[ring, time+1:] < 2)
            if len(later):
                end = time + 1 + later[0]
                if n[ring, end] == 1:
                    resolved += 1
                    kept += int(ids[ring, end] == ids[ring, time])
    stats = dict(crowded_pct=100*(n > 1).mean(), incumbent_kept=kept, ties_resolved=resolved)
    for name, before, after in [("repair", pre > 1, post == 1), ("two_to_one", pre == 2, post == 1),
                                ("fill", pre == 0, post > 0)]:
        stats[name+"_events"] = int((before & after).sum())
        stats[name+"_hours"] = int(before.sum())
        if before.any():
            stats[name+"_pct"] = 100 * (before & after).sum() / before.sum()
    return stats


def wave_stats(data, infer):
    flux = data["A_flux"][:, :, 0]
    fit = infer(data["A_pos"][-72:].mean(0), flux[-72:].astype(float))
    period = fit["period"]
    positions = data["A_pos"][-72:].mean(0)
    centered = flux[-72:] - flux[-72:].mean(0)
    harmonic = np.exp(-2j*np.pi*np.arange(72)/period) @ centered
    diff = positions[None, :, :] - positions[:, None, :]
    distance = np.linalg.norm(diff, axis=-1)
    central = (abs(positions-5) <= 2).all(axis=1)
    i, j = np.where(np.triu((distance >= .7) & (distance <= 1.1) & central[:, None] & central[None, :], 1))
    measured = -np.angle(harmonic[j] * harmonic[i].conj()) * period/(2*np.pi)
    expected = -2.1 * (diff[i, j] @ [.556, -.831])
    error = (measured-expected+period/2) % period - period/2
    return dict(neighbor_delay_error_h=float(np.median(abs(error))),
                **{k:float(fit[k]) for k in ("period", "wavelength", "directed_power", "angle_error_deg")})


def interval(values):
    v = np.asarray(values, dtype=float)
    mean = v.mean()
    half = student.ppf(.975, len(v)-1) * v.std(ddof=1) / np.sqrt(len(v))
    return dict(worlds=len(v), mean=mean, low=mean-half, high=mean+half)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    waves = module("wave_measures", AUDIT / "resolution/reconstruction-108/read_waves.py")
    rows = []
    for ledger in sorted(ledger for folder in args.raw for ledger in folder.glob("*.csv")):
        case, arm, condition, _ = ledger.stem.split("-")
        with ledger.open() as file:
            for record in csv.DictReader(file):
                seed = int(record.pop("seed"))
                with np.load(ledger.parent / f"{case}-{arm}-{condition}-{seed}.npz") as data:
                    if case == "009":
                        stats = axis_stats(data)
                    elif case == "014":
                        stats = organizer_stats(data)
                    else:
                        stats = wave_stats(data, waves.infer)
                rows.append(dict(case=case, cohort=int(ledger.stem.split("-")[-1]), arm=arm, condition=condition, seed=seed,
                                 **{k:float(v) for k,v in record.items()}, **stats))
    write(args.output / "worlds.csv", rows)
    groups = {}
    for r in rows:
        groups.setdefault((r["case"], r["cohort"], r["arm"], r["condition"]), {})[r["seed"]] = r
    contrasts = []
    for (case, cohort, arm, condition), records in groups.items():
        for metric in next(iter(records.values())):
            if metric in ("case", "cohort", "arm", "condition", "seed"):
                continue
            references = [("mean", None)]
            if arm in {"refined", "first", "licensed"}:
                references.append(("minus network", groups[case,cohort,"network",condition]))
                if condition == "native":
                    references.append(("minus survey", groups[case,cohort,"survey",condition]))
            if condition != "native":
                references.append(("minus intact", groups[case,cohort,arm,"native"]))
            for label, ref in references:
                if ref is not None and set(records) != set(ref):
                    raise ValueError("Mismatched world IDs")
                values = [r[metric] - (ref[seed][metric] if ref is not None else 0.)
                          for seed,r in records.items() if metric in r and (ref is None or metric in ref[seed])]
                if len(values) >= 2:
                    contrasts.append(dict(case=case,cohort=cohort,arm=arm,condition=condition,metric=metric,
                                          contrast=label, **interval(values)))
    write(args.output / "comparisons.csv", contrasts)


if __name__ == "__main__":
    main()
