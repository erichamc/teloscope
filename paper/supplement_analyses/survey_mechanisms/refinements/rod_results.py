# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize matched autonomous rod episodes, realized cell fates and shape changes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
CONDITIONS = ("native", "flat_D_death", "scramble_handed_death", "reverse_A_birth", "fixed_sources",
              "zero_turn_sources", "mean_sources", "permute_sources", "late_sham_birth", "late_pair_birth", "late_reflect_birth",
              "late_sham_death", "late_pair_death", "late_reflect_death")


def shape_metrics(z):
    # Each difference uses the same physical identities, even when a slot is reused.
    axis = z["quadrupole"][159]
    axis = axis / max(np.linalg.norm(axis), 1e-7)
    changes = {k: float(z[k][112:160].sum(axis=0) @ axis)
               for k in ("death_shape", "motion_shape", "birth_shape")}
    inherited = float(z["quadrupole"][111] @ axis)
    np.testing.assert_allclose(inherited + sum(changes.values()), z["quadrupole"][159] @ axis, atol=1e-4)
    deaths = z["deaths"]
    peak = np.argmax(np.convolve(deaths, np.ones(12), "valid")) + 6
    return dict(peak_hour=int(peak), early_deaths=int(deaths[:100].sum()),
                pulse_deaths=int(deaths[100:160].sum()), late_deaths=int(deaths[160:].sum()),
                survives=int(z["count/A"][-1] > 0), inherited=inherited, **changes)


def matched_fate(z, birth, start, stop):
    # Within hour, radial annulus and D level, weight both cue groups by shared exposure.
    # Restrict division to parents already eligible when they sensed the cue.
    obs, alive, pos = z["A_obs"][start:stop], z["A_alive"][start:stop], z["A_pos"][start:stop]
    center = (pos*alive[:,:,None]).sum(1)/np.maximum(alive.sum(1)[:,None],1)
    radius = np.linalg.norm(pos-center[:,None,:],axis=2)
    mask = z["eligible"][start:stop] if birth else alive
    event = z["birth_parent" if birth else "death_mask"][start:stop]
    product = obs[:,:,21 if birth else 36]  # A·B or A×B
    # Direction is undefined when either vector has zero length.
    mags = obs[:,:,8]*obs[:,:,9]
    mask = mask & (mags > 1e-6)
    frame = pd.DataFrame(dict(hour=np.broadcast_to(np.arange(stop-start)[:,None],mask.shape)[mask],
                              ring=(radius[mask]/.55).astype(int), dose=(obs[:,:,5][mask]/2).astype(int),
                              positive=product[mask]>0, event=event[mask]))
    cells = frame.groupby(["hour","ring","dose","positive"]).event.agg(["size","mean"]).unstack()
    cells = cells.reindex(columns=pd.MultiIndex.from_product([["size","mean"],[False,True]])).dropna()
    if not len(cells):
        return {}
    weight = cells["size"].min(axis=1)
    prefix = "division" if birth else "death"
    return {prefix+"_negative":np.average(cells["mean"][False],weights=weight),
            prefix+"_positive":np.average(cells["mean"][True],weights=weight),
            prefix+"_shared_exposure":int(weight.sum())}


def connected_shape(z):
    """Measure the main body's aspect without counting detached islands in its span."""
    aspects = []
    small_events = small_exposure = 0
    pos, alive, death = z["A_pos"], z["A_alive"], z["death_mask"]
    for hour in range(128, 256):
        points = pos[hour, alive[hour]]
        if not len(points):
            aspects.append(0.)
            continue
        _, component = connected_components(cdist(points, points) <= .55, directed=False)
        sizes = np.bincount(component)
        main = points[component == sizes.argmax()]
        centered = main - main.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        width, length = np.ptp(centered @ axes, axis=0) + .5
        aspects.append(length/width)
        if 144 <= hour < 248:
            small = (sizes[component] >= 2) & (sizes[component] <= 5)
            small_events += death[hour, alive[hour]][small].sum()
            small_exposure += small.sum()
    return dict(main_aspect=np.mean(aspects), island_deaths=small_events,
                island_exposure=small_exposure, n80=z["count/A"][79])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--shape", action="store_true", help="Summarize the rod shape confirmation cohort")
    args = parser.parse_args()
    start, size = (85801, 48) if args.shape else (85501, 32)
    reference_arms = ("network", "refined", "maintenance") if args.shape else ("network", "refined", "pulse")
    shape_conditions = ("native", "late_sham_death", "late_sham_birth", "late_reflect_death",
                        "late_reflect_birth", "late_balance_death")
    worlds, traces, snapshots = [], {}, {}
    for arm in reference_arms:
        conditions = ("native",) if arm == "pulse" else CONDITIONS
        if args.shape:
            conditions = ("native",) if arm == "maintenance" else shape_conditions
        elif arm == "refined":
            conditions = (*conditions, "pulse_death", "pulse_birth")
        for condition in conditions:
            raw_arm = arm
            if args.shape and arm == "refined" and (args.data/f"102-shape-{condition}-{start}.csv").exists():
                raw_arm = "shape"
            if not args.shape and arm == "refined" and (args.data/f"102-maintenance-{condition}-{start}.csv").exists():
                raw_arm = "maintenance"
            prefix = f"102-{raw_arm}-{condition}-"
            table = pd.read_csv(args.data/(prefix+str(start)+".csv"))
            assert table.seed.tolist() == list(range(start,start+size))
            cohort = []
            for row in table.to_dict("records"):
                seed = row["seed"]
                with np.load(args.data/(prefix+str(seed)+".npz")) as z:
                    row.update(shape_metrics(z), arm=arm, condition=condition)
                    counts, births, deaths = z["count/A"], z["births"], z["deaths"]
                    peak = row["peak_hour"]
                    row.update(nadir_after_pulse=counts[peak:peak+49].min(), pre128_max=counts[:128].max(), n160=counts[159], n224=counts[223], n256=counts[-1],
                               trough=counts[127:192].min(), recovery=counts[223]-counts[159],
                               late_aspect=z["aspect"][192:].mean(),
                               births_160_224=births[160:224].mean(), deaths_160_224=deaths[160:224].mean(),
                               births_first8=births[160:168].mean(), deaths_first8=deaths[160:168].mean())
                    if condition.startswith("late_"):
                        with np.load(args.data/f"102-{raw_arm}-native-{seed}.npz") as native:
                            for key in ("count/A","quadrupole","deaths","births","global_reward"):
                                np.testing.assert_array_equal(z[key][:160],native[key][:160])
                    if condition == "native" and arm != "pulse":
                        cohort.append([z[k].reshape(-1,8).mean(1) for k in ("deaths","aspect","count/A","births")])
                        row.update(matched_fate(z, False,160,224), **matched_fate(z, True,160,224))
                        if args.shape:
                            row.update(connected_shape(z))
                        if seed == start:
                            shots = []
                            for hour in (104,132,160,224):
                                m = z["A_alive"][hour]
                                shots.append(dict(hour=hour, xy=z["A_pos"][hour,m,::-1].round(3).tolist(),
                                                  death=z["death_mask"][hour,m].astype(int).tolist()))
                            snapshots[arm] = shots
                    worlds.append(row)
            if cohort:
                data = np.array(cohort)
                mean = data.mean(0)
                half = t.ppf(.975,len(data)-1)*data.std(0,ddof=1)/np.sqrt(len(data))
                traces[arm] = dict(mean=mean.tolist(), lo=(mean-half).tolist(), hi=(mean+half).tolist())
    stem = "rod_shape" if args.shape else "rod"
    pd.DataFrame(worlds).to_csv(HERE/f"{stem}_worlds.csv",index=False)
    (HERE/f"{stem}_figure.json").write_text(json.dumps(dict(traces=traces,snapshots=snapshots),allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
