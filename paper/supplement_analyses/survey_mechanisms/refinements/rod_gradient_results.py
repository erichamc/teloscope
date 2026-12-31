# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure rod shape and the effect of death-specific secA shuffling on connectivity."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from rod_links import collect
from rod_results import connected_shape, shape_metrics

HERE = Path(__file__).resolve().parent
CONDITIONS = ("native", "late_sham_death", "late_shuffleA_death", "late_shuffleLevelA_death")


def summarize(candidate_raw, start, size, out, replication_reference=None):
    rows, snapshots, traces = [], {}, {}
    arms = ("network", "refined") if replication_reference else ("network", "refined", "shape")
    for arm in arms:
        raw = replication_reference if replication_reference and arm == "network" else candidate_raw
        conditions = CONDITIONS[:3] if replication_reference else CONDITIONS
        for condition in conditions if arm != "shape" else ("native",):
            prefix = f"102-{arm}-{condition}-"
            scores = pd.read_csv(raw / f"{prefix}{start}.csv").set_index("seed")
            seeds = range(start, start + size)
            assert list(scores.index) == list(seeds)
            cohort = []
            for seed in seeds:
                with np.load(raw / f"{prefix}{seed}.npz") as z:
                    counts = z["count/A"]
                    shape = shape_metrics(z)
                    peak = shape["peak_hour"]
                    row = dict(seed=seed, arm=arm, condition=condition, **shape, score=scores.at[seed, "score"],
                               aspect=z["aspect"][128:].mean(), connected=z["connected_fraction"][160:224].mean(),
                               assay_aspect=z["aspect"][160:224].mean(), trough=counts[peak:peak+49].min(),
                               births_160_224=z["births"][160:224].mean(), deaths_160_224=z["deaths"][160:224].mean())
                    if condition == "native":
                        row.update(connected_shape(z))
                        cohort.append([z[k].reshape(-1,8).mean(1) for k in ("deaths","aspect","count/A","births")])
                        if seed == start:
                            snapshots[arm] = []
                            for h in (104,132,160,224):
                                alive = z["A_alive"][h]
                                snapshots[arm].append(dict(hour=h, xy=z["A_pos"][h,alive,::-1].round(3).tolist(),
                                                           death=z["death_mask"][h,alive].astype(int).tolist()))
                    else:
                        with np.load(raw / f"102-{arm}-late_sham_death-{seed}.npz") as sham:
                            for key in ("count/A","A_pos","A_alive","A_id","death_mask","births","quadrupole","global_reward"):
                                np.testing.assert_array_equal(z[key][:160], sham[key][:160])
                        with np.load(raw / f"102-{arm}-native-{seed}.npz") as native:
                            row["pre160_native_count_match"] = np.array_equal(counts[:160],native["count/A"][:160])
                records, _, _ = collect(raw, [seed], arm, condition)
                for name, role in (("link", records[:,4] > 0), ("edge", records[:,4] == 0)):
                    mask = role & (records[:,6] >= 0)
                    row[name+"_exposure"] = mask.sum()
                    row[name+"_risk"] = records[mask,5].mean() if mask.any() else np.nan
                assert row["link_exposure"] == row["edge_exposure"]
                rows.append(row)
            if cohort:
                vals = np.asarray(cohort)
                mean = vals.mean(axis=0)
                half = t.ppf(.975,size-1)*vals.std(axis=0,ddof=1)/np.sqrt(size)
                traces[arm] = dict(mean=mean.tolist(), lo=(mean-half).tolist(), hi=(mean+half).tolist())
    out.mkdir(parents=True, exist_ok=True)
    if replication_reference:
        pd.DataFrame(rows).to_csv(out/"rod_gradient_replication.csv",index=False)
        return
    pd.DataFrame(rows).to_csv(out/"rod_gradient_worlds.csv",index=False)
    (out/"rod_gradient_figure.json").write_text(json.dumps(dict(traces=traces,snapshots=snapshots),allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("--start",type=int,default=86201)
    parser.add_argument("--worlds",type=int,default=32)
    parser.add_argument("--out",type=Path,default=HERE)
    parser.add_argument("--replication-reference",type=Path,help="Archived neural cohort for secondary replication")
    args = parser.parse_args()
    summarize(args.raw,args.start,args.worlds,args.out,args.replication_reference)
