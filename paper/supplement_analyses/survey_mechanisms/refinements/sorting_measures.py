# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure a fixed 48-world panel, retaining group identities across the hour-48 fork."""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = range(82301,82349)


def periodic(offset):
    return offset - 10*np.round(offset/10)


def group_metrics(pos, motor):
    distance = np.linalg.norm(periodic(pos[:,None]-pos[:,:,None]), axis=-1)
    connected = distance < .92
    for i in range(connected.shape[-1]):
        connected |= connected[:,:,i,None] & connected[:,None,i,:]
    sizes = connected.sum(2)
    result = dict(component=sizes[128:].max(axis=1).mean()/16,
                  nearest=(distance[128:]+100*np.eye(16)).min(axis=2).mean(),
                  early_transport=np.linalg.norm(periodic(np.diff(pos[4:25],axis=0)).mean(1),axis=-1).mean())
    # First unique member ID breaks ties when component sizes agree.
    _, first = np.unique(connected[48],axis=0,return_index=True)
    groups = sorted((np.flatnonzero(connected[48,i]) for i in first),key=lambda g:(-len(g),g[0]))
    if len(groups)<2 or len(groups[1])<3:
        return result
    large, small = groups[:2]
    joint = ((connected[:,large].mean(1) >= .75) & (connected[:,small].mean(1) >= .75)).any(axis=1)
    joined = np.flatnonzero(np.convolve(joint[48:].astype(int), np.ones(4), "valid") == 4)
    result.update(joined=int(len(joined)>0), cross_connected=connected[128:][:,large][:,:,small].mean())
    # Use only the fork-time commands to forecast the next four hours of relative center motion.
    # A locally unwrapped centroid cancels internal pair forces for a compact cohort.
    centers, speeds = [], []
    for g in (large,small):
        base = pos[48,g[0]]
        centers.append(base + periodic(pos[48,g]-base).mean(0))
        speeds.append(motor[48,g].mean(0))
    delta = periodic(centers[1]-centers[0])
    travel = [periodic(np.diff(pos[48:53,g],axis=0)).sum(0).mean(0) for g in (large,small)]
    initial = np.linalg.norm(delta)
    result.update(forecast_closure=initial-np.linalg.norm(periodic(delta+4*(speeds[1]-speeds[0]))),
                  measured_closure=initial-np.linalg.norm(periodic(delta+travel[1]-travel[0])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("--previous-arm", default="refined", choices=["refined","previous_sorting"],
                        help="Use previous_sorting when recreating the historical cohort with the current replay runner")
    args = parser.parse_args()
    raw = args.raw
    rows = []
    design = {"native":["network","survey","refined","no_bias","weaker_repulsion"],
              "no_preferred":["network","refined"], "short_after48":["network","refined"]}
    for condition, arms in design.items():
        for arm in arms:
            source_arm = args.previous_arm if arm == "refined" else arm
            prefix = f"003-{source_arm}-{condition}-"
            with (raw/f"{prefix}{SEEDS.start}.csv").open() as f:
                ledger = list(csv.DictReader(f))
            assert [int(r["seed"]) for r in ledger] == list(SEEDS)
            for seed, r in zip(SEEDS, ledger):
                with np.load(raw/f"{prefix}{seed}.npz") as data:
                    reward = data["global_reward"]
                    assert reward.shape == (256,)
                    np.testing.assert_allclose(reward.mean(dtype=float),float(r["score"]),atol=1e-10)
                    both = dict(score=float(r["score"]), purity=100*data["purity"][128:].mean(),
                                distance=data["same_distance"][128:].mean(), early_distance=data["same_distance"][15:48].mean())
                    for t in ("A","B"):
                        pos, motor = data[t+"_pos"], data[t+"_velocity"]
                        assert data[t+"_alive"].all() and np.all(data[t+"_id"] == data[t+"_id"][0])
                        if condition == "short_after48":
                            assert not np.any(data[t+"_obs"][48:,:,10:12])
                            with np.load(raw/f"003-{source_arm}-native-{seed}.npz") as intact:
                                np.testing.assert_array_equal(pos[:49],intact[t+"_pos"][:49])
                                np.testing.assert_array_equal(motor[:48],intact[t+"_velocity"][:48])
                        rows.append(dict(arm=arm,condition=condition,seed=seed,cell_type=t,
                                         **both,**group_metrics(pos,motor)))
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/"sorting_worlds.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
