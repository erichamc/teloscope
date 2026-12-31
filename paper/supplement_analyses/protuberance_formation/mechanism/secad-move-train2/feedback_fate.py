# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired native trajectories testing broad-field control of pruning and recovery.

Use the saved reference via replay.build in the archived replay environment.
Only the death channel receives each altered observation. The same centered
random draws are used up to first divergence. The field physics stays native.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from replay import HERE, build

ARMS = {
    "native": ("native", 0, 256),
    "scalar": ("halve_D_fate", 24, 256),
    "gradient": ("halve_grad_D", 24, 256),
    "pulse_scalar": ("halve_D_fate", 96, 112),
    "pulse_gradient": ("halve_grad_D", 96, 112),
}


def score(r):
    return dict(
        mean_reward=float(r["reward"].mean(dtype=float)),
        peak=float(r["height"].max()),
        late_height=float(r["height"][192:].mean()),
        late_reward=float(r["reward"][192:].mean()),
        n_end=int(r["alive"][-1].sum()),
        n_hour=[int(r["prev"][t].sum()) for t in (24, 96, 100, 112, 128, 160)],
        height_hour=[float(r["height"][t-1]) for t in (24, 96, 100, 112, 128, 160)],
        max_after_112=float(r["height"][112:].max()),
        hours_above_3=int((r["height"]>=3).sum()),
        deaths_during_pulse=int(r["deaths"][96:112].sum()),
        births_during_pulse=int(r["births"][96:112].sum()),
    )


def risk_by_neighborhood(native, altered, t):
    # In native geometry count near A neighbors, including around the center
    # through both axes of the periodic world. Report paired death transitions.
    live = native["prev"][t]
    pos = native["before"][t]
    depth = 9.75-pos[:, 0]
    delta = (pos[:, None, :]-pos[None, :, :] + 5.) % 10. - 5.
    dist2 = (delta**2).sum(axis=-1)
    contacts = (live[None,:] & (dist2<=.75**2) & ~np.eye(len(live),dtype=bool)).sum(1)
    a,d,ga,gd,dot,cross = native["obs"][t].T
    h = 32/(5+d) * d**4 / (10.**4+d**4)
    weak_coincidence = h*dot < np.sqrt(10.)*gd
    first = native["death"][t]
    second = altered["death"][t]
    zones = dict(all=live, basal=depth<=1.25, elevated=depth>1.25,
                 sparse=contacts<4, crowded=contacts>=4, weak=weak_coincidence,
                 strong=~weak_coincidence)
    return {k:[int(np.sum(live&z&v)) for v in (live,first,second,second&~first,first&~second)]
            for k,z in zones.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1504)
    parser.add_argument("--stop", type=int, default=1536)
    parser.add_argument("--output", type=Path, default=HERE / "feedback_fate.json")
    args = parser.parse_args()
    assert 1504<=args.start<args.stop<=1536
    run = build("reference", True, concentration_challenge=True)
    out = {}
    for seed in range(args.start,args.stop):
        row = out[seed] = {}
        for name, (condition, t, stop) in ARMS.items():
            tr = run(seed, condition, t, stop)
            row[name] = score(tr)
            if name=="native":
                native = tr
                continue
            for key in ("before","life","prev"):
                np.testing.assert_array_equal(native[key][:t+1],tr[key][:t+1])
            np.testing.assert_array_equal(native["action"][t,:,:11],tr["action"][t,:,:11])
            np.testing.assert_array_equal(native["action"][t,:,12:],tr["action"][t,:,12:])
            np.testing.assert_array_equal(native["death"][t],native["action"][t,:,11]>.5)
            row[name]["first_hour"] = risk_by_neighborhood(native,tr,t)
        args.output.write_text(json.dumps(out, indent=1)+"\n")
        print(seed, {k:round(v["mean_reward"],3) for k,v in row.items()}, flush=True)


if __name__=="__main__":
    main()
