# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A physical one-hour secD release interruption with a same-state fate readout.

At the start of hour 96 pick the sector containing the most elevated A cells.
Turn off only secD release by elevated cells within the sector for one step.
Classify recipients by periodic distance between their centers before release.
The analysis stops at the following death decisions, before their consequences.
"""
import json

import numpy as np

from replay import HERE, build

T = 96


def periodic(v):
    return (v + 5) % 10 - 5


def measurement(native, changed):
    for field in ("before", "life", "prev"):
        np.testing.assert_array_equal(native[field][:T+2],changed[field][:T+2])
    for field in ("death", "birth"):
        np.testing.assert_array_equal(native[field][:T+1],changed[field][:T+1])
    active = native["prev"][T]
    position = native["before"][T]
    src = active & (native["action"][T,:,9]!=changed["action"][T,:,9])
    if not src.any():
        return {}
    assert np.all(changed["action"][T,src,9]==0)
    np.testing.assert_array_equal(changed["flux"][T,:,0],native["flux"][T,:,0])
    # Death and division can recycle a source slot after deposition. Identify
    # donors and recipients by living identity at both observations. Measure
    # proximity in the last common pre-action geometry for all sources.
    ids = native["life"][T+1]
    prev_ids = native["life"][T]
    live = native["prev"][T+1] & active & (ids == prev_ids)
    donor = src & live
    release = changed["flux"][T,:,1]-native["flux"][T,:,1]
    emit = src & (release < -1e-6)
    if not emit.any():
        return {}
    dmin = np.sqrt((periodic(position[:,None,:]-position[None,emit,:])**2).sum(2).min(1))
    masks = dict(donor=donor, touching_other=~donor&(dmin<=.75),
                 near_other=~donor&(dmin>.75)&(dmin<=1.75),
                 far_other=~donor&(dmin>1.75))
    fields = native["obs"][T+1]
    delta = changed["obs"][T+1] - fields
    np.testing.assert_array_equal(delta[live,0],np.zeros(live.sum()))
    np.testing.assert_array_equal(delta[live,2],np.zeros(live.sum()))
    before = native["death"][T+1]
    after = changed["death"][T+1]
    groups = {}
    for k, mask in masks.items():
        v = mask & live
        groups[k] = dict(n=int(v.sum()), delta_d=float(delta[v,1].sum(dtype=float)),
                         delta_slope=float(delta[v,3].sum(dtype=float)),
                         delta_dot=float(delta[v,4].sum(dtype=float)),
                         new_death=int((v&after&~before).sum()), saved=int((v&before&~after).sum()),
                         baseline_death=int((v&before).sum()))
    examples = []
    for i in np.flatnonzero(live & masks["touching_other"] & (before!=after)):
        distance = np.sqrt((periodic(position-position[i])**2).sum(1))
        j = int(np.argmin(np.where(emit, distance, np.inf)))
        history = []
        for t in range(T-2,T+2):
            if not native["prev"][t,i] or native["life"][t,i] != ids[i]:
                continue
            history.append(dict(hour=t, native_obs=native["obs"][t,i].tolist(),
                                knockdown_obs=changed["obs"][t,i].tolist(),
                                native_death=bool(native["death"][t,i]),
                                knockdown_death=bool(changed["death"][t,i])))
        examples.append(dict(recipient=int(ids[i]), nearest_source=int(prev_ids[j]),
                             distance=float(distance[j]), released=float(-release[j]), history=history))
    return dict(sources=int(emit.sum()), secretion_lost=float(-release[emit].sum()),
                groups=groups, touching_changed=examples)


def main():
    run = build("reference", True, patch_tests=True)
    rows = {}
    for seed in range(1504, 1536):
        native = run(seed, "native", 0, 256)
        live = native["prev"][T]
        y,x = native["before"][T].T
        choices = np.arange(.25,10,.5)
        eligible = np.array([(live & (9.75-y>1.25) & (np.abs(periodic(x-c))<1.25)).sum()
                             for c in choices])
        center = float(choices[eligible.argmax()])
        changed = run(seed,"no_patch_D",T,T+1,center)
        rows[seed] = measurement(native, changed)
        print(seed, rows[seed].get("sources"), flush=True)
        (HERE/"feedback_fate_patch.json").write_text(json.dumps(rows, indent=1)+"\n")


if __name__=="__main__":
    main()
