# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Export the smaller bud around cell 203 from the matched seed-3 trajectories."""
from shape_test import branches, choose
from confirm import CENTERS, dx, sector

import json
import numpy as np
from replay import HERE, SHAPE_CONDITIONS, build

FOCAL = 203
DAUGHTER = 276


def export(rollout, hours):
    frames = {}
    for t in hours:
        y, x = rollout["before"][t].T
        local_x = (x - 1.1 + 5) % 10 - 5
        z = 9.75 - y
        mask = rollout["prev"][t] & (abs(local_x) < 1.25)
        cells = []
        for i in np.flatnonzero(mask):
            cells.append(dict(id=int(rollout["life"][t,i]), parent=int(rollout["parent"][t,i]),
                              x=round(float(local_x[i]),4), height=round(float(z[i]),4),
                              dies=bool(rollout["death"][t,i])))
        frames[t] = cells
    return frames


def export_lineage():
    run = build("reference", True, local_challenge=True)
    native = run(3,"native",0,256)
    export_outgrowth(native)
    rescue = run(3,"protect_rival",96,128,1.1)
    np.testing.assert_array_equal(native["before"][:97], rescue["before"][:97])
    first = export(native, (96,106,128))
    second = export(rescue, (96,112,128))
    assert any(c["id"] == FOCAL and c["dies"] for c in first[106])
    assert not np.any(native["prev"][107] & (native["life"][107] == FOCAL))
    assert not np.any(rescue["prev"][111] & (rescue["life"][111] == DAUGHTER))
    for t in (112, 128):
        assert any(c["id"] == DAUGHTER and c["parent"] == FOCAL for c in second[t])
        assert any(c["id"] == FOCAL for c in second[t])
    for frames, count in ((first,0),(second,30)):
        assert sum(c["height"]>1.25 for c in frames[128]) == count
    (HERE/"evidence/card-lineage.json").write_text(json.dumps(
        dict(seed=3,center=1.1,focal=FOCAL,daughter=DAUGHTER,native=first,rescue=second),indent=2)+"\n")


def export_outgrowth(rollout):
    """Early movie frames, with stable parentage and measured raised components."""
    founders = rollout["life"][0, rollout["prev"][0]]
    parents = rollout["life"][:22][rollout["birth"][:22]]
    assert len(founders) == 20 and np.isin(founders, parents).all()
    frames = {}
    for t in (3, 13, 22, 64):
        slots = np.flatnonzero(rollout["prev"][t])
        y, x = rollout["before"][t, slots].T
        raised = branches(rollout, t)
        if t == 64:
            assert sorted(map(len, raised)) == [5, 5]
        frames[t] = dict(x=x.tolist(), height=(9.75-y).tolist(),
                         ids=rollout["life"][t, slots].tolist(),
                         parents=rollout["parent"][t, slots].tolist(),
                         raised_ids=[rollout["life"][t, b].tolist() for b in raised])
    path = HERE / "evidence/outgrowth-frames.json"
    path.write_text(json.dumps(frames, separators=(",", ":")) + "\n")


def export_shape():
    run = build("reference", True, shape_challenge=True)
    baseline = run(3, "native", 0, 256)
    center = float(CENTERS[np.argmax([sector(baseline,128,c).sum() for c in CENTERS])])
    initial = choose(baseline, 128, center)
    examples = {}
    for condition in ("native", *SHAPE_CONDITIONS, "no_birth", "no_death"):
        trial = baseline if condition == "native" else run(3, condition, 128, 160, center)
        previous = set(trial["life"][128,initial].tolist())
        for hour in range(128,161):
            components = branches(trial, hour)
            bud = max(components, key=lambda b: len(previous.intersection(trial["life"][hour,b])), default=[])
            if not len(bud) or not previous.intersection(trial["life"][hour,bud]):
                break
            previous = set(trial["life"][hour,bud].tolist())
            if hour in (128, 144, 160):
                y,x = trial["before"][hour,bud].T
                examples.setdefault(condition,{})[hour] = dict(x=dx(x,center).tolist(),
                    z=(9.75-y).tolist(),v=trial["vel"][hour,bud].tolist())
    (HERE/"evidence/shape/example.json").write_text(json.dumps(examples,separators=(",",":")))


if __name__ == "__main__":
    export_lineage()
    export_shape()
