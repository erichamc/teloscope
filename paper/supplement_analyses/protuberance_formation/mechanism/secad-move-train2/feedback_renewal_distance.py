# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Describe the spatial separation of same-hour, capacity-dependent births.

Nearest death distance uses pre-action positions on both periodic world axes.
This is a secondary description of native allocation. No death is assigned as
the unique cause of any particular daughter's admission.
"""
import json

import numpy as np

from feedback_renewal import START, STOP
from replay import HERE, build


def periodic_distance(a, b):
    delta = (a - b + 5.) % 10. - 5.
    return np.linalg.norm(delta, axis=-1)


def trajectory(r, t, parent_slot, death_slot):
    life = r["life"]
    parent_id = life[t, parent_slot]
    death_id = life[t, death_slot]
    new = r["prev"][t+1] & ~np.isin(life[t+1], life[t, r["prev"][t]])
    daughter = np.flatnonzero(new & (r["parent"][t+1] == parent_id))
    assert len(daughter) == 1
    daughter_id = life[t+1, daughter[0]]
    pos = r["before"][t]
    near = periodic_distance(pos, pos[parent_slot])
    near[~r["prev"][t] | (np.arange(len(pos)) == parent_slot)] = np.inf
    neighbor_id = life[t, np.argmin(near)]
    ids = [int(i) for i in (parent_id, daughter_id, death_id, neighbor_id)]
    rows = []
    for hour in range(t-2, t+5):
        values = []
        for ident in ids:
            slots = np.flatnonzero(r["prev"][hour] & (life[hour] == ident))
            if not len(slots):
                values.append(None)
                continue
            i = slots[0]
            values.append(dict(yx=r["before"][hour,i].round(3).tolist(),
                               age=float(r["age"][hour,i]), divide=bool(r["birth"][hour,i]),
                               die=bool(r["death"][hour,i])))
        rows.append(dict(hour=hour, cells=values))
    return dict(hour=t, ids=ids, roles=["admitted_parent", "daughter", "nearest_death", "nearest_prebirth_neighbor"],
                records=rows)


def main():
    run = build("reference", True)
    result = {}
    for stage,seeds in (("development",range(1680,1688)),("confirmation",range(1696,1728))):
        rows = {}
        example = None
        for seed in seeds:
            r = run(seed, "native", 0, 256)
            counts = dict(admissions=0, nearest_beyond_contact=0, nearest_beyond_three_diameters=0)
            for t in range(START, STOP):
                parents = np.flatnonzero(r["birth"][t])
                ordered = parents[np.argsort(r["life"][t,parents])]
                marginal = ordered[128-int(r["prev"][t].sum()):]
                if not len(marginal):
                    continue
                death = np.flatnonzero(r["death"][t])
                pos = r["before"][t]
                dist = periodic_distance(pos[marginal,None,:],pos[None,death,:])
                nearest = dist.min(axis=1)
                counts["admissions"] += len(marginal)
                counts["nearest_beyond_contact"] += int((nearest > .55).sum())
                counts["nearest_beyond_three_diameters"] += int((nearest > 1.5).sum())
                if example is None:
                    example = dict(seed=seed, selection="First marginal parent in first qualifying seed and hour.",
                                   distance=float(nearest[0]),**trajectory(r,t,marginal[0],death[dist[0].argmin()]))
            rows[seed] = counts
        result[stage] = dict(rows=rows, example=example)
    (HERE/"feedback_renewal_distance.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    main()

