# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Separate spatial secA feedback by shortage/excess and by native store process."""
import json
import sys

import jax.numpy as jnp
import numpy as np

from feedback_tests import metrics
from replay import HERE, build

CHANNELS = (4, 6, 8)
NAMES = ("source_uniform", "source_raise_poor", "source_lower_rich",
         "source_uniform_synthesis", "source_uniform_decay", "source_uniform_release")


def intervene(index, action, obs, choose, live, key):
    a = obs[..., 0]
    mean = jnp.sum(a * live) / jnp.maximum(1, live.sum())
    signal = jnp.where(index == 1, jnp.maximum(a, mean),
                       jnp.where(index == 2, jnp.minimum(a, mean), mean))
    changed = choose(obs.at[..., 0].set(signal))
    for head, ch in enumerate(CHANNELS):
        replace = ((index >= 0) & (index < 3)) | (index == 3 + head)
        action = action.at[..., ch].set(jnp.where(replace, changed[..., ch], action[..., ch]))
    return action


def flux(store, controls):
    p, k, u = np.moveaxis(controls, -1, 0)
    b = np.maximum(k + u, 1.e-8)
    retain = -np.expm1(-b) / b
    return u * (store * retain + p * ((1. - retain) / b))


def paired_flux(base, cf, t):
    live = base["prev"][t]
    s = base["store"][t, live, 0]
    controls = base["action"][t, live][:, CHANNELS]
    changed = cf["action"][t, live][:, CHANNELS]
    recorded = base["flux"][t, live, 0]
    np.testing.assert_allclose(flux(s, controls), recorded, atol=5.e-7)
    projected = flux(s, changed)
    np.testing.assert_allclose(projected, cf["flux"][t, live, 0], atol=5.e-7)
    a, _, _, _, dot, _ = base["obs"][t, live].T
    height = 9.75 - base["before"][t, live, 0]
    data = {}
    for ax, mask1 in (("poor", a < a.mean()), ("rich", a >= a.mean())):
        for geom, mask2 in (("all", a >= 0), ("flat", dot < 9), ("steep", dot >= 9),
                            ("high", height > 1.25), ("low", height <= 1.25)):
            m = mask1 & mask2
            if not np.any(m):
                continue
            swap = []
            for head in range(3):
                copy = controls.copy()
                copy[:, head] = changed[:, head]
                swap.append(float(np.sum(flux(s, copy)[m]-recorded[m])))
            data[ax+"/"+geom] = dict(n=int(m.sum()), sum_a=float(a[m].sum()),
                sum_flux=float(recorded[m].sum()), sum_change=float((projected-recorded)[m].sum()),
                per_head_sum=swap)
    data["mean_a"] = float(a.mean())
    return data


def focal_neighbours(r, t=96):
    """Closest pair to an ordinary elevated, below-mean cell and its preceding history."""
    v = r["prev"][t]
    a = r["obs"][t,:,0]
    elevated = 9.75 - r["before"][t,:,0] > 1.25
    candidates = np.flatnonzero(v & elevated & (a<a[v].mean()))
    if not len(candidates):
        return []
    # Median short level among qualifying cells controls selection of a single trace.
    i = candidates[np.argmin(np.abs(a[candidates]-np.median(a[candidates])))]
    relative = r["before"][t] - r["before"][t,i]
    relative[:,1] = (relative[:,1]+5.) % 10. - 5.
    eligible = v.copy()
    eligible[i] = False
    j = np.argmin(np.where(eligible,np.linalg.norm(relative,axis=1),np.inf))
    ids = r["life"][t,[i,j]]
    rows = []
    for h in range(t-8,t+9,2):
        pair = []
        for k in ids:
            matches = np.flatnonzero(r["prev"][h] & (r["life"][h]==k))
            if not matches.size:
                continue
            slot = matches[0]
            pair.append(dict(id=int(k), pos=r["before"][h,slot].tolist(),
                a=float(r["obs"][h,slot,0]), dot=float(r["obs"][h,slot,4]),
                store=float(r["store"][h,slot,0]), q=float(r["flux"][h,slot,0]),
                die=bool(r["death"][h,slot]), divide=bool(r["birth"][h,slot])))
        rows.append(dict(hour=h,pair=pair))
    return rows


def run(actor):
    replay = build(actor, True, action_intervention=intervene, intervention_names=NAMES)
    records = []
    for seed in range(1632,1640):
        base = replay(seed, "native", 0,256)
        rec = dict(seed=seed, native=metrics(base), matched={}, paths=focal_neighbours(base))
        for t in (48,96,160):
            cf = replay(seed, NAMES[0],t,t+1)
            np.testing.assert_array_equal(base["life"][:t+1],cf["life"][:t+1])
            rec["matched"][t] = paired_flux(base, cf, t)
        for cond in NAMES:
            rec[cond] = metrics(replay(seed,cond,0,256))
        records.append(rec)
        print(seed, [round(rec[c]["score"],3) for c in ("native", *NAMES)],flush=True)
    (HERE / f"feedback_source_dev_{actor}.json").write_text(json.dumps(records,indent=1)+"\n")


if __name__ == "__main__":
    run(sys.argv[1])
