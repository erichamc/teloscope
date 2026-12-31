# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Paired one-hour readouts of the learned division and death decisions."""
import json

import jax.numpy as jnp
import numpy as np

from replay import HERE, build
from shape_test import band_geometry, branches

WINDOWS = {"sheet": (0, 32), "outgrowth": (48, 72),
           "extension": (88, 112), "shape": (144, 176)}
# Scale one level at a time. Scaling a gradient also scales its dot and
# cross products. No perturbed reading is fed back into the trajectory.
SCALES = {
    "native": (1, 1, 1, 1), "half_A": (.5, 1, 1, 1),
    "double_A": (2, 1, 1, 1), "half_D": (1, .5, 1, 1),
    "double_D": (1, 2, 1, 1), "half_grad_A": (1, 1, .5, 1),
    "half_grad_D": (1, 1, 1, .5),
}


def probe(obs, choose):
    decisions = []
    for a, d, ga, gd in SCALES.values():
        scale = jnp.array([a, d, ga, gd, ga*gd, ga*gd], dtype=obs.dtype)
        decisions.append(choose(obs * scale)[..., 10:12])
    return jnp.stack(decisions, axis=-2)


def birth_budget(live, ready, requests, deaths):
    """Count daughters after death frees slots and surviving candidates compete."""
    vacancies = live.shape[-1] - (live & ~deaths).sum(axis=-1)
    candidates = (live & ready & requests & ~deaths).sum(axis=-1)
    return np.minimum(vacancies, candidates)


def region_counts(r, mask):
    actions = r["probe"][mask]
    ready = r["age"][mask] >= 21
    birth = r["birth"][mask]
    death = r["death"][mask]
    assert np.all(~birth | (ready & ~death & (actions[:, 0, 0] > .5)))
    return dict(live=int(mask.sum()), ready=int(ready.sum()),
                births=int(birth.sum()), deaths=int(death.sum()),
                unfilled=int((ready & ~death & (actions[:, 0, 0] > .5) & ~birth).sum()),
                field_sum=r["obs"][mask][:, :4].sum(axis=0, dtype=float).tolist(),
                requests=actions.sum(axis=0, dtype=int).tolist(),
                ready_requests=actions[ready].sum(axis=0, dtype=int).tolist())


def measure(r):
    live = r["prev"]
    np.testing.assert_array_equal(r["probe"][:, :, 0], r["action"][:, :, 10:12])
    np.testing.assert_array_equal(r["death"], r["action"][:, :, 11] > .5)
    ready = r["age"] >= 21
    requests = r["action"][:, :, 10] > .5
    deaths = r["death"]
    np.testing.assert_array_equal(birth_budget(live, ready, requests, deaths), r["births"])
    doubled = r["probe"][:, :, list(SCALES).index("double_A")] > .5
    direct_births = birth_budget(live, ready, doubled[..., 0], deaths)
    survival_births = birth_budget(live, ready, requests, doubled[..., 1])
    rows = {}
    for name, (start, stop) in WINDOWS.items():
        mask = np.zeros_like(live)
        mask[start:stop] = live[start:stop]
        rows[name] = region_counts(r, mask)
        rows[name]["births_doubled_A_division_only"] = int(direct_births[start:stop].sum())
        rows[name]["births_doubled_A_death_only"] = int(survival_births[start:stop].sum())
    tip = np.zeros_like(live)
    flank = np.zeros_like(live)
    for t in range(*WINDOWS["shape"]):
        bud = max(branches(r, t), key=len, default=[])
        if not len(bud):
            continue
        z = 9.75 - r["before"][t, bud, 0]
        if z.max() < 3.5:
            continue
        x = r["before"][t, bud, 1]
        center = np.angle(np.exp(2j*np.pi*x/10).mean())*10/(2*np.pi)
        tip[t, bud[z > z.max() - .5]] = True
        _, edges = band_geometry(r, t, bud, center)
        for idx, _ in edges:
            flank[t, idx] = True
    assert not (tip & flank).any()
    rows["tip"] = region_counts(r, tip)
    rows["flank"] = region_counts(r, flank)
    return rows


if __name__ == "__main__":
    run = build("reference", True, fate_probe=probe)
    results = {}
    for seed in (3, *range(1024, 1056)):
        results[seed] = measure(run(seed, "native", 0, 256))
        print("Measured", seed, flush=True)
    output = dict(windows=WINDOWS, scales=SCALES, decisions=["division_request", "death"],
                  seeds=results)
    (HERE / "evidence/phase-fates.json").write_text(json.dumps(output, indent=1) + "\n")
