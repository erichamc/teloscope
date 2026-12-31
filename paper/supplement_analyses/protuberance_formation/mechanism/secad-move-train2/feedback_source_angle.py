# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Change alignment and sensed concentration in the same cell and store."""
import json
import argparse

import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS, flux
from feedback_summary import estimate
from replay import HERE, build


def probe(obs, choose):
    indices = jnp.array(CHANNELS)
    controls = [choose(obs)[..., indices]]
    product = obs[..., 2] * obs[..., 3]
    side = jnp.where(obs[..., 5] < 0, -1., 1.)
    for dot, cross in ((0. * product, side * product), (product, 0. * product)):
        geometry = obs.at[..., 4].set(dot).at[..., 5].set(cross)
        for step in (0., 1.):
            controls.append(choose(geometry.at[..., 0].add(step))[..., indices])
    return jnp.stack(controls, axis=-2)


SCALES = {"both_full": (1., 1.), "short_weak": (.25, 1.),
          "long_weak": (1., .25), "both_weak": (.25, .25)}


def strength_probe(obs, choose):
    parts = []
    for short, long in SCALES.values():
        scaled = obs.at[..., 2].multiply(short).at[..., 3].multiply(long)
        # probe reconstructs dot and signed area at the scaled lengths.
        group = probe(scaled, choose)
        parts.append(group[..., 1:, :])
    original = choose(obs)[..., jnp.array(CHANNELS)]
    return jnp.concatenate([original[..., None, :], *parts], axis=-2)


def strength_test():
    replay = build("reference", True, fate_probe=strength_probe)
    replay(3, "native", 0, 256)
    rows = []
    for seed in range(1840, 1872):
        batch = replay(seed, "native", 0, 256)
        live = batch["prev"][96]
        obs = batch["obs"][96, live]
        amount = flux(batch["store"][96, live, 0, None], batch["probe"][96, live])
        np.testing.assert_allclose(amount[:, 0], batch["flux"][96, live, 0], atol=5e-7)
        product = obs[:, 2] * obs[:, 3]
        mask = (obs[:, 0] < obs[:, 0].mean()) & (product >= 9) & (product < 144)
        results = {}
        for k, key in enumerate(SCALES):
            block = amount[mask, 1 + 4*k:5 + 4*k]
            for j, angle in enumerate(("perpendicular", "parallel")):
                delta = block[:, 2*j+1] - block[:, 2*j]
                results[f"{key}_{angle}"] = float(delta.sum(dtype=float))
        rows.append(dict(seed=seed, cells=int(mask.sum()), changes=results))
    n = [r["cells"] for r in rows]
    summary = {key: estimate([r["changes"][key] for r in rows], n) for key in rows[0]["changes"]}
    for angle in ("perpendicular", "parallel"):
        for group in ("short_weak", "long_weak", "both_weak"):
            summary[f"{group}_minus_full_{angle}"] = estimate(
                [r["changes"][f"{group}_{angle}"] - r["changes"][f"both_full_{angle}"] for r in rows], n)
    (HERE/"evidence/feedback-source-strength.json").write_text(
        json.dumps(dict(episodes=rows, cells=sum(n), summary=summary), indent=1) + "\n")
    print(sum(n), summary)


def run():
    replay = build("reference", True, fate_probe=probe)
    replay(3, "native", 0, 256)  # Check the unaltered archived reward and peak.
    rows = []
    for seed in range(1808, 1840):
        batch = replay(seed, "native", 0, 256)
        t = 96
        live = batch["prev"][t]
        obs = batch["obs"][t, live]
        store = batch["store"][t, live, 0]
        controls = batch["probe"][t, live]
        amount = flux(store[:, None], controls)
        np.testing.assert_allclose(amount[:, 0], batch["flux"][t, live, 0], atol=5e-7)
        eligible = (obs[:, 0] < obs[:, 0].mean()) & (obs[:, 2] * obs[:, 3] >= 9.)
        perpendicular = (amount[:, 2] - amount[:, 1])[eligible]
        parallel = (amount[:, 4] - amount[:, 3])[eligible]
        # Margin larger than the native flux verification tolerance.
        tol = 1e-6
        rows.append(dict(seed=seed, cells=int(eligible.sum()),
                         perpendicular=float(perpendicular.sum(dtype=float)),
                         parallel=float(parallel.sum(dtype=float)),
                         difference=float((parallel-perpendicular).sum(dtype=float)),
                         negative_to_positive=int(((perpendicular < -tol) & (parallel > tol)).sum()),
                         positive_to_negative=int(((perpendicular > tol) & (parallel < -tol)).sum())))
    n = [row["cells"] for row in rows]
    summary = {k: estimate([row[k] for row in rows], n)
               for k in ("perpendicular", "parallel", "difference", "negative_to_positive", "positive_to_negative")}
    path = HERE / "evidence/feedback-source-angle.json"
    path.write_text(json.dumps(dict(episodes=rows, cells=sum(n), summary=summary), indent=1) + "\n")
    print(sum(n), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strength", action="store_true", help="Cross angle with both gradient lengths")
    if parser.parse_args().strength:
        strength_test()
    else:
        run()
