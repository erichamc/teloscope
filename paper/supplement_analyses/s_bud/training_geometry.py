# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure the height, number of attached buds and position of the dominant apex in 48 simulations.

The simulations are those of evidence/spatial-turnover/seeds.json. Writes training_geometry.npz, for
Extended Data Fig. 5B. Its flat_score, the reward of a flat living sheet, is the reference line of panel A.

    uv run --locked --group paper python paper/supplement_analyses/s_bud/training_geometry.py
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import jax.numpy as jnp
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
TURNOVER = HERE.parent / "protuberance_formation/mechanism/secad-move-train2/evidence/spatial-turnover"
sys.path.insert(0, str(TURNOVER))
from measure import CENTERS, make_runner, replay


def shape(pos, alive, base, size, params):
    """Count distinct attached protrusions cut at two units above the native sheet."""
    depth = (base[0, 0] - pos[alive, 0]) % size
    x = pos[alive, 1]
    empty = (0, np.nan, np.nan, np.nan, 0)
    if not x.size:
        return empty
    width = 10.
    base_dx = (x[:, None] - base[:, 1] + width / 2) % width - width / 2
    dx = (x[:, None] - x + width / 2) % width - width / 2
    near = dx**2 + (depth[:, None] - depth)**2 <= params.connection_distance**2
    root = (depth > 0) & (base_dx**2 + depth[:, None]**2 <= params.connection_distance**2).any(axis=1)
    _, labels = connected_components(near, directed=False)
    attached = np.isin(labels, labels[root])
    surface = np.where(attached[:, None] & (np.abs(base_dx) <= .5 * (params.cell_diameter + 1e-6)),
                       depth[:, None], 0.).max(axis=0)
    sheet = np.median(np.maximum(params.cell_diameter, surface))
    high = attached & (depth - sheet >= 2)
    if not high.any():
        return 0, np.nan, np.nan, np.nan, int(attached.sum())
    _, branches = connected_components(near[high][:, high], directed=False)
    tips, aspects, heights = [], [], []
    for label in np.unique(branches):
        members = branches == label
        xs = x[high][members]
        depths = depth[high][members]
        height = max(depths) - sheet
        # Retain branches that qualify for the established-bud endpoint.
        if height < 4.05:
            continue
        apex = xs[np.argmax(depths)]
        span = np.ptp((xs - apex + width / 2) % width - width / 2) + params.cell_diameter
        tips.append(apex)
        aspects.append(height / span)
        heights.append(height)
    if not tips:
        return 0, np.nan, np.nan, np.nan, int(attached.sum())
    top = np.argmax(heights)
    # Mean nearest other apex distance along the periodic sheet.
    spacing = np.nan
    if len(tips) > 1:
        tips = np.asarray(tips)
        distances = np.abs((tips[:, None] - tips + width / 2) % width - width / 2)
        np.fill_diagonal(distances, np.inf)
        spacing = distances.min(axis=1).mean()
    return len(tips), tips[top], spacing, aspects[top], int(attached.sum())


def main(out):
    manifest = json.loads(replay.MANIFEST.read_text())
    cfg = json.loads((replay.REPO / manifest["artifact"] / "configs/experiment.json").read_text())
    params = SimpleNamespace(**cfg["rewards"]["terms"]["rod"]["params"])
    assert cfg["types"]["Base"]["initial_placement"]["min"][0] == 9.75
    base = np.column_stack([np.full_like(CENTERS, 9.75), CENTERS])
    archive = json.loads((TURNOVER / "seeds.json").read_text())["seeds"]
    seeds = [r["seed"] for r in archive]
    assert seeds == list(range(39400, 39448))
    saved, _ = replay.load_policy(load_params=False)
    # Intact, flat strip of two uniform rows spans every basal column and has
    # enough living cells to saturate the viability term.
    flat = np.vstack([base - [h, 0.] for h in (.5, 1.)])
    alive = np.ones((1, len(flat)), bool)
    score, h = replay.metric_function(saved.experiment_config)(
        tuple(map(jnp.asarray, (flat[None], alive, base[None], np.ones((1,len(base)),bool), alive))))
    np.testing.assert_allclose([score[0], h[0]], [.2, 0.], atol=1e-6)
    run = make_runner()
    heights, morphology = [], []
    for record in archive:
        r = run(record["seed"], "native", 0, 256)
        h = r["height"]
        hits = np.flatnonzero(h >= 4.05)
        assert record["start"] == (int(hits[0] + 1) if hits.size else 256)
        if "arms" in record:
            assert record["arms"]["native"]["six"] == int(max(h) >= 6)
        at = int(np.argmax(h))
        pos, alive = r["pos"][at], r["alive"][at]
        shape_result = shape(pos, alive, base, 10, params)
        assert (shape_result[0] >= 1) == bool(hits.size)
        morphology.append(shape_result)
        heights.append(h)
        if record["seed"] == seeds[0]:
            # First world in seed order, whether successful or not.
            example = np.column_stack([pos[alive, 1], (base[0,0] - pos[alive, 0]) % 10])
            example_hour = at + 1
        print(record["seed"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "training_geometry.npz", seed=seeds, height=np.stack(heights),
                        morphology=np.stack(morphology), example=example, example_hour=example_hour,
                        run="7opnc50y", flat_score=float(score[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
