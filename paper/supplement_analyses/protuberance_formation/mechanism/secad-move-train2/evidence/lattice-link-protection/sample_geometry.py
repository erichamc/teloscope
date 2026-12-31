# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Sample the secA level and gradient of the four neighborhoods of Figure 3I in the lattice model.

Writes geometry_readings.npz. The example cells and the binned counts are checked against panel_h_data.json.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/lattice-link-protection/sample_geometry.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

import panel_h as model

HERE = Path(__file__).resolve().parent
NAMES = ("End", "Edge", "Interior", "Link")


def canonical(bits):
    """Rotation- and reflection-invariant six-site occupancy signature."""
    ring = tuple(bits)
    return min(s[i:] + s[:i] for s in (ring, ring[::-1]) for i in range(6))


def site_rings(lat):
    # Order by angle: right, upper right, upper left, left, lower left, lower right.
    # Two appended occupancy values represent empty space and the basal sheet.
    rings = []
    for i in range(lat.n):
        r, c = divmod(i, lat.W)
        o = 0 if r % 2 else -1
        indices = []
        for dr, dc in ((0,1), (1,o+1), (1,o), (0,-1), (-1,o), (-1,o+1)):
            rr, cc = r+dr, c+dc
            if rr <= 0:
                indices.append(lat.n+1)
            elif rr < lat.R and 0 <= cc < lat.W:
                indices.append(rr*lat.W+cc)
            else:
                indices.append(lat.n)
        rings.append(indices)
    return np.asarray(rings)


def main(out):
    ref = json.loads((HERE / "panel_h_data.json").read_text())
    lookup = {}
    for i, sample in enumerate(ref["example"]["types"]):
        neighbors = sorted(sample["neighbours"], key=lambda v: np.arctan2(v["dy"], v["dx"]))
        lookup[canonical([v["kind"] != 0 for v in neighbors]), sample["cut_off_if_dies"] > 0] = i
    assert len(lookup) == len(NAMES)
    powers = 2**np.arange(6)
    classes = np.array([[lookup.get((canonical((k & powers) > 0), link), -1)
                         for link in (False, True)] for k in range(64)])
    lat = model.Lattice(3)
    rings = site_rings(lat)
    def snapshot(g, gv):
        ids = np.flatnonzero(gv[lat.W:]) + lat.W
        linked = np.array(lat.dependents(g))[ids] > 0
        signature = np.r_[gv, 0, 1][rings[ids]] @ powers
        a, gx, gy = lat.seca(gv)
        points = np.column_stack((a[ids]/model.U0, np.hypot(gx[ids],gy[ids])/model.U1))
        return points, linked, classes[signature, linked.astype(int)]

    g, gv = lat.new_bud()
    rng = model.Mulberry32(4000 + ref["example"]["seed"])
    for _ in range(ref["example"]["hour"]):
        lat.step(g, gv, rng, .03)
    points, _, kinds = snapshot(g, gv)
    for i, sample in enumerate(ref["example"]["types"]):
        expected = np.array([sample["level"], sample["gradient"]])
        assert np.any(np.all(np.abs(points[kinds == i] - expected) < .0055, axis=1))

    rows, counts, links = [], np.zeros(model.NX*model.NY, int), np.zeros(model.NX*model.NY, int)
    for seed in range(7000, 7100):
        g, gv = lat.new_bud()
        rng = model.Mulberry32(seed)
        for hour in range(1, model.HOURS+1):
            lat.step(g, gv, rng, .03)
            if hour % 6:
                continue
            points, linked, kinds = snapshot(g, gv)
            idx = np.minimum((points / [model.XMAX, model.YMAX] * [model.NX, model.NY]).astype(int),
                             [model.NX-1, model.NY-1])
            bins = idx[:,1]*model.NX + idx[:,0]
            counts += np.bincount(bins, minlength=counts.size)
            links += np.bincount(bins[linked], minlength=links.size)
            keep = kinds >= 0
            rows.append(np.column_stack((kinds[keep], points[keep])))
    np.testing.assert_array_equal(counts, ref["plane"]["cells"])
    np.testing.assert_array_equal(links, ref["plane"]["load_bearing"])
    values, weights = np.unique(np.concatenate(rows), axis=0, return_counts=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "geometry_readings.npz", names=NAMES, kind=values[:,0].astype(int),
                        points=values[:,1:], count=weights)
    for i, name in enumerate(NAMES):
        mask = values[:,0] == i
        print(name, weights[mask].sum(), values[mask,1:].min(0), values[mask,1:].max(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
