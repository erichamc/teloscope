# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Label the edge cells of the buds in confirmation.npz, for Figure 3G, H.

Edge cells are the two outermost cells of each half-unit band of the bud between 1.5 and 3 units above the
base. The simulations are repeated and checked against confirmation.npz. Writes edge_cell_labels.npz.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/seca-growth-response/four_input/measure_edge_cells.py
"""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import replay
from probe_checkpoint import rooted_links
from shape_test import band_geometry, branches


def main(out):
    with np.load(HERE / "confirmation.npz") as data:
        ids, observations, linking = data["ids"], data["obs"], data["link"]
    edge = np.zeros(len(ids), bool)
    eligible = np.zeros_like(edge)
    run = replay.build("reference", True)
    for seed in np.unique(ids[:, 0]):
        trace = run(int(seed), "native", 0, 256)
        for hour in np.unique(ids[ids[:, 0] == seed, 1]):
            rows = np.flatnonzero((ids[:, 0] == seed) & (ids[:, 1] == hour))
            slots = ids[rows, 2]
            pos = trace["before"][hour]
            lost, attached = rooted_links(pos, trace["prev"][hour])
            np.testing.assert_array_equal(slots, np.flatnonzero(attached & (((9.75-pos[:, 0]) % 10) > 1.5)))
            np.testing.assert_array_equal(trace["obs"][hour, slots], observations[rows])
            np.testing.assert_array_equal(lost[slots] > 0, linking[rows])
            bud = max(branches(trace, hour), key=len, default=[])
            if not len(bud):
                continue
            z = 9.75 - pos[bud, 0]
            if z.max() < 3.5:
                continue
            center = np.angle(np.exp(2j*np.pi*pos[bud, 1]/10).mean())*10/(2*np.pi)
            _, sides = band_geometry(trace, hour, bud, center)
            edge[rows] = np.isin(slots, [slot for slot, side in sides])
            for low in (1.5, 2., 2.5):
                band = bud[(z >= low) & (z < low + .5)]
                if len(band) >= 2:
                    eligible[rows] |= np.isin(slots, band)
        print("Matched seed", seed, flush=True)
    assert not (edge & ~eligible).any()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "edge_cell_labels.npz", ids=ids, edge=edge, eligible=eligible)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
