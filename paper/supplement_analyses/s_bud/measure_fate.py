# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure the signals and death probability of each region of the bud, and follow detached cells.

Repeats the simulations of evidence/spatial-turnover/seeds.json and checks its counts. The death probability of
apex cells is read with the level of secA or secD rescaled. Writes fate_measurements.json, for Extended Data Fig. 5C-E.

    uv run --locked --group paper python paper/supplement_analyses/s_bud/measure_fate.py
"""
import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "protuberance_formation/mechanism/secad-move-train2"
TURNOVER = STUDY / "evidence/spatial-turnover"
sys.path.insert(0, str(TURNOVER))
sys.path.insert(0, str(STUDY / "evidence/seca-growth-response/four_input"))
from measure import count_regions, make_runner, regions, replay
from probe_checkpoint import death_logit

SCALES = np.linspace(.5, 1.5, 11)
REGIONS = ("sheet", "shaft", "lower_distal", "apex", "detached")


def tracked_survival(trace, detached, start, stop):
    """Track one incident detachment per life ID, even if that cell reattaches."""
    seen = set()
    survivors = np.zeros(25, int)
    for hour in range(start, stop):
        previous_ids = trace["life"][hour-1, trace["prev"][hour-1] & ~detached[hour-1]]
        current_ids = trace["life"][hour, detached[hour]]
        incident = set(map(int, np.intersect1d(previous_ids, current_ids))) - seen
        if not incident:
            continue
        seen.update(incident)
        assert hour + 24 < len(trace["life"])
        living = np.array(sorted(incident))
        for elapsed in range(25):
            t = hour + elapsed
            ids = trace["life"][t, trace["prev"][t]]
            assert np.isin(living, ids).all()
            survivors[elapsed] += len(living)
            dead = trace["life"][t, trace["death"][t]]
            living = living[~np.isin(living, dead)]
    assert survivors[0] == len(seen) and (np.diff(survivors) <= 0).all()
    return survivors.tolist()


def main(out):
    manifest = json.loads(replay.MANIFEST.read_text())
    assert manifest["key"] == "secad-move-train2" and manifest["training_seed"] == 2
    counts = json.loads((TURNOVER / "seeds.json").read_text())["seeds"]
    assert [r["seed"] for r in counts] == list(range(39400, 39448))
    run = make_runner()
    read = death_logit()
    probability = jax.jit(lambda obs: jax.nn.sigmoid(read(obs)))
    example = None
    rows, apex_by_seed = [], []
    for archived in counts:
        if "first24" not in archived:
            continue
        seed = archived["seed"]
        trace = run(seed, "native", 0, 256)
        start = int(np.flatnonzero(trace["height"] >= 4.05)[0]) + 1
        assert start == archived["start"]
        stop = start + 24
        assert count_regions(trace, start, stop) == archived["first24"]
        masks = regions(trace)
        if example is None:
            # First eligible snapshot in seed/time order with an elevated detached group.
            for t in range(start, stop):
                live = trace["prev"][t]
                positions = trace["before"][t]
                z = (9.75 - positions[:,0]) % 10.
                loose = masks["detached"][t]
                if np.count_nonzero(loose & (z > 2.5)) >= 3:
                    example = dict(seed=seed, hour=t, xz=np.column_stack((positions[live,1], z[live])).tolist(),
                                   detached=loose[live].tolist(), apex=masks["apex"][t,live].tolist())
                    break
        fields = {}
        for name in REGIONS:
            cells = trace["obs"][start:stop][masks[name][start:stop]]
            assert len(cells) == archived["first24"][name]["hours"]
            fields[name] = cells[:, [0,1,3]].sum(axis=0, dtype=float).tolist()
            if name == "apex":
                apex_by_seed.append(cells.copy())
        rows.append(dict(seed=seed, fields=fields,
                         survivors=tracked_survival(trace, masks["detached"], start, stop)))
        print("Verified replay", seed, flush=True)
    # Preserve the orientation when changing the magnitude of the broad gradient.
    # Each focal cell retains its other observed inputs in each challenge.
    gd = np.concatenate(apex_by_seed)[:, 3]
    quartiles = np.quantile(gd, [.25, .75])
    assert gd.min() > 0
    for row, obs in zip(rows, apex_by_seed, strict=True):
        padded = np.pad(obs, ((0, max(0, 1024-len(obs))), (0,0)), mode="edge")
        def summed(x):
            return float(np.asarray(probability(x))[:len(obs)].sum(dtype=float))
        short, broad = [], []
        for scale in SCALES:
            x = padded.copy()
            x[:,0] *= scale
            short.append(summed(x))
            risk = []
            for g in quartiles:
                x = padded.copy()
                x[:,1] *= scale
                x[:,3:6] *= (g / x[:,3])[:,None]
                risk.append(summed(x))
            broad.append(risk)
        row.update(short=short, broad=broad)
    result = dict(run=manifest["key"], training_seed=2, regions=REGIONS,
                  field_order=["secA", "secD", "gradD"], scales=SCALES.tolist(),
                  gradient_quartiles=quartiles.tolist(), example=example, rows=rows)
    assert len(rows) == 39 and example is not None
    out.mkdir(parents=True, exist_ok=True)
    (out / "fate_measurements.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
