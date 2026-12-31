# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Count detached cells when the death decision reads one fixed secA level instead of the level at the cell.

Each established bud of fate_measurements.json is repeated, and the replacement applies to its first 24 hours.
Writes pruning_measurements.json, for Extended Data Fig. 5E.

    uv run --locked --group paper python paper/supplement_analyses/s_bud/measure_pruning.py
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
from measure import membership, replay


def main(out):
    inputs = json.loads((HERE / "fate_measurements.json").read_text())
    assert inputs["field_order"][0] == "secA" and inputs["run"] == "secad-move-train2"
    counts = json.loads((TURNOVER / "seeds.json").read_text())["seeds"]
    archived = {row["seed"]: row for row in counts if "first24" in row}
    assert sorted(archived) == [row["seed"] for row in inputs["rows"]]
    # The common replacement is the cell-hour-weighted mean over the first
    # established day in native worlds. The same value applies in all forks.
    field_sum = sum(values[0] for row in inputs["rows"] for values in row["fields"].values())
    hours = sum(r["hours"] for row in archived.values() for r in row["first24"].values())
    level = field_sum / hours

    def change(index, action, obs, choose, live, key):
        fixed = choose(obs.at[...,0].set(level))
        return action.at[...,11].set(jnp.where(index == 0, fixed[...,11], action[...,11]))

    run = replay.build("reference", True, action_intervention=change, intervention_names=("fixed_A_for_death",))
    rooted = jax.jit(jax.vmap(lambda pos, live: membership(pos, live)[1]))
    results = []
    for seed, audit in archived.items():
        start, stop = audit["start"], audit["start"]+24
        window = slice(start, stop)
        native = run(seed, "native", 0, 256)
        changed = run(seed, "fixed_A_for_death", start, stop)
        for key in ("before", "prev", "life", "obs", "base_action"):
            np.testing.assert_array_equal(native[key][:start+1], changed[key][:start+1])
        for key in ("action", "death", "birth", "height"):
            np.testing.assert_array_equal(native[key][:start], changed[key][:start])
        np.testing.assert_array_equal(np.delete(native["action"][start], 11, axis=-1),
                                      np.delete(changed["action"][start], 11, axis=-1))
        means = []
        for trace in (native, changed):
            live = trace["prev"][window]
            unattached = live & ~np.asarray(rooted(trace["before"][window], live))
            means.append(float(unattached.sum(1).mean()))
        np.testing.assert_allclose(means[0]*24, audit["first24"]["detached"]["hours"])
        results.append(dict(seed=seed, mean_detached=means))
    out.mkdir(parents=True, exist_ok=True)
    (out / "pruning_measurements.json").write_text(json.dumps(dict(run=inputs["run"], secA_value=level, arms=["native","fixed"],
                                   hours=24, rows=results), allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
