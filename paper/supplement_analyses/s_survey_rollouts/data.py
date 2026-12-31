# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Join measurements by artifact identity and preserve the world-level samples."""
import csv
import json
import runpy
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
CATALOG = PAPER.parents[1]

GRID = PAPER / "survey_task_grid"
TRAJ = PAPER / "survey_trajectory_grid"
SCORES = PAPER / "survey_reward_normalization"
sys.path.insert(0, str(PAPER / "survey_mechanisms"))
from atlas import ENDPOINTS as FIGURE_TASKS, printed  # noqa: E402  the tasks of Figure 4; the sources below also hold rod growth
sys.path.insert(0, str(GRID))
import rollout_store as store
WINNERS = GRID / "symmetry_breaking_best_seeds.json"
WORLD_SEEDS = tuple(range(67201, 67225))

# Ordinal within the audited, named endpoint dictionary; names are verified by prefix.
ENDPOINTS = {
    "001": ("Nearby cells, weighted by cue level", "Cue-weighted neighbors"),
    "002": ("Cells in both target neighborhoods", "Cells on target (%)"),
    "003": ("Like-type share", "Like neighbors (%)"),
    "004": ("Core–shell pairs", "Shell farther out (%)"),
    "009": ("Dipole share", "Dipole share (%)"),
    "014": ("Niche-hours with exactly one", "Single organizer (%)"),
    "017": ("Isolated spot cells", "Isolated cells"),
    "023": ("Equivalent patch radius", "Patch radius (units)"),
    "025": ("Absolute fate imbalance", "Imbalance (cells)"),
    "032": ("Colony size", "Colony size (cells)"),
    "101": ("Regional fate-count error", "Zone error (cells)"),
    "102": ("Long-to-short axis ratio", "Aspect ratio"),
    "104": ("Error from target concentration", "Gradient RMSE"),
    "105": ("Cycles with both halves", "In-phase cycles (%)"),
    "108": ("Native directed wave power", "Directed wave power"),
    "109": ("Distance to source", "Cue distance (units)"),
    "110": ("Selected common delay", "Relay delay (h)"),
    "123": ("Target cells remaining", "Final target cells"),
}


def read(path):
    return json.loads(path.read_text())


def interval(values):
    values = np.asarray(values, float)
    assert np.isfinite(values).all() and len(values) > 1
    return t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values))


def neighborhood_counts(trace, experiment):
    """Mean living cells within the outer (isolation) radius of group sizing, including self."""
    import sys
    sys.path.insert(0, str(TRAJ))
    import metrics
    params = metrics.term_params(experiment, "size_limited_group_global")
    assert params["target_size"] == 6
    name = Path(trace["rollout"]).name
    entry = store.index()[name]
    with np.load(store.rollout(CATALOG / "paper" / entry["cache"] / name)) as arrays:
        positions, alive = arrays["populations/A/pos"], arrays["populations/A/alive"].astype(bool)
    def count(radius):
        return [(metrics.distances(p[a], p[a], experiment["world"]) <= radius).sum(1).mean()
                for p, a in zip(positions, alive)]
    # The inner count must reproduce the stored panel A trace.
    np.testing.assert_allclose(count(params["core_radius"]), trace["values"], rtol=1e-6)
    return count(params["isolation_radius"])


def task_worlds(case, artifact):
    # The world-level measurements are independent of the three training replicates.
    with (HERE / "world_measurements.csv").open() as stream:
        records = [row for row in csv.DictReader(stream) if row["survey"] == case]
    assert {r["artifact"] for r in records} == {artifact}
    assert tuple(int(r["world"]) for r in records) == WORLD_SEEDS
    definition, = {r["outcome"] for r in records}
    if case == "020":
        title = "Domain match (%)"
    else:
        prefix, title = ENDPOINTS[case]
        assert definition.startswith(prefix)
    return [(int(r["world"]), float(r["native_score"]), float(r["value"]))
            for r in records], title, definition


def load():
    from collections import defaultdict
    grid = read(GRID/"survey_task_grid_centered.json")
    panels = {r["survey"]: r for r in grid["panels"] if not r.get("placeholder")}
    panels.update({r["survey"]: r for r in read(WINNERS)["panels"]})
    panels = {case: panels[case] for case in FIGURE_TASKS}
    legends = read(GRID/"progression_frames.json")
    traj = read(TRAJ/"survey_trajectory_grid.json")
    controls = {(r["survey"],r["seed"]):r for r in read(HERE/"training_batches.json")}
    scores = read(SCORES/"normalized_seed_scores.json")
    reference_bounds, reference_rows = runpy.run_path(str(SCORES/"generate.py"))["normalize"](read(SCORES/"inputs.json"))
    assert reference_bounds == scores["bounds"] and reference_rows == scores["records"]
    norms = {(r["survey"],r["seed"]):r for r in scores["records"]}
    relay_first = read(HERE / "relay_controls.json")
    relay_final = {r["seed"]:r["training_global_reward"]["episode_values"] for r in traj["selection"]["runs"] if r["survey"]=="110"}
    # Runs pinned by the trajectory grid: their final scores are checked against its selection.
    pinned = {(r["survey"], r["seed"]): r for r in traj["selection"]["runs"]
              if r["survey"] in traj["selection"]["directional_runs"]["tasks"]}
    data = defaultdict(dict)
    for x in traj["series"]:
        case, seed = x["survey"], x["training_seed"]
        if case not in FIGURE_TASKS:
            continue
        key = (case,seed)
        artifact_path = Path(x["artifact"])
        artifact = artifact_path.name
        cfg = read(store.run_folder(artifact_path)/"configs/experiment.json")
        assert all(not c.get("init_params_path") for c in cfg["types"].values() if c.get("trainable"))
        if case == "110":
            first = next(row["first"] for row in relay_first if row["seed"]==seed)
            last = relay_final[seed]
        else:
            record = controls[key]
            assert record["artifact"] == artifact
            first, last = record["first"], record["final"]
        cap = scores["bounds"][case]["ceiling"]
        if case == "014":
            term = cfg["rewards"]["terms"]["per_annulus_persistence"]
            assert term["weight"] == cap == 1 and term["kind"].endswith(".per_annulus_persistence")
            assert term["scope"] == "global" and len(term["params"]["centers"]) == 2
        if key in pinned:
            assert Path(pinned[key]["local_artifact_dir"]).name == artifact
            np.testing.assert_allclose(np.mean(last), pinned[key]["training_global_reward"]["value"], atol=2e-6)
        else:
            source = norms[key]
            assert Path(source["artifact"]).name == artifact
            np.testing.assert_allclose(np.mean(last), source["raw_score"], atol=2e-6)
        first, last = np.asarray(first)/cap, np.asarray(last)/cap
        assert np.isfinite(first).all() and np.isfinite(last).all()
        data[case][seed] = dict(trace=x, first=first, last=last, artifact=artifact, ceiling=cap,
                                outer=neighborhood_counts(x, cfg) if case == "002" else None)
    assert set(data)==set(FIGURE_TASKS) and all(len(v)==3 for v in data.values())
    tasks = {}
    for case, seeds in data.items():
        selected = panels[case]["selection"]
        checkpoint = Path(selected["local_artifact"]).name
        worlds, outcome, definition = task_worlds(case, checkpoint)
        # C and D show the pictured policy, which must be one of the three in A and B.
        assert seeds[selected["training_seed"]]["artifact"] == checkpoint
        assert np.isfinite(np.array(worlds)).all()
        tasks[case] = dict(seeds=seeds, worlds=worlds, outcome=outcome, definition=definition,
                           label=legends[case].get("label",panels[case]["label"]),
                           selected=checkpoint, selected_seed=selected["training_seed"],
                           metric=traj["metric_definitions"][case])
    return tasks, [printed(family) for family in grid["settings"]["categories"]]


def write_table(name, rows):
    with (HERE / name).open("w",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(tasks):
    rows, worlds = [], []
    for case, task in tasks.items():
        for seed, row in task["seeds"].items():
            rows.append(dict(survey=case, seed=seed, artifact=row["artifact"], ceiling=row["ceiling"],
                untrained_worlds=len(row["first"]),trained_worlds=len(row["last"]),
                untrained_fraction=np.mean(row["first"]),trained_fraction=np.mean(row["last"]),
                normalized_gain=np.mean(row["last"])-np.mean(row["first"])))
        for world,score,value in task["worlds"]:
            worlds.append(dict(survey=case, selected_seed=task["selected_seed"],artifact=task["selected"],
                in_base_series=task["selected"] in [r["artifact"] for r in task["seeds"].values()],
                world=world, native_score=score, outcome=task["definition"], value=value))
    write_table("seed_scores.csv",rows)
    write_table("selected_worlds.csv",worlds)
