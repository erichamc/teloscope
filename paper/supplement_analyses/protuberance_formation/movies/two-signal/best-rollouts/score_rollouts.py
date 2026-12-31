# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Score the policy of Figure 3 with seeds 0-15 and record its best rollout, which Figure 3C shows.

The record secad-move-train2.json also names the published run. Its scores are recomputed here.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/movies/two-signal/best-rollouts/score_rollouts.py
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RECORD = HERE / "secad-move-train2.json"
sys.path[:0] = [str(HERE.parents[2] / folder) for folder in ("replay_panel", "mechanism/secad-move-train2")]
from evaluate import make_trajectory, metric_function, summarize_trajectory
from replay import load_policy


def main(out):
    record = json.loads(RECORD.read_text())
    saved, env = load_policy()
    measure = metric_function(saved.experiment_config)
    rows = []
    for seed in range(record["rollout_count"]):
        rewards, heights = summarize_trajectory(make_trajectory(saved, env, seed), measure)
        rows.append(dict(seed=seed, score=float(rewards.mean(dtype=float)), peak_height=float(heights.max()),
                         time_to_peak_h=int(heights.argmax())))
        print(rows[-1], flush=True)
    scores = np.array([row["score"] for row in rows])
    best = rows[int(scores.argmax())]
    record.update(rollout_score_mean=float(scores.mean()), rollout_score_sd=float(scores.std(ddof=1)),
                  rollout_score_se=float(scores.std(ddof=1) / np.sqrt(len(scores))),
                  best_rollout_seed=best["seed"], best_rollout_score=best["score"], replays=rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / RECORD.name).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    main(parser.parse_args().out)
