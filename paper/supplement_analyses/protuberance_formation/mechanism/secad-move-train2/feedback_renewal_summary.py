# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Summarize paired late-growth interventions; bootstrap whole matched episodes."""
import argparse
import json
from pathlib import Path

import numpy as np


def estimate(values, draws):
    values = np.asarray(values, float)
    lower, upper = np.percentile(values[draws].mean(axis=1), (2.5, 97.5))
    return dict(mean=float(values.mean()), low=float(lower), high=float(upper))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "confirmation"))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    raw = json.loads((here / f"feedback_renewal_{args.stage}.json").read_text())
    rows = list(raw.values())
    rng = np.random.default_rng(20261124)
    draws = rng.integers(len(rows), size=(30000, len(rows)))
    arms = {}
    for name in rows[0]["arms"]:
        data = [r["arms"][name] for r in rows]
        native = [r["arms"]["native"] for r in rows]
        differences = {}
        for metric in ("height_end", "height_recovery", "height_late", "reward_end",
                       "supported_end", "n_end", "births", "deaths"):
            v = np.asarray([r[metric] for r in data])
            ref = np.asarray([r[metric] for r in native])
            differences[metric] = dict(raw=float(v.mean()), paired=estimate(v-ref,draws))
        corrections = np.sum([r["corrections"] for r in data], axis=0)
        arms[name] = dict(measures=differences, total_corrected=corrections.tolist())
    budgets = [r["local_budget"] for r in rows]
    budget_totals = {k:float(sum(r[k] for r in budgets)) for k in budgets[0]}
    group = np.array([b["recycled_now"] > 0 for b in budgets])
    output = dict(episodes=len(rows), arms=arms, totals=budget_totals,
                  seeds_with_immediate_reuse=int(group.sum()),
                  mean_initial_vacancies=float(np.mean([r["empty_at_fork"] for r in rows])),
                  mean_withheld=float(np.mean([r["blocked"] for r in rows])))
    if np.any(group):
        for arm in ("delay_one_hour","lottery_births"):
            diff=np.array([r["arms"][arm]["height_end"]-r["arms"]["native"]["height_end"]
                           for r in rows])
            output[arm+"_conditional_on_immediate_reuse"]=float(diff[group].mean())
    path = here / f"feedback_renewal_{args.stage}_summary.json"
    path.write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps({k:v["measures"]["height_end"] for k,v in arms.items()},indent=1))


if __name__=="__main__":
    main()

