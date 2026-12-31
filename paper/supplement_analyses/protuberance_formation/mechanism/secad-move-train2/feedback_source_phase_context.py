# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Split the same broad-context removal around hour 128 in each autonomous actor.

Primary contrasts and eligible sets are recorded in DESIGN before new replays.
Hours are 1-based post-step task observations, including detached failures.
"""
import json

import numpy as np

from feedback_source_matched_context import MODES, initial, make_run
from feedback_summary import estimate
from illustrated_rollouts import OUT, check_fork

SEEDS = tuple(range(2144, 2176))
HOURS = 256
SWITCH = 128
THRESHOLD = 4.05
ARMS = {"native": (0, 0), "early": (0, SWITCH), "late": (SWITCH, HOURS), "continuous": (0, HOURS)}
DESIGN = dict(
    seeds=list(SEEDS),
    cut="Identical additive mean-anchored zero-broad shortage response from make_run for both actors.",
    arms="Active steps [0,128), [128,256), [0,256) or native; hours label post-step outcomes.",
    threshold=THRESHOLD,
    primary=["Ever tall during h1–128, early vs native in all starts.",
             "Number of tall hours in h129–256, late vs native among native tall at the h128 fork.",
             "Fraction tall in each half for every arm across all starts. Compare early restoration with the continuous cut."],
    secondary=["Among common early-cut histories that never reached threshold by h128, later entry after restoration vs continuous cut.",
               "Within native h128-tall forks, consecutive tall hours before first dip, then whether threshold regained after any dip.",
               "Compare paired contrasts across controllers on common starts for unconditional endpoints."],
    uncertainty="95% percentile bootstrap over paired seeds, 16000 samples, RNG 119. Conditional contrasts resample eligible episodes only. Wilson intervals additionally reported for individual binary rates.",
)


def measures(r):
    height = r["height"]
    tall = height >= THRESHOLD
    early, late = np.split(tall, [SWITCH])
    exits = np.flatnonzero(~late)
    first_exit = int(exits[0]) if len(exits) else len(late)
    first = np.flatnonzero(tall)
    return dict(
        first_tall_hour=int(first[0]+1) if len(first) else None,
        early_entry=bool(early.any()), at_switch=bool(early[-1]),
        late_entry=bool(late.any()), at_end=bool(late[-1]),
        early_fraction=float(early.mean()), late_fraction=float(late.mean()),
        late_hours=int(late.sum()), initial_late_run=int(first_exit),
        dipped=bool(len(exits)), regained_after_dip=bool(late[first_exit:].any()),
        mean_height_early=float(height[:SWITCH].mean(dtype=float)),
        mean_height_late=float(height[SWITCH:].mean(dtype=float)),
        peak_early=float(height[:SWITCH].max()), peak_late=float(height[SWITCH:].max()),
        score=float(r["reward"].mean(dtype=float)),
        tall_bits=np.packbits(tall, bitorder="little").tobytes().hex(),
    )


def confirm_fork(reference, changed, t):
    check_fork(reference, changed, "no_broad_context", t)
    for k in ("action", "base_action", "birth", "death", "height", "reward"):
        np.testing.assert_array_equal(reference[k][:t], changed[k][:t])
    a = reference["obs"][t,:,0]
    live = reference["prev"][t]
    keep = live & (a >= a[live].mean()) if live.any() else live
    np.testing.assert_array_equal(reference["action"][t,keep], changed["action"][t,keep])


def rate_interval(k, n):
    z = 1.959963984540054
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    width = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return [float(max(0.,center-width)), float(min(1.,center+width))]


def one_measure(values):
    if not len(values):
        return None
    raw = np.asarray(values)
    result = dict(estimate=estimate(raw))
    if raw.dtype == np.bool_:
        k = int(raw.sum())
        result.update(events=k, wilson95=rate_interval(k,len(raw)))
    return result


def contrast(rows, mode, arms, keys):
    n = len(rows)
    def vector(arm, key):
        return np.asarray([row[mode][arm][key] for row in rows], dtype=float)
    return dict(n=n, seeds=[r["seed"] for r in rows],
                arms={a:{k:one_measure([r[mode][a][k] for r in rows]) for k in keys} for a in arms},
                delta={k:estimate(vector(arms[1],k)-vector(arms[0],k)) if n else None for k in keys})


def summarize(rows):
    res = {}
    for mode in MODES:
        at_switch = [r for r in rows if r[mode]["native"]["at_switch"]]
        never = [r for r in rows if not r[mode]["early"]["early_entry"]]
        info = {
            "unconditional":{a:contrast(rows,mode,("native",a),
                        ("early_entry","at_switch","early_fraction","late_fraction","late_entry",
                         "mean_height_late","score")) for a in ("early","late","continuous")},
            "established":contrast(at_switch,mode,("native","late"),
                        ("late_hours","initial_late_run","dipped","regained_after_dip","at_end")),
            "restored_unconditional":contrast(rows,mode,("continuous","early"),
                        ("late_fraction","late_entry","mean_height_late","score")),
            "restored_after_no_entry":contrast(never,mode,("continuous","early"),
                        ("late_entry","late_fraction","at_end")),
        }
        res[mode] = info
    effects = {}
    for arm, key in (("early","early_entry"),("early","early_fraction"),
                     ("late","late_fraction"),("continuous","late_fraction")):
        def delta(row, mode):
            return float(row[mode][arm][key])-float(row[mode]["native"][key])
        effects[f"{arm}_{key}"] = estimate([delta(r,"regulated")-delta(r,"reference") for r in rows])
    res["candidate_minus_checkpoint_effect"] = effects
    return res


def main():
    rows = [{"seed":seed} for seed in SEEDS]
    starts = {}
    for mode in MODES:
        simulate = make_run(mode)
        for row in rows:
            seed = row["seed"]
            saved = {}
            for arm,(begin,end) in ARMS.items():
                name = "native" if arm == "native" else "zero_broad"
                saved[arm] = simulate(seed,name,begin,end)
            current = initial(saved["native"])
            if mode == "reference":
                starts[seed] = current
            else:
                for key in current:
                    np.testing.assert_array_equal(current[key],starts[seed][key])
            confirm_fork(saved["native"],saved["early"],0)
            confirm_fork(saved["native"],saved["late"],SWITCH)
            confirm_fork(saved["continuous"],saved["early"],SWITCH)
            row[mode] = {arm:measures(r) for arm,r in saved.items()}
        print(mode, "finished", len(rows), flush=True)
    out=dict(design=DESIGN, summary=summarize(rows), episodes=rows)
    target=OUT/"phase-context.json"
    target.write_text(json.dumps(out,indent=1)+"\n")
    print(target)


if __name__=="__main__":
    main()

