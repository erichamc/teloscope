# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Estimates of the thickness at which edge cells reverse their steering, from steering_measurements.npz."""
from functools import cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "protuberance_formation/mechanism/secad-move-train2"
sys.path.insert(0, str(STUDY))
from band_stability import LONG, SHORT, edge

PREDICTED = 1.60
DENSITY = 4.          # cells per square unit: one per 0.5 × 0.5 square, as in the initial sheet
STEP, TEST_LIMIT, WIDE_LIMIT = .25, 4., 7.
MIN_SIMULATIONS = 8
NBOOT = 10000
ARM_PREDICTIONS = (5.09, 2.41, 1.60, .92, .58)


@cache
def measurements():
    d = np.load(HERE / "steering_measurements.npz")
    assert str(d["run"]) == "secad-move-train2 7opnc50y"
    seeds = d["seeds"]
    assert seeds.tolist() == list(range(44000, 44032))
    arms = d["arms"].tolist()
    assert arms == ["learned", "symbolic", "secD×0.5", "secD×0.75", "secD×1", "secD×1.5", "secD×2"]
    samples = {name: d["samples"][:, i] for i, name in enumerate(d["sample_columns"].tolist())}
    sims = {name: d["simulations"][:, i].reshape(len(arms), len(seeds))
            for i, name in enumerate(d["simulation_columns"].tolist())}
    assert np.array_equal(sims["seed"], np.broadcast_to(seeds, sims["seed"].shape))
    return dict(arms=arms, seeds=seeds, scales=d["scales"], samples=samples, simulations=sims)


@cache
def resamples(n):
    return np.random.default_rng(44000).integers(n, size=(NBOOT, n))


def binned(arm, column, limit):
    """Per-simulation mean of a column in each thickness bin (NaN where a simulation has no sample)."""
    d = measurements()
    s = d["samples"]
    edges = np.arange(0, limit + STEP/2, STEP)
    out = np.full((len(d["seeds"]), len(edges)-1), np.nan)
    chosen = s["arm"] == d["arms"].index(arm)
    which = np.digitize(s["thickness"], edges) - 1
    for i, seed in enumerate(d["seeds"]):
        rows = chosen & (s["seed"] == seed)
        for b in range(len(edges)-1):
            hit = rows & (which == b)
            if hit.any():
                out[i, b] = s[column][hit].mean(dtype=np.float64)
    return edges[:-1] + STEP/2, out


def nanmean(values, axis):
    count = np.isfinite(values).sum(axis)
    total = np.nansum(values, axis)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def curve(per_simulation):
    """Mean over simulations with a sample in the bin, and its bootstrap replicates."""
    used = np.isfinite(per_simulation).sum(0) >= MIN_SIMULATIONS
    center = nanmean(per_simulation, 0)
    boot = nanmean(per_simulation[resamples(len(per_simulation))], 1)
    low, high = np.nanquantile(boot, [.025, .975], axis=0)
    return dict(used=used, mean=center, low=low, high=high, boot=boot,
                simulations=np.isfinite(per_simulation).sum(0))


def reversal(x, values, used):
    """Lowest thickness where the binned mean goes from negative to positive between used bins."""
    keep = used & np.isfinite(values)
    xs, vs = x[keep], values[keep]
    for i in range(len(xs)-1):
        if vs[i] < 0 < vs[i+1]:
            return xs[i] - vs[i]*(xs[i+1]-xs[i])/(vs[i+1]-vs[i])
    return np.nan


def sign_changes(values, used):
    signs = np.sign(values[used & np.isfinite(values)])
    signs = signs[signs != 0]
    return int((signs[1:] != signs[:-1]).sum())


def reversal_estimate(arm, limit, abscissa="center"):
    x, velocity = binned(arm, "outward_velocity", limit)
    c = curve(velocity)
    if abscissa == "mean":  # each bin at the mean thickness of its samples
        _, depth = binned(arm, "thickness", limit)
        x = nanmean(depth, 0)
        x_boot = nanmean(depth[resamples(len(depth))], 1)
    else:
        x_boot = np.broadcast_to(x, c["boot"].shape)
    value = reversal(x, c["mean"], c["used"])
    boot = np.array([reversal(xb, vb, c["used"]) for xb, vb in zip(x_boot, c["boot"])])
    found = np.isfinite(boot)
    low, high = np.quantile(boot[found], [.025, .975]) if found.any() else (np.nan, np.nan)
    return dict(value=float(value), ci95=[float(low), float(high)], resamples_with_crossing=float(found.mean()),
                sign_changes=sign_changes(c["mean"], c["used"]))


def band_gradient(w, flux, cue):
    """Inward gradient at the edge of a flat band of the stated density and per-cell release."""
    return DENSITY * edge(w, (flux, *cue[1:]))


def predicted_reversal(flux_a, flux_d):
    drive = lambda w: edge(w, (flux_d, *LONG[1:])) - edge(w, (flux_a, *SHORT[1:]))
    return float(brentq(drive, .01, 60)) if drive(60) > 0 else float("nan")


def interval(values):
    values = np.asarray(values, dtype=float)
    boot = values[resamples(len(values))].mean(1)
    return dict(mean=float(values.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def summary():
    d = measurements()
    sims = d["simulations"]
    out = dict(predicted_reversal=PREDICTED, seeds=[44000, 44031],
               bootstrap=dict(resamples=NBOOT, generator_seed=44000, unit="simulation"), policies={}, arms={})
    for arm in ("learned", "symbolic"):
        i = d["arms"].index(arm)
        entry = dict(reversal=reversal_estimate(arm, TEST_LIMIT),
                     reversal_bins_at_mean_thickness=reversal_estimate(arm, TEST_LIMIT, "mean"),
                     reversal_bins_to_7=reversal_estimate(arm, WIDE_LIMIT))
        for name in ("secA_release", "secD_release", "edge_secA_release", "edge_secD_release",
                     "score", "peak_height", "final_cells"):
            entry[name] = interval(sims[name][i])
        entry["simulations_reaching_3_units"] = int((sims["peak_height"][i] >= 3).sum())
        # Added after the measurements were seen: where the sensed secD gradient overtakes the sensed secA gradient.
        x, sensed_a = binned(arm, "inward_secA_gradient", TEST_LIMIT)
        c = curve(binned(arm, "inward_secD_gradient", TEST_LIMIT)[1] - sensed_a)
        boot = np.array([reversal(x, row, c["used"]) for row in c["boot"]])
        entry["sensed_gradients_cross_post_hoc"] = dict(value=float(reversal(x, c["mean"], c["used"])),
            ci95=np.nanquantile(boot, [.025, .975]).tolist(), resamples_with_crossing=float(np.isfinite(boot).mean()))
        x, velocity = binned(arm, "outward_velocity", WIDE_LIMIT)
        c = curve(velocity)
        entry["velocity_bins"] = [dict(center=float(a), simulations=int(n), used=bool(u), mean=float(m),
                                       ci95=[float(lo), float(hi)])
                                  for a, n, u, m, lo, hi in zip(x, c["simulations"], c["used"], c["mean"],
                                                                c["low"], c["high"]) if n]
        out["policies"][arm] = entry
    test = out["policies"]["learned"]["reversal"]
    out["pass"] = bool(test["ci95"][0] <= PREDICTED <= test["ci95"][1] and test["resamples_with_crossing"] >= .95)
    for scale, prediction in zip(d["scales"], ARM_PREDICTIONS, strict=True):
        arm = f"secD×{scale:g}"
        i = d["arms"].index(arm)
        np.testing.assert_allclose(predicted_reversal(SHORT[0], scale*LONG[0]), prediction, atol=.006)
        estimate = reversal_estimate(arm, WIDE_LIMIT)
        reached = int((sims["peak_height"][i] >= 3).sum())
        final = float(sims["final_cells"][i].mean())
        flux = [float(sims[k][i].mean()) for k in ("secA_release", "secD_release")]
        out["arms"][arm] = dict(scale=float(scale), predicted=prediction, measured=estimate,
            interval_contains_prediction=bool(estimate["ci95"][0] <= prediction <= estimate["ci95"][1]),
            simulations_reaching_3_units=reached, mean_final_cells=final, grown=bool(reached >= 16 and final >= 24),
            secA_release=flux[0], secD_release=flux[1], predicted_from_realized_release=predicted_reversal(*flux),
            score=interval(sims["score"][i]), peak_height=interval(sims["peak_height"][i]))
    return out


if __name__ == "__main__":
    result = summary()
    (HERE / "steering_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("pass", result["pass"])
    for name, p in result["policies"].items():
        print(name, {k: p[k] for k in ("reversal", "reversal_bins_at_mean_thickness", "reversal_bins_to_7")})
        print("  release", p["secA_release"], p["secD_release"], "edge", p["edge_secA_release"]["mean"],
              p["edge_secD_release"]["mean"], "peak", p["peak_height"]["mean"], p["simulations_reaching_3_units"])
        for b in p["velocity_bins"]:
            print("   ", b["center"], b["simulations"], b["used"], round(b["mean"], 4), np.round(b["ci95"], 4))
    for name, a in result["arms"].items():
        print(name, a["predicted"], a["measured"], a["interval_contains_prediction"], "grown", a["grown"],
              a["simulations_reaching_3_units"], round(a["mean_final_cells"], 1),
              "release", round(a["secA_release"], 3), round(a["secD_release"], 3),
              "realized prediction", round(a["predicted_from_realized_release"], 2))
