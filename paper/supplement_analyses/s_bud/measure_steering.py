# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure edge-cell steering, sensed gradients and secretion against tissue thickness.

Simulates the learned and the symbolic policy with seeds 44000-44031, and the learned policy with its secD
release rescaled. Writes steering_measurements.npz, for Extended Data Fig. 5C.

    uv run --locked --group paper python paper/supplement_analyses/s_bud/measure_steering.py
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "protuberance_formation/mechanism/secad-move-train2"
sys.path.insert(0, str(STUDY))
import biomarl.envs.adapter.marl_env as simulator
import replay
from confirm import CENTERS, dx, frontier, summary

SEEDS = tuple(range(44000, 44032))
SCALES = (.5, .75, 1., 1.5, 2.)
HOURS = range(24, 189, 4)
COLUMNS = ("hour", "position", "thickness", "outward_velocity", "inward_secA_gradient",
           "inward_secD_gradient", "secA_slope", "secD_slope", "secA", "secD",
           "secA_release", "secD_release")
SIMULATION = ("secA_release", "secD_release", "edge_secA_release", "edge_secD_release",
              "score", "peak_height", "final_cells")
CHECKED = ("before", "prev", "vel", "action", "obs", "flux", "store", "reward", "height")

original_release = simulator.update_secreted_internal
multiple = {"secD": 1.}
slots = {}


def scaled_release(store, production, decay, release, dt):
    """Multiply the secD that a type A cell releases. Its store and the basal cells are untouched."""
    after, released = original_release(store, production, decay, release, dt)
    if store.shape[0] == slots["A"] and multiple["secD"] != 1.:
        released = released.at[:, 1].multiply(multiple["secD"])
    return after, released


def inward_gradients(obs, axis):
    """World component toward the basement row of each sensed gradient.

    The observation holds the two magnitudes and their dot and cross products.
    replay.py resolves them along the steering axis (the stronger gradient)
    and its perpendicular (-axis_y, axis_x); +y points to the basement row.
    """
    _, _, slope_a, slope_d, dot, cross = np.moveaxis(obs, -1, 0)
    length = np.maximum(np.maximum(slope_a, slope_d), 1e-8)
    pivot = slope_a >= slope_d
    along = (np.where(pivot, slope_a, dot/length), np.where(pivot, dot/length, slope_d))
    across = (np.where(pivot, 0., -cross/length), np.where(pivot, cross/length, 0.))
    return [p*axis[..., 1] + q*axis[..., 0] for p, q in zip(along, across)]


def edge_cells(r):
    """The uppermost living type A cell near each of 20 positions, every 4 h (confirm.frontier)."""
    inward_a, inward_d = inward_gradients(r["obs"], r["axis_xy"])
    motor = r["action"][..., -2:]
    motor_y = motor[..., 0]*r["axis_xy"][..., 1] + motor[..., 1]*r["axis_xy"][..., 0]
    rows = []
    for t in HOURS:
        y, x = r["before"][t].T
        z = 9.75 - y
        for k, center in enumerate(CENTERS):
            valid = r["prev"][t] & (abs(dx(x, center)) < .5) & (z > 0)
            if not valid.any():
                continue
            i = int(np.argmax(np.where(valid, z, -1.)))
            velocity = r["vel"][t, i, 0]
            if velocity != 0:  # The same frame turns the motor command into the recorded velocity.
                np.testing.assert_allclose(motor_y[t, i], velocity, atol=2e-5)
            rows.append((t, k, z[i], -velocity, inward_a[t, i], inward_d[t, i], *r["obs"][t, i, 2:4],
                         *r["obs"][t, i, :2], *r["flux"][t, i]))
    rows = np.asarray(rows, dtype=np.float64)
    # The sampling is confirm.py's: its three thickness groups must follow from these rows.
    z, v = rows[:, 2], rows[:, 3]
    groups = (z < 1.10, (z > 2.10) & (z < 4), z >= 4)
    for mask, expected in zip(groups, frontier(r), strict=True):
        assert (expected is None) == (not mask.any())
        if mask.any():
            np.testing.assert_allclose(v[mask].mean(), expected, rtol=1e-6, atol=1e-9)
    return rows


def simulation(r, rows):
    hours = slice(HOURS.start, HOURS.stop)
    living = r["prev"][hours]
    release = r["flux"][hours][living].mean(0, dtype=np.float64)
    s = summary(r)
    return (*release, *rows[:, 10:12].mean(0), s["score"], s["peak"], s["final"])


def build(actor):
    episode = replay.build(actor, True, shape_challenge=True)
    return lambda seed: episode(seed, "native", 0, 256)


def same(a, b):
    for name in CHECKED:
        np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def checks():
    """The switches used here leave an unmodified simulation unchanged (seeds 3 and 512, which no arm uses)."""
    for actor in ("reference", "symbolic"):
        plain = replay.build(actor, True)(3, "native", 0, 256)
        same(plain, build(actor)(3))
        print("steering-axis record leaves", actor, "unchanged", flush=True)
    # replay.py compares seeds below 16 with their saved scores, so the arms use seed 512.
    native = build("reference")(512)
    simulator.update_secreted_internal = scaled_release
    for scale in SCALES:
        multiple["secD"] = scale
        r = build("reference")(512)
        if scale == 1.:
            same(native, r)
        first = native["prev"][0]
        np.testing.assert_allclose(r["flux"][0, first, 1], scale*native["flux"][0, first, 1], rtol=1e-6)
        np.testing.assert_array_equal(r["flux"][0, first, 0], native["flux"][0, first, 0])
        np.testing.assert_array_equal(r["store"][1], native["store"][1])
        np.testing.assert_array_equal(r["base_flux"][0], native["base_flux"][0])
        print("secD release ×", scale, "first hour verified", flush=True)
    multiple["secD"] = 1.
    simulator.update_secreted_internal = original_release


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checks-only", action="store_true", help="Run the checks of seeds 3 and 512 and stop")
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written file")
    args = parser.parse_args()
    assert json.loads(replay.MANIFEST.read_text())["key"] == "secad-move-train2"
    _, env = replay.load_policy(load_params=False)
    # The release wrapper tells the two cell types apart by their number of slots.
    slots.update({t: env.type_static[t].N for t in replay.TYPES})
    assert slots["A"] != slots["Base"] and tuple(env.world_static.field_names) == ("secA", "secD")
    checks()
    if args.checks_only:
        return

    arms, samples, simulations = [], [], []

    def record(name, run, reference=None):
        arms.append(name)
        for seed in SEEDS:
            r = run(seed)
            if reference is not None:
                same(reference[seed], r)
            rows = edge_cells(r)
            samples.append(np.column_stack((np.full(len(rows), len(arms)-1), np.full(len(rows), seed), rows)))
            simulations.append((len(arms)-1, seed, *simulation(r, rows)))
            print(name, seed, np.round(simulations[-1][2:], 3), flush=True)
            if name == "learned":
                kept[seed] = {k: r[k] for k in CHECKED}

    kept = {}
    record("learned", build("reference"))
    record("symbolic", build("symbolic"))
    simulator.update_secreted_internal = scaled_release
    for scale in SCALES:
        multiple["secD"] = scale
        record(f"secD×{scale:g}", build("reference"), kept if scale == 1. else None)
    multiple["secD"] = 1.
    simulator.update_secreted_internal = original_release
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "steering_measurements.npz", arms=np.array(arms), seeds=np.array(SEEDS), scales=np.array(SCALES),
                        sample_columns=np.array(("arm", "seed", *COLUMNS)),
                        samples=np.concatenate(samples).astype(np.float32),
                        simulation_columns=np.array(("arm", "seed", *SIMULATION)),
                        simulations=np.asarray(simulations, dtype=np.float64),
                        run="secad-move-train2 7opnc50y")


if __name__ == "__main__":
    main()
