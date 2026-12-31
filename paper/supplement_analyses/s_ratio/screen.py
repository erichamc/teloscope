# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Matched ratio-maintenance outcomes for the November 5 0D constraint screen."""

from functools import lru_cache
from itertools import product
import csv
import json

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from replay import TASK, checkpoint

from pathlib import Path
SUMMARY = Path(__file__).resolve().parent / "screen"
PROTOCOL = SUMMARY / "protocol.json"
ARCHITECTURES = {
    "shared1": "One shared ligand",
    "shared2": "Two shared ligands",
    "distinct2": "One ligand per type",
}
SENSING = (
    ("clean", "Unaltered"),
    ("a-ko", "Loss"),
    ("a-high", "High gain"),
    ("a-noise", "Gain noise"),
    ("ab-ko", "Loss"),
    ("ab-high", "High gain"),
    ("ab-noise", "Gain noise"),
)
# One shade per number of cultures (0 to 8) that maintained the ratio.
SHADES = LinearSegmentedColormap.from_list("maintained", ["#f1ede4", "#e3b38f", "#b5533c", "#6f1d1b"])(
    [i / 8 for i in range(9)]
)
INK = "#24323a"
# Archived sensing assay shown beside each mutant-free result: the change the policy was trained with,
# or loss in both types for policies trained with unaltered sensing.
MUTANT_CASE = {
    "clean": "sensing-initial-knockout-AB-f0.1",
    "a-ko": "sensing-initial-knockout-A-f0.1",
    "a-high": "sensing-initial-high-gain-A-f0.1",
    "a-noise": "sensing-initial-gain-A-sd0.2",
    "ab-ko": "sensing-initial-knockout-AB-f0.1",
    "ab-high": "sensing-initial-high-gain-AB-f0.1",
    "ab-noise": "sensing-initial-gain-AB-sd0.2",
}
SEEDS = (13, 14, 15)
RESPONSES = SUMMARY / "growth_response_classes.csv"


@lru_cache(None)
def biphasic():
    """Whether either cell type of a policy has a growth response that rises and then falls."""
    found = {}
    with RESPONSES.open() as stream:
        for row in csv.DictReader(stream):
            assert row["response"] in ("biphasic", "leaky biphasic", "monotonic falling", "never divides",
                                       "rising", "flat")
            found.setdefault(row["policy"], []).append("biphasic" in row["response"])
    assert len(found) == 252 and all(len(v) == 2 for v in found.values())
    return {policy: any(v) for policy, v in found.items()}


@lru_cache(None)
def maintenance_counts():
    protocol = json.loads(PROTOCOL.read_text())
    assert protocol["seeds"] == list(range(2000, 2008)) and protocol["reference_total"] == 32
    assert protocol["sensing"]["clean_evaluation"] and protocol["target_ratio"] == 0.5
    assert protocol["ratio_tolerance"] == 0.05 and protocol["maintenance_occupancy"] == 0.9
    counts = {}
    with (SUMMARY / "measurements.csv").open() as stream:
        for row in csv.DictReader(stream):
            arch, sense = row["architecture"], row["training_sensing"]
            endo, tf = ({"False": False, "True": True}[row[k]] for k in ("endocytosis", "tf_dynamics"))
            condition = f"{arch}-{sense}-e{int(endo)}-t{int(tf)}"
            seed = int(row["seed"])
            key = (arch, sense, endo, tf, seed)
            assert key not in counts and row["condition"] == condition
            assert row["policy_id"] == f"constraints-{condition}-seed{seed}"
            n = float(row["maintenance_success"]) * len(protocol["seeds"])
            assert n.is_integer() and 0 <= n <= 8
            counts[key] = int(n)
    assert set(counts) == set(product(ARCHITECTURES, (s[0] for s in SENSING),
                                      (False, True), (False, True), SEEDS))
    # Figure 2 selects these two checkpoints from the completed training registry.
    for sense, suffix in (("clean", "cb611014a575"), ("ab-ko", "c5a8fac31b4d")):
        assert suffix in (checkpoint(sense)[0] / "run.yaml").read_text()
    return counts


@lru_cache(None)
def mutant_counts():
    """Cultures of 8 that hold the ratio and stay near their mutant-free size when sensing mutants are present."""
    protocol = json.loads(PROTOCOL.read_text())
    tolerance = protocol["size_tolerance_fraction"]
    assert tolerance == 0.25 and protocol["sensing"]["mutant_fractions"] == [0.1]
    assert protocol["sensing"]["gain_sds"] == [0.2] and protocol["sensing"]["high_gain"] == 100
    seeds = {str(seed) for seed in protocol["seeds"]}
    counts = {}
    from collections import defaultdict
    by_policy = defaultdict(list)
    with (SUMMARY / "sensing_episodes.csv").open() as stream:
        for row in csv.DictReader(stream):
            by_policy[row["policy"]].append(row)
    for policy, rows in by_policy.items():
        sense = policy.removeprefix("constraints-").split("-", 1)[1].rsplit("-e", 1)[0]
        mutant = {row["seed"]: row for row in rows if row["case_id"] == MUTANT_CASE[sense]}
        control = {row["seed"]: row for row in rows if row["case_id"] == next(iter(mutant.values()))["neutral_case_id"]}
        assert set(mutant) == set(control) == seeds and policy not in counts
        counts[policy] = sum(
            row["maintenance_success"] == "True"
            and abs(float(row["mean_total"]) / float(control[seed]["mean_total"]) - 1) <= tolerance
            for seed, row in mutant.items()
        )
    assert len(counts) == 252
    return counts


def draw_screen(p):
    """One tile per trained policy, shaded by cultures maintained without (left half) and with (right half)
    sensing mutants. A dot marks a biphasic growth response."""
    counts, mutants = maintenance_counts(), mutant_counts()
    half, tile_h, gap, pitch = 8, 7, 2, 60.3
    tile_w = 2 * half
    lefts = [110 + pitch * i for i in range(len(SENSING))]
    span = 3 * tile_w + 2 * gap
    mids = [x + span / 2 for x in lefts]

    def tile(x, y, n, w=half):
        p.art.add_patch(Rectangle((x, y), w, tile_h, facecolor=SHADES[n], edgecolor="none"))

    def outline(x, y):
        p.art.add_patch(Rectangle((x, y), tile_w, tile_h, facecolor="none", edgecolor="black", lw=0.9, zorder=3))

    def dot(x, y):
        p.art.plot(x + half, y + tile_h / 2, "o", ms=3.3, mfc="white", mec=INK, mew=0.55, zorder=4)

    for first, last, label in ((1, 3, "Trained with altered sensing in type A"),
                               (4, 6, "Trained with altered sensing in both types")):
        p.words((mids[first] + mids[last]) / 2, 21, label)
        p.art.plot([lefts[first], lefts[last] + span], [24, 24], color=".75", lw=0.45)
    p.words(4, 32, "Secreted signals", ha="left")
    p.words(84, 32, "Endocytosis")
    for x, (_, heading) in zip(mids, SENSING):
        p.words(x, 32, heading)
    # Only policies with fixed transcription-factor inputs are drawn.
    for group, (arch, label) in enumerate(ARCHITECTURES.items()):
        top = 36.5 + group * 19
        p.words(4, top + 9.6, label, ha="left")
        for i, endo in enumerate((False, True)):
            y = top + i * 8
            p.words(84, y + 5.3, "+" if endo else "−")
            for left, (sense, _) in zip(lefts, SENSING):
                for k, seed in enumerate(SEEDS):
                    x = left + k * (tile_w + gap)
                    policy = f"constraints-{arch}-{sense}-e{int(endo)}-t0-seed{seed}"
                    tile(x, y, counts[arch, sense, endo, False, seed])
                    tile(x + half, y, mutants[policy])
                    if biphasic()[policy]:
                        dot(x, y)
                    if arch == "distinct2" and not endo and seed == 14 and sense in ("clean", "ab-ko"):
                        outline(x, y)
    p.words(102, 98, "Training seed", ha="right")
    for left in lefts:
        for k, seed in enumerate(SEEDS):
            p.words(left + k * (tile_w + gap) + half, 98, f"#{k + 1}")

    y = 103.3
    p.words(4, 108.5, "+ enabled   − off", ha="left")
    p.words(107, 108.5, "No mutants", ha="right")
    tile(110, y, 8)
    tile(110 + half, y, 0)
    p.words(129, 108.5, "With sensing mutants of the kind used in training (loss in both types for Unaltered)",
            ha="left")
    y = 112.8
    tile(110, y, 0, w=tile_w)
    dot(110, y)
    p.words(129, 118, "Biphasic growth response", ha="left")
    tile(207, y, 0, w=tile_w)
    outline(207, y)
    p.words(226, 118, "Figure 2 policy", ha="left")
    p.words(282, 118, "0", ha="right")
    for n in range(9):
        tile(284 + 5 * n, y, n, w=5)
    p.words(331, 118, "8", ha="left")
    p.words(337, 118, "of 8 simulations hold A fraction 0.45–0.55 and their mutant-free size", ha="left")
