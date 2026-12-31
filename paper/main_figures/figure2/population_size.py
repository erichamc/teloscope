# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Population-size plots and their Illustrator annotations, A–E, G, H and J."""
import sys

import numpy as np
from matplotlib.ticker import FormatStrFormatter

from artwork import (BIPHASIC, MUTANT, NAIVE, cytokine, death, dot, ligand, ligand_vector,
                     line, polygon, proliferation, secrete, text)
from layout import SUPPLEMENT

# sRGB swatches from the color-managed Illustrator proof, in ascending target order.
TARGET = ("#7fd1ed", "#92a3cf", "#a581b9", "#c779b3")
SCALES = (1, 5, 10, 14, 18)
SCALE_COLORS = ("#79d4f2", "#7fc5ec", "#8fa6d4", "#a27eb9", "#c876b2")


def circuit_key(art, x, y):
    text(art, x, y, "Circuit")
    for dy, color, value in [(6.05, NAIVE, "Naive"), (12.56, BIPHASIC, "Mutant-\ntrained")]:
        line(art, [(x+2, y+dy-1.65), (x+7, y+dy-1.65)], color, lw=1)
        text(art, x+8.72, y+dy, value, color=color)


def render(letter, ax, art, series_path):
    if letter == "E":
        sys.path.insert(0, str(SUPPLEMENT / "fig2e_symbolic_refit"))
        from refit import draw_symbolic_replays
        with np.load(SUPPLEMENT / "fig2e_symbolic_refit/replays.npz") as data:
            draw_symbolic_replays(ax, data, SCALE_COLORS)
        ax.set(xticks=[0, 200], yticks=[0, 200])
        text(art, 389.16, 15.51, "Symbolic approximation")
        text(art, 395.84, 22.71, "fit to learned circuit")
        text(art, 410.07, 31.76, "Perturb")
        polygon(art, [(418.37, 33.45), (421.55, 33.45), (419.96, 37.48)], "black")
        text(art, 433.61, 33.46, "k", color="#ffa961", weight="bold")
        text(art, 436.95, 33.46, " scale")
        for scale, color, y in zip(SCALES, SCALE_COLORS, [70.34, 64.45, 56.37, 50.22, 44.13], strict=True):
            text(art, 439.03 if scale < 10 else 437.36, y, f"{scale}×", color=color)
        return

    with np.load(series_path) as data:
        colors = TARGET if letter in "ABCD" else {
            "G": ("#a887ba", MUTANT), "H": ("#9e77b2", MUTANT),
            "J": ("#9972af", "#9972af"),
        }[letter]
        if letter == "D":
            ax.axhline(0, color="black", ls="--", lw=.5)
        if letter in "GJ":
            ax.axhline(12, color="black", ls="--", lw=.6)
        for i, color in enumerate(colors):
            ax.plot(data[f"{letter}_x{i}"], data[f"{letter}_y{i}"], color=color,
                    lw=(.8 if i == 0 else .9) if letter in "GJ" else .7)
            if letter == "D":
                ax.scatter(*data[f"D_marker{i}"].T, s=12, color=color, linewidths=0, zorder=5)
        ax.set(xlim=data[f"{letter}_xlim"], ylim=data[f"{letter}_ylim"])

    if letter in "GJ":
        ax.set(xticks=[0, 100], yticks=[0, 20], xlabel="Time (hours)", ylabel="Cells")
        if letter == "G":
            text(art, 135.70, 121.26, "Rare sensing mutants")
            text(art, 180.16, 127.52, "Naive\ncircuit", color=NAIVE)
            text(art, 180.16, 143.70, "Mutant-\ntrained\ncircuit", color=MUTANT)
        else:
            text(art, 391.84, 119.26, "Biphasic function", color=BIPHASIC)
            text(art, 387.35, 126.46, "rescues ")
            text(art, 410.02, 126.46, "naive circuit", color=NAIVE)
            text(art, 430.55, 136.22, "Patched", color=NAIVE)
            text(art, 434.39, 143.42, "naive", color=NAIVE)
            text(art, 433.73, 150.62, "circuit", color=NAIVE)
        return

    ax.set(xticks=[0, 2], xlabel="[Cytokine]", ylabel={
        "A": "Probability", "B": "Probability", "C": "Cytokine flux",
        "D": "Growth rate", "H": "Probability",
    }[letter])
    ticks = {"A": [0, .5], "B": [0, .25], "C": [0, 2], "D": [-.5, 0, .5], "H": [0, .5]}
    ax.set_yticks(ticks[letter])
    if letter == "B":
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    locations = {"A": (45.36, 89.30), "B": (138.20, 89.43), "C": (219.38, 89.6),
                 "D": (306.54, 90.4), "H": (231.95, 182.38)}
    cytokine(art, *locations[letter])
    if letter == "A":
        text(art, 14.986, 12.34, "Learned response functions", color="#626363")
        proliferation(art, 50.45, 18.31)
        text(art, 54.84, 24.77, "Proliferation")
        text(art, 75.26, 37.37, "Target")
        for i, target in enumerate((16, 12, 8, 4)):
            baseline = 43.42 + 5.508*i
            line(art, [(77.31, baseline-1.52), (82.31, baseline-1.52)], TARGET[3-i], lw=1)
            text(art, 84.0, baseline, str(target))
    elif letter == "B":
        death(art, 145.71, 23.55)
        text(art, 157.17, 24.89, "Death")
    elif letter == "C":
        if ligand_vector():
            # The arrow alone, beside the heading and centered on its capital height.
            secrete(art, (231.0, 18.55))
        else:
            secrete(art, (226.59, 22.63))
            for x, y, r in [(224.10, 19.14, 1.65), (232.87, 19.14, 1.65), (230.99, 22.67, 1.33)]:
                ligand(art, x, y, r)
        text(art, 237.55, 25.43, "Secretion")
    elif letter == "D":
        text(art, 330.47, 24.89, "Prolif. – death", align="center")
        text(art, 343.16, 40.14, "Stable\npoints")
        for i, color in enumerate(("#5ccbf1", "#8698cc", "#bf6bab", "#8c5ea4")):
            dot(art, 344.50 + 4.83*i, 51.19, 1.84, color)
    else:
        proliferation(art, 238.07, 115.18)
        text(art, 242.39, 121.35, "Proliferation")
        circuit_key(art, 259.50, 135.80)
