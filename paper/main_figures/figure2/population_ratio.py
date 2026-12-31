# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw seed-14 ratio panels from the native replay, fitted model and learned actors."""
from functools import lru_cache

import sys

import matplotlib as mpl
import numpy as np

from biomarl.viz import plotting

from artwork import BLUE, MUTANT, NAIVE, PINK, dot, gradient, inset, signal_axes, text
from layout import SUPPLEMENT
from population_size import circuit_key

sys.path.insert(0, str(SUPPLEMENT / "fig3_seed14_no_endocytosis"))
import render as seed14

# Display-proof colors across the linked figure's symmetric −1 to 1 scale.
GROWTH = mpl.colors.LinearSegmentedColormap.from_list(
    "fig2_growth", ["#324799", "#505da9", "#7c80bd", "#c3bfdf", "#ffffff",
                    "#fbc2c4", "#f5898a", "#f04e4d", "#ed2224"], N=257)
SECRETION_KEY = ["#a05e42", "#b36a4a", "#ca7853", "#db8355", "#ea8e54",
                 "#f39956", "#f9a958", "#fdbd6a", "#ffd483"]


@lru_cache(maxsize=3)
def receiver(condition, cell):
    # response() verifies each donor and the zero-signal probes against the saved actor.
    return seed14.response(condition, cell)


def render(letter, ax, art):
    if letter == "M":
        with np.load(seed14.CACHE / "D_count_dynamics.npz") as data:
            seed14.draw_portrait(ax, data["support"], data["mean_delta"], data["edges"],
                                 ("A count", "B count"), stream_color="#909194", stream_width=.6)
        text(art, 218.91, 206.57, "Density")
        text(art, 211.68, 212.35, "Low")
        text(art, 236.73, 212.35, "High")
        gradient(art, (224.1, 209.15, 235.8, 212.20), ["#fcf1eb", "#dc8878", "#c33336"])
    elif letter in "NOS":
        cell = "B" if letter == "O" else "A"
        net, _ = receiver("ab-ko" if letter == "S" else "clean", cell)
        image = seed14.draw_heatmap(ax, net, cmap=GROWTH)
        label_x, label_y, a_x, a_y, b_x, b_y = {
            "N": (300.95, 213.87, 293.57, 278.34, 276.21, 256.22),
            "O": (377.31, 213.87, 370.76, 278.34, 353.40, 256.22),
            "S": (305.95, 304.05, 298.57, 368.52, 281.21, 346.40),
        }[letter]
        signal_axes(art, a_x, a_y, b_x=b_x, b_y=b_y)
        text(art, label_x, label_y, f"Cell type {cell}", color=BLUE if cell == "A" else PINK)
        if letter == "N":
            text(art, 267.10, 205.41, "Learned growth response", color="#626363")
        if letter == "O":
            # Put the key in the same data normalization as all three maps.
            left, top, right, bottom = (422.76, 225.40, 428.46, 253.09)
            cax = inset(art, (left, top, right-left, bottom-top))
            cb = ax.figure.colorbar(image, cax=cax, ticks=[-1, 0, 1])
            cb.outline.set_linewidth(plotting.SPINE_WIDTH)
            cb.ax.tick_params(labelsize=6)
            text(art, 425.61, 213.87, "Growth\nrate", align="center")
    elif letter == "Q":
        with np.load(seed14.HERE / "clean_model/tuning.npz") as data:
            np.testing.assert_allclose(data["qA_fold"], [.25, .5, 1, 2, 4])
            density = seed14.tuning_density(data["support"])
        seed14.draw_tuning_contours(ax, density, seed14.SECRETION_CMAP(np.linspace(0, 1, len(density))))
        text(art, 99.53, 297.40, "Symbolic circuit behavior")
        text(art, 153.96, 310.17, "Secretion")
        text(art, 157.63, 317.37, "rate rA")
        gradient(art, (156.31, 321.10, 163.20, 342.08), SECRETION_KEY, vertical=True)
        text(art, 164.64, 325.57, "High")
        text(art, 164.64, 341.37, "Low")
    elif letter == "R":
        seed14.draw_count_trajectories_by_size(ax, colors=(seed14.FIG2_NAIVE, MUTANT))
        dot(art, 219.67, 297.99, 1.65, "white", "black", lw=.6)
        text(art, 222.70, 300.31, "Start")
        # The end markers of the four trajectories: each circuit from its large and its small start.
        ends = [seed14.size_shades(base)[size] for size in ("large", "small")
                for base in (MUTANT, seed14.FIG2_NAIVE)]
        for i, color in enumerate(ends):
            dot(art, 244.23+3.08*(i%2), 297.08+2.44*(i//2), 1.09, color)
        text(art, 249.90, 300.31, "End")
        text(art, 215.81, 310.87, "Mutant-\ntrained\ncircuit", color=MUTANT)
        text(art, 252.30, 326.48, "Naive\ncircuit", color=NAIVE)
    else:
        for condition, color in [("clean", "#9e77b2"), ("ab-ko", MUTANT)]:
            _, section = receiver(condition, "A")
            ax.plot(seed14.LEVELS, section[:, 0] - section[:, 1], lw=.85, color=color)
        ax.axhline(0, color=".73", lw=.4, zorder=0)
        ax.set(xlim=(0, 2), ylim=(-.25, 1.02), xticks=[0, 1, 2], yticks=[0, .5, 1],
               xlabel="A signal (×)", ylabel="Growth rate")
        signal_axes(art, 387.57, 368.55)
        circuit_key(art, 410.59, 303.56)
