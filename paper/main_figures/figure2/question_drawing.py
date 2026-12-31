# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Panel A of Figure 2: the question the figure asks, and the comparison that answers it.

A population that shares one cytokine is trained twice, without and with rare cells that cannot
sense it, and the two learned circuits are compared. An illustration. Its cells, receptors and
networks are those of schematics.sensor and schematics.network.
"""
import page
from page_layout import FOOT, HEAD, PANELS, TOPS
from ratio_drawings import diagram, figure2, marks

# Three lines, the third below the two heading lines of the row.
QUESTION = ["How can multicellular circuits", "maintain homeostasis despite",
            [("loss-of-sensing mutations", marks.MUTANT), ("?", "black")]]
NO_MUTANTS = "#8a8f94"
MUTANT_CELL = "#cbe5e1"             # Body of the cell that cannot sense, outlined in the mutant color.
PITCH = 10.4                        # Between the cells of a population.
SENSOR = (0, 139.25)                # Cell center in the artboard of schematics.sensor.
NETWORK = (12.05, 24.09)            # Middle and width of schematics.network, from its input unit.


def population(art, cx, y, mutant=None, cells=4):
    """A row of cells that share one cytokine. The receptor of cell number `mutant` is
    crossed out."""
    moved = page.moved(art, SENSOR, (cx, y))
    for i in range(cells):
        body = len(moved.patches)
        figure2.sensor(moved, (i - (cells - 1) / 2) * PITCH, i == mutant)
        if i == mutant:
            moved.patches[body].set(facecolor=MUTANT_CELL, edgecolor=marks.MUTANT)


def question(art):
    left, _, right, _ = PANELS["A"]
    top = TOPS[0]
    center = (left + right) / 2
    page.heading(art, (left, 0, right - left, 0), QUESTION, HEAD["A"][0])
    labels, cells, arrows, nets = top + 10.4, top + 26.8, (top + 33.6, top + 41.2), top + 50.6
    columns = [(left + 21, "No mutants", NO_MUTANTS, None, "Naive circuit", marks.NAIVE),
               (right - 29.2, "Rare sensing mutants", marks.MUTANT, 2, "Mutant-trained circuit", marks.MUTANT)]
    for cx, condition, tint, mutant, name, color in columns:
        page.text(art, cx, labels, condition, color=tint, align="center")
        population(art, cx, cells, mutant)
        diagram.dart(art, (cx, arrows[0]), (cx, arrows[1]), head=4.2, lw=.8, color="black")
        page.text(art, cx + 3.6, arrows[1] - 2.2, "Train")
        figure2.network(art, cx - NETWORK[0], nets, color)
        page.text(art, cx, FOOT["A"], name, color=color, align="center")
    # The two learned circuits are compared.
    a, b = (cx + sign * (NETWORK[1] / 2 + 5) for (cx, *_), sign in zip(columns, (1, -1)))
    diagram.dart(art, (a, nets), (b, nets), head=4.2, lw=.8, color="black", both=True)
    page.text(art, (a + b) / 2, nets - 4, "Compare", align="center")
