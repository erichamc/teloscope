# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Geometry of the November 28 Fig2_v1 artboard, in points from the upper left."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SUPPLEMENT = PROJECT / "paper/supplement_analyses"
PAGE = (0, 0, 459.702, 375.633)
# The manuscript page has the width of Figures 1, 3 and 4, with the artboard centered on it.
MANUSCRIPT_WIDTH = 540
# Tight placement pages can extend under a neighboring letter in the row above.
# Bounds include only the artwork owned by that panel.
PANELS = {
    "A": (14.519, 5, 102, 100.472), "B": (102, 14.239, 185.5, 100.472),
    "C": (185.5, 14.239, 272, 100.472), "D": (272, 14.239, 363.683, 100.472),
    "E": (368, 8, 456, 96), "F": (9, 115, 110, 182.8),
    "G": (112, 116, 201, 187.5), "H": (207, 112.5, 290, 190.5),
    "I": (294, 115, 366, 185), "J": (366.5, 113, 454, 187.5),
    "K": (10, 205, 90, 281.5), "L": (92, 208, 177, 279.5),
    "M": (179.5, 201, 253.0, 285), "N": (266.959, 199, 346.5, 282.618),
    "O": (346.5, 207.64, 444.557, 282.618),
    "P": (10, 298, 75.5, 362), "Q": (80, 291.5, 180.5, 372.5),
    "R": (189.5, 294.2, 269, 372.5), "S": (278, 298, 345, 374),
    "T": (357, 297.5, 442.5, 374),
}
GROUPS = {"A-D": "ABCD", "K-L": "KL", "N-O": "NO"}
# Native data axes (left, top, width, height). Each plotted unit has the same
# physical scale as in its linked Matplotlib PDF.
AXES = {
    "A": (49.51, 36.69, 39.578, 33.375), "B": (144.239, 36.69, 36.234, 33.375),
    "C": (221.355, 37.134, 44.516, 33.375), "D": (312.702, 37.134, 36.156, 33.375),
    "E": (398.23, 36.69, 37.984, 33.375), "G": (137.86, 129.19, 41.328, 33.531),
    "H": (235.76, 129.0, 39.578, 33.375), "J": (392.87, 128.99, 41.328, 33.531),
    "M": (203.99, 214.4, 48.131, 48.131), "N": (294.99, 216.85, 42.226, 42.226),
    "O": (372.18, 216.85, 42.226, 42.226), "Q": (104.77, 301.8, 48.131, 48.131),
    "R": (213.47, 301.30, 48.131, 48.131), "S": (299.99, 307.05, 42.226, 42.226),
    "T": (382.13, 306.63, 55.90, 42.645),
}
BANDS = [(14.519, 14.239, 363.683, 100.472), (266.959, 207.64, 444.557, 282.618)]
# All five letters on a row share a baseline. The first letter of each row
# uses A's x origin in place of Illustrator's sub-point offsets.
ROWS = [
    ("ABCDE", 12.163, [3.883, 102.871, 186.046, 272.962, 366.454]),
    ("FGHIJ", 112.866, [3.883, 106.354, 201.226, 288.322, 364.786]),
    ("KLMNO", 200.937, [3.883, 86.433, 172.869, 252.393, 347.877]),
    ("PQRST", 296.001, [3.883, 73.821, 183.213, 270.177, 351.261]),
]
