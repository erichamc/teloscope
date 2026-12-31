# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Extended Data Fig. 4, in design units (7/6 pt) from the upper left.

Row 1  A    the spatial capabilities of Teloscope
Row 2  B-E  scaling of the spatial simulator
Row 3  F-H  the protuberance task of Figure 3 in full: capabilities, adhesion, signal ranges,
            in a box that carries the name of the task
"""
ZOOM = 7 / 6
WIDTH = 540 / ZOOM
RIGHT = WIDTH - 3.5
GUTTER = 12                                  # A letter stands left of its panel.
BASELINES = (10.4, 105, 206)
B1, B2, B3 = BASELINES
FEET = (B2 - 16, B2 + 72, B3 + 114)
BOX = (1, B3 - 17, WIDTH - 1, FEET[2] + 7)     # Around F-H. Its label interrupts the top edge.
PAGE = (0, 0, WIDTH, BOX[3] + 1)
PRINT = tuple(v * ZOOM for v in PAGE)
SCALING = (WIDTH - 3) / 4                    # Width of one scaling panel.
LETTERS = {"A": 3.5, **{name: 3.5 + i * SCALING for i, name in enumerate("BCDE")}, "F": 7, "G": 194, "H": 311}
ROWS = [("A", B1), ("BCDE", B2), ("FGH", B3)]
ROWS = [(row, baseline, tuple(LETTERS[name] for name in row)) for row, baseline in ROWS]
PANELS = {"A": (15, 2, RIGHT, FEET[0]), "F": (19, B3 - 6, 190, FEET[2] + 2.1),
          "G": (206, B3 - 6, 307, FEET[2] + 2.1), "H": (323, B3 - 6, RIGHT, FEET[2] + 2.1)}

COLUMNS = (132, 171)                         # F: checkbox columns of cell types A and B.
TABLE_TOP, TABLE_STEP = B3 + 26, 9.75
PAIRS = (B3 + 36, B3 + 91)                   # G: center lines of the two adhesion drawings.
AXES = {"H": (344, B3 + 13, 96, 49)}
RATES = B3 + 98                              # H: first line of the rate table.

STRIP_WIDTH = 446                            # A: the tiles are respaced, not rescaled, to this width.
STAMPS = [("s_spatial_optimization_A.pdf", 10 * ZOOM, 5.2 * ZOOM, ZOOM)]
STAMPS += [(f"s_spatial_optimization_{name}.pdf", (LETTERS[name] - 1) * ZOOM, (B2 - 12) * ZOOM, ZOOM)
           for name in "BCDE"]
