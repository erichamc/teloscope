# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Panel bounds and shared baselines in printer's points."""

WIDTH, PITCH = 536, 106
LETTER_SPACE = 12
SCREEN_HEIGHT = 121
ROWS = (
    (("A", 94), ("B", 212), ("C", 126), ("D", 104)),
    (("E", 192), ("F", 172), ("G", 172)),
    (("H", 186), ("I", 350)),
    (("J", 100), ("K", 100), ("L", 226), ("M", 110)),
    (("N", WIDTH),),
)
# Local left edges and widths of the axes, ordered left to right within a panel.
AXES = {
    "A": ((29, 56),),
    "B": ((25, 40), (96, 40), (167, 40)),
    "C": ((30, 82),),
    "D": ((33, 60),),
    "E": ((26, 43), (95, 43)),
    "F": ((30, 49), (112, 49)),
    "G": ((30, 49), (112, 49)),
    "H": ((30, 50), (124, 50)),
    "I": ((32, 68), (150, 68), (263, 68)),
    "J": ((27, 62),),
    "K": ((27, 62),),
    "L": ((31, 65), (142, 65)),
    "M": ((28, 69),),
}
PLOTS_TOP, PLOTS_BOTTOM, FOOT = 43, 86, 103
HEIGHT = 0
PANELS = {}
for row in ROWS:
    top = HEIGHT + LETTER_SPACE
    HEIGHT = top + (SCREEN_HEIGHT if row[0][0] == "N" else PITCH)
    assert sum(width for _, width in row) == WIDTH
    left = 0
    for name, width in row:
        PANELS[name] = (left, top, left + width, HEIGHT)
        assert all(0 < x < x + w < width for x, w in AXES.get(name, ()))
        left += width
assert WIDTH <= 540 and HEIGHT <= 648 and 15 < PLOTS_TOP < PLOTS_BOTTOM < FOOT < PITCH
