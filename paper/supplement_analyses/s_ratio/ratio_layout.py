# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Panel bounds and shared baselines in printer's points."""

WIDTH, CONTENT, PITCH = 540, 536, 106
LETTER_SPACE, ROW_GAP = 12, 3.3   # The line of letters above a row, and white space between it and the row before.
# The content stands SHIFT right of the page's edge, so that the first letter of each row has a gutter.
# The last panel of a row has more white space than that at its right.
SHIFT = 9
SCREEN_HEIGHT = 121
ROWS = (
    (("A", 94), ("B", 212), ("C", 126), ("D", 104)),
    (("E", 100), ("F", 100), ("G", 226), ("H", 110)),
    (("I", 344), ("J", 192)),
    (("K", 174), ("L", 174), ("M", 188)),
    (("N", CONTENT),),
)
# Local left edges and widths of the axes, ordered left to right within a panel.
AXES = {
    "A": ((29, 56),),
    "B": ((25, 40), (96, 40), (167, 40)),
    "C": ((30, 82),),
    "D": ((33, 60),),
    "E": ((27, 62),),
    "F": ((27, 62),),
    "G": ((31, 65), (142, 65)),
    "H": ((28, 69),),
    "I": ((32, 68), (150, 68), (263, 68)),
    "J": ((26, 43), (95, 43)),
    "K": ((30, 49), (112, 49)),
    "L": ((30, 49), (112, 49)),
    "M": ((30, 50), (124, 50)),
}
PLOTS_TOP, PLOTS_BOTTOM, FOOT = 43, 86, 103
HEIGHT = 0
PANELS = {}
for row in ROWS:
    top = HEIGHT + LETTER_SPACE + (ROW_GAP if HEIGHT else 0)
    HEIGHT = top + (SCREEN_HEIGHT if row[0][0] == "N" else PITCH)
    assert sum(width for _, width in row) == CONTENT
    left = SHIFT
    for name, width in row:
        PANELS[name] = (left, top, left + width, HEIGHT)
        assert all(0 < x < x + w < width for x, w in AXES.get(name, ()))
        left += width
assert WIDTH <= 540 and HEIGHT <= 648 and 15 < PLOTS_TOP < PLOTS_BOTTOM < FOOT < PITCH

# Left ink edge of each letter. It stands GUTTER left of its panel's leftmost ink, given here in the panel's own
# coordinates and checked by the build. The first letters of the rows share the page's left edge.
LEFT, GUTTER = 4, 11
INK_LEFT = {"A": 5, "B": 7, "C": 7, "D": 8.1, "E": 7, "F": 7, "G": 6, "H": 7, "I": 12.5, "J": 11.4,
            "K": 4, "L": 4, "M": 15.4, "N": 4}
FIRST = {row[0][0] for row in ROWS}
LETTER_X = {name: LEFT if name in FIRST else PANELS[name][0] + INK_LEFT[name] - GUTTER for name in PANELS}
assert all(PANELS[name][0] + INK_LEFT[name] - x >= 9 for name, x in LETTER_X.items())
