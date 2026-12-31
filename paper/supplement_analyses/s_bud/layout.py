# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Final point layout, measured from the upper-left corner of each page."""
WIDTH = 532
HEIGHT = {"A": 152, "B": 89, "C": 95, "D": 105, "E": 105}
TITLES = {
    "A": "Training runs across signaling and mechanical configurations",
    "B": "Independent starts in the training world",
    "C": "Steering reversal at the tissue edge",
    "D": "Turnover along the bud",
    "E": "Fates after detachment",
}
SCREEN = ((0, 0), (269, 11))   # panel origin x, first parent-condition index
B_RECTS = ((4, 20, 66, 45), (100, 24, 54, 41), (191, 24, 73, 41),
           (296, 24, 46, 41), (379, 24, 45, 41), (462, 24, 64, 41))
ROWS = {}
top = 2
for letter, height in HEIGHT.items():
    ROWS[letter] = (4, top + 18, WIDTH, height)
    top += height + 20
SIZE = (540, top)
assert SIZE[1] <= 648
assert all(0 <= x < x + w <= WIDTH and 0 <= y < y + h <= HEIGHT["B"] for x,y,w,h in B_RECTS)
assert len({y+h for x,y,w,h in B_RECTS}) == 1
assert all(x+w < next_x for (x,y,w,h), (next_x,*_) in zip(B_RECTS, B_RECTS[1:]))
assert all(y+h <= SIZE[1] for x,y,w,h in ROWS.values())
