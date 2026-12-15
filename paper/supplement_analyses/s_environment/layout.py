# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Final-print point layout, measured from the upper-left page corner."""
TITLE_HEIGHT = 10
PAGE = (0, 0, 452, 315)
PANELS = {"A": (4, 16, 175, 101), "B": (182, 16, 450, 101),
          "C": (4, 118, 131, 203), "D": (136, 118, 450, 203),
          "E": (4, 220, 450, 314)}
ROWS = [(12, "AB"), (114, "CD"), (216, "E")]
# Relative left, top, width and height, within each panel.
AXES = {"decay": ("A", 23, 24, 44, 32), "cue": ("A", 115, 24, 45, 32),
        "reset": ("B", 22, 24, 45, 32), "growth": ("B", 103, 24, 44, 32),
        "pulse": ("C", 24, 24, 51, 32), "gain": ("D", 23, 24, 42, 32),
        "fraction": ("D", 250, 24, 56, 32)}
BEARING = {"A": 52, "B": 161, "C": 92, "D": 156, "E": 165}


def check():
    assert PAGE[2] <= 540 and PAGE[3] <= 648
    for baseline, names in ROWS:
        prev_right = 0
        for name in names:
            x, top, right, foot = PANELS[name]
            assert prev_right <= x < right <= PAGE[2] and baseline < top < foot <= PAGE[3]
            prev_right = right
    for name, left, top, w, h in AXES.values():
        x, y, right, bottom = PANELS[name]
        assert 0 <= left and left+w <= right-x and 0 <= top and TITLE_HEIGHT+top+h <= bottom-y
    for names in ("AB", "CD"):
        assert len({PANELS[n][1]+t+h for n, _, t, _, h in AXES.values() if n in names}) == 1
