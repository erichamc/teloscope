# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Extended Data Fig. 1, in points from the upper left of a 540 pt wide page.

A-D and F are drawn by the functions of generate.py on axes spread by SPREAD: plots and spacing grow
from their native layout (layout.py), type and strokes keep their sizes, and each row spans the
page. E, G and H are stamped as panel PDFs: the simulation loop, policy training, and
training throughput drawn at this width.

Every letter stands in a gutter to the left of its panel, with nothing drawn beneath it. A grey
panel title, or the first line of a stamped panel, shares the letter's baseline.
"""
WIDTH = 540
RIGHT = 526                     # Every row ends here, 14 pt inside the page, as its content starts 16 pt inside.
SPREAD = 1.18
GUTTER = 12                     # From a letter's left ink edge to the leftmost ink of its panel.
BASELINES = (12, 120.5, 229, 372)
B1, B2, B3, B4 = BASELINES
PAGE = (0, 0, WIDTH, B4 + 123)
# Left ink edge of each letter. A, C, E and G share the page's left edge, F shares B's, and H shares D's.
LETTERS = {"A": 4, "B": 237.64, "C": 4, "D": 161.5, "E": 4, "F": 237.64, "G": 4, "H": 161.5}
ROWS = [("AB", B1), ("CD", B2), ("EF", B3), ("GH", B4)]
ROWS = [(row, baseline, tuple(LETTERS[name] for name in row)) for row, baseline in ROWS]

# Drawn panels. INK is the leftmost and rightmost ink of the drawing at this spread, from its content origin. DROP
# runs from the letter baseline down to that origin, and sets the first line of every panel 11.5 pt
# below its title.
INK = {"A": (12.5, 192.1), "B": (6.3, 282.5), "C": (10.3, 140.1), "D": (11.9, 364.4), "F": (1.2, 277.56)}
DROP = {"A": -3, "B": -3, "C": -3, "D": -3, "F": 3}
BASELINE = {name: baseline for row, baseline, _ in ROWS for name in row}
ORIGIN = {name: (LETTERS[name] + GUTTER - left, BASELINE[name] + DROP[name]) for name, (left, _) in INK.items()}
CENTER = {name: LETTERS[name] + GUTTER + (right - left) / 2 for name, (left, right) in INK.items()}

# F: the timestep of generate.py in the width beside E, in native points. "Start" and "Next start" stand
# at the ends of the line of arrows, and the last line of the note is level with the foot of E.
TIMESTEP = {"centers": [63.5, 102, 140.5, 179, 224.4], "heads": 16.3, "inset": (10, 12), "pitch": 12.3, "note": 90.2,
            "leading": 7.2 / SPREAD, "foot": 100,
            "lines": ["The policy senses c$_{1}$ as each step starts. Here it makes and releases c$_{1}$ at rate 1",
                      "and asks to divide, which the 1 h timer allows. Extracellular c$_{1}$ decays at 0.2 per hour."]}

# H: size of its panel page, the margins and gap of its two plots, and the center of its heading. The heading
# shares the letter line, and the x labels are level with the last line of G.
THROUGHPUT = {"size": (357, 131.4), "left": 30.6, "right": 352.6, "gap": 24, "top": 20, "bottom": 21.6, "heading": 6}

# Stamped panels: file in panels/, scale, the leftmost ink and first text baseline in the
# file, and the gutter. The first line sits on the letter baseline. Policy training is narrower than its
# slot, so it is centered between its own letter and that of H, and the letter keeps the left column.
STAMPED = {"E": ("simulation_loop.pdf", 1, .38, 5.57, GUTTER),
           "G": ("policy_training.pdf", .9867, 1.25, 5.40, 31.5),
           "H": ("s_environment_H.pdf", 1, 6.12, 8.1, GUTTER)}
STAMPS = [(path, LETTERS[name] + gutter - ink * scale, BASELINE[name] - first * scale, scale)
          for name, (path, scale, ink, first, gutter) in STAMPED.items()]
