# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Figure 4, in design units from the upper left of the page.

A design unit prints as 7/6 pt, so the 6-unit type prints at 7 pt and the page is 540 pt wide.

A: the 18 tasks in their six groups, each as an early frame above a late one, and the key to the frames.
B-D: one row per mechanism, read from left to right. The first line gives the task and the key of the row. Three
numbered steps say how the cells solve the task. The last drawing is the same tissue without the key step.
"""
ZOOM = 7 / 6
WIDTH = 540 / ZOOM
LEFT, RIGHT = 17.8, WIDTH - 5
LETTER_X = 3.5
LETTER_A, DROP = 10, 9                          # A letter has its own line: the first line of a panel is DROP below it.

# A: the tasks. Families fill two rows of nine. The boxed tasks come in the order of B-D, and none are neighbors.
GRID = (
    (("Mobile assembly", ("001", "002", "003", "004", "109")), ("Symmetry breaking", ("009", "017", "014")),
     ("Threat elimination", ("123",))),
    (("Positional patterning", ("023", "104", "020")), ("Fate and homeostasis", ("025", "032", "101")),
     ("Signal dynamics", ("105", "108", "110"))),
)
PAIRED = {"B": "109", "C": "017", "D": "123"}   # The tasks that B-D explain: boxed in A, underlined in B-D.
TILE_GAP, FRAME_GAP = 6, 1
TILE = (RIGHT - LEFT - 8*TILE_GAP)/9            # Side of a frame.
PAIR = 2*TILE + FRAME_GAP                       # Height of the early and the late frame.
A1 = LETTER_A + DROP                            # Family names of the first row.
RULE, NAMES, FRAMES = 3.4, 13.2, 23.2           # Below the family names: colored rule, two lines of task name, frames.
GRID_PITCH = FRAMES + PAIR + 11
BOX = 2.3                                       # From the frames of such a task to the middle of its box.
ARROW, REACH = 8.8, 7.5                         # Left of each row, from "Early" to "Late": its middle, and half its length.
KEY = A1 + GRID_PITCH + FRAMES + PAIR + 9.6  # Middle of the key's one line.

# B-D: four columns.
B1 = KEY + 17 + DROP                            # First line of B: the task and the key of the row.
COLUMN = (RIGHT - LEFT)/4
MIDDLES = tuple(LEFT + (i + .5)*COLUMN for i in range(4))
STEPS = (66, 96, 66, 66)                        # Widths of the drawings, centered in their columns.
HEAD, TOP, HIGH = 13.6, 18.8, 38                # Below the first line: headings, drawings, and their height.
CAPTION = TOP + HIGH + 9                        # First of two lines.
FOOT = CAPTION + 7.2
ROW_PITCH = FOOT + 12.5 + DROP
BASELINES = {name: B1 + i*ROW_PITCH for i, name in enumerate("BCD")}
PAGE = (0, 0, WIDTH, BASELINES["D"] + FOOT + 3)

ROWS = [("A", LETTER_A, (LETTER_X,)), *((name, y - DROP, (LETTER_X,)) for name, y in BASELINES.items())]
PANELS = {"A": (1.2, A1 - 6.5, RIGHT + BOX + .8, KEY + 5),
          **{name: (LEFT - 1, y - 6.5, RIGHT + 1, y + FOOT + 2) for name, y in BASELINES.items()}}
