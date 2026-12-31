# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Figure 1, in design units from the upper left of the page. A design unit prints as 7/6 pt, so the
6-unit type prints at 7 pt and the page is 540 pt wide.

Rows 1-2  A    cellular capabilities form circuits, circuits give functions, and inverse design goes back
          B-E  the four steps of the framework, numbered 1 to 4, in two rows beside A
Row 3     F-I  population-size control, steps 1 to 3: the goal, what cells can do, learning
Row 4     J-O  step 4 for the same task: response functions, the symbolic circuit and its test
"""
ZOOM = 7 / 6
WIDTH = 540 / ZOOM
RIGHT = WIDTH - 3.5
B1, B2, B3, B4 = BASELINES = (10.4, 112.4, 210.4, 324.9)   # Panel letters.
PAGE = (0, 0, WIDTH, B4 + 100.4)

# Left ink edge of each letter.
LETTERS = {"A": 3.5, "B": 227.4, "C": 349.4,
           "D": 227.4, "E": 349.4,
           "F": 3.5, "G": 103.5, "H": 205.5, "I": 292.5,
           "J": 3.5, "K": 73, "L": 145.5, "M": 210, "N": 286, "O": 373}
ROWS = [("ABC", B1), ("DE", B2), ("FGHI", B3), ("JKLMNO", B4)]
ROWS = [(row, baseline, tuple(LETTERS[name] for name in row)) for row, baseline in ROWS]
BESIDE = [("ABC", 0, 0), ("ADE", 0, 0)]     # Panels that stand side by side: A runs beside both rows of steps.
# Lowest line of text in each row: the labels of B-E, the x labels of H and I (level with the first line of F's reward)
# and the x labels and verbs of J-O.
FEET = (B1 + 87.5, B2 + 83, B3 + 91.9, B4 + 96.9)
FOOT = {letter: foot for (row, _, _), foot in zip(ROWS, FEET) for letter in row}
# Each row's first line below its letters, which carries the step titles, and the line under it. Row 4 sets its panel
# headings on two further lines.
HEAD = {letter: (baseline + 11.5, baseline + 18.7) for row, baseline, _ in ROWS for letter in row}
HEADINGS4 = (B4 + 21, B4 + 28.2)
# In rows 3 and 4 a step can head several panels, so its title stands above the letters. These move down to the first
# line of the panels: the first line of F's heading in row 3, and of the panel headings in row 4.
LETTER_ROWS = list(ROWS)
for row, letters in ((2, B3 + 20), (3, HEADINGS4[0])):
    HEAD |= {letter: (ROWS[row][1] + 1.5, None) for letter in ROWS[row][0]}
    LETTER_ROWS[row] = (ROWS[row][0], letters, ROWS[row][2])

ROW_BOTTOM = (B1 + 90, B2 + 85.5, B3 + 103.5, B4 + 99)


def panel(name, right, left=0, top=3.6):
    """Ink owned by a panel (left, top, right, bottom). left is its distance from the letter, which is excluded."""
    row = next(i for i, (names, _, _) in enumerate(ROWS) if name in names)
    return (LETTERS[name] + left, BASELINES[row] + top, right, ROW_BOTTOM[row])


PANELS = {name: panel(name, right) for name, right in {
    "F": 100.5, "G": 203.5, "H": 289, "I": RIGHT,
    "J": 70, "K": 142.5, "L": 207, "M": 283, "N": 370, "O": RIGHT}.items()}
# The steps stand in two columns. Each drawing starts right of its letter. Shorter arrows inside C make its room.
for name, left, width in (("B", 9, 116), ("C", 8.5, 101.5), ("D", 5.5, 113.4), ("E", 3, 107)):
    PANELS[name] = panel(name, LETTERS[name] + left + width, left)
TRIM = {"C": 4}                         # Length taken out of their long arrows.

# A runs beside both rows of steps. opening.py sets its columns, and multi_agent_problem.py those of B.
PANELS["A"] = (8, B1 + 3.6, 227, ROW_BOTTOM[1])

# Row 3. The goal sketch keeps the artboard of population_size/schematics.py, where its frame runs from 20.99 to 99.35 across
# and from 279.53 to 325.4 down. The axes of H and I take the frame's top and height.
TOP3, HEIGHT3 = B3 + 29.63, 325.4 - 279.53
GOAL = {"source": (5.5, 279.53), "target": (4, TOP3)}
GOAL_FRAME = (20.99 - 1.5, TOP3, 99.35 - 20.99, HEIGHT3)
# From an x axis down to the baseline of its tick labels: the tick and its pad, which keep their
# printed sizes, and the height of a numeral. The x label of F's sketch sits on this line.
TICK_LABELS = (2.5 + 2) / ZOOM + 4.3
# The capabilities drawing is written on the same artboard. Its ink is centered between the
# curves of F and the y label of H.
CAPABILITIES = {"source": (114.8, 279.53), "target": (101.4, TOP3 + 3)}
# Row 4. Five like axes, and the symbolic circuit of Extended Data Fig. 2G, whose verbs (at 74 down
# its artboard, which its ink spans from 26 to 106.5 across) sit on the row's foot.
TOP4, SIZE4 = B4 + 42.5, (42, 36)
CIRCUIT = {"source": (26, 74), "target": (288, FEET[3])}
CIRCUIT_CENTER = 288 + (66.25 - 26)
# Data axes drawn by this figure (left, top, width, height).
AXES = {"H": (228, TOP3, 56, HEIGHT3), "I": (313, TOP3, 124, HEIGHT3),
        "J": (26, TOP4, *SIZE4), "K": (98.5, TOP4, *SIZE4), "L": (163, TOP4, *SIZE4),
        "M": (238, TOP4, *SIZE4), "O": (397, TOP4, *SIZE4)}
# Titles of the steps in rows 3 and 4, by their first panel: where each stands, how it is set there, and the right end
# of the line that carries it across its panels where it heads more than one.
STEP_TITLES = {"F": (LETTERS["F"], "left", None), "G": (LETTERS["G"], "left", None),
               "H": (LETTERS["H"], "left", RIGHT), "J": (LETTERS["J"], "left", RIGHT)}
