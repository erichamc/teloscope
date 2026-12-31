# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Figure 2, in design units from the upper left of the page.

A design unit prints as 7/6 pt, so the 6-unit type prints at 7 pt and the page is 540 pt wide.

Row 1  A    how can circuits maintain homeostasis despite loss-of-sensing mutations? B-D the answer
            in population-size control; E the ratio task
Row 2  F    what ratio-control cells may sense and do; G the learned circuit holds the ratio;
       H-I  it senses the ratio; J the ratio is tunable
Row 3  K    the circuit is not robust, and training with mutants repairs it; L the repaired response;
       M    the two circuits, drawn last, each above its own growth response

Each letter stands on the letter line, GUTTER left of the leftmost ink of its panel.
"""
ZOOM = 7 / 6
WIDTH = 540 / ZOOM
LINE, MAP = (44, 48.5), 48.5        # Axes of the line plots (width, height) and side of the square maps.
BASELINES = (10.4, 118, 225.6)      # Panel letters. The three rows are equally tall.
TOPS = tuple(b + 26.6 for b in BASELINES)                              # Top of every data axes in a row.
FLOORS = (TOPS[0] + LINE[1], TOPS[1] + MAP, TOPS[2] + MAP)             # The x axes of a row.
FEET = tuple(floor + 18.4 for floor in FLOORS)                         # Lowest line of text in a row.
PAGE = (0, 0, WIDTH, FEET[2] + 3)
B1, B2, B3 = BASELINES
RIGHT = WIDTH - 3.5

# Leftmost ink of each panel: the y label of a plot, the drawing of A, the heading of E, the row
# labels of F, the tick labels of I (whose y axis is that of H) and the first cell of M.
INK = {"A": 11, "B": 119, "C": 211.3, "D": 287.5, "E": 381.6,
       "F": 11, "G": 99.3, "H": 200.1, "I": 273.3, "J": 361,
       "K": 11, "L": 128, "M": 224}
GUTTER = 8.5
LETTERS = {name: left - GUTTER for name, left in INK.items()}  # Left ink edge of each letter.
ROWS = [("ABCDE", B1), ("FGHIJ", B2), ("KLM", B3)]
ROWS = [(row, baseline, tuple(LETTERS[name] for name in row)) for row, baseline in ROWS]


def panel(name, right):
    """Ink owned by a panel (left, top, right, bottom). Its letter is excluded."""
    row = next(i for i, (names, _, _) in enumerate(ROWS) if name in names)
    return (INK[name], BASELINES[row] + 3.6, right, FEET[row] + 2.1)


PANELS = {name: panel(name, right) for name, right in {
    "A": 113.5, "B": 207.3, "C": 283, "D": 377, "E": RIGHT,
    "F": 95.5, "G": 196.3, "H": 269.5, "I": 357, "J": RIGHT,
    "K": 104, "L": 199, "M": RIGHT}.items()}


def plot(name, size, offset):
    """Data axes (left, top, width, height), `offset` right of the left edge of their y label."""
    row = next(i for i, (names, _, _) in enumerate(ROWS) if name in names)
    return (INK[name] + offset, TOPS[row], *size)


# Tick labels of two digits put the axes 19.5 right of the y label, those of C 21.2, one digit 16.2.
# I has no y label, and its axes stand 7.1 right of its tick labels.
SQUARE = (MAP, MAP)
AXES = {"B": plot("B", LINE, 19.5), "C": plot("C", LINE, 21.2), "D": plot("D", LINE, 19.5),
        "G": plot("G", SQUARE, 19.5), "H": plot("H", SQUARE, 16.2), "I": plot("I", SQUARE, 7.1),
        "J": plot("J", SQUARE, 19.5), "K": plot("K", SQUARE, 19.5), "L": plot("L", SQUARE, 16.2)}
FOOT = {letter: foot for (row, _, _), foot in zip(ROWS, FEET) for letter in row}
# Baselines of the two heading lines of each row. A one-line heading takes the lower.
HEAD = {letter: (baseline + 11.5, baseline + 18.7) for row, baseline, _ in ROWS for letter in row}
# The ratio-task sketch keeps the artboard of schematics.ratio_task at its own size. Its frame
# (20.62 to 68.68 across, 222.13 to 270.63 down that artboard) takes the height and the floor of the
# axes of B-D. Its heading is centered on the frame and starts 4.5 left of the artboard edge at 11.5.
RATIO_TASK = {"source": (11.5, 222.13), "target": (INK["E"] + 4.5, TOPS[0])}
RATIO_FRAME = (20.62 - 11.5 + INK["E"] + 4.5, TOPS[0], 68.68 - 20.62, 270.63 - 222.13)
assert abs(RATIO_FRAME[3] - LINE[1]) < .01
# The x label of the sketch stands as far below its axis as the y label stands left of its own:
# 4.02, the baseline of the y label (16.60) to the frame (20.62). It hangs by its capital height.
RATIO_XLABEL = RATIO_FRAME[1] + RATIO_FRAME[3] + (20.62 - 16.60) + 6 * 1469 / 2048
