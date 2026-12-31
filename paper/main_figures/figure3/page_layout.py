# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Figure 3, in design units from the upper left of the page.

A design unit prints as 7/6 pt, so the 6-unit type prints at 7 pt and the page is 540 pt wide.

Row 1  A  the task; B  the spatial capabilities its cells have; C  the learned policy solves it
Row 2  D  one signal pulls and the other pushes; E  so thick tissue grows outward;
       F  turnover shapes the stalk
Row 3  G-H  death spares linking cells; I  how a cell can tell

Letters stand in a gutter left of their panel, so headings share the letter line.
"""
ZOOM = 7 / 6
WIDTH = 540 / ZOOM
RIGHT = WIDTH - 3.5
BASELINES = B1, B2, B3 = (10.4, 135, 275)   # Panel letters.
FEET = (116.8, B2 + 120, B3 + 93.4)         # Lowest line of text in a row.
FLOOR = B3 + 75                             # The x axes of G, H and I.
PAGE = (0, 0, WIDTH, FEET[2] + 3)

LETTERS = {"A": 3.5, "B": 121, "C": 277.5, "D": 3.5, "E": 147, "F": 295, "G": 3.5, "H": 106, "I": 258}
ROWS = [("ABC", B1), ("DEF", B2), ("GHI", B3)]
ROWS = [(row, baseline, tuple(LETTERS[name] for name in row)) for row, baseline in ROWS]
GUTTER = 9.5


def panel(name, right):
    """Ink owned by a panel (left, top, right, bottom). Its letter is excluded."""
    row = next(i for i, (names, _, _) in enumerate(ROWS) if name in names)
    if name == "F":                         # The stalk runs under its letter.
        return (LETTERS[name], B2 + 2.6, right, FEET[row] + 2.1)
    return (LETTERS[name] + GUTTER, BASELINES[row] - 8, right, FEET[row] + 2.1)


PANELS = {name: panel(name, right) for name, right in {
    "A": 118.5, "B": 276, "C": RIGHT, "D": 143, "E": 290, "F": RIGHT, "G": 100, "H": 249, "I": RIGHT}.items()}

# Row 1. A: two square frames. B: four capability tiles. C: 3 x 2 frames.
FRAME = 47.5
FRAMES = (13.5, 13.5 + FRAME + 9)
FRAME_TOP = 35
# B: four spatial capabilities in two columns and two rows.
COLUMNS = (176, 245.5)
B_CENTER = 203                       # Of the tiles, heading and key: midway between the frames of A and C.
TILES = {"Secrete": (0, 0), "Sense": (1, 0), "Adhere": (0, 1), "Move": (1, 1)}
TILE_ROWS = ((32, 61.5), (85, 100))  # Center line of the drawings, first line of the captions.
HALOS = {"secA": 155, "secD": 197}
GAP = .8
FRAMES_LEFT = 288.5                  # C: its letter stands in the gutter left of the frames.
TILE = (RIGHT - FRAMES_LEFT - 2 * GAP) / 3
STRIP = (FRAMES_LEFT, FEET[0] - 2 * TILE - GAP)

# Row 2. Tissue views: left edge, heading baseline, bottom, first caption line, width.
MAP, STAGE = 58, 61
SCENES = {"pull": (14.5, B2, B2 + 42, B2 + 49, MAP), "push": (79, B2, B2 + 42, B2 + 49, MAP),
          1: (158, B2, B2 + 27, B2 + 33.3, STAGE), 2: (227.5, B2, B2 + 27, B2 + 33.3, STAGE),
          3: (158, B2 + 55, B2 + 94.5, B2 + 100.8, STAGE), 4: (227.5, B2 + 55, B2 + 94.5, B2 + 100.8, STAGE)}
CHART = (38, B2 + 75.5, 97, 26)      # D: its title stands 5 above.
KEY_CENTER = 223.2                   # E: color key, on the foot line below the stages.
BASE = (376.8, B2 + 102, 6.7)        # F: x of the stalk axis, y of the basal row, cell pitch.
DRIFT = (-.5, 2.6)                   # F: how far the detached cells are moved toward their callout, in pitches.
# F: the callouts fill the height from the letter line to the sheet, evenly spaced on the right.
CALLOUTS = {"tip": (299, B2 + 20), "stalk": (299, B2 + 64), "detached": (404, B2),
            "link": (404, B2 + 35.5), "flank": (404, B2 + 71)}

# Row 3.
AXES = {"D": CHART, "G": (38, FLOOR - 62, 50, 62), "H": (133, FLOOR - 62, 75, 62), "I": (360, FLOOR - 62, 92, 62)}
COLORBAR = (214, FLOOR - 62, 3.4, 62)
NEIGHBORS = (270, B3 + 6, 1.05)      # I: where the origin of the neighborhood drawing lands, and its scale.
