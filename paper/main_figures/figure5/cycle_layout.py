# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Layout of Figure 5, in design units (type is 6 units) from the upper left. Printed at 7/6."""
ZOOM = 7 / 6
MIDDLE = 135.5                              # Axis of the drawing. The two cycles mirror each other about it.

BOX = (76, 13, 3)                           # Teloscope: width, height and top. As wide as the stack.
STACK = (52, 38, 47, 12, 8.5)               # Front card: width, height and top, and the steps right and up to the next.
DESIGN = (3, 6.3)                           # Name of a design, from the upper left corner of its card.
DOWN = (17.5, 1.7, 6)                       # Arrows to the designs: start, gap above a card, and place from its left edge.
VARIANTS = (4, 25)                          # Name of the arrows: gap right of the last one, and baseline.

CARD = (60, 31, 103, 8)                     # Cards of the experiments: width, height, top, and gap between them.
GROUPS = (2, 141)                           # Left edges of the two pairs of cards.
MORE = (2, .55)                             # Dots between the cards of a pair: their spacing and radius.
SMALL = (15.2, .45)                         # Circuit in a card: its middle from the left edge, and its scale.
PLOT = (37.5, 3, 19.5, 18)                  # Axes in a card: left, top, width and height.
CAPTION = 142                               # First baseline of the words under a pair.

FORK = (87, 93, 101)                        # Arrows to the experiments: start, height of the branch, and tips.
FORK_NAME = 90.3                            # Baseline of the labels above the branch, from its outer corners inward.
RETURN = (103.5, 101, 9.5, 41.5)            # Return to Teloscope: distance from the axis, start, corner, and tip.
RETURN_NAME = 99.5                          # Left edge of the words inside the left one, as a distance from the axis.
RETURN_WORDS = 50                           # First baseline of those words.

PLACES = ((273, 3, 85, "Computer"), (273, 88.5, 151, "Experiment"))   # Brackets: left edge, top, bottom.
PAGE = (0, 0, 289, 153)
