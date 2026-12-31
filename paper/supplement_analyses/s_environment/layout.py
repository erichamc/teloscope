# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Native layout of the drawn panels, in points from the upper left. page_layout.py places them on the page."""
TITLE_HEIGHT = 10
PANELS = {"A": (4, 16, 175, 101), "B": (182, 16, 450, 101),
          "C": (4, 118, 131, 203), "D": (136, 118, 450, 203),
          "F": (4, 220, 450, 314)}
# Relative left, top, width and height, within each panel.
AXES = {"decay": ("A", 23, 24, 44, 32), "cue": ("A", 115, 24, 45, 32),
        "reset": ("B", 22, 24, 45, 32), "growth": ("B", 103, 24, 44, 32),
        "pulse": ("C", 24, 24, 51, 32), "gain": ("D", 23, 24, 42, 32),
        "fraction": ("D", 250, 24, 56, 32)}
