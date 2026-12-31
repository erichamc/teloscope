# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Figure 5: cycles between Teloscope and experiments on synthetic and natural circuits. A schematic.

The page helpers are those of ../page.py, and the marks those of Figure 2.

    uv run --locked --group paper python paper/main_figures/figure5/build_page.py
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import page
from cycle_layout import PAGE, ZOOM
import cycle_drawings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    page.setup(ZOOM)
    fig, art = page.canvas(PAGE)
    for draw in cycle_drawings.DRAW:
        draw(art)
    page.enlarge(fig)
    found = page.text_problems(fig, art, PAGE) + page.drawing_problems(fig)
    page.save(fig, args.out / "figure5", ("pdf", "png"))
    print(f"{PAGE[2]*ZOOM:.0f} x {PAGE[3]*ZOOM:.0f} pt")
    print("\n".join(found) if found else "No text or clearance problems")


if __name__ == "__main__":
    main()
