# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build Figure 4: 18 tasks and three extracted mechanisms.

The page is laid out in design units and printed at 7/6, so its type is 7 pt (see ../page.py).

    uv run --locked --group paper python paper/main_figures/figure4/build_page.py --panels
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import page
import survey_drawings as drawings
from page_layout import PAGE, PANELS, ROWS, ZOOM

STEM = "figure4"
DRAW = {"A": drawings.tasks, "B": drawings.migration, "C": drawings.spacing, "D": drawings.immunity}


def render(names, bounds, path, *, whole=False, formats=("pdf",)):
    fig, art = page.canvas(bounds)
    art.ground, art.text_size = "white", 6
    for name in names:
        DRAW[name](art)
    if whole:
        page.letter_panels(art, ROWS)
    page.enlarge(fig)
    found = []
    if whole:
        found += page.text_problems(fig, art, PAGE)
        found += page.ink_problems(fig, art, PANELS, ROWS)
        found += page.drawing_problems(fig)
    page.save(fig, path, formats)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--panels", action="store_true", help="Also write one unlettered page per panel")
    args = parser.parse_args()
    page.setup(ZOOM)
    found = page.layout_problems(PAGE, PANELS, {}, ROWS)
    if found:
        raise SystemExit("\n".join(found))
    if args.panels:
        for name in PANELS:
            render(name, PANELS[name], args.out / "panels" / f"{STEM}_{name}")
    found = render("".join(PANELS), PAGE, args.out / STEM, whole=True, formats=("pdf", "png"))
    print(f"{PAGE[2]*ZOOM:.0f} x {PAGE[3]*ZOOM:.0f} pt")
    print("\n".join(found) if found else "No layout, alignment or text problems")


if __name__ == "__main__":
    main()
