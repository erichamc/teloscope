# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Generate unlettered Figure 2 panels from their original analyses and drawings."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from biomarl.viz import plotting, task_diagram
import artwork
from artwork import inset
from layout import AXES, BANDS, HERE, PANELS
from schematics import DRAW


def draw(letter, out, series):
    left, top, right, bottom = PANELS[letter]
    fig = plt.figure(figsize=((right-left)/72, (bottom-top)/72))
    art = fig.add_axes([0, 0, 1, 1], zorder=2)
    art.set(xlim=(left, right), ylim=(bottom, top), autoscale_on=False)
    art.set_axis_off()
    for bx0, by0, bx1, by1 in BANDS:
        x0, y0 = max(left, bx0), max(top, by0)
        x1, y1 = min(right, bx1), min(bottom, by1)
        if x1 > x0 and y1 > y0:
            fig.add_artist(Rectangle(((x0-left)/(right-left), (bottom-y1)/(bottom-top)),
                                     (x1-x0)/(right-left), (y1-y0)/(bottom-top),
                                     transform=fig.transFigure, facecolor="#efefef",
                                     edgecolor="none", zorder=-1))
    if letter in DRAW:
        DRAW[letter](art)
    else:
        ax = inset(art, AXES[letter])
        ax.patch.set_visible(False)
        plotting.conform_style(ax, font_size=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
        if letter in "ABCDEGHJ":
            from population_size import render
            render(letter, ax, art, series)
        else:
            from population_ratio import render
            render(letter, ax, art)
    formats = ("pdf", "png", "svg") if letter in DRAW else ("pdf", "png")
    return plotting.save_figure(fig, out / f"figure2_{letter}", formats=formats, dpi=400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", default="".join(PANELS), help="Letters to render, e.g. ABCD or KL")
    parser.add_argument("--series", type=Path, help="Reuse numerical policy series from replay_population_size.py")
    parser.add_argument("--out", type=Path, help="Default: this folder, or ligand_tokens/ for the earlier dot drawing")
    parser.add_argument("--ligands", choices=("vector", "tokens"), default="vector",
                        help="vector: the figure, with Figure 1's ligand vector. tokens: the earlier dot clusters")
    parser.add_argument("--assemble", action="store_true", help="Compose the panel PDFs into groups and the full page")
    parser.add_argument("--pdf-python", default=sys.executable, help="Interpreter with pypdf, reportlab and pypdfium2")
    args = parser.parse_args()
    if not args.panels or not set(args.panels) <= PANELS.keys():
        parser.error("Select panel letters A through T")
    artwork.LIGANDS = args.ligands
    # The earlier drawing never overwrites the figure unless a folder is named.
    args.out = args.out or (HERE / "ligand_tokens" if args.ligands == "tokens" else HERE)
    (args.out / "panels").mkdir(parents=True, exist_ok=True)
    task_diagram.apply_style()
    mpl.rcParams.update({"axes.grid": False, "savefig.bbox": None})
    series = args.series or HERE / "population_size.npz"
    for letter in dict.fromkeys(args.panels):
        draw(letter, args.out / "panels", series)
    if args.assemble:
        subprocess.run([args.pdf_python, HERE / "assemble.py", "--out", args.out], check=True)


if __name__ == "__main__":
    main()
