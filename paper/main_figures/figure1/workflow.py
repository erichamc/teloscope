# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the problem specification and circuit-design loop in Figure 1C."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from biomarl.viz import plotting, task_diagram


def main():
    task_diagram.apply_style()
    # Local coordinates are printer's points on the manuscript artboard.
    left, top, width, height = 270, 18, 78, 94
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(left, left + width), ylim=(top + height, top))
    ax.set_axis_off()
    for x, baseline, line in [
        (280.368, 27.05, "Specify multicellular"), (296.040, 34.25, "problem"),
        (278.022, 49.10, "Obtain cell interaction"), (275.358, 56.30, "circuits that solve it with"),
        (287.358, 63.50, "multi-agent RL"), (286.188, 78.80, "Explain learned"),
        (289.362, 86.00, "circuit design"), (279.689, 100.65, "Explore design space"),
        (275.189, 107.85, "through problem variants"),
    ]:
        ax.text(x, baseline, line, family="Helvetica", size=6, ha="left", va="baseline", color="black")
    for x, start in [(306.876, 36.191), (306.876, 66.670), (306.868, 88.220)]:
        ax.plot([x, x], [start, start + 3.496], color="black", lw=.5, solid_capstyle="butt")
        task_diagram.dart_head(ax, (x, start + 6.481), (x, start), head=4.389, color="black")
    shaft_x, _ = task_diagram.dart_head(ax, (334.106, 29.585), (342.878, 29.585), head=4.975, color="black")
    ax.plot([shaft_x, 342.878, 342.898, 339.302], [29.585, 29.585, 100.953, 100.953],
            color="black", lw=.5, solid_capstyle="butt", solid_joinstyle="miter")
    with plotting.temporary_style(**{"savefig.bbox": None, "svg.fonttype": "none"}):
        plotting.save_figure(fig, Path(__file__).with_name("workflow"), formats=("pdf", "svg"))


if __name__ == "__main__":
    main()
