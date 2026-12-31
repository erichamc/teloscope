# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Figure 3H. Local secA sensing and protection of linking cells in the lattice model."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Circle, Patch
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

from biomarl.viz import plotting
from fig1_cell_ligands.draw import notched_arrow


LEVEL = LinearSegmentedColormap.from_list("secA_level", ["#fff7e0", "#f8d477", "#dc9a1c", "#8f5a08"])
AMBER, RANDOM = "#d9951a", "#858b94"
NAMES = {"End": "End", "Edge": "Edge", "Surrounded": "Interior", "Link": "Link"}
GEOMETRY_COLORS = {"End": "#bd6a14", "Edge": "#a85068", "Interior": "#398465", "Link": "#326c9c"}
TEXT = dict(fontfamily="Helvetica", fontsize=6, color="black", fontweight="normal")


def caption(ax, x, y, value, *, align="center", va="center", color="black"):
    ax.text(x, y, value, ha=align, va=va, linespacing=1.10, **(TEXT | {"color": color}))


def neighborhoods(page, data, left=0):
    pitch = 6.6
    for index, example in enumerate(data["example"]["types"]):
        row, column = divmod(index, 2)
        x, y = left + 13 + 27 * column, 22 + 25 * row
        for neighbor in example["neighbours"]:
            kind = neighbor["kind"]
            if not kind:
                continue
            site = (x + pitch * neighbor["dx"], y - pitch * neighbor["dy"])
            # Overlapping translucent disks give each occupied source a radial fade.
            for radius in np.linspace(.78, .49, 12):
                page.add_patch(Circle(site, radius * pitch, fc=AMBER, ec="none",
                                      alpha=.065, zorder=.5))
            page.add_patch(Circle(site, .46 * pitch, fc="#e6e8ec" if kind == 1 else "#cdd2d9",
                                  ec="#aab1bb", lw=.5))
        link = example["name"] == "Link"
        page.add_patch(Circle((x, y), (.42 if link else .46) * pitch,
                              fc=LEVEL(example["level"] / 9), ec="black" if link else "#8f5a08",
                              lw=1.15 if link else .65, zorder=3))
        length = 1.35 * pitch * example["gradient"] / 2.82
        if length:
            tip = (x + length * example["ux"], y - length * example["uy"])
            notched_arrow(page, (x, y), tip, head=min(3.1, .95 * length), color="black",
                          lw=min(.65, .24 * length))
        name = NAMES[example["name"]]
        caption(page, x, y - 17 if row == 0 else y + 17, name, color=GEOMETRY_COLORS[name])


def chart(page, left, width, xlabel, ylabel, *, top=29.0, plot_height=44.5):
    height = page.get_ylim()[0]
    page_width = page.get_xlim()[1]
    ax = page.inset_axes([left / page_width, 1 - (top + plot_height) / height,
                          width / page_width, plot_height / height])
    ax.set_xlabel(xlabel, labelpad=1.5, **TEXT)
    ax.set_ylabel(ylabel, labelpad=1.2, **TEXT)
    plotting.conform_style(ax, font_size=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    return ax


def signal_map(page, readings, left=26):
    width = 84
    ax = chart(page, left, width, "secA level", "secA gradient magnitude",
               top=4, plot_height=64)
    x = np.linspace(0, 9, 361)
    y = np.linspace(0, 3.5, 141)
    dx, dy = x[1], y[1]
    x_edges = np.r_[x - dx/2, x[-1] + dx/2]
    y_edges = np.r_[y - dy/2, y[-1] + dy/2]
    points, weight = readings["points"], readings["count"]
    handles = []
    for i, name in enumerate(readings["names"]):
        color = GEOMETRY_COLORS[name]
        handles.append(Patch(facecolor=color, edgecolor="none", label=name))
        select = readings["kind"] == i
        locations, counts = points[select], weight[select]
        histogram = np.histogram2d(*locations.T, bins=(x_edges, y_edges), weights=counts)[0]
        assert histogram.sum() == counts.sum()
        density = gaussian_filter(histogram / (counts.sum()*dx*dy), (.20/dx, .10/dy), mode="reflect")
        sampled = RegularGridInterpolator((x, y), density)(locations)
        # Threshold by the density at each observation, with its original multiplicity.
        masses = np.array([.90, .75, .50, .25])
        thresholds = np.quantile(np.repeat(sampled, counts), 1 - masses)
        for threshold, target in zip(thresholds, masses):
            above = counts[sampled > threshold].sum() / counts.sum()
            inclusive = counts[sampled >= threshold].sum() / counts.sum()
            assert above <= target + 1/counts.sum() and inclusive >= target - 1/counts.sum()
        levels = [*thresholds, np.nextafter(density.max(), np.inf)]
        ax.contourf(x, y, density.T, levels=levels,
                    colors=[to_rgba(color, a) for a in (.15, .32, .55, .84)], antialiased=True)
        ax.contour(x, y, density.T, levels=thresholds, colors=[color], linewidths=[.3, .35, .4, .45])
    ax.xaxis.labelpad = .773  # Align the secA level caption with Figure 3I.
    ax.set(xlim=(0, 9), ylim=(0, 3.2), xticks=[0, 3, 6, 9], yticks=[0, 1, 2, 3])
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=6,
              labelcolor="black", handlelength=.8, handletextpad=.4, labelspacing=.25,
              borderpad=0, borderaxespad=.35)


def extension(page, data):
    left, width = 248.5, page.get_xlim()[1] - 252.5
    caption(page, left + width / 2, 2, "Protection at equal\nexpected death rates", va="top")
    ax = chart(page, left, width, "Deaths per 100 cell-hours", "Buds reaching row 20 (%)")
    for series, color in (("reach_random", RANDOM), ("reach_secA_rule", AMBER)):
        ax.plot(data["death_rates"], data[series], color=color, lw=1, marker="o", ms=2.0,
                mew=0, clip_on=False, zorder=3)
    ax.set(xlim=(0, 6.2), ylim=(0, 104), xticks=[0, 2, 4, 6], yticks=[0, 50, 100])
    ax.text(.45, 7, "Random\ndeath", ha="left", va="bottom", linespacing=1.0, **TEXT)
    ax.text(4.7, 48, "secA\nrule", ha="center", va="bottom", linespacing=1.0, **TEXT)


def neighborhoods_and_contours(page, data, readings, *, left=0):
    neighborhoods(page, data, left=left)
    signal_map(page, readings, left=left + 69)


def draw_lattice_panel(page, data, readings):
    neighborhoods_and_contours(page, data, readings, left=36)
    extension(page, data)
