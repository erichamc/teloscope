# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the secA death fit or binned checkpoint probabilities with held-out cell densities."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.special import expit

from biomarl.viz import plotting, task_diagram

HERE = Path(__file__).resolve().parent
STEM = "seca_natural_death_density"
# Use the same axes as the preceding secA panels. The grid covers every held-out observation.
BIN_WIDTH = .025
X_EDGES = np.linspace(0, 7, 281)
Y_EDGES = np.linspace(0, 9, 361)


def fitted_risk(level, gradient, coefficients):
    intercept, a, g, gg = coefficients
    return expit(intercept + a * level + g * gradient + gg * gradient**2)


def density_contours(ax, points, bandwidth, color, linestyle, enclosed):
    counts, _, _ = np.histogram2d(*points.T, bins=(X_EDGES, Y_EDGES))
    assert counts.sum() == len(points)
    density = gaussian_filter(counts / (len(points) * BIN_WIDTH**2),
                              sigma=bandwidth / BIN_WIDTH, mode="reflect")
    np.testing.assert_allclose(density.sum() * BIN_WIDTH**2, 1)
    # Extend from bin centers to the physical boundaries for contours near zero gradient.
    x = np.r_[X_EDGES[0], (X_EDGES[:-1] + X_EDGES[1:]) / 2, X_EDGES[-1]]
    y = np.r_[Y_EDGES[0], (Y_EDGES[:-1] + Y_EDGES[1:]) / 2, Y_EDGES[-1]]
    density = np.pad(density, 1, mode="edge")
    local = RegularGridInterpolator((x, y), density)(points)
    levels = np.quantile(local, 1 - np.asarray(enclosed))
    coverage = np.array([(local >= threshold).mean() for threshold in levels])
    np.testing.assert_allclose(coverage, enclosed, atol=1 / len(points))
    outlines = ax.contour(x, y, density.T, levels=levels, colors=color,
                          linestyles=linestyle, linewidths=[{.9: .65, .75: .8, .5: .95}[q] for q in enclosed])
    outlines.set_path_effects([pe.Stroke(linewidth=1.35, foreground="white", alpha=.85),
                               pe.Normal()])


def plot_checkpoint_means(ax, points, probabilities, buds, cmap, norm):
    # Use the 0.25-unit grid and coverage rule from the linkage-frequency panel.
    x_edges, y_edges = X_EDGES[::10], Y_EDGES[::10]
    bins = (x_edges, y_edges)
    by_bud = np.stack([np.histogram2d(*points[buds == bud].T, bins=bins)[0]
                       for bud in np.unique(buds)])
    counts = by_bud.sum(axis=0)
    sums = np.histogram2d(*points.T, bins=bins, weights=probabilities)[0]
    assert counts.sum() == len(points)
    np.testing.assert_allclose(sums.sum(), probabilities.sum())
    supported = (counts >= 20) & (np.count_nonzero(by_bud, axis=0) >= 3)
    means = np.full(counts.shape, np.nan)
    np.divide(sums, counts, out=means, where=supported)
    return ax.pcolormesh(x_edges, y_edges, means.T, shading="flat",
                         cmap=cmap.with_extremes(bad="#e5e6e6"), norm=norm,
                         edgecolors="face", linewidth=.07, snap=True)


def main(checkpoint=False):
    saved = json.loads((HERE / "seca_only.json").read_text())
    fit = saved["native_only_training"]["reduced"]
    assert fit["terms"] == ["A", "g", "g2"]
    with np.load(HERE / "confirmation.npz") as data:
        points = data["obs"][:, [0, 2]].astype(float)
        link = data["link"]
        buds = data["ids"][:, 0]
        assert len(np.unique(buds)) == saved["held_out_buds"]
        if checkpoint:
            native = np.flatnonzero((data["axes"] == "gA") & (data["scales"] == 1)).item()
            probabilities = data["probes"][native].astype(float)
            with np.load(HERE / "edge_cell_labels.npz") as geometry:
                np.testing.assert_array_equal(data["ids"], geometry["ids"])
                edge = geometry["edge"]
        else:
            probabilities = fitted_risk(*points.T, fit["coefficients"])
    # A common, pooled Scott bandwidth on each axis keeps anatomical groups comparable.
    bandwidth = points.std(axis=0, ddof=1) * len(points)**(-1 / 6)

    task_diagram.apply_style()
    stem = "seca_checkpoint_death_density" if checkpoint else STEM
    mpl.rcParams.update({"font.size": 6, "text.color": "black", "axes.grid": False,
                         "svg.hashsalt": stem})
    if checkpoint:
        # Square plotting area at the Figure 3 G–H row height (points).
        width, height = 115, 99
        plot_side = 64
        fig = plt.figure(figsize=(width / 72, height / 72))
        plot_bottom = 20 / height
        ax = fig.add_axes([18.5 / width, plot_bottom, plot_side / width, plot_side / height])
        cax = fig.add_axes([84.75 / width, plot_bottom, 3.5 / width, plot_side / height])
        legend_y = 91.75 / height
        # The key ends at the color bar's right edge, clear of the tick label at its top.
        legend_x, legend_loc = 88.25 / width, "center right"
    else:
        fig = plt.figure(figsize=(2.95, 2.27))
        ax = fig.add_axes([.13, .286, .655, .687])
        cax = fig.add_axes([.814, .286, .026, .687])
        legend_y = .103
        legend_x, legend_loc = .50, "center"
    cmap = LinearSegmentedColormap.from_list("mortality", [
        "#fffaf4", "#ffedcf", "#ffc887", "#ed8756", "#c74e38", "#8b262d"])
    # Expand the low-probability range while keeping zero and one on a continuous color scale.
    norm = AsinhNorm(linear_width=.001, vmin=0, vmax=1)
    if checkpoint:
        field = plot_checkpoint_means(ax, points, probabilities, buds, cmap, norm)
        auc = json.loads((HERE / "edge_link_auc.json").read_text())["edge_classifier"]["auc"]
        ax.annotate(f"Edge vs. link\nAUC = {auc:.2f}", xy=(1, 1), xycoords="axes fraction",
                    xytext=(-2, -2), textcoords="offset points", ha="right", va="top",
                    fontsize=6, color="black")
    else:
        x, y = np.meshgrid(X_EDGES, Y_EDGES)
        surface = fitted_risk(x, y, fit["coefficients"])
        # Place image pixel centers on the coordinates where the equation was evaluated.
        extent = [X_EDGES[0] - BIN_WIDTH/2, X_EDGES[-1] + BIN_WIDTH/2,
                  Y_EDGES[0] - BIN_WIDTH/2, Y_EDGES[-1] + BIN_WIDTH/2]
        field = ax.imshow(surface, extent=extent, origin="lower", aspect="auto",
                          interpolation="bilinear", cmap=cmap, norm=norm)
    if checkpoint:
        groups = [("Linking cells", link), ("Edge cells", edge)]
    else:
        groups = []
        for key, label, mask in (("linkage", "Linkage", link), ("nonlinkage", "Non-linkage", ~link)):
            mean = probabilities[mask].mean()
            np.testing.assert_allclose(mean, fit["groups"][key]["mean"])
            assert mask.sum() == saved["groups"][key]["cell_hours"]
            groups.append((f"{label} (mean {mean:.2%})", mask))
    handles = []
    enclosed = (.75, .50) if checkpoint else (.90, .75, .50)
    for (label, mask), (color, style) in zip(groups, [("#125679", "-"), ("#232323", "--")]):
        density_contours(ax, points[mask], bandwidth, color, style, enclosed)
        handles.append(Line2D([], [], color=color, ls=style, lw=.9, label=label))

    ax.set(xlim=(0, 7), ylim=(0, 9), xticks=np.arange(0, 8), yticks=[0, 2, 4, 6, 8],
           xlabel="secA level" if checkpoint else "secA concentration (native units)",
           ylabel="secA gradient magnitude" if checkpoint else "secA gradient magnitude (native units)")
    plotting.conform_style(ax, font_size=6)
    ticks = [0, .001, .01, .1, 1]
    bar = fig.colorbar(field, cax=cax, ticks=ticks)
    bar.set_ticklabels(["0%", "0.1%", "1%", "10%", "100%"])
    bar.minorticks_off()
    label = "Death probability per hour" if checkpoint else "Fitted hourly death probability"
    bar.set_label(label, fontsize=6, color="black", labelpad=1 if checkpoint else 3)
    if checkpoint:
        bar.ax.yaxis.label.set(rotation=270, verticalalignment="bottom")
    bar.ax.tick_params(colors="black", labelsize=6)
    bar.outline.set_linewidth(plotting.SPINE_WIDTH)

    if checkpoint:
        handles.reverse()
    fig.legend(handles=handles, loc=legend_loc, bbox_to_anchor=(legend_x, legend_y), ncol=2,
               title="Cell density contours" if checkpoint else None, title_fontsize=6,
               labelspacing=.15 if checkpoint else mpl.rcParams["legend.labelspacing"],
               frameon=False, handlelength=1 if checkpoint else 2.1,
               handletextpad=.3 if checkpoint else .6, columnspacing=.65 if checkpoint else 1.6,
               labelcolor="black", fontsize=6, borderaxespad=0)
    if not checkpoint:
        fig.text(.50, .033, "Contours enclose 50%, 75% and 90% of each group’s cell-hours.",
                 ha="center", va="center", size=6)
    plotting.save_figure(fig, HERE / stem, formats=("pdf", "svg", "png"), transparent=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="store_true", help="plot the native checkpoint probabilities")
    main(parser.parse_args().checkpoint)
