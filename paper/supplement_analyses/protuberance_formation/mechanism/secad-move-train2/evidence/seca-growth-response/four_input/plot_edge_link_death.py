# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot native checkpoint death probabilities for edge and linking cells."""

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from biomarl.viz import plotting, task_diagram

HERE = Path(__file__).resolve().parent
STEM = "edge_vs_linking_death"


def main():
    with np.load(HERE / "confirmation.npz") as data, np.load(HERE / "edge_cell_labels.npz") as labels:
        np.testing.assert_array_equal(labels["ids"], data["ids"])
        seeds, bud = np.unique(data["ids"][:, 0], return_inverse=True)
        native = np.flatnonzero((data["axes"] == "gA") & (data["scales"] == 1)).item()
        risk = data["probes"][native].astype(float)
        edge, eligible, link = labels["edge"], labels["eligible"], data["link"]
    interior = eligible & ~edge
    np.testing.assert_array_equal(edge | interior, eligible)
    masks = [edge, interior, link, edge & ~link, eligible & link, edge & link, interior & link]
    counts = np.column_stack([np.bincount(bud[m], minlength=len(seeds)) for m in masks])
    sums = np.column_stack([np.bincount(bud[m], weights=risk[m], minlength=len(seeds)) for m in masks])
    pooled = 100 * sums.sum(axis=0) / counts.sum(axis=0)
    by_bud = np.divide(100*sums, counts, out=np.full_like(sums, np.nan), where=counts>0)
    weights = np.random.default_rng(58248).multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), 10000)
    draws = 100 * (weights @ sums) / (weights @ counts)
    ci = np.quantile(draws, [.025, .975], axis=0)
    for i, group in enumerate(("edge", "interior", "link", "non-linking edge", "eligible link",
                               "edge and link", "interior and link")):
        print(group, "cell-hours", counts[:, i].sum(), "buds", (counts[:, i]>0).sum(),
              "mean and 95% interval (%)", pooled[i], ci[:, i])
    for i, group in ((1, "interior"), (2, "link")):
        print("Edge minus", group, "(pp)", pooled[0]-pooled[i],
              np.quantile(draws[:,0]-draws[:,i], [.025,.975]))
        print("Buds with higher edge risk", np.sum(by_bud[:,0]>by_bud[:,i]))

    task_diagram.apply_style()
    mpl.rcParams.update({"font.size": 6, "text.color": "black", "axes.grid": False, "svg.hashsalt": STEM})
    width, height = 78, 99  # Manuscript points.
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([28/width, 21/height, 46/width, 73/height])
    x = [0, 1]
    plotted = [0, 2]  # Edge and linking groups in the comparison above.
    ax.plot(x, by_bud[:, plotted].T, color="#b8bec2", linewidth=.4, marker="o", markersize=1.7,
            markeredgewidth=0, alpha=.65, zorder=1)
    avg = pooled[plotted]
    ax.errorbar(x, avg, yerr=[avg-ci[0,plotted], ci[1,plotted]-avg], fmt="o", color="black",
                markersize=2.8, elinewidth=.8, capsize=2, capthick=.7, zorder=3)
    ax.set(xlim=(-.38,1.38), ylabel="Death probability per hour")
    ax.set_xticks(x, ["Edge\ncells", "Linking\ncells"])
    ax.set_ylim(0, 1.08 * np.nanmax(by_bud[:, plotted]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    plotting.conform_style(ax, font_size=6)
    plotting.save_figure(fig, HERE / STEM, formats=("pdf","svg","png"), transparent=False)


if __name__ == "__main__":
    main()
