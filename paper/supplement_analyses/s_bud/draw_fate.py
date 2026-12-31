# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the two rows on fate regulation from archived and fresh paired measurements."""
import json
from functools import cache
from pathlib import Path
import sys

import numpy as np
from matplotlib.ticker import MaxNLocator
from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
STUDY = HERE.parent / "protuberance_formation/mechanism/secad-move-train2"
sys.path.insert(0, str(PAPER / "main_figures"))
from protrusion_mechanism.initiation_panels import SHORT_COLOR, LONG_COLOR
from protrusion_mechanism.turnover_schematic import BIRTH_EDGE, DEATH_EDGE, CELL_EDGE, CELL_FILL

# Printer's points from each panel's upper-left corner.
SIZE = (532, 105)
CENTERS = (37, 128, 216, 304, 392, 485)
AXIS_WIDTH, AXIS_HEIGHT, AXIS_BOTTOM = 49, 43, 74
DARK = "#252a2e"
NBOOT = 10000


def read(path):
    return json.loads(path.read_text())


@cache
def measurements():
    new = read(HERE / "fate_measurements.json")
    pruning = read(HERE / "pruning_measurements.json")
    counts = read(STUDY / "evidence/spatial-turnover/seeds.json")["seeds"]
    audit = read(STUDY / "feedback_renewal_confirmation.json")
    original = [row for row in counts if "first24" in row]
    ids = [r["seed"] for r in original]
    assert [r["seed"] for r in new["rows"]] == [r["seed"] for r in pruning["rows"]] == ids
    assert new["run"] == pruning["run"] == "secad-move-train2"
    assert new["regions"] == ["sheet", "shaft", "lower_distal", "apex", "detached"]
    assert sorted(map(int, audit)) == list(range(1696, 1728))
    height = []
    for row in audit.values():
        arms = [row["arms"][name] for name in ("native", "shuffle_deaths")]
        for metric in ("births", "deaths", "n_end"):
            assert arms[0][metric] == arms[1][metric]
        height.append([arm["height_end"] for arm in arms])
    data = {k: np.array([[r["first24"][g][k] for g in new["regions"]] for r in original])
            for k in ("hours", "divisions", "deaths")}
    data.update({k: np.asarray([r[k] for r in new["rows"]]) for k in ("broad", "short", "survivors")})
    data.update(fields=np.array([[r["fields"][g] for g in new["regions"]] for r in new["rows"]]),
                height=np.asarray(height), scales=np.asarray(new["scales"]), example=new["example"],
                pruning=np.array([r["mean_detached"] for r in pruning["rows"]]))
    np.testing.assert_array_equal(data["hours"].sum(0), [64068,19750,3391,5529,1841])
    assert (data["short"].shape, data["broad"].shape) == ((39,11), (39,11,2))
    assert np.all(np.diff(data["survivors"], axis=1) <= 0)
    return data


@cache
def bootstrap(n):
    return np.random.default_rng(39400).integers(n, size=(NBOOT, n))


def estimate(numerator, denominator):
    """Pooled mean and paired whole-world percentile interval for each column."""
    b = bootstrap(len(numerator))
    center = numerator.sum(0) / denominator.sum(0)
    sums = numerator[b].sum(1) / denominator[b].sum(1)
    low, high = np.quantile(sums, [.025,.975], axis=0)
    return center, low, high


def label(fig, x, y, words, **kwargs):
    fig.text(x / SIZE[0], 1 - y / SIZE[1], words, fontsize=6, fontweight="normal",
             ha=kwargs.pop("ha", "center"), va="center", **kwargs)


def inset(fig, left, top, width, height):
    return fig.add_axes([left/SIZE[0], 1-(top+height)/SIZE[1], width/SIZE[0], height/SIZE[1]])


def axis(fig, column, heading, xlabel, ylabel):
    center = CENTERS[column]
    ax = inset(fig, center-AXIS_WIDTH/2, AXIS_BOTTOM-AXIS_HEIGHT, AXIS_WIDTH, AXIS_HEIGHT)
    plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)
    ax.patch.set_visible(False)
    ax.grid(False)
    ax.minorticks_off()
    ax.tick_params(which="major", width=.5, pad=2)
    ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2))
    ax.set_ylabel(ylabel, labelpad=1)
    label(fig, center, 10, heading)
    label(fig, center, 95, xlabel)
    return ax


def whiskers(ax, x, arrays, color, *, join=True):
    center, lo, hi = arrays
    ax.vlines(x, lo, hi, color=color, lw=.65)
    ax.plot(x, center, "o-" if join else "o", color=color, lw=.8, ms=2.6)


def key(fig, index, words, colors, styles=None):
    """Colored words, each preceded by a line sample where the line style carries meaning."""
    from matplotlib.lines import Line2D
    left = CENTERS[index] - (52 if styles else 25)
    for j, (phrase, color) in enumerate(zip(words, colors, strict=True)):
        x = left + j*(54 if styles else 31)
        if styles:
            fig.add_artist(Line2D([x/SIZE[0], (x+7)/SIZE[0]], [1-22/SIZE[1]]*2, transform=fig.transFigure,
                                  color=color, lw=.95, ls=styles[j]))
            x += 9
        label(fig, x, 22, phrase, ha="left", color=color)


def tissue(fig, mode, example):
    """Native cell centers with the pre-action graph observer's classifications."""
    ax = inset(fig, 2, 23, 75, 52)
    x, z = np.asarray(example["xz"]).T
    x = (x + 2.5) % 10  # Display shift on the periodic sheet, so no group of cells is split at the edge.
    det = np.asarray(example["detached"])
    tip = np.asarray(example["apex"])
    ax.scatter(x, z, s=5.5, facecolor=CELL_FILL, edgecolor=CELL_EDGE, lw=.3)
    if mode == "region":
        stalk = ~det & (z > 1.5) & (z <= 4)
        for mask, color in [(stalk, CELL_EDGE), (tip, DARK)]:
            ax.scatter(x[mask], z[mask], s=5.5, color=color, lw=.3)
        label(fig, CENTERS[0], 10, "Regional turnover")
        label(fig, 2, 87, "Sheet light · stalk grey · tip black", ha="left")
    else:
        ax.scatter(x[det], z[det], s=7, color=DARK, lw=.3)
        label(fig, CENTERS[0], 10, "Loss of attachment")
        label(fig, CENTERS[0], 87, "Detached cells in black")
    ax.set(xlim=(-.3, 10.3), ylim=(-.4, max(6.5,z.max()+.3)), aspect="equal")
    ax.set_axis_off()
    label(fig, CENTERS[0], 95, f"Hour {example['hour']}")


def paired(ax, numer, denom, labels, *, ylim=None, ticks=None):
    # A world with zero exposure in a category contributes no paired trace there.
    values = np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom != 0)
    ax.plot([0,1], values.T, lw=.4, color="#b8bec2", ms=1, marker="o", zorder=1)
    whiskers(ax, [0,1], estimate(numer, denom), DARK)
    ax.set(xticks=[0,1], xticklabels=labels, xlim=(-.18,1.18))
    if ylim is not None:
        ax.set_ylim(ylim)
    if ticks is not None:
        ax.set_yticks(ticks)


def curve(ax, x, numerator, denominator, color, linestyle="-"):
    center, lo, hi = estimate(numerator, denominator)
    ax.fill_between(x, lo, hi, color=color, alpha=.16, linewidth=0)
    ax.plot(x, center, color=color, ls=linestyle, lw=.95)


def two_groups(values):
    return np.column_stack((values[:,:4].sum(1), values[:,4]))


def draw_turnover(fig, bounds):
    assert tuple(bounds) == (0,0,*SIZE)
    d = measurements()
    tissue(fig, "region", d["example"])
    n = d["hours"]
    regions = [0,1,3]
    names = ["Sheet","Stalk","Tip"]
    ax = axis(fig, 1, "Regional fates", "Cell region", "Events per 100 cell-h")
    for event, color, offset in (("divisions",BIRTH_EDGE,-.05), ("deaths",DEATH_EDGE,.05)):
        whiskers(ax, np.arange(3)+offset, estimate(100*d[event][:,regions], n[:,regions]), color)
    key(fig, 1, ("Division","Death"), (BIRTH_EDGE,DEATH_EDGE))
    ax.set(xticks=range(3), xticklabels=names, xlim=(-.18,2.18), ylim=(0,4.4), yticks=[0,2,4])
    for idx, field, title, yname, limits, ticks in [
        (2,1,"Long-range signal","secD level",(0,35),[0,15,30]),
        (3,2,"Its gradient","secD slope",(0,5.1),[0,2,4]),
    ]:
        ax = axis(fig, idx, title, "Cell region", yname)
        whiskers(ax, range(3), estimate(d["fields"][:,regions,field], n[:,regions]), LONG_COLOR)
        ax.set(xticks=range(3), xticklabels=names, xlim=(-.18,2.18), ylim=limits, yticks=ticks)
    ax = axis(fig, 4, "Tip response to secD", "Sensed secD (×)", "Death chance (%/h)")
    for i, (color, line) in enumerate(((DARK, "-"), (LONG_COLOR, "--"))):
        curve(ax, d["scales"], 100*d["broad"][:,:,i], n[:,3,None], color, line)
    key(fig, 4, ("Low secD slope","High secD slope"), (DARK,LONG_COLOR), ("-","--"))
    ax.set(xlim=(.5,1.5), xticks=[.5,1,1.5], ylim=(0,35), yticks=[0,15,30])
    ax = axis(fig, 5, "Which cells die", "Deaths assigned", "Height (units)")
    paired(ax, d["height"], np.ones_like(d["height"]), ["Learned","Shuffled"], ylim=(0,8), ticks=[0,4,8])


def draw_detachment(fig, bounds):
    assert tuple(bounds) == (0,0,*SIZE)
    d = measurements()
    tissue(fig, "attachment", d["example"])
    n = d["hours"]
    groups = ["Attached","Detached"]
    ax = axis(fig, 1, "Short-range signal", "Cell attachment", "secA level")
    paired(ax, two_groups(d["fields"][:,:,0]), two_groups(n), groups)
    ax = axis(fig, 2, "Tip response to secA", "Sensed secA (×)", "Death chance (%/h)")
    curve(ax, d["scales"], 100*d["short"], n[:,3,None], SHORT_COLOR)
    ax.set(xlim=(.5,1.5), xticks=[.5,1,1.5], ylim=(0,25), yticks=[0,10,20])
    ax = axis(fig, 3, "Observed deaths", "Cell attachment", "Deaths per 100 cell-h")
    paired(ax, 100*two_groups(d["deaths"]), two_groups(n), groups)
    ax = axis(fig, 4, "After detachment", "Hours since loss", "Cells alive (%)")
    curve(ax, np.arange(25), 100*d["survivors"], d["survivors"][:,0,None], DARK)
    ax.set(xlim=(0,24), xticks=[0,12,24], ylim=(0,103), yticks=[0,50,100])
    ax = axis(fig, 5, "secA input to death", "secA given to death rule", "Detached cells")
    paired(ax, d["pruning"], np.ones_like(d["pruning"]), ["Sensed","Held high"], ylim=(0,10), ticks=[0,5,10])
