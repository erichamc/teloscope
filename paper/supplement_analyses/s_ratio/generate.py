# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render ratio recovery, signal-response and secretion-tuning analyses at print size."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from biomarl.viz import plotting, task_diagram
from ratio_layout import AXES, FOOT, HEIGHT, INK_LEFT, LETTER_SPACE, LETTER_X, PANELS, PLOTS_BOTTOM, PLOTS_TOP, WIDTH
from analyze import FOLDS, HERE, PULSES, SEEDS, SOURCE, cases_for, policy_row
from screen import draw_screen

FIG2 = HERE.parents[1] / "main_figures/figure2"
sys.path.insert(0, str(FIG2))
import artwork
from artwork import BLUE, PINK, NAIVE, MUTANT, ligand
from population_ratio import GROWTH, receiver, seed14

TITLES = {
    "A": "Naive circuit, biased starts",
    "B": "Naive circuit, pulses of ±12 cells requested",
    "C": "Size after recovery",
    "D": "Two naive training seeds",
    "E": "Naive circuit, tune A secretion",
    "F": "Naive circuit, tune B secretion",
    "G": "Naive circuit, tuned ratios from biased starts",
    "H": "Mutant-trained tuning",
    "I": "Loss of own sensing",
    "J": "Mutant-trained growth maps",
    "K": "Own-signal responses",
    "L": "Partner-signal responses",
    "M": "Loss of partner sensing",
    "N": "Ratio maintenance across training configurations",
}
GROUP = "#626363"  # Group titles, as in Figures 1–3.
BEARING = dict(zip("ABCDEFGHIJKLMN", (52, 161, 92, 156, 165, 156, 85, 154, 132, 45, 161, 156, 151, 151)))
PLAIN = FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−"))
RAMP = mpl.colors.LinearSegmentedColormap.from_list("starting_composition", [PINK, "#834c8e", BLUE])(
    np.linspace(0, 1, 4)
)
CIRCUITS = (("clean", NAIVE), ("ab-ko", MUTANT))
PULSE_COLORS = (BLUE, PINK, BLUE, PINK)
PULSE_LINES = ("-", "-", "--", "--")


@lru_cache(None)
def assay(stage, seed=14):
    with np.load(HERE / f"{stage}_{seed}.npz") as data:
        counts, cases = data["counts"], data["cases"]
        assert data["run_id"].item() == policy_row(seed)["run_id"]
        assert data["framework_digest"].item() == policy_row(seed)["framework_digest"]
    np.testing.assert_array_equal(cases, cases_for(stage))
    assert counts.shape == (
        {"recovery": 338, "lineage": 682, "tuning": 121}[stage],
        len(cases),
        3 if stage == "lineage" else 2,
    )
    np.testing.assert_array_equal(counts[0, :, :2], cases[:, :2])
    assert np.all((counts[:, :, :2] >= 0) & (counts[:, :, :2] <= 32))
    return counts, cases


def frac(counts):
    total = counts[..., :2].sum(-1)
    return np.divide(counts[..., 0], total, out=np.full(total.shape, np.nan), where=total > 0)


def select(stage, arm, seed=14):
    counts, cases = assay(stage, seed)
    mask = np.all(cases[:, :6] == arm, axis=1)
    np.testing.assert_array_equal(cases[mask, 6], SEEDS)
    return counts[:, mask]


@lru_cache(None)
def own_mutants(condition):
    with np.load(seed14.CACHE / f"mutant_{condition}.npz") as d:
        counts = d["series"]
        assert counts.shape == (681, 8, 3) and not counts[:168, :, 2].any()
        np.testing.assert_array_equal(d["seeds"], np.arange(1000, 1008))
        assert (counts[168, :, 2] == 1).all()
    return counts[168:]


@lru_cache(None)
def a_sweep(condition):
    if condition == "clean":
        with np.load(SOURCE / "clean_model/source_learned.npz") as d:
            folds, counts = d["qA_fold"], d["counts"]
            np.testing.assert_array_equal(d["seed"], np.tile(np.arange(26310, 26316), 5))
    else:
        with np.load(SOURCE / "ko_model/tuning_learned.npz") as d:
            cases = d["cases"]
            mask = np.all(cases[:, :2] == 12, axis=1)
            folds = cases[mask, 2]
            np.testing.assert_array_equal(cases[mask, 3], np.tile(np.arange(26320, 26326), 5))
            counts = np.stack(
                [np.vstack([d["count" + t][1:], d["final" + t]])[:, mask] for t in "AB"], -1
            )
    assert counts.shape == (120, 30, 2)
    np.testing.assert_array_equal(folds, np.repeat(FOLDS, 6))
    return np.mean(frac(counts[-32:]), axis=0).reshape(5, 6)


class Panel:
    def __init__(self, fig, bounds, name):
        self.fig, self.bounds, self.name = fig, bounds, name
        self.left, self.top, right, bottom = PANELS[name]
        self.width = right - self.left
        height = bottom - self.top
        self.art = fig.add_axes(self.rect(0, 15, self.width, height - 15), zorder=0)
        self.art.axis("off")
        self.art.set(xlim=(0, self.width), ylim=(height, 15))

    def signal_label(self, ax, species):
        # The field icon and the axis label share a baseline. Draw in printer's points.
        # Figure 2 names a signal in words alone, and so does this page unless --ligands tokens.
        if artwork.ligand_vector():
            return
        self.fig.canvas.draw()
        box = ax.xaxis.label.get_window_extent(self.fig.canvas.get_renderer())
        x, _ = self.art.transData.inverted().transform((box.x0, box.y0))
        for dx, dy in ((0, 0), (3.4, -2.7), (4.5, 1.1)):
            ligand(self.art, x - 9 + dx, FOOT - 1.9 + dy, 1.25, species)

    def rect(self, x, y, w, h):
        left, top, right, bottom = self.bounds
        return [
            (self.left + x - left) / (right - left),
            (bottom - self.top - y - h) / (bottom - top),
            w / (right - left),
            h / (bottom - top),
        ]

    def words(self, x, y, s, *, color="black", ha="center", size=6):
        return self.art.text(x, y, s, va="baseline", ha=ha, fontsize=size, color=color, clip_on=False)

    def axis(self, i, xlabel, ylabel, heading):
        x, w = AXES[self.name][i]
        ax = self.fig.add_axes(self.rect(x, PLOTS_TOP, w, PLOTS_BOTTOM - PLOTS_TOP), facecolor="none")
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.yaxis.labelpad = 1
        ax.xaxis.label.set_verticalalignment("baseline")
        ax.xaxis.set_label_coords(x + w / 2, FOOT, transform=self.art.transData)
        self.words(x + w / 2, 37, heading)
        return ax

    def key(self, x, y, s, color, lw=1, ls="-"):
        self.art.plot([x, x + 7], [y - 2, y - 2], lw=lw, color=color, ls=ls, solid_capstyle="butt")
        self.words(x + 9, y, s, color=color, ha="left")


def mean_iqr(ax, x, ys, color, ls="-", shade=True):
    assert np.isfinite(ys).all(), "Empty-culture ratio needs an explicit accounting"
    if shade:
        lo, hi = np.percentile(ys, [25, 75], axis=1)
        ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(x, ys.mean(1), color=color, lw=0.85, ls=ls)


def target(ax, y=0.5):
    ax.axhline(y, lw=0.5, color=".35", ls=(0, (3, 3)), zorder=0)


def composition_limits(ax):
    ax.set(ylim=(-0.035, 1.035), yticks=[0, 0.5, 1])


def a1(p):
    ax = p.axis(0, "Time (hours)", "A fraction", "Initial A : B")
    starts = ((6, 26), (13, 19), (19, 13), (26, 6))
    # Paired strips show the two starting counts on the same total-count scale.
    for j, ((a, b), color) in enumerate(zip(starts, RAMP)):
        x = 9 + 22 * j
        p.words(x + 4, 23, f"{a}:{b}", color=color)
        p.art.plot([x - 4, x - 4 + 16 * a / 32], [27, 27], lw=1.8, color=BLUE, solid_capstyle="butt")
        p.art.plot([x - 4 + 16 * a / 32, x + 12], [27, 27], lw=1.8, color=PINK, solid_capstyle="butt")
        mean_iqr(ax, np.arange(49), frac(select("recovery", (a, b, 1, 1, 0, 0))[:49]), color)
    target(ax)
    ax.set(xlim=(0, 48), xticks=[0, 24, 48])
    composition_limits(ax)


def a2(p):
    p.key(7, 23, "Add A", BLUE)
    p.key(52, 23, "Add B", PINK)
    p.key(97, 23, "Remove A", BLUE, ls="--")
    p.key(152, 23, "Remove B", PINK, ls="--")
    names = ("A fraction", "A cells", "B cells")
    # Index 168 and 169 are the state immediately before and after the same pulse.
    hours = np.r_[np.arange(-4, 1), np.arange(0, 33)]
    for j, name in enumerate(names):
        ax = p.axis(j, "Time (hours)", "", name)
        for (da, db), color, ls in zip(PULSES, PULSE_COLORS, PULSE_LINES):
            counts = select("recovery", (24, 24, 1, 1, da, db))[164:202]
            ys = frac(counts) if j == 0 else counts[..., j - 1]
            mean_iqr(ax, hours, ys, color, ls)
        ax.plot(
            [0],
            [1.035],
            transform=ax.get_xaxis_transform(),
            marker="v",
            ms=3,
            clip_on=False,
            color="black",
        )
        ax.set(xlim=(-4, 32), xticks=[0, 16, 32])
        if j == 0:
            composition_limits(ax)
            target(ax)
        else:
            ax.set(ylim=(0, 33), yticks=[0, 16, 32])


def a3(p):
    ax = p.axis(0, "Pulse", "Total cells", "Open, before pulse · filled, 168 h after")
    p.key(7, 23, "Start 8 : 8", ".47")
    p.key(67, 23, "24 : 24", ".12")
    for j, (da, db) in enumerate(PULSES):
        for n, offset, color in ((8, -0.1, ".47"), (24, 0.1, ".12")):
            c = select("recovery", (n, n, 1, 1, da, db))[:, :, :2].sum(-1)
            y = c[[-1, 168]].mean(1)
            ax.plot([j + offset, j + offset], [y[1], y[0]], color=color, lw=0.65)
            ax.plot(j + offset, y[1], "o", ms=2.5, mfc="white", mec=color, mew=0.6)
            ax.plot(j + offset, y[0], "o", ms=2, color=color)
    ax.set(
        xlim=(-0.45, 3.45),
        ylim=(0, 65),
        xticks=range(4),
        xticklabels=["+A", "+B", "−A", "−B"],
        yticks=[0, 32, 64],
    )


def a4(p):
    ax = p.axis(0, "Training seed", "A fraction", "168 h after pulse")
    p.words(52, 23, "Dot area, simulations · bar, mean")
    for j, seed in enumerate((14, 15)):
        counts, cases = assay("recovery", seed)
        vals = frac(counts[-1, (cases[:, 4:6] != 0).any(-1)])
        levels, n = np.unique(vals, return_counts=True)
        ax.vlines(j, vals.min(), vals.max(), color=".65", lw=0.6)
        ax.scatter(np.repeat(j, len(levels)), levels, s=3 + 15 * n / n.sum(), color=NAIVE, lw=0)
        ax.scatter(j + 0.12, vals.mean(), marker="_", s=14, color="black", lw=0.8)
    target(ax)
    ax.set(
        xlim=(-0.5, 1.5),
        xticks=[0, 1],
        xticklabels=["14", "15"],
        ylim=(0.48, 0.52),
        yticks=[0.48, 0.5, 0.52],
    )
    ax.set_gid("two_decimals")


def b1(p):
    p.words(80, 23, "Signals relative to a balanced population")
    for i, cell in enumerate("AB"):
        ax = p.axis(i, "A signal (×)", "B signal (×)" if i == 0 else "", f"Type {cell}")
        p.signal_label(ax, "A")
        net, _ = receiver("ab-ko", cell)
        assert net.shape == (201, 201)
        image = ax.imshow(
            net,
            extent=(-0.005, 2.005, -0.005, 2.005),
            origin="lower",
            interpolation="nearest",
            cmap=GROWTH,
            vmin=-1,
            vmax=1,
        )
        ax.set(xlim=(0, 2), ylim=(0, 2), xticks=[0, 1, 2], yticks=[0, 1, 2])
        for l in (0.5, 1.0, 1.5):
            if i == 0:
                ax.axhline(l, color=".45", lw=0.35, ls="--")
            else:
                ax.axvline(l, color=".45", lw=0.35, ls="--")
    p.words(167, 37, "Growth rate")
    cax = p.fig.add_axes(p.rect(156, PLOTS_TOP, 4, PLOTS_BOTTOM - PLOTS_TOP))
    bar = p.fig.colorbar(image, cax=cax, ticks=[-1, 0, 1])
    bar.outline.set_linewidth(0.45)
    cax.tick_params(labelsize=6, length=2, pad=2, width=0.5)
    cax.set_gid("colorbar")


def slices(p, own):
    p.key(4, 23, "Naive", NAIVE)
    p.key(36, 23, "Mutant-trained", MUTANT)
    p.words(88, 23, "Partner" if own else "Own", ha="left")
    for x, level, ls in ((113, "½", ":"), (132, "1", "-"), (148, "1½", "--")):
        p.key(x, 23, level, ".25", ls=ls)
    for j, cell in enumerate("AB"):
        ax = p.axis(
            j,
            "Own signal (×)" if own else "Partner signal (×)",
            "Growth rate" if j == 0 else "",
            f"Type {cell}",
        )
        p.signal_label(ax, cell if own else ("B" if cell == "A" else "A"))
        for condition, color in CIRCUITS:
            net, _ = receiver(condition, cell)
            response = net if cell == "A" else net.T
            for k, ls in zip((50, 100, 150), (":", "-", "--")):
                ax.plot(
                    seed14.LEVELS, response[k] if own else response[:, k], color=color, lw=0.75, ls=ls
                )
        target(ax, 0)
        ax.set(xlim=(0, 2), xticks=[0, 1, 2], ylim=(-1.03, 1.03), yticks=[-1, 0, 1])


def b4(p):
    c, _ = assay("lineage")
    marked = c[169:, :, 2]
    p.words(93, 23, "One naive A cell loses its B-signal reading")
    until_lost = np.argmax(marked == 0, axis=0)
    assert np.all(until_lost > 0) and not np.any(marked[until_lost.max() :])
    ax = p.axis(0, "Hours after loss", "Simulation", "Founder lineage present")
    for i, hour in enumerate(until_lost):
        ax.hlines(i + 1, 0, hour, color=NAIVE, lw=0.85)
        ax.plot(hour, i + 1, "o", ms=2, color=NAIVE)
    ax.set(xlim=(0, 16), xticks=[0, 8, 16], ylim=(0.5, 8.5), yticks=[1, 4, 8])
    # No founder divided, so the mean count is the fraction of cultures with a living mutant.
    assert marked.max() == 1
    ax = p.axis(1, "Hours after loss", "Simulations (fraction)", "Mutant alive")
    ax.step(range(17), marked[:17].mean(1), where="post", color=NAIVE, lw=0.9)
    ax.set(xlim=(0, 16), xticks=[0, 8, 16], ylim=(-0.04, 1.06), yticks=[0, 0.5, 1])


def b5(p):
    p.key(26, 23, "Naive", NAIVE)
    p.key(72, 23, "Mutant-trained", MUTANT)
    p.words(242, 23, "One A cell loses its A-signal reading")
    for j, (title, ylabel) in enumerate(
        (
            ("Descendants in population", "Mutant fraction"),
            ("Descendants within A", "Mutant fraction"),
            ("Whole population", "Total cells"),
        )
    ):
        ax = p.axis(j, "Hours after loss", ylabel, title)
        for condition, color in CIRCUITS:
            c = own_mutants(condition)
            total = c[..., :2].sum(-1)
            y = (c[..., 2] / total, c[..., 2] / c[..., 0], total)[j]
            mean_iqr(ax, np.arange(513), y, color)
        ax.set(xlim=(0, 512), xticks=[0, 256, 512])
        if j < 2:
            composition_limits(ax)
        else:
            ax.set(ylim=(0, 66), yticks=[0, 32, 64])


def tuning_curve(p, which, condition):
    axis = p.axis(0, f"{which} secretion (×)", "A fraction", "Final 32 hours")
    p.signal_label(axis, which)
    data = (
        a_sweep(condition)
        if which == "A"
        else np.stack([frac(select("tuning", (12, 12, 1, f, 0, 0))[-32:]).mean(axis=0) for f in FOLDS])
    )
    grid = np.geomspace(0.25, 4, 100)
    expectation = 1 / (1 + grid) if which == "A" else grid / (1 + grid)
    axis.plot(grid, expectation, color=".3", lw=0.75, ls="--")
    color = NAIVE if condition == "clean" else MUTANT
    p.key(7, 23, "Model", ".3", ls="--")
    p.key(50, 23, "Policy", color)
    for fold, rep in zip(FOLDS, data):
        axis.scatter(np.full(len(rep), fold), rep, s=5, fc="white", ec=color, lw=0.5)
    axis.plot(FOLDS, data.mean(1), "o", ms=2, color=color)
    axis.set_xscale("log", base=2)
    axis.set(xlim=(0.20, 5), xticks=[0.25, 1, 4], xticklabels=["¼", "1", "4"])
    composition_limits(axis)


def c3(p):
    p.key(6, 23, "A-poor", PINK)
    p.key(47, 23, "A-rich", BLUE)
    p.key(94, 23, "16 cells", "black", ls="--")
    p.key(143, 23, "32 cells", "black")
    p.key(188, 23, "Model", ".35", lw=0.5, ls=(0, (3, 3)))
    for j, fold in enumerate((0.5, 2)):
        ax = p.axis(j, "Time (hours)", "A fraction", f"A secretion {fold:g}×")
        for a, b in ((4, 12), (12, 4), (8, 24), (24, 8)):
            y = frac(select("tuning", (a, b, fold, 1, 0, 0))[:49])
            mean_iqr(ax, np.arange(49), y, BLUE if a > b else PINK, "--" if a + b == 16 else "-")
        target(ax, 1 / (1 + fold))
        ax.set(xlim=(0, 48), xticks=[0, 24, 48])
        composition_limits(ax)


DRAW = {
    "A": a1,
    "B": a2,
    "C": a3,
    "D": a4,
    "E": lambda p: tuning_curve(p, "A", "clean"),
    "F": lambda p: tuning_curve(p, "B", "clean"),
    "G": c3,
    "H": lambda p: tuning_curve(p, "A", "ab-ko"),
    "I": b5,
    "J": b1,
    "K": lambda p: slices(p, True),
    "L": lambda p: slices(p, False),
    "M": b4,
    "N": draw_screen,
}


def render(names, bounds, path, lettered):
    l, t, r, b = bounds
    fig = plt.figure(figsize=((r - l) / 72, (b - t) / 72), dpi=288)
    for name in names:
        panel = Panel(fig, bounds, name)
        if lettered:
            fig.text(
                (LETTER_X[name] - 12 * BEARING[name] / 2048 - l) / (r - l),
                1 - (panel.top - LETTER_SPACE + 11.5 - t) / (b - t),
                name,
                fontsize=12,
                fontweight="bold",
                va="baseline",
            )
        panel.words(panel.width / 2, 10, TITLES[name], color=GROUP)
        DRAW[name](panel)
    for ax in fig.axes:
        if not ax.axison or ax.get_gid() == "colorbar":
            continue
        plotting.conform_style(ax, font_size=6, major_tick_length=2.5)
        ax.spines[["top", "right"]].set_visible(False)
        for s in ("bottom", "left"):
            ax.spines[s].set_linewidth(0.5)
        ax.tick_params(which="major", width=0.5, pad=2)
        ax.minorticks_off()
        ax.grid(False)
        if ax.get_gid() == "two_decimals":
            ax.yaxis.set_major_formatter("{x:.2f}")
        elif ax.get_yscale() == "linear":
            ax.yaxis.set_major_formatter(PLAIN)
    fig.canvas.draw()
    if not lettered:
        # The letter is placed from the panel's leftmost ink, so that ink must be where the layout says.
        dark = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].min(axis=2) < 200
        ink = np.where(dark.any(axis=0))[0][0] * 72 / fig.dpi
        if abs(ink - INK_LEFT[names[0]]) > 0.5:
            raise ValueError(f"Ink of {names[0]} starts at {ink:.1f}, not {INK_LEFT[names[0]]}")
        renderer = fig.canvas.get_renderer()
        for ax in fig.axes:
            labels = list(ax.texts)
            if ax.axison:
                labels.extend(
                    [*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label]
                )
            for label in labels:
                if label.get_visible() and label.get_text().strip():
                    box = label.get_window_extent(renderer)
                    if (
                        box.x0 < -0.1
                        or box.y0 < -0.1
                        or box.x1 > fig.bbox.width + 0.1
                        or box.y1 > fig.bbox.height + 0.1
                    ):
                        raise ValueError(f"{names} clips {label.get_text()!r}: {box}")
    plotting.save_figure(
        fig, path, formats=("pdf", "png") if lettered else ("pdf",), dpi=400, transparent=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligands", choices=("vector", "tokens"), default="vector",
                        help="vector: the page, as Figure 2. tokens: the earlier ligand dots beside axis labels, in ligand_tokens/")
    artwork.LIGANDS = parser.parse_args().ligands
    out = HERE if artwork.ligand_vector() else HERE / "ligand_tokens"
    (out / "panels").mkdir(parents=True, exist_ok=True)
    task_diagram.apply_style()
    mpl.rcParams.update(
        {
            "axes.grid": False,
            "axes.linewidth": 0.5,
            "axes.labelpad": 1,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "savefig.bbox": None,
        }
    )
    for name, bounds in PANELS.items():
        render([name], bounds, out / "panels" / f"s_ratio_{name}", False)
    render(PANELS, (0, 0, WIDTH, HEIGHT), out / "s_ratio", True)


if __name__ == "__main__":
    main()
