# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Shared paths, palette and page furniture for Fig. S_survey_mechanisms."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import t

from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
GUIDE = HERE / "measurements"
AUDIT = GUIDE / "audit"
INK, NEURAL, SYMBOLIC, PRIOR = "#213038", "#175b80", "#875496", "#8a8f94"
LIGAND, PLUM, GOLD = "#569c60", "#885398", "#c57322"
MUTED, PALE, GREY = "#52585c", "#e2e3e4", "#b6bdc2"
CELLS = ["#9dd8e5", "#e4c7df", "#edc17e"]
ROLES = [("checkpoint", "Neural", NEURAL), ("updated", "Symbolic", SYMBOLIC)]
PAGE_W, PAGE_H = 8.27, 11.69


def read(path):
    return json.loads(path.read_text())


def label(fig, x, y, words, size=9, **kwargs):
    return fig.text(x, y, words, fontsize=size, va="top", color=kwargs.pop("color", INK), **kwargs)


def rule(fig, y, x=.055, end=.95):
    fig.add_artist(Line2D([x, end], [y, y], transform=fig.transFigure, color=PALE, lw=.7))


def sheet(number, title, subtitle):
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), facecolor="white")
    label(fig, .055, .969, title, 18, color=INK)
    label(fig, .056, .921, subtitle, 10)
    label(fig, .973, .025, str(number), 7.5, ha="right", color=MUTED)
    return fig


def panel(fig, x, y, letter, title, *, center=None):
    label(fig, x-.020, y+.013, letter, 18, weight="bold", color="black")
    if center is None:
        label(fig, x+.025, y, title, 10.5)
    else:
        label(fig, center, y, title, 10.5, ha="center")


def axis(fig, rect):
    ax = fig.add_axes(rect)
    plotting.conform_style(ax, color="#17191b", font_size=8.4, major_tick_length=3.5)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(False)
    return ax


def label_endpoints(ax, endpoints):
    """Attach both names to their measured endpoints, including nearly coincident traces."""
    xy = ax.transAxes.inverted().transform
    points = sorted((xy(ax.transData.transform((x, y)))[1], name, color, x, y)
                    for name, color, x, y in endpoints)
    gap = 11 / (ax.get_position().height * ax.figure.get_figheight() * 72)
    low = np.clip(points[0][0], .04, .96-gap)
    high = np.clip(points[1][0], low+gap, .96)
    for (_, name, color, x, y), height in zip(points, (low, high)):
        ax.annotate(name, xy=(x,y), xytext=(1.055,height), textcoords="axes fraction",
                    color=color, va="center", fontsize=8, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-",lw=.65,color=color,shrinkA=1,shrinkB=1))


def paired_stats(values):
    values = np.asarray(values, dtype=float)
    m = values.mean(axis=0)
    d = t.ppf(.975, len(values)-1) * values.std(axis=0, ddof=1) / np.sqrt(len(values))
    return m, m-d, m+d


def family_tag(fig, group):
    """Mark a task page with its main-figure family: a colored rule and the family name."""
    from matplotlib.patches import Rectangle
    fig.add_artist(Rectangle((.055, .9385), .895, 2/(72*fig.get_figheight()), transform=fig.transFigure,
                             facecolor=group["color"], edgecolor="none"))
    label(fig, .95, .958, group["name"], 9, ha="right", color=group["text_color"])
