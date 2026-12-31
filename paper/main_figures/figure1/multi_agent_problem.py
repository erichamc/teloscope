# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""B: a biological system becomes a multi-agent problem, with a goal that is scored and the rules of its environment.

One statement splits into a goal and an environment. The goal is a reward plot whose states are small tissues of the protuberance task. All of B is an illustration: the curve is not the reward of a run.
"""
import numpy as np
from matplotlib.patches import Circle, Polygon

from biomarl.viz import task_diagram as d

import page
from circuits import BASE, BLUE, RISE
from framework_drawings import STEPS, arrow, frame, marks, step_title, trace
from page_layout import FOOT, HEAD, PANELS

STATEMENT = "Convert biological system\nto multi-agent problem"
LEFT, FOOT_B, HEAD_B = PANELS["B"][0], FOOT["B"], HEAD["B"][0]
STATEMENT_B = HEAD_B + 15.4                             # First line of the statement.
FORK, TIPS = STATEMENT_B + page.LEADING + 5.4, STATEMENT_B + page.LEADING + 10
NAMES = TIPS + 6.2                                     # Baseline of the names of the two columns.
# Two columns of one width, each with a picture above a block that ends on the foot. The pictures share their top and
# bottom, and so do the blocks.
PLOT = (LEFT + 6.8, NAMES + 2.7, 44, 12.8)              # The reward plot: left, top, width, height.
GOAL_B = PLOT[0] + PLOT[2]/2
ENVIRONMENT_B = GOAL_B + 55.4
CENTER_B = (GOAL_B + ENVIRONMENT_B)/2                    # The title, the statement and the stem of the arrow.
# States of the tissue along the x axis: the cells in each row above the sheet.
STATES = [(), (1, 2, 1, 2, 1), (5, 4, 3)]


def state(art, x, floor, rows, *, r=.9, pitch=1.86):
    """A sheet of cells on its base, and what has grown on it."""
    for row, (count, colors) in enumerate([(7, BASE), (6, BLUE), *((n, BLUE) for n in rows)]):
        for n in range(count):
            center = (x + pitch*(n - (count - 1)/2), floor - r - pitch*RISE*row)
            art.add_patch(Circle(center, r, fc=colors[0], ec=colors[1], lw=.32, zorder=3))


def goal(art):
    """The reward is highest for one state of the tissue, a tall and narrow protuberance."""
    x, y, w, h = PLOT
    frame(art, x, y, w, h)
    xs = np.linspace(.015, .985, 160)
    trace(art, x, y + 1.6, w, h - 2.4, xs, np.exp(-((xs - .5)/.13)**2), color=d.INK, lw=.9)
    page.text(art, x - 2.4, y + h/2, "Reward", rotation=90, rotation_mode="anchor", align="center")
    for n, rows in enumerate(STATES):
        state(art, x + w*(n + .5)/3, FOOT_B - 6, rows)
    art.plot([GOAL_B]*2, [y + 2.4, y + h], color="black", lw=.6, ls=(0, (1, 1.2)))
    page.text(art, GOAL_B, FOOT_B, "Target", align="center")


def environment(art):
    """The rules of the environment, written down in a document: the icon of fig1_simulation_loop with a folded corner."""
    w, h, fold = 10.4, PLOT[3], 3.2
    x, y = ENVIRONMENT_B - w/2, PLOT[1]
    art.add_patch(Polygon([(x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h)], fc="white",
                          ec=d.INK, lw=.7, joinstyle="round", zorder=3))
    marks.line(art, [(x + w - fold, y), (x + w - fold, y + fold), (x + w, y + fold)], d.INK, lw=.7, zorder=4)
    for dy, length in ((3.2, 3.6), (5.6, 6.8), (8, 5), (10.4, 6.2)):
        marks.line(art, [(x + 1.8, y + dy), (x + 1.8 + length, y + dy)], d.MUTED, lw=.6, zorder=4)
    page.text(art, ENVIRONMENT_B, FOOT_B - 2*page.LEADING, "Signal channels,\ncell constraints,\nperturbations",
              align="center")


def specify_goal(art):
    step_title(art, CENTER_B, HEAD_B, *STEPS["B"])
    page.text(art, CENTER_B, STATEMENT_B, STATEMENT, align="center")
    marks.line(art, [(CENTER_B, FORK - 2.8), (CENTER_B, FORK)], d.INK, lw=.65)
    marks.line(art, [(GOAL_B, FORK + 1), (GOAL_B, FORK), (ENVIRONMENT_B, FORK), (ENVIRONMENT_B, FORK + 1)], d.INK, lw=.65)
    for x, name in ((GOAL_B, "Goal"), (ENVIRONMENT_B, "Environment rules")):
        arrow(art, (x, FORK), (x, TIPS))
        page.text(art, x, NAMES, name, align="center")
    goal(art)
    environment(art)
