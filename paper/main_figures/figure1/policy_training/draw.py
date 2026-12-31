# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw policy training, panel G of Extended Data Fig. 1."""

from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from biomarl.viz import plotting
from biomarl.viz import task_diagram as d

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1]))
from fig1_simulation_loop.draw import arrow, elbow, label


WIDTH, HEIGHT = 104, 128
INDIVIDUAL_REWARD = "#A74810"
POPULATION_REWARD = "#245A91"


def reward_dot(ax, x, y, hue, intensity, radius=1.6):
    # Opaque tints keep the timeline shaft from showing through pale dots.
    fill = tuple(1 - intensity * (1 - channel) for channel in mpl.colors.to_rgb(hue))
    ax.add_patch(Circle((x, y), radius, facecolor=fill, edgecolor=hue, lw=.4, zorder=4))


def weights(ax, x, name, color, opacities):
    for index, opacity in enumerate(opacities):
        row, col = divmod(index, 3)
        ax.add_patch(Rectangle((x + col * 2.5, 14 + row * 2.5), 2.5, 2.5,
                               fc=color, alpha=opacity, ec="none"))
    ax.add_patch(Rectangle((x, 14), 7.5, 5, fill=False, ec=d.INK, lw=.5))
    label(ax, x + 12, 16.5, rf"$\theta_{{{name}}}$")


def simulation_batch(ax):
    label(ax, 27.5, 1, "Randomly initialized\ncell-type policies")
    label(ax, 77, 1, "Simulation\nbatch")
    weights(ax, 9, "A", "#3899af", (.3, .85, .6, .8, .4, .55))
    weights(ax, 29, "B", "#a16c9d", (.8, .35, .55, .45, .9, .3))
    arrow(ax, (47, 16.5), (61, 16.5))
    for x, y in [(70, 10), (67.5, 12), (65, 14)]:
        d.population_snapshot(ax, (x, y), 19, world_size=(12, 22),
                              positions={"A": [(4, 5), (8, 13)], "B": [(4, 18)]},
                              radii={"A": 2.2, "B": 2.2})
    elbow(ax, [(64, 21), (56, 21), (56, 29.5)])


def reward_scopes(ax):
    label(ax, 56, 33, "Compute rewards")
    for x, text_x, title, hue, members in [
        (16, 21, "Individual", INDIVIDUAL_REWARD, [(0, 0, "A")]),
        (62, 72, "Population", POPULATION_REWARD,
         [(-5, 1, "A"), (-1.5, -2, "B"), (2.2, 1.6, "A"), (5.5, -1.2, "B")]),
    ]:
        for dx, dy, cell_type in members:
            ax.add_patch(Circle((x + dx, 41.5 + dy), 2.25, lw=.55,
                                ec=d.INK, fc=d.CELL_FILLS[cell_type]))
        d.label(ax, (text_x, 41.5), title, align="left", color=hue)


def credit_timelines(ax):
    ax.add_patch(Rectangle((7.5, 49), 95, 57.5, fill=False, ec=d.MUTED, lw=.6))
    label(ax, 55, 57.5, "Better-than-expected returns\nreinforce an earlier action")
    start, action, death, end = 40, 56, 77, 96
    label(ax, start, 73.5, "Start\nsim")
    label(ax, action, 73.5, "Cell\nacts")
    label(ax, death, 73.5, "Cell\ndies")
    label(ax, end, 73.5, "Sim\nend")
    individual_y, population_y = 86, 93.5
    death_radius = 3
    ax.plot([death, death], [individual_y + 4, population_y], color="#9aa9ad", lw=.55,
            linestyle=(0, (2, 2)), zorder=0)
    ax.plot([action, action], [81, population_y], color="#9aa9ad", lw=.55,
            linestyle=(0, (2, 2)), zorder=0)
    for y, source, right, hue, rewards in [
        (individual_y, "Individual", death - death_radius, INDIVIDUAL_REWARD, ((62, .92), (69, .22))),
        (population_y, "Population", end, POPULATION_REWARD,
         ((44, .2), (51, .2), (62, .21), (69, .65), (76, .38), (83, .96), (90, .52))),
    ]:
        d.label(ax, (10, y), source, align="left", color=hue)
        ax.plot([start, action], [y, y], color="#9aa9ad", lw=.55)
        ax.plot([start, start], [y - 1.6, y + 1.6], color="#9aa9ad", lw=.55)
        # Time increases to the right. Credit flows back to the sampled action.
        arrow(ax, (right, y), (action, y))
        for x, intensity in rewards:
            reward_dot(ax, x, y, hue, intensity)
    ax.add_patch(Circle((death, individual_y), death_radius, fill=False, ec=d.INK, lw=.65))
    ax.plot([death - death_radius, death + death_radius],
            [individual_y + 3.5, individual_y - 3.5], color=d.INK, lw=.65)
    ax.plot([end, end], [population_y - 2, population_y + 2], lw=.65, color=d.INK)

    label(ax, 11, 101, "Reward per step", align="left")
    label(ax, 64.5, 101, "Low")
    for x, intensity in [(73, .2), (78, .6), (83, 1)]:
        reward_dot(ax, x, 99.35, INDIVIDUAL_REWARD, intensity, radius=1.35)
        reward_dot(ax, x, 102.65, POPULATION_REWARD, intensity, radius=1.35)
    label(ax, 93.5, 101, "High")


def main(out=OUT, formats=("pdf", "svg", "png")):
    with mpl.rc_context():
        d.apply_style()
        fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
        ax = fig.add_axes((0, 0, 1, 1))
        d.canvas(ax, WIDTH, HEIGHT)
        ax.set_ylim(HEIGHT - 6, -6)
        simulation_batch(ax)
        reward_scopes(ax)
        credit_timelines(ax)
        arrow(ax, (23.5, 107), (23.5, 114))
        label(ax, 55, 111.05, "Combine advantages")
        label(ax, 55, 118, "PPO update to policy weights")
        elbow(ax, [(13, 118), (2.5, 118), (2.5, 16.5), (8, 16.5)])
        plotting.save_figure(fig, out / "policy_training", formats=formats,
                             transparent=True, dpi=600)


if __name__ == "__main__":
    main()
