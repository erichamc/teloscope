# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Editable drawings for panels F, I, K, L and P in the Fig2_v1 artboard."""
import json
import sys

import numpy as np

from biomarl.viz import plotting

from layout import SUPPLEMENT

from artwork import (BIPHASIC, BLUE, CELL_OUTLINE, ENTRY, GLYPH_HEAD, GLYPH_STROKE, MUTANT, NAIVE,
                     PINK, arrow, bezier, death, dot, entries, head, ligand, ligand_vector, line,
                     proliferation, secrete, text)

# Cubics of the two-tone cell in the Illustrator model diagrams. The second
# contour is the interior; the same silhouette is used at both sizes in F/L/P.
CELL = np.array([(-2.06, 7.44), (1.65, 8.04), (6.18, 6.62), (7.64, 3.08),
                 (9.59, -1.65), (5.73, -6.68), (1.24, -7.39), (-2.13, -7.92),
                 (-5.71, -6.11), (-7.37, -3.02), (-9.26, .48), (-8.23, 4.61),
                 (-4.79, 6.53), (-3.99, 6.98), (-3.05, 7.28), (-2.06, 7.44)])
INTERIOR = np.array([(-4.19, 4.65), (-4.16, 4.67), (-4.13, 4.69), (-4.10, 4.71),
                     (-.17, 7.30), (7.56, 5.16), (4.94, -1.36), (3.46, -5.06),
                     (-2.02, -5.69), (-4.79, -3.09), (-7.10, -.92), (-6.79, 2.86),
                     (-4.19, 4.65)])


def cell(ax, x, y, kind, scale=1):
    colors = {"A": ("#8fd4f2", "#4fc4eb"), "B": ("#e7c8dd", "#d9bfd5"),
              "sensor": ("#e8edf0", "#dce2e5")}
    outer, inner = colors[kind]
    xy = np.array([x, y])
    if kind == "sensor":
        bezier(ax, xy + .53*CELL, fill=outer, edge="#a5b2b8", lw=CELL_OUTLINE)
        bezier(ax, xy + [-.75, .03] + .25*INTERIOR, fill=inner, edge="#a5b2b8", lw=.25)
    else:
        bezier(ax, xy + scale*CELL, fill=outer, edge="#4f5457", lw=CELL_OUTLINE)
        bezier(ax, xy + scale*INTERIOR, fill=inner, edge="#8a9194", lw=.1)


def network(ax, x, y, color):
    layers = [[(x, y)], *[[(x+5.73+6.18*col, y+dy) for dy in (-6.57, -2.19, 2.19, 6.57)]
                            for col in range(3)], [(x+24.09, y-.16)]]
    for a, b in zip(layers[:-1], layers[1:]):
        for start in a:
            for end in b:
                line(ax, [start, end], color, lw=.25, zorder=1)
    for layer in layers:
        for cx, cy in layer:
            dot(ax, cx, cy, 1.25, "white", "black", lw=.5, zorder=3)


def sensor(ax, x, knockout):
    cell(ax, x, 139.25, "sensor")
    # The sensed cytokine is a cluster of dots under either ligand convention.
    for dx, y, r in [(-3.95,130.33,.72), (-1.48,129.69,.72), (.21,128.17,.83),
                     (2.24,128.38,.58), (1.55,129.79,.58), (-1.8,131.78,.58),
                     (.37,131.62,.72), (2.33,132.2,.58)]:
        ligand(ax, x+dx, y, r)
    for side in (-1, 1):
        line(ax, [(x+.83*side,137.24), (x+1.50*side,134.76), (x+.72*side,134.56),
                  (x+.55*side,133.48)], "#8079bc", lw=.8)
    if knockout:
        for s in (-1, 1):
            line(ax, [(x-2.15,135.4-2.15*s), (x+2.15,135.4+2.15*s)], MUTANT, lw=1.2)


def compare_training(ax):
    # The two headings share one left edge.
    for y, label in [(119.25,"Vary environment configuration"),
                     (177.73,"Compare resulting circuit designs")]:
        text(ax, 10.32, y+1.96, label)
    text(ax, 31.35, 132.62, "No", color="#999a9c")
    text(ax, 24.52, 139.82, "mutants", color="#999a9c")
    for x,y,value in [(79.69,130.57,"Rare"), (75.85,137.77,"sensing"), (75.52,144.97,"mutants"),
                      (89.08,155.37,"Mutant"), (89.91,162.57,"robust"), (88.75,169.77,"circuit?")]:
        text(ax, x, y, value, color=MUTANT)
    text(ax, 16.56, 160.23, "Naive\ncircuit", color=NAIVE)
    sensor(ax, 52.45, False)
    sensor(ax, 69.01, True)
    arrow(ax, (51.05,146.0), (47.15,153.2))
    arrow(ax, (70.01,146.0), (74.15,153.2))
    network(ax, 33.87, 163.03, NAIVE)
    network(ax, 63.01, 162.87, MUTANT)


def function(ax, x, y, *, patched=False):
    text(ax, x, y, "F", color=NAIVE, weight="bold", size=7.885)
    text(ax, x+4.82, y, "(", size=7.885)
    text(ax, x+7.44, y, "x", weight="bold", size=7.885)
    text(ax, x+11.83, y, ")", size=7.885)
    if patched:
        text(ax, x+.17, y-5.39, "~", size=8, color=BIPHASIC, weight="bold")


def symbolic_patch(ax):
    text(ax, 299.84, 120.82, "Symbolic regression of\nlearned neural network")
    text(ax, 304.47, 142.69, "x", weight="bold", size=8)
    network(ax, 311.93, 140.66, NAIVE)
    arrow(ax, (339.06,140.50), (346.75,140.50))
    function(ax, 347.94, 142.92)
    text(ax, 302.46, 157.06, "Patch symbolic ")
    text(ax, 344.47, 157.06, "naive", color=NAIVE)
    text(ax, 304.79, 164.26, "circuit", color=NAIVE)
    text(ax, 320.46, 164.26, " with ")
    text(ax, 334.46, 164.26, "biphasic", color=BIPHASIC)
    text(ax, 295.62, 171.46, "mutant-robust proliferation", color=BIPHASIC)
    function(ax, 310.68, 182.42)
    arrow(ax, (326.0,180.58), (333.72,180.58))
    function(ax, 336.02, 183.22, patched=True)


def ratio_task(ax):
    text(ax, 15.44, 210.47, "Size-invariant composition")
    text(ax, 13.60, 217.67, "homeostasis (e.g. in blood)?")
    line(ax, [(20.62,222.13),(20.62,270.63),(68.68,270.63)], lw=plotting.SPINE_WIDTH)
    line(ax, [(22.13,268.76),(64.29,226.59)], lw=1, ls=(0,(1,1)))
    text(ax, 16.60, 268.72, "Cell type B count", rotation=90, rotation_mode="anchor", color=PINK)
    text(ax, 22.91, 278.33, "Cell type A count", color=BLUE)
    text(ax, 23.01, 227.24, "Random\nstart")
    text(ax, 65.05, 225.92, "Target\nratio")
    text(ax, 62.03, 255.91, "Random\nperturb")
    for x,y,filled in [(40.45,232.46,False),(57.06,233.95,True),(43.11,248.18,True),
                       (58.41,258.10,False)]:
        dot(ax, x, y, 2.20, "black" if filled else "white", "black", lw=0 if filled else 1)
    # Each shaft, then the tip of its head.
    paths = [
        ([(42.19,230.89),(42.65,230.61),(48.34,227.21),(53.10,229.85),(53.27,229.94),(53.44,230.05),(53.63,230.17)],
         (55.68,232.12), True),
        ([(46.45,246.95),(47.52,246.80),(49.74,246.67),(52.10,247.77),(54.66,248.97),(56.13,251.05),(56.94,252.74)],
         (57.87,255.41), False),
        ([(56.25,258.50),(55.24,258.61),(51.98,258.86),(48.66,256.85),(47.13,255.92),(46.04,254.80),(45.28,253.78)],
         (43.86,251.34), True),
    ]
    for points, tip, dotted in paths:
        bezier(ax, points, lw=1, linestyle=(0,(1,1)) if dotted else "-")
        head(ax, points[-1], tip)


def ratio_reward(ax, config, dx=0, dy=0):
    """The count-ratio reward of a saved configuration, with its lowest text at y = 276.55 + dy.

    Its ink spans x = 95.75 to 173.1, moved by dx.
    """
    term = config["rewards"]["terms"]["count_ratio"]
    if (term["numerator_types"], term["denominator_types"], term["weight"]) != (["A"], ["A", "B"], 1.0):
        raise ValueError("The annotated reward requires the unit-weight A/(A+B) ratio term")
    target, permissivity = term["target"], term["permissivity"]
    text(ax, 95.75+dx, 275.95+dy, r"$R_t^{\mathrm{ratio}}=$", size=7.5)
    text(ax, 119.05+dx, 276.15+dy, "e", style="italic", size=8)
    text(ax, 123.8+dx, 271.25+dy, "−", size=6)
    # The absolute value bars are rules, taller than the parentheses and set off from the terms.
    # As text they stand at capital height against the 0.5 and read as a letter or a 1.
    center, bar = 150.8+dx, 21.5
    text(ax, center, 267.95+dy, rf"$A_t/(A_t+B_t)-{target:g}$", size=5.8, align="center")
    for x in (center-bar, center+bar):
        line(ax, [(x,262.1+dy),(x,269.9+dy)], lw=.45)
    line(ax, [(center-bar-.8,270.95+dy),(center+bar+.8,270.95+dy)], lw=.3)
    text(ax, center, 276.55+dy, f"{permissivity:g}", size=5.8, align="center")


def ratio_configuration(ax):
    # Read the task from the same trained run used in M/N/O.
    sys.path.insert(0, str(SUPPLEMENT / "fig3_seed14_no_endocytosis"))
    from replay import checkpoint
    run, _ = checkpoint("clean")
    config = json.loads((run / "configs/experiment.json").read_text())
    # The drawing gives each cell type the same three actions.
    for kind in "AB":
        actions, signal = config["types"][kind]["actions"], f"sec{kind}"
        if not (actions["proliferation"]["enabled"] and actions["death"]["enabled"]):
            raise ValueError(f"The drawing requires cell type {kind} to divide and die")
        if actions["secreted_release_channels"] != [signal]:
            raise ValueError(f"The drawing requires cell type {kind} to secrete only {signal}")
    # The panel is symmetric about x = 134.5: cell type A and its signal on the left, B on the
    # right. Each row's verb sits on the axis and names the marks on both sides of it.
    middle, row = 134.5, 244.1
    clouds = [(115.5, "A", [(-3.5,219.5,1.65),(1.1,219.1,1.33),(3.8,222.1,1.65),
                            (-.9,223.1,1.33),(-4.3,224.4,1.33)]),
              (153.5, "B", [(3.5,219.5,1.93),(-1.1,219.1,1.33),(-3.8,222.1,1.93),
                            (.9,223.1,1.33),(4.3,224.4,1.33)])]
    if ligand_vector():
        # Both cell types write to one vector: A to the A-signal entry and B to the B-signal entry.
        left, top, width, height = middle-6.4, 212.5, 6.4, 5.6
        entries(ax, left, top, "AB")
        text(ax, left-2.5, top+height/2+2.1, "A signal", color=ENTRY["A"], align="right")
        text(ax, left+2*width+2.5, top+height/2+2.1, "B signal", color=ENTRY["B"])
        for tail, tip in [(113.35, middle-3.2), (155.65, middle+3.2)]:
            arrow(ax, (tail,238.0), (tip,top+height+2.1), head=GLYPH_HEAD, lw=GLYPH_STROKE)
    else:
        for x, species, tokens in clouds:
            for dx, y, r in tokens:
                ligand(ax, x+dx, y, r, species)
            secrete(ax, (x,228.5))
    cell(ax, 113.35, row, "A", .85)
    cell(ax, 155.37, row, "B", .85)
    for x, label, color in [(113.35,"A",BLUE), (155.37,"B",PINK)]:
        line(ax, [(x,251.3),(x,253.4)], lw=.25)
        text(ax, x, 258.3, label, color=color, align="center")
    proliferation(ax, 104.2, 240.63, scale=.9)
    proliferation(ax, 164.8, 240.63, scale=.9, mirror=True)
    death(ax, middle, row, scale=.80)
    for tail, tip in [(121.5,129.15), (147.5,139.85)]:
        arrow(ax, (tail,row), (tip,row), head=GLYPH_HEAD, lw=GLYPH_STROKE)
    for y, value in [(236.6 if ligand_vector() else 235.6,"Secrete"), (258.3,"Die")]:
        text(ax, middle, y, value, style="italic", align="center")
    text(ax, 92.0, 236.8, "Divide", style="italic")
    text(ax, 177.0, 236.8, "Divide", style="italic", align="right")
    ratio_reward(ax, config)


def reciprocal_model(ax):
    text(ax, 19.99, 303.96, "Simplified learned")
    text(ax, 27.00, 311.16, "circuit model")
    # Each secreted ligand stimulates the partner and inhibits its own producer. A link takes the
    # color of the ligand it conveys and starts at the center of one of that ligand's tokens, and
    # the head or bar gives the sign. The tokens are drawn above the lines, so each link leaves
    # its token's edge.
    a_signal, b_signal = ENTRY["A"], ENTRY["B"]
    green, red = [(36.90,319.80,1.20),(42.32,319.65,1.17),(39.48,323.23,.97)], [(49.31,321.51),(46.05,319.40),(44.77,322.81)]
    vector = ligand_vector()
    if vector:
        # The two signals are adjacent entries of one vector between the cells. An activating link
        # leaves the top edge of its entry and an inhibiting link the bottom edge.
        left, top, width, height = 37.7, 320.0, 5.6, 5.6
        green = [(39.6,top), (42.32,top+height)]
        red = [None, (47.0,top), (44.77,top+height)]
    # Activation: the A-signal link runs below the B-signal link, which crosses it through a gap.
    links = [(green[0][:2],316.5,(63.23,326.16),a_signal), (red[1],313.0,(24.88,325.25),b_signal)]
    for i, (start, level, end, color) in enumerate(links):
        if i:
            line(ax, [(start[0],start[1]-1.4),(start[0],level+1.2)], "white", lw=.75+2.2)
        line(ax, [start,(start[0],level),(end[0],level),(end[0],end[1]-2)], color, lw=.75)
        arrow(ax, (end[0],end[1]-4), end, color=color, head=3.8, lw=.75)
    # Inhibition of the producer.
    for (x, y), end, color in [(green[1][:2],34.41,a_signal),(red[2],50.39,b_signal)]:
        line(ax, [(x,y),(x,337.94),(end,337.94)], color, lw=.75)
        line(ax, [(end,335.50),(end,340.38)], color, lw=.75)
    cell(ax, 23.94, 335.67, "A")
    cell(ax, 62.67, 335.67, "B")
    if vector:
        secrete(ax, (35.4,322.6), angle=45, color="black")
        secrete(ax, (51.19,322.6), angle=-45, color="black")
        entries(ax, left, top, "AB", width=width, height=height, zorder=3)
    else:
        secrete(ax, (36.13,323.43), angle=45, color="black")
        secrete(ax, (49.65,323.67), angle=-45, color="black")
        for x,y,r in green:
            ligand(ax, x,y,r, zorder=3)
        for x,y in red:
            ligand(ax, x,y,1.33,"B", zorder=3)
    text(ax, 32.28, 334.46, "rB")
    text(ax, 46.54, 334.46, "rA")
    text(ax, 23.87, 351.78, "Cell type\nA", align="center", color=BLUE)
    text(ax, 63.23, 352.10, "Cell type\nB", align="center", color=PINK)


DRAW = {"F": compare_training, "I": symbolic_patch, "K": ratio_task,
        "L": ratio_configuration, "P": reciprocal_model}
