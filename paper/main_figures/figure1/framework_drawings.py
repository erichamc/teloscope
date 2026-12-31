# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Drawings of Figure 1: steps 2 to 4 of the framework (C-E) and what the cells of the size-control task
sense and do (G).

All are illustrations. They share their marks with the drawings of the simulation loop and of policy
training: the pale cell, the network nodes, the weight tiles and the notched arrow. A ligand is drawn
as a pool of dots, the tokens of the Figure 2 artwork, and not as an entry of the ligand vector.
"""
import sys

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Arc, Circle, Rectangle

from biomarl.viz import plotting, task_diagram as d

import page
from page_layout import FOOT, HEAD, PANELS, TRIM

sys.path[:0] = [str(page.MAIN / "figure2"), str(page.MAIN)]
import artwork as marks  # Figure 2: the circuit colors, the ligand tokens and the action glyphs.
from fig1_cell_ligands.draw import BODY, CHANNELS, cell_outline, notched_arrow
from fig1_simulation_loop.draw import configuration_document

population = page.load("figure1_population_schematics", page.MAIN / "figure1/population_size/schematics.py")

NODE, EDGE = "#dbe2e7", "#a1aaae"
OFF = "#a9b1b6"            # A capability switched off for a cell type.
LINK = marks.ENTRY["A"]    # Links that convey the green ligand, as in Extended Data Fig. 2G.
ACTION = marks.ENTRY["B"]  # In D, the action that is followed and the reward that came after it.
SYMBOLIC = "#875496"       # Equations that stand in for a network.
LOOP = "#8d9aa0"           # The training loop, in A and D.
STEPS = {"B": (1, "Specify the goal and environment"), "C": (2, "Specify cellular capabilities"),
         "D": (3, "Learn by multi-agent reinforcement"), "E": (4, "Explain the learned circuit")}


def tint(color, amount=.5):
    """A color mixed with white."""
    return tuple(1 - amount * (1 - channel) for channel in to_rgb(color))


# How each ligand's tokens are filled and outlined. The first channel is the cytokine of the
# size-control task and takes the green tokens of Figure 2.
TOKENS = {"c1": (marks.GREEN, marks.GREEN_EDGE), "c2": (tint(CHANNELS[1][3]), CHANNELS[1][3]),
          "off": ("#f1f3f4", OFF), "target": (plotting.soften("#c53c34", .4), population.TARGET)}
# A released pool of one ligand, as (dx, dy, radius) about its middle. PAIR is the two-pool form of
# the Figure 2 drawings, whose second pool is mirrored.
POOL = [(-2.6, 1.5, 1.5), (2.5, 1.2, 1.5), (-.2, -2., 1.5)]
PAIR = [(-3.5, 0, 1.65), (1.1, -.4, 1.33), (3.8, 2.6, 1.65), (-.9, 3.6, 1.33), (-4.3, 4.9, 1.33)]


def pool(ax, x, y, ligand, spots=POOL, *, mirror=False):
    fill, edge = TOKENS[ligand]
    for dx, dy, radius in spots:
        marks.dot(ax, x + (-dx if mirror else dx), y + dy, radius, fill, edge, zorder=3)


def arrow(ax, start, tip, *, controls=(), head=3.4, lw=.65, color=d.INK):
    notched_arrow(ax, start, tip, head=head, lw=lw, color=color, controls=list(controls))


def elbow(ax, points, **kwargs):
    ax.plot(*zip(*points[:-1]), color=kwargs.get("color", d.INK), lw=kwargs.get("lw", .65),
            solid_capstyle="butt", solid_joinstyle="miter", zorder=2)
    arrow(ax, points[-2], points[-1], **kwargs)


def turn(art, points):
    """A step of the training loop, along its corners to the tip."""
    (x, y), (tip_x, tip_y) = points[-2:]
    size = abs(tip_x - x) + abs(tip_y - y)
    back = (tip_x - 2*(tip_x - x)/size, tip_y - 2*(tip_y - y)/size)
    marks.line(art, [*points[:-1], back], LOOP, lw=.9)
    d.dart(art, (tip_x - 3*(tip_x - x)/size, tip_y - 3*(tip_y - y)/size), (tip_x, tip_y), head=3.8, lw=.9, color=LOOP)


def step_title(art, x, baseline, number, words, *, color="black", align="center"):
    """A circled step numeral followed by its words, as one line centered on x or starting there."""
    if align == "center":
        x -= (10.6 + page.width(art, words)) / 2
    page.step(art, x + 4.1, baseline - 2.1, number)
    page.text(art, x + 10.6, baseline, words, color=color)


def frame(ax, x, y, w, h):
    """Thin left and bottom axes of a sketched plot whose upper-left corner is x, y."""
    ax.plot([x, x, x + w], [y, y + h, y + h], color="black", lw=plotting.SPINE_WIDTH,
            solid_joinstyle="miter", solid_capstyle="butt")


def trace(ax, x, y, w, h, xs, ys, **style):
    """A curve in a sketched plot. xs and ys run from 0 to 1 across the frame, ys upward."""
    ax.plot(x + w*np.asarray(xs), y + h*(1 - np.asarray(ys)), solid_capstyle="round", **style)


def weights(ax, x, y, color, opacities, *, size=2.5):
    """A policy's weights as a tile of tinted squares, as in Extended Data Fig. 1 E and G."""
    for index, opacity in enumerate(opacities):
        row, col = divmod(index, 3)
        ax.add_patch(Rectangle((x + col*size, y + row*size), size, size, fc=color, alpha=opacity, ec="none"))
    ax.add_patch(Rectangle((x, y), 3*size, 2*size, fill=False, ec=d.INK, lw=.5))


def world(ax, x, y, w, h, cells, *, radius=2.3, halo=None, rings=5):
    """A simulated tissue: cells of two types in a frame, and the reach of one cell's signal."""
    box = Rectangle((x, y), w, h, fc="white", ec="#9aa9ad", lw=.55)
    ax.add_patch(box)
    if halo is not None:
        hx, hy, reach = halo
        for ring in range(rings):
            shade = Circle((x + hx, y + hy), reach*(rings - ring)/rings, fc=marks.GREEN, ec="none",
                           alpha=1 - .8**(5/rings))
            ax.add_patch(shade)
            shade.set_clip_path(box)
    for kind, cx, cy in cells:
        body = Circle((x + cx, y + cy), radius, fc=d.CELL_FILLS[kind], ec=d.INK, lw=.4)
        ax.add_patch(body)
        body.set_clip_path(box)


TILES = {"A": ("#3899af", (.3, .85, .6, .8, .4, .55)), "B": ("#a16c9d", (.8, .35, .55, .45, .9, .3))}


# A line of symbols is set from plain runs. Mathtext is placed by rounded heights and stands up to
# 1 pt above its baseline, which a foot line cannot afford.
SYMBOL_FONTS = {"it": dict(size=6, style="italic"), "rm": dict(size=6), "sub": dict(size=4.2, style="italic")}


def symbol_edges(ax, parts):
    """Left edge of every run of a line of symbols that starts at 0, then the right end of the line."""
    edges = [0]
    for glyphs, kind in parts:
        edges.append(edges[-1] + page.width(ax, glyphs, **SYMBOL_FONTS[kind]))
    return edges


def symbols(ax, x, baseline, parts):
    """Set (glyphs, "it" | "rm" | "sub") runs as one line. A subscript hangs 1.3 below the baseline."""
    page.RUNS.append({glyphs for glyphs, _ in parts})
    for (glyphs, kind), edge in zip(parts, symbol_edges(ax, parts)):
        page.text(ax, x + edge, baseline + (1.3 if kind == "sub" else 0), glyphs, **SYMBOL_FONTS[kind])
        if kind == "sub":
            page.SUBSCRIPTS.append(ax.texts[-1])


def checkbox(ax, x, y, checked, *, size=4.2):
    """A settings box on the row at y, its left edge at x: ticked where the capability is enabled."""
    ax.add_patch(Rectangle((x, y - size/2), size, size, fc="white", ec=d.INK if checked else OFF, lw=.5,
                           zorder=3))
    if checked:
        ax.plot([x + .95, x + 1.8, x + 3.3], [y + .2, y + 1.15, y - 1.2], color=d.INK, lw=.8,
                solid_capstyle="round", solid_joinstyle="round", zorder=4)


def cell_capabilities(art):
    """C: the user ticks what a cell may sense and do, and its network turns the one into the other."""
    left, _, right, _ = PANELS["C"]
    step_title(art, (left + right)/2, HEAD["C"][0], *STEPS["C"])
    cx, cy = left + 44 - TRIM["C"]/2, FOOT["C"] - 32.5
    # The cell body, drawn before the network inside it.
    scale = .4
    outline = [((px - 76.75)*scale + cx, (py - 172)*scale + cy) for px, py in BODY]
    cell_outline(art, outline, "#e9eef0", "#a5b0b6", .8)
    # Both lists hang from one heading line and run from the first output of the network to the last.
    heading = cy - 15 - page.LEADING
    ligands = [("c1", True), ("c2", True), ("off", False)]
    actions = [("Divide", True), ("Die", True), ("Secrete", True), ("Move", False)]
    # Four evenly spaced layers, narrow enough that every node lies inside the cell.
    inputs = [(cx - 14.5, cy - 15 + 15*row) for row in range(len(ligands))]
    hidden = [[(cx - 4.85 + 9.7*col, cy - 15 + 10*row) for row in range(4)] for col in range(2)]
    outputs = [(cx + 14.5, cy - 15 + 10*row) for row in range(len(actions))]
    # Sensed ligands, each a pool of dots behind its box. The third is switched off for this cell type.
    tick, sx = left + .6, left + 11.5
    page.text(art, tick, heading, "Sense")
    for (x, y), (ligand, allowed) in zip(inputs, ligands):
        checkbox(art, tick, y, allowed)
        pool(art, sx, y, ligand)
        if allowed:
            arrow(art, (sx + 6.2, y), (x - 2.9, y))
    # The network: what it computes is what training finds. A switched-off input or output is pale.
    layers = [inputs, *hidden, outputs]
    edges = [(a, b) for before, after in zip(layers[:-1], layers[1:]) for a in before for b in after]
    art.add_collection(LineCollection(edges, colors=EDGE, linewidths=.35, zorder=4))
    off = {center for center, (_, allowed) in zip(inputs + outputs, ligands + actions) if not allowed}
    for center in [center for layer in layers for center in layer]:
        art.add_patch(Circle(center, 1.95, fc="white" if center in off else NODE,
                             ec=OFF if center in off else d.INK, lw=.55, zorder=5))
    # Actions: each output is one thing the cell may do. Move is switched off for this cell type.
    tick = cx + 29 - TRIM["C"]/2
    verbs = tick + 6.4
    page.text(art, tick, heading, "Actions")
    for (x, y), (verb, allowed) in zip(outputs, actions):
        checkbox(art, tick, y, allowed)
        if allowed:
            arrow(art, (x + 2.9, y), (tick - 1, y))
        page.text(art, verbs, y + 2.1, verb, style="italic", color="black" if allowed else OFF)
        if verb == "Secrete":  # The ligand it releases is the first of those it senses.
            marks.dot(art, verbs + page.width(art, verb, style="italic") + 3.4, y, 1.5, *TOKENS["c1"], zorder=3)
    # The network is the policy of this cell type, the tile of panels D and E: one weight for each
    # connection. A leader joins one connection to its weight in the name of the policy.
    i, j = hidden[0][-1], hidden[1][-1]
    art.plot(*zip(i, j), color=d.INK, lw=.8, solid_capstyle="butt", zorder=4.5)
    foot = FOOT["C"]
    name = [("θ", "it"), ("A", "sub"), (" = ", "rm"), ("w", "it"), ("ij", "sub"), (" weights", "rm")]
    edges = symbol_edges(art, name)
    start = cx - (edges[3] + edges[5])/2 - 10.5                # w_ij stands under the leader.
    weights(art, start, foot - 4.7, *TILES["A"])
    symbols(art, start + 10.5, foot, name)
    art.plot([cx, cx], [i[1], foot - 5.3], color=d.INK, lw=.45, solid_capstyle="butt", zorder=6)
    art.add_patch(Circle((cx, i[1]), .8, fc=d.INK, ec="none", zorder=6))


def learn(art):
    """D: networks act in many simulations, the reward that follows an action is compared with the reward expected, and
    the weights are updated. The action followed here is the death of one cell.

    The expected reward is drawn as a course over time. The value function predicts one number, the discounted sum of the
    rewards to come.
    """
    left, _, right, _ = PANELS["D"]
    foot, top, L = FOOT["D"], HEAD["D"][0], page.LEADING
    step_title(art, (left + right)/2, top, *STEPS["D"])
    # Two columns and two rows, joined by four arrows of one length.
    c1, a1, a2, x2 = left + 24, left + 46.8, left + 55.6, left + 57.4   # Left column, horizontal arrows, right column.
    r1, r2 = top + 21.1, foot - 13.2                                  # Middles of the rows.
    # One network per cell type, random at first.
    page.text(art, c1, r1 - 9.2, "One network\nper cell type,\nrandom at first", align="center")
    ty = r1 + 8.7
    for (name, (color, opacities)), x in zip(TILES.items(), (c1 - 18, c1 + 1.5)):
        weights(art, x, ty, color, opacities)
        page.text(art, x + 9.3, ty + 4.7, rf"$\theta_{{{name}}}$")
    # A batch of simulations. One cell of the front tissue dies.
    side, step, r = 20, 1.7, 2.4
    bx, by = x2, r1 - side/2 - step
    behind = [([("A", 17.4, 6.6), ("B", 17.6, 14.4), ("A", 6, 17.6)], (17.4, 6.6, 8)),
              ([("A", 17.6, 4.4), ("B", 17.4, 11.6), ("A", 12, 17.6)], (12, 17.6, 8))]
    for k, (cells, halo) in zip((2, 1), behind):
        world(art, bx + k*step, by + k*step, side, side, cells, radius=r, halo=halo, rings=14)
    world(art, bx, by, side, side, [("A", 5.4, 5.2), ("A", 14.8, 4), ("B", 4.6, 14.4), ("B", 16, 15.8)], radius=r,
          halo=(5.4, 5.2, 11), rings=14)
    px, py = bx + 11.6, by + 11.4
    art.add_patch(Circle((px, py), r, fc=d.CELL_FILLS["A"], ec=d.INK, lw=.4))
    marks.line(art, [(px - 3.3, py + 3.5), (px + 3.3, py - 3.5)], ACTION, lw=.9)
    page.text(art, bx + side + 2*step + 2.6, r1 + 2.1 - L, "Many\nsimulations\nin parallel")
    # The reward that followed that death, against what was expected. Each line is named beside it.
    fx, fh = x2 + 6.2, 19
    fw, fy = right - .3 - fx, foot - 7.6 - fh
    event = (px - fx)/fw
    xs = np.linspace(0, 1, 400)
    predicted = .37 + .012*np.sin(8*xs)
    got = predicted + np.where(xs > event, .59*(1 - np.exp(-(np.clip(xs - event, 0, 1)/.17)**1.7)), 0)
    after = xs >= event
    art.fill_between(fx + fw*xs[after], fy + fh*(1 - got[after]), fy + fh*(1 - predicted[after]), color=ACTION,
                     alpha=.14, lw=0)
    frame(art, fx, fy, fw, fh)
    trace(art, fx, fy, fw, fh, xs[after], predicted[after], color=d.INK, lw=.7, ls=(0, (2, 1.4)))
    trace(art, fx, fy, fw, fh, xs[~after], got[~after], color=d.INK, lw=.9)
    trace(art, fx, fy, fw, fh, xs[after], got[after], color=ACTION, lw=.9)
    art.plot([px, px], [fy + .5, fy + fh], color=ACTION, lw=.6, ls=(0, (1, 1.2)))
    page.text(art, fx - 2.4, fy + fh/2, "Reward", rotation=90, rotation_mode="anchor", align="center")
    page.text(art, fx + fw - 2, fy + fh*(1 - .665) + 2.1, "With action", color=ACTION, align="right")
    page.text(art, fx + fw - 2, fy + fh*(1 - .185) + 2.1, "Expected", align="right")
    page.text(art, fx + fw/2, foot, "Time", align="center")
    # The weights of that network change so that the action becomes more likely.
    page.text(art, c1, r2 + 2.1 - L, "Update weights:\naction becomes\nmore likely", align="center")
    # The loop.
    down = (r1 + side/2 + step + 1.7, fy - 1.4)
    turn(art, [(a1, r1), (a2, r1)])
    turn(art, [(px, down[0]), (px, down[1])])
    turn(art, [(a2, r2), (a1, r2)])
    turn(art, [(c1, r2 - L - 4.2), (c1, ty + 7)])


def explain(art):
    """E: the responses of the trained network are fit with equations, and both are run in the simulator and compared.

    The curves are invented. The network keeps the ink of D, and the symbolic fit is purple, as symbolic policies are in
    the other figures.
    """
    left, _, right, _ = PANELS["E"]
    step_title(art, (left + right)/2, HEAD["E"][0], *STEPS["E"])
    foot, top = FOOT["E"], HEAD["E"][0] + 23
    h, wide, w, gap = foot - 7.8 - top, 33, 26.5, 10          # The last plot is wider, for the names inside it.
    lefts = [left + .4 + n*(w + gap) for n in range(3)]
    heads = "Learned\nnetwork", "Symbolic\nfit", "System\nbehavior"
    for x, words, axis in zip(lefts, heads, ("Signal $c$", "Signal $c$", "Time")):
        width = wide if axis == "Time" else w
        frame(art, x, top, width, h)
        page.text(art, x + width/2, HEAD["E"][0] + 12, words, align="center")
        page.text(art, x + width/2, foot, axis, align="center")
    xs = np.linspace(0, 1, 200)
    at = .05 + .92*xs                                                 # The curves stand clear of the y axis.
    divide, die = .05 + .68/(1 + (xs/.45)**4.5), .05 + .5*xs**3/(xs**3 + .4**3)
    rough = .018*np.sin(19*xs + .6) + .009*np.sin(31*xs)             # A network is not a smooth function.
    network, fit = (d.INK, "#8a8f94"), (SYMBOLIC, tint(SYMBOLIC, .5))
    for x, colors, bumps, names in ((lefts[0], network, rough, (r"$p_{\mathrm{divide}}$", r"$p_{\mathrm{die}}$")),
                                    (lefts[1], fit, 0*xs, ("$h_1(c)$", "$h_2(c)$"))):
        for curve, bump, color in ((die, -bumps, colors[1]), (divide, bumps, colors[0])):
            trace(art, x, top, w, h, at, curve + bump, color=color, lw=1)
        page.text(art, x + 1.8, top + .17*h, names[0], color=colors[0])
        page.text(art, x + w, top + .37*h, names[1], color=colors[1], align="right")
    # The behavior of a simulated tissue under each of the two.
    x = lefts[2]
    course = .56*(1 - np.exp(-(xs/.12)**1.3)) + .26*np.exp(-((xs - .34)/.2)**2)
    trace(art, x, top, wide, h, at, .04 + course, color=d.INK, lw=1)
    trace(art, x, top, wide, h, at, .1 + course, color=SYMBOLIC, lw=1)
    for up, words, color in ((.27, "Learned", d.INK), (.09, "Symbolic", SYMBOLIC)):
        page.text(art, x + 8.4, top + (1 - up)*h, words, color=color)
    y = top + h/2
    for n, color in enumerate((d.INK, SYMBOLIC)):
        arrow(art, (lefts[n] + w + 1.6, y), (lefts[n + 1] - 1.6, y), color=color, head=3.6, lw=.8)


def capabilities_example(ax):
    """G: what a cell of the size-control task senses and does, on the artboard of
    population_size/schematics.py.

    What the cell senses is drawn as two pools of dots: the cytokine, which every cell secretes, and the target-size cue,
    which the environment sets.
    """
    label, curve, cell = population.label, population.curve, population.cell
    label(ax, 123.4, 276.9, "Sense", align="left")    # Above "Actions", at the same left edge.
    ax.plot([123.4, 141.2], [280.5, 280.5], color="black", lw=.4)
    green = CHANNELS[0][3]
    cytokine, target, level = 171, 184.5, 286.6   # Origins of the two pools.
    pool(ax, cytokine, level, "c1", PAIR)
    pool(ax, target, level, "target", PAIR, mirror=True)
    label(ax, cytokine - 8, level + 2.6, "Cytokine\namount c₁", align="right", color=green)
    label(ax, target + 8, level + 2, "Target\nsize", align="left", color=population.TARGET)
    # Dotted branches and question marks: which observation sets each action is left to training.
    label(ax, 123.4, 310.4, "Actions", align="left")
    ax.plot([123.4, 143.5], [314, 314], color="black", lw=.4)
    for points, question in [
        ([(165.7, 296.8), (158.5, 297.4), (149.6, 302.4), (149.6, 311)], (156, 309.4)),
        ([(168.1, 295.4), (166.6, 298.6), (165, 304), (165, 311)], (162, 309.4)),
        ([(187.3, 295.3), (192.5, 295.6), (197.5, 300.4), (197.5, 311)], (192.9, 309.4)),
    ]:
        curve(ax, points, color="black", width=.7, dashed=True)
        cx, cy = points[-1]
        ax.add_patch(Circle((cx, cy + .75), 1.6, fc="black", ec="none"))
        label(ax, *question, "?")
    # The focal cell secretes into the cytokine pool from below.
    notched_arrow(ax, (174.7, 315), (172.1, level + 8.4), controls=[(176.3, 307), (173.6, 300.6)], head=3.5, lw=.78)
    for cx, text in [(146.2, "Divide"), (175, "Secrete"), (200.7, "Die")]:
        label(ax, cx, 318.6, text, style="italic")
    cell(ax, 175.8, 330.6, 19.7, 18.1)
    # Divide: an open circle with the arrowhead tangent to its lower-right end. Die: the loss mark.
    cx, cy, radius, end_angle = 154.0, 330.5, 6.6, 55
    ax.add_patch(Arc((cx, cy), 2*radius, 2*radius, theta1=end_angle, theta2=318, color="black", linewidth=.9))
    angle = np.radians(end_angle)
    end = (cx + radius*np.cos(angle), cy + radius*np.sin(angle))
    notched_arrow(ax, end, (end[0] + 3.2*np.sin(angle), end[1] - 3.2*np.cos(angle)), head=4.2, lw=.9)
    d.dart(ax, (189.1, 330.6), (195.8, 330.6), head=4.4, color="black", lw=.9)
    d.loss(ax, (201.9, 330.6))
