# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the symbolic approximation of Figure 1O: its circuit, its fitted equations and its responses."""
import json
import sys
from math import floor, log10
from pathlib import Path

import numpy as np
from matplotlib.ticker import NullLocator
from scipy.special import expit

HERE = Path(__file__).resolve().parent
FIGURE2 = HERE.parents[1] / "main_figures" / "figure2"
REFIT = HERE.parent / "fig2e_symbolic_refit"
sys.path.insert(0, str(FIGURE2))
from artwork import GLYPH_HEAD, GLYPH_STROKE, arrow, bezier, death, ligand, line, proliferation, secrete, text
from population_size import SCALE_COLORS, SCALES
from schematics import CELL, INTERIOR

K_COLOR = "#ffa961"      # The k of the Figure 1O key.
CYTOKINE = "#5db86f"     # Links that convey the cytokine, as the A-signal links of Figure 2M.
HEADS = ("p_birth[0]", "p_die[0]", "sec_prod[0]", "sec_decay[0]", "sec_release[0]")
SCALED = HEADS[:2]       # refit.py multiplies the midpoints of these two heads by k.


def read_fit():
    fit = json.loads((REFIT / "fit.json").read_text())
    assert fit["run"].endswith("3c3qu818") and fit["target"] == 12
    pars = {head: np.asarray(fit["parameters"][head]) for head in HEADS}
    assert all(len(p) == 7 for p in pars.values())      # An intercept and two Hill terms each.
    assert all(fit["parameters"][key] == [1.0] for key in ("rec_prod[0]", "rec_decay[0]"))
    return pars


def response(x, pars, scale=1):
    """The fitted head of refit.py: gain × sigmoid(slope × ln(x / midpoint)) is a Hill term."""
    value = np.full_like(x, pars[0], dtype=float)
    for gain, midpoint, slope in pars[1:].reshape(-1, 3):
        value += gain * expit(slope * (np.log(np.maximum(x, 1e-12)) - np.log(midpoint * scale)))
    return value


def digits(value, figures=2):
    """Round to significant figures and keep the trailing zeros."""
    return f"{abs(value):.{max(0, figures - 1 - floor(log10(abs(value))))}f}"


def equation(pars, scaled):
    """Text runs of one fitted head. A plain string is math, a pair is plain text with its style."""
    k = [("k", dict(color=K_COLOR, weight="bold"))] if scaled else []
    intercept = pars[0]
    lead = digits(intercept, 1) if abs(intercept) < .01 else f"{abs(intercept):.2f}"
    runs = [r"$=\ " + ("-" if intercept < 0 else "") + lead]
    for gain, midpoint, slope in pars[1:].reshape(-1, 3):
        runs[-1] += rf"{'-' if gain < 0 else '+'}{digits(gain)}\,h(c;\ {midpoint:.2f}$"
        runs += [*k, rf"$,\ {digits(slope)})"]
    runs[-1] += "$"
    return runs


def typeset(art, x, y, runs):
    """Set runs one after another on a baseline. A number is a gap in points."""
    renderer = art.figure.canvas.get_renderer()
    for run in runs:
        if isinstance(run, (int, float)):
            x += run
            continue
        value, style = run if isinstance(run, tuple) else (run, {})
        item = art.text(x, y, value, fontsize=6, va="baseline", ha="left", **{"color": "black", **style})
        x = art.transData.inverted().transform(item.get_window_extent(renderer).p1)[0] + (.1 if style else .3)
    return x


def canvas(p):
    """Page-point axes over the panel, y down."""
    _, _, width, height = p.box
    art = p.fig.add_axes(p.rect(0, 0, width, height))
    art.set(xlim=(0, width), ylim=(height, 0), xticks=[], yticks=[])
    art.set_axis_off()
    return art


def circuit(art, pars):
    """One cell that secretes the cytokine it senses. The cytokine blocks division and drives death."""
    x = np.array([0, 64.])
    birth, die = response(x, pars[SCALED[0]]), response(x, pars[SCALED[1]])
    assert birth[0] > .9 and birth[1] < .01, "The drawing shows the cytokine blocking division"
    assert die[0] < .01 and die[1] > .4, "The drawing shows the cytokine driving death"
    grid = np.geomspace(.01, 64, 400)
    flux = (response(grid, pars[HEADS[2]]) * response(grid, pars[HEADS[4]])
            / (np.maximum(response(grid, pars[HEADS[3]]), .01) + response(grid, pars[HEADS[4]])))
    assert flux.max() / flux.min() < 1.15, "The drawing shows no regulation of secretion"

    center = np.array([58, 58.])
    tokens = [(52, 27, 1.65), (64, 27, 1.65), (57.2, 24.4, 1.33), (59.6, 29.6, 1.33), (55, 30.6, 1.2)]
    # Each link starts on a token, as in Figure 2M: a bar blocks Divide and a head drives Die.
    line(art, [tokens[0][:2], (35.5, 27), (35.5, 48.3)], CYTOKINE, lw=.75)
    line(art, [(33.06, 48.3), (37.94, 48.3)], CYTOKINE, lw=.75)
    line(art, [tokens[1][:2], (85.5, 27), (85.5, 52.5)], CYTOKINE, lw=.75)
    arrow(art, (85.5, 51), (85.5, 55.2), color=CYTOKINE, head=3.8, lw=.75)
    for token in tokens:
        ligand(art, *token, zorder=3)
    bezier(art, center + 1.5 * CELL, fill="#e8edf0", edge="#a5b2b8", lw=.85)
    bezier(art, center + [-2.1, .1] + .7 * INTERIOR, fill="#dce2e5", edge="#a5b2b8", lw=.25)
    secrete(art, (58, 35))
    proliferation(art, 40.5, 54, scale=1.06)
    arrow(art, (74.5, 58), (94, 58), head=GLYPH_HEAD, lw=GLYPH_STROKE)
    death(art, 101, 58, scale=.8)
    for x, value, align in [(35.2, "Divide", "center"), (101, "Die", "center")]:
        text(art, x, 74, value, style="italic", align=align)
    text(art, 61.2, 42.2, "Secrete", style="italic")
    text(art, 58, 17.5, "Cytokine $c$", align="center")
    # The scale k of Figure 1O moves the two midpoints that these links stand for.
    for x in (6.3, 88.5):
        typeset(art, x, 40, [("EC50 ×", {}), 1.5, ("k", dict(color=K_COLOR, weight="bold"))])


def equations(art, pars):
    left, name, start = 124, 150, 197
    typeset(art, left, 21, [r"$h(c;\ K,\ n)=c^{\,n}/(c^{\,n}+K^{\,n})$", 5, ("where", {}), 1.7, "$K$", 1.4,
                            ("is the EC50 and", {}), 1.7, "$n$", 1.4, ("the steepness", {})])
    rows = [(35, "Divide", "probability"), (45, "Die", "probability"),
            (58, "Secrete", "store production"), (68, "", "store decay"), (78, "", "store release")]
    for (y, verb, quantity), head in zip(rows, HEADS, strict=True):
        text(art, left, y, verb, style="italic")
        text(art, name, y, quantity)
        typeset(art, start, y, equation(pars[head], head in SCALED))
    typeset(art, left, 91, [("k", dict(color=K_COLOR, weight="bold")), 1.7,
                            ("multiplies each EC50 of Divide and Die. Probabilities stay within 0–1.", {})])


def draw_circuit(p, d):
    p.title("Symbolic approximation of the naive circuit (Figure 1O)")
    pars = read_fit()
    art = canvas(p)
    circuit(art, pars)
    equations(art, pars)


def draw_responses(p, d):
    """The two scaled heads at each k of Figure 1O, over the network response they were fitted to."""
    p.title("Fitted responses at each k")
    pars = read_fit()
    with np.load(REFIT / "replays.npz") as data:
        assert tuple(data["scales"]) == SCALES
        grid = data["validation_grid"]
        network = {head: data["actor_" + head] for head in SCALED}
    x = np.geomspace(.2, 300, 600)
    shown = grid >= .2
    for left, head, title, ylim, ticks in [(27, SCALED[0], "Proliferation", (-.03, 1.03), [0, .5, 1]),
                                            (108, SCALED[1], "Death", (-.018, .62), [0, .3, .6])]:
        ax = p.axis(left, 52, title, "[Cytokine]", "Probability")
        for scale, color in zip(SCALES, SCALE_COLORS, strict=True):
            ax.plot(x, np.clip(response(x, pars[head], scale), 0, 1), color=color, lw=.8)
        ax.plot(grid[shown], network[head][shown], color="black", lw=.55, ls=(0, (2, 1.5)))
        ax.set_xscale("log")
        ax.set(xlim=(.2, 300), xticks=[1, 10, 100], xticklabels=["1", "10", "100"], ylim=ylim, yticks=ticks)
        ax.xaxis.set_minor_locator(NullLocator())
    art = canvas(p)
    line(art, [(6, 16), (13, 16)], "black", lw=.55, ls=(0, (2, 1.5)))
    text(art, 15, 18, "Network")
    x = typeset(art, 50, 18, [("k", dict(color=K_COLOR, weight="bold")), 1.7, ("scale", {})]) + 4
    for scale, color in zip(SCALES, SCALE_COLORS, strict=True):
        x = typeset(art, x, 18, [(f"{scale}×", dict(color=color))]) + 3
