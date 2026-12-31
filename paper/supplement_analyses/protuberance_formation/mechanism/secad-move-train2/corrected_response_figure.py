# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render two local secretion predictions of the frozen corrected symbolic policy.

The pose and cue angles are schematic. A previously archived development cell
sets the reference gradient strengths, broad level and starting store. No
simulation or learned checkpoint is needed. Each point passes through the
actual corrected source and the one-hour intracellular store update.
"""
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np

from biomarl.envs.core.biochem_update import update_secreted_internal
from biomarl.viz import plotting
from corrected_policy import short_rates
from feedback_source_visuals import INK, LONG, MUTED, SHORT

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "development/neighborhood_source_reserve_halfopen_2440_2443.json"
OUTPUT = HERE / "illustrations/corrected_policy_response"
QUARTER = "#548e87"
OPPOSING = "#344e73"


def reference_inputs():
    trace = json.loads(ARCHIVE.read_text())["2440"]["local"]
    sample = next(frame for frame in trace if frame["hour"] == 96)
    cell = next(cell for cell in sample["cells"] if cell["id"] == 107)
    return dict(grad_a=round(cell["short"]), grad_d=round(cell["broad"]),
                broad=round(cell["d"]), store=round(cell["store"], 2))


def release(concentrations, factor, angle, reference):
    """Project consistent gradients before calculating exported mass."""
    a = np.atleast_1d(concentrations)
    ga, gd = reference["grad_a"] * factor, reference["grad_d"]
    cosine, sine = {0: (1., 0.), 90: (0., 1.), 180: (-1., 0.)}[angle]
    fixed = [reference["broad"], ga, gd, ga * gd * cosine, ga * gd * sine]
    obs = np.column_stack([a, *(np.full_like(a, v, dtype=float) for v in fixed)])
    p, k, u = short_rates(jnp.asarray(obs)).T
    store = jnp.full_like(p, reference["store"])
    _, q = update_secreted_internal(store, p, k, u, 1.)
    # Independent integral of s' = p - (k + u)s, initially s(0) = store.
    p, k, u = [np.asarray(v, dtype=float) for v in (p, k, u)]
    total = k + u
    kept = -np.expm1(-total) / total
    q_integral = u * (reference["store"] * kept + p * (1. - kept) / total)
    np.testing.assert_allclose(q, q_integral, rtol=1.e-6, atol=2.e-7)
    return np.asarray(q)


def heading(fig, left, top, letter, title):
    fig.text(left-.039, top, letter, fontsize=12, fontweight="bold", color=INK)
    fig.text(left, top, title, fontsize=11.5, fontweight="bold", color=INK)


def arrow(ax, start, end, color):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                 linewidth=1.8, color=color, shrinkA=0, shrinkB=0,
                                 zorder=5))


def local(ax, direction, strength):
    # Identical cell positions make changes to a sensed vector visible in place.
    for x, y, size in ((-.52, -.35, .31), (.13, -.51, .33), (.72, -.19, .32),
                       (.66, .44, .29), (-.64, .43, .25)):
        ax.add_patch(Circle((x, y), size, facecolor="#eef2ef",
                            edgecolor="#c1cec6", linewidth=.9))
    ax.add_patch(Circle((0, 0), .31, facecolor="#dfebe7", edgecolor=INK, linewidth=1.7))
    if direction == 90:
        arrow(ax, (0., .035), (0., .87), LONG)
        arrow(ax, (.035, -.02), (.035 + .87 * strength, -.02), SHORT)
    else:
        # Offset the two arrows by a constant small distance when they share an axis.
        arrow(ax, (0., .12), ((1. if direction == 0 else -1.) * .87, .12), LONG)
        arrow(ax, (0., -.065), (.87, -.065), SHORT)
    ax.set(xlim=(-1.02, 1.02), ylim=(-.72, 1.), aspect="equal")
    ax.set_axis_off()


def axis(fig, left):
    ax = fig.add_axes([left, .236, .338, .298])
    ax.set(xlim=(.93, 6.04), ylim=(.05, .47), xticks=range(1, 7),
           yticks=[.1, .2, .3, .4], xlabel="Local secA concentration (simulation units)")
    plotting.conform_style(ax, font_size=9.3, color=INK, major_tick_length=3)
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def named_line(ax, a, q, label, color, dashed, offset=0):
    ax.plot(a, q, color=color, lw=2.5, ls=(0, (3.4, 1.8)) if dashed else "-",
            solid_capstyle="round")
    ax.annotate(label, (a[-1], q[-1]), xytext=(5, offset),
                textcoords="offset points", color=color, fontsize=8.7,
                va="center", fontweight="bold", annotation_clip=False)


def main():
    ref = reference_inputs()
    assert ref == dict(grad_a=4, grad_d=4, broad=31, store=.26)
    plotting.apply_style(dpi=150, base_font_size=9)
    plotting.set_plot_params(font_size=9.5, tick_label_size=9, major_tick_length=3, dpi=150)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Helvetica","Arial","DejaVu Sans"]})
    fig = plt.figure(figsize=(9.1, 5.38))
    heading(fig, .079, .946, "A", "Weaken the short gradient")
    heading(fig, .583, .946, "B", "Reverse the broad gradient")
    for x, angle, factor, label in [(.147, 90, 1., "Full short slope"),
                                    (.346, 90, .25, "Quarter short slope"),
                                    (.632, 0, 1., "Aligned margin"),
                                    (.833, 180, 1., "Opposing cues")]:
        local(fig.add_axes([x-.081, .717, .162, .196]), angle, factor)
        fig.text(x, .699, label, va="center", ha="center", color=INK, fontsize=9.5)
    fig.text(.079, .635, "Arrows point toward higher concentration", color=MUTED, fontsize=8.9)
    fig.text(.368, .635, "secA (short)", color=SHORT, fontweight="bold", fontsize=8.9)
    fig.text(.471, .635, "secD (broad)", color=LONG, fontweight="bold", fontsize=8.9)
    fig.text(.615, .635, "Outlined cell supplies the plotted deposit.", color=MUTED, fontsize=8.9)

    heading(fig, .079, .568, "C", "A weaker slope reverses the response")
    heading(fig, .583, .568, "D", "Opposing cues favor release at low secA")
    c = axis(fig, .092)
    d = axis(fig, .592)
    c.set_ylabel("secA released per cell in one hour\n(simulation mass units)", fontsize=9.3)
    a = np.linspace(1., 6., 251)
    qc = release(a, 1., 90, ref)
    qw = release(a, .25, 90, ref)
    qalign = release(a, 1., 0, ref)
    qopp = release(a, 1., 180, ref)
    named_line(c, a, qc, "Full", SHORT, False)
    named_line(c, a, qw, "Quarter", QUARTER, True)
    named_line(d, a, qalign, "Aligned", SHORT, False)
    named_line(d, a, qopp, "Opposing", OPPOSING, True)
    for factor, color in ((1., SHORT), (.25, QUARTER)):
        c.plot([2, 3], release([2., 3.], factor, 90, ref), "o", ms=4.4,
               mfc="white", mec=color, mew=1.35)
    for angle, color in ((0, SHORT), (180, OPPOSING)):
        d.plot(2, release([2.], 1., angle, ref), "o", ms=4.4, mfc="white", mec=color, mew=1.35)
    f = float(np.diff(release([2., 3.], 1., 90, ref))[0])
    w = float(np.diff(release([2., 3.], .25, 90, ref))[0])
    qa = float(release([2.], 1., 0, ref)[0])
    qo = float(release([2.], 1., 180, ref)[0])
    assert f > 0 > w and qo > qa
    fig.text(.079, .129, f"From secA 2 to 3, deposit changes by {f:+.3f} (full) or {w:+.3f} (quarter).".replace("-", "−"),
             fontsize=8.55, color=INK)
    fig.text(.583, .129, f"At secA 2, deposit is {qa:.3f} aligned and {qo:.3f} opposing.", fontsize=8.55, color=INK)
    fig.text(.079, .068, "Idealized cue orientations. Starting store 0.26 mass units, secD level 31. Full slopes 4 concentration units per world unit.",
             color=MUTED, fontsize=8.55)
    fig.text(.079, .033, "Fixed screening lengths are 0.316 (secA) and 3.162 (secD) world units. Curves show the corrected symbolic source.",
             color=MUTED, fontsize=8.55)
    plotting.save_figure(fig, OUTPUT, dpi=240, transparent=False)
    print(f"2 → 3 at 90°: {f:+.5f}, {w:+.5f}; at 2 aligned/opposing: {qa:.5f}, {qo:.5f}")


if __name__ == "__main__":
    main()
