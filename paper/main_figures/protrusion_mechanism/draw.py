# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the Protuberance formation placement artwork in manuscript points."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

from biomarl.viz import plotting
from biomarl.viz import task_diagram as diagram

HERE = Path(__file__).resolve().parent
STUDY = (HERE.parents[1] / "supplement_analyses/protuberance_formation"
         / "mechanism/secad-move-train2")
sys.path.insert(0, str(HERE.parent))
from initiation_panels import (
    E_HEIGHT, E_WIDTH, F_HEIGHT, F_WIDTH, ONE_ROW_GAP, ONE_ROW_HEIGHT, ONE_ROW_WIDTH, TWO_ROW_WIDTH,
    initiation, one_row_placement, switch, two_row_placement,
)
from fig1_cell_ligands.draw import notched_arrow
from fig3a_spatial_mechanics.draw_schematics import label, line, ring
from lattice_link_protection import draw_lattice_panel, neighborhoods, neighborhoods_and_contours, signal_map
from turnover_schematic import TURNOVER_HEIGHT, TURNOVER_WIDTH, maturing_stalk_turnover

WIDTH, HEIGHT = 251, 144
INK = diagram.INK
GROWING, BASE = diagram.CELL_FILLS["A"], diagram.CELL_FILLS["B"]
SHORT_INK, LONG_INK = "#377438", "#986819"
DEATH, MUTED = "#a34b42", "#59676d"
LATTICE_RISE = np.sqrt(3) / 2
ESSENTIAL = LinearSegmentedColormap.from_list("essential", ["#edf6f6", "#84c4c8", "#175964"])


def title(ax, text):
    label(ax, WIDTH / 2, 8, text, fontsize=8, weight="bold")


def arrow(ax, start, tip, color=INK, *, head=3.0, lw=.8, controls=()):
    notched_arrow(ax, start, tip, color=color, head=head, lw=lw, controls=controls)


def tissue(ax, rows, center, baseline, pitch, *, missing=None, loose=()):
    """Hexagonal contacts, with row zero anchored. All panels use the same cell glyph."""
    positions = {}
    for row, columns in enumerate(rows):
        for col in columns:
            site = (row, col)
            x = center + (col + (row % 2) / 2) * pitch
            y = baseline - row * LATTICE_RISE * pitch
            positions[site] = (x, y)
            if site == missing:
                radius = .41 * pitch
                ax.add_patch(Circle((x, y), radius, fill=False, edgecolor=DEATH,
                                    linewidth=.55, linestyle=(0, (1, 1)), zorder=3))
                for sign in (-1, 1):
                    line(ax, [(x-.59*radius, y-sign*.59*radius),
                              (x+.59*radius, y+sign*.59*radius)], color=DEATH, lw=.85)
            elif site in loose:
                ax.add_patch(Circle((x, y), .47*pitch, facecolor="white",
                                    edgecolor=MUTED, linewidth=.6, zorder=3))
            else:
                ring(ax, x, y, .47*pitch, fill=BASE if row == 0 else GROWING, lw=.55)
    return positions


def inset(ax, x, y, w, h):
    """A small data axis in the same top-down page coordinates as the cartoons."""
    return ax.inset_axes([x/WIDTH, 1-(y+h)/HEIGHT, w/WIDTH, h/HEIGHT])


def data_style(ax):
    plotting.conform_style(ax, color=INK, font_size=6, major_tick_length=2.4)
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(.55)
    ax.grid(False)
    ax.tick_params(width=.55, pad=2)


STALK = [range(-3, 4), range(-3, 3), [-1, 0, 1], [-1, 0], [0], [-1, 0], [-1, 0, 1], [-1, 0]]


def disconnected(rows, dead):
    """Surviving growing cells without a contact path to any basal cell."""
    sites = [(r, c) for r, cols in enumerate(rows) for c in cols if (r, c) != dead]
    centers = [(c + (r % 2)/2, r * LATTICE_RISE) for r, c in sites]
    _, component = connected_components(cdist(centers, centers) <= 1.1, directed=False)
    rooted = {k for k, (row, _) in zip(component, sites) if row == 0}
    return {site for site, k in zip(sites, component) if k not in rooted}


def connectivity(ax):
    title(ax, "A growing tip needs a living path to the base")
    x0, base, pitch = 50, 96, 6.8
    for x, text in ((47, "Growing bud"), (136, "Flank cell dies"), (212, "Stalk link dies")):
        label(ax, x, 26, text, weight="bold")
    tissue(ax, STALK, x0, base, pitch)
    label(ax, 23, 42, "Divide", style="italic")
    line(ax, [(23, 47), (23, 50), (44, 53)], lw=.45)
    for x, y in [(56, 66), (60, 70), (57.5, 73)]:
        diagram.signal(ax, (x, y), "secA", size=2.4)
    label(ax, 64, 46, "Local secA\nsupports survival", align="left", color=SHORT_INK)
    line(ax, [(73, 54), (70, 62), (62, 70)], color=SHORT_INK, lw=.45)
    arrow(ax, (23, 86), (39, 79), controls=[(28, 86), (33, 84)], head=3)
    label(ax, 22, 77, "Follow", style="italic")
    # These two possible deaths act on identical copies of the drawing at left.
    for x, site in [(136, (2, 1)), (212, (4, 0))]:
        loose = disconnected(STALK, site)
        tissue(ax, STALK, x, base, pitch, missing=site, loose=loose)
        label(ax, x, 108, f"{len(loose)} cells cut off", weight="bold")
    label(ax, 48, 108, "Daughters renew the tip")
    summary = json.loads((STUDY / "development/extension_paths/confirmation-summary.json").read_text())
    learned = summary["learned"]
    geom = learned["geometry"]
    native = geom["self"]["outer_detached"]["mean"]
    shuffled = geom["shuffle_shaft"]["outer_detached"]["mean"]
    label(ax, WIDTH/2, 128, f"In {learned['eligible']} established learned buds, shuffling deaths within the stalk")
    label(ax, WIDTH/2, 137, f"left {shuffled:.0f} detached outer cells on average ({native:.1f} under the intact policy).")


def short_sensing(ax):
    title(ax, "Short-signal sensing in the moving stalk")
    report = json.loads((STUDY / "evidence/moving-stalk-protection/summary.json").read_text())
    detection = report["detection"]["counts"]
    negative, positive = np.array(report["histogram"])
    total = positive + negative
    share = np.ma.masked_where(total < 5, positive/np.maximum(1, total))
    label(ax, 65, 23, "Essential stalk cells", weight="bold")
    label(ax, 185, 23, "Matched-death replays", weight="bold")
    graph = inset(ax, 26, 40, 79, 55)
    edges = np.linspace(0, 100, len(positive)+1)
    graph.pcolormesh(edges, edges, share.T, cmap=ESSENTIAL, vmin=0, vmax=.7)
    graph.set(xlim=(0, 100), ylim=(0, 100), xticks=[0, 50, 100], yticks=[0, 50, 100])
    graph.set_xlabel("secA level (percentile)", labelpad=1.5)
    graph.set_ylabel("Gradient size (percentile)", labelpad=2)
    data_style(graph)
    label(ax, 43, 32, "0%", align="right")
    for i in range(32):
        ax.add_patch(mpl.patches.Rectangle((46+i*.98, 30), 1.0, 4,
                     facecolor=ESSENTIAL(i/31), linewidth=0))
    label(ax, 80, 32, "70%", align="left")

    arm_names = ("native", "short_stalk", "graph_stalk", "shuffle_within_graph_label", "uniform_stalk")
    labels = ("Learned", "Short cue", "True links", "Class shuffle", "Uniform")
    colors = (INK, SHORT_INK, "#488a98", "#69767b", "#909da0")
    result = report["arms"]
    outcomes = inset(ax, 155, 39, 77, 56)
    for row, (arm, color) in enumerate(zip(arm_names, colors)):
        count = result[arm]["six_count"]
        outcomes.plot([0, count], [row, row], color=color, lw=1.15)
        outcomes.plot(count, row, "o", ms=3.9, color=color, clip_on=False)
        outcomes.annotate(str(count), (count, row), xytext=(4, 0), textcoords="offset points",
                          ha="left", va="center", color=color, weight="bold")
    outcomes.set(ylim=(4.5,-.5), xlim=(0, 51), yticks=range(5), yticklabels=labels,
                 xticks=[0, 20, 40])
    outcomes.set_xlabel(f"Buds reaching 6 units (of {report['established']})", labelpad=1.5)
    data_style(outcomes)
    outcomes.tick_params(axis="y", length=0, pad=4)
    outcomes.spines["left"].set_visible(False)
    label(ax, 66, 119, f"ROC AUC {detection['auc']['estimate']:.2f}  ·  "
          f"AP {detection['ap']['estimate']:.2f}")
    label(ax, 185, 119, "Stalk deaths matched each hour")
    critical = [100*result[arm]["critical_share"]["estimate"] for arm in ("uniform_stalk", "short_stalk")]
    label(ax, WIDTH/2, 130, f"Essential cells among stalk deaths    Uniform {critical[0]:.1f}%     Short cue {critical[1]:.1f}%")
    tall = [100*result[arm]["tall"]["estimate"] for arm in ("uniform_stalk", "short_stalk", "native")]
    label(ax, WIDTH/2, 139, f"Time tall    Uniform {tall[0]:.0f}%     Short cue {tall[1]:.0f}%     Learned {tall[2]:.0f}%",
          weight="bold")


def signal_comparison(ax):
    title(ax, "Short- and long-range sensing in the moving stalk")
    directory = STUDY / "evidence/moving-stalk-protection/long_signal"
    report = json.loads((directory/"summary.json").read_text())["fresh"]
    controls = json.loads((directory/"control_summary.json").read_text())["fresh"]
    neg, pos = np.array(report["short_heatmap"])
    n = neg+pos
    fraction = np.ma.masked_where(n < 5, pos/np.maximum(1,n))
    label(ax, 58, 23, "Essential stalk cells", weight="bold")
    graph = inset(ax, 25, 41, 66, 57)
    edge = np.linspace(0, 100, len(pos)+1)
    graph.pcolormesh(edge, edge, fraction.T, cmap=ESSENTIAL, vmin=0, vmax=.7)
    graph.set(xlim=(0,100), ylim=(0,100), xticks=[0,50,100], yticks=[0,50,100])
    graph.set_xlabel("secA level (percentile)", labelpad=1.5)
    graph.set_ylabel("Gradient size (percentile)", labelpad=2)
    data_style(graph)
    label(ax, 38, 33, "0%", align="right")
    for i in range(32):
        ax.add_patch(mpl.patches.Rectangle((41+i*.8,31), .83,4, facecolor=ESSENTIAL(i/31), linewidth=0))
    label(ax, 70, 33, "70%", align="left")

    label(ax, 176, 23, "Matched stalk deaths", weight="bold")
    columns = (168, 199, 231)
    label(ax, 104, 40, "Readings", align="left")
    for x, heading in zip(columns, ("Link\nAUC", "Reach\n6 units", "Time\ntall")):
        label(ax, x, 38, heading)
    line(ax, [(104,46), (244,46)], color=MUTED, lw=.42)
    names = ("Short only", "+ Long level", "+ Long slope", "+ Both", "Long averaged", "Long shuffled", "Learned policy")
    arms = ("short_stalk", "plus_long_level", "plus_long_slope", "plus_both",
            "long_averaged_within_short_bin", "long_pair_shuffled_in_stalk", "native")
    results = {**report["arms"], **controls}
    for y, name, arm in zip((52,61,70,79,91,100,112), names, arms):
        result = results[arm]
        color = {"short_stalk":SHORT_INK, "plus_both":LONG_INK}.get(arm, INK)
        label(ax, 104, y, name, align="left", color=color)
        auc = f"{result['auc']['estimate']:.4f}" if "auc" in result else "—"
        values = (auc, f"{result['reached']}/{report['established']}", f"{100*result['tall']['estimate']:.1f}%")
        for x, value in zip(columns, values):
            label(ax, x, y, value, color=color)
    for y in (85,106):
        line(ax, [(104,y), (244,y)], color=MUTED, lw=.42)
    label(ax, WIDTH/2, 126, "Short = secA level and gradient magnitude. Long = secD.")
    label(ax, WIDTH/2, 137, "Long averaged uses only the two short readings during replay.")


TWO_ROW_NAME = "bud_initiation_and_steering_two_rows"
ONE_ROW_NAME = "bud_initiation_and_steering_one_row"
ROW_LAYOUTS = {ONE_ROW_NAME, TWO_ROW_NAME}
TURNOVER_NAME = "maturing_stalk_turnover"
LATTICE_NAME = "lattice_link_protection"
GH_ROW_NAME = "stalk_turnover_and_link_protection"
LATTICE_WIDTH = ONE_ROW_WIDTH - TURNOVER_WIDTH - ONE_ROW_GAP
GEOMETRY_NAME = "lattice_neighborhoods"
CONTOURS_NAME = "lattice_geometry_contours"
GEOMETRY_PAIR = "lattice_neighborhoods_and_contours"
LATTICE_DATA = STUDY / "evidence/lattice-link-protection"
STANDALONE = ROW_LAYOUTS | {TURNOVER_NAME, LATTICE_NAME, GH_ROW_NAME, GEOMETRY_NAME, CONTOURS_NAME, GEOMETRY_PAIR}


def lattice_protection(ax, painter=draw_lattice_panel):
    data = json.loads((LATTICE_DATA / "panel_h_data.json").read_text())
    with np.load(LATTICE_DATA / "geometry_readings.npz") as readings:
        painter(ax, data, dict(readings))


def lattice_neighborhoods(ax):
    neighborhoods(ax, json.loads((LATTICE_DATA / "panel_h_data.json").read_text()))


def titled_neighborhoods_and_contours(ax):
    width, height = ax.get_xlim()[1], ax.get_ylim()[0]
    ax.text(width / 2, 1, "Ligand level, gradient scale encode neighborhood",
            ha="center", va="top", fontsize=6, linespacing=1.1, color="black")
    body_height = height - 9
    body = ax.inset_axes([0, 0, 1, body_height / height])
    diagram.canvas(body, width, body_height)
    lattice_protection(body, neighborhoods_and_contours)
    # Align the lower baseline with the two adjacent secA level labels.
    body.text(26.5, 73.2105, "Lattice simulations\nof ligand geometry",
              ha="center", va="top", fontsize=6, linespacing=1.0, color="black")


def lattice_geometry_contours(ax):
    with np.load(LATTICE_DATA / "geometry_readings.npz") as readings:
        signal_map(ax, dict(readings))


def gh_row(ax):
    for painter, x, width in ((maturing_stalk_turnover, 0, TURNOVER_WIDTH),
                              (lattice_protection, TURNOVER_WIDTH + ONE_ROW_GAP, LATTICE_WIDTH)):
        slot = ax.inset_axes([x / ONE_ROW_WIDTH, 0, width / ONE_ROW_WIDTH, 1])
        diagram.canvas(slot, width, TURNOVER_HEIGHT)
        painter(slot)


PLACEMENT = {
    "bud_initiation": (initiation, E_WIDTH, E_HEIGHT),
    "steering_switch": (switch, F_WIDTH, F_HEIGHT),
    "stalk_connectivity": (connectivity, WIDTH, HEIGHT),
    "short_signal_protection": (signal_comparison, WIDTH, HEIGHT),
    "short_only_controls": (short_sensing, WIDTH, HEIGHT),
    TWO_ROW_NAME: (two_row_placement, TWO_ROW_WIDTH, E_HEIGHT),
    ONE_ROW_NAME: (one_row_placement, ONE_ROW_WIDTH, ONE_ROW_HEIGHT),
    TURNOVER_NAME: (maturing_stalk_turnover, TURNOVER_WIDTH, TURNOVER_HEIGHT),
    LATTICE_NAME: (lattice_protection, LATTICE_WIDTH, TURNOVER_HEIGHT),
    GEOMETRY_NAME: (lattice_neighborhoods, 53, 70),
    CONTOURS_NAME: (lattice_geometry_contours, 115, TURNOVER_HEIGHT),
    GEOMETRY_PAIR: (titled_neighborhoods_and_contours, 158, 97),
    GH_ROW_NAME: (gh_row, ONE_ROW_WIDTH, TURNOVER_HEIGHT),
}
FORMATS = ("svg", "pdf", "png")
WIDE = 536


def page(fig, name, left, top, letter=None):
    draw, width, height = PLACEMENT[name]
    wide, high = fig.get_size_inches() * 72
    ax = fig.add_axes([left / wide, 1 - (top + height) / high, width / wide, height / high])
    diagram.canvas(ax, width, height)
    draw(ax)
    if letter:
        fig.text((left - 11) / wide, 1 - (top + 1) / high, letter, fontsize=12,
                 weight="normal" if letter in ("E", "F") else "bold", va="top", color="black")


def assembled(include_stalk):
    strip_width = 12 + E_WIDTH + 18 + F_WIDTH
    wide = WIDE if include_stalk else strip_width
    high = E_HEIGHT + 9 + HEIGHT if include_stalk else E_HEIGHT
    fig = plt.figure(figsize=(wide / 72, high / 72))
    left = (wide - strip_width) / 2
    page(fig, "bud_initiation", left + 12, 0, "E")
    page(fig, "steering_switch", left + strip_width - F_WIDTH, (E_HEIGHT - F_HEIGHT) / 2, "F")
    if include_stalk:
        page(fig, "stalk_connectivity", 12, E_HEIGHT + 9, "G")
        page(fig, "short_signal_protection", WIDE - WIDTH, E_HEIGHT + 9, "H")
    name = "protrusion_mechanism" if include_stalk else "bud_initiation_and_steering"
    plotting.save_figure(fig, HERE / name, formats=FORMATS, transparent=False)


def main(panel=None, *, parts_dir=None):
    if isinstance(panel, str):
        panel = [panel]
    diagram.apply_style()
    mpl.rcParams.update({"font.size": 6, "axes.grid": False, "svg.fonttype": "none",
                         "svg.hashsalt": "protrusion-mechanism"})
    if parts_dir:
        for part in ("E", "F"):
            fig = plt.figure(figsize=(ONE_ROW_WIDTH / 72, ONE_ROW_HEIGHT / 72))
            ax = fig.add_axes([0, 0, 1, 1])
            one_row_placement(ax, part=part)
            with mpl.rc_context({"savefig.bbox": None}):
                plotting.save_figure(fig, parts_dir / part, formats=("pdf",))
        if panel is None:
            return
    selected = set(PLACEMENT if panel is None else panel)
    update_ef = bool({"bud_initiation", "steering_switch"} & selected)
    if update_ef:
        selected.update(ROW_LAYOUTS)
    if {TURNOVER_NAME, LATTICE_NAME} & selected:
        selected.add(GH_ROW_NAME)
    if LATTICE_NAME in selected:
        selected.update((GEOMETRY_NAME, CONTOURS_NAME, GEOMETRY_PAIR))
    for name, (_, width, height) in PLACEMENT.items():
        if name not in selected:
            continue
        fig = plt.figure(figsize=(width / 72, height / 72))
        page(fig, name, 0, 0)
        plotting.save_figure(fig, HERE / name, formats=FORMATS, transparent=name not in STANDALONE)
    if update_ef:
        assembled(include_stalk=False)
    if selected - STANDALONE:
        assembled(include_stalk=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=list(PLACEMENT), nargs="+",
                        help="Regenerate selected placement panels and the corresponding assemblies.")
    parser.add_argument("--manuscript-parts", type=Path, help="Write separate E and F drawings here")
    args = parser.parse_args()
    main(args.panel, parts_dir=args.manuscript_parts)
