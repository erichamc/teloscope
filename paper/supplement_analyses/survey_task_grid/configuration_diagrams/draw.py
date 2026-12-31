# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose a survey supplement from axes-level task drawings."""
import argparse
import csv
import json
import sys
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Bbox
import numpy as np

from biomarl.viz import plotting
from biomarl.viz import task_diagram as d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "main_figures"))
from fig1_cell_ligands.draw import notched_arrow
from protrusion_mechanism.initiation_panels import SHORT_COLOR, LONG_COLOR

PROTRUSION_SIGNALS = {key: d.Signal(d.SIGNALS[key].marker, color)
                      for key, color in (("secA", SHORT_COLOR), ("secD", LONG_COLOR))}

# Figure 1F uses these point dimensions for action connectors.
protrusion_arrow = partial(notched_arrow, head=3.4, lw=.65, color=d.INK)
MAX_WIDTH_PT = 7.5 * 72
BEHAVIOR_WIDTH = 146
ACTION_WIDTH = 201
DETAIL_WIDTH = MAX_WIDTH_PT - BEHAVIOR_WIDTH - ACTION_WIDTH
HEIGHT = 155
BEHAVIOR_TITLE_Y = 26
PROTRUSION_TITLE_BASELINE = 27.5
PROTRUSION_RATES_XY = (18, 97)
RATE_TABLE_Y = 130
MEAN_INDIVIDUAL = r"\mathrm{mean}(R_i)"
BUD_HEIGHT_CREDIT = (
    "$H_b$ = min(1, tip height above sheet / 8.1)\n"
    "× (fraction of above-sheet A cells in bud $b$)²"
)
PROTRUSION_REWARD = (
    r"0.2V+\max_b(0.2H_b+0.6T_b)-0.25E",
    "$V$ = living A count / 24, capped at 1\n"
    f"{BUD_HEIGHT_CREDIT}\n"
    "$T_b$ = $H_b$ × bud size and aspect scores\n"
    "$E$ = 1 when the last A cell dies, else 0",
)


def caption(ax, xy, value):
    d.label(ax, xy, value, style="italic")


def text_width(ax, value, size):
    """Measure text, including math, in printer's points."""
    renderer = ax.figure.canvas.get_renderer()
    width_px, _, _ = renderer.get_text_width_height_descent(
        value, FontProperties(family="Helvetica", size=size), "$" in value)
    return width_px * 72 / ax.figure.dpi


def wrap(ax, text, width, size):
    lines = []
    current = ""
    for word in text.split():
        trial = (current+" "+word).strip()
        if current and text_width(ax, trial, size) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return [*lines, current]


def details(ax, *, initialization, inputs, objective, global_reward, perturbation=None, individual=None):
    """Wrap the right column at print size and center it against the drawings."""
    width = DETAIL_WIDTH - 7
    y = 0
    artists = []

    def text(offset, value, **style):
        artist = d.label(ax, (offset, y), value, align="left", valign="top", **style)
        artists.append(artist)
        return artist.get_window_extent().height * 72 / ax.figure.dpi

    rows = [("Initialization", initialization), ("Perturbation", perturbation),
            ("Sense", inputs), ("Objective", objective)]
    for heading, value in rows:
        if value:
            text(0, heading, weight="bold")
            lines = wrap(ax, value, width - 49, d.BODY_SIZE)
            y += text(49, "\n".join(lines)) + 3.5

    rewards = [("Reward", "R", global_reward)] if individual is None else [
        ("Individual reward", "R_i", individual), ("Global reward", "R_g", global_reward)]
    for heading, symbol, (formula, _) in rewards:
        heading_height = text(0, heading, weight="bold")
        equation = rf"${symbol}={formula}$"
        offset = 65 if individual is not None else 49
        if text_width(ax, equation, d.BODY_SIZE) > width - offset:
            y += heading_height + 2
            offset = 0
        y += text(offset, equation) + 3.5

    for _, _, (_, definitions) in rewards:
        for definition in definitions.splitlines():
            y += text(0, "\n".join(wrap(ax, definition, width, d.BODY_SIZE))) + 1
    shift = (BEHAVIOR_TITLE_Y + RATE_TABLE_Y + 16 - y) / 2
    for artist in artists:
        px, py = artist.get_position()
        artist.set_position((px, py + shift))


def shared_signals(ax, *, x=110, inline_label=False):
    channels = ("secA", "secB", "secC", "secD")
    d.secreted_signals(ax, (x, 36), channels, inline_label=inline_label)


def ratio_control(ax, right, config):
    for x, name in [(90, "A"), (131, "B")]:
        d.cell(ax, (x, 74), name)
        d.link(ax, (x, 62), (x, 47))
        for dx, dy in [(-3.5, -4), (2.8, -6), (0, 1)]:
            d.signal(ax, (x+dx, 40+dy), "sec"+name)
    d.label(ax, (65, 36), "Two secreted\nsignals", align="right")
    caption(ax, (162, 54), "Secrete")
    # A single brace spans both producers and assigns both lifecycle options to both.
    ax.plot([90, 90, 131, 131], [87, 90, 90, 87], lw=.7, color=d.INK)
    for end in [(80, 103), (141, 103)]:
        d.link(ax, (110.5, 90), end)
    d.division(ax, (72, 105))
    d.loss(ax, (149, 105))
    caption(ax, (72, 118), "Divide")
    caption(ax, (149, 118), "Die")
    a, b = (config["types"][name] for name in ("A", "B"))
    pulse = a["perturbations"]["transient_population_pulse"]
    interval = pulse["interval_steps"]
    details(right, initialization=f'{a["min_initial"]}–{a["max_initial"]} A cells and {b["min_initial"]}–{b["max_initial"]} B cells.',
           perturbation=(f'Add or remove up to {pulse["delta"]["max"]} cells per type at {interval["min"]}–{interval["max"]} h intervals.\n'
                         'The example adds 12 A cells.'),
           inputs="Both types sense the levels of both signals.",
           objective="Maintain equal numbers of A and B cells.",
           global_reward=(r"e^{-\left|f_A-0.5\right|/0.12}-P",
                          "$f_A$ = fraction of living cells of type A\n"
                          "$P$ = number of cell types with 0 or 32 (max) cells"))


def cued_aggregation(ax, right, config):
    center = (110, 75)
    d.cell(ax, center, "A")
    d.surface_ligands(ax, [(center, 10, ("surfA", "surfB"))],
                      label_xy=(110, 105), angles=(132, 69))
    shared_signals(ax)
    d.action(ax, "Secrete", [((110, 62), (110, 43))], label_xy=(134, 52))
    d.stepped_cue(ax, (48, 74))
    d.label(ax, (48, 60), "External cue")
    d.action(ax, "Move", [((123, 75), (153, 75))], label_xy=(169, 75))
    cue = next(fn["params"] for fn in config["exogenous"]["functions"] if fn["output_field"] == "cue")
    details(right, initialization=f'{config["types"]["A"]["min_initial"]} A cells placed uniformly at random.',
           perturbation=(f'The external cue changes in random steps between {cue["min_value"]:g} and {cue["max_value"]:g}\n'
                         f'at {cue["min_interval"]}–{cue["max_interval"]} h intervals.'),
           inputs="Cue level, signal levels and gradients, and the amount and\ndirection of each surface ligand on neighboring cells.",
           objective="Cluster at high cue and disperse at low cue.",
           individual=(r"c(1-e^{-k/1.5})+(1-c)e^{-k/0.25}-0.005v^2",
                       "$c$ = cue level, $v$ = active speed\n"
                       "$k$ = neighbor count, with more weight for closer cells"),
           global_reward=(MEAN_INDIVIDUAL, ""))


def partner_sorting(ax, right, config):
    shared_signals(ax)
    sites = []
    release = []
    for x, name, direction in [(83, "A", -1), (137, "B", 1)]:
        d.cell(ax, (x, 75), name)
        sites.append(((x, 75), 10, ("surfA", "surfB", "surfC")))
        release.append(((x, 62), (110 + 6*direction, 43)))
        d.action(ax, "Move", [((x + 13*direction, 75), (x + 34*direction, 75))],
                 label_xy=(x + 47*direction, 75))
    d.action(ax, "Secrete", release, label_xy=(110, 60))
    d.surface_ligands(ax, sites, label_xy=(110, 105), angles=(45, 90, 135))
    a, b = (config["types"][name]["min_initial"] for name in ("A", "B"))
    details(right, initialization=f"{a} A cells and {b} B cells placed randomly in the same box.",
           inputs="Signal levels and gradients, and the amount and direction\nof each surface ligand on neighboring cells.",
           objective="Form separate clusters of A cells and B cells.",
           individual=(r"C\,\frac{S}{S+O+10^{-6}}",
                       "$C$ = average closeness to cells of the same type\n"
                       "$S$, $O$ = counts of same- and other-type neighbors (closer cells count more)"),
           global_reward=(MEAN_INDIVIDUAL, ""))


def ratio_target(ax, config):
    target = config["rewards"]["terms"]["count_ratio"]["target"]
    plot = d.behavior_axes(ax, (35, 43, 100, 64), ylabel="Fraction of A cells")
    # Illustrative integer counts. At hour 256 a pulse adds 12 A cells to 12 A + 12 B.
    times = [0, 12, 24, 38, 50, 65, 80, 256, 270, 282, 298, 314, 331, 350, 512]
    counts_a = np.array([6, 7, 8, 9, 10, 11, 12, 24, 23, 22, 21, 20, 19, 18, 18])
    counts_b = np.array([18, 17, 16, 15, 14, 13, 12, 12, 13, 14, 15, 16, 17, 18, 18])
    frac = counts_a / (counts_a + counts_b)
    plot.axhline(target, color=d.MUTED, ls=(0, (2, 2)), lw=.6)
    plot.step(times, frac, where="post", color="#20768c", lw=1.25)
    pulse_time = 256
    pulse = (pulse_time, frac[times.index(pulse_time)])
    plot.annotate("Perturb", xy=pulse, xytext=(0, 12), textcoords="offset points", ha="center", va="bottom",
                  fontsize=d.BODY_SIZE, fontstyle="normal", color=d.INK)
    d.dart_patch(plot, (0, 11), (0, 1), lw=.7, transform=d.offset_points(plot, pulse), clip_on=False)
    plot.plot(0, frac[0], "o", ms=3.3, mfc=d.CELL_FILLS["A"], mec=d.INK, mew=.5, clip_on=False)
    plot.text(502, target-.06, "Target ½", ha="right", va="top", fontsize=d.BODY_SIZE, color=d.MUTED)
    plot.set(xlim=(0, 512), ylim=(0, 1))
    plot.set_xlabel("Time", fontsize=d.BODY_SIZE, labelpad=2, color=d.INK)


def aggregation_target(ax, config):
    # A possible sequence of 64 h cue intervals. The response shows only direction.
    cue = d.behavior_axes(ax, (39, 43, 96, 17), ylabel="Cue")
    cue.step([0, 64, 128, 192], [.1, .9, .1, .1], where="post", color=d.MUTED, lw=1)
    cue.set(xlim=(0, 192), ylim=(0, 1))
    cue.set_yticks([.1, .9], labels=["Low", "High"])
    plot = d.behavior_axes(ax, (39, 75, 96, 36), ylabel="Neighbors\nper cell")
    time = np.arange(193)
    # Smooth transitions between qualitative levels; neither timing nor height is fitted.
    def transition(start, duration):
        phase = np.clip((time - start) / duration, 0, 1)
        return phase**2 * (3 - 2*phase)
    response = .22 - .12*transition(0, 24) + .8*transition(64, 25) - .8*transition(128, 32)
    plot.plot(time, response, color="#20768c", lw=1.25)
    plot.set(xlim=(0, 192), ylim=(0, 1))
    plot.set_yticks([.1, .9], labels=["Few", "Many"])
    plot.set_xlabel("Time", fontsize=d.BODY_SIZE, labelpad=2, color=d.INK)


def sorting_target(ax, config):
    world = config["world"]["size"]
    rng = np.random.default_rng(3)
    start, sorted_groups, radii = {}, {}, {}
    for name, center in [("A", (3.3, 3.1)), ("B", (6.8, 6.9))]:
        cell_type = config["types"][name]
        placement = cell_type["initial_placement"]
        n = cell_type["min_initial"]
        start[name] = rng.uniform(placement["min"], placement["max"], size=(n, 2))
        radii[name] = cell_type["physics"]["cell_radius"]
        # A compact patch of touching cells, drawn at the same scale as the reset.
        row, col = np.divmod(np.arange(n), int(np.ceil(np.sqrt(n))))
        patch = np.column_stack((np.sqrt(3)/2*row, col + .5*(row % 2)))
        sorted_groups[name] = center + 2*radii[name]*(patch - patch.mean(axis=0))
    for left, title, groups in [(6, "Start", start), (83, "High reward", sorted_groups)]:
        d.label(ax, (left+28, 41), title)
        d.population_snapshot(ax, (left, 51), 56, world_size=world, positions=groups, radii=radii)
    d.link(ax, (65, 79), (80, 79))
    for x, name in [(42, "A"), (80, "B")]:
        d.cell(ax, (x, 122), radius=2.5, fill=d.CELL_FILLS[name])
        d.label(ax, (x+6, 122), name, align="left")


def protrusion_states(config):
    """Reset rows and one illustrative, base-supported bud in simulator coordinates."""
    start = {}
    for key, name in [("A", "A"), ("B", "Base")]:
        cells = config["types"][name]
        placement = cells["initial_placement"]
        y, left = placement["min"]
        right = placement["max"][1]
        n = cells["min_initial"]
        x = left + (np.arange(n) + .5) * (right - left) / n
        start[key] = np.column_stack((np.full(n, y), x))
    # Alternate touching rows on a triangular lattice, tapering to a single tip.
    diameter = 2 * config["types"]["A"]["physics"]["cell_radius"]
    sheet_y, middle_x = start["A"][len(start["A"]) // 2]
    bud = []
    for tier in range(1, 21):
        offsets = (-.5, .5) if tier % 2 else ((-1, 0, 1) if tier <= 12 else (0,))
        for offset in offsets:
            bud.append((sheet_y - tier * np.sqrt(3) / 2 * diameter,
                        middle_x + offset * diameter))
    return start, {**start, "A": np.vstack((start["A"], bud))}


def protrusion_target(ax, config, *, lefts=(6, 83), top=51, frame=56, score_name="$R$"):
    start, grown = protrusion_states(config)
    radii = {key: config["types"][name]["physics"]["cell_radius"]
             for key, name in [("A", "A"), ("B", "Base")]}
    for left, title, state, score in zip(lefts, ("Start", "High reward"), (start, grown), ("1/6", "1"),
                                         strict=True):
        d.label(ax, (left + frame / 2, top - 10), title)
        d.population_snapshot(ax, (left, top), frame, world_size=config["world"]["size"],
                              positions=state, radii=radii)
        value = rf"$R={score}$" if score_name == "$R$" else f"{score_name} = {score}"
        d.label(ax, (left + frame / 2, top + frame + 8), value)
    middle = top + frame / 2
    d.link(ax, (lefts[0] + frame + 3, middle), (lefts[1] - 3, middle))


def protrusion_cell_key(ax):
    for x, key, name in [(13, "A", "Growing A"), (78, "B", "Fixed base")]:
        d.cell(ax, (x, 135), radius=2.7, fill=d.CELL_FILLS[key])
        d.label(ax, (x + 6, 135), name, align="left")


def protrusion_rate_arrow(ax, xy, shaft, head):
    x, y = xy
    protrusion_arrow(ax, xy, (x + shaft + head, y), head=head)


def protrusion_actions(ax, config, *, center=(33, 60), scale=1, adhesion_x=107, adhesion_ys=(52, 84)):
    """Draw A's actions around center. The scale enlarges cells and arrows, not type or strokes."""
    fields = config["types"]["A"]["actions"]["secreted_release_channels"]
    radius = 5 * scale
    a = np.asarray(center, dtype=float)

    def place(dx, dy):
        return a + scale * np.array([dx, dy])

    base = place(30, 0)
    d.cell(ax, a, "A", radius=radius)
    d.cell(ax, base, "B", radius=radius)
    markers = {"anchorA": "p", "anchorBase": "P", "adhA": "X"}
    tip_size = 4
    for angle, ligand in [(0, "anchorA"), (240, "adhA")]:
        d.surface_ligand(ax, a, radius, angle, markers[ligand], tip_size=tip_size)
    d.surface_ligand(ax, base, radius, 180, markers["anchorBase"], tip_size=tip_size)
    # Four action arrows and two ligand stalks occupy six equally spaced sites on A.
    def radial_arrow(cell, angle, length):
        theta = np.deg2rad(angle)
        direction = np.array([np.cos(theta), np.sin(theta)])
        start = cell + (radius + 2) * direction
        tip = start + scale * length * direction
        protrusion_arrow(ax, start, tip)
        return tip, direction

    for cell, angle, field in zip((a, base), (-60, -120), fields, strict=True):
        tip, direction = radial_arrow(cell, angle, 13)
        signal = tip + 3 * direction
        d.signal(ax, signal, PROTRUSION_SIGNALS[field])
        if cell is a:
            d.label(ax, (signal[0] - 6, signal[1]), "Secrete", align="right", style="italic")
    for angle, length in [(60, 10), (120, 10), (180, 13)]:
        move_tip, _ = radial_arrow(a, angle, length)
    d.label(ax, (base[0], base[1] + radius + 3), "Fixed\nbase", valign="top")
    d.label(ax, (move_tip[0] - 3, a[1]), "Move", align="right", style="italic")
    divide = place(-18.8, 20.4)
    for side in (-1, 1):
        d.cell(ax, divide + (side * radius, 0), radius=radius, fill=d.CELL_FILLS["A"])
    die = place(13, 19)
    d.loss(ax, die)
    caption_y = divide[1] + radius + 6.6
    caption(ax, (divide[0], caption_y), "Divide")
    caption(ax, (die[0], caption_y), "Die")
    for y, left_ligand, partner, ligand, qualifier in [
        (adhesion_ys[0], "anchorA", "B", "anchorBase", "Fixed"),
        (adhesion_ys[1], "adhA", "A", "adhA", "Regulated"),
    ]:
        d.ligand_interaction(ax, (adhesion_x, y), left=("A", left_ligand), right=(partner, ligand),
                             markers=markers, interaction="adhesion", qualifier=qualifier,
                             label_ligands=False, tip_size=tip_size, cell_radius=radius, draw_link=protrusion_arrow)


def protrusion(ax, right, config):
    protrusion_actions(ax, config)
    a_count, base_count = (config["types"][name]["min_initial"] for name in ("A", "Base"))
    details(right, initialization=f"{a_count} A cells in a row atop {base_count} stationary base cells.",
            inputs="Both types sense secA and secD levels and gradients.",
            objective="Grow one tall, narrow bud attached to the base.",
            global_reward=PROTRUSION_REWARD)


def example_configs():
    """Load initialization and signaling settings from each illustrated run."""
    grid = HERE.parent
    manifest = json.loads((grid / "survey_task_grid_centered.json").read_text())
    artifacts = {
        entry["survey"]: grid / "cache/artifacts" / Path(entry["remote_artifact"]).name
        for entry in manifest["selection"]["selected"] if entry["survey"] in ("001", "003")
    }
    registry = (grid.parents[2] / "experiments/population_ratio/launches"
                / "ratio-constraints-p100-seeds14-15-20261105_fetched/terminal_runs.csv")
    with registry.open() as stream:
        ratio, = (row for row in csv.DictReader(stream)
                  if row["seed"] == "14" and row["condition"] == "distinct2-clean-e0-t0")
    artifacts["ratio"] = Path(ratio["fetched_artifact_dir"])
    return {key: json.loads((artifact / "configs/experiment.json").read_text())
            for key, artifact in artifacts.items()}


def released_field_rates(config):
    if config["time"]["step_unit"] != "hour":
        raise ValueError("Expected hourly field coefficients")
    released = {name for cell_type in config["types"].values()
                for name in cell_type["actions"]["secreted_release_channels"]}
    fields = config["world"]["fields"]
    return [(name, fields[name]["diffusion"], fields[name]["decay"]) for name in sorted(released)]


def protrusion_start_key(ax):
    panel_artists = []
    for cell_type, y in (("A", 58), ("B", 67)):
        marker = d.cell(ax, (13, y), radius=2.3, fill=d.CELL_FILLS[cell_type])
        panel_artists.extend((marker, d.label(ax, (18, y), cell_type, align="left")))
    return panel_artists


# The first two expressions share a MathText box to align R and S despite the fraction.
SCHEMATIC_REWARD = r"R\sim V+\max_b(H_b+3T_b\times\mathrm{aspect\ ratio}_b)-E"
BUD_SHARE = r"S_b=\left(\frac{\mathrm{A\ cells\ in\ bud\ }b}{\mathrm{all\ A\ cells\ above\ sheet}}\right)^2"
VIABILITY = r"$V=\min(1,\mathrm{A\ count}/24)$"
HEIGHT_FACTOR = r"$H_b\sim S_b$ × tip height above sheet"
EXTINCTION = "$E=1$ if last A dies, else 0"
SHAPE_FACTOR = r"$T_b\sim H_b\times\min(1,\mathrm{A\ cells\ in\ bud\ }b/24)$"


def protrusion_behavior_annotations(ax):
    panel_artists = protrusion_start_key(ax)
    reward_line = rf"${SCHEMATIC_REWARD}\quad {BUD_SHARE}$"
    terms = [(VIABILITY, HEIGHT_FACTOR), (EXTINCTION, SHAPE_FACTOR)]
    size = 5.5
    gap = 5
    definition_offset = max(text_width(ax, term, size) for term, _ in terms) + gap
    width = max(text_width(ax, reward_line, size),
                definition_offset + max(text_width(ax, right, size) for _, right in terms))
    left = (BEHAVIOR_WIDTH - width) / 2
    # Typeset both equations together so max and the fraction share one math baseline.
    panel_artists.append(d.label(ax, (left, 127.5), reward_line, size=size, align="left", valign="baseline"))
    for pair, y in zip(terms, (139, 152)):
        for x, term in zip((left, left + definition_offset), pair):
            panel_artists.append(d.label(ax, (x, y), term, size=size, align="left"))
    return panel_artists


# Figure 3 B and C, in points on a 312 × 132 canvas whose y runs from 18 to 150.
# The rate table and the cell key share the foot of the row.
PANEL_FOOT_Y = 143
PANEL_FRAMES = {"lefts": (7, 85), "top": 54, "frame": 62}
PANEL_ACTIONS = {"center": (195, 71), "scale": 1.15, "adhesion_x": 271, "adhesion_ys": (59, 103)}
PANEL_RATES_XY = (177, PANEL_FOOT_Y - 16)


def save_behavior_actions_panel(config, rates, rate_scale, *, parts_dir=None):
    """Compose the task sketch and the cell configuration side by side at print scale."""
    width, top, bottom = 312, 18, 150
    height = bottom - top
    # The placed PDF measures 311.94 × 131.94 pt (400-dpi canvas rounding).
    # Use its physical page size for the separately exported manuscript layers.
    page_width, page_height = (311.94, 131.94) if parts_dir else (width, height)
    fig = plt.figure(figsize=(page_width / 72, page_height / 72))

    def canvas():
        ax = fig.add_axes((0, 0, 1, 1))
        d.canvas(ax, width, height)
        ax.set_ylim(bottom, top)
        return ax

    behavior = canvas()
    protrusion_target(behavior, config, score_name="Reward", **PANEL_FRAMES)
    for patch in behavior.patches:
        if isinstance(patch, Rectangle):
            patch.set_fill(False)
    lefts, frame = PANEL_FRAMES["lefts"], PANEL_FRAMES["frame"]
    for left, name in zip(lefts, "AB", strict=True):
        x = left + frame / 2 - 14
        d.cell(behavior, (x, PANEL_FOOT_Y), radius=2.7, fill=d.CELL_FILLS[name])
        d.label(behavior, (x + 6, PANEL_FOOT_Y), f"Cell type {name}", align="left")
    d.label(behavior, ((lefts[0] + lefts[1] + frame) / 2, PROTRUSION_TITLE_BASELINE),
            "Protuberance formation task", valign="baseline")

    actions = canvas()
    protrusion_actions(actions, config, **PANEL_ACTIONS)
    d.field_rates(actions, PANEL_RATES_XY, rates, rate_arrow=protrusion_rate_arrow, signal_styles=PROTRUSION_SIGNALS, **rate_scale)
    bounds = d.content_bounds(actions)
    d.label(actions, ((bounds.xmin + bounds.xmax) / 2, PROTRUSION_TITLE_BASELINE),
            "Task configuration", valign="baseline")
    if parts_dir:
        # Each PDF gets only its own artists.
        for name, active in [("B", behavior), ("C", actions)]:
            for layer in (behavior, actions):
                layer.set_visible(layer is active)
            with plotting.temporary_style(**{"savefig.bbox": None}):
                plotting.save_figure(fig, parts_dir / name, formats=("pdf",), close=False)
        plt.close(fig)
        return
    plotting.save_figure(fig, HERE / "protrusion_configuration_behavior_actions",
                         formats=("pdf", "png", "svg"), transparent=True)


def save_protrusion_columns(fig, columns):
    """Export the drawings at print scale with aligned behavior and actions titles."""
    fig.draw_without_rendering()
    behavior, actions, _ = columns
    frames = [patch for patch in behavior.patches if isinstance(patch, Rectangle)]
    for frame in frames:
        frame.set_fill(False)
    panel_artists = protrusion_behavior_annotations(behavior)
    action_bounds = d.content_bounds(actions)
    action_center = (action_bounds.xmin + action_bounds.xmax) / 2
    panel_artists.append(d.label(actions, (action_center, PROTRUSION_TITLE_BASELINE),
                                 "Task configuration", valign="baseline", weight="normal"))
    for name, ax in zip(("behavior", "actions", "details"), columns):
        for column in columns:
            column.set_visible(column is ax)
        to_inches = ax.transData + fig.dpi_scale_trans.inverted()
        bounds = d.content_bounds(ax).transformed(to_inches)
        # The canvas y-axis points downward. Order the crop edges in page coordinates.
        crop = Bbox.from_extents(bounds.xmin, bounds.ymin, bounds.xmax, bounds.ymax).padded(3 / 72)
        if ax is behavior:
            behavior_crop = crop
        elif ax is actions:
            crop = Bbox.from_extents(crop.xmin, crop.ymin, crop.xmax, behavior_crop.ymax)
        for fmt in ("pdf", "png"):
            fig.savefig(HERE / f"protrusion_configuration_{name}.{fmt}",
                        bbox_inches=crop, dpi=plotting.DEFAULT_DPI,
                        transparent=True)
    for artist in panel_artists:
        artist.remove()
    for frame in frames:
        frame.set_fill(True)
    for column in columns:
        column.set_visible(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protrusion", action="store_true", help="Export the two-signal mechanism checkpoint's configuration")
    parser.add_argument("--manuscript-parts", type=Path, help="Write the Figure 3 B and C drawings here")
    args = parser.parse_args()
    if args.manuscript_parts and not args.protrusion:
        parser.error("--manuscript-parts requires --protrusion")
    d.apply_style()
    if args.protrusion:
        selection = HERE.parents[1] / "protuberance_formation/movies/two-signal/best-rollouts/secad-move-train2.json"
        source = Path(json.loads(selection.read_text())["artifact"]) / "configs/experiment.json"
        configs = {"protrusion": json.loads(source.read_text())}
        panels = [(None, "protrusion", protrusion_target, protrusion, BEHAVIOR_WIDTH / 2)]
        filename = "protrusion_configuration"
    else:
        configs = example_configs()
        panels = [("Ratio control", "ratio", ratio_target, ratio_control, 85),
                  ("Cued aggregation", "001", aggregation_target, cued_aggregation, 87),
                  ("Partner sorting", "003", sorting_target, partner_sorting, BEHAVIOR_WIDTH / 2)]
        filename = "task_configurations"
    rates = {key: released_field_rates(config) for key, config in configs.items()}
    max_diffusion = max(value for fields in rates.values() for _, value, _ in fields)
    max_decay = max(value for fields in rates.values() for _, _, value in fields)
    if args.manuscript_parts:
        save_behavior_actions_panel(configs["protrusion"], rates["protrusion"],
                                    {"max_diffusion": max_diffusion, "max_decay": max_decay},
                                    parts_dir=args.manuscript_parts)
        return
    width = MAX_WIDTH_PT
    fig = plt.figure(figsize=(width/72, HEIGHT*len(panels)/72))
    for i, (title, key, draw_target, draw_config, behavior_center) in enumerate(panels):
        y = 1 - (i+1)/len(panels)
        left = fig.add_axes([0, y, BEHAVIOR_WIDTH/width, 1/len(panels)])
        d.canvas(left, BEHAVIOR_WIDTH, HEIGHT)
        if title:
            d.label(left, (5, 9), chr(ord("A")+i), size=11, weight="bold", align="left")
            d.label(left, (19, 9), title, size=9, weight="bold", align="left")
        draw_target(left, configs[key])
        if args.protrusion:
            d.label(left, (behavior_center, PROTRUSION_TITLE_BASELINE), "Protuberance formation task",
                    valign="baseline", weight="normal")
        else:
            d.label(left, (behavior_center, BEHAVIOR_TITLE_Y), "Intended behavior",
                    weight="bold")
        middle = fig.add_axes([BEHAVIOR_WIDTH/width, y, ACTION_WIDTH/width, 1/len(panels)])
        right = fig.add_axes([(BEHAVIOR_WIDTH+ACTION_WIDTH)/width, y, DETAIL_WIDTH/width, 1/len(panels)])
        d.canvas(middle, ACTION_WIDTH, HEIGHT)
        d.canvas(right, DETAIL_WIDTH, HEIGHT)
        draw_config(middle, right, configs[key])
        rate_scale = dict(max_diffusion=max_diffusion, max_decay=max_decay)
        if args.protrusion:
            d.field_rates(middle, PROTRUSION_RATES_XY, rates[key], rate_arrow=protrusion_rate_arrow, signal_styles=PROTRUSION_SIGNALS, **rate_scale)
        else:
            d.field_rates(middle, (13, RATE_TABLE_Y), rates[key], **rate_scale)
        fig.draw_without_rendering()
        d.balance_column_gaps(left, middle, right)
        if args.protrusion:
            save_behavior_actions_panel(configs[key], rates[key], rate_scale)
            save_protrusion_columns(fig, (left, middle, right))
            protrusion_cell_key(left)
        if i < len(panels)-1:
            left.plot([5, width-5], [HEIGHT-1, HEIGHT-1], lw=.45,
                      color="#abb5b8", clip_on=False)
    plotting.save_figure(fig, HERE/filename, formats=("svg", "pdf", "png"),
                         transparent=False)


if __name__ == "__main__":
    main()
