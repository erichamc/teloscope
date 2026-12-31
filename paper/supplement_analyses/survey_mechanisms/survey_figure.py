# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose one full-page figure: rollout triptychs (A) above the cell rule for each task (B).

Both panels use one arrangement of four columns and five rows, so each cell rule sits in the same position as
its rollout. The eighteen tasks of atlas.ENDPOINTS fill the first three rows and the first three columns of the
last two, which keeps every family together. The open right-hand column of the last two rows holds a key: in
panel A the task families and what a rollout frame shows, in panel B the symbols of the cell-rule drawings.
Panel B keeps the cell-rule drawings of mechanism_grid.py at their print size.

The frames keep the renderer's colors, and the panel A key shows those colors: the glow of ligands A to D is
red, blue, green and amber, and cells are colored by type within a task. The renderer colors a field by its
position among a task's fields, so in the three tasks whose first field is external (cued aggregation, spot
spacing, signal relay) ligand A would glow blue, not red. Those three tasks are rendered with the colors of the
other fifteen, and their external field in purple, so that one key holds for every task.
"""
import argparse
import os
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from biomarl.viz import plotting, renderer, task_diagram as diagram
from atlas import ENDPOINTS, FIGURE_ROWS
import mechanism_grid as mg

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parents[2]
sys.path.insert(0, str(CATALOG/"paper/supplement_analyses/survey_task_grid"))
import generate as grid  # noqa: E402
import generate_time_layouts as layouts  # noqa: E402

OUTPUT = HERE/"survey_rollouts_and_mechanisms"
WIDTH, MARGIN = layouts.WIDTH, layouts.MARGIN
MANUSCRIPT_WIDTH = 540
COL_GAP, ROW_GAP, FRAME_GAP = 5, 2, .85
BLOCK = (WIDTH - 2*MARGIN - 3*COL_GAP)/4
FRAME = (BLOCK - 2*FRAME_GAP)/3
HEAD = 12                       # panel letter
TRIM = (2.3, .8)                # unused points above and below each cell-rule drawing
ROW_A = 10 + FRAME + 7          # task title, frames, time labels
ROW_B = 10 + mg.SIDE - sum(TRIM)  # task title, cell rule
KEY = "key"                     # upper slot of the key, which also covers the slot below it
_KEY_SLOT = next((r, c) for r, row in enumerate(FIGURE_ROWS) for c, task in enumerate(row) if task is None)
ROWS = tuple(tuple(KEY if (r, c) == _KEY_SLOT else task for c, task in enumerate(row)) for r, row in enumerate(FIGURE_ROWS))
TASKS = [task for row in ROWS for task in row if task not in (KEY, None)]
KEY_A = 2*ROW_A + ROW_GAP - 4   # height of each key, which starts 2 points below the top of its upper slot
KEY_B = 2*ROW_B + ROW_GAP - 2
INK = mg.INK
LIGAND_RGB = dict(zip("ABCD", renderer.DEFAULT_FIELD_COLORS))  # glow of secA to secD where no external field comes first
CUE_RGB = renderer.DEFAULT_FIELD_COLORS[4]                     # glow of an external field
CELL_RGB = renderer.DEFAULT_AGENT_COLORS[:5]
BODY = .75                                             # --body-alpha of the task-grid render settings
SHOWN = BODY/renderer.AgentLayerConfig.body_alpha      # the renderer scales event opacities by this ratio
GROUND = np.mean([renderer.StyleConfig.background_color_top, renderer.StyleConfig.background_color_bottom], axis=0)/255
TEXT = 6                        # task titles, time labels and both keys
RULE_TEXT = 6                   # labels and captions of the cell-rule drawings


def rollouts():
    """Frames, task labels, families and times of the tasks in the figure."""
    source = layouts.progression_source(grid.read_json(layouts.SOURCE))
    source = dict(source, panels=[p for p in source["panels"] if not p.get("placeholder") and p["survey"] in ENDPOINTS])
    selection = grid.read_json(layouts.HERE/"progression_frames.json")
    uniform_field_colors(source, selection)
    frames = layouts.load_frames(source, selection)
    labels, times = {}, {}
    for panel in source["panels"]:
        task = panel["survey"]
        labels[task] = selection[task].get("label", panel["label"])
        time = grid.read_json(grid.store.run_folder(panel["selection"]["local_artifact"])/"configs/experiment.json")["time"]
        hours = time["step_duration"]*{"hour": 1, "minute": 1/60, "second": 1/3600, "day": 24}[time["step_unit"]]
        times[task] = [index*hours for index in selection[task]["frames"]]
    families = [dict(c, members=[m for m in c["members"] if m in frames]) for c in source["settings"]["categories"]]
    families.sort(key=lambda c: TASKS.index(c["members"][0]))   # the key lists families in reading order of the grid
    return frames, labels, times, families


def uniform_field_colors(source, selection):
    """Give each secreted ligand the same glow color in every task, and external fields the cue color."""
    settings = source["settings"]
    for panel in source["panels"]:
        task = panel["survey"]
        rollout = grid.store.rollout(panel.get("rollout_cache", layouts.HERE/"cache/rollouts")/Path(panel["frame_provenance"]["rollout"]).name)
        names = grid.read_json(rollout.with_suffix(".json"))["spec"]["field_names"]
        render = grid.merge(settings["render"], settings["tasks"][task].get("render", {}))
        extra = selection[task].get("extra_render_args", [])
        shown = grid.render_config(dict(render, extra_args=render.get("extra_args", []) + extra)).fields.channels or names
        native = [renderer.DEFAULT_FIELD_COLORS[names.index(name)] for name in shown]
        wanted = [LIGAND_RGB[name[3]] if name in ("secA", "secB", "secC", "secD") else CUE_RGB for name in shown]
        if native != wanted:
            assert sum(name[:3] != "sec" for name in shown) == 1, (task, shown)
            selection[task] = dict(selection[task], extra_render_args=extra + [
                "--field-colors", ",".join("%02x%02x%02x" % color for color in wanted)])


# Rendered marks of the rollout frames, redrawn for the key ------------------------------------

def _tile(ax, x, y, width, height, pixels):
    """A rectangle of rendered pixels centered at (x, y)."""
    ax.imshow(pixels, extent=(x - width/2, x + width/2, y + height/2, y - height/2), interpolation="lanczos",
              aspect="auto", zorder=2)


def glow(ax, x, y, rgb, side=8.5):
    """A secreted field as the renderer draws it: its color added to the dark ground."""
    v, u = np.mgrid[-1:1:96j, -1:1:96j]
    level = np.exp(-(u**2 + v**2)/.4)**.8
    _tile(ax, x, y, side, side, np.clip(GROUND + .95*level[..., None]*np.array(rgb)/255, 0, 1))


def cells(ax, x, y, bodies, width=8.5, side=8.5):
    """Cells as the renderer draws them: a translucent body with a darker nucleus, on the dark ground.

    bodies holds (offset, rgb, opacity, radius, nucleus), with offset and radius in half tile heights.
    """
    v, u = np.mgrid[-1:1:96j, -width/side:width/side:round(96*width/side)*1j]
    pixels = np.broadcast_to(GROUND, u.shape + (3,)).copy()
    for offset, rgb, opacity, radius, nucleus in bodies:
        r = np.hypot(u - offset, v)
        color = np.array(rgb)/255
        marks = [(radius, color)] + [(radius*renderer.NUCLEUS_RADIUS_FRAC, color*renderer.NUCLEUS_COLOR_SCALE)]*nucleus
        for reach, tone in marks:
            cover = opacity*np.clip((reach - r)*24 + .5, 0, 1)[..., None]
            pixels = pixels*(1 - cover) + cover*tone
    _tile(ax, x, y, width, side, pixels)


def render_key(ax, families):
    """Panel A key: task families, then what the cells and the glow of a rollout frame are."""
    width = ax.get_xlim()[1]
    for k, group in enumerate(families):
        y = 4.5 + 7.4*k
        ax.add_patch(Rectangle((2, y - .8), 9, 1.6, color=group["color"], lw=0))
        mg.words(ax, 15, y, group["name"], size=TEXT, align="left")
    mg.words(ax, 2, 53, "Cell types, colored within each task", size=TEXT, align="left")
    for k, rgb in enumerate(CELL_RGB):
        cells(ax, 6.25 + 10*k, 62, [(0, rgb, BODY, .68, True)])
    # A newborn cell is drawn more opaque for three frames. The disc a dead cell leaves for two frames is
    # not in the key, because none is visible in the chosen frames.
    newborn = (1.0*SHOWN, .6, True)
    cells(ax, 8.5, 73, [(-.56, CELL_RGB[0], *newborn), (.56, CELL_RGB[0], *newborn)], width=13)
    mg.words(ax, 17.5, 73, "Cell division", size=TEXT, align="left")
    mg.words(ax, 2, 85, "Secreted ligand fields", size=TEXT, align="left")
    for k, (name, rgb) in enumerate(LIGAND_RGB.items()):
        glow(ax, 6.25 + 17.5*k, 94, rgb)
        mg.words(ax, 12.3 + 17.5*k, 94, name, size=TEXT, align="left")
    glow(ax, 76.25, 94, CUE_RGB)
    mg.words(ax, 82.3, 94, "External cue", size=TEXT, align="left")
    mg.words(ax, 2, 106.5, "Ligand level", size=TEXT, align="left")
    mg.words(ax, 51.5, 106.5, "Low", size=TEXT, align="right")
    ramp = np.linspace(0, 1, 96)[None, :, None]**.8
    ax.imshow(np.clip(GROUND + ramp*(1 - GROUND), 0, 1), extent=(54, 86, 108.4, 104.6), aspect="auto", zorder=2)
    mg.words(ax, 88.5, 106.5, "High", size=TEXT, align="left")
    ax.set(xlim=(0, width), ylim=(KEY_A, 0))


def symbol_key(ax):
    """Panel B key: the symbols of the cell-rule drawings."""
    size, x = TEXT, 58
    rows = iter(6 + 9.9*i for i in range(12))

    def name(y, value):
        mg.words(ax, x, y, value, size=size, align="left")

    y = next(rows)
    for i, ligand in enumerate("ABCD"):
        mg.token(ax, 5 + 13*i, y, ligand, 3.6); mg.words(ax, 8.5 + 13*i, y, ligand, size=size, align="left")
    name(y, "Secreted ligands")
    y = next(rows)
    for i, kind in enumerate("ABC"):
        mg.cell(ax, 7 + 8.5*i, y, 3.4, kind)
    name(y, "Cell types")
    y = next(rows); mg.cell(ax, 7, y, 3.4, "S"); name(y, "Stem cell")
    y = next(rows); mg.cell(ax, 7, y, 3.4, "A"); mg.stalk(ax, 7, y, 3.4, 0); name(y, "Surface ligand (contact)")
    y = next(rows) + .6
    mg.halo(ax, 11, y, 6.5, "A"); mg.cloud(ax, 11, y, "A", label=None); name(y, "Ligand field and reach")
    y = next(rows) + 1.2
    xs = np.linspace(4, 26, 40)
    mg.line(ax, [4, 26], [y + 2.6, y + 2.6]); mg.curve(ax, xs, y + 2.6 - 5.4*np.exp(-((xs - 15)/4.6)**2), "D")
    name(y, "Ligand level in tissue")
    y = next(rows) + 1.2; mg.arrow(ax, (4, y), (26, y), mg.COLOR["D"]); name(y, "Signal activates")
    y = next(rows) + 1.2; mg.bar(ax, (4, y), (26, y), mg.COLOR["D"]); name(y, "Signal inhibits")
    y = next(rows) + 1.2; mg.arrow(ax, (4, y), (26, y)); mg.verb(ax, 31, y, "Verb", size=size, align="left"); name(y, "Cell action")
    y = next(rows) + 1.2; mg.arrow(ax, (4, y), (26, y), dashed=True, lw=.6); name(y, "Tissue motion")
    y = next(rows) + 1.2; mg.daughters(ax, 8, y, "A"); mg.loss(ax, 21, y); name(y, "Division, death")
    mg.words(ax, 2, next(rows) + 1.6, "Ligand letters are task-specific", size=size, align="left", color=mg.MUTED)


def draw(data, output, panel=None, page_width=WIDTH):
    """Draw the figure, or one unlettered panel. A wider page centers the artwork on it."""
    page, shift = page_width, (page_width - WIDTH)/2
    frames, labels, times, families = data
    family = {task: c for c in families for task in c["members"]}
    assert set(frames) == set(TASKS) == set(ENDPOINTS) <= set(mg.SCENES) and len(TASKS) == len(ENDPOINTS)
    top_a = MARGIN
    top_b = top_a + HEAD + len(ROWS)*ROW_A + (len(ROWS) - 1)*ROW_GAP + 6
    height = top_b + HEAD + len(ROWS)*ROW_B + (len(ROWS) - 1)*ROW_GAP + MARGIN
    if panel == "A":
        height = top_b
    elif panel == "B":
        height -= top_b
        top_b = 0
    diagram.apply_style()
    mpl.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None})
    fig = plt.figure(figsize=(page/72, height/72), facecolor="white")

    def text(x, y, value, size, **kwargs):
        return fig.text((x + shift)/page, 1 - y/height, value, va="center", fontsize=size, linespacing=1.02,
                        color=kwargs.pop("color", INK), **kwargs)

    def slot_title(x, y, task):
        fig.add_artist(Rectangle(((x + shift)/page, 1 - (y + 9)/height), BLOCK/page, 1.6/height,
                                 transform=fig.transFigure, color=family[task]["color"], linewidth=0))
        text(x + BLOCK/2, y + 3.6, labels[task], TEXT, ha="center")

    if panel is None:
        for top, letter in ((top_a, "A"), (top_b, "B")):
            text(MARGIN, top + 5, letter, 12, weight="bold", color="black")

    for r, row in enumerate(ROWS):
        for c, task in enumerate(row):
            x = MARGIN + c*(BLOCK + COL_GAP)
            ya = top_a + HEAD + r*(ROW_A + ROW_GAP)
            yb = top_b + HEAD + r*(ROW_B + ROW_GAP)
            if panel != "B":
                if task == KEY:
                    ax = mg.canvas(fig, x + shift, ya + 2, BLOCK, height=KEY_A, background=None)
                    render_key(ax, families)
                    ax.set_gid("key-rollouts")
                elif task:
                    slot_title(x, ya, task)
                    for i, (image, time) in enumerate(zip(frames[task], times[task], strict=True)):
                        left = x + i*(FRAME + FRAME_GAP)
                        ax = fig.add_axes([(left + shift)/page, 1 - (ya + 10 + FRAME)/height, FRAME/page, FRAME/height])
                        ax.imshow(image, interpolation="lanczos", aspect="equal")
                        ax.set_axis_off()
                        text(left + FRAME/2, ya + 10 + FRAME + 3.7, f"t = {time:g}", TEXT, ha="center")
            if panel != "A":
                if task == KEY:
                    ax = mg.canvas(fig, x + shift, yb + 2, BLOCK, height=KEY_B, background=None)
                    symbol_key(ax)
                    ax.set_gid("key-symbols")
                elif task:
                    slot_title(x, yb, task)
                    ax = mg.canvas(fig, x + shift, yb + 10, BLOCK, content=mg.RULE, trim=TRIM, background=mg.PANEL)
                    ax.text_size = ax.caption_size = RULE_TEXT
                    mg.SCENES[task][0](ax)
                    ax.set_gid(f"task-{task}-rule")

    mg.check_text(fig)
    formats = {"A": ("pdf",), "B": ("pdf", "svg"), None: ("pdf", "svg", "png")}
    plotting.save_figure(fig, output, formats=formats[panel], dpi=400, transparent=False)
    print(f"{page/72:.2f} x {height/72:.2f} in ({page/72*25.4:.0f} x {height/72*25.4:.0f} mm)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript-dir", type=Path, help="Write Figure 4 and its unlettered panels here")
    directory = parser.parse_args().manuscript_dir
    data = rollouts()
    if directory:
        for letter in "AB":
            draw(data, directory / "panels" / f"figure4_{letter}", letter)
    # The manuscript page has the width of Figures 1 to 3, with the grid centered on it.
    if directory:
        draw(data, directory / "figure4", page_width=MANUSCRIPT_WIDTH)
    else:
        draw(data, OUTPUT)


if __name__ == "__main__":
    main()
