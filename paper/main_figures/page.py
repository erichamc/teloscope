# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Page helpers shared by the main figures.

A page is drawn on one canvas whose coordinates run from the upper left (y down). Positions come
from each figure's layout table, never from a drawing function.

The main figures are laid out in design units, in which type is 6 units tall, and printed at
ZOOM = 7/6, so that all type is 7 pt and the page is 540 pt wide. Positions, drawn shapes and data
axes grow with the zoom. Strokes, tick marks and markers keep their sizes in printer's points.
Supplementary pages print at a zoom of 1, where a unit is a point.
"""
import importlib.util
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.transforms import Bbox

from biomarl.viz import plotting, task_diagram

MAIN = Path(__file__).resolve().parent
PAPER = MAIN.parent
PROJECT = PAPER.parent
SUPPLEMENT = PAPER / "supplement_analyses"
sys.path.append(str(PROJECT))  # For imports from `paper`.

# Left ink edge of each Helvetica Bold capital, in 1/2048 em.
BEARING = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    52, 161, 92, 156, 165, 156, 85, 154, 132, 45, 161, 156, 151,
    151, 101, 163, 101, 163, 85, 33, 156, 47, 30, 33, 35, 52)))
LETTER = 12          # Panel letters, in printer's points at every zoom.
ZOOM = 1.            # Printed size of one design unit, in points. setup() sets it.
STROKE, TICK, TICK_PAD = plotting.SPINE_WIDTH, plotting.TICK_LENGTH, 2
MAX_PAGE = (540, 648)  # Printer's points.
GREY = "#626363"  # Group titles on the letter line.
BAND = "#efefef"
LEADING = 7.2
RUNS = []  # The words of each line set from colored runs, whose neighboring boxes may touch.
SUBSCRIPTS = []  # Texts that hang below a line as its subscripts. The line, not they, sets a foot.


def setup(zoom=1.):
    """Helvetica, editable text, the axis strokes of Figures 1-3, and the zoom of this page."""
    global ZOOM
    ZOOM = zoom
    task_diagram.apply_style()
    mpl.rcParams.update({"axes.grid": False, "savefig.bbox": None, "axes.linewidth": STROKE,
                         "xtick.major.width": STROKE, "ytick.major.width": STROKE,
                         "xtick.major.pad": TICK_PAD, "ytick.major.pad": TICK_PAD})


def load(name, path):
    """Import a module of another figure by file, under a name that cannot collide."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def canvas(bounds, bands=()):
    left, top, right, bottom = bounds
    fig = plt.figure(figsize=((right - left) * ZOOM / 72, (bottom - top) * ZOOM / 72))
    art = fig.add_axes([0, 0, 1, 1], zorder=2, gid="art")
    art.set(xlim=(left, right), ylim=(bottom, top), autoscale_on=False)
    art.set_axis_off()
    for x0, y0, x1, y1 in bands:
        art.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=BAND, ec="none", zorder=-1))
    return fig, art


def inset(art, rect):
    """Data axes at a (left, top, width, height) rectangle in page points."""
    left, top, width, height = rect
    x0, x1 = art.get_xlim()
    y1, y0 = art.get_ylim()
    ax = art.figure.add_axes([(left - x0) / (x1 - x0), (y1 - top - height) / (y1 - y0),
                              width / (x1 - x0), height / (y1 - y0)], zorder=3)
    ax.patch.set_visible(False)
    return ax


def moved(art, source, target, scale=1.):
    """Art axes for a drawing written in another artboard's coordinates.

    A point at `source` (x, y) of that artboard lands on `target` of this page. `scale` spreads
    positions about that point; type and strokes keep their sizes in points.
    """
    x0, x1 = art.get_xlim()
    y1, y0 = art.get_ylim()
    ax = art.figure.add_axes([0, 0, 1, 1], zorder=art.get_zorder() + 1, gid="art")
    sx, sy = source
    tx, ty = target
    ax.set(xlim=(sx + (x0 - tx) / scale, sx + (x1 - tx) / scale),
           ylim=(sy + (y1 - ty) / scale, sy + (y0 - ty) / scale), autoscale_on=False)
    ax.set_axis_off()
    ax.patch.set_visible(False)
    return ax


def overlay(art):
    """Art axes above the data axes, for marks drawn over a map."""
    return moved(art, (0, 0), (0, 0))


def native(art, rect, size):
    """Axes at a page rectangle carrying a drawing's own coordinates (0..width, 0..height, y down)."""
    ax = inset(art, rect)
    ax.set(xlim=(0, size[0]), ylim=(size[1], 0), autoscale_on=False, gid="art")
    ax.set_axis_off()
    return ax


def text(ax, x, y, value, *, color="black", size=6, align="left", spacing=LEADING, **kwargs):
    """Lines of text on their typesetting baselines."""
    for i, line in enumerate(value.split("\n")):
        task_diagram.label(ax, (x, y + i * spacing), line, align=align, valign="baseline",
                           size=size, color=color, clip_on=False, zorder=10, **kwargs)


def width(ax, value, size=6, **font):
    """Advance width of a run of text in points, spaces included."""
    fig = ax.figure
    probe = fig.text(0, 0, value, fontsize=size, **font)
    renderer = fig.canvas.get_renderer()
    w, _, _ = renderer.get_text_width_height_descent(value, probe.get_fontproperties(), ismath=False)
    probe.remove()
    return w * 72 / fig.dpi


def runs(ax, x, y, parts, *, align="left", size=6):
    """One line set from (words, color) runs, so that words naming a series take its color."""
    widths = [width(ax, words, size) for words, _ in parts]
    RUNS.append({words for words, _ in parts})
    start = x - {"left": 0, "center": sum(widths) / 2, "right": sum(widths)}[align]
    for (words, color), w in zip(parts, widths):
        text(ax, start, y, words, color=color, size=size)
        start += w


def heading(art, rect, lines, baseline):
    """Heading centered over an axes rectangle. Each line is a string or a list of (words, color)."""
    center = rect[0] + rect[2] / 2
    for i, line in enumerate(lines):
        parts = [(line, "black")] if isinstance(line, str) else line
        runs(art, center, baseline + i * LEADING, parts, align="center")


def data_axes(art, rect, foot, xlabel, ylabel=None):
    """Styled axes whose x label sits on the row's foot baseline."""
    ax = inset(art, rect)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    finish(art, ax, rect, foot)
    return ax


def finish(art, ax, rect, foot):
    """Apply the house axis style after plotting and seat the x label on the foot baseline."""
    plotting.conform_style(ax, font_size=6 * ZOOM, major_tick_length=TICK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.patch.set_visible(False)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_size(6 * ZOOM)
    ax.xaxis.label.set_verticalalignment("baseline")
    ax.xaxis.set_label_coords(rect[0] + rect[2] / 2, foot, transform=art.transData)


def to_page(rect, limits, value, axis="y"):
    """Page coordinate of a data value on an axes rectangle with linear limits."""
    left, top, w, h = rect
    lo, hi = limits
    fraction = (value - lo) / (hi - lo)
    return left + fraction * w if axis == "x" else top + h - fraction * h


def step(art, x, y, number, *, color=GREY, radius=4.1):
    """Circled numeral marking an ordered step. x, y is the circle's center."""
    art.add_patch(Circle((x, y), radius, fc="white", ec=color, lw=.6, zorder=9))
    task_diagram.label(art, (x, y + 2.15), str(number), size=6, color=color, align="center",
                       valign="baseline", zorder=10)


def enlarge(fig):
    """Print the design at the zoom: every text drawn in design units takes its printed size.

    Call once, when the page is drawn. Tick and axis labels are sized by finish().
    """
    for ax in fig.axes:
        for item in ax.texts:
            item.set_fontsize(item.get_fontsize() * ZOOM)


def cap():
    """Capital height of a panel letter, in design units."""
    return LETTER / ZOOM * 1474 / 2048


def letter_panels(art, rows):
    """Letters by their left ink edge. Call before enlarge(), which brings them to 12 pt."""
    size = LETTER / ZOOM
    for row, baseline, lefts in rows:
        for letter, x in zip(row, lefts, strict=True):
            art.text(x - size * BEARING[letter] / 2048, baseline, letter, fontsize=size, gid="letter",
                     fontweight="bold", color="black", ha="left", va="baseline", zorder=10)


def layout_problems(page, panels, axes, rows):
    """Panels that leave the page or overlap, letters on a panel, axes outside their panel."""
    boxes = dict(panels)
    for row, baseline, lefts in rows:
        for letter, x in zip(row, lefts, strict=True):
            boxes[f"letter {letter}"] = (x, baseline - cap(), x + .75 * LETTER / ZOOM, baseline)
    problems = []
    if (page[2] - page[0]) * ZOOM > MAX_PAGE[0] + .01 or (page[3] - page[1]) * ZOOM > MAX_PAGE[1]:
        problems.append(f"the page exceeds {MAX_PAGE[0]} x {MAX_PAGE[1]} pt")
    names = list(boxes)
    for i, name in enumerate(names):
        left, top, right, bottom = boxes[name]
        if left < page[0] or top < page[1] or right > page[2] or bottom > page[3]:
            problems.append(f"{name} leaves the page")
        for other in names[i + 1:]:
            o = boxes[other]
            if min(right, o[2]) - max(left, o[0]) > .01 and min(bottom, o[3]) - max(top, o[1]) > .01:
                problems.append(f"{name} overlaps {other}")
    for name, rect in axes.items():
        left, top, w, h = rect
        p = panels[name[0]]
        if left < p[0] or top < p[1] or left + w > p[2] or top + h > p[3]:
            problems.append(f"axes {name} leave their panel")
    return problems


def panel_ink(fig, art, panels, rows):
    """Left and right ink edges of each panel: its text, its data axes and its drawn marks.

    A mark belongs to the panel it is centered on. Between two panels of a row, the middle of the
    space between them divides their marks.
    """
    fig.canvas.draw()
    to_art = art.transData.inverted()
    cells = {}
    for row, _, _ in rows:
        middles = [(panels[a][2] + panels[b][0]) / 2 for a, b in zip(row, row[1:])]
        for name, left, right in zip(row, [art.get_xlim()[0], *middles], [*middles, art.get_xlim()[1]]):
            cells[name] = (left, panels[name][1], right, panels[name][3])
    boxes = []
    for ax in fig.axes:
        marks = [item for item in ax.texts if item.get_gid() != "letter" and item.get_text().strip()]
        if ax.axison:
            boxes.append(ax.get_window_extent())
            marks += [label for label in (ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(),
                                          *ax.get_yticklabels()) if label.get_text().strip()]
        else:
            marks += [*ax.patches, *ax.lines, *ax.images]
        for item in marks:
            if item.get_visible():
                box = item.get_window_extent()
                # A mark that its axes cut off counts only as far as it is drawn.
                boxes.append((Bbox.intersection(box, ax.bbox) or box) if item.get_clip_on() and item in ax.patches else box)
    ink = {}
    for box in boxes:
        box = box.transformed(to_art)
        x0, x1 = sorted((box.x0, box.x1))
        x, y = (x0 + x1) / 2, (box.y0 + box.y1) / 2
        if not (x1 - x0 > 0 and abs(box.y1 - box.y0) >= 0):  # An empty or undefined extent.
            continue
        for name, (left, top, right, low) in cells.items():
            if left <= x < right and top <= y <= low:
                ink[name] = (min(ink.get(name, (x0, x1))[0], x0), max(ink.get(name, (x0, x1))[1], x1))
    return ink


def ink_problems(fig, art, panels, rows, slack=.3):
    """Panels whose ink leaves them sideways. A panel starts a gutter right of its letter, so this
    keeps the column under every letter clear."""
    problems = []
    for name, (left, right) in sorted(panel_ink(fig, art, panels, rows).items()):
        if left < panels[name][0] - slack or right > panels[name][2] + slack:
            problems.append(f"ink of {name} runs from {left:.1f} to {right:.1f}, and its panel from "
                            f"{panels[name][0]:.1f} to {panels[name][2]:.1f}")
    return problems


def alignment_problems(fig, art, panels, axes, rows, exempt="", own_foot=""):
    """Rows whose x axes, or whose lowest lines of text, sit at different heights.

    A panel in `exempt` is left out. One in `own_foot` keeps its x axis in the row and ends its text
    where its drawing does.
    """
    fig.canvas.draw()
    to_art = art.transData.inverted()
    texts = []
    for ax in fig.axes:
        texts += list(ax.texts)
        if ax.axison:
            texts += [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    lowest = {}
    for item in texts:
        if not (item.get_visible() and item.get_text().strip()) or any(item is sub for sub in SUBSCRIPTS):
            continue
        box = item.get_window_extent().transformed(to_art)
        x, y, bottom = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2, max(box.y0, box.y1)
        for name, (left, top, right, low) in panels.items():
            if left <= x <= right and top <= y <= low:
                lowest[name] = max(lowest.get(name, top), bottom)
    problems = []
    for row, _, _ in rows:
        members = [name for name in row if name not in exempt]
        floors = {name: round(rect[1] + rect[3], 2) for name, rect in axes.items() if name[0] in members}
        if floors and max(floors.values()) - min(floors.values()) > .01:
            problems.append(f"x axes sit at different heights in row {row}: {floors}")
        feet = {name: round(float(lowest[name]), 1) for name in members if name in lowest and name not in own_foot}
        if feet and max(feet.values()) - min(feet.values()) > .75:
            problems.append(f"lowest text sits at different heights in row {row}: {feet}")
    return problems


def text_problems(fig, art, page):
    """Text that leaves the page or overlaps other text, as (words, words) pairs."""
    fig.canvas.draw()
    to_art = art.transData.inverted()
    boxes = []
    for ax in fig.axes:
        items = list(ax.texts)
        if ax.axison:
            items += [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
        for item in items:
            if item.get_visible() and item.get_text().strip():
                box = item.get_window_extent().transformed(to_art)
                boxes.append((item.get_text(), min(box.x0, box.x1), min(box.y0, box.y1),
                              max(box.x0, box.x1), max(box.y0, box.y1)))
    problems = []
    for i, (words, x0, y0, x1, y1) in enumerate(boxes):
        if x0 < page[0] - .01 or y0 < page[1] - .01 or x1 > page[2] + .01 or y1 > page[3] + .01:
            problems.append(f"'{words}' leaves the page")
        for other, ox0, oy0, ox1, oy1 in boxes[i + 1:]:
            # Descender and ascender space of neighboring baselines may touch; ink may not.
            if min(x1, ox1) - max(x0, ox0) > .3 and min(y1, oy1) - max(y0, oy0) > 1.6:
                problems.append(f"'{words}' overlaps '{other}'")
    return problems


def drawing_problems(fig, allow=()):
    """The clearance rules of the mechanism drawings, applied to the drawn (not the plotted) marks.

    `allow` lists sets of labels whose boxes may meet, each with a reason where it is passed.
    """
    from paper.supplement_analyses.survey_mechanisms.mechanism_grid import problems
    found = []
    for problem in problems(fig):
        if problem.startswith("Overlapping labels: "):
            pair = {eval(part) for part in problem.removeprefix("Overlapping labels: ").split(" / ")}
            if any(pair <= run for run in [*RUNS, *allow]):
                continue
        elif not problem.startswith(("art:", "Label")):
            continue  # A data axes: its markers are observations, not ligand tokens.
        found.append(problem)
    return found


def save(fig, path, formats=("pdf", "png")):
    path.parent.mkdir(parents=True, exist_ok=True)
    return plotting.save_figure(fig, path, formats=formats, dpi=400, transparent=False)
