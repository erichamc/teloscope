# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Page furniture for the task pages of Fig. S_survey_mechanisms.

Each task page is an A4 sheet laid out in printer's points from its upper left corner (y down), in the
house style of Figures 1-3: 12 pt bold panel letters, 6 pt Helvetica for everything else, 0.5 pt axes,
grey bands behind families of like panels. A page argues in four rows.

    Rollouts      the neural policy and the symbolic policy from one starting world
    Mechanism     the complete cell rule, with each key interaction numbered
    Principles    the published principles related to the mechanism, one bullet each, sources in parentheses
    Evidence      one small panel per numbered interaction, measured on the neural policy
    Dynamics      what the rule implies for the tissue (reduced model), against the simulated policies

Positions come only from the layout table at the top of each task module. The row of published principles
is the exception: sheets() inserts it under the cell rule and moves the rows below it down. The legend
text of a page is not printed: page.legend() records it, and the figure build writes it to
task_legends.md.
"""
import io
from pathlib import Path
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from biomarl.viz import plotting
from atlas import ENDPOINTS, FAMILY
from common import INK, MUTED, GREY, NEURAL, SYMBOLIC, PRIOR, paired_stats, read
from comparisons import PRECEDENTS, RELATED
import filmstrips
import mechanism_grid as grid

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WIDTH, HEIGHT = 595.28, 841.89          # A4 in points
LEFT, RIGHT = 33., 562.                 # content edges: 529 pt, within the 540 pt figure width
TEXT, LETTER, STRIP = 6., 12., 7.
THEORY = "#111111"
LINE = 7.2                              # pitch of a block of 6 pt lines
BULLET = 6.                             # indent of a bulleted line of 6 pt text
BOTTOM = 822.                           # lowest ink allowed on a task page: the baseline of the page number
FLOOR = 6.                              # least white space left between rows if a sheet must be closed up
LIFTS = ()                              # (page y, points): what sheets() raises the content below y by

# One meaning per style on every page.
STYLE = {
    "neural": dict(color=NEURAL, lw=.9),
    "symbolic": dict(color=SYMBOLIC, lw=.9, ls=(0, (4, 1.6))),
    "theory": dict(color=THEORY, lw=1., ls=(0, (1, 1.4))),
    "literature": dict(color=PRIOR, lw=.8, ls=(0, (5, 2))),
}
POINTS = {
    "neural": dict(color=NEURAL, marker="o", ms=2.6, mfc=NEURAL, mew=0, ls="none"),
    "symbolic": dict(color=SYMBOLIC, marker="s", ms=2.4, mfc="white", mec=SYMBOLIC, mew=.7, ls="none"),
    "theory": dict(color=THEORY, marker="D", ms=2.3, mfc="white", mec=THEORY, mew=.7, ls="none"),
}
NAMES = {"neural": "Neural policy", "symbolic": "Symbolic policy", "theory": "Reduced model",
         "literature": "Literature design"}


def setup():
    """Type and stroke defaults for a task page. Call once before building pages."""
    plotting.apply_style(base_font_size=TEXT)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Helvetica", "mathtext.it": "Helvetica:italic",
        "mathtext.bf": "Helvetica:bold", "savefig.bbox": None, "axes.grid": False, "axes.linewidth": .5,
        "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "text.color": INK, "axes.labelcolor": INK,
        "font.size": TEXT, "axes.labelsize": TEXT, "xtick.labelsize": TEXT, "ytick.labelsize": TEXT,
        "legend.fontsize": TEXT, "svg.fonttype": "none", "pdf.fonttype": 42})


class Page:
    def __init__(self, number, case, continued=False):
        self.case, self.number = case, number
        self.lifts = ()                   # the header and the page number stay where they are
        self.fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), facecolor="white")
        self.letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        self.drawings, self.plots, self.feet = [], [], []
        self.lettered, self.sections = [], []
        name = ENDPOINTS[case][0] + (", continued" if continued else "")
        family = FAMILY[case]
        self.text(LEFT, 40, name, 18)
        self.text(RIGHT, 40, family["name"], 9, ha="right", color=family["text_color"])
        self.rect(LEFT, 48, RIGHT - LEFT, 2, family["color"])
        self.text(RIGHT, HEIGHT - 20, str(number + continued) if number else "", 7.5, ha="right", color=MUTED)
        self.lifts = () if continued else LIFTS
        self.legends = []

    # Coordinates -------------------------------------------------------------------------------
    def fx(self, x):
        return x/WIDTH

    def sy(self, y):
        """Page point y after the lifts that close up this sheet."""
        return y - sum(points for start, points in self.lifts if y > start)

    def fy(self, y):
        return 1 - self.sy(y)/HEIGHT

    def rect(self, x, y, w, h, color, zorder=-2):
        self.fig.add_artist(Rectangle((self.fx(x), self.fy(y + h)), w/WIDTH, h/HEIGHT, transform=self.fig.transFigure,
                                      facecolor=color, edgecolor="none", zorder=zorder))

    # Words -------------------------------------------------------------------------------------
    def text(self, x, y, words, size=TEXT, **kwargs):
        """Text whose first line has its baseline at page point (x, y). Lines are 1.2 x size apart."""
        kwargs.setdefault("va", "baseline")
        kwargs.setdefault("color", INK)
        if kwargs["va"] == "baseline":        # Matplotlib anchors a block at its last baseline
            y += words.count("\n")*size*LINE/TEXT
        return self.fig.text(self.fx(x), self.fy(y), words, fontsize=size, linespacing=LINE/TEXT, **kwargs)

    def letter(self, x, y):
        """The next panel letter, 12 pt bold, with its left ink edge at x and its baseline at y."""
        item = self.text(x, y, next(self.letters), LETTER, weight="bold", color="black")
        self.lettered.append((item, y))
        for top in self.sections:
            self._below(item, y, top)
        return item

    def _below(self, item, y, top):
        """Move a letter that sits on a section's heading line to just under that section's rule."""
        if top - 14 < y < top + 1:
            item.set_y(self.fy(top + 12.5))

    def _rule(self, y, x=LEFT, w=RIGHT - LEFT):
        self.fig.add_artist(Line2D([self.fx(x), self.fx(x + w)], [self.fy(y)]*2, transform=self.fig.transFigure,
                                   color=INK, lw=.5, solid_capstyle="butt"))

    def group(self, x, y, title, **kwargs):
        """A section heading on the letter line, after its panel letter, with a rule under it across the page."""
        self._rule(y + 4)
        return self.text(x, y, title, STRIP, **kwargs)

    def band(self, y, h, title=None, x=LEFT, w=RIGHT - LEFT):
        """A row of like panels that starts at y. A title heads the row: one line of text over a rule across
        the page. Panel letters placed on that line move to just under the rule."""
        if title:
            self.text(x, y - 5, title, STRIP)
            self._rule(y - 1, x, w)
            self.sections.append(y)
            for item, base in self.lettered:
                self._below(item, base, y)

    def legend(self, words, width=None):
        """Record the legend text of this sheet. It is not printed on the page."""
        self.legends.append(words)

    def note(self, x, y, words, width=None, size=TEXT, color=MUTED, **kwargs):
        """A left-aligned block of small text whose first baseline is y. Returns the baseline after it."""
        if width:
            words = "\n".join(textwrap.fill(part, int(width/(size*.47))) for part in words.split("\n"))
        self.text(x, y, words, size, color=color, va="baseline", **kwargs)
        return y + LINE*size/TEXT*(words.count("\n") + 1)

    def numeral(self, x, y, n, size=TEXT):
        """A circled interaction number centered at page point (x, y)."""
        return self.fig.text(self.fx(x), self.fy(y), str(n), fontsize=size, ha="center", va="center", color=INK,
                             bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK, lw=.5))

    # Panels ------------------------------------------------------------------------------------
    def axes(self, x, y, w, h, heading=None, numeral=None, foot=None, xlabel=None, ylabel=None):
        """Data axes whose plot area is the point rectangle (x, y, w, h).

        heading is centered over the plot, one or two lines. numeral ties the panel to an interaction in
        the drawing. foot is the page baseline of the x label, shared along a row.
        """
        ax = self.fig.add_axes([self.fx(x), self.fy(y + h), w/WIDTH, h/HEIGHT])
        ax.patch.set_alpha(0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(length=2.5, width=.5, pad=2, labelsize=TEXT, colors=INK)
        for spine in ax.spines.values():
            spine.set_linewidth(.5)
            spine.set_color(INK)
        if heading:
            lines = heading.count("\n") + 1
            base = y - 6 - LINE*(lines - 1)
            self.text(x + w/2 + (5 if numeral else 0), base, heading, ha="center")
            if numeral:
                widest = max(len(part) for part in heading.split("\n"))
                self.numeral(x + w/2 - widest*1.55 - 2, base - 2 + LINE*(lines - 1)/2, numeral)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=TEXT, labelpad=2)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=TEXT)
            if foot:
                ax.xaxis.set_label_coords(.5, (y + h - foot)/h, transform=ax.transAxes)
                ax.xaxis.label.set_va("baseline")
                self.feet.append((ax, foot))
        self.plots.append(ax)
        return ax

    def drawing(self, x, y, w, h, zoom=1.35, background=None):
        """A canvas for the mechanism drawing. Draw with mechanism_grid primitives in a w/zoom by h/zoom
        point space, then call page.enlarge(ax). Labels drawn at 5.2 pt print at 5.2 x zoom."""
        ax = grid.canvas(self.fig, x, self.sy(y), w/zoom, h/zoom, background=background, zoom=zoom)
        ax.zoom = zoom
        self.drawings.append(ax)
        return ax

    def enlarge(self, ax):
        grid.enlarge(ax, ax.zoom)
        for patch in ax.patches:      # halos carry no stroke to scale
            if patch.get_gid() == "halo":
                patch.set_linewidth(0)

    def filmstrip(self, y, frame=70., gap=2.):
        """Neural and symbolic rollouts from the first scored world at six times. Returns the bottom."""
        case = self.case
        manifest = read(filmstrips.ASSETS/"manifest.json")[case]
        path = filmstrips.ASSETS/(case + ".png")
        assert tuple(manifest["hours"]) == filmstrips.HOURS[case] and filmstrips.fingerprint(path) == manifest["sha256"]
        with Image.open(path) as image:
            tiles = np.asarray(image)
        side = tiles.shape[0]//2
        start = RIGHT - 6*frame - 5*gap
        for i, hour in enumerate(filmstrips.HOURS[case]):
            x = start + i*(frame + gap)
            self.text(x + frame/2, y + 7, f"{hour} h", ha="center")
            for j in range(2):
                ax = self.fig.add_axes([self.fx(x), self.fy(y + 10 + (j + 1)*frame + j*gap), frame/WIDTH, frame/HEIGHT])
                ax.imshow(tiles[j*side:(j + 1)*side, i*side:(i + 1)*side], interpolation="lanczos")
                ax.set_axis_off()
        for j, (name, color) in enumerate((("Neural\npolicy", NEURAL), ("Symbolic\npolicy", SYMBOLIC))):
            self.text(start - 5, y + 10 + (j + .5)*frame + j*gap, name, ha="right", va="center", color=color)
        return y + 10 + 2*frame + gap

    def key(self, x, y, entries):
        """One line of swatches and words. entries are (kind, arm, words) with kind "points" or "line"."""
        for kind, arm, words in entries:
            style = dict(POINTS[arm] if kind == "points" else STYLE[arm])
            xs = [self.fx(x + 6)] if kind == "points" else [self.fx(x), self.fx(x + 12)]
            self.fig.add_artist(Line2D(xs, [self.fy(y - 2)]*len(xs), transform=self.fig.transFigure, **style))
            label = self.text(x + 15, y, words, color=style["color"])
            self.fig.canvas.draw()
            x += 15 + label.get_window_extent().width*72/self.fig.dpi + 12
        return x

    # Published principles ------------------------------------------------------------------------
    def bullets(self):
        """The task's published principles, one to a line: the statement, then its citations in parentheses.
        A system named at the end of a statement shares the parentheses with them. Returns
        (statement, [(offset, words, link)]) with the offsets in points from the start of the statement."""
        renderer = self.fig.canvas.get_renderer()
        probe = self.fig.text(0, 0, "", fontsize=20*TEXT)      # extents come in whole pixels, too coarse at 6 pt

        def extent(words):
            probe.set_text(words)
            return probe.get_window_extent(renderer).width*72/self.fig.dpi/20

        motif, cites = PRECEDENTS[self.case][:2]
        lines = []
        for statement, sources in ((motif, cites), *RELATED[self.case]):    # the literature design's principle first
            system = ""
            if statement.endswith(")"):
                statement, system = statement[:-1].rsplit(" (", 1)
            parts = ([(system, None)] if system else []) + list(sources)
            written, placed = statement + " ", []
            for k, (words, link) in enumerate(parts):
                words = ("(" if k == 0 else "") + words + (")" if k == len(parts) - 1 else ";")
                placed.append((extent(written + words) - extent(words), words, link))
                written += words + " "
            lines.append((statement, placed))
        probe.remove()
        return lines

    def principles(self, below):
        """The row of published principles under the cell rule, which ends at page point below, as a bulleted
        list. Each citation carries its link. Returns the lowest ink of the row."""
        lifts, self.lifts = self.lifts, ()        # below is a final page point, under content already raised
        base = below + 14
        self.text(LEFT, base, "Published principles related to this mechanism, with sources", STRIP)
        self._rule(base + 4)
        for i, (statement, placed) in enumerate(self.bullets()):
            y = base + 14 + i*LINE
            self.text(LEFT, y, "•")
            self.text(LEFT + BULLET, y, statement)
            for at, words, link in placed:
                self.text(LEFT + BULLET + at, y, words, color=MUTED, url=link)
        self.lifts = lifts
        return y + 1.6

    def room(self):
        """Height that the row of published principles takes under the content above it."""
        return 29.6 + LINE*(len(self.bullets()) - 1)

    # Checks ------------------------------------------------------------------------------------
    def problems(self):
        """Layout faults: drawing crowding, text off the page, overlapping page text, misplaced x labels."""
        found = list(grid.problems(self.fig))
        renderer = self.fig.canvas.get_renderer()
        scale = 72/self.fig.dpi
        # A direct label may sit in the gutter beside its data axes. It must still stay on the page.
        gutter = {repr(t.get_text()): t for ax in self.plots for t in ax.texts}
        found = [f for f in found if not (f.startswith("Label leaves its panel: ") and f.split(": ", 1)[1] in gutter)]
        for name, item in gutter.items():
            box = item.get_window_extent(renderer)
            if box.x0*scale < LEFT - 2 or box.x1*scale > RIGHT + 2:
                found.append(f"direct label {name} leaves the content width")
        for ax, foot in self.feet:
            box = ax.xaxis.label.get_window_extent(renderer)
            if box.height and abs((HEIGHT - box.y0*scale) - self.sy(foot)) > 3:
                found.append(f"x label {ax.get_xlabel()!r} is off its foot baseline")
        for ax in self.plots:
            for item in (*ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label, ax.yaxis.label):
                if item.get_text() and item.get_visible():
                    box = item.get_window_extent(renderer)
                    if box.x0*scale < 2 or box.x1*scale > WIDTH - 2:
                        found.append(f"axis text {item.get_text()!r} leaves the page")
        return found

    def save(self, stem, dpi=280, check=True):
        if check:
            found = self.problems()
            if found:
                raise ValueError(f"Task {self.case}:\n" + "\n".join(found))
        self.fig.savefig(f"{stem}.png", dpi=dpi)
        return self.fig


# Fitting the row of published principles ---------------------------------------------------------
def ink(page):
    """Which rows of pixels carry ink, at two rows per point, leaving out the page number."""
    buffer = io.BytesIO()
    page.fig.savefig(buffer, dpi=144, format="png")
    with Image.open(buffer) as image:
        grey = np.array(image.convert("L"))
    grey[int(2*(HEIGHT - 36)):, int(2*(RIGHT - 18)):] = 255
    return (grey < 250).any(axis=1)


def white(rows):
    """White bands between the header rule and the last ink, as (top, height) in points."""
    last = np.flatnonzero(rows)[-1]
    bands, start = [], None
    for y in range(2*51, last + 1):
        if not rows[y]:
            start = y if start is None else start
        elif start is not None:
            bands.append((start/2, (y - start)/2))
            start = None
    return bands


def sheets(module, number):
    """The sheets of one task, with the row of published principles under the cell rule of the first.

    The rows below the cell rule move down by the height of the new row. If the sheet then runs past
    BOTTOM, the white bands between its rows are narrowed in proportion to what each has above FLOOR.
    No panel is resized.
    """
    global LIFTS

    def make():
        for old in made:
            plt.close(old.fig)
        built = module.build(number)
        made[:] = list(built) if isinstance(built, (list, tuple)) else [built]
        rows = ink(made[0])
        return rows, (np.flatnonzero(rows)[-1] + 1)/2

    made = []
    LIFTS = ()
    try:
        rows, bottom = make()
        page = made[0]
        height = page.room()
        rule = HEIGHT*(1 - page.drawings[0].get_position().y1)        # top of the cell rule
        heading = min(y for y in page.sections if y > rule) - 5       # baseline of the first evidence heading
        bands = white(rows)
        # The white band directly above that heading. The canvas of the drawing can end above or below its ink.
        top = max(start for start, size in bands if start < heading and size >= 3)
        lifts = [(top + .5, -height)]
        need = bottom + height - BOTTOM
        if need > 0:
            spare = sum(max(0., size - FLOOR) for _, size in bands)
            if spare < need:
                raise ValueError(f"Task {page.case}: no room for the row of published principles "
                                 f"({need:.1f} pt needed, {spare:.1f} pt of spare white space)")
            lifts += [(start + size/2, need*(size - FLOOR)/spare) for start, size in bands if size > FLOOR]
        LIFTS = tuple(lifts)
        moved, _ = make()
        page = made[0]
        if abs(int(moved.sum()) - int(rows.sum())) > 4 + len(LIFTS):      # rows of ink lost where two things met
            raise ValueError(f"Task {page.case}: making room for the published principles made rows overlap")
        below = top - sum(points for start, points in LIFTS if points > 0 and start < top)
        report = dict(pushed=round(height, 1), closed_up=round(max(0., need), 1))
    finally:
        LIFTS = ()
    page.principles(below)
    page.fitting = report
    return list(made)


# Plot helpers ----------------------------------------------------------------------------------

def response(ax, x, curves, xlabel=None):
    """Dose response of one action to one sensed input. curves maps arm name to y values on x."""
    for arm, y in curves.items():
        if arm == "neural":
            ax.plot(x, y, **POINTS["neural"])
        else:
            ax.plot(x, y, **STYLE[arm])
    if xlabel:
        ax.set_xlabel(xlabel)


def paired(ax, groups, labels, arms=("neural", "symbolic"), width=.2, lines=True):
    """Worlds x conditions for each arm: paired worlds in grey, the mean and 95% interval in front."""
    xs = np.arange(len(labels))
    for i, arm in enumerate(arms):
        values = np.asarray(groups[arm], float)
        shift = (i - (len(arms) - 1)/2)*width
        if lines:
            for row in values:
                ax.plot(xs + shift, row, color="#b8bec2", lw=.4, zorder=1)
        mean, low, high = paired_stats(values)
        style = POINTS[arm]
        ax.errorbar(xs + shift, mean, yerr=[mean - low, high - mean], fmt=style["marker"], color=style["color"],
                    ms=style["ms"] + .6, mfc=style.get("mfc", style["color"]), mec=style["color"], mew=.7,
                    lw=.7, capsize=1.5, capthick=.6, zorder=3)
    ax.set_xticks(xs, labels)
    ax.set_xlim(-.5, len(labels) - .5)


def band_line(ax, x, values, arm, label=None):
    """Mean and pointwise 95% interval across worlds (rows of values)."""
    mean, low, high = paired_stats(np.asarray(values, float))
    style = STYLE[arm]
    ax.fill_between(x, low, high, color=style["color"], alpha=.14, lw=0)
    ax.plot(x, mean, label=label, **style)


def numeral(ax, x, y, n, size=4.6):
    """A circled interaction number at data point (x, y) of a drawing canvas or a plot."""
    return ax.text(x, y, str(n), fontsize=size, ha="center", va="center", color=INK, zorder=7,
                   bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec=INK, lw=.4))


def ticks(ax, x=None, y=None):
    if x is not None:
        ax.set_xticks(x)
        ax.set_xlim(min(x), max(x)) if ax.get_autoscalex_on() else None
    if y is not None:
        ax.set_yticks(y)
