# Laying out a composed figure in page points

Read this when you build a new multi-panel figure, add a panel to one, or move panels. It records how Figures 1–3 are laid out, the measurements to design a new page from, and a tested starting template. Paths are relative to this file.

## The method

Figures 1–3 are built the same way, and a supplementary figure should be too.

1. **One coordinate system.** Every position is in printer's points measured from the upper left of the page, y down. A point on the page is a point in print, so type sizes and stroke widths are true.
2. **One layout table.** A `layout.py` holds the page size, each panel's rectangle, each data axes' rectangle, the grey bands, the letter rows, and each row's foot baseline. Nothing else in the build contains a position that depends on another panel. Models: [Figure 2 layout](../../../../paper/main_figures/figure2/layout.py), [Figure 1 layout](../../../../paper/main_figures/figure1/manuscript.py), [Figure 3 layout](../../../../paper/main_figures/figure3/manuscript.py).
3. **Each panel is its own unlettered page.** A panel is drawn on a figure exactly the size of its rectangle and saved without a tight crop (`savefig.bbox: None`). A tight crop changes the physical size whenever an annotation moves, which shifts every neighbor.
4. **Annotations and data share the coordinates.** Each panel has a full-size transparent `art` axes in page points. Headings, keys, glyphs and direct labels are drawn on `art`. The data axes are an inset placed at an exact point rectangle. See `draw` in the [Figure 2 generator](../../../../paper/main_figures/figure2/generate.py) and `inset` in its [artwork module](../../../../paper/main_figures/figure2/artwork.py).
5. **Panels are placed at 1:1 and the letters go on last.** The composer checks each panel page against its rectangle (to 0.005 pt), places it unscaled, and adds the letters as a separate layer. It also writes unlettered groups (A–D, K–L) for placement in Illustrator and a 400 dpi PNG preview.

For Figures 1–3 an Illustrator artboard supplied the rectangles. A new supplementary figure has no artboard, so design its table from the measurements below, build, look, and adjust the table.

## Two ways to assemble

| Route | When | How |
| --- | --- | --- |
| One Matplotlib page | Every panel can be drawn by the project interpreter. This is the default for a supplementary figure | The template below. It draws the full lettered page and each unlettered panel from the same functions |
| Panel PDFs and a PDF composer | Panels come from different pinned runtimes, archived plotters, or existing placement PDFs | [Figure 2 composer](../../../../paper/main_figures/figure2/assemble.py), or `write_page` and `label_page` in the [Figures 1 and 3 composer](../../../../paper/main_figures/manuscript_pdf.py) driven by a [build script](../../../../paper/main_figures/build_manuscript.py) |

The PDF composer needs pypdf, reportlab and pypdfium2. They are not in the project `.venv`. Pass a second interpreter with `--pdf-python`, as the figure READMEs do. `manuscript_pdf.BEARINGS` lists only the first-column letters of Figures 1 and 3, so add entries from the bearing table below before using another first-column letter.

## Measurements from Figures 1–3

Use these as starting values for a new layout table.

### Page

| Figure | Page (pt) | Rows | Panels per row |
| --- | --- | --- | --- |
| 1 | 540 × 355.4 | 3 | 5, 3, 5 |
| 2 | 459.7 × 375.6 | 4 | 5, 5, 5, 5 |
| 3 | 540 × 434.1 | 4 | 1, 3, 2, 4 |

- The page is cropped to the artwork. Outer margins are about 4 pt on the left (the first letter's ink edge) and 3–6 pt at the top (above the first letters). The right and bottom edges sit 0–6 pt outside the last ink. The journal supplies the real margins.
- A page is at most 540 pt wide and 648 pt (9 in) tall. These are limits, not targets. The height is whatever the rows need, and a figure with only a few panels is a single row narrower than 540 pt.
- Fill a row to the full width before starting another. A second row is justified once the first holds as many panels as fit at their proper sizes. In a figure of several rows, every row spans the page width, which the widest row sets.

### Rows and the letter line

- Each row has one letter baseline. The first row's baseline is 12–14.5 pt below the top of the page. A 12 pt Helvetica Bold capital is 8.6 pt tall, so each row has a letter line about 9 pt high above its panels.
- Row pitch (baseline to baseline) is 86–101 pt for a row of small plots and 112–141 pt for a row with a large schematic, a filmstrip or a reward block.
- The lowest ink of a row ends 2–6 pt above the cap top of the next row's letters. Rows therefore sit 12–15 pt apart, ink to ink, and the letter line fills that gap.
- Rows may interlock. A tall panel can extend down beside the next row's letter line where no letter sits beneath it (Figure 1E beside row F–H, Figure 3D beside row E–F).

### Columns

- Neighboring panels sit 4–12 pt apart, ink to ink. Panels inside one grey band abut, because each panel's own gutters supply the space.
- A row of small plots repeats its axes every 77–95 pt, so a 540 pt row holds five or six.
- Within a row, give panels of the same kind the same axes size.

### The bottom of a row

- **X axes share a height.** Wherever possible, every plot in a row has its x axis at the same height on the page, whatever the heights of the axes. A square map beside a shorter line plot therefore shares its bottom edge, not its top.
- **The lowest text shares a baseline.** Wherever possible, the lowest line of text in every panel of a row sits on one baseline, the row's foot. In a plot that line is the x label. In a schematic it is the bottom caption, the key line, or the last line of an equation block.
- Give each row a foot baseline in the layout table and place those lines on it. The template does this for x labels with `set_label_coords` and checks both rules after drawing.
- With the default ticks (2.5 pt long, 2 pt pad) and one line of 6 pt tick labels, an x label's baseline falls 18.5 pt below the x axis, so set the foot there. Figure 2's 5 pt ticks put it 22.5 pt below. Use one tick setting across a figure.
- Exceptions need a reason: a panel that runs down into the next row (interlocking), a filmstrip that fills its slot, a plot with two-line tick labels and no x label (Figure 3H). Pass their letters as `exempt` to the check and say why in a comment.

### A small data panel

| Part | Size (pt) | Notes |
| --- | --- | --- |
| Axes, line plot | 36–56 wide × 33–43 tall | Figure 1 K–M use 61 × 50 |
| Axes, map or phase portrait | 42–48 square | Figure 3I uses 64 square, 3J 84 × 64 |
| Left gutter | 25–35 | Rotated y label, tick labels, ticks |
| Bottom gutter | 22–30 | Tick labels, x label, a token cluster beside the label |
| Top gutter | 9–14 for a one-line heading, 20–32 with a glyph, a key or a second line | Measured from the panel's top to the axes |
| Right gutter | 1–5 with nothing beside the axes, 18–22 for direct labels, about 30 for a colorbar with tick labels | |

A typical small panel is therefore 75–100 pt wide and 72–96 pt tall. These gutters were measured on Figures 1–3, where the larger values come from panels with 5 pt ticks. With the default 2.5 pt ticks and 2 pt pad, the left and bottom gutters are about 4 pt smaller than those: a rotated y label's outer edge is about 22.5 pt left of the axis for tick labels such as “0.5”, and the x label's baseline is 18.5 pt below it.

### Other blocks

| Block | Size (pt) | Source |
| --- | --- | --- |
| Icon strip of nine captioned tiles | 513 × 85. Tiles 40–118 wide, heading baseline 16.5, caption baselines 70 and 78 | Figure 3A |
| Task and configuration pair with a shared reward block | 152 × 100 and 148 × 100 over a 312 × 30 equation block | Figure 3 B–C |
| Filmstrip, 2 × 3 frames | 207 × 138 | Figure 3D |
| Staged drawing, four slots with captions | 290 × 86 | Figure 3F |
| Annotated tissue schematic with callouts and a key line | 164 × 100 | Figure 3G |
| Text-and-arrow workflow | 78 × 94 | Figure 1C |
| Loop diagram in a dashed box | 217 × 127 | Figure 1F |

## Panel letters

- 12 pt Helvetica Bold, black, capital, with no period or parenthesis.
- All letters in a row share the row baseline, whatever the height of their panels.
- A letter sits above the upper-left corner of its panel. Its left ink edge is level with the panel's leftmost ink (usually the rotated y label) or up to 6 pt left of it.
- First-column letters share one left ink edge down the page. Glyphs carry different side bearings, so place each letter by its ink edge: draw the glyph at `x − 12 × bearing / 2048`.
- The panel's first line of text starts 8–14 pt below the letter baseline. Only a grey group title or a strip title shares the letter line, starting about 11 pt right of the letter's ink edge on the same baseline.
- Panel pages never contain the letter. The composer or the final page render adds it.

Left ink edge of each Helvetica Bold capital, in 1/2048 em (measured from the macOS system font):

| A | B | C | D | E | F | G | H | I | J | K | L | M |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 52 | 161 | 92 | 156 | 165 | 156 | 85 | 154 | 132 | 45 | 161 | 156 | 151 |

| N | O | P | Q | R | S | T | U | V | W | X | Y | Z |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 151 | 101 | 163 | 101 | 163 | 85 | 33 | 156 | 47 | 30 | 33 | 35 | 52 |

## Designing a new layout table

1. Write the row plan first: what each row argues and which panels it holds (see [figure anatomy](figure_anatomy.md)). Put as many panels in a row as fit at their proper sizes before starting the next row.
2. Give each row a letter baseline. Start at 12.2 and add the pitch of each row.
3. In each row, set the panel tops 2–4 pt below the baseline and allocate widths from the tables above.
4. Fix the axes rectangles. Give every plot in the row the same bottom edge, and give plots of one kind the same size.
5. Give the row a foot baseline 18.5 pt below that shared x axis, and put each schematic's lowest line of text on it.
6. Set each letter's x at the panel's leftmost ink, or a few points left of it.
7. Set the page to the content: its width is the widest row (at most 540 pt) and its height ends a few points below the last row's foot (at most 648 pt).
8. Build, open the PNG, and move numbers in the table. Do not nudge positions inside drawing functions.
9. Close up empty space. If a row ends short of the page width, widen its schematic, enlarge its like axes equally, or move a panel between rows. Do not stretch one panel. If the figure is a single short row, narrow the page instead.

## Template

This template was run with the project interpreter and produces a lettered 540 pt page plus one unlettered page per panel at the exact panel size. Its two checks were also run against a deliberately misaligned row and reported it. Copy it into the figure's folder, split it into `layout.py`, `page.py` and `generate.py` if it grows, and replace the demonstration drawings.

```python
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from biomarl.viz import plotting, task_diagram

# ---- layout: printer's points from the upper left of the page --------------
PAGE = (0, 0, 540, 192)
# Ink owned by each panel (left, top, right, bottom). Letters are excluded.
PANELS = {
    "A": (12, 16, 118, 94), "B": (122, 16, 216, 94), "C": (220, 16, 314, 94),
    "D": (322, 16, 420, 94), "E": (428, 16, 536, 94),
    "F": (12, 110, 300, 190), "G": (308, 110, 420, 190), "H": (428, 110, 536, 190),
}
# Data axes (left, top, width, height).
AXES = {
    "B": (150, 38, 40, 34), "C": (248, 38, 40, 34), "D": (350, 38, 40, 34),
    "E": (456, 38, 40, 34), "G": (340, 132, 40, 34),
}
BANDS = [(122, 18, 420, 94)]  # One grey ground behind the B–D family.
# Letters in a row, their shared baseline, and each letter's left ink edge.
ROWS = [("ABCDE", 12.2, (4, 120, 218, 320, 426)), ("FGH", 106.2, (4, 306, 426))]
# Baseline of the lowest line of text in each row: x labels, captions, key lines.
# With the default ticks an x label sits 18.5 pt below its axis.
FEET = (90.5, 184.5)
FOOT = {letter: foot for (row, _, _), foot in zip(ROWS, FEET) for letter in row}
MAX_PAGE = (540, 648)  # The page may be smaller. It may not be larger.

# ---- page helpers, shared by every panel -----------------------------------
# Left ink edge of each Helvetica Bold capital, in 1/2048 em.
BEARING = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    52, 161, 92, 156, 165, 156, 85, 154, 132, 45, 161, 156, 151,
    151, 101, 163, 101, 163, 85, 33, 156, 47, 30, 33, 35, 52)))
LETTER = 12
STROKE, TICK, TICK_PAD = .5, 2.5, 2  # Spine and tick width, tick length, gap to tick labels.
CAP = LETTER * 1474 / 2048  # Cap height, 8.6 pt.


def canvas(bounds, bands=()):
    """A figure the size of `bounds` whose art axes use page points, y down."""
    left, top, right, bottom = bounds
    fig = plt.figure(figsize=((right - left) / 72, (bottom - top) / 72))
    art = fig.add_axes([0, 0, 1, 1], zorder=2)
    art.set(xlim=(left, right), ylim=(bottom, top), autoscale_on=False)
    art.set_axis_off()
    for x0, y0, x1, y1 in bands:
        art.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#efefef", ec="none", zorder=-1))
    return fig, art


def inset(art, rect):
    """Data axes at a (left, top, width, height) rectangle in page points."""
    left, top, width, height = rect
    x0, x1 = art.get_xlim()
    y1, y0 = art.get_ylim()
    ax = art.figure.add_axes([(left - x0) / (x1 - x0), (y1 - top - height) / (y1 - y0),
                              width / (x1 - x0), height / (y1 - y0)], zorder=3)
    ax.patch.set_visible(False)  # Let a band show through.
    return ax


def letter_panels(art, rows):
    """Panel letters on shared row baselines, placed by their ink edge."""
    for row, baseline, lefts in rows:
        for letter, x in zip(row, lefts, strict=True):
            art.text(x - LETTER * BEARING[letter] / 2048, baseline, letter, fontsize=LETTER,
                     fontweight="bold", color="black", ha="left", va="baseline", zorder=10)


def layout_problems(page, panels, axes, rows):
    """Panels that leave the page or overlap, letters on a panel, axes outside their panel."""
    boxes = dict(panels)
    for row, baseline, lefts in rows:
        for letter, x in zip(row, lefts, strict=True):
            boxes[f"letter {letter}"] = (x, baseline - CAP, x + .75 * LETTER, baseline)
    problems = []
    if page[2] - page[0] > MAX_PAGE[0] or page[3] - page[1] > MAX_PAGE[1]:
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
    for name, (left, top, width, height) in axes.items():
        p = panels[name]
        if left < p[0] or top < p[1] or left + width > p[2] or top + height > p[3]:
            problems.append(f"axes {name} leave their panel")
    return problems


def alignment_problems(fig, art, panels, axes, rows, exempt=""):
    """Rows whose x axes, or whose lowest lines of text, sit at different heights."""
    fig.canvas.draw()
    to_page = art.transData.inverted()
    texts = list(art.texts)
    for ax in fig.axes:
        if ax is not art:
            texts += [*ax.texts, ax.xaxis.label, ax.yaxis.label,
                      *ax.get_xticklabels(), *ax.get_yticklabels()]
    lowest = {}
    for text in texts:
        if not (text.get_visible() and text.get_text().strip()):
            continue
        box = text.get_window_extent().transformed(to_page)
        x, y, bottom = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2, max(box.y0, box.y1)
        for name, (left, top, right, low) in panels.items():
            if left <= x <= right and top <= y <= low:
                lowest[name] = max(lowest.get(name, top), bottom)
    problems = []
    for row, _, _ in rows:
        members = [name for name in row if name not in exempt]
        floors = {name: axes[name][1] + axes[name][3] for name in members if name in axes}
        if floors and max(floors.values()) - min(floors.values()) > .01:
            problems.append(f"x axes sit at different heights in row {row}: {floors}")
        feet = {name: round(float(lowest[name]), 1) for name in members if name in lowest}
        if feet and max(feet.values()) - min(feet.values()) > .75:
            problems.append(f"lowest text sits at different heights in row {row}: {feet}")
    return problems


# ---- panels: each function draws one panel in page coordinates -------------
def data_axes(art, name, xlabel):
    """Styled axes whose x label sits on the row's foot baseline."""
    left, _, width, _ = AXES[name]
    ax = inset(art, AXES[name])
    ax.set_xlabel(xlabel)
    plotting.conform_style(ax, font_size=6, major_tick_length=TICK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.xaxis.label.set_verticalalignment("baseline")
    ax.xaxis.set_label_coords(left + width / 2, FOOT[name], transform=art.transData)
    return ax


def heading(art, name, words):
    left, top, width, _ = AXES[name]
    task_diagram.label(art, (left + width / 2, top - 6), words, valign="baseline", color="black")


def response(art, name):  # Demonstration data. Replace with the analysis.
    ax = data_axes(art, name, "[Cytokine]")
    x = np.linspace(0, 3, 200)
    for i, color in enumerate(("#7fd1ed", "#92a3cf", "#a581b9", "#c779b3")):
        ax.plot(x, 1 / (1 + np.exp(6 * (x - .5 - .4 * i))), color=color, lw=.7)
    ax.set(xlim=(0, 3), xticks=[0, 2], yticks=[0, .5], ylabel="Probability")
    heading(art, name, "Heading")


def schematic(art, name):  # Placeholder for a drawing made with task_diagram.
    left, top, right, bottom = PANELS[name]
    task_diagram.label(art, ((left + right) / 2, (top + bottom) / 2), "Schematic", color="black")
    task_diagram.label(art, ((left + right) / 2, FOOT[name]), "Caption on the foot baseline",
                       valign="baseline", color="black")


DRAW = {"A": schematic, "B": response, "C": response, "D": response, "E": response,
        "F": schematic, "G": response, "H": schematic}


def render(names, bounds, path, *, lettered=False):
    fig, art = canvas(bounds, BANDS)
    for name in names:
        DRAW[name](art, name)
    if lettered:
        letter_panels(art, ROWS)
        problems = alignment_problems(fig, art, PANELS, AXES, ROWS)
        if problems:
            raise SystemExit("\n".join(problems))
    formats = ("pdf", "svg", "png") if lettered else ("pdf",)
    return plotting.save_figure(fig, path, formats=formats, dpi=400, transparent=False)


def main(out):
    task_diagram.apply_style()  # Helvetica, 6 pt, editable SVG text, no tight crop.
    mpl.rcParams.update({"axes.grid": False, "axes.linewidth": STROKE,
                         "xtick.major.width": STROKE, "ytick.major.width": STROKE,
                         "xtick.major.pad": TICK_PAD, "ytick.major.pad": TICK_PAD})
    problems = layout_problems(PAGE, PANELS, AXES, ROWS)
    if problems:
        raise SystemExit("\n".join(problems))
    for name in PANELS:  # Unlettered placement pages at their final size.
        render(name, PANELS[name], out / "panels" / f"figure_stem_{name}")
    render(PANELS, PAGE, out / "figure_stem", lettered=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
```

Notes on the template:

- A drawing function receives the `art` axes and draws in page coordinates, so the same function renders the full page and the panel's own page. A band or a neighbor's text that falls outside a panel page is simply cut off by the page.
- `layout_problems` checks rectangles and the page limits before anything is drawn. It does not see text that spills out of a panel. After each build, look at the PNG, and run `mechanism_grid.check_text(fig)` on schematic panels (see SKILL.md).
- `alignment_problems` runs on the drawn page. In each row it compares the bottoms of the data axes and the bottom of the lowest text in each panel (0.75 pt tolerance). An equation or a label with deep descenders on the foot line can exceed the tolerance. Exempt it deliberately instead of loosening the check.
- `data_axes` puts the x label on the row's foot baseline, so x labels align even when tick labels differ in height.
- A panel whose bounds contain the group title on the letter line (Figure 2A) starts above the row baseline. Start its rectangle right of the letter so the check still passes.
- Run it as `env PYTHONPATH=<biomarl checkout> .venv/bin/python generate.py <output folder>`.
