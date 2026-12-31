# Laying out a composed figure in page points

Read this when you build a new multi-panel figure, add a panel to one, or move panels. It records how Figures 1–5 are laid out, the measurements to design a new page from, and a tested starting template. Paths are relative to this file. Figures 1–3 are the models for a composed figure.

## The method

The main figures are built this way, and a supplementary figure should be too.

1. **One coordinate system.** Every position is measured from the upper left of the page, y down, in design units. Type is 6 units, and the page prints at a zoom: 7/6 for 7 pt type, 1 for a 6 pt page, where a unit is a point. Positions, drawings and data axes grow with the zoom. Strokes, ticks and markers are set in points and do not.
2. **One layout table.** A `page_layout.py` holds the page size, each panel's rectangle, each data axes' rectangle, the letter rows, each row's foot baseline, and the position of every callout and key. Nothing else in the build contains a position that depends on another panel. Models: the layouts of Figures [1](../../../../paper/main_figures/figure1/page_layout.py), [2](../../../../paper/main_figures/figure2/page_layout.py), [3](../../../../paper/main_figures/figure3/page_layout.py) and [4](../../../../paper/main_figures/figure4/page_layout.py).
3. **One drawing function per panel.** The same function draws the panel on the full page and on its own unlettered page, which has exactly the size of its rectangle and no tight crop. A tight crop changes the physical size whenever an annotation moves.
4. **Annotations and data share the coordinates.** Headings, keys, glyphs and direct labels are drawn on a transparent full-page `art` axes. The data axes are an inset at an exact rectangle (`page.inset`). Marks that must lie over a map go on `page.overlay`; anything drawn on `art` is hidden behind the map.
5. **A drawing written for another page is moved, not copied.** `page.moved` calls it on offset axes, so a later change to it reaches every figure that uses it.
6. **The letters go on last,** then the type is enlarged once (`page.enlarge`), then the checks run.

The helpers are in [page.py](../../../../paper/main_figures/page.py). Builds: Figures [1](../../../../paper/main_figures/figure1/build_page.py), [2](../../../../paper/main_figures/figure2/build_page.py), [3](../../../../paper/main_figures/figure3/build_page.py), [4](../../../../paper/main_figures/figure4/build_page.py) and [5](../../../../paper/main_figures/figure5/build_page.py).

## Two ways to assemble

| Route | When | How |
| --- | --- | --- |
| One Matplotlib page | Every panel can be drawn by the project interpreter. This is the default (Figures 1–5) | The template below. It draws the full lettered page and each unlettered panel from the same functions |
| Panel PDFs and a PDF composer | Panels come from separate scripts, archived plotters or existing PDFs | `write_page` in the [composer](../../../../paper/main_figures/manuscript_pdf.py) places panel PDFs under a layer of letters ([Extended Data Fig. 5](../../../../paper/supplement_analyses/s_bud/assemble.py)). `compose` stamps panel PDFs onto a drawn page, which carries the letters (Extended Data Figs. [1](../../../../paper/supplement_analyses/s_environment/build_page.py) and [4](../../../../paper/supplement_analyses/s_spatial_optimization/draw.py)). A 6 pt panel stamped at 7/6 has 7 pt type and strokes 17% heavier |

The composer needs pypdf, reportlab and pypdfium2, which `uv sync --locked --group paper` installs.

## Measurements from the main figures

Use these as starting values for a new layout table. All sizes are printed points; divide by 7/6 for the units of a 7 pt page.

### Page

| Figure | Page (pt) | Rows | Panels per row |
| --- | --- | --- | --- |
| 1 | 540 × 496.2 | 4 | A beside two rows of 2, then 4, 6 |
| 2 | 540 × 375.8 | 3 | 5, 5, 3 |
| 3 | 540 × 433.3 | 3 | 3, 3, 3 |
| 4 | 540 × 645.5 | 4 | 1, 1, 1, 1 |
| 5 | 337.2 × 178.5 | | One schematic |

- The page is cropped to the artwork. Outer margins are about 4 pt on the left (the first letter's ink edge) and 3–6 pt at the top (above the first letters). The right and bottom edges sit 0–6 pt outside the last ink. The journal supplies the real margins.
- A page is at most 540 pt wide and 648 pt (9 in) tall. These are limits, not targets. The height is whatever the rows need, and a figure with only a few panels is a single row narrower than 540 pt.
- Fill a row to the full width before starting another. A second row is justified once the first holds as many panels as fit at their proper sizes. In a figure of several rows, every row spans the page width, which the widest row sets.

### Rows and the letter line

- Each row has one letter baseline. The first row's baseline is 12 pt below the top of the page. A 12 pt Helvetica Bold capital is 8.6 pt tall, so each row has a letter line about 9 pt high above its panels.
- Row pitch (baseline to baseline) is 114–134 pt in Figure 1, 126 pt for the rows of plots of Figure 2, 145 and 163 pt for the rows of Figure 3 that hold drawings and a filmstrip, and 110 pt for the mechanisms of Figure 4.
- From the letter baseline to the row’s foot is 109 pt for a row of plots (Figures 2 and 3), 97–113 pt in Figure 1 and 124–140 pt for a row of drawings in Figure 3.
- The foot baseline of a row is 8–15 pt above the cap top of the next row's letters. A row whose panels share a step title needs a line more: the title stands above the letters (rows F–I and J–O of Figure 1, `LETTER_ROWS`).
- Rows of plots are equally tall, and like plots have one size within a row.
- Rows may interlock. A tall panel can stand beside two rows (Figure 1A), or extend down beside the next row's letter line where no letter sits beneath it.

### Columns

- Each panel starts with a gutter for its letter: 10 pt from the letter’s left ink edge to the panel in Figure 2, 11 pt in Figure 3 and 17 pt in Figure 4. Neighboring panels sit 6–14 pt apart, ink to ink, and that space holds the gutter. In the two lower rows of Figure 1 the letter stands above the panel's upper left corner and takes no width.
- A 540 pt row at 7 pt type holds six small plots (Figure 1), five plots and maps (Figure 2), three drawings (Figure 3) or four numbered steps (Figure 4).
- Within a row, give panels of the same kind the same axes size.

### The bottom of a row

- **X axes share a height.** Wherever possible, every plot in a row has its x axis at the same height on the page, whatever the heights of the axes. A square map beside a shorter line plot therefore shares its bottom edge, not its top.
- **The lowest text shares a baseline.** Wherever possible, the lowest line of text in every panel of a row sits on one baseline, the row's foot. In a plot that line is the x label. In a schematic it is the bottom caption, the key line, or the last line of an equation block.
- Give each row a foot baseline in the layout table and place those lines on it. `page.finish` does this for x labels, and `page.alignment_problems` checks both rules after drawing.
- With the default ticks (2.5 pt long, 2 pt pad) and one line of tick labels, set the foot 21.5 pt below the x axis on a 7 pt page (18.4 units) and 18.5 pt below it on a 6 pt page.
- A key for a whole drawing also stands on the foot line, never on the letter line, where it reads as a title (Figure 3 E, F).
- Exceptions need a reason: a panel that runs down into the next row (interlocking), a filmstrip that fills its slot, a sketch without tick labels, whose x label stands beside its axis (Figure 2E), a reward below a sketch (Figure 1F). Pass their letters as `exempt` to the check and say why in a comment.

### A small data panel

| Part | 7 pt page | 6 pt page | Notes |
| --- | --- | --- | --- |
| Axes, line plot | 51 × 57 (Figure 2), 49 × 42 (Figure 1 J–O) | 36–61 wide × 33–50 tall | Figure 1H is 65 × 54 and 1I 145 × 54. Figure 3G, a paired plot, is 58 × 72 |
| Axes, map or phase portrait | 57 square | 42–48 square | Figure 3H is 88 × 72, 3I 107 × 72 |
| Left edge of the y label to the axis | 19–25 | 22.5 with labels such as “0.5” | One-digit to three-character tick labels |
| X axis to the foot baseline | 21.5 | 18.5 | 19 where the row's foot is a line of a drawing (Figure 1 H–I) |
| Letter baseline to the axes top | 31 | 20–32 | Holds two heading lines, at 13 and 22 pt below the letter baseline (Figure 2). 15 with one heading on the letter line (Figure 3) |
| Right gutter | 1–5 with nothing beside the axes | the same | Add the width of direct labels, or about 30 for a colorbar with tick labels |

A panel of one small plot is therefore 81–115 pt wide in Figure 2 and 72–101 pt wide in Figure 1, and about 110 pt tall in both.

### Other blocks

Heights run from the letter baseline to the row's foot.

| Block | Size (pt) | Source |
| --- | --- | --- |
| A list of capabilities and two stacks of cards, with a return arrow | 256 × 216 | Figure 1A |
| One step of a procedure | 118–135 × 97–102 | Figure 1 B–E |
| Task sketch with its reward | 113 × 107 | Figure 1F |
| Question with its comparison | 120 × 109 | Figure 2A |
| Two circuits side by side, each over its response | 275 × 109 | Figure 2M |
| Task, start and goal frames with a cell key | 123 × 124. Frames 55 square | Figure 3A |
| Four capability tiles in two rows, with a key | 170 × 124 | Figure 3B |
| Filmstrip, 2 rows of 3 square frames | 199 × 132. Gaps 0.9 | Figure 3C |
| Two maps over one chart | 152 × 140. Maps 68 wide | Figure 3D |
| Staged drawing, 2 × 2 slots with headings and captions, and a color key at the foot | 156 × 140. Slots 71 wide | Figure 3E |
| Annotated tissue schematic with callouts and a key line | 192 × 140 | Figure 3F |
| Two rows of nine tasks, an early frame above a late one, with a key line | 516 × 297. Frames 51 square, tasks 7 apart | Figure 4A |
| Mechanism in three numbered steps and a comparison | 516 × 95. Columns 128 wide, drawings 77 or 112 × 44 | Figure 4 B–D |
| Experiment card, a circuit beside its predicted plot | 70 × 36. Axes 23 × 21 | Figure 5 |
| Icon strip of nine captioned tiles | 520 × 92 | Extended Data Fig. 4A |
| Loop diagram in a dashed box | 217 × 127 at 6 pt | Extended Data Fig. 1E |

## Panel letters

- 12 pt Helvetica Bold, black, capital, with no period or parenthesis.
- All letters in a row share the row baseline, whatever the height of their panels.
- A letter stands left of its panel's content, in a gutter. Its left ink edge is 10–11 pt left of the panel's leftmost ink, usually the rotated y label. Measure the ink in the build (`page.ink_problems`) instead of judging the gutter by eye.
- Where a full row has no free column, move the letter, not the plots. It may stand on the letter line above the end of the neighboring panel (Figure 2 B–E) or above its own panel's upper left corner (Figure 1 F–O), with white space below it.
- First-column letters share one left ink edge down the page. Glyphs carry different side bearings, so place each letter by its ink edge: draw the glyph at `x − 12 × bearing / 2048`.
- A heading may share the letter line where it stands clear of the letter (Figure 3 and Figure 1 F–O), or start 10–13 pt below it (Figures 2 and 4 and Figure 1 A–E). A key never shares the letter line of a row of panels.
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
2. Give each row a letter baseline. Start at 10.4 units (12 pt) and add the pitch of each row.
3. In each row, list the leftmost and rightmost ink of every panel, leave a letter gutter before each, and allocate widths from the tables above.
4. Fix the axes rectangles. Give every plot in the row the same bottom edge, and give plots of one kind the same size.
5. Give the row a foot baseline 18.4 units below that shared x axis, and put each schematic's lowest line of text or its key on it.
6. Derive each letter's x from the panel's leftmost ink minus the gutter.
7. Set the page to the content: its width is the widest row (at most 540 pt) and its height ends a few points below the last row's foot (at most 648 pt).
8. Build, open the PNG, and move numbers in the table. Do not nudge positions inside drawing functions.
9. Close up empty space, inside panels as well as between them: no wide empty column within a panel, and callouts spread over the height they have. If a row ends short of the page width, widen its schematic, enlarge its like axes equally, or move a panel between rows. Do not stretch one panel. If the figure is a single short row, narrow the page instead.

## Template

This template writes a lettered 540 pt page with 7 pt type and one unlettered page per panel at the exact panel size, and prints “No layout, alignment or text problems”. Its checks report a plot moved out of line and one moved into its letter's gutter. Copy it into the figure's folder, move the layout block into a `page_layout.py`, and replace the demonstration drawings.

```python
from pathlib import Path
import sys

import numpy as np

PAPER = Path(__file__).resolve().parents[2]  # From paper/main_figures/<figure>/ or paper/supplement_analyses/<analysis>/.
sys.path.insert(0, str(PAPER / "main_figures"))
import page

# ---- layout (page_layout.py in a real figure): design units from the upper left ----
ZOOM = 7 / 6                  # One unit prints as 7/6 pt, so 6-unit type is 7 pt. Use 1 for a 6 pt page.
WIDTH = 540 / ZOOM            # A figure with few panels may be narrower.
B1, B2 = BASELINES = (10.4, 118)                 # Panel letters.
HEAD, TOP = 18.7, 26.6                           # Letter baseline to a one-line heading, and to the axes top.
PLOT = (44, 48.5)                                # Width and height of the axes.
FLOORS = tuple(b + TOP + PLOT[1] for b in BASELINES)   # The x axes of a row.
FEET = tuple(floor + 18.4 for floor in FLOORS)         # Lowest line of text in a row.
PAGE = (0, 0, WIDTH, FEET[1] + 3)
GUTTER = 9.5                                     # Left ink edge of a letter to the ink of its panel.
# Leftmost and rightmost ink of each panel. The letter stands GUTTER left of the first.
SPAN = {"A": (13, 128), "B": (142, 211), "C": (225, 294), "D": (308, 377), "E": (391, 459.4),
        "F": (13, 294), "G": (308, 377), "H": (391, 459.4)}
ROW = {name: i for i, names in enumerate(("ABCDE", "FGH")) for name in names}
ROWS = [(names, b, tuple(SPAN[n][0] - GUTTER for n in names)) for names, b in zip(("ABCDE", "FGH"), BASELINES)]
PANELS = {n: (left, BASELINES[ROW[n]] - 8, right, FEET[ROW[n]] + 2.1) for n, (left, right) in SPAN.items()}
AXES = {n: (SPAN[n][0] + 21.2, BASELINES[ROW[n]] + TOP, *PLOT) for n in "BCDEGH"}   # 21.2: y label and ticks.


# ---- panels: each function draws one panel in page coordinates ----
def response(art, name):  # Demonstration data. Replace with the analysis.
    rect, foot = AXES[name], FEET[ROW[name]]
    ax = page.inset(art, rect)
    x = np.linspace(0, 3, 200)
    for i, color in enumerate(("#7fd1ed", "#92a3cf", "#a581b9", "#c779b3")):
        ax.plot(x, 1 / (1 + np.exp(6 * (x - .5 - .4 * i))), color=color, lw=.7)
    ax.set(xlim=(0, 3), xticks=[0, 2], yticks=[0, .5], xlabel="[Cytokine]", ylabel="Probability")
    page.finish(art, ax, rect, foot)      # House axis style, and the x label on the foot line.
    page.heading(art, rect, ["Heading"], BASELINES[ROW[name]] + HEAD)


def schematic(art, name):  # Placeholder for a drawing.
    left, top, right, bottom = PANELS[name]
    page.text(art, (left + right) / 2, BASELINES[ROW[name]] + HEAD, "Heading", align="center")
    page.text(art, (left + right) / 2, (top + bottom) / 2, "Schematic", align="center")
    page.text(art, (left + right) / 2, FEET[ROW[name]], "Key or caption on the foot line", align="center")


DRAW = {**dict.fromkeys("AF", schematic), **dict.fromkeys("BCDEGH", response)}


def render(names, bounds, path, *, lettered=False, formats=("pdf",)):
    fig, art = page.canvas(bounds)
    for name in names:
        DRAW[name](art, name)
    if lettered:
        page.letter_panels(art, ROWS)
    page.enlarge(fig)                     # Once, after the letters and before the checks.
    found = []
    if lettered:
        found = [*page.alignment_problems(fig, art, PANELS, AXES, ROWS), *page.text_problems(fig, art, PAGE),
                 *page.ink_problems(fig, art, PANELS, ROWS), *page.drawing_problems(fig)]
    page.save(fig, path, formats)
    return found


def main(out):
    page.setup(ZOOM)
    found = page.layout_problems(PAGE, PANELS, AXES, ROWS)
    if found:
        raise SystemExit("\n".join(found))
    for name in PANELS:                   # Unlettered pages, each exactly the size of its panel.
        render(name, PANELS[name], out / "panels" / f"figure_stem_{name}")
    found = render("".join(PANELS), PAGE, out / "figure_stem", lettered=True, formats=("pdf", "png"))
    print("\n".join(found) if found else "No layout, alignment or text problems")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
```

Notes on the template:

- The page helpers and checks come from [page.py](../../../../paper/main_figures/page.py). Do not copy them into a figure. If a check is missing, add it there and rebuild the main figures and Extended Data Figs. 1 and 4, which use it.
- `layout_problems` checks the rectangles and the page limits before anything is drawn, and stops the build. The other checks measure the drawn page and list what they find: `alignment_problems` (x axes and lowest text of a row, 0.75 unit tolerance), `text_problems` (overlaps and text off the page), `ink_problems` (ink outside its panel, such as in the letter gutter) and `drawing_problems` (the clearance rules of SKILL.md).
- Pass a panel that breaks the alignment rule on purpose as `exempt` or `own_foot`, with the reason in a comment, instead of loosening the check. In Figure 1, F is exempt because its reward stands below the x labels of its neighbors, and in Figure 3, C is exempt because it holds only frames.
- `page.finish` sets the axis style and puts the x label on the row's foot line, so x labels align even when tick labels differ in height.
- The checks do not judge meaning or balance. Look at the PNG after each build.
- Run it from the top of the repository as `uv run --locked --group paper python <path to build_page.py> <output folder>`.
