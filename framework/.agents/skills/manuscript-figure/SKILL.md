---
name: manuscript-figure
description: Use when planning, generating, editing, or reviewing BioMARL/Teloscope manuscript figures and supplementary figures, including multi-panel figures built from new analyses, mechanism and task schematics, and supplement pages. Gives the paper's house style as built in Figures 1–4 (how a figure is organized into rows and panels, page-point layout, whitespace and panel placement, panel letters, type sizes, axes, keys, palette, schematic marks, clearance rules, automatic layout checks) and README and manifest hygiene. Use alongside the visualization skill for plotting helpers, the config-illustration skill for task configuration panels, and the mechanism-illustration skill for cell-rule drawings.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Manuscript Figure

Use this skill to plan and build a paper figure once the scientific content is known. It applies to any coding agent (Claude Code, Codex or another). The skill folder lives in `.agents/skills/` and is linked from `.claude/skills/`, so edit it in one place. Paths are relative to this file. The paper's figure code lives in the `paper/` folder at the top of the repository.

New main and supplementary figures should look like Figures 1–4. A supplementary figure built from a further analysis is a composed figure in the style of Figures 1–3, so most of this skill describes those. Two reference files hold the detail:

- [Laying out a composed figure](layout.md): the page-point method, measurements from Figures 1–3, letter placement, and a tested template. Read it before building or rearranging a multi-panel figure.
- [How Figures 1–3 are organized](figure_anatomy.md): what each row of each figure argues, patterns to reuse, and which form to use for which kind of analysis. Read it before planning rows.

## Reference implementations

| For | Read |
| --- | --- |
| A figure of plots and schematics drawn by one generator | Figure 2: [README](../../../../paper/main_figures/figure2/README.md), [layout](../../../../paper/main_figures/figure2/layout.py), [generator](../../../../paper/main_figures/figure2/generate.py), [plot annotations](../../../../paper/main_figures/figure2/population_size.py), [schematics](../../../../paper/main_figures/figure2/schematics.py), [shared marks](../../../../paper/main_figures/figure2/artwork.py), [composer](../../../../paper/main_figures/figure2/assemble.py) |
| A figure assembled from panels made by separate scripts and runtimes | Figures 1 and 3: READMEs ([1](../../../../paper/main_figures/figure1/README.md), [3](../../../../paper/main_figures/figure3/README.md)), layouts ([1](../../../../paper/main_figures/figure1/manuscript.py), [3](../../../../paper/main_figures/figure3/manuscript.py)), [build script](../../../../paper/main_figures/build_manuscript.py), [composer](../../../../paper/main_figures/manuscript_pdf.py) |
| A grid of cell-rule drawings | Figure 4: [composer](../../../../paper/supplement_analyses/survey_mechanisms/survey_figure.py), [drawings and layout checks](../../../../paper/supplement_analyses/survey_mechanisms/mechanism_grid.py) |
| One A4 sheet per task or analysis | [Supplement generator](../../../../paper/supplement_analyses/survey_mechanisms/generate.py) and its [page furniture](../../../../paper/supplement_analyses/survey_mechanisms/common.py) |
| Glyphs, arrows, type setup | [Shared diagram library](../../../biomarl/viz/task_diagram.py). Add a missing glyph here instead of open-coding it in one figure |

## Plan the figure as an argument

Decide the rows before writing any plotting code. Write the plan as one line per row, and put it in the figure's README.

- **A row is one step of the argument.** Rows read left to right and the page reads top to bottom. Figures 1–3 have three or four rows of two to five panels.
- **Fill a row before starting another.** Put as many panels in a row as fit at their proper sizes, and add a row only when the one above is full. A figure with only a few panels is one row, narrower than the full width if need be. Where a step of the argument is too short to fill a row, let the next step begin in the same row.
- **Open each row with a drawing** that says what is being asked or compared: a task sketch, a comparison schematic, a summary of a mechanism. Follow it with the evidence, and end with the most reduced statement (a fit, a model, a slice through a map).
- **Introduce a task in a fixed order:** an idealized sketch of the goal, then the cell's observations, actions and reward, then rollouts or trajectories, then response functions and models.
- **Pair a drawn claim with the plot that tests it,** side by side, in the same colors and the same nouns.
- **Repeat a form to invite comparison.** Panels that show the same kind of quantity share axes size, limits, ticks and x label. Set a family of them on one grey band with a single group title.
- **One idea per panel.** A panel answers one question. Each panel gets a letter, including panels inside a band.
- **Data plots are small and uniform. Schematics take the room they need** and set the row height.
- **Choose each panel's form from what Figures 1–3 already use** ([table](figure_anatomy.md#choosing-a-form-for-a-new-analysis)). A reader should meet a response function, a count trajectory or a signal-space map in the form they saw in the main figures.

## Show, do not tell

- Draw the mechanism or result. Use words only for what a drawing cannot carry: an italic verb on an action, a short noun on an object, a heading of a few words per panel, and a caption line under a drawing that states what happens (“Crowding shuts off recruitment”, “secA pulls toward nearby cells”).
- A schematic must explain the general behavior on its own. Start from the complete policy or analysis, including the base rule, and draw what a cell senses and which action that changes. A drawing of one tested feature is insufficient for a main figure.
- Verify every drawn interaction and every plotted quantity against its source (symbolic policy, registered equation, saved configuration, intervention result) before polishing. Read displayed parameters from the saved configuration and fail the build if they differ from what the drawing assumes, as the [Figure 2L reward](../../../../paper/main_figures/figure2/schematics.py) does.
- Say in the README which panels are illustrations and which are computed.
- For what a mechanism drawing should contain, the misreadings to avoid and the naive-reader test, use the [mechanism-illustration skill](../mechanism-illustration/SKILL.md).

## Page and type

| Item | Value |
| --- | --- |
| Composed figure page | At most 540 pt (7.5 in) wide and 648 pt (9 in) tall. These are limits. The height is whatever the content needs, and a figure with few panels may be narrower than the limit. Main figures share one page width of 540 pt: Figures 1 and 3 fill it, and the 459.7 pt Figure 2 artboard and the 517 pt Figure 4 grid are centered on it |
| Supplement sheet | A4 portrait, 8.27 × 11.69 in |
| Font | Helvetica throughout. Call `task_diagram.apply_style()`. Run `scripts/setup_matplotlib_helvetica.py` if bold does not render |
| Panel letter | 12 pt bold black capital in Figures 1–4 and in new composed figures |
| All other text in a composed figure | 6 pt regular: panel headings, axis labels, tick labels, keys, direct labels, captions, callouts. Lines of a block are 7.2 pt apart |
| Exceptions | Strip title on the letter line 7 pt. Main symbol of a reward equation 7.5–8 pt with 5.8–6 pt terms. Incidental nouns inside a drawing 5 pt. Never below 5 pt |
| Weight and slant | Bold only for panel letters, vector symbols and a keyword such as **Task**. Italic for action verbs and math variables |
| Text color | Black in data panels and page annotations. Drawings made with `task_diagram` use its ink `#24323a`. Grey `#626363` for a group title, `#646567` for a reference-level label |
| Figure 4 grid | Every text 6 pt: task title centered over a 1.6 pt rule in the family color, time labels, schematic labels, one-line panel caption and key text. The standalone mechanism grid still draws schematic labels at 5.2 pt and captions at 5.4 pt |
| Supplement sheet | Title 18 pt, subtitle 10 pt, panel letter 18 pt bold black, panel title 10.5 pt, axis text 8.4 pt, page number 7.5 pt |

- Draw everything at final print size on a page-point canvas (origin upper left, y down), so strokes and type are true printer’s points. Never draw large and shrink. Enlarge a Figure 4 drawing for a supplement sheet with `mechanism_grid.canvas(..., zoom=...)` and `enlarge`, never by redrawing it.
- Use the same names, order and colors as the main figure the new figure supports. Read task names and family colors from the task-grid JSON instead of retyping them.

## Layout, whitespace and panel placement

Lay the page out in printer's points from one table, render each panel as an unlettered page of exactly its own size, and add the letters last. [layout.md](layout.md) gives the method, the full measurements and a tested template. The rules that shape the page:

- **No frames, dividers or panel titles in boxes.** Whitespace separates panels. The only grounds are a grey band (`#efefef`, no outline) behind a family of like panels, a dashed box around the contents of a loop (Figure 1F), and a thin box around an inset explanation (Figure 1G).
- **The page is dense.** Neighboring panels sit 4–12 pt apart, ink to ink. Rows sit 12–15 pt apart, and the letters occupy that gap. The page is cropped to the artwork, with about 4 pt at the left and top.
- **A row lines up at the top and at the bottom.** Its letters share one baseline. Wherever possible, the x axes of all its plots sit at the same height, and the lowest line of text in every panel (an x label, a schematic's bottom caption or key line, the last line of an equation) sits on one foot baseline. Plots of different heights therefore share a bottom edge, not a top. Give each row a foot baseline in the layout table. An exception needs a reason, such as a panel that runs into the next row or a filmstrip that fills its slot.
- **The page has a maximum size, not a fixed one.** It is at most 540 pt wide and 648 pt tall. Its height follows the rows, and a small figure may be narrower than the maximum. In a figure of several rows, every row spans the page width.
- **Size panels by content.** Small line plots have axes 36–56 pt wide and 33–43 pt tall. Maps and phase portraits are 42–48 pt squares. Row pitch is 86–101 pt for small plots and 112–141 pt for a row with a large schematic, a filmstrip or a reward block.
- **Fill the row.** If a row ends short of the page width, widen its schematic, enlarge its like axes equally, or move a panel between rows. Do not leave a hole, and do not stretch one plot. If the whole figure is one short row, narrow the page.
- **Rows may interlock.** A tall panel can run down beside the next row's letter line where no letter sits beneath it.
- **Change positions in the layout table only.** A drawing function takes its place from the table and never positions itself relative to a neighbor.

## Panel letters

- Capital `A`, `B`, `C` … in reading order, 12 pt Helvetica Bold, black, with no period or parenthesis and no panel title set beside it in bold.
- Every letter in a row sits on the row's baseline, whatever the height of its panel.
- A letter sits above the upper-left corner of its panel. Its left ink edge is level with the panel's leftmost ink (usually the rotated y label) or up to 6 pt left of it, and never right of it.
- First-column letters share one left ink edge down the page (about 4 pt from the page edge). Place letters by ink edge using the bearing table in [layout.md](layout.md#panel-letters).
- The panel's own first line of text starts 8–14 pt below the letter baseline. Only a grey group title or a 7 pt strip title shares the letter line, starting about 11 pt right of the letter.
- Panel pages are exported unlettered. The letters are added by the composer or the final page render, so panels can be regrouped without redrawing.
- On an A4 supplement sheet the letter is 18 pt bold black. For other compact figures use about 12 pt.

## Words on the figure

- **Panel heading.** One or two 6 pt lines centered over the plot, in sentence case with no period. Name the content (“Rare sensing mutants”, “Symbolic circuit behavior”) or state the finding in the fewest words (“Biphasic function rescues naive circuit”). Color the words that name a series in that series' color.
- **Group title.** Grey, on the letter line, for a band of like panels (“Learned response functions”).
- **Glyph with the heading.** Put the action glyph beside a heading that names an action (the proliferation loop, the death mark, the secretion arrow in Figure 2 A–C), so a plot is tied to the schematic that introduced the action.
- **Axis labels.** Sentence case, one to three words, units in parentheses (“Time (hours)”, “Cells”, “Death probability per hour”). Put the ligand's token cluster beside an axis label that names a ligand (`cytokine` and `signal_axes` in the Figure 2 [marks](../../../../paper/main_figures/figure2/artwork.py)).
- **Direct labels, not legends.** Label each line at its right end in the line's color, in the right gutter. Where lines converge, use a compact key inside an empty part of the axes: a noun title (“Target”, “Circuit”), then 5 pt line swatches with labels. A frameless Matplotlib legend is acceptable for group contours (Figure 3 I–J). Never draw a legend box.
- **Color keys.** A small gradient bar with a noun title and a word at each end (“Low”/“High”, “Early”/“Late”), or a thin colorbar (3.5–6 pt wide) with three ticks beside the last map of a family. One key serves every panel that shares the scale.
- **Events and references.** A black downward triangle above the axes marks a perturbation, with “Perturb” beside it. A grey sideways triangle at the right edge marks a reference level with a grey two-line label. Targets are black dashed lines 0.5–0.6 pt.
- **Sequences.** Circled numerals mark ordered steps in a schematic (Figures 2F and 3F).
- **Callouts.** Left-aligned blocks of two or three lines joined to their target by a 0.45 pt leader ending in a dot (Figure 3G). Put a schematic's symbol key on one line along its bottom edge.
- **Equations.** Set a reward below the configuration it scores, with each term defined beside it. Keep equations free of boxes, tune their size independently of the plot type, and omit an equation that restates an obvious plotted identity.
- **Wording.** Use the same noun for the same thing in the heading, the labels, the key and the README. Split a long label over two lines instead of shrinking it. The action is Divide (Proliferation only as the title of a response-function plot). Births minus deaths is Growth rate, with the axis ∆ Population. Multiples are written with × (2×, “A signal (×)”), not x or fold.

## Data panels

- Left and bottom spines only. No grid, no minor ticks, no plot title set by Matplotlib, transparent axes patch.
- Two or three labeled ticks per axis, at round values that bracket the data (0 and 2, 0 and 0.5, 10 20 30). Format percentages and trim trailing zeros where the neighbors do.
- Style with `plotting.conform_style(ax, font_size=6, major_tick_length=2.5)` after plotting, then hide the top and right spines and the grid. Set the stroke and pad through `rcParams` before creating axes, as the template in [layout.md](layout.md#template) does.
- **Axes and ticks.** The default for panels of this size is 0.5 pt spines, ticks 0.5 pt wide and 2.5 pt long, and 2 pt between a tick and its label. The axes are then a step lighter than the data lines. Every data panel of Figures 1–3 and the supplementary figures uses this setting, which `plotting.SPINE_WIDTH` and `plotting.TICK_LENGTH` hold and `plotting.conform_style` applies (standardized on 2026-11-30; measured in the built PDFs on 2026-12-04). Do not override it in a panel.
- **Lines.** 0.65–0.7 pt for a family of curves or a long noisy trace, 0.8–0.9 pt for a two-series comparison, 1.0 pt for a single model curve. Zero lines are grey 0.4 pt. Reference diagonals are dotted.
- **Replicates.** Join paired units with grey lines (`#b8bec2`, 0.4 pt, small markers) and overlay the mean in black with a 95% interval. State what was measured, in how many worlds or buds, and what the interval is, in the README and the legend.
- **Maps.** Square axes with equal ranges. A diverging scale is centered on zero and shared by every map of the family. Mark bins without support in light grey. Draw a slice shown elsewhere as a dashed line on the map.
- **Filmstrips.** Frames share one crop and one field scaling, sit in a grid with thin gaps, and carry “t = N” at the upper right.
- Set axis limits deliberately. Sort numeric bins by value before joining them with a line.

## Color

A supplementary figure inherits the colors of the main figure it supports. Import them from that figure's module instead of retyping hex values.

| Meaning in Figures 1–3 | Color | Defined in |
| --- | --- | --- |
| Cell type A, cell type B | Fills cyan `#a1dcea`, mauve `#e6c5df`. Label text `#4ab2d5`, `#b377a4` | `task_diagram.CELL_FILLS`, Figure 2 `artwork.BLUE`, `PINK` |
| An unspecified cell | Pale grey body `#e9eef0`, outline `#a5b0b6`, off-center nucleus `#dbe2e7` | `fig1_cell_ligands/draw.py` |
| Framework ligand channels c₁, c₂, c₃ | `#51b07a`, `#9a53a1`, `#e9a423` | `fig1_cell_ligands.draw.CHANNELS` |
| Cytokine or A signal tokens, B signal tokens | Green `#aad7a8` with edge `#63b970`, red `#b53029` | Figure 2 `artwork.ligand` |
| Naive circuit, mutant-trained circuit | Purple `#9972b0`, teal `#0f7a70` (also its biphasic response and the sensing-mutant condition). Red is kept for the B signal, density and positive growth | Figure 2 `artwork.NAIVE`, `MUTANT`, `BIPHASIC` |
| Target size 4, 8, 12, 16 | Cyan to magenta `#7fd1ed`, `#92a3cf`, `#a581b9`, `#c779b3` | Figure 2 `population_size.TARGET` |
| secA, secD in the protrusion task | Amber `#FFB000`, violet `#8064F4` | `initiation_panels.SHORT_COLOR`, `LONG_COLOR` |
| End, Edge, Interior, Link cells | `#bd6a14`, `#a85068`, `#398465`, `#326c9c` | `lattice_link_protection.GEOMETRY_COLORS` |
| Daughter, dying, other lattice cells | Green `#bfe3cf`/`#2e9360`, charcoal `#f4f5f7`/`#4a525c`, grey `#e6e8ec`/`#aab1bb`. Blue and red are kept for steering direction in Figure 3F, and amber and violet for secA and secD | `turnover_schematic.py` |
| Individual reward, population reward | `#A74810`, `#245A91` | `figure1/policy_training/draw.py` |
| Regulatory links in a circuit (Figures 1B, 1J, 2P, 4B) | The color of the ligand or observation whose influence the link conveys, with an arrowhead to activate and a flat bar to inhibit. A link starts on a token of that ligand. A link that names no ligand is black (Figure 1A). Color never encodes the sign alone | `turing.ACT`, `INH`, `LINK`, Figure 2 `schematics.reciprocal_model` |

| Shared palette of the diagram library and Figure 4 | Color |
| --- | --- |
| Ink (outlines, black arrows, text) | `#24323a` |
| Muted (secondary labels, reference lines) | `#485963` |
| Schematic panel background | `#f3f4f5`, no frame |
| Cell types | cyan `#a1dcea`, mauve `#e6c5df`, gold `#edc17e` (targets, stroma), grey `#e4eaec` (stem cells, unassigned) |
| Secreted ligands | A red circle `#ce6453`, B blue diamond `#6487c0`, C green triangle `#64a861`, D ochre square `#d6a047`. These follow the glow of each field in the rollout frames |
| External cue | `#c08a2b` |
| Policies in data plots | neural `#175b80`, symbolic `#875496`, literature `#8a8f94` |

- A thing keeps its color everywhere: its glyph, its curve, the words that name it in a heading or a direct label, and the arrows it sends.
- An ordered condition (target size, parameter scale, training time) takes steps along one ramp. Unordered groups take distinct hues.
- Scales: diverging blue–white–red centered on zero for a signed response, cream to dark red for a probability or a density, pale orange to brown for a parameter ramp.
- In cell-rule drawings, letters A–D name ligands only. Never write a letter on a cell there. Tell cell types apart by color and name roles in words (Stem, Shell, Spot, Core), and state in the legend that ligand letters are task-specific. Figures 1–3 name cell types A and B and name ligands c₁–c₃, cytokine, A and B signal, or secA and secD. Keep the naming of the figure you extend.

## Schematic marks

- **Cells.** Flat filled discs with a 0.6 pt ink outline (0.45 pt for small cells in a tissue). Figure 4 cells have no gradients, shadows or nuclei. The pale two-tone cell with a nucleus is reserved for an unspecified cell in framework drawings (Figures 1D, 1J, 2F).
- **Ligand pools.** Draw a released pool as a cloud of three tokens (`signal_cloud`; two where space is tight) and a single token where the mark names the ligand in a key or label. Tokens are 3.3–3.8 pt, balanced across shapes by the library, and never touch one another. Keep neighboring pools of different ligands visibly apart.
- **Pool labels.** Put the ligand letter beside every pool (`mechanism_grid.cloud(..., label=side)`), and always where the panel refers to the ligand by name. Omit it only where adjacent words already name the ligand (“D, broad”, “D slope”).
- **Signal reach.** `field_halo` shades the field of a ligand in the tissue, fading to the edge. Draw a halo only where position in that field or its range does work in the mechanism: a cell moves along it, a cell’s fate depends on being inside it, the side it arrives from matters, or a local ligand is set against a broad one. Where only the level of a ligand matters, draw its tokens alone. Where a cell compares levels or slopes, draw a concentration profile instead.
- **Halo placement and size.** Center the halo on the ligand’s source. If the producing cells are drawn in the tissue, the halo encloses them and needs no tokens. If the producer is a single cell at the far end of a secretion arrow, the halo surrounds the pool at the arrow’s tip. Draw each ligand’s field once per panel, where the response to it is shown. The radius gives the range (diffusion over decay): about 5.5–6.5 pt around a pool for a local ligand and 8.5 pt or more for a broad one, and in a nested pair the shorter-range ligand is the inner halo. Opacity carries no meaning. `mechanism_grid.halo` sets it from the radius so that small halos stay visible. Name the range in words as well (“A, local”, “D, broad”), because readers did not read halo size alone as range.
- **Producers and sources.** Show which cells make each ligand: a black secretion arrow from the producer, or a halo that encloses the producers and the pool. Name non-obvious cells in words (Base, Stem, Active neighbor).
- **Actions.** Black notched arrows (`dart`) with an italic verb beside the shaft. Standard stroke 0.7 pt with a 4.3 pt head, light 0.6 pt with 3.7 pt, heavy 0.85 pt with 4.9 pt. Dashed arrows show tissue motion.
- **Arrowheads.** Every arrowhead in a figure is the notched head of Figure 1: wings 0.4 of the head length to each side and a notch 0.3 of it deep. This covers action glyphs, plot annotations and streamlines as well as schematic arrows. Use `dart` on a page-point canvas, `dart_head` where a drawing supplies its own shaft (an arc, an elbow, a striped stem), and `dart_patch` or the `Dart` arrow style on data axes and for `streamplot`. Do not use Matplotlib’s `-|>` or `->` styles or a plain triangle. The rule is about the shape: size each head for its own arrow, and when replacing a triangle keep roughly the area it covered. Event markers above an axis (the “Perturb” triangle) and inhibition bars are not arrowheads and keep their own marks.
- **Regulation.** An arrow in the regulating ligand’s color activates. A flat bar (`tee`) inhibits. A regulator ends about 2 pt short of the shaft it regulates, lands mid-shaft away from arrowheads, and approaches roughly perpendicular to that shaft.
- **Surface ligands.** A 4.4 pt membrane stalk with a 2.7 pt hollow square tip. Leave at least 3 pt between the tip and any arrow that starts above it.
- **Concentration profiles.** A 0.9 pt curve in the ligand color over a 0.4 pt muted baseline.
- **Keys.** Put the symbol key in an unused grid slot or a thin strip: ligand tokens, cell discs, “Ligand activates”, “Ligand inhibits”, italic “Verb” for a cell action.
- **Icon tiles.** For a strip of small drawings (Figure 3A), give every tile the same height, heading baseline and caption baselines, use one stroke (0.85 pt), and equalize the white space between the ink of neighboring tiles, as `space_panel_linework` does in the [Figure 3A generator](../../../../paper/main_figures/fig3a_spatial_mechanics/draw_schematics.py).

## Clearance rules

These are enforced by `mechanism_grid.problems(fig)`, which every schematic build should call through `check_text(fig)` after saving. The [Figure 1 I–J drawing](../../../../paper/main_figures/figure1/population_size/schematics.py) shows the call from outside the Figure 4 code.

- Every label stays inside its panel and clear of other labels.
- No line, arrow or token touches text (0.5 pt minimum).
- An inhibition bar keeps 2.4 pt from every other line, arrowhead, token and cell outline.
- An arrow or bar end keeps 2.6 pt from ligand tokens and stalk tips, so marks do not read as one continuous line when zoomed out.
- Tokens keep 0.5 pt from each other.
- Avoid crossings. Where one line must pass over another, the drawing functions add a casing in the background color that opens a gap in the line beneath.

Add a rule to `problems` when a reviewer finds a new kind of crowding, then fix every panel it flags. Do not fix one panel by eye and leave the rest.

## Supplement sheets

Use a sheet, not a composed figure, when each task or analysis gets its own page in a series.

- Give each sheet a title and one-sentence subtitle, a family tag (`common.family_tag`), then lettered panels. Open with the evidence a reader can see (rollout frames, the enlarged main-figure schematic), then the quantitative tests of it.
- Plots use `common.axis`: no grid, no top or right spines, direct labels at line ends instead of legends, paired worlds joined by grey lines, means with 95% intervals.
- State what was measured, in how many worlds, and what the interval is, in the page text or legend.

## Workflow

1. Write the row plan and the layout table ([layout.md](layout.md)). Run the layout check before drawing anything.
2. Draw each panel from its scientific source. Reuse the original analysis plotter or its saved arrays, and assert the shapes, run IDs or hashes the panel depends on.
3. Build with the repository interpreter, e.g. `env PYTHONPATH=<repo> .venv/bin/python <script>.py`, exporting the lettered page as PDF and 400 dpi PNG, each panel as an unlettered PDF, and schematics as editable SVG.
4. Run the layout checks and fix every reported problem.
5. Open the PNG and inspect it at print size and enlarged, using the review list below. Checks catch crowding, not meaning: confirm that each arrow lands on the thing it regulates and that the drawing reads without its caption.
6. When a shared drawing changes, rebuild every figure that reuses it (standalone grid, combined figure, supplement) and confirm the file times.
7. A generator that refuses to build because an input is stale is protecting the figure. Refresh the input or report it. Do not bypass the guard.

### Review list

- Rows read as steps of one argument, and each opens with a drawing.
- Letters in a row share a baseline, first-column letters share a left edge, and no letter touches panel ink.
- Like panels share axes size, limits and ticks.
- In each row the x axes sit at one height and the lowest lines of text sit on one baseline, or the exception has a stated reason.
- The page is within 540 × 648 pt and no taller or wider than its content needs.
- Each row is full before the next begins. No hole in a row and no ragged right edge that a wider panel could close.
- Every text is 6 pt Helvetica apart from the listed exceptions, and none is clipped by its page.
- No legend box, grid, frame, bold heading or default Matplotlib color.
- Each line is labeled in its own color, and each color means the same thing in every panel and in the main figure.
- Ticks are few and round, and every panel uses the same spine weight and tick length. Keys and labels sit clear of the data.
- The figure matches Figures 1–3 when the two PNGs are viewed side by side at the same scale.

## Files, README and manifest

- Keep a figure's layout, generator, composer, panels and outputs in one folder: `paper/main_figures/<figure>/` for a main figure, the analysis folder under `paper/supplement_analyses/` for a supplementary one.
- Use underscore-style names, for example `biophysics_machinery_functions`, to simplify later find-and-replace. Name panel pages `<stem>_<letter>.pdf` in `panels/` and unlettered groups `<stem>_A_D.pdf`.
- Save the page as PDF and PNG, and schematics also as editable SVG (`svg.fonttype: none`).
- Write a README beside the figure, modeled on the [Figure 2 README](../../../../paper/main_figures/figure2/README.md): links to the page, the preview and the panels; a table with one row per panel giving its generator and inputs (run IDs, seeds, saved arrays) and what the panel draws; the rebuild command; and where the layout and shared marks live.
- Register the figure in a manifest. Main figures go in `paper/figures_manifest.md` of the experiments checkout. Survey and supplement figures go in its `paper/survey_figures_manifest.md`, which this repository links as `paper/figures_manifest.md`. Use absolute paths there for the PNG, PDF and generating script. List the composer, the drawing module, the shared library, the inputs each panel reads, and the rebuild command.
