---
name: manuscript-figure
description: Use when planning, generating, editing, or reviewing BioMARL/Teloscope manuscript figures and supplementary figures, including multi-panel figures built from new analyses, mechanism and task schematics, and supplement pages. Gives the paper's house style as built in Figures 1–5 (how a figure is organized into rows and panels, page-point layout, whitespace and panel placement, panel letters, type sizes, axes, keys, palette, schematic marks, clearance rules, automatic layout checks) and README and manifest hygiene. Use alongside the visualization skill for plotting helpers, the config-illustration skill for task configuration panels, and the mechanism-illustration skill for cell-rule drawings.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Manuscript Figure

Use this skill to plan and build a paper figure once the scientific content is known. It applies to any coding agent (Claude Code, Codex or another). The skill folder lives in `.agents/skills/` and is linked from `.claude/skills/`, so edit it in one place. Paths are relative to this file. The paper's figure code lives in the `paper/` folder at the top of the repository.

New main and supplementary figures should look like Figures 1–5. A supplementary figure built from a further analysis is a composed figure in the style of Figures 1–3, so most of this skill describes those. Figure 4 adds a grid of rollouts and rows of numbered steps. Figure 5 is a single schematic without panels.

Two reference files hold the detail:

- [Laying out a composed figure](layout.md): the page-point method, measurements from the main figures, letter placement, and a tested template. Read it before building or rearranging a multi-panel figure.
- [How Figures 1–5 are organized](figure_anatomy.md): what each row of each figure argues, patterns to reuse, and which form to use for which kind of analysis. Read it before planning rows.

## Reference implementations

| For | Read |
| --- | --- |
| A figure of plots and schematics drawn as one page (the default) | Figures 1, 2 and 3: READMEs ([1](../../../../paper/main_figures/figure1/README.md), [2](../../../../paper/main_figures/figure2/README.md), [3](../../../../paper/main_figures/figure3/README.md)), layout tables ([1](../../../../paper/main_figures/figure1/page_layout.py), [2](../../../../paper/main_figures/figure2/page_layout.py), [3](../../../../paper/main_figures/figure3/page_layout.py)), builds ([1](../../../../paper/main_figures/figure1/build_page.py), [2](../../../../paper/main_figures/figure2/build_page.py), [3](../../../../paper/main_figures/figure3/build_page.py)), drawings ([1](../../../../paper/main_figures/figure1/opening.py), [2](../../../../paper/main_figures/figure2/ratio_drawings.py), [3](../../../../paper/main_figures/figure3/protuberance_drawings.py)), [marks of Figure 2](../../../../paper/main_figures/figure2/artwork.py) |
| A grid of rollouts, and mechanisms as rows of numbered steps | Figure 4: [README](../../../../paper/main_figures/figure4/README.md), [layout](../../../../paper/main_figures/figure4/page_layout.py), [build](../../../../paper/main_figures/figure4/build_page.py), [drawings](../../../../paper/main_figures/figure4/survey_drawings.py) |
| A schematic without panels | Figure 5: [README](../../../../paper/main_figures/figure5/README.md), [layout](../../../../paper/main_figures/figure5/cycle_layout.py), [build](../../../../paper/main_figures/figure5/build_page.py), [drawings](../../../../paper/main_figures/figure5/cycle_drawings.py) |
| Page helpers and layout checks | [page.py](../../../../paper/main_figures/page.py), shared by the main figures and Extended Data Figs. 1 and 4 |
| A figure assembled from panels made by separate scripts | Extended Data Fig. 5: [build](../../../../paper/supplement_analyses/s_bud/assemble.py). Extended Data Fig. 4: [build](../../../../paper/supplement_analyses/s_spatial_optimization/draw.py), which stamps panels onto a drawn page. Both use the [composer](../../../../paper/main_figures/manuscript_pdf.py) |
| Cell-rule drawings | [Drawings and layout checks](../../../../paper/supplement_analyses/survey_mechanisms/mechanism_grid.py) of the survey mechanisms |
| One A4 sheet per task | [Supplement generator](../../../../paper/supplement_analyses/survey_mechanisms/generate.py) and the [page kit](../../../../paper/supplement_analyses/survey_mechanisms/pages/kit.py) of the task sheets |
| Glyphs, arrows, type setup | [Shared diagram library](../../../biomarl/viz/task_diagram.py). Add a missing glyph here instead of open-coding it in one figure |

## Plan the figure as an argument

Decide the rows before writing any plotting code. Write the plan as one line per row, and put it in the figure's README.

- **A row is one step of the argument.** Rows read left to right and the page reads top to bottom. Figures 1–3 have three or four rows of two to six panels. In Figure 4 each mechanism is one panel that fills a row.
- **Fill a row before starting another.** Put as many panels in a row as fit at their proper sizes, and add a row only when the one above is full. A figure with only a few panels is one row, narrower than the full width if need be. Where a step of the argument is too short to fill a row, let the next step begin in the same row.
- **Open each step of the argument with a drawing** that says what is being asked or compared: a task sketch, a comparison schematic, a summary of a mechanism. Follow it with the evidence, and end with the most reduced statement (a fit, a model, a slice through a map). A row that continues the step above it may open with data (Figures 1J, 2K and 3G).
- **Introduce a task in a fixed order:** an idealized sketch of the goal, then what the cells can sense and do, then rollouts or trajectories, then response functions and models. Figure 3 A–C is the model: A states the task in one sentence over a start and a goal, B draws only the capabilities this task uses, C shows the trained cells doing it. Figures 1 F–I and 2 E–G follow the same order. Rates, equations and unused capabilities go to the supplement.
- **A first panel may pose the question** the figure answers (Figure 2A) or state the whole problem (Figure 1A).
- **Number the steps of a procedure or a mechanism,** and carry the same numerals into the example (the four steps of Figure 1 B–E and the step titles over F–O).
- **Show what a step does by leaving it out.** Each mechanism of Figure 4 ends with the same tissue without its key step, under a grey heading (“Without uptake”).
- **Pair a drawn claim with the plot that tests it,** side by side, in the same colors and the same nouns.
- **Repeat a form to invite comparison.** Panels that show the same kind of quantity share axes size, limits, ticks and x label. Put them side by side and head each with what differs (Figures 1 J–M and 2 H–I). Do not set them on a grey band.
- **One idea per panel.** A panel answers one question. Each panel gets a letter.
- **Data plots are small and uniform. Schematics take the room they need** and set the row height.
- **Choose each panel's form from what the main figures already use** ([table](figure_anatomy.md#choosing-a-form-for-a-new-analysis)). A reader should meet a response function, a count trajectory or a signal-space map in the form they saw in the main figures.

## Show, do not tell

- Draw the mechanism or result. Use words only for what a drawing cannot carry: an italic verb on an action, a short noun on an object, a heading of a few words per panel, and a caption line under a drawing that states what happens (“Crowding shuts off recruitment”, “secA pulls toward nearby cells”).
- A schematic must explain the general behavior on its own. Start from the complete policy or analysis, including the base rule, and draw what a cell senses and which action that changes. A drawing of one tested feature is insufficient for a main figure.
- Verify every drawn interaction and every plotted quantity against its source (symbolic policy, registered equation, saved configuration, intervention result) before polishing. Read displayed parameters from the saved configuration and fail the build if they differ from what the drawing assumes, as `configuration` of [Figure 3B](../../../../paper/main_figures/figure3/protuberance_drawings.py) and `read_configuration` of [Figure 2F](../../../../paper/main_figures/figure2/ratio_drawings.py) do.
- In a main figure, show what a simulation produced as rendered frames, as plots, or as a drawing of its saved cell positions (Figures 3C, 2B and 4C). Never invent an outcome.
- Say who does what. The color of a cell states whose capability is drawn, and a neutral cell stands for either type (Figure 3B). Check this against the saved configuration, not against an earlier drawing.
- Take the cells of a drawn tissue from a simulation, a saved scene or the model that the panel reports (Figures 1B, 3 A and D–F, 4 B–C). Where only a generic tissue is needed, pack its cells irregularly (Figure 4D). Draw a regular lattice only where the task starts from one or the analysis was run on one.
- Say in the README which panels are illustrations and which are computed.
- For what a mechanism drawing should contain, the misreadings to avoid and the naive-reader test, use the [mechanism-illustration skill](../mechanism-illustration/SKILL.md).

## Page and type

| Item | Value |
| --- | --- |
| Composed figure page | At most 540 pt (7.5 in) wide and 648 pt (9 in) tall. These are limits. The height is whatever the content needs, and a figure with few panels may be narrower than the limit. Figures 1–4 share one page width of 540 pt. Figure 5, one schematic, is 337 pt wide |
| Supplement sheet | A4 portrait, 8.27 × 11.69 in |
| Font | Helvetica throughout. Call `task_diagram.apply_style()`. Run `scripts/setup_matplotlib_helvetica.py` if bold does not render |
| Panel letter | 12 pt bold black capital. A figure of one schematic has none (Figure 5) |
| All other text in a composed figure | One size throughout: 7 pt regular where it fits (Figures 1–5 and Extended Data Fig. 4), otherwise 6 pt (the other Extended Data figures). This covers panel headings, axis labels, tick labels, keys, direct labels, captions and callouts. Lines of a block are 1.2 × the size apart (8.4 or 7.2 pt) |
| How to get 7 pt | Lay the page out in design units with 6-unit type and print at 7/6 (`ZOOM` in the layout table, `page.setup`). Positions, drawings and data axes grow with the zoom. Strokes, ticks and markers keep their point sizes. Other sizes in this skill are printed points unless they are said to be units |
| Exceptions | Mathematics. The main symbol of a reward may be larger than the text, and its terms smaller (Figures 1F and 2F). Never print text below 5 pt |
| Weight and slant | Bold only for panel letters, vector symbols and a keyword such as **Task**. Italic for action verbs and math variables |
| Text color | Black in data panels and page annotations. Drawings made with `task_diagram` use its ink `#24323a`. Grey `#626363` (`page.GREY`) for a group or step title, and `#7c838a` for the heading of a case without its key step (Figure 4) |
| Figure 4 | Every text 7 pt. In A, the group name over a rule in the group's color, then the task name on two centered lines, and a key on one line below the frames. In B–D, a first line with the task at the left and the key at the right, then a numbered heading above and a caption of one or two lines below each drawing |
| Supplement sheet | Task sheets (`kit.py`): title 18 pt, group name 9 pt, panel letter 12 pt bold black, section heading 7 pt over a 0.5 pt rule, page number 7.5 pt, all other text 6 pt. First and last sheets (`common.py`): title 18 pt, subtitle 10 pt, panel letter 18 pt, panel title 10.5 pt, axis text 8.4 pt |

- Draw everything at final print size on a page-point canvas (origin upper left, y down), so strokes and type are true printer’s points. Never draw large and shrink. Enlarge a cell-rule drawing for a supplement sheet with `mechanism_grid.canvas(..., zoom=...)` and `enlarge`, never by redrawing it.
- Use the same names, order and colors as the main figure the new figure supports. Read task names and family colors from the task-grid JSON instead of retyping them.

## Layout, whitespace and panel placement

Lay the page out in printer's points from one table, render each panel as an unlettered page of exactly its own size, and add the letters last. [layout.md](layout.md) gives the method, the full measurements and a tested template. The rules that shape the page:

- **No frames, dividers or panel titles in boxes.** Whitespace separates panels. Do not put a grey band behind a family of panels. The only boxes are thin ones around a card or a simulation (Figures 1A, 1D and 5), a colored one that marks the tasks explained below (Figure 4A), a dashed one around the contents of a loop (Extended Data Fig. 1E), a thin one around an inset explanation (Extended Data Fig. 1G), and a thin labeled one that ties panels to another figure (Extended Data Fig. 4 F–H). On a dense supplement page, head each group of rows with an underlined line of text.
- **The page is dense.** Neighboring panels sit 6–14 pt apart, ink to ink, which holds the letter gutter. The lowest text of a row ends 8–18 pt above the next letters, or above the step title over them. The page is cropped to the artwork, with about 4 pt at the left and top.
- **A row lines up at the top and at the bottom.** Its letters share one baseline. Wherever possible, the x axes of all its plots sit at the same height, and the lowest line of text in every panel (an x label, a schematic's bottom caption or key line, the last line of an equation) sits on one foot baseline. Plots of different heights therefore share a bottom edge, not a top. Give each row a foot baseline in the layout table. An exception needs a reason, such as a panel that runs into the next row or a filmstrip that fills its slot.
- **The page has a maximum size, not a fixed one.** It is at most 540 pt wide and 648 pt tall. Its height follows the rows, and a small figure may be narrower than the maximum. In a figure of several rows, every row spans the page width.
- **Size panels by content.** At 7 pt type, line plots have axes 49 × 42 pt (Figure 1 J–O) or 51 × 57 pt (Figure 2), maps are 57 pt squares, and the plots of Figure 3 G–I are 72 pt tall and 58–107 pt wide. Row pitch is 114–134 pt in Figure 1, 126 pt in Figure 2, 145–163 pt in Figure 3, whose rows hold drawings and a filmstrip, and 110 pt in Figure 4 B–D.
- **Balance the rows.** Plots should not be much larger in one row than in the next. Give spare width to the drawings.
- **Use the white space inside a drawing.** Spread callouts over the full height of their panel at even spacing (Figure 3F), and close a wide gap between two halves of one panel, then center the panel in its slot (Figure 3B). A wide empty column reads as a border between panels.
- **Fill the row.** If a row ends short of the page width, widen its schematic, enlarge its like axes equally, or move a panel between rows. Do not leave a hole, and do not stretch one plot. If the whole figure is one short row, narrow the page.
- **Rows may interlock.** A tall panel can stand beside two rows (Figure 1A beside B–E), or run down beside the next row's letter line where no letter sits beneath it.
- **Change positions in the layout table only.** A drawing function takes its place from the table and never positions itself relative to a neighbor.

## Panel letters

- Capital `A`, `B`, `C` … in reading order, 12 pt Helvetica Bold, black, with no period or parenthesis and no panel title set beside it in bold.
- Every letter in a row sits on the row's baseline, whatever the height of its panel.
- A letter stands to the left of its panel’s content, in a gutter of its own. Its left ink edge is 10–11 pt left of the panel’s leftmost ink, usually the rotated y label (Figures 2 and 3), and 17 pt in Figure 4. This holds for supplementary figures too.
- If a row has no spare width, move the letter and keep the plots at their size. It may stand above the end of the neighboring panel (Figure 2 B–E) or above the upper left corner of its own (Figure 1 F–O), clear of all ink.
- First-column letters share one left ink edge down the page (3–4 pt from the page edge). Place letters by ink edge using the bearing table in [layout.md](layout.md#panel-letters).
- A heading may share the letter line if it stands clear of the letter (Figure 3 and Figure 1 F–O). Otherwise start the headings 10–13 pt below the letter baseline (Figures 2 and 4 and Figure 1 A–E). Use one choice for a whole row, and for a whole figure where you can.
- The letter line is for headings. A color key or symbol key placed there reads as the panel's title, so put it at the foot of the panel. Where a panel fills a row, its key may stand at the right end of the first line, opposite the title (Figure 4 B–D).
- Panel pages are exported unlettered. The letters are added by the composer or the final page render, so panels can be regrouped without redrawing.
- A title over several panels stands on a line of its own above their letters, with a thin grey rule to the end of the last panel (the step titles of Figure 1).

## Words on the figure

- **Panel heading.** One or two lines centered over the plot, in sentence case with no period. Name the content (“Rare sensing mutants”, “Symbolic circuit behavior”) or state the finding in the fewest words (“Biphasic function rescues naive circuit”). Color the words that name a series in that series' color.
- **Group title.** Grey, on the letter line, and only when a set of panels needs one name that their headings do not give. It has no band behind it.
- **Glyph with the heading.** Put the action glyph beside a heading that names an action (the proliferation loop, the death mark, the secretion arrow, as in Figures 1 J–L and 2C), so a plot is tied to the schematic that introduced the action.
- **Axis labels.** Sentence case, one to three words, units in parentheses (“Time (hours)”, “Cells”, “Death probability per hour”). An axis label that names a ligand carries words only, with no ligand mark beside it (Figures 1 and 2).
- **Direct labels, not legends.** Label each line at its right end in the line's color, in the right gutter. Where lines converge, use a compact key inside an empty part of the axes: a noun title (“Target”), then short line swatches with labels (Figure 1J). A one-line key above the axes is acceptable for group contours (Figure 3H), but name each cloud directly where there is room (Figure 3I). Never draw a legend box.
- **Color keys.** A small gradient bar with a noun title and a word at each end (“Low”/“High”, “Early”/“Late”), or a thin colorbar (3.5–6 pt wide) with three ticks beside the last map of a family. One key serves every panel that shares the scale. A key that belongs to a whole drawing goes on the row’s foot line, centered under the drawing (Figure 3 E, F).
- **Events and references.** A black downward triangle above the axes marks a perturbation, with “Perturb” beside it or “Perturbations” above several (Figures 1I and 1O). Targets are black dashed lines 0.5–0.6 pt.
- **Sequences.** Circled numerals mark ordered steps (`page.step`; Figures 1 B–E, 3E and 4 B–D).
- **Callouts.** Left-aligned blocks of two or three lines joined to their target by a 0.45 pt leader ending in a dot (Figure 3F). Leaders run level where they can. Put a schematic's symbol key on one line along its bottom edge.
- **Equations.** Set a reward below the task or configuration it scores, with each term defined beside it or in the legend (Figures 1F and 2F). Keep equations free of boxes, tune their size independently of the plot type, and omit an equation that restates an obvious plotted identity.
- **Wording.** Use the same noun for the same thing in the heading, the labels, the key and the README. Split a long label over two lines instead of shrinking it. The action is Divide (Proliferation only as the title of a response-function plot). A cell's proliferation probability minus its death probability is Growth rate on the axis, under the heading Prolif. – death (Figure 1M). It is a per-cell rate, so do not label it ∆ Population. Multiples are written with × (2×, “A signal (×)”), not x or fold.

## Data panels

- Left and bottom spines only. No grid, no minor ticks, no plot title set by Matplotlib, transparent axes patch.
- Two or three labeled ticks per axis, at round values that bracket the data (0 and 2, 0 and 0.5, 10 20 30). Format percentages and trim trailing zeros where the neighbors do.
- Style with `page.finish` (or `plotting.conform_style(ax, font_size=6, major_tick_length=2.5)` on a 6 pt page, then hide the top and right spines and the grid). `page.setup` sets the stroke and pad before any axes are created.
- **Axes and ticks.** The default for panels of this size is 0.5 pt spines, ticks 0.5 pt wide and 2.5 pt long, and 2 pt between a tick and its label. The axes are then a step lighter than the data lines. The data panels of the main figures use this setting, which `plotting.SPINE_WIDTH` and `plotting.TICK_LENGTH` hold and `plotting.conform_style` applies. Do not override it in a panel.
- **Lines.** 0.65–0.7 pt for a family of curves or a long noisy trace, 0.8–0.9 pt for a two-series comparison, 1.0 pt for a single model curve. Zero lines are grey 0.4 pt. Reference diagonals are dotted.
- **Replicates.** Join paired units with grey lines (`#b8bec2`, 0.4 pt, small markers) and overlay the mean in black with a 95% interval. State what was measured, in how many worlds or buds, and what the interval is, in the README and the legend.
- **Maps.** Square axes with equal ranges where both axes show the same kind of quantity. A diverging scale is centered on zero and shared by every map of the family. Mark bins without support in light grey. Draw a slice shown elsewhere as a dashed line on the map. Mark the point of difference between two maps with one arrowhead above the axes (Figure 2L).
- **Filmstrips.** Frames share one crop and one field scaling, sit in a grid with thin gaps, and carry “t = N h” at the upper right in the type size of the figure (Figure 3C). In a survey of tasks, an early frame stands above a late one (Figure 4A).
- Set axis limits deliberately. Sort numeric bins by value before joining them with a line.

## Color

A supplementary figure inherits the colors of the main figure it supports. Import them from that figure's module instead of retyping hex values.

| Meaning in the main figures | Color | Defined in |
| --- | --- | --- |
| Cell type A, cell type B | Fills cyan `#a1dcea`, mauve `#e6c5df`. Label text `#4ab2d5`, `#b377a4` | `task_diagram.CELL_FILLS`, Figure 2 `artwork.BLUE`, `PINK` |
| A cell of the size-control circuits (Figures 1G, 1N and 2A) | Pale grey body `#e9eef0`, outline `#a5b0b6`, off-center nucleus `#dbe2e7` | `fig1_cell_ligands/draw.py` |
| Ligands of the framework drawings, c₁, c₂, c₃ (Figures 1A and 1C) | `#51b07a`, `#9a53a1`, `#e9a423` | `fig1_cell_ligands.draw.CHANNELS` |
| Labels and links of the A signal and B signal (Figures 2F, 2M and 5) | Green `#5db86f`, red `#c7443f` | Figure 2 `artwork.ENTRY` |
| Pools of dots for the cytokine or A signal, and for the B signal (Figures 2A, 2F, 2M) | Green `#aad7a8` with edge `#63b970`, red `#b53029` with a dark edge | Figure 2 `artwork.ligand` |
| Naive circuit, mutant-trained circuit | Purple `#9972b0`, teal `#0f7a70` (also its biphasic response and the sensing-mutant condition). Red is kept for the B signal, density and positive growth | Figure 2 `artwork.NAIVE`, `MUTANT`, `BIPHASIC` |
| Target size 4, 8, 12, 16 | Cyan to magenta `#7fd1ed`, `#92a3cf`, `#a581b9`, `#c779b3` | Figure 2 `population_size.TARGET` |
| secA, secD in the protuberance task | Amber `#FFB000` circle, violet `#8064F4` square | `initiation_panels.SHORT_COLOR`, `LONG_COLOR`, Figure 3 `SIGNALS` |
| A cell that stands for either type (Figure 3B) | Pale grey | Figure 3 `ANY` |
| End, Edge, Interior, Link cells | `#bd6a14`, `#a85068`, `#398465`, `#326c9c` | `lattice_link_protection.GEOMETRY_COLORS` |
| Daughter, dying, other lattice cells | Green `#bfe3cf`/`#2e9360`, charcoal `#f4f5f7`/`#4a525c`, grey `#e6e8ec`/`#aab1bb`. Blue and red are kept for steering direction in Figure 3E, and amber and violet for secA and secD | `turnover_schematic.py` |
| Individual reward, population reward (Extended Data Fig. 1G) | `#A74810`, `#245A91` | `figure1/policy_training/draw.py` |
| An ordinary cell; the target, spot or sentinel; a pathogen (Figure 4 B–D) | Pale orange `#fbd0bd`, blue `#7fb4e6`, magenta `#ea6ddf`, after the colors of the rollout frames in A | Figure 4 `survey_drawings.PALE`, `BLUE`, `PATHOGEN` |
| Killing ligand (Figures 1A and 4D) | Red `#d8372e` stalk with a square tip | Figure 4 `survey_drawings.LIGAND` |
| Regulatory links in a circuit (Figures 1A, 1N, 2M and 5) | The color of the ligand whose influence the link conveys, with an arrowhead to activate and a flat bar to inhibit. A link starts on a token of that ligand. A link that names no ligand is black, as are those of Figure 4 C–D, whose key names them. Color never encodes the sign alone | Figure 2 `ratio_drawings.link`, Figure 5 `cycle_drawings.link` |

| Shared palette of the diagram library and the cell-rule drawings | Color |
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
- In cell-rule drawings, letters A–D name ligands only. Never write a letter on a cell there. Tell cell types apart by color and name roles in words (Stem, Shell, Spot, Core), and state in the legend that ligand letters are task-specific. Figures 1–3 name cell types A and B and name ligands c₁, cytokine, A and B signal, or secA and secD. Figure 4 B–D name cells and signals in words (Target cell, Guidance signal). Keep the naming of the figure you extend.

## Schematic marks

- **Cells.** Flat filled discs with a 0.6 pt ink outline (0.45 pt for small cells in a tissue). The cells of Figure 4 B–D and of the cell-rule drawings have no gradients, shadows or nuclei. The pale two-tone cell with a nucleus is reserved for a cell of the size-control circuits (Figures 1G, 1N and 2A).
- **Ligand pools.** Draw a released pool as a cloud of three tokens (`signal_cloud`; two where space is tight) and a single token where the mark names the ligand in a key or label. Tokens are 3.3–3.8 pt, balanced across shapes by the library, and never touch one another. Keep neighboring pools of different ligands visibly apart.
- **Pool labels.** Put the ligand letter beside every pool (`mechanism_grid.cloud(..., label=side)`), and always where the panel refers to the ligand by name. Omit it only where adjacent words already name the ligand (“D, broad”, “D slope”).
- **Signal reach.** `field_halo` shades the field of a ligand in the tissue, fading to the edge. Draw a halo only where position in that field or its range does work in the mechanism: a cell moves along it, a cell’s fate depends on being inside it, the side it arrives from matters, or a local ligand is set against a broad one. Where only the level of a ligand matters, draw its tokens alone. Where a cell compares levels or slopes, draw a concentration profile instead.
- **Halo placement and size.** Center the halo on the ligand’s source. If the producing cells are drawn in the tissue, the halo encloses them and needs no tokens. If the producer is a single cell at the far end of a secretion arrow, the halo surrounds the pool at the arrow’s tip. Draw each ligand’s field once per panel, where the response to it is shown. The radius gives the range (diffusion over decay): about 5.5–6.5 pt around a pool for a local ligand and 8.5 pt or more for a broad one, and in a nested pair the shorter-range ligand is the inner halo. Opacity carries no meaning. `mechanism_grid.halo` sets it from the radius so that small halos stay visible. Name the range in words as well (“A, local”, “D, broad”), because readers did not read halo size alone as range.
- **Producers and sources.** Show which cells make each ligand: a black secretion arrow from the producer, or a halo that encloses the producers and the pool. Name non-obvious cells in words (Base, Stem, Active neighbor).
- **Actions.** Black notched arrows (`dart`) with an italic verb beside the shaft. Standard stroke 0.7 pt with a 4.3 pt head, light 0.6 pt with 3.7 pt, heavy 0.85 pt with 4.9 pt. Dashed arrows show tissue motion. The division loop stands beside the cell that divides, with no arrow to it, and an arrow leads from the cell to the death mark (Figures 1G, 1N and 2F).
- **Arrowheads.** Every arrowhead in a figure is the notched head of Figure 1: wings 0.4 of the head length to each side and a notch 0.3 of it deep. This covers action glyphs, plot annotations and streamlines as well as schematic arrows. Use `dart` on a page-point canvas, `dart_head` where a drawing supplies its own shaft (an arc, an elbow, a striped stem), and `dart_patch` or the `Dart` arrow style on data axes and for `streamplot`. Do not use Matplotlib’s `-|>` or `->` styles or a plain triangle. The rule is about the shape: size each head for its own arrow, and when replacing a triangle keep roughly the area it covered. Event markers above an axis (the “Perturb” triangle) and inhibition bars are not arrowheads and keep their own marks.
- **Regulation.** An arrow in the regulating ligand’s color activates. A flat bar (`tee`) inhibits. A regulator ends about 2 pt short of the shaft it regulates, lands mid-shaft away from arrowheads, and approaches roughly perpendicular to that shaft.
- **Surface ligands.** A 4.4 pt membrane stalk with a 2.7 pt hollow square tip. Leave at least 3 pt between the tip and any arrow that starts above it.
- **Concentration profiles.** A 0.9 pt curve in the ligand color over a 0.4 pt muted baseline.
- **Keys.** Put the symbol key in an unused grid slot or a thin strip: ligand tokens, cell discs, “Ligand activates”, “Ligand inhibits”, italic “Verb” for a cell action.
- **Icon tiles.** For a strip of small drawings (Extended Data Fig. 4A), give every tile the same height, heading baseline and caption baselines, use one stroke (0.85 pt), and equalize the white space between the ink of neighboring tiles, as `space_panel_linework` does in the [strip generator](../../../../paper/main_figures/fig3a_spatial_mechanics/draw_schematics.py).

## Clearance rules

These are enforced by `mechanism_grid.problems(fig)`. A composed page calls it through `page.drawing_problems(fig)`. A schematic built on its own calls it through `check_text(fig)` after saving, as the [size-control task drawing](../../../../paper/main_figures/figure1/population_size/schematics.py) does.

- Every label stays inside its panel and clear of other labels.
- No line, arrow or token touches text (0.5 pt minimum).
- An inhibition bar keeps 2.4 pt from every other line, arrowhead, token and cell outline.
- An arrow or bar end keeps 2.6 pt from ligand tokens and stalk tips, so marks do not read as one continuous line when zoomed out.
- Tokens keep 0.5 pt from each other.
- Avoid crossings. Where one line must pass over another, the drawing functions add a casing in the background color that opens a gap in the line beneath.

Add a rule to `problems` when a reviewer finds a new kind of crowding, then fix every panel it flags. Do not fix one panel by eye and leave the rest.

## Supplement sheets

Use a sheet, not a composed figure, when each task or analysis gets its own page in a series.

- Give each sheet a title, the name and color of its task group, then lettered panels. Open with the evidence a reader can see (rollout frames, the enlarged cell-rule drawing), then the quantitative tests of it. Head each group of rows with an underlined line of text (`Page.group` and `Page.band` of the [page kit](../../../../paper/supplement_analyses/survey_mechanisms/pages/kit.py)).
- Plots have no grid, no top or right spines, direct labels at line ends instead of legends, paired worlds joined by grey lines, means with 95% intervals.
- State what was measured, in how many worlds, and what the interval is, in the legend. `Page.legend` records the legend text of a sheet, which the build writes to a file and does not print on the page.

## Workflow

1. Write the row plan and the layout table ([layout.md](layout.md)). Run the layout check before drawing anything.
2. Draw each panel from its scientific source. Reuse the original analysis plotter or its saved arrays, and assert the shapes, run IDs or hashes the panel depends on.
3. Build from the top of the repository with `uv run --locked --group paper python paper/build.py <name>`. A main-figure build writes the lettered page as PDF and 400 dpi PNG. Run its `build_page.py` with `--panels` to write each panel as an unlettered PDF as well (Figures 1–4).
4. Run the layout checks and fix every reported problem.
5. Open the PNG and inspect it at print size and enlarged, using the review list below. Checks catch crowding, not meaning: confirm that each arrow lands on the thing it regulates and that the drawing reads without its caption.
6. When a shared drawing changes, rebuild every figure that reuses it (main figure, Extended Data figure, supplement sheet) and confirm the file times.
7. A generator that refuses to build because an input is stale is protecting the figure. Refresh the input or report it. Do not bypass the guard.

### Review list

- Rows read as steps of one argument, and each step opens with a drawing.
- Letters in a row share a baseline, first-column letters share a left edge, and no letter touches panel ink.
- Like panels share axes size, limits and ticks.
- In each row the x axes sit at one height and the lowest lines of text sit on one baseline, or the exception has a stated reason.
- The page is within 540 × 648 pt and no taller or wider than its content needs.
- Each row is full before the next begins. No hole in a row and no ragged right edge that a wider panel could close.
- Every text is Helvetica of one size (7 pt, or 6 pt where 7 does not fit) apart from the listed exceptions, and none is clipped by its page.
- Each letter stands clear of all ink, left of its panel’s content where the row has room, and nothing but a heading or the key of a full row shares the letter line.
- No key reads as a title, and no wide empty column splits a panel.
- No legend box, grey band, grid, frame, bold heading or default Matplotlib color.
- Each line is labeled in its own color, and each color means the same thing in every panel and in the main figure.
- Ticks are few and round, and every panel uses the same spine weight and tick length. Keys and labels sit clear of the data.
- The figure matches Figures 2 and 3 when the PNGs are viewed side by side at the same scale.

## Files, README and manifest

- Keep a figure's layout, generator, composer, panels and outputs in one folder: `paper/main_figures/<figure>/` for a main figure, the analysis folder under `paper/supplement_analyses/` for a supplementary one.
- Use underscore-style names, for example `s_spatial_optimization`, to simplify later find-and-replace. Name panel pages `<stem>_<letter>.pdf` in `panels/`. Give modules specific names (`page_layout.py`, `ratio_drawings.py`), because other scripts put these folders on their import path.
- Save the page as PDF and PNG. Git keeps the PNG as the reference image and ignores the PDF. Add `svg` to the formats of `page.save` when a drawing will be edited by hand. Its text stays editable (`svg.fonttype: none`).
- Write a README beside a main figure, modeled on the [Figure 2 README](../../../../paper/main_figures/figure2/README.md): what the figure shows, a table that gives the kind and the source of every panel (run, saved arrays, model or illustration), the rebuild command, and where the layout and shared marks live.
- Register the figure in [`paper/build.py`](../../../../paper/build.py) and in the table of [`paper/figures_manifest.md`](../../../../paper/figures_manifest.md), with its build name, its preview and what the build recomputes. Paths in the manifest are relative to it.
