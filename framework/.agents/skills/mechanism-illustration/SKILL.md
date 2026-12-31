---
name: mechanism-illustration
description: Use when drawing, revising or reviewing a schematic that explains how cells produce a collective behavior (cell-rule, circuit or mechanism illustrations) in BioMARL/Teloscope figures, and when checking whether a general-audience biologist reads such a drawing correctly. Gives the content rules, the misreadings to avoid and the naive-reader test. Use alongside manuscript-figure for marks, type sizes and layout checks.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Mechanism illustrations

Use this specialization of [visualization](../visualization/SKILL.md) when a drawing must explain a mechanism: what a cell senses, which action that changes, and how the tissue behavior follows. The [manuscript-figure skill](../manuscript-figure/SKILL.md) fixes how marks look and how far apart they sit. This skill covers what to draw and how to find out whether it reads. Paths below are relative to this file.

The guidance comes from testing the 19 cell-rule drawings of Figure 4 on readers who knew nothing about the project. The [reader log](reader_findings.md) lists what each reader got wrong and how each drawing was changed.

## What the drawing must let a reader say

A reader who sees only the task name, the rollout, the drawing, the key and the legend should be able to state four things.

1. What the cells accomplish together.
2. Which cells make each signal.
3. What a cell senses, and which action each signal raises or lowers.
4. How those responses produce the behavior in the rollout.

If a reader cannot say the fourth, the drawing shows a circuit and not a mechanism.

## Choosing what to draw

- **Draw only what the audited evidence supports and what matters for the mechanism.** Find each interaction in the registered policy, the folder README or an audit report before drawing it. Leave out a detail that rests only on a reconstruction, the task setup or your own inference, and report the gap to the user. Do not redraw against the audit because someone remembers the mechanism differently. Cite the evidence.
- **Record what the drawing omits** in the README row for that task, and where a drawn element has weaker support than the rest, say so there.
- **Include the action that produces the behavior.** A migration drawing needs movement, a pruning drawing needs death, and a patterning drawing needs the change of fate. The first noisy-migration drawing showed secretion and uptake only, and its reader could not explain migration.
- **Show the outcome when the rule alone does not predict it.** A small inset of the tissue (a wall, a row of cells, one concentration curve, a dashed growth arrow) links a feedback rule to the pattern it maintains.
- **Leave quantitative claims to data panels.** No reader could verify "scale-invariant", "set point" or "in phase" from a rule drawing. Do not add marks to argue them.

## Making each element readable

| Rule | Misreading it prevents |
| --- | --- |
| Give every ligand a visible producer: a black secretion arrow from the cell, or words such as "D from all cells" | A ligand drawn near a bystander cell is read as that cell's product |
| Draw one arrow per action and land every regulator on its shaft | A regulator that points at a cell, or into the space beside an arrow, is read as acting on something else |
| Name the product in the verb when the arrow ends between pools or at no pool ("Secrete A, C", "Export A") | "Which ligand?" |
| Place cells under the part of a concentration profile they read, with a dotted guide if needed | "What does this cell sense that the other does not?" |
| Start a regulator where its ligand is. If a low level is enough, draw the level as visibly above zero | A bar hanging from a flat, empty tail reads as "low D blocks", against the caption |
| Keep one meaning per mark. Colored arrows activate. Draw a gradient direction as a wedge or a curve | Gradient arrows are read as activation |
| Label the cell and its parts separately ("Sentinel" for the cell, "Surface effector" for its stalks) | A structure label is read as the cell's name, and the caption then looks truncated |
| State ranges in words ("A, local", "C, broad") | Halo size alone was not read as range |
| Use an action verb for an action ("Take up", not "Uptake") and avoid words with a second meaning ("Up C, D" was read as upregulation, "gates" as a required permission) | Hedged or wrong readings of labels |
| Draw a sensed condition as a label on the cell that senses it ("Cue strong", "Flat A: spared") when a regulator arrow would have to cross the panel | Long arrows that cross other marks |
| Put every glyph in the key, including surface-ligand stalks | Three readers could not decode an unlisted glyph |
| Color daughters and products by the type they belong to | Grey daughters of a cyan cell suggested a second population |

## Tokens, halos and curves

A ligand can be drawn three ways, and each says something different. Choose by what the cell does with the ligand.

| Mark | Says | Use when | Figure 4 examples |
| --- | --- | --- | --- |
| Tokens alone | This ligand is a signal in the circuit: secreted, taken up, or regulating an action | Only its level matters | Population control, positional domains, the secretion insets of cued aggregation and group sizing |
| Halo | This ligand forms a field in the tissue, centered on its source, with this range | A cell moves along it, a cell's fate depends on being inside it, the side it arrives from matters, or a local ligand is set against a broad one | Cued aggregation, group sizing, partner sorting, core–shell assembly, rod growth, axis selection, scale-dependent gradient, stem proportioning, developmental zonation, synchronized oscillation, traveling waves, signal relay |
| Profile curve or ramp | The level of this ligand along one axis | A cell compares levels or slopes | Noisy migration, organizer election, scale-invariant morphogen, the D slope of traveling waves |

- Center a halo on the source. Around producing cells drawn in the tissue it needs no tokens. Around the pool at the tip of a secretion arrow it surrounds the tokens.
- Draw each ligand's field once per panel, where the response to it is shown. A secretion inset that only says who makes what gets no halo.
- The radius gives the range and the opacity means nothing. The [manuscript-figure skill](../manuscript-figure/SKILL.md) gives the sizes.
- Contact signals get a surface-ligand stalk and never a halo.

The caption carries the one thing the drawing cannot: the conclusion, in the same nouns as the labels. "Steep D ousts newcomers" told a reader who wins. "Targets trigger pursuit and effector" failed because "effector" was also read as the cell.

## What the drawing cannot fix

Readers of every task said that cell and ligand colors differ between the rollout and the drawing. The rollout renderer sets those colors. State the difference in the legend, and do not recolor the house palette for one figure. Readers also asked which ligand the rollout glow shows. Answer that in the legend if it matters.

## The naive-reader test

Run this after the layout checks pass, whenever a mechanism drawing is new or its content has changed.

1. Build the figure. Give each task to a new sub-agent, or a new session, with no other context. The readers of Figure 4 were Claude Opus 5.5 at medium effort. Any capable model that can read images will do, but use the same one when comparing versions of a drawing.
2. Show the reader only what a journal reader gets: the task name, the rollout, the drawing, the symbol key and the legend text. For Figure 4, reader_test.py crops these and writes each prompt. The prompt asks for the task, the cell rule, the link between them, a reading of every element with a confidence, and what was confusing.
3. Tell the reader to open nothing else. Do not give your expected answer, the README or the mechanism.
4. Compare the report with the audited rule. The drawing passes when the reader states the producers, the sensed signals, their effects and the link to the behavior. Low confidence on a correct reading is a partial pass and usually marks one unclear element.
5. Change the drawing, not the prompt. Change the legend given to readers only when the figure's real legend changes.
6. Rerun the layout checks on every build that reuses the drawing, then test the revised drawing on a new reader. A reader who has seen an earlier version is no longer naive.
7. Stop when the reading matches the audited rule, or when closing the remaining gap would need content the evidence does not support. Report that gap.

Readers suggest fixes. Treat those as evidence of what was unclear, not as instructions. Most suggestions asked for more content (curves at two sizes, a producer for every ligand, recolored rollouts), and several would have required unaudited claims.

Record the outcome in the figure's README: how many drawings passed, which were redrawn, and what remains open.
