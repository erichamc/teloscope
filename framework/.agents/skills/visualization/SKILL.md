---
name: visualization
description: Use when generating, editing, or reviewing static plots, charts, manuscript figures, or visualization code for BioMARL analyses. Apply this skill for Matplotlib/Seaborn figures, analysis scripts that save figure files, and any request for publication-quality static visualizations; do not use it for animations unless the task also includes static figure outputs.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Visualization

Use this skill whenever you are asked to produce or modify static visualizations. It applies to any coding agent working in this repository (Claude Code, Codex or another).

## Task configuration illustrations

When drawing or revising a panel that shows how a BioMARL task or variant is configured, use the [config-illustration subskill](../config-illustration/SKILL.md) for the symbols, panel layout, and reward notation. For manuscript and supplemental figures, use the [manuscript-figure skill](../manuscript-figure/SKILL.md) for the paper's house style and layout checks. For a schematic that explains how cells produce a behavior, use the [mechanism-illustration subskill](../mechanism-illustration/SKILL.md) to decide what to draw and to test it on a naive reader.

## First Reads
Before writing plotting code, read:

1. `biomarl/viz/plotting.py`

Treat this file as the source of truth for plot style and helper usage.

## Core Workflow
1. Confirm the plot is accurate to the data before optimizing appearance.
2. Reuse helpers from `biomarl.viz.plotting` wherever possible instead of duplicating styling logic.
3. If the requested plot needs a repeated style pattern that the helpers do not support, add or extend a helper in `biomarl/viz/plotting.py` rather than open-coding the same styling in one analysis script.
4. Prefer established libraries already used in the repo, especially Matplotlib and Seaborn.
5. After plotting, call `conform_style()` on each axis unless there is a documented reason not to.
6. Save figures as both PNG and PDF. Prefer `save_figure(...)` from `biomarl.viz.plotting`.
7. On the first implementation pass for a new plot, open the generated image and inspect it visually. If labels overlap, legends crowd the data, colors are unclear, or sizing is off, revise the plotting code and re-check.

## Matplotlib Cache
- Trust the process environment's existing `MPLCONFIGDIR` when it is set (Codex sessions set it to a writable system cache path). When it is unset, as in Claude Code, leave Matplotlib's default in place.
- Do not add analysis-script snippets such as `MPLCONFIGDIR = ROOT / ".matplotlib"`, `os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))`, or fallbacks to `.mplconfig`/`.matplotlib-cache` in the repository.
- If a script needs to ensure the configured cache directory exists, read `os.environ["MPLCONFIGDIR"]` and create that directory only. Do not redirect Matplotlib to a repository-local cache unless the user explicitly asks for that behavior.

## Style Requirements
- Use the palette defined in `biomarl.viz.plotting` when available.
- If a single parameter is varied, show variants as different saturations of the same base color.
- If no established palette applies, use visually distinct pastel colors with consistent category mapping.
- Prefer no figure legends. If legends are requested, put figure legends just outside the plot at the upper right. Keep legends transparent and frameless.
- Choose figure sizes with the target DPI in mind so text remains readable in publication settings.
- Capitalize axis labels unless a domain-specific symbol, abbreviation, or unit convention requires different casing.
- Keep labels concise. Rephrase or split long labels across lines instead of letting them overlap or extend past the axis.
- Keep plots uncluttered and consistent across analyses because they will be assembled into multi-panel biology-paper figures.

## Default Implementation Pattern
Use this default pattern unless the surrounding code already has a stronger local convention:

```python
from biomarl.viz import plotting as viz_plotting

viz_plotting.apply_style()
viz_plotting.set_plot_params()
fig, ax = viz_plotting.create_figure()

# plot data here

viz_plotting.conform_style(ax)
viz_plotting.position_legend(ax) # only if legend is requested
viz_plotting.save_figure(fig, output_path, formats=("png", "pdf"))
```

Adjust figure size, font sizes, and legend columns only when the data density requires it.

## Review Checklist
Before finishing:

- The encoding is faithful to the data and does not hide important variation.
- Axis labels are capitalized, and axis labels, tick labels, and legends are readable at the saved size.
- Colors are consistent with the BioMARL style helpers and category semantics.
- Legends, if present, sit outside the axes unless that would materially harm readability.
- The final artifact set includes both `.png` and `.pdf`.
