# Figure 3 — Principles for protuberance development

The figure presents the protuberance task and its learned solution (A–C), the steering and turnover of cells that form the stalk (D–F), and the selective protection of the cells that link it (G–I). Every computed panel uses the [two-signal policy](../../../tasks/protuberance_formation/runs/two-signal) or its analyses.

| Panels | Kind | Source |
| --- | --- | --- |
| A | Illustration | Cell positions from the [task drawing](../../supplement_analyses/survey_task_grid/configuration_diagrams/draw.py) |
| B | Task configuration | [protuberance_drawings.py](protuberance_drawings.py). Each capability is checked against the saved configuration. The halos are the steady field of one secreting cell |
| C | Simulation | [Rendered frames](frames) of one simulation in a 30 × 10 world. The policy was trained in a 10 × 10 world |
| D, E | Analytical model | [Steering model](../protrusion_mechanism/initiation_panels.py), applied in E to four illustrative tissues |
| F | Illustration | [protuberance_drawings.py](protuberance_drawings.py), with the lattice of the [turnover schematic](../protrusion_mechanism/turnover_schematic.py) |
| G, H | Measurement | [Policy readouts](../../supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/seca-growth-response/four_input) of edge and linking cells in 40 held-out buds |
| I | Lattice simulation | [Lattice model](../protrusion_mechanism/lattice_link_protection.py) and its [readings](../../supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/lattice-link-protection) |

The [layout](page_layout.py) sets every position, the [build](build_page.py) draws the panels, and [page.py](../page.py) holds the helpers and layout checks shared by the main figures.

Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py 3
```

The build reads the saved frames of C. The following command simulates the policy and renders them again. The paper uses Metal rendering on macOS, and other backends can produce different pixels.

```sh
uv run --locked --group paper python paper/main_figures/figure3/build_page.py --frames tmp/figure3_frames
```

The measurements of G–I are saved with the programs that made them. Each program repeats its simulations and writes to another folder with `--out`.

```sh
evidence=paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence
uv run --locked --group paper python $evidence/seca-growth-response/four_input/probe_checkpoint.py
uv run --locked --group paper python $evidence/seca-growth-response/four_input/measure_edge_cells.py
uv run --locked --group paper python $evidence/lattice-link-protection/panel_h.py
uv run --locked --group paper python $evidence/lattice-link-protection/sample_geometry.py
```

Two fitted quantities are kept as published values. One is the [classifier score](../../supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/seca-growth-response/four_input/edge_link_auc.json) of H, from a logistic classifier trained on 39 other buds. The other is the set of six coefficients of the secA rule in the [lattice data](../../supplement_analyses/protuberance_formation/mechanism/secad-move-train2/evidence/lattice-link-protection/panel_h_data.json).

[Reference image](figure3.png) · [Figure index](../../figures_manifest.md)
