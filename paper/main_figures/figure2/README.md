# Figure 2 — Mutant-robust size control and cell type ratio control

The figure compares circuits trained without and with loss-of-sensing mutations, first for the control of population size (A–D) and then for the ratio of two cell types (E–M).

| Panels | Kind | Source |
| --- | --- | --- |
| A | Illustration | [question_drawing.py](question_drawing.py), with the cells and networks of [schematics.py](schematics.py) |
| B, C | Simulation and policy response | [Saved series](population_size.npz) of the [naive](../../../tasks/population_size/runs/naive) and [mutant-trained](../../../tasks/population_size/runs/sensing-mutant-trained) policies |
| D | Simulation | The same file. The symbolic naive circuit with a biphasic proliferation response, without and with sensing mutants |
| E | Illustration | [schematics.py](schematics.py) |
| F | Task configuration | [ratio_drawings.py](ratio_drawings.py). The capabilities and the reward are read from the configuration of the trained run |
| G, K | Simulation | [Seed-14 measurements](../../supplement_analyses/fig3_seed14_no_endocytosis) of the [clean](../../../tasks/population_ratio/runs/clean) and [knockout-trained](../../../tasks/population_ratio/runs/knockout-trained) policies |
| H, I, L | Policy response | [population_ratio.py](population_ratio.py) evaluates the saved policies |
| J | Simulation | [Symbolic circuit](../../supplement_analyses/fig3_seed14_no_endocytosis/clean_model) at five secretion rates of the A signal |
| M | Circuit and policy response | [ratio_drawings.py](ratio_drawings.py). Each link is checked against the measured growth responses of both cell types before it is drawn |

In D, each founder cell has a 10% chance of a heritable mutation that sets its cytokine observation to zero. The activating threshold and Hill coefficient of the biphasic response are those fitted to the mutant-trained policy. The file holds eight replicates, of which six start with one or two mutants. With the biphasic response, all six end with 11 to 14 cells. With the original response, all six reach the maximum of 24 cells, all of them mutants. The panel shows the first replicate that starts with a mutant.

[replay_population_size.py](replay_population_size.py) replays the two population size policies and measures the responses in `population_size.npz`. The published responses were measured with an earlier version of the framework that kept biochemical state in 16-bit numbers. The current version uses 32-bit numbers, and the new values differ from the published ones by at most 0.03 in probability. The simulations in D use fitted coefficients and are kept as saved.

The [layout](page_layout.py) sets every position, the [build](build_page.py) draws the panels, and [page.py](../page.py) holds the helpers and layout checks shared by the main figures.

Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py 2
uv run --locked --group paper python paper/build.py 2 --measure    # repeat the analyses first
```

[Reference image](figure2.png) · [Figure index](../../figures_manifest.md)
