# Figure 4 — Designs for diverse multicellular problems

The figure shows the learned behavior in 18 tasks (A) and the extracted mechanisms of three of them, noisy migration (B), spot spacing (C) and immune surveillance (D).

| Panels | Kind | Source |
| --- | --- | --- |
| A | Simulation | [Survey frames](../../supplement_analyses/survey_task_grid), verified against their recorded digests by the [survey composer](../../supplement_analyses/survey_mechanisms/survey_figure.py) |
| B | Reduced model, with an illustration in step 2 | [Saved scenes](mechanism_scenes.npz) and the [noisy migration mechanism](../../supplement_analyses/survey_mechanisms/math/noisy_migration.md) |
| C | Simulation, with illustrations of single spots | [Saved scenes](mechanism_scenes.npz) and the [spot spacing mechanism](../../supplement_analyses/survey_mechanisms/math/spot_spacing.md) |
| D | Illustration | The [immune surveillance mechanism](../../supplement_analyses/survey_mechanisms/math/immune_surveillance.md) |

The last drawing of each row shows the system without one step of the mechanism. This step was removed from the trained policy in 12 matched simulations, which are also saved with the scenes (mean ± SD).

| Task | Step removed | Measure | Intact | Removed |
| --- | --- | --- | --- | --- |
| Noisy migration | Uptake of the secreted ligands | Cells at the target, hours 129–256 | 83.9 ± 7.0% | 8.5 ± 22.9% |
| Spot spacing | Sensing of neighboring spots by spots | Isolated spots among 127 cells, hours 129–256 | 33.4 ± 1.5 | 4.1 ± 2.0 |
| Immune surveillance | Inhibition by healthy cells | Initial healthy cells killed within 256 hours | 4.3 ± 3.3% | 76.1 ± 6.3% |

The build reads the saved scenes and measurements. [mechanism_scenes.py](mechanism_scenes.py) computes them from replays of the trained policies, which [measure.py](../../supplement_analyses/survey_mechanisms/pages/analysis/measure.py) produces. The option `--measure` runs both programs before the figure is drawn.

The [layout](page_layout.py) sets every position, the [drawings](survey_drawings.py) and the [build](build_page.py) make the panels, and [page.py](../page.py) holds the helpers and layout checks shared by the main figures.

Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py 4
uv run --locked --group paper python paper/build.py 4 --measure    # repeat the analyses first
```

[Reference image](figure4.png) · [Figure index](../../figures_manifest.md)
