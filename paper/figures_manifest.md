# Building the Teloscope figures

The [manuscript, Extended Data and Supplementary Information](submission/README.md) are in `submission/`, with the source folder of each figure.

From the repository root, use the locked paper dependencies. The default build produces the four main figures, seven supplementary figures, a 21-page mechanism atlas and the combined 49-page supplement. Each builder writes beside its source. It can replace a reference PNG, so use a fresh checkout for comparisons.

```sh
uv sync --locked --group paper
uv run --locked --group paper python paper/build.py
```

To build a subset, supply one or more names, for example `python paper/build.py 1 3` under the same environment. Build the seven supplements before using `supplement` on its own. The PDF bundle includes the individual figures, the two collections, the supplementary mathematics and 32 supporting diagrams.

| Name | Preview | What is recomputed |
| --- | --- | --- |
| `1` | [Framework and training](main_figures/figure1/figure1.png) | Schematics, saved training metrics, checkpoint counts, perturbations and CPU/GPU timing summaries |
| `2` | [Population control](main_figures/figure2/figure2.png) | Size and ratio panels from measured trajectories and receiver probes |
| `3` | [Tissue growth](main_figures/figure3/figure3.png) | Mechanics diagrams, growth frames, geometry and turnover panels |
| `4` | [Survey](main_figures/figure4/figure4.png) | Selected policy frames and mechanism diagrams |
| `environment` | [Environment](supplement_analyses/s_environment/s_environment.png) | Simulator examples and timestep panels |
| `sizecontrol` | [Size control](supplement_analyses/s_sizecontrol/s_sizecontrol.png) | Population, signaling and mutation panels |
| `ratio` | [Ratio control](supplement_analyses/s_ratio/s_ratio.png) | Constraint screen from the 84-condition measurement tables |
| `spatial_optimization` | [Spatial scaling](supplement_analyses/s_spatial_optimization/s_spatial_optimization.png) | Timings and intervals from benchmark replicates |
| `bud` | [Protuberance growth](supplement_analyses/s_bud/s_bud.png) | Growth, steering, pruning and turnover measurements |
| `survey_configs` | [Task configurations](supplement_analyses/s_survey_configs/s_survey_configs.png) | Overview and 18 task diagrams |
| `survey_rollouts` | [Survey performance](supplement_analyses/s_survey_rollouts/s_survey_rollouts.png) | Three training seeds per task, normalized scores and filmstrips |
| `mechanisms` | [Mechanism atlas](supplement_analyses/survey_mechanisms/survey_mechanisms_01.png) | Matched scores, agreement of the neural and symbolic policies, and 18 task accounts using recorded interventions and filmstrip images |

## Reproducing the survey trajectories

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_task_grid/rollout_store.py
```

The [replay index](supplement_analyses/survey_task_grid/replays.json) maps 95 trajectories to 52 trained runs. A missing trajectory is replayed on the CPU, checked against the original arrays, then cached. Pass task names such as `organizer_election spot_spacing` to limit the check. Allow about 1.5 GB for this cache. The [runtime guide](../runtimes/README.md) explains the checks on historical packages.

The remaining panels use released numerical measurements, including archived timings and fitted coefficients. Building the figures does not retrain policies, repeat the original cluster benchmarks, or repeat all intervention studies. The [notes on the mechanism analyses](supplement_analyses/survey_mechanisms/pages/analysis/README.md) describe which of their measurements and programs are included. Use the build commands above to reproduce the figures from the released measurements. Some figure records keep historical identifiers prefixed with `recorded/`. The builder resolves the published policies by their saved run names and checksums. Rendering chooses an available graphics backend. CPU and Metal rendering can produce different pixels from the same arrays.

## Supplementary mathematics

The [source chapters](supplement_analyses/survey_mechanisms/math) and bundled KaTeX assets produce an offline HTML reading copy. Chrome or Chromium is needed to print the PDF. Set `CHROME` to the executable if it is outside the usual search paths. Add `--no-pdf` to build only the HTML.

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/math/build.py --require-all
```
