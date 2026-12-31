# Building the Teloscope figures

The [manuscript, Extended Data and Supplementary Information](submission/README.md) are in `submission/`, with their text, the source folder of each figure and the [commands that build them](submission/README.md#building-the-files).

From the repository root, use the locked paper dependencies. The default build produces the five main figures, seven supplementary figures, a 21-page mechanism atlas and the combined 49-page supplement. Each builder writes beside its source. It can replace a reference PNG, so use a fresh checkout for comparisons.

```sh
uv sync --locked --group paper
uv run --locked --group paper python paper/build.py
```

To build a subset, supply one or more names, for example `python paper/build.py 1 3` under the same environment. Build the seven supplements before using `supplement` on its own. The PDF bundle includes the individual figures, the two collections, the supplementary mathematics and 32 supporting diagrams.

| Name | Preview | What is recomputed |
| --- | --- | --- |
| `1` | [Framework and size control](main_figures/figure1/figure1.png) | Schematics, saved training rewards, population counts under perturbation, response functions and symbolic replays |
| `2` | [Mutant-robust size and ratio control](main_figures/figure2/figure2.png) | Size and ratio panels from measured trajectories and policy responses, with circuits checked against those responses |
| `3` | [Protuberance development](main_figures/figure3/figure3.png) | Task and capability drawings, saved growth frames, the steering model, and death and geometry measurements |
| `4` | [Survey](main_figures/figure4/figure4.png) | Selected frames of 18 tasks and the mechanisms of three |
| `5` | [Synthetic and natural systems](main_figures/figure5/figure5.png) | Schematic of the cycles between Teloscope and experiments |
| `environment` | [Environment](supplement_analyses/s_environment/s_environment.png) | Environment settings, constraints, perturbations and mutations from saved simulations, the simulation loop, one timestep, policy training, and measured training speed |
| `sizecontrol` | [Size control](supplement_analyses/s_sizecontrol/s_sizecontrol.png) | Training checkpoints, robustness, recovery and tuning from saved simulations, the symbolic circuit, and mutants |
| `ratio` | [Ratio control](supplement_analyses/s_ratio/s_ratio.png) | Recovery, tuning and mutants from saved simulations, response functions, and the 84-condition constraint screen |
| `spatial_optimization` | [Spatial simulator and protuberance task](supplement_analyses/s_spatial_optimization/s_spatial_optimization.png) | Spatial capabilities, simulator speed from benchmark replicates, and the configuration of the protuberance task |
| `bud` | [Protuberance growth](supplement_analyses/s_bud/s_bud.png) | Growth, steering, pruning and turnover measurements |
| `survey_configs` | [Task configurations](supplement_analyses/s_survey_configs/s_survey_configs.png) | Overview and 18 task diagrams |
| `survey_rollouts` | [Survey performance](supplement_analyses/s_survey_rollouts/s_survey_rollouts.png) | Three training seeds per task, normalized scores and filmstrips |
| `mechanisms` | [Mechanism atlas](supplement_analyses/survey_mechanisms/survey_mechanisms_01.png) | Matched scores, agreement of the neural and symbolic policies, and 18 task accounts using recorded interventions and filmstrip images |

## Repeating the analyses

```sh
uv run --locked --group paper python paper/build.py 4 --measure
uv run --locked --group paper python paper/build.py --measure
```

`--measure` replays the published policies, measures them and replaces the saved measurements. The figures are then drawn from the new values. It does not train policies, extract mechanisms or fit coefficients. `MEASURE` in [build.py](build.py) lists the programs of each figure, and each program can also be run on its own.

| Name | Analyses that `--measure` repeats | Saved values that the build only reads |
| --- | --- | --- |
| `1` | Training checkpoints, recovery from added cells, policy responses and replays of the symbolic circuit | Training rewards, coefficients of the symbolic circuit and training speed |
| `2` | Population size responses with and without sensing mutants, ratio replays, mutant replays and growth responses | Simulations of the symbolic circuit in D, and coefficients of the ratio circuits |
| `3` | Growth frames, responses of the trained policy at the tip and the edge, protection by contacts, and geometry | Six coefficients of the secA rule and the score of the fitted classifier in H |
| `4` | Replays of three survey tasks, the scenes of B and C, and the tests with one step removed | |
| `environment` | Demonstrations of the simulator | Training speed |
| `sizecontrol` | Checkpoints, recovery, tuning and mutants of the published policies, and replays of the symbolic circuit | Three intermediate checkpoints, training rewards and mutant assays of policies that are not published, and coefficients of the symbolic circuit |
| `ratio` | Recovery, tuning, cell counts and mutants of the published policies, and tuning of the symbolic circuit | The constraint screen of 252 policies and coefficients of the symbolic circuits |
| `spatial_optimization` | Protuberance scores | Simulator speed |
| `bud` | Steering, pruning, turnover and cell fate | The constraint screen of 112 policies in A |
| `survey_rollouts` | Survey trajectories, matched scores and signal relay controls | Training scores and batches |
| `mechanisms` | Closed-loop replays, probes and interventions in 18 tasks, page data and filmstrips | Coefficients of the symbolic policies |

`--measure` leaves out two constraint screens because they take too long. Their programs can be run on their own. The screen of protuberance growth replays 112 policies in about 25 minutes, and then writes the tables behind panel A of `bud`:

```sh
uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/condition-comparison/replay_components.py
uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/condition-comparison/summarize.py
```

The screen of ratio control replays 252 policies. Measuring their growth responses takes about 10 seconds per policy, and testing them with 15 sensing changes about 3 minutes per policy:

```sh
uv run --locked --group paper python paper/supplement_analyses/s_ratio/screen_growth_responses.py
uv run --locked --group paper python paper/supplement_analyses/s_ratio/screen_assay.py
```

The published ratio screen was computed on a cluster. Rounding differs between processors and can change a random division or death, so on another computer some cultures end differently.

Most repeated measurements equal the published ones. The population size measurements in `1`, `2` and `sizecontrol` were first made with an earlier version of the framework, so repeated values can differ slightly: by at most 0.03 in a response probability, and in the course of individual simulated populations. Mean population sizes agree.

The full set takes many hours on a laptop. The `mechanisms` replays are the largest part, need about 11 GB in `supplement_analyses/survey_mechanisms/pages/cache`, and are reused when they are already there. Simulator and training speeds depend on the hardware, so they stay as recorded. The [benchmark notes](supplement_analyses/environment_runtime_scaling/README.md) give the commands that measure them again.

## Reproducing the survey trajectories

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_task_grid/rollout_store.py
```

The [replay index](supplement_analyses/survey_task_grid/replays.json) maps 97 trajectories to 54 trained runs. A missing trajectory is replayed on the CPU, checked against the original arrays, then cached. Pass task names such as `organizer_election spot_spacing` to limit the check. Allow about 1.5 GB for this cache. The [runtime guide](../runtimes/README.md) explains the checks on historical packages.

The remaining panels use released numerical measurements, including archived timings and fitted coefficients. The default build does not repeat the analyses. The [notes on the mechanism analyses](supplement_analyses/survey_mechanisms/pages/analysis/README.md) describe their measurements and programs. Some figure records keep historical identifiers prefixed with `recorded/`. The builder resolves the published policies by their saved run names and checksums. Rendering chooses an available graphics backend. CPU and Metal rendering can produce different pixels from the same arrays.

## Supplementary mathematics

The [source chapters](supplement_analyses/survey_mechanisms/math) and bundled KaTeX assets produce an offline HTML reading copy. Chrome or Chromium is needed to print the PDF. Set `CHROME` to the executable if it is outside the usual search paths. Add `--no-pdf` to build only the HTML.

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/math/build.py --require-all
```
