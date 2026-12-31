# Speed of policy training

The time of one training update on a CPU and a GPU, for panel H of [Extended Data Fig. 1](../../../supplement_analyses/s_environment). The workload is the control of population size, and one setting changes at a time: the number of parallel simulations, cells, cell types, or births and deaths. Panel H shows the first two.

The timings are records of particular hardware, an Apple M4 Pro CPU and an NVIDIA H200 GPU. The figure build reads them and does not measure again.

| File | Contents |
| --- | --- |
| [sweep_cpu.json](sweep_cpu.json), [sweep_h200.json](sweep_h200.json) | Timings of [production_sweeps.py](production_sweeps.py), two updates for each of three random seeds per setting |
| [production_cpu.json](production_cpu.json), [production_h200.json](production_h200.json) | Timings of [check_production.py](check_production.py), six consecutive updates with the training settings of the [published policy](../../../../tasks/population_size/runs/naive), and with a fixed number of optimizer steps at two precisions |
| [canonical_input.json](canonical_input.json), [archived_training.json](archived_training.json) | Task, policy and training settings of the workload |
| [export.json](export.json) | Digests of the training settings as recorded and as published, which differ in machine paths |

[benchmark.py](benchmark.py) defines the workload and the settings that vary. [draw.py](draw.py) checks that the timings come from these programs and settings, then draws the curves.

## Running the benchmark

Run from the repository root. The CPU programs read the hardware from macOS, and the GPU programs require one H200. These two short tests take about 30 seconds and one minute on a CPU.

```sh
mkdir -p tmp/training
uv run --locked --group paper python paper/main_figures/figure1/training_scaling/benchmark.py --backend cpu --reference-only --output tmp/training/reference.json
uv run --locked --group paper python paper/main_figures/figure1/training_scaling/check_production.py --backend cpu --arms canonical --output tmp/training/production_cpu.json
```

The complete measurement on a CPU has 40 minutes of timed updates.

```sh
uv run --locked --group paper python paper/main_figures/figure1/training_scaling/production_sweeps.py --backend cpu --output tmp/training/sweep_cpu.json
```

An interrupted measurement continues from its output file. On a machine with an H200, prepare the [GPU environment](../../../../docs/compute.md), then run

```sh
.venv-gpu/bin/python paper/main_figures/figure1/training_scaling/production_sweeps.py --backend gpu --output tmp/training/sweep_h200.json
.venv-gpu/bin/python paper/main_figures/figure1/training_scaling/check_production.py --backend gpu --output tmp/training/production_h200.json
```
