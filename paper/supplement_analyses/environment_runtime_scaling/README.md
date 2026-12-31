# Speed of the spatial simulator

The time of one simulator step on a CPU and a GPU, for the panels B–E of [Extended Data Fig. 4](../s_spatial_optimization). One setting changes at a time: the number of parallel simulations, the number of cells, the area of the simulated world, or the number of secreted ligands.

The timings are records of particular hardware, an Apple M4 Pro CPU and an NVIDIA H200 GPU. The figure build reads them and does not measure again.

| File | Contents |
| --- | --- |
| [replicates/](replicates) | 30 independent launches per device. Each times every setting with three sets of starting states |
| [cpu.json](cpu.json), [h200.json](h200.json) | One launch per device, whose inputs identify those of the replicates |
| [inputs/manifest.json](inputs/manifest.json) | Digests of the framework version and the inputs |
| [release_hashes.json](release_hashes.json) | Digests of the benchmark programs and the manifest, as recorded with the timings and as published |

Every simulation starts from a populated state of a trained policy, in scale-invariant morphogen or stem proportioning. [prepare_inputs.py](prepare_inputs.py) replays the two policies and extracts these states. [process_intervals.py](process_intervals.py) computes the median over launches and the range from the 2.5th to the 97.5th percentile, and [scaling.py](../s_spatial_optimization/scaling.py) draws the panels.

## Running the benchmark

[run_benchmark.py](run_benchmark.py) prepares the inputs, unpacks the framework version that was timed and starts the benchmark with it. Run from the repository root. A short test on any Mac takes about half a minute.

```sh
mkdir -p tmp/simulator
uv run --locked --group paper python paper/supplement_analyses/environment_runtime_scaling/run_benchmark.py benchmark.py --device cpu --pilot --output tmp/simulator/cpu.json
```

One complete launch takes one to two minutes. The program accepts only the hardware of the saved timings.

```sh
uv run --locked --group paper python paper/supplement_analyses/environment_runtime_scaling/run_benchmark.py replicates.py --device cpu --run 1 --directory tmp/simulator
```

On a machine with an H200, prepare the [GPU environment](../../../docs/compute.md), then run

```sh
.venv-gpu/bin/python paper/supplement_analyses/environment_runtime_scaling/run_benchmark.py replicates.py --device h200 --run 1 --directory tmp/simulator
```

Launch the runs 1–30 one after another, with nothing else running on the device. The simulated states do not depend on the machine load, but the timings do.
