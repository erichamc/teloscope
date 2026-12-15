# Teloscope

Teloscope trains simulated cells to solve tasks together. Can cells find a signal, recover after a sudden loss or form a tissue? Watch them try, then change what they can sense or do.

## Start with an AI assistant

Open the **Teloscope folder** in a coding assistant that can read files and run commands, such as Codex or Claude Code. Ask in your own words. You can do the whole tour without typing a terminal command.

| If you want to… | Ask… |
| --- | --- |
| See how cells recover after a sudden loss | **“How do I get started?”** |
| Use a GPU here or on another machine | **“Help me set up GPU training.”** |
| Use a cluster you already have access to | **“Help me use my university cluster. Check the setup before submitting anything.”** |

The [tour](framework/.agents/skills/tour/SKILL.md) starts with **population size control** on your computer unless you choose another task or machine. Your assistant can run the examples, explain the plots and help you change a task. You can go straight to [GPU and cluster setup](docs/compute.md). The local tour needs no GPU or Weights & Biases login. [Tracking is optional](docs/start/README.md#optional-experiment-tracking).

**For agents** — When someone asks how to get started, follow [the tour skill](framework/.agents/skills/tour/SKILL.md). Offer local, GPU and cluster options in your first reply. Run the chosen example and show the result.

### Can one surviving cell rebuild a population?

Both groups start with 14 cells and a target of nine. No cell can read the population count. Each can sense the target and a signal the cells release. The simulation adds or removes cells every 200 hours.

| Before training | With the bundled rule (512 updates) |
| --- | --- |
| ![The untrained population drops from 14 to zero and fails to recover](docs/start/population-untrained.png) | ![The trained population settles near nine, falls to one at hour 201, then recovers](docs/start/population-trained.png) |

Follow the blue line just after hour 200. In the trained group, one cell survives and its descendants bring the count back to nine. [Try this experiment](docs/start/README.md) with your own rule in 128 training updates.

Prefer to see cells move? Ask **“Show me how cells find a signal.”** [Find the source](docs/start/README.md#watch-cells-move) compares two short movies.

### Run the example yourself

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the Teloscope root. The first setup downloads the locked dependencies.

```sh
uv sync --locked
uv run --locked biomarl-example list
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example watch population_size
```

Open `untrained.png` and `trained.png` in `runs/examples/population_size/`. The included weights can produce a [framework version warning](runtimes/README.md#what-the-checks-establish).

[Train your own cells](docs/start/README.md#train-your-own-rule) · [Explore both starter examples](framework/examples/README.md) · [Browse the 21 paper tasks and 424 runs](tasks/README.md)

## Try a paper task

Train the Cued aggregation task for one update, then watch one of the paper’s trained policies.

```sh
uv run --locked biomarl-train experiment=teloscope/cued_aggregation run.steps=1
uv run --locked biomarl-animate tasks/cued_aggregation/runs/seed2 --output cued_aggregation.mp4
```

By default, training saves policies under `runs/artifacts/` and leaves external logging off. Historical packages preserve their original defaults, so pass `logging=off` when training with one.

| Where to go | What you’ll find |
| --- | --- |
| [Framework](framework/README.md) | Simulation, training, analysis, rendering and starter examples |
| [Task index](tasks/README.md) | Source, saved policies, training settings, mechanisms and paper uses |
| [Historical runtimes](runtimes/README.md) | How a run selects its code, including a tested command for training Organizer election |
| [Paper](paper/figures_manifest.md) | Figures, measurements, replay checks and build commands |

## Train other tasks

A registered experiment can be selected by name. To use a YAML file directly, run

```sh
uv run --locked biomarl-train experiment_file=tasks/population_size/configs/population_size_0d_renewal_rerun.yaml logging=off run.steps=1
```

Organizer election needs [its archived version](runtimes/README.md#train-organizer-election). Synchronized oscillation, Traveling waves and Signal relay need the following overrides for a CPU smoke test. Add `training.horizon=192` for Signal relay.

```sh
training.use_two_stream_rewards=true training.global_credit_mode=agent_life_gae training.agent_global_critic_input_profile=compact_state
```

The saved experiment and training JSON in a run describe the paper’s settings. A single update only tests that training starts. Hardware-specific runner profiles were not validated on an NVIDIA GPU for this release. Use the [compute guide](docs/compute.md) to set up a separate GPU environment or a Slurm job.

## Check or extend the repository

Use the root workspace and lockfile. The framework's own lock is retained for standalone snapshots. The framework reference identifies which commands run inside its folder.

```sh
uv run --locked pytest -q tests/test_onboarding.py
uv run --locked python scripts/check_release.py
uv run --locked python scripts/test_tasks.py
(cd framework && uv run --locked --all-packages pytest tests -n 4)
```

The release check loads every policy. The [paper build](paper/figures_manifest.md) separately checks 98 saved survey rollouts. The full training stress test is available by setting `BIOMARL_FULL_TRAIN_TEST=1` when running `framework/tests/test_train.py`.

To add a task, put its package beside the others and add it to the workspace members in [pyproject.toml](pyproject.toml). Update the workspace lock with `uv lock`. For a task using the current framework, generate and validate a portable framework lock with

```sh
uv run biomarl-workspace snapshot-framework --framework-root framework --task-root tasks/population_size --portable
uv run biomarl-workspace validate --task-root tasks/population_size
```

Use the intended task directory in both commands. The snapshot records the selected source, version and capabilities. Preserve each published run’s training identity when updating active code. Maintain this checkout directly. The public release has no dependency on a separate experiment catalog.

## Authorship and citation

Ethan Richman developed Teloscope. If you find this work useful, please cite **Richman and Elowitz (2026)**.

Copyright 2025–2026 California Institute of Technology (Caltech). Licensed under the [Apache License 2.0](LICENSE). See the [notice](NOTICE).
