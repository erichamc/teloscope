# Teloscope

Tissue homeostasis, development and immunity emerge from multicellular circuits, in which cells of distinct types sense and respond to one another. The space of possible circuit designs is large, combinatorial and unintuitive, and has remained largely unexplored. Teloscope is a computational framework for de novo design of multicellular circuits. Given a biological task, it finds a circuit that performs the task by multi-agent reinforcement learning, starting from random policies, and formalizes that circuit as an interpretable mathematical model using language-model agents.

The [website](https://erichamc.github.io/teloscope/) runs the trained policies live in the browser, beside the text and figures of the paper.

![Simulations of the trained policies for the 18 survey tasks, playing side by side](docs/survey.webp)

*Circuits learned for the 18 tasks of the survey ([Figure 4A](paper/main_figures/figure4/figure4.png)). Each tile simulates a trained policy for one task. Discs are cells, colored by type within each task, and glows are the ligand fields they secrete. The rewards scored outcomes, and the cells learned how to achieve them. Tiles play at different speeds, and each shows its own clock. The movie is built from the paper's saved simulations by [this script](paper/supplement_analyses/survey_task_grid/movie.py).*

This repository accompanies Richman and Elowitz (2026), [*De novo discovery of multicellular circuits*](https://doi.org/10.64898/2026.12.30.777590). It contains the simulation and training framework, the 21 tasks reported in the paper with their trained policies and extracted mechanisms, and the analyses that build the figures.

**To begin with a coding agent**, paste this line into Claude Code, Codex, Antigravity or a similar assistant.

```text
Clone https://github.com/erichamc/teloscope, read its AGENTS.md, and help me get started. I am new to it, so run the first example, show me what the cells do, and suggest what to try next.
```

[What Teloscope does](#what-teloscope-does) · [Installation](#installation) · [Getting started](#getting-started) · [The paper's tasks](#the-papers-tasks) · [Repository layout](#repository-layout) · [Reproducing the figures](#reproducing-the-figures)

## What Teloscope does

Teloscope solves an inverse design problem. A task specifies what a cell collective should achieve and what its cells are able to do, but not how they should do it. Teloscope returns a circuit that achieves the task and an explanation of how the circuit works. Design proceeds in four stages.

1. **Task specification.** A task configures the environment, the capabilities and constraints of each cell type, and a reward that scores the collective outcome. Constraints include which ligands a cell can sense, produce, secrete or take up, whether it can divide, die, move or differentiate, and which perturbations it must withstand, such as injury or heritable loss of sensing.
2. **Learning.** Cells are simulated as individual agents. Each cell holds internal biochemical state, senses only its local environment and acts on what it senses. All cells of a type share one policy, a small neural network that stands in for the cell's intracellular signaling network. Reinforcement learning adjusts the policy of each cell type until the collective achieves high reward.
3. **Formalization.** Each trained policy is reduced to a small set of equations for how a cell responds to what it senses. The equations are tested by running them in the simulator in place of the neural network.
4. **Explanation.** A mathematical model links the response functions of individual cells to the emergent behavior of the collective, and its predictions are tested in simulation.

Language-model coding agents assist at each stage. Written instructions in the repository allow an agent to translate a plain-language description of a biological problem into a task, to launch and assess training, and to extract and validate a mechanism from a trained policy.

### An example: population size control

Population size control is the first task of the paper. Individual cells have no means of assessing the number of cells in the population, but must continuously choose to proliferate, persist or die. Each cell senses a target signal and a single cytokine that the cells themselves secrete. In the two simulations below, both populations start with 14 cells and a target of nine. The black triangles mark perturbations at hours 200 and 400, at which the simulation adds or removes cells.

| Before training | After training (512 updates) |
| --- | --- |
| ![The untrained population drops from 14 to zero and fails to recover](docs/start/population-untrained.png) | ![The trained population settles near nine, falls to one at hour 201, then recovers](docs/start/population-trained.png) |

The untrained population collapses. In the trained population, a single cell survives the first perturbation and its descendants restore the count to nine. Analysis of this policy in the paper revealed a quorum-sensing circuit in which proliferation and death balance at cytokine concentrations proportional to the target, and Hill functions fit to the learned responses could replace the neural network in simulation.

### Principal findings

Although every policy was trained from randomly initialized weights, the resulting designs repeatedly converged on principles described in natural tissues.

- **Population control.** Teloscope recovered quorum sensing for population size control. When trained in the presence of cells that had lost cytokine sensing, it learned biphasic (paradoxical) growth responses that resist mutant takeover. Both principles extended to control of the ratio between two cell types.
- **Protuberance formation.** A flat layer of cells broke symmetry and extended a long, narrow protuberance using short-range attraction and long-range repulsion. Cells read their local neighborhood geometry from the level and gradient of a single ligand, and used it to decide where to die.
- **Task survey.** Across 18 spatial tasks spanning mobile assembly, symmetry breaking, positional patterning, fate and homeostasis, signal dynamics and immunity, extracted mechanisms included lateral inhibition, self-generated gradients, and restraint of immune killing by healthy cells.

These results suggest that many design principles of multicellular life are dictated by the problems tissues solve, and that Teloscope can serve as a hypothesis generator for natural systems whose circuits remain unknown.

## Installation

Teloscope requires [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python and the locked dependencies. From the root of this repository, run

```sh
uv sync --locked
```

The first run requires an internet connection and installs into `.venv`. No GPU and no experiment-tracking account are needed for the examples below. Training was performed on single NVIDIA GPUs in the paper. The [compute guide](docs/compute.md) describes how to set up a separate GPU environment, a remote machine or a Slurm cluster. The guided examples have been tested on macOS.

## Getting started

### With a coding agent

The repository is organized so that a coding agent can run it and answer questions about it. Paste the line at the top of this page into an assistant that can read files and run commands, or open an existing copy of the **Teloscope folder** in it, and ask in plain language. No terminal command is required.

| Goal | Request |
| --- | --- |
| Run a first example on this computer | **“How do I get started?”** |
| Train on a local or remote GPU | **“Help me set up GPU training.”** |
| Use an existing cluster | **“Help me use my university cluster. Check the setup before submitting anything.”** |
| Watch cells move in a spatial task | **“Show me how cells find a signal.”** |
| See how a circuit is extracted | **“Take me through one circuit in the paper, from the task to the equations.”** |
| Study a new question | **“Help me turn my biological question into a task.”** |

The [tour](framework/.agents/skills/tour/SKILL.md) begins with population size control on the local machine unless another task or machine is chosen. The agent can run the examples, explain the plots and help to modify a task.

**For agents** — Read [AGENTS.md](AGENTS.md). When someone asks how to get started, follow [the tour skill](framework/.agents/skills/tour/SKILL.md). Offer local, GPU and cluster options in your first reply. Run the chosen example and show the result.

### From the command line

The following commands list the starter examples and simulate the population size task before and after training.

```sh
uv run --locked biomarl-example list
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example watch population_size
```

The resulting plots, `untrained.png` and `trained.png`, are written to `runs/examples/population_size/` and correspond to the two panels above. The included weights can produce a [framework version warning](runtimes/README.md#what-the-checks-establish).

To train a policy from random weights, run

```sh
uv run --locked biomarl-example train population_size --updates 128
```

This takes about 11 minutes on a 14-core Apple M4 Pro laptop. The command printed at the end of training simulates the new policy under the same initial conditions as the plots above. The [first experiment](docs/start/README.md) describes each step, including how to change a constraint of the task and retrain. A second starter example, [Find the source](framework/examples/README.md), is a spatial task in which cells learn to move toward a secreting cell.

### Train and simulate a task from the paper

The tasks in the paper can be selected by name, except for Organizer election, which runs in [an archived version](runtimes/README.md#train-organizer-election). The following commands train the Cued aggregation task for one update, and then render a movie of one of the paper's trained policies.

```sh
uv run --locked biomarl-train experiment=teloscope/cued_aggregation run.steps=1
uv run --locked biomarl-animate tasks/cued_aggregation/runs/seed2 --output cued_aggregation.mp4
```

By default, training saves policies under `runs/artifacts/` and leaves external logging off. Historical packages preserve their original defaults, so pass `logging=off` when training with one.

### The paper as a guide

The paper is a worked example of how Teloscope is used, from a biological question to a tested mechanism. Each stage can be read in the paper, inspected in the repository and repeated for a new task.

| Stage | Example in the paper | In the repository |
| --- | --- | --- |
| Specify a task | Population size control, Fig. 1F, G | [Task description](tasks/population_size/README.md) |
| Learn a policy | Fig. 1H, I | [Trained policy](tasks/population_size/runs/naive) |
| Formalize it as equations | Response functions and symbolic circuit, Fig. 1J–O | [Fitted equations and their test](tasks/population_size/runs/naive/mechanism/README.md) |
| Extract a spatial mechanism | Spot spacing, Fig. 4C | [Mathematical model](tasks/spot_spacing/runs/seed1/mechanism/mathematics.md), [symbolic policy](tasks/spot_spacing/runs/seed1/mechanism/symbolic_policy.py) and [validation record](tasks/spot_spacing/runs/seed1/mechanism/record.md) |
| Change a constraint and compare | Cells that lose sensing, Fig. 2A–D | [Policy trained with mutants](tasks/population_size/runs/sensing-mutant-trained) |

The [paper guide](framework/.agents/skills/paper-guide/SKILL.md) gives the instructions that an agent follows at each stage. The tasks, training settings and forms of equation in the paper were chosen for its questions. They are a starting point, and other questions will call for other choices.

## The paper's tasks

The [task index](tasks/README.md) lists all 21 tasks and 421 trained runs. Each task folder holds the task description, its configuration and reward code, and the trained policies used in the paper. Where a mechanism was extracted, the run folder also holds the symbolic controller, the mathematical model and the record of its validation.

| Group | Tasks | Figure |
| --- | --- | --- |
| Well-mixed population control | [Population size control](tasks/population_size), [Cell type ratio control](tasks/population_ratio) | 1, 2 |
| Spatial morphogenesis | [Protuberance formation](tasks/protuberance_formation) | 3 |
| Mobile assembly | [Cued aggregation](tasks/cued_aggregation), [Group sizing](tasks/group_sizing), [Partner sorting](tasks/partner_sorting), [Core–shell assembly](tasks/core_shell_assembly), [Noisy migration](tasks/noisy_migration) | 4 |
| Symmetry breaking | [Axis selection](tasks/axis_selection), [Organizer election](tasks/organizer_election), [Spot spacing](tasks/spot_spacing) | 4 |
| Positional patterning | [Positional domains](tasks/positional_domains), [Scale-invariant morphogen](tasks/scale_invariant_morphogen), [Scale-dependent gradient](tasks/scale_dependent_gradient) | 4 |
| Fate and homeostasis | [Stem proportioning](tasks/stem_proportioning), [Population control](tasks/population_control), [Developmental zonation](tasks/developmental_zonation) | 4 |
| Signal dynamics | [Synchronized oscillation](tasks/synchronized_oscillation), [Traveling waves](tasks/traveling_waves), [Signal relay](tasks/signal_relay) | 4 |
| Immunity | [Immune surveillance](tasks/immune_surveillance) | 4 |

## Repository layout

| Location | Contents |
| --- | --- |
| [framework/](framework/README.md) | BioMARL, the simulator, learning algorithm, analysis and rendering tools, with two starter examples. Its README describes the model and the method in detail. |
| [tasks/](tasks/README.md) | One installable package per task, with configurations, reward code, trained policies and extracted mechanisms |
| [runtimes/](runtimes/README.md) | Archived framework and task code for runs trained with an earlier version, and the checks that select the code for each run |
| [paper/](paper/figures_manifest.md) | Figures, measurements, replay checks and build commands, with the [manuscript and supplementary files](paper/submission/README.md) |
| [docs/](docs/start/README.md) | The first experiment and the [compute guide](docs/compute.md) |
| [AGENTS.md](AGENTS.md) | Where a coding agent starts, and how it should work in this repository. Codex and Antigravity read it directly, and Claude Code reads it through `CLAUDE.md` |
| [framework/.agents/skills/](framework/.agents/skills/) and [framework/skills/](framework/skills/) | Written instructions for coding agents: the tour, the guide to the paper, task specification and evaluation, training launch and assessment, mechanism extraction and grading, and figure conventions |

## Train other tasks

Any published policy can be trained again from its saved settings. The following command restores the task, network, learning algorithm and seed of a run. It uses the current framework for 381 of the runs, and [an archived version](runtimes/README.md) for the 40 runs that need one.

```sh
uv run --locked python scripts/retrain.py tasks/axis_selection/runs/seed0
```

This repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. The new policy is written to `runs/retrain/`.

To train a task with other settings, select it by name or give its YAML file.

```sh
uv run --locked biomarl-train experiment=teloscope/axis_selection_paper run.steps=1
uv run --locked biomarl-train experiment_file=tasks/axis_selection/configs/axis_selection_paper.yaml logging=off run.steps=1
```

For some tasks the plain name selects a later or earlier version than the one in the paper, and the name ending in `_paper` selects the published version. The [task index](tasks/README.md#train-a-task) lists the name to use for each task. A name selects only the task. The network and learning algorithm take their default values unless they are set on the command line.

Synchronized oscillation, Traveling waves and Signal relay need the following settings when they are selected by name. Signal relay also needs `training.horizon=96` for the published version, or `training.horizon=192` for the default version.

```sh
training.use_two_stream_rewards=true training.global_credit_mode=agent_life_gae training.agent_global_critic_input_profile=compact_state
```

A single update only tests that training starts. Hardware-specific runner profiles were not validated on an NVIDIA GPU for this release. The [compute guide](docs/compute.md) describes how to set up a separate GPU environment or a Slurm job.

## Reproducing the figures

The [paper build](paper/figures_manifest.md) regenerates the five main figures, the supplementary figures and the mechanism atlas from the trained policies and released measurements.

```sh
uv sync --locked --group paper
uv run --locked --group paper python paper/build.py
```

By default the figures are drawn from the released measurements. With `--measure`, the build first repeats the analyses of the trained policies and of the extracted mechanisms that are listed in the [figure index](paper/figures_manifest.md#repeating-the-analyses).

The [manuscript and supplementary files](paper/submission/README.md#building-the-files) are then built from their text and these figures with `paper/build.py submission`.

Building the figures does not retrain policies. Simulations are stochastic, so the build separately checks 97 saved survey trajectories against their original arrays.

## Check or extend the repository

After a change, run the default tests from the repository root. They cover the simulation environment and the core of the framework, replay the two example policies and take a little over a minute on a laptop.

```sh
uv run --locked pytest -n 4
```

They leave out the slower and more specialized framework tests and the tests of the survey tasks. When a change touches one of those parts, add its tests by path, for example `uv run --locked pytest tasks/spot_spacing/tests`. The files in the default set are listed in [pyproject.toml](pyproject.toml).

The full checks are for releases and for changes across the whole repository. They take about ten minutes.

```sh
uv run --locked pytest -q tests
uv run --locked python scripts/check_release.py
uv run --locked python scripts/test_tasks.py
(cd framework && uv run --locked --all-packages pytest tests -n 4)
```

Use the root workspace and lockfile. The framework's own lock is retained for standalone snapshots. The tests in `tests` confirm that each published configuration equals the one its run was trained with. The release check loads every policy. The full training stress test is available by setting `BIOMARL_FULL_TRAIN_TEST=1` when running `framework/tests/test_train.py`.

Teloscope is intended to grow. Each validated task makes the next one easier to specify and explain, because agents draw on prior tasks as examples. To add a task, put its package beside the others and add it to the workspace members in [pyproject.toml](pyproject.toml). Update the workspace lock with `uv lock`. For a task using the current framework, generate and validate a portable framework lock with

```sh
uv run biomarl-workspace snapshot-framework --framework-root framework --task-root tasks/population_size --portable
uv run biomarl-workspace validate --task-root tasks/population_size
```

Use the intended task directory in both commands. The snapshot records the selected source, version and capabilities. Preserve each published run's training identity when updating active code. Maintain this checkout directly. The public release has no dependency on a separate experiment catalog.

## Scope and limitations

In this first implementation, Teloscope addresses tasks in up to two spatial dimensions, using cells that lack detailed shape, polarity and metabolism. Signal-processing behaviors are not linked to specific genes and proteins. Learned circuits depend on how rewards and constraints are formulated. An extracted mechanism is the simplest supported account that was found of how a task is performed, and is not a claim to be the unique or complete computation implemented by the neural network.

## Authorship and citation

Ethan Richman developed Teloscope. If you find this work useful, please cite Richman and Elowitz (2026), [*De novo discovery of multicellular circuits*](https://doi.org/10.64898/2026.12.30.777590). The same reference is in [CITATION.cff](CITATION.cff).

```bibtex
@article{richman2026denovo,
  title   = {De novo discovery of multicellular circuits},
  author  = {Richman, Ethan and Elowitz, Michael B.},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.30.777590},
  url     = {https://doi.org/10.64898/2026.12.30.777590},
  note    = {Preprint}
}
```

Copyright 2025–2026 California Institute of Technology (Caltech). Licensed under the [Apache License 2.0](LICENSE). See the [notice](NOTICE).
