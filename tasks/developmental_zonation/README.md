# Developmental zonation

*Fate and homeostasis*

A small population of stem cells beside a fixed stroma learns to build a tissue whose composition changes from left to right.

## Task

**Initial state and perturbations.** 10 stromal cells (S) and 5 to 10 stem cells (SC1) occupy adjacent lines at the left edge.

**Cells.** All five types learn. Each senses the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells it touches. Each controls the release of the signals and the display of the surface ligands. SC1 divides to give SC1, SC2, A or B, and SC2 divides to give SC2, A or B. SC2 also controls its movement, and SC2, A and B can die.

**Reward.**

$$R_g = \mathrm{mean}_z(Q_z) - 0.5\,P_s - 0.5\,P_c$$

$Q_z$ scores the count and composition of a zone. Each of the three zones has a target of 30 cells, with A fractions of 0.2, 0.5 and 0.8 from left to right. $P_s$ and $P_c$ measure residual stem cells and crowding.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/developmental_zonation_basic_environment.yaml`](configs/developmental_zonation_basic_environment.yaml), selected by the name `teloscope/developmental_zonation`. `configs/developmental_zonation_terminal_environment.yaml` is a variant that was not used for the published policies.

## Trained policies

[seed0](runs/seed0) (training seed 0) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed0/mechanism/mathematics.md), [symbolic policy](runs/seed0/mechanism/symbolic_policy.py) and [validation record](runs/seed0/mechanism/record.md) describe the extracted mechanism. The other training seeds are [1](runs/lambda99-base-tf0-s1024-seed1) and [2](runs/lambda99-base-tf0-s1024-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/developmental_zonation/runs/seed0 --output developmental_zonation.mp4
uv run --locked python scripts/retrain.py tasks/developmental_zonation/runs/seed0
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/developmental_zonation run.steps=1
```
