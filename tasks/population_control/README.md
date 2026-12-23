# Population control

*Fate and homeostasis*

A population learns to return to 64 cells after repeated gains and losses.

## Task

**Initial state and perturbations.** 1 to 48 A cells are scattered uniformly. Pulses add or remove up to 24 cells every 64 to 96 h, and each cell dies with probability 0.005 per step.

**Cells.** Cells sense the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release of each signal, the display of each surface ligand, division and death. They do not move.

**Reward.**

$$R_g = e^{-|N_A-64|/8}$$

$N_A$ is the number of living cells.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/population_control_basic_environment.yaml`](configs/population_control_basic_environment.yaml), selected by the name `teloscope/population_control`.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/homeostasis-pulse24-death005-s1024-seed0) and [2](runs/manifest-retrain-s1024-p100-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/population_control/runs/seed1 --output population_control.mp4
uv run --locked python scripts/retrain.py tasks/population_control/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/population_control run.steps=1
```
