# Group sizing

*Mobile assembly*

Mobile cells learn to assemble separate groups of six. No cell can observe the size of its group directly.

## Task

**Initial state and perturbations.** 36 to 42 A cells are scattered uniformly. A single pulse at 112 to 144 h adds or removes up to six cells, and the population stays between 36 and 48.

**Cells.** Cells sense the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release of each signal, the display of each surface ligand and their own movement.

**Reward.**

$$R_i = e^{-(|a-6|+|b-6|)/3}, \qquad R_g = \mathrm{mean}(R_i)$$

Here $a$ and $b$ are soft counts of cells, including the cell itself, within an inner radius of 0.83 and an outer radius of 1.67. The reward is highest when six cells are close together and no others are nearby.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/group_sizing_basic_environment.yaml`](configs/group_sizing_basic_environment.yaml), selected by the name `teloscope/group_sizing`.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/default-seed0) and [2](runs/manifest-retrain-s1024-p100-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/group_sizing/runs/seed1 --output group_sizing.mp4
uv run --locked python scripts/retrain.py tasks/group_sizing/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/group_sizing run.steps=1
```
