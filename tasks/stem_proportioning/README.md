# Stem proportioning

*Fate and homeostasis*

Stem cells and their progeny learn to build and maintain equal numbers of two differentiated cell types while differentiated cells are lost at random.

## Task

**Initial state and perturbations.** 1 to 5 stem cells (SC) are scattered uniformly. Each differentiated cell dies with probability 0.005 per step.

**Cells.** All three types learn. Each senses the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells it touches. Each controls the release of the signals and the display of the surface ligands. Stem cells also control division, death and whether a daughter is SC, A or B. Differentiated cells do not divide.

**Reward.**

$$R_g = \frac{1}{(1+u^2)(1+b^2)}, \qquad u=\frac{A+B-96}{16}, \quad b=\frac{A-B}{16}$$

$A$ and $B$ are the counts of the two differentiated types. The reward is highest at 48 of each.

The [task specification](task_spec.md) records the design of the default configuration, which differs from the published task as described below.

## Configuration

The published policies were trained with [`configs/stem_proportioning_paper.yaml`](configs/stem_proportioning_paper.yaml), selected by the name `teloscope/stem_proportioning_paper`. The default configuration, `teloscope/stem_proportioning`, is an earlier version in which only stem cells have a policy and differentiated cells die with probability 0.01 per step. In `configs/stem_proportioning_trainable_ab_environment.yaml`, the differentiated cells also learn.

## Trained policies

[seed0](runs/seed0) (training seed 0) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed0/mechanism/mathematics.md), [symbolic policy](runs/seed0/mechanism/symbolic_policy.py) and [validation record](runs/seed0/mechanism/record.md) describe the extracted mechanism. The other training seeds are [1](runs/manifest-retrain-s1024-p100-seed1) and [2](runs/manifest-retrain-s1024-p100-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/stem_proportioning/runs/seed0 --output stem_proportioning.mp4
uv run --locked python scripts/retrain.py tasks/stem_proportioning/runs/seed0
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/stem_proportioning_paper run.steps=1
```
