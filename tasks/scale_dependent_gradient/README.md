# Scale-dependent gradient

*Positional patterning*

A growing tissue learns to maintain a secA gradient that stretches with its length.

## Task

**Initial state and perturbations.** 10 source cells (S) line the left edge and 5 to 10 A cells lie on the adjacent line. Each A cell that is able to divide does so with probability 0.25 per step.

**Cells.** Both types learn. Each senses the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells it touches. Each controls the release of the signals and the display of the surface ligands. Division is imposed.

**Reward.**

$$R_g = \frac{1}{1+E/0.2^2}$$

$E$ is the mean squared error of the secA field against a linear decline from 1 at the source to 0 at the farthest A cell.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/scale_dependent_gradient_basic_environment.yaml`](configs/scale_dependent_gradient_basic_environment.yaml), selected by the name `teloscope/scale_dependent_gradient`.

## Trained policies

[seed2](runs/seed2) (training seed 2) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed2/mechanism/mathematics.md), [symbolic policy](runs/seed2/mechanism/symbolic_policy.py) and [validation record](runs/seed2/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/growing-gradient-base-s1024-h200-seed0) and [1](runs/manifest-retrain-s1024-p100-seed1).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/scale_dependent_gradient/runs/seed2 --output scale_dependent_gradient.mp4
uv run --locked python scripts/retrain.py tasks/scale_dependent_gradient/runs/seed2
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/scale_dependent_gradient run.steps=1
```
