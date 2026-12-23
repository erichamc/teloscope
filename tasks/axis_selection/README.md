# Axis selection

*Symmetry breaking*

A disk of identical, stationary cells learns to choose a direction and to maintain one axis of secA polarity along it. No side is marked at the start.

## Task

**Initial state and perturbations.** 37 A cells occupy a central hexagonal patch.

**Cells.** Cells sense only the levels of four secreted signals (secA–D) and the summed amounts of two surface ligands on the cells they touch. They receive no gradient or contact direction. They control the release of each signal and the display of each surface ligand.

**Reward.**

$$R_g = A\,C\,P\,\frac{1+B}{2}$$

$A$ is the alignment of the secA profile with an axis, $C$ the contrast between the poles, $P$ the purity of a single axis, and $B$ the proximity of the pole to the boundary. Scoring starts at step 16.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/axis_selection_paper.yaml`](configs/axis_selection_paper.yaml), selected by the name `teloscope/axis_selection_paper`. The default configuration, `teloscope/axis_selection`, differs only in the coordinate encoding of directional inputs. This task uses none, so the two define the same inputs.

## Trained policies

[seed0](runs/seed0) (training seed 0) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed0/mechanism/mathematics.md), [symbolic policy](runs/seed0/mechanism/symbolic_policy.py) and [validation record](runs/seed0/mechanism/record.md) describe the extracted mechanism. The other training seeds are [1](runs/seed1) and [2](runs/seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/axis_selection/runs/seed0 --output axis_selection.mp4
uv run --locked python scripts/retrain.py tasks/axis_selection/runs/seed0
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/axis_selection_paper run.steps=1
```
