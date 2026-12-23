# Spot spacing

*Symmetry breaking*

A sheet of identical cells learns to maintain many isolated B cells, each surrounded only by A cells.

## Task

**Initial state and perturbations.** 127 A cells occupy a central hexagonal patch. A fixed external gradient, fieldX, spans the tissue.

**Cells.** Both types learn, and cells can switch between A and B. They sense the level of fieldX, the level and gradient of four secreted signals (secA–D), and the amount and direction of the surface ligands on the cells they touch. Each type displays its own surface ligand at a fixed level. Cells control the release and uptake of each signal and the switch of fate. They do not move.

**Reward.**

$$R_g = \frac{n_\mathrm{spot} - 0.05\,n_\mathrm{lost}}{127}$$

A spot is a B cell that has at least one neighbor and only A neighbors. $n_\mathrm{lost}$ counts the spots whose B cell switches fate in the step.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/spot_spacing_paper.yaml`](configs/spot_spacing_paper.yaml), selected by the name `teloscope/spot_spacing_paper`. The default configuration, `teloscope/spot_spacing`, is an earlier version in which a fixed population of A cells learns a sparse pattern of secA concentration, without switching fate. `teloscope/spot_spacing_no_fieldx` removes its external gradient, and `teloscope/spot_spacing_coarse_persistent` and `teloscope/spot_spacing_simple_persistent` change how the persistence of the pattern is scored. None of these versions was used for the published policies.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/seed0) and [2](runs/seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/spot_spacing/runs/seed1 --output spot_spacing.mp4
uv run --locked python scripts/retrain.py tasks/spot_spacing/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/spot_spacing_paper run.steps=1
```
