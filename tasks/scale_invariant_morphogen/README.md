# Scale-invariant morphogen

*Positional patterning*

A growing tissue learns to keep a central secA domain at a fixed size.

## Task

**Initial state and perturbations.** 1 to 6 A cells begin in the central unit square. Each cell that is able to divide does so with probability 0.1 per step, so growth is imposed and is not under control of the policy.

**Cells.** Cells sense the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release of each signal and the display of each surface ligand.

**Reward.**

$$R_g = e^{-4E}$$

$E$ averages the errors of the secA field inside and outside a central disk of radius 0.85. The target is 1 inside and 0 outside.

The [task specification](task_spec.md) records the design of the default configuration, which differs from the published task as described below.

## Configuration

The published policies were trained with [`configs/scale_invariant_morphogen_paper.yaml`](configs/scale_invariant_morphogen_paper.yaml), selected by the name `teloscope/scale_invariant_morphogen_paper`. The default configuration, `teloscope/scale_invariant_morphogen`, is an earlier version that starts from one cell and rewards secA release by the seven central cells, instead of the extracellular field.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/circular-field-box1to6-max128-s1024-p100-seed0) and [2](runs/manifest-retrain-s1024-p100-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/scale_invariant_morphogen/runs/seed1 --output scale_invariant_morphogen.mp4
uv run --locked python scripts/retrain.py tasks/scale_invariant_morphogen/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/scale_invariant_morphogen_paper run.steps=1
```
