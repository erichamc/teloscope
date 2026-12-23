# Noisy migration

*Mobile assembly*

A group of cells learns to find a distant cell that emits a noisy attractant.

## Task

**Initial state and perturbations.** 32 A cells begin in a central disk. One stationary emitter lies 3.5 to 4 units from the center and releases secA. The secA field carries environmental and spatial noise.

**Cells.** A cells sense the level and gradient of secA–D, and the amount and direction of two surface ligands on the cells they touch. They control the release of secB, secC and secD, the uptake of all four signals, the display of each surface ligand and their own movement. They cannot release secA. The emitter has no policy.

**Reward.**

$$R_g = \mathrm{mean}_i\left(e^{-d_i/2}\right)$$

Here $d_i$ is the distance from an A cell to the emitter. Cooperation and cohesion are available strategies and are not rewarded.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/noisy_migration_basic_environment.yaml`](configs/noisy_migration_basic_environment.yaml), selected by the name `teloscope/noisy_migration`.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/tf-alpha0-s1024-l40s-seed0) and [2](runs/tf-alpha0-s1024-l40s-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/noisy_migration/runs/seed1 --output noisy_migration.mp4
uv run --locked python scripts/retrain.py tasks/noisy_migration/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/noisy_migration run.steps=1
```
