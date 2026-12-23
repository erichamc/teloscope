# Core–shell assembly

*Mobile assembly*

Two mixed cell types learn to assemble a compact core of A cells enclosed by a shell of B cells.

## Task

**Initial state and perturbations.** 16 A and 16 B cells begin mixed in a central disk.

**Cells.** Both types learn. Each senses the level and gradient of four secreted signals (secA–D), and the amount and direction of three surface ligands on the cells it touches. Each controls the release of the signals, the display of the surface ligands and its own movement.

**Reward.**

$$R_g = G, \qquad R_i = G\,(0.35+0.65\,h_i) - 0.004\,v_i^2$$

$G$ combines the radial order of the two types, contact at their interface, the coverage and uniformity of the shell, connectivity, compactness and the filling of the core. $h_i$ is the local credit of a cell and $v_i$ is its active speed.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/core_shell_assembly_basic_environment.yaml`](configs/core_shell_assembly_basic_environment.yaml), selected by the name `teloscope/core_shell_assembly`.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/default-seed0) and [2](runs/manifest-retrain-s1024-p100-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/core_shell_assembly/runs/seed1 --output core_shell_assembly.mp4
uv run --locked python scripts/retrain.py tasks/core_shell_assembly/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/core_shell_assembly run.steps=1
```
