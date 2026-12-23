# Partner sorting

*Mobile assembly*

Two mixed cell types learn to separate into compact clusters of their own type.

## Task

**Initial state and perturbations.** 16 A and 16 B cells begin mixed in the same box.

**Cells.** Both types learn. Each senses the level and gradient of four secreted signals (secA–D), and the amount and direction of three surface ligands on the cells it touches. Each controls the release of the signals, the display of the surface ligands and its own movement.

**Reward.**

$$R_i = C\,\frac{S}{S+O}, \qquad R_g = \mathrm{mean}(R_i)$$

Here $C$ is the mean closeness to cells of the same type, and $S$ and $O$ are the counts of same-type and other-type neighbors, weighted by the gap between cell surfaces.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/partner_sorting_basic_environment.yaml`](configs/partner_sorting_basic_environment.yaml), selected by the name `teloscope/partner_sorting`.

## Trained policies

[seed2](runs/seed2) (training seed 2) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed2/mechanism/mathematics.md), [symbolic policy](runs/seed2/mechanism/symbolic_policy.py) and [validation record](runs/seed2/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/default-seed0) and [1](runs/manifest-retrain-s1024-p100-seed1).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/partner_sorting/runs/seed2 --output partner_sorting.mp4
uv run --locked python scripts/retrain.py tasks/partner_sorting/runs/seed2
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/partner_sorting run.steps=1
```
