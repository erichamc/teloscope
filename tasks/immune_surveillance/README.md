# Immune surveillance

*Immunity*

Mobile surveillance cells learn to find and eliminate rare, proliferating C cells while sparing the host tissue.

## Task

**Initial state and perturbations.** 100 host cells (A) occupy a lattice and 10 to 16 surveillance cells (B) are placed at random. 1 to 3 C cells enter once, at 48 to 72 h. A and C divide stochastically.

**Cells.** Only B learns. B cells sense the level and gradient of four secreted signals (secA–D), and the amount and direction of the surface ligands on the cells they touch, which include ligA on host cells and surfC on C cells. They control the release of each signal, the display of three surface ligands, division, death and their own movement. One of these ligands, ligK, can kill either an A or a C cell on contact.

**Reward.**

$$R_g = 2\left(1-\frac{N_C}{256}\right) + e^{-|N_A-100|/8}, \qquad R_i = D_i - 0.01\,v_i^2$$

$N_A$ and $N_C$ are the numbers of living host and C cells, $D_i$ counts the deaths of C cells beside a B cell, and $v_i$ is its active speed.

The [task specification](task_spec.md) records the design of the default configuration, which differs from the published task as described below.

## Configuration

The published policies were trained with [`configs/immune_surveillance_paper.yaml`](configs/immune_surveillance_paper.yaml), selected by the name `teloscope/immune_surveillance_paper`. The default configuration, `teloscope/immune_surveillance`, is an earlier version in which host cells also learn, the target is 64 host cells and C cells enter repeatedly.

## Trained policies

[seed2](runs/seed2) (training seed 2) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed2/mechanism/mathematics.md), [symbolic policy](runs/seed2/mechanism/symbolic_policy.py) and [validation record](runs/seed2/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/survey-base-tfoff-s1024-seed0) and [1](runs/survey-base-tfoff-s1024-seed1).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/immune_surveillance/runs/seed2 --output immune_surveillance.mp4
uv run --locked python scripts/retrain.py tasks/immune_surveillance/runs/seed2
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/immune_surveillance_paper run.steps=1
```
