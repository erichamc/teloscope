# Cued aggregation

*Mobile assembly*

Cells learn to gather when an environmental cue is high and to disperse when it is low. The cue is the same everywhere and changes over time, so cells must switch repeatedly between the two states.

## Task

**Initial state and perturbations.** 24 A cells are scattered uniformly. The cue takes a new level between 0 and 1 every 48 to 80 h.

**Cells.** Cells sense the level of the cue, the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release of each signal, the display of each surface ligand and their own movement. There is no passive adhesion, so cohesion must come from movement.

**Reward.**

$$R_i = c\,(1-e^{-k/1.5}) + (1-c)\,e^{-k/0.25} - 0.005\,v^2, \qquad R_g = \mathrm{mean}(R_i)$$

Here $c$ is the cue level, $k$ is the distance-weighted number of neighbors and $v$ is the active speed.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/cued_aggregation_basic_environment.yaml`](configs/cued_aggregation_basic_environment.yaml), selected by the name `teloscope/cued_aggregation`.

## Trained policies

[seed2](runs/seed2) (training seed 2) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed2/mechanism/mathematics.md), [symbolic policy](runs/seed2/mechanism/symbolic_policy.py) and [validation record](runs/seed2/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/default-seed0) and [1](runs/manifest-retrain-s1024-p100-seed1).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/cued_aggregation/runs/seed2 --output cued_aggregation.mp4
uv run --locked python scripts/retrain.py tasks/cued_aggregation/runs/seed2
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/cued_aggregation run.steps=1
```
