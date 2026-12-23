# Protuberance formation

*Spatial morphogenesis*

A layer of cells on a stationary basement learns to grow a single long, narrow protuberance.

## Task

**Initial state.** 20 A cells and 20 basement cells begin in adjacent, equally spaced rows. The A population can grow to 128 cells.

**Cells.** Both types learn. Cells sense the level and gradient of two ligands, one with a short range and one with a long range. A cells control the production and release of both ligands, division, death, the production and decay of a homophilic surface ligand, and their velocity while in contact with other cells. An A cell can divide at most once in 21 h. Basement cells control the production and release of both ligands. They do not move, divide or die. A cells adhere to the basement through a pair of heterophilic surface ligands held at a fixed level.

**Reward.** The reward is shared by all cells. It combines a term for growth with a score for the best bud, which rewards length, narrowness and attachment to the basement. The objective is `anchored_protrusion_v4` in [the reward code](src/teloscope_protuberance_formation/rewards.py).

## Configuration

The policy in Fig. 3 was trained with [`configs/protuberance_formation_paper.yaml`](configs/protuberance_formation_paper.yaml), selected by the name `teloscope/protuberance_formation_paper`. The other published policies vary the signals, adhesion, motility and mutation of the cells, and each run folder holds its own configuration.

The default configuration, `teloscope/protuberance_formation`, is an earlier task in which cells begin in a central disk and grow into one connected rod. The [task specification](task_spec.md) describes this earlier task. It was not used for the published policies.

## Trained policies

[two-signal](runs/two-signal) is the policy analyzed in Fig. 3. Its [mechanism](runs/two-signal/mechanism/README.md) is described with a symbolic policy. The other 111 [runs](runs) supply the comparisons in Fig. 3 and the supplement.

The following commands, run from the repository root, render a movie of the analyzed policy, train it again from its saved settings, and begin training on this task with other settings.

```sh
uv run --locked biomarl-animate tasks/protuberance_formation/runs/two-signal --output protuberance.mp4
uv run --locked python scripts/retrain.py tasks/protuberance_formation/runs/two-signal
uv run --locked biomarl-train experiment=teloscope/protuberance_formation_paper run.steps=1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU.
