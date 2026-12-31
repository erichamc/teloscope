# Population size control

*Well-mixed population control*

A population of identical cells learns to hold its size at a target using one secreted cytokine. In the main version, the target changes from episode to episode and cells sense its value.

## Task

**Initial state and perturbations.** 6 to 18 cells begin in a well-mixed volume that holds at most 24. The target is an integer from 4 to 16 and is constant within an episode. Every 200 h a pulse adds or removes up to ten cells. Each cell also divides and dies at random with probability 5 × 10⁻⁴ per hour.

**Cells.** Cells sense the extracellular cytokine and the target. They control the production, decay and release of the cytokine, and their own division and death. A cell can divide at most once in 16 h.

**Reward.** The reward is shared by all cells and begins after the first 50 steps.

$$R_g = e^{-|N-N^*|/2}$$

$N$ is the number of living cells and $N^*$ is the target.

## Configuration

The policy in Fig. 1I–O and Fig. 2B–D was trained with [`configs/population_size_paper.yaml`](configs/population_size_paper.yaml), selected by the name `teloscope/population_size`. For the policy in Fig. 2B, C, the target is fixed at 12 and is not sensed, and each founder cell loses the ability to sense the cytokine with probability 0.1. All of its descendants inherit the loss.

[`configs/population_size_0d_renewal_rerun.yaml`](configs/population_size_0d_renewal_rerun.yaml) and [`configs/population_size_0d_variable_target_renewal.yaml`](configs/population_size_0d_variable_target_renewal.yaml) are earlier versions of the task with a fixed and a variable target.

## Trained policies

| Run | Figure | Training |
| --- | --- | --- |
| [naive](runs/naive) | Fig. 1I–O, Fig. 2B–D | Variable target, without mutation |
| [sensing-mutant-trained](runs/sensing-mutant-trained) | Fig. 2B, C | Fixed target, with heritable loss of cytokine sensing |
| [training-checkpoints](runs/training-checkpoints) | Fig. 1H, Extended Data Fig. 2A, C–F | The policy at updates 0, 4, 8, 20 and 512 |

The [mechanism](runs/naive/mechanism/README.md) of the naive policy is described with its fitted equations. The following commands, run from the repository root, train a policy again from its saved settings, and begin training on this task with other settings.

```sh
uv run --locked python scripts/retrain.py tasks/population_size/runs/naive
uv run --locked biomarl-train experiment=teloscope/population_size run.steps=1
```

The first command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. The [first experiment](../../docs/start/README.md) trains a starter version of this task on a laptop.
