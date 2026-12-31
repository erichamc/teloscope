# Cell type ratio control

*Well-mixed population control*

Two cell types learn to maintain equal numbers. Each type releases its own ligand, and both types sense both ligands.

## Task

**Initial state and perturbations.** 2 to 28 cells of each type begin in a well-mixed volume that holds at most 32 of each. Every 192 to 320 h a pulse adds or removes up to 16 cells of each type.

**Cells.** Both types learn. Each senses the extracellular levels of the two ligands and controls the release of its own ligand, its division and its death. The production and intracellular decay of the ligand are fixed. A cell can divide at most once in 22 h.

**Reward.** The reward is shared by all cells.

$$R_g = e^{-|f_A-0.5|/0.12} - n_b$$

$f_A$ is the fraction of cells that are A. $n_b$ is the number of cell types that are extinct or at their maximum.

## Configuration

The policy in Fig. 2F–K, M was trained with [`configs/population_ratio_paper.yaml`](configs/population_ratio_paper.yaml), selected by the name `teloscope/population_ratio`. For the policy in Fig. 2K–M, each founder cell also loses the ability to sense each ligand with probability 0.1. All of its descendants inherit the loss.

[`configs/population_ratio_basic_environment.yaml`](configs/population_ratio_basic_environment.yaml) and [`configs/population_ratio_variable_target_renewal.yaml`](configs/population_ratio_variable_target_renewal.yaml) are earlier versions of the task. Neither was used for the published policies.

## Trained policies

| Runs | Figure | Training |
| --- | --- | --- |
| [clean](runs/clean) | Fig. 2F–K, M | Without mutation |
| [knockout-trained](runs/knockout-trained) | Fig. 2K–M | With heritable loss of ligand sensing |
| [All other runs](runs) | Constraint screen in the supplement | 84 conditions with three seeds each. Two of these 252 policies are the main examples above. |

The mechanisms of the [clean](runs/clean/mechanism/README.md) and [knockout-trained](runs/knockout-trained/mechanism/README.md) policies are described with their symbolic policies. The [measurement tables](../../paper/supplement_analyses/s_ratio/screen) supply the analysis of the screen.

The following commands, run from the repository root, train a policy again from its saved settings, and begin training on this task with other settings.

```sh
uv run --locked python scripts/retrain.py tasks/population_ratio/runs/clean
uv run --locked biomarl-train experiment=teloscope/population_ratio run.steps=1
```

The first command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU.
