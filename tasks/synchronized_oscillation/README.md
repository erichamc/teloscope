# Synchronized oscillation

*Signal dynamics*

A sheet of cells learns to release secA in phase every 12 h. No clock or timing cue is provided.

## Task

**Initial state and perturbations.** 104 A cells form a fixed sheet, with 100 on a grid and four in its interior.

**Cells.** Cells sense the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release and uptake of each signal and the display of each surface ligand.

**Reward.**

$$R = 0.5\,Q + 0.2\,S + 0.3\,P$$

$Q$ measures the quality of the 12 h cycle, $S$ the agreement of phase and $P$ persistence across cycles. The individual reward uses the agreement of a cell with its neighbors. The global reward uses agreement across the sheet.

The [task specification](task_spec.md) records the design of the default configuration, which differs from the published task as described below.

## Configuration

The published policies were trained with [`configs/synchronized_oscillation_paper.yaml`](configs/synchronized_oscillation_paper.yaml), selected by the name `teloscope/synchronized_oscillation_paper`. The default configuration, `teloscope/synchronized_oscillation`, is an earlier version with a single global score for the oscillation and no individual reward.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/individual-global-endocytosis-s1024-seed0) and [2](runs/canonical-base-tf0-s1024-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/synchronized_oscillation/runs/seed1 --output synchronized_oscillation.mp4
uv run --locked python scripts/retrain.py tasks/synchronized_oscillation/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/synchronized_oscillation_paper run.steps=1 \
  training.use_two_stream_rewards=true training.global_credit_mode=agent_life_gae \
  training.agent_global_critic_input_profile=compact_state
```
