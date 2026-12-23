# Traveling waves

*Signal dynamics*

A sheet of cells learns to propagate waves of secA release across the tissue with a period of 12 h. No clock, cue or preferred direction is provided.

## Task

**Initial state and perturbations.** 104 A cells form a fixed sheet, with 100 on a grid and four in its interior.

**Cells.** Cells sense the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release and uptake of each signal and the display of each surface ligand.

**Reward.**

$$R = 0.2\,Q + 0.5\,W + 0.3\,P$$

$Q$ measures the quality of the 12 h cycle and $P$ persistence across cycles. For the global reward, $W$ is the power of waves traveling in one direction, so that standing waves score zero. For the individual reward, $W$ is the agreement of a cell with the phase of the selected wave.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/traveling_waves_basic_environment.yaml`](configs/traveling_waves_basic_environment.yaml), selected by the name `teloscope/traveling_waves`.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/traveling-waves-s1024-seed0) and [2](runs/manifest-retrain-s1024-p100-seed2).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/traveling_waves/runs/seed1 --output traveling_waves.mp4
uv run --locked python scripts/retrain.py tasks/traveling_waves/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/traveling_waves run.steps=1 \
  training.use_two_stream_rewards=true training.global_credit_mode=agent_life_gae \
  training.agent_global_critic_input_profile=compact_state
```
