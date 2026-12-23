# Signal relay

*Signal dynamics*

A sheet of cells learns to relay pulses from one edge of the tissue to the opposite edge.

## Task

**Initial state and perturbations.** 104 A cells form a fixed sheet, with 100 on a grid and four in its interior. Two pulses of an external signal, fieldX, arrive at the input edge during a 96 h episode.

**Cells.** Cells sense the level of fieldX, the level and gradient of four secreted signals (secA–D), and the amount and direction of two surface ligands on the cells they touch. They control the release of each signal and the display of each surface ligand.

**Reward.**

$$R(t) = F(t) - \frac{F(t-1)}{0.99}$$

$F$ rewards release of secA while the delayed cue is on over release while it is off, together with coverage and a delay of at most 24 h. Each cell has its own score. The global score uses the mean output at the far edge.

The [task specification](task_spec.md) records the design of the default configuration, which differs from the published task as described below.

## Configuration

The published policies were trained with [`configs/signal_relay_paper.yaml`](configs/signal_relay_paper.yaml), selected by the name `teloscope/signal_relay_paper`. The default configuration, `teloscope/signal_relay`, is an earlier version with 192 h episodes and a single global score. Training requires complete episodes, so `training.horizon` must be 96 for the published version and 192 for the default.

## Trained policies

[seed2](runs/seed2) (training seed 2) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed2/mechanism/mathematics.md), [symbolic policy](runs/seed2/mechanism/symbolic_policy.py) and [validation record](runs/seed2/mechanism/record.md) describe the extracted mechanism. The other training seeds are [0](runs/seed0) and [1](runs/seed1).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/signal_relay/runs/seed2 --output signal_relay.mp4
uv run --locked python scripts/retrain.py tasks/signal_relay/runs/seed2
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/signal_relay_paper run.steps=1 \
  training.use_two_stream_rewards=true training.global_credit_mode=agent_life_gae \
  training.agent_global_critic_input_profile=compact_state training.horizon=96
```
