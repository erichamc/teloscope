# Training And Policy Guidelines

These guidelines are synthesized from inspected canonical BioMARL artifacts and should be baked into plausibility review. They are defaults, not laws; deviations are acceptable when the report explains why.

## Canonical Defaults

Flag deviations from these settings unless intentional:

- `gamma=0.9`
- `use_two_stream_rewards=true`
- `use_value_normalization=true`
- `mask_alive=true`
- `reset_zero=true`
- `deterministic_birth_death=false`
- `policy.params.receptor_gate=false`

`policy.params.receptor_gate=false` is the default behavior for `policy=generic`. Treat explicit `policy.params.receptor_gate=true` as a warning or critical risk unless the task explicitly intends receptor-gated policy behavior.

## Lambda

- Use `lam=0.95` for population-size/control-like tasks.
- Use `lam=0.9` for aggregation and ratio-like tasks.
- Allow deviations when temporal credit assignment is the hypothesis being tested.

## Training Budget

Treat `run.steps=512` as calibration unless the task has prior evidence that 512-step training is sufficient. Prefer larger budgets for:

- complex spatial communication,
- mechanics-heavy tasks,
- multi-stage coordination,
- interpretability-grade variants,
- variants intended to support biological claims rather than screen hypotheses.

## Horizon

Choose `horizon` from first principles rather than a task-specific lookup table. Compare horizon against:

- movement distance at configured velocity,
- diffusion/decay time and field half-life,
- division and death timing floors,
- perturbation intervals,
- expected communication or coordination delay,
- time needed to establish a steady state before scoring.

Flag horizons shorter than the required biological or communication timescale unless the run is intentionally a short screening run.

## Minibatches

Do not compare raw `minibatch_size` across tasks. For each trainable type, compute:

`floor(horizon * num_envs * max_agents / minibatch_size)`

Prefer fewer minibatches subject to memory limits. High minibatch counts are acceptable for high-agent 2D tasks when memory-driven, but should be recorded explicitly.

## Learning Rate And Entropy

- Standard learning rate is `5e-4`.
- `1e-3` requires an explicit schedule and KL guard.
- Entropy is usually `0.002` with decay for shorter/calibration runs.
- Longer runs that should preserve learned behavior often use fixed or lower entropy around `0.001`.
- Flag unscheduled high entropy or high learning rate unless the run is explicitly intended to preserve exploration over a longer budget.

Schedule semantics in MAPPO:

- Enabled entropy schedules with `start: null` decay from `entropy_coef` to `0.0`.
- Enabled learning-rate schedules with null endpoints decay from `learning_rate` to one tenth of that value over optimizer steps.

## wG And Reward Streams

- Use `wG=1.0` with schedule disabled for global-only tasks.
- Use a ramp such as `0 -> 0.5` or `0 -> 0.7` for mixed individual/global tasks.
- Flag meaningful global rewards with `wG=0` because they are logged but not optimized.
- Flag mixed individual/global tasks with fixed `wG=1.0` unless the individual rewards are intended only as diagnostics.
