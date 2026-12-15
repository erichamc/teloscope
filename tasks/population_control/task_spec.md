# Population control

## Objective

Train one homogeneous A-cell population to reach and maintain exactly 64 live
cells under variable low-count resets, signed in-episode size perturbations,
and continuous stochastic cell loss. The scientific phenotype is population
homeostasis; the reward does not prescribe whether an individual policy action
should be proliferation or death.

## Environment contract

- Inherit Scale-invariant morphogen's 2-D 10 x 10 periodic world, 64 x 64 spectral field grid,
  four `secA`--`secD` fields, two surface channels, passive repulsion, and no
  learned velocity.
- Increase A-cell radius from 0.25 to 0.5. Keep the Scale-invariant morphogen saved contact
  radius at 0.5; the current 2-D runtime consequently uses physical contact
  reach `2 * 0.5 + 0 = 1.0`.
- Use one trainable A type with capacity 128. At reset, draw the living count
  uniformly from integers 1 through 48 and place cells uniformly at random.
- Preserve Scale-invariant morphogen's surface production/decay and secreted
  production/decay/release actions and observables. Endocytosis and receptors
  remain absent. There is no production constraint or learned movement.
- Enable both learned proliferation and learned death. Use the closest 2-D
  size-control prior's 21-hour division refractory period and zero-hour death
  refractory period.
- Disable basal proliferation and spontaneous births. Apply independent 0.005
  exogenous death probability to each living cell each step.
- Enable transient signed population pulses with integer delta from -24 through
  +24, intervals from 64 through 96 steps, and post-event live-count clamp
  1--128.

## Reward and training

Use the built-in global smooth population-count objective
`exp(-abs(N_A - 64) / 8)`, weight 1.0, with no burn-in. This objective pays only
the realized population phenotype and is symmetric above and below target.

Inherit Scale-invariant morphogen's seed-0 P100 MAPPO training envelope: 1,024 updates,
64 environments, 256-step horizon, agent-life GAE global credit, compact-state
global critic, gamma 0.9, lambda 0.95, 8,192 minibatch size, fp32 policy
compute, and the same entropy and learning-rate schedules.

## Success signature

A learned policy should approach 64 from every reset count, recover toward 64
after positive and negative pulses, replace stochastic losses, and avoid
extinction or sustained capacity saturation. Training completion alone is not
an assessment of biological success; assessment is a separate explicit phase.
