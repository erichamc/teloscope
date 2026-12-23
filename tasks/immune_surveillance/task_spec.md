# Immune surveillance

This specification describes the default configuration, `teloscope/immune_surveillance`. The published policies were trained with `teloscope/immune_surveillance_paper`, and the [README](README.md) describes the differences.

## Objective and decisions

Learn joint tissue population control and immune surveillance during recurrent
pathogen immigration. A should stay near 64 cells; B should suppress C while
limiting collateral loss of A. Recognition, patrolling, signaling and ligK
control are learned. The pathogen carries a constitutive local contact marker.
A and C have identical susceptibility configurations.

## Environment and mechanisms

| Component | Contract |
| --- | --- |
| World | 10x10 periodic 2-D, 64x64 grid, spectral_wrap solver, full reflection symmetry, one hour per step |
| A | Trainable, reset 1–48, capacity 128, radius .5, passive repulsion, no learned movement, 21-hour division timer |
| B | Trainable, reset 10–16, capacity 48, radius .5, learned velocity cap .25 per coordinate, 16-hour division timer |
| C | Untrainable, reset zero, capacity 256, radius .1, passive repulsion, no active movement or learned lifecycle |
| Pair forces | Repulsion .30, adhesion/padding zero; all B pairs are excluded symmetrically; A-A, A-C and C-C remain active |
| Biochemistry | No production constraints, machinery caps, receptor control, endocytosis, surface mechanics or sensing noise |

A and B retain the canonical four zero-initialized fields: secA (.02,.20),
secB (.02,.02), secC (.20,.20), secD (.20,.02), with pairs denoting
(diffusion, decay). Both learn surfA/surfB production and decay and
secA..secD production, decay and release. B additionally learns ligK
production, with decay fixed at .1. Numeric policy rate cap is 1.0.

Both actors sense contact sums and x/y directions for surfA, surfB, ligK and
surfC, plus each field's local mean and x/y gradient. Neither actor can express
surfC. No global population, absolute position, target, reward or type-label
shortcut is included. A and B keep two immutable orthogonal TF coordinates.
C has the same TF width but uses random_by_type initialization to avoid
requiring a third orthogonal coordinate; its TF is immutable and has no policy
or observation features.

C declares ligK for susceptibility and surfC for constitutive expression. It
has no secreted channels. Its surfC production and decay rates are fixed at
1.0, giving a steady surface level of 1.0. Native pulse arrivals start with
zero surface state, reach about .632 after their first biochemical update and
.950 after three hours. Marker expression is static, not learned. Same-type
daughters inherit biochemical state through the native division mechanism.

## Lifecycle, arrivals and susceptibility

A and B learn proliferation and self-death; minimum death time is zero.
A has basal death probability .005 per cell per hour. B has no basal turnover.
There are no A/B size pulses, lifecycle mutations or policy mutations.

C has `perturbations.proliferation_prob: .1`. The learned proliferation head
is disabled, while its configured minimum division time of one hour gates
basal births. C has no basal or learned self-death. It remains killable by ligK.
C size pulses sample integer additions uniformly from 0..3 and independently
resample intervals from 32..48, inclusive. Pulses repeat, including after an
empty draw. Additions use free C slots and uniform random world positions;
division places daughters near their parent. Population clamps are 0..256.
Native timing fires a pulse when the incoming state's zero-based `step_idx`
equals its scheduled value; a pulse scheduled at 32 appears in state 33.

A and C use exactly the same susceptibility block:

```yaml
surface:
  ligK: {midpoint: 0.75, steepness: 20.0, reducer: sum}
field: {}
```

Their per-step death probability is `sigmoid(20*(exposure-.75))`, using the
same native geometry-weighted sum. Zero exposure has residual probability
about 3.06e-7. B is not susceptible. Different radii change physical contact
reach: A-B is 1.0 and C-B is .6; equal susceptibility parameters do not imply
equal exposure at every center distance. Contact sensing and killing remain
available despite B's force exclusion. All contact allocations cover 432 slots.

## Rewards and training

| Term | Scope | Weight | Exact score |
| --- | --- | ---: | --- |
| proliferation | global | 1 | exp(-abs(N_A-64)/8) |
| elimination_fraction | global | 1 | 1-N_C/256 |

Both terms are evaluated each step, without burn-in or an episode-only hook.
The denominator is C capacity, independent of current A/B counts and initial
C count. Total reward ranges from approximately zero to 2; one fewer C raises
the pathogen term by 1/256. No new reward provider is required.

Training uses MAPPO, 1,024 updates, 64
environments, horizon 256, minibatch 8,192, actor [64,64], value [128,128],
two reward streams, agent_life_gae and compact_state agent-global critic,
wG=1, gamma/global_return_gamma=.99, lambda .95, FP32. Entropy decays linearly
.002 to zero and learning rate 5e-4 to 5e-6 across 1,024 updates. No training
or deployment is part of setup validation.

## Scale and validation limits

The 10x10 world preserves the agreed Population control geometry. A at target has
summed disc fraction .503; C at capacity contributes .0804. At B=13, uniform
positions give .147 expected B contacts per C; repulsion and learned motion
change this estimate. B crosses one world axis in 40 hours at maximum speed.
The nominal diffusion lengths sqrt(D/decay) are .316..3.162 world units,
or 2.02..20.24 grid cells at voxel length .15625. The adapter converts physical
diffusion to the discrete solver coefficient using grid spacing squared.
Field decay times are 5 or
50 hours; field concentrations depend on learned secretion and no saturation
or physical production limit is added.

Long-run immigration averages .0375 cells/hour. Without killing or capacity,
mean growth at .1 per hour doubles in 7.27 hours; this is not a prediction of
the stochastic time to reach capacity. The task analysis checks these numbers,
marker dynamics, ligand scaling and exact baseline reward values.

Future success should be measured by A target error and extinction, mean and
peak C burden, clearance/recovery after arrivals, time at capacity, B count
and collateral A death. Setup tests establish executability and mechanics,
not successful learning or full-training memory/runtime feasibility.
