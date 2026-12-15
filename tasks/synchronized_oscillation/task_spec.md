# Synchronized oscillation

## Objective and decisions

A fixed sheet of type A cells should learn synchronized secA secretion with a
12-hour period, a freely chosen common phase, and participation by every cell.
The user selected actual per-cell secretion as the scored signal and requested
an `episode_reward_fn`. No prescribed oscillator, external clock, target phase,
or actor-visible time is supplied. Shared reset conditions make this a base
oscillation-generation assay; recovery from independently randomized phases is
not part of this baseline.

Use the common survey configuration.
Scale-dependent gradient supplies the executable configuration/package shell. A previous oscillation task is
a visualization-only placeholder with an absent polar oscillator facade, so it
is not a validated reward or dynamics prior. No successful oscillator prior
was found in the canonical manifest.

## Geometry and mechanisms

104 A cells of radius 0.5 populate a 10 x 10 clamp world. Initialize a
100-cell touching lattice at centers 0.5,1.5,...,9.5 on both axes and add one
interstitial cell at each of (3,3), (3,7), (7,3), (7,7). Native placement
fractions 100/104 and 4/104 allocate these two subpopulations within the same
A type. The four symmetric additions relax through passive contact forces.
The nominal disk area fraction is 104*pi*0.5^2/100 = 0.8168; uniform coverage
means a homogeneous cell sheet, with circular interstices retained.
Positions remain mechanically mobile (`stationary: false`), with repulsion
0.3, no adhesion, no learned velocity, `vmax: 0`, and no random motility.
Both learned and basal proliferation and death are off; there are exactly 104
live slots throughout an episode. No differentiation, mutations, field
perturbations, sensing noise, production constraints, or machinery caps.

Hourly steps, 64 x 64 spectral Neumann field grid, full axis-reflection
symmetry. Keep the standard four fields (secA through secD), two surfaces
(surfA, surfB), and all local contact and field mean/gradient observations.
The auxiliary channels remain available for learned coordination, while only
secA secretion is scored. All production, decay, and release heads are learned
with ordinary numeric caps 1. Receptors/endocytosis are absent. TF width 2,
orthogonal by type, fixed (`tf_update_alpha: 0`). Intracellular concentrations
and extracellular feedback provide dynamical state without a scripted clock.

## Episode reward

The task-local provider registers one global term, weight 1. Per-step reward
is zero. After rollout collection, `episode_reward_fn` computes secretion
from the existing `TypeBuffers.critic_extras` (pre-action intracellular secA)
and `TypeBuffers.actions` (production, decay, release). It resolves indices
from the framework's compact critic feature metadata and action layout, applies
the resolved rate caps, and calls `update_secreted_internal` to compute actual
integrated efflux per hour. No BioMARL framework source, buffers, actor inputs,
or environment dynamics are changed. The task requires MAPPO with compact
critic state and unmutated, uncapped, single-step biochemistry. Field substeps,
action-scale/biochemical mutations, and machinery/stress secretion are rejected.

For each complete trailing 36-hour window (three target cycles), subtract each
cell's own window mean and project onto sine and cosine at frequency 1/12 per
hour. Let these two coefficients be r_i,s_i; amplitude a_i is their Euclidean
norm, and variance v_i is the mean squared centered secretion.

- Frequency/waveform quality: p_i = clip(a_i^2 / (2 v_i), 0, 1), with a safe
  denominator for constant signals. This favors a sinusoidal base rhythm.
- Nonvanishing activity: g_i = a_i^2 / (a_i^2 + 0.1^2). The 0.1 scale is in
  simulator secretion amount/hour, not a physical production constraint.
- Per-cell quality: q_i = p_i g_i.
- Participation: H = 1 / mean_i[1/(q_i + 0.01)] - 0.01. All 104 cells count;
  the shifted harmonic mean sharply penalizes weak or silent participants.
- Phase agreement: C = |mean_i[(r_i + i s_i)/a_i]|^2, with zero vectors for
  zero amplitude. Every cell has equal weight, preventing large secretors from
  hiding cells with a different phase.
- Global reward: R = clip(H,0,1) clip(C,0,1).

The first 35 steps score zero because there is not yet a complete observation
window. A window crossing an episode boundary, a cell-life change, or a missing
cell scores zero. A terminal after the final transition of a complete window
is allowed. Each score is assigned to its window endpoint before GAE; no future
samples are used and reward windows do not cross rollout resets. Constant,
vanishing, wrong-frequency, phase-offset, and sparse-participation controls are
validated separately. Phase is fitted freely; no absolute-time sine target is
present. Three-cycle frequency discrimination has finite resolution, so nearby
periods can receive partial reward.

## Training and validation

Common MAPPO envelope: 1024 updates, seed 0, 64 parallel environments, horizon
192 hours (16 target cycles), actor 32 x 32, critics 128 x 128, compact
agent-life global GAE, wG=1, gamma/global gamma=0.9, fp32, minibatch 16384,
four epochs, reference learning-rate/entropy schedules. V100 is deployment
metadata. One normal-QoS job with a 240-minute limit is the initial launch.

Run `analysis/analyze_synchronized_oscillation_environment.py` for zero-control sheet geometry,
passive relaxation after a diagnostic compression, transport scales and
synthetic reward controls. Tests cover installed provider/manifest/runner
composition, source/package equivalence, native efflux reconstruction, JIT
reward and transition execution, boundary masks, and one bounded MAPPO update
with the actual episode hook (48-hour horizon, two environments, one epoch, minibatch 4992).
These checks establish execution readiness, not learned synchronization.

User-selected computational settings: 104 cells, horizon 192, minibatch 16384.
At 64 environments this is 1,277,952 agent samples and 78 minibatches/epoch.
