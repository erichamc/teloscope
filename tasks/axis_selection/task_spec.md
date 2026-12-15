# Axis selection

## Objective

A dense circular aggregate of 37 identical cells must establish one persistent
secA signaling axis without an external directional cue. secA should be high
at one point on the disk circumference and low at the opposite point, with a
monotone intermediate profile. Any radial angle is valid; the selected
unoriented axis must remain stable after acquisition.

The biological question is whether nondirectional local contact and scalar
secreted-field sensing are sufficient for a homogeneous tissue to break
rotational symmetry and maintain a collective signaling polarity. The task
does not reward or reveal a preferred world axis.

## Environment contract

- Two-dimensional wrapped world, size `10 x 10`, grid `64 x 64`,
  `spectral_wrap` field solver.
- One trainable type `A` with
  `min_initial = max_initial = max_agents = 37`.
- Reset geometry is a closed four-shell hexagonal disk (center plus 6, 12, and
  18 cells), radius `1.47`, centered at `[5,5]`, and rigidly rotated by a fresh
  uniform random angle at every reset.
- Cell radius `0.25`; interaction shell `0.60`; the reset pitch is `0.49`, so
  the small initial overlap relaxes under ordinary repulsive contact forces.
- `stationary: false`, `vmax: 0`, and no velocity action. This combination
  preserves contact-force motion while removing learned and random locomotion.
- No proliferation, death, differentiation, mutations, sensing noise,
  exogenous fields, static actions, receptors, uptake, or active surface
  mechanics.
- No physical production constraint; ordinary policy rate caps bound actions.
- `tf_dim: 2`, identical `orthogonal_by_type` initialization within the sole
  type, and `tf_update_alpha: 0`. There is no `tf_baseline` field and no learned
  TF action. secA, not TF, is the scored polarity state.

## Signaling interface

Every cell has learnable production and decay actions for `surfA` and `surfB`.
It observes each surface only through a local sum:

1. `contact:surfA:sum`
2. `contact:surfB:sum`

Every cell has learnable intracellular production, intracellular decay, and
release actions for all four secreted channels. It observes each only through
the scalar local mean:

3. `field:secA:mean`
4. `field:secB:mean`
5. `field:secC:mean`
6. `field:secD:mean`

There are no count reducers or observations, gradients, contact directions,
absolute positions, self velocities, or other directional policy inputs.

| Field | Regime | Diffusion | Decay | Diffusion length `sqrt(D/k)` | Half-life |
|---|---|---:|---:|---:|---:|
| secA | local / fast | 0.02 | 0.20 | 0.316 | 3.47 steps |
| secB | local / slow | 0.02 | 0.02 | 1.000 | 34.66 steps |
| secC | broad / fast | 0.20 | 0.20 | 1.000 | 3.47 steps |
| secD | broad / slow | 0.20 | 0.02 | 3.162 | 34.66 steps |

## Reward contract

The task-owned provider
`teloscope.axis-selection` exposes
`seca_polarity_score`. The sole configured term is global with weight `1.0`.
Scoring begins after 16 steps, allowing several secA half-lives for field
establishment.

For living cells, sample secA concentration `s_i` at cell position `x_i`.
Center positions with the periodic circular centroid and define
`q_i = s_i - mean(s)`. Fit the best linear dipole

```text
Sigma = mean(x_i x_i^T) + 0.04 I
b = Sigma^-1 mean(q_i x_i)
u = b / sqrt(||b||^2 + 1e-4)
z_i = (x_i dot u) / sqrt(mean((x_j dot u)^2) + 0.04)
f_i = tanh(1.25 z_i)
```

The score multiplies four bounded, rotation-invariant components:

- `alignment`: positive correlation between centered secA and `f_i`;
- `amplitude`: `1-exp(-(high-low)/0.20)`, using soft pole sets beyond
  `|z|=0.70` with width `0.18`;
- `purity`: first angular Fourier-mode power divided by first-through-third
  mode power plus `0.02`, suppressing rings and multipoles; and
- `boundary`: a factor from `0.5` to `1.0` based on whether both soft poles lie
  near the disk circumference.

The final instantaneous score is clipped to `[0,1]` and is zero for fewer than
three living cells. Reversing `u`, rotating or reflecting the entire state,
translating across the periodic seam, or permuting cell slots does not change
the score. Uniform, radial, quadrupolar, tripolar, and infinitesimal patterns
score approximately zero. The analyzed linear and sharp dipoles score `0.826`
and `0.703`; the strongest tested exploit, a single high cap, scores `0.305`.

The per-step score is accumulated throughout the post-burn-in episode, so a
transient axis cannot replace a sustained phenotype. Scientific evaluation
adds an explicit persistence gate: after acquisition, the mean absolute dot
product between each director and the acquisition director must be at least
`0.94` (approximately a 20-degree unoriented drift bound). This trajectory
gate is evaluator evidence, not a fixed-axis input to the policy or reward.

## Success and failure

A held-out episode succeeds when:

- post-burn-in mean instantaneous score is at least `0.65`;
- at least 80% of scored frames have score at least `0.55`;
- the post-acquisition director coherence is at least `0.94`;
- both soft pole sets remain on the circumference with secA contrast at least
  `0.50`; and
- all 37 cells survive and at least 95% remain in the contact component.

Failure includes a uniform field, radial ring, multiple angular modes, a weak
numerical gradient, a single isolated high cap without an opposite profile,
axis wandering, fragmentation, or orientation locked to a world/lattice axis.
Across held-out resets, selected doubled-angle orientations must not show
significant x/y or sixfold lattice bias.

## Training and launch package

The production profile uses generic MAPPO with agent-life GAE, global-only
credit (`wG=1`), gamma `0.9`, lambda `0.95`, horizon `192`, 64 environments,
minibatch size `8192`, one seed, and 1024 updates. Entropy decays linearly from
`0.002` to zero; learning rate decays from `5e-4` to `5e-6`; policy/value
hidden widths are `[64,64]` and `[128,128]`. The packaged compute profile is a
Caltech Slurm L40S GPU request.

Launch readiness requires source/packaged semantic equivalence, config and
provider tests, environment analysis, bounded local smoke/diagnostic training,
task/workspace/manifest validation, full plausibility review, and an immutable
variant with a typed launch request. Preparation must not submit the request.
