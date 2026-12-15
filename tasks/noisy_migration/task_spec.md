# Noisy migration

## Intent and success

Study whether cells can use local biochemical communication and uptake to
guide population migration toward an unreliable source. The user selected
population approach and local gradient sensing; no cohesion reward is added.
Learned signaling means policy-controlled production, decay, release and
endocytosis, not a hard-coded relay rule.

Measure mean target distance, fraction of the 32 cells within radius 2 of the
emitter, population radius of gyration, physical contacts, and approach over
time across independent reset seeds. A useful arrival target is at least 80%
within radius 2 during the final quarter of a 256-step episode. Compare with
untrained controls; this threshold is an analysis criterion, not a reward gate.
Success at approach alone does not establish collective information pooling.
Communication/uptake ablations and single-cell comparisons would be needed for
that claim, and have not been performed.

## Environment and policy authority

| Component | Baseline |
| --- | --- |
| World | Schema 2; 2-D 10 by 10; 64 by 64 grid; clamp; spectral Neumann |
| Time | One hour per step, an abstract survey calibration |
| Migrants A | Exactly 32; uniform by area in a disc centered at [5,5], radius 1.75 |
| Emitter | Exactly 1; uniform by area in a concentric annulus of radii 3.5–4; fixed for the episode |
| Movement | A learns velocity, vmax .15 per coordinate; emitter stationary with no velocity head |
| Mechanics | Radius .25; repulsion .30; adhesion 0; padding 0; no surface mechanics or production constraints |
| Intracellular state | tf_dim 2, orthogonal by type, tf_update_alpha 0; no receptors |
| A surfaces | surfA/surfB, learned production and decay |
| A secreted channels | secB/secC/secD, learned production, decay and release |
| A endocytosis | Learned for secA/secB/secC/secD |
| Emitter actions | secA production 1, intracellular decay .02, release 1; static, untrainable |
| Actor sensing | Local concentration and x/y gradients of all fields; surface contact sums and x/y contact directions |
| Disabled | Proliferation, death, differentiation, spontaneous births, mutations, random-movement override, sensing noise |

All four fields start at zero. Only the emitter produces secA. Migrants can
reshape it through endocytosis. Source position, absolute position, global
population counts and rewards are not actor observations. Position coordinates
in the environment are [y,x]. Reflection symmetry `all` is valid because both
placement distributions are centered and the target direction is random.
Noisy and clean control runs share seed labels but may consume RNG differently;
their comparison is descriptive, not a paired causal estimate.

| Field | Diffusion | Decay | Noise |
| --- | ---: | ---: | --- |
| secA | .20 | .02 | Per-step environment scale 2 and episode-fixed spatial scale 1, kernel width 5 |
| secB | .02 | .02 | None |
| secC | .20 | .20 | None |
| secD | .20 | .02 | None |

The runtime environment noise samples an independent multiplier at every voxel
and step: max(1+Z,0)/E[max(1+Z,0)] with Z standard normal for scale 2. Roughly
16% of these multipliers are zero. It affects the actual field and propagates
through subsequent field dynamics, not just observations. Spatial noise is a
separate reset-sampled, Gaussian-smoothed field, centered and normalized to RMS
1, then converted to max(1+Z,1e-6) and normalized to spatial mean 1. It is fixed
for the episode, removed before transport and reapplied afterward. Its scale
is its pre-clipping RMS directly, unlike environment noise's scale/2 convention.
The spatial smoothing kernel uses circular padding in the existing noise
implementation even though physical diffusion uses no-flux boundaries.

The emitter's release rate is constant; the extracellular cue is noisy in both
space and time. There is no separate stochastic emitter oscillator or additive
background. Early steps contain a growing cue, without burn-in or pre-equilibration.

## Reward and training

One built-in `global_proximity` term, global scope, types [A], target_type
emitter, radius 2, weight 1, nonperiodic:

`R_global = mean_i exp(-distance(A_i, emitter)/2)`.

This is the runtime's exponential-distance kernel, not the Gaussian description
in the legacy migration notebook. Fixed population prevents selection through
birth or removal. Distance is measured by the reward evaluator only. There are
no individual, energy, cohesion, or direct signaling rewards. No reward schedule
or burn-in is used. MAPPO uses two streams with wG 1 and agent-life global credit.

The runner follows the common survey configuration: 1,024 updates, 64 environments,
horizon 256, actor [32,32], value/global critics [128,128], minibatch 8,192,
four epochs, gamma/global gamma .99, lambda .95, centered value normalization,
entropy .002 to 0 and learning rate .0005 to .000005 over 1,024 updates. Numeric
biochemical action cap is 1. All A biochemical action maps remain unpinned.

## Scale justification and departures

The user-specified survey reference takes precedence over the task-config
skill's generic 24 by 24 small-world default. The voxel width is .15625, so a
cell diameter spans 3.2 voxels. Nominal disc occupancy is 65.3% and initial
density 3.33 cells per square world unit. Positions are independent random
samples, so overlaps are allowed and repulsion resolves them; this is not a
non-overlapping packing. Actual contact reach is .5, with all 32 possible
neighbors retained. Direct center-to-emitter travel is approximately 25 steps
at speed .15, with diagonal active speed up to .212 and additional pair forces.

secA deliberately departs from the reference's local/fast secA transport: the
source must reach the disc. Diffusion/decay length is sqrt(.2/.02)=3.16,
decay time 50 steps, and center-to-source diffusive time is roughly 18 steps.
The spatial kernel spans .78125 world units. secB/C/D preserve reference
transport. Strong field noise, source-only secA production, learned uptake,
mobile A, and random source geometry are task-specific choices.

Four 256-step untrained controls established a useful separation: final arrival
fraction was 100% for clean gradient following, approximately 21% for noisy
gradient following, 8.6% for random movement, and 0.8% with no active movement.
A privileged oracle reached 100% under noise, verifying physical accessibility.
These diagnostics informed retaining the proposed scales, not a claim of
learnability or trained success. Re-run the analysis CLI to regenerate detailed
JSON, including the source-config SHA-256 and per-seed results.

The user explicitly selected gamma .99 after initial submission; both discount
streams use .99. This is an intentional departure from the common .9 default.
The initial .9 submission is superseded; the authoritative run is the g099
variant recorded in deployment registries.
