# Cued aggregation

## 1. Identity and survey provenance

- **Task ID:** `teloscope.cued_aggregation`
- **Canonical capsule:** `tasks/cued_aggregation`
- **Packaged Hydra choice:**
  `experiment=teloscope/cued_aggregation`
- **Survey source:** Cued aggregation in BioMARL's framework-feasible multicellularity
  survey.
- **Challenge:** initially dispersed cells encounter a starvation, danger, or
  lifecycle cue.
- **Required phenotype:** form one or more persistent connected groups only
  while collective living is advantageous, with few unrecruited cells and
  little premature aggregation.
- **Closest priors:** `homotypic_aggregation` for active aggregation and local/
  global credit; `paired_aggregation` for successful two-stream MAPPO credit;
  `aggregate_to_stationary` only for field-scale precedent. None is reused as
  this numbered task.

The task-config confirmation checkpoint is explicitly waived for this survey
program by the user. This specification therefore records autonomous scientific
choices and their alternatives rather than waiting for per-task approval.

## 2. Biological question and discovery claim

Can one homogeneous local policy learn a reversible collective-living decision:
aggregate when a graded environmental cue says collective living is useful, and
actively disperse when it is not?

The object of discovery is the learned cue-by-local-density response surface.
The policy may use direct cue-conditioned motion, a learned chemical relay,
transient leader-like activity, contact-dependent braking, or another supported
strategy. None of those mechanisms is directly rewarded. Mechanistic probes
will ask whether the solution has thresholds, hysteresis, relay dependence, or
leader-like heterogeneity.

The abstraction is motivated by cAMP-mediated collective signaling and
aggregation in starving *Dictyostelium* ([Gregor et al.,
2010](https://pubmed.ncbi.nlm.nih.gov/20413456/)), emergent long-range
communication without a fixed leader ([De Palo, Yi & Endres,
2017](https://doi.org/10.1371/journal.pbio.1002602)), and the ecological value
of retaining nonaggregating cells when conditions change ([Dubravcic et al.,
2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC4184345/)). It is deliberately a
reversible generic decision task, not a literal model of irreversible amoebal
development.

## 3. Success and failure signatures

Analysis uses minimum-image geometry. A hard contact edge joins cell centers at
distance at most `1.0`; a cell is recruited when its connected component has at
least four living cells. Metrics are evaluated after a 24-step adaptation
window within qualifying cue segments.

The scientific success gates are:

- cue on (`q >= 0.8`): mean recruited fraction at least `0.85`, with the lower
  episode decile at least `0.70`;
- cue off (`q <= 0.2`): fraction in components of size at least two no more
  than `0.15`, and fraction in components of size at least four no more than
  `0.05`;
- median transition latency to recruited fraction `0.80` after cue onset no
  more than 32 steps;
- median transition latency to component-size-two fraction `0.15` after cue
  offset no more than 32 steps;
- during high-cue segments lasting at least 64 steps, recruited fraction stays
  at least `0.80` for at least 90% of post-adaptation steps;
- mean cue-conditioned phenotype score at least `0.75` and at least `0.15`
  better than the best cue-blind heuristic;
- no extinction, NaNs, systematic boundary-axis bias, or persistent saturation
  of every active action head.

Failure includes always aggregating, always dispersing, dyad/triad farming,
forming a disconnected near-contact lattice, coherent whole-population drift,
or exploiting a fixed cue phase, seed, coordinate, or population count.

## 4. Mechanism boundary

Required capabilities are local cue sensing and active movement. A diffusible
cell-derived relay is optional policy authority because the initial population
is too sparse for contact-only recruitment at the chosen scale.

Allowed learned mechanisms include cue-conditioned velocity, relay production
and release, local recruitment, braking, active pseudo-adhesion, and active
dispersal. Disallowed shortcuts include absolute coordinates, total population
count, a designated organizer, a rewarded target location, reward on relay
actions or concentration, programmed biochemical logic, proliferation, death,
fate switching, and ligand-mediated adhesive or repulsive forces.

`surfA` is inert observation instrumentation required by the current
`contactdir` schema. It is pinned to `1.0` for every initial cell, has no
affinity, no reward role, and no policy-controlled production or decay. Tests
must prove that it cannot change mechanics and that no marker action head is
present. Cohesion and dispersal are learned velocity behaviors.

## 5. Environment and scale

| Knob | Baseline |
|---|---|
| Time | `step_duration: 1`, `step_unit: hour` (bookkeeping scale, not species calibration) |
| World | 2-D, size/grid `[24, 24]`, periodic boundary, `symmetry: all` |
| Field solver | `spectral_wrap` |
| `cue` | diffusion `0`, decay `0`, zero initialization |
| `secA` | diffusion `0.45`, field decay `0.075`, zero initialization |
| Cue program | exogenous `time_signal`, `random_steps`, `k: 8`, value uniform `[0,1]`, dwell uniform integer 48–80, seed inherited from environment |
| Population | one trainable type `A`; capacity 64; reset count uniform integer 32–48 |
| Placement | uniform over the torus at every reset |
| Cell physics | radius `0.35`, componentwise `vmax: 0.35`, drag `0.05` |
| Basal mechanics | `adhesion_pad: 0.30`, `k_repulsion: 0.30`, `k_adhesion: 0`; surface mechanics disabled |
| Runtime interaction radius | `2 * 0.35 + 0.30 = 1.0`; neighbor limit 16 |
| Internal state | `tf_dim: 2`, common `orthogonal_by_type` initialization, `tf_update_alpha: 0` |
| Lifecycle | proliferation, death, differentiation, mutation after reset, and spontaneous birth disabled |
| Constraints | no `biophysics.constraints` entry; in particular no production constraint |
| Rollout horizon | 256 steps |

The marker is initialized with a one-time pinned surface mutation over
`surfA`, with initialization per-agent and per-step probabilities
`1.0`, mode `sampled`, and equal lower/upper bounds `1.0`. This avoids the
one-step zero-marker transient of static production while adding no policy
action.

Scale analysis targets:

- occupied disk area is `2.14–3.21%` for 32–48 cells;
- expected neighbors inside radius `1.0` at uniform reset are `0.17–0.26`, so
  only about `16–23%` of cells initially see any contact;
- relay length `sqrt(0.45 / 0.075) = 2.45`, about `10.2%` of world width;
- relay field half-life is `9.24` steps and 95% field washout is about 40
  steps, shorter than the minimum cue dwell;
- maximum componentwise travel is `1.46%` of world width per step and
  `16.8–28` world units over one cue dwell.

The task analysis must empirically verify these values, relay gradients at
distances 1–3, multi-emitter saturation, washout, repulsion without sticking,
and periodic geometry before the config is finalized.

## 6. Agent interface

Observations, in this order:

1. `field:cue:mean`
2. `field:secA:mean`
3. `grad:secA:x`
4. `grad:secA:y`
5. `contact:surfA:count`
6. `contactdir:surfA:x`
7. `contactdir:surfA:y`
8. `removed_direct_self_vel_x`
9. `removed_direct_self_vel_y`

Multiplicative sensing-noise scales are `0.10` for cue level, relay level, and
both relay-gradient components. BioMARL interprets this scale as twice the
Gaussian standard deviation, so the training noise has sigma `0.05` before
nonnegative clipping.

Learned actions are 2-D velocity plus `secA` production and release. Numeric
`production_cap` and `secreted_release_cap` are `1.0`. No relay decay action is
exposed; the runtime's stable biochemical update supplies its fixed minimum
internal decay rate `0.01`. There are no surface, receptor, uptake, TF-update,
or lifecycle actions.

The cue is directly observable because deciding *when* to aggregate is the
question. Relay and contact direction are the minimal local information that
makes recruitment and active cohesion plausible without global position or
count.

## 7. Training distribution and evaluation holdouts

Training includes the robustness regimes needed to learn the principle:

- independent uniform placement every reset;
- counts 32–48;
- cue values across `[0,1]` and dwell intervals 48–80;
- reset-time x/y reflections (`world.symmetry: all`); uniform placement in the
  square periodic world is rotationally invariant in distribution;
- the stated mild cue/relay sensing noise.

The current symmetry option performs reflections, not arbitrary rotations.
Exact 90-degree rotation equivariance is therefore tested metamorphically on
matched rollouts rather than claimed from the config key alone.

Evaluation-only regimes make stronger generalization claims:

- 24 and 56 cells in the 24-square world;
- matched-density scale changes: 28 cells in 20-square and 55 in 28-square;
- constant cue endpoints and sinusoidal cue with period 128;
- short 24–32 and long 96–128 dwell schedules;
- doubled sensing noise;
- unseen low-density-by-short-dwell combinations;
- one-time 20% random removal after assembly, explicitly interpreted as
  nonlocalized loss rather than a wound.

## 8. Reward contract

For living cells `i != j`, let `d_ij` be minimum-image center distance and

```text
e_ij = sigmoid((0.85 - d_ij) / 0.05)
z_i  = sum_j e_ij
u_on(z_i)  = 1 - exp(-z_i / 1.5)
u_off(z_i) = exp(-z_i / 0.25)
q = clip(mean(cue field), 0, 1)
r_i^phen = q*u_on(z_i) + (1-q)*u_off(z_i)
```

`r_i^phen` is bounded in `[0,1]`. It rewards dense local recruitment when the
cue is high and isolation when it is low, without selecting a center, exact
group number, permanent neighbor identity, signaling mechanism, or action.
Repeated scoring supplies the persistence incentive.

The task-owned provider
`teloscope.cued-aggregation` exposes the same phenotype as:

- one individual term, weight `1.0`;
- its exact living-population mean as one global term, weight `1.0`.

Add built-in active-velocity energy terms at weight `0.005` in both scopes.
At the velocity cap their magnitude is at most approximately `0.00123` per
cell, so they break ties against jitter without competing with phenotype.

Use two-stream MAPPO with fixed `wG: 0.5`, no reward schedule, and no burn-in.
The aligned local copy avoids severe global-only credit dilution; both streams
encode the same outcome.

Adversarial calibration of the revised soft geometry gives cue-on mean scores:

| Construction | Score |
|---|---:|
| compact seven-cell hexagonal cluster, spacing 0.70 | 0.869 |
| loose but hard-connected hexagon, spacing 0.95 | 0.236 |
| hard-disconnected hexagonal lattice, spacing 1.01 | 0.085 |
| dyad, spacing 0.70 | 0.470 |
| six-cell chain, spacing 0.70 | 0.636 |
| dispersed cells | 0.000 |

Thus the `0.75` phenotype gate rejects the audited dyad, chain, and
near-contact-lattice exploits. The analysis must still add fragmented triads,
dense sheets, torus-edge clusters, and random baselines. Hard connectivity is a
necessary evaluation condition, while the soft reward deliberately demands
more cohesive local geometry than a barely connected graph.

## 9. Analysis and baselines

The task must retain `analysis/analyze_cued_aggregation_environment.py` and machine-
readable outputs covering reset counts/density, contact opportunities, motion,
relay spread/saturation/washout, cue-segment coverage, marker invariance, and
the adversarial reward table.

Required nonlearning baselines are zero velocity/release, random actions,
always-cohere, always-disperse, cue-switched direct velocity, and cue-switched
relay heuristics. A valid reward configuration gives the cue-conditioned
heuristic at least `0.15` more mean phenotype reward than either cue-blind
extreme.

Mechanism analyses after substantive training include cue-by-count dose
response, transition hysteresis, action and local-observation probes, relay
action knockout, relay level/gradient observation knockouts, contact-direction
knockout, marker no-leakage, rotation/reflection metamorphic tests, and tests
for transient leader-like heterogeneity. Relay dependence is a scientific
result, not a success requirement.

## 10. Validation and causal tests

The canonical capsule must include:

- task metadata, framework lock, immutable data manifest, evidence manifest,
  and synthetic/no-external-data declaration;
- task-owned reward provider and parameter validation;
- provider tests for periodicity, alive masking, zero/one-cell safety, cue
  endpoints, boundedness, global/individual equality, and JIT execution;
- source-config versus packaged-Hydra semantic equivalence;
- reset/step, configuration, and JIT smoke tests;
- one 32-update short MAPPO validation with finite rewards, active relevant
  heads, no PPO numerical failure, and no obvious fixed-action collapse;
- a focused task-evaluator critique and
  `assessments/task_config_report.md`.

The 32-update learning gate is deliberately diagnostic rather than a claim of
scientific solution: the phenotype EMA over the last eight updates should
exceed the first eight by `0.05`, and fixed diagnostic rollouts should show a
cue-on minus cue-off recruited-fraction contrast of at least `0.15`. Failure of
that gate triggers scale/reward review, not a weakened phenotype definition.

No current shared-framework modification is expected. The task uses existing
periodic geometry, fields, exogenous random steps, local observations, active
velocity, public reward signals, task reward providers, and installed Hydra
search paths. Remaining uncertainty is whether relay recruitment across the
full 24-square world is learnable within short horizons; this is resolved by
the required field and heuristic analyses rather than by adding a target or
passive adhesion.

## Binding 2026-08-14 interface amendment

This section is binding and supersedes every earlier actor-input, molecule-name, and outer-step statement in this specification.

- Explicit observation features in the `self:*` namespace are absent. This removes entries such as direct self velocity while leaving BioMARL's ordinary TF/receptor biochemical policy inputs unchanged. The rule is about configured observation features, not the native TF/receptor input path.
- Numbered actor-input lists above are reindexed after deleting their `self:*` entries. Historical tokens rendered as `removed_direct_self_*` are audit markers, not executable features. Centralized evaluator-only ledgers remain unchanged.
- Executable molecule identifiers are mechanism-neutral and assigned in stable first-declaration order:
- `surfA` — anonymous executable channel; formerly described as contact marker.
- `secA` — anonymous executable channel; formerly described as relay.
  Descriptive words such as relay, guard, marker, identity, or cue may explain a hypothesis in prose, but are not executable ligand identifiers.
- The outer environment/decision step is exactly `1.0 hour`. Faster numerical integration, if required, must occur as explicit internal substeps rather than a faster actor timestep. The earlier profile used `1 minute`. Reinterpreting or rescaling its rates at a one-hour decision interval is a residual calibration uncertainty; a faster outer step is not retained without new stability evidence.

## Binding 2026-08-14 spatial-scale amendment

This section supersedes every earlier world, grid, cell-radius, placement,
movement-distance, diffusion-distance, contact-reach, wound/event-size, and
spatial threshold stated above. It does not change task intent, actor authority,
reward semantics, lifecycle, or the binding interface amendment.

- Geometry class: `dispersed`.
- Reference world: `10 x 10` physical units; field grid: `20 x 20`.
- Reference nonzero trainable cell radius: `0.25`; other nonzero radii retain
  their earlier ratios to that reference. Literal body contact is always
  measured at `d <= r_i+r_j`, independently of `adhesion_pad`.
- Earlier physical lengths are multiplied by `0.41666667`
  and recentered in the reference world. The executable reference
  `adhesion_pad` is `0`.
- For contact-oriented resets, the literal-contact pitch and component gate
  above replace any earlier independent random-box support that cannot satisfy
  them. Center separation is never below `0.475` for two radius-`0.25` cells,
  limiting reset penetration to 5% of a diameter; exact duplicate placements
  are invalid. The task-owned sampler records the realized minimum separation,
  contact participation, and per-component LCC before an episode is valid.
- Velocities and spatial thresholds scale linearly; diffusion coefficients
  scale by `0.17361111`. Decays, one-hour clocks,
  probabilities, dimensionless concentrations, rewards, and action bounds do
  not acquire a length factor. Held-out scale variants apply the same coherent
  transform rather than changing only radius or world size.
- Reset/contact gate: The reset is deliberately non-contacting or sparsely contacting; the evaluator must verify the task-specific clearance before any policy action and must not count the interaction shell as body contact.
- Larger-than-canonical rationale: cue-gated aggregation starts dispersed. This is the
  smallest reviewed footprint that preserves the required population,
  component separation, pattern wavelength, perturbation clearance, or travel
  distance. Grid count is numerical field resolution, not cell spacing.

The compact 2-D Teloscope reference (`2.5 x 2.5`, `10 x 10`, radius `0.25`)
is the scale anchor. The task may deviate from its world size only for the
rationale above; a blanket `24 x 24` survey default is no longer valid.

## Binding 2026-08-14 field-grid resolution amendment

This section supersedes every earlier `world.grid` value and every earlier
grid-index diffusion or spatial-noise-kernel coefficient, including the grid
listed in the binding spatial-scale amendment. It does not change world size,
cell size, reset geometry, literal body contact, actor authority, reward,
lifecycle, molecule identity, or the one-hour outer step.

- Largest positive point-source calibration radius: `0.25`
  from `A`. The target voxel length
  is one third of that radius: `0.08333333333`.
- Binding world/grid: `10 x 10` physical units on
  `120 x 120` cells. Realized voxel length is
  `0.0833333 x 0.0833333`; maximum relative error from the
  target is `0.0000%`.
- The closest integer grid count is binding. Exact source localization takes
  precedence over accelerator-multiple rounding when those differ.
- The pinned BioMARL field Laplacian is written in grid-index units and has no
  explicit `dx^-2`. Each nonzero diffusion coefficient is therefore multiplied
  by the square of the axis refinement factor
  (`6^2`) so normalized physical diffusion
  length is preserved. Decay is unchanged. The existing stable field-solver family is retained.
- Grid-defined spatial-noise kernels preserve their previous world-space
  correlation length. Surface-density Gaussian kernels already derive their
  grid sigma from physical cell radius and require no coefficient change.
- Individual secretion/endocytosis remains a one-voxel scatter/gather in the
  pinned runtime. It conserves deposited field mass but does not divide by
  voxel area, and raw field-gradient observations omit an explicit physical
  `dx`. Consequently absolute local field and gradient amplitudes require
  task-specific calibration before scientific training; this numerical
  uncertainty must not be hidden by reverting to a coarser grid.

## User-directed 2026-08-17 learnable signaling and runner amendment

This binding amendment supersedes earlier statements that surface markers are
mutated, pinned, static, or absent from policy action space, and earlier limits
on the number of secreted channels.

- No surface channel is initialized or maintained by mutation or static action.
  Every declared surface channel is policy-producible and policy-decayable.
- The base surface repertoire has one channel per trainable cell type plus one
  additional channel. Every trainable type observes every surface channel via
  `contact:<name>:sum` and `contactdir:<name>:x/y`.
- Every trainable type can produce, decay, and release `secA`--`secD`, and
  observes each through `field:<name>:mean` and `grad:<name>:x/y`.
- The physical field matrix is `secA=(D=0.02, decay=0.20)` local/fast,
  `secB=(0.02,0.02)` local/slow, `secC=(0.20,0.20)` broad/fast, and
  `secD=(0.20,0.02)` broad/slow. Transport uses the wrapped spectral solver
  and grid-resolution-independent BioMARL field semantics.
- These learnable channels augment rather than replace other task-required
  observations, including Cued aggregation's exogenous cue.
- The packaged production runner uses agent-life GAE, two-stream rewards,
  `gamma=0.9`, `lambda=0.95`, 1,024 updates, 64 environments, minibatch
  8,192, seed 0, entropy 0.002 linearly decaying to zero, and learning rate
  5e-4 linearly decaying to 5e-6. Task-specific rollout horizons and fixed
  global reward weights remain in force.
