# Group sizing

## 1. Identity and survey provenance

- **Task ID:** `teloscope.group_sizing`
- **Canonical capsule:** `tasks/group_sizing`
- **Packaged Hydra choice:**
  `experiment=teloscope/group_sizing`
- **Survey challenge:** a dispersed population could collapse into one giant
  aggregate or many nonviable tiny groups.
- **Required phenotype:** local rules partition cells into a reproducible
  distribution of viable finite group sizes without global population count.
- **Closest priors:** `homotypic_aggregation` for active cohesion and
  `paired_aggregation` for local/global MAPPO credit. Neither prior controls
  group size or establishes this numbered task.

The user explicitly waived per-task confirmation for the survey. The baseline
below is the autonomously selected simplest formulation that preserves group-
size control as the discovery problem.

## 2. Biological question and discovery claim

Can a homogeneous population discover a local negative-feedback policy that
assembles persistent groups of a characteristic size while total population,
placement, signaling conditions, and modest population shocks vary?

The scientific object is not the target size itself but the learned local
control law: whether cells use contact census, an autocrine field, group-edge
motion, fission, exchange, or another supported strategy to make group size
approximately independent of total population. The reward never names a group
center, assigns membership, specifies the number of groups, or rewards a
particular signal or velocity pattern.

The abstraction is motivated by secreted counting-factor regulation of
*Dictyostelium* group size ([Brock & Gomer,
1999](https://pubmed.ncbi.nlm.nih.gov/10444594/)) and local feedback that
controls aggregate subdivision ([Roisin-Bouffay et al.,
2000](https://pubmed.ncbi.nlm.nih.gov/11090633/)). It asks for a generic
principle rather than a molecular reconstruction of counting factor.

## 3. Success and failure signatures

Hard evaluation constructs minimum-image connected components with a center-
distance edge threshold of `1.1`, the runtime interaction radius. After the
first 96 steps and after a 32-step post-pulse recovery allowance:

- at least `0.80` of living cells belong to components of size 4–8;
- median cell-weighted component size lies in 5–7;
- mean absolute cell-weighted deviation from size 6 is at most `1.5`;
- the 95th percentile of largest-component size is at most 12;
- across reset seeds, coefficient of variation of median component size is at
  most `0.30`;
- mean smooth phenotype score is at least `0.65`;
- regression slope of median component size against total count over the
  training count range has absolute value at most `0.10`;
- after a nonzero training pulse, all core size metrics recover to their
  pre-pulse tolerance band within 48 steps and persist there for 32 steps.

Failure includes one giant aggregate, isolated cells/dyads, a diffuse lattice,
transient groups that immediately merge, an exact fixed number of groups,
group size that scales with total count, boundary-axis patterning, or using
field saturation as a hidden global counter.

## 4. Mechanism boundary

Required capabilities are movement, a local geometric neighbor count, and one
optional cell-derived diffusing signal. The policy may discover active
attraction, braking, exchange, fission-like separation, co-attraction, or
signal-mediated negative feedback.

There is no passive adhesion and no ligand affinity matrix. Persistent
cohesion must be learned through velocity, informed by local contact count,
field level/gradient, and self velocity. `surfA` exists only because
the observation schema names a surface channel; `contact:*:count` is purely
geometric and is independent of its concentration. The marker has no action,
affinity, reward role, or required nonzero value.

Disallowed policy inputs and shortcuts are global count, absolute coordinates,
component membership, assigned group centers, desired group number, cell
index, reward on `secA`, and lifecycle authority. Proliferation and
death are excluded so disappearance cannot masquerade as correct partitioning.

## 5. Environment and scale

| Knob | Baseline |
|---|---|
| Time | one bookkeeping hour per step; horizon 256 |
| World | 2-D periodic size/grid `[24,24]`; reset reflections on both axes |
| Field | `secA`: diffusion `0.20`, decay `0.05`, zero initialization, `spectral_wrap` solver |
| Field variability | reset-level mean-preserving multiplicative environment noise scale `0.20` (sigma `0.10`) |
| Population | one trainable type `A`, capacity 72, reset count uniform integer 42–54 |
| Placement | independent uniform placement over the torus |
| Cell physics | radius `0.40`, componentwise `vmax: 0.35`, drag `0.05` |
| Mechanics | `adhesion_pad: 0.30`, `k_repulsion: 0.30`, `k_adhesion: 0`, surface mechanics disabled |
| Runtime interaction radius | `2*0.40 + 0.30 = 1.10`; neighbor limit 16 |
| Biochemistry | surface `[surfA]`, secreted `[secA]`, no receptors, `tf_dim: 4` |
| Lifecycle | all learned birth/death/differentiation and background turnover disabled |
| Constraints | none; especially no production constraint |

One nonrepeating training pulse is scheduled at a uniformly sampled step
112–144. Its signed count delta is uniform integer `[-6,6]`, followed by a
clamp to 36–60 living cells. Negative pulses remove uniformly random living
cells; positive pulses introduce cells uniformly across the world. The latter
is therefore a dispersed-arrival perturbation, not local growth.

The signal length is `sqrt(0.20/0.05) = 2.0`, about 8.3% of world width. The
field half-life is 13.9 steps and 95% washout is about 60 steps. Maximum
componentwise displacement is 1.46% of world width per step. Required analysis
must measure initial contact opportunity, packing, field reach and coefficient
of variation under representative policies, pulse realization, and recovery
times rather than relying only on these continuum estimates.

## 6. Agent interface

Local observations are:

1. `field:secA:mean`
2. `grad:secA:x`
3. `grad:secA:y`
4. `contact:surfA:count`
5. `removed_direct_self_vel_x`
6. `removed_direct_self_vel_y`

Learned actions are 2-D velocity and `secA` production, decay, and
release. Numeric production, decay, release, and generic rate caps are `1.0`.
No surface, receptor, uptake, TF-update, or lifecycle action is present.

Contact count alone cannot prescribe inward direction; a policy may use the
cell-derived field gradient for recruitment and group-scale direction, while
the count supplies short-range census. This deliberately leaves several
possible control principles open.

## 7. Training distribution and evaluation holdouts

Training includes uniform placement, counts 42–54, reset reflections, the
field-noise regime, pulse timing 112–144, and signed pulse sizes `[-6,6]`.
These are robustness-promoting conditions, not held-out tests.

Evaluation-only regimes are:

- extrapolated initial counts 30–35 and 61–66;
- a 30-square world at matched and shifted densities;
- signal diffusion/decay pairs outside the training values while preserving or
  altering `sqrt(D/lambda)`;
- repeated `-12` and `+12` count shocks;
- complete signal-action and signal-observation knockout;
- unseen crosses such as high count plus shortened signal reach, and low count
  plus repeated removal;
- exact rotation/reflection metamorphic rollouts.

The field knockout is a causal mechanism test, not an automatic failure: a
contact/motion-only solution that genuinely meets the phenotype is valid and
scientifically informative.

## 8. Reward contract

For living focal cell `i`, minimum-image distance `d_ij`, radii
`r_core = 2.0`, `r_iso = 4.0`, and smoothing `s = 0.25`, define

```text
K_r(d) = sigmoid((r - d) / s)
n_i(r) = 1 + sum_{j != i, alive} K_r(d_ij)
E_i = (abs(n_i(r_core) - 6) + abs(n_i(r_iso) - 6)) / 2
q_i = exp(-E_i / 1.5)
```

The two radii form a conjunctive local census. A viable group needs about six
cells nearby while also avoiding additional cells in its isolation annulus.
This gives dense credit without connected-component discontinuities, assigned
memberships, or an explicit group count.

The task provider
`teloscope.group-sizing` exposes `q_i` as an
individual term of weight `1.0` and its exact living-cell mean as a global term
of weight `1.0`. Use two-stream MAPPO with fixed `wG: 0.5`, no auxiliary reward,
no burn-in, and no reward schedule. The two streams carry the same phenotype;
the individual decomposition supplies useful spatial credit without changing
the team optimum.

Primary adversarial reconstruction produced:

| Construction | Mean score |
|---|---:|
| compact six-cell hexagon | 0.856 |
| six-cell chain | 0.537 |
| six-cell ring | 0.410 |
| eight separated compact six-cell groups | 0.816 |
| dense 48-cell blob | approximately 0 |
| sparse 48-cell lattice | 0.099 |

The `0.65` smooth-score gate rejects these audited chain, ring, giant-blob, and
lattice exploits while accepting multiple correct finite groups. Before
freezing the provider, tests must add unequal fragments, paired microclusters,
torus-edge groups, and annular shells.

## 9. Analysis, baselines, and training package

Retain `analysis/analyze_group_sizing_environment.py` and machine-readable output
covering count/density distributions, initial contacts, signal reach/washout,
motion, pulse placement and clamps, reward constructions, and absence of a
production constraint.

Nonlearning baselines are zero action, random action, always-cohere, global
collapse, fixed radial dispersal, signal-only attraction, and a hand-built
local split/merge controller. Report hard component metrics as well as reward
so a high proxy score cannot substitute for the phenotype.

Use a shared generic MAPPO policy, policy hidden layers `[32,32]`, individual
critic `[64,64]`, global critic `[128,128]`, horizon 256, gamma `0.98`, lambda
`0.95`, learning rate `3e-4`, entropy `0.005`, four epochs, target KL `0.02`,
and fp32 validation compute. The required 32-update run may use eight parallel
environments and a minibatch compatible with its collected batch.

The short-run gate is finite execution plus nonzero field and velocity heads,
no PPO/NaN failure, and last-eight-update phenotype EMA at least `0.03` above
the first eight. Scientific success still requires the trajectory gates in
section 3; 32 updates do not establish a solved task.

## 10. Validation and causal tests

The capsule requires task metadata, framework lock, immutable/evidence data
manifests, source and packaged configs, a task-owned reward provider, parameter
validation, periodic/alive-mask/JIT tests, source-versus-Hydra equivalence,
config and runtime smoke, one 32-update validation, a focused task-evaluator
critique, and `assessments/task_config_report.md`.

Provider tests must prove permutation invariance, periodic geometry, zero/one-
cell safety, equality of global and living-cell mean individual reward,
boundedness, and expected ordering of all adversarial constructions. Runtime
tests must prove marker concentration cannot affect contact count or mechanics
and that positive pulses really use uniform world placement.

No shared BioMARL change is presently required: positions, alive masks, world
geometry, fields, perturbations, and the task reward-provider API suffice.
Material uncertainty is whether a single local field plus scalar contact count
supports reliable group fission within 256 steps. Analysis should first tune
signal reach and motion; it must not resolve difficulty by exposing total count,
assigning group centers, or enabling passive adhesion.

## Binding 2026-08-14 interface amendment

This section is binding and supersedes every earlier actor-input, molecule-name, and outer-step statement in this specification.

- Explicit observation features in the `self:*` namespace are absent. This removes entries such as direct self velocity while leaving BioMARL's ordinary TF/receptor biochemical policy inputs unchanged. The rule is about configured observation features, not the native TF/receptor input path.
- Numbered actor-input lists above are reindexed after deleting their `self:*` entries. Historical tokens rendered as `removed_direct_self_*` are audit markers, not executable features. Centralized evaluator-only ledgers remain unchanged.
- Executable molecule identifiers are mechanism-neutral and assigned in stable first-declaration order:
- `surfA` — anonymous executable channel; formerly described as contact marker.
- `secA` — anonymous executable channel; formerly described as local signal.
  Descriptive words such as relay, guard, marker, identity, or cue may explain a hypothesis in prose, but are not executable ligand identifiers.
- The outer environment/decision step is exactly `1.0 hour`. Faster numerical integration, if required, must occur as explicit internal substeps rather than a faster actor timestep. The previous render profile already used a one-hour outer step.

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
- Larger-than-canonical rationale: size-limited assembly starts dispersed. This is the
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

## User-directed 2026-08-17 64-grid amendment

This amendment supersedes the binding `120 x 120` grid above for the executable
baseline while retaining the `10 x 10` physical world and all task semantics.

- Executable field grid: `64 x 64`; voxel length: `10 / 64 = 0.15625`.
- The pinned solver's grid-index diffusion coefficient is transformed from
  `1.2499999992` by `(64 / 120)^2`, yielding `0.3555555553`. This preserves the
  pre-amendment physical diffusion scale rather than silently changing signal
  reach.
- Reward radii, cell radius, movement scale, decay, clocks, action authority,
  and population distribution are unchanged by this grid-only amendment.
- This explicit user choice relaxes the earlier one-third-cell-radius source
  localization target. Point-source amplitude and raw gradient magnitude must
  be recalibrated before scientific training.

## User-directed 2026-08-17 hard-boundary and invariant-field amendment

This amendment supersedes the periodic boundary, legacy grid-index diffusion
semantics, and solver choices above.

- Framework implementation: BioMARL interprets configured
  diffusion in world-units squared per configured time and derives
  `D_internal = D_physical / h^2` at runtime.
- Cell boundary: `clamp`, representing hard walls. Cells do not wrap across
  opposing edges.
- Field boundary and solver: no-flux Neumann transport through
  `spectral_neumann` on the `64 x 64` grid.
- Physical `secA` diffusion: the immediately preceding legacy coefficient
  `0.3555555553` is migrated with `h = 10/64` as
  `D_physical = D_legacy * h^2 = 0.0086805555`. The runtime recovers the same
  internal coefficient (approximately `0.35555556`) without config-level grid
  compensation.
- Reward and hard evaluation use ordinary Euclidean distances in the bounded
  world; opposing edges are not adjacent. The target size, scale-corrected
  reward radii, smoothing, and group-size interpretation are unchanged.

## User-directed 2026-08-17 wrapped-spectral follow-up

This follow-up supersedes only the hard-boundary and Neumann selections in the
immediately preceding amendment.

- Cell/world boundary: `wrap`.
- Field solver: `spectral_wrap`.
- Reward and hard evaluation return to minimum-image distance, so opposing
  edges are adjacent.
- The `64 x 64` grid, physical diffusion coefficient
  `0.0086805555`, and all other reward/environment choices remain unchanged.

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
