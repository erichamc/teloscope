# Core–shell assembly

## 1. Identity and survey provenance

- **Task ID:** `teloscope.core_shell_assembly`
- **Canonical capsule:**
  `tasks/core_shell_assembly`
- **Packaged Hydra choice:**
  `experiment=teloscope/core_shell_assembly`
- **Survey challenge:** mixed types must cooperate instead of separating into
  independent homotypic collectives.
- **Required phenotype:** one nested two-lineage organoid with a protected core,
  a continuous outer shell, direct heterotypic contact, and a smooth interface.
- **Closest priors:** `homotypic_aggregation` and Partner sorting provide active
  cohesion and typed-contact sorting patterns; a two-group comparison instead asks for two
  adjacent wall-to-wall compartments. Neither establishes nested radial order.

The survey program explicitly waives task-config's per-task confirmation gate.
This specification records the autonomous baseline, alternatives, and remaining
uncertainty. The phenotype is motivated by classical tissue envelopment and
Hydra reaggregation, but does not prescribe differential adhesion: Foty and
Steinberg (2005, https://doi.org/10.1016/j.ydbio.2004.11.012) established an
adhesion-based route to tissue envelopment, whereas Cochet-Escartin et al.
(2020, https://doi.org/10.1016/j.cub.2020.07.035) found collective
epithelialization can sort Hydra ectoderm outside endoderm. This task asks what
local active-motion rule is sufficient in the BioMARL abstraction.

## 2. Biological question and discovery claim

Can two initially intermingled, fixed lineages use only noisy local typed-contact
geometry to self-assemble one correctly ordered core–shell structure, without an
organizer, coordinate, morphogen gradient, global count, target radius, or
ligand-mediated force?

The discovery target is a phenotype-level local control principle. Candidate
solutions may reveal asymmetric role rules, reciprocal neighbor-seeking,
contact-count thresholds, tangential shell spreading, radial motion inferred
from contact anisotropy, or active correction of misplaced cells. Reward never
names one of these strategies. Novel evidence requires the learned rule to
transfer across count, ratio, density, scale, geometry, marker strength, and
remixing—not merely replay a fixed initial radial ordering.

## 3. Success, failure, and degeneracy metrics

All metrics use living cells and minimum-image geometry in the periodic world.
Unwrap the largest joint geometric component around its circular centroid
`c`. Let `r_i = ||x_i-c||`, `A` be the intended core lineage, `B` the intended
shell lineage, and `N=N_A+N_B`. Define hard contacts at distance `<=1.10`.

A rollout is scientifically successful only when all of the following hold over
steps 129–192, unless a recovery window is stated:

1. At least `0.90N` cells belong to one joint hard-contact component, and each
   lineage contributes at least `0.90` of its living cells to that component.
2. Radial ordering probability
   `O = mean_{i in A,j in B} 1[r_i + 0.10 < r_j] >= 0.88`; median shell radius
   exceeds median core radius by at least `0.75`.
3. Core protection: at least `0.90` of A cells have no exterior exposure. An A
   cell is exterior-exposed when fewer than four hard neighbors cover its eight
   45-degree angular sectors or its largest uncovered angular gap exceeds 135
   degrees.
4. Shell continuity: B cells occupy every one of 16 centroid-centered angular
   sectors; at least 14 sectors contain two B cells; and the cyclic coefficient
   of variation of sector mass is at most `0.45`.
5. Direct interface: at least `0.30` of A cells and `0.25` of B cells have a
   heterotypic hard neighbor. The median nearest A–B distance is at most `0.95`.
6. Smoothness: after fitting the interface radius from the midpoint between the
   outer A and inner B radial quantiles in 16 sectors, its coefficient of
   variation is at most `0.18`, with no missing sector.
7. Population is conserved exactly because lifecycle is disabled, and the
   structure's radius of gyration remains within `2.0–3.8` in the canonical
   count range. The core is filled rather than annular: the nearest A cell is
   within `0.70` of the centroid and at least `0.25` of A cells lie inside half
   the median B radius.

Canonical success means at least 80 of 100 deterministic-policy evaluation
episodes pass all gates, with a bootstrap 95% lower confidence bound of 0.70.
Each held-out regime is reported separately.

Failure includes complete lineage separation, two homotypic clumps, a mixed
blob with no radial order, inverted layers, a B cap rather than a shell, an A
cell or island outside the shell, a hollow moat between lineages, several small
core–shell organoids, a thin ring with an empty core, shell fragmentation,
interface corrugation, torus-seam artifacts, cell sacrifice, or a fixed
coordinate/slot-dependent solution.

## 4. Mechanism boundary

Required capabilities are two fixed trainable lineages, local typed contact
sums and directions, self velocity, steric exclusion, and learned 2-D velocity.
Each lineage carries a fixed noisy identity marker. These markers are sensory
labels only: they have no affinity, repulsion, receptor, secretion, learned
production/decay, reward dependence, or mechanical effect.

Allowed solutions include learned pseudo-adhesion, active repulsion, contact
inhibition, tangential motion, neighbor exchange, transient leader-like cells,
and asymmetric core/shell policies. The outer lineage may collectively spread
around the inner one; no epithelial sheet primitive is claimed.

Disallowed policy inputs are absolute position, aggregate centroid, radial
distance, global counts or ratios, target layer, cell index/life ID, reward
terms, hidden component labels, or a directional field. Proliferation, death,
differentiation, TF updates, fields, secretion, uptake, receptors, surface
mechanics, and ligand affinities are disabled. There is no production
constraint. A passive-affinity variant is a later mechanistic comparator, not
the baseline, because it would answer whether configured forces sort cells
rather than whether local policies can discover active pseudo-adhesion.

## 5. Environment and scale

| Knob | Canonical value |
|---|---|
| Time | `step_duration: 1`, `step_unit: hour`; horizon 192 |
| World | 2-D periodic square, size/grid `[24,24]`; `symmetry: all` means independent x/y reflections only |
| Core A | capacity 40; reset count uniformly 20–28 |
| Shell B | capacity 64; reset count uniformly 32–44 |
| Placement | both lineages independently uniform in the same disk, center `[12,12]`, radius `0–3.0`; no initial radial bias |
| Cell physics | radius `0.35`; componentwise `vmax: 0.24`; drag `0.05` |
| Mechanics | type-blind `k_repulsion: 0.30`, `k_adhesion: 0`, `adhesion_pad: 0.40` |
| Interaction reach | `2(0.35)+0.40 = 1.10`; neighbor limit 64 |
| Channels | own surface schema `[surfA, surfB]`; no secreted/receptor channels; `tf_dim: 2` fixed orthogonal by type |
| Lifecycle | all learned and background birth/death/differentiation disabled |
| Constraints | `[]`; specifically no production constraint |

Total reset count is 52–72. Nominal cell area is `0.385`, so cells occupy
`20.0–27.7` area units inside the `28.3`-unit reset disk before exclusion
relaxation. The upper end is intentionally dense but not accepted without reset
analysis: the pretraining script must measure overlap relaxation and may widen
the disk to 3.3 without altering task semantics if the 99th-percentile overlap
force is excessive. A 60-cell compact aggregate at packing fraction 0.70 has
area-equivalent radius `0.35 sqrt(60/0.70)=3.24`. Maximum diagonal active
displacement is `0.339` per step; one aggregate radius takes about ten unslowed
steps and the 192-step horizon permits sorting plus persistence.

For A, initialization-only surface mutation pins `surfA` independently in
`[0.85,1.15]` and `surfB=0`; B receives the converse. Use mutation timing
`initialized`, per-channel probability 1, and sampled `min=max=0` for the
noncognate tag. Current BioMARL enforces these pins every step. No surface action
head or static production is present, so there is no marker-reset transient.

## 6. Local observations and actions

Both policies use the same ordered local observation schema:

```text
contact:surfA:sum
contactdir:surfA:x
contactdir:surfA:y
contact:surfB:sum
contactdir:surfB:x
contactdir:surfB:y
removed_direct_self_vel_x
removed_direct_self_vel_y
```

Each type also sees its own fixed two-dimensional TF identity. Contact
directions are concentration-weighted neighbor displacement vectors; contact
sums supply local typed abundance. Training applies multiplicative sensing
noise scale `0.06` to contact features and `0.02` to velocity. Because each
observing type must declare every referenced surface name in its own schema,
both types list both tags even though only the cognate tag is nonzero.

The only learned action is componentwise 2-D velocity. The actor never receives
the population pack or global critic features. MAPPO may use a centralized
critic during training, but evaluation is local-actor only. Tests must prove
that marker pin values, slot order, centroid, radial metrics, and reward state
are absent from actor observations and actions.

## 7. Training distribution and held-out evaluation

Training includes all combinations of:

- independent A count 20–28 and B count 32–44, including ratio variation;
- continuously randomized mixed positions, both configured reflections, and
  nine task-owned placement-center translations spanning `[8,8]` through
  `[16,16]` while preserving the same policy/optimizer state;
- marker amplitudes 0.85–1.15 and sensing noise;
- three task-owned immutable reset-disk variants, radii 2.7, 3.0, and 3.3,
  alternated while preserving one policy/optimizer/normalization state; and
- independent within-type slot permutations in analytic/reset tests.

These regimes teach robust sorting and are not claimed as held-out discovery.
Arbitrary rotation is already implicit in isotropic random placement; the
runtime reflection setting is not falsely described as a rotation sampler.

Held-out evaluation reserves:

1. Extrapolated smaller counts `(A,B)=(12–16,20–26)` and larger counts
   `(32–36,50–56)`, both near the trained ratio and with density matched.
2. Ratios `A:B = 1:1` and `1:2.5` at trained total count.
3. A 32-unit world with count and reset radius scaled for matched density, plus
   a compact ellipse of aspect ratios 1.5 and 2.0 at random orientations.
4. Marker amplitudes 0.45 and 1.55, 20% random marker dropout, and doubled
   sensing noise.
5. Crossed high count + weak marker + elongated reset, and low count + extreme
   ratio + high noise.
6. At step 112, an evaluation-only remix that swaps the positions of 20% of A
   and B cells at matched radii, and a second intervention that moves four A
   cells just outside the shell. Require all primary gates to recover within 64
   steps. The task-owned evaluator performs these state edits and rebuilds the
   step cache; they are not claimed as native perturbation YAML.

## 8. Exact reward contract

The task-owned provider
`teloscope.core-shell-assembly` exposes kind
`teloscope.core-shell-assembly.core_shell_score`.
It receives public type-keyed positions/alive masks/radii and periodic world
metadata, but not marker values. For minimum-image centered radii `r_i`, define
soft pairwise radial order and direct interface kernels:

```text
O = mean_{i in A,j in B} sigmoid((r_j-r_i-0.10)/0.18)
f_A = mean_{i in A} [1 - product_{j in B}(1-sigmoid((1.10-d_ij)/0.10))]
f_B = mean_{j in B} [1 - product_{i in A}(1-sigmoid((1.10-d_ij)/0.10))]
I = sqrt((1-exp(-f_A/0.20)) (1-exp(-f_B/0.20)))
```

Let `theta_j` be B-cell angle around the joint circular centroid. The smooth
16-sector shell occupancy is

```text
w_jk = exp(6 cos(theta_j - 2 pi k/16)) / sum_l exp(6 cos(theta_j - 2 pi l/16))
s_k = sum_{j in B} w_jk
C = exp(-mean_k relu(0.75-s_k)^2 / 0.20)
U = exp(-var_k(s_k) / (mean_k(s_k)^2 + 0.25))
```

For all living cells, use soft geometric adjacency
`W_ij = sigmoid((1.10-d_ij)/0.10)` with self-edges and seven saturating graph
expansion rounds
`R_0=W`, `R_l=1-exp(-(R_(l-1)W)/2)`. Define joint connectivity
`H=sum_ij R_7,ij/N^2`. Define compactness
`K=exp(-relu(R_g/3.8)^2) * exp(-relu((2.0-R_g)/1.0)^2)`, where
`R_g=sqrt(mean_i r_i^2)`. Let the smooth core-hole radius be
`r_core=-0.08 logsumexp_i(-r_i/0.08)+0.08 log(N_A)` over A cells and define
`F=exp(-(r_core/0.85)^2)`. The phenotype score is

```text
S = O * I * C * U * H * K * F
R_global = 1.0 S
R_individual,i = alive_i S (0.35 + 0.65 h_i)
```

where A-cell `h_i` is its mean soft “inside B” rank times its B-contact kernel,
and B-cell `h_i` is its mean soft “outside A” rank times its A-contact kernel
and local angular-coverage contribution. Normalize each `h_i` to `[0,1]` with
safe empty-type denominators. Two-stream MAPPO uses fixed `wG=0.70`; add the
built-in individual velocity-energy cost at weight `0.004`. There is no
production cost because no production action exists, no terminal bonus, and no
reward schedule.

The interface factor saturates after a plausible boundary fraction contacts,
so it does not pressure every deep-core cell to touch the shell. The product
makes radial order insufficient without contact, coverage, core filling,
connectivity, and compactness. Individual credit follows the same global
objective and is invalidated when the collective fails, while supplying local
sorting gradients. Since lifecycle is disabled, identity across birth/death is
not a credit problem. Every component and unweighted cost must be logged.

Before training, constructed states must satisfy this ordering with margin at
least 0.20 between the valid state and every exploit:

```text
smooth contacted core-shell
  > rough but contacted core-shell
  > mixed compact blob
  > inverted core-shell, B cap, hollow moat, two organoids,
    separated homotypic clumps, uniform ring, diffuse state
```

The provider must be finite for zero/one-cell and absent-lineage states, JIT and
vmap compatible, invariant to translation/reflection/rotation and within-type
slot permutation, and covariant under the declared type/reward swap. Constants
must be revised before training if analytic adversaries violate the ordering;
hard success gates must not be weakened to match the proxy.

## 9. Analysis, baselines, and learning configuration

`analysis/analyze_core_shell_assembly_environment.py` must emit reset packing/overlap,
contact degree by lineage, motion-to-radius ratios, marker/noise ranges,
component statistics, reward constructions, all hard metrics, and the complete
adversarial ordering. It samples at least 10,000 analytic resets and confirms
that physical reach is 1.10, pins are stable, no affinity or production
constraint is inherited, and no reset statistic predicts eventual layer from a
valid equivariant controller.

Nonlearning baselines are zero velocity, matched-RMS random walk, all-cell
attraction, homotypic-only attraction, heterotypic-only attraction, and two
local hand controllers: reciprocal typed attraction and an asymmetric rule in
which A follows B-contact direction while B moves tangentially around A. These
are diagnostics, not success thresholds. Compare with a passive differential-
affinity configuration only after the active baseline; it is an alternative
mechanism with different policy authority.

Use MAPPO with 32 environments, horizon 192, 2048 updates, four epochs,
minibatch 4096, Adam `3e-4`, `gamma=0.99`, GAE `lambda=0.95`, actor MLP
`[64,64]`, individual critic `[64,64]`, global critic `[128,128]`, entropy
`0.004`, value coefficient `0.5`, and gradient clip `0.5`. Optimizer/network
knobs may be tuned without changing task semantics. A one-seed, 32-update short
validation uses eight environments and horizon 96; it must show finite losses,
nonzero actions/contacts, decreasing radial inversions, improving shell
coverage, and no loss of joint connectivity. It is not a scientific success
claim.

## 10. Validation, causal tests, provenance, and remaining uncertainty

Required capsule artifacts are `task.yaml`, `framework.lock.json`, immutable
`data/manifest.yaml`, mutable `data/evidence.yaml`, source and packaged configs,
task provider/package, analysis script/output, tests, run registry/evidence,
task-evaluator critique, and `assessments/task_config_report.md`. Preserve exact
framework, task, provider, config, seed, and checkpoint provenance. The stable
Hydra choice and source config must compose equivalently.

Tests cover schema/provider discovery and coercion; initialized tag pins and
absence of surface action/force; exact observations/action dimensions; physical
reach; reset count/placement/overlap; reward equations/JIT/vmap; zero/dead
safety; adversarial constructions; periodic centroids; type/slot/symmetry
metamorphics; no actor leakage; disabled lifecycle/fields/affinity/production
constraint; and one reset/step plus 32-update smoke.

Causal evaluation removes typed direction, typed abundance, own identity, or
own velocity one at a time; shuffles marker-lineage pairing; zeros one lineage's
action; freezes motion after assembly; and crosses each ablation with remix.
Action-vector analysis conditions on typed contact count, direction, radial
rank (analysis only), interface curvature, and misplaced-cell status to extract
the learned local rule. A result supports a collective principle only if the
same causal rule recurs across seeds and held-out scales, not from one visually
successful rollout.

No shared BioMARL edit is required for the baseline. Current runtime supports
the mixed disk reset, reflection augmentation, initialized pinned inert tags,
typed contact sums/directions, velocity-only control, periodic geometry, and a
task-owned reward provider. Arbitrary mid-episode spatial remix and continuous
per-reset physical-parameter sampling are task-owned evaluator/variant-driver
features and must not be described as native perturbations.

The principal remaining risks are dense-reset relaxation, sparse credit for
closing the last shell gap, a multiply connected ring satisfying a smooth
coverage proxy, and co-adapted type policies that exploit marker amplitude or
numeric type order. These are addressed by the analytic topology gates,
tag-amplitude/dropout and type-swap regimes, but require empirical calibration.
The disk-agent abstraction cannot represent apicobasal epithelial polarity or
true tissue tension; success would demonstrate active radial self-assembly, not
prove a molecular or mechanical model of Hydra morphogenesis.

## Binding 2026-08-14 interface amendment

This section is binding and supersedes every earlier actor-input, molecule-name, and outer-step statement in this specification.

- Explicit observation features in the `self:*` namespace are absent. This removes entries such as direct self velocity while leaving BioMARL's ordinary TF/receptor biochemical policy inputs unchanged. The rule is about configured observation features, not the native TF/receptor input path.
- Numbered actor-input lists above are reindexed after deleting their `self:*` entries. Historical tokens rendered as `removed_direct_self_*` are audit markers, not executable features. Centralized evaluator-only ledgers remain unchanged.
- Executable molecule identifiers are mechanism-neutral and assigned in stable first-declaration order:
- `surfA` — anonymous executable channel; formerly described as core tag.
- `surfB` — anonymous executable channel; formerly described as shell tag.
  Descriptive words such as relay, guard, marker, identity, or cue may explain a hypothesis in prose, but are not executable ligand identifiers.
- The outer environment/decision step is exactly `1.0 hour`. Faster numerical integration, if required, must occur as explicit internal substeps rather than a faster actor timestep. The earlier profile used `1 minute`. Reinterpreting or rescaling its rates at a one-hour decision interval is a residual calibration uncertainty; a faster outer step is not retained without new stability evidence.

## Binding 2026-08-14 spatial-scale amendment

This section supersedes every earlier world, grid, cell-radius, placement,
movement-distance, diffusion-distance, contact-reach, wound/event-size, and
spatial threshold stated above. It does not change task intent, actor authority,
reward semantics, lifecycle, or the binding interface amendment.

- Geometry class: `contact_tissue`.
- Reference world: `6 x 6` physical units; field grid: `12 x 12`.
- Reference nonzero trainable cell radius: `0.25`; other nonzero radii retain
  their earlier ratios to that reference. Literal body contact is always
  measured at `d <= r_i+r_j`, independently of `adhesion_pad`.
- Earlier physical lengths are multiplied by `0.71428571`
  and recentered in the reference world. The executable reference
  `adhesion_pad` is `0.28571429`.
- For contact-oriented resets, the literal-contact pitch and component gate
  above replace any earlier independent random-box support that cannot satisfy
  them. Center separation is never below `0.475` for two radius-`0.25` cells,
  limiting reset penetration to 5% of a diameter; exact duplicate placements
  are invalid. The task-owned sampler records the realized minimum separation,
  contact participation, and per-component LCC before an episode is valid.
- Velocities and spatial thresholds scale linearly; diffusion coefficients
  scale by `0.51020408`. Decays, one-hour clocks,
  probabilities, dimensionless concentrations, rewards, and action bounds do
  not acquire a length factor. Held-out scale variants apply the same coherent
  transform rather than changing only radius or world size.
- Reset/contact gate: At reset, at least 90% of living tissue cells have a literal body neighbor (`d <= r_i+r_j`) and the literal-body-contact largest component contains at least 90% of the intended tissue. The task-owned reset uses a 0.475--0.49 reference nearest-neighbor pitch (scaled by summed radii for size variants), never an independent sparse random box.
- Larger-than-canonical rationale: dense core-shell aggregate. This is the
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
  from `A, B`. The target voxel length
  is one third of that radius: `0.08333333333`.
- Binding world/grid: `6 x 6` physical units on
  `72 x 72` cells. Realized voxel length is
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
