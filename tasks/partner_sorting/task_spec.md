# Partner sorting

## 1. Identity and survey provenance

- **Task ID:** `teloscope.partner_sorting`
- **Canonical capsule:** `tasks/partner_sorting`
- **Packaged Hydra choice:**
  `experiment=teloscope/partner_sorting`
- **Survey challenge:** two intermingled identity classes begin at random
  positions.
- **Required phenotype:** each class finds like partners and forms a separate,
  cohesive collective while minimizing wrong-type inclusions.
- **Closest priors:** `paired_aggregation` supplies typed local-contact and
  two-stream training precedent; `homotypic_aggregation` supplies active
  cohesion precedent. This task differs by requiring complete class-wise
  demixing into two pure collectives rather than compatible-pair aggregation.

## 2. Biological question and discovery claim

Can cells transform only local evidence of neighbor identity into an active
collision law that demixes two initially intermingled populations into one
cohesive pure collective per class?

The learned principle may resemble differential attraction, contact-mediated
repulsion, selective braking, boundary escape, or another local motility rule.
The environment supplies stable identity cues because identity classes are the
premise of this task; unlike a related task, it does not ask cells to infer kin
without an identity bit. The reward scores spatial organization and does not
reward tag expression, force, velocity direction, or a molecular strategy.

Differential cell sorting and tissue surface-tension ideas motivate the
phenotype ([Foty & Steinberg,
2005](https://doi.org/10.1016/j.ydbio.2004.11.012)), while cadherin-dependent
recognition provides one biological example of type-selective organization
([Hirose et al., 2015](https://pubmed.ncbi.nlm.nih.gov/26395484/)). The task
intentionally removes programmed adhesion so a policy can discover a broader
active-sorting rule.

## 3. Success and failure signatures

Hard evaluation uses minimum-image center-distance edges at `1.1`, the runtime
interaction range. After a 64-step construction allowance and over the final
64 steps:

- for each class, at least `0.80` of its living cells are in that class's
  largest homotypic connected component;
- for each class, its second-largest homotypic component contains no more than
  `0.15` of that class;
- at least `0.90` of all hard contact edges are homotypic;
- heterotypic hard-contact edges are absent in at least 90% of evaluated
  frames and constitute at most `0.02` of all contact edges overall;
- the minimum cross-class center distance between the two largest class-wise
  components is at least `1.20` in at least 90% of evaluated frames;
- the task-owned smooth score `Q` is at least `0.60`;
- these gates persist for 48 consecutive steps and are met across at least
  80% of evaluation resets.

Failure includes a mixed blob, one class dispersed around a cohesive other,
many pure microclusters, pure but diffuse lattices, a core–shell arrangement,
two pure collectives that retain a heterotypic contact seam, wholesale coherent
drift, extinction, or axis/box-corner locking.

## 4. Mechanism boundary

Two fixed types `A` and `B` have the same mobility, radius, trainability, and
action authority. Each carries a noisy but stable inert cognate tag:
`surfA` or `surfB`. Both channel names exist in both type schemas; the
noncognate channel stays zero. Tags have no mechanical affinities and no policy
action. Type-specific TF initialization tells a cell its own class, while
typed contact features tell it whom it encounters.

The policy may learn active pseudo-adhesion or repulsion through velocity.
Passive adhesion, type-dependent basal mechanics, fields, secretion,
coordinates, population count, component membership, target locations,
lifecycle actions, and reward on tags are disallowed. Excluded-volume
repulsion is type-blind and only prevents interpenetration.

This interface intentionally tests local sorting rather than identity
inference. Tag imitation and kin authentication are reserved for a related task.

## 5. Environment and scale

| Knob | Baseline |
|---|---|
| Time | one bookkeeping hour per step; horizon 256 |
| World | 2-D periodic size/grid `[24,24]`, reset reflection on both axes |
| Fields | none |
| Types | trainable `A` and `B`, capacity 28 each, reset counts independently uniform integer 16–24 |
| Placement | both types independently uniform in the same 8-by-8 box from `[4,4]` to `[12,12]`; reset reflections move the shared assay region consistently |
| Physics | radius `0.30`, componentwise `vmax: 0.25`, drag `0.05` for both types |
| Mechanics | `adhesion_pad: 0.50`, `k_repulsion: 0.30`, `k_adhesion: 0`; surface mechanics disabled |
| Runtime interaction radius | `2*0.30 + 0.50 = 1.10`; neighbor limit 56 |
| Biochemistry | surfaces `[surfA,surfB]`; no secreted/receptor channels; `tf_dim: 2`, `orthogonal_by_type`, no TF update |
| Lifecycle | proliferation, death, differentiation, turnover, and introduction disabled |
| Constraints | none; especially no production constraint |

At representative reset count 20+20, the shared 8-by-8 region has density
`0.625` cells per area and an ideal-Poisson expected neighbor census around
`pi*1.1^2*0.625 = 2.38`, enough for local sorting evidence without beginning
as a close-packed tissue. Maximum componentwise travel over the horizon is
64 world units, so motility rather than reach is not the limiting factor.

For `A`, an initialization-only sampled surface mutation pins `surfA` per
cell in `[0.8,1.2]`; `B` analogously pins `surfB`. Initialization per-agent
and per-step probabilities are `1.0`, during-step probabilities are zero, and
there are no births, so every living cell has a nonzero stable directional
marker at reset. Analysis and tests must verify this exact runtime behavior.

## 6. Agent interface

Each type observes, in the same order:

1. `contact:surfA:sum`
2. `contact:surfB:sum`
3. `contactdir:surfA:x`
4. `contactdir:surfA:y`
5. `contactdir:surfB:x`
6. `contactdir:surfB:y`
7. `removed_direct_self_vel_x`
8. `removed_direct_self_vel_y`

The only learned action is 2-D velocity. No policy head controls tags or
biochemistry. Contact sums carry local typed abundance; contact directions
carry the corresponding neighbor centroids. Stable own-type TF state makes the
same local mapping interpretable for both identities without exposing global
labels or coordinates.

## 7. Training distribution and evaluation holdouts

Training includes independent counts 16–24, all resulting ratios, independent
placements in the shared box, reset reflections, and per-cell tag strength
variation 0.8–1.2. The square placement region is invariant under exact
90-degree rotations in distribution even though `world.symmetry: all` itself
implements reflections only.

Evaluation-only regimes are:

- extrapolated 12–14 and 26–28 cells per class;
- class ratios outside the common training mass while retaining both classes;
- 6-by-6 and 10-by-10 shared placement regions;
- tag strengths 0.5–0.7 and 1.3–1.5;
- transient tag-observation dropout and tag-channel swaps, analyzed as sensor
  perturbations rather than identity changes;
- a mid-rollout remix constructed by analysis tooling;
- unseen crosses such as high density plus weak tags;
- exact rotation/reflection metamorphic rollouts.

## 8. Reward contract

For living focal cell `i`, let `g_ij = max(d_ij-r_i-r_j,0)` be the periodic
surface gap. Let `S_i` and `O_i` be living same- and other-class cells, and
`n_i = |S_i| + 1` the living population of the focal class. Define

```text
C_i = (1 / max(n_i-1,1)) * sum_{j in S_i} exp(-g_ij / 2.0)
A_i = sum_{j in S_i} exp(-g_ij / 0.5)
B_i = sum_{j in O_i} exp(-g_ij / 0.5)
P_i = A_i / (A_i + B_i + 1e-6)
q_i = C_i * P_i
Q   = mean_alive(q_i)
```

`C_i` requires global class-wise cohesion: fragmentation and diffusion lose
credit. `P_i` requires short-range purity: a mixed compact blob cannot trade
wrong-type neighbors against cohesion. Their product avoids an additive
compromise and remains smooth. No group center, orientation, mechanical force,
tag expression, or action appears in the score.

The task provider
`teloscope.partner-sorting` exposes `q_i` as an individual
term of weight `1.0` and `Q` as an exactly aligned global term of weight `1.0`.
Use fixed two-stream `wG: 0.7`, no auxiliary reward, burn-in, or schedule.

Adversarial reconstruction at 20 cells per type yielded approximate `Q`:

| Construction | Q |
|---|---:|
| mixed compact state | 0.207 |
| two separated compact groups | 0.669–0.686 |
| four pure fragments | 0.380 |
| diffuse pure lattices | 0.029 |
| core–shell arrangement | 0.401 |
| two pure groups touching at an interface | 0.589 |

The original `0.40` proposal was rejected as exploitable. The revised `Q >=
0.60` gate plus zero-cross-contact and component gates excludes every audited
core–shell, fragmentation, diffusion, mixture, and touching-interface case.
Provider analysis must also test unequal class sizes, single-cell satellites,
periodic-edge assemblies, thin stripes, and numerical empty-class safety.

## 9. Analysis, baselines, and training package

Retain `analysis/analyze_partner_sorting_environment.py` and machine-readable output
covering reset count/ratio/density, contact availability, tag initialization,
motion and periodic geometry, and adversarial reward constructions.

Required baselines are zero velocity, random velocity, coherent drift, fixed
homotypic attraction, heterotypic repulsion, all-attraction, and all-repulsion.
Hard topology and interface metrics must accompany reward values.

Use generic MAPPO with policy hidden `[32,32]`, individual critic `[64,64]`,
global critic `[128,128]`, horizon 256, gamma `0.98`, lambda `0.95`, learning
rate `3e-4`, entropy `0.005`, four epochs, target KL `0.02`, and fp32 validation
compute. The short 32-update validation must show finite execution, active and
nonsaturated velocity heads, and either a last-eight versus first-eight `Q`
EMA gain of `0.03` or a fixed-diagnostic contact-purity gain of `0.10`. This is
a learnability diagnostic, not the scientific success claim.

## 10. Validation and causal tests

The completed capsule requires task metadata/lock/manifests, source and
packaged configs, the namespaced provider, config and JIT smoke, provider tests,
source-versus-Hydra semantic equivalence, one 32-update run, focused task-
evaluator critique, and `assessments/task_config_report.md`.

Provider tests must cover periodicity, type permutation, within-type agent
permutation, living masks, empty/single-class safety, aligned global mean,
boundedness, gradients, and all adversarial rankings. Runtime tests must prove
tags are pinned at reset, noncognate tags remain zero, no tag action exists,
surface mechanics is disabled, and changing tag magnitude cannot change
mechanical trajectories under identical velocities.

Causal analyses after substantive training remove own identity TF, individual
typed contact channels, contact directions, or all tag observations. These
separate the descriptive use of recognition information from its necessity.

No shared-framework modification is expected: the provider can consume public
positions, alive masks, radii, type-keyed signals, and periodic world metadata.
The main uncertainty is whether active sorting reaches the one-group-per-class
state from the densest resets in 256 steps. The principled response is to tune
placement density, velocity, or horizon from analysis, not to add passive
adhesion or weaken the no-interface success condition.

## Binding 2026-08-14 interface amendment

This section is binding and supersedes every earlier actor-input, molecule-name, and outer-step statement in this specification.

- Explicit observation features in the `self:*` namespace are absent. This removes entries such as direct self velocity while leaving BioMARL's ordinary TF/receptor biochemical policy inputs unchanged. The rule is about configured observation features, not the native TF/receptor input path.
- Numbered actor-input lists above are reindexed after deleting their `self:*` entries. Historical tokens rendered as `removed_direct_self_*` are audit markers, not executable features. Centralized evaluator-only ledgers remain unchanged.
- Executable molecule identifiers are mechanism-neutral and assigned in stable first-declaration order:
- `surfA` — anonymous executable channel; formerly described as typeA tag.
- `surfB` — anonymous executable channel; formerly described as typeB tag.
  Descriptive words such as relay, guard, marker, identity, or cue may explain a hypothesis in prose, but are not executable ligand identifiers.
- The outer environment/decision step is exactly `1.0 hour`. Faster numerical integration, if required, must occur as explicit internal substeps rather than a faster actor timestep. The previous render profile already used a one-hour outer step.

## Binding 2026-08-14 spatial-scale amendment

This section supersedes every earlier world, grid, cell-radius, placement,
movement-distance, diffusion-distance, contact-reach, wound/event-size, and
spatial threshold stated above. It does not change task intent, actor authority,
reward semantics, lifecycle, or the binding interface amendment.

- Geometry class: `component_contact`.
- Reference world: `8 x 8` physical units; field grid: `16 x 16`.
- Reference nonzero trainable cell radius: `0.25`; other nonzero radii retain
  their earlier ratios to that reference. Literal body contact is always
  measured at `d <= r_i+r_j`, independently of `adhesion_pad`.
- Earlier physical lengths are multiplied by `0.83333333`
  and recentered in the reference world. The executable reference
  `adhesion_pad` is `0.41666667`.
- For contact-oriented resets, the literal-contact pitch and component gate
  above replace any earlier independent random-box support that cannot satisfy
  them. Center separation is never below `0.475` for two radius-`0.25` cells,
  limiting reset penetration to 5% of a diameter; exact duplicate placements
  are invalid. The task-owned sampler records the realized minimum separation,
  contact participation, and per-component LCC before an episode is valid.
- Velocities and spatial thresholds scale linearly; diffusion coefficients
  scale by `0.69444444`. Decays, one-hour clocks,
  probabilities, dimensionless concentrations, rewards, and action bounds do
  not acquire a length factor. Held-out scale variants apply the same coherent
  transform rather than changing only radius or world size.
- Reset/contact gate: Within every intended tissue/module, at least 90% of cells have a literal body neighbor and its literal-body-contact largest component contains at least 90% of that component; deliberately distinct modules/sources remain separated. Within-component reference pitch is 0.475--0.49, scaled by summed radii for size variants.
- Larger-than-canonical rationale: mixed sorting aggregate. This is the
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
- Binding world/grid: `8 x 8` physical units on
  `96 x 96` cells. Realized voxel length is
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
