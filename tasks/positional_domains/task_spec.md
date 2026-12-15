# Positional domains

> **Binding baseline amendment (2026-08-18).** The executable base task uses
> 128 close-packed tissue cells plus nine ordered non-cellular secD source
> points in a 10 x 10 wrapped world. Four ordered regions are binary secA
> on/off/on/off domains, where on/off is high/low realized secA efflux. There
> is no lifecycle, count sensing, or noise. This binary baseline supersedes the
> incompatible four-class TF-fate and noisy-source clauses below, which remain
> as historical survey rationale.

## 1. Identity and survey provenance

- **Task ID:**
  `teloscope.positional_domains`
- **Canonical capsule:**
  `tasks/positional_domains`
- **Packaged Hydra choice:**
  `experiment=teloscope/positional_domains`
- **Survey challenge:** cells read a noisy, time-varying morphogen-like field.
- **Required phenotype:** one stationary tissue forms four ordered, contiguous
  categorical fate zones with sharp boundaries whose geometric locations are
  minimally sensitive to changes in source amplitude.

The closest survey prior is a related task, relative position from opposing sources.
a related task primarily rewards a calibrated continuous fractional coordinate from
two simultaneously opposed cues; its three classes are only a diagnostic of
that coordinate. Positional domains instead uses one amplitude-ambiguous morphogen
channel from one source boundary and makes four reversible categorical fates,
their interfaces, and their temporal stability the primary phenotype. No
second opposing cue is present. A successful Positional domains policy may internally
construct a coordinate, but it is not rewarded for continuous coordinate
calibration between two sources.

`collective_chemo_gradient` is the closest executable family for stationary
source cells, static secretion, diffusion/decay, and noisy local field sensing.
a related task is the closest representation prior for normalized TF fate
readouts and class-balanced task-owned rewards. Neither prior establishes
robust multi-zone decoding: `paper/canonical_runs.md` contains no successful
canonical positional-patterning run. These are implementation priors, not
learnability evidence.

The survey program explicitly waives task-config's ordinary per-task
confirmation gate. The choices below are autonomous assumptions selected for
phenotype fidelity, biological plausibility, strategy-neutral discovery, and
realistic BioMARL learnability.

## 2. Biological question and discovery claim

Can equivalent cells turn a fluctuating scalar morphogen profile into several
sharp, correctly ordered, persistent fate domains when absolute concentration
is not a reliable positional ruler? For an approximately exponential profile,

```text
c(x,t) = A(t) exp(-d(x)/lambda) + eta(x,t),
```

fixed concentration thresholds move by `lambda log(A)` when the hidden source
amplitude `A(t)` changes. A single instantaneous local sample therefore does
not identify geometric position across episode-static amplitude variation.
Temporal history can reject fast fluctuations, while cell-derived signaling
can compare local samples across the tissue. The assay asks which operations,
if any, suffice to stabilize multiple fate boundaries without prescribing a
particular biochemical threshold, feedback loop, or named gene circuit.

The minimal hypothesis is that persistent intracellular state plus one generic
diffusing relay can support collective normalization and local boundary
sharpening beyond a fixed-threshold decoder. Allowed learned principles include
temporal averaging, fold-change adaptation, hysteresis, population-relative
normalization, relay-mediated extrema or rank estimation, local positive or
negative feedback, and mixtures of these. The relay is an opportunity, not an
answer: secretion amount, relay profile, and use of communication receive no
direct reward.

A biologically interesting result is a policy whose zone boundaries remain
anchored to tissue fractions through unknown source-amplitude trajectories and
which recovers after genuine amplitude changes. A collective claim requires
strong cell-autonomous recurrent/adaptive baselines to fail and causal relay
dependence under identical morphogen observations. If a cell-autonomous
temporal controller passes every gate, report that simpler rule honestly; the
task then discovers that communication was unnecessary in the tested regime.

This is not a French-flag screenshot task. Correct class occupancy without
cellwise position, correct order with diffuse boundaries, one clean boundary
with missing zones, transient correct colors followed by flicker, and a pattern
tied to world coordinates rather than the source--tissue geometry all fail.

## 3. Exact phenotype and scientific success

### 3.1 Reward-only geometry and four fates

Metrics include living tissue cells of type `Tissue` only. Source cells are
instrumentation and never enter fate, occupancy, connectivity, or reward
averages. Tissue and source positions are stationary for the full episode.
All displacements use the minimum-image convention of the periodic world, and
every accepted placement must occupy a single unambiguous periodic image.

For each population and periodic coordinate of length `L`, define
`R=mean_i exp(2*pi*sqrt(-1)*x_i/L)`. Require `|R|>=0.25`, set the circular seed
to `L*arg(R)/(2*pi) mod L`, and unwrap each coordinate as
`x_i_unwrapped=seed+minimum_image(x_i-seed)`. Also require every absolute
unwrapped displacement from the seed to be below `L/2-1e-6`. Take an ordinary
arithmetic mean in that branch and call the resulting source and Tissue
centroids `s` and `c`. These assertions make the branch exact even for
seam-crossing placements. Define the source-to-tissue axis and projections

```text
u       = minimum_image(c - s) / max(||minimum_image(c-s)||, 1e-6)
z_i     = minimum_image(x_i - s) dot u
z_min   = min_alive(z_i)
z_max   = max_alive(z_i)
xi_i    = clip((z_i-z_min) / max(z_max-z_min, 1e-6), 0, 1).
```

For lane metrics only, let `w=(-u_y,u_x)`,
`y_i=minimum_image(x_i-c) dot w`,
`nu_i=clip((y_i-y_min)/max(y_max-y_min,1e-6),0,1)`, and
`lane_i=min(floor(5*nu_i),4)`. Exact equality at an internal lane edge belongs
to the more positive transverse lane.

`xi=0` is the source-proximal tissue edge and `xi=1` the distal edge. This
fraction is reconstructed from public positions on every reset; it is not a
stored slot map, fixed world coordinate, ligand threshold, or actor input.
Because positions and alive masks are immutable, the policy cannot change the
reference coordinate or sacrifice an inconvenient cell.

There are exactly `K=4` ordered fates. The hard reward-only target is

```text
k_i_star = min(floor(4 xi_i), 3),
```

so exact equality at `1/4`, `1/2`, or `3/4` belongs to the more distal class.
The actor-controlled fate readout is the existing four-component persistent TF
vector. For `h=0,1,2,3`,

```text
v_ih = clip(TF_ih, 0, 1)
p_ih = (v_ih + 1e-6) / sum_g(v_ig + 1e-6)
k_i  = argmax_h p_ih                    # lowest index wins an exact tie
r_i  = sum_h h p_ih / 3                 # soft ordinal readout in [0,1].
```

The reference target used by the differentiable reward is a label-smoothed
version of the hard geometric fate. With `epsilon_label=0.04`,

```text
q_ih = 0.97 if h=k_i_star, otherwise 0.01.
```

The four entries are positive and sum to one. The target remains categorical
right up to each exact fractional boundary, while the score is smooth in the
actor-controlled probabilities and avoids infinite log or zero-gradient
artifacts. No spatial transition width is written into the desired answer.

### 3.2 Exact trajectory-level success gates

For a no-event episode, acquisition is assessed at step 96 and persistence on
steps 129--256. At each edge of a discontinuous amplitude event, exactly 16
steps are a permitted transient. During an excursion, every eight-step
checkpoint from `t_on+16` through `t_off` must pass; after the falling edge,
full-gate recovery must occur by `t_off+40` and then hold for 32 consecutive
steps. After a native one-edge field shock, apply the same 16-step allowance
and score until the next shock. For a triangle, discard 16 steps after onset
and after its cusp; for a continuing ramp or sine, discard 16 steps after
onset and score every subsequent nonoverlapping eight-step window. No
post-hoc phase or lag is selected. A `final-window` statistic is the mean over
the final 32 scored steps of the applicable stable interval; an interval with
fewer than 32 scored steps is invalid.

An episode succeeds only when every applicable gate holds:

- **Categorical fidelity:** final-window all-cell accuracy is at least `0.90`,
  balanced accuracy at least `0.92`, macro-F1 at least `0.90`, every class
  recall at least `0.87`, and mean correct-class probability at least `0.86`.
- **Coverage:** each predicted class occupies `0.18--0.32` of living cells;
  its absolute occupancy error relative to the reward-only target is at most
  `0.06`; all four target classes contain at least 16 cells at reset.
- **Order:** after sorting by `(xi, transverse coordinate, slot only as a final
  deterministic tie-break)`, at least `0.995` of differently targeted cell
  pairs are non-inverted in hard fate, Kendall `tau_b(k,xi) >= 0.96`, and no
  proximal class occurs beyond a more distal class within any transverse lane.
- **Boundary location:** for each boundary `b`, each occupied transverse lane
  must contain both sides. Its boundary midpoint is halfway between the
  largest `xi` with `k<b` and smallest `xi` with `k>=b`. The median lane
  midpoint must be within `0.045` of `b/4`; a missing side makes the episode
  invalid rather than assigning a favorable default.
- **Boundary width and roughness:** in every lane, the interval between the
  largest `xi` with `sum_(h>=b) p_ih <= 0.10` and the smallest `xi` with that
  sum at least `0.90` is at most `0.14`; absence of either confidence set
  or a high-confidence endpoint proximal to the low-confidence endpoint
  assigns infinite width and failure. Across lanes, boundary-midpoint SD is
  at most `0.035` and max--min roughness at most `0.09`.
- **Contiguity:** in the tissue proximity graph with minimum-image edge radius
  `1.30`, each fate has one largest connected component containing at least
  `0.95` of that fate, no secondary island contains more than two cells, and
  the whole tissue graph is connected. Graph construction is evaluation-only.
- **Persistence:** after acquisition, hard-fate flips occur on at most `0.01`
  of living cell-steps; no cell outside `0.04` of a reference boundary flips
  more than once in an event-free 64-step window; each boundary drifts by at
  most `0.03`; and every eight-step checkpoint meets categorical, coverage,
  order, and contiguity gates.
- **Amplitude insensitivity:** in common-random-number pairs differing only in
  source amplitude, after the recovery allowance every boundary moves by at
  most `0.04`, the maximum label disagreement outside `0.04` reference bands
  is `0.06`, and the robust Theil--Sen slope of boundary position against
  `log A` has magnitude at most `0.025` per log-amplitude unit.
- **Recovery:** after a trained source-amplitude pulse, full-gate recovery time
  is at most 40 steps, overshoot displacement is at most `0.08`, and recovery
  occurs in at least `85%` of episodes. Held-out single-shock recovery uses a
  48-step limit and at least `70%` success.
- **Assay validity:** positions and alive masks are bitwise unchanged, no
  lifecycle event occurs, TF/field values are finite, `z_max-z_min >= 6.8`,
  tissue--source clearance is at least `1.5`, graph connectivity holds at
  reset, every source-to-Tissue displacement component in the selected
  unwrapped branch has magnitude at most `L/2-0.1`, and every configured
  transform preserves target coverage. These are reset/runtime assertions,
  not rewarded behavior.

Use five equal-width transverse lanes in the coordinate perpendicular to `u`.
A lane with fewer than 12 cells invalidates the assay rather than becoming a
policy failure. Report complete-conjunction success with bootstrap 95%
intervals over at least 100 episodes per named regime. Promotion requires at
least `80%` success in every training-distribution stratum and `65%` in every
main held-out stratum, with lower confidence bounds above `0.70` and `0.50`.
Stress-curve endpoints explicitly designated non-identifiable are reported but
do not inherit the main gate.

### 3.3 Explicit failures

Failure includes uniform fate; a constant or majority class; three rather than
four zones; correct occupancies with labels randomly permuted; reversed order;
scrambled microdomains; alternating stripes; islands; a distal cap detached
from its zone; one missing class; wide TF mixtures; correct final labels after
high-frequency flicker; boundaries that follow instantaneous ligand
isocontours; fixed absolute concentration thresholds; a policy calibrated only
to nominal amplitude; fixed world-x/world-y bands; slot or equal-grid rank
lookup; source-body proximity; and critic-only target leakage.

## 4. Mechanism boundary

The required biological system is one homogeneous, preassembled, stationary
`Tissue` population; one stationary source boundary that emits a single cue
channel `secB`; one generic cell-derived field `secA`; and a reversible
four-component TF fate readout. The source boundary consists of several
identical zero-radius source agents solely to approximate a planar source; it
is one cue and one common hidden amplitude, not a second positional signal.

Tissue cells receive only noisy local scalar samples of `secB` and
`secA`, plus their own persistent TF state through the existing generic-policy
interface. They may produce and release `secA` and update their four TF
components. Nothing else is trainable. A single relay is the minimum generic
communication capacity retained for a discoverable collective normalization
or sharpening strategy; variants may prove it unnecessary.

Morphogen gradients are deliberately omitted. For an exponential field,
`||grad c||/c` can reveal decay length or local distance independently of
amplitude, providing the very shortcut the assay is intended to challenge.
Relay gradients are also omitted from the canonical actor interface: scalar
relay concentration already permits local communication, and signed Cartesian
components would add orientation leakage without being necessary for the first
plausible task. An evaluation-only positive control may expose the morphogen
gradient to quantify how much easier that altered question is.

Disallowed actor inputs are source amplitude or action, source position or
contact, source count, field schedule, event flag, time/phase signal, absolute
or normalized coordinate, tissue centroid or extrema, target fate/zone,
global count or class occupancy, reward components, slot/life/clone ID,
neighbors' TFs except through `secA`, and critic features. No source-drive
field may appear in the tissue observation list even when a controlled source
runner uses one internally.

Movement, velocity observations/actions, surfaces, contact channels,
receptors, morphogen uptake, ligand mechanics, proliferation, death,
differentiation, passive adhesion, and surface mechanics are absent. Fixing
positions prevents migration, sorting, source approach, and density changes
from substituting for fate classification. There is no
`biophysics.constraints` entry with `category: production`, no other
biochemical constraint, and no machinery constraint. Ordinary numeric action
caps are sufficient; a physical production budget is not part of the question.

## 5. Exact environment and scale

| Knob | Canonical baseline |
|---|---|
| Time | `step_duration: 1.0`, `step_unit: hour`; horizon `256` |
| World | 2-D periodic square; size/grid `[24,24]`; `symmetry: all` |
| Field solver | `spectral_wrap`; no configured substeps initially |
| Tissue | capacity `128`; reset count uniform integer `88--104` |
| Tissue placement | equal-spacing box `[8.0,7.0]` to `[16.0,15.0]` |
| Source boundary | 9 untrainable zero-radius cells on equal line `[8.4,4.5]` to `[15.6,4.5]` |
| Tissue physics | `stationary: true`; radius `0.35`; `vmax: 0`; drag `0` |
| Source physics | `stationary: true`; radius `0`; `vmax: 0`; drag `0` |
| Mechanics | `adhesion_pad: 0`, `k_repulsion: 0`, `k_adhesion: 0`; surface mechanics disabled |
| Contact config | both types use radius `0`, neighbor limit `1`; no contact observables |
| Morphogen | diffusion `0.45`, decay `0.045`, zero native reset followed by hidden equilibration, native environment-noise scale `0.08` |
| Relay | diffusion `0.18`, decay `0.050`, zero reset, no environment noise at baseline |
| TF initialization | native orthogonal pre-reset state; task reset writes living Tissue TF to `[0.5]*4` before and after hidden equilibration |
| Tissue biochemistry | secreted `[secA]`; no surfaces/receptors; `tf_dim: 4` |
| TF dynamics | task reset to `0.5`; `tf_update_alpha: 0.12` |
| Numeric rate caps | resolved `policy.params`: production `1.0`, decay `1.0`, secreted release `1.0` |
| Source biochemistry | secreted `[secB]`; no surfaces/receptors; `tf_dim: 4`; `tf_update_alpha: 0`; no observations |
| Static source rates | morphogen production `0.25`, internal decay `0.02`, release `1.0` |
| Lifecycle | every policy and basal birth/death/differentiation path disabled |
| Constraints | `[]`; specifically no production constraint |

Each source agent declares only `secB` as a secreted channel and has
secreted production, decay, and release channel lists all exactly
`[secB]`; every other Source action head is disabled. Source production
is therefore not direct field assignment: BioMARL integrates the internal
secreted pool with first-order decay plus release and deposits the integrated
efflux before field diffusion/decay. Episode-static amplitude variants change
the source production action in immutable configs and must be calibrated from
the resulting field, not assumed equal to concentration. Source and Tissue
both declare `tf_dim: 4` because current runner validation requires a common TF
width across agent types; Source TF is unused, unobserved, and not updated.

The tissue box has area `64`. Nominal disc occupancy is
`N*pi*0.35^2/64 = 0.529--0.625` for `N=88--104`. Native equal-box placement
selects a near-square grid; the smallest anticipated pitch is approximately
`0.73`, above the `0.70` cell diameter. Exact reset analysis must reject any
count/shape row with pitch below `0.72`. Positions are stationary and mechanics
are zero, so this density is sampling geometry rather than a force-bearing
epithelium. A task-owned slot permutation after reset breaks deterministic
equal-grid rank/slot association without altering geometry.

The baseline source gap to the tissue box is `2.5`; the far tissue edge is
`10.5` from the source line and remains on the intended side of the periodic
domain. The morphogen length proxy is `sqrt(0.45/0.045)=3.16`, half-life is
`ln(2)/0.045=15.4` steps, and 95% local decay time is `66.6` steps. A diffusion
time across the eight-unit tissue length is approximately
`8^2/(2*0.45)=71.1` steps. The hidden reset equilibration below removes field
establishment from the actor-visible trajectory. The 256-step horizon then
supports fate acquisition, one amplitude excursion, recovery, and a long
persistence window. The relay length proxy is `sqrt(0.18/0.05)=1.90`,
half-life `13.9`, and 95% washout `59.9` steps: local relative to tissue length
but long enough to couple neighboring rows.

`world.symmetry: all` samples independent reflections of configured axes only.
It does not rotate, translate, permute slots, randomize world size, or vary
source actions. A balanced task-owned multi-config driver supplies continuous
rotations, translations, source/tissue geometry rows, and slot permutations
while preserving one policy, optimizer, normalizer state, and update counter.

### 5.1 Hidden field equilibration is part of reset

Starting every actor rollout from a zero morphogen field would create a
distance-dependent arrival-time cue. A cell could use that transient as an
amplitude-invariant clock even though no such mechanism is intended. The
canonical task therefore requires task-owned `equilibrated_reset_v1`:

1. perform the ordinary native reset for the selected geometry and static
   initial source amplitude;
2. before any hidden step, apply the selected joint rotation/translation and
   source-line reversal, permute every per-agent leaf of the living Tissue rows
   with one common permutation, leave dead rows/freelist unchanged, and rebuild
   the geometry cache;
3. immediately rewrite all living Tissue TF rows to `[0.5]*4`, then advance
   224 hidden environment steps with the baseline Source command active
   (`static_actions` in static rows and a constant externally packed matrix in
   dynamic rows), Tissue actions exactly zero, TF thereby fixed at `[0.5]*4`,
   relay production zero, and no scheduled field shock or dynamic source event;
4. retain the equilibrated morphogen field and source internal secreted pool;
5. clear the relay world field and Tissue internal relay pool to zero, rewrite
   all living Tissue TF rows to `[0.5]*4`, reset `step_idx` and event counters
   to zero, preserve positions/alive/life IDs, advance rather than rewind the
   PRNG state, and rebuild the public step cache; and
6. begin actor observation only after those operations.

Native environment and persistent spatial noise may operate during the hidden
steps, but the analysis must show that the rolling 32-step mean morphogen
profile satisfies
`max_i |mu_i[193:224]-mu_i[161:192]|/max(mu_i[161:192],1e-6) < 0.02`.
If a training row fails, increase the hidden equilibration duration for every
row before freezing the variant table; do not expose the transient. A
noiseless paired probe must additionally have maximum tissue-cell relative
profile drift below `1%` over the last 16 hidden steps. This reset wrapper uses
public functional state replacement plus the resolved adapter's documented
`BioMAREnv.step_core(state, actions_pack, internal_pack=None)` and
`rebuild_step_cache(state)` callables. The mechanics manifest explicitly calls
`step_core` public for externally supplied state and actions. The wrapper does
not import `_step_core_impl`, call `step_core_trusted` after an unrebuilt edit,
or monkeypatch environment internals. It is task-owned and needs no shared
BioMARL edit.

## 6. Exact local agent interface and persistence

One generic policy is shared by every `Tissue` cell. Its explicit actor
observation vector, in fixed order, is exactly:

1. `field:secB:mean`;
2. `field:secA:mean`.

Both nonnegative scalar features receive configured multiplicative sensing
noise (`scale: 0.12` at baseline). BioMARL interprets the configured sensing
scale as twice the Gaussian standard deviation and clips noise-mutated values
nonnegative. The actor also receives its own four-component TF vector through
the generic policy's separate TF input. There is no recurrent neural hidden
state beyond this explicit, inspectable TF memory.

Learned actions are production and release of `secA`, plus the native
`tf_dt[4]` and scalar `tf_sigma` heads activated by `tf_update_alpha: 0.12`.
The Tissue action channel lists are exactly secreted production `[secA]`,
secreted decay `[]`, and secreted release `[secA]`; every surface, receptor,
field-endocytosis, velocity, and lifecycle list/head is empty or disabled.
Runtime clips each TF delta to `[-0.12,0.12]`, TF noise scale to `[0,0.12]`,
adds the resulting noise, and clips each TF component to `[0,1]`. The tissue
cannot produce, release, decay, or take up `secB`; cannot alter a receptor
or surface channel; and has no movement or lifecycle head.

After hidden morphogen equilibration, all living Tissue cells initialize to
`[0.5,0.5,0.5,0.5]` by exact task-owned state replacement. This avoids writing
a fate answer while removing type-wide native reset bias. The ordinary config
uses native `orthogonal_by_type` only before the task wrapper; no actor can
observe it, and the final value is asserted after cache rebuilding. There is no
helper field. A reset test must verify equal TF rows and that the first public
observation occurs only after replacement.

No simpler interface answers the intended question while permitting the main
hypothesis test. Removing TF dynamics makes temporal adaptation and persistence
ill-posed. Removing the only relay assumes communication is irrelevant rather
than testing it. Adding a second cue approaches a related task; adding cue gradients
creates an amplitude-invariant distance shortcut; and adding contact,
movement, or lifecycle confounds decoding with mechanics or population change.

## 7. Training distribution and evaluation holdouts

### 7.1 Robustness that must be learned during training

One Tissue policy, optimizer, observation normalizer, and value-normalizer
state is continued across a preregistered balanced variant table. Continuous
knobs use a maximin Latin-hypercube, discrete schedule/transform classes are
balanced, and amplitude, geometry, count, physics, noise, and schedule are
sampled independently. The immutable table and its sampling order are task
inputs; an easy geometry may not be paired systematically with one amplitude.

- **Geometry and symmetry:** rotate source line and tissue together by an
  angle uniform on `[0,2*pi)`, include both reflection parities, translate the
  joint assay center independently by `[-2,2]` per coordinate without crossing
  a periodic ambiguity, reverse source-line slot order, and freshly permute
  all living Tissue slot rows at reset. Continuous rotations/translations and
  slot permutations are task-owned transforms; native `world.symmetry: all`
  supplies reflections only.
- **Tissue count, size, and density:** sample Tissue count `80--112` and axial
  and transverse spans independently from `7.2--8.8`; retain combinations
  whose realized number density is `0.85--1.15` times the nominal
  `96/64=1.5` cells per unit area. Also require pitch `>=0.72`, source
  clearance `>=1.5`, five valid transverse lanes, graph connectivity, and at
  least 16 cells in every reference fate.
- **Source geometry and static amplitude:** use 7, 9, or 11 source cells across
  line widths `6.4--8.0`, source gaps `2.0--3.0`, and a hidden common production
  multiplier `A0 in [0.55,1.55]`. Every source command is exactly
  `production_j(t)=0.25*A(t)*9/N_source`, so source sampling density does not
  silently change total commanded amplitude. Counts are separate fixed-
  capacity config rows, not a lifecycle change. The realized field, not the
  command, is analyzed, and an assertion rejects any command clipped by the
  resolved production cap `1.0`. Even the largest trained command,
  `0.25*1.55*1.40*9/7=0.698`, remains below it.
- **Morphogen physics:** independently sample diffusion `0.36--0.54`, decay
  `0.036--0.058`, per-step environment-noise scale `0.04--0.14`, persistent
  spatial-noise scale `0.00--0.12` with odd kernel size `3,5,7`, and Tissue
  morphogen-sensing noise `0.06--0.18`.
- **Relay and memory:** independently sample relay diffusion `0.12--0.24`,
  relay decay `0.035--0.070`, relay-sensing noise `0.04--0.14`, and TF update
  alpha `0.08--0.15`. One relay channel and four TF dimensions remain fixed.
- **True source-production schedules:** after hidden equilibration, balance
  episode-static amplitude; one up or down square excursion with onset
  `80--120`, duration `32--64`, and factor `0.65--0.85` or `1.15--1.40`; a
  triangular ramp beginning at step `64--88`, with its peak factor drawn from
  the same up/down ranges and two `24--48`-step legs; and a low-frequency sine
  beginning at step 64 with `A(t)=A0*(1+a*sin(2*pi*t/P+phi))`, fractional
  amplitude `a=0.15--0.30`, period `P=96--160`, and randomized `phi`. Event
  timing and waveform never enter Tissue observations.
- **Native field shocks:** separate rows enable native
  `world.field_perturbation` with morphogen scale `0.70--0.90` and interval
  fixed to one of `{65,90,104}` steps (`interval_steps.min=max` within each
  immutable row). This primitive recurrently multiplies the current field
  downward, after which the unchanged source replenishes it. It is a
  concentration-state shock, not a source-production pulse, and is logged in a
  separate stratum. These intervals place the last shocks at steps `195`,
  `180`, and `208`, respectively; each leaves the required 16-step transient
  exclusion plus a complete 32-step stable window before the 256-step horizon.

Literal dynamic production uses task-owned `controlled_source_rollout_v1`.
Dynamic-source configs keep Source `trainable: false` and provide a valid
task-owned frozen `init_params_path`; this activates BioMARL's existing
`policy_driven_when_untrainable` action path, so supplied Source rows are not
zeroed or replaced by static actions. Dynamic configs leave every Source
`static_actions` map empty. Using `env.type_static["Source"].action_dims` and
the non-private canonical
`biomarl.agents.policies.packer.pack_actions` callable, the runner constructs
a `[N_source, ActDim]` matrix with component keys exactly
`sec_prod=0.25*A(t)*9/N_source`, `sec_decay=0.02`, and `sec_release=1.0` for
each living Source row. It samples the Tissue actor normally, assembles the
supported per-type mapping
`{"Tissue": tissue_pack, "Source": source_pack}`, and passes that mapping
directly to public `env.step_core`. It neither evaluates nor intercepts a
Source policy output and does not monkeypatch a policy, environment method, or
private adapter function. The frozen artifact is only the supported config
declaration that an untrainable type is policy-driven, preventing the public
step path from zeroing externally supplied rows. Source has no optimizer train
state, advantage, reward, or learned parameter update; only Tissue output is
optimized. All source cells receive the same logged amplitude before the
explicit `9/N_source` correction. The environment then applies ordinary
internal-pool and efflux dynamics, so this is true source production rather
than a field overwrite. The source-command trajectory, supplied packed rows,
realized efflux, and field mass are retained separately. Static rows omit
`init_params_path`, use ordinary untrainable Source plus fully specified
`static_actions`, and can run through the stock environment.

Every batch contains all schedule classes rather than delaying fluctuation
robustness to evaluation. Curriculum, if optimization requires one, may stage
noise magnitude over the first 20% of updates but must introduce all geometry,
amplitude, and schedule classes before update 1,000 and preserve their final
sampling weights. No target zones or ligand thresholds are ever staged.

### 7.2 Evaluation-only extrapolations and interventions

Held-out results are stratified; averaging an easy static regime with a failed
dynamic regime is forbidden.

- **Amplitude and scale extrapolation:** source multipliers `0.30,0.40,1.90,
  2.20`; worlds/grids `[22,22]` and `[32,32]`; Tissue axial spans `6.0,10.5,
  12.0`; counts `64,120,128`; and densities `0.65,1.35` times baseline. Report
  a stress curve and mark points where the distal cue falls below numerical or
  empirical observability rather than claiming unbounded robustness. The
  largest amplitude crossed with the trained `1.40` up-factor commands
  `0.25*2.20*1.40*9/7=0.990`, still below the resolved cap. Size rows are
  one-factor-at-a-time unless listed under crossed physics; the 12-unit tissue
  uses the 32-unit world. Every combination must pass the periodic-image
  margin above.
- **Crossed physics:** weak source + long tissue + high noise + short relay;
  strong source + compact dense tissue + slow TF; high diffusion + low decay +
  persistent spatial noise; and low diffusion + high decay + sparse tissue.
  Each marginal lies in or adjacent to training ranges, but these combinations
  do not.
- **Qualitatively new source schedules:** two-state random telegraph processes
  with `12--36`-step and `48--80`-step dwell distributions, exponential and
  asymmetric sawtooth ramps, a chirp whose period falls from 160 to 32 steps,
  a random walk with reflecting amplitude bounds, and high-frequency sines of
  periods `32,48,64`. Unless it is the separate amplitude-stress assay, every
  held-out waveform is bounded by multipliers `[0.30,2.20]`. These test
  filtering bandwidth rather than interpolation among the trained
  square/triangle/slow-sine schedules.
- **Local fate corruption:** at step 144, set all four TF components to `0.5`
  in a compact patch spanning one boundary, or cyclically permute fate TFs in
  one distal patch. Require uncorrupted cells to retain fate and measure local
  repair within 48 steps. This is exact task-owned state intervention, not a
  native mutation schedule.
- **Relay interventions:** clear the relay world/internal fields once, clamp
  relay actions to zero, spatially shuffle relay samples, replay recorded
  relay tensors, and test relay diffusion/decay outside training ranges.
- **Source swap:** at step 128 turn off the original boundary and activate a
  previously silent mirror boundary on the distal side using the same cue
  channel. Task-owned hard-metric analysis recomputes its evaluation-only axis
  from the active boundary and the same surviving cells must reverse the four-
  zone order within 96 steps. Online provider `Q` is ignored after the swap;
  the provider never reads the intervention schedule or changes its source
  type parameter mid-trajectory. The two boundaries are never simultaneously
  active, so this remains a one-cue re-patterning assay rather than a related task.
- **Source removal and replay:** remove production for 32 or 96 steps; report
  short-term pattern memory and eventual confidence decay separately. In a
  matched replay, remove or retain source bodies while injecting the exact same
  recorded morphogen tensor before Tissue observation. Identical actor output
  is required; field replay is explicitly not source production.
- **Serial recovery:** in a 512-step evaluation, apply four alternating
  amplitude excursions separated by 48--72 steps, then one relay clear. Score
  every recovery, cumulative boundary bias, and whether response time worsens.
- **Geometry generalization:** oblique trapezoids, mildly curved source lines,
  jittered stationary tissues, a two-lobed but connected tissue, and placement
  near a periodic seam with exact circular-centroid reconstruction.

Offline field replay is an observation-clamp assay. At replay start, the runner
zeros the Source internal morphogen pool; on every replay step it supplies
Source production and release actions of zero, replaces the public morphogen
field tensor with the next recorded tensor, zeros only the corresponding
efflux bookkeeping leaf, calls public `rebuild_step_cache` and `observe_dict`,
and then advances through public `step_core`. The next recorded tensor replaces
any intervening diffusion/noise before the next actor observation. It is
labeled `offline_field_replay`, never `source_schedule` or source production.
Source swap, local TF corruption, and serial interventions require a task-owned
evaluation runner and are not claimed as native YAML capabilities.

## 8. Exact strategy-neutral reward contract

### 8.1 Differentiable factors

The task-owned provider
`teloscope.positional-domains` exposes reward kind
`teloscope.positional-domains.positional_domains_v1`
for both individual and global scopes. It reads only public positions, alive
masks, TF state, type slices, and periodic world metadata. It never reads the
morphogen or relay value, source command, event schedule, placement-region ID,
slot map, or cached target labels.

Let `p_i`, `q_i`, `r_i`, and `xi_i` be as in section 3. Define target class
mass, exact inverse-frequency cell weight, and local match

```text
N       = sum_i alive_i
pi_h    = sum_i alive_i q_ih / max(N,1)
a_i     = (1/4) sum_h q_ih / max(pi_h,1e-6)
m_i     = exp(-||p_i-q_i||_2^2 / 0.10)
A       = sum_i alive_i a_i m_i / max(N,1).
```

For nonempty valid assays `mean_alive(a)=1`, so `A` is class-balanced and in
`[0,1]`. Define fate discreteness and predicted coverage

```text
b_i       = clip((4 sum_h p_ih^2 - 1)/3, 0, 1)
B         = sum_i alive_i a_i b_i / max(N,1)
pi_hat_h  = sum_i alive_i p_ih / max(N,1)
C         = exp(-sum_h (pi_hat_h-pi_h)^2 / 0.010).
```

For ordered pairs with `xi_i+0.08 < xi_j`, let

```text
I = mean_pairs( relu(r_i-r_j)^2 )
O = exp(-I/0.020).
```

Define `I=0` when no pair is eligible; such a reset is rejected by assay
validation, but this convention keeps tracing and adversarial unit tests
finite.

Uniform readouts receive `O=1`, intentionally; accuracy and binarity reject
them. Order is a conjunctive anti-inversion factor, not a surrogate class
answer.

For Tissue pairwise minimum-image distance `d_ij`, define a fixed local graph
kernel and predicted/reference same-zone affinity

```text
e_ij     = alive_i alive_j 1[i!=j] 1[d_ij<=1.60]
           * exp(-d_ij^2/(2*1.10^2))
s_ij     = sum_h p_ih p_jh
sstar_ij = sum_h q_ih q_jh
D_G      = sum_ij e_ij (s_ij-sstar_ij)^2 / max(sum_ij e_ij,1e-6)
G        = exp(-D_G/0.080).
```

`G` supplies only a local contiguity/boundary-roughness pressure relative to
the geometric phenotype. It does not prescribe relay use or a molecular
neighbor rule. Positions are immutable, so the cutoff's nondifferentiability
cannot be exploited by action.

The global outcome is the weighted geometric conjunction

```text
Q = max(A,1e-6)^0.72
    * max(B,1e-6)^0.10
    * max(C,1e-6)^0.06
    * max(O,1e-6)^0.06
    * max(G,1e-6)^0.06.
```

Exponents sum to one. Accuracy dominates optimization; the four small factors
rule out intermediate, missing, inverted, and islanded solutions without
overwhelming the phenotype signal. No temporal stability term is added to the
snapshot reward: repeated per-step scoring already penalizes wrong flicker,
and the exact persistence gates carry trajectory semantics that a local reward
cannot encode neutrally.

### 8.2 Configured scopes and weights

The two configured term instances are exactly

```text
positional_match:
  kind: teloscope.positional-domains.positional_domains_v1
  scope: individual
  weight: 1.0
  output: alive_i * a_i * m_i

positional_domains:
  kind: teloscope.positional-domains.positional_domains_v1
  scope: global
  weight: 1.0
  output: Q
```

Use two-stream MAPPO with `use_two_stream_rewards: true`, fixed `wG: 0.65`, no
`wG` schedule, no reward burn-in, and no other reward term. There is no reward
for relay secretion, low production, TF delta, source response, particular
thresholds, or a named mechanism. Lifecycle is disabled, so dead-slot credit
is zero and birth/death continuity is intentionally undefined.

The provider uses trace-safe safe denominators and returns zero for an empty
Tissue mask; the configuration validator rejects empty/undercovered assays.
Its parameter object fixes `K=4`, type names, label smoothing, all scales,
kernel radius/length, pair separation, and exponents before JIT tracing.

### 8.3 Numerical adversarial audit

A design-time NumPy reconstruction used a ten-by-ten stationary lattice over
`xi=0,1/9,...,1`, `0.8` physical spacing, and the exact equations above. The
provider/JIT tests must reproduce these values within `2e-4`:

| Readout construction | `A` | `B` | `C` | `O` | `G` | `Q` |
|---|---:|---:|---:|---:|---:|---:|
| exact smoothed oracle `p=q` | 1.000 | 0.922 | 1.000 | 1.000 | 1.000 | 0.992 |
| hard four-zone oracle | 0.988 | 1.000 | 0.998 | 1.000 | 0.966 | 0.989 |
| one cyclic wrong-fate column | 0.889 | 1.000 | 0.986 | 0.451 | 0.203 | 0.795 |
| distal fate missing, merged into fate 2 | 0.737 | 1.000 | `<1e-6` | 1.000 | 0.381 | 0.331 |
| three equal zones using only fates 0--2 | 0.616 | 1.000 | `1e-6` | 1.000 | 0.064 | 0.262 |
| spatially scrambled correct class counts | 0.268 | 1.000 | 0.998 | `<0.001` | `<0.001` | 0.154 |
| constant proximal fate | 0.251 | 1.000 | `<1e-6` | 1.000 | 0.059 | 0.136 |
| broad `0.55` correct / `0.15` other mixture | 0.095 | 0.160 | 0.731 | 1.000 | 0.039 | 0.124 |
| uniform `p_h=0.25` | 0.0010 | 0.000 | 0.398 | 1.000 | 0.0087 | 0.0012 |
| exactly reversed four zones | `<1e-6` | 1.000 | 0.998 | `<1e-6` | 0.966 | `<3e-5` |

A stable-window reward gate of `Q>=0.90` separates both oracle forms from all
listed exploits. Reward is not sufficient for promotion: hard connectedness,
boundary width/roughness, occupancy, persistence, sensitivity, and recovery
gates remain mandatory. Provider calibration must additionally include one-
and two-cell islands, boundary-parallel stripes, alternating microbands,
correct classes with swapped middle zones, duplicated boundaries, a diagonal
rough interface, one overconfident wrong cell, high-frequency temporal
switching, empty/one-cell masks, equal `xi` ties, seam-crossing transforms, and
every source/Tissue dictionary ordering. Any invalid phenotype above `0.85`
requires recalibration before training; scientific gates may not be weakened.

## 9. Analysis, baselines, learnability, and capability audit

### 9.1 Mandatory environment and identifiability analysis

`analysis/analyze_positional_domains_environment.py` must emit machine-readable JSON
and CSV under `analysis/outputs/` covering:

- every count/span/density/rotation/translation row: realized equal-grid pitch,
  circular centroids, `xi` range, transverse lane counts, source clearance,
  graph connectivity, target class mass, maximum unwrapped source-to-cell
  displacement per axis, periodic-image uniqueness, slot permutation balance,
  and exact position/alive invariance;
- morphogen profiles over source count/width/gap, command amplitude, diffusion,
  decay, environment/spatial/sensing noise, and hidden equilibration: per-zone
  dynamic range, monotonicity, transverse coefficient of variation, distal
  numerical floor, SNR, length scale, buildup, half-life, realized efflux,
  transfer lag, and rolling equilibrium drift;
- relay length, washout, saturation, Tissue sampling density, TF traversal and
  noise scale, all numeric caps, exact zero mechanics/motion/lifecycle, and
  explicit absence of production or other biophysical constraints;
- schedule transfer functions for static, square, triangle, sine, and native
  field-shock rows, separating commanded source production, internal source
  pool, efflux, field mass, and Tissue-local concentration;
- mutual-information and classifier probes for instantaneous concentration,
  fixed thresholds, local temporal windows, arrival time, derivatives,
  fold-change, running normalization, full cell-autonomous TF histories,
  population rank/range, relay heuristics, hidden source amplitude, and full
  geometry; and
- exact reward values/gradients for section 8 adversaries, zero-mask safety,
  finite JIT gradients, class weighting, translations/rotations/reflections,
  source-line reversal, slot permutations, and periodic seams.

Retain a variant row only if all four target classes have at least 16 cells;
pitch is at least `0.72`; source clearance is at least `1.5`; the Tissue graph
is connected; far-zone median morphogen exceeds both `1e-4` and ten times the
fp16 subnormal floor after equilibration; no more than `5%` of samples saturate
the observation normalizer; transverse within-zone CV is below `0.20`; and the
hidden equilibrium drift gates in section 5 pass.

The central difficulty calibration is mandatory. Across balanced training
amplitudes, a best cross-validated instantaneous cell-autonomous classifier
must have held-row balanced accuracy in `0.40--0.78`, while an oracle allowed
the contemporaneous population concentration distribution but not positions
must exceed `0.90`, and the geometric oracle must exceed `0.97`. If the local
classifier exceeds `0.78`, widen independent amplitude variation or adjust
source gap/field length; if the population oracle is below `0.90`, improve cue
SNR/range. Hidden-equilibration arrival-time accuracy must be at chance within
`0.05`; otherwise the reset wrapper is invalid.

Static/random policies must have late `Q<0.20`. Both hard and label-smoothed
geometric oracles must exceed `0.93` on every valid reset. Analysis may revise count,
box/source geometry, field physics, equilibration length, noise, relay physics,
TF alpha, horizon, or smoothness constants before the YAML/provider semantic
version is frozen. It may not add a second positional cue, cue gradients,
coordinates, target labels, movement, or a production constraint.

### 9.2 Serious nonlearning and learned baselines

All baselines receive the same local observations and source trajectories
unless explicitly marked invalid/oracle:

- frozen uniform TF, zero TF deltas, random TF/relay actions, constant fate,
  fixed world-axis bands, and slot/equal-grid-rank lookup controls;
- four fixed absolute morphogen thresholds optimized on nominal amplitude, and
  a bank of thresholds fitted across training amplitudes without schedule
  access;
- a cell-autonomous instantaneous multinomial MLP on local morphogen only;
- strong cell-autonomous temporal controllers: exponential moving average plus
  fold-change, derivative/adaptive thresholds, hysteretic Schmitt triggers,
  a finite-state adaptive decoder, and an MLP/GRU with the same four persistent
  TF values and matched parameter budget but relay input/actions removed;
- an adaptive cell-autonomous controller trained on the complete amplitude and
  waveform distribution, not merely hand-tuned at nominal amplitude;
- distributed heuristics using the one relay to broadcast a running high/low
  statistic, normalize local morphogen against relay, and sharpen categorical
  decisions through fate-conditioned relay production;
- a learned one-relay policy with frozen hand-built TF thresholding, and a
  hand-built relay normalization controller with learned TF head, to separate
  communication from decoding;
- invalid information ceilings given hidden source amplitude, global
  concentration ranks, or the active source action; and the full reward-only
  geometry oracle `p=q`.

The fixed-threshold controller is the primary biochemical null. The matched
cell-autonomous GRU/adaptive controller is the decisive collective null. A
collective normalization claim is forbidden merely because a memoryless MLP
fails. If the strong adaptive cell-autonomous controller meets every static,
dynamic, and held-out gate, the result is reported as cell-autonomous robust
thresholding even if the learned policy happens to secrete relay.

### 9.3 Short 32-update learnability gates

The canonical full rollout horizon is 256. For the required diagnostic, use
generic MAPPO with actor `[128,128]`, individual critic `[128,128]`, global
critic `[256,256]`, `gamma: 0.995`, `lambda: 0.95`, learning rate `3e-4`,
entropy coefficient `0.005`, four PPO epochs, target KL `0.02`, gradient clip
`0.5`, fp32, four parallel environments, one seed, and compatible 8,192-agent
minibatches. The 32-update diagnostic may use horizon 128 with events scaled to
onset 48--64 and duration 24--32; it must include static, square-pulse, and
native field-shock rows. Full scientific training restores horizon 256 and the
complete schedule table.

The 32-update gate passes only if config composition, equilibrated reset,
ordinary reset/step, controlled-source step, reward JIT, and one full update are
finite; positions/alive masks remain exact; source command, efflux, and field
mass respond in the documented order; all four TF delta coordinates, TF sigma,
relay production, and relay release heads are exercised without permanent
saturation; every target class and reward factor is nonzero; no NaN/Inf or PPO
warning occurs; and final-eight versus first-eight updates improve mean
late-window `Q` by at least `0.04` or balanced accuracy by at least `0.08`.
Mean class entropy must fall by at least `0.05` without any predicted class
dropping below `0.08` occupancy. These gates establish signal and optimizer
plumbing only, not biological success.

### 9.4 Native versus task-owned capability audit

Current BioMARL directly supports the canonical 2-D periodic grid, equal box
and degenerate-line placement, stationary zero-radius sources, static actions,
secreted internal production/decay/release, spectral diffusion/decay, local
scalar field observations, environment and persistent spatial noise, recurrent
field reductions, one learned relay, persistent TF dynamics, and reward access
to positions/alive/TF/world metadata. The phenotype reward therefore needs no
shared signal or transition change.

Source review establishes these precise semantics:

- static source actions are clipped numeric rates; secreted production fills
  an internal pool, decay plus release remove it, integrated release deposits
  field mass, and the world solver then diffuses/decays the field;
- current `ActionsCfg.clip_rates` is schema-validated but is not read as the
  transition cap; this task therefore uses the resolved GenericPolicy-family
  `production_cap`, `decay_cap`, and `secreted_release_cap` parameters, all
  fixed at `1.0`, and asserts the caps recorded in environment metadata;
- `environment_noise.scale` is twice Gaussian sigma and applies a
  mean-corrected, nonnegative multiplicative draw to each field grid value
  after perturbation on every step;
- `spatial_noise` samples one smoothed multiplicative factor at reset; runtime
  removes it before dynamics and reapplies it afterward rather than compounding
  it blindly;
- native `field_perturbation` fires recurrently at randomized intervals and can
  only multiply configured fields downward; it cannot raise a field, impose a
  finite-duration waveform, or change a source action;
- native TF dynamics add policy `tf_dt`, optional policy-scaled Gaussian
  `tf_sigma`, and clip each component to `[0,1]`; TF is persistent and is passed
  separately to the generic actor; and
- task reward providers can read public positions, alive masks, biochemical
  TF state, fields/field samples when requested, type slices, and periodic
  world metadata. This reward requests no field-value signal.

Task-owned requirements are `equilibrated_reset_v1`, the balanced
rotation/translation/slot-permutation driver, `controlled_source_rollout_v1`,
trajectory metric recording, local TF/relay interventions, and offline field
replay. They use public functional stepping/state replacement and must be
packaged/tested with the capsule. The stock CLI alone cannot supply controlled
dynamic source actions while optimizing only Tissue, but the documented public
`BioMAREnv.step_core` per-type action mapping can: the task runner supplies
both packed arrays and trains only the Tissue actor. Thus this is a task-owned
orchestration requirement, not a shared-framework blocker. No shared BioMARL
edit is proposed. Any later request for a stock-CLI generic dynamic-source or
spatial-state intervention capability must be coordinated with the survey
root before a shared change.

## 10. Validation, causal inference, provenance, and uncertainty

### 10.1 Capsule and formula validation

Downstream implementation must include task metadata and framework lock,
immutable/evidence manifests, source plus packaged Hydra config, namespace
search plugin, task reward provider, equilibrated-reset and controlled-source
runners, a frozen Source policy artifact used only to authorize external
dynamic rows, immutable training table, analysis, tests, smoke, one 32-update
diagnostic, task-evaluator critique, and task-config report. Source and
packaged config composition must be semantically identical for the static
baseline.

Provider/config tests must cover:

- circular-centroid/minimum-image reconstruction, source/Tissue lookup by name,
  `xi` clipping, exact quarter-boundary convention, label-smoothed `q`, TF
  normalization, argmax ties, class weights, every factor/exponent/scale, and
  empty masks;
- the complete numerical table and additional adversaries in section 8,
  analytic reward bounds, safe denominators, JIT value/gradient finiteness, and
  invariance to slot and dictionary ordering;
- reset count/geometry, equal TF initialization, relay clear, source internal
  state preservation, hidden equilibration convergence, PRNG advancement,
  event-counter restart, and no actor-visible pre-equilibration sample;
- source static secretion, exact external action packing, controlled waveform
  timing, bitwise static-versus-constant-controlled equivalence before noise,
  a public-API test that spies only on arguments to `env.step_core` and proves
  the supplied Source matrix is present, realized efflux, field-shock
  recurrence, environment/spatial noise semantics, and ordering of command,
  internal update, deposition, diffusion, shock, noise, observation, TF
  update, and reward;
- stationarity, exact position/alive/life-ID invariance, zero mechanics,
  disabled lifecycle, action authority, absence of surfaces/receptors/contact,
  and absence of any production constraint; and
- actor-observation snapshots proving there is no cue gradient, coordinate,
  source information, schedule/time bit, target, population count, slot ID,
  reward component, or critic feature.

### 10.2 Causal mechanism tests and reporting rule

Scientific evaluation uses matched common random numbers and precomputed event
schedules so variant RNG consumption cannot masquerade as a causal effect.
Run all of the following:

- remove relay input and actions, zero only release, zero only production,
  clamp the relay world field, clear relay once, replay the learned relay field,
  replace it with its spatial mean, and permute relay samples among cells while
  holding morphogen observations fixed;
- train a matched no-relay policy from scratch and cross-load actor parameters
  where shapes permit; acute knockout alone cannot distinguish developmental
  dependence from an implementation distribution shift;
- freeze TF updates, hide TF from the actor after acquisition, reset all TFs or
  one local patch, clamp `tf_sigma=0`, and compare memory/recovery;
- replay identical morphogen tensors with source bodies present, absent, or
  slot-permuted; zero source secretion while replaying fields; and independently
  vary line density at fixed total efflux;
- expose morphogen gradients only in a positive-control policy, then remove
  them. Gradient-enabled success is not evidence for the canonical task but
  quantifies the shortcut deliberately excluded;
- rotate, reflect, translate, and permute matched states/actions; swap source
  line orientation; cross-load independent seeds; and test actor-only
  checkpoints without the centralized critic; and
- compare the learned policy against every fixed-threshold, adaptive temporal,
  matched cell-autonomous, distributed, invalid-information, and geometric
  oracle baseline on identical strata.

Call a passing behavior **collective relay-dependent normalization** only if
both acute removal and independently trained no-relay policies reduce held-out
full-conjunction success by at least 30 percentage points, the matched strong
cell-autonomous adaptive/GRU baseline succeeds in fewer than 20% of held-out
episodes, morphogen observation tensors are identical across causal pairs, and
recorded relay replay rescues at least half of the knockout deficit. A smaller
or schedule-specific effect is reported as mixed. If relay removal changes
little or the cell-autonomous baseline passes, report a cell-autonomous rule.
Correlation between relay action and fate or reward is never causal evidence.

### 10.3 Provenance contract

The capsule declares and locks `artifact-v2`, `experiment-schema-v2`,
`installed-runner-v1`, `isolated-task-workspace-v1`,
`reward-provider-api-v1`, and `variant-workflow-v1`. Provenance records the
exact BioMARL commit/tree digest; task package, provider, reset wrapper, source
runner, frozen Source policy artifact, metric recorder, and replay-driver
digests/semantic versions; source and packaged config digests; immutable
variant-table digest and row order;
schedule class, full command trajectory, native-shock settings, realized
source efflux, random seeds, transform and slot permutation; policy/optimizer/
normalizer continuation identity; analysis output digests; hardware, JAX, and
precision; and the survey README plus this specification.

Immutable scientific inputs belong in `data/manifest.yaml`. Mutable runs,
assessments, plots, and launch evidence belong in `data/evidence.yaml` or
ignored `runs/`. Every report labels episodes as `static_source_action`,
`controlled_source_production`, `native_recurrent_field_shock`, or
`offline_field_replay`; these categories may not be pooled under the word
"amplitude perturbation" without separate strata.

The existing `pyproject.toml` is a correct metadata-only scaffold with explicit
setuptools backend and `packages=[]`; this specification does not change it.
Provider implementation must later switch to explicit `src` package discovery
and register the globally namespaced reward entry point. Implicit package
discovery and task-local monkeypatching of BioMARL internals are forbidden.

### 10.4 Remaining risks and uncertainty

- **Identifiability:** at sufficiently low amplitude or long distance, one cue
  contains no positional information. Stress curves and the empirical
  observability cutoff must replace claims of unlimited amplitude invariance.
- **Cell-autonomous shortcuts:** residual equilibration transients, diffusion
  dynamics, source-line edge effects, field clipping, or TF update timing may
  expose distance without communication. Hidden reset, arrival-time probes,
  transverse variation, and matched recurrent baselines delimit this risk.
- **Geometry leakage:** an equal lattice, finite box, world grid, or fixed line
  could reveal world orientation or rank. Continuous transforms, size/density
  variation, slot permutations, jittered/curved holdouts, and cue-removed tests
  are mandatory.
- **Optimization:** four fates, global normalization, long temporal credit, and
  a single relay may be difficult. Dense individual match credit helps, but
  the global factors and dynamic schedules can still cause early collapse or
  relay saturation.
- **Reward proxy:** the differentiable graph factor is local and cannot prove
  topological connectedness or temporal stability. Hard components,
  lane-resolved interfaces, persistence, and recovery remain authoritative.
- **Source abstraction:** a row of zero-radius emitters approximates one planar
  organizer boundary. It does not model receptor kinetics, tissue uptake,
  ligand transport barriers, or a literal embryonic organizer.
- **Stationary tissue:** the design isolates fate decoding and boundary control
  but cannot reveal contributions from migration, growth, cell sorting, or
  mechanical feedback. Those are follow-up tasks, not omitted baseline knobs.
- **Controlled-runner trust:** true source schedules and state interventions
  depend on task-owned orchestration. Command/efflux/field provenance,
  direct public-step argument tests, static-equivalence tests, and matched
  offline replay are promotion blockers.
- **Global credit:** class balancing and the centralized critic provide global
  training credit unavailable to an individual cell. Actor-only execution and
  causal communication tests are required before making a biological claim.

If the 32-update diagnostic stalls, tune cue SNR/range, hidden equilibration,
individual/global mix, TF alpha, relay range, event dwell time, and reward
smoothness in that order. Do not expose cue gradients, time/source amplitude,
coordinates, target zones, or global counts; add a second opposing cue;
enable movement/lifecycle/ligand mechanics; reward relay use; or introduce a
production constraint merely to improve optimization. Each would alter the
scientific question or collapse the distinction from a related task.

The latest trained finite excursion now ends by step `184`: a square pulse can
use onset `120` and duration `64`, while the longest triangle uses onset `88`
and two 48-step legs. Thus the worst case still contains the declared 40-step
recovery interval through step `224` and a complete 32-step persistence window
through step `256`; the variant-table validator rejects any finite training
schedule whose corresponding arithmetic exceeds the horizon.

## Binding 2026-08-14 interface amendment

This section is binding and supersedes every earlier actor-input, molecule-name, and outer-step statement in this specification.

- Explicit observation features in the `self:*` namespace are absent. This removes entries such as direct self velocity while leaving BioMARL's ordinary TF/receptor biochemical policy inputs unchanged. The rule is about configured observation features, not the native TF/receptor input path.
- Numbered actor-input lists above are reindexed after deleting their `self:*` entries. Historical tokens rendered as `removed_direct_self_*` are audit markers, not executable features. Centralized evaluator-only ledgers remain unchanged.
- Executable molecule identifiers are mechanism-neutral and assigned in stable first-declaration order:
- `secA` — anonymous executable channel; formerly described as relay.
- `secB` — anonymous executable channel; formerly described as morphogen.
  Descriptive words such as relay, guard, marker, identity, or cue may explain a hypothesis in prose, but are not executable ligand identifiers.
- The outer environment/decision step is exactly `1.0 hour`. Faster numerical integration, if required, must occur as explicit internal substeps rather than a faster actor timestep. The earlier profile used `1 minute`. Reinterpreting or rescaling its rates at a one-hour decision interval is a residual calibration uncertainty; a faster outer step is not retained without new stability evidence.

## Binding 2026-08-14 spatial-scale amendment

This section supersedes every earlier world, grid, cell-radius, placement,
movement-distance, diffusion-distance, contact-reach, wound/event-size, and
spatial threshold stated above. It does not change task intent, actor authority,
reward semantics, lifecycle, or the binding interface amendment.

- Geometry class: `component_contact`.
- Reference world: `10 x 10` physical units; field grid: `20 x 20`.
- Reference nonzero trainable cell radius: `0.25`; other nonzero radii retain
  their earlier ratios to that reference. Literal body contact is always
  measured at `d <= r_i+r_j`, independently of `adhesion_pad`.
- Earlier physical lengths are multiplied by `0.55`
  and recentered in the reference world. The executable reference
  `adhesion_pad` is `0`.
- For contact-oriented resets, the literal-contact pitch and component gate
  above replace any earlier independent random-box support that cannot satisfy
  them. Center separation is never below `0.475` for two radius-`0.25` cells,
  limiting reset penetration to 5% of a diameter; exact duplicate placements
  are invalid. The task-owned sampler records the realized minimum separation,
  contact participation, and per-component LCC before an episode is valid.
- Velocities and spatial thresholds scale linearly; diffusion coefficients
  scale by `0.3025`. Decays, one-hour clocks,
  probabilities, dimensionless concentrations, rewards, and action bounds do
  not acquire a length factor. Held-out scale variants apply the same coherent
  transform rather than changing only radius or world size.
- Reset/contact gate: Within every intended tissue/module, at least 90% of cells have a literal body neighbor and its literal-body-contact largest component contains at least 90% of that component; deliberately distinct modules/sources remain separated. Within-component reference pitch is 0.475--0.49, scaled by summed radii for size variants.
- Larger-than-canonical rationale: contacting positional readout tissue and sources. This is the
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
  from `Tissue`. The target voxel length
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
