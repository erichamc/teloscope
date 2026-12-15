# Spot spacing

> **Binding constant-field and persistence correction (2026-08-30).** The
> executable default uses semantic-v3. Its spatial skill is measured relative
> to the best constant realized secA field and includes an ambiguity cost, so a
> diffuse fractional field cannot earn positive pattern reward. An additive
> episode term penalizes changes in high/low labels computed from the observed
> realized secA concentration. There is still one reward term and no shaping
> stage, acquisition gate, curriculum, or production constraint. This amendment
> and task package version 0.9.0 supersede semantic-v2 for new training while
> retaining v2 in the provider for artifact compatibility.

> **Binding stationary dense-reward redesign (2026-08-30).** The executable
> default is a fixed 127-cell close-packed tissue with constant fieldX. ON/OFF
> is defined from realized secA concentration sampled at each living cell. The
> semantic-v2 global objective is a null-normalized additive graph energy for
> approximately one-third ON occupancy, immediate ON–ON exclusion, and OFF-cell
> coverage. It contains no product gate, shaping stage, or temporal reward
> modifier; temporal persistence remains a hard evaluation outcome. This
> historical amendment and task package version 0.8.0 superseded the multiplicative
> concentration reward and all earlier spot-distance and efflux objectives
> below.

> **Binding baseline amendment (2026-08-18).** The executable base task is a
> fixed population of 256 close-packed, immotile-policy cells in a 10 x 10
> wrapped world. Fate on/off is high/low realized secA efflux. There is no
> lifecycle, count sensing, or noise. This amendment and the task-owned config
> supersede incompatible growth, random-placement, TF-fate, noise, and
> single-field clauses below; those remain as historical survey rationale.

## 1. Identity and survey provenance

- **Task ID:** `teloscope.spot_spacing`
- **Canonical capsule:**
  `tasks/spot_spacing`
- **Packaged Hydra choice after implementation:**
  `experiment=teloscope/spot_spacing`
- **Survey challenge:** a uniform field must place a sparse set of specialized
  cells or structures without a template.
- **Required phenotype:** spots have a characteristic spacing, a low collision
  rate, and stable density as the domain grows.

The survey program explicitly waives task-config's per-task confirmation gate.
The assumptions below are selected autonomously for phenotype fidelity,
mechanism-neutral discovery value, biological plausibility, and realistic
learnability.

Organizer election, organizer election and lateral suppression, is the closest
structural prior because it uses one homogeneous stationary population, a
continuous TF fate, and a generic relay. It is not a solution to this task:
Organizer election is given separated reward-defined domains and asks for one organizer
per domain, whereas Spot spacing has no domain partition and must autonomously set
both the number and locations of many spots. a related task is contact-scale
salt-and-pepper alternation; Spot spacing requires a mesoscale wavelength and
growth-coupled insertion. a related task centers on insertion itself; here
spontaneous template-free spacing and stable density before and during growth
are jointly indispensable. No canonical run is evidence that this phenotype
has been learned.

## 2. Biological question and discovery claim

Can equivalent cells, receiving only their own internal state and local
cell-derived signals, spontaneously choose a sparse subset of specialized
states, regulate their separation without target coordinates, and insert new
spots while a tissue expands without erasing the established pattern?

The unresolved collective computation has four parts:

1. amplify actor-hidden microscopic fluctuations from a uniform competent
   state into discrete local foci;
2. suppress collisions over a mesoscale distance while avoiding uncovered
   holes;
3. infer when domain expansion has made the existing pattern too sparse and
   insert foci in the resulting gaps; and
4. preserve established foci and replace a locally erased focus rather than
   repeatedly resetting the whole pattern.

A spot is represented by a reversible continuous intracellular fate
`p_i = TF0_i in [0,1]` in one homogeneous type `A`. The hard scientific label
`p_i >= 0.75` is evaluation-only. The canonical phenotype chooses specialized
**cells**, not multicellular spot structures: a valid spot component contains
one cell, with a narrowly tolerated two-cell component only under lattice
jitter. This is the simplest abstraction that isolates long-range spacing from
assembly mechanics and distinguishes the task from stripe or aggregate
formation. A future multicellular-placode variant would be a different assay.

The discovery claim is functional, not molecular. A passing policy may reveal
local activation with longer-range suppression, relay depletion, adaptive
thresholding, stochastic competition, density-assisted selection, or a
different local controller. Reward never names an activator, inhibitor,
Notch-like edge, chemotactic direction, reaction-diffusion equation, secretion
profile, or molecular pathway. Attractive images alone are not evidence: the
trajectory, scaling, intervention, symmetry, and causal gates below are
claim-bearing.

## 3. Chosen assay and growth semantics

### 3.1 Stationary preassembled tissue

The baseline is a dense stationary monolayer on a 2-D periodic square. Cell
positions are supplied by the assay and remain fixed. This isolates fate
patterning from migration, cohesion, packing, and domain construction. There
is no velocity head, ligand affinity, passive adhesion, surface mechanics, or
mechanical force. Cells are homogeneous in policy, type, state initialization,
and action authority.

At a clean reset every living cell has exactly `TF0=0.05`, all cell-derived
fields and intracellular secreted stores are zero, and no cell is a designated
seed. The actor does not observe position or a growth clock. Stochastic policy
sampling is the primary symmetry-breaking source. A separately logged
low-noise reset class adds task-owned independent `Normal(0,0.01)` TF
perturbations, clipped to `[0,0.10]`; clean equal-state episodes remain the
majority and alone support a claim of election from exact equivalence.

### 3.2 Literal staged domain growth

BioMARL world size, grid shape, and population tensor shapes are static within
one compiled environment. Native same-type division places a daughter one cell
radius from its parent, copies TF and mutation state, splits surface/secreted/
receptor stores, and does not enlarge `world.size`. Thus native proliferation
is local crowding in a fixed torus, not exact expanding-domain growth. Fixed-
size reset generalization is insufficient for the survey contract.

The minimal task-owned `staged_growth_episode_v1` state transformer and
`segmented_mappo_v1` host runner therefore compose sequential native BioMARL
segments into one nonterminal scientific episode. Every segment has the same
type capacity (`256`), actor/critic parameters, value-normalization state,
optimizer state, observation/action dimensions, time step, lattice density,
and field grid spacing. Only the field-array shape and static world metadata
change. At a logged growth boundary the transformer:

1. creates the next periodic environment with larger `world.size` and grid;
2. maps every living old position by isotropic dilation
   `x'_i = s x_i (mod L')`, where `s=L'/L`;
3. copies each old cell's life ID, clone ID, TF, receptor state, secreted store,
   elapsed timers, and policy-mutation state into the corresponding slot;
4. periodically bilinear-interpolates extracellular `secA` as
   `F'(x')=F(x'/s)/s^2`, conserving extracellular amount under the idealized
   instantaneous area expansion rather than clearing or copying it at full
   concentration;
5. activates previously unused slots as naive `A` cells in the largest
   farthest-point gaps until target density is restored, initializing them with
   `TF0=0.05`, zero stores, no mutation, fresh life/clone IDs, and zero timers;
6. rebuilds field samples, gradients, alive metadata, freelists, and all step
   caches before the next observation; and
7. emits an evaluator-only growth-event record that is never an actor input.

Candidate insertion locations come from `max(4096,64*N_new)` keyed uniform
points on the target torus. Sequential farthest-point selection maximizes each
candidate's periodic minimum distance from all old and already selected cell
centers, excludes candidates closer than `1.20`, and breaks ties with an
independent key. Pool exhaustion invalidates and resamples the growth event.
This maximin fill maintains tissue density; it does **not** use TF, relay,
desired spot locations, reward, or current spot geometry and therefore cannot
template the answer. Slot assignment is independently permuted. Every old
position and biochemical state must survive a no-growth `s=1` transition
bitwise; a mass-preserving field transfer at `s=1` must be numerically equal to
the source field within `1e-6`.

The canonical stage ladder is

```text
(L, grid, living A) = (12,16,64) -> (18,24,144) -> (24,32,256).
```

Grid spacing is exactly `0.75` world unit in every stage and living-cell
density is exactly `4/9` per square world unit. Old cells are diluted by each
stretch and naive cells fill the intercalary gaps. The computation being tested
is therefore whether the fate pattern detects and repairs enlarged holes by
spot insertion while retaining established foci.

Growth is part of training, not merely a held-out size test. Section 8 defines
coarse and gradual training schedules; independent fixed-size resets exist only
as calibration controls. Held-out schedules extrapolate rates, stage sizes,
anisotropy, and growth mode.

## 4. Mechanism boundary

### 4.1 Required capabilities

- one homogeneous trainable population `A` under one shared generic policy;
- one persistent reversible TF `TF0` as the spot readout;
- one generic cell-derived secreted relay, locally sensed as concentration and
  two signed gradient components;
- stochastic per-cell policy action sampling and optional bounded TF-update
  noise; and
- the task-owned state-preserving staged-growth builder described above.

One relay is the smallest communication substrate that can support an
intracellular positive feedback plus non-contact spatial suppression or another
closed-loop strategy. A second relay is withheld from the baseline and added
only if pretraining analysis proves one field cannot provide a learnable
spacing range. Relay use is optional in the scientific interpretation and is
established only by causal ablation.

### 4.2 Allowed emergent strategies

Allowed strategies include local self-activation, relay-mediated activation or
suppression, concentration or gradient comparison, delayed commitment,
stochastic winner competition, fate reversal, growth-hole sensing, relay
depletion, and cell-autonomous stochastic spacing if it unexpectedly passes
all spatial and causal null comparisons. No one strategy receives positive
reward.

### 4.3 Disallowed or absent mechanisms

Actors never receive absolute or normalized position, target spots, target
spacing, world area, living count, spot count, global fate mass, domain size,
growth stage/phase, time signal, cell/slot/life/clone ID, parent identity,
insertion flag, reward components, Fourier modes, pair distances, or
evaluation masks. There are no organizer cells, external cues, target fields,
prepatterned TF seeds, multiple policy types, velocity, proliferation/death/
differentiation authority, background turnover, receptors, surface ligands,
contact observations, chemotaxis, passive adhesion, or ligand mechanics.

There is explicitly no biophysical `category: production` constraint. Ordinary
numeric action caps bound relay synthesis/release. No biochemical decay, flux,
endocytosis, or machinery constraint is inferred merely to provide units.

## 5. Exact environment and local agent interface

| Knob | Canonical value |
|---|---|
| Time | `step_duration: 1`, `step_unit: hour`; scientific horizon `256` |
| World | 2-D periodic square; staged `(size,grid)` above; `symmetry: all` |
| Capacity | `A.max_agents: 256`; living counts `64/144/256` |
| Placement | native equal box lattice followed by task-owned torus phase, square `D4` symmetry, bounded jitter, and slot permutation; density `4/9` |
| Cell physics | stationary; radius `0.20`; `vmax: 0`; no force |
| Fields | `secA`: zero init, diffusion `0.32`, decay `0.040`; no other field |
| Solver | `spectral_wrap`; fixed grid spacing `0.75` across stages |
| Biochemistry | surface `[]`, secreted `[secA]`, receptors `[]`, `tf_dim: 1`, `tf_update_alpha: 0.10` |
| Rate caps | `clip_rates: 1.0`; generic policy `rate_cap: 1.0` |
| Lifecycle | all policy and exogenous birth/death/differentiation disabled inside native segments |
| Mechanics | `adhesion_pad: 0`, `k_repulsion: 0`, `k_adhesion: 0`, surface mechanics disabled |
| Constraints | `[]`; no production constraint |

Source review shows that BioMARL's `spectral_wrap` kernel uses the discrete
Laplacian eigenvalue `2-2*cos(2*pi*k/n)` and multiplies it directly by the
configured diffusion coefficient; it does not divide by physical grid spacing
squared. Thus `D=0.32` is in **grid-cell-squared per step**, not world-unit-
squared per step. The discrete relay length is
`sqrt(0.32/0.040)=2.83` grid cells, or `2.12` world units only because every
stage keeps grid spacing exactly `0.75`. Half-life is `17.3` steps and 95%
washout is `74.9` steps. The environment analysis must source-test this
conversion with impulse second moments at all five configured stage grids;
changing grid spacing without rescaling `D` is forbidden. These are only
starting calibration values. The mandatory
impulse and closed-loop sweeps must show local dynamic range over roughly
`1.5--3` units and detectable but nonsaturating influence across the intended
`5--7`-unit spot spacing. If they do not, revise field physics before freezing
the YAML; diffusion arithmetic alone does not establish causal range.

The actor receives its own persistent TF through the standard policy TF input,
plus exactly these actor observations in this order:

1. `field:secA:mean`
2. `grad:secA:x`
3. `grad:secA:y`

The scalar relay observation receives multiplicative sensing-noise scale
`0.10` in the reference config. Signed gradients remain unnoised because the
current multiplicative sensing-noise implementation clips mutated values
nonnegative. The policy acts through relay internal production, relay release,
`tf_dt[0]`, and scalar `tf_sigma`. Environmental relay decay is fixed; cells
cannot directly erase the extracellular field. TF changes are clipped to
`+/-0.10` per step. No action is rewarded in itself.

Current native TF initialization modes do not encode an arbitrary deterministic
constant below one: with one type and one TF, `orthogonal_by_type` gives one,
while proportional initialization divides a sampled source field by that
field's configured maximum. The exact equal reset is therefore an explicit
task-owned post-reset assignment in `periodic_tissue_reset_v1`: after native
reset and before the first observation, set every living `TF0` to `0.05` and
dead lanes to zero, then rebuild the observation cache. This uniform operation
does not inspect position, slot, relay, or a target pattern. Growth-inserted
cells receive the same value through the task-owned growth builder. Tests compare
all live lanes bitwise, verify dead-lane masking, and prove that the first actor
observation is computed only after this assignment.

## 6. Phenotype definitions and exact spatial statistics

All distances within a stage use periodic minimum-image geometry:

```text
Delta(x_i,x_j) = ((x_i-x_j+L/2) mod L) - L/2
r_ij = ||Delta(x_i,x_j)||_2.
```

Only living cells count. Let `p_i=clip(TF0_i,0,1)`. Hard spot cells satisfy
`p_i >= 0.75`. Join hard spot cells at `r_ij <= 2.10`; connected components are
hard spots. Component centroids use circular means independently on each
periodic axis, never naive Euclidean averaging across the seam. Component
radius of gyration and maximum extent also use the minimum-image displacement
from that centroid. Zero spots, one spot, and empty populations have explicit
finite metric values and fail the applicable count, spacing, and coverage
gates.

For stage area `A=L^2`, define target spot intensity and spacing

```text
d_star      = 6.0
lambda_star = 2 / (sqrt(3) d_star^2) = 0.032075 spots / area
K_star(A)   = lambda_star A.
```

The intensity is that of a triangular point pattern at nearest-neighbor
spacing six, but neither triangular order nor lattice phase/orientation is
required. Square, disordered blue-noise, and other isotropic arrangements can
pass if their spacing, collision, coverage, and trajectory metrics pass.

The implementation reports at every frame:

- hard spot count `K`, intensity `K/A`, and high-state mass
  `sum_i p_i / N_alive`;
- number of cells, TF mass, radius of gyration, maximum extent, and graph
  connectivity for each hard component;
- every component-centroid nearest-neighbor distance, its median, 10th/90th
  percentiles, coefficient of variation, and collision fraction below `4.0`;
- probe-to-nearest-centroid distances on a `4*grid` periodic probe lattice,
  including mean, 95th percentile, and maximum hole radius;
- pair-correlation histogram in `0.25`-unit bins with periodic shell-area
  normalization and no self pairs;
- radially binned structure-factor power of the gridded fate field after
  removing its mean, peak wavelength, low-frequency leakage, and twofold
  angular anisotropy; and
- intermediate-fate fraction, background TF quantiles, component turnover,
  lifetimes, lineage/slot persistence, insertion events, erasure recovery, and
  stage-to-stage density/wavelength scaling.

Pair-correlation shells use exact torus annulus area for radii up to `L/2` and
are not interpreted beyond that distance. Structure-factor bins contain the
actual discrete wavevectors of the current rectangular FFT; no empty radial
bin is interpolated into a peak. Slot permutations carry every state and life
record but cannot change any spatial statistic.

## 7. Exact scientific success and failure signatures

A **full stable-stage window** is the final 32 completed native steps of a
stage and may begin no earlier than 24 completed steps after the preceding
growth event. It is required for the initial and final stages and for every
coarse-ladder intermediate stage; all of those dwells are at least 56 steps.
For the initial stage, which has no preceding growth event, use its final 32
pre-growth steps. The final window never crosses the episode terminal.

Gradual-ladder intermediate dwells are deliberately only 32--48 steps, so they
cannot contain both 24 excluded recovery steps and a 32-step stable window.
They are not silently omitted. For each such transient stage define its
**late checkpoint** as the final eight completed native steps immediately
before the next growth event. Let its dwell be `d`, and at each step define

```text
e_K(t) = min(1, abs(K(t)/A - lambda_star)/(0.30*lambda_star))
e_S(t) = min(1, abs(S(t)-K_star)/(0.30*K_star+0.50))
e_C(t) = min(1, collision_fraction_below_4(t)/0.10)
E_grow  = mean over all d steps [0.50*e_K + 0.35*e_S + 0.15*e_C].
```

The transient stage passes only when `E_grow<=0.55`, the mean of the same
integrand over its late checkpoint is at most `0.35`, late-checkpoint intensity
is within `+/-30%`, late high-state mass is in `[0.035,0.110]`, median
nearest-neighbor spacing is in `[4.5,7.5]`, collision fraction is at most
`0.10`, maximum probe hole is at most `6.0`, and no forbidden native event
occurs. The analysis reports the three component AUCs as well as `E_grow`, so a
good endpoint cannot hide catastrophic early collision or density error.

A full-window stage passes only if, in at least 80% of episodes in each
training stratum:

- spot intensity is within `+/-20%` of `lambda_star` and high-state mass is in
  `[0.045,0.095]`;
- every spot contains one or two hard cells, at least 90% contain exactly one,
  no component radius of gyration exceeds `0.90`, and no component maximum
  extent exceeds `1.80`;
- median centroid nearest-neighbor distance is in `[5.0,7.0]`, its coefficient
  of variation is at most `0.30`, and at most 5% of spots collide below `4.0`;
- the 95th percentile probe-to-spot distance is at most `4.2` and maximum hole
  radius is at most `5.0`;
- structure-factor peak wavelength lies in `[5.0,7.2]`; long-wavelength
  leakage `sum_{0<|k|<2*pi/9} P(k) / sum_{|k|>0} P(k)` is at most `0.25`; and
  target-band twofold anisotropy is at most `0.45`;
- at least 90% of high cells have `p_i>=0.85`, at most 10% of all cells lie in
  `0.25<p_i<0.75`, and background-cell 95th percentile is at most `0.25`; and
- no native birth, death, differentiation, movement, or capacity event occurs
  inside the segment.

Template-free construction additionally requires every clean episode to begin
with zero hard spots and pairwise-equal TF within `1e-6`, then first reach the
full-window per-frame gates no later than `min(64,b_1-24)`, where `b_1` is the
first growth boundary, and maintain them for 24 consecutive pre-growth steps.
Thus even a boundary at step 64 leaves a fully observed selection interval;
growth cannot be the event that creates the first pattern. Across at least
200 clean resets, no initial slot may be hard by step 1, the effective number
of step-64 high slots must be at least `0.50*N_alive`, and spot-location
occupancy must translate/rotate with matched transformations rather than
concentrate on a fixed world or grid phase. Here `q_j` is the fraction of
resets in which slot `j` is high at step 64 and
`N_eff=(sum_j q_j)^2/(sum_j q_j^2+1e-8)`.

Across the full stable windows and every gradual late checkpoint, regress
`log(max(K,0.5))` on `log A` using each episode's window-median values. The
slope must be in `[0.85,1.15]`, stage intensity coefficient of variation at
most `0.12`, and median spacing drift at most 15%. `K=0` remains a hard failure;
the `0.5` floor only keeps the diagnostic regression finite. These conditions
prevent a fixed number of organizers from masquerading as density regulation.

At each growth transition, at least 70% of pre-growth spots must retain one of
their original high life IDs at `+16` completed steps. If no subsequent growth
event intervenes through `+48`, at least 60% must still do so at `+48`, and the
new stage must first recover all full-window per-frame gates within 48 steps.
If another event arrives sooner, the event is explicitly right-censored: the
median retention across the eight-step late checkpoint must meet the same 60%
threshold,
the transient-stage gates and continuous `E_grow` apply, and time-to-full-
recovery is recorded as censored rather than falsely passed or failed. The
final transition is never censored and must meet the 48-step recovery gate.

For each event, assess insertion at its first full recovery frame or, for a
censored event, over its late checkpoint. At least 70% of the required increase
`max(0,K_star(new)-K_pre)` must arise as new components whose founding high
life ID was low (`p<0.25`) before the event or was inserted at the event and
whose centroid lies in a scaled pre-growth coverage hole at least `3.0` units
from every predecessor centroid. No more than 25% of pre-growth high cells may
simultaneously fall below `0.50`. This distinguishes insertion from wholesale
erase-and-redraw without pretending that a 32-step dwell contains 48
uninterrupted recovery steps.

During a full stable-stage window, matched component turnover may not exceed
`0.03*K` per step, median spot lifetime must be at least 28 steps, and at least
75% of window-start spots must have a matched descendant at the window end.
After a held-out local fate erasure, a spot must reappear within `2.5` units of
the erased centroid within 48 steps and remain for 24 steps without causing a
new collision or changing global spot count by more than one.

Explicit failure includes no spots, one global organizer, all-high fate,
diffuse intermediate fate, rapidly flickering correct counts, close doublets,
large blobs, rings, stripes, checkerboards at cell scale, spot clusters plus
empty holes, fixed slots or coordinates, field/resource saturation, a fixed
spot count as area grows, whole-pattern replacement at growth, instant high
fate in inserted cells, or a visually regular pattern that fails an ablation,
periodic-seam, scale, or trajectory gate.

## 8. Training distribution and held-out evaluation

The implementation uses one policy/optimizer across all stages and regimes.
Training starts from an exact `1.5`-spaced square torus lattice, applies a
uniform continuous torus phase, one of the eight square `D4` rotations/
reflections, a fresh slot permutation, and independent coordinate jitter in
`[-0.12,0.12]` accepted only when the periodic minimum cell distance is at
least `1.20`. A generic continuous rotation of a finite square lattice is
**not** wrapped onto the torus: that is not a torus isometry and can create seam
collisions and nonuniform gaps. Training further spans the initial counts
induced by the stage ladder, exact-equal versus tiny-noise TF reset, scalar
sensing noise `0.06--0.14`, relay length scale `1.8--2.5` world units, and
growth onset/rate variation. Length variants keep decay `0.040` and grid
spacing `0.75`, and set the framework's grid-unit coefficient exactly as
`D=0.040*(ell_world/0.75)^2`; the held-out lengths `1.3` and `3.2` therefore use
`D=0.12018` and `0.72818`, respectively.

The two training growth families are:

```text
coarse ladder: (12,64) -> (18,144) -> (24,256)
coarse transition tuples: (64,144), (72,168), (80,160), (96,176)

gradual ladder:
  (12,64) -> (15,100) -> (18,144) -> (21,196) -> (24,256)
gradual transition tuples:
  (64,96,128,160), (72,104,144,184), (80,112,144,176),
  (88,120,152,184), (64,112,152,192), (80,120,160,192)
```

Exact tuples, not four independent draws, are sampled at update boundaries
from immutable variants and recorded. Every listed final transition is at or
before step 192, so the 256-step scientific episode always supplies at least
64 final-stage steps. Every dwell is positive and every gradual interstage
dwell lies in `[32,48]`; tests enumerate all ten allowed tuples and reject any
unlisted schedule.

Reset/intervention classes are mutually exclusive: clean exact equivalence has
sampling weight `0.60`; reset-time independent `Normal(0,0.01)` TF noise,
clipped to `[0,0.10]`, has weight `0.20`; one relay attenuation has weight
`0.10`; and one low-state fate challenge has weight `0.10`. The two one-shot
interventions occur immediately after the ordinary reward at completed step
`b_1+15` and before the observation for step `b_1+16`. Relay attenuation
multiplies the complete extracellular relay field by `0.25`. The fate challenge
selects uniformly by keyed random rank among living cells with `p<0.25` and
sets only that cell's `TF0` to `0.90`; if that set is empty, the episode is
invalid rather than choosing a privileged location. Neither intervention is
pinned or repeated. The host runner splits a same-shape collector at this
event, edits state, rebuilds caches, and bootstraps across it with the same
nonterminal ordering as a growth boundary. Actors receive no event bit.

Held-out evaluation reserves the following exact size variants at density
`4/9` and grid spacing `0.75`: `(L,grid,N)=(9,12,36)`, `(15,20,100)`,
`(27,36,324)`, and `(30,40,400)`. Variants above 256 cells use evaluation-only
capacity 512 and the frozen actor; no differently shaped centralized critic,
optimizer, or value normalizer is loaded. Growth trajectories include the
`9->15->21->27` ladder with horizon 320 and boundaries `(64,112,176)` or
`(96,176,256)`, the `15->22.5->30` ladder with horizon 288 and boundaries
`(72,144)` or `(120,224)`, and direct `12->13.5` and `12->21` transitions to
test unseen area-dilation factors `1.125^2` and `1.75^2`. Held-out evaluation
also reserves:

- earlier/faster and later/slower transitions, a 64-step pause, and an exact
  burst-pause-burst `12->15->18->21` schedule at `(64,160,176)` in horizon 256;
- anisotropic stretch `(sx,sy)=(1.5,1.0)` followed by orthogonal stretch,
  boundary-accretion growth, and randomly located local intercalation rather
  than global isotropic dilation;
- crossed fast growth plus long relay range plus high sensing noise, and slow
  growth plus short relay range plus high reset jitter;
- unseen relay length scales `1.3` and `3.2`, cell densities `0.33` and `0.60`,
  random Poisson-disk rather than lattice tissue placement, and a periodic
  rectangle with `(size,grid,N)=((18,24),(24,32),192)`;
- local fate erasure, spot-cell ablation followed by naive-cell replacement,
  relay-field clear, insertion of a patch of naive cells, and serial erasures;
  and
- collision-safe arbitrary-angle state transforms, half-grid translations,
  channel-name exchange, and fresh slot/life-ID permutations with common
  random numbers. An arbitrary rotation is retained only when the post-wrap
  periodic minimum cell distance is at least `1.20` and its nearest-neighbor
  distribution differs from the source by at most `0.05`; rejected draws are
  reported rather than silently repaired.

These are not checkpoint-selection regimes. A task-owned evaluator implements
non-native state transformations, rebuilds caches before observation, and logs
matched no-op controls. Rectangular/anisotropic worlds require minimum-image
geometry per axis. Native global population pulses are never described as a
localized erasure or spatial insertion.

## 9. Reward contract checkpoint

The task-owned reward kind is
`teloscope.spot-spacing.regular_spots_v1`, global scope,
weight `1.0`. It consumes only public positions, living masks, `TF0`, and
periodic world metadata. It receives the current stage area as provider-static
configuration, not as an actor input. No relay or action is positively
rewarded.

### 9.1 Exact smooth phenotype formula

For every living cell let `p_i=clip(TF0_i,0,1)`, `S=sum_i p_i`, and
`K_star=lambda_star*A`. Compute pairwise minimum-image distances `r_ij` and

```text
w_ij = exp[-(r_ij / 3.5)^4] for i != j; w_ii = 0
h_i  = sum_j p_j exp[-(r_ij / 3.5)^4], including j=i

Q_mass = exp[-((S-K_star)/(0.30*K_star+0.50))^2]
U      = sum_i p_i(1-p_i)/(S+1)
Q_bin  = exp[-4.0 U]
E_col  = sum_i sum_j p_i p_j w_ij/(S+1)
Q_sep  = exp[-3.0 E_col]
Q_cov  = mean_{i alive} [1-exp(-h_i/0.25)]
Q      = Q_mass * Q_bin * Q_sep * Q_cov.
```

`Q_mass` targets sparse fate **mass per area**, not a thresholded spot count.
`Q_bin` turns that mass into specialized rather than diffuse cells. `Q_sep`
penalizes close high-state pairs, including cells inside a blob, and `Q_cov`
requires every tissue cell to be within a smooth kernel of some high state.
Their product prevents any term from compensating for a missing phenotype
dimension. All denominators are finite for `S=0`; an empty population returns
zero. The global optimum direction is higher, `Q in [0,1]`, and the provider
applies `stop_gradient` to positions and masks.

The configured reward terms are exactly:

| Instance | Kind and scope | Weight | Parameters |
|---|---|---:|---|
| `regular_spots` | task kind above, global | `1.0` | `type:A`, `tf_index:0`, `target_spacing:6.0`, `mass_relative_width:0.30`, `mass_floor:0.50`, `kernel_radius:3.5`, `binary_scale:4.0`, `collision_scale:3.0`, `coverage_scale:0.25`, `periodic:true` |
| `relay_production_cost` | built-in individual production cost | `0.001` | `types:[A]`; relay is the only enabled production head |

Use two-stream MAPPO with fixed `wG=0.85`, no schedule, no burn-in, and no
other reward. The tiny individual cost is only a resource-saturation
tie-breaker and cannot define the pattern. It is not a production constraint.
The global reward gives equal team credit across insertions: old and newly
inserted live slots receive the same subsequent outcome through the global
advantage, and there is no birth/death credit discontinuity because task-owned
growth boundaries are not lifecycle events.

Reward is intentionally snapshot-local. Persistence, insertion versus reset,
and repair are enforced by mandatory trajectory gates, not by rewarding a
particular previous winner. A later history-dependent reward would require an
episode builder and a new semantic version; it is not part of `v1`.

### 9.2 Numerical adversarial constructions

A pure NumPy reconstruction on the final `24 x 24` torus with a `16 x 16`
stationary cell lattice gives the following exact-formula reference values.
“Ideal 4x4” means 16 binary spots on a square six-unit grid; square order is a
convenient calculation, not the required strategy.

| Construction | `S` | `Q_mass` | `Q_bin` | `E_col` | `Q_sep` | `Q_cov` | `Q` |
|---|---:|---:|---:|---:|---:|---:|---:|
| ideal 4x4 | 16.0 | 0.8455 | 1.0000 | 0.0007 | 0.9980 | 0.9702 | 0.8187 |
| too dense 5x5 | 25.0 | 0.3116 | 1.0000 | 0.2003 | 0.5483 | 0.9944 | 0.1699 |
| too sparse 3x3 | 9.0 | 0.0855 | 1.0000 | 0.0000 | 1.0000 | 0.7484 | 0.0640 |
| diffuse uniform fate at target mass | 18.475 | 1.0000 | 0.0296 | 0.9694 | 0.0546 | 0.9874 | 0.0016 |
| one spot | 1.0 | 0.0002 | 1.0000 | 0.0000 | 1.0000 | 0.0879 | `2e-5` |
| one full high stripe | 16.0 | 0.8455 | 1.0000 | 3.0399 | 0.0001 | 0.3662 | `3e-5` |
| compact 4x4 high blob | 16.0 | 0.8455 | 1.0000 | 7.1136 | near 0 | 0.2658 | near 0 |
| eight close doublets | 16.0 | 0.8455 | 1.0000 | 0.9104 | 0.0651 | 0.7324 | 0.0403 |
| two sparse stripes | 16.0 | 0.8455 | 1.0000 | 1.0975 | 0.0372 | 0.6774 | 0.0213 |
| one 16-cell ring | 16.0 | 0.8455 | 1.0000 | 1.1159 | 0.0352 | 0.6543 | 0.0195 |
| ideal locations at `p=0.6` | 9.6 | 0.1156 | 0.2348 | 0.0004 | 0.9988 | 0.8878 | 0.0241 |
| all cells high | 256 | near 0 | 1.0000 | 14.1048 | near 0 | 1.0000 | near 0 |

The corresponding ideal square arrangements give `Q=0.8704`, `0.8351`, and
`0.8187` for the `(L,N,K)=(12,64,4)`, `(18,144,9)`, and
`(24,256,16)` stages. The provider tests must reproduce all entries within
`2e-3`, keep every listed invalid final-stage construction below `0.20`, and
keep every listed ideal stage above `0.80`.

Additional randomized tests cover zero/one living cells, zero spots, a single
periodic-seam cluster, offset lattices, jittered blue-noise sets, triangular
and square sets, rings of different radius, concentric rings, checkerboards,
clusters plus holes, and mixtures of intermediate fate. Reward must be
translation/reflection/quarter-turn/slot invariant and finite under JIT with
finite gradients at the exact clean reset. Hard metrics still reject a
threshold-grazing state, rapid identity flicker, anisotropic array, or fixed
slot solution even if its snapshot score is high.

## 10. Host-level segmented training protocol

### 10.1 Why ordinary MAPPO is insufficient

Source review of current `biomarl.train.mappo.build_runner` verifies that one
fixed environment is closed over by a JIT-compiled `lax.scan`, field tensors
have static grid-dependent shapes, and the last step of every configured
horizon is marked terminal. Therefore an `EnvState` cannot be swapped from a
`16 x 16` to `24 x 24` field inside that scan, and naively calling independent
stage runners would incorrectly cut return/advantage propagation at growth.

This specification requires a task-owned host-level runner. No shared BioMARL
edit is proposed in this specification wave.

### 10.2 Exact rollout and bootstrapping semantics

`segmented_mappo_v1` collects all stages before one PPO update. For each of
`E=8` scientific episodes, the host groups environments by the current static
stage shape, calls a JIT-compiled **collector-only** segment kernel, performs
the deterministic state transfer on host between kernels, and concatenates
the resulting buffers along scientific time. Training variants use one common
stage schedule per update so all `E` rows share segment lengths; asynchronous
schedule mixing is not allowed inside an update.

Let a schedule have boundaries `b_0=0 < b_1 < ... < b_m=256`. Segment `s`
collects transitions `t in [b_s,b_(s+1))` under the old stage. The transition
at `t=b_(s+1)-1` receives the reward computed from its ordinary post-step **old
stage** state. The growth transform then creates next state `z_{t+1}` in the
new stage, rebuilds its cache, and computes the actor observation plus
individual/global critic values using the same current parameters. That
transferred next-stage value is the bootstrap for the last old-stage
transition.

Growth boundaries have

```text
done_env[t] = false
terminal_i[t] = false for every surviving old life ID
discount[t] = gamma
```

and no synthetic growth reward. The sole terminal is `t=255`, after its
ordinary post-step reward, with bootstrap zero. A failure to transfer a
scientific episode is recorded as a failed rollout, not converted into a
terminal. Inserted cells first become alive in `z_{t+1}` and have no fictitious
action, reward, log probability, or individual advantage at `t`; they enter all
buffers at `t+1`. Old life IDs stay in their slot across stages; inactive slot
lanes remain masked.

After all segments, concatenate per-type arrays to exact shapes

```text
obs/tf/actions/logp/value/alive/life_id: [256,E,256,...]
individual rewards/advantages/returns:   [256,E,256]
global value/reward/advantage/return:    [256,E]
done_env:                                [256,E]
```

and compute individual life-safe and global GAE **once across the complete
256-step buffer**, using the transferred next-stage values at boundaries.
PPO minibatches are drawn only after this concatenated GAE pass. One optimizer
step counter, actor/critic parameter trees, Adam moments, entropy/learning-rate
schedules, and individual/global value-normalization states persist across
every stage and update. Stage switches never reset them. A stage-static critic
population vector retains the same fixed dimensional layout because capacity
and channel dimensions are constant; current living count is allowed only to
the centralized critics, never actors.

Required boundary tests compare a no-growth `s=1` segmented rollout against a
single uninterrupted 256-step collector with common random numbers. States,
rewards, bootstraps, returns, GAE, and one-update gradients must agree within
`1e-5`. Synthetic constant-reward tests analytically verify that return at
`b_s-1` contains rewards after `b_s`, inserted life lanes are masked before
insertion, terminal masks occur only at step 255, reward ordering is old-step
then growth then next-stage value, and a deliberately terminalized boundary
produces a detectably different result.

### 10.3 Training hyperparameters and 32-update gate

Use generic two-stream MAPPO with actor `[64,64]`, individual critic `[64,64]`,
global critic `[128,128]`, `gamma=0.99`, `lambda=0.95`, learning rate `3e-4`,
entropy coefficient `0.005`, four PPO epochs, target KL `0.02`, gradient clip
`0.5`, value coefficient `0.5`, fp32, and a minibatch chosen to divide the
valid masked transition count. Long training may use 2048 updates and 16--32
environments after profiling; that is not part of specification completion.

Before long training, run one seed, eight environments, horizon 256, and 32
updates spanning a balanced cycle of all ten growth tuples and perturbation
classes. Each tuple occurs in at least three updates; two preregistered tuples,
chosen by the run seed before learning, occur four times. This is an early
learnability gate, not scientific success. It passes only if:

- every state transfer, mask, reward, GAE, and optimizer invariant above passes;
- values, gradients, losses, TF, fields, and rewards are finite;
- every relay and TF action head is exercised and fewer than 5% of live
  cell-steps occupy within 1% of a rate/store/TF cap;
- all allowed stages, all ten growth tuples, exact-equal/noisy resets, and each
  perturbation class occur;
- mean `Q` over the final eight updates exceeds the first eight by at least
  `0.03`, mean normalized TF-mass error
  `abs(S-K_star)/(K_star+0.50)` falls by at least `0.05`, and mean collision
  energy `E_col` does not rise; and
- clean reset `Q`, random-policy `Q`, and frozen-policy `Q` remain below `0.20`
  at update zero, so initialization has not supplied the phenotype.

## 11. Analysis and serious baselines

### 11.1 Mandatory environment analysis

`analysis/analyze_spot_spacing_environment.py` must emit versioned JSON/CSV and
plots under `analysis/outputs/` covering:

- every stage and growth tuple: exact counts, density, phase/D4 transform,
  periodic nearest-neighbor distribution, seam gaps, jitter rejection,
  maximin insertion clearance, slot assignment, and capacity headroom;
- native same-type division probes proving daughter displacement, TF/mutation
  inheritance, surface/secreted/receptor splitting, and fixed-world semantics;
- growth-transfer identity, field amount/concentration scaling, bilinear
  interpolation error, life/state persistence, cache rebuilding, and `s=1`
  equivalence;
- spectral impulse and steady-source profiles at every grid, verifying that
  configured `D` is in grid-cell units, effective world-unit range stays fixed
  at `0.75` spacing, and relay remains nonsaturating under action caps;
- reset TF equality/noise, action-scale and sensing-noise distributions, TF
  update speed, field half-life/washout, and explicit absence of production or
  other biophysical constraints;
- exact reward values/gradients for section 9 constructions, target-mass
  sensitivity at all sizes, kernel widths `2.5--4.5`, zero/dead safety,
  periodic/slot invariance, and an independent dense-probe coverage check; and
- random/static/hand-built controller rollouts with all reward components and
  hard metrics, including construction, stable windows, and growth response.

Retain the reference scales only if every reset has periodic minimum cell
distance at least `1.20`, insertion never uses fate/field state and leaves at
least `1.20` clearance, field concentration/amount transfer matches the
declared dilution within 2%, stage impulse range in world units differs by at
most 5%, and a unit source is locally detectable. Define `C_1` as the maximum
steady concentration from one lattice cell producing and releasing at rate one
in an otherwise empty canonical stage; fewer than 10% of field-grid sites in a
policy rollout may exceed `10*C_1`. Valid versus invalid constructions must
retain the section 9 margins. Parameter sweeps may calibrate physical range and
smoothness but may not train on or encode target locations.

### 11.2 Nonlearning and hand-built baselines

Evaluate under identical resets and schedules:

- frozen `TF0=0.05` with zero relay actions;
- iid random actions and a matched temporally correlated random controller;
- all-low, all-high, target-mass diffuse, and independent Bernoulli high fate
  with probability `lambda_star/density_cell`;
- fixed slot, fixed world-coordinate, grid-phase, and stage-specific lookup
  oracles, which may score on one reset but must fail permutations/transforms;
- a hard-core sequential-inhibition controller using local relay, tuned only on
  training regimes;
- a hand-built local-activation/longer-range-suppression controller using the
  same single relay and TF state;
- a cell-autonomous stochastic bistable controller matched for high-fate mass;
- a no-insertion fixed-count controller and a growth-triggered whole-pattern
  reset/redraw controller, both expected to fail trajectory gates; and
- an oracle with global spot centroids/count/area, used only as a feasibility
  ceiling and never described as biological.

The learned policy must exceed the best valid local hand controller on the
worst-stratum joint phenotype and growth-repair success, not merely on average
reward. A simple local algorithm that passes is scientifically informative:
the analysis should simplify it rather than claim neural complexity as a
mechanism.

## 12. Validation, causal tests, and promotion

### 12.1 Capsule and runtime validation

The downstream capsule must add `task.yaml`, framework lock, immutable/evidence
manifests, task-owned source and packaged configs, reward provider, segmented
runner and growth transformer, analysis, tests, reset/step/JIT smoke, 32-update
diagnostic, task-evaluator critique, and task-config report. Source and packaged
configs must compose equivalently. Provider parameters are validated before
JIT, and every reward component is logged unweighted and weighted.

Tests prove actor input order and absence of forbidden data; action heads and
numeric caps; equal/reset and inserted TF; no native lifecycle or movement;
no production constraint; field solver units; placement and growth geometry;
reward arithmetic; periodic minimum-image centroid/component logic; safe
zero/one/many-spot cases; structure-factor bin definitions; stage transfer;
and the exact host-runner boundary protocol. Reward metamorphics cover
translations, D4 symmetries, collision-safe arbitrary rotations, and slot
permutations. Invalid rotations count as rejected assay transforms, not
successful invariance trials.

### 12.2 Causal mechanism tests

Use common random numbers and compare full trajectories while changing one
causal factor at a time:

- remove relay production, release, both scalar and gradient sensing, or all
  relay input/output; clamp extracellular relay to zero;
- set relay diffusion to zero, scan its length, spatially shuffle samples among
  cells, replay a frozen field movie open-loop, and exchange the channel name
  with an equivalent freshly initialized relay;
- clamp TF updates/noise from reset versus only after pattern acquisition;
- remove policy sampling while retaining TF noise, then remove TF noise while
  retaining policy sampling, identifying the source of symmetry breaking;
- freeze all old fates immediately before growth, freeze all new fates after
  insertion, omit naive insertions, or clear versus conservatively transfer the
  relay field;
- perform growth with state copied but life IDs permuted, and separately replay
  actor observations under different critic slot order, detecting slot/critic
  leakage;
- erase one spot's TF without killing it, ablate its cell then insert a naive
  replacement, clear a local relay patch, add naive cells in a large hole, and
  serially repeat these operations; and
- disable growth, replay the same final size as an independent reset, and
  compare coarse, gradual, anisotropic, boundary, and local-intercalation
  growth schedules.

Call communication causal only if a closed-loop relay ablation lowers the
worst-stratum held-out joint-success rate by at least 25 percentage points
without a nonspecific runtime failure, while frozen/open-loop replay cannot
substitute. If the policy passes without relay dependence, report a local
cell-autonomous spacing rule and require it to beat the matched Bernoulli/
bistable baselines. Call growth-coupled insertion only if state-preserving
growth passes the life-ID/insertion gates and the independent-reset control
does not reproduce those trajectory metrics.

### 12.3 Aggregate promotion gates

Evaluate at least 100 deterministic-policy episodes with stochastic biology
per preregistered stratum. Training-like promotion requires at least 80%
episode success in every stage/schedule stratum and a Wilson 95% lower bound of
at least 70%. Every single-factor held-out stratum requires at least 65%; every
crossed or qualitatively new growth stratum requires at least 50%. Local repair
requires 70% success and serial repair 55%. Report the minimum stratum; pooled
means cannot hide failure.

Every successful episode must pass the applicable section 7 full-window or
transient-stage metrics, growth life-ID/insertion metrics, cap-occupancy gate,
and absence of forbidden lifecycle/motion. For ideal pattern controls, mean
`Q>=0.75`; learned episodes need mean `Q>=0.60` in every full stable-stage
window and mean `Q>=0.45` in every gradual late checkpoint, in addition to the
hard gates and `E_grow` AUC. A 32-update improvement, high reward, Fourier peak,
or good rendering alone is never a scientific promotion.

## 13. Capability audit and implementation requirements

### 13.1 Native capabilities verified in source

Current BioMARL natively provides fixed-shape 2-D periodic worlds, wrap-aware
field sampling/deposition, `spectral_wrap` diffusion/decay, local scalar and
gradient observations, secreted production/release stores, persistent TF input
and bounded noisy updates, homogeneous shared policies, static cell positions,
public positions/alive/biochemical reward signals, task reward providers, and
cache rebuilding after external state edits. The reward can therefore be
task-owned and requires no new public signal.

Source review also verifies limits used here: equal box placement constructs a
finite row/column grid but supplies no arbitrary rotation; `world.symmetry`
only reflects axes; positive spawns are uniform over the full world; native
same-type birth is parent-local and copies TF/mutation state while splitting
surface/secreted/receptor state; native field tensors and world metadata remain
fixed within a compiled environment; and current MAPPO closes over one env in a
JIT scan and marks its horizon end terminal.

### 13.2 Task-owned required capabilities

The exact implementation requires these task-owned pieces:

- `periodic_tissue_reset_v1`: phase/D4/jitter/slot transforms, exact uniform
  `TF0=0.05` post-reset assignment, wrap-distance rejection, and no fate
  template;
- `staged_growth_episode_v1`: state-preserving environment-to-environment
  growth transform, toroidal maximin naive insertion, conservative relay
  remap/dilution, and cache/freelist rebuilding;
- `segmented_mappo_v1`: collector-only static-stage kernels, host transition,
  next-stage critic bootstrap, full-horizon GAE, and one shared optimizer;
- `regular_spots_v1`: global smooth reward provider; and
- `spot_trajectory_metrics_v1`: task-owned component matching, structure
  factor, insertion/repair, and held-out state interventions.

This is an honest required capability gap relative to the installed runner,
not a request to edit shared BioMARL. Capsule implementation may use public
state classes/functions and task-local code. If it cannot safely preserve
optimizer/normalizer state or reproduce the nonterminal boundary tests without
copying private trainer internals, implementation must stop and notify the
BioMARL owner before proposing a generic `segmented-rollout-v1` framework
capability. No shared edit is authorized by this specification.

## 14. Exploit audit

- **All-low/one spot:** rejected by mass and coverage plus hard density/holes.
- **All-high/diffuse target mass:** rejected respectively by mass/collision and
  binarity/collision, as quantified in section 9.
- **Clusters, doublets, rings, stripes:** close-pair energy and coverage reject
  the smooth proxies; component extent, structure-factor anisotropy,
  low-frequency leakage, and hole gates reject them scientifically.
- **Cell-scale checkerboard:** can have low collisions but has excessive spot
  mass/density and a wavelength below the hard band.
- **Correct count in one region:** fails probe-hole and low-frequency gates.
- **Correct snapshot with flicker:** fails component lifetime, matching, and
  turnover gates even if per-frame `Q` is high.
- **Fixed slots/grid coordinates:** actors lack IDs/position; phase, D4,
  translation, arbitrary-slot, and collision-safe rotation tests fail lookup.
- **Infer area from inserted count:** actors receive neither count nor insertion
  bit. Local crowding may legitimately reveal growth; the size/order holdouts
  distinguish local regulation from a memorized schedule.
- **Whole-pattern erase/redraw:** fails old high-life-ID persistence,
  simultaneous erasure, and hole-localized insertion gates.
- **New cells instantly high:** new cells begin at `0.05`; early high-state
  traces and distance-to-predecessor insertion gates expose this shortcut.
- **Relay/global clock saturation:** action/store cap occupancy, the declared
  `10*C_1` field-tail gate, schedule holdouts, field clear, open-loop replay,
  and channel exchange reject resource exhaustion or time encoding.
- **Growth transformer templates spots:** transformer source/tests forbid TF,
  relay, reward, or spot-centroid reads in candidate selection; matched
  randomized fates on identical inserted positions test independence.
- **Periodic boundary bias:** every distance/centroid/probe uses minimum-image
  geometry; seam translations, direct seam constructions, and shell-area tests
  are mandatory.
- **Reward grid aliasing:** reward is pairwise in continuous positions, not on
  the field grid; hard coverage uses a fourfold grid and is repeated after a
  half-grid shift and on random probes.
- **Capacity shortcut:** final living count equals capacity by design but
  lifecycle is disabled; reward target scales with physical area, not capacity
  fraction. Held-out lower-density worlds and capacity-512 replicas separate
  these quantities.

## 15. Provenance, assumptions, and remaining uncertainty

The capsule must declare and lock `artifact-v2`, `experiment-schema-v2`,
`installed-runner-v1`, `isolated-task-workspace-v1`,
`reward-provider-api-v1`, and `variant-workflow-v1`, plus task capabilities
named in section 13. Provenance records the BioMARL commit/tree digest, task
package/provider semantic versions and digests, source/packaged config digests,
all stage/schedule tables, growth-transform code and keys, rejected placement
draws, reset/growth intervention log, policy/optimizer/value-normalizer
continuity hashes, reward/spec/survey README digests, seeds, precision,
hardware, and analysis artifacts. Immutable inputs belong in
`data/manifest.yaml`; mutable run/assessment evidence belongs in
`data/evidence.yaml`.

Material assumptions are that specialized spots can be represented by a
reversible continuous fate in single fixed cells; a periodic monolayer is the
cleanest boundary-unbiased assay; one generic relay is enough to expose but not
prescribe nonlocal coordination; state-preserving staged dilation plus naive
cell insertion is an acceptable minimal model of areal tissue growth; and
spacing six at the chosen density leaves enough candidate spots for learnable
global credit. Alternative bounded tissues would require boundary-corrected
Voronoi/coverage statistics and are held out, not mixed into the canonical
claim.

Principal remaining risks and uncertainty are:

- one relay may make simultaneous local activation and longer-range
  suppression difficult, but adding a named two-field activator/inhibitor pair
  would be a consequential mechanism expansion;
- global pairwise/coverage credit over 256 cells may be weak despite smooth
  gradients and the high global weight;
- the stationary cell abstraction excludes spot morphogenesis, migration,
  epithelial mechanics, and proliferation-driven packing;
- global isotropic dilation is a stylized growth model. Boundary and local
  intercalation holdouts delimit how broadly results generalize;
- conservative field dilution may transiently change relay thresholds even for
  a competent controller; clear/copy/dilute controls must separate memory from
  physics;
- square tissue sampling and a spectral grid can seed fourfold anisotropy.
  D4, phase, jitter, Poisson-disk, arbitrary safe rotation, and structure-factor
  tests delimit this artifact;
- target intensity fixes one assay scale, so success demonstrates regulation
  around that ecological/biophysical operating point, not universal scale
  invariance; and
- a hand-coded maximin local controller may solve the task. That would still be
  a useful minimal principle if the learned policy independently converges on
  it and causal analysis supports the same rule.

If learning stalls, first calibrate relay range, TF update scale, reward mass
width/kernel, entropy, global-credit weight, and growth dwell times. Do not add
target coordinates, spot labels, global count/area, a growth bit, positive
secretion reward, multiple preassigned types, chemotaxis, passive ligand
affinity, lifecycle authority, or a production constraint merely to improve
optimization; each would change or compromise the intended experiment.

## Binding 2026-08-14 interface amendment

This section is binding and supersedes every earlier actor-input, molecule-name, and outer-step statement in this specification.

- Explicit observation features in the `self:*` namespace are absent. This removes entries such as direct self velocity while leaving BioMARL's ordinary TF/receptor biochemical policy inputs unchanged. The rule is about configured observation features, not the native TF/receptor input path.
- Numbered actor-input lists above are reindexed after deleting their `self:*` entries. Historical tokens rendered as `removed_direct_self_*` are audit markers, not executable features. Centralized evaluator-only ledgers remain unchanged.
- Executable molecule identifiers are mechanism-neutral and assigned in stable first-declaration order:
- `secA` — anonymous executable channel; formerly described as relay.
  Descriptive words such as relay, guard, marker, identity, or cue may explain a hypothesis in prose, but are not executable ligand identifiers.
- The outer environment/decision step is exactly `1.0 hour`. Faster numerical integration, if required, must occur as explicit internal substeps rather than a faster actor timestep. The earlier profile used `1 minute`. Reinterpreting or rescaling its rates at a one-hour decision interval is a residual calibration uncertainty; a faster outer step is not retained without new stability evidence.

## Binding 2026-08-14 spatial-scale amendment

This section supersedes every earlier world, grid, cell-radius, placement,
movement-distance, diffusion-distance, contact-reach, wound/event-size, and
spatial threshold stated above. It does not change task intent, actor authority,
reward semantics, lifecycle, or the binding interface amendment.

- Geometry class: `contact_tissue`.
- Reference world: `4 x 4` physical units; field grid: `16 x 16`.
- Reference nonzero trainable cell radius: `0.25`; other nonzero radii retain
  their earlier ratios to that reference. Literal body contact is always
  measured at `d <= r_i+r_j`, independently of `adhesion_pad`.
- Earlier physical lengths are multiplied by `0.33333333`
  and recentered in the reference world. The executable reference
  `adhesion_pad` is `0`.
- For contact-oriented resets, the literal-contact pitch and component gate
  above replace any earlier independent random-box support that cannot satisfy
  them. Center separation is never below `0.475` for two radius-`0.25` cells,
  limiting reset penetration to 5% of a diameter; exact duplicate placements
  are invalid. The task-owned sampler records the realized minimum separation,
  contact participation, and per-component LCC before an episode is valid.
- Velocities and spatial thresholds scale linearly; diffusion coefficients
  scale by `0.11111111`. Decays, one-hour clocks,
  probabilities, dimensionless concentrations, rewards, and action bounds do
  not acquire a length factor. Held-out scale variants apply the same coherent
  transform rather than changing only radius or world size.
- Reset/contact gate: At reset, at least 90% of living tissue cells have a literal body neighbor (`d <= r_i+r_j`) and the literal-body-contact largest component contains at least 90% of the intended tissue. The task-owned reset uses a 0.475--0.49 reference nearest-neighbor pitch (scaled by summed radii for size variants), never an independent sparse random box.
- Larger-than-canonical rationale: 8-by-8 periodic patterning tissue. This is the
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
- Binding world/grid: `4 x 4` physical units on
  `48 x 48` cells. Realized voxel length is
  `0.0833333 x 0.0833333`; maximum relative error from the
  target is `0.0000%`.
- The closest integer grid count is binding. Exact source localization takes
  precedence over accelerator-multiple rounding when those differ.
- The pinned BioMARL field Laplacian is written in grid-index units and has no
  explicit `dx^-2`. Each nonzero diffusion coefficient is therefore multiplied
  by the square of the axis refinement factor
  (`3^2`) so normalized physical diffusion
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
