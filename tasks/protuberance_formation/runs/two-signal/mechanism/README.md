# How a single anchored protrusion emerges in the two-field policy

Explore the interactive mechanism guide. Its replay seed selector links the cell-neighborhood and tissue views for movie seed 3 and all 32 held-out seeds (512–543). The learned and symbolic runs are paired by reset seed. A local rescue is also available for the original movie and the 24 eligible held-out learned runs.

This analysis follows the growing A cells and stationary Base cells in the
specified movie.
The [render record](../../../../../paper/supplement_analyses/protuberance_formation/movies/two-signal/best-rollouts/secad-move-train2-replay3.json)
identifies the trained checkpoint (training seed 2, update 1,024, run
7opnc50y). Replay 3 was the highest-scoring of 16 archived stochastic
rollouts. The instrumented native simulation reproduced its mean v4 reward
0.3373021 and its peak supported excess height 6.1614 at hour 217.
Distances below use the 10-by-10 periodic world. Time is in hours.

**Mechanism.** Cells first divide along an anchored sheet. Growing cells
build a short-range secA neighborhood and a much broader secD field.
At a thin edge, attraction toward local secA tends to return a cell to the sheet.
A sufficiently thick cluster reverses the balance and its contacting cells
move outward, away from secD. A steep secD slope can also protect an advancing
cell: a large concentration there can come from tissue behind it. A similar
concentration with little slope indicates exposure from several directions.
The short signal protects cells against death. Its effect on the sender's own
release depends on its spatial gradient. In below-average cells, weakening
only the short gradient changed the mean response to an identical rise in
concentration from increased release to decreased release. A patch keeps growing
when its protected cells divide and recruit neighbors faster than its margins
lose them. Two prominent sites in the movie have different fates as turnover continues.

The [high-extension controller](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/extension_policy.py) reproduces sustained and six-unit growth on 384 fresh starts. The [cellular mechanism and causal tests](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/angular-mechanism.md) explain how short-signal allocation and angle-dependent survival preserve both the outer cell population and its path to the base. See the illustrated guide, paired replays, and the [executable specification](extension-policy.md).

The [earlier relative-contrast policy](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/cell_policy.py) runs both cell types. Its [account of formation, persistence and necessity](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/robust-growth.md) includes fixed-speed, fixed-signal-total and matched-death tests in the learned and symbolic tissues. Play the 64 paired confirmation seeds.

The preceding [absolute-slope policy](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/bud_policy.py) runs on both cell types. Its [mechanism, equations and validation](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/bud-policy.md) explain how short-poor cells use the broad gradient to decide whether to release stored signal, how neighboring senders reinforce local supply, and how differences in delivered support accumulate into changes in survival and attached growth. Paired replays of the preceding policy cover every start in the new confirmation. The 32-seed historical experiments later in this document used the [published first reconstruction](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/policy.py).
It was developed through trajectories, selective changes to signals and
actions, and closed-loop tissue experiments. Its coefficients describe effective responses in this simulated tissue.
The [held-out tests and reproduction instructions](#tests-on-unseen-tissues) are below.

## What stabilizes an extending bud?

The illustrated feedback study connects secretion at a single cell to its neighbor's next reading, protection of cells connecting the stalk, and persistence of an attached bud over 256 hours. It distinguishes the controller's immediate responses from their effects on the population that survives. Native matched-cell tests rule out a short-source equation based on the gradient dot product alone. The earlier symbolic controller gave an incomplete account of the feedback. A [candidate secretion rule](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_source_results.md) failed its held-out intervention test.

The [classical comparison](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_meinhardt.md) shows how intermittent secretion can commit a passive receiver after the noise stops in a locally stable Meinhardt-style strip. Added secretion repression reduced those commitments and suppressed a desired transverse instability at a nearby tip state. The [fate analysis](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_fate.md) and [replacement experiments](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_renewal.md) test separate mechanisms in the moving tissue.

Using the archived interpreter described below, run `python feedback_source_angle.py` and `python feedback_source_angle.py --strength` for the matched-cell comparisons, and `python feedback_source_interaction.py` for the closed-loop test. Repeat the latter with `--log-odds`, `--cross-cohort` and both together for the two response conventions on shared starts, and with `--one-hour` under each convention for matched deposits. Run `python feedback_neck.py reference --conditioned` for the held-out deletion experiments, `python feedback_jitter.py` for finite displacements, and `python feedback_meinhardt.py` for the independent strip comparison. The paired summary and other intervention scripts cover the field-pulse, stochastic-synthesis and whole-episode controls. `python feedback_summary.py` and `python feedback_figure.py` regenerate the summary and the comparison figure from the saved data.

### Neighborhood illustrations, response curves and paired replays

The replay player displays synchronized intact and altered tissues, the status of each cell’s connection to the basal row, supported height over time and a paired cohort estimate. Choose the published symbolic or learned controller for the original movie seed and 32 held-out starts (1968–1999). Choose the earlier candidate secretion rule for both added responses on, either off, both off, or a paired checkpoint on 32 independently reserved starts (2048–2079).

The common-cue and source-exchange experiments test whether these equations explain a tissue’s dependence on secretion. Withholding the broad cue from the secretion response lowered immediate release in both policies, but cost 40.9 percentage points of tall growth in the learned tissue and 0.2 in the symbolic tissue. Transplanting the learned short-signal source into an otherwise symbolic tissue transferred a 15.6-point loss on independent starts. Subsequent amount, allocation and movement experiments explain why the learned tissue lost so much more height. Restoring the ordinary total with altered cellular shares recovered little growth. Changing the movement response reduced the cost of losing the cue. The timing experiment shows the learned cue is needed for reliable attainment and prolonged occupancy at height. The [alternative source](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_source_mixture.py) extends the original synthesis and release law. Its [predeclared tests](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_source_mixture_contract.md) and [results](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_source_mixture_results.md) document which local responses it recovers and where its growing tissue still differs from the checkpoint. The ordinary controller in [policy.py](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/policy.py) is the published reconstruction. The releasable amount is calculated from the intracellular store in every local secretion assay.

In the archived replay environment, run `python illustrated_rollouts.py symbolic` and `python illustrated_rollouts.py reference` for the two original controllers, and `python feedback_source_mixture_tests.py local` and `python feedback_source_mixture_tests.py rollouts` for the new source. The matched-cue scripts `feedback_source_matched_context.py` and `feedback_source_matched_frames.py` reproduce the common-cue comparison. `evidence/illustrated-feedback/source_transplant.py`, `evidence/illustrated-feedback/source_channels.py`, `evidence/illustrated-feedback/source_head_necessity.py`, `feedback_source_phase_context.py` and `feedback_gate_factorial.py` reproduce the whole-source swap, separate store and release swaps, selective cue withdrawal from the fixed learned source, intervention timing and four term combinations. Run `illustrated_growth_figures.py` in the BioMARL plotting interpreter with the archived survey task’s `src` directory on `PYTHONPATH` to regenerate the paired cohort figure and all player statistics. Open the local HTML file with its evidence and illustrations directories alongside it. The [cell steering](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_steer_response.py), [survival](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_survival_response.py), [secretion](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_source_curves.py) and [fixed-strip](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/feedback_meinhardt_neighborhood.py) scripts reproduce the other response measurements. The diagrams and curves link to their vector PDFs in the study.

!Recorded positions in the winning and losing sectors, the predicted motor reversal, and a local death-block experiment

## From cells to fields

Each growing cell reads the two local field levels, $a$ and $d$, and two
gradient vectors, $g_a$ and $g_d$. The actor receives the lengths, dot product
$M=g_a\cdot g_d$, and signed area of the gradients. These quantities suffice
to reconstruct both vectors in the frame of the stronger cue. Cell identity,
height, the location of the eventual bud, and total population are available
to the analyst alone. Tissue memory resides in positions, intracellular
stores, extracellular fields, and division clocks. The symbolic decision is
memoryless.

At reset, 20 growing cells sit in an equally spaced row at $y=9.25$ beside
20 stationary Base cells at $y=9.75$. Cell radius is 0.25. Both fields start
at zero on a periodic 64-by-64 grid. In the native action order, all surface
production and surface decay controls in both types are set to one. The
A–Base anchor pair has affinity 1 and the A–A adhesion pair has affinity
0.01. Stochastic division clocks are initialized by the archived environment.

A cell in contact sends the motor command
$$
v_{\rm cmd}=0.09\,\frac{g_a-g_d}{\max(1.5,\|g_a-g_d\|)} .
$$
Both gradients point inward at many exposed edges. The short-range cue can
therefore pull a cell into nearby tissue, while the broad cue can drive the
same cell outward. A motor command requires a neighbor to become an active
velocity. The recorded velocity is measured before repulsion and adhesion;
these forces and daughter placement also change cell positions. Surface adhesion helps retain growing cells at the stationary base. The pair-specific tests below quantify its contribution.
In four development seeds, forcing the learned cells to use only attraction
to A or only repulsion from D gave mean scores 0.201 and 0.202. Substituting
a capped vector difference (development regularizer 1.0) into the same learned cells gave 0.249. The
uninhibited reference in that compiled comparison gave 0.286.

Cells also modify the cues that the next cells read. Writing
$E=[1+(\max(M,0)/9)^2]^{-1}$, the reduced steady release rates per growing cell
are $q_a=\min(0.5,(0.04+0.30E)12/(8+a))$ and $q_d=0.28+0.30E$. Aligned, steep fields reduce
release, especially of the short-range signal. In the recorded movie,
actual A-cell secA efflux fell from 0.324 per hour where $M<0$ to 0.050
where $M\ge22$. The corresponding secD fluxes were 0.577 and 0.273.
Reversing one sensed gradient at fixed concentrations and lengths, for
secretion and death outputs alone, raised mean learned secA efflux from
0.158 to 0.338 in eight fresh episodes. This is causal evidence for
direction-dependent secretion. The native one-hour death contrast was small
(12 versus 9 events in 480 aligned cell observations). Death's dependence
on relative bearing is less well identified. In eight development snapshots,
making the vectors perpendicular for the fate decision alone raised deaths
from 26 to 104 at hour 96. Making them antiparallel gave 31. An aligned
margin is a recognizable geometry in natural tissues. Relative angle alone
is insufficient to identify the native mortality rule.

For each ligand, the simulator integrates a finite store $s$ and deposits its
released amount after motion. With synthesis $p$, intracellular decay $k$,
and release coefficient $u$,
$$
\dot s=p-(k+u)s,\qquad Q=\int_t^{t+1}us(\tau)\,d\tau .
$$
The growing-cell policy sets $(p,k,u)=(2q_a,0.5,0.5)$ for secA and
$(q_d/0.75,0.25,0.75)$ for secD. Thus $q$ is a steady flux; $Q$ is the
actual one-hour deposit. Base cells supply steady fluxes 0.18 and 0.36
using $(k,u)=(0.5,0.5)$. They contribute chemical background. The
source-specific release blocks distinguish them from the growing tissue.

## From fields to an outward-moving edge

For ligand $j$ let $D_j$ be its diffusivity, $k_j$ its extracellular loss
rate, and $W_i$ the native spatial deposition kernel for cell $i$. A
continuum approximation to the spectral-grid update is
$$
\partial_t c_j=D_j\nabla^2c_j-k_jc_j+
  \sum_i Q_{ij}W_i(x-x_i)/\Delta t .
$$
The screening lengths $\sqrt{D_j/k_j}$ are **0.316** for secA and **3.162**
for secD. The decay times are 5 and 50 hours. Short-range secA reports
the immediate source neighborhood. secD integrates a much wider and longer
history of tissue occupancy.

Approximate a patch locally by a uniform source band of thickness $w$,
density $\rho$, and per-cell output $q_j$. Convolving the one-dimensional
screened diffusion Green function with the band gives the inward gradient
at its outer edge:
$$
G_j(w)=\frac{\rho q_j}{2\sqrt{D_j k_j}}
       [1-\exp(-w/\sqrt{D_j/k_j})] .
$$
Here $D_a k_a=D_d k_d=0.004$. On a thin band $G_j$ grows as
$\rho q_j w/(2D_j)$; secA wins because it diffuses slowly. On a thick band
the gradients saturate in proportion to the fluxes; the larger secD flux
wins. Inserting the rounded development fluxes $(0.18,0.45)$ gives an
outward-motor crossover at **1.60 world units**, about three cell diameters.
This number was computed before the fresh-seed tests. The model predicts
a sign switch in active velocity, rather than a guaranteed future increase
in bud height. Recruitment, mortality and disconnection can reverse growth.

In the recorded winning neighborhood at hour 100, cell 152 and neighbors
214 and 12 had $(|g_a|,|g_d|)$ of (1.13,3.97), (1.54,4.57) and
(1.81,4.96). Their outward motor components were 0.066, 0.087 and 0.072.
At hour 104 cell 152 had zero active velocity while 214 still moved
outward at 0.06. By hour 108 both were moving outward again. The ordinary
basal neighborhood around cell 0 and time-ordered observations from a
typical replay and the failed replay 11 are retained in the
movie evidence. Thin-sheet inward motion and
thick-edge outward motion are population statements. A curved tip on a
thin neck includes many nonparallel gradients and intermittent contacts.
The screening calculation ignores the substrate source and transient buildup.

### When does a bump grow relative to its neighbors?

Let $F(w)=G_d(w)-G_a(w)$ denote outward chemical drive. Each newly added layer at depth $w$ contributes $G'_j(w)=\rho q_j e^{-w/\ell_j}/(2D_j)$. The reversal requires both $q_a/D_a>q_d/D_d$ close to the edge and $q_d/\sqrt{D_d k_d}>q_a/\sqrt{D_a k_a}$ after integration over the depth. The first ratio favors attraction fourfold here. The second favors repulsion 2.5-fold. These ratios apply to the steady-source approximation with the rounded fluxes above.

Absolute outward steering requires $F(w)>0$. The relative drive on a shallow crest of excess thickness $\eta$ is $F'(w)\eta$. With an unsaturated motor, a crest below thickness 0.49 retreats faster than its surroundings. From 0.49 to 1.60 the crest can retreat more slowly while both still steer inward. Beyond 1.60 a crest can steer outward. These are estimates of chemical drive in an ideal band. Contact, saturation, division and changing density affect displacement in the simulated tissue.

A small sinusoidal corrugation of the upper edge tests whether the two ranges also select a spacing. Keep the lower edge fixed. For upper-edge displacement $\eta\cos(kx)$, the first-order source perturbation is a sheet at the old edge. Its field decays away from that edge as $\exp(-\alpha_j |y-w|)$, with $\alpha_j=\sqrt{k^2+\ell_j^{-2}}$. On the exterior, the added sheet increases the inward gradient by $\rho q_j\eta\cos(kx)/(2D_j)$. Evaluating the original gradient at the displaced edge subtracts $G_j(w)\eta\cos(kx)/\ell_j$. The sum is $G'_j(w)\eta\cos(kx)$, independent of $k$. This idealized sharp, steady band permits amplification on an outward-moving front and gives no uniquely fastest wavelength. The full moving tissue has finite cells, transient fields and varying secretion. Its bud spacing would need a separate measurement. [Band calculation and numerical checks at three wavelengths](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/band_stability.py)

### Why are there two buds in the pictured sheet?

Count separate groups of at least three cells more than 1.25 units above the base, each connected to the basal sheet. Movie seed 3 had two groups at hour 64 and three at hour 96. At hour 64 the 32 further seeds (1152–1183) yielded one through five groups, with 1, 11, 11, 8 and 1 runs in those categories. Suppressing all divisions during the first 96 hours reduced mean peak supported excess height from 3.32 to 0.33. In the movie, outside the two previously marked bud sectors, 28 births, 32 deaths, 15 entries and 12 exits took the population from 29 to 28 over hours 32–64. Turnover there offset proliferation despite a small net inflow.

To test local competition, select the first qualifying patch in hours 32–80 and follow its continuation by overlap of living cell identities. In 62 initially unoccupied flanks (1.5–3.5 units from that patch’s original center), a distinct rooted group appeared within 32 hours in 50 flanks under ordinary conditions, 46 after suppressing long-signal release by elevated cells in the focal sector, and 48 after removing the inward active horizontal motion of nearby basal cells. Other movements remained available. Surviving cells entering the focal sector from the surrounding sheet averaged 7.8, 7.7 and 8.9, respectively. Thus the second intervention removed the specified steering component but did not deplete total entries. The tests provide no evidence that either intervention releases a local block on other buds. A group could also move into a flank. These results leave the origin of any preferred spacing open. Per-seed counts and intervention outcomes

## Why the same secD gradient can protect one cell and expose another

The first model treated additional sensed secD as a mortality cue throughout
the tissue. The checkpoint contradicted it. With positions, initial fields
and random draws held fixed across 16 early validation episodes, there were
50 deaths at hour 96. Doubling the secA level for the death decision reduced
that to zero. **Halving secD increased it to 71**; the first controller
predicted a decrease from 35 to 4 in its own tissues. A second perturbation
showed that weakening just the secD gradient could create and prevent
different deaths in the same episode. Across twelve development snapshots,
it caused 66 additional deaths at mean depth 2.8 while rescuing 10 cells at
mean depth 1.4. A signed, spatial explanation is needed.

A one-dimensional source calculation gives the revision a physical
interpretation. Write the steady concentration at a cell as $d=d_L+d_R$,
the contributions from sources to its left and right. Differentiating the
exponential diffusion kernel gives $\ell_d d'=d_R-d_L$. Consequently
$$
d-\ell_d|d'|=2\min(d_L,d_R).
$$
A high concentration with a steep slope can be supplied mainly from one
side. The same concentration with a small slope requires more two-sided
exposure. This identity holds for the infinite, steady, uniform-coefficient
line model. In the transient periodic 2-D tissue we use the residual as a
local proxy. It can be negative, and the model does not interpret it as a
literal negative source density.

In the symbolic controller define $G=\|g_d\|$, $\ell_d=\sqrt{10}$,
and the field-dependent gain
$$
h(d)=\frac{32}{5+d}\frac{d^4}{10^4+d^4}.
$$
The second factor lets the long field build up before strong alignment-dependent
pruning begins. The first converts an absolute secD slope toward a relative
slope at established concentrations. With a saturating ambient contribution,
the loss pressure and hourly death probability are
$$
S=\underbrace{\min(d,32)-\ell_dG}_{\text{broad exposure}}
  +\underbrace{h(d)\,g_a\cdot g_d}_{\text{coincident slopes}},
\qquad
\mu=\operatorname{logistic}\!\left(\frac{S-5-9.5a}{1+0.6a}\right).
$$
All input numbers use the simulator's native concentration and gradient units;
the gains convert them to common pressure units. Extra secA provides local
survival support. The broad field contributes through both the ambient level
and its slope. In the executable approximation, a steep aligned margin both supplies less
short-range support to its neighbors and experiences higher coincidence pressure.

This law makes a falsifiable **within-tissue reversal** prediction. Halving
one sensed vector halves both its length and its dot product, while preserving
the two scalar concentrations and the other vector. Thus
$$
S(g_d/2)-S(g_d)=\tfrac12[\ell_dG-h(d)M].
$$
Cells with $h(d)M<\ell_dG$ lose a protective directional cue and become
more vulnerable. In cells with $h(d)M>\ell_dG$, the same perturbation
relieves coincidence pressure. A uniform dose-response rule cannot give
both signs at the same time. Changing the *scalar* $d$ has a different
effect since it changes $h(d)$ and the ambient term while preserving both
slopes. The cap and gain close the autonomous tissue model. The finite-intervention
model below estimates how far a native cell population actually moves along each response.

Native birth requests are frequent in both regions. The symbolic policy sends
a Bernoulli division request with probability 0.8 per hour. The native
refractory clock, stochastic placement and free-slot limit turn that into
realized divisions. Independent Bernoulli draws implement the death rule.
To link it to patch renewal, consider a material cohort observed for eight
hours. Let $m_i$ be the number of division-eligible hours in that interval
given the current clock. At most one division per founder is possible.
With locally constant hazard and adequate free slots, the forecast is
$$
\widehat N_{t+8}=\sum_{i\in C_t}(1-\mu_i)^8[2-0.2^{m_i}].
$$
This is a forecast of surviving descendants wherever they go. It is distinct
from the number of residents in a fixed sector, which also depends on
immigration and emigration. Field changes, movement, a daughter crossing into
another risk zone and saturation at capacity limit absolute calibration.

## From local turnover to selection between buds

For a fixed sector above the basal layer, membership changes by
$$
\Delta N=B-D+I-O ,
$$
where $B$ and $D$ count newborn and disappearing life IDs in the sector and
$I,O$ count surviving cells crossing its boundary. For competing sectors,
their relative growth rate is the difference of their per-capita balances.
Both chemistry and mechanics enter this equation. Secretion changes
neighbors' survival and steering, successful divisions create additional
sources, and surviving cells must retain a chain of contacts to count as an
anchored protrusion. A long tip alone can be a poor, detached or competing
structure.

In the movie the two sectors had nearly the same number of elevated cells
at hour 64 (five in each). Their histories diverged. Between hours 96 and
128, the sector at $x=1.1$ received a net influx of seven surviving cells
but lost 24 to death. The sector at $x=6.7$ added cells through both
local net reproduction and immigration.

| Sector, hours 96–128 | Start | Births | Deaths | In | Out | End |
|---|---:|---:|---:|---:|---:|---:|
| Rival | 12 | 5 | 24 | 8 | 1 | 0 |
| Winner | 20 | 30 | 25 | 15 | 6 | 34 |
| Rival, its own death blocked | 12 | 15 | 0 | 20 | 17 | 30 |
| Rival, winner's death blocked | 12 | 4 | 25 | 11 | 2 | 0 |

These are fixed periodic sectors of half-width 1.25, with cell centers more
than 1.25 above the base. The two counterfactuals share the movie's exact
cell positions through hour 96. Turning off death in the rival rescued
it locally; after the block ended it again dwindled and was empty by
hour 180. Blocking death in the winner expanded the winner to 52 and left
the rival empty. Globally blocking death filled the 128 slots, yet produced
little excess-shape credit. Shuffling the hourly death decisions among live
growing cells also damaged the tissue (mean final 5.5 cells in four
development episodes). The identity and location of the cells removed
matter to maintaining a renewable, connected bud.

The v4 reward uses a living path within 0.55 of successive cell centers,
cuts at the typical sheet height, then credits attached above-sheet length,
aspect, and the squared share of elevated cells belonging to each bud.
Division is limited to one attempt per eligible hour after a 21-hour
refractory period. The viability contribution saturates at score 0.2 with
24 cells. A broad sheet can therefore look populous and still get almost
no shape credit.

## Tests on unseen tissues

The final policy was frozen before 32 new, paired 256-hour episodes (seeds
512–543). Each system generated its own fields, cells and actions from reset.
All results here concern the checkpoint that produced the movie. Generalization
across independently trained policies is a different experiment. Intervals are
95% percentile bootstraps over episodes. Each spatial rescue is paired to its
own untreated episode. [Frozen design](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/final-confirmation.md) · Seed measurements and uncertainty

| Prediction or measurement | Learned checkpoint | Symbolic policy |
|---|---:|---:|
| Edge motor, thin band (outward positive) | −0.056 | −0.077 |
| Edge motor, intermediate thick band | +0.042 | +0.048 |
| Mean peak supported excess height | 5.70 | 5.04 |
| Episodes reaching height 3 | 30/32 | 32/32 |
| Median largest attached bud share, late in episode | 0.642 | 0.574 |
| Extra rival-sector cells at end of local death block | +17.5 [14.5, 20.4], 24 eligible | +13.2 [11.7, 14.8], 29 eligible |
| Eight-hour descendant change, predicted declining / growing cohorts | −27% / +45% | −31% / +23% |
| Mean final living A cells | 115 | 78 |
| Mean v4 score | 0.285 | 0.239 |

The cohort forecast used only the current local chemistry and the division
clock. On the learned trajectories the predicted declining and growing
cohorts changed by −45% and +41% in the model, and their actual descendants
changed by −27% and +45%. The seed-level observed separation was 72 percentage
points [66, 78]. This connects a cell's current chemical neighborhood to a
future lineage outcome before knowing which patch will win.

Chemical interventions distinguished two roles for secA. Doubling the level
seen **only by the secretion decision** reduced same-hour mean secA release in
each of the 32 learned tissues, from 0.172 to 0.131 across seeds. The
symbolic tissues also fell in all 32, from 0.222 to 0.201. Doubling secA
**only for the fate decision** reduced the native deaths from 104 to 3 and
the symbolic deaths from 65 to zero. In the native system a high local level
therefore protects life while feeding back negatively on short-range output.
This replaces the tempting interpretation that high-output patches simply
amplify their own secA production. Learned release · Symbolic release

**A quantitative model of the checkpoint under field perturbations.** The
broad-field level and its direction carry different information. Use the two
geometry classes defined above on each *untreated* cell. For challenge $u$,
let $p_{ku}$ be the probability of a one-hour death in class $k$. The expected
number of deaths at hour 96 is $N_1 p_{1u}+N_2 p_{2u}$. Estimate these rates
once on seeds 256–287. On the final 32 seeds the only inputs to this forecast
are the pre-challenge class counts, 1,942 slope-protected and 1,136
coincidence-dominated cells. Each entry below is expected / observed deaths.

| Decision perturbation | Slope-protected geometry | Coincidence-dominated geometry | Whole tissue |
|---|---:|---:|---:|
| Untouched | 30 / 28 | 92 / 76 | 123 / 104 |
| Double secA level | 0 / 1 | 0 / 2 | 0 / 3 |
| Halve secD level | 1 / 3 | 151 / 132 | 152 / 135 |
| Halve secD gradient | 250 / 266 | 86 / 80 | 336 / 346 |

Thus the same reduction in broad-field concentration protected the first
group and harmed the second. Reducing the broad slope instead caused 238 additional deaths in the first
group, with little detectable change in the second. The classifier predicts *where* a gradient perturbation
is consequential. A protective sign in the second group for that gradient
intervention was not established. This two-class model applies to the tested
one-hour challenges at hour 96. The continuous death law used for autonomous
growth captures local secA protection and spatial lineage renewal, but it
underestimates sensitivity to the broad slope and misses the reversed scalar
response of the second group. The conditional risks give a quantitative
description for those interventions without asserting a unique microscopic
fate law. [Executable field-response model](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/field_response.py) · Held-out forecasts

Whole-episode ablations close the causal chain. Blocking growing-cell secA
release left means of 4.1 and 1.5 living A cells in the checkpoint and
symbolic system. Blocking growing-cell secD release filled both to 128, with
peak excess heights of only 0.85 and 0.70. Disabling active movement limited
mean peaks to 1.26 and 1.16. Disabling death filled both tissues and left
scores near the 0.20 viability plateau. Growth, directed motion and selective
removal all contribute distinct parts of the attached-bud phenotype.

The final revision added short-range production feedback and rebalanced the
short-range survival coefficient after that change. The earlier revision's
median late bud share was 0.422 on its own held-out seeds. The final model
passes the prespecified majority-share check on fresh seeds. It still
underestimates mature population size and its mean reward gap of 0.0458
slightly exceeds the prespecified tolerance of 0.0441. The reliable claims
are the steering transition, secA feedback and support, geometry-dependent
fate response, and local turnover that selects a persistent bud. The exact
winner's location and the checkpoint's internal implementation remain open.
[Earlier design](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/confirmation.md) · [Intermediate revision](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/refinement.md)

## Why extension points away from the base, and what sets width

A cell's steering rule is rotation-equivariant. The preferred direction comes from the spatial distribution of sources. On an ideal straight sheet the tangential contributions to each field gradient from symmetrically placed neighbors cancel. At an exposed edge, sources are concentrated on the tissue side. A thick patch therefore can support a broad-cue-driven motor component normal to the sheet. Unequal neighboring patches, tip curvature, motility and mechanics can bend an individual bud. The flat-band calculation establishes a crossover in normal steering, not a rigid growth axis.

For an outward unit normal **n**, define the projected cues
$A_n=\mathbf n\cdot\nabla a$ and $D_n=-\mathbf n\cdot\nabla d$.
The sign of the symbolic command is the sign of $A_n+D_n$, provided a neighbor enables movement. For the tip take **n** away from the base. For each flank take it horizontally away from the stalk center. Opposite sides have opposite normals. In the same established learned buds the mean projected cues were −1.82 and +3.22 at the tip, and −3.68 and +2.47 on the sides. The learned motor averaged +0.022 units/h at the tip and −0.040 at the sides. The corresponding symbolic velocities were +0.047 and −0.027. These measurements describe regional means. The motion of every cell need not have that sign.

### What holds the base and lets a trailing cell follow?

The saved configuration uses complementary surface anchors between growing cells and the stationary base (affinity 1) and a shared adhesion molecule between growing cells (affinity 0.01). Nonspecific adhesion is zero. With cell diameter 0.50, surface vectors $s_i,s_j$, pair affinity matrix $K$ and center distance $r$, the attractive pair contribution for $0.50\le r<0.55$ is $\min(1,s_i^T K s_j)(1-r/0.55)$ toward the other cell. Affinity alone does not set the force ratio. At $r<0.50$ the simulator instead applies overlap repulsion of magnitude $0.3(0.50-r)$ and subtracts the part of active motion aimed farther into that neighbor. Self-propulsion requires at least one live neighbor at $r\le0.50$. Surface adhesion can therefore pull slightly separated cells together even when they have lost the contact that enables self-propulsion.

In 32 paired runs, removing only the basal affinity from reset reduced the mean number of growing cells within adhesion range of the base from 29.29 to 28.05 at hours 80–95 (paired difference −1.24 cells, seed-bootstrap 95% interval −1.80 to −0.70). To test established buds, intervene for 32 hours in the 25 runs with an attached branch at least 3 units high at hour 128. Mean height of the most populated attached branch at hours 152–159 was 6.19 with both affinities, 6.25 without basal adhesion and 6.23 without growing-cell adhesion. The paired height-change intervals were [−0.03, +0.16] and [−0.04, +0.12] units respectively. Basal adhesion contributes to attachment. Either bond could be removed individually without a detectable loss of attached height over this window. This endpoint allows the identity of the most populated branch to change. Pair-specific adhesion tests

To distinguish steering from displacement, fork one step from the same native state and remove the short-signal gradient only from the movement decision, preserving the other actions, world-frame directions, physical rules and random draws. For each outward-steering tip cell measure the movement of a trailing cell toward the leader’s **starting position**. Use surviving nondividing followers with an active motor in hours 128–159. In 28 of 32 independent seeds (1184–1215) at least one pair qualified. The table conditions on the attractant rising toward the leader.

| Position of follower relative to leader | Paired observations | Active motor, native / altered | Actual displacement, native / altered |
|---|---:|---:|---:|
| Cell surfaces overlap | 1,030 | 0.075 / 0.014 | −0.024 / −0.022 |
| A gap of up to half a cell diameter | 1,238 | 0.078 / 0.015 | +0.037 / −0.0004 |

Values are mean projections in world units over one hour. The seed-bootstrap 95% interval for the native gain in displacement across a gap was +0.034 to +0.041. At overlapping surfaces, resistance to further compression largely removes the forward command. Across a gap, the cue helps a follower still touching other tissue advance into the space that has opened. When the short cue points away across the gap, it reduces forward displacement (0.030 native versus 0.043 after removal). The assay measures the response to the local field, whose sources can include several neighbors. It does not measure the change in distance to a simultaneously moving leader. Matched motor and physical displacements · [One-hour replay and pair selection](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/tip_following.py)

### A phase-dependent test of extension

We projected the sampled active motor onto the physical sheet axes, suppressing one component at a time while leaving contact forces, adhesion, birth, death and extracellular chemistry active. The disabled component stayed below $10^{-5}$ units/h. Baseline and treatment had identical pre-intervention cell positions. Early tests used all 32 previously unused seeds 768–799. Blocking movement normal to the base over hours 48–96 reduced mean supported excess height across hours 80–96 from 2.54 to 1.34. Blocking lateral movement gave 1.74. Symbolic heights were 2.60, 1.66 and 1.97, respectively.

To test established buds at hour 128, select the most populated elevated sector, choose the rooted elevated component with the greatest overlap there, and require it to reach 3 units above the base. This admitted 27 of 32 learned and 31 of 32 symbolic episodes. Track its continuation by the largest overlap of living IDs at each following hour. Lost branches contribute zero. Early height above the median sheet and the tracked branch's later absolute height above the base are separate observables. Late measurements average hours 153–160 during a 32-hour intervention.

| Established learned bud | Stalk width | Tip height above base |
|---|---:|---:|
| Ordinary | 1.35 | 6.10 |
| No lateral motor | 1.24 | 4.97 |
| No motor normal to base | 1.48 | 5.93 |
| No division | 0.56 | 3.62 |
| Protect center cells from death | 1.40 | 6.15 |
| Protect side cells from death | 2.29 | 6.20 |

This stage distinction matters. Tip cells can move upward, but ongoing division and lateral movement are important for maintaining late attached length. Removing the lateral motor did not simply let the existing bud fan out. It reduced later attached height by 1.13 units (paired 95% interval 0.77–1.49) and slightly reduced width. The experiment measures the whole tissue consequence of removing that component; it does not uniquely partition this effect into recruitment and preservation of contacts.

### A balance law for stalk width

For the geometric measurement, divide the stalk 1.5–3 units above the base into three horizontal half-unit slices. Its width is the mean of the occupied center spans plus one cell diameter. Empty slices contribute zero. For an independent cell-by-cell accounting, pool those slices and follow the transverse variance $V=\langle(x-\bar x)^2\rangle$ about the current centroid. For a fixed group its rate is $2\langle(x-\bar x)v_x\rangle$. With cell turnover, writing $b(x)$ and (mu(x)) for local birth and death rates, the continuum balance becomes

$$
\dot V=2\langle(x-\bar x)v_x\rangle+
\langle[(x-\bar x)^2-V](b-\mu)\rangle+J .
$$

Here $J$ accounts for immigration, emigration and changes in component membership. Peripheral deaths remove a larger-than-average squared distance and narrow the stalk. Inward steering contributes negatively, but divisions, mechanical displacement and cells entering the stalk can widen it. The hourly implementation tracks birth, death, entry, exit and survivor displacement by life ID, with the exact change of centroid subtracted. It verifies the variance identity on every pair of usable frames. Across learned runs the mean variance contribution from death was −0.0095 (95% interval −0.0115 to −0.0070) world units squared per hour. Entry contributed +0.0204. The first-order contribution of the active lateral motor among survivors was −0.0241; it is part of survivor displacement, not an additional count. Total mean variance change was −0.0027. Width is sustained by opposing processes. These data do not identify an invariant target diameter.

The location of cell death is causal. Define shoulders by horizontal distance 0.55–1.75 from the preselected sector center and the core by distance below 0.55, all above height 1.25. Preventing shoulder deaths increased learned width by 0.94 (0.75–1.12) with a height change of +0.10 (−0.03 to +0.26). Protecting the core increased width by only 0.04 (−0.05 to +0.13). The same treatments gave +0.42 (+0.15 to +0.69) and +0.04 (−0.15 to +0.23) in symbolic buds. Native control and shoulder-protection arms had 99.5% and 99.8% slice occupancy. Uniform death suppression also changes survival away from the measured branch and competition for the shared 128-cell capacity. The two regional treatments protect unequal numbers of cells.

Finally we tested the chemical link on a further 32 seeds (832–863), with 27 eligible learned and 30 eligible symbolic buds. Doubling only the **secA level read for the death decision on the shoulders** widened learned stalks by 0.54 (0.35–0.74) while changing height by +0.08 (−0.08 to +0.24). The same sensory change in the core shifted learned width by +0.03 (−0.08 to +0.12). Symbolic shoulder stimulation widened stalks by 0.52 (0.02–0.89), with a larger height response of +0.70 (0.38–1.04). This directly connects the local survival cue to branch shape while keeping the other decisions' sensed inputs intact at the time of each intervention. Intervals bootstrap whole, paired episodes. The conclusions apply to this checkpoint and these stage-specific perturbations.

Shape results and paired intervals · Movie width interventions · Matched cell and daughter positions


## How signals change division and death as the sheet grows

Every growing cell makes two decisions each hour. Doubling the short-signal
reading slightly **reduces the chances of requesting division** in the learned
policy and strongly **reduces death** once the tissue has grown. The slope of
the long signal also matters. At hours 88–111, halving that slope at fixed
concentration lowered division requests from 80.7 to 76.2 and raised deaths
from 3.39 to 9.36 per 100 live cell-hours. Doubling only the long-signal
concentration instead gave 79.1 requests and 15.10 deaths. These are
matched-state tests with the original cell, other inputs and random draws
held fixed. The guide exposes all six sensory comparisons and their four
time windows. The cells receive no phase label.

| Native learned tissue (32 seeds) | Division requests | Daughters | Deaths | Mean secD level |
|---|---:|---:|---:|---:|
| Starting sheet, 0–31 h | 85.9 | 3.31 | 0.11 | 6.45 |
| Initial outgrowth, 48–71 h | 83.2 | 3.25 | 1.94 | 20.07 |
| Extension, 88–111 h | 80.7 | 3.16 | 3.39 | 27.95 |
| Later tissue, 144–175 h | 78.7 | 2.89 | 2.80 | 31.22 |

The first three measures are events per 100 living growing-cell hours, pooled
over seeds 1024–1055. The elapsed windows include all runs, including times
without an attached bud. Separately, on the largest attached branch reaching
3.5 units in the late window (26 seeds), we observed 2.71 daughters and 3.36
deaths at tips versus 2.99 daughters and 5.84 deaths at stalk edges per 100
cell-hours. Tips are the upper half unit. Stalk edges are the two outer cells
in each of three half-unit slices between 1.5 and 3 units above the base.

For a fixed hour write $Q_i$ for the sampled division request, $D_i$ for
death, $E_i$ for completion of the 21-hour recovery period and $N$ for the
number alive before the hour. Summing over those initially alive gives

$$
R=\sum_i E_i Q_i(1-D_i),\qquad D=\sum_i D_i,\qquad
B=\min(R,128-N+D),\qquad \Delta N=B-D.
$$

This [executable count](../../../../../paper/supplement_analyses/protuberance_formation/mechanism/secad-move-train2/phase_fates.py) recovers every hour's observed births
on the movie and all 32 held-out runs. All ready, surviving requests yielded
a daughter in the starting window. In the late window 61% of such requests
went unfilled. When places are abundant, an extra survivor can become a
parent. At capacity each extra survivor also occupies a place that could
have taken a daughter. The symbolic policy's constant 0.8 request probability
approximates frequent attempts. The paired experiments identify direct effects
of sensory inputs on learned requests that this approximation omits.

A separate 32-seed experiment (1088–1119) marked **all cells alive at the
starting hour**, then raised the short-signal reading twofold throughout the
tissue for only the division or only the death decision. Other decisions
used ordinary readings of the evolving fields. We tracked stable cell IDs to
their first realized division or death for 22 hours.

| Starting hour | Marked cells | Divided, native | Divided, division reading doubled | Divided, survival reading doubled |
|---|---:|---:|---:|---:|
| 0 | 640 | 99.7% | 99.5% | 99.7% |
| 48 | 2,156 | 85.0% | 84.6% | 90.9% |
| 88 | 3,027 | 72.6% | 72.7% | 58.9% |
| 144 | 3,494 | 67.2% | 67.2% | 33.1% |

At hour 48 the survival intervention gave 5.9 percentage points more parents
a first daughter (95% paired seed bootstrap 1.8 to 9.7). At hour 144 it
spared many parents from dying before their next division (26.1% to 8.5%),
yet fewer divided (change −34.1 points, interval −39.3 to −28.2). The
fraction encountering the population limit before their first division or
death rose from 14.2% to 66.8%. This whole-tissue constraint coexists with
the measured **local** widening when only the sides of an established branch
receive extra protection. The limit is a simulator rule. A corresponding
constraint in a living tissue would require its own evidence.

Paired one-hour counts · Founder counts per seed

## Reproducing the analysis

From this directory in the archived task's replay-compatible Python environment,
run the following commands (the brace range uses zsh or bash). The symbolic
actor uses the archived physical configuration and has no trained weights.
A full replay saves cell IDs, positions, observations, actions, velocities,
secretion and parentage. The confirmation scripts store smaller per-seed
measurements. The untouched runs of both actors use the simulator's standard
action application, field update, division, adhesion and contact mechanics.

```sh
python replay.py --actor reference --seeds 3 --full --out /tmp/secad-movie
python replay.py --actor published --seeds 512 --full --out /tmp/secad-symbolic
for actor in reference symbolic
do
    python confirm.py "$actor" --seeds {512..543} --out evidence/final
    python validate_fate.py "$actor" --seeds {512..543} --out final
    python source_test.py "$actor" --seeds {512..543} --output "evidence/final/$actor-source.json"
done
python statistics_report.py --evidence evidence/final
python field_response.py
python build_guide_replays.py
for actor in reference symbolic
do
    python shape_test.py "$actor" --seeds 3 {768..799} --out "evidence/shape/$actor.json"
    python width_balance.py "$actor"
    python shape_sensing.py "$actor"
done
python shape_summary.py
python band_stability.py
python initiation_checks.py patch
python initiation_checks.py adhesion
python tip_following.py
python export_card_lineage.py
python build_card_illustrations.py
python phase_fates.py
python founder_fates.py
python build_fate_section.py
```

The [checkpoint manifest](../../../../../paper/supplement_analyses/protuberance_formation/movies/two-signal/best-rollouts/secad-move-train2.json)
locates the original training artifact. The task environment used here is
`workspaces/protuberance-formation-protrusion-contact-movement/protuberance_formation/.biomarl-workspace/environments/env-2e790e0c2b433bbf3cfd`
under the experiments repository. Vector figure · Movie trajectories and sector interventions
