# Symbolic policies of the survey tasks

## Policies revised against the task pages

`aligned_NNN.py` is the current symbolic policy of task NNN for 18 of the 19 survey tasks (all but noisy migration, 109, whose candidates were rejected). Each was revised after the task pages of Fig. S_survey_mechanisms tested every interaction of the earlier rule on the trained neural policy, and each has a record `aligned_NNN.md`: what changed and why, how the cell responses and the effects of closed-loop cuts compare with the neural policy before and after, the scores on development worlds and on the survey's 24 worlds, the candidates that were rejected, and what still differs. `aligned_noisy_migration.md` records the rejected candidates for noisy migration. The figure [README](../README.md#revised-symbolic-policies) has the summary table. `LAWS` in [refined_replays.py](../refined_replays.py) names the policy in force for each task, and `refined_replays.json` holds its hash and per-world scores.

The rest of this file describes the earlier refinement of three tasks. Its policies (`axis_onset.py`, `organizer.py`, `wave.py`) and the other earlier files (`sorting_contact.py`, `domains.py`, `rod_gradient.py`) are the rules that the revised policies replaced.

## Refining axis selection, organizer election and traveling waves

These three tasks had the largest absolute symbolic score deficits in the survey, 0.225, 0.163 and 0.181 respectively. The next largest was 0.087 for gradient formation. Scores have task-specific scales. Rod elongation has a substantial relative and morphological deficit and ranks sixth on the absolute score measure. This study covers one registered checkpoint per selected task.

## Positional domains

The transient cue seeds three extracellular markers. A rising C slope supports the middle B band after cue withdrawal. [Local rule, matched worlds and causal tests](domains.md)

## Rod elongation

Shallow secA gradients spare connecting cells in the final symbolic rule. Shuffling gradient strength at death increased link loss and fragmented the rod in two cohorts of 32 paired worlds. The intact symbolic tissue remained less elongated than neural tissue. [Rule, causal tests and shape measurements](rod_gradient.md)

## Partner sorting

The current rule weakens attraction in response to surface contact. On 64 held-out worlds it captured the neural spacing response, while doubling contact drove group merger in opposite directions. [Current controller, measurements and assessment](sorting_contact.md)

An earlier refinement addressed the merger of like-type groups. On 48 fresh worlds, late pair distance fell from 1.55 to 1.12 units, versus 1.22 neural. [Sorting rule, assessment and reproduction](sorting.md)

## Current axis-selection rule

The axis controller now includes a transient increase in feedback while D accumulates. On 48 fresh matched worlds, sustained pole onset had a median of 8 h, versus 9 h for the network and 34.5 h for the preceding rule. The comparison below documents the preceding study with its original policy identities. The current overview uses the new matched cohort for axis selection and the original cohorts for organizer election and traveling waves. [Axis timing, equation, causal tests and limitations](axis_onset.md) · Hourly onset figure · Current three-task comparison

## What changed on the survey's 24 matched worlds?

| Task | Neural score | Survey symbolic | Refined symbolic | Biological endpoint, neural / survey / refined |
|---|---:|---:|---:|---|
| Axis selection | 0.601 | 0.376 | 0.462 | Late pole contrast **3.55 / 1.73 / 2.80** field units |
| Organizer election | 0.603 | 0.440 | 0.566 | Exactly one organizer **62.0 / 46.4 / 58.7%** of niche-hours |
| Traveling wave | 0.556 | 0.375 | 0.446 | Late native directed power **0.677 / 0.439 / 0.544** |

All three refined means were closer to the network. The improvement in axis score varied considerably across worlds. All original neural and survey scores and biological endpoints were replayed and checked against the archived world-level values. The largest numerical discrepancy was 0.00015 percentage points in dipole purity. The original published figure identifies its policies by fingerprint. The comparison here adds three new policies. Original survey comparisons · Replay checks and source identities

## What generalized to fresh worlds?

Each row uses 32 full, matched 192-hour episodes per policy. The intervals are pointwise, two-sided, paired 95% Student intervals across worlds. The score and primary endpoint improvements compare the final and original symbolic policies on the same resets. The models were selected using development worlds. The published cohort was replayed separately.

| Task | Score, neural / survey / refined | Refined score gain [95% interval] | Primary biological gain [95% interval] |
|---|---|---|---|
| Axis selection | .583 / .376 / .486 | +.111 [−.025, +.247] | +1.23 field units [+0.51, +1.95] |
| Organizer election | .600 / .444 / .529 | +.084 [+.037, +.132] | +8.46 percentage points [+3.81, +13.12] |
| Traveling wave | .537 / .375 / .446 | +.07104 [+.07104, +.07104]¹ | +.105 native directed power |

¹ Both symbolic wave rules are deterministic on nearly identical fixed sheets. The interval is [0.0710436, 0.0710443] before display rounding. The refined-minus-neural score difference on these same worlds was −.091 [−.110, −.073]. Individual checkpoint scores had SD .051.

!Time courses and intervention responses on the final matched worlds

The top row shows eight-hour means and pointwise 95% intervals across worlds. The bottom row shows mean and 95% interval across worlds under each intervention. Each world's organizer repair rate gives that world equal weight in the figure. Exposure-pooled repair percentages appear below. Synthesis and export cuts hide the D slope only from the indicated A command. Original vector figure · Per-world measurements · Means and paired intervals · [Prospective criteria and revision history](confirmation.md)

## Axis selection

Each cell releases A and C together. A acts close to its source and promotes more release. C reaches farther and restrains neighboring sources. Nearby cells also exchange complementary surface markers, which favor agreement among adjacent sources. A random first A packet biases the eventual pole toward its side. A large first surface-B packet biases the pole away. Initially a low A level permits this response. As A accumulates, its contrast increasingly depends on D. Cells can start producing D when A is scarce, then sustain D production through positive feedback. This allows an early, directionless D pulse to restore polarity without supplying the direction of the pole. [Autonomous rule](axis.py)

**From cells to the axis.** All outputs update once per hour from current scalar observations. With neighboring marker totals U and V, the contact input is (U−V)/(U+V), taken as zero at zero total. The source reads A−1.9C plus 2.52 times this contact input. Its logistic response drives the complementary markers and co-release. D promotes its own source at a half-concentration of 0.50, and an A level of 0.4 attenuates the early induction route by a factor of e. Independent standard normal draws supply the source and initial marker fluctuations. The executable rule gives every rate, including zero outputs. The native environment initializes empty stores and advances production, integrated release, diffusion and decay.

The two co-released fields decay at 0.2/h and diffuse at 0.02 and 0.2 length²/h. Their passive length scales are 0.32 and 1.0. For mature tissue near the midpoint of its source response, the steady small-signal return operator is approximately 0.072 (G_A − 1.9 G_C + 14 W). The factor 0.072 is the local slope of the source at half activation. G maps unit cellular flux through the recorded deposition, diffusion, decay and observation stencils. W averages contacts with weights proportional to max(0, 1−distance/0.6). The complementary markers convert one unit of source change into a contact drive of 14 units. On the recorded disk, the two leading modes had gains 1.450 and 1.448, and 93.5% and 93.4% of their squared norm lay in the span of the two tissue coordinates. Removing the contact term gave a leading gain of 0.632. This predicts why a directional asymmetry can grow. The third intact gain is also above one. Saturation, heterogeneous starting states and developmental timing matter for selecting a single pole. [Numerical model](check_models.py)

**Tests and counterexamples.** On the final 32 worlds, the pole followed a first-hour A bias in 31/32 refined and 32/32 neural tissues. All 32 in each group pointed away from a first-hour B bias. Blocking D release in hours 0–7 lowered the refined score from .486 to .211 and the neural score from .583 to .260. Adding an isotropic D pulse at hour 8 raised them to .561 and .650. Early-to-late direction cosine was .95 refined, .77 neural and .55 in the survey rule. Eight of 32 refined and eight neural worlds had late contrast below one field unit, compared with 16 survey worlds. The refined pole formed more slowly and usually retained its direction more strongly. Under early D blockade it still formed some late poles while losing their early direction. Its high-to-low contrast improved on both cohorts, while the fresh-world score interval for the improvement includes zero. Its proposed C-mediated opposition is a functional substitution. The checkpoint's chemical implementation has additional demonstrated receptor dependencies. Checkpoint field and marker interventions

**How the rule was selected.** In the first two ordinary development worlds the original symbolic tissue drove most cells into a high-A, low-D state. At hour 150 in world 79301 its mean A/D was 11.62/1.39 versus 5.80/5.72 in the network. A local A activator with a slow broadly shared inhibitor often ended uniformly bright or dark. Contact averaging alone briefly formed domains that merged. Comparing co-released fields with the same clearance time and adding contact agreement allowed a directional mode to persist. The first frozen version improved contrast but missed the D blockade. A second made sustained contrast D-dependent and recovered the blockade and rescue, but only 23/32 poles followed the imposed A packet. Allowing induction at low A restored early packet sensitivity on the final, separate cohort. All three confirmations remain in the tables. [First rule](axis_initial.py) · [Second rule](axis_licensed.py) · Development runs

## Organizer election

Organizers release D into their niche. A prospective organizer becomes less likely to claim a site as local D rises. Once a cell becomes an organizer, it reads the magnitude of the D slope relative to the local D level. A newcomer on the flank of an established source can see a steep slope while its own D deposit is small. An incumbent closer to the top of its own deposit is more likely to remain. Rare withdrawal allows a vacant niche to be filled again. The cell uses total local D and its slope. Sender identity and niche occupancy enter only the analysis. [Autonomous rule](organizer.py)

**From cells to turnover.** Per hour, A and B synthesize .005 and .48 D respectively, with export coefficient .8/h and uptake coefficient .02. A claims with probability .012/[1+(D/.14)³]. For an organizer, let u=|∇D|/(1+3D). Withdrawal probability is .014+.55 σ[(u−.030)/.0054], where σ is the logistic function. Fate probabilities are sampled by the native categorical transition. With the slope erased, the withdrawal probability becomes .0161 for every organizer. For two organizers the chance of exactly one remaining is at most 2q(1−q), about 3.17%, after accounting for possible new claims. The observed exposure-pooled two-to-one rate was 2.79%. This calculation assumes independent draws conditional on the current state and immobile cells in a fixed niche.

**Tests and counterexamples.** Intact crowded niches repaired in 13.1% of eligible hours for the revised tissue, versus 7.3% survey and 15.1% neural. Removing the D slope solely from B fate reduced repair to 1.9% refined and 1.1% neural. In both systems the change increased crowding. The longest uninterrupted sole tenure averaged 42.1 h refined, 30.5 h survey and 41.4 h neural. Of ties that began with a known incumbent and resolved to one cell, the incumbent survived in 224/302 refined (74%), 173/265 survey (65%) and 321/349 neural (92%). The revised rule still understates incumbent advantage. It also left more vacant niche-hours on the fresh cohort, 25.4% versus 19.4% neural and 22.8% survey.

In the first fresh world, life 37 survived the first ring-0 challenge in both systems. At hour 19 in the refined niche, newcomer 38 read D=.05 and slope=.037, while incumbent 37 read .18 and .014. At hour 21 only 37 remained. In the next refined world the newcomer won. The proposed fractional slope distinguishes these positions probabilistically. It extends the earlier absolute-slope account. Earlier source-resolved checkpoint challenges found a stronger role for other organizers' gradients than their concentrations. Our shared total-vector cut tests the withdrawal pathway, with the precise neural normalization still unresolved. Source-resolved experiments

## Traveling wave

Cells load an A store and release it in pulses. A projected D gradient enters both gates, with greater weight at synthesis. Local A restrains synthesis and promotes export. High A also opens the D export gate, allowing each pulse to affect its neighbors. When A is scarce, cells export more C. Above a C threshold the same physical A concentration acts as a larger signal at the A and D gates. This shifts charging and discharge together and allows the tissue to cycle faster under restricted A supply. [Autonomous rule](wave.py)

**From stores to wave spacing.** With gradients in vertical/horizontal world coordinates, g=.556∂yD−.831∂xD and H=A+75 max(C−.84,0). For h=(H−5)/6.5, A synthesis is σ[6(1.15g−h+.30)] and the A export coefficient is σ[4(.85g+h−.05)] per hour. D export is σ[2.5(H−6)]/hour. For all stores the native solver integrates dS/dt=P−(k+r)S and deposits the integral of rS. This delay lets a cell release more than one hour's synthesis at a crest. In the first fresh world, cell 44's revised store fell from 3.73 to 1.36 over hours 120–122 as it released 2.57 and 1.68 in successive steps. Neighbor 43's next crest was already approaching at hour 131 as cell 44 was still rebuilding its store.

For phase φ(s,t) along the propagation coordinate, k=∂sφ implies ∂t k=∂sω, where ω=∂tφ. We measured the difference in angular frequency between opposite parts of the sheet and divided it by their separation after releasing short- and long-spacing imprints. Interpolating the two measured restoring rates to zero predicted a spacing of 6.11 in the refined tissue and 4.75 in the neural tissue. Unforced fresh sheets gave 5.87 and 5.15. The forecasts used four separate imprint worlds and the previously published phase-balance method. This is a local empirical approximation to spacing selection over the tested band. The rule still selects a longer wavelength. The intact near-neighbor delay predicted from development wave speed had a mean within-world median absolute error of 0.30 h refined and 0.34 h neural. Model measurements

**Tests and counterexamples.** The table gives free period, wavelength and signed plane power over the last 72 h. Native directed power in the survey table is a different readout, measured by the reward implementation over the last 96 h.

| Condition | Neural period / refined (h) | Neural spacing / refined | Neural signed power / refined |
|---|---:|---:|---:|
| Intact | 11.93 / 12.40 | 5.15 / 5.87 | .83 / .80 |
| Hide D slope at A synthesis | 10.52 / 10.15 | 3.91 / 5.64 | .71 / .74 |
| Hide D slope at A export | 13.29 / 13.75 | 4.41 / 5.61 | .77 / .56 |
| Reduce A synthesis to 60% after hour 72 | 9.93 / 10.90 | 4.67 / 5.37 | .72 / .45 |

The revised rule captured both timing signs and the shorter cycle under limited supply. Its perturbed directions and coherence were less accurate. After the export cut its mean angle error was 25.6° versus 9.9° neural, and the synthesis cut produced too little wavelength shortening. At normal supply the original survey rule actually had a more accurate period (11.95 h) and a longer wavelength (6.48). The published rule also better matched low-supply period in earlier tests. The refined rule gains in normal task score, native directed power, pulse amplitude and crest spacing. It gives up some accuracy in pacing under reduced supply and its deterministic variation is far smaller than the checkpoint's. The gated C response is an operating model. Additional signal-history interventions in the checkpoint establish a role for C fluctuations that a static threshold need not reproduce. Checkpoint and prior reconstruction · Supply challenges

## Assessment and reproduction

| Requirement | Axis selection | Organizer election | Traveling wave |
|---|---|---|---|
| Task performance | Passed the stated mean criterion. Score gain uncertain across worlds. | Passed the stated mean criterion. | Passed mean improvement. Failed close score and directed-power agreement at the one-SD reference scale. |
| Collective behavior | Passed signed pole selection and contrast. Early growth is too slow. | Passed occupancy, repair and turnover. Incumbent survival is too low. | Passed directed propagation and the shorter low-supply period. Perturbed coherence is too low. |
| Compact controller | Passed. Five local readings and intrinsic fluctuations, with complementary markers. | Passed. One chemical channel and two fate hazards. | Passed. Three fields, two A gates and one scarcity threshold. |
| Mathematical model | Passed the directional-mode prediction in the mature approximation. | Passed the slope-cut two-to-one hazard prediction. | Passed the phase-balance spacing forecast and neighboring-cell delay test. |
| Causal support | Passed both first-hour packet signs, early D block and rescue. Molecular attribution is partial. | Passed the shared slope-cut prediction. The concentration denominator remains a proposed implementation. | Passed opposite D-gate cuts and physical supply challenge. The exact C transfer law remains unverified. |
| Independent reconstruction | Unverified | Unverified | Unverified |

Evaluation used the recorded environment package and checkpoint hashes, action sampling, physical observations, and native reward calculation for each task. A symbolic cell receives no episode time, tissue coordinate, neighbor identities or neural output. The wave rule reads the components of a physical local gradient. Initial state, transport, integrated reactions and one-hour decisions are supplied by the archived simulator. The axis and wave tissues contain fixed cells. The organizer sampler handles the changes of fate and life ID. None of these refinements was obtained by regressing on the neural action vectors.

The archived output directory contains the hourly, cell-resolved NPZ files, per-arm ledgers, and all development runs. The fresh cohorts, earlier revisions and the complete original-cohort replay can be identified using the cohort and arm columns in the world table. The three final controller modules are standalone and use only JAX and the public observation/action layout. The frozen decision history is in the evaluation contract. Raw physical histories · [Development implementations](development.py) · [Frozen contract](confirmation.md)

From the BioMARL checkout, the following example replays the preceding axis rule and both controls. The runner dispatches each case to its recorded Python environment. The review scripts use the BioMARL environment with NumPy, SciPy and Matplotlib. Set TELOSCOPE_EXPERIMENTS to override the adjacent experiments checkout.

```sh
study=paper/supplement_analyses/survey_mechanisms/refinements
raw=analysis_outputs/survey_mechanism_refinements
python3 "$study/replay.py" 009 network survey induction --start 79601 --worlds 32 --out /tmp/axis-check
.venv/bin/python "$study/measure.py" "$raw"/{first_confirmation,second_axis,final_axis,published}
.venv/bin/python "$study/check_models.py" "$raw"
.venv/bin/python "$study/figure.py" "$raw"
```

For 014 and 108 the final confirmation begins at 79401. Run challenges with `--condition` and the two arms `network refined`. Axis conditions are `initial_Aplus`, `initial_Bplus`, `D_off_early` and `D_rescue8`. Organizer uses `no_slope`. Wave uses `supply`, `cut_Dg_P` and `cut_Dg_R`. The two `imprint_3` and `imprint_8` wave cohorts begin at 79301 with four worlds. The earlier axis controllers are available as `first` and `licensed`. Each run writes hourly physical arrays and a world-level endpoint ledger for the complete set of requested seeds.
