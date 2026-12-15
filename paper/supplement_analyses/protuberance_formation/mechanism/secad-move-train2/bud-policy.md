# When does a growing cell pass survival support to its neighbors?

This report documents the preceding absolute-slope model (`bud_policy.py`). The [current standalone rule and necessity experiments](robust-growth.md) test relative broad-field contrast on a separate confirmation cohort.

A bud is vulnerable to local losses. As it extends, the cells keeping it attached must live long enough to divide, and they must stay close enough to supply one another. The revised symbolic cell uses the **direction of the broad signal to decide whether to release the short signal it holds**. In a mature tissue, a cell that senses little short signal can keep supplying a neighbor if the broad signal rises toward nearby tissue. At the same short reading, a flat broad signal can cause the cell to retain its stock. Because short signal travels only a short distance, release by a distant cell cannot fully replace the missing neighbor. This changes who survives long enough to become a sender in the next generation. [Executable cell rules](bud_policy.py) · Illustrated guide · Recorded interventions

## A cell’s decisions during an hour

**Establish a bud.** Growing cells begin attached to a basal row. A surviving, eligible cell divides with probability 0.8 if room is available, with at least 21 hours between divisions. Random division histories make some patches thicker than others. Short-range attraction tends to pull a thin crest back into the sheet. A thicker patch has enough broadly signaling tissue behind it to drive an exposed cell outward while neighbors follow the short signal. The same pair of fields now provides information about whether a growing group still has nearby support. Initiation model, perturbations and limitations

**Decide whether to supply a neighbor.** A low short reading alone leaves two situations indistinguishable. The cell could be near a group supplying signal predominantly from one direction, or it could be in a broadly exposed region with few nearby short-signal sources. A clear broad gradient keeps release available in the first case. If the broad field has accumulated but is locally flat, a short-poor cell can sharply reduce release and partially reduce synthesis. A separate moderation applies when both gradients point strongly back toward the same tissue, as at a common outer margin. No cell identifies the stalk, counts neighbors or measures the population mean.

**Let a nearby source recruit another sender.** A steep short gradient makes a cell’s supply more responsive to the short concentration. On such a gradient, a rise in short concentration can increase the amount the cell passes on. This reinforcement weakens again once the neighborhood is well supplied. On a shallow gradient, the ordinary inhibition of synthesis by short concentration can dominate. The result is a local relay with a limited range of effective concentrations.

**Turn a local shortage into an attachment outcome.** Nearby cells can move up the short gradient and away from the broad source. Short signal lowers death risk. If release resumes, cells that survive and complete their cycles can replenish the stalk. If neighboring senders lose support at the same time, local deaths can outrun replacement. As the population shrinks, it supplies less short signal even if the remaining cells are still secreting. These steps are separable: an acute change in secretion, a change in death and birth rates, and a later change in how many senders remain.

## Source equations

Write \(a,d\) for the short and broad concentrations, \(g,b\) for their gradient magnitudes, and \(m=\nabla a\cdot\nabla d\). Let \(H_n(x;k)=x^n/(x^n+k^n)\). Define the short deficit \(N=1-H_4(a;3)\) and the alignment factor \(O=1/[1+(\max(m,0)/9)^2]\). The fraction of short supply withheld by the first mechanism is controlled by

\[
W=H_4(d;10)\;N\;O\;[1-H_4(b;1)].
\]

This product describes a conjunction. With abundant short signal, an unestablished broad field, or a pronounced broad gradient, \(W\) is small. In a mature, short-poor cell with a flat broad field, \(W\) approaches one. On an aligned margin \(O\) is small, reducing the basal production below and invoking a separate release factor.

Let \(C=H_3(a;3)\), \(z=H_2(g;2)(C-1/2)\), and \(R=\min(z,0)+2(1-C)\max(z,0)\). As occupancy rises through one half, the relay changes from suppressing supply to reinforcing it. The positive contribution falls back toward zero at saturation. A steep short gradient magnifies both responses. To adjust a bounded rate \(v\) by drive \(r\), clip \(r\) to \([-1,1]\) and set \(F(v,r)=v+\max(r,0)(1-v)+\min(r,0)v\).

For \(p_0=\min[1,24(0.04+0.30O)/(8+a)]\), the cell's synthesis rate \(p\), intracellular degradation rate \(k\), and release rate \(u\) are

\[
p=(1-0.35W) F(p_0,R),\qquad
k=0.5,\qquad
u=(1-0.96W)[1-0.5N(1-O)]F(0.5,R).
\]

A complete shortage response can restrict release from existing stores more strongly than it restricts synthesis. The two rates affect different timescales. For intracellular store \(I\), the native simulator integrates \(\dot I=p-(k+u)I\) and deposits \(q=\int_0^{1\,\mathrm h}uI(t)\,dt\). Every simulated cell uses its own chemical history. A new daughter, a recent sender and a cell retaining signal can therefore deposit different amounts at identical current concentrations.

## From secretion to population feedback

For a short-range propagation kernel \(K_A\), the new contribution to receptor \(i\)'s field scales as \(\sum_j K_A(x_i-x_j)q_j\). Two source patterns can have the same \(\sum_j q_j\) and yield different signal at a stalk cell because nearby senders get larger weights. Birth and death then change the size of the group that can send again. At each hour whole-population release is exactly \(Q=N_s\bar q\), with \(N_s\) the number of living growing cells. Comparing two interventions, its change splits exactly into \(\Delta Q=\Delta N_s(\bar q_1+\bar q_0)/2 + \Delta\bar q(N_{s,1}+N_{s,0})/2\). This lets us distinguish a small population releasing ordinary amounts from a large population secreting less per cell. These identities are independent of the choice of cell rule.

The short-gradient sign change can be seen directly in the rates. Consider a cell below the short occupancy midpoint, with a clear broad edge, perpendicular gradients and unsaturated basal synthesis. Then \(W\simeq0\), \(O=1\), and \(R=S(C-1/2)<0\), with \(S=H_2(g;2)\). Synthesis is approximately \(p_0(1+R)\) and release is approximately \((1+R)/2\). Increasing \(a\) lowers \(p_0\) but raises \(R\) at rate \(S\,dC/da\). On a shallow gradient the opposing reinforcement is weak. On a steep gradient it can dominate the declining basal synthesis and raise the deposit. The finite-dose experiment tests this balance on actual stores throughout the cohort.

## Movement, survival and division

The motor points along \(\nabla a-\nabla d\). Its speed is \(0.09|\nabla a-\nabla d|/\max(1.5,|\nabla a-\nabla d|)\). Cell contact enables active motion, and native adhesion and overlap forces also influence displacement. Broad secretion from growing cells has steady output \(0.28+0.30O\), and basal cells release both signals. The final policy keeps the original gradient-difference motor. In previous tests the learned motor also responded directly to short concentration at fixed gradients. That direct response lies outside this motor equation. Common-cell steering experiments

The estimated short concentration on the less exposed side of a cell is \(a_f=\max(0,a-0.25g)\), using the cell radius and a first-order spatial expansion. Well-distributed short signal gives additional support \(a_{\rm eff}=a+\tfrac12 a_f H_2(a_f;2)\). This is a local signal-based estimate of support across the cell. The simulator supplies the center reading and gradient. It does not sample the two cortices independently.

Let \(T=\min(d,32)-\sqrt{10}\,b + h(d)m\), where \(h(d)=32d^4/[(5+d)(10^4+d^4)]\). The hourly death probability is \(\mu=\operatorname{logistic}[(T-5-9.5a_{\rm eff})/(1+0.6a)]\). Division and death use independent Bernoulli draws from the hourly key, with deaths resolved before daughters enter. Surviving cells divide subject to cycle time, signal-independent probability 0.8, and the native population ceiling of 128. The source-only comparator uses \(a\) in place of \(a_{\rm eff}\). This isolates the extra protection. Neither rule can use a cell’s measured attachment, the tissue’s height, or the hour of the intervention. [Controller and source-only comparator](bud_policy.py)

## How the causal comparison works

All policies grew their own tissues from reset. The experimenter intervened only in source decisions of living growing cells whose local short reading was below the current population mean. For a source control \(f\), write \(G\) for native geometry and \(G'\) for the geometry with the broad gradient absent or weakened. The changed response is \(f(\bar a,G)+f(a,G')-f(\bar a,G')\), clipped to the allowed range. This preserves the cell’s ordinary response at the mean and changes only how a shortage adjusts it. Geometry includes the matching dot and signed cross products. Other cells, other action channels, and basal cells retain their ordinary decisions. The symbolic policy itself receives six local observations and never has access to \(\bar a\).

At each hour, the amount controls recompute two deposit vectors on the same current cells and stores. One restores the ordinary total while keeping each sender's share from the altered vector. The reciprocal control keeps each sender's ordinary share while applying the altered total. Deposits are realized by adjusting physical rates within their allowed range. The matching uses the current tissue, so an ordinary total in a disrupted tissue can differ from what the ordinary tissue produces at that hour. Hourly target totals were achieved within 0.000006 signal units. Physical rate bounds caused at most 0.003 total-variation distance from the target shares in any learned hour and less than 0.000001 in the symbolic tissue. Each pair starts from the same reset and random stream. Subsequent shapes, division histories and living populations are free to diverge. Intervention implementation · Frozen test design

## Autonomous growth on 64 new starts

All primary results here use seeds 2800–2863, untouched until the final policy and its test were frozen. The first revision's confirmation cohort was retired. Tall time is the fraction of 256 hours with attached height at least 4.05 above the surrounding sheet. Intervals resample whole paired starts. Frozen design · Outcomes by seed · Replay every condition

| Source condition | Learned tall time | Symbolic tall time | Learned mean height | Symbolic mean height |
|---|---:|---:|---:|---:|
| Ordinary | 36.6% | 27.5% | 2.83 | 2.54 |
| Broad cue withheld from the shortage response | 1.3% | 0.8% | 1.37 | 0.53 |
| Disrupted cellular shares at the ordinary total | 8.0% | 0.9% | 1.65 | 0.52 |
| Ordinary cellular shares at the disrupted total | 42.3% | 22.0% | 3.15 | 2.58 |

The broad-cue cut cost the symbolic tissue 26.7 percentage points of tall time [21.7, 31.7] and the learned tissue 35.3 points [29.4, 41.0]. The original mean task score fell from 0.257 to 0.203 for the symbolic controller and from 0.271 to 0.220 for the learned one. Restoring just the total still cost the symbolic tissue 26.6 points [21.8, 31.4] relative to intact growth. Keeping the ordinary distribution at the altered total sustained 21.1 points [16.8, 25.6] more tall time than the reciprocal swap, compared with 34.3 [28.4, 39.9] learned. The final model met the prespecified point targets for ordinary tall time and cue cost, and both paired allocation predictions. It underestimates ordinary tall time and height under the cut. Indeed, 57/64 symbolic runs reached the tall threshold, versus 47/64 learned. Their lower aggregate occupancy reflects how long and when the buds were tall. Cohort figure

**What extra protection contributes.** With the final source held fixed, replacing its recipient’s original death law with the across-cell protection rule raised the ordinary mean number of living senders by 16.9 [13.8, 19.9], from 65.5 to 82.5. After the secretion cue cut, it raised sender count by only 4.1 [3.0, 5.3], from 44.2 to 48.4. The learned tissue had 86.1 and 59.9, respectively. The source alone, with the original death law, already sustained 26.6% tall time intact versus 0.4% with the cut. The additional protection changed intact tall time by +0.8 points [−4.2, 6.0]. Its demonstrated contribution is to how many senders persist. We could not distinguish an additional effect on the duration of tall growth. Source-only control using the same seeds

## What happens after the source changes?

For the timing test we let each tissue grow normally until hour 128, then continued from exactly the same cells, positions, chemical fields and stores, with or without the shortage-specific broad cue. Counts below are cut minus intact, averaged over the same 64 starts. Whole-population conservation was verified at every update. Time-resolved measurements and intervals

| Time since withdrawal | Learned excess deaths | Learned excess births | Learned change in living cells | Symbolic excess deaths | Symbolic excess births | Symbolic change in living cells |
|---|---:|---:|---:|---:|---:|---:|
| 1 hour | 0 | 0 | 0 | 0 | 0 | 0 |
| 8 hours | +5.6 | +1.2 | −4.4 | +8.1 | +4.0 | −4.2 |
| 32 hours | +17.2 | −3.8 | −21.0 | +35.5 | +1.2 | −34.3 |
| 128 hours | −42.1 | −81.2 | −39.0 | −110.4 | −162.3 | −51.9 |

The early net loss is driven by excess deaths. For the first eight hours, births actually increase in both systems; at capacity a death can open a place for a daughter. By the end, the depleted populations have accumulated fewer births *and* fewer deaths. Inferring the initial mechanism from late death counts would reverse its apparent direction. Among buds already tall at hour 128, the learned tissue spent 113 versus 54 of the remaining 128 hours tall with intact versus disrupted sensing (40 qualifying starts). The symbolic tissue spent 85 versus 11 (29 starts). The corrected tissue is more vulnerable once established. In an early-only cut, the fraction reaching the tall threshold by hour 128 changed from 66% to 6% learned and from 66% to 8% symbolic.

With the cut applied continuously, average living sender count during hours 129–256 changed from 99.4 to 59.7 learned and 99.7 to 46.8 symbolic. Whole-tissue secretion fell by 8.81 and 10.07 units per hour. Using the exact decomposition above, loss of senders accounted for −7.90 units learned and −11.61 symbolic. Changing release per survivor accounted for −0.92 learned and +1.54 symbolic. Thus sender loss dominates in both tissues. The remaining symbolic cells partly compensate; the learned cells show a further small reduction.

When the broad cue was withdrawn only from the controls that supply the store, tall time was 31.5% learned and 23.6% symbolic. Withdrawing it only from release gave 26.2% and 11.0%; withdrawing it from both gave 1.3% and 0.8%. The corrected tissue relies more heavily on the release route. When one quarter of the broad gradient was retained in the shortage response, tall time fell to 1.0% and 10.1%, respectively. The two controllers share a spatial allocation mechanism while differing in how strongly they respond at intermediate stimulus strengths.

## Cellular responses on identical neighborhoods

At hour 96, both cell rules received the same readings and starting stores from the learned tissue. Among 2,088 eligible short-poor cell observations, the experiment set the two gradients at right angles and increased the short reading by one unit. At full short-gradient strength, physical one-hour deposit increased by 0.0325 [0.0311, 0.0339] for learned cells and 0.0209 [0.0194, 0.0224] for symbolic cells. At one quarter the short-gradient strength, it decreased by 0.0196 [0.0177, 0.0215] and 0.0040 [0.0036, 0.0044], respectively. The symbolic relay reproduces the reversal. Its negative response on shallow gradients is weak.

A separate check used the actual geometry of all 2,516 short-poor cell observations in these 64 starts. Removing the broad gradient specifically from the source response to a shortage reduced deposit by 0.0086 per learned cell and 0.0381 per symbolic cell. Retaining a quarter-strength gradient reduced deposit by 0.0084 and 0.0030, respectively. The symbolic source can distinguish the same conditions, but it makes too sharp a distinction between a weak and an absent broad gradient. Same-cell tests and bootstrap intervals · Illustration of the response functions

## Does a changed sender actually alter a neighbor’s reading?

A one-hour fork traced the first diffusion step on 32 common learned tissues at hour 128 (seeds 2800–2831). The two candidate sources saw the same geometry and stores. All other commands, initial fates and next positions were held equal. Physical transport was decomposed into each receiver’s own deposit and deposits from other cells; the reconstructed reading agreed with the simulator to within 0.000003. Neighbor transfer data · Reproduction

Across 2,731 surviving receivers, cue withdrawal changed the next short reading by −0.0277 with learned sources and −0.0578 with symbolic sources. Deposits from other cells contributed −0.0062 [−0.0070, −0.0054] and −0.0133 [−0.0146, −0.0121], respectively. About three quarters of the average acute change came from each receiver’s own altered deposit. Among 1,541 receivers whose own deposit stayed exactly fixed, neighbors alone still lowered the reading by 0.0030 learned and 0.0051 symbolic. There was no change in sampled deaths in that subgroup over the next hour. These comparisons establish neighbor-to-neighbor transmission of the perturbation. The later population deficit reflects the combined effects of self-exposure, neighbors, motion and turnover; this one-hour experiment cannot attribute all later deaths to lost neighbor support.

## Which cell response does which job?

A second factorial test removed the broad-dependent withholding term (set \(W=0\)), the short-gradient relay (set \(R=0\)), or both, while keeping all other rules, including the revised death law and alignment factor. Each of the four policies ran intact and with the real shortage-specific broad cue cut on the same 32 additional starts, 2896–2927. Factorial evidence and cell probes · Reproduce the factorial

| Included responses | Ordinary tall time | Tall time after cue cut | Cut minus intact mean sender count |
|---|---:|---:|---:|
| Neither | 18.5% | 17.0% | +2.0 |
| Broad-dependent withholding alone | 20.6% | 10.8% | −44.4 |
| Short-gradient relay alone | 20.2% | 18.3% | +10.4 |
| Both | 23.8% | 0.5% | −39.5 |

**The broad-dependent release rule links sensed direction to the future number of senders.** On its own it produced a loss of 44.4 living cells [41.5, 46.4] when the cue was withheld. It was sufficient for substantial population loss within these tested backgrounds. Ordinary tall time stayed within a few points across all four versions despite their sharply different responses to cue withdrawal.

**The short-gradient relay creates the sign reversal and magnifies the collective cost of withholding support.** On 1,036 identical symbolic cell observations, the added short dose reduced deposit at both gradient strengths when the relay was removed. With the relay alone, it increased deposit on the steep gradient (+0.0138) and decreased it on the shallow gradient (−0.0057). In the tissue with broad-dependent withholding already present, adding the relay increased the cut-induced loss of tall time by 13.5 percentage points [3.7, 23.7]. Its additional effect on ordinary tall time was +3.2 points [−3.8, 10.5]. A rule can therefore have a clear causal role in the response to a disruption even when its contribution to intact tall growth is unresolved. This test isolates the two terms in the executable model; the neural controller may implement the same functions differently.

## How the model was selected

The first revision had a source that responded appropriately in several one-hour tests and made growth depend on the spatial distribution of secretion. It still retained most of its senders after withdrawal. In the learned tissue, early excess mortality reduced the number of cells available to secrete later. This distinguished two hypotheses that the first revision had conflated: a bud can lose height by rearranging a nearly unchanged population, or it can lose both height and future sources of survival support. Separate development runs tested these alternatives before the final freeze. Models that reduced secretion uniformly in well-supplied tissue or merely protected more cells also protected the disrupted tissue or lost height in both conditions. The final source retains signal in a mature, poorly supplied cell specifically when directional information in the broad field is lacking. It uses a short-gradient relay that weakens at saturation. Additional protection based on how far short signal extends across the cell improved ordinary population size in development while preserving sensitivity to spatial allocation. [Earlier correction and its failed population prediction](corrected-policy.md) · Development comparisons · Final frozen design

The original movie start provides a separate check on the normal replay entry point. The corrected policy reached peak attached excess height 4.92 on replay 3 with mean task score 0.286. The learned movie reached 6.16 with score 0.337. A symbolic rerun need not select the same cells or have the same history. Performance and causal sensitivity are evaluated over all reserved starts below. An independent implementation reconstructed all 14 growing-cell action columns and all eight basal-cell columns from the equations, with maximum absolute errors 2.0 × 10⁻⁷ and 2.9 × 10⁻⁸ across 10,752 observations. All 43,008 sampled birth and death decisions agreed under shared random draws. Numerical check

## Reproduce the experiments

Use the archived interpreter described in the [reproduction instructions](README.md#reproducing-the-analysis). From this mechanism directory, the ordinary symbolic replay and the paired tests run as follows.

```sh
python replay.py --actor corrected --seeds 3 2800 2801 --full --out /tmp/bud-replays
python validate_corrected_policy.py rollouts --actor reference --actor bud_policy:actions --start 2800 --count 64 --output /tmp/bud-rollouts.json --replay-bank /tmp/bud-replays.js
python validate_corrected_policy.py local --actor reference --actor bud_policy:actions --start 2800 --count 64 --output /tmp/bud-local.json
python validate_corrected_policy.py phenotypes --quarter-broad --withdrawal-renewal --actor reference --actor bud_policy:actions --start 2800 --count 64 --output /tmp/bud-phenotypes.json
python validate_corrected_policy.py rollouts --actor bud_policy:source_actions --start 2800 --count 64 --output /tmp/bud-original-survival.json
```

The native action entry is `bud_policy.actions(obs, key, cell_type)`. The CLI actor `corrected` and the library entry `replay.build_replay("corrected", True)` select this archived revision. The current `symbolic` actor selects `cell_policy.py`. `published` selects the original symbolic model, `projected` the first revised source, and `reference` the trained checkpoint. The checkpoint supplies the physical configuration when running the symbolic model; its neural parameters are unnecessary. Existing historical analysis scripts use their frozen actors.
