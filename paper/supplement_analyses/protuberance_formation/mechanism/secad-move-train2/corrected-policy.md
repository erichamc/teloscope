# Earlier correction using two gradient projections

The [current executable policy and its validation](bud-policy.md) supersede this first correction. This page retains the frozen equations and original 64-start test.

The growing tip can remain attached only while the cells behind it survive, divide and keep contact. Those cells receive survival support over a short distance. Two tissues can therefore make the same amount of protective signal and deliver different amounts to the cells keeping a stalk attached. The corrected symbolic policy lets each sender adjust its own production and release using the *spatial arrangement* of two signals. The bud, its tip and its stalk are never identified for the cells. [Executable controller](corrected_policy.py) · Illustrated guide · Paired replays

## From one sender to a stalk

1. **A low short-signal reading has more than one possible cause.** A cell can be between sources, with little local signal and a clear gradient in the broader signal. It can also be on the outer edge of a mass, where the short and broad concentrations both rise sharply toward the tissue. A cell uses the directions and steepness of those gradients to distinguish these neighborhoods. Calling the first a gap and the second a margin is a geometric interpretation. The same readings can occur elsewhere.
2. **Use local geometry to decide whether to replenish.** A strong broad gradient makes a shortage consequential to the source. When the two gradients oppose each other or the short gradient is weak, that shortage can increase production and release. Where both gradients point strongly back toward the same neighbors, the same shortage suppresses production. A large short gradient across the broad gradient weakens the replenishment response. Separately, a steep short gradient makes production and release more responsive to the short concentration itself. This allows an increase in local concentration to reinforce some sources while switching off replenishment at others.
3. **Make fresh signal and release stored signal on different terms.** A cell can draw on its intracellular store when the short gradient lies along the broad gradient, including where making more signal is suppressed. Newly synthesized signal also replenishes that store. As a result, a change in release can affect the next hour even if two cells make the same amount now. The release equation is a candidate explanation of the learned responses. Its coefficients are effective properties of this simulation.
4. **Act on the neighbors that receive it.** A neighbor can survive longer in short signal and turn up its gradient. When the broad gradient is stronger, the revised movement rule gives extra weight to the component of attraction across that gradient. This allows a cell moving away from the sheet to turn toward an offset neighbor while preserving motor speed. A surviving cell that completes its cell cycle can produce a daughter, and living cells can supply signal again. Division, contact, fields and mechanics determine whether this succession actually keeps a stalk intact.

At tissue scale the immediate mathematical consequence of redistributing secretion is local. If cell \(j\) releases \(q_j\) and \(K_A(x_i-x_j)\) is the short signal's one-step propagation kernel, then the source contribution at a receiving cell is proportional to \(\sum_j K_A(x_i-x_j)q_j\). Holding \(\sum_j q_j\) fixed still permits the received signal to change because the weights depend on distance. Evidence about attachment comes from changing the actual sources and following 256 hours of growth. The kernel argument alone cannot predict which bud will persist. Test definitions

## Cellular response functions

Let \(a,d\) be short and broad concentrations and let \(g=|\nabla a|\), \(b=|\nabla d|\), \(m=\nabla a\cdot\nabla d\), and \(s=\nabla a\times\nabla d\) (signed area). Define \(H(x;k,n)=x^n/(k^n+x^n)\), with \(n=2\) when omitted. Each cell senses its own concentrations and gradients.

- \(c=H(a;3,3)\) measures short-signal occupancy. \(S=H(g;2)\) and \(B=H(b;3)\) measure how well each gradient is resolved.
- \(E=1-H(\max(m,0)/\sqrt{b^2+9};2)\) is large when the short gradient has little positive projection along the broad one. The denominator discounts apparent alignment when the broad field is nearly flat. Let \(U=H(|s|/\max(b,10^{-6});2)\) and \(V=H(|m|/\max(b,10^{-6});2)\). These measure the short gradient's transverse and axial components.

The two drives acting on the source are

\[
R=S(c-1/2),\qquad
J=B(1-c)\,[E(1-U)-(1-E)].
\]

\(R\) reinforces secretion as short-signal occupancy rises on a steep short gradient. \(J\) assigns a signed response to a shortage. For opposed gradients \(m<0, U=0\), so its geometric factor is +1. With strongly aligned gradients \(U=0\) and the factor is \(2E-1\), which becomes negative once the resolved positive axial slope exceeds 2. For perpendicular gradients \(E=1\), so increasing the transverse steepness progressively suppresses replenishment. These limits explain how identical concentrations can produce different responses.

For a rate \(x\) and drive \(z\), clip \(z\) to \([-1,1]\) and put \(F(x,z)=x+\max(z,0)(1-x)+\min(z,0)x\). The basal synthesis rate is \(p_0=\min[1,24(0.04+0.30E)/(8+a)]\). The corrected synthesis rate \(p\), degradation rate \(k\), and release rate \(u\) are

\[
p=F(p_0,R+J),\qquad k=0.5,\qquad u=F(0.5,R+1.5J+B(1-c)V).
\]

The last term allows axial shortage to mobilize stored signal. If \(I\) is the current store, the simulator integrates \(\dot I=p-(k+u)I\) and deposits \(q=\int_0^{1\,\mathrm h}uI(t)\,dt\). Production changes later availability as well as current output. Release changes how quickly existing stock reaches neighboring cells. This distinction matters whenever a cell's chemical environment changes faster than its stock equilibrates.

The pre-existing motor points along \(\nabla a-\nabla d\) with magnitude \(0.09|\nabla a-\nabla d|/\max(1.5,|\nabla a-\nabla d|)\). For \(b>g\), resolve that vector along and across the broad gradient, multiply its transverse component by three, and normalize to the original magnitude. Otherwise use the original vector. The actual displacement also depends on contact and adhesion. The corrected motor has no direct input from the absolute short concentration.

The broad-signal secretion, basal cell secretion, contact machinery, cell-cycle rule and hourly death law are inherited. In the symbolic tissue an eligible surviving cell divides with probability 0.8 subject to capacity. Minimum time between divisions is 21 hours. Let \(T=\min(d,32)-\sqrt{10}\,b+[32d^4/((5+d)(10^4+d^4))]m\). The hourly death probability is \(\mathrm{logistic}[(T-5-9.5a)/(1+0.6a)]\). Holding the broader environment fixed, a change in received short signal can therefore change which senders survive to the next hour. [Inherited equations](policy.py)

## What the frozen policy predicts in new tissues

The test paired the learned checkpoint and the weight-free policy on 64 new reset seeds, 2600–2663. Each policy grew a tissue from the flat sheet for 256 hours. Tall time is the fraction of hours with attached excess height of at least 4.05. Interventions were applied only to the growing cells’ short-source response to a below-mean short reading. The experimenter replaced the shortage-dependent increment using a weakened broad cue, retaining each cell’s intact mean-reading response. All other decisions retained their ordinary inputs. The independent amount and share controls used the counterfactual deposits on the same current state, including its actual stores. The matched totals were verified every hour. Frozen design · Per-seed measurements

| Short source during growth | Learned tall time | Corrected tall time | Learned mean excess height | Corrected mean excess height |
|---|---:|---:|---:|---:|
| Intact | 42.1% | 19.2% | 3.12 | 2.49 |
| Broad cue withheld during shortage | 4.0% | 5.6% | 1.51 | 1.68 |
| Disrupted shares at the intact total | 5.6% | 6.6% | 1.65 | 1.64 |
| Intact shares at the disrupted total | 43.7% | 22.2% | 3.19 | 2.51 |

With both policies, preserving where the signal was released sustained more tall growth than restoring its total amount. The paired difference was 38.1 points [32.8, 43.2] for the checkpoint and 15.6 [9.4, 21.9] for the correction. Intervals here and below resample paired starts. Each start contributes all 256 hours. The corrected policy lost 13.6 points [8.2, 19.1] after the basic cue cut and 12.6 [6.9, 18.5] despite restoration of its usual total. Its original task score changed from 0.257 to 0.240 under the cue cut. Learned score changed from 0.277 to 0.224. The frozen correction fell short of the ordinary tall-time target of about 25% and the 15-point cost target. Plot with confidence intervals

**Where the change enters the cell.** On the same 2,271 eligible checkpoint cell observations at hour 96, adding one unit of short signal at perpendicular gradients changed the mean one-hour deposit by +0.0316 (learned) and +0.0134 (symbolic) at full short-gradient magnitude. At one quarter that magnitude it changed deposit by −0.0177 and −0.0394. On all 2,775 poorly supplied cells, quartering the broad gradient in the shortage response changed deposit by −0.00820 and −0.00817. Fully removing it gave −0.00943 and −0.01649. The sign change is shared. The symbolic sender overreacts in the shallow-short-gradient test and underreacts in the steep one. An independent reconstruction of the source equations agreed with the executable to within 1.6 × 10⁻⁷ across 8,202 test observations. Same-cell assay · Numerical reconstruction

**Which revision accounts for the tissue response?** A second cohort of 32 starts, 2680–2711, crossed the old and new source with the old and new turn. Changing the source increased the cut-induced loss of continuous mean height by 0.69 [0.17, 1.21] units with the old turn and 0.70 [0.22, 1.21] with the new turn. The added effect of changing the turn on that contrast was unresolved. This identifies the source revision as sufficient to strengthen height sensitivity in both tested movement backgrounds. The corresponding between-source differences for time above the tall threshold were more uncertain. Component experiment

**Where the account falls short.** The learned tissue’s late loss of short signal was largely a loss of the cells that could keep supplying it. After continuous withdrawal, late mean sender counts (hours 129–256) changed from 106.9 to 61.7. In the symbolic tissue they changed from 82.7 to 83.9. Late total secretion fell by 10.12 units per hour in the learned tissue, including 9.05 attributable to changing sender numbers in the symmetric decomposition of total release into cell count and per-cell release. Symbolic total secretion rose by 1.11. Thus a bud can lose height through a change in its spatial organization even when total population is sustained. The first revised equations exhibit that route; the larger learned population feedback remains unexplained.

With a quarter-strength broad cue retained in the shortage response, tall time was 1.5% learned and 10.9% symbolic. Withholding the cue only from intracellular supply gave 31.8% and 7.0%. Withholding it only from release gave 28.3% and 19.9%. Each store process matters on its own in the learned tissue; the symbolic correction relies predominantly on synthesis. With cues intact until hour 128, 45 learned buds and 17 symbolic buds were tall at the switch. Across these already-tall starts, intact versus late withdrawal gave 116 versus 51 tall hours out of the remaining 128 in the learned tissue and 95 versus 73 in the symbolic tissue. Timing, dose, store and population tests

The inherited death law also overestimated mean hourly risk on 4,237 attached, elevated cell observations (26.3% versus 5.0% learned). At fixed gradients, raising the short concentration directly turns the learned motor toward short-signal neighbors. The fixed-speed angular correction cannot reproduce that concentration response. These are measured limitations. Their quantitative contributions to the remaining gap in this controller require separate causal tests. Common-cell survival measurements · Steering and contact measurements

## Run the policy

Use the archived interpreter identified in the [reproduction instructions](README.md#reproducing-the-analysis). From this mechanism directory, a native simulation of the corrected equations is available through the normal replay command.

```sh
python replay.py --actor projected --seeds 2600 2601 2602 --full --out /tmp/corrected-buds
```

`corrected_policy.actions(obs, key, cell_type)` is the cell-level entry point. `replay.build_replay("projected", True)` runs it through the simulator. The CLI name `published` selects the historical symbolic controller, and `reference` selects the trained checkpoint. Historical analysis scripts calling the lower-level `replay.build("symbolic", ...)` retain their original actor.

```sh
python validate_corrected_policy.py rollouts --actor reference --actor corrected_policy:actions --start 2600 --count 64 --output /tmp/corrected-rollouts.json --replay-bank /tmp/corrected-replays.js
python validate_corrected_policy.py local --actor reference --actor corrected_policy:actions --start 2600 --count 64 --output /tmp/corrected-local.json
python validate_corrected_policy.py phenotypes --quarter-broad --actor reference --actor corrected_policy:actions --start 2600 --count 64 --output /tmp/corrected-phenotypes.json
```
