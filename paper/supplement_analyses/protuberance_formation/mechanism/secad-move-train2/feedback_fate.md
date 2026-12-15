# How the long-range signal controls survival and sustained outgrowth

Growing cells contribute to the broad secD field. Its local level and slope affect survival in different ways. Lowering the sensed level spares cells where the two signal slopes weakly reinforce each other, while it kills additional cells where they strongly reinforce each other. Within hours the surviving tissue has changed which cells will face the next death decision. Spared cells accumulate, and subsequently far fewer deaths occur than one would predict by reading the altered decision on an undisturbed tissue. Weakening the sensed slope has a different immediate cost, concentrated in sparse and elevated cells. It depletes the founders whose survival depended on that slope. This limits further excess deaths but impairs sustained outgrowth. Over complete trajectories the native decisions keep the tissue between two observed failures, a full population with little sustained shape credit and a depleted population with short protrusions.

## A paired local-to-collective prediction

Let $d$ be secD concentration, $G=|\nabla d|$, $M=\nabla a\cdot\nabla d$, and $h(d)=32d^4/[(5+d)(10^4+d^4)]$. The local classifier specified in the existing analysis assigns cells with $h(d)M<\sqrt{10}G$ to the weak-coincidence class. Only the death decision receives the altered reading. Halving the secD vector also halves its dot and cross products and preserves the scalar levels. The physical fields, movement and other actions retain their native inputs at that decision. Subsequent tissue changes can affect every action.

At hour 96, the 32 untreated tissues contained 1,889 weak and 1,140 strong cells. Conditional rates from earlier seeds 256–287 predicted 1 weak and 151 strong deaths when the scalar was halved, compared with actual totals of 4 and 138. Native totals were 30 and 74. Halving the slope instead produced 221 and 84 deaths. In sparse cells with fewer than four other growing cells within 0.75 world units, slope halving took deaths from 31 to 101 out of 198. The paired risk difference was +35.4 percentage points [28.3, 42.6]. In more crowded cells the increase was +4.6 [3.5, 5.7]. In elevated cells more than 1.25 units above the base the increase was +22.0 points [19.3, 24.5], against +0.6 [−0.3, 1.6] in the basal region. These spatial variables describe the response. Cells receive the chemical readings.

A simple two-class survival calculation predicts attenuation of a sustained perturbation. If hazards $p_i$ remain fixed for one hour, with no additions to the cohort, the survivor-weighted hazard is $\sum_i p_i(1-p_i)/\sum_i(1-p_i)=\bar p-\operatorname{Var}(p)/(1-\bar p)$. A heterogeneous susceptible population therefore has diminishing mean risk under continued exposure. The full tissue also divides, moves and changes its chemistry. To test the consequence there, write $D(X,u)$ for the sum of sampled death decisions under reading $u$ on the sequence of positions, fields and living identities $X$. In hours 96–111 the native trajectory is $X_0$ and the trajectory with continuous altered sensing is $X_1$. Each fork shares random keys. The difference in total deaths is exactly

$$
D(X_1,1)-D(X_0,0)
= [D(X_0,1)-D(X_0,0)] + [D(X_1,1)-D(X_0,1)].
$$

The first term changes the reading on the native trajectory. The second measures what changing the trajectory does to the same altered decision. Prospective readings on a fixed trajectory can count repeated death commands for the same individual. The simulated rollout implements death only once per identity.

| Altered death input | Native deaths | Altered decision on native states | Actual deaths on altered trajectory | Direct change | Change through tissue states |
|---|---:|---:|---:|---:|---:|
| Half secD level | 52.44 | 69.81 | 42.94 | +17.38 [14.75, 20.06] | −26.88 [−29.25, −24.56] |
| Half secD slope | 52.44 | 141.91 | 63.78 | +89.47 [72.28, 107.03] | −78.12 [−93.97, −62.53] |

Scalar halving gives additional deaths on unchanged tissue in each of the sixteen hourly ensemble averages. Its realized total falls by 9.50 per episode [6.72, 12.47]. On the altered trajectory there are 1,021 weak-class cell-hours, compared with 925 normally. Native death readouts in that class rise from 13.09 to 60.19, of which the altered scalar decision executes 2.34. Each surviving founder present at hour 96 can be traced by its original life ID. Under slope halving, the altered-decision counts for founders that remain alive in only one fork are 82.59 on native trajectories versus 11.25 on altered trajectories. The difference of −71.34 accounts for most of the −78.12 state effect. Founders still alive in both forks contribute +5.97 to that difference and newborns contribute −12.75. Comparing founders avoids conflating cells that reused a slot or received an independently assigned post-fork identity.

## Sustained shape over 256 hours

Each intervention starts at hour 24. The chemical class is recalculated on each cell's actual observation each hour. Mean late height uses the final 64 hourly measurements of supported excess height. The mean v4 reward uses all 256 hours. The same 32 replay seeds run every arm.

| Perturbation | Mean v4 | Mean late height | Late mean height ≥3 | Final population |
|---|---:|---:|---:|---:|
| Native | 0.285 | 4.51 | 26/32 | 102.6 |
| Half scalar throughout | 0.206 | 1.41 | 1/32 | 128.0 |
| Half slope throughout | 0.207 | 1.20 | 1/32 | 58.0 |
| Half scalar only in weak class | 0.207 | 2.24 | 5/32 | 128.0 |
| Half scalar only in strong class | 0.291 | 5.33 | 32/32 | 118.4 |
| Half slope only in weak class | 0.224 | 2.20 | 13/32 | 68.1 |
| Half slope only in strong class | 0.226 | 2.04 | 8/32 | 71.0 |
| Half scalar and slope together | 0.215 | 3.74 | 30/32 | 128.0 |

The paired reward changes were −0.079 [−0.098, −0.060] for scalar loss and −0.078 [−0.098, −0.058] for slope loss. All 32 scalar-loss episodes reached supported height 3 at some point. Measuring just the peak would hide the loss of sustained shape. Halving the scalar in the strong class alone changed mean score by +0.006 [−0.016, +0.029]. The combined scalar and slope perturbation preserved their local ratio yet lowered v4 reward by 0.071 [0.052, 0.088].

## From secretion to a neighboring cell

At hour 96 interrupt one hour of secD release in the elevated sector containing the greatest number of growing cells. The pulse removed an average of 8.13 physical units from 18.4 actual emitters. At hour 97 both forks had the same positions, life IDs, short-signal concentrations and short-signal slope magnitudes. Among 573 surviving donor cells secD concentration and slope fell by means of 1.126 and 0.144. Among 267 surviving non-donor cells within 0.75 units of an emitter at hour 96, the level fell by 0.413 and the slope **rose** by 0.236. Three of these cells newly died, with no rescues. Among 1,374 surviving non-donors farther than 1.75 units, no death switched. Proximity is measured before movement and post-release fates are matched by living identity.

In replay 1507, recipient 5 was 0.397 units from the nearest affected donor, 168. It remained alive in both forks through hour 96. At hour 97 the patch interruption changed its secD level from 29.78 to 29.66, its secD slope from 4.27 to 4.32 and the dot product from 25.08 to 25.86. Its secA level was 2.77 in both forks. The cell died only after the patch interruption. This example is the first changed nearby recipient in increasing seed order. The entire patch was perturbed. The three affected neighboring decisions limit generalization from this single pulse.

Movie replay 3 provides an observational contrast. The first qualifying elevated death from hour 94 with a surviving neighboring cell within 0.55 was life 182 at hour 94, 0.474 from life 192. From hours 92–94 cell 182's secA fell from 1.13 to 0.89. Cell 192 survived through hour 97 as its secD slope rose from 4.73 to 5.97. Slot 10 was already occupied by a different life, 216, at hour 95. The matched source intervention above provides the causal evidence.

The uncertainty intervals use 20,000 bootstrap draws over 32 complete paired replay seeds, 1504–1535, of training checkpoint 2. The classifier describes a conditional sensitivity and gives a reduced mortality account. The observed survival filtering and opposite population failures do not establish a particular regulated set point or identify a unique neural rule. The selective and path comparisons reuse the same seeds for new measurements.

Per-seed trajectories and first-hour contrasts · Class-restricted perturbations · Hourly counterfactual readings · Founder partition · Physical patch tests and example identities · Paired summaries and intervals
