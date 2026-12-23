# Positional memory in extracellular marker fields

The canonical task asks a 91-cell sheet to maintain extracellular A on the left, B in the middle and C on the right. A linear D cue is present for the first 64 hours of a 256-hour episode. Training seed 1 of the width-0.25 variant scored 0.870 on 24 full-episode replays. The concentration controller scored 0.883 on the same worlds (paired difference +0.0124, 95% interval +0.0078 to +0.0170). The observed seed is the unit of mechanism inference. Canonical checkpoint and recipe

## How the bands persist

The cue seeds A, B and C in three adjacent bands. After withdrawal, cells replenish their dominant marker. The rise in C on the middle side of the interface sustains B, which separates A-producing cells from the right band. When slope sensing fails across the sheet, middle cells lose B and start relaying A. Incoming A can recruit C-dominant neighbors, which then release A themselves. Intact C sensing makes the right region harder to recruit. The combination explains why the right band can persist for many hours after cue withdrawal and then switch to A. [Executable rule](domains.py)

## From the cell rule to the tissue

Let \(c_j\) denote the local extracellular concentration in native field units and \(s=\partial_x c_C\) its axial derivative in concentration per unit length (display-horizontal, the second stored position component). At each hourly action, a cell with \(D>0.1\) chooses A if \(D>2/3\), B if \(8/15<D\le 2/3\), and C otherwise. After cue withdrawal it chooses the largest of \(c_A,c_B,c_C\), allowing B to compete only when \(s>0.025\). Ties go to the first eligible channel in A/B/C order. If this choice is C, the cell switches its program to A for the current hour with probability
\[
P_{C\to A}=\frac{1}{6}\frac{c_A}{\max(c_A+0.1c_C+4|s|,10^{-8})}.
\]
One uniform draw per cell and action uses the simulator's action key. The factor 1/6 is a maximum recruitment probability per hour, 0.1 is the relative concentration weight of C, and the length 4 converts an axial concentration gradient into a concentration difference over the patterned sheet. These are development-scale parameters for a functional reduction. Cells read neither their position nor a mask flag. The cell reads local measurements and inherits the simulator's initially empty extracellular fields and biochemical stores.

For selected marker \(j\), synthesis is \(p_j=\mathrm{clip}_{[0,1]}(k_j(1.12-c_j))\) with hourly gains \((0.22,0.22,0.48)\). Its export command is one, intracellular decay and uptake zero. Both unselected markers have zero synthesis and export, intracellular decay one, and uptake 0.65. Both surface production and decay commands are 0.5. The larger C gain compensates for its faster spatial transport. [Implementation and input columns](domains.py)

Writing \(I_j\) for the local program indicator, a coarse-grained field balance is

\[
\partial_t c_j \simeq D_j\nabla^2 c_j-\lambda_j c_j
+\rho I_j\,q_j(c_j)-\rho(1-I_j)u_j(c_j).
\]

Here \(\rho\) is local cell density, \(q_j\) is outward flux after store turnover and \(u_j\) is substrate-limited uptake. The simulator resolves the stores, deposition, uptake and transport. Free diffusion coefficients are (0.02, 0.02, 0.20) and free decay rates are (0.20, 0.02, 0.20) per hour for A/B/C. In a band interior with slowly varying stores, write the retained source as \(K_j(1.12-c_j)\) and local loss as \(L_jc_j\). The resulting fixed point is \(1.12K_j/(K_j+L_j)\), with restoring slope \(-(K_j+L_j)\). Thus a partial dilution that preserves local rank should recover. The approximation predicts the sign of recovery and does not estimate its hourly rate. In 16 held-out worlds, the immediate neural A/B/C deficits after 35% dilution were 0.23/0.28/0.17 units. By eight hours later all three mean deficits were below 0.01 units in magnitude. The symbolic tissue transiently overshot, particularly in B. A full erasure removes the extracellular rank information and exposes different contributions from retained stores and subsequent interactions.

Dilution also increased actual cellular export in a separate eight-world paired test (96401–96408). Over the first three hours the mean neural changes in export of the intended marker were +0.0135 for A, +0.0100 for B and +0.0038 for C in native amount per cell per hour. The respective 95% interval half-widths were 0.0014, 0.0011 and 0.0012. The symbolic increases were +0.0148, +0.0211 and +0.0222. Cells actively refill the fields, and the reduction overstates the C response.

On the middle side of a right-hand C source, diffusion and linear effective clearance give \(c_C(x)\propto\exp((x-x_b)/\ell)\), with \(\ell=\sqrt{D_C/\lambda_{\rm eff}}\). The positive axial slope therefore carries information about the adjacent domain. This planar approximation applies near the interior interface. It does not prescribe the slope at the curved tissue rim. In development world 94001 the 10th to 90th percentile of the late central axial C gradient was 0.20–0.70. Setting just that input to zero predicts loss of the central program independently of the measured B concentration.

## Evidence and counterexamples

We followed the nearest cell to each band center and its nearest living neighbor on an ordinary discovery reset. For example the center cell and its neighbor in world 94001 both started with zero marker fields. At hour 4 their B readings were 0.97 and 0.90. After withdrawal they still read B near one, while the cell closer to the C region read more C. In two development worlds removing contact sensing preserved 98% late accuracy. A local winner rule without directional sensing retained B when C was hidden. Challenging that alternative in the neural actor motivated the axial-slope test. These observations establish spatial and temporal order. The perturbations below test dependence.

| Perturbation | Neural middle correct | Symbolic middle correct | Neural right correct | Symbolic right correct |
|---|---:|---:|---:|---:|
| Intact | 92.3% | 100% | 97.0% | 100% |
| Hide axial C slope after cue removal | 2.9% | 0% | 24.3% | 17.0% |
| Dilute all three extracellular markers 35% once at hour 128 | 92.1% | 100% | 97.0% | 99.9% |
| Erase all three extracellular markers once at hour 128 | 69.1% | 33.3% | 97.8% | 99.2% |

Sixteen fresh paired worlds (95101–95116), hours 129–256. A correct cell has its intended marker at ≥0.5 and strictly above both alternatives. Hiding each marker's own mean and gradients after withdrawal also removed its corresponding band in both policies. Hiding A preserved neural B but erased symbolic B. Native task scores on these fresh worlds averaged 0.869 and 0.881. The result supports a functional explanation of extracellular positional memory and middle-band maintenance. The exact neural supply law, the full pattern of fallback choices, and independent reconstruction remain unresolved. Per-world data and intervals

## Why the right band fails late

The competing explanations were an immediate need for the slope in every C-producing cell and a delayed change in which marker reaches the right region. In discovery world 97201, right-band C averaged 0.94 at hour 65 after the whole-sheet mask. At hour 129 right-band A had risen to 0.55 while C was still 0.84. By hour 201 the regional means were 0.78 A and 0.05 C. Two neighboring right cells (slots 62 and 63, axial positions 5.45 and 5.21) still read C near one at hour 65, with A near zero. By hour 131 both sensed A (0.06 and 0.11) and their A synthesis commands exceeded 0.5. Realized A export in that masked right region rose from 0.01 to 0.11 per cell per hour between hours 65 and 129. Those traces motivated a test of whether A released upstream was necessary.

| Post-cue intervention | Neural right correct | Symbolic right correct |
|---|---:|---:|
| Intact | 95.4% | 99.8% |
| Mask right cells only | 96.5% | 99.7% |
| Mask middle cells only | 89.8% | 86.2% |
| Mask the whole tissue | 21.7% | 23.2% |
| Whole-tissue mask and block middle A export | 99.9% | 100% |

Sixteen held-out matched worlds (97701–97716), hours 129–256. Regional interventions track the cells in each region at reset. Accuracy is measured at their current positions. The rescue sets only the A-release action of the middle cohort to zero after hour 64. It restores right C even though middle B stays at 4.9% neural and 0% symbolic. The paired right-band rescue is +78.2 percentage points (95% interval 71.2–85.2) and +76.8 (68.9–84.7), respectively. A sham repeated action step agreed with the original masked simulation within 0.000004 on discovery world measurements. These experiments establish that middle-cell A export is necessary for the observed collapse in the globally masked assay. A local change in C regulation can still contribute to susceptibility.

For a C cell with roughly constant inputs over a few hours, the chance of at least one A-program action in \(n\) hours is \(1-(1-P_{C\to A})^n\). When A is absent the recruitment term vanishes. Releasing A in the middle raises this probability first for adjacent cells, and their own A export and clearance of C increase it for their neighbors. Restoring a measurable C slope reduces recruitment even when incoming A is present. The 16-world test verified the predicted delayed front and the source-block rescue. Both policies still had over 98% correct right cells at hour 80 under the whole-sheet mask. The median first hour below 50% right correctness was 149 for the checkpoint and 161 for the symbolic policy. The late right-band difference was +1.5 percentage points (paired 95% interval −8.5 to +11.5). Separate regions of the learned policy can implement other local responses. The stochastic formula and its absolute-slope term describe a sufficient controller, and the experiments do not identify an exact neural switching law.

## Objective and comparison

For a cell in target zone \(z\), instantaneous match is \(\exp[-\sum_j(c_j-\mathbf1_{j=z})^2/(3\times0.25)]\). The global reward is the live-cell average multiplied by \(\exp(-2f)\), where \(f\) is the fraction of comparable consecutive marker states crossing concentration 0.5. The individual term uses that cell's crossing fraction. The native persistence hook uses the recorded observation sequence. Accuracy and RMSE are post-step diagnostics.

The literature comparator retains cue thresholds and neighbor surface-ratio memory. Fixed release supplies calibrated for a flux objective overfilled the concentration fields. We rescaled each source by minimizing its squared extracellular target error on six separate calibration worlds (67101–67106). With no uptake or reporter sensing in that controller the fields scale linearly with source amplitude. The least-squares multiplier is \(\sum cy/\sum c^2\) for unscaled field \(c\) and target \(y\). On the 24 survey worlds the recalibrated comparator scored 0.670 with 69.9% late accuracy. Neural and symbolic accuracies were 95.2% and 100%, with mean per-world RMSE 0.197 and 0.176. The symbolic scores describe a single fixed local controller and do not quantify variation across training seeds. Calibration coefficients


## Replay settings

The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)).

Run `domain_concentration_replay.py` with `--out analysis_outputs/canonical_domains`. For each of neural, symbolic and literature use `--arm ARM --start 67201 --worlds 24 --conditions native`; include `late_C_slope` for the symbolic deletion. For neural and symbolic also run `--start 95101 --worlds 16 --conditions native late_A late_B late_C late_C_slope dilute erase`, then `--chemistry --start 96401 --worlds 8 --conditions native dilute --out analysis_outputs/canonical_domains/chemistry`. The six comparator calibration resets use `--arm literature --uncalibrated --start 67101 --worlds 6`. The stored gain equals the ratio of the summed `target_product` and `second_moment` outputs over all six worlds and 256 hours. The development trajectory probes use `--cells --start 94001 --worlds 2`.

For the regional confirmation, run `domain_right_band.py` for each of neural and symbolic with `--start 97701 --worlds 16 --conditions native mask_all mask_middle mask_right mask_block_middle_A --out analysis_outputs/domain_right_band/confirmation`. The discovery reset range was 97201–97203.

Run `domain_evidence.py` with the plotting environment to publish the four cohort records, source copies and intervention data. The standard supplement commands in the [figure README](../README.md) regenerate the scored filmstrip and pages. The historical flux controller remains [available separately](domains_flux_v4.py).
