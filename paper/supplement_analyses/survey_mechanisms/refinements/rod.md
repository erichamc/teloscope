# How an established rod maintains its cell population

The neural colony maintains a rod by continuing to remove and replace cells after the first death pulse. The relative direction of the short-range A gradient and the longer-lived B gradient distinguishes two fate decisions. A positive A,B dot product favors division. A positive A,B cross product, a counterclockwise turn from rising A toward rising B, favors removal. The configuration of sources matters too. Assigning each living neural cell the tissue’s mean secretion commands reproduced much of the over-pruning and subsequent overgrowth.

## Why the preceding rule overshot

Its cells supplied four ligands at constant rates. A steep local loss of rapidly renewed support could activate death simultaneously in many cells. Once broad D fell below the sum of the support and threshold terms, the angular selector could no longer trigger appreciable death. Low B could still permit division. In hours 160–224 the preceding rule averaged 1.43 births and 0.04 deaths per hour. Neural tissue averaged 1.17 births and 1.05 deaths.

Two replacements tested this explanation in the revised tissue. Substituting just the preceding death decision reduced late deaths to 0.13/h and raised the hour-224 count from 46 to 125. Substituting just the preceding division decision gave 47 cells. Separately, replacing all secreted-ligand rate commands with the preceding constants, while retaining the revised fate decisions, left 24 cells at hour 160 and 98 at hour 256, versus 36 and 61 intact. The overshoot depended strongly on the death rule and the source dynamics around it.

## Evidence for gradient sensing

One neural trajectory illustrates how fate can differ between neighbors. In development world 85201, cell 134 died at hour 175 with an A,B cross product of +23.0. Cell 126, 0.96 world units away, sensed −28.2. It survived and divided five hours later. Its A,B dot product was +25.4 at hour 175. This pair illustrates local variation. The comparisons below use all eligible cells on 32 previously unused worlds.

During hours 160–224, death rates in neural tissue averaged 5.13% per hour for a positive A,B cross product and 0.56% for the opposite sign. Eligible cells became realized parents at 9.85% per hour for a positive A,B dot product and 0.13% otherwise. Both directions held in every world. The final symbolic rates were 2.7% versus 2.0% for death and 11.6% versus 2.0% for division. Comparisons match hour, radial annulus (0.55 units) and D level (bins of 2) within each world. Each stratum receives its smaller sign group’s exposure weight. Worlds have equal weight. Zero-length vectors are excluded.

We intervened only after hour 160. Reflecting B across A whenever A×B was positive eliminated counterclockwise turns at the death decision. Reflecting B across the line perpendicular to A whenever A·B was positive eliminated acute angles at division. Each edit preserves ligand levels and gradient magnitudes and updates every affected pair consistently. Each sham draws the same head from the ordinary observations using the same random stream as its intervention. All pairs had identical pre-intervention histories.

| Reflect the B gradient at one fate head | Neural change | Symbolic change |
|---|---:|---:|
| Death decision, deaths/h over the next 8 h | −1.06 [−1.21, −0.90] | −0.66 [−0.77, −0.55] |
| Death decision, cells at hour 224 | +37.4 [32.5, 42.4] | +14.8 [8.9, 20.6] |
| Division decision, births/h over the next 8 h | −0.54 [−0.66, −0.42] | −0.67 [−0.78, −0.56] |
| Division decision, cells at hour 224 | −14.0 [−16.7, −11.4] | −11.6 [−15.1, −8.1] |

Brackets give paired 95% Student intervals. A second diagnostic edited just the signed A,B feature at the relevant input, leaving other encoded terms fixed. This isolates the actor’s use of that feature, although the resulting input need not correspond to an actual arrangement of six vectors. Removing positive A×B this way added 41.5 neural cells at hour 224 and 4.6 symbolic cells. Removing positive A·B reduced neural births during the next eight hours from 1.02 to 0.01/h and reduced symbolic births by 0.80/h. The two tests agree about the sign of both effects. The reconstruction underestimates how strongly A×B selects neural deaths.

The cells supplying the fields also matter. With neural fate responses intact, homogenizing all twelve secreted-ligand production, release and intracellular decay commands across living cells at every step preserved each command’s instantaneous mean. Late neural deaths fell from 1.05 to 0.09/h, and the population reached 101 cells at hour 224. Reassigning intact twelve-command packets among living cells preserved even their joint distribution at each step. It still yielded only 0.25 deaths/h and 91 cells. Intracellular stores remained with their owners. These interventions identify a role for spatially assigned source activity. They preserve commanded rates at each encountered state. Realized flux and later populations can diverge. Removing A×B from the neural source heads alone reduced last-64-hour aspect from 1.86 to 1.45.

## Final local mechanism and operational specification

B persists longer than C. After neighboring cells are lost, a cell can therefore sense substantial B even as recent C support fades. The proposed thinning read increases both sensitivity to directional pruning and the extent to which angular geometry biases secretion. This supplies a local approximation to the transition from colony growth to continuing turnover. The neural assays establish the directional fate dependencies and spatial source effect. They do not identify the exact B-minus-C computation or its gains inside the network.

Write σ for the logistic function, Xᵢⱼ for ∇i × ∇j and Jᵢⱼ for ∇i · ∇j, using the registered simulator units. On every hourly decision the same cell computes

- Thinning read m = σ((B − 8C − 3)/2).
- Stress S = D − max(3.8C, 0.425B) − 4.8 − 0.35|∇A| + 0.22Xₐᵦ − 1.6Xᵦᴅ.
- Probability of death = 0.38 m σ(2S).
- Probability of proposing division = 0.005 + 0.975 σ((Jₐᴅ + 0.22Jₐᵦ − 0.4Xᵦᴅ − 0.5B + 4.6)/2).

For secretion let u = tanh((Xₐᵦ − 2Xᵦᴅ)/12). Interpolate the founder supply (0.54, 0.42, 0.50, 0.47) toward the following A, B, C and D production commands, with interpolation weight m.

- A = 0.48 + 0.07u + 0.07 tanh((|∇C| − 1)/0.65).
- B = 0.44 − 0.0525u.
- C = 0.48 − 0.035u.
- D = 0.49 + 0.05u + 0.055 tanh((C − 2.6)/1.1) − 0.04 tanh((D − 12)/3).

During establishment multiply each command by f + (1 − f)σ(2(B − 2.3)), using f = (0.035, 0.20, 0.04, 0.10). Release and intracellular degradation commands are 0.5. Surface production is zero, surface degradation is one. Independent Bernoulli draws supply the fate proposals. Native initialization, eligibility, 21-hour division refractory period, mechanics, intracellular stores, transport, source turnover and boundary conditions apply. The law reads no time or global shape. The parameters were calibrated during development on seeds 85301–85308 and 85401–85416. [Executable law](rod.py) · Frozen design

## What generalized

The following are means across 32 matched 256-hour worlds (85501–85532) for one neural checkpoint. The trough is the minimum recorded population from the center of each world’s strongest 12-hour death pulse through 48 hours later, bounded by the episode end. All three policies reached 128 cells before hour 128 in all worlds, and every intact population survived the full episode.

| Outcome | Neural | Preceding symbolic | Revised symbolic |
|---|---:|---:|---:|
| Center of death pulse, cohort median (h) | 139 | 126 | 124 |
| Post-pulse trough (cells) | 38.3 | 15.8 | 31.3 |
| Living cells at 160 / 224 / 256 h | 46 / 54 / 62 | 18 / 107 / 126 | 36 / 46 / 61 |
| Births / deaths per hour, 160–224 h | 1.17 / 1.05 | 1.43 / 0.04 | 1.03 / 0.86 |
| Axis ratio, final 64 h | 1.86 | 1.45 | 1.55 |
| Axis ratio, final 128 h | 1.78 | 1.59 | 1.49 |
| Largest connected group, final 128 h | 96.3% | 85.9% | 88.9% |
| Full-episode task score | 0.167 | 0.115 | 0.120 |

Across matched worlds the mean absolute error fell by 12.1 cells at the trough (95% interval 8.5–15.6), by 37.5 cells at hour 224 (29.3–45.7) and by 1.02 cells/h in net growth from hours 160–224 (0.91–1.13). Axis establishment remains less faithful. Deaths between hours 112 and 160 contributed +0.45 to shape along the eventual hour-160 axis, compared with +0.72 neural and +0.65 for the preceding rule. This retrospective decomposition follows identities through loss, motion and addition of daughters. The pulse occurs 15 hours early, and mean aspect across the final 128 hours fell despite better end-of-episode population maintenance. The revised score gain has a paired interval spanning zero. A blind independent reconstruction and transfer across training checkpoints remain untested.

On the separate 24-world manuscript survey cohort, neural and final symbolic mean axis ratios were 1.84 and 1.42 over the last 128 hours. Page 1 reports that cohort. Page 15 shows the fresh maintenance cohort. Survey PDF · [Earlier pulse study](rod_pulse.md)

## Replay settings

The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)).

Use replay.py for case 102 with start 85501, 32 worlds and a common raw output directory. Use the maintenance arm for the controller studied here. Run network and maintenance on every condition in [rod_results.py](rod_results.py), and pulse on native. Use --cells for network and maintenance native. Also run maintenance on pulse_death and pulse_birth to replace a single fate decision. The [gradient probes](rod_probes.py) specify the late interventions. Run rod_results.py with the raw directory to generate the world-level measurements and figure inputs. Rebuild the survey records and PDF according to the [figure instructions](../README.md).
