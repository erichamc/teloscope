# Rod growth: the division decision aligned with the trained policy

The symbolic policy of rod growth was revised so that its division decision responds as the trained (neural) policy does. Death and ligand production are unchanged from [rod_gradient.py](rod_gradient.py). [Policy](aligned_protuberance_formation.py) · [Fit of the constants](../pages/analysis/fit_protuberance_formation.py) · [Task page](../pages/task_protuberance_formation.py) · [Mathematical section](../math/protuberance_formation.md)

## What changed and why

Write σ for the logistic function, A·B and B·D for the dot products of the A and B gradients and of the B and D gradients, b and g for the sizes of the B and D gradients, and B, C for levels.

- Previous: p(divide) = (0.13 + 0.87m) [0.005 + 0.975 σ((0.35 A·B + 1.1(b − 7g + 5) − 2)/2)], with m = σ((B − 8C − 3)/2).
- Revised: p(divide) = σ(0.12 A·B − 0.071 B·D + 0.115 b − 0.103 B − 0.256).

Each difference answers a response measured on the neural policy (6,000 recorded states, one sensed input replaced, exact probabilities).

| Departure of the previous rule | Class | Neural response | Previous rule | Revised rule |
|---|---|---|---|---|
| Division against the B level | opposite sign | 72% at B = 8, 25% at B = 44 | 11%, 79% | 63%, 23% |
| Division against the A gradient size | response the rule lacked | 0.5% at 0, 73% at 7 | 54%, 65% | 5%, 69% |
| Division against the D gradient size | gain | 55% at 0, 23% at 5 | 77%, 10% | 53%, 20% |
| Division against the B gradient size | gain | 3% at 0, 63% at 24 | 7%, 77% | 6%, 63% |
| Division against the C level | gain | 47% at 0.5, 33% at 6 | 79%, 10% | 41%, 41% (no C term) |

The constants are a maximum-likelihood logistic fit to the exact division probability of the neural policy on 80,000 states: 20,000 recorded states from each of the neural tissue and the tissue of the previous rule (worlds 67201 to 67212, hours 24 to 255), each used as recorded and with every level (×0.8 to 1.2), gradient size (×0.7 to 1.4) and gradient direction (turned with a standard deviation of 40°) perturbed. The fit explains 88% of the deviance of the neural probability on the recorded states of either tissue and 70% and 63% on the perturbed states. The previous division rule explains none (its cross-entropy exceeds that of a constant on all four sets). The constants were fixed before any tissue was simulated. The states come from the survey's first 12 worlds, as the page's response probes do. No constant was set from a score.

## Alignment of responses

Root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response. The death responses are unchanged because the death rule is unchanged.

| Sensed input | Death, previous = revised | Division, previous | Division, revised |
|---|---:|---:|---:|
| D level | 0.51 | 0.82 | 0.36 |
| C level | 0.35 | 1.61 | 0.33 |
| B level | 0.51 | 0.89 | 0.08 |
| A level | 0.42 | 3.84 | 0.37 |
| A gradient size | 0.21 | 0.40 | 0.08 |
| B gradient size | 0.36 | 0.31 | 0.05 |
| D gradient size | 0.49 | 0.46 | 0.06 |
| Turn from A gradient to B gradient | 0.55 | 0.40 | 0.30 |
| A gradient size at B gradient 4 / 16 | 0.48 / 0.38 | | |

The neural division proposal against the A level, the D level and the contact imbalance spans 6, 24 and 0.4 percentage points. The revised rule reads none of the three.

## Alignment of closed-loop cuts

Twelve matched worlds (67201 to 67212), the named input changed at the named decision from hour 0. Late means hours 193 to 256.

| Cut | Outcome | Neural | Previous | Revised |
|---|---|---:|---:|---:|
| None | Late cells | 59 | 43 | 36 |
| D halved at death | Late cells | 128 | 128 | 128 |
| D ×0.9 / ×1.1 at death | Late cells | 76 / 35 | 64 / 36 | 57 / 34 |
| C halved at death | Cells at 128 h (intact 127 / 128 / 119) | 34 | 61 | 59 |
| A gradient ×0.5 / ×1.5 at death | Late cells | 97 / 38 | 128 / 35 | 127 / 39 |
| B gradient ×0.5 / ×2 at death | Late cells | 28 / 72 | 35 / 126 | 46 / 112 |
| Turn removed at death | Late aspect (intact 1.89 / 1.82 / 1.80) | 1.36 | 1.48 | 1.49 |
| Alignment removed at division | Births per hour, 160–255 h (intact 1.36 / 1.46 / 1.10) | 0.51 | 0.49 | 0.42 |
| Alignment removed at division | Hour the colony fills (intact 96 / 88 / 70) | 102 | never (55 cells at 128 h) | 131, in 8 of 12 worlds |
| B level ×0.5 / ×2 at division | Hour the colony fills | 85 / 114 | not run | 69 / 86 |
| A gradient size shuffled at death from 160 h | Link deaths per hour, 160–223 h (sham → shuffled) | 1.12% → 1.92% | 2.16% → 3.36% (archived, other worlds, matched links) | 1.89% → 2.80% |
| A gradient size shuffled at death from 160 h | Cells in largest group, 160–223 h | 92.9% → 87.3% | 92.0% → 80.9% (archived) | 88.2% → 74.3% |

The shuffle rows use 24 worlds (67201 to 67224) and all links for the neural and revised columns.

No cut changes direction. Removing alignment at division no longer stops the colony from filling, as it did under the previous rule and does not in the neural tissue.

## Scores and tissue

Task score and the endpoints of the overview page (final 128 h), means over worlds. Differences are paired by world, with 95% Student intervals.

| | Neural | Previous | Revised | Revised − neural | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development worlds 79301–79312, score | 0.153 | 0.134 | 0.142 | −0.011 [−0.033, +0.011] | +0.009 [−0.003, +0.021] |
| Survey worlds 67201–67224, score | 0.167 | 0.139 | 0.148 | −0.019 [−0.040, +0.002] | +0.009 [−0.003, +0.022] |
| Survey: tissue length (world units) | 7.01 | 6.29 | 6.95 | −0.06 [−0.54, +0.43] | +0.66 [−0.04, +1.36] |
| Survey: long-to-short axis ratio | 1.84 | 1.61 | 1.77 | −0.07 [−0.25, +0.11] | +0.16 [+0.02, +0.31] |
| Survey: living cells | 61.9 | 63.2 | 53.1 | −8.8 [−12.1, −5.6] | −10.1 [−13.0, −7.2] |
| Survey: cells in largest group (%) | 93.9 | 93.8 | 88.0 | −5.9 [−11.2, −0.5] | −5.8 [−10.8, −0.8] |
| Survey: span of the available chord (%) | 63.0 | 56.9 | 63.3 | +0.4 [−4.3, +5.1] | +6.4 [−0.3, +13.2] |

The candidate was chosen and frozen on the development worlds and scored once on the survey worlds. The two cohorts agree. Length, axis ratio and span move to the neural values. Over hours 193 to 256 the axis ratio is 1.94 (neural 1.95, previous 1.75). The population moves away from the neural tissue: the revised tissue fills the world at 71 h (neural 96 h, previous 88 h), falls to 28 cells after the pulse (neural 41, previous 29), holds 41 cells late (neural 60, previous 44), and keeps 82% of its cells in one group late (neural 94%, previous 93%).

The faster growth is a property of the fields, not of the division decision. Over hours 16 to 80, cells that are free to divide (21 h since their last division) propose at 0.39 per hour in the revised tissue, against 0.07 in the neural tissue. Evaluated on the same recorded states, the neural policy would propose at 0.35 in the revised tissue (rule 0.38), at 0.56 in the tissue of the previous rule (revised rule 0.60, previous rule 0.11) and at 0.07 in its own (revised rule 0.13). In the neural tissue the cells that are free to divide sit in shallow A gradients (size 1.2 against 2.9 in the revised tissue). The source rule, which was not revised, builds steeper A gradients in the interior of the colony. Late turnover per cell is closer to the neural tissue than before (deaths 2.9% per cell-hour against 3.4% previously and 2.1% neural, births 2.8% against 3.0% and 2.5%), but deaths still exceed births where the neural tissue regrows.

## What was tried and not adopted

All on the development worlds, 12 worlds each, with the revised division decision unless stated. Score differences are against the previous rule.

| Candidate | Result | Score difference |
|---|---|---:|
| Death as one logistic in D, C, B, A×B, B×D and B·D fitted to the neural policy (B level then lowers death) | Cells die in the first hours, colony lost | −0.114 |
| The same times the previous D gate | Axis ratio 1.25, 77% in one group, trough 16 cells | −0.046 |
| The same with ten terms (A level and three gradient sizes added) | Axis ratio 1.55, length 4.5 against 6.3 | −0.033 |
| Previous death rule without the thinning factor m (removes the B level from death) | Axis ratio 1.49, length 4.6 | −0.021 |
| m reading C only (B fixed at 26 or 30) | Axis ratio 1.29 and 1.49 | −0.027, −0.020 |
| m reading C only, death times a factor that falls with the B level (neural slope) | Axis ratio 1.14, 77 cells | −0.034 |
| Previous death rule times that factor | Axis ratio 1.49, 88 cells | +0.009 |
| m refitted to the neural policy inside the previous death rule | The fitted weight of B stays positive (+0.37 to +0.48) | not run |
| Contact gate removed from death, or its floor raised to 0.5 | 71% and 74% in one group | −0.004, −0.016 |
| Production bias on the turn weakened or removed | 82%, 77%, 69% in one group | +0.005, −0.012, −0.018 |

The death decision of the neural policy is close to all or none: among recorded cells of the neural tissue from hour 128, four fifths of the expected deaths fall on cells with a death probability above one half, and perturbing every level by up to 20%, every gradient size by up to 40% and every gradient direction by about 40° raises the mean death probability from 1.8% to 22% per hour. No compact function tried reproduces both the recorded states and the perturbed ones.

## Departures that remain

- Death rises with the B level in the rule (0.04% at B = 8, 3.9% at B = 44) and falls in the neural policy (56%, 0.6%).
- The rule gates death by contact imbalance. The neural policy reads it weakly (death 2.4% to 3.6% over the range).
- The neural death response to D and to the turn does not level off (93% at D = 22, 62% at a clockwise turn of 90°). The rule levels off near 3% and 5%.
- The neural policy lowers death as the A level rises (18% to 0.9%). The rule does not read the A level.
- The neural division response to the turn peaks 30° clockwise of alignment. The rule's is symmetric about alignment.
- The source rule builds steeper A gradients inside the colony than the neural sources do, so the tissue grows faster (above).
- Tissue: a deeper trough, fewer late cells and more fragments than the neural tissue (above).

## Reproduction

```sh
cd paper/supplement_analyses/survey_mechanisms
P=../../../../biomarl/.venv/bin/python; RAW=../../../../biomarl/analysis_outputs/survey_mechanism_pages/protuberance_formation
$P pages/tools/sim.py protuberance_formation --study pages/analysis/fit_protuberance_formation.py --probe --out $RAW/aligned/fit      # the five constants
$P pages/tools/score.py protuberance_formation --policy refinements/aligned_protuberance_formation.py --start 79301 --worlds 12 --out $RAW/aligned/dev/final
$P pages/tools/score.py protuberance_formation --policy refinements/aligned_protuberance_formation.py --out $RAW/aligned/score        # survey worlds
```

The fit reads the neural replays in `$RAW` and the replays of the previous rule in `$RAW/aligned/previous_rule` (the symbolic arm of the page commands run with `--policy refinements/rod_gradient.py`). The page commands are in the docstring of [task_protuberance_formation.py](../pages/task_protuberance_formation.py). Until the policy is registered in `refined_replays.json`, pass `--policy refinements/aligned_protuberance_formation.py` to them.

## Reader test

One naive reader (Claude Opus, medium effort) read both sheets of the revised page and the legend. The reader named all seven interactions correctly, including the two that changed (the A gradient along the B gradient permits division, a high B level lowers it), read the new panels I and P as intended with high confidence, and read panel W as the model and the symbolic tissue filling the world earlier than the neural tissue. Open points, none introduced by the revision except the last two: the units of gradient sizes, the non-monotonic turn response in panel G, how one axis is chosen, the undrawn B-level term of death, the shared letter of the two plots of panel Q, and the tight spacing of numeral 7 in panel B. No change was made after the test.
