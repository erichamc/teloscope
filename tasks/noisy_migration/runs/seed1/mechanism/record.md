# Noisy migration: alignment of the symbolic rule with the neural policy

**Result: the published rule is unchanged.** Three kinds of revision were tested. Each corrects a measured response of the cell and each leaves a tissue that travels at half the speed or less. The tests also showed that the neural policy steers in a way that no compact rule tested here reproduces: it reads the D gradient for steering along one axis of the arena only. No candidate file is kept. The axis finding is shown on the task page (panels H and N, notes) and in the limits of the [mathematical section](../../../../../paper/supplement_analyses/survey_mechanisms/math/noisy_migration.md). The hooks, the probes and the three main candidates are in [align_noisy_migration.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/align_noisy_migration.py).

Units: cells near the source is the share of cells within 2 length units, hours 129 to 256. Development worlds are seeds 79301 to 79312 and survey worlds 67201 to 67224 (67201 to 67212 for cuts). Intervals are 95% Student intervals over worlds.

## Departures and their class

| Departure | Class | Evidence |
|---|---|---|
| Steering saturates in the rule (half-saturation 0.025 for D) and is graded in the neural policy | Shape | Panel H. Stronger uptake fails in the neural tissue (21% at 10 times) and not in the rule (99 to 100%) |
| The rule steers on B as strongly as on D | Gain | Without the D gradient: neural 16 to 19%, rule 72 to 74% |
| D uptake is closed more often in the neural policy (37% against 23% at no source evidence) | Threshold | Panels C, D. D level in the tissue 0.91 against 0.55, net D release of rear cells 0.043 against 0.007 |
| The neural policy steers on the D gradient along x only | Rule term that the neural policy lacks (along y) | New, below |
| Neural velocity along y follows the number of touching cells and the D level | Response that the rule lacks | New, below |
| Neural D uptake reads the y component of the D gradient | Response that the rule lacks | New, below |
| Neural 84 to 86% near the source, rule 96 to 98% | Follows from the two rows above | 13.5% of neural cells end beyond 2 units. Of these 94% never arrived and 94% lie on the +y side of the source |

## What the neural policy does that the page does not yet say

Probes use the page's 2,000 recorded cell states (six draws). The response is the part of the mean velocity that reverses with the imposed input.

| Imposed input | Neural velocity along x (input along x) | Neural velocity along y (input along y) |
|---|---:|---:|
| D gradient 0.6 per length | 0.077 | 0.010 |
| B gradient 0.6 per length | 0.025 | 0.009 |
| Contact direction 1 | −0.044 | −0.025 |

A least-squares fit of v = v0 tanh(a ∇D + b ∇B − k c) to the neural command on 43,008 recorded states (12 development worlds, hours 17 to 128) gives a = 1.13, b = 0.12, k = 0.48 along x (R² 0.64) and a = 0.09, b = 0.10, k = 0.04 along y (R² −0.01). With every direction hidden, a neural cell that touches no other cell commands +0.034 per hour along y and one that touches others commands −0.064. The share of D uptake commands below 0.06 falls from 78% to 47% to 15% as the imposed y gradient of D goes from −0.6 to 0 to +0.6 (x gradient: 41%, 47%, 38%). This is a larger range than source evidence gives (37% to 74%).

| Neural tissue, input hidden | Development worlds | Survey worlds |
|---|---:|---:|
| Nothing | 86 (81 to 91) | 84 (79 to 88) |
| D gradient, from steering | 16 (−1 to 33) | 19 (3 to 35) |
| x component of the D gradient, from steering | 21 (2 to 40) | 21 (2 to 39) |
| y component of the D gradient, from steering | 81 (75 to 88) | 83 (78 to 88) |
| B gradient, from steering | 85 (78 to 91) | 84 (77 to 92) |
| Contact direction, from steering | 88 (83 to 93) | 87 (83 to 92) |
| Contact sum, from steering | 50 (31 to 68) | 58 (42 to 74) |
| y component of the D gradient, from B and D uptake | 66 (56 to 76) | |
| y components of the B and D gradients, from all chemistry | 56 (49 to 63) | |
| x components of the B and D gradients, from all chemistry | 87 (82 to 92) | |

Without the D gradient the neural group moves +2.7 length units along y and −1.3 along x between hours 16 and 96, whatever the position of the source. The neural policy therefore climbs the D gradient directly along x. Along y it drifts toward +y when alone and toward −y when in contact, and the y gradient reaches the motion through D uptake and the local D level.

## Candidates

All constants came from probed responses of the neural policy. None was tuned on the score.

1. **Graded steering.** v = v0 tanh(1.13 ∇D + 0.12 ∇B − 0.48 c) on both axes, the fit to the neural x command. Chemistry unchanged.
2. **Graded steering, contact term as published** (k = 0.04/0.15 = 0.27). The probe of the contact direction supports this value (table below), not 0.48.
3. **D uptake refitted** to the neural D uptake on the probe states (switch parameters 0.12, 0, 0.185, 0.473, 1.384, −1.69, 2.95, 0, 2.233. Rms error 0.14 to 0.015). Steering unchanged.

Response alignment (rms difference from the neural response divided by its range). Uptake responses are unchanged by candidates 1 and 2.

| Response | Published | 1 | 2 |
|---|---:|---:|---:|
| Velocity x against D gradient x (panel H) | 0.45 | 0.03 | 0.03 |
| Velocity x against B gradient x | 0.62 | 0.13 | 0.13 |
| Velocity y against D gradient y | 4.55 | 1.57 | 1.63 |
| Velocity y against B gradient y | 1.99 | 0.01 | 0.02 |
| Velocity x against contact direction x | 0.10 | 0.12 | 0.07 |
| Velocity y against contact direction y | 0.09 | 0.46 | 0.13 |
| D uptake closed against source evidence, against D | 0.33, 0.57 | same | same |
| B uptake closed against source evidence, against D, against B | 0.08, 0.16, 0.11 | same | same |

Tissue, development worlds.

| Quantity | Neural | Published | 1 | 2 | 3 |
|---|---:|---:|---:|---:|---:|
| Cells near the source (%) | 86 | 96 | 74 | 56 | 69 |
| Half of the cells near (h) | 69 | 107 | 144 | 176 | 162 |
| Group speed, hours 32 to 96 (per h) | 0.028 | 0.020 | 0.014 | 0.010 | 0.011 |
| Share of the command that moves the group | 0.59 | 0.33 | 0.84 | 0.66 | 0.24 |
| D level, B level | 0.91, 0.69 | 0.55, 0.29 | 0.51, 0.25 | 0.50, 0.22 | 0.88, 0.06 |
| Score (replay) | 0.442 | 0.433 | 0.359 | 0.312 | 0.343 |

Cuts, development worlds, cells near the source (%).

| Condition | Neural | Published | 1 |
|---|---:|---:|---:|
| B, D uptake × 0.1, × 3, × 10 | 47, 58, 21 | 16, 99, 99 | 9, 63, 35 |
| No D gradient, no B gradient | 16, 85 | 74, 86 | 18, 61 |
| Uptake blind to A | 4 | 6 | 3 |
| Uptake reads D = 0.15, D = 1.9 | 10, 61 | 52, 75 | 14, 36 |
| B uptake reads B = 0 | 84 | 95 | 70 |
| No uptake of A | 67 | 53 | 38 |
| Uptake commands swapped | 19 | 3 | 5 |
| A reading × 0.25, × 8 | 50, 62 | 46, 90 | 9, 90 |
| No contact direction | 88 | not run | 24 |

Scores of candidate 1 on the native task score, with paired differences.

| Worlds | Neural | Published | 1 | 1 − neural | 1 − published |
|---|---:|---:|---:|---:|---:|
| Development, 12 | 0.441 | 0.435 | 0.359 | −0.081 (−0.109 to −0.053) | −0.075 (−0.089 to −0.061) |
| Survey, 24 | 0.443 | 0.447 | 0.377 | −0.066 (−0.085 to −0.047) | −0.070 (−0.076 to −0.064) |
| Survey: cells within two units, final 128 h (%) | 86.5 | 98.4 | 80.6 | −5.9 (−10.3 to −1.6) | −17.8 (−20.1 to −15.6) |
| Survey: distance to source, final 128 h | 1.55 | 1.03 | 1.42 | −0.13 (−0.30 to +0.04) | +0.38 (+0.34 to +0.43) |

## Why none was accepted

Candidate 1 answers the two departures it targets: it fails under stronger uptake and without the D gradient, as the neural tissue does. It was rejected for three reasons. Its contact gain of 0.48 comes from the regression and overstates the neural response to a contact direction, most of all along y (0.09 to 0.46), and its tissue depends on that term (24% without the contact direction, neural 88%). With the contact gain that the probe supports (candidate 2) 56% of cells are near the source and half-arrival takes 176 h, against 69 h in the neural tissue and 107 h under the published rule. A matched test also became worse (A reading × 0.25: neural 50%, registered 46%, candidate 9%). Candidate 3 moves the D level and the release of rear cells toward the neural tissue, but D reopens B uptake and B collapses (level 0.06, neural 0.69).

Further variants, run once on development worlds and not kept: both uptake switches refitted (66%), refitted switches with graded steering (39 to 40%), graded steering with a contact-dependent gain (78%, half-arrival 139 h), and the anisotropic motor of the neural policy (x climbs the D gradient at 1.3 to 1.7, y follows 0.23 − 0.39 contact sum − 0.13 D) with and without the y gradient on D uptake (11 to 15%). Removing only the B term of the registered steering gives 84% and half-arrival 137 h (the page's cut without the B gradient).

The published rule moves fast for reasons that the neural policy lacks (saturating steering, the B gradient). The neural policy moves fast for reasons that the rule lacks (the drift along y that contact and the D level reverse, D uptake that reads the y gradient, a looser group). Removing the first without adding the second leaves a slow tissue, and the second did not transfer onto the rule's chemistry. The archived module swaps point the same way: exchanging the complete chemistry or the complete motor between the policy and an earlier version of the rule left 31% and 40% of cells near the source.

## Evidence included here

The measurements shown on the task page are in [109.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/109.json) and [109_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/109_worlds.csv), and [task_noisy_migration.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_noisy_migration.py) draws the page from them. The probes and interventions are defined in [study_noisy_migration.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_noisy_migration.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
