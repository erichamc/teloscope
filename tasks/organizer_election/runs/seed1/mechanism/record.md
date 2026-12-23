# Organizer election: a rule that protects incumbents the way the trained policy does

The task page of the previous rule ([organizer.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/organizer.py)) recorded four departures from the trained policy. This revision ([aligned_organizer_election.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_organizer_election.py)) answers them. It aligns the cell's responses and the effects of closed-loop cuts with the trained policy. It lowers the task score, for a reason that is identified below.

## What changed and why

| Change | Departure it answers | Source of the constants |
|---|---|---|
| Withdrawal reads the D slope against a threshold, not the slope divided by 1 + 3 D | At a slope of 0.08 the trained policy withdraws at 16% per hour at D = 0.1 and 13% at D = 0.7. The previous rule gave 56% and 19% | Logistic regression of the recorded withdrawal probability on slope and contact, 9,135 organizer-hours of development worlds 79301 to 79312: threshold 0.007 + 0.50 C, width 0.020 |
| The threshold rises with contact C, the surface ligand summed over touching cells | A newcomer given the incumbent's contact reading withdraws at 28% instead of 58% per hour. Holding contact at an incumbent's value lowers one-organizer niche-hours from 62% to 46% | Same regression |
| Non-organizers make surface ligand at 0.5 per hour and lose it at 0.55 − 0.43 S[(D + 2.6 g + 1.9 n − 1.47)/0.58]. Organizers make none | Neural non-organizers lose surface ligand at 0.46 per hour far from an organizer, 0.33 beside a young one and 0.11 beside an established one. Three inputs lower the loss: D level, D slope and one-sided contact n | Synthesis: recorded mean. Decay: least-squares fit to 0.5 × the trained policy's ratio of mean decay to mean synthesis over a probe grid of D level (0 to 0.6), D slope (0 to 0.3) and n (0.2, 0.9), rms error 0.005 per hour |
| Claim probability 0.0014 + 0.005/(1 + D/0.09) in place of 0.012/[1 + (D/0.14)³] | Neural claims fall from 0.41% to 0.26% per hour with D (other inputs as recorded), where the previous rule fell from 1.2% to 0.01% | Least-squares fit to the recorded claim probability by sensed D, 156,753 cell-hours of the development worlds |
| Non-organizers take D up at 0.43 and organizers not at all, in place of 0.02 for both | The D level fell from 0.51 to 0.20 across the ring under the previous rule and falls from 0.54 to 0.09 in the neural tissue | Recorded mean (non-organizers) and median 0.001 (organizers). An offline replay of the D field from the recorded releases and uptakes reproduces the neural readings exactly. In it an organizer uptake of 0.012 lowers the level at the organizer by 15% |

Constants were not set against the task score. Two alternatives were tried on development worlds and rejected on alignment, not on score. A withdrawal rule fitted to the one-input probes (threshold 0.065 + 0.36 C, width 0.037) lost established lone organizers at 4% per hour, where the trained policy loses them at 0.3 to 0.9%. Surface decay that read the D level alone raised an organizer's contact to 0.10 after 6 h and 0.15 after 15 h, where the trained policy reaches 0.16 and 0.25.

## Alignment of responses

Root-mean-square difference between the symbolic and neural mean responses, divided by the range of the neural response. Probes of [study_organizer_election.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_organizer_election.py) on recorded states of survey worlds.

| Response | Previous rule | Revised rule |
|---|---:|---:|
| Claim against D level, other inputs as recorded | 2.40 | 0.50 |
| Claim by D level over recorded states | 1.17 | 0.05 |
| Withdrawal against D slope, other inputs as recorded | 0.22 | 0.11 |
| Withdrawal by D slope over recorded states | 0.17 | 0.01 |
| Withdrawal against D slope at four D levels | 0.25 | 0.11 |
| Withdrawal against D level (absolute rms, per hour; the neural response is flat) | 0.15 | 0.00 |
| Withdrawal against contact (0.05 to 0.4), other inputs as recorded | 0.33 | 0.70 |
| Withdrawal by contact over recorded states | 0.17 | 0.01 |
| Withdrawal against D slope at three contacts | 0.20 | 0.19 |
| Surface decay against D level, D slope, one-sided contact | no term | 0.30, 0.21, 0.13 |
| Surface decay far from, beside a young and beside an old organizer | no term | 0.15 |
| D uptake of non-organizers against D level | 1.39 | 0.45 |

One response is worse. With every other input as recorded, the contact sum alone lowers neural withdrawal from 22% to 3% per hour between 0.05 and 0.3, and the revised rule's from 59% to 2%. The rule's contact term stands for everything the trained policy reads from contact. Replacing all contact features of a newcomer by the incumbent's lowers its withdrawal from 58% to 28% in the trained policy and from 56% to 24% in the rule.

## Alignment of cuts

Niche-hours with exactly one organizer on the survey's 24 worlds (%), and the change from the intact tissue of the same policy.

| Cut | Neural | Previous rule | Revised rule |
|---|---:|---:|---:|
| Intact | 62.0 | 58.7 | 52.3 |
| Organizers make no D | 22.9 (−39.0) | 3.4 (−55.3) | 18.3 (−34.0) |
| Organizer D × 0.5 | 51.7 (−10.3) | 45.9 (−12.7) | 43.9 (−8.5) |
| Organizer D × 2 | 66.7 (+4.8) | 55.7 (−3.0) | 57.0 (+4.7) |
| Slope hidden from withdrawal | 22.8 (−39.2) | 38.6 (−20.1) | 12.1 (−40.2) |
| Slope reading × 0.5 | 48.1 (−13.8) | 50.9 (−7.8) | 36.9 (−15.4) |
| Slope reading × 1.5 | 63.1 (+1.2) | 59.5 (+0.8) | 52.8 (+0.5) |
| Slope reading × 2 | 53.1 (−8.9) | 60.7 (+2.0) | 48.3 (−4.0) |
| Slope reading × 3 | 38.4 (−23.6) | 53.2 (−5.4) | 35.5 (−16.8) |
| D hidden from claims | 57.4 (−4.5) | 44.5 (−14.1) | 51.0 (−1.3) |
| Contact held at an incumbent's value | 46.1 (−15.8) | 58.7 (0, no term) | 37.5 (−14.8) |
| Non-organizers blind to organizers (surface actions) | 44.5 (−17.4) | 58.7 (0, no term) | 31.1 (−21.3) |
| Non-organizers take D up at 0.02 | 4.4 (−57.6) | 58.7 (0, its own value) | 70.0 (+17.7) |

The last cut is not reproduced. Neural non-organizers release D at 0.22 per hour and take it back up, so lowering their uptake floods the tissue. The rule's non-organizers release 0.005.

## Tissue

| Quantity (survey worlds) | Neural | Previous rule | Revised rule |
|---|---:|---:|---:|
| Empty, one, crowded niche-hours (%) | 20, 62, 18 | 23, 59, 18 | 22, 52, 26 |
| One organizer, first 96 h and later (%) | 61, 63 | 60, 57 | 60, 45 |
| Hours to the first organizer | 9.3 | 4.1 | 11.4 |
| Fill, rival, loss, repair (% per h) | 9.2, 5.3, 1.8, 15.7 | 8.9, 5.0, 2.6, 14.8 | 7.6, 5.7, 2.3, 10.6 |
| Newcomer withdraws in the first hour of a tie (%) | 57 | 29 | 61 |
| Ties won by the incumbent | 228 of 253 (90%) | 195 of 233 (84%) | 224 of 238 (94%) |
| D at the organizer and on the far side of the ring | 0.54, 0.09 | 0.51, 0.20 | 0.54, 0.11 |
| Contact of a lone organizer at 1, 8 and 40 h | 0.09, 0.18, 0.30 | no surface ligand | 0.08, 0.19, 0.28 |

The revised tissue matches the neural one for the first 96 hours and then falls behind. A newcomer on the far side of the ring that survives its first hours gains ligand-rich neighbors of its own, and the two organizers hold each other's place. The trained policy samples every action each hour, so the contact and slope read by settled organizers vary (standard deviation of contact 0.05, against 0.005 under the rule), and such pairs are broken up sooner. In far ties the neural newcomer withdraws at 8% per hour in hours 5 to 8 and the rule's at 4%. A deterministic rule does not reproduce this.

## Scores

Native task score. Differences are paired by world, with 95% Student intervals. The candidate was frozen before the survey worlds were scored.

| Worlds | Neural | Previous rule | Revised rule | Revised − neural | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, 79301 to 79312 | 0.591 | 0.603 | 0.418 | −0.173 [−0.346, −0.000] | −0.186 [−0.326, −0.046] |
| Survey, 67201 to 67224 | 0.603 | 0.566 | 0.509 | −0.094 [−0.189, +0.000] | −0.057 [−0.127, +0.013] |

| Endpoint (survey worlds) | Neural | Previous rule | Revised rule |
|---|---:|---:|---:|
| Niche-hours with exactly one organizer (%) | 62.0 | 58.7 | 52.3 |
| Empty niche-hours (%) | 19.6 | 23.0 | 22.0 |
| Longest single-organizer tenure (h, mean of two niches) | 40.7 | 38.6 | 36.2 |

The two cohorts disagree in size: the deficit against the previous rule is 0.19 on the development worlds and 0.06 on the survey worlds. Twenty-four further worlds (79313 to 79336), run for diagnosis with the constants before rounding, gave 0.566 neural, 0.556 previous and 0.495 revised. Across cohorts the revised rule scores about 0.08 below the previous rule. The loss buys a rule whose incumbent protection, claim rate, D profile and responses to cuts are those of the trained policy.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 014). The measurements shown on the task page are in [014.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/014.json) and [014_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/014_worlds.csv), and [task_organizer_election.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_organizer_election.py) draws the page from them. The probes and interventions are defined in [study_organizer_election.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_organizer_election.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
