# Stem proportioning: a fast inhibitor aligns the rule with the trained policy

Policy: [aligned_stem_proportioning.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_stem_proportioning.py). It replaces an earlier rule for Stem proportioning.

## What was wrong

The task page found every interaction of the earlier rule in the trained policy, and one difference in the tissue with no identified cause: after the loss of half its terminal cells the neural tissue regained half of the loss in 39 h and the symbolic tissue in 65 h. The cause is an input that the earlier rule did not have.

- The neural division command reads ligand C. C diffuses like D (0.2 length² per hour) and is cleared ten times faster than B and D (0.2 against 0.02 per hour), so it is local (range 1) and follows its sources within about 3 h. Every neural cell releases it (0.16 to 0.31 per hour). The earlier rule released no C and read none.
- Open loop, on 18,000 recorded stem states of 12 native worlds: the division logit of mature stems falls by 2.3 per unit of C and by 2.4 per unit of D. C at mature stems is 1.9 (standard deviation 0.6).
- Closed loop, 12 worlds: hiding C from the division command raises the neural tissue from 95 to 127 terminal cells. Stopping C release by all cells raises it to 127.
- After the loss of half the terminal cells, C at neural stems falls from 2.10 to 1.38 within 16 h, when D has fallen from 12.9 to 11.4 and B from 39.7 to 35.8. Holding the C read by division at 2 from the hour of the loss lengthens the half-recovery time of the neural tissue from 39 to 59 h.
- The neural policy also reads contact and ligand A as weaker fast inhibitors. Holding either alone does not slow recovery (44 h each, against 42 h, 6 worlds). Holding C, A and contact together gives 79 h. Hiding A from division adds 16 cells and hiding contact adds 1. They are left out of the rule.

## What changed

| | Earlier rule | Aligned rule | Source of the constants |
|---|---|---|---|
| Division probability | σ[(2.35 + 0.235 B − D)/(0.50 + 0.006 B)] | σ[(4.4 + 0.235 B − D − 0.9 C)/(0.28 + 0.007 B)] | Least-squares fit to the neural division probability on 72,000 recorded stem states with B, C and D each replaced by the value of another recorded state (fit 4.38, 0.92, 0.275, 0.007, with 0.235 held at the bath value; free, it fits 0.233) |
| Supply of C | none | synthesis, degradation, export interpolated in D like B and D: stem (0.53, 0.42, 0.58) to (0.47, 0.50, 0.56), fate 1 (0.50, 0.55, 0.42) to (0.40, 0.52, 0.36), fate 2 (0.53, 0.50, 0.54) to (0.48, 0.45, 0.49) | Mean native commands in hours 0–63 and 256–511 of the 12 recorded worlds, the statistic the earlier rule uses for B and D |
| Renewal, fate choice, supply of B and D | unchanged | unchanged | |

At the C of mature tissue (1.95) the new threshold is D = 2.6 + 0.235 B, against 2.35 + 0.235 B. The earlier rule's width was measured across stems in a bath and included their spread in C. No constant was tuned against a tissue quantity or the score.

## Alignment before and after

Responses: root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response (`pages/analysis/study_stem_proportioning.py`, probe).

| Response | Earlier rule | Aligned rule |
|---|---:|---:|
| Division against B, mature stems | 0.020 | 0.013 |
| Division against D, mature stems | 0.047 | 0.019 |
| Division against C, mature stems | 0.348 | 0.057 |
| Division on the grid of imposed B and D, open loop | 0.048 | 0.036 |
| The same against the audit's bath assay (closed loop) | 0.040 | 0.041 |
| Renewal against D, founding stems | 0.166 | 0.166 |
| Supply of B against D, terminal cells | 0.141 | 0.141 |
| Supply of C against D, terminal cells | 3.66 (no supply) | 0.144 |
| Supply of D against D, terminal cells | 0.134 | 0.134 |

Cuts and tissue quantities: 12 matched worlds (seeds 67201 to 67212), mean terminal cells over hours 384 to 511 unless stated. The earlier rule ignores C, so cuts of C leave it at its native value.

| Cut or quantity | Neural | Earlier rule | Aligned rule |
|---|---:|---:|---:|
| Native | 95.2 | 92.4 | 91.9 |
| Division reads no B | 21.3 | 14.9 | 17.1 |
| Division reads no D | 142.7 | 142.7 | 142.7 |
| Division reads no C | 127.2 | 92.4 | 116.8 |
| No cell releases C | 127.1 | 92.4 | 116.8 |
| C reading × 0.5, × 1.5 | 110.0, 82.4 | 92.4, 92.4 | 104.2, 81.2 |
| D reading × 0.8, × 0.9 | 138.9, 116.9 | 132.6, 114.0 | 133.5, 112.7 |
| D reading × 1.1, × 1.25, × 1.5 | 79.1, 58.6, 36.7 | 73.9, 55.3, 36.1 | 76.2, 57.8, 38.1 |
| B reading × 0.5, × 0.75, × 0.9 | 41.4, 63.0, 81.9 | 40.0, 61.8, 79.1 | 42.8, 64.4, 80.4 |
| B reading × 1.1, × 1.25 | 109.9, 130.0 | 105.9, 124.1 | 104.5, 123.9 |
| Terminal cells release no B | 57.2 | 33.6 | 35.2 |
| Terminal cells release no D | 141.9 | 140.8 | 140.7 |
| Stems release no B | 64.2 | 55.9 | 57.2 |
| Stems release no D | 122.5 | 119.1 | 118.8 |
| Daughter choice reads D = 0 | 90.2 | 74.5 | 79.7 |
| Stems at 64 h, daughter choice reads D = 13 | 6.1 | 4.3 | 4.3 |
| Fraction dividing at 160 h: native, +10 B, +2.35 D, both | 0.53, 0.99, 0.00, 0.52 | 0.59, 0.96, 0.11, 0.58 | 0.70, 0.99, 0.03, 0.68 |
| Hours to regain half of a 50% loss | 39.3 | 65.3 | 52.8 |
| The same with the C read by division held at 2 | 58.6 | 65.3 | 72.1 |
| Terminal cells 96 h after the loss | 93.1 | 84.1 | 89.2 |
| Fate gap 120 h and 240 h after a 48-cell gap | 25.0, 16.2 | 27.2, 13.8 | 25.2, 15.0 |
| Change in fraction dividing at ripple crests, troughs (8–11 h) | +0.41, −0.23 | +0.22, −0.21 | +0.29, −0.33 |

The targeted departures improve: the response to C, the cuts of C, and the recovery time (65 to 53 h, against 39 h). Several quantities that were not targeted also move toward the neural value (no B at division, D reading × 1.1 and × 1.25, daughter choice at D = 0, the D bolus, the ripple crests, cells 96 h after the loss). The largest moves away from it are the fraction dividing at 160 h (0.59 to 0.70, neural 0.53, interval of each ±0.1), the change at ripple troughs (−0.21 to −0.33, neural −0.23), the D reading × 0.9 (114.0 to 112.7, neural 116.9) and the B reading × 1.1 (105.9 to 104.5, neural 109.9). The last two are within the 95% interval across worlds (±2 to ±5 cells).

## Scores

Native task score, mean and 95% Student interval across worlds. Development worlds are seeds 79301 to 79303 and 79305 to 79313 (12 worlds): the replay of world 79304 did not finish (more than ten minutes under the neural policy, against seconds for every other world), so it was replaced by 79313. The candidate was frozen before the survey worlds were scored.

| Worlds | Neural | Earlier rule | Aligned rule | Aligned − neural | Aligned − earlier |
|---|---:|---:|---:|---:|---:|
| Development (12) | 0.503 [0.442, 0.565] | 0.450 [0.401, 0.500] | 0.481 [0.441, 0.521] | −0.022 [−0.081, 0.037] | +0.031 [−0.012, 0.074] |
| Survey (24, seeds 67201 to 67224) | 0.558 [0.527, 0.588] | 0.517 [0.491, 0.543] | 0.538 [0.512, 0.563] | −0.020 [−0.052, 0.013] | +0.021 [−0.007, 0.048] |

Overview endpoints on the survey worlds (final 256 h):

| Endpoint | Neural | Earlier rule | Aligned rule |
|---|---:|---:|---:|
| Total differentiated cells | 95.5 | 96.7 | 94.8 |
| Absolute fate imbalance (cells) | 6.8 | 6.5 | 6.9 |
| Absolute deviation from 96 differentiated cells | 3.2 | 6.1 | 4.7 |

The deviation from 96 cells falls by 1.4 [0.5, 2.3] relative to the earlier rule and stays 1.5 [0.9, 2.1] above the neural tissue.

## Departures that remain

- Recovery is still slower than in the neural tissue (53 against 39 h). The neural policy has two more fast inhibitors of division, contact and ligand A, that act with C, and its division response to C is steeper within a cell (logit slope 2.3 per unit against 1.6 in the rule).
- Supply in the neural policy rises with sensed B, for every ligand and cell type. The rule has no such term, and holds fewer cells when B is scarce (35 against 57 cells without B from terminal cells).
- Renewal in the neural policy depends on B and C as well as on D, and keeps a floor near 0.15 in founding stems at high D. On natural states the rule's curve is within 0.01 of the neural mean in founding and in mature stems, so it was left as it is.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 025). The measurements shown on the task page are in [025.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/025.json) and [025_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/025_worlds.csv), and [task_stem_proportioning.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_stem_proportioning.py) draws the page from them. The probes and interventions are defined in [study_stem_proportioning.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_stem_proportioning.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
