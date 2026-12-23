# Positional domains: the rule revised to follow the trained policy

The task page of Fig. S_survey_mechanisms tested each interaction of the earlier rule, [domains.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/domains.py), on the trained policy (canonical concentration checkpoint, training seed 1). Two clauses of the rule were not how the trained policy works. [aligned_positional_domains.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_positional_domains.py) changes those two and nothing else. The recruitment term, the slope gate on B, the set levels and the uptake rate are as in domains.py. Earlier attempts on this task are in [domains.md](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/domains.md).

## What changed and why

| Clause | domains.py | aligned_positional_domains.py | Evidence on the trained policy |
|---|---|---|---|
| Reading the cue | For as long as the cue is present (64 h) | Only while the medium is empty, $a+b+c<0.2$, which is the first hour | From hour 1 no mean action changes by more than 0.05 across the cue range. A cue offset of $-0.08$ moves the A to B boundary when applied at hour 0 (3.29 to 2.62) and not from hour 1 (3.28). The cue response is lost when ligand is written into the first-hour inputs (half lost at a summed level of 0.15) |
| Release of C | Only where C leads, toward the set level | Every cell: toward the set level where C leads, 0.2 per hour elsewhere | Gross C release is 0.20, 0.17 and 0.21 per cell-hour in the left, middle and right bands. Without uptake the tissue turns to C (29% of cells correct, the right third) |

Constants. The limit 0.2 on the summed level lies where the trained policy has lost two thirds of its cue response. Any limit between zero and 0.4 gives the same tissue, because one hour of release leaves at least 0.4 around every cell. The fixed rate 0.2 per hour is the trained policy's gross C release outside the C band. No constant was set against the task score.

## Alignment before and after

Responses. Root-mean-square difference between the symbolic and the trained mean response over the probed range, divided by the range of the trained response (1,500 recorded cell states, 4 action samples each). Release is the steady release that the commanded synthesis, decay and release sustain.

| Response (page panel) | domains.py | aligned_positional_domains.py |
|---|---:|---:|
| Cue to A release, first hour (C) | 0.76 | 0.76 |
| Cue to B release, first hour (C) | 0.54 | 0.54 |
| Cue to C release, first hour (C) | 1.76 | 0.94 |
| Cue to A uptake, first hour | 0.50 | 0.50 |
| Cue to A uptake, hours 8 to 63: change across the cue range (trained 0.04) | 0.65 | 0.00 |
| Cue effect on A release against summed level (E) | 0.48 | 0.10 |
| Sensed A to A release, left-band cells | 0.24 | 0.24 |
| Sensed A to C release, left-band cells | 1.19 | 0.61 |
| Sensed A to B uptake, C uptake, left-band cells (G) | 0.38, 0.41 | 0.38, 0.41 |
| C slope to B uptake, middle cells (I) | 1.17 | 1.17 |
| C slope to A release, recruited right-band cells (K) | 0.84 | 0.84 |

Closed-loop cuts and tissue quantities, 12 matched worlds (67201 to 67212), means.

| Cut, quantity | Trained | domains.py | aligned_positional_domains.py |
|---|---:|---:|---:|
| Cue lowered by 0.08 at hour 0, A to B boundary (native 3.29) | 2.62 | 3.32 | 2.42 |
| Cue lowered by 0.08 from hour 1, A to B boundary | 3.28 | 2.50 | 3.26 |
| Cue raised by 0.08 at hour 0, A to B boundary | 4.12 | 3.32 | 4.63 |
| Cue raised by 0.08 from hour 1, A to B boundary | 3.33 | 4.12 | 3.26 |
| Cue hidden from hour 1, score | 0.862 | 0.863 | 0.865 |
| Uptake off after the cue, correct cells (%) | 29 | 64 | 29 |
| Uptake off, C level in the left band | 3.07 | 0.02 | 0.97 |
| Uptake × 0.01, 0.03, 0.1, 0.3, correct cells (%) | 29, 29, 81, 90 | 97, 100, 100, 100 | 29, 29, 96, 96 |
| Gross C release, left, middle, right (per cell-hour) | 0.20, 0.17, 0.21 | 0, 0, 0.13 | 0.20, 0.20, 0.14 |
| Gross A release, left, middle, right | 0.07, 0.06, 0.02 | 0.05, 0, 0 | 0.05, 0, 0 |
| A, B or C hidden after the cue, that band correct (%) | 0, 5, 0 | 0, 0, 0 | 0, 0, 0 |
| A hidden, middle band correct (%) | 93 | 0 | 0 |
| C slope hidden from all, middle band correct (%) | 4 | 0 | 0 |
| C slope hidden from all, right band correct (%) | 28 | 17 | 30 |
| C slope hidden from all, hour at which the right band is half lost (median) | 163 | 150 | 168 |
| C slope hidden from middle cells, right band correct (%) | 92 | 92 | 91 |
| C slope hidden from right cells, right band correct (%) | 100 | 100 | 100 |
| C slope hidden from all and no A from middle cells, right band correct (%) | 95 | 100 | 100 |
| Correct cells, native (%) | 94.9 | 100 | 95.6 |
| A to B, B to C boundary, hours 224 to 255 | 3.31, 4.64 | 3.31, 4.64 | 3.26, 4.67 |

The revision brings the cue cuts, the uptake cuts and the C release into line and leaves the slope and recruitment cuts where they were or closer. One cut is overshot: with the cue raised by 0.08 at hour 0 the rule's C band is one cell wide and is lost, and the B band with it, where the trained policy keeps both.

## Scores

Mean hourly global reward over 256 h, scored with [aligned_positional_domains_replay.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_positional_domains_replay.py), which imports the checkpoint, the measurements and the interventions of the earlier replay. Intervals are 95% Student intervals of the paired differences across worlds.

| Worlds | Trained | domains.py | aligned_positional_domains.py | Revised − trained | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, 79301 to 79312 (12) | 0.8716 | 0.8850 | 0.8746 | +0.0031 (−0.0048 to +0.0110) | −0.0104 (−0.0156 to −0.0051) |
| Survey, 67201 to 67224 (24) | 0.8701 | 0.8825 | 0.8701 | +0.0000 (−0.0042 to +0.0042) | −0.0124 (−0.0184 to −0.0064) |

| Survey endpoint (24 worlds) | Trained | domains.py | aligned_positional_domains.py |
|---|---:|---:|---:|
| Dominant intended concentration at or above 0.5 (%, final 128 h) | 95.2 | 100.0 | 96.6 |
| Extracellular one-hot RMSE (field units, final 128 h) | 0.197 | 0.176 | 0.200 |

The revised rule scores below the previous rule and level with the trained policy. The loss comes from reading the cue once. A band has not reached its level when the cue is last read, so a few boundary cells change program in the first hours, as they do in the trained tissue (95% correct). The previous rule held every cell to the cue for 64 h, which the trained policy does not do. Releasing C from every cell costs nothing (held cue with C from every cell: 0.887 against 0.885 on development worlds 79301 to 79304).

## Variants tested and not adopted

All on development worlds 79301 to 79304 unless stated. The trained policy loses half of its right band 100 h after the C slope is hidden from all cells and keeps 92% of it when only middle cells are blinded.

- C released by every cell at a fixed 0.2 per hour with no set level. C rises above 1.5 within 16 h, comes to lead in the B band, and the tissue turns to C (score 0.38). Adding a residual C uptake of 0.05 in C cells holds C near 0.3 and the C band is lost. The trained policy has no set level for C (3 to 4 without uptake), so this remains a departure.
- C from every cell toward the set level with a ceiling of 0.2 per hour, in C cells as well. Scored 0.8658 on the 12 development worlds and 0.8639 on the survey worlds. Replaced after a development-world check: with a cue offset of +0.04 the slower first-hour rise of C lost the B and C bands (27% and 6% correct, against 68% and 47% for the adopted form). This variant was the first to be scored on the survey worlds. The adopted rule was chosen on development worlds only.
- A released by every cell toward its set level, as the trained policy's release in the left and middle bands suggests. The right band is then half lost 20 h after the slope is hidden, and falls to 17% when only middle cells are blinded. A released by non-A cells at a fixed 0.05 per hour: 68 h and 68%.
- A, B and C all released by every cell toward their set levels: 24 h and 20%. Without the recruitment term the A front does not move.
- Recruitment replaced by a rule without chance (with no slope read, A leads once it exceeds a fifth of C, the level at which trained cells stop taking A up): the right band is lost within 6 h.

## Departures that remain

- The trained policy releases A in the left and middle bands alike (0.07 and 0.06 per cell-hour) and keeps releasing A when A is hidden. The rule releases A only where A leads. With A hidden the trained tissue keeps its B band and the rule loses it.
- The trained release of C has no set level.
- Trained responses are graded: B uptake falls smoothly with the C slope, and the bands recover fully only above 0.3 of the native uptake.
- A thin C band survives in the trained tissue and not under the rule.
- The recruitment constants (1/6, 0.1, 4) come from the development of domains.py on tissues with the slope hidden.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 020). The measurements shown on the task page are in [020.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/020.json) and [020_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/020_worlds.csv), and [task_positional_domains.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_positional_domains.py) draws the page from them. The probes and interventions are defined in [study_positional_domains.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_positional_domains.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
