# Population control: C added to the death decision

The revised symbolic policy is [aligned_population_control.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_population_control.py). It differs from the previous rule in one term. The short-lived signal C now adds to D in the death decision:

    death = sigmoid[(D + 2.0 (C − 0.16) − θ)/0.16]

The threshold θ, the division rule and the twelve store rates are unchanged.

## Why

The task page tested every interaction of the previous rule on the trained policy. New probes of the death decision found one response that the rule lacked.

- **Response.** In the neural policy the death probability of a daughter at her first decision rises from 0.01 to 0.47 as her sensed C is raised from 0 to 0.4, and to 0.90 at C = 0.8. The previous rule gave 0.06 throughout. Cells at least 24 h old respond weakly (0.10 at C = 0.8).
- **Closed loop.** Hiding C from the death decision alone, in 16 neural worlds, lowers programmed deaths in hours 128 to 255 from 0.25 to 0.12 per hour, removes the programmed deaths of the first 64 h (6.4 to 0.1 per world) and raises the founding overshoot from 3.5 to 5.1 cells.
- **Constants.** The gain 2.0 D per unit C is the maximum-likelihood value for the neural death commands with sensed C alone replaced on recorded states (2.1 over eight classes of cells with C up to 0.9, all other constants held), rounded. The neural commands on unmodified states alone give 1.5, and both together 1.5 to 2.0 depending on their weights. The reference 0.16 is the C that daughters sense at their first decision in a mature colony. The thresholds of the previous rule were measured on those cells, so the rule is unchanged for them. No constant was set against the task score.

## Departures found and what was done

| Departure | Class | Outcome |
|---|---|---|
| The neural policy raises death with C. The rule had no C at death | Response the rule lacks | Added |
| Neural division is steeper (width 0.13 against 0.19 D) and weighs C more at low C (4.7 D per C, or 8.1 C/(C + 0.95), against 3.93). Hiding C at division frees 1.86 births per hour in the neural tissue and 1.21 under the rule | Gain and shape | Tested, not adopted (below) |
| Neural death responds more to A and to contact (hiding A adds 0.56 deaths per hour, rule 0.36) | Gain | Tested, not adopted (below) |
| Founding overshoot 3.5 cells neural, 6.2 previous rule | Tissue | Now 5.1. The rest follows division of free cells in hours 48 to 72, where the rule commands division at 0.029 per cell-hour on neural states and the neural policy at 0.016 |
| Holding D release at the mature reading adds 6.9 cells of overshoot in the neural tissue and 2.1 under the rule | Tissue | Now 3.1. Not resolved |
| D lowers the release rate of mature cells in the neural policy (0.37 to 0.30 per hour) and raises it slightly in the rule (0.31 to 0.34) | Gain, range 0.06 per hour | Left. Net D release rises with D in both |
| The neural census changes less with D supply than the rule's | Tissue | Left. It follows from the weight of C at division |

## Alignment before and after

Responses: root-mean-square difference between the symbolic and neural mean responses over the plotted range, divided by the range of the neural response. Same recorded neural states for both rules.

| Panel and response | Neural range | Previous rule | Revised rule |
|---|---:|---:|---:|
| C. Division against D | 0.99 | 0.091 | 0.091 |
| D. Division against C | 0.84 | 0.278 | 0.278 |
| Division against B (not drawn) | 0.41 | 0.089 | 0.089 |
| E. Daughter death against D | 1.00 | 0.030 | 0.033 |
| E. Resident death against D | 0.93 | 0.128 | 0.136 |
| F. Daughter death against C | 0.89 | 0.575 | 0.119 |
| F. Resident death against C | 0.10 | 0.370 | 0.223 |
| G. Daughter death against B | 0.82 | 0.078 | 0.094 |
| Daughter death against A (not drawn) | 0.20 | 0.125 | 0.135 |
| Daughter death against contact (not drawn) | 0.29 | 0.262 | 0.290 |
| H. D release rate against D, founding cells | 0.33 | 0.086 | 0.086 |
| D release rate against D, mature cells (not drawn) | 0.06 | 0.393 | 0.393 |

The four death responses that matched before change by 0.003 to 0.028. Daughters differ in the C they sense (standard deviation 0.07), which now spreads their thresholds.

Cuts: change from the intact tissue, mean ± 95% half-width over the page's 16 matched worlds (67201 to 67216).

| Panel | Cut and quantity | Neural | Previous rule | Revised rule |
|---|---|---:|---:|---:|
| I | Without D release, late census | +59.2 ± 1.6 | +54.7 ± 2.5 | +54.6 ± 2.6 |
| J | D hidden at division, births per h | +1.96 ± 0.08 | +2.20 ± 0.09 | +2.13 ± 0.08 |
| J | C hidden at division, births per h | +1.86 ± 0.08 | +1.21 ± 0.08 | +1.27 ± 0.08 |
| | B hidden at division, late census | −11.8 ± 1.6 | −15.4 ± 1.7 | −15.5 ± 1.7 |
| K | D hidden at death, deaths per h | −0.25 ± 0.05 | −0.18 ± 0.05 | −0.22 ± 0.06 |
| K | C hidden at death, deaths per h | −0.13 ± 0.03 | 0 | −0.15 ± 0.03 |
| K | C hidden at death, deaths in the first 64 h | −6.3 ± 4.6 | 0 | −5.4 ± 3.3 |
| K | C hidden at death, overshoot (cells) | +1.6 ± 0.9 | 0 | +1.2 ± 0.7 |
| L | A hidden at death, deaths per h | +0.56 ± 0.05 | +0.36 ± 0.03 | +0.41 ± 0.04 |
| L | Contact hidden at death, deaths per h | −0.12 ± 0.03 | −0.11 ± 0.04 | −0.14 ± 0.04 |
| M | Release held at the mature reading, overshoot | +6.9 ± 2.7 | +2.1 ± 1.1 | +3.1 ± 1.5 |
| P | D synthesis × 0.5, late census | +8.5 ± 0.8 | +19.2 ± 0.8 | +18.0 ± 1.0 |
| P | D synthesis × 2, late census | −16.8 ± 0.6 | −24.6 ± 0.8 | −24.1 ± 1.1 |

Intact tissue on the same 16 worlds (neural / previous / revised): births per hour 0.54 / 0.46 / 0.52, programmed deaths per hour 0.25 / 0.18 / 0.22, programmed deaths in the first 64 h 6.4 / 0.9 / 5.6, founding overshoot 3.5 / 6.2 / 5.1 cells, late census 63.7 / 63.9 / 63.9. On the 12 development worlds the census returns faster after cells are added: of 12 added cells, 8.9, 4.6 and 0.1 remain after 1, 3 and 8 h (previous rule 10.1, 6.4 and 2.1, neural 7.0, 3.1 and −0.6).

## Scores

Task score (mean hourly reward), mean over worlds. Differences are paired by world, with 95% Student intervals.

| Worlds | Neural | Previous rule | Revised rule | Revised − neural | Revised − previous |
|---|---:|---:|---:|---|---|
| Development, 79301 to 79312 (12) | 0.666 | 0.618 | 0.648 | −0.018 [−0.044, +0.007] | +0.031 [+0.012, +0.049] |
| Survey, 67201 to 67224 (24) | 0.565 | 0.517 | 0.520 | −0.045 [−0.062, −0.028] | +0.004 [−0.012, +0.019] |

The gain over the previous rule on the development worlds does not carry to the survey worlds, where the two rules score the same. The policy was frozen on the development worlds and scored once on the survey worlds.

| Endpoint, survey worlds | Neural | Previous rule | Revised rule |
|---|---:|---:|---:|
| Colony size (cells, final 128 h) | 63.75 | 63.66 | 63.92 |
| Absolute deviation from 64 cells (final 128 h) | 3.05 | 3.69 | 3.75 |
| Peak excess above 64 cells (whole episode) | 16.08 | 16.25 | 16.04 |

## Tested and not adopted

All on the 12 development worlds. Neural values first.

- **Division constants from the probes.** Maximum-likelihood fits of the division rule to the neural commands on recorded states and to its responses with B, C or D replaced give a width of 0.13 D and a larger weight on C: (3.16 + 0.203 B − D − 4.75 C)/0.127, or with a saturating C term (3.63 + 0.196 B − D − 8.08 C/(C + 0.95))/0.126. With C at death as adopted, they bring the births freed by hiding C at division from +1.10 to +1.71 or +2.22 per hour (neural +1.91) and the return after a removal of 14 cells close to the neural one (7.4 or 9.6 cells still missing after 8 h, neural 6.8, previous rule 11.6). The symbolic colony senses 6% more C than the neural colony (0.177 against 0.167), so the larger weight on C lowers its D level (4.89 or 4.87, neural 4.95, previous rule 4.94). Death is steep in D, and programmed death falls to 0.09 or 0.08 per hour (neural 0.20, previous rule 0.16). The effects of hiding A or contact at death shrink with it (+0.32 or +0.28 and −0.08 or −0.06 per hour, neural +0.50 and −0.13, previous rule +0.37 and −0.14). The revision was rejected because interactions that matched got worse.
- **Death gains from the probes.** A fit of the gains on A and contact and of the offset, with the C term, gives θ = 3.16 + 0.65 A + 0.32 B − 1.91 H/(0.40 + H) + Q with 1.73 D per C. It fits the neural commands better, but hiding A at death then adds 0.89 deaths per hour (neural 0.50, previous rule 0.37).
- **A larger gain on C** (2.4, from daughters and added cells alone). Programmed deaths in the first 64 h rose to 8.8 per world (neural 6.1).

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 032). The measurements shown on the task page are in [032.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/032.json) and [032_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/032_worlds.csv), and [task_population_control.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_population_control.py) draws the page from them. The probes and interventions are defined in [study_population_control.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_population_control.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
