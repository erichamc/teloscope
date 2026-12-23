# Synchronized oscillation: a pulse rule aligned with the trained policy

The symbolic policy of Synchronized oscillation was revised so that its responses match those of the trained (neural) policy. The aim was alignment of the mechanism, not a higher score. Policy: [aligned_synchronized_oscillation.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_synchronized_oscillation.py). Constants: [aligned_synchronized_oscillation_fit.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_synchronized_oscillation_fit.py). Page, study, driver, model and text: [task_synchronized_oscillation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_synchronized_oscillation.py), [study_synchronized_oscillation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_synchronized_oscillation.py), [run_105.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/run_105.py), [synchronized_oscillation.md](../../../../../paper/supplement_analyses/survey_mechanisms/math/synchronized_oscillation.md).

## The rule

A cell reads the local levels of A and D. σ is the logistic function and ξ a standard normal draw per cell-hour.

| Action | Previous rule | Revised rule |
| --- | --- | --- |
| A synthesis | σ[40(1.42 − D) + 3.4ξ] | unchanged |
| D synthesis | 0.35 σ[4(A − 3)] | 0.75 σ[0.9(A − 6.6) − 4.6(D − 1.42)] |
| D release | 1 | 0.85 σ[0.9(A − 5.1)] |
| D uptake | 0.75 σ[4(3 − A)] | 0.62 σ[3(2.2 − A)] |
| D store loss | 0.3 | 0.2 |
| A release | 1 | unchanged |

## What changed and why

Probes replace sensed A, sensed D or both on 2,000 recorded cell states of the trained policy and average its action. Cuts are closed-loop runs in which one action reads the median level (A 3.76 or D 1.42) in place of the sensed one.

1. **D synthesis is graded in A and lowered by D.** The trained policy's D synthesis rises from 0.03 to 0.30 between A = 2 and A = 6 with no step at 3, and falls from 0.34 to 0.01 between D = 0.9 and D = 2.0. With D hidden from D synthesis the trained sheet's period lengthens from 12.0 to 13.8 h. The previous rule had no D term and a step at A = 3. With A hidden from D synthesis the trained sheet's pulses stop (0.11 against 0.90). The previous rule kept pulsing (0.93), because its uptake gate alone sustained the rhythm.
2. **D release is opened by A.** The trained policy's D release rises from 0.03 to 0.63 between A = 0 and A = 6. The previous rule released D at a constant rate of 1. With A hidden from D release the trained sheet's pulses shrink to 0.42.
3. **D uptake closes at lower A, with a lower ceiling.** Half-closed at A = 2.2 against 3, ceiling 0.62 against 0.75.
4. **D store loss is 0.2 per hour**, the trained policy's mean, against 0.3.

Every constant of the three changed gates is a least-squares fit to the two-input probe of the trained policy, rounded (`aligned_synchronized_oscillation_fit.py` prints the fitted and the used values). No constant was set against a simulated sheet or a score.

## Candidates tried

Development used worlds 79301 to 79308, then 79301 to 79312 for the frozen rule.

| Candidate | Outcome |
| --- | --- |
| D synthesis as a product of an A gate and a D gate, 0.75 σ[A − 4.85] σ[7(1.42 − D)] | Fits the probe as well as the adopted form. With A hidden from D synthesis its pulses stayed at 0.79 (trained 0.10), because it makes too much D at A = 3.76. Replaced by the adopted form |
| No A gate on D release | Period 11.1 h, D store 0.10 (trained 12.0 h, 0.25). Rejected |
| D also lowers D release and raises D uptake (both in the probe) | Period 10.5 to 11.3 h. Hiding D from either action shifts the trained sheet's period by about 0.5 h. Not adopted |
| A raises the D level at which A synthesis switches, 1.43 + 0.035(A − 3.76) (in the probe; hiding A from A synthesis shortens the trained sheet's period from 12.0 to 10.6 h) | Reproduced that cut (13.1 to 11.8 h) but lengthened the period to 13.1 h and the period without uptake to 22.5 h (trained 17.2 h). Not adopted |
| Noise term of A synthesis removed (slope 17, no ξ) | Periods under the uptake cuts closer to the trained sheet, pulse sizes under cuts further (0.00 against 0.12 with D held). No measured departure asked for it. Not adopted |

## Alignment before and after

Responses: root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response.

| Response | Previous | Revised |
| --- | ---: | ---: |
| A synthesis against D | 0.02 | 0.02 |
| D synthesis against A | 0.47 | 0.05 |
| D release against A | 1.34 | 0.04 |
| D synthesis against D | 0.42 | 0.03 |
| D uptake against A | 0.36 | 0.05 |
| D release against D (not in the rule) | 1.85 | 0.29 |
| D uptake against D (not in the rule) | 0.99 | 0.31 |
| A synthesis against A (not in the rule) | 0.31 | 0.31 |
| A release against A, against D (not in the rule) | 0.60, 0.64 | 0.60, 0.64 |

Cuts and tissue quantities, means over development worlds 79301 to 79312. Pulse size is the 5th to 95th percentile range of sheet-mean A release after hour 72.

| Quantity | Neural | Previous | Revised |
| --- | ---: | ---: | ---: |
| Period (h) | 12.01 | 12.33 | 11.91 |
| Pulse size | 0.90 | 0.95 | 0.96 |
| Sensed D, 5th to 95th percentile | 1.12 to 1.76 | 1.03 to 2.05 | 1.06 to 1.86 |
| D released per cell-hour | 0.084 | 0.148 | 0.086 |
| D store | 0.245 | 0.149 | 0.220 |
| D uptake command | 0.184 | 0.340 | 0.153 |
| Pulse size, D hidden from A synthesis | 0.12 | 0.07 | 0.07 |
| Pulse size, A hidden from D synthesis | 0.11 | 0.93 | 0.18 |
| Period, D hidden from D synthesis (h) | 13.78 | 12.33 | 14.26 |
| Pulse size, A hidden from D release | 0.42 | 0.95 | 0.97 |
| Period, A hidden from D release (h) | 12.92 | 12.33 | 13.48 |
| Pulse size, A hidden from D uptake | 0.48 | 0.71 | 0.58 |
| Period, A hidden from D uptake (h) | 14.14 | 14.95 | 14.96 |
| Pulse size without uptake | 0.39 | 0.38 | 0.38 |
| Period without uptake (h) | 17.29 | 20.73 | 15.45 |
| Period at 0.05 of the uptake (h) | 14.17 | 16.29 | 14.15 |
| Period at 0.25 of the uptake (h) | 12.56 | 12.53 | 12.68 |

Phase transplants (`run_105.py`, worlds 33321 to 33332, halves set 4 h apart). The driver reproduces the archived values on its four worlds (neural 1.59 and 4.14 h, previous rule 1.27 and 3.51 h).

| Lag between halves (h) | Neural | Previous | Revised |
| --- | ---: | ---: | ---: |
| First 12 h, D shared | 3.79 | 2.72 | 3.66 |
| 60 to 72 h later, D shared | 1.50 | 1.08 | 1.35 |
| 60 to 72 h later, D blocked | 4.01 | 3.09 | 4.25 |

## Scores

Native task score. The candidate was frozen on the development worlds and scored once on the survey worlds. Differences are paired by world, with 95% Student intervals.

| | Neural | Previous | Revised | Revised − neural | Revised − previous |
| --- | ---: | ---: | ---: | --- | --- |
| Development worlds 79301 to 79312, score | 0.755 | 0.767 | 0.803 | +0.048 [+0.036, +0.060] | +0.036 [+0.032, +0.039] |
| Survey worlds 67201 to 67224, score | 0.755 | 0.767 | 0.802 | +0.048 [+0.043, +0.053] | +0.036 [+0.034, +0.038] |
| Survey, 12 h secretion amplitude | 0.478 | 0.502 | 0.521 | +0.043 [+0.031, +0.055] | +0.019 [+0.014, +0.023] |
| Survey, cycles with both halves active and within 1 h (%) | 82.8 | 97.4 | 100.0 | +17.2 [+5.4, +29.0] | +2.6 [−1.2, +6.4] |

The survey worlds agree with the development worlds. The revised sheet scores above the neural sheet and is more regular. The gap has an identified cause: the neural policy's actions also vary with inputs that carry no signal here (gradients, contacts, the levels of B and C). With those held at their recorded medians, so that every action reads only the levels of A and D, the neural sheet has period 12.3 h, pulse size 0.97 and score 0.81 on worlds 67201 to 67212, the values of the revised rule.

## Departures that remain

- With A hidden from D release the neural pulses shrink to 0.42 and the revised rule's do not (0.97). The rule's period shifts in the right direction (+1.6 h against +0.9 h).
- Without uptake the rule's period is 15.5 h against 17.3 h. The previous rule erred by more in the other direction (20.7 h).
- Pulse size with D hidden from A synthesis: 0.07 against 0.12, unchanged.
- Responses left out because the rhythm does not need them: D lowers D release and raises D uptake, A release dips near A = 2 at high D, and A raises the switch level of A synthesis. The last shifts the neural period by 1.4 h when cut and could not be added in a simple form without harm (see the candidates).

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 105). The measurements shown on the task page are in [105.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/105.json) and [105_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/105_worlds.csv), and [task_synchronized_oscillation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_synchronized_oscillation.py) draws the page from them. The probes and interventions are defined in [study_synchronized_oscillation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_synchronized_oscillation.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
