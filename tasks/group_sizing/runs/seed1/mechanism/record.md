# Group sizing: the symbolic rule aligned with the trained policy's motor

Policy: [aligned_group_sizing.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_group_sizing.py). Probes and cuts: [study_group_sizing.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_group_sizing.py). Reduced model and page data: [model_group_sizing.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/model_group_sizing.py).

## What changed

The release gate is unchanged: it already matched the trained policy (D release against sensed C within 3% of the probed range, C release against sensed D within 6%). The motor is replaced and ligand A is added.

| | Previous rule | Revised rule | Departure it answers |
|---|---|---|---|
| Steering | $0.13\,G\,[w\,\mathbf u(\nabla C)+(1-w)\,\mathbf u(\nabla D)]$, $\mathbf u(\mathbf g)=\mathbf g/(0.1+\lvert\mathbf g\rvert)$ | $0.2\,G\,\mathbf u/(0.4+\lvert\mathbf u\rvert)$, $\mathbf u=\nabla D+\nabla C+0.1\,\nabla A$ | The rule saturated above a gradient of 0.1. A free cell of the trained policy is half-maximal at 0.4 |
| Handover | $w=C^2/(1.11^2+C^2)$ shifts steering from the D to the C gradient | None | The C share of the trained policy's steering stays at 0.47 to 0.48 for C from 0 to 2.4 |
| Brake | $G=2/(1+z)$ | $G=1/(1+(z/1.3)^4)$ | The trained policy's climb falls 4.3-fold from its peak over the probed range of C. The previous brake falls 1.7-fold |
| Noise | Normal, 0.012 per component | None | The sampled command of the trained policy varies by 0.0004 between draws |
| Ligand A | Not released, not read | Released at 0.088 per hour, climbed with weight 0.1 | The trained policy releases A at 0.09 to 0.10 per hour and climbs its gradient |

$z=(C/1.1+D/2)/2$ in both rules.

## How the constants were set

The trained policy's velocity command is not symmetric: it has a drift along fixed axes that depends on the sensed levels, and its response to some inputs is rotated. Averaging the command over the eight symmetries of the square removes that part and leaves the tissue unchanged (cells within 1.67 late in the episode 10.41 against 10.19, difference +0.22 [−0.75, +1.20], 12 worlds). The symmetric part is therefore the motor to describe. The trained policy also makes surface ligands and reads contact. The rule makes none, so its cells always read zero contact, and hiding contact from the symmetric motor of the trained policy changes the neighborhood by −0.23 [−0.91, +0.45].

The five motor constants (weight of the A gradient, weight of the C gradient, top speed, half-saturation, brake threshold) were fitted by least squares to the symmetric velocity command of the trained policy on 3,000 recorded cell states (hours 8 to 111 of one native world) with the contact inputs at zero. The fit gives 0.112, 0.946, 0.195, 0.42 and 1.30 ($R^2=0.972$). The rule uses 0.1, 1, 0.2, 0.4 and 1.3 ($R^2=0.970$). Without the A gradient $R^2$ is 0.934, and the previous motor gives 0.919. The A release commands (synthesis 0.25, turnover 0.53, export 0.29 per hour) are the trained policy's mean commands over recorded states. No constant was set against the task score or a tissue quantity.

An earlier candidate fitted the same form to probes along x alone with the contact inputs as recorded (weights 0.18 and 0.76, top speed 0.24, half-saturation 1.2, threshold 1.25). It scored 0.250 on the development worlds, but its cells gathered more slowly than the trained policy's (3.0 cells within 0.83 at 8 to 15 h against 3.5) because a free cell of the trained policy is faster than a touching one. It was dropped for that reason, before any use of the survey worlds for scoring.

## Response alignment

Root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response. Motor probes are for a free cell (contact inputs zero, other gradients zero), averaged over the four axis directions.

| Response | Previous rule | Revised rule |
|---|---:|---:|
| Climbing speed against D gradient | 0.20 | 0.04 |
| Climbing speed against C gradient | 0.22 | 0.02 |
| Climbing speed against A gradient | 0.67 | 0.20 |
| Climbing speed (D gradient 0.3) against sensed C | 0.37 | 0.12 |
| Climbing speed (D gradient 0.3) against sensed D | 0.26 | 0.14 |
| Climbing speed (C gradient 0.3) against sensed C | 0.66 | 0.15 |
| D release against sensed C | 0.03 | 0.03 |
| C release against sensed D | 0.06 | 0.06 |
| C and D release against crowding | 0.04 | 0.04 |
| A release against sensed C | 2.41 | 0.39 |
| Whole free velocity, $R^2$ | 0.919 | 0.970 |

With the page's earlier probes (along x alone, contact and the A and B gradients as recorded) the revised rule is farther from the neural curve for the D and C gradients (0.50 and 0.77 against 0.37 and 0.46), because a touching cell of the trained policy climbs at about half the speed of a free one (0.037 against 0.069 length per hour at a D gradient of 0.3) and the rule has no contact input. This departure remains.

## Intervention alignment

Change in cells within 1.67 (hours 224 to 255), cut minus intact, mean and paired 95% interval over 12 matched worlds (67201 to 67212). The symmetric-motor column makes the same cut on the trained policy with its symmetric motor, relative to that motor intact.

| Cut | Neural | Neural, symmetric motor | Previous rule | Revised rule |
|---|---:|---:|---:|---:|
| No release | −5.73 [−6.57, −4.88] | | −7.97 [−8.88, −7.06] | −6.81 [−7.72, −5.91] |
| No C and D release | −1.04 [−2.04, −0.04] | −3.29 [−4.21, −2.38] | −7.97 [−8.88, −7.06] | −6.29 [−7.22, −5.36] |
| No A release | +4.22 [+2.67, +5.76] | +0.36 [+0.00, +0.72] | 0 (no A) | +0.41 [−0.21, +1.03] |
| A gradient hidden from motion | +2.05 [+1.16, +2.95] | +0.95 [−0.25, +2.14] | 0 (no A) | +0.54 [−0.09, +1.17] |
| C gradient hidden | +0.35 [−0.54, +1.24] | −0.84 [−1.79, +0.10] | −0.83 [−1.69, +0.04] | −0.55 [−1.33, +0.23] |
| D gradient hidden | −0.45 [−0.90, +0.01] | −1.18 [−2.05, −0.31] | −3.74 [−4.76, −2.71] | −1.90 [−3.04, −0.77] |
| C and D gradients hidden | −3.24 [−4.11, −2.38] | −4.84 [−5.93, −3.76] | −7.97 [−8.88, −7.06] | −6.39 [−7.31, −5.47] |
| Release reads fixed C and D | +2.92 [+1.79, +4.06] | | +2.86 [+0.96, +4.76] | +1.95 [+0.69, +3.20] |
| Motion reads fixed C and D | +0.35 [−0.46, +1.17] | −0.52 [−1.18, +0.14] | +0.59 [−0.86, +2.03] | +0.21 [−0.26, +0.68] |

Intact neighborhoods on these worlds: neural 10.19, previous rule 12.38, revised rule 11.33.

## Scores

Task score per world, mean, and paired differences with 95% Student intervals. The candidate was frozen before it was scored on the survey worlds, and was scored there once. Only its docstring has changed since.

| Worlds | Neural | Previous rule | Revised rule | Revised − neural | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, 79301 to 79312 | 0.240 | 0.189 | 0.215 | −0.025 [−0.057, +0.008] | +0.026 [+0.006, +0.047] |
| Survey, 67201 to 67224 | 0.238 | 0.197 | 0.223 | −0.014 [−0.034, +0.006] | +0.026 [+0.015, +0.038] |

Overview endpoints on the survey's 24 worlds (final 128 h):

| Endpoint | Neural | Previous rule | Revised rule | Revised − neural |
|---|---:|---:|---:|---:|
| Cells in both target neighborhoods (%) | 8.9 | 5.2 | 6.9 | −2.0 [−5.8, +1.7] |
| Inner neighborhood (cells) | 5.76 | 5.93 | 5.54 | −0.22 [−0.40, −0.05] |
| Outer neighborhood (cells) | 10.59 | 12.22 | 10.98 | +0.39 [−0.30, +1.08] |

On the development worlds the endpoints are 7.0, 2.3 and 3.8%, 5.73, 6.04 and 5.66 cells, and 10.55, 12.61 and 11.21 cells.

## Departures that remain

- The large effect of A release in the trained policy (+4.2 cells without it) runs through the direction-specific part of its motor. With the symmetric motor the effect is +0.4, as in the revised rule. The rule does not describe the direction-specific part.
- The trained policy still forms groups without C and D (9.2 cells within 1.67, 7.1 with the symmetric motor). The revised rule does not (5.0).
- Contact: a touching cell of the trained policy climbs at half the speed of a free one and moves away from its contacts. The rule has no contact input. Hiding contact from the trained motor changes the neighborhood by +1.05 [+0.06, +2.04] (−0.23 [−0.91, +0.45] with the symmetric motor), so it was not added.
- Sensed A lowers the trained policy's release of C and D (C release 0.37 to 0.15 for A from 0 to 3). Holding the A level read by release adds 0.30 [0.00, 0.60] cells, so it was not added.
- The trained policy's climb peaks near C = 0.6 and A = 1.2 and is lower on both sides. The rule's brake is monotonic. Its A response levels off above a gradient of 2, where the rule's continues to rise.
- The tissue: the revised rule's inner neighborhood is 0.22 cells smaller than the trained policy's, and its outer neighborhood 0.4 cells larger. Neither policy reaches the target of six within 1.67.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 002). The measurements shown on the task page are in [002.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/002.json) and [002_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/002_worlds.csv), and [task_group_sizing.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_group_sizing.py) draws the page from them. The probes and interventions are defined in [study_group_sizing.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_group_sizing.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
