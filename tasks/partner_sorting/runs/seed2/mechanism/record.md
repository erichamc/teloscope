# Partner sorting: a rule that works the way the trained policy works

The [previous rule](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/sorting_contact.py) matched the score of the trained policy but reached it by other means. Its cells avoided short-range A about five times more strongly, slowed their whole command at a high level of their own attractant, and let contact weaken only the attraction. Three interventions on the task page therefore went the wrong way. The [revised rule](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_partner_sorting.py) takes its form and every constant from responses of the trained policy. It reproduces 93% of the variance of the neural movement command for type A (cyan) cells on recorded states, against 60% before, and every intervention now has the sign of the neural tissue. It scores 0.607 against 0.643 for the trained policy on the survey worlds. [Task page module](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_partner_sorting.py) · [Mathematical section](../../../../../paper/supplement_analyses/survey_mechanisms/math/partner_sorting.md) · [Probes and cuts](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_partner_sorting.py) · [Reduced model and tables](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/model_partner_sorting.py)

## The rule

$$
\mathbf v=\frac{5}{24}\tanh\!\Big\{G\,\big[\nabla L-a\,\nabla A-b\,\partial_xD\,\hat{\mathbf x}\big]+\mathbf h\Big\},\qquad G=\frac{4.6}{1+S/0.64+L/L_0}.
$$

$L$ is the cell's own attractant (C for type A, D for type B) and $S$ the mean sensed surface contact. Type A has $L_0=2.4$, $a=0.11$, $b=0.95$ and $\mathbf h=(-0.33,-0.67)$ in simulator (vertical, horizontal) coordinates. Type B has $L_0=8$, $a=0.05$, $b=0$ and $\mathbf h=(-0.36,0.28)$. Each cell makes one unit of its attractant per hour with internal decay 0.2 and release 0.8 per hour, and 0.25 units of A with decay 0.2 and release 0.5. It makes each surface ligand at 1 per hour and turns it over at 0.8 per hour.

## What changed, and the measurement behind each change

| Change | Previous rule | Trained policy | Revised rule |
|---|---|---|---|
| Contact acts on all steering | Divides the attraction only. Steering from the recorded A gradient rises from 0.016 to 0.087 per hour as contact goes from ×0 to ×4 | Stays between 0.011 and 0.008. Ratios of A and D steering to the climb are constant across contact (grid probe) | 0.007 to 0.010 |
| Own level joins contact in one divisor of the steering gain, and no longer damps the heading | $3/[(1+S/3)(1+(L/K)^{1.4})]$ on the whole command. Root-mean-square log error of the gain on 4,096 recorded states: 0.19 (type A), 0.27 (type B) | Gain of a lone cell 3.8, of a cell in a group 0.62. Level has little effect at high contact | $4.6/(1+S/0.64+L/L_0)$, error 0.08 and 0.06 |
| Avoidance of A reduced | 0.167 of the attraction, both types. Steering at an A gradient of 4: −0.061 (A), −0.041 (B) | −0.019 (A), −0.0025 (B) | 0.11 and 0.05 of the attraction: −0.019, −0.005 |
| Type A avoids D along the horizontal axis only | Every direction, 0.267 of the attraction | Horizontal 0.8 to 1.0 of the attraction, vertical below 0.08. Hiding the vertical component changes the like share of neighbors by +0.2 points [−0.3, 0.6], the horizontal one by −2.9 | Horizontal only, 0.95 |
| Heading constant, set on recorded states | Command at zero input, damped by the level. Undirected command of type A on recorded states (0.043, −0.027) | (−0.079, −0.151) | (−0.066, −0.122) |
| Surface ligand and release | Holds 1.0, releases 0.71 of attractant per hour | Holds 1.24, releases 0.89 falling to 0.79 (A) and 0.85 falling to 0.69 (B) | Holds 1.25, releases 0.80 |

The gain constants are the least-squares fit (in the logarithm) to the own-gradient gain of the trained policy on all 4,096 states of one recorded world per type. The avoidance ratios come from a grid probe over contact and level. The headings are the least-squares constants on the commands of those states with the other constants fixed. No constant was set against the task score. The candidate was chosen on worlds 79301 to 79312 and frozen before the survey worlds were scored.

Rejected on the way: contact as the only divisor (gain error 0.10 and 0.11, and no response to the level, which the grid probe shows at low contact), and a heading taken from the command with every direction hidden (type A horizontal argument −0.92, against −0.67 when gradients are present).

## Alignment of the responses

Root-mean-square difference from the neural mean response over the probed range, divided by the range of the neural response. Where the neural response is flat (range below 0.005 per hour) the largest absolute difference is given, marked †.

| Response (page panel) | Previous | Revised |
|---|---:|---:|
| Steering along the own gradient (C) | 0.106 | 0.058 |
| Steering against contact, recorded gradient (D) | 0.210 | 0.231 |
| Steering along the A gradient (E) | 2.245 | 0.083 |
| Type A steering along a horizontal D gradient (F) | 0.194 | 0.005 |
| Type A steering along a vertical D gradient (F) † | 0.061 | 0.002 |
| Gain of a lone cell against own level (H) | 0.183 | 0.141 |
| Gain of a lone cell against contact | 0.166 | 0.078 |
| Steering against own level, recorded contact (old H) | 1.520 | 1.464 |
| A steering against contact † | 0.079 | 0.004 |
| Response to an extra own gradient against contact | 0.304 | 0.058 |
| Undirected command on recorded states, type A (G; relative error) | 1.02 | 0.19 |
| Undirected command on recorded states, type B | 0.55 | 0.19 |
| Command at zero input, type A (old G; relative error) | 0.12 | 1.31 |
| Command at zero input, type B | 0.09 | 0.12 |
| Variance of the neural command explained, type A, hours 1–255 | 0.60 | 0.93 |
| Variance of the neural command explained, type B, hours 1–255 | 0.87 | 0.90 |

Two responses did not improve. Steering against contact at the recorded gradient is as far from the neural response as before, because the rule is too strong at zero contact (0.249 against 0.212 per hour). The command at zero input, which the previous rule matched, is now wrong for type A. It applies in the first hour only.

## Alignment of the interventions

Paired change from the intact tissue of the same world, mean and 95% Student interval over the 24 survey worlds.

| Cut | Neural | Previous | Revised |
|---|---:|---:|---:|
| Hide own gradient: largest like group (%) | −77.5 [−81.8, −73.2] | −79.7 [−84.2, −75.2] | −67.1 [−73.2, −61.1] |
| Contact × 0.5: spacing | −0.015 [−0.017, −0.012] | −0.014 [−0.017, −0.012] | −0.016 [−0.018, −0.013] |
| Contact × 2: spacing | +0.023 [0.021, 0.026] | +0.024 [0.021, 0.026] | +0.019 [0.016, 0.022] |
| Contact × 0.5: joined pairs (points) | +2.1 [−4.4, 8.6] | −9.6 [−21.2, 1.9] | +9.4 [0.7, 18.1] |
| Contact × 2: joined pairs | −4.8 [−9.9, 0.2] | +6.8 [−1.0, 14.5] | −2.7 [−13.5, 8.0] |
| Contact × 4: joined pairs | −22.3 [−36.0, −8.7] | +8.1 [−1.3, 17.6] | −8.8 [−20.2, 2.5] |
| Hide A: joined pairs | −7.2 [−16.2, 1.8] | −28.6 [−41.2, −16.0] | −1.9 [−7.7, 3.8] |
| Hide A: score | −0.014 [−0.025, −0.003] | −0.049 [−0.062, −0.035] | −0.006 [−0.017, 0.004] |
| Hide own level: spacing | +0.001 [−0.003, 0.006] | −0.043 [−0.046, −0.040] | −0.010 [−0.013, −0.007] |
| Hide D at type A: like share of neighbors (%) | −4.1 [−6.4, −1.8] | −3.1 [−5.9, −0.2] | −4.0 [−7.1, −1.0] |
| Hide D at type A: horizontal offset of A from B | −3.2 [−4.5, −1.9] | −2.1 [−3.5, −0.6] | −3.0 [−4.3, −1.7] |
| Remove headings: nearest unlike cell | +0.23 [−0.05, 0.51] | +0.28 [−0.08, 0.63] | +0.89 [0.53, 1.25] |
| Remove headings: score | −0.003 [−0.021, 0.015] | −0.003 [−0.035, 0.029] | −0.006 [−0.041, 0.029] |

The three departures that prompted the revision are closed in sign: merger against contact, the effect of hiding A, and the effect of hiding the level. Three cuts moved away from the neural value: the largest group after hiding the own gradient, the spacing at doubled contact, and the distance between the types after removing the headings.

The trained policy holds the type A group at a fixed place, 3.2 to the +x side of the type B group (within 1 of the predicted 3.65 in 92% of worlds). The revised rule does so in 75% of worlds and the previous rule in 54%, with the type A group on the +x side in 24, 24 and 14 of 24 worlds.

## Scores

Native task score and the two endpoints of the overview page (final 128 hours). Brackets are paired 95% Student intervals over worlds.

| Worlds | Neural | Previous | Revised | Revised − neural | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, 79301–79312 | 0.600 | 0.604 | 0.583 | −0.017 [−0.066, 0.032] | −0.021 [−0.084, 0.043] |
| Survey, 67201–67224 | 0.643 | 0.640 | 0.607 | −0.037 [−0.069, −0.005] | −0.033 [−0.064, −0.002] |

| Survey endpoint | Neural | Previous | Revised | Revised − neural |
|---|---:|---:|---:|---:|
| Like-type share of nearby neighbors (%) | 98.4 | 99.6 | 97.2 | −1.2 [−2.8, 0.3] |
| Mean separation of like-type pairs | 1.24 | 1.28 | 1.43 | +0.19 [−0.05, 0.43] |

The revised rule sorts the types and loses 0.03 to 0.04 of score. The survey worlds give a larger loss than the development worlds, and the survey interval excludes zero. The previous rule owed its score to avoidance of A (hiding A cost it 0.049) and to level damping, neither of which the trained policy uses that way. What the trained policy uses instead to merge its last groups is not identified: no probed response of the cell accounts for the difference. The symbolic tissue is deterministic and amplifies rounding differences, so a single world can change by 0.07 between two compilations of the same rule.

## What remains different

- The neural heading varies with the level of the own attractant and with contact, and differs in the first hour. Hiding the level from neural movement scatters the stand-off. A constant heading cannot do this.
- With headings removed the neural type A group settles 2.7 to the −x side of type B. The rule's group goes to the far side of the sheet.
- The neural release of attractant falls during the episode, and each type releases about 0.1 per hour of the other type's attractant.
- Neural type B cells turn weakly from C (0.23 of the attraction). Hiding C from their movement changes the score by +0.015 [−0.003, 0.033], so the rule omits it.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 003). The measurements shown on the task page are in [003.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/003.json) and [003_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/003_worlds.csv), and [task_partner_sorting.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_partner_sorting.py) draws the page from them. The probes and interventions are defined in [study_partner_sorting.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_partner_sorting.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
