# Core–shell assembly: the earlier rule revised toward the trained policy

Policy: [aligned_core_shell_assembly.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_core_shell_assembly.py). Page: [task_core_shell_assembly.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_core_shell_assembly.py). Mathematical section: [core_shell_assembly.md](../../../../../paper/supplement_analyses/survey_mechanisms/math/core_shell_assembly.md).

## What changed and why

| Change | Before | Now | Departure it answers |
| --- | --- | --- | --- |
| Own A level | drift $\mathbf w\,{\rm clip}((3.1-A)/2.84,-0.25,1)$ | lower limit −1 | The neural drift is linear in A from 0 to 6 and reverses above 3. Holding A at 4 and 5 moves the neural shell 3.1 and 9.4 units in 96 h (0.9 intact). The previous rule did not respond above A = 3.8 |
| A slope | $-0.035\,\mathbf g/(1+\lvert\mathbf g\rvert)$, $\mathbf g$ the part of $\nabla A$ along the ring | $-0.015\,\nabla A$ | The neural shell moves down A outward as well as along the ring (gain at the recorded states −0.015 outward, −0.019 along the ring; least squares over slopes of −4 to 4: −0.016 and −0.017), nearly linearly. Hiding the A slope shrinks the neural ring from 1.91 to 1.75. The previous rule had no outward response |
| Gain on the C slope (shell) | 0.16 | 0.145 | Follows from the change above. The A slope now gives $0.015\times1.21$ per hour of outward push at the ring, where the C slope is 1.25 (slopes sensed by shell cells in the previous symbolic tissue), so the C gain is lowered by $0.015\times1.21/1.25$. Computed once, before the rule was run. Without it the ring moves out to 2.02 and the score falls by 0.050 [0.039, 0.062] |

The gain 0.015 is the neural policy's outward gain at the recorded states (central difference of ±0.5). It is below 0.019, the gain at which a cell that moves down the A it leaves behind would propel itself. The quarter-turn terms, the travel biases, the D response, the core rule and the release rates are unchanged.

## Alignment

Responses: root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response (2,000 recorded states).

| Response | Previous rule | Revised rule |
| --- | ---: | ---: |
| Core outward speed against C slope (panel C) | 0.90 | 0.90 |
| Shell outward speed against C slope (E) | 5.76 | 5.25 |
| Shell outward speed against D slope (F) | 1.51 | 1.51 |
| Shell drift against A level (H) | 0.15 | 0.04 |
| Shell outward speed against A slope (J) | 0.33 | 0.07 |
| Shell speed along the ring against A slope (K) | 0.16 | 0.05 |
| Shell speed along the ring against D slope | 1.36 | 1.36 |
| Core outward speed against D slope | 0.85 | 0.85 |
| Shell outward speed against B slope | 0.37 | 0.37 |

Mean outward command on the recorded states: neural 0.004, previous rule −0.011, revised rule −0.006.

Cuts from hour 96, 12 worlds (67201 to 67212), means over hours 144 to 191. Intact values in brackets.

| Cut and quantity | Neural | Previous rule | Revised rule |
| --- | ---: | ---: | ---: |
| A level hidden, shell travel in 96 h | 5.22 (0.92) | 1.68 (0.19) | 3.26 (0.17) |
| A level hidden, shell cells left in the ring band | 19% | 84% | 18% |
| A level held at 3.1, travel | 1.27 | 0.21 | 0.23 |
| A level held at 4, travel | 3.07 | 0.32 | 0.43 |
| A level held at 5, travel | 9.43 | 0.32 | 1.04 |
| A slope hidden, ring radius | 1.75 (1.91) | 1.83 (1.83) | 1.58 (1.83) |
| A slope hidden, ring sectors filled | 11.4 (12.5) | 13.3 (13.9) | 14.2 (13.6) |
| Added drift that removes half of the shell (per hour) | 0.039 | 0.086 | 0.067 |
| Shell C slope hidden, ring radius | 1.88 | 1.02 | 1.09 |
| Shell D slope hidden, ring radius | 2.96 | 4.57 | 4.67 |
| Core C slope hidden, core radius | 0.81 (0.75) | 1.04 (0.67) | 1.06 (0.66) |
| Shell B slope hidden, ring radius | 3.05 | 1.82 | 1.83 |

One cut is worse: hiding the A slope thins the neural ring and tightens the revised symbolic ring, which then fills more sectors. The radius effect of the same cut, absent before, now has the neural sign.

## Scores

Task score (mean over 192 h). Paired differences with 95% Student intervals across worlds.

| Worlds | Neural | Previous rule | Revised rule | Revised − neural | Revised − previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development, 79301 to 79312 | 0.402 | 0.378 | 0.390 | −0.012 [−0.026, +0.003] | +0.012 [+0.004, +0.020] |
| Survey, 67201 to 67224 | 0.401 | 0.377 | 0.380 | −0.021 [−0.035, −0.007] | +0.003 [−0.005, +0.010] |

The gain over the previous rule on development worlds is not reproduced in size on the survey worlds, where the interval includes zero. The candidate was frozen on development worlds and scored once on the survey worlds.

Overview endpoints, survey worlds: core–shell pairs with the shell cell farther out, 98.4% (neural), 98.5% (previous), 98.6% (revised). Angular sectors with a shell cell, 12.98, 14.46, 14.27 of 16 (revised − neural +1.29 [1.13, 1.45], revised − previous −0.19 [−0.32, −0.06]).

## What was tried and not accepted

Six development worlds (79301 to 79306). Neural 0.403, previous rule 0.385.

| Candidate | Task score | Outcome |
| --- | ---: | --- |
| Neural-size shell gains (D 0.022 in every direction, A slope 0.010 to 0.035, no C push), core gain 0.03 or 0.12, travel biases kept, equalized or removed | 0.07 to 0.30 | The shell is lost when the tissue travels and sits on the core when it does not |
| The same with the shell's travel speed set by the B level (0.011 per unit B, all cells release B as in the neural policy) | 0.06 to 0.19 | The shell follows the core (85 to 90% in the band) but the ring is ragged and the core loose |
| D gain 0.04 to 0.09 in every direction, A slope 0.015 to 0.017, no C push | 0.07 to 0.23 | Shell cells clump |
| D in every direction at the rule's gain 0.18 | 0.05 | Shell cells clump |
| Shell gains on D and C halved or quartered | 0.19 to 0.36 | Ring loosens, shell lost with the A slope read in every direction |
| Quarter-turn terms removed | 0.384 | No loss, but both policies circle (mean command along the ring 0.018 neural, 0.016 previous rule), so the terms were kept |

## Departures that remain

- The shell's push down C is in the rule only (neural gain −0.006 against −0.091, no effect of the cut), and the rule's gains on C and D are 4 to 14 times the neural ones. Every rule without the C push or with gains of the neural size failed to assemble the tissue.
- The neural shell climbs D along the ring (0.022). The rule descends it (−0.075).
- The neural shell reads the level and the slope of B, which all neural cells release (core 0.10, shell 0.17 per hour). Giving each shell cell the mean B level or slope of the shell loosens the neural ring to 2.87 and 2.62, and closing B release leaves the shell 10.5 units behind. In the neural policy B acts on the velocity along the travel direction. A rule with that term followed the core but did not form an even ring.
- Neural core cells also climb D (0.018 to 0.024). Hiding C and D together loosens the neural core to 0.97. Hiding D alone does nothing, so the term was not added.
- Neural shell cells release C (0.27 per hour). Closing that release changes nothing in the neural tissue (radius 1.89, late score −0.01), so it was not added.
- Above the set point the rule's drift is too weak to remove the shell (travel 1.04 at A = 5 against 9.43).
- Hiding the A slope thins the neural ring and not the symbolic ring.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 004). The measurements shown on the task page are in [004.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/004.json) and [004_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/004_worlds.csv), and [task_core_shell_assembly.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_core_shell_assembly.py) draws the page from them. The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
