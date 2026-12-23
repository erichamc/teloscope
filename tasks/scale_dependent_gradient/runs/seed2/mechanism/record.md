# Scale-dependent gradient: aligning the symbolic rule with the trained policy

Policy: [aligned_scale_dependent_gradient.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_scale_dependent_gradient.py). It replaces an earlier rule for Scale-dependent gradient. The aim was a rule whose cell responses and closed-loop dependences are those of the trained (neural) policy. No constant was set against the task score.

## The rule

A growing cell senses the levels A, B, C, D and the D slope along the growth axis, $D_x$. With $\tilde D=\max(D,7)$ and $\varepsilon=1/(1+(B/4)^2)$, its release per hour is

$$q_A = 0.081 + 0.027(\tilde D-10.2) + 0.045(D_x+1) - 0.154(A-0.73) + 0.021(C-1.1)$$

$$q_D = 0.159 + 0.0215(\tilde D-10.2) + 0.074(D_x+1) - 0.069(A-0.73) + 0.45\,\varepsilon$$

with $q_B=0.225$ and $q_C=0.19+0.42\,\varepsilon$ as before. A source cell releases $q_A=0.130-0.09(A-1.2)+0.035\,\varepsilon$, and B, C and D as before. Each release has five terms. The earlier rule had seven.

## What changed and why

Gains are calibrated on open-loop probes of the neural policy: 2,000 recorded states of growing cells (hours 96 to 256), one sensed input replaced by each value of a grid, release averaged over the states and four action samples. A gain of the rule is the value at which the rule, probed the same way, has the least-squares slope of the neural response over the natural range of the input (D 7 to 13, D slope −1.8 to −0.2, A 0.3 to 1.2, C 0.6 to 2.2). Intercepts give the rule the mean neural release on the same states.

| Change | Guide rule | Revised | Departure that it answers |
|---|---|---|---|
| A release per unit D | 0.014 | 0.027 | Probed neural slope 0.024 (rule then 0.024). Together with the next row this is why the neural tissue depends on A feedback |
| A release per unit A | −0.0875 | −0.154 | Probed neural slope −0.119 (rule then −0.122, local gain −0.151 against −0.149 neural). Cut of the feedback: neural error 0.11 to 0.26, earlier rule 0.14 to 0.15, revised rule 0.14 to 0.22 |
| D release per unit D, per unit A | 0.014, −0.065 | 0.0215, −0.069 | Probed neural slopes 0.0215 and −0.068 |
| Slope terms | $0.030(D_x+1)+0.025(1+\varepsilon)\Gamma$ in A release and $0.050(D_x+1)+0.060\,\Gamma$ in D release, with $\Gamma=\mathrm{clip}(D_x/(C+0.2),-3,1)+0.85$ | $0.045(D_x+1)$ and $0.074(D_x+1)$ | The neural slope response does not change with C: 0.046 and 0.049 per unit slope at C = 0.6 and 2.6 for A release (earlier rule 0.057 and 0.040), 0.078 and 0.067 for D release (earlier rule 0.121 and 0.071) |
| A release per unit C | 0.012, plus C inside $\Gamma$ | 0.021 | Probed neural slope 0.021 |
| Young-sheet terms of A release | $0.04\,\varepsilon$ and $\varepsilon$ inside the slope term | removed | Neural A release does not respond to B (0.082 to 0.085 over B from 0 to 16) |
| Threshold on the D level | none | $\max(D,7)$ | Neural D release is flat below D of about 7, and floor-and-ramp fits to the neural D responses give 6.75 (A release) and 7.5 (D release). Without it the corrected D gain shuts off A release in a young sheet (error at length 2 of 0.31 on development worlds) |
| Young-sheet term of D release | $0.08\,\varepsilon-0.004(B-13.3)$ | $0.45\,\varepsilon$ | A young neural cell (hours 16 to 48) releases 0.40 D per hour, the earlier rule 0.26. The amplitude matches that mean. The slope over B from 8 to 15 is then −0.0083 (neural −0.0081) |
| Source cells, A release per unit A | −0.035 | −0.09 | Probed neural slope −0.09 over A from 0.9 to 1.5 |

The written equation of the earlier rule omitted its term for A lowering D release. The term is in both rules and in the neural policy.

## Alignment before and after

Responses: root-mean-square difference between the mean responses of the rule and of the neural policy over the plotted range, divided by the range of the neural response. Letters are the panels of the task page.

| Response | Guide rule | Revised |
|---|---:|---:|
| C. D release against D | 0.18 | 0.07 |
| D. A release against D | 0.15 | 0.05 |
| E. A release against D slope | 0.09 | 0.07 |
| F. A release against A | 0.17 | 0.05 |
| G. D release against A | 0.27 | 0.14 |
| D release against D slope | 0.14 | 0.06 |
| A release against C | 0.25 | 0.07 |
| D release against B, 8 to 16 | 0.43 | 0.15 |
| Source cells, A release against A | 0.26 | 0.10 |
| Young cells, D release against D slope | 0.57 | 0.08 |
| Young cells, D release against A | 0.42 | 0.24 |
| Young cells, A release against A | 0.14 | 0.12 |
| Young cells, A release against D, 3 to 10 | 0.10 | 0.30 |
| Young cells, A release against D slope | 0.08 | 0.18 |

The last two rows are worse. Below the threshold the revised A release does not respond to D, and a young neural cell does (0.013 per unit D). The mean A release of young cells is 0.070 (neural), 0.092 (earlier rule) and 0.055 (revised).

Cuts: change of the task score when one input is hidden from one decision, 12 matched worlds (seeds 67201 to 67212, the worlds of the task page).

| Cut | Neural | Guide rule | Revised |
|---|---:|---:|---:|
| A feedback held at A release (interaction 4) | −0.33 | −0.12 | −0.28 |
| D release blind to D level and slope (1) | −0.23 | −0.09 | −0.15 |
| A release blind to D level and slope (2) | −0.24 | −0.21 | −0.21 |
| A release blind to D level | −0.17 | −0.12 | −0.15 |
| D release blind to D level | −0.09 | −0.01 | −0.05 |
| A release blind to D slope (3) | −0.04 | −0.06 | −0.04 |
| D release blind to D slope (3) | −0.06 | −0.05 | −0.09 |
| D release blind to A (5) | −0.01 | −0.01 | 0.00 |
| B read at its level in an old sheet (6) | −0.06 | −0.04 | −0.07 |
| C read at its level in an old sheet | −0.02 | −0.05 | −0.01 |
| Source A release off (8) | −0.25 | −0.20 | −0.19 |
| Sheet moved 2.5 units from the wall (7) | −0.29 | −0.20 | −0.23 |
| D release blind to the B slope | −0.10 | 0.00 | 0.00 |

The same cuts on the 12 development worlds (seeds 79301 to 79312) gave −0.33, −0.12 and −0.28 for the A feedback, −0.22, −0.08 and −0.14 for D release blind to D, and −0.06, −0.04 and −0.08 for the B clock.

Tissue quantities, final 128 h, page worlds: profile error 0.112 (neural), 0.141 (earlier rule), 0.136 (revised). Half-fall position of the A profile 0.43, 0.28, 0.35. D difference across the sheet 7.9, 6.7, 6.5. Chamber-mean D at sheet length 2: 1.28, 0.79, 1.19. A left 5 h after a pulse of 0.4: 0.098, 0.106, 0.091.

## Scores

Development worlds were used to choose the rule. The frozen rule was then scored once on the survey's 24 worlds. Intervals are paired 95% Student intervals across worlds.

| Worlds | Neural | Guide rule | Revised | Revised − neural | Revised − earlier rule |
|---|---:|---:|---:|---|---|
| Development, 79301 to 79312 | 0.746 | 0.661 | 0.673 | −0.072 [−0.084, −0.060] | +0.012 [+0.007, +0.016] |
| Survey, 67201 to 67224 | 0.750 | 0.664 | 0.674 | −0.076 [−0.081, −0.071] | +0.011 [+0.009, +0.013] |

Overview endpoints on the survey's 24 worlds: error from the target profile 0.113 (neural), 0.141 (earlier rule), 0.136 (revised); source-to-edge concentration difference 1.040, 1.056, 1.066; sheet length 7.23 for all three.

## What remains

- The neural policy also reads the slope of B, which marks the growing edge, and lowers D release there (probe 0.025 per unit slope, cut −0.10). A candidate with this term at its probed gain was rejected on development worlds: score 0.61, half-fall position 0.22, and cutting interaction 1 raised its score. The D difference therefore stays below the neural one.
- Young cells: neural A release responds to D below the threshold, and neural D release responds to A three times more steeply than in mature cells. The B clock matters at sheet lengths 2 to 4 in the neural tissue and at lengths 5 and 6 in the revised rule. In the earlier rule it mattered at length 2 through the young-sheet terms of A release, which the neural policy does not show.
- The neural policy makes surface ligands and reads contact (cut at growing cells: 0.746 to 0.719 on development worlds). The rule does not.
- A candidate without the threshold on A release, and candidates that added the B slope to A release as well, were tried on development worlds and rejected.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 104). The measurements shown on the task page are in [104.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/104.json) and [104_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/104_worlds.csv), and [task_scale_dependent_gradient.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_scale_dependent_gradient.py) draws the page from them. The probes and interventions are defined in [study_scale_dependent_gradient.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_scale_dependent_gradient.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
