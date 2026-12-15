# Immune surveillance: sentinel rule aligned with the neural policy

Policy: [aligned_immune_surveillance.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_immune_surveillance.py). It replaces the guide policy (`other_models._patrol` on the base `candidate.py`) as the symbolic policy of Immune surveillance. The aim was a rule that responds as the neural policy responds, not a higher score. Every changed constant comes from an open-loop probe of the neural policy on recorded sentinel states ([study_immune_surveillance.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_immune_surveillance.py)).

## The rule

A sentinel senses target contact $c$ with its direction, healthy contact $h$ with its direction, and the slopes of ligands B and D, which every sentinel makes.

| Action | Previous rule | Revised rule |
|---|---|---|
| Effector production | $0.1/(1+h)+0.3\,(c-0.5)_+$ | $0.085/(1+h)+0.35\,(c-0.5-0.4h)_+$ |
| Division, per hour | 0.1 if $c>1$ | $0.2\,(c-0.5-1.4h)_+$ |
| Pursuit, $c>0$ | $0.23\,\hat{\mathbf d}$ | $0.21\,\hat{\mathbf d}$ |
| Patrol, $c=0$ | $m(h)\,[\mathbf v_0-0.5\,\nabla u_D/(0.1+u_D)]$ | $m(h)\,[\mathbf v_0-0.25\,\nabla u_D-0.045\,\hat{\mathbf n}(\hat{\mathbf n}\cdot\nabla u_B)]$ |
| Slowing, $m(h)$ | $0.25+0.75\min(h,1)$ | $0.55+0.45\min(h,1)$ |
| Ligands made | D | B and D, at the same rate |

Unchanged: the shared heading $\mathbf v_0=(0.16,-0.04)$, the turn away from healthy contact (0.105), the velocity noise.

## What changed and why

| Change | Departure it answers | Evidence from the neural policy |
|---|---|---|
| Arming threshold $0.5+0.4h$, slope 0.35 | The neural policy arms only above $c\approx1$ in intact tissue | The threshold moves with healthy contact: 0.49, 0.65, 0.85, 0.98, 1.31 at $h=0$, 0.5, 1, 1.27, 2. Least squares over 65 points gives slope 0.33 to 0.43 depending on the range of $c$ |
| Resting production 0.085 | Patrol effector 0.43 against 0.37 | Response to $h$ alone: $0.087/(1+h)$ by least squares |
| Graded division, restrained by $h$ | The rule stepped to 0.1 at $c=1$ | Least squares $0.19\,(c-0.53-1.42h)_+$ |
| Pursuit 0.21 | 0.23 against 0.21 | Mean over $c=0.25$ to 3 at a unit direction |
| D gain 0.25, no division by the level | The rule responded twice as strongly, and 3.1 times more at half the D level than at double | Neural $-0.246$, $-0.246$, $-0.236$ per unit slope at half, natural and double level |
| B made and read, across the heading | The neural policy steers down the slope of B. The rule did not make B | Neural $-0.051$ per unit slope across the heading, $+0.004$ along it. Hiding the B slope raises the untouched fraction by 0.050 (95% interval 0.033 to 0.067) |
| Slowing floor 0.55 | The rule slowed to 0.25 without healthy contact | Neural speed at $h=0$ is 0.57 of its natural value |

## Response alignment

Root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response. 1,500 recorded patrol states, 4 samples of the neural policy per state.

| Response (page panel) | Previous | Revised |
|---|---:|---:|
| C. Pursuit speed by target contact | 0.085 | 0.025 |
| D. Effector by target contact at healthy contact 0, 1, 2 | 0.143 | 0.045 |
| Effector by target contact, other inputs as recorded | 0.120 | 0.031 |
| E. Effector by healthy contact | 0.119 | 0.033 |
| F. Division by target contact at healthy contact 0, 1 | 0.281 | 0.047 |
| Division by target contact, other inputs as recorded | 0.493 | 0.118 |
| G. Velocity across the heading by slope of D | 0.357 | 0.094 |
| H. Velocity across the heading by slope of B | 0.360 | 0.068 |
| Patrol speed by healthy contact | 0.178 | 0.134 |

Gains per unit slope (least squares over ±3 standard deviations): D across the heading, neural $-0.246$, previous $-0.524$, revised $-0.245$. D along the heading, neural $-0.093$, previous $-0.509$, revised $-0.244$. B across the heading, neural $-0.051$, previous 0, revised $-0.041$.

## Intervention alignment

Survey worlds 67201 to 67212, paired within world. Effects are the cut minus the intact tissue, with 95% Student intervals where given.

| Cut | Measure | Neural | Previous | Revised |
|---|---|---:|---:|---:|
| Movement blind to target | Targets at end | 218 | 256 | 172 |
| Headings exchanged on patrol | Healthy cells lost | +3.0 (−0.9 to 6.9) | +9.0 (4.0 to 14.0) | +14.9 (−3.8 to 33.7) |
| Headings exchanged in pursuit | Healthy cells lost | +140 | +137 | +139 |
| Effector blind to target | Targets at end | 256 | 40 | 128 |
| Effector blind to target | Healthy cells lost | −4 | +75 | +82 |
| Effector blind to healthy | Healthy cells lost | +134 | +168 | +155 |
| Effector blind to healthy | Patrol effector | 0.80 | 0.97 | 0.83 |
| Arming blind to healthy | First contact to first kill (h) | −3.1 (−5.9 to −0.4) | 0, no such term | −4.1 (−6.9 to −1.3) |
| No division | Worlds cleared of 12 | 11 | 12 | 11 |
| No division | Peak targets | +13.6 | +1.1 | +14.1 |
| D slope hidden | Targets untouched at 16 h | +0.040 | +0.180 | +0.078 |
| B slope hidden | Targets untouched at 16 h | +0.050 | 0 | +0.039 |
| B and D slopes hidden | Targets untouched at 16 h | +0.086 | +0.180 | +0.138 |
| All four slopes hidden | Targets untouched at 16 h | +0.170 | +0.180 | +0.138 |
| Healthy turn removed | Healthy cells lost | +1.3 | −1.0 | −2.3 |

Two cuts stay apart. Without arming, the sentinels of either rule crowd on the targets and kill by summed patrol doses. With headings exchanged on patrol, the revised rule loses more healthy cells on average than the previous one, with a wide interval.

## Tissue quantities

24 survey worlds (67201 to 67224).

| Quantity | Neural | Previous | Revised |
|---|---:|---:|---:|
| Patrol effector | 0.373 | 0.432 | 0.366 |
| Targets untouched at 16 h | 0.410 | 0.361 | 0.401 |
| Distance to nearest sentinel, hours 32 to 48 | 1.98 | 2.26 | 1.96 |
| Sites visited per 16 h | 0.782 | 0.851 | 0.797 |
| Effector 12 h after a contact ends | 0.57 | 0.75 | 0.65 |
| Hours above the killing dose after a contact | 5 | 12 | 8 |
| First contact to first kill, lone target (h) | 14.4 | 9.1 | 17.8 |
| First contact to first kill, two or more targets (h) | 4.4 | 4.1 | 6.4 |
| Time to the last target (h) | 44.9 | 36.8 | 59.4 |
| Peak targets | 13.8 | 11.4 | 21.6 |
| Healthy cells lost | 3.6 | 4.3 | 6.2 |

The revised rule matches the patrol (effector, spacing, search) and the decay after contact better than the previous rule. It clears more slowly than the neural policy, where the previous rule cleared faster. On time to the last target, peak targets and healthy cells lost the previous rule was closer.

## Scores

Native task score (maximum 3) and the endpoints of the overview page, from `pages/tools/score.py`.

| Worlds | Neural | Previous | Revised | Revised − neural | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, 79301 to 79312 | 2.987 | 2.989 | 2.972 | −0.015 (−0.036 to 0.006) | −0.017 (−0.050 to 0.017) |
| Survey, 67201 to 67224 | 2.990 | 2.991 | 2.979 | −0.011 (−0.021 to −0.0003) | −0.012 (−0.021 to −0.002) |

| Endpoint, survey worlds | Neural | Previous | Revised | Revised − neural |
|---|---:|---:|---:|---:|
| Healthy cell identities lost | 3.63 | 4.33 | 6.25 | 2.6 (0.3 to 4.9) |
| Healthy cell census | 99.990 | 99.988 | 99.980 | −0.010 (−0.024 to 0.004) |
| Target burden (cell-hours) | 286 | 242 | 599 | 313 (18 to 608) |
| Targets remaining at the end | 0 | 0 | 0 | 0 |

The candidate was frozen on development worlds and scored once on the survey worlds. The survey agrees with development. The score is 0.4% lower than the previous rule. All 24 worlds are cleared and the healthy census is 99.98. The loss is the price of the neural arming threshold: a sentinel in intact tissue does not arm against a single target, waits for it to divide, and so lets lineages grow larger before the first kill.

## Tried and not adopted

All on development worlds 79301 to 79324.

- **Steering only across the heading, for D as well as B.** It matches the weak neural response along the heading slightly better. With patrol headings exchanged it lost 23 (9 to 38) and 38 (20 to 56) more healthy cells in two sets of 12 worlds, against 2.0 and 3.4 for the neural policy and 5.7 and 12.0 for the adopted form. The exchange keeps each sentinel's speed, and with it the response along the heading.
- **Silencing.** The neural policy lowers the release of every ligand when it touches a target, to 0.29 (B) and 0.43 (D) of the patrol release. Hiding the target from neural secretion raised the target burden by 262 cell-hours (35 to 489) and delayed the last target by 36 h (17 to 56). A second candidate with secretion at 0.35 during target contact (and pursuit at 0.23) scored 2.953, against 2.980 with that term cut, and lost 10.3 against 4.8 healthy cells. The term does not help the rule as it helps the neural policy, so it was dropped and the frozen candidate kept. This candidate was tried after the survey scoring of the first and was never scored on the survey worlds.
- **Steeper arming (0.45 above $0.6+0.4h$),** the least-squares fit over $c\le1.75$. First contact to first kill 13.1 h against 13.0 h. No change, so the constants fitted over the whole range stay.
- **Restraint by contact with other sentinels.** Neural effector production falls from 0.041 to 0.010 as contact with other sentinels rises from 0 to 2. Hiding that input from the neural effector changes nothing in the intact tissue (healthy losses +1.3, −1.7 to 4.2). It explains the cut without arming, where the neural sentinels lose 43 healthy cells with the input hidden and 0.3 with it. Not added, because it has no effect in the intact tissue and needs a marker the rule does not make.

## Departures that remain

1. Clearance is slower than in the neural tissue (table above). The cause in the cell's responses is not identified. Silencing is the one known candidate.
2. The neural policy silences secretion on target contact and restrains its effector on sentinel contact. The rule does neither.
3. The neural policy also makes ligands A and C and reads their slopes (hiding all four slopes costs 0.170, hiding B and D 0.086). Its response to the slope of D along the heading is 0.09, against 0.24 in the rule.
4. Neural production dips to 0.02 at weak target contact and saturates near 0.85. The rule is flat below the threshold and linear above it.
5. Without arming, and with headings exchanged on patrol, the rule loses more healthy cells than the neural policy.

## Reproduce

```sh
cd paper/supplement_analyses/survey_mechanisms
P=refinements/aligned_immune_surveillance.py; R=../../../../biomarl/analysis_outputs/survey_mechanism_pages/immune_surveillance/aligned
python pages/tools/score.py immune_surveillance --policy $P --out $R/score
python pages/tools/score.py immune_surveillance --arm neural --out $R/score_neural
python pages/tools/sim.py immune_surveillance --study pages/analysis/study_immune_surveillance.py --probe --policy $P --out $R
python pages/tools/sim.py immune_surveillance --study pages/analysis/study_immune_surveillance.py --arm neural symbolic --policy $P --conditions native ... --out $R
python pages/analysis/model_immune_surveillance.py
```

The condition lists are in the docstring of [task_immune_surveillance.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_immune_surveillance.py). `$R/previous/probe.npz` and `$R/score_previous` hold the same probe and score for the previous rule, made with the guide policy (no `--policy`) before this rule was registered. The executable code of `aligned_immune_surveillance.py` is the frozen candidate (file hash at scoring 8a271d81…, docstring edited since).
