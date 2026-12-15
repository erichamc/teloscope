# Developmental zonation: the symbolic policy aligned with the trained policy

The policy is [aligned_developmental_zonation.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_developmental_zonation.py). It replaces the guide policy of the group "lineage" (`feedback/lineage.py` of the mechanism-browser guide, which extends `clean-developmental_zonation/work/candidate.py`) for Developmental zonation. The aim was a rule that works the way the trained (neural) policy works. No constant was set against the task score.

## What changed and why

| | Previous rule | Revised rule | Measurement on the neural policy |
|---|---|---|---|
| D release of terminal cells | 0.29 per hour at any D | 0.19 to 0.26 (far fate) and 0.20 to 0.28 (near fate), rising with D | 0.18 to 0.27 in the tissue. With 0.29, D at the basal stems reached 6 after 61 h, against 75 h in the neural tissue |
| Division of basal stems | σ[(9 − D)/0.7] σ[(0.8 − C)/0.12] | σ[(6.8 − 2.9 C − D)/1.0] | Half-maximal at D = 5.0 on the states in which stems divide. Falls from 0.80 to 0.11 as contact rises from 0 to 1.6. Hiding contact adds 13 cells |
| Fate of a basal daughter | σ[−1.09 + 0.578 D − 0.35 B − 0.32 B′] | σ[−1.94 + 0.77 D − 0.36 B − 0.59 B′] | Hiding the slope lowers the far-fate share of the middle zone by 0.32 (previous rule 0.20) |
| Division of mobile stems | The basal law: braked by D and by contact | σ[(4.3 + 0.065 D² − B)/1.5] | Rises with D (0.16 at D = 0, 0.90 at D = 16), falls with B (1.00 at B = 0, 0.01 at B = 16), flat in contact |
| Daughters of mobile stems (mobile, far, near) | 0.10, 0.75, 0.15 | 0.20, 0.65, 0.15 | 0.18, 0.67, 0.15 of births in the tissue |
| Death of mobile stems, D term | 0.2 σ[(D − 10)/0.7] | 0.13 σ[(D − 11.5)/1.1] | Reaches 0.13 per hour |
| Speed of mobile stems | 0.23 | 0.21 | 0.21 on recorded states |
| Release of mobile stems (B, D) | 0.138, 0.081 at any D | B 0.125 to 0.56 rising with D, D 0.11 | B 0.09 to 0.51 across recorded D, D 0.10 to 0.12 against D |
| Mobile daughters of a basal stem | 0.075 | 0.085 | 0.085 on recorded states |
| B release of base cells at high D | 0.154 | 0.10 | 0.11 after 256 h |

Every other part of the rule is unchanged: the release table of base cells, basal stems and terminal cells, the contact term of mobile-stem death, the lateral motion of mobile stems and the surface ligand.

## How the constants were set

All fits use the recorded native inputs of one world (`inputs/clean-developmental_zonation/references`), evaluated with the neural policy (mean of 8 sampled actions per state).

- Basal stems: the 990 recorded states with sensed D below 9, the period in which stems divide. D, B, the slope of B and contact (both surface readings together) were each exchanged among states with probability one half, four times over, so that the four inputs vary independently and every other input keeps its recorded value. Division: binomial likelihood. Fate: least squares on the far-fate share. The same forms fitted to the unshuffled states give (6.9, 3.1, 1.13) for division and (−2.4, 0.82, −0.36, −0.68) for fate.
- Mobile stems: all 1,309 recorded states, shuffled the same way. Division: binomial likelihood. A threshold linear in D, 1.7 + 0.9 D, fits nearly as well (R² 0.81 against 0.83) but understates division at low D and at high D. Daughter shares: mean weighted by the division probability on recorded states. Death: fit to the response against D (panel K of the task page).
- Release: steady release (synthesis × release/(decay + release)) on recorded states, binned by sensed D.

## Alignment of responses

Root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response. Probes of `pages/analysis/study_developmental_zonation.py`. Letters are panels of the task page.

| Response | Previous | Revised | Neural range |
|---|---:|---:|---:|
| C. Basal far-fate share against B | 0.13 | 0.02 | 0.80 |
| E. Basal far-fate share against D | 0.09 | 0.06 | 0.87 |
| Basal far-fate share against the slope of B | 0.17 | 0.04 | 0.81 |
| G. Basal division against D, contact 0.2 | 0.26 | 0.03 | 0.99 |
| G. Basal division against D, contact 1 | 0.34 | 0.01 | 0.97 |
| Basal division against D, contact as recorded | 0.25 | 0.02 | 0.98 |
| Basal division against contact | 0.28 | 0.10 | 0.69 |
| Basal division against B | 0.46 | 0.35 | 0.45 |
| J. Mobile division against B, D = 2 | 0.62 | 0.04 | 0.98 |
| J. Mobile division against B, D = 10 | 0.55 | 0.04 | 1.00 |
| Mobile division against B, D as recorded | 0.43 | 0.03 | 0.99 |
| Mobile division against D | 0.82 | 0.05 | 0.78 |
| Mobile division against contact | 5.01 | 0.32 | 0.07 |
| K. Mobile death against D | 0.51 | 0.04 | 0.12 |
| Mobile death against contact | 0.17 | 0.19 | 0.28 |
| Mobile self-renewal share against D | 1.22 | 0.90 | 0.30 |
| Mobile outward speed against D | 0.67 | 0.43 | 0.06 |
| Mobile outward speed against B | 0.37 | 0.30 | 0.12 |
| Base-cell release of B against D | 0.42 | 0.29 | 0.21 |
| Base-cell release of D against D | 1.02 | 1.02 | 0.06 |
| Basal-stem release of B against D | 0.29 | 0.29 | 0.18 |
| Basal-stem release of D against D | 0.47 | 0.47 | 0.08 |
| Mobile-stem release of B against D | 0.66 | 0.10 | 0.49 |
| Mobile-stem release of D against D | 1.49 | 0.39 | 0.02 |
| Far-fate release of B against D | 0.21 | 0.21 | 0.09 |
| Far-fate release of D against D | 0.47 | 0.41 | 0.08 |
| Near-fate release of B against D | 0.25 | 0.25 | 0.04 |
| Near-fate release of D against D | 0.54 | 0.09 | 0.12 |

## Alignment of interventions

Mean change from the uncut tissue in 12 matched worlds (seeds 67201 to 67212), with the half-width of the paired 95% interval. Only the named decision reads the value shown.

| Cut | Quantity | Neural | Previous | Revised |
|---|---|---:|---:|---:|
| Fate reads B = 2 | Far-fate share, near zone | +0.54 ± 0.06 | +0.50 ± 0.10 | +0.49 ± 0.04 |
| Fate reads D = 1 | Far-fate share, middle zone | −0.37 ± 0.05 | −0.33 ± 0.05 | −0.36 ± 0.10 |
| Fate reads no slope | Far-fate share, middle zone | −0.32 ± 0.04 | −0.20 ± 0.06 | −0.31 ± 0.07 |
| Division reads D = 5 | Terminal cells | +74 ± 5 (limit) | +66 ± 6 | +48 ± 7 |
| Basal division reads no contact | Terminal cells | +13.2 ± 4.1 | +1.0 ± 1.9 | +4.8 ± 5.7 |
| Basal division reads B = 6 | Terminal cells | −2.8 ± 3.6 | 0 | 0 |
| Mobile division reads D = 1 | Terminal cells from mobile stems | −4.8 ± 2.3 | +0.9 ± 1.1 | −12.3 ± 5.7 |
| Mobile division reads B = 2 | Terminal cells from mobile stems | +10.2 ± 4.7 | 0 | +18.7 ± 10.3 |
| Mobile division reads B = 16 | Terminal cells from mobile stems | −13.7 ± 5.1 | 0 | −27.6 ± 10.0 |
| Mobile stems cannot move outward | Cells in the far zone | −6.5 ± 4.1 | −6.5 ± 3.8 | −7.1 ± 5.2 |
| No mobile stems | Cells in the far zone | −11.3 ± 5.9 | −10.5 ± 6.2 | −14.7 ± 4.9 |

One cut fits less well than before. When the division decision reads D = 5 the revised tissue reaches 138 cells, against 152 before and the limit of 160 in the neural tissue. D = 5 is now the level at which the rule halves division, as it is for the neural policy, where it used to be far below the brake. The neural tissue outgrows the rule in this condition because its basal stems multiply from 8 to 24.

## Tissue

24 survey worlds (seeds 67201 to 67224).

| Quantity | Neural | Previous | Revised |
|---|---:|---:|---:|
| Final terminal cells | 87.4 | 84.9 | 89.6 |
| Far-fate share, near, middle, far zone | 0.20, 0.51, 0.75 | 0.29, 0.47, 0.72 | 0.27, 0.52, 0.75 |
| Hour at which D at the stems reaches 6 and 9 | 75, 123 | 61, 94 | 75, 124 |
| D at the stems at which far-fate output per stem peaks | 5 | 9 | 5 |
| Terminal cells from basal stems | 57.8 | 61.9 | 56.7 |
| Terminal cells from mobile stems | 29.6 | 23.0 | 32.9 |
| Mobile stems born (from basal stems, from mobile stems) | 5.7, 6.7 | 5.3, 2.4 | 5.6, 8.0 |
| Final cells at D synthesis × 0.5, 0.7, 1.4, 2 (12 worlds) | 129, 116, 74, 65 | 132, 114, 63, 52 | 122, 109, 72, 58 |
| Cells at 512 h after removal of half at 256 h (12 worlds) | 69 | 75 | 78 |

## Scores

Native task score. Development worlds are seeds 79301 to 79312, on which the candidate was chosen and frozen. Survey worlds are seeds 67201 to 67224, scored once after freezing. Differences are paired by world, with 95% Student intervals.

| Worlds | Neural | Previous | Revised | Revised − neural | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development (12) | 0.143 | 0.167 | 0.126 | −0.016 (−0.115 to 0.082) | −0.041 (−0.139 to 0.057) |
| Survey (24) | 0.179 | 0.158 | 0.164 | −0.015 (−0.057 to 0.027) | +0.006 (−0.055 to 0.067) |

Endpoints of the overview page on the survey worlds (neural, previous, revised): differentiated cells per zone 28.8, 28.1, 29.6. Regional fate-count error 6.7, 7.8, 7.2. Residual progenitors 9.1, 7.6, 7.9.

## Tried and not adopted

- Fits on all recorded states of basal stems (hours 0 to 256) gave a brake at 7.8 − 3.0 C and a flatter fate response to D (0.48). The tissue then made 93 cells on the development worlds (neural 89), because most recorded states are late and the decision is made early. The fits were moved to the states in which stems divide.
- B in the division of basal stems, σ[(4.45 + 0.22 B − 3.0 C − D)/0.81]. The neural response to B is clear in the probe (0.40 at B = 0, 0.85 at B = 24). In closed loop, a rule with this term loses 16 ± 4 basal daughters when the division reads B = 6, and the neural tissue loses 3 ± 5. The term was left out. With it the rule made 92 cells on the development worlds.
- The linear threshold for mobile-stem division, 1.7 + 0.9 D. Simpler, but it left the cut "mobile division reads D = 1" as strong as the quadratic form and matched the open-loop response less well.

## Departures that remain

- Far-fate share of the near zone, 0.27 against 0.20. No probed response explains it.
- Neural basal stems divide more at high B (open loop only, see above) and renew themselves in 1 to 2% of divisions (their number rises from 7.6 to 8.7).
- Neural mobile stems shift their daughters toward self-renewal as D rises (0.30 at D = 0, 0.60 at D = 12) and slow down where B is low (0.10 at B = 0, 0.22 above B = 12). The cuts on their division act about twice as strongly in the rule.
- Hiding contact from basal division adds 13 cells to the neural tissue and 5 to the rule.

## Reproduce

```sh
cd paper/supplement_analyses/survey_mechanisms
python pages/tools/score.py developmental_zonation --policy refinements/aligned_developmental_zonation.py --out ../../../../biomarl/analysis_outputs/survey_mechanism_pages/developmental_zonation/aligned/score
python pages/tools/sim.py developmental_zonation --study pages/analysis/study_developmental_zonation.py --policy refinements/aligned_developmental_zonation.py --probe --out ../../../../biomarl/analysis_outputs/survey_mechanism_pages/developmental_zonation
```

The task page docstring (`pages/task_developmental_zonation.py`) lists the replays behind the page data. Raw output of this study is under `analysis_outputs/survey_mechanism_pages/developmental_zonation/aligned/` (previous rule: `previous/`, `previous_probe/`, `score_previous/`. Development worlds: `dev/`).
