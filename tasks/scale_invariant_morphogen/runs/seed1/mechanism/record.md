# Scale-invariant morphogen: a symbolic rule aligned with the neural policy

The task page of Fig. S_survey_mechanisms tested every interaction of the symbolic rule on the trained (neural) policy and found three departures: the neural policy reads C in its A decision, its patch radius is about a quarter as sensitive to the B and D readings, and its patch does not follow colony size. This record describes a revised rule, [aligned_scale_invariant_morphogen.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_scale_invariant_morphogen.py), that works more nearly as the neural policy does, and what still differs. The aim was alignment of the mechanism, not a higher task score.

## The revised rule

Every cell senses A, B, C, D and the slopes of B and D once per hour.

- Relay (kept). Sensed D raises B and D secretion: $q_B=0.004+0.212D/(D+0.70)+\epsilon$, $q_D^0=0.0004+0.214D/(D+1.35)+\epsilon$. C is secreted at 0.15 per hour.
- Before take-off ($D<0.5$, kept). $q_A=\mathrm{clip}[0.066+0.35(1.1-A),0,1]/1.01$.
- After take-off. Balance $u=B+4.2C-2.2D-1.8|\nabla B|-8.5|\nabla D|$, switch $T=1/(1+e^{-(u+5)/5})$, $q_A=0.16\,T\max(0,1-A/1.6)$ and $q_D=q_D^0(1-0.35T)$.
- Each $q$ is released from a store with fixed supply, so the amount released follows $q$ within the hour.

## What changed and why

| Change | Departure it answers (neural policy) | Previous rule |
|---|---|---|
| A linear balance of levels and slopes replaces the B:D ratio discounted by normalized slopes | With B, D and their slopes scaled together by 0.25, 0.5, 1, 2 and 4, cells 1.0 to 1.5 from the center secrete 0.200, 0.092, 0.025, 0.009 and 0.005 A per hour. Patch radius changes by 0.24 between D readings of 0.9 and 1.1 times | The same secretion at every factor (0.04 to 0.05). Radius change 0.69 |
| C enters the A decision with weight 4.2 | A secretion rises from 0.009 to 0.073 as sensed C goes from 0 to 5. With C hidden from the A decision the patch radius falls from 1.31 to 0.72 | C not read. Radius 1.30 in both cases |
| Proportional feedback, $0.16\,T(1-A/1.6)$ | A secretion of core cells falls from 0.167 to 0.054 as A goes from 0 to 1 (slope 0.11), and the slope scales with the output | Slope 0.35, added to the target |
| A released from a kept store | The neural policy sets A secretion by its release fraction (0.03 outside the patch, 0.27 in the core) at nearly constant production. Peak core A after a washout 1.04 | Store emptied every hour. Peak 1.69 |
| Cells that make A lower their D secretion by $0.35\,T$, relay amplitude 0.214 | D secretion is 0.13 per hour in the patch core and 0.19 outside, and falls from 0.20 to 0.09 as the B reading goes from 0.5 to 2 times. When the D secretion decision reads half the B, the patch radius falls from 1.31 to 0.99 | Uniform D secretion. No effect of that cut |

The eight constants of the A decision come from one least-squares fit of $q_A$ to the mean neural A secretion on 30,000 recorded cell-hours (12 worlds, all hours) and on two-input probe grids of 6,000 mature cell-hours (B, C, D and A readings and the two slopes). The factor $1-0.35T$ and the amplitude 0.214 come from the ratio of the neural D secretion to the previous relay curve on the recorded cell-hours, binned by $T$ (1.06 at $T<0.1$, 0.69 at $T>0.9$). No constant was set from a tissue quantity or from the score. Scratch probes and fits are not versioned. The page probes of `pages/analysis/study_scale_invariant_morphogen.py` reproduce every number quoted here.

Tried and not kept: the same A decision without the D reduction. On six development worlds its mature patch was 1.21 (neural 1.33), its radius with slopes doubled 0.62 (neural 0.92) and with the D reading at 1.25 times 0.64 (neural 0.93), each worse than with the reduction (1.35, 0.81, 0.87). A version in which the balance also raised C secretion gave the same radii as the version without it and was dropped as unnecessary.

## Alignment before and after

Responses: root-mean-square difference between the symbolic and neural mean response over the probed range, divided by the range of the neural response (probe sets of the page).

| Response | Previous | Revised |
|---|---:|---:|
| B secretion against sensed D (1) | 0.18 | 0.18 |
| D secretion against sensed D (1) | 0.13 | 0.19 |
| A secretion against B reading (2) | 1.27 | 0.07 |
| A secretion against D reading (3) | 0.73 | 0.35 |
| A secretion against D reading, 0.2 times and above | 0.61 | 0.11 |
| A secretion against slopes (4) | 0.63 | 0.05 |
| A secretion against sensed C (5) | 0.50 | 0.06 |
| A secretion against sensed A (6) | 0.75 | 0.09 |
| D secretion against B reading (7) | 0.49 | 0.24 |
| A secretion against B and D scaled together | 0.36 | 0.21 |
| A secretion against sensed A before take-off | 0.31 | 0.31 |

Closed-loop cuts and tissue quantities on the page's 12 matched worlds (seeds 67201 to 67212). Patch radius unless stated.

| Condition | Neural | Previous | Revised |
|---|---:|---:|---:|
| Intact | 1.31 | 1.30 | 1.34 |
| Relay off, D at center | 0.89 | 0.04 | 0.04 |
| B hidden | 0.00 | 0.00 | 0.00 |
| D hidden | 3.08 | 3.17 | 3.17 |
| Slopes read at 0, 0.5, 2 times | 2.56, 1.75, 0.89 | 2.72, 1.83, 0.78 | 3.04, 1.97, 0.79 |
| C read at 0, 0.5, 2 times | 0.72, 1.11, 1.64 | 1.30, 1.30, 1.30 | 0.86, 1.12, 1.69 |
| B read at 0.6, 0.8, 1.25, 2 times | 0.53, 1.08, 1.51, 1.94 | 0.00, 0.26, 1.94, 2.70 | 0.65, 1.08, 1.56, 1.91 |
| D read at 0.5, 0.8, 1.25, 1.5 times | 2.09, 1.56, 0.90, 0.12 | 2.70, 1.94, 0.26, 0.00 | 2.22, 1.70, 0.85, 0.12 |
| D secretion reads half the B | 0.99 | 1.30 | 1.07 |
| Core A one hour after washout | 0.75 | 0.87 | 0.61 |
| Peak core A after washout | 1.06 | 1.71 | 1.00 |
| Core A one hour after washout, A reading fixed | 0.19 | 0.35 | 0.23 |
| Score with A reading fixed at 1 | 0.79 | 0.49 | 0.74 |
| Smallest radius between hours 60 and 140 (mean of worlds) | 1.10 | 0.76 | 0.93 |
| Colony held at 16, 24, 32 cells | 1.19, 1.27, 1.19 | 1.11, 1.14, 1.19 | 0.87, 0.91, 0.97 |
| Colony held at 48, 64, 96 cells | 1.16, 1.17, 1.23 | 1.31, 1.36, 1.37 | 1.10, 1.20, 1.32 |
| Colony size when D passes 0.5 (cells) | 33 | 27 | 24 |

Two quantities that matched before are worse. With slopes hidden the revised patch covers the colony (3.04, neural 2.56, previous 2.72). In colonies held at 16 to 32 cells the revised patch is smaller than the neural patch by 0.2 to 0.35, where the previous rule was within 0.13. Both are stated on the page. The cause of the second is identified: at 16 cells the neural relay has not taken off (D 0.46, rule 1.9), and at 24 and 32 cells the neural policy lowers B secretion in the patch core (0.10 against 0.22 per hour farther out, rule 0.19 everywhere), which flattens B. The D response of the relay is also slightly worse (0.13 to 0.19), because the reduction of D secretion applies in young colonies where the neural policy does not yet show it.

## Scores

Native task score, mean over worlds. Paired differences with 95% Student intervals over worlds.

| Worlds | Neural | Previous | Revised | Revised minus neural | Revised minus previous |
|---|---:|---:|---:|---|---|
| Development, seeds 79301 to 79312 | 0.867 | 0.812 | 0.841 | −0.026 [−0.038, −0.014] | +0.029 [+0.025, +0.033] |
| Survey, seeds 67201 to 67224 | 0.861 | 0.808 | 0.836 | −0.025 [−0.033, −0.016] | +0.029 [+0.026, +0.031] |

The rule was chosen and frozen on the development worlds and scored once on the survey worlds. The two sets agree.

Overview endpoints on the survey's 24 worlds (final 128 h): equivalent patch radius above half target 1.319 neural, 1.247 previous, 1.261 revised. Concentration inside the target disc 0.948, 0.987, 0.929. Root-mean-square concentration outside the target disc 0.164, 0.148, 0.146.

## What still differs

- Small held colonies and slopes hidden, as above.
- The neural relay takes off at 33 cells (rule 24) and depends on C. With C fixed at 1.5 in every decision the neural colony holds 110 cells at take-off. With C hidden from every decision the neural D falls to 8.7 and its patch widens to 1.83, while the rule's patch shrinks to 0.67. The relay was left unchanged: its neural form (B, C and D secretion switched on when D exceeds a threshold that rises with B and C) would need a second mechanism.
- The neural policy secretes more C inside the patch (0.22 per hour) than at the colony edge (0.11). The rule secretes 0.15 everywhere.
- The neural patch does not dip during growth (smallest mean radius 1.19, rule 1.09), and its refill after a washout is faster in the first hour.
- Before take-off the neural feedback is steeper than the rule's early branch.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 023). The measurements shown on the task page are in [023.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/023.json) and [023_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/023_worlds.csv), and [task_scale_invariant_morphogen.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_scale_invariant_morphogen.py) draws the page from them. The probes and interventions are defined in [study_scale_invariant_morphogen.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_scale_invariant_morphogen.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
