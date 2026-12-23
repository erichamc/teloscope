# Cued aggregation: symbolic policy aligned with the trained policy

Policy: [aligned_cued_aggregation.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_cued_aggregation.py). Page: [task_cued_aggregation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_cued_aggregation.py). Mathematical section: [cued_aggregation.md](../../../../../paper/supplement_analyses/survey_mechanisms/math/cued_aggregation.md).

## The revised rule

A cell senses the cue $u$, local C ($c$) and the gradients of C and D. Write $T(\mathbf g;\chi,V)=V\tanh(\chi|\mathbf g|/V)\,\hat{\mathbf g}$.

- Release: C 0.55 and D 0.33 per hour, at any cue.
- $u\ge0.5$: $\mathbf s=T\big(\nabla C;\ 0.39\,(2u-1)/(1+(c/2)^2),\ 0.13\big)$.
- $u<0.5$: $\mathbf s=-T(\nabla D;0.062,0.09)-T(\nabla C;0.057,0.035)$.
- Velocity: $\mathbf v=(1-|\mathbf s|/0.13)\,\mathbf b+\mathbf s+\boldsymbol\xi$, with a fixed drift $|\mathbf b|=0.08$ per hour and jitter 0.016 per axis.

## What changed and why

Each change answers a departure measured on the task page. Constants come from open-loop probes of the trained policy on recorded cell states. None was set against the task score. Cuts are paired changes on the survey's 24 worlds with 95% Student intervals (neighbors on high-cue plateaus unless stated).

| Change | Departure it answers | Evidence |
|---|---|---|
| Drift added: a cell that senses little gradient moves at 0.08 per hour in a fixed direction, and steering replaces the drift | The trained tissue gathered into groups twice as large as the rule's. Its lone cells roam while its groups stay | With no C or D gradient the trained policy commands 0.073 (cue 1) and 0.089 (cue 0) per hour in one direction, falling to 0.031 at a C gradient of 1.5. The rule uses the mean of the two vectors. In the trained tissue lone cells move at 0.085 per hour at high cue and cells with three or more neighbors at 0.015. Removing the drift from the trained motor (the part of the command that stays the same when every sensed direction is reversed): −0.22 [−0.41, −0.03] neighbors on the worlds' own schedules and −0.29 [−0.43, −0.15] under the imposed cue. Raising it by half: +0.39 [0.22, 0.57] |
| Climb of C graded by the cue, $(2u-1)$, in place of a step at 0.5 | The trained response to a C gradient rises in proportion to the cue | Response to a gradient of 0.2: 0.005, 0.024 and 0.052 per hour at cue 0.5, 0.7 and 1. Making the trained motor read the cue as 0 or 1: +1.82 [0.93, 2.71] neighbors on plateaus with a cue of 0.5 to 0.65 |
| Climb proportional to the gradient up to the top speed, sensitivity 0.39 at cue 1, in place of $0.13\,g/(k_C(c)+g)$ | The trained cell climbs weak gradients less steeply and does not level off early | At cue 1 on low-cue states the trained response is 0.039, 0.074, 0.111 and 0.127 per hour at gradients 0.1, 0.2, 0.45 and 1 |
| Damping by local C $1/(1+(c/2)^2)$ in place of $k_C(c)=0.14+0.45c/(0.40+c)$ | The previous damping acted at $c<0.4$. The trained one acts at $c>1$ | Trained response to a gradient of 0.1 at cue 1: 0.029, 0.027, 0.016 and 0.005 per hour at $c=0$, 1, 2 and 4. Motor reads local C as zero: trained +0.57 [0.19, 0.94], previous rule +0.85, revised +0.21 |
| Pull of D at high cue removed | In groups the trained cell does not climb D. The pull exists where C is scarce and is not used | Hiding the D gradient from the motor while the cue is high: trained +0.23 [−0.04, 0.51] on the worlds' own schedules and −0.04 [−0.18, 0.10] under the imposed cue. Previous rule −0.21 [−0.26, −0.15] under both |
| Low cue: sensitivities 0.062 (D, top speed 0.09) and 0.057 (C, top speed 0.035) in place of $0.13\,g/(1.1+g)$ and $0.065\,g/(0.5+g)$ | The previous rule descended weak gradients about twice as steeply as the trained policy | Trained response on low-cue states at a gradient of 0.1: −0.0062 (D) and −0.0055 (C) per hour. Previous rule −0.0108 for both |
| Release: C 0.55, D 0.33 per hour in place of 0.36 for both | The trained policy releases more C | Trained release: C 0.42 (low cue) and 0.69 (high cue), D 0.34 and 0.32 |
| Jitter 0.016 per axis in place of 0.012 | Spread of the trained policy's sampled velocity | 0.0159 (high cue) and 0.0167 (low cue) per axis |

Tried and not adopted: a C release that rises with the cue (holding the trained secretion at its low-cue setting changed high-cue neighbors by −0.15 [−0.43, 0.12], so the cue dependence does not matter enough to add a term), a threshold of 0.45 (the trained C response changes sign there, but its D response changes sign at 0.6 and the trained tissue does not gather at a constant cue of 0.5), and a rule without the damping by local C (it leaves the response in groups two to three times too steep).

## Alignment before and after

**Responses.** Root-mean-square difference between the symbolic and trained mean responses over the probed range, divided by the range of the trained response. Probes of `pages/analysis/study_cued_aggregation.py` on recorded states of the trained policy.

| Response (page panel) | Previous rule | Revised rule |
|---|---:|---:|
| C release against the cue (C) | 1.07 | 0.41 |
| D release against the cue (C) | 0.33 | 0.29 |
| Climb of a C gradient of 0.2 against the cue (D) | 0.27 | 0.10 |
| Response to a D gradient of 0.2 against the cue | 0.36 | 0.18 |
| C gradient, high-cue states (E) | 0.10 | 0.02 |
| D gradient, high-cue states (E) | 0.43 | 0.31 |
| Climb of a C gradient of 0.1 against local C, cue 1 (F) | 0.43 | 0.19 |
| D gradient, low-cue states (G) | 0.07 | 0.04 |
| C gradient, low-cue states (G) | 0.39 | 0.29 |
| C gradient at cue 1, all states | 0.12 | 0.03 |
| D gradient at cue 0, all states | 0.16 | 0.06 |
| Drift against the C gradient, cue 1 (H) | 1.46 | 0.35 |
| Drift against the C gradient, cue 0 | 1.04 | 0.25 |
| D gradient of 0.1 against local C, first-day states (term removed) | 0.20 | 0.59 |

**Cuts.** Paired change in neighbors on the survey's 24 worlds (mean, 95% Student interval for the trained policy). "Own" is each world's cue schedule (plateaus at least 24 h old with a cue above 0.65, 20 worlds, or between 0.5 and 0.65, 13 worlds). "Imposed" is the cue set to 1 and 0 for 64 h in turn (last 16 h of the high phases).

| Cut | Trained policy | Previous rule | Revised rule |
|---|---:|---:|---:|
| C release off, own | −2.18 [−2.51, −1.84] | −0.54 | −2.09 |
| Cue inverted at the motor, own, high cue | −2.97 [−3.88, −2.06] | −1.92 | −2.26 |
| Cue inverted at the motor, own, low cue | +3.83 [3.33, 4.33] | +2.41 | +2.87 |
| Motor reads the cue as 0 or 1, own, cue 0.5 to 0.65 | +1.82 [0.93, 2.71] | 0.00 | +1.84 |
| C gradient hidden, own | −3.14 [−3.59, −2.69] | −1.28 | −2.09 |
| C gradient hidden, imposed | −3.50 [−3.64, −3.36] | −1.54 | −3.13 |
| Local C read as zero, own | +0.57 [0.19, 0.94] | +0.85 | +0.21 |
| Local C read as zero, imposed | +0.31 [0.15, 0.47] | +0.90 | +0.06 |
| D gradient hidden, imposed, 8 h after the cue falls | +1.77 [1.44, 2.10] | +1.41 | +1.68 |
| D gradient hidden, imposed, high phases | +0.81 [0.59, 1.03] | +0.94 | +0.66 |
| D gradient hidden while the cue is high, own | +0.23 [−0.04, 0.51] | −0.21 | 0.00 |
| D gradient hidden while the cue is high, imposed | −0.04 [−0.18, 0.10] | −0.21 | 0.00 |
| D pull read as if local C were zero, own | +0.48 [0.17, 0.80] | +0.41 | 0.00 |
| D pull read as if local C were zero, imposed | +0.14 [−0.04, 0.31] | +0.42 | 0.00 |
| Drift removed, own | −0.22 [−0.41, −0.03] | +0.02 | −0.24 |
| Drift removed, imposed | −0.29 [−0.43, −0.15] | +0.03 | −0.60 |
| C and D gradients hidden, own, low cue | +0.31 [0.18, 0.44] | +0.48 | +0.46 |
| D gradient × 4 at the motor, imposed | −2.52 [−2.71, −2.33] | +0.24 | −0.35 |
| C gradient × 0.25 at the motor, imposed | −2.31 [−2.42, −2.21] | −0.89 | −1.47 |
| C gradient × 4 at the motor, imposed | +0.59 [0.33, 0.85] | +0.80 | −0.25 |

**Tissue.** Imposed cue, 24 survey worlds.

| Quantity | Trained | Previous rule | Revised rule |
|---|---:|---:|---:|
| Neighbors, last 16 h of the high phases | 4.02 | 2.12 | 3.38 |
| Gather half-time from a random start (h) | 12.5 | 18.6 | 15.5 |
| Gather half-time after scattering (h) | 20.4 | 38.0 | 28.3 |
| Scatter half-time (h) | 3.80 | 4.13 | 3.86 |
| Scatter half-time at 0.25 × motor speed (h) | 12.2 | 16.3 | 17.9 |
| Neighbors 8 h after the cue falls | 0.73 | 0.16 | 0.35 |
| Spacing in groups | 0.42 | 0.56 | 0.46 |
| Nearest-neighbor distance after scattering | 1.58 | 1.77 | 1.66 |
| Groups after 64 h of high cue | 3.9 | 7.9 | 4.8 |
| Neighbors at a constant cue of 0.5, 0.55, 1 | 0.59, 4.66, 5.25 | 4.17, 4.17, 4.17 | 0.46, 3.27, 4.65 |
| Neighbors on the worlds' own high plateaus | 3.56 | 1.92 | 2.26 |
| The same on plateaus with a cue of 0.5 to 0.65 | 2.24 | 2.43 | 1.64 |

## Scores

Native task score from the survey worlds. Differences are paired by world, with 95% Student intervals.

| Worlds | Trained | Previous rule | Revised rule | Revised − trained | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, seeds 79301 to 79312 | 0.6237 | 0.6115 | 0.6115 | −0.012 [−0.053, +0.028] | −0.000 [−0.015, +0.015] |
| Survey, seeds 67201 to 67224 | 0.6394 | 0.6072 | 0.6151 | −0.024 [−0.038, −0.011] | +0.008 [−0.004, +0.020] |

Overview endpoints on the survey worlds (trained, previous, revised): nearby cells weighted by the cue level 2.09, 1.34, 1.36. Nearby cells weighted by one minus the cue level 1.28, 0.92, 0.85. The revised rule gathers more at a high cue and less at an intermediate cue than the previous rule, so the cue-weighted endpoint is unchanged.

The rule was chosen on the development worlds. One constant was corrected after a first scoring on the survey worlds: the drift was 0.10 per hour (the speed of lone cells in the trained tissue) and became 0.08 (the mean of the two probed drift vectors) when the page's drift probe and the symmetric drift cut were added. The earlier value scored 0.6199 on the survey worlds and 0.6096 on the development worlds. No constant was changed in response to a score.

## Departures that remain

- The trained tissue still gathers faster and into larger groups (table above). On states from the first 3 h of an episode the trained cell climbs C at 1.24 per unit gradient at cue 1 (the rule: 0.38) and D at 0.35. The sensitivity falls as the cell's own ligand B accumulates. The rule has no ligand B.
- The trained cell climbs D weakly where local C is below about 1 and descends steep D gradients at high cue. The rule ignores D at high cue, because hiding the D gradient at high cue does not change gathering in the trained tissue. Two cuts therefore act on the trained tissue and not on the rule: reading the D pull as if local C were zero, and quadrupling the D gradient.
- The trained cell raises C release with the cue (0.49 to 0.68 per hour). The rule releases 0.55 at any cue.
- At low cue the trained cell climbs C gradients steeper than about 1.2, and it fails to scatter when the C gradient at the motor is quadrupled. The rule scatters.
- Scattering at a quarter of the native motor speed takes 12.2 h in the trained tissue and 17.9 h under the rule. The trained motor also reads ligands A and B (hiding both slows its scattering from 3.8 to 5.6 h). That response was not resolved.
- In groups the trained sensitivity to C depends less on local C than the rule's (response to a gradient of 0.1 on high-cue states at their own cue: 0.014 at $c=0$ and 0.010 at $c=2$, against 0.029 and 0.015).

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 001). The measurements shown on the task page are in [001.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/001.json) and [001_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/001_worlds.csv), and [task_cued_aggregation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_cued_aggregation.py) draws the page from them. The probes and interventions are defined in [study_cued_aggregation.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_cued_aggregation.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
