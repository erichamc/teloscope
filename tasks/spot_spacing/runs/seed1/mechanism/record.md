# Spot spacing: aligning the symbolic rule with the neural policy

Policy: [aligned_spot_spacing.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_spot_spacing.py). It replaces the earlier rule on the task page and in the mathematical section. The aim was a rule that responds as the neural policy responds, not a higher score.

## What changed and why

A cell reads two contact sums, the non-spot marker $a$ and the spot marker $b$. The earlier rule was: a non-spot claims at 0.25 per hour when $b<0.1$ and 0.0013 otherwise, and a spot withdraws with $q_0+(0.99363-q_0)\,b^n/(K^n+b^n)$, $q_0=0.0014+0.1625\,e^{-a}$, $K=1.8899$, $n=3.1935$. The revised rule keeps this form and lets the non-spot marker act in three places.

| Term | Earlier | Revised | Departure it answers | Evidence in the neural policy |
|---|---|---|---|---|
| Eviction half-point | $K=1.89$ | $K(a)=0.68+0.009\,a$ | The neural sheet pruned touching spots three hours sooner (fewest spots at hour 4 against 7) | Half-point 0.57, 0.80, 1.37, 2.20 at $a=0$, 13, 80, 150 (1,000 recorded spots beside a spot). Holding $a$ at 100 for those spots delays pruning: 36 to 53 spots at hour 3 (earlier rule 53 to 54) |
| Protection of a lone spot | $0.1625\,e^{-a}$ | $0.1625/(1+(a/1.1)^{1.5})$ | The neural response has a tail, and the neural sheet gains spots sooner when protection is weakened | 1.2% per hour at $a=7.6$ and 0.5% at $a=15$, where $e^{-a}$ gives 0.15% and 0.14%. With the reading × 0.1, lone spots are lost at 0.63% per hour (earlier rule 0.15%) |
| Claim of a free non-spot | 0.25 | $0.25+0.25\,a^2/(4.8^2+a^2)$ | Free cells claim at 0.52 per hour late in the neural sheet (earlier rule 0.27), and the neural sheet tolerates fast turnover | Response rises from 0.23 to 0.50, half-way at $a=5.0$ (2,000 recorded free non-spots). Hiding $a$ from claims halves free claims (0.52 to 0.26) and costs 2.8 isolated spots at an imposed lone-spot loss of 5% per hour |

Every new constant is a least-squares fit to the probed mean response of the neural policy on recorded states of six neural worlds (`study_spot_spacing.py`, `probe`). $K$: both constants, fitted to the withdrawal probability over the grid of $a$ and $b\ge0.25$ with $n$ fixed. Protection: scale and exponent, fitted to the logarithm of the response. The amplitude 0.1625 and floor 0.0014 are unchanged. Claim: half-point and ceiling from the response, floor kept at 0.25 (the neural rate at the first decision is 0.27). No constant was tuned on a tissue quantity or on the score.

## Tried and not adopted

- **Protection amplitude from the probe (0.125).** It matches the probe at $a<1$ (normalized difference 0.02 against 0.15) but lowers the loss of lone spots under the cut of panel I from 16.2% to 12.5% per hour, against 16.3% in the neural sheet. The cut matched before, so the amplitude was kept.
- **Moving the claim threshold from 0.1 to 1.0**, as the mean response of panel C suggests. In the simulated neural sheets a non-spot at the first reading a new spot gives ($0<b<0.5$) claims at 0.41% per hour (1,188 cell-hours), so the block is complete at 0.33. The graded mean response comes from a second input: the neural policy blocks claims whenever the spot marker comes from one side (0.7% per hour at any reading, 370 states) and reads the amount only when spots lie on opposite sides. The rule reads the amount only. No threshold in $b$ reproduces both.
- **Raising the rare claim beside a spot from 0.0013 to 0.0020**, the mean neural value on recorded states. On development worlds it overshoots: unbroken isolation over 32 h falls to 0.67 (neural 0.71, before 0.76) and touching pairs rise to 0.51 (neural 0.39, before 0.35).
- **The half-point alone.** It reproduces the timing of pruning but leaves the late count at 32.1 (neural 33.2) and free claims at 0.22 per hour.

## Alignment before and after

Responses: root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response.

| Response (panel) | Earlier | Revised |
|---|---:|---:|
| Claim against spot reading (C), probed range 0.01 to 30 | 0.49 | 1.09 |
| The same over readings a spot neighbor gives (0.33 and above) | 0.35 | 0.35 |
| Withdrawal against spot reading, young sheet, $a<5$ (E) | 0.29 | 0.05 |
| Withdrawal against spot reading, old sheet, $a>100$ (E) | 0.04 | 0.03 |
| Eviction half-point against non-spot reading (new probe) | 0.58 | 0.04 |
| Lone withdrawal against non-spot reading (H) | 0.15 | 0.15 |
| The same as a difference of $\log_{10}$ response | 0.35 | 0.07 |
| Claim of a free non-spot against non-spot reading (J) | 0.61 | 0.04 |

Panel C is worse below $b=0.1$, where the revised rule claims at 0.49 per hour on states with ample non-spot marker and the neural mean is 0.18. Such readings do not occur beside a spot. Panel H is unchanged on a linear scale because the amplitude at $a=0$ was kept (0.164 against 0.127), and improves along the tail.

Interventions on 12 development worlds (79301 to 79312), neural / earlier / revised.

| Intervention | Measure | Neural | Earlier | Revised |
|---|---|---:|---:|---:|
| Spot reading hidden from claims (D) | Change in isolated spots, hours 129–256 | −21.0 | −22.0 | −25.7 |
| Spot reading hidden from withdrawal (F) | Change in isolated spots | −28.8 | −27.3 | −28.0 |
| Non-spot reading hidden from spots (I) | Lone spots lost, % per hour | 16.3 | 16.2 | 16.4 |
| | Change in isolated spots | −13.2 | −14.7 | −14.8 |
| Non-spot reading held at 100 for spots beside a spot (L) | Change in spots at hour 3 | +16.5 | +1.1 | +14.2 |
| Non-spot reading hidden from claims | Claims of free cells after hour 128, per hour | 0.52 to 0.26 | 0.24 to 0.24 | 0.57 to 0.24 |
| Lone-spot loss imposed at 5% per hour (P) | Isolated spots | 32.1 | 26.9 | 31.7 |
| Lone-spot loss imposed at 15% per hour (P) | Isolated spots | 21.6 | 17.8 | 21.6 |
| Non-spot reading of spots × 0.1 (Q) | Isolated spots, lone loss % per hour | 35.8, 0.63 | 33.7, 0.15 | 35.4, 0.62 |
| Non-spot reading of spots × 0.03 (Q) | Isolated spots, lone loss % per hour | 35.1, 2.7 | 34.6, 0.8 | 33.9, 3.5 |
| Non-spot reading of spots × 0.01 (Q) | Isolated spots, lone loss % per hour | 27.3, 8.7 | 23.9, 8.5 | 22.7, 12.9 |

Two interventions are further from the neural sheet than before: hiding the spot reading from claims (the revised rule claims faster in the disordered sheet that results) and the non-spot reading × 0.01.

Tissue, 24 survey worlds (67201 to 67224).

| Quantity | Neural | Earlier | Revised |
|---|---:|---:|---:|
| Spots at hour 3 | 38.0 | 54.0 | 44.3 |
| Hour of fewest spots after pruning | 4 | 7 | 4 |
| Isolated spots at hour 8 | 27.8 | 24.8 | 26.0 |
| Isolated spots, hours 25–32 | 32.5 | 32.1 | 32.6 |
| Isolated spots, hours 129–256 | 33.3 | 32.7 | 33.6 |
| Sites at distance $\sqrt3$ from a spot that are spots | 0.49 | 0.42 | 0.48 |
| Claims of free cells after hour 128, per hour | 0.52 | 0.27 | 0.49 |
| Isolation unbroken for 32 h | 0.72 | 0.76 | 0.76 |

## Scores

Native task score, mean over worlds. Differences are paired by world, with 95% Student intervals. The candidate was chosen and frozen on the development worlds and then scored once on the survey worlds.

| Worlds | Neural | Earlier | Revised | Revised − neural | Revised − earlier |
|---|---:|---:|---:|---:|---:|
| Development, 79301–79312 | 0.2551 | 0.2476 | 0.2589 | +0.0038 [−0.0056, +0.0133] | +0.0113 [+0.0032, +0.0193] |
| Survey, 67201–67224 | 0.2557 | 0.2506 | 0.2576 | +0.0019 [−0.0054, +0.0091] | +0.0069 [+0.0010, +0.0129] |

Overview endpoints on the survey worlds, neural / earlier / revised: isolated spots in the final 128 h 33.31 / 32.70 / 33.59, the same isolated spots sustained for the next 32 h 23.89 / 24.77 / 25.46, touching pairs 0.382 / 0.322 / 0.367. The sustained count moved away from the neural value (revised minus neural +1.57, interval +0.05 to +3.08), because the revised sheet holds more isolated spots and keeps the earlier rule's lower rate of claims beside a spot.

## Departures that remain

- The neural policy reads the direction of each marker as well as its sum. It blocks claims by direction, and evicts at a lower summed reading when spot marker comes from several sides (half-point 0.21 against 0.98 from one side, $a<5$). It therefore loses 6 more spots than the rule in the first hour of pruning (38 against 44 spots at hour 3).
- At the smallest readings ($0<a<1$, neighbors that have just changed fate) the neural policy claims at 0.13 per hour (rule 0.25) and withdraws less than the probe mean. The rule shows a rebound to 36.5 spots at hour 7 that the neural sheet lacks (33.1), and keeps fewer spots when protection is cut to 1%.
- Claims beside a spot: 0.19% per hour in the neural sheet, 0.15% in the symbolic sheet.
- An old spot that reads a one-hour-old spot neighbor withdraws with 6% under the neural policy and 0.7% under the rule (96 and 113 cell-hours).
- The neural policy releases ligands. Removing them changes its count by −0.7 spots.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 017). The measurements shown on the task page are in [017.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/017.json) and [017_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/017_worlds.csv), and [task_spot_spacing.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_spot_spacing.py) draws the page from them. The probes and interventions are defined in [study_spot_spacing.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_spot_spacing.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
