# Axis selection: aligning the symbolic rule with the neural policy

The task page tested every interaction of the onset rule ([axis_onset.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/axis_onset.py)) on the trained policy. This record describes a revision of the contact reading: the state of a neighbor is read from one surface marker, as in the neural policy. A second change, by which D raises the display of that marker and the pole weakens, was tested and not adopted. [Revised rule](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_axis_selection.py) · [Task page](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_axis_selection.py) · [Mathematical section](../../../../../paper/supplement_analyses/survey_mechanisms/math/axis_selection.md)

## What the neural policy does differently

All cuts use 24 matched worlds (81101 to 81124). Late contrast is the mean pole contrast of hours 97 to 192.

- **One marker carries the state.** When every cell reads the tissue mean of the second surface marker, the neural pole is lost (late contrast 0.20 against 2.81). When every cell reads the tissue mean of the first marker, it is kept (2.60). The command for the first marker varies less than twofold with sensed A (sustained level 0.98 to 1.88). The second falls sixfold (24.7 to 4.4). The onset rule made the two markers complementary and kept part of the pole under the first cut (1.70).
- **D weakens the pole through the markers.** The median neural contrast peaks at 5.4 near hour 22 and falls to 2.1 by hour 192, while the onset rule holds 5.4. When only the marker commands read half the D, the neural tissue keeps a late contrast of 6.03 and 0.58 of its cells stay strong sources (0.23 otherwise). When only the release commands read half the D, the pole is lost (0.62). The sustained level of the second marker rises 3.4-fold between D = 0 and D = 10.
- **Soluble B.** Hiding B from the release commands alone lets release run away (0.78 per cell-hour against 0.12, late contrast 1.1).

## What changed in the rule

| Change | Departure it answers | Constant and its source |
|---|---|---|
| The first marker is displayed at a constant level by every cell | The neural policy does not use it to report state | Level 0.5. The scale is free, because only the ratio of the two readings enters |
| The switch reads the share of inactive neighbors, $f=V/(2\,U)$, from the second marker $V$ and the neighbor count $U$ | The second marker alone carries the pole | 2 is the ratio of the two displays, so $f$ is exact. The weight 2.52 is unchanged |

With markers at steady state the contact term is $2.52\,(1-2f)=2.52\,(2\langle a\rangle-1)$, the same as in the onset rule. The random first-hour marker of the onset rule is removed. The D window, the weight of C, the release law, the D supply and the noise are unchanged.

## Alignment before and after

Responses: root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response. Each policy is probed on 3,000 cell-hours of its own tissue (worlds 81125 to 81148). Contact readings are probed over each policy's own range.

| Response | Hours 2–24, onset rule | Revised | Hours 97–192, onset rule | Revised |
|---|---:|---:|---:|---:|
| A release against sensed A | 0.35 | 0.36 | 0.31 | 0.30 |
| A release against sensed C | 0.71 | 0.77 | 1.02 | 1.02 |
| A release against the inactive marker | 0.19 | 0.34 | 0.37 | 0.30 |
| A release against the first marker | 1.06 | 2.18 | 2.99 | 1.82 |
| Slope of release on A, against D | 0.84 | 0.88 | 2.41 | 2.41 |
| D release against sensed A | 0.21 | 0.21 | 0.23 | 0.23 |
| D release against sensed D | 0.42 | 0.42 | 0.39 | 0.39 |
| Level of the inactive marker against D (relative to its end value) | 0.32 | 0.32 | 0.41 | 0.41 |
| Level of the first marker against A (relative to its end value) | 0.77 | 0.52 | 0.62 | 0.49 |

The response of release to the inactive marker is straighter in the revised rule than in the neural policy during the first day (0.34 against 0.19), and the rule responds to the first marker, which the neural policy hardly does.

Cuts and tissue quantities (late contrast unless stated), with the paired difference revised minus onset rule where it bears on the decision (mean and 95% Student interval):

| Quantity or cut | Neural | Onset rule | Revised | Revised − onset |
|---|---:|---:|---:|---|
| Second marker read as tissue mean | 0.20 | 1.70 | 0.07 | −1.63 [−2.35, −0.92] |
| First marker read as tissue mean | 2.60 | 0.16 | 0.30 | +0.14 [−0.05, +0.32] |
| Switch and markers read D × 2 | 3.56 | 3.24 | 2.58 | −0.66 [−1.62, +0.30] |
| Contact differences × 0.75 | 1.19 | 1.95 | 2.48 | +0.54 [−0.75, +1.82] |
| Late contrast, intact | 2.81 | 4.46 | 3.99 | −0.47 [−1.65, +0.71] |
| Median contrast at hour 192 | 2.13 | 5.39 | 5.38 | |
| Cells that are strong sources, late | 0.23 | 0.44 | 0.46 | |
| Late D level | 7.9 | 6.7 | 6.7 | |
| Dipole share, late | 0.85 | 0.76 | 0.67 | |
| Marker commands read D × 0.5 | 6.03 | 3.02 | 3.24 | |
| D commands read A = 0 | 0.92 | 3.58 | 3.01 | |
| Switch and markers read D × 4 | 0.14 | 3.36 | 2.57 | |
| Switch and markers read D × 0.5 | 6.72 | 7.37 | 6.54 | |
| Contact differences × 1.5 | 7.71 | 4.91 | 3.42 | |
| A read as tissue mean | 0.23 | 0.06 | 0.06 | |
| C read as tissue mean | 3.34 | 5.83 | 5.83 | |
| C fixed at 1.5 | 0.04 | 0.01 | 0.01 | |
| D blocked in hours 0–7, early contrast | 1.29 | 0.13 | 0.14 | |
| D blocked, then a pulse, early contrast | 2.45 | 2.74 | 2.91 | |

The targeted cut improves. The other cuts stay within the paired intervals of the onset rule. Seven revised worlds end without a pole (late contrast below 1), against three under the onset rule and six neural worlds.

## Scores

Native score, mean over worlds, with paired differences (mean and 95% Student interval).

| Worlds | Neural | Onset rule | Revised | Revised − neural | Revised − onset rule |
|---|---:|---:|---:|---|---|
| Development, 79301–79312 | 0.450 | 0.444 | 0.500 | +0.050 [−0.216, +0.316] | +0.056 [−0.213, +0.325] |
| Survey, 67201–67224 | 0.601 | 0.511 | 0.509 | −0.091 [−0.250, +0.067] | −0.002 [−0.192, +0.189] |

| Survey worlds | Neural | Onset rule | Revised |
|---|---:|---:|---:|
| High-to-low pole concentration difference, final 96 h | 3.55 | 4.23 | 3.99 |
| Dipole share of low-order angular modes (%), final 96 h | 85.6 | 72.2 | 66.9 |

## Tested and not adopted: D raises the display of the inactive marker

A third change let D raise the display of the inactive marker by $G(D)=1+\beta\,D^4/(6^4+D^4)$, so that inactive neighbors count for more as D accumulates. With $\beta=0.32$ (the neural display at D = 8 is 1.12 and 1.33 times that at D = 3 in the two probed windows) the rule reproduced the weakening: late contrast 2.94, median contrast at hour 192 of 3.76, 0.28 of the cells strong sources, late D 7.7. It failed three tests. The pole was lost when D was read at twice its level (0.02, neural 3.56, onset rule 3.24) and when contact differences were scaled by 0.75 (0.12, neural 1.19, onset rule 1.95). The survey score fell to 0.424 (revised minus onset −0.087 [−0.257, +0.083]) and the dipole share to 63.5%. And the position of the rise, D = 6, was not taken from the probe: the neural display rises at low D (half-rise near 1 to 2.5), and with a rise at low D the rule forms no pole in 9 of 12 development worlds or more. The weakening of the pole therefore remains a departure. Replays, scores and the page files of that candidate are archived under `analysis_outputs/survey_mechanism_pages/axis_selection/aligned/with_display` (a first value, $\beta=0.38$, under `first_candidate`). Both values were scored once on the survey worlds (0.424 and 0.381).

Other variants tried:

- **No count marker.** The neural policy does not need the first marker. Ten variants that read the inactive marker alone formed a ring of rim cells instead of a pole (development scores at most 0.13), because a rim cell has fewer neighbors. The rule therefore keeps the first marker as a count, and loses the pole when that marker is read as a tissue mean.
- **Long-lived markers.** The neural markers decay slowly (commands 0.14 to 0.19 per hour, readings up to 9.8). With a decay of 0.2 per hour the rule still forms poles but scores lower on development worlds (0.29 against 0.42, tested with the display term).
- **A lower D window.** Its height in the neural policy is 1.6 times the response at high D, against 2.6 in the rule. With the neural height a variant formed a pole in 5 of 12 development worlds.
- **Soluble B** was not added. In the neural policy it restrains release, and C does this in the rule.

## Reproduction

From `paper/supplement_analyses/survey_mechanisms`, with `raw=../../../../biomarl/analysis_outputs/survey_mechanism_pages/axis_selection`:

```sh
python pages/tools/score.py axis_selection --arm neural --start 79301 --worlds 12 --out $raw/aligned/dev_neural
python pages/tools/score.py axis_selection --policy refinements/axis_onset.py --start 79301 --worlds 12 --out $raw/aligned/dev_previous
python pages/tools/score.py axis_selection --policy refinements/aligned_axis_selection.py --start 79301 --worlds 12 --out $raw/aligned/dev_revised
python pages/tools/score.py axis_selection --arm neural --out $raw/aligned/score
python pages/tools/score.py axis_selection --policy refinements/axis_onset.py --out $raw/aligned/score_previous
python pages/tools/score.py axis_selection --policy refinements/aligned_axis_selection.py --out $raw/aligned/score
```

The probes and cuts are those of the task page ([commands](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_axis_selection.py)). Replays of the onset rule under the new cuts are in `$raw/aligned/previous`, and the head-specific cuts of the neural policy in `$raw/aligned/cuts`.
