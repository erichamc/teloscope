# Aligning the traveling-wave rule with the neural policy

**The C threshold was removed from the rule. A graded D export was tested and not adopted.** The task page found that the neural policy has no C threshold and that holding C hardly changes its wave, while the rule depended on the threshold at reduced A supply. The revised rule, [aligned_traveling_waves.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_traveling_waves.py), is [wave.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/wave.py) without the C store and without the term that counted C above 0.84 as extra A. Its intact wave, its response to every cut of A and of the D slope, and its score are those of the earlier rule. At reduced A supply, a condition outside the task, it now slows where the neural policy speeds up, and the page shows this.

## The revised rule

With $g=0.556\,\partial_yD-0.831\,\partial_xD$, $h=(A-5)/6.5$ and $\sigma$ the logistic function, A loading is $\sigma[6(1.15g-h+0.30)]$, A export is $\sigma[4(0.85g+h-0.05)]$ per hour, A store loss is 0.002 per hour, D loading is 0.43, D store loss 0.08 per hour, D export $\sigma[2.5(A-6)]$ per hour and D uptake $0.04\,\sigma[2(D-7.2)]$. All other outputs are zero. Five interactions: local A lowers A loading (1) and raises A export (2), high A opens D export (3), and the D slope raises A loading (4) and A export (5).

## Departures and what was done

| Departure on the page | Class | New evidence | Decision |
|---|---|---|---|
| C threshold (rule only) | Rule term the neural policy lacks | Neural A export rises smoothly from 0.34 to 0.52 over C 0 to 1.6. Holding C: neural period +0.25 h [0.17, 0.33] intact and +0.20 h [0.07, 0.33] at 60% supply, earlier rule 0 and +6.6 h | Removed |
| D export a switch in the rule, graded in the neural policy | Shape | Neural D export at zero slope: 0.07 at A = 4, 0.32 at A = 7, ceiling 0.6, steepness 0.7 to 0.8 per A unit | Graded export tested, not adopted (below) |
| Wavelength 5.9 against 5.0, shortening under both slope cuts | Tissue, cause now identified in part | The graded D export gives 5.4 units (4.9 with the neural steepness) and shortening under both cuts. Hiding the A gradient from the A gates leaves the neural wavelength at 5.0 to 5.1, so the A-gradient route is not the cause | Left, with the cause stated on the page and in the text |
| Neural D release reads the A gradient as well as the A level | Neural response the rule lacks | Hiding the A gradient from D release alone leaves the neural wave (period 11.5 h, wavelength 5.0, power 0.82, score 0.50). It matters only when the level is also hidden | Left: a redundant route |
| Lone neural cell keeps pulsing | Neural response the rule lacks | Hiding the A gradient from A loading and export in the intact sheet: period 11.3 h, wavelength 5.1, power 0.84 | Left: not needed for the intact wave, and an A-gradient term at the gates failed in the audit |
| Neural export rises below A = 4 | Shape | A export reading max(A, 4): neural period 11.6 h, wavelength 5.3, score 0.535. At 60% supply 9.5 h against 9.9 h | Left: little effect in the tissue |
| Pace at reduced supply | Tissue, cause partly identified | At 60% supply the neural period (9.9 h) lengthens by 1.3 h [1.1, 1.4] when the D slope is hidden from D loading, store loss, export and uptake, by 1.3 h [1.0, 1.6] when A is held there, and by 0.2 h when C is held | Left: no single response carries it |
| Score 80% of neural | Tissue | Unchanged by the revision | Left |

Neural cuts are 12 matched worlds (67201 to 67212), paired mean and 95% Student interval. They are defined in [study_traveling_waves.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_traveling_waves.py) (`flat_A_at_PR`, `flat_A_at_Dall`, `floor_A_at_R`, `flat_D_at_Dall`, `cut_Dg_Dup`, `zero_uD`) and their replays are under `analysis_outputs/survey_mechanism_pages/traveling_waves/aligned/`.

## Alignment before and after

Response alignment is the root-mean-square difference between the symbolic and neural mean responses over the probed range, divided by the range of the neural response (2,000 recorded states, one input replaced).

| Response | Earlier rule | Revised rule | Graded D export (not adopted) |
|---|---:|---:|---:|
| A loading against A | 0.34 | 0.33 | 0.33 |
| A export against A | 0.49 | 0.50 | 0.50 |
| D export against A | 0.69 | 0.69 | 0.11 |
| A loading against D slope | 0.11 | 0.10 | 0.10 |
| A export against D slope | 0.38 | 0.38 | 0.38 |
| A export against C | 1.81 | 0.39 | 0.39 |
| A loading against C | 2.63 | 0.61 | 0.61 |
| D export against C | 1.75 | 0.64 | 0.42 |
| C export against A | 0.59 | 0.53 | 0.53 |

Intervention alignment on 12 matched worlds. Effects are changes of the period in hours unless stated.

| Cut | Neural | Earlier rule | Revised rule | Graded D export |
|---|---:|---:|---:|---:|
| D slope hidden from A loading | −1.43 [−1.55, −1.30] | −2.25 | −2.25 | −2.55 |
| D slope hidden from A export | +1.41 [1.27, 1.56] | +1.35 | +1.35 | +1.20 |
| A held at A loading | +0.40 [0.25, 0.55] | +1.65 | +1.80 | +3.00 |
| A held at A export | −1.53 [−1.62, −1.43] | −2.40 | −2.40 | −1.80 |
| A held at D release, directed power | 0.63 | 0.01 | 0.01 | 0.01 |
| C held, intact | +0.25 [0.17, 0.33] | 0.00 | 0.00 | 0.00 |
| C held, 60% supply | +0.20 [0.07, 0.33] | +6.60 | 0.00 | 0.00 |
| 60% supply from hour 72 | −1.99 [−2.17, −1.81] | −1.50 | +5.10 | +4.80 |

Tissue quantities (12 matched worlds).

| Quantity | Neural | Earlier rule | Revised rule | Graded D export |
|---|---:|---:|---:|---:|
| Period (h) | 11.9 | 12.4 | 12.4 | 12.4 |
| Wavelength (units) | 4.95 | 5.87 | 5.81 | 5.40 |
| Wavelength, slope hidden from loading, from export | 3.93, 4.46 | 5.64, 5.61 | 5.64, 5.61 | 4.74, 4.94 |
| Wavelength at D diffusivity 0.05, 0.1, 0.3, 0.4 | 4.1, 4.3, 6.1, 6.8 | 4.0, 5.1, 7.2, 8.9 | 4.0, 5.1, 7.2, 8.9 | 4.0, 4.7, 6.2, 7.7 |
| Directed power (free fit, last 72 h) | 0.89 | 0.80 | 0.80 | 0.73 |
| Period at 90, 80, 70, 60, 50% supply (h) | 11.3, 10.8, 10.3, 9.8, 9.6 | 13.2, 13.5, 11.8, 10.9, no wave | 13.3, 14.7, 16.2, 17.8, 20.4 | 13.2, 14.2, 15.7, 17.4, 19.9 |
| Wavelength at 90, 80, 70, 60, 50% supply | 5.0, 4.6, 4.5, 4.3, 5.1 | 8.4, 10.7, 9.9, 5.8, no wave | 6.8, 8.3, 9.8, 11.7, 13.3 | 5.9, 6.8, 7.9, 9.5, 11.2 |

## Scores

Development worlds 79301 to 79312 and the survey's worlds 67201 to 67224. Paired differences with 95% Student intervals across worlds. Both symbolic rules are deterministic on nearly identical sheets, so their difference has an interval of zero width.

| | Neural | Earlier rule | Revised rule | Revised − neural | Revised − earlier |
|---|---:|---:|---:|---:|---:|
| Score, development | 0.524 | 0.446 | 0.447 | −0.077 [−0.108, −0.047] | +0.0011 |
| Score, survey worlds | 0.556 | 0.446 | 0.447 | −0.109 [−0.121, −0.096] | +0.0011 |
| Individual 12 h amplitude, survey worlds | 0.824 | 0.817 | 0.817 | −0.007 [−0.008, −0.005] | +0.0001 |
| Tissue-wide 12 h amplitude, survey worlds | 0.051 | 0.035 | 0.029 | −0.022 [−0.027, −0.017] | −0.006 |
| Native directed wave power, survey worlds | 0.677 | 0.544 | 0.546 | −0.131 [−0.155, −0.107] | +0.002 |

The survey worlds agree with development. The revised rule was frozen before it was scored on the survey worlds.

## The graded D export, tested and not adopted

[aligned_traveling_waves_graded_D.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_traveling_waves_graded_D.py) replaces the switch by $0.6\,\sigma(A-7)$. It brings the D export response to the neural one (0.69 to 0.11) and moves the wavelength toward the neural value in the intact sheet, under both slope cuts and across D diffusivity. With the neural steepness, 0.8 per A unit, one development world gave the neural period and wavelength (11.8 h, 4.9 units), but the wave stopped when A was hidden from A export, where the neural wave persists, so the steepness 1 was used. It was not adopted because the wave is weaker where the neural wave is stronger: score 0.429 on development and survey worlds (−0.017 against the earlier rule), native directed power 0.443 (earlier rule 0.544, neural 0.677), individual amplitude 0.755 (0.817, 0.824), and larger departures for two cuts that had been closer (A held at loading, slope hidden from loading). The decision was made on development worlds, where the same differences appear (score 0.429 against 0.446, native directed power 0.443 against 0.544). The neural policy keeps a strong wave with a graded export because it also loads more D and takes up less D while the D slope is positive. Its slope cue swings between −1.1 and 1.2, against −0.45 and 0.75 in the rule. Each of those responses is dispensable in the neural sheet when cut alone (D slope hidden from the D store: period +0.3 h, wavelength −0.2 units, power 0.85), so they were not added.

## Other candidates on development worlds

Each was run on one or two development worlds (79301, 79302) and in the reduced model.

- Gates of the A store with the neural shapes (loading $\sigma[4g+2.7e^{-(A-4)/1.5}-0.4]$, export $\sigma[2g+0.45(A-6.3)]$) and the graded D export: period 12.85 h, wavelength 6.15, score 0.491. The wave stopped with A held at export, and the period at 60% supply was 15.7 h. Rejected: cuts that matched got worse.
- The same with D loading that follows the D slope, D uptake at negative slope, or both (scores 0.52 to 0.55): wavelength 6.4 to 6.7, period with A held at loading 15 to 18 h. Rejected: wavelength and cuts worse, more terms.
- Graded D export with the earlier gates and D loading or uptake that follows the slope: wavelength 5.5 to 6.5, scores 0.26 to 0.40. Rejected.
- No candidate without the C threshold shortened the period at reduced supply.

## Reproduce

```sh
cd paper/supplement_analyses/survey_mechanisms
py=../../../../biomarl/.venv/bin/python; raw=../../../../biomarl/analysis_outputs/survey_mechanism_pages/traveling_waves/aligned
$py pages/tools/score.py traveling_waves --arm neural --start 79301 --worlds 12 --out $raw/dev/neural
$py pages/tools/score.py traveling_waves --policy refinements/wave.py --start 79301 --worlds 12 --out $raw/dev/previous
$py pages/tools/score.py traveling_waves --policy refinements/aligned_traveling_waves.py --start 79301 --worlds 12 --out $raw/dev/revised
$py pages/tools/score.py traveling_waves --policy refinements/aligned_traveling_waves.py --out $raw/score
$py pages/tools/score.py traveling_waves --arm neural --out $raw/score
```

The page data are rebuilt with the commands in the docstring of [task_traveling_waves.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_traveling_waves.py).
