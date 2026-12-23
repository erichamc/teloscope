# Signal relay: revision of the symbolic rule toward the trained policy

Policy: [aligned_signal_relay.py](../../../../../paper/supplement_analyses/survey_mechanisms/refinements/aligned_signal_relay.py). Page: [task_signal_relay.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_signal_relay.py), section [signal_relay.md](../../../../../paper/supplement_analyses/survey_mechanisms/math/signal_relay.md).

## What changed and why

| | Previous rule | Revised rule | Source of the constant |
|---|---|---|---|
| Export gate | $H=\sigma[(-g-0.048)/0.025]$ | $H=e^3/(0.05^3+e^3)$, $e=\max(-g,0)$ | Export of the trained policy on recorded resting cell states (A level below 0.5, slope replaced, other inputs as recorded): 0.94, 0.77, 0.30, 0.07, 0.02 at slopes −0.2, −0.08, −0.04, −0.02, 0. Fit: half-opening excess 0.053, exponent 2.7 |
| Basal synthesis | 0.18 | 0.32 | Synthesis of the trained policy at zero slope in the same states |
| Store decay | 0.62 | 0.62 | Unchanged (probed 0.57) |
| Cue | opens export and synthesis | the same | Unchanged |

1. **Gate shape.** The logistic gate was 0.13 open at zero slope. The resting sheet was unstable (loop gain 3.1, trained policy 0.40), fired a front every 23 h with no cue, and scored the same with the cue hidden (0.26 and 0.26). The trained policy's export at zero slope is 0.02. A Hill function of the excess of A behind the cell is closed at balance and flat there, so the resting sheet has zero loop gain. It amplifies only a disturbance beyond an excess of 0.013 (trained rates: 0.021).
2. **Basal synthesis.** The resting store rises from 0.38 to 0.52 (trained sheet with no cue: 0.49). The first hour of release after the gate opens is larger, and the delay per row falls from 2.87 h to 2.48 h (trained policy 2.13 h).

No constant was set against the task score.

## Candidates set aside

Development worlds 79301 to 79312, 12 per condition.

| Candidate | Result |
|---|---|
| Logistic gate with the width probed with other inputs held (0.006), basal synthesis 0.36, store decay 0.50 | Quiet rest, delay 2.35 h, score 0.35. Set aside because the gate is sharper than the trained response on recorded states (normalized rms 0.10, against 0.07 before and 0.03 for the Hill gate). A logistic gate with the width of the recorded response (0.016) leaves the rest unstable (loop gain 1.1 to 1.7 in the row model). This candidate was scored once on the survey worlds (0.328) before it was set aside. The choice between it and the final rule was made on the response probe |
| The same with a gate that depends on the A level, as probed (threshold 0.045 falling to 0.003 and width 0.006 rising to 0.032 above an A level of 2.1) | Corner cells of the first row hold themselves open after the cue and start second fronts (release between pulses 0.10 A/h, score 0.27). Hiding positive slopes raises release between pulses by 0.008 (−0.007 to 0.023) |
| The same with basal synthesis that falls with the A level (nine constants) | Second fronts remain (score 0.28). Hiding positive slopes: +0.008 (0.002 to 0.013), trained policy +0.11 |

The A-level terms were left out. Cuts on the trained policy show why they do little for the relay. Hiding the A level from export leaves the delay at 2.12 h and every pulse within 1 h. Hiding positive slopes raises release between pulses by 0.10 A/h in the trained sheet, by 0.02 when the A level is also hidden from export, and by 0.00 when the inputs other than A are held at their means. The response acts on release that the other ligands start, which the rule does not have.

## Alignment before and after

Responses: root-mean-square difference between the rule and the mean response of the trained policy over slopes −0.2 to 0.2, divided by the range of the trained response. "Recorded": other inputs as recorded (page panels D and G). "Held": other inputs at their native means, A level 0.1 (resting) or 4 (released).

| Response | Previous | Revised |
|---|---:|---:|
| Export, resting cells, recorded (panel D) | 0.07 | 0.03 |
| Export, resting cells, held | 0.10 | 0.06 |
| Synthesis, resting cells, recorded | 0.08 | 0.09 |
| Synthesis, resting cells, held | 0.15 | 0.10 |
| Export, cells that have released, recorded (panel G) | 0.25 | 0.30 |
| Export, cells that have released, held | 0.19 | 0.24 |
| Synthesis, cells that have released, recorded | 0.10 | 0.17 |
| Synthesis, cells that have released, held | 0.18 | 0.27 |
| Store decay, resting and released cells | 0.47, 0.46 | 0.47, 0.46 |

The responses of cells that have released fit less well than before. The previous gate lay between the resting and the released response of the trained policy. The revised gate follows the resting response, and the rule still ignores the A level.

Closed-loop cuts, worlds 67201 to 67212 (silenced rows: 79301 to 79312). Release in A per cell per hour.

| Cut | Trained policy | Previous rule | Revised rule |
|---|---:|---:|---:|
| Cue hidden, first-row release during the cue (C) | 0.62 → 0.005 | 0.60 → 0.05 | 0.61 → 0.00 |
| Negative slopes hidden, last-row release during the delayed cue (E) | 0.35 → 0.004 | 0.38 → 0.04 | 0.37 → 0.00 |
| Rows 6 to 10 silenced, pulse of row 5 in hours (F) | 13.8 → 39.4 | 14 → 26 | 13 → 26 |
| Positive slopes hidden, change of last-row release between pulses | +0.10 | +0.02 | 0.00 |
| The same in the last row only | +0.06 | +0.01 | 0.00 |
| Cue hidden, task score | 0.28 → 0.20 | 0.26 → 0.26 | 0.35 → 0.00 |
| No cue for 96 h, fronts per world | 1.7 (0 with other inputs held) | 4.0 | 0 |

Tissue quantities, one 12 h cue, worlds 67201 to 67212.

| Quantity | Trained policy | Previous rule | Revised rule |
|---|---:|---:|---:|
| Delay per row, rows 2 to 5 (h) | 2.13 | 2.87 | 2.48 |
| First row to last row (h) | 17.7 | 18.6, by a spontaneous front | 21.3 |
| Pulse at row 5 (h) | 13 | 14 | 13 |
| Pulse at the last row (h) | 15 | 8, cut by a spontaneous front | 13 |
| Weakest slope reading that crosses the sheet | 0.15 to 0.2 | 0.2 to 0.25 | 0.15 to 0.2 |

## Scores

Terminal relay fidelity, complete 96 h episodes. Mean and 95% Student interval. Differences are paired by world.

| Worlds | Trained policy | Previous rule | Revised rule | Revised − trained | Revised − previous |
|---|---:|---:|---:|---:|---:|
| Development, 79301 to 79312 | 0.229 | 0.227 | 0.335 | +0.106 (0.048 to 0.163) | +0.108 (0.019 to 0.197) |
| Survey, 67201 to 67224 | 0.271 | 0.238 | 0.324 | +0.053 (0.001 to 0.104) | +0.086 (0.036 to 0.136) |

Overview endpoints on the survey worlds (trained, previous, revised): output during the delayed cue 0.37, 0.38, 0.41 A per cell per hour. Output outside it 0.10, 0.18, 0.03. Selected common delay 12.3, 8.7, 12.8 h.

The revised rule scores above the trained policy because it releases less between pulses. That was not the aim. The trained sheet starts fronts without a cue, driven by the other ligands, and the rule has no such release.

## Departures that remain

- The trained policy reads the A level (export held partly open after release, synthesis lowered, store decay raised). Not in the rule, for the reasons above.
- Positive slopes close export in trained cells that have released. The rule is closed at zero slope, so hiding positive slopes changes nothing in it.
- The trained front is 14% faster per row (2.13 h against 2.48 h). The trained gate is steeper with other inputs held (0.83 at a slope of −0.06, rule 0.63), and an open trained cell lowers the decay of its store.
- With the rows ahead silenced the trained pulse lasts 40 h, against 26 h for the rule and 28 h for the trained policy with other inputs held.
- The trained policy secretes and reads three other ligands, which start weak release and fronts in the far rows without a cue.

## Evidence included here

The score and endpoints of the revised rule in each of the 24 survey worlds are in [refined_replays.json](../../../../../paper/supplement_analyses/survey_mechanisms/refined_replays.json) (entry 110). The measurements shown on the task page are in [110.json](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/110.json) and [110_worlds.csv](../../../../../paper/supplement_analyses/survey_mechanisms/pages/data/110_worlds.csv), and [task_signal_relay.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/task_signal_relay.py) draws the page from them. The probes and interventions are defined in [study_signal_relay.py](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/study_signal_relay.py). The hourly replays and the program that ran them are not included ([what is included](../../../../../paper/supplement_analyses/survey_mechanisms/pages/analysis/README.md#what-is-included)).
