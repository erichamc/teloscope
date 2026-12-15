# Where deaths occur and when their places are reused

During hours 144–168, both the choice of which cells die and the availability of places for daughters affected how tall the protrusion remained. Across 32 fresh paired episodes, scrambling which cells died shortened supported excess height by 1.60 world units, even though every hour had exactly the same births, deaths, total population and distribution of time since division. Preventing new daughters from using any place vacated during those 24 hours shortened height by 2.94 units. A one-hour delay in making each place available changed height by only +0.02. The simulator therefore permits two geographically distinct effects of one death. It removes that cell from the local structure and eventually allows a surviving parent elsewhere to add a daughter.

## The population constraint

Let $N_t$ be the number of growing cells alive before hour $t$, $V_t=128-N_t$ the empty places, $D_t$ the deaths and $R_t$ the surviving requesters whose 21-hour division clock is ready. Native admissions have count $B_t=\min(|R_t|,V_t+D_t)$. The simulator admits the first $B_t$ eligible requesters in living birth order. Removing dead cells preserves that order and each new daughter joins its end. Sorting the living requesters by life ID predicted every native parent in every intervention hour. This priority is an allocator rule. The actor senses the two extracellular fields and their gradients.

Exactly $\max(0,B_t-V_t)$ admitted parents would lose their daughter **on that same state** if only pre-existing vacancies were usable. These are the last admitted parents in queue order. This applied to 766 of 2,628 native births (29.1%) and occurred in 20 of 32 episodes. In 716 of those 766 cases, the parent was beyond contact distance (0.55) from every simultaneous death. In 450 cases the nearest death was more than three cell diameters away (1.5 units). For example, at hour 160 in seed 1698, parent 393 divided and daughter 476 appeared next to it. The nearest dying cell, 456, had been 3.36 units away. This example is the first chronological qualifying event in the confirmation cohort. The full local record follows the parent, daughter, nearest death and nearest pre-birth neighbor across seven frames. Native event records

Over a longer interval the relevant constraint is cumulative. If places vacated during the interval are held until its end, cumulative daughters by hour $t$ can use at most $V_{144}$ places. The experimental birth quota spends that initial reserve against the recorded sequence of native admissions. All 32 runs exhausted their initial reserve, averaging 14.09 places for 82.12 native births over 24 hours. With deaths held at their native hourly totals, 68.03 fewer daughters per episode brought final population from 114.06 to 46.03. This manipulation directly limits replenishment and changes tissue density. It cannot determine how the same policy would perform with a larger world capacity or how much benefit a particular native death conferred.

## Paired outcomes

The primary endpoint averages the task's supported excess height over the last eight intervention hours. A cell diameter is 0.5 world units. Intervals are paired 95% bootstrap intervals over the 32 independent episodes. The cohort includes a native episode whose supported excess height stayed below one unit at the endpoint. Frozen contract · [Seed measurements](feedback_renewal_confirmation.json) · Intervals

| Hourly intervention | Mean height | Difference from native | Rooted elevated cells, mean |
| --- | ---: | ---: | ---: |
| Native | 5.019 | — | 50.1 |
| Shuffle death identities within division-clock bins | 3.418 | −1.601 [−1.997, −1.224] | 39.6 |
| Choose admitted parents by lottery | 4.800 | −0.219 [−0.403, −0.069] | 48.3 |
| Hold new vacancies until hour 168 | 2.077 | −2.942 [−3.422, −2.450] | 9.2 |
| Delay each vacancy by one hour | 5.037 | +0.018 [−0.005, +0.045] | 49.1 |

For the two identity interventions, match native death totals separately for elapsed division times 0 through 20 and a single ready bin of 21 hours or more. Each realized division resets the clocks of both mother and daughter. Given the same initial age counts, imposing the same deaths in each bin and the same births each hour therefore reproduces the entire clock histogram at the next hour. We verified this recursively throughout every episode's treatment window. For the death shuffle, choose at random within each bin. For the parent lottery, retain the sampled death choices wherever compatible with each bin's quota and choose parents at random among eligible requesters. The respective birth quotas required 74 and 11 admissions of mature nonrequesters among 2,628 births. Once evolving fields and requests diverge, these imposed counts also prevent native commands from changing later demography. The height differences measure the consequences of assigning events under that controlled schedule.

Mortality placement did more than spare cells throughout the protrusion. On the native pre-step geometries, 1,570 of 2,623 deaths occurred in elevated cells connected to the base. Under a lottery within the same clock bins the expected count was only 1,131, obtained by summing each bin's deaths times its rooted elevated fraction. Native placement still supported greater height. Resolving which contacts or spatial relationships matter requires more than tallying deaths inside the elevated compartment. Over hours 9–24 after native control resumed, the shuffled arm regained part of its height deficit (mean 4.53 versus 5.09). The vacancy-withheld arm remained shorter (3.04 versus 5.09). These mechanism tests concern one saved simulator checkpoint.

## Reproduction

Use the contact-movement task's archived replay-compatible environment in this directory. The harness checks identical pre-intervention states in all forks and exact full-episode agreement of the unaltered count-clamped control with the archived reference. The first development version of the death shuffle matched only overall mortality. Six of eight pilot runs missed 5–15 scheduled births when ready parents became scarce. Matching elapsed-time bins repaired that failure before confirmation. [Replays](feedback_renewal.py) · [Bootstrap summaries](feedback_renewal_summary.py) · [Distance and identity records](feedback_renewal_distance.py)

```sh
python feedback_renewal.py development
python feedback_renewal.py confirmation
python feedback_renewal_summary.py development
python feedback_renewal_summary.py confirmation
python feedback_renewal_distance.py
```
