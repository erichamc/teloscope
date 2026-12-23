# How selective loss shapes the rod

A growing colony supplies a fast-renewed support signal C and slower signals B and D. When neighbors disappear, C falls first. In the symbolic tissue this opens a period of pruning. Cells surrounded by neighbors on opposite sides are relatively protected. At exposed cells, the signed turn between ligand gradients and the steepness of local B relative to broad D help determine whether the cell dies or divides. Neighbor loss changes both the fields and the arrangement of contacts for the next decision. A surviving band can therefore persist through the pulse and keep replacing cells. The neural interventions support a role for directional contact and chemical sensing. The specific slope comparison and gains are a functional reconstruction.

## What was missing in the rollouts

In the first three paired archived worlds (85501–85503), the preceding symbolic colony reached capacity by hour 80. During pruning, holes opened through the colony, sometimes splitting off islands. The neural tissues were still expanding at hour 80. They subsequently lost contiguous patches and retained more of a long axis. For instance, neural cell 63 in world 85502 died at hour 116 while its closest neighbor, cell 35, survived through hour 119. The dying cell sensed C at 3.6 and a B,D cross product of −2.1. Its neighbor sensed C at 4.1 and a cross product of +2.7.

To examine neighborhoods beyond that example, we divided the outer 60% of each colony by radius into twelve angular sectors in each of 24 archived worlds. We recorded every resident's identity 18, 10 and 3 hours before the death peak and 5 hours after it. We compared sector-mean cues with the fraction of identities lost over the following 14 hours after subtracting each frame's sector mean. In neural tissue, a sector's C level, B-gradient magnitude and B,D cross product correlated with subsequent loss at −0.39, −0.36 and −0.46. The corresponding symbolic correlations were −0.08, +0.04 and −0.66. They describe spatial associations around an event-aligned window.

Development interventions distinguished timing from placement. Slowing early division alone delayed the death peak and left a round remnant (mean late aspect 1.25 on eight pilot worlds). Sampling the neural death decision in a tissue with the previous symbolic sources also left a round remnant (1.20). Masking surface observations only at neural secreted-ligand decisions shifted the mean death peak from hour 138 to 162 on those worlds. Dividing fate decisions, contacts and source feedback therefore cannot be considered independently. An extra death route for cells low in C relative to D cleared detached groups but could erase the whole tissue. Development used seeds 85601–85608, 85651–85666 and 85701–85724. Development decisions and frozen criteria

## Local rule and effect on shape

Each hourly decision uses the native SO(2) observations, with no world coordinates, elapsed time, rod axis or cell-count input. Write σ for the logistic function, J for the A,B gradient dot product, H for the A,B cross product minus twice the B,D cross product, and L = |∇B| − 7|∇D| + 5. Let m = σ((B − 8C − 3)/2). The division probability is (0.13 + 0.87m) [0.005 + 0.975 σ((0.35J + 1.1L − 2)/2)].

The first surface marker is produced and degraded at commands of 0.5. Let E be the magnitude of its sensed contact direction (one for a cell with contact total below 0.00001), and let Z indicate such a cell. The directed pruning probability before the final D gate is

    p = 0.65 m σ((0.32H − 0.75L)/0.8) σ((D − 3.8C − 2)/0.75) [0.05 + 0.95 σ((E − 0.5)/0.13)].

The death proposal has probability min(1, p + 0.22Zm) σ((D − 10.5)/1.5). For supply, set u = tanh(H/10). A, B and C production commands are 0.54 + 0.15u, 0.43 − 0.15u and 0.50 − 0.09u. D production is 0.49 + 0.09 tanh(contact direction · ∇D − 0.5). Multiply each by f + (1 − f)σ(2(B − 2.3)) with basal fractions (0.035, 0.20, 0.04, 0.10). Release and intracellular degradation commands are 0.5. The second surface marker's production is zero and degradation is one. Birth and death use separate Bernoulli draws. Initial conditions, division eligibility and the 21-hour refractory interval, transport, daughter placement and mechanics are those of the registered simulation. [Executable controller](rod_shape.py)

An individual loss has a calculable effect on the rod. If M is the unnormalized centered position covariance of n cells and r is the lost cell's displacement from their centroid, its removal changes M by −n rrᵀ/(n−1). For a fixed axis, removal therefore increases normalized axial anisotropy when the lost cell's longitudinal-minus-transverse squared displacement divided by |r|² is below the colony's current anisotropy along that axis. We applied the identity to the realized survivors, separately accounting for their movement and for new daughters. From hours 112–160, deaths contributed +0.651 along the eventual hour-160 axis in neural tissue and +0.653 in the reconstruction, versus +0.471 previously. This retrospective calculation attributes the shape change. It does not predict which orientation a given world will select.

## Fresh confirmation

Means across all 48 matched worlds (85801–85848), one checkpoint, 256 hourly decisions per world. Pulse center is the cohort median of the midpoint of the highest-mortality 12-hour window. The trough is each world's lowest count over the following 48 hours, including the peak. Whole-tissue aspect and connectivity use the task's post-step measurements for the final 128 hours. For the main-body check we applied the same 0.55-unit connectivity threshold and extent ratio to the largest component alone at recorded hours 128–255. The component's own principal axis sets its length and width. Per-world measurements

| Outcome | Neural | Previous symbolic | Revised symbolic |
|---|---:|---:|---:|
| Peak of the death pulse (h) | 138 | 123 | 136 |
| Post-pulse trough (cells) | 38.0 | 28.5 | 38.8 |
| Cells at 80 / 160 / 224 / 256 h | 97 / 48 / 51 / 59 | 128 / 32 / 47 / 62 | 108 / 57 / 45 / 64 |
| Whole-tissue aspect, final 128 h | 1.774 | 1.507 | 1.759 |
| Largest-component aspect | 1.722 | 1.553 | 1.627 |
| Whole-tissue aspect, final 64 h | 1.897 | 1.524 | 1.896 |
| Largest connected group (%) | 94.7 | 87.3 | 93.0 |
| Length (world units) | 6.50 | 5.86 | 6.13 |
| Births / deaths per hour, 160–224 h | 1.16 / 1.11 | 1.02 / 0.78 | 1.30 / 1.49 |
| Full-episode task score | 0.1585 | 0.1204 | 0.1427 |

Every colony reached capacity before hour 128 and survived. Paired 95% Student intervals for the revised-minus-previous gain were +0.252 [0.135, 0.370] for whole-tissue aspect, +0.074 [0.007, 0.141] for the largest component's aspect, +5.70 [2.67, 8.72] percentage points for connectivity and +0.0223 [0.0128, 0.0318] for score. Whole-tissue aspect differed from neural by −0.015 [−0.144, 0.114], compared with a neural between-world SD of 0.317. Main-body aspect remained lower by 0.095 and task score by 0.0158 [0.0020, 0.0295]. Main-body shape improved less than whole-tissue shape. Counts at the trough and hour 224 were within one neural between-world SD. Net replacement from hours 160–224 was negative in the revised tissue and slightly positive in neural tissue.

On the separate 24 manuscript worlds, mean late aspect was 1.743 symbolic and 1.841 neural. Scores were 0.1363 and 0.1673. The first manuscript world, retained as the film strip, ended with a shorter rod: 5.73 versus 9.11 world units, aspect 1.84 versus 2.29. Its late shape illustrates a remaining discrepancy. Survey pages 10–11

## Perturbing the established rod

At hour 160 we changed only the specified decision. Contact balancing multiplied both contact-direction magnitudes by 0.25 and scaled every dot and cross product involving those vectors consistently, preserving contact totals and soluble cues. In the angle tests we reflected B to remove either counterclockwise A-to-B turns at death or acute A,B alignment at division. The other heads and simulator stayed native to each policy. The paired sham resampled the same head with the same random stream. Every challenged world reproduced its native pre-intervention reward, counts, shape and fates. [Probe implementation](rod_probes.py)

| Intervention | Neural | Revised symbolic |
|---|---:|---:|
| Balance contacts at death, change in deaths/h over first 8 h | −0.13 [−0.22, −0.04] | −1.37 [−1.55, −1.20] |
| Balance contacts at death, change in cells at 224 h | +8.1 [5.6, 10.5] | +68.6 [62.3, 74.9] |
| Remove counterclockwise turns at death, change in deaths/h | −1.18 [−1.32, −1.03] | −1.54 [−1.69, −1.39] |
| Remove acute angles at division, change in births/h | −0.57 [−0.71, −0.44] | −0.78 [−0.89, −0.66] |

Direction of response transferred in all three tests. The much stronger contact dependence in the symbolic policy limits the causal interpretation. Across hours 144–247, cells in connected groups of two to five died in 17.2% of neural cell-hours and 7.7% of revised symbolic cell-hours (4.7% previously, pooled exposures). The reconstructed cells also divide much more readily once eligible. For the original angle-stratified division rate, matching for hour, radius and D yielded a median of only two comparable symbolic cell-hours per sign among 41 worlds with overlap (neural median 136, all 48 worlds). The figure uses the randomized, paired angle intervention for this comparison.

## How connecting cells survive after the pulse

The rod has no basal sheet. We therefore defined a linking cell by what would happen if it were removed from the largest connected group. A link would split the group. An edge was a non-linking cell at either transverse extreme of a half-unit axial slice containing at least two cells. Roles were assigned before the next death decision. From hours 160–223 we paired links and edges one to one within each world, hour and neighbor count, minimizing their axial separation. All rates below weight each world equally. Role definitions, matching and sensory tests

In 24 held-out neural worlds, 8,989 matched pairs yielded hourly death rates of 3.64% at edges and 1.24% at links. The paired excess was 2.40 percentage points (95% CI 1.91–2.90). Links whose loss would strand at least three cells died in 0.87% of matched exposures. Typical secA levels were similar (3.11 at edges, 3.02 at links), while the gradients were steeper at edges (2.49 versus 1.79, medians of per-world medians). These observations are consistent with partial cancellation of gradients from neighbors on opposite sides of a link. Level and gradient magnitude together distinguished links from edges with a mean held-out AUC of 0.73. Matched cell risks and cue measurements

We exchanged readings between the two cells in each pair and evaluated the original checkpoint on those same states. Swapping secA concentration left edge cells at higher risk. Swapping only gradient magnitude, with gradient direction and other ligand readings preserved, reversed which cell the neural policy would preferentially kill. The exchange also changes the magnitudes of the dot and cross products involving secA. It therefore tests how the policy uses the gradient's strength across all inputs carrying that information.

| Reading exchanged | Edge death probability per hour | Link death probability per hour |
|---|---:|---:|
| Intact readings | 3.50% | 1.17% |
| secA level | 4.21% | 1.45% |
| secA gradient magnitude | 2.41% | 4.66% |

A second test followed 32 fresh paired worlds from the same starting conditions. From hour 160 we shuffled one secA reading among living cells of equal neighbor count at each death decision. During hours 160–223, gradient shuffling raised neural link mortality from 1.19% to 2.48% per hour and reduced edge mortality from 3.09% to 2.76%. The share of cells in the largest connected group fell from 92.55% to 79.76% (paired change −12.79 percentage points, 95% CI −18.48 to −7.10). Whole-tissue aspect changed from 2.00 to 1.98 (difference −0.021, 95% CI −0.08 to +0.04). Shuffling secA level reduced connectedness by 2.64 points (95% CI −5.57 to +0.29). This establishes a role for secA gradient strength in maintaining links after the pulse. The test began after the axis had formed. Per-world intervention data

The symbolic rod also spares links in ordinary rollouts, but its response to this intervention diverges. Shuffling secA gradient magnitude changed the fraction of cells in its largest group by +0.05 percentage points (95% CI −1.76 to +1.86). Together with its exaggerated response to contact balancing, this identifies a specific difference in how the two policies recognize vulnerable parts of the rod.

**Assessment.** The frozen morphology and improvement criteria passed. Full neural task-score equivalence, local turnover fidelity and quantitative contact sensitivity remain incomplete. The controller and shape accounting are explicit and executable. The field-to-axis trigger has partial causal support, and independent reconstruction and transfer to another checkpoint are unverified.

**Replay settings.** The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)). For the current reconstruction see [gradient-dependent link survival](rod_gradient.md). To reproduce this earlier study, run replay.py for case 102 with start 85801 and 48 worlds. The former refined controller is now available as the shape arm. Use arms network, shape and maintenance on native with --cells. Run network and shape on late_sham_birth, late_sham_death, late_reflect_birth, late_reflect_death and late_balance_death. Collect all outputs in one directory and run rod_results.py --shape on it. To refresh the manuscript, run refined_replays.py 102, record case 102 with film_replay.py, render that case with filmstrips.py, then build the figure with generate.py.

To reproduce the linkage assays, run rod_links.py on the 48-world shape replay directory. For the 32 worlds starting at 85901, replay network and shape with --cells on native, late_sham_death, late_shuffleA_death and late_shuffleLevelA_death. Run rod_links.py --tissue on that directory.
