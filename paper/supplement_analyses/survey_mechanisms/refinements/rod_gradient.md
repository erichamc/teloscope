# How secA gradient strength helps rod cells survive

During pruning, a shallow secA gradient helps a linking cell survive even when local growth support is declining. Nearby sources on opposite sides of a link can partly cancel their gradients. At an exposed flank, a steeper field permits directional pruning. In the symbolic policy, a secA gradient that is steep even for the local secB gradient can also trigger death. Losing neighbors then changes the field at adjacent cells. This makes the spatial assignment of the secA signal consequential for whether the remaining rod stays in one piece. The secB comparison is a proposed implementation in the reconstruction. The neural experiments establish sensitivity to secA strength at death. [Controller](rod_gradient.py) · [Neural sensory exchanges and role definitions](rod_shape.md#how-connecting-cells-survive-after-the-pulse)

## The local death rule

Each hour a cell reads concentrations B, C and D, the magnitudes of the secA, secB and secD gradients, their signed turns and surface-contact polarity. Write σ for the logistic function, a and b for the A and B gradient magnitudes, L = b − 7|∇D| + 5 and H = ∇A × ∇B − 2(∇B × ∇D). The thinning factor is m = σ((B − 8C − 3)/2), and chemical permission for pruning is q = σ((D − 3.8C − 2)/0.75). Let e be native contact imbalance, set to one for an isolated cell, and let I indicate contact below 0.00001. The two contributions to mortality are

- Directional flank loss, F = 0.65mq σ((0.32H − 0.75L)/0.8) [0.08 + 0.92σ((e − 0.5)/0.13)] [0.08 + 0.92σ((a − 3)/0.55)].
- Loss under a steep local secA field, S = 0.46mq σ((a − 0.22b − 2.05)/0.32).

Death probability per hour is σ((D − 10.5)/1.5) min(1, F + S + 0.22Im). Holding the directional term and other cues fixed, both contributions fall as a decreases. A shallow gradient therefore suppresses mortality at a link without a special link label. A cell does not read the tissue axis, elapsed time, graph degree or any other cell's fate. The native environment supplies transport, contacts, mechanics and the 21-hour division refractory interval. Division and ligand supply follow the previously specified [local equations](rod_shape.md#local-rule-and-effect-on-shape). The magnitude exchange also rescales the native SO(2) products involving A while preserving their bearings. [Intervention](rod_probes.py)

## Frozen test in 32 matched worlds

We replayed the same checkpoint, physics and 256-hour horizon from seeds 86201–86232. An intact rollout measured spontaneous elongation. Separate paired replays re-sampled the death decision starting at hour 160. Each intervention shuffled a single secA reading among living cells of equal graph degree. All paired shuffle and sham worlds had identical positions, identities, counts, birth and death histories, shape and reward through the pre-intervention period. The separately executed intact symbolic rollout differed in count at hour 158 for one seed (86231). The three intervention arms shared the same prehistory in that seed and it was retained in every analysis. The sham is the reference for every intervention effect. Measurements for all worlds

A link is a cell whose removal splits the largest group joined at the native 0.55 distance cutoff. Edge controls occupy a transverse extreme of that group and can be removed without splitting it. We matched links and edges within world, hour and neighbor count. Each world contributes equal weight. The estimates below summarize hours 160–223. Brackets give paired 95% Student intervals across worlds.

| Outcome | Neural sham → gradient shuffle | Symbolic sham → gradient shuffle |
|---|---:|---:|
| Link deaths per hour | 1.28% → 2.41% | 2.16% → 3.36% |
| Change in link deaths, percentage points | +1.13 [0.71, 1.54] | +1.20 [0.68, 1.72] |
| Edge deaths per hour | 3.07% → 2.58% | 5.50% → 5.84% |
| Share of cells in largest group | 93.6% → 88.9% | 92.0% → 80.9% |
| Change in that share, percentage points | −4.72 [−9.53, +0.10] | −11.08 [−15.02, −7.13] |
| Whole-tissue aspect during the intervention | 2.02 → 1.93 | 1.76 → 1.92 |

The change in link mortality differed between policies by +0.07 percentage points (symbolic minus neural, 95% CI −0.70 to +0.85). Fragmentation was stronger in the reconstruction by 6.36 points (0.71–12.02). Neural edge and link mortality nearly converged after shuffling. Symbolic edges still died appreciably more often than links. The increased symbolic aspect after disruption illustrates how detached groups can increase the span of a fragmented tissue. Exchanging secA concentration at death reproduced the symbolic sham exactly, as expected from its rule. In neural tissue this control changed link mortality by +0.23 points (−0.08 to +0.53).

## Replication on the original gradient-shuffle worlds

After confirmation, we ran the frozen symbolic law on seeds 85901–85932, where the neural fragmentation effect had originally been observed. In this second cohort, link death increased by 1.59 percentage points per hour in the reconstruction [0.95, 2.24] and by 1.29 in neural tissue [0.92, 1.65]. Largest-group membership fell from 92.0% to 81.5% in the reconstruction (−10.48 points [−13.76, −7.21]) and from 92.5% to 79.8% in the neural tissue (−12.79 points [−18.48, −7.10]). The direction of both effects replicated. The size of neural fragmentation varied across cohorts. The intact late aspect was 1.65 symbolic and 1.81 neural. Replication data

## Elongation in intact tissue

All 32 intact symbolic colonies survived. The mean aspect ratio in the final 128 hours was 1.60, versus 1.65 in the preceding reconstruction on these same seeds. The paired difference was −0.054 [−0.151, +0.044], within the prespecified tolerance of 0.16. The largest component's own aspect was 1.61 compared with 1.59 previously. The neural tissue was more elongated at both scales, with whole-tissue aspect 1.82 and main-component aspect 1.75. Median pulse centers were 141 h symbolic and 137 h neural. The post-pulse trough was shallower in symbolic tissue (51 versus 37 cells). Full-horizon task scores were 0.1370 symbolic and 0.1565 neural. The paired change in symbolic score relative to the preceding reconstruction was −0.0003 [−0.0085, +0.0079]. This supports preservation of elongation at the specified resolution and transfer of link protection, with remaining differences in turnover, shape and the magnitude of fragmentation. Independent reconstruction and transfer to another learned checkpoint remain untested.

## Replay settings

The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)).

Run refinements/replay.py 102 with --cells, --start 86201, --worlds 32 and a common output directory. Use network and refined for native, late_sham_death, late_shuffleA_death and late_shuffleLevelA_death, and shape for the previous native policy. Run rod_gradient_results.py with that directory. The frozen source SHA-256 is ded28845d0085bc71d0dc41f46266088f8a2a96dfa2fcec1eb926bc5f3ae1723. For the separate 24 manuscript seeds run refined_replays.py 102, film_replay.py 102 and filmstrips.py 102 before generate.py.

For the secondary replication, rerun the frozen refined arm on native, late_sham_death and late_shuffleA_death beginning at 85901 for 32 worlds. Pass that output to rod_gradient_results.py --start 85901 --replication-reference followed by the archived link_replays directory.
