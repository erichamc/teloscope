# Local short secretion in the checkpoint

The growing cells use the local short concentration to allocate support among cells with different gradient geometries. Raising the short reading in below-mean cells reduces short output on average where the dot product of the two gradients is small, but increases output where the positive dot product is large. In the latter group, the altered release of existing stores accounts for most of the same-hour increase. A change in one cell’s deposit changes the next short reading of its immediate neighbour. Raising the readings of poor cells throughout a tissue costs tall outgrowth, particularly when the treatment includes the poor cells with small gradient dot products. The experiments identify a consequential local feedback and its two signs. They leave the checkpoint’s complete source rule unresolved.

## Fresh paired tests

Each entry summarizes 32 complete 256-hour episodes, seeds 1640–1671. Tall occupancy is the fraction of hours with rooted height ≥4.05. The historical controller and the proposed source replacement use the same fate, motion, division, adhesion and broad-source rules. All interventions alter only the short concentration shown to the three growing-cell short-source controls. The full tissue, store, and field update continues normally. Intervals are 95% paired episode bootstrap intervals.

| System and source reading | Mean score | Tall occupancy | Reach height 3 | Mean short deposit per living cell-hour¹ |
|---|---:|---:|---:|---:|
| Checkpoint, local | .267 | .422 | .875 | .194 |
| Checkpoint, living mean | .226 | .072 | .375 | .201 |
| Checkpoint, only raise below-mean cells to the mean | .238 | .129 | .469 | .189 |
| Checkpoint, only lower above-mean cells to the mean | .281 | .421 | .875 | .202 |
| Historical controller, local | .244 | .252 | 1.000 | .225 |
| Historical controller, living mean | .245 | .280 | .969 | .237 |
| Candidate, local | .239 | .236 | .906 | .253 |
| Candidate, living mean | .240 | .360 | 1.000 | .248 |

¹ The table averages the within-episode mean over seeds. The total number of cells supplying a field changes with the intervention. The two arms of the checkpoint comparison differ in tall occupancy by −.350 [−.437, −.259]. Raising poor and lowering rich readings differ by −.292 [−.383, −.196]. Holding the mean reading fixed can therefore undermine tall growth even while the mean deposit per living cell increases.

With the poor-cell over-read restricted to hours 0–47, 48–95, or 96–255, tall occupancy was .392, .228, and .229. The middle window cost .164 [.047, .278] more occupancy than the initial window. Limiting the full-horizon over-read to cells with dot product below 9 yielded occupancy .249, compared with .375 for dot product ≥9. The paired difference was −.126 [−.237, −.013]. These periodically reselected groups are defined by the current local reading and geometry, so their populations can change over the trajectory. Each contrast uses one compiled intervention family. The equivalent full-horizon poor-cell arm in the timing script yielded occupancy .082. In seed 1640 the two equivalent action implementations first differed by 3 × 10⁻⁸ at hour 1; the first living-mask difference occurred at hour 33. Paired treatment effects and intervals reflect episode variability within each implementation.

## Which store process conveys the local reading?

At hour 96 the same living cells and initial stores enter the ordinary and altered one-hour forks. Let the synthesis, intracellular decay and release controls be p, k and u. Set b = k+u and R = (1−exp(−b))/b. The one-hour deposit is Q = u[sR + (p/b)(1−R)]. Direct calculation matched every recorded ordinary and altered deposit in these forks to within 5 × 10⁻⁷. Exchanging one control at a time holds the others at their original values and reveals which parts of the physical store balance change. Single-control effects need not add exactly.

| Original cell group | N | Original Q | Change with living mean A | Change from release coefficient alone |
|---|---:|---:|---:|---:|
| Poor and dot <9 | 522 | .1595 | −.0093 [−.0129, −.0058] | −.0024 [−.0050, .0001] |
| Poor and dot ≥9 | 852 | .0857 | +.0151 [.0134, .0169] | +.0128 [.0116, .0141] |
| Rich and dot <9 | 1,126 | .2728 | +.0465 [.0441, .0487] | +.0242 [.0231, .0253] |
| Rich and dot ≥9 | 683 | .1536 | +.0033 [.0021, .0045] | −.0001 [−.0008, .0007] |

In the poor cells with small dot products, exchanging synthesis alone reduced Q by .0068 [.0055, .0081]. The signs refer to group means. Small dot products include weak, nearly perpendicular, and opposing gradients. The test isolates concentration dependence at each cell’s original gradient geometry. It does not assign effects separately to relative angle or gradient strengths.

In seed 1632 the ordinary focal cell 65 and its nearest neighbour 217 both survived through hours 88–104. Cell 65 divided at hour 92. Its initial short store fell from .28 at hour 92 to .10 at 94, then returned to .43 at 96. Its deposit was .11, .09, and .37 over those three observations. Neighbour 217 deposited .05, .29, and .15. This temporal sequence illustrates why a synthesis command or a neighbour’s simultaneous deposit alone cannot explain the short concentration either cell senses. The full discovery records include the same ordinary path sampling rule in all eight episodes.

A one-cell fork directly tested the neighbour link. At hour 48, select the median short reading among poor cells with dot <9 and give only that cell the living mean as its source input. In seed 1641 the selected cell’s short deposit fell by .0982. At hour 49 the nearest surviving neighbour, .317 world units away, read .0908 less short signal. In seed 1643 the focal deposit rose by .00333 and the neighbour read .00211 more. The signs matched in all 32 episodes. Mean absolute changes were .01136 at the nearest neighbour (mean distance .440) and 1.92 × 10⁻⁷ across cells farther than 1.25. This establishes the one-step concentration relay. The effect on any particular neighbour’s eventual fate has not been identified by this fork.

## Executable candidate and verdict

The candidate uses a single gate v = 1/[(1+a/8)(1+x²)] with x = (5/9)max(M,0)/(1+a), where M is the gradient dot product. Growing cells synthesize and release at v; intracellular decay is .5. Hence steady Q = v²/(.5+v). The first factor limits the source when short signal is plentiful. The second factor suppresses the source when the short gradient is large relative to its local level and aligned with the broad gradient. The derivative with respect to a becomes positive when 2x²/(1+x²) exceeds (1+a)/(8+a). This sign reversal follows from the local rule without fitting a neural action response.

The candidate reproduced the positive response in poor cells with large dot products (+.0207). It gave the wrong sign in poor cells with small dot products (+.0175). Homogenization *increased* its occupancy by .124 [.028, .216]. The candidate fails the preregistered causal and task improvement criteria and should remain a rejected example. The historical controller retained good reach to height 3 but missed the native response to loss of local short readings. Neither source equation currently explains the complete spatial allocation of support.

[Predictions](feedback_source_predictions.md) · [Source equation](feedback_source_policy.py) · Replicated means and intervals · Neighbour measurements

## Which part of the gradient geometry is causal?

Subsequent independent same-cell tests varied both gradient lengths and their relative angle while holding concentrations, the intracellular store and random draw fixed. At perpendicular gradients, the dot product remains exactly zero. Weakening only the short gradient reversed the mean one-hour release response to +1 from +0.0338 to −0.0172 in 1,137 below-average cells, with the same sign change at parallel gradients. A source rule in which the dot product carries all spatial information cannot capture this interaction.

Across 64 held-out rollouts, the larger tissue-level loss followed weakening the long gradient solely in the sender’s response to being short of secA. Ordinary tall occupancy was 42.4%, against 2.2% or 3.6% under two implementations. Weakening the short gradient in the analogous adjustment gave 38.4% or 36.0%. Subsequent matched cue removal and reciprocal transplants narrowed this interpretation. The two-gradient symbolic source reproduced the local direction of release, yet ordinarily tolerated the same removal. Giving symbolic tissue the learned source transferred part of the tissue-level sensitivity. Source exchanges and conditional sufficiency · Matched-cell and whole-tissue results · [Factorial test](feedback_source_angle.py) · [Executable response substitutions](feedback_source_interaction.py)
