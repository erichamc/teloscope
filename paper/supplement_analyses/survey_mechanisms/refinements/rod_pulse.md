# Earlier rod reconstruction and confirmation cohort

One registered rod-growth neural policy proliferates to fill the available cell slots. A pulse of deaths then removes cells preferentially from the sides of an emerging axis. Survival depends on local chemistry and on the relative directions of gradients. Division also depends on gradient direction. The final autonomous reconstruction captures much of the axis formation. It prunes more severely and regrows more rapidly than the neural colony.

## How cells break symmetry

Across eight discovery worlds (85101–85108), the strongest 12-hour neural death pulse centered between hours 127 and 142. In seed 85101 a cell died at hour 110. Its nearest neighbor, 0.47 world units away, sensed C falling from 3.89 at hour 110 to 3.70 at hour 113 while D remained near 17, and died at hour 119. Across all eight worlds the nearest neighbor of the first death at or after hour 110 died 6–26 hours later. Six of eight neighbors experienced falling C in the first three hours. The earlier paired wound experiment established excess secondary mortality near an imposed wound 5–15 hours later. An earlier experiment with identical hourly demographic schedules showed that allocating deaths uniformly largely removed elongation even when division preferentially followed neural proposals. Wound and matched-demography experiments

During hours 112–159 on 32 fresh worlds, the neural death rate was 5.26% per hour where the rising B gradient turned clockwise toward rising D and 1.54% where it turned counterclockwise. Eligible cells became realized parents at 1.77% per hour where the A and D gradients made an acute angle and 0.06% where their dot product was nonpositive. Both differences had the same sign in all 32 worlds. The symbolic rates were 9.59% versus 2.48% for death and 3.96% versus 1.22% for division. These are event rates in a single hour. Compare signs within the same world, hour, radial annulus (0.55 units) and D-level bin (2 units), weighting each stratum by the smaller exposure and each world equally. Omit zero-length vectors. Other correlated cues can contribute. The interventions below test directional sensing at each fate decision.

## Autonomous local law

Each cell constitutively supplies four ligands. The broad, persistent D signal builds up as the colony grows. Local support comes from rapidly renewed C or longer-lived B, whichever is stronger. A steep A gradient also protects the cell. Where D exceeds support, the signed turn between the B gradient and a combination of D and A gradients determines which cells are pruned. For division, alignment between A and D favors growth, accumulated B suppresses it and the handedness of B and D modulates it. The simulator sets eligibility, daughter placement, capacity, extracellular diffusion, mechanical motion and decay.

Let gᵢ = ∇i, Xᵢⱼ = gᵢₓgⱼᵧ − gᵢᵧgⱼₓ and σ(x) = 1/(1 + exp(−x)). The per-decision probabilities are

- S = D − max(3.3 C, 0.235 B) − 7 − 0.4 |gₐ|
- H = Xᵦᴅ − 0.3 Xₐᵦ, equivalently the cross product of gᵦ with gᴅ + 0.3 gₐ
- p(death) = 0.65 σ(2 S) σ(−1.5 H)
- p(division proposal) = 0.01 + 0.97 σ([gₐ · gᴅ − 2 − 0.5(B − 22) − 0.4 Xᵦᴅ]/2)

In simulator units the A–D production commands are (0.54, 0.42, 0.50, 0.50). All four release and intracellular degradation commands equal 0.5. Surface production is zero and surface degradation is one. The equations use local rotation-invariant features and retain sensitivity to mirror reflection. They contain no age, clock, position, measured colony axis or prescribed population schedule. Coefficients were selected on development resets. Concentrations alone could generate a pulse, but several such alternatives erased the colony or left a nearly circular core. Three directional variants were compared on a second development cohort (85121–85132) before freezing the final law. [Executable controller](rod_pulse.py) · Frozen criteria and development decisions

## Shape, survival and regrowth

Means across 32 matched untouched resets (85201–85232), one 256-hour episode per arm and reset. Geometry and population are averaged over the final 128 hours. Pulse times are cohort medians of the center of the most lethal 12-hour window.

| Outcome | Neural | Preceding symbolic | Final symbolic |
|---|---:|---:|---:|
| Full-episode task score | 0.158 | 0.110 | 0.124 |
| Long / short axis | 1.74 | 1.12 | 1.62 |
| Tissue length (world units) | 6.39 | 5.05 | 5.99 |
| Living cells | 56.4 | 74.2 | 67.4 |
| Cells in largest connected group | 96.0% | 95.5% | 87.8% |
| Surviving worlds at hour 256 | 32/32 | 29/32 | 32/32 |
| Center of death pulse (h) | 136 | 126 | 124 |
| Death contribution to hour-160 axis | +0.719 | +0.162 | +0.644 |

The paired gain over the prior law was 0.501 in aspect ratio (95% Student interval 0.364–0.637), 0.0142 in score (0.0066–0.0218) and 0.483 in the death contribution (0.375–0.590). Pulse timing was within one division cycle of neural, although the strongest symbolic pulse occurred 12 h earlier. Mean deaths before hour 100 were 0.84 neural and 0.22 symbolic. Neural and symbolic tissue both reached 128 cells on average at hour 112. At hour 160 they retained 44 and 21 cells, respectively. By hour 224 they had 53 and 114 cells. The symbolic remnant often refilled its flanks too rapidly. The strongest mismatch in the unperturbed tissue is the recovery after pruning.

To attribute shape changes, write e = (Σₓₓ − Σᵧᵧ, 2Σₓᵧ)/tr Σ for the centered position covariance. Between hours 112 and 160, track the same cell identities through removal, motion and addition of daughters. Project changes in e onto the realized hour-160 axis, whose direction in this representation is doubled. Inherited projection averaged less than 0.001 in magnitude for both controllers. Deaths contributed +0.719 neural and +0.644 symbolic. Motion contributed −0.040 and −0.043, births −0.039 and −0.007. The sum equals final projected anisotropy step by step. This is a retrospective decomposition. It does not identify the first fluctuation that picked the axis.

## Which directional cues matter?

Each condition changes sensing or assignment at a single decision. Native physics and other action heads continue. Intervals for contrasts are paired across worlds.

| Intervention | Neural late aspect | Symbolic late aspect | Neural late cells | Symbolic late cells |
|---|---:|---:|---:|---:|
| Intact | 1.74 | 1.62 | 56.4 | 67.4 |
| Flatten D only at mortality | 1.22 | 1.10 | 63.8 | 83.1 |
| Scramble gradient handedness only at mortality | 1.38 | 1.94 | 45.2 | 24.0 |
| Reverse A gradient only at division | 1.12 | 1.57 | 31.6 | 60.1 |
| Randomly reassign proposed deaths among living cells | 0.23 | 1.58 | 8.5 | 18.3 |

Flattening D replaces its level by the current live-cell mean and zeros its gradient contributions at the death decision. The aspect ratio fell by 0.520 in neural tissue and 0.522 in symbolic tissue. The handedness test reflects all vectors together for a random half of cell reads, independently each hour. Every gradient magnitude, dot product and ligand level is preserved. Neural aspect fell by 0.359 (95% interval −0.485 to −0.233 for intervention minus intact), while symbolic aspect rose by 0.317 (+0.020 to +0.615). The latter remnant was smaller and less connected (72% vs 88%), with lower score (0.076 vs 0.124). Reversing the sensed A gradient at division reduced cell numbers in both controllers, by 24.8 and 7.3. Its effect on elongation was much greater in the network. These challenges establish a role for handedness at neural mortality and A direction at neural division. They do not isolate one pair of gradients inside the neural policy. The final model therefore has partial causal correspondence.

Random reassignment preserves the number of positive death commands at the current state. Later population trajectories can diverge. Two neural and 23 symbolic worlds survived random reassignment to hour 256. Geometry includes zeros after extinction where the task measurement returns zero. The registered policy, simulator and reward are fixed throughout. This is an assessment of one trained checkpoint and its reconstruction. The autonomous benchmark, compact controller and measured event-to-shape link are verified. Full recovery dynamics and directional causal fidelity remain incomplete. A blind independent implementation was not tested.

## Replay settings

The settings below record how the measurements were made. The replay program and the hourly replays are not included in this repository ([what is included](../pages/analysis/README.md#what-is-included)).

The preceding law is available as the pulse arm of replay.py. The 85201–85232 cohort used 32 matched worlds per condition. [Current maintenance study](rod.md)
