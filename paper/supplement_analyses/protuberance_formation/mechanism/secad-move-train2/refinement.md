# Frozen mechanistic revision

The first survival pressure assigned one positive coefficient to local secD.
Changing only the death decision at fixed geometry rejected that sign as a
universal description. Halving its gradient both rescued some shallow cells
and killed additional, generally higher, cells. The revision decomposes the
field into a broad ambient component and a directional component using the
secD diffusion length, and couples the local secA slope to the relative
secD slope. This gives an analytic sign-reversal condition. The executable
is frozen before using seeds 256–287.

Reuse the whole-episode criteria in confirmation.md on these 32 new seeds.
Keep the movies, native reward, geometry, intervention windows and eligibility
unchanged. Require the secondary-bud test in at least eight eligible episodes
per policy, and inspect between-seed uncertainty. Also test intrinsic fate
decisions separately at hour 96. Freeze the two groups using the sign of
slope_gain(d) times the dot product minus sqrt(10) times the secD gradient
norm. Predict halving that gradient increases deaths in the negative group and
reduces deaths in the positive group. Test the contrasts in the learned actor
as well as the symbolic one. Doubling sensed secA should protect; halving
secD concentration has competing effects. Compare the locations of new deaths
and rescues and report the pooled and paired evidence. No criterion requires
matching individual random trajectories. Prior seeds and previous-model results
remain development evidence for this revision. Reserved independent
reconstruction is outside this analysis.
