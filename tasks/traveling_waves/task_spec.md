# Traveling waves

Target: moving bands of secA release from persistent 12-hour cell oscillations
with a smooth spatial phase progression. This is not a fixed population split.

Derived from uptake-enabled Synchronized oscillation: 104 A cells, 10x10 domain, 64x64 field
grid, no-flux field boundaries, passive repulsion, no learned motility or
lifecycle actions. Learned production, degradation, secretion and uptake of
secA–secD. No exogenous cue, clock, position or wave target is exposed to actors.
The critic already records positions, used only to calculate reward.

Both individual and global rewards use quality .2, traveling wave .5 and temporal
persistence .3, mixed through MAPPO wG=.5. Spatial Fourier power is tested at
wavelengths 4/5/6/8 and 64 directions. The wave score is the largest positive
P(k)-P(-k), rejecting equally counter-propagating standing waves. Each cell also
gets neighbor phase-agreement credit after compensating for the chosen spatial
phase gradient; this is gated by the population's propagation directionality.
Temporal quality and persistence are inherited from Synchronized oscillation, measured from actual
secretion efflux. Uptake clears extracellular material, not intracellular pools.

Training: fresh policy, 1024 updates, seed0, 64 environments, 192-hour horizon.
Expected phase velocity is wavelength/12 = 0.33–0.67 world units/hour. Wavelength
and angular bank discretization restrict rewards to approximately planar waves.

See task_spec.md, configs/traveling_waves_runner.yaml, and analysis outputs.


## Success and interpretation

A successful rollout has moving bands of secA release, persistent near-12-hour
cell oscillations, a spatial phase gradient, and a stable propagation direction.
Check secretion-space/time plots and spatial phase maps; reward alone is not
proof. Global synchrony, random phases, static bands, and standing oscillations
are counterexamples. The external concentration can lag and smooth secretion.

All biology and initial placements match the Synchronized oscillation configuration; no production
constraint, costs, perturbations, actor roles or population split are added.
The 10-unit domain permits 1.25–2.5 wavelengths across an axis, with 25–51 grid
samples per wavelength. Passive cell relaxation may lower early spatial scores.
Direction, absolute phase and biochemical strategy are learned; the temporal
period and allowed spatial frequency band are specified by the objective.
