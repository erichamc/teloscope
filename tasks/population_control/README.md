# Population control

A homogeneous population learns both proliferation and death while using the
Scale-invariant morphogen immobile-cell signaling interface. The global training objective is
a fixed population target of 64 cells. Resets contain 1--48 uniformly placed
cells; ±24 in-episode population pulses and 0.005 per-cell per-step exogenous
death perturb the population.

The runnable dev parent is
`configs/population_control_p100_runner.yaml`. It uses the Scale-invariant morphogen MAPPO envelope,
a 256-step horizon, and one seed-0 1,024-update P100 run.
