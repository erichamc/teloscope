# Immune surveillance

## Current canonical reference

Selected provisionally on 2026-09-29: **autonomous A with spontaneous proliferation probability 0.01 and constitutive ligA**.
The [selected checkpoint](runs/seed2) includes saved configurations and a mechanism record.

A is untrainable, starts at its capacity of 100 on a 10×10 grid, and has a
16-hour minimum division time with no spontaneous death. S is absent. Only B
trains. A constitutively produces ligA with fixed production and decay rates of
1.0; B observes its contact sum and x/y directions. This reference uses wrapped boundaries, the spectral solver, and
γ=λ=0.95. Its A population reward target is 100; global reward weights are 1
for population control and 2 for C elimination fraction. B retains individual
C-death credit and a movement penalty; the A division penalty is absent.

## Original task baseline

The description below documents the original baseline. Use the canonical
reference above for the currently selected variant.

A learns population homeostasis near 64 cells while mobile B learns to patrol
and express ligK. Untrainable pathogens C grow autonomously and arrive in
repeated random population pulses. A and C have identical ligK susceptibility,
so immune activity can also kill tissue.

- [Environment](configs/immune_surveillance_basic_environment.yaml)
- [Runner](configs/immune_surveillance_runner.yaml)
- [Task specification](task_spec.md)

C has radius .1, capacity 256 and zero cells at reset. Its birth probability
is .1 per eligible cell per hour, with a one-hour division timer. Every 32–48
steps, a size pulse adds 0–3 cells at uniform random positions, subject to
capacity. C constitutively expresses the local contact marker `surfC`.
B learns movement, ligK production, proliferation and death; B pairs exert
no forces, while contact sensing and killing remain active.

The global reward each step is `exp(-abs(N_A-64)/8) + 1-N_C/256`.
Both terms have weight 1. The runner follows the earlier surveillance task's actor, critic,
discounts and training envelope. Creating this task does not launch training.
