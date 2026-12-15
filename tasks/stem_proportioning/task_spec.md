# Stem proportioning

## Biological question

Can a small, variable number of stem cells use a local signaling interface to
robustly generate and maintain two equally sized passive terminal fates,
independent of founder position and despite ongoing terminal-cell loss?

The task begins with an integer number of SC cells sampled uniformly from
1--5. Their positions are sampled uniformly in both coordinates of a periodic
10 x 10 world. A and B begin absent. The target phenotype is 48 living A cells
and 48 living B cells. SC capacity is 12; A and B each have capacity 72.

## Required lifecycle semantics

SC is a native stem type with learned proliferation and death. On a successful
division, the SC parent remains and the learned daughter distribution chooses
one of:

- SC, producing `(SC, SC)`;
- A, producing `(SC, A)`; or
- B, producing `(SC, B)`.

The SC minimum division interval is 12 hours, matching the current Scale-invariant morphogen
growth setting. There is no environment-imposed SC birth or death.

A and B are non-trainable and have neither learned nor exogenous proliferation.
All inherited surface and secreted action channels are statically pinned to
zero, and they have no learned death authority. Instead, every living A and B
cell independently dies with probability 0.01 on every one-hour environment
step. Terminal-cell loss therefore supplies the maintenance perturbation; an
SC policy that exhausts the stem pool may transiently reach the target but
cannot robustly maintain it.

## Spatial and signaling environment

Except where this specification overrides it, the environment inherits the
current Scale-invariant morphogen details:

- 2-D periodic world of size 10 x 10 with a 64 x 64 spectral field grid;
- reset reflections on both axes plus uniform founder placement;
- cell radius 0.25, passive repulsion 0.30, no adhesion, and no learned
  velocity (`vmax=0`);
- surface channels surfA and surfB, observed as contact sums and directional
  contact components;
- secreted channels secA--secD, observed as local means and x/y gradients;
- field `(diffusion, decay)` pairs secA `(0.02,0.20)`, secB `(0.02,0.02)`,
  secC `(0.20,0.20)`, and secD `(0.20,0.02)`;
- learned surface production/decay and secreted production/decay/release for
  SC only; A and B are passive and all of those channels are statically zero;
- no receptors, endocytosis, external cues, sensing noise, or physical
  production constraint; and
- ordinary numeric action rate caps of 1.0.

SC, A, and B use three-dimensional, orthogonal-by-type TF initialization. This
is the smallest necessary change from Scale-invariant morphogen's two-dimensional TF state:
native orthogonal initialization requires at least one dimension per type.
TF dynamics remain disabled. Only SC is trainable; A and B carry type state for
environment bookkeeping but do not execute or optimize policies.

The SC actor never observes absolute position, population counts, capacities,
reward components, life IDs, or target membership. Position affects only local
contact and field geometry. Uniform periodic initialization and a count-only
reward make translation or reflection irrelevant to the objective.

## Reward

Stem proportioning owns one global reward,
`balanced_fate_counts_v1`; it does not inherit Scale-invariant morphogen's spatial expression
reward. Let `n_A` and `n_B` be the current living counts and let `T=48`. Define

```text
q_total   = 1 / (1 + (((n_A+n_B) - 2T) / 16)^2)
q_balance = 1 / (1 + ((n_A-n_B) / 16)^2)
reward    = q_total * q_balance
```

The reward is symmetric under exchanging A and B, independent of SC count and
all positions, and has the unique unit-valued optimum `n_A=n_B=48`. The total
factor supplies a smooth acquisition signal from the initial `0/0` terminal
population. The balance factor makes balanced partial growth preferable to
filling one fate while leaving the other empty. Per-step scoring makes target
maintenance, including replacement after stochastic losses, directly valuable.

The task deliberately does not reward a prescribed SC count, daughter sequence,
signal identity, or spatial arrangement. Multiple communication and allocation
strategies remain admissible.

## Success criteria

A claim-bearing evaluation should vary initial SC count and reset seed and
measure the realized A/B count trajectory. A rollout succeeds when it reaches
`A=48` and `B=48` and subsequently restores those exact counts after ordinary
0.01 death events often enough to demonstrate maintenance rather than a single
transient crossing. Evaluation must include each founder count 1--5 and
translated/reflected founder configurations. Aggregate reward alone is not a
scientific success criterion.

This update supplies an executable dev baseline and mechanical validation. It
does not claim that training has learned the phenotype, and it does not create
a canonical rerun guarantee.

## Training parent

The dev P100 runner inherits Scale-invariant morphogen's current MAPPO envelope: global-only
environmental credit through `agent_life_gae`, compact global critic input,
`gamma=0.9`, `lambda=0.95`, fixed `wG=1`, horizon 256, 64 environments,
minibatch 8192, and 1,024 updates. Entropy decays from 0.002 to zero and the
learning rate decays from `5e-4` to `5e-6`. No training or HPC launch is part
of this configuration update.
