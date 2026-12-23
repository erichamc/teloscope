# Developmental zonation

common survey configuration

## Biological question

Can a developmental hierarchy seeded beside a fixed stromal boundary use only
local contact and biochemical communication to build a spatially varying
terminal fate composition that is robust to a twofold change in founder count?

## Initial condition and geometry

The assay uses a non-periodic 10 x 10 two-dimensional world. Ten radius-0.5 S
cells form a fixed, contiguous vertical strip at the left boundary, with
centers at x=0.5 and one cell diameter apart. An integer SC1 count is sampled
uniformly from 5 through 10 and placed at equal intervals on the adjacent line
x=1.35. This slight initial overlap ensures that every count-dependent SC1
lattice touches the S strip; passive repulsion then relaxes it. SC1 has no
learned velocity but can move through those contact forces. SC2, A, and B begin
absent.

Only reflection of the y coordinate is an admissible reset symmetry: the
stromal boundary gives the x axis a fixed direction. The actor does not observe
absolute position. It can infer developmental position only from contact and
secreted signals established by the cells.

## Lifecycle hierarchy

- S is fixed and has no proliferation, death, movement, or differentiation
  head.
- SC1 has learned proliferation and stem-mode differentiation. A successful
  division retains the SC1 parent and chooses a daughter from SC1, SC2, A, or
  B, corresponding to symmetric renewal or asymmetric commitment.
- SC2 learns proliferation, death, and active velocity. A successful division
  retains the SC2 parent and chooses a daughter from SC2, A, or B.
- A and B learn death, but have no learned velocity, proliferation, or
  differentiation.

The capacities are S=10, SC1=24, and SC2=A=B=80. There are no basal births,
deaths, population pulses, or mutations.

## Biochemical interface and mechanics

All five types are trainable and control production and decay of surfA and
surfB plus production, decay, and release of secA through secD. They observe
surface contact sums and directions and local field means and gradients. There
are no receptors, endocytosis actions, global count or coordinate features, or
physical production constraint.

The five types use `tf_dim: 5`, orthogonal-by-type initialization, and
`tf_update_alpha: 0`; the TF state identifies type but has no learned update
dynamics. Standard passive repulsion separates overlapping daughters. SC2 has
`vmax=0.25`; all other types have no active velocity.

## Target phenotype and reward

The x axis is split into equal left, middle, and right thirds. Each third must
contain 30 terminal cells with these exact count targets:

| Region | A | B | A:B |
| --- | ---: | ---: | ---: |
| Left | 6 | 24 | 20:80 |
| Middle | 15 | 15 | 50:50 |
| Right | 24 | 6 | 80:20 |

For region `r`, let `n_r = n_A,r + n_B,r`, target total `T_r=30`, and target A
fraction `f_r` in `(0.2, 0.5, 0.8)`. The global reward is

```text
q_total,r = 1 / (1 + ((n_r - T_r) / 10)^2)
q_mix,r   = 1 / (1 + ((n_A,r - f_r*n_r) / 4)^2)
reward    = mean_r(q_total,r * q_mix,r)
```

Call this zonation score `R_zone`. The total factor prevents a
sparse ratio-only solution, while the composition factor gives partial credit
for correct fate allocation during growth.

Two bounded global penalties remove undesirable alternatives. If `N_stem` is
the number of living SC1 plus SC2 cells, the residual-stem term is
`R_stem = -0.5 N_stem/(N_stem + 4)`. It is zero only when development has left
no stem cells. For each living SC1, SC2, A, or B cell, let `c_i` be its number
of physical contacts (including contacts with S), and let
`e_i=max(c_i-6, 0)`. The local overcrowding term is
`R_crowd = -0.5 max_i e_i^2/(e_i^2 + 2^2)`. The threshold of six is the
two-dimensional equal-circle kissing number. S is an immutable boundary and
is not itself a penalty target.

The complete global reward is `R_zone + R_stem + R_crowd`, with the three
components logged separately. Its unique unit-valued optimum is the table
above with no remaining SC1/SC2 and no developmental cell above the crowding
threshold. The reward does not prescribe a daughter sequence, signaling
molecule, or migration path.

The baseline configuration supplies all three terms at every step. The
terminal-only training variant gates each term until environment step 256 and
uses `gamma=0.99` for both ordinary and global returns.

## Success criteria

A claim-bearing evaluation should cover each initial SC1 count from 5 through
10 and multiple reset seeds. Success requires reaching the exact three-region
terminal targets and maintaining or restoring them through learned A/B death,
without relying on actor-visible coordinates or global counts. The spatial
count trajectory—not aggregate reward alone—must support the claim.

This specification was written before training. The [README](README.md) links the
trained policies and the analysis of their mechanism.
