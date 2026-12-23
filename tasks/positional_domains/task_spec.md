# Positional domains

This specification describes the task in [`configs/positional_domains_paper.yaml`](configs/positional_domains_paper.yaml), with which the published policies were trained. The [README](README.md) describes the earlier versions.

## Biological question

Embryonic tissues convert a transient, graded cue into discrete domains that persist after the cue has gone. The task asks whether identical cells can read a gradient, commit to one of three outputs according to position, and hold the resulting bands without the gradient.

## Environment

- The world is a periodic 10 × 10 square with a 64 × 64 field grid. One step is one hour and an episode lasts 256 steps.
- 91 tissue cells of radius 0.197 begin on a hexagonal patch of radius 1.869, centered at (5, 4). The number of cells is fixed.
- Cells do not move, divide or die. Passive repulsion maintains their spacing.
- secD is supplied externally as a linear gradient along the axis of the bands. It is present for the first 64 steps and is zero afterwards. Cells cannot produce it.

| Field | Diffusion | Decay (1/h) |
| --- | ---: | ---: |
| secA | 0.02 | 0.2 |
| secB | 0.02 | 0.02 |
| secC | 0.2 | 0.2 |

## Cells

All cells share one policy. They sense the summed amount and direction of surfA and surfB on the cells they touch, and the level and gradient of secA–D. They control the production, decay, release and uptake of secA, secB and secC, and the production and decay of both surface ligands. They do not sense their position, the time or the identity of their target zone.

## Reward

The tissue is divided into three zones of equal width along the axis of the gradient. The target in the first zone is a secA concentration of 1 with no secB or secC, and secB and secC take this role in the second and third zones. For cell $i$,

$$m_i = e^{-\mathrm{MSE}_i/0.25},$$

where $\mathrm{MSE}_i$ is the mean squared difference between the three local concentrations and the target. An output is on when its concentration is at least 0.5. The rewards are

$$R_i = m_i\,e^{-2f_i}, \qquad R_g = \mathrm{mean}(m_i)\,e^{-2f}.$$

Here $f_i$ is the fraction of the outputs of a cell that switched between on and off since the previous step, and $f$ is the average of this fraction over the tissue. The first factor rewards the correct pattern and the second penalizes flicker.

The score uses extracellular concentrations. Cells must therefore account for diffusion from neighboring zones, and cannot succeed through release alone.

## Training

| Setting | Value |
| --- | --- |
| Updates, parallel environments, horizon | 1,024, 64, 256 |
| Policy and value networks | 2 × 16, 2 × 128 |
| Minibatch size | 65,536 |
| $\gamma$, $\lambda$ | 0.9, 0.95 |
| $w_G$ | 0 to 0.7, increasing linearly over training |
| Seeds | 1, 2, 3 |

## Evaluation

The bands should form in the correct order while the gradient is present and remain in place from step 64 to step 256. The pattern after withdrawal of the gradient is the main test, because a policy that only reads the gradient fails there. Removing the gradient from the start, or reversing it, tests whether the order of the bands depends on it.
