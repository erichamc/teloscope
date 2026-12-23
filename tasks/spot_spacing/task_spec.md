# Spot spacing

This specification describes the task in [`configs/spot_spacing_paper.yaml`](configs/spot_spacing_paper.yaml), with which the published policies were trained. The [README](README.md) describes the earlier versions.

## Biological question

A uniform tissue can form many regularly separated structures without a template. The task asks whether identical cells, using only local signals and contact, can assign a sparse subset of themselves to a second fate, keep these cells apart, and hold the pattern.

## Environment

- The world is a periodic 10 × 10 square with a 64 × 64 field grid. One step is one hour and an episode lasts 256 steps.
- 127 A cells of radius 0.27 begin on a central hexagonal patch of radius 3.078. No B cells are present. The total number of cells is fixed.
- Cells do not move, divide or die. Passive repulsion maintains their spacing.
- An external field, fieldX, increases linearly along one axis from 0 to 1 and does not change. It gives cells a graded reference that is unrelated to the target pattern.

| Field | Diffusion | Decay (1/h) |
| --- | ---: | ---: |
| secA | 0.02 | 0.2 |
| secB | 0.02 | 0.02 |
| secC | 0.2 | 0.2 |
| secD | 0.2 | 0.02 |

## Cells

A and B have separate policies and can switch into one another. Both sense the summed amount and direction of surfA and surfB on the cells they touch, the level and gradient of secA–D, and the level of fieldX. Directions are encoded so that the policy does not depend on the orientation of the tissue. Both control the production, decay, release and uptake of secA–D, and the switch of fate.

A cells display surfA and B cells display surfB at fixed levels, so that contact reveals the fate of a neighbor. The fixed marker makes the task one of patterning, rather than of learning to report fate. Cells do not sense their position, the number of cells or the reward.

## Reward

A spot is a B cell that has at least one neighbor and whose neighbors are all A cells. Two cells are neighbors when the gap between their surfaces is at most 0.27. The global reward is

$$R_g = \frac{n_\mathrm{spot} - 0.05\,n_\mathrm{lost}}{127},$$

where $n_\mathrm{lost}$ counts the B cells that qualified as spots in the previous step and then switched to A. There is no individual reward.

The reward does not prescribe a spacing. It rejects the simplest failures. A tissue of A cells alone contains no spots, and neither does a tissue of B cells alone. Adjacent B cells do not count, so clusters and stripes score poorly. A pattern that flickers pays for each spot that is lost.

## Training

| Setting | Value |
| --- | --- |
| Updates, parallel environments, horizon | 1,024, 64, 256 |
| Policy and value networks | 2 × 32, 2 × 128 |
| Minibatch size | 32,768 |
| $\gamma$, $\lambda$, $w_G$ | 0.9, 0.95, 1 |
| Seeds | 0, 1, 2 |

## Evaluation

A trained policy should form many isolated B cells from every initial condition and retain them to the end of the episode. The number of spots, the number of adjacent B pairs and the rate at which spots are lost should be examined separately, because the reward combines them. Simulations without fieldX, or with a signal hidden from the policy, test which inputs the mechanism uses.
