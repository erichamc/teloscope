# Scale-dependent gradient

The user confirmed a fixed concentration profile versus relative tissue
position, with physical slope becoming shallower as the tissue grows.
Use the common survey configuration
and Developmental zonation's stromal boundary geometry. This is a dev baseline:
`workflow_level: dev`, `rerun_guarantee: none`, scientific review not requested.

Ten stationary, nondividing and immortal S cells lie at longitudinal x=0.5,
with transverse centers 0.5, 1.5, ..., 9.5. Between five and ten A founders
start equally spaced along x=1.35. Runtime coordinates are [transverse,
longitudinal], matching Developmental zonation's convention. Only transverse reflection
is valid. Radius 0.5 is inherited from that geometry rather than the generic
reference radius 0.25. The diameter/contact reach is 1.0; all founders start
in S contact. A capacity is 90, S capacity 10: nominal area fractions range
from 0.118 to 0.157 at reset and reach 0.785 at capacity.

A undergoes independent spontaneous division with probability 0.25 per
eligible cell per one-hour step, gated by the inherited 12-hour division
interval. Founder division clocks use the framework's uniform [0,12) initial
ages; parent and daughter reset their clocks after division. There is no basal
death, immigration, learned proliferation/death, or differentiation. Growth
stops at slot capacity. A moves only through passive repulsion, so learned
signaling cannot directly change growth or geometry. S never moves, including
under pair forces. Sheet shape/contiguity is not separately rewarded or enforced.

Both types learn production and decay of surfA/surfB and production, decay,
and release of secA/secB/secC/secD. Four standard diffusion/decay pairs are
retained, no active uptake, receptors, writable TF state, production constraint,
adhesion, noise, or global actor inputs. TF width 2 suffices for the two types.
All 18 standard local contact/field directional features are exposed. Numeric
rate cap 1.0 is a policy bound, not a physical production constraint.

At every step, let xS be the living S mean x, xA the furthest living A center,
L=xA-xS, and u=(x-xS)/L. The target is secA=1-u. Score the extracellular
field over the rectangle [xS,xA] times the full transverse extent, including
intercellular gaps. Use 32 equally spaced longitudinal samples including
both endpoints, and every transverse field-grid row; use cell-centered linear
interpolation along x. Average squared residuals before averaging transverse
rows, so transverse errors do not cancel. The one global reward, weight 1,
is `1/(1+MSE/0.2^2)`. Missing S/A or degenerate length scores zero. Dead slots
do not affect the extent. No amplitude normalization or fit is used: the
prescribed concentration difference is one at every size. Concentrations
beyond the current sheet receive no direct reward. The phenotype is measured
throughout growth and maintenance, with no burn-in gate.

Mechanical success means a runnable finite task with the above authority and
scale-invariant oracle reward. Scientific success, not assessed by this setup,
requires a near-linear, transversely uniform profile at successive tissue
lengths, fixed endpoint levels, and continued maintenance after growth. Record
RMSE, endpoint means, transverse variance, A count, and length separately from
reward; do not infer success merely from artifact production.

Training uses the common 1024-update seed-0 MAPPO envelope: 64 environments,
horizon 256, actor 32x32, critics 128x128, global-only weight 1, agent-life GAE,
gamma and global_return_gamma 0.9, minibatch 8192, four epochs, centered value
normalization, and the documented entropy/LR schedules and fp32 precision.
Horizon 256 covers several growth generations plus maintenance. One H200 with
60-minute normal QoS is deployment metadata. The short local MAPPO check is
execution validation, not a training screen or success assessment.

The standard secA diffusion length sqrt(D/decay)=0.316 is shorter than a cell
diameter. Thus the broad profile must be established collectively; S-only
passive secretion does not prescribe the full target. Other fields provide
longer-lived or broader communication. The 1-to-0 endpoints and error width
0.2 are explicit baseline defaults, not experimentally measured concentrations.

Validation: run the focused pytest suite and
`analysis/analyze_scale_dependent_gradient_environment.py`; retained outputs record actual
growth, field scales, baseline reward calibration, and numerical checks.
