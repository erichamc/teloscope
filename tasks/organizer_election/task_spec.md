# Organizer election

Each episode contains two separated, stationary annuli of 18 initially type-A
cells. Within each local island, the cells must select exactly one type-B cell;
the remaining cells must be A. A and B cells can reversibly transdifferentiate
into one another without moving or changing island membership.

The annuli are one-cell-wide circles with a 0.48 center pitch and cell radius
0.25, so neighboring cells overlap slightly and can exchange contact signals.
They replace the former filled clumps, avoiding a privileged disk center for
quorum sensing. The fixed hidden reward islands are centered at `(2.5, 5)` and
`(7.5, 5)` in a periodic `10 x 10` world with a `64 x 64` field grid. Actors receive neither those centers
nor island labels.

Both fates have `surfA` and `surfB`; each observes each surface by contact sum
and contact-direction x/y, and can produce and decay both. Both fates also
produce, decay, release, endocytose, and observe `secA`--`secD` with each
molecule's mean and x/y gradient. Endocytosis is policy-controlled per field;
the optional shared machinery-cap constraint remains disabled. The field matrix is:

| field | reach | decay | diffusion |
| --- | --- | ---: | ---: |
| secA | local | fast | 0.02 / 0.20 |
| secB | local | slow | 0.02 / 0.02 |
| secC | broad | fast | 0.20 / 0.20 |
| secD | broad | slow | 0.20 / 0.02 |

There is no `tf_zero` field and no sensing noise. Each fate has a 2-D,
orthogonal-by-type TF initialization with `tf_update_alpha: 0`. Movement is disabled (`stationary: false`,
`vmax: 0`, and `actions.velocity: false`) to preserve the reset contact graph.

The global task reward is binary and episode-stateful. The first frame with
exactly one living B in each annulus earns reward and records those two B
`life_id` values as the current organizer identities. Later exact frames earn
reward when the same identities remain B. An exact frame that switches either
B identity earns zero, then records the new pair; that new pair can earn reward
on subsequent exact frames if it persists. Non-exact frames also earn zero and
do not erase the last valid identities. Thus persistent one-B states maximize
return, while switching is discouraged rather than forbidden. No surface
level, field level, or individual cell is directly rewarded.

The V100 production profile uses agent-life GAE with the compact-state
agent-global critic input, gamma 0.9, lambda 0.95, 1024 updates, 64
environments, minibatch 8192, seed 0, entropy 0.002 to 0, and learning rate
5e-4 to 5e-6. The task-specific horizon remains 192.
