# Protuberance formation

This specification describes the default configuration, `teloscope/protuberance_formation`. The published policies were trained with `teloscope/protuberance_formation_paper`, and the [README](README.md) describes the differences.

Start 16 type-A cells uniformly in area in the radius-1 disc centered at (5,5).
Their descendants must form one connected rod with aspect ratio at least 5 and
physical extent at least 90% of the centered world chord along its own principal
axis. Any orientation is accepted. Require at least 24 cells for full growth credit; no exact population
target is imposed. Assess the phenotype directly, not just aggregate return.

Cells learn surface production/decay, secreted production/decay/release,
proliferation (21-hour minimum division interval) and death (zero refractory
interval). Division placement is the framework's stochastic local daughter
placement; no division direction is actor-controlled. Positions change through
birth placement and passive contact repulsion only. No learned velocity, adhesion,
random motility, differentiation, basal birth/death, or population interventions.

Use the common survey configuration:
10 x 10 clamp world, 64 x 64 Neumann field grid, one hour/step, reference radius
0.25, k_repulsion 0.30, two surfaces and four zero-initialized fields, TF width 2
with no updates, no production constraints or machinery limits. Symmetry `all`
preserves both axis reflections; the square boundary is not continuously
rotation-invariant, and its chord length is accounted for in the reward.

## Exact global reward

One term `teloscope.protuberance-formation.connected_rod_v1`, global
scope and weight 1.0, no burn-in or reward schedule. Let N be alive count; L and
W be principal-axis and transverse bounding extents of alive centers plus one
cell diameter (0.5). Let C be the largest component fraction of the undirected
Euclidean proximity graph with cutoff 0.55. This is a morphological tolerance
of 10% beyond the mechanical touching distance 0.5. Let D be the central world
chord along the principal axis u: `min(world_size_i / abs(u_i))`.

`R = min(N/24,1) * min((L/W)/5,1) * min((L/D)/0.9,1) * C^2`.

Empty and singleton populations score zero. All geometry excludes dead slots.
Principal-axis ties have an arbitrary axis, relevant only to isotropic states.
The product supplies partial growth/shape credit while requiring all four
factors for unit reward. More than 24 cells are permitted. Sparse long chains
are valid rods; no fixed width or target internal arrangement is imposed.

## Matched observation comparison

Directional: two contact sums plus four directional contact components, four
field means plus eight gradient components (18 configured features).
Scalar: exactly the same two contact sums and four field means (6 configured
features), with no contact direction or field gradients. Both retain the same
ordinary intrinsic biochemical state. Neither actor sees absolute position,
global counts, reward geometry, targets, or slot identity.

Run each for 1,024 MAPPO updates, seed 0, 64 environments, horizon 256, actor
[64,64], critics [128,128], FP32, minibatch 8192, four epochs, gamma 0.9,
agent-life GAE, wG=1, and the reference linear learning-rate/entropy schedules.

## Scale and limitations

The founder disk has nominal cell-area fraction 1.0; overlap is intentional and
relaxes passively. Capacity 128 occupies 25.1% of total world area. The geometry
analysis reports about 2.93 initial contacts per cell and 94.9% of founders with
at least one contact. Three all-dividing generations reach capacity; the
256-hour horizon permits up to twelve 21-hour division intervals. The radius
and central geometry differ from the Population control mechanical prior; no pulse or
basal mortality is inherited. Axis selection is an axis-selection precedent, not a
rod-growth success precedent. Mechanical validation does not establish that
lifecycle-only policies will learn this phenotype. One seed per arm is exploratory.
