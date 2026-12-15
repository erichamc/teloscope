# Focal population perturbations

Set `types.<type>.perturbations.transient_population_pulse.kind` to `disc` for
focal ablation or `rectangle` for a cut. The default `size` mode retains the
existing random count-based removal/spawning behavior.

For a one-time disc ablation:

```yaml
perturbations:
  transient_population_pulse:
    enabled: true
    kind: disc
    x: 64.0
    y: 32.0
    radius: 12.0
    interval_steps: {min: 100, max: 100}
    repeat: false
```

For a one-time rotated rectangular cut:

```yaml
perturbations:
  transient_population_pulse:
    enabled: true
    kind: rectangle
    x: 64.0
    y: 32.0
    width: 80.0
    height: 4.0
    angle_degrees: 30.0
    interval_steps: {min: 100, max: 100}
    repeat: false
```

These mappings belong under an agent type. Each type has one scheduled
population pulse configuration. By default, random intervals and centers are
sampled independently per type. Use `event_group` to synchronize a shared wound.

## One wound across multiple cell types

Set the same nonempty `event_group` on every participating type, with identical
pulse settings. For example, merge these perturbations into types A and B:

```yaml
types:
  A:
    perturbations:
      transient_population_pulse: &shared_wound
        enabled: true
        event_group: tissue_wound
        kind: disc
        x_range: {min: 32.0, max: 96.0}
        y_range: {min: 32.0, max: 96.0}
        radius: 12.0
        interval_steps: {min: 100, max: 150}
        repeat: true
  B:
    perturbations:
      transient_population_pulse: *shared_wound
```

Both types receive the same first firing index, sampled center, and subsequent
intervals. Each firing removes overlapping live cells from both types using
their own positions and current cell radii. Types can have different population
capacities, initial counts, and biological settings. An empty participating
population still advances its schedule with the group. Other types are affected
only by their own configured perturbations.

- All pulse settings in a group must match, including shape, coordinates or
  ranges, intervals, and `repeat`. Validation rejects conflicting settings.
- Grouped pulses must be enabled and use `disc` or `rectangle` in a 2-D world.
  To disable one, also clear `event_group` (or remove the pulse).
- A type can belong to one pulse group. Multiple groups may coexist on different
  types. This interface does not support multiple wounds per type, shared
  count-based pulses, or effects other than focal cell removal.
- Omit `event_group` or use `null` to retain independent per-type sampling.
  Names are exact, case-sensitive strings; they are not whitespace-normalized.
- Task manifests can require the capability `shared-focal-events-v1`.

### Reproducibility

The same seed and configuration reproduce the same events. A group's random
stream identity is derived from its name, so assigning an unrelated existing
pulse to another group or renaming that other group does not renumber it.
Renaming the group itself changes its random stream. Enabling grouping also
changes the grouped types' previous independent draws; ungrouped draws retain
their existing behavior.

Group keys still derive from the environment's RNG. Changes that consume RNG
differently, such as adding cell types or enabling other initialization events,
can change later wound draws even with the same seed. For controlled comparisons
across such changes, verify event equality or supply a common external schedule.

## Uniform random placement

Replace either fixed coordinate with an explicit range. For example, in a
128-by-128 world this places each disc uniformly across the whole world:

```yaml
perturbations:
  transient_population_pulse:
    enabled: true
    kind: disc
    x_range: {min: 0.0, max: 128.0}
    y_range: {min: 0.0, max: 128.0}
    radius: 12.0
    interval_steps: {min: 100, max: 100}
    repeat: true
```

The same `x_range` and `y_range` fields work for `kind: rectangle`; supply its
`width`, `height`, and optional `angle_degrees` instead of `radius`.
You can also keep one coordinate fixed, such as `y: 32.0`, and provide only
`x_range`. Each axis requires exactly one of its fixed coordinate or range.
When modifying an existing config with overrides, clear its fixed coordinate
(for example `x: null`) before supplying that axis's range.

Each firing samples x and y independently and uniformly from their configured
ranges, giving one center shared by all cells tested in that type's pulse.
Ranges require finite endpoints with `max >= min`; equal endpoints give a
fixed value. Nondegenerate sampling uses the usual `[min, max)` convention.
Repeated pulses draw new centers, reproducibly for the same seed and config.
Centers are sampled only when a pulse fires, and adding ranges does not change
the event schedule or subsequent RNG progression.

Bounds describe the **center**, not the shape's outer extent. Sampling does
not depend on where cells are located and does not clamp centers or shapes
to the world. An edge sample can produce a partially clipped injury or hit no
cells. Restrict the center ranges yourself if the entire shape should fit
within the world. Radius, dimensions, and angle remain fixed.

## Geometry

- Focal modes require `world.dim: 2`. All lengths and centers use world units.
  `x` is horizontal and `y` is vertical; internal positions are stored as `(y, x)`.
- A disc's `radius` is positive. Rectangle `width` and `height` are positive full
  extents. At zero angle, width runs along x and height along y.
- `angle_degrees` defaults to zero and rotates width from +x toward +y;
  this appears clockwise in the renderer, whose y axis increases downward.
- A cell is removed when its current physical disc intersects the closed
  region, including tangencies. Center containment is not required. Cell
  radius comes from each agent's current state, so differently sized cells
  can be affected differently at the edge of the wound.
- Rectangle corners use exact circle/rectangle intersection: a cell that is
  close to both edges but misses the corner survives.
- Regions use literal world coordinates, without periodic images, including
  in `boundary: wrap` worlds. Centers outside the world are allowed for cuts
  that partly intersect a world edge.

For a focal disc centered at $c$ with radius $r$, remove cell $i$ when
$\|p_i-c\|^2\le(r+r_i)^2$. For a rectangle, rotate $p_i-c$ into the rectangle's
local coordinates $(u,v)$, then remove the cell when
$\max(|u|-w/2,0)^2+\max(|v|-h/2,0)^2\le r_i^2$.

## Timing and removal

The existing pulse schedule is preserved: reset samples the first firing index
from the inclusive `interval_steps` range. A pulse scheduled at index 100 fires
during the transition from `step_idx=100` to 101, after motion, births, and
mutations. `repeat: true` samples another interval after each pulse; `false`
disables the pulse after its first firing. This creates a transient injury;
cells may later regrow or move into the region.

Focal modes remove every overlapping live cell, bypassing death refractory
timers. They never spawn cells. Leave `delta` at its default zero and omit
`clamp_after`; nonzero deltas and clamps are rejected. Empty regions are valid
no-ops and still advance the schedule. Removal uses the existing cell cleanup
and slot recycling path. Fields are not directly removed by a focal pulse.
