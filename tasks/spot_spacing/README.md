# Spot spacing

## Canonical survey-registry base — 2026-09-28

**The isolated-B spots variant is the canonical Spot spacing version in the survey results registry.** The explicit selection is recorded in registry_base.json, with the exact sealed parent. It starts with 127 A cells and zero B cells, enables reversible A ↔ B transdifferentiation, supplies a fixed directional `fieldX` ramp, and uses `isolated_b_spots_v1`.

The 512-update seed-0 rendered reference identifies the desired base. New registry trainings use 1024 updates on P100 GPUs across seven conditions and seeds 0–2; see the training workspace. Historical concentration-based YAML, reports, and scores below are retained for provenance and do not select the registry base. This selection is a dev variant; it does not promote or rewrite the default task YAML.

## Historical task description

Independent fixed-population BioMARL capsule for learning a periodic sparse
pattern whose on-state is realized secA secretion. See `task_spec.md` for the
survey background and `assessments/task_config_report.md` for the executable
baseline decisions that supersede incompatible growth/TF clauses.

The default `teloscope/spot_spacing` choice uses the
semantic-v4 dense concentration objective and 127-cell fixed
footprint. It supplies a time-invariant exogenous `fieldX` ramp plus the scalar
`field:fieldX:mean` observation. The reward multiplies bounded occupancy,
neighbor-exclusion, low-cell coverage, and high/low binarity qualities, then
subtracts the strongest constant-field score and penalizes changes in the
observed realized secA high/low pattern. It has no shaping stages, acquisition
gate, or curriculum. The matched
`teloscope/spot_spacing_no_fieldx` choice removes only that
field, observation, and exogenous function.

The `configs/spot_spacing_coarse_persistent.yaml` choice keeps the baseline macroscopic
footprint while using a complete-shell 127-cell tissue and the versioned `_v3`
reward with recoverable episode-level secA pattern persistence.

The replacement `configs/spot_spacing_simple_persistent.yaml`
choice keeps the same 127-cell footprint and uses the semantic-v4 objective:
current regular-spot quality multiplied by a smooth penalty for the fraction of
cells whose secA on/off state changed since the previous frame. It has no
acquisition threshold, stored target snapshot, or persistence state machine.

### Results update — 2026-09-28
18/21 selected runs completed and verified; all three mobile TF0 seeds remain active. The isolated-B parent is explicitly canonical for the survey registry. See current results and verified rows.
