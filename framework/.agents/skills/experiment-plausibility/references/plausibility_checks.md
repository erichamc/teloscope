# Plausibility Checks

Use this reference to turn the helper script's resolved config summary into a biological pre-launch judgment. Treat the task spec as the source of intent; the config only tells you what mechanisms are actually available.

## Task Workspace And Provenance

- Resolve configs from the task's private environment and task-root cwd. Do not assume BioMARL's retired research catalog contains the task.
- Verify task/provider namespaces, required framework capabilities, framework lock identity, and the resolved data manifest before biological judgment.
- Treat stale tracked-asset digests, missing required capabilities/providers, shared mutable roots, or output paths outside the task workspace as launch blockers.
- Use `experiment_file=configs/<variant>.yaml` for evolving task configs and verify packaged Hydra choices against their source configs when present.
- Distinguish task-only reward/config changes from generic environment changes. The latter require an explicit BioMARL capability and recorded framework revision rather than a task monkeypatch.

## Environment And Biophysics

Check whether the configured environment gives agents the minimum physical means to solve the task.

- Required interactions: identify whether success depends on contact, short-range secreted signaling, long-range fields, movement, proliferation/death, differentiation, receptor control, surface expression, or static helper types.
- Actions: verify each required mechanism has an enabled action head or static-action source. Flag unavailable action heads, unused enabled heads that can waste policy capacity, and trainable actions overridden by static actions.
- Observables: verify agents can sense the relevant field, contact, neighbor, population, TF, receptor, or self-state information. Flag hidden state dependencies when no memory, persistent field, or population-level proxy exists.
- Biophysical caps: compare resolved production, decay, release, endocytosis, velocity, and radius caps against the task mechanism. Extremely low production or release caps can make a required secreted channel inert.
- Field reach: compare each field's diffusion length and half-life to world size, contact radius, reward radius/window, initial spacing, movement range, and rollout horizon.
- Saturation risk: low or zero decay, strong release, high max-agent counts, or exogenous set/add functions can erase spatial/temporal information by making fields uniform.
- Contact geometry: compare contact radius, cell radius, initial density, neighbor limits, and boundary conditions against the expected interaction graph.
- Timing: compare horizon and rollout duration against movement distance, division/death floors, field half-life, perturbation intervals, and expected coordination delay.
- Perturbations: distinguish robustness pressure from task erasure. Perturbations that dominate birth/death, fields, or observations can make policy learning impossible or scientifically uninformative.

Mark a blocker when the stated biological mechanism requires a channel/action/observation that is absent or effectively inert. Mark a user-accepted risk when the mechanism is available but likely too weak, too short-ranged, or too slow.

## Reward Assessment

Resolve and inspect actual reward terms before reasoning about incentives.

- Scope: verify `scope` is individual or global as intended and that `training.wG` makes active streams optimized, not just logged.
- Weights and schedules: check whether task-driving terms, penalties, costs, and biological constraints have comparable effective magnitude at the relevant training stage.
- Burn-in: check whether scoring starts after enough time to establish required state, especially for steady-state, movement, or communication tasks.
- Type targeting: verify term `types`, source/numerator/denominator types, compatible pairs, and excluded helper types match the biological question.
- Scale dependence: identify reward parameters whose meaning changes with world size, grid spacing, contact radius, local-window radius, max/initial agent counts, density, or the number of possible pairs/interactions.
- Trivial optima: test whether extinction, capacity saturation, boundary hugging, no-op behavior, excessive secretion, or one-type collapse can score well.
- Bad local minima: flag reward sets that require a long unsupported chain before receiving useful credit, or that penalize exploration before agents can discover the mechanism.
- Inert terms: flag global rewards with `wG=0`, zero-weight active terms used as if optimized, or terms whose required fields/types/actions are absent.

Always include a reward scale-sensitivity pass:

1. List fixed reward parameters with physical or count units: population targets, permissivity/tolerance widths, ratio denominator floors, density targets, local radii/windows, same/different radii, boundary distances, aggregation distances, contact thresholds, pair-count targets, and action/field penalties.
2. Compare those parameters against resolved world dimensions, grid spacing, cell/contact radius, initial counts, max agents, and target counts. For spatial windows, estimate whether expected neighbor count changes under the resolved density; for count rewards, compare target and tolerance as fractions of capacity and initialization range.
3. Check whether parameters were copied from another environment scale. If world size, area, max agents, target counts, or initial density changed, require an explicit retuning rationale rather than assuming the old radius, target, permissivity, or weight still means the same thing.
4. Compare reward magnitudes after scaling. Per-agent sums can grow with alive count, global count errors can grow with target/capacity, and pair/contact rewards can grow roughly with possible or local neighbor pairs. Adjust weights, normalization, or `wG` so one term does not dominate merely because the environment is larger or denser.
5. Flag unretuned scale-sensitive parameters as warnings. Escalate to critical or blocker when the main objective depends on a radius/count/tolerance that is clearly incompatible with the resolved geometry, density, or capacity.

Always include a concrete reward-hack attempt:

1. Describe the simplest policy that could maximize the resolved rewards without solving the biological intent.
2. Explain which terms it exploits.
3. Decide whether that policy would pass the stated success criteria.
4. Recommend the smallest config or reward change if the hack is plausible.

## Verdict Severity

- `blocked_until_revised`: impossible mechanism, inactive objective stream for required reward, hard contradiction with task intent, or high-confidence reward hack that would dominate.
- `needs_user_risk_acceptance`: likely implausible but scientifically intentional deviations, such as deliberately tiny field reach or noncanonical receptor gating.
- `plausible_with_warnings`: risks that can be launched if documented, such as calibration-scale budget, high minibatch count, or uncertain field reach.
- `plausible`: no material plausibility concern after resolved-config review.

## Notebook Ledger

Record one row per config or tightly coupled variant set:

`| Date | Config ID/Set | Fingerprint | Verdict | Blockers | Warnings | Accepted Exceptions | Report Path |`

The fingerprint must come from the resolved config plus task intent. Re-run this skill when task intent, resolved environment, rewards, policy, training, or launch overrides change.
