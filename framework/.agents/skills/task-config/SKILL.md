---
name: task-config
description: Design and implement a new BioMARL/Teloscope task baseline or a major redesign. Use only for a new baseline or a fundamental redesign of task biology, objectives, interfaces, or provider contracts; do not use for ordinary variants, parameter/resource changes, or launch requests.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Task Config

## Scope and level (highest-priority contract)

Use this skill only for a new task baseline or a major redesign of the task's
fundamental contract. An ordinary requested change to an existing variant
belongs to the dev workflow in `experimentor`, even when the parameter has
scientific meaning.

The default result is a runnable **dev** task with no durable rerun guarantee.
Do not invoke `task-evaluator`, `experiment-plausibility`, or
`biomarl-run-assessor`; create a notebook; promote a config; refresh strict
locks; build a private environment; run short training; or canonicalize unless
the user explicitly requests that distinct outcome. Mechanical config/path/
provider/interface validation remains required. A reset/step smoke is required
only when needed to establish executability or when requested.

## BioMARL source changes during task setup

Build the task with existing configuration and public extension/provider
interfaces whenever possible. Changes to BioMARL source are a last resort,
allowed only when essential to the agreed task. Convenience, cleanup, or
potential reuse is not sufficient justification. Task-owned providers,
analysis scripts, and configs using existing public interfaces do not count
as BioMARL source changes.

Before editing BioMARL source, establish the missing capability through
read-only inspection and relevant validation. Present a concrete proposal
describing the affected components, the purpose and expected behavioral or
scientific impact, why existing configuration or task-owned extensions cannot
meet the requirement, the intended framework-copy path, and validation to run.
Obtain explicit user confirmation for that scope before implementation;
approval of a task specification alone is insufficient. Honor confirmation
already given for the same changes, and continue independent task setup while
any required confirmation is pending.

Implement approved changes primarily in a task-local workspace copy of
BioMARL outside the main BioMARL repository, for example a sibling
`framework/` beside the task capsule in its isolated workspace. Set
`FRAMEWORK_ROOT` to that copy and use it for validation and execution. Record
the source revision and task-local patch in task-owned records. A source copy
does not itself require a strict lock or private Python environment. Editing
the main BioMARL repository is an exception that requires explicit user
confirmation naming that destination and explaining why a task-local copy is
insufficient.

If the same functionality is repeatedly needed in task-local copies, record
it as a candidate for later addition to BioMARL. Nomination and integration
are separate framework-maintenance work, outside task configuration; local
approval or repeated use does not authorize copying changes back into the
main repository.

## Overview
Use this skill to convert biological intent into a baseline task package that is learnable, analyzable, and still allows emergent multi-agent strategies. Treat user-proposed rewards and mechanisms as intent signals, not hard constraints.

Default to the simplest environment that could plausibly address the user's stated intention. Add dimensions, cell types, observables, perturbations, constraints, or reward terms only when the objective or analysis results justify them.

## Biophysical Constraint Defaults (Mandatory)
- Default to no `biophysics.constraints` entry with `category: production`.
- Do not copy or inherit a production constraint from a canonical prior, existing config, task family, launch command, or plausibility report merely because it is present there.
- Add a production constraint only when the current task specification explicitly requires a physical production-rate limit, or when the user explicitly chooses it after analysis identifies a task-specific need. Record its scope, value, unit, evidence, and behavioral interpretation.
- Do not add a production constraint solely to attach molecule units, to match an earlier task, or to make a setup appear more biologically realistic. Without an explicit production constraint, use the policy/action configuration's ordinary numeric rate caps.
- Physical time and space calibration remain allowed without opting into a production constraint. It is acceptable to set `time.step_duration` / `time.step_unit` and spatial constraints such as `cell_radius` or `velocity` with physical units when they are useful for the task.
- Treat other biochemical rate constraints (`decay`, `secreted_flux`, `endocytosis`) as task-specific choices rather than defaults; do not infer them from the permission to set time or spatial units.

## Required Inputs
- `TASK_ROOT`: Teloscope task capsule path, locally
  `tasks/<task>/`, an isolated local
  `workspaces/<wave>/<task>/`, or an isolated remote
  `task/` directory. Never place it inside the BioMARL checkout.
- `FRAMEWORK_ROOT`: BioMARL source used by the task. Treat the main checkout
  as read-only during setup by default. Use a task-local workspace copy for
  approved source changes under the policy above, or when isolation from
  another Codex instance's framework edits is needed.
- `TASK_SPEC`: prompt text or path to a markdown spec file.
- Optional `REWARD_INTENT`: proposed reward structure in natural language or pseudo-form.
- Optional existing artifacts:
  - `EXISTING_CONFIG`: prior YAML under `<TASK_ROOT>/configs/` or another task capsule.
  - `EXISTING_REPORT`: prior report markdown in the task folder.
  - `CANONICAL_REFERENCE`: a published run in `tasks/<task>/runs/` or the configuration of a related task.

If `TASK_SPEC` is only a path, read it first and restate the key objective and success criteria before continuing.

## Optional strict workspace and canonical preparation

The dev baseline does not require this section. Use it only when the user
explicitly requests a private strict workspace or canonicalization. After
creating `task.yaml` and `pyproject.toml`, bind and initialize the adjacent
framework:

- Bind canonical local tasks to a persistent BioMARL checkout, never a
  temporary clean snapshot that will be removed after validation.
- Treat task copies under fetched `remote/` launch evidence as provenance, not
  local runtime owners. Initialize the enclosing canonical task capsule.
- Use `biomarl-workspace environment-build`; do not hand-run an overlay install
  or repair an enclosing catalog's uv membership. The builder installs the
  explicit framework/task pair with enclosing uv configuration and source
  interpretation disabled.

```bash
biomarl-workspace snapshot-framework \
  --task-root <TASK_ROOT> \
  --framework-root <FRAMEWORK_ROOT> \
  --version <BIOMARL_VERSION> \
  --capability <EACH_CAPABILITY_DECLARED_IN_TASK_YAML>
biomarl-workspace validate --task-root <TASK_ROOT>
biomarl-workspace init \
  --task-root <TASK_ROOT> \
  --framework-root <FRAMEWORK_ROOT> \
  --execution-location local
biomarl-workspace environment-plan \
  --task-root <TASK_ROOT> --framework-root <FRAMEWORK_ROOT>
biomarl-workspace environment-build \
  --task-root <TASK_ROOT> --framework-root <FRAMEWORK_ROOT>
biomarl-workspace environment-verify \
  --task-root <TASK_ROOT> --framework-root <FRAMEWORK_ROOT>
```

Repeat `--capability` for every declared requirement. Refresh the framework snapshot whenever the adjacent BioMARL revision or patch changes.

This produces an optional locally verified strict workspace. It is not required
for one-shot dev deployment. If the user requests HPC launch, hand the dev
variant to `experimentor`/`hpc-launcher` and use `biomarl-experiment deploy-hpc`;
never copy remote identities into local variant or capsule JSON by hand.

## Interaction Protocol (Mandatory)
1. Run at least one clarification/decision round before editing code or config files.
2. Prompt the user for decisions by knob class. Give a recommended simplest-plausible default and 1-2 alternatives when a choice materially affects task meaning.
3. Ask focused questions that reveal scientific intent and acceptable mechanisms, not implementation trivia.
4. Continue questioning until required axes are resolved or explicitly assumed.
5. Record unresolved items and chosen defaults as explicit assumptions in the final report.
6. Confirm the final problem statement and chosen knob defaults with the user before implementation.

Required decision axes:
- Biological phenomenon to study and hypothesis to test.
- Success criteria (measurable outcomes over rollout/training, not only reward magnitude).
- Acceptable mechanisms vs disallowed mechanisms.
- Required and optional agent capabilities (movement, secretion, receptor control, proliferation/death, transdifferentiation).
- Required observability channels and realism constraints (diffusion/decay, density, costs).
- Which behaviors should emerge naturally rather than be directly prescribed.
- Initial conditions and placement geometry (counts, density, spatial placement, symmetry, seeded heterogeneity).
- Constraint class. Recommend no production constraint by default; separately resolve numeric action caps, optional task-specific biochemical limits, time/space calibration, and surface mechanics.
- Perturbation class (population pulses, stochastic births/deaths, field perturbations, sensing noise, initialized/during/growth mutations).
- Reward class (existing terms, new terms, individual/global scope, optional burn-in/schedules only when justified by task intent or analysis).
- Validation budget (default: config smoke plus short 32-step training; longer runs only when explicitly requested).

When a knob is unclear, propose the simplest plausible default first and state what biological interpretation changes if the user chooses an alternative.

## Canonical Prior Selection
- Before designing from scratch, inspect the [task index](../../../../tasks/README.md), the README, `task_spec.md` and `configs/` of related tasks in `tasks/`, and the saved settings of their published runs in `tasks/<task>/runs/`. The task index names the configuration that was used in the paper.
- Choose the closest successful task family or state that no close prior exists.
- Inherit trainability-sensitive patterns from canonical artifacts when compatible with the new task:
  - reset structure
  - action authority and static actions
  - two-stream reward usage and `scope: global` terms
  - short-validation horizon/env/minibatch scale
  - perturbation timing and clamps
  - time and spatial scale conventions when compatible
  - surface mechanics when compatible
- Do not inherit `category: production` constraints from the canonical prior. Production constraints are opt-in for the current task under the mandatory defaults above.
- Explicitly justify every deviation from the chosen prior.

## Design Rules for Discovery-Oriented Rewards
- Optimize outcomes, not fixed scripts; avoid rewards that encode exact action sequences.
- Keep terms minimal: include only terms needed for task signal plus biological constraints.
- Prefer smooth objectives (`target`, `permissivity`) over brittle thresholds unless biologically required.
- Include explicit cost/constraint terms when realism matters (energy, production cost, damage penalties).
- State every proposed term with exact form, numeric weight, scope, and parameters.
- If `training.use_two_stream_rewards=true` and `training.wG>0` or an enabled `wG_schedule` reaches `>0`, ensure at least one intended team-level reward term has `scope: global`.
- Treat reward burn-in and reward schedules as optional, not defaults. Use them only when the user chooses them or the environment analysis shows they are necessary for the task.

## Spatial Defaults and Scale Rules (Mandatory for Spatial Tasks)
- If the task is spatial (movement, distance-dependent interaction, gradients, spatial patterning), default to `world.dim: 2`.
- Start from the smallest world that can still express the intended behavior under grid discretization.
- Prefer world sizes and grid sizes that are multiples of 8 for better accelerator efficiency.
- Use `24 x 24` as the default small 2D baseline unless the task clearly needs larger space.
- Keep `world.size` and `world.grid` aligned so spatial dynamics are neither over-discretized nor too coarse.
- Scale size-coupled parameters with world size:
  - `physics.vmax`: choose a per-step travel fraction that is meaningful but not teleport-like at the chosen size.
  - `contact.radius`: set relative to world extent and expected local neighborhood, not as a fixed absolute copied from larger worlds.
  - field `diffusion` and `decay`: tune jointly so signals propagate enough to coordinate without saturating the whole map too quickly.
  - `max_agents` and initial counts: set by target density so interaction rates are plausible for the biological hypothesis.
- When changing world size, always re-check learnability-sensitive ratios rather than only copying raw values:
  - motion scale (`vmax * horizon / size`)
  - interaction reach (`contact.radius / size`)
  - signaling reach vs washout (`diffusion`, `decay`, secretion intensity, rollout horizon)
  - population density (alive agents per unit area / grid occupancy)
- In the report, include a short "Scale Justification" note that explains chosen size and scaled parameters.

## Pre-Training Analysis Scripts (Mandatory)
Create task-specific analysis scripts before launching training. These scripts should characterize whether proposed environment numbers are reasonable for the stated task intent.

Default output location:
- `<TASK_ROOT>/analysis/analyze_<TASK_NAME>_environment.py`
- outputs under `<TASK_ROOT>/analysis/outputs/`

The analysis should cover every relevant knob class, including:
- initialization/count distributions and density/contact opportunity
- initial placement geometry, symmetry, and seeded heterogeneity
- motion scale, contact radius, cell radius, and overlap/packing if spatial
- diffusion/decay/signaling reach, saturation, and washout times if fields exist
- perturbation frequency/magnitude relative to rollout horizon and recovery target
- explicit biophysical constraints, if any, and numeric action caps relative to policy authority; verify that no production constraint was inherited by default
- baseline reward values for random/static/simple heuristic policies when feasible

Use the analysis outputs to choose or revise environment variables before writing the final YAML. Include the analysis command, key numerical findings, and resulting parameter choices in the report.

## Workflow
### Step 1: Normalize Inputs and Create Task Paths
- Ensure `TASK_ROOT` is a dedicated task capsule, not a folder inside BioMARL.
- Create or validate `task.yaml`, `pyproject.toml`, `data/manifest.yaml`,
  `configs/`, `analysis/`, and `tests/`. Create strict locks, notebooks,
  assessments, and launch/canonical records only when their corresponding work
  is explicitly requested.
- Never leave setuptools package discovery implicit. For a metadata-only task
  with no provider or packaged Hydra choice, declare `[tool.setuptools]`
  `packages = []` and an explicit setuptools build backend. For a source-backed
  task, use explicit `packages.find` metadata rooted at `src`. Workspace
  initialization normalizes an unambiguously empty new task as a safety net,
  but authored metadata should already state the intended layout.
- Keep immutable execution inputs in `data/manifest.yaml`; put notebooks,
  assessments, launch records, archives, and other mutable/retained evidence in
  `data/evidence.yaml` so normal workflow writes do not invalidate launch state.
- For a new task, use a lightweight migrated capsule as the config-only model or `cell_competition` as the independently installable provider/config model. There is no `new-task` scaffolder yet, so copy only the structural shell, not another task's identity/history.
- Resolve input artifacts:
  - `TASK_SPEC_PATH` when provided.
  - `EXISTING_CONFIG_PATH` when provided.
  - `EXISTING_REPORT_PATH` when provided.
  - closest canonical config/artifact when applicable.
- Set output paths:
  - `<TASK_ROOT>/configs/<TASK_NAME>_basic_environment.yaml`
  - `<TASK_ROOT>/analysis/analyze_<TASK_NAME>_environment.py`
  - `<TASK_ROOT>/analysis/outputs/`
  - `<TASK_ROOT>/assessments/task_config_report.md`

### Step 2: Select the Simplest Plausible Environment
- Start from the closest canonical prior or the smallest fresh config that can express the task.
- Create a mechanics decision table covering:
  - `world`: dim, size, grid, boundary, symmetry, fields
  - `types`: counts, placement, trainability, actions, observables, static actions
  - `biophysics`: constraints, surface mechanics, cell radius, exclusion/adhesion/repulsion
  - `perturbations`: stochastic processes, mutations, pulses, field perturbations
  - `training`: smoke/short validation settings
- Remove any mechanism not needed for the first plausible baseline.
- Document why the remaining mechanisms are necessary.

### Step 3: Write and Run Environment Analyses
- Implement `analyze_<TASK_NAME>_environment.py`.
- Run the script locally with project tooling.
- Use the results to set or revise:
  - initial counts and placement
  - world size/grid/contact radius/cell radius
  - diffusion/decay and numeric release/production/endocytosis action scales
  - perturbation intervals and magnitudes
  - short-validation horizon
- If the analysis shows the simplest environment cannot plausibly express the task, make the smallest justified complexity increase and rerun the relevant analysis.

### Step 4: Propose Reward Plan and Training Package
- Propose a concrete reward table with:
  - term name
  - scope (`individual` or `global`)
  - parameters
  - weight
  - rationale linked to biological hypothesis
- Propose a concrete short-validation training package:
  - config validation/smoke command
  - optional short training `run.steps=32`, only when requested
  - small but meaningful `training.horizon`, `compute.num_envs`, seed count, and checkpoint/logging settings
  - explicit `use_two_stream_rewards` and `wG` choices
- Draft the baseline environment config that includes only what is necessary to make the task learnable:
  - `world`, required `fields`, boundary/grid setup
  - one or more `types` with only required observables/actions
  - no `biophysics.constraints` production entry by default; retain time/spatial unit calibration when useful
  - other `biophysics.constraints` and surface mechanics only when needed for the current task
  - `perturbations` only when they are part of the task or robustness objective
  - `rewards` terms and weights
  - optional `exogenous` only when essential to the hypothesis
- For spatial tasks, apply the mandatory spatial defaults:
  - default `world.dim: 2`
  - start from the smallest meaningful world, using multiples of 8 when compatible
  - scale `vmax`, `contact.radius`, field dynamics, and agent counts to preserve meaningful relative dynamics
- Explicitly identify any term that is not currently available in the reward registry.

### Step 5: Implement Missing Reward Terms (Only If Needed)
When a new term is required:
1. Implement task-specific reward code under `<TASK_ROOT>/src/<task_package>/`, returning immutable `RewardProvider` and `RewardDefinition` values.
2. Register a globally namespaced provider through the `biomarl.reward_providers` entry-point group in the task's `pyproject.toml`.
3. Give every reward kind a task namespace and semantic version. Put provider-owned parameters in `params` and validate them before JIT tracing.
4. Add task tests under `<TASK_ROOT>/tests/`, including JIT execution and source/packaged-config equivalence when packaged Hydra choices exist.
5. If the reward only consumes an existing public signal, do not modify BioMARL.
6. If the task appears to need a new observation, reward signal, action,
   transition, biophysics feature, or generic analysis contract, first apply
   the BioMARL source-change policy above. Only after necessity is established
   and the user confirms the proposed changes, implement the minimal addition
   in the task-local `FRAMEWORK_ROOT` and declare the required capability in
   `task.yaml`. Refresh `framework.lock.json` only for a separately requested
   strict workspace or canonical target. Do not monkeypatch or vendor framework
   internals into the task package.

Run relevant tests:
```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python -m pytest <TASK_ROOT>/tests
```

### Step 6: Write the Basic Config YAML
- Save the baseline config to `<TASK_ROOT>/configs/<TASK_NAME>_basic_environment.yaml`.
- Keep the config minimal and biologically meaningful.
- Avoid over-constraining mechanisms; preserve room for multiple viable coordination strategies.
- If an existing config is supplied, either update it directly or create a versioned variant and explain why.
- Use `experiment_file=configs/<name>.yaml` while the config is evolving. When it becomes a stable installed choice, copy it into the task package's Hydra config tree, list the namespaced choice in `task.yaml`, and test semantic equivalence.
- Publish the task config tree with a `hydra_plugins` search-path plugin. Keep `hydra_plugins` as a namespace package—do not add `hydra_plugins/__init__.py`, which can shadow other installed Hydra plugins.
- Use the packaged choice for HPC requests and express disposable variants as overrides. This gives local preparation and remote execution the same canonical config URI/digest.

### Step 7: Validate Mechanically; Train Only When Requested
- Validate `task.yaml`, resolved configuration, declared inputs, provider
  imports, and execution interfaces against the current requested source. A
  dev task does not require `framework.lock.json` or a private environment.
- Run with the selected `FRAMEWORK_ROOT`, including the task-local copy when
  it contains approved changes; verify imports resolve to that source. Run
  relevant framework tests for any source changes as well as task tests. Use
  `.biomarl-workspace/.venv/bin/biomarl-train` only when a private workspace was
  separately requested and already built.
- Validate the composed config before training, using existing project validation scripts when available.
- Run an initial smoke test to catch schema/runtime/action-head failures.
- Run a short training validation only when the user explicitly requests it:
  - target `run.steps=32`
  - one seed unless seed sensitivity is central to the task
  - reduced env count/horizon only when it still exercises the intended mechanics
- Check for any reward improvement, nonzero relevant term signal, PPO warnings, NaNs, action-head inactivity, and obvious degenerate behavior.
- Use task-specific analysis scripts or lightweight rollout diagnostics to interpret the short run.
- Do not launch long runs as part of this skill unless the user explicitly requests them.

### Step 8: Run Focused Critique
Only when the user explicitly requests evaluation, run one `task-evaluator`
critique or a structured fallback self-critique after analysis and any
requested short validation.

Focus on:
- reward failure modes
- learnability blockers
- whether selected knobs match the stated biological intent
- whether the short validation gives enough evidence to proceed

Within that requested evaluation, run additional critique loops only when a
concrete blocker remains and another loop is likely to change the config.

### Step 9: Produce the Task Config Report
When the user requests a durable design/evaluation report, write
`<TASK_ROOT>/assessments/task_config_report.md` with these sections:
- `# Task Configuration Report`
- `## Final Task Statement`
- `## Clarifications and Assumptions`
- `## Canonical Prior and Deviations`
- `## User Knob Decisions`
- `## Environment Analysis`
- `## Reward Design Decisions`
- `## New Reward Terms Implemented` (or `None`)
- `## Validation Results`
- `## Critique`
- `## Final Configuration Summary`
- `## Scale Justification`
- `## Remaining Risks`

Do not include a recommendations-for-variants section by default. Mention deferred knobs only as risks or unresolved decisions unless the user asks for variants.

Refresh `data/manifest.yaml` only after changing an immutable input it records.
Update `data/evidence.yaml` only for explicitly requested assessments or launch
evidence without changing the scientific input fingerprint. Record large
immutable inputs as external content-addressed assets and leave new bulk run
outputs under ignored `runs/`.

In the final response to the user, provide a Markdown link to the created config YAML file.

## Completion Checklist
- Clarification loop completed with user confirmation (or explicit assumptions documented).
- Closest canonical prior inspected or explicitly ruled out.
- Simplest plausible environment selected and justified.
- User-facing knob decisions documented.
- Final YAML contains no inherited or inferred `category: production` constraint; any production constraint is explicitly requested or user-selected and justified in the report.
- Analysis script exists and has been run.
- Analysis outputs informed relevant scale/initialization/perturbation/signaling choices.
- YAML exists at `<TASK_ROOT>/configs/<TASK_NAME>_basic_environment.yaml`.
- Missing reward terms implemented and tested when needed.
- Any BioMARL source changes were established as essential, explicitly
  confirmed with their purpose and necessity, and implemented and tested in
  the task-local framework copy by default. Main-repository edits require
  separate destination-specific confirmation; reuse candidates remain deferred
  framework-maintenance work.
- Config validation and smoke run completed.
- Short training validation completed only when explicitly requested.
- Scientific critique/evaluation completed only when explicitly requested.
- A report exists at `<TASK_ROOT>/assessments/task_config_report.md` only when
  the user requested one.
- Task manifest, declared inputs, provider imports, and resolved config validate
  mechanically. Strict lock/private-environment evidence is required only for
  a separately requested canonical target.
- If a strict workspace was explicitly requested, its descriptor names a
  persistent framework root and `environment-verify` reports `verified: true`.
- HPC deployment uses a separate one-shot deployment record attached to the dev
  variant; it does not create an HPC-bound scientific variant.
- Final user response links directly to the created config YAML.
- Final config preserves discovery-oriented biological learning rather than scripted solutions.
