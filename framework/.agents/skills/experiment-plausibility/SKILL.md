---
name: experiment-plausibility
description: Perform an explicit scientific or biological plausibility review of a BioMARL task or variant. Use only when the user directly requests plausibility review, scientific sanity checking, or equivalent evaluation; never infer it from an ordinary semantic variant change or launch request.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Experiment Plausibility

## Explicit-only boundary (highest-priority contract)

Run this skill only when the user explicitly requests a plausibility or
scientific sanity review. Do not invoke it merely because a variant changes
biology, rewards, dynamics, observations, actions, authority, or training. Do
not create a skipped-review ledger entry for ordinary dev work. Dev and
canonical variants may remain `scientific_review: not_requested` and still be
prepared, launched, or canonicalized. Review output is an orthogonal link and
never changes workflow level.

## Overview
When explicitly requested, use this skill as a plausibility analysis for variants whose normalized
diff can change scientific or biological plausibility. Resolve the actual
runner config first, then combine deterministic summaries from the helper
script with biological/reward/training judgment.

## Invocation Boundary

The invocation boundary is the user's request, not the shape or perceived risk
of a diff. Once explicitly invoked, review the exact resolved inputs supplied
by the user. An ordinary dev or canonical operation that does not request
review records `scientific_review.status: not_requested`; it does not create a
skip verdict, review report, or notebook entry.

## Inputs
Accept one or more of:
- `TASK_ROOT`: task capsule containing `task.yaml`, `framework.lock.json`, configs, provider code, and data manifest.
- `FRAMEWORK_ROOT`: adjacent BioMARL checkout bound by the task lock.
- `TASK_SPEC`: intended biological objective, expected coordination mechanism, and success criteria.
- `HYDRA_OVERRIDES`: a concrete runner config such as `experiment=<name>` plus overrides.
- `RUNNER_COMMAND_FILE`: preferably a task-owned launch request under `<TASK_ROOT>/launches/`; retained history commands require fresh validation.
- `CONFIG_ID`: stable label for notebook rows and reports.
- `VARIANT_ID` or `VARIANT_RECORD`: preferred warm-path input under
  `<TASK_ROOT>/variants/<variant-id>/variant.json`.
- `EXPERIMENT_NOTEBOOK`: optional dated notebook path to check whether this resolved config fingerprint was already reviewed.

If multiple variants are provided, review each variant independently and then summarize cross-variant risks.

## Workflow

1. Normalize the input to a resolved config.
- When a variant record exists, review its fully materialized `resolved_config`,
  normalized diff, fingerprints, and readiness report. Do not reconstruct its
  ancestry or rerun unchanged task-authoring steps.
- Prefer `experiment_file=configs/<variant>.yaml`, a packaged namespaced choice, or a task-owned launch request over informal descriptions.
- Run from `TASK_ROOT` through its private environment so installed task providers and Hydra choices resolve exactly as they will on the worker.
- Run `.agents/skills/experiment-plausibility/scripts/variant_plausibility_report.py` to validate and summarize the resolved config.
- If a notebook path is provided and the fingerprint already appears in its plausibility ledger, report that the variant is already reviewed unless task intent has changed.

2. Read the relevant references.
- Always use `references/plausibility_checks.md`.
- Always use `references/training_guidelines.md` when assessing training or policy settings.

3. Assess environment and biophysics.
- Compare required biological communication/interaction mechanisms from `TASK_SPEC` against configured actions, observables, field reach, movement/contact geometry, perturbations, static actions, and resolved biophysical caps.
- Treat missing action authority, unreachable signaling, or constraints that make the intended mechanism effectively unavailable as blockers or user-accepted risks.

4. Assess rewards.
- List the actual optimized rewards, scopes, weights, schedules, burn-in, affected types, and active `wG` objective mixing.
- Analyze each reward term's spatial and agent-count scale dependence. Compare fixed targets, permissivities/tolerances, radii/windows, boundary distances, density normalizations, pair/contact counts, and weights against world size, grid spacing, initial/max agent counts, and any changed environment scale.
- Explicitly invent a plausible reward-hack policy and decide whether it satisfies the biological intent.
- Flag reward sets that make extinction, saturation, boundary hugging, inert action heads, or bad local minima attractive.

5. Assess training and policy settings.
- Use `references/training_guidelines.md` as the baseline.
- Flag deviations from canonical settings, especially explicit `policy.params.receptor_gate=true`, underpowered `run.steps`, horizon shorter than task timescale, excessive minibatch fragmentation, unusual LR/entropy schedules, inactive global rewards, and unintended `wG` settings.

6. Record notebook validation.
- When an experiment notebook is active, add or update a row in `Plausibility Validation Ledger`.
- Include config ID/set, fingerprint, date, verdict, blockers, warnings, accepted user exceptions, and training/policy deviations.
- Re-run this skill only when task intent, resolved config, rewards, training, policy, or launch overrides change.

7. Validate workspace provenance.
- Confirm `task.yaml` identity/namespaces, `framework.lock.json` capability coverage, and installed task/provider versions.
- Resolve `data/manifest.yaml`; a missing tracked asset or stale digest is `blocked_until_revised`.
- Confirm `biomarl-experiment verify --variant <ID>` reports `ready`; regime
  membership alone never permits reuse or bypasses review.
- Confirm every launch path is task-owned and the command will execute the private environment's `biomarl-train`, not a shared checkout runner.
- If BioMARL is dirty or task-patched, confirm the lock records that exact identity and export can retain the patch separately.

## Helper Script

Use:

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python <FRAMEWORK_ROOT>/.agents/skills/experiment-plausibility/scripts/variant_plausibility_report.py \
  --config-id <CONFIG_ID> \
  --task-spec-file <TASK_SPEC_FILE> \
  --variant-record <TASK_ROOT>/variants/<CONFIG_ID>/variant.json
```

When no immutable variant exists yet, compose from explicit Hydra overrides:

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python <FRAMEWORK_ROOT>/.agents/skills/experiment-plausibility/scripts/variant_plausibility_report.py \
  --config-id <CONFIG_ID> \
  --task-spec-file <TASK_SPEC_FILE> \
  --config-dir <FRAMEWORK_ROOT>/configs \
  experiment=<EXPERIMENT_NAME> <HYDRA_OVERRIDES>
```

Command-file parsing is a legacy fallback for commands that fully encode the
scientific configuration. Do not use a launch request that runs a materialized
resolved config: resource-only command overrides cannot reconstruct that config.

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python <FRAMEWORK_ROOT>/.agents/skills/experiment-plausibility/scripts/variant_plausibility_report.py \
  --config-id <CONFIG_ID> \
  --task-spec-file <TASK_SPEC_FILE> \
  --config-dir <FRAMEWORK_ROOT>/configs \
  --runner-command-file <COMMAND_FILE>
```

Useful options:
- `--json-output <path>` writes the machine-readable report.
- `--markdown-output <path>` writes the human report.
- `--format json` prints JSON to stdout instead of Markdown.
- `--experiment-notebook <path>` checks existing ledger status.

Run these commands with cwd set to `TASK_ROOT`. Write JSON/Markdown reports under
`<TASK_ROOT>/assessments/`; assessments are evidence and must not be added to the
scientific input manifest.
When using `experiment_file=` with `--config-dir <FRAMEWORK_ROOT>/configs`, pass the task YAML as an absolute path; use relative `configs/...` only with the actual runner whose cwd is `TASK_ROOT`.

## Verdicts

- `plausible`: no material warnings after review.
- `plausible_with_warnings`: launch can proceed if warnings are documented.
- `needs_user_risk_acceptance`: a critical risk may be scientifically intentional, but the user must explicitly accept it.
- `blocked_until_revised`: the config is very likely impossible, inert, invalid for the stated intent, or optimizes the wrong objective.

## Required Output

Return a report with these sections:
- `Verdict`
- `Resolved Config Evidence`
- `Environment And Biophysics Plausibility`
- `Reward Assessment, Scale Sensitivity, And Reward-Hack Attempt`
- `Training And Policy Assessment`
- `Notebook Ledger Status`
- `Workspace And Provenance Status`
- `Required Changes Before Launch`
- `Warnings To Record`

If the helper script reports issue candidates, do not copy them blindly. Interpret each candidate against the biological task intent and the resolved config.
