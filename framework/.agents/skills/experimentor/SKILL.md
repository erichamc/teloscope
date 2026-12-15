---
name: experimentor
description: Create, validate, launch, and track ordinary BioMARL variants in the default dev workflow. Use for parent-derived variants and experiment waves; notebooks, scientific review, assessment, promotion, and canonicalization occur only when explicitly requested.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Experimentor

## Compute handoff

Carry forward the machine and resource choices from the tour. For an initial
local run, dedicated GPU or simple Slurm test, see `docs/compute.md` from the
Teloscope root. For batch variants, read the launcher's
[site setup](../hpc-launcher/references/site_setup.md) before translating
the selected profile into explicit resource flags. Confirm logging and
compute settings in the resolved runner. A bare environment YAML lacks a full
runner, and an archived parent can enable external logging. Stop after planning
when the person requested setup. Use the generated deployment's own registry
and finalize command for an authorized launch.

## Two-level policy

Default to `dev`. Apply the requested variant delta directly, resolve the exact
config, and run only mechanical checks needed for execution. Dev records must
say `workflow_level: dev`, `rerun_guarantee: none`, and normally
`scientific_review.status: not_requested`.

An ordinary variant request must not invoke `task-config`,
`experiment-plausibility`, `task-evaluator`, or `biomarl-run-assessor`; scaffold
a notebook; refresh locks; build a local private environment; assess completed
runs; promote; or canonicalize. Use those phases only when the user explicitly
requests the corresponding result. Use `task-config` only for a new baseline or
major redesign. Canonicalization attaches to the same dev variant and is
accelerator-agnostic; actual hardware belongs in deployment/run metadata.

## Core contract

When the user requests a notebook, keep two complementary records:

- `history/experiment_notebook.md`: task-level index and program synthesis.
- `history/<date>[suffix]_experiment_notebook.md`: the wave's hypotheses,
  decisions, interpretation, failures, and next steps.

Treat machine records as authoritative for operational details:

- `variants/<id>/variant.json`: parent, requested delta, resolved config, and
  fingerprints.
- `variants/<id>/readiness.json`: normalized diff, preflight, and launch command.
- `variants/<id>/run_registry.json` and `events.jsonl`: run lifecycle.
- linked assessment reports: detailed outcome evidence.

Keep local task roots outside the BioMARL checkout. Use the adjacent
`tasks/<task>/` tree for a canonical task, or
`workspaces/<wave>/<task>/` for an intentionally isolated
copy. Never create a task or wave root under `biomarl/experiments/`.

Treat task copies nested under fetched `remote/` launch evidence as provenance
only, not as local workspace roots. Ordinary dev preparation does not initialize
or verify a private environment. Build one only for a separately requested
strict local runtime, canonicalization, or artifact replay that requires it.
Do not repair parent catalog uv membership to make an overlay install work; the
workspace builder must ignore enclosing uv configuration and source annotations
while installing its explicit framework/task pair.

If a notebook was requested, synchronize links and lifecycle state into it. Do
not manually copy resolved configs, fingerprints, run IDs, logs, or artifact
paths into narrative sections.

For an established launch-ready task, prepare a disposable variant without
editing task source, named configs, shared capsule tests, `task.yaml`,
`framework.lock.json`, or `data/manifest.yaml`. Promote a successful variant to
those durable surfaces only when it should become a reusable named task config.
Do not create a separate persistent implementation plan for routine variant
preparation. A dated experiment notebook is resumable scientific context only
when the user requested one.

## Roles and delegation

Keep variant preparation, notebook synthesis, and scientific decisions in the
parent thread. Avoid separate agents for routine single-variant preparation.

Use dependent skills only for explicitly requested phases:

1. `experiment-plausibility` for an explicit plausibility request.
2. `hpc-launcher` for submission. Run one simple launch directly; delegate
   operationally independent concurrent work only when it materially helps.
   Submit multiple ready variants from one task as one launcher batch rather
   than delegating or repeating the transport cycle per variant.
3. `hpc-poller` for once-per-minute monitoring. Prefer one poller sub-agent for a
   long-running launch so the parent remains responsive.
4. `biomarl-run-assessor` for an explicit assessment request.

If a dependent skill is unavailable, preserve its machine outputs with direct
commands. Record intervention or escalation only when it actually occurs.

## Workflow

### 1. Start the notebook wave

Only when the user explicitly requests an experiment notebook, scaffold the
notebook pair:

```bash
python3 .agents/skills/experimentor/scripts/scaffold_experiment_notebook.py \
  --task-root <TASK_ROOT> \
  --title "<TITLE>" \
  --task-spec "<TASK_SPEC>" \
  --session-summary "<WAVE_FOCUS>"
```

Fill the task question, success criteria, constraints, and non-goals. Keep the
initial entry concise; expand observations and synthesis as evidence appears.

### 2. Prepare the immutable variant immediately

Resolve one exact artifact, variant, or config parent. Prefer a task-owned
regime/alias when it unambiguously pins the intended parent.

Use scalar overrides for simple fields:

```bash
biomarl-experiment --task-root <TASK_ROOT> continue \
  --framework-root <FRAMEWORK_ROOT> \
  --parent <PARENT> \
  --override <KEY=VALUE> \
  --resource <KEY=VALUE> \
  --label <SHORT_LABEL>
```

Add `--notebook`, `--hypothesis`, and `--scientific-delta` only when the user
requested a notebook-backed experiment record.

Use `--delta-file <PATH>` for ordered structural changes. Delta schema 1
supports `set`, `append_unique`, `remove`, and `delete`:

```yaml
schema_version: 1
operations:
  - op: set
    path: training.gamma
    value: 0.99
  - op: append_unique
    path: experiment.types.A.observables.features
    value: [field:signal:mean, grad:signal:x]
```

Explicit `--override` values apply after the delta file. Preparation returns
`ready` for a mechanically valid dev variant without a pre-bound launch request.
It may return `preflight_failed` or `preflight_blocked` when execution would
fail; missing private workspace or environment state is not a dev preparation
blocker.

Review `readiness.json`, especially the exact parent, normalized diff,
preflight, fingerprints, and launch command. Do not re-author the resolved
runner as a named YAML before launch. Treat the generic preflight plus existing
capsule/framework tests as sufficient mechanical validation unless the delta
exposes a reusable defect or unsupported invariant; do not add a one-off test
whose only purpose is to restate one disposable variant.

Treat variant, capsule, and readiness JSON as immutable machine records.
`deploy-hpc` writes a separate deployment request and leaves the scientific
variant unchanged.

### 3. Apply scientific plausibility only when explicitly requested

Within an explicitly requested review, mark `plausibility: skipped_small_diff`
when an established parent passes
validation and the normalized delta is limited to seed, resource placement,
ordinary optimizer/temporal-credit settings, run budget, logging, or checkpoint
cadence.

Do not infer review from the diff. Run `experiment-plausibility` only when the
user explicitly requests it, including when the delta changes biology, rewards,
reward-stream mixing, environment dynamics, geometry/counts, observations,
actions, policy authority/architecture, task assets, provider/framework code,
or task intent. Reuse a matching scientific fingerprint when available.

Record only the verdict, material risks or accepted exceptions, and report link
in the notebook. Keep detailed fingerprints, warnings, and blockers in the
authoritative report/variant records.

### 4. Launch through the explicit boundary

For one HPC-targeted scientific variant, enter the launcher state machine:

```bash
biomarl-experiment --task-root <TASK_ROOT> deploy-hpc \
  --variant <VARIANT_ID> \
  --framework-root <FRAMEWORK_ROOT> \
  --local-config <LOCAL_CONFIG_PATH>
```

For authorized submissions execute the four emitted operations, then finalize the reported
deployment ID for the unchanged source variant. Never use the disabled
`--execute` compatibility flag.

For multiple ready variants in the same task/workspace:

```bash
biomarl-experiment --task-root <TASK_ROOT> launch-batch \
  --variant <VARIANT_A> \
  --variant <VARIANT_B> \
  --batch-id <BATCH_ID>
```

Use the shared task-owned batch registry for polling; variant lifecycle lookup
filters that registry by variant ID. For waves spanning several tasks, use one
multi-task `launch-wave` payload so the wave has exactly four visible transport
operations and one authoritative registry. After executing the emitted literal
commands, finalize the wave.

### 5. Poll until terminal

Use `run_registry.json` as the machine source of truth. Poll all expected run
indices every 60 seconds until `completed`, `failed`, or `missing`, with the
bounded timeout defined for the wave. Scan fatal launcher/worker evidence before
assuming a stalled job is active. Fetch the terminal evidence bundle once.

After a terminal transition, refresh the notebook table only when a notebook
was explicitly requested:

```bash
biomarl-experiment --task-root <TASK_ROOT> notebook-sync \
  --notebook history/<DATED_NOTEBOOK>.md
```

### 6. Assess and decide only when explicitly requested

When explicitly requested, assess each completed artifact against the recorded
success criteria. Verify
executed task/config/provider/framework/environment compatibility, not merely
scheduler success. Link the durable report:

```bash
biomarl-experiment --task-root <TASK_ROOT> link-assessment \
  --variant <VARIANT_ID> --assessment <TASK_OWNED_REPORT>
```

In the notebook, summarize evidence relevant to the hypothesis, give a verdict
(`successful`, `not successful`, or `inconclusive`), and record the decision:
`continue`, `revise`, `replicate`, `promote`, or `stop`.

### 7. Promote only when warranted

Promote a variant when it is scientifically meaningful and should become a
stable reusable task choice. Only then:

- create/update the named source and packaged task config;
- add durable capsule tests for the reusable behavior;
- update `task.yaml`, framework capabilities/lock, or task source when needed;
- refresh immutable input manifests and verify source/packaged equivalence.

Variant, notebook, launch, registry, event, and assessment evidence must not
invalidate immutable task inputs merely because a new run was recorded.

## Experiment defaults

- Use the simplest relevant variant first.
- Use `run.steps=512` for comparable screening unless the user requests or the
  parent-matched experiment requires another fixed budget.
- Keep focused sweeps tied to explicit hypotheses.
- Validate command/config/logging correctness directly instead of launching a
  speculative training run.
- Treat one discovery seed as non-causal unless the task specification says
  otherwise.

## Notebook responsibilities (only when requested)

Maintain the dated notebook as the human scientific record:

- task elaborations and hypothesis changes;
- scientific review verdicts and material exceptions;
- failures and what changed next;
- observations and interpretations;
- cross-variant synthesis and next-run priorities;
- real technical gotchas and actual intervention/escalation events.

Keep the generated variant table between its markers machine-owned. Refresh it
instead of editing it manually. Keep the index notebook high-level and update
program-level findings after each wave.

## Completion

Before closing a wave, confirm that every launched variant is terminal or
explicitly timed out and failures have explanations. Assessment, notebook
refresh, and synthesis are completion requirements only when the user
explicitly requested those outputs.
