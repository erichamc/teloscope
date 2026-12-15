# Development diagnostics for mechanism discovery

The [mechanism-explainer skill](skills/mechanism-explainer/SKILL.md) contains the
complete current scientific workflow. Use trajectories and physical interventions
to distinguish explanations of collective behavior. The legacy controller sections
below describe historical software, not the current discovery process. Fresh blinded
workers should receive the skill and native scientific source without those legacy
examples or response-comparison tools.

## Read interactions through time

Retrieve compact time-ordered records of focal cells and their interacting neighbors.
Sample formation, maintenance, transitions, recovery and naturally occurring failures
across independent episodes. Include enough history to see memory, preserve cell/life
identities, and record how snippets were selected. Use the full environment even
when reading only a neighborhood. Show sensed conditions, actions, realized material
fluxes/displacements, stores, geometry and the subsequent changes in neighboring
cells. Bring the records into context and explain what they suggest; tables alone
are not interpretation.

Distinguish before-action from after-update values, commands from realized effects,
and analysis-only state from signals available to a local controller. Verify units,
coordinates, identity replacement and update timing. Preserve absolute times as
well as any event alignment; alignment can hide delays or loss of coordination.
Stores, fields, resources and geometry can carry memory. Ask what changed first,
what persisted, what one cell changed for its neighbors, and what closes or reverses
the feedback. Ordering suggests hypotheses; it does not establish causation.

## Compare explanations and derive consequences

Keep a few structurally different explanations live. For each, state the interaction
principle, proposed memory and collective consequence, supporting trajectory evidence,
and a possible falsifier. Choose new snippets or physical interventions because the
models predict different outcomes. Vary meaningful physical quantities, perturb
neighbor composition or arrangement, reset a proposed memory, or challenge recovery
when warranted by the question. These are examples, not a required menu.

Verify actual consequences: material removed under capped uptake may differ from
an uptake coefficient; secretion depends on stores; a changed state may require
rebuilding observation caches. Record randomness coupling; identical top-level seeds
need not generate identical events. Treat episodes as independent units, not every
cell/time point. Distinguish individual activity from collective coordination.

Use the same small set of state variables, interactions and parameter meanings to
explain formation, maintenance and disruption. Derive the collective model from
local rules and native physics, with stated averaging/closure assumptions. Verify
a consequential stability, transition, timing, recovery or failure prediction without
fitting it to its test outcome. Correct isolated balances alone do not explain
collective organization. If a model needs unrelated patches, revisit the explanation
or its state variables before increasing complexity.

## Claim-based evidence and confirmation

Discovery may revise hypotheses and provisional scope while preserving observations.
Before fresh confirmation, freeze the selected controller, explanation and a concise
final evaluation contract. Each test must target an essential claim and use justified
precision. Do not choose tolerances to fit an observed candidate error. Preserve
historical results under their original claims; a different model does not inherit
all earlier tests. Essential behavioral contradictions remain substantive evidence.

On failure, identify the challenged claim, check execution, and choose evidence that
separates false assumptions from uncertainty or an incidental difference. Revisit
competing explanations rather than clear a backlog of numerical residuals. Preserve
frozen outcomes, document revisions and use fresh confirmation after feedback.

## Legacy controller protocol

The existing loop optionally accepts `diagnostic_probes` and `diagnostic_budget`.
An empty catalog means the evaluator exposes no diagnostics; the ordinary loop
still runs. Before each explain stage, the grader receives `diagnostic_plan`:
context, previous candidates/feedback, completed diagnostic evidence, registered
development tests, catalog, and the remaining separate request budget. It returns
`queries` plus a rationale, or an empty list when no query is useful.

Each query names a catalog probe, available candidate IDs (empty for reference-only
queries), an estimand, a hypothesis, alternatives, expected discrimination, and
all scored-format `tests` describing physical conditions and controls. Tests are
condition descriptors here, not score-bearing experiments. Their parameters
contain every environmental/sensor/action manipulation. Query `parameters_json`
contains only bounded collection settings, such as record count or selected
heads; do not hide additional experimental conditions there.

The evaluator receives `diagnose`, never an agent backend. It validates actual
physical semantics, parameter ranges, information access, and development-domain
eligibility before execution. Controller checks reject reserved final families,
matching conditions, and identical final parameter objects even under a different
probe. These checks cannot recognize every semantic alias; the evaluator must
enforce a development allowlist independent of agent-supplied names.

Return the strict `diagnose` schema: query/reference identity, measured or
unsupported status, bounded records, support assessment, independent-unit count,
execution checks, randomness coupling, and limitations. Each record has `kind`,
an object encoded in `data_json`, and state/data `provenance`. Supported record
kinds include action labels, channel errors, first divergence, intervention
responses, and support diagnostics. Put multiple related arrays in one record
only within the response byte budget. `unsupported` returns no records and an
explicit reason; do not invent evidence for an unavailable capability.

Evidence goes to the explainer before revision and to the grader before ordinary
assessment. Diagnostic observations do not supply grade-evidence IDs. Promote
useful findings to normal registered tests for comparable scored measurement,
retaining earlier failures. Diagnosed families and identical parameter objects
lose fresh development prediction credit, even when relabeled. Final challenges
remain frozen until selection; no adaptive diagnostics run after selection.

The separate budget defaults to 3 requests per round, 12 requests total, 4
planning calls, 4 conditions/request, 256 records/request, and 262144 response
bytes. Each request may inspect at most the supplied two candidates and bounded
conditions; the evaluator must separately enforce rollout, sample, and runtime
limits. Failed attempts consume diagnostic budget. File requests waiting for a
response consume none. Resume reuses sealed stages. Exhaustion does not spend
ordinary grading calls, retained-suite measurements, or the final reserve.

These are execution limits for one controller run, not scientific stopping
criteria. A role returns its bounded response; the enclosing interactive
investigation continues useful authorized work when the central question remains
unresolved. Do not bypass frozen budgets, mutate sealed records, or reuse final
outcomes in same-run discovery. Use an appropriately configured new run when
needed, with exposed conditions marked as development evidence and a fresh final
reserve. If further work is blocked by actual access/resources, report that
constraint and scientific incompleteness; do not present budget exhaustion as
mechanistic validation or invent a user-imposed limit.

## Evaluator setup example

Add a catalog entry alongside ordinary `probes`, with the same single controller:

```json
{
  "diagnostic_probes": {
    "same_state_labels": {
      "description": "Query reference actions on bounded development trajectories, with episode/time/cell provenance; enforce development conditions before rollout.",
      "allowed_probes": ["action", "rollout"],
      "estimands": ["abstraction_sufficiency"],
      "parameters_schema": {
        "type": "object",
        "properties": {"records": {"type": "integer", "minimum": 1, "maximum": 128}},
        "required": ["records"],
        "additionalProperties": false
      }
    }
  },
  "diagnostic_budget": {"requests_per_round": 3, "requests": 12}
}
```

The command evaluator must implement `diagnose` before registering this entry.
Use `python -m biomarl.analysis.mechanism schema diagnostic_plan` and
`schema diagnose` for exact output schemas. Existing evaluators require no new
output fields for ordinary measurements. `diagnostics.py` provides numerical
`action_errors`, `first_divergence`, `matched_donors`, and
`replace_sensor_group` helpers; physical interventions and policy queries remain
task-owned. `diagnostic_example.py` is an executable offline capability example.

## Consequential fidelity and scoring

Define action relevance before assessment using physical implementation or
existing intervention evidence. An ordinary probe can declare
`fidelity_role: consequential` with `consequence_basis`; a
`functional_only` probe cannot be used as a fidelity gate. Expose irrelevant
action residuals through diagnostics instead. Legacy probes without this metadata
retain their existing scoring behavior. All channels remain visible in diagnostic
reports, including nuisance channels. Do not remove a failing gate retrospectively.

The retained suite has one authoritative `max_tests` from `Budget.tests_per_suite`
and remaining evaluation resources. Do not embed a conflicting suite cap in a
probe description. Diagnostic capacity is separate. Use measured error vectors
to direct revisions even when several candidates share a zero ordinal grade;
selection still follows the frozen scoring rule. Numerical tests verify protocol
and arithmetic, not biological truth or calibration of scientific judgments.
