# Development diagnostics for mechanism extraction

Use this guide when configuring an evaluator or planning diagnostic queries.
The controller snapshots it for both roles. Diagnostics support discovery;
they do not award score, change tolerances, or replace retained failures.

## Scientific question before intervention

Distinguish three claims:

- Frozen-policy dependence: this specific policy responds to this intervention.
- Abstraction sufficiency: the proposed retained variables preserve consequential
  behavior over a stated domain while the discarded distinctions vary.
- Task necessity: no suitable task solution can dispense with this information.
  Ablating a frozen policy cannot establish that universal claim. An alternative
  successful policy can refute necessity without explaining the original policy.

A zero clamp establishes the effect of zero clamping. A mean clamp removes
variation but need not preserve joint support; a signed-gradient mean can itself
be zero. Neither automatically identifies normal-operation signal importance.
Separate concentration from gradient interventions where that distinction matters.
Record whether the intervention changes policy inputs, physical fields, action
rates, actual fluxes, intracellular stores, or some combination.

For omission claims, consider a bounded comparison of zero, explicit development
mean, matched donor replacement, and graded physical perturbation. Choose these
when they discriminate the actual hypotheses, not as a mandatory checklist.
Declare the joint sensor block and the matching variables. Draw complete donor
blocks or trajectories when spatial/temporal dependence matters. Report overlap,
donor distance, unsupported recipients, and remaining support limitations.
Conditioning on a redundant proxy can hide dependence; limited overlap means
the contribution may be unidentified. Interpolation is not guaranteed to stay
on the data manifold. No intervention helper certifies causal identification.

## Diagnose before expanding the candidate

Inspect how the neural-policy observation/action relationship evolves across
typical trajectories, spatial positions, cell types, transitions, and perturbed
episodes. Use observed contexts to anchor multi-input response maps that expose
conditional gains, thresholds, saturation, and interactions. Compare occupied
regions of the joint input domain with intentionally counterfactual combinations.
Marginal ranges, pooled correlations, and one-input sweeps alone can obscure the
regulatory law. Maps should support a policy-specific mathematical hierarchy,
not become another unexplained lookup table.

The `policy_function_map` helper makes bounded joint forward queries around
supplied anchors and retains their indices, full query inputs, and named outputs.
It does not run an environment or certify joint support. Evaluators can return
these as `function_map` records. A supplied `context.policy_query_access` may
instead name a directly usable neural-forward interface, artifact provenance,
allowed development domain and query/resource limits. The task author supplies
that interface and its enforcement; a boolean permission is not an interface.
The controller explicitly authorizes its use only for development explain calls.
No new neural target queries are permitted during prediction commitment.

Start with the first consequential divergence and query both policies on the
same state. Report per-channel error by independent episode and task-relevant
regime, physical one-step consequences, and short subsequent trajectories.
For recurrent policies preserve the true recurrent state and its provenance.
For memoryless policies still account for environmental memory. For secretion,
release rate is not deposited material: stores and production/degradation matter.

Hybrid module substitutions and reverse rescues can localize an error; interactions
mean rescue alone does not identify a unique mechanism. Declare both intervention
and control conditions, action groups, state provenance, and randomness coupling.
Physical interventions may also leave the training distribution. Use graded
perturbations and intermediate measurements to strengthen interpretation.

Collect neural action-distribution labels on evaluator-owned reference,
candidate-generated, and intervention trajectories, especially startup, recovery,
and rare consequential regimes. Supply bounded representative rows with source
episode/time/cell identifiers and sampling weights; retain larger datasets in
the evaluator's development store. Split validation by episode/condition rather
than correlated rows. Do not give the surrogate new information unavailable to
the reference. Fit candidate-observation-dependent rules, not privileged state.

Use labels and failure localization to refine an adequate executable surrogate,
then test simplifications. A smooth conditional representation may be more useful
than deeper trees; representation is the explainer's choice. A temporary opaque
scaffold is not itself a mechanism. Existing candidate omissions should record
the discarded distinction, predicted invariance, test/domain, evidence or lack
of evidence, and residual error. Unexplained nuisance samplers can remain when
their causal irrelevance or adequate abstraction is supported.

## Controller protocol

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
