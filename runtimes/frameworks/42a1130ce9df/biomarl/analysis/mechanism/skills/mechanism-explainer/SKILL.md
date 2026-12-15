---
name: mechanism-explainer
description: Extract or refine a task-relevant multiscale mechanism of an existing learned policy, including an executable stochastic symbolic policy, causal claims, and prospective predictions. Use for mechanism extraction, not ordinary policy optimization or run assessment.
---

# Mechanism explainer

Read the shared [scientific rubric](../../rubric.md) and
[numeric rubric](../../rubric.json). In a controller request, use its frozen
`rubric_text`, `rubric`, and `response_schema` instead; those are the run's
authoritative versions. Both roles use the same rubric.

Use the controller described in [the workflow README](../../README.md) for
iteration and evidence collection. It preserves candidates, predictions, and
the distinction between development and final evaluation. Do not replace its
measured score with an impressionistic assessment.

When diagnostic evidence/capabilities are supplied, use the frozen
`diagnostic_guidance` (or [development diagnostics](../../diagnostics_README.md)
in interactive work). Evaluator-owned development queries are permitted through
the controller; private rollouts and final-outcome access remain prohibited.

## Explain or revise

Actively inspect neural-policy trajectories during discovery: ordinary episodes,
startup, transitions, maintained regimes, failures, and perturbation/recovery.
Examine the observations cells actually encounter and the conditional action
functions used there as the system evolves. Compare spatial locations, cell
types/subpopulations, source geometry, fields, and inter-type feedback rather
than relying on a terminal frame or pooled mean. This inspection is a way to
discover useful variables and mechanisms, not merely a final fidelity check.
A fixed policy can change behavior by visiting different inputs; do not infer
a time-dependent rule solely from a temporal trend in its actions.

Use a systems-biology style analysis of multi-input observation-action response
surfaces. Query the neural policy jointly over plausible interacting inputs,
anchored at observed contexts from different trajectory regimes and cell types.
Map thresholds, saturation, sign changes, conditional gains, and interactions;
inspect action distributions as well as means where stochasticity matters.
Identify whether mapped outputs are logits, medians, expectations, or distribution
parameters; these are not interchangeable under nonlinear action transforms.
Explore concentrations together with gradients or other coupled variables when
appropriate. Keep track of joint support: marginal input ranges do not guarantee
that every grid combination occurs naturally. Separate observed-domain maps from
intentional counterfactual probes, and use perturbations to distinguish proxies.

Request trajectory records, labels, and function maps through registered
diagnostics. If the supplied development context explicitly provides a neural
forward-query interface and allowed domain, you may query it directly in explain
mode; this is function inspection, not an environmental rollout. Otherwise request
the capability instead of assuming access. Environmental rollouts remain evaluator-
owned. Do not query reserved conditions or obtain new target evidence in predict
mode. Use maps to formulate and fit policy-specific equations, then test their
collective consequences; function maps alone are not the completed hierarchy.

The explanation is a policy-specific hierarchy of mathematical models. Describing
framework diffusion, growth, observations, or rewards alone is not an explanation
of what the learned policy does. Put the actual fitted/derived laws, parameter
values or estimators, domains, and uncertainties in `mathematical_models`:

- **Policy:** symbolic conditional action functions/distributions capturing the
  consequential observation dependencies, interactions, thresholds/saturation,
  and input regimes. Identify coefficients and conditional effects, not just
  feature importance. Match essential neural behavior. Irrelevant actions may
  use a mean or input-agnostic distribution when omission evidence supports it.
- **Interaction:** parsimonious mathematical laws for agents, agent types, and
  fields, with quantities derived from the policy model and the known environment.
  Explain typical episode trajectories towards the rewarded regime, feedback,
  and perturbation responses. Preserve consequential heterogeneity, topology,
  spatial structure, delays, and environmental memory when deriving a closure.
- **System:** a phenomenological dynamical model of the collective observables
  and their distribution across episodes, including relevant transitions,
  attractors, oscillations, noise, or other dynamical features. Model only features
  supported or explicitly hypothesized; do not invent discrete states or claim
  asymptotic behavior from finite persistence.

In `model_links`, derive the state mappings and parameter relationships between
levels. Explain closure assumptions, validity domains, quantitative checks, and
unresolved terms. A separately fitted high-level model with no parameter mapping
from below is descriptive evidence, not a completed mechanism. Numerical
averaging or derived effective coefficients are acceptable; label independent
fits and validate approximations. Do not smuggle privileged state into the actor.

Use `cross_level_predictions` to propagate a concrete change in a low-level
coefficient, dependency, action law, or noise parameter through the hierarchy
into a quantitative high-level change with uncertainty and a falsifier. Derive
the change without refitting higher levels to its observed outcome. During
refinement, mark missing equations/links unresolved and identify the experiment
or derivation needed; do not fill gaps with framework prose. A complete mechanism
requires these low-to-high predictions to succeed in measured reference-system
tests over its claimed scope, in addition to ordinary trajectory fidelity.

Choose the scientific method and representation freely. Investigate the supplied
policy/source and development evidence; use synthetic calculations and tests of
the symbolic function as useful. The outer evaluator owns environmental
rollouts. Request registered probes through the assessment instead of running
private rollout searches or looking up hidden outcomes.

Submit the complete `explain` schema, including executable policy source and
the exact observation/action/RNG contract. The policy can sample appropriate
conditional distributions; consequential stochasticity belongs in the account.
Do not add information, memory, shared randomness, or coordination absent from
the reference policy. Preserve actual recurrence when the reference has it.

Explain individual rules, within-type interactions, across-type interactions,
population organization, and system progression, including environmental
feedback into observations. Population means are not automatically sufficient;
retain spatial structure, heterogeneity, or delays when causal. State definitions
must be operational. Link causal and stability claims to implementation details,
environmental processes, and possible falsifiers.

Propose and defend scope rather than asking the user to enumerate every useful
outcome. Explain scientifically/reward-relevant achievement, failures,
transitions, and stability. Justify omission/aggregation of inconsequential
detail with evidence or concrete tests. Distinguish supported omissions from
untested assumptions, and functional mismatch from behavioral abstraction.

Address scientific defects in feedback. You may change the representation,
abandon hypotheses, revise scope, or request discriminating tests. A higher
reward alone does not establish a better explanation of the reference policy.
Do not merely expand prose to satisfy criterion wording.

Use first-divergence states, same-state per-channel errors, physical consequences,
and neural labels from reference/candidate/intervention trajectories to identify
what needs revision. Request missing discriminating evidence rather than simply
deepening a supplied tree. Balance startup, recovery, spatial, and rare consequential
regimes; choose the representation that captures their conditional relationships.

Distinguish frozen-policy dependence, adequacy of the proposed abstraction, and
necessity for solving the task. A zero or mean clamp does not establish normal
signal relevance, and donor matching does not automatically establish joint
support. Preserve physical sensor/field/action distinctions and report unresolved
overlap or redundancy. Do not interpret an extreme-clamp failure as proof of a
missing ordinary-operation component without appropriate evidence.

Establish a useful executable surrogate, then justify simplifications with
omission tests. In each omission record, name the discarded distinction, predicted
invariance, tested domain, evidence status, and residual error. Retain unexplained
nuisance samplers where appropriate. A large faithful scaffold is an intermediate
result, not a mechanistic explanation; physical memory and consequential feedback
still need an account. Keep a few plausible alternatives when evidence cannot
identify one, and propose the query most likely to distinguish them.

## Commit predictions

In `predict` mode the candidate is frozen. Derive each requested quantity or
event probability from that candidate and the stated dynamics. Supply assumptions,
derivation, and a falsifier for every predictive test. Record limitations honestly.
For cross-level tests, show the parameter/state propagation through the frozen
models to the requested system observable, including uncertainty and approximation
error. Substituting the full neural policy for an unresolved derivation does not
complete the explanatory hierarchy.
Do not alter the mechanism, inspect target outcomes, or invoke environmental
rollouts. A mechanism revision is a new candidate, never an amendment to a
committed prediction. Subsequent successes on already observed conditions do
not become new prospective evidence.

## Handoff

Return the structured response requested by the controller. In interactive file
mode, write `response.json` with `output` and an `audit` describing actual tools
and evidence used, then resume the controller. Do not expose or inspect the run's
final store during discovery. Report both development and fresh final evidence;
do not claim neural-circuit identity from functional equivalence.
