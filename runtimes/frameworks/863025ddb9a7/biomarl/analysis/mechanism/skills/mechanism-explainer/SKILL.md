---
name: mechanism-explainer
description: Discover compact local mechanisms of learned collective behavior through neighboring-cell trajectories, competing explanations and simple mathematical models. Use for understanding an approach, not fitting neural responses or optimizing a policy.
---

# Mechanism explainer

Discover an understandable local approach to the task. The essential account must
fit in one paragraph explaining how cells change one another's conditions and how
that feedback generates collective behavior. Support it with a compact local
controller and a simple, mathematically verifiable model connecting the scales.
A short paragraph above a large fitted response map is not explanatory compression.

Different locally available signals are acceptable when they implement similar
collective computation, individual/collective transitions and relevant robustness
or failure modes. Explain the functional correspondence. Do not require identical
neural outputs, sensor dependencies, stochastic laws or individual trajectories.
Task achievement alone is insufficient; distinguish a functional analogue from a
claim to have recovered the network's particular implementation.

Judge signal substitutions by their functional roles in the collective computation.
A different effect from removing the same named ligand is not automatically a
failure of a functional analogue. Explain the mapping and test the claimed role;
retain contrary evidence as a limit on identifying the network's implementation.
Relate task performance to the variant's constraints, such as persistent sensing
variation. Distinguish demonstrated robustness from a proposed mathematical reason
for it; do not claim a noise advantage without the corresponding comparison.

Use the authorized runtime and evidence interfaces. In a blinded investigation,
private weights, prior explanations and reserved outcomes remain inaccessible.
Respect pauses and role/resource boundaries. This skill does not authorize a
restart, additional agents, extra memory or communication.

## Discover before fixing the evaluation contract

Start with a provisional description of the phenomenon and essential task
achievement. Explore what the reference actually does, including variability and
failures. Hypotheses, observables and proposed tests can evolve during discovery.
Keep an honest history of revisions; do not choose scope solely to exclude a
known substantive failure. Neither the first guess nor an inherited metric list
is the definition of the problem.

Read and interpret trajectories directly in the current thread. No particular
reader model, reasoning effort or subagent is required. Use code to sample and
format compact time-ordered records, and bring the records into context to reason
about them. Follow focal cells together with their interacting neighbors, retaining
identities and enough before/after history to expose memory and feedback. Sample
ordinary behavior as well as informative transitions, recovery and failures across
independent episodes; disclose selection so event alignment or cherry-picking does
not hide contradictory behavior. Simulate the full environment even when inspecting
a neighborhood. Inspect the accessible source freely to understand the physics.

Ask what changes first, what persists, how one cell changes another's inputs,
and what closes, stabilizes or reverses the feedback. Distinguish sensed inputs
from analysis-only state, action commands from realized fluxes/displacements,
and distribution parameters from samples. Verify units, coordinates, identity
changes and update timing. Temporal order proposes a mechanism; it does not prove
causation. Inspect the native update equations to resolve uncertain semantics.

Keep a small set of structurally different explanations alive before committing
to one. They should differ in their interaction, memory, selection or coordination
principle, not merely gains in the same response equation. For each, record the
local rule, proposed collective consequence, supporting observation, a possible
falsifier, and a prediction on which the alternatives disagree. Choose the next
trajectory sample or experiment for its ability to discriminate them. Do not
force a fixed number of models or a predefined controller family when evidence
makes that unhelpful; document why an alternative was rejected.

Build a smallest plausible controller/model early enough to expose assumptions.
Choose physical interventions and trajectory experiments to answer a named
uncertainty. Decide beforehand how the possible outcomes would change the
explanation. Preserve free native exploration; trajectory helpers and example
interventions are conveniences, not a mandatory test menu. Do not use neural
input-output regression, response maps or residual correction as an extraction
workflow. Numerical access to the hidden actor supports running the reference
system; it does not supply fitting targets for the explanatory controller.

## Develop a coherent mathematical account across scales and modules

Simple means understandable and economical in assumptions and independently
adjustable mechanisms, not limited to one equation, one scale or a fixed number
of variables. A multiscale hierarchy is fully acceptable: a single-cell controller
model, equations for interactions among cells, and a collective description can
use different state variables and justified approximations at each scale. Spatial,
stochastic and nonlinear models are allowed when they explain essential behavior.

Unify the account through explicit links between levels: show how local parameters
and interactions determine the higher-level relationships, including any estimated
effective coefficients and their domain of validity. Use consistent underlying
processes to explain formation, maintenance and relevant disruption. Do not force
all scales into the same variables or discard necessary complexity to make the
model look small. Separately verified balances are insufficient only when their
coupling leaves the collective phenomenon unexplained. The mathematics should
guide the controller and predictions during discovery. The one-paragraph requirement
applies to the conceptual mechanism; its supporting derivation can be longer.

Different features of collective behavior may be explained by linked mathematical
modules, including distinct local controllers for different actions. Modules may
have their own variables, parameters, timescales and mathematical forms. They need
not all explain every feature or share a single parameter set. Unification means
a consistent composition, not a monolithic model.

For each consequential module, identify the local actions/interactions it describes,
the behavioral feature it explains and how it connects to the other modules. State
exchanged signals, shared physical states or constraints, and relevant feedback.
If coupling is negligible or one-way under an approximation, justify that separation
and its domain. Check consequential interactions and the combined account against
the collective behavior; isolated module successes alone may miss their feedback.
Judge complexity by whether the modules and their connections remain interpretable
and necessary, without imposing an arbitrary global parameter/equation limit.
The paragraph can summarize the modules and their relationships; the mathematical
support can develop them separately and then show how they compose.

Connect local rules, interactions and collective dynamics explicitly:

- Define permitted cell inputs, realizable memory, action/update rules and units.
  Fields, stores, geometry and neighbors may carry memory for a memoryless actor.
- Show how actions change shared fields, contacts, resources, forces or other
  cells. Retain consequential transport, delays, saturation and stochasticity.
- Define a few collective variables that distinguish the behavior being explained.
  Derive or justify their evolution from those interactions. State approximations,
  parameter mappings and the domain in which omitted spatial correlations,
  heterogeneity or memory can be ignored. Check consequential assumptions.
- Derive a consequence that explains organization: a stable state or transition,
  selection condition, oscillation/recovery timescale or failure boundary. Trace
  it from local rules through interactions and verify it without fitting the
  collective prediction to the outcome used to test it.

Choose a suitable ODE, PDE, stochastic process, discrete map, state-transition
model or other simple representation. Exact solutions and a general theorem are
unnecessary; transparent approximations and numerical solutions are acceptable.
Check dimensions, signs, bounds and physical accounting. A full simulator alone,
an independently fitted population curve, or correct local accounting with no
connection to the collective behavior does not meet this requirement.

Calibrate only parameters with declared mechanistic roles. Prefer shared rates,
thresholds, timescale ratios or effective combinations when justified. Distinguish
adjustable scientific parameters from fixed interface/environment constants.
Short code and few equations do not make a many-coefficient map simple. If several
conditions require unrelated patches, revisit the mechanism, state variables or
approximation domain before adding terms. Use failures to choose between models.

## Acceptance contract

After exploratory model selection, write a concise final evaluation contract and
freeze it with the controller, explanation and predictions before fresh confirmation.
It states: the essential phenomenon/task achievement; the local-to-collective claim;
a small discriminating set of behaviors and interventions; observable measures,
uncertainty, scientifically meaningful tolerances and sample design; acceptable
differences and justified limits. Link each test to the claim its failure challenges.

Do not inherit a numerical tolerance merely because it existed in a prior run.
Base precision on reference variability, task meaning and the dynamical claim,
not the candidate's observed error. Quantitative tests should distinguish
explanations and check consequential predictions. Identical trajectories, raw
sensor ablations and every incidental quirk are not required. For alternative
signals, predeclare interventions on corresponding functional roles and retain
shared physical challenges where relevant. No blanket neural response-error gate
or universal score margin applies; meaningful task performance remains required.

Assess these requirements separately; unrelated successes do not compensate for
an essential failure:

- Task performance: autonomous controller in the original environment, actual
  reward/episode hooks and relevant full horizon, within justified tolerances.
- Collective behavior: similar computation, consequential transitions, maintenance,
  recovery and failure patterns in the declared domain.
- Compact controller: the paragraph explains the operative local rules with
  understandable states, interactions and few meaningful parameters.
- Mathematical model: a unified, justified account across scales with a verified
  consequential prediction and tested approximation limits.
- Causal support: discriminating interventions in reference and reduced systems
  support intermediate processes and collective effects over plausible alternatives.
- Independent reconstruction: a new implementation from the concise specification
  and public interface passes the same behavioral and causal criteria.

An evaluator may reject an inadequately justified contract. After confirmation
starts, do not change its thresholds, controller or scope to manufacture a pass.
A failed claim calls for a documented revision and fresh confirmation; disclosed
results become development evidence. New episodes of an already explored condition
provide replication, not a previously unmeasured mechanistic prediction.

## Evidence history, continuation and clean restarts

Preserving historical evidence does not make every historical test an obligation
for every later model. Keep old criteria and outcomes immutable, and explain which
current claim an earlier counterexample challenges. A superseded hypothesis or an
incidental microscopic mismatch can be outside the new claim with reasons; a known
failure of essential task behavior cannot be hidden by narrowing the description.

Continue authorized work through substantive failures of the current account.
Check execution and the first meaningful divergence, then revisit competing
explanations and choose discriminating evidence. Do not define progress as clearing
a numerical discrepancy backlog. Mark unfinished work honestly, save the next
question, and respect explicit pauses. A process exit is not scientific completion.

End extraction with a supported functional account and disclosed limits. Further
precision, optional predictions and coordinator-owned reconstruction/confirmation
do not by themselves require more extraction. Distinguish essential internal
blockers, acceptable limitations, pending external checks and optional follow-ups.
For machine-readable checkpoints use `internal_blockers`, `limitations`,
`pending_external_checks` and `optional_followups`; an empty internal-blocker list
does not assert overall scientific acceptance. Evidence may be recorded as
`evidence_paths` or `evidence`. Keep historical disclosures intact.

A scheduler must not restart a returned investigation merely because a gap list is
nonempty, external work is pending, or checkpoint metadata is missing or malformed.
Stop for coordinator review. Before another round, identify the essential claim at
stake, the evidence challenging it, the targeted next question and a stopping
condition. Repair metadata without scientific reruns. A coordinator may continue
genuinely unfinished work within active authorization; a user pause requires an
explicit user resume. Do not expand the task into matching every neural peculiarity.

For an explicitly requested fresh start, the coordinator archives previous work
outside the new worker's readable context. Supply only the fixed reference through
its numeric interface, matching scientific source, task/interface facts and current
guidance. Exclude prior controllers, interpretations, feedback, contracts, fitted
parameters and case-specific suggested mechanisms. New threads and session state
must not inherit previous conversation history. The coordinator preserves the old
audit independently. Discovery and confirmation start anew under a new protocol.

## Reconstruct and deliver

Deliver the paragraph, unified mathematical companion, executable local controller,
and an operational specification with parameter values or supported joint ranges,
units, initialization, timing and necessary randomness. The specification must
support reconstruction without extraction code, weights or hidden parameter files.
Supporting evidence may be longer; the operative explanation stays short.

Test the full autonomous controller, simplify unnecessary rules with appropriate
recalibration, and report the simplest supported approach found rather than claim
universal minimality. Independent reconstruction and reserved testing belong to
the authorized evaluator; mark them pending until measured. Report each requirement
as passed, failed or unverified with evidence and uncertainty, strongest relevant
counterexample and scope. Distinguish extraction handoff from independent scientific
acceptance. Do not claim the latter with an essential unsupported link or unverified
reconstruction; those qualifications do not themselves require restarting extraction.
