# Mechanism extraction and grading

Two skills share [rubric.md](rubric.md) and [rubric.json](rubric.json). The
controller freezes candidate versions and predictions, runs a trusted evaluator,
computes measurements/scores, compares revisions on common assessments, and
evaluates the selected candidate on reserved conditions. This is separate from
`train.symbolic_proposals`, which searches for high-reward policies.

The same controller supports evaluator-owned development diagnostics before
proposal/revision. A separately bounded `diagnostic_plan`/`diagnose` exchange
localizes failures and supplies reference labels without filling the retained
grading suite. See [development diagnostics](diagnostics_README.md) for the
catalog, support controls, parameter schemas, and evaluator helpers. Diagnostic
exposure is retrospective, never new prediction credit or a replacement for
scored causal tests. There is no separate controller or alternate execution path.

The scored scientific object includes individual rules, within/across-type
interactions, population dynamics, progression/stability, stochastic policies,
and defended task-relevant scope. The rubric does not require explaining noise
that has no consequential effect. Numeric weights are provisional and require
expert calibration before comparisons are interpreted as scientific judgments.

Candidates must present a policy-specific mathematical hierarchy: symbolic
conditional policy functions, derived agent/type/field interactions, and a
phenomenological model of collective dynamics across episodes. The `explain`
schema includes `mathematical_models`, `model_links`, and
`cross_level_predictions`. Give equations, domains, parameter provenance, closure
assumptions, and quantitative low-to-high propagation. Framework descriptions
alone are insufficient. Unresolved levels can be submitted honestly during
refinement; a complete mechanism requires measured cross-level predictive support.
See the [scientific rubric](rubric.md#complete-candidate) for the full contract.

## Run the offline example

From the BioMARL checkout:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism demo --run /tmp/mechanism-demo
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism report --run /tmp/mechanism-demo
```

The example executes stochastic two-type policies and numerical environmental
dynamics. Scripted agents propose an inaccurate policy followed by an exact
surrogate, predict a decay-bound failure, and return fixture judgments. This
verifies controller/measurement behavior without paid model calls. It is **not**
an extraction from a trained checkpoint or independent scientific validation.
Re-running the same demo resumes cached stages without repeating execution.

## Skills

The version-controlled source is under `skills/`. To install symlinks into the
personal skills directory (or specify a repository `.agents/skills` directory):

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism install-skills
```

Existing unrelated skill folders are never overwritten. Relative links follow
the installed symlink to this package's shared rubric. Installation defaults
to `$CODEX_HOME/skills` (`~/.codex/skills` if unset); for clients using the newer
user discovery location, pass `--destination ~/.agents/skills`. Use one location
to avoid duplicate skill entries. Refresh/restart skill discovery as needed.

The controller supplies the frozen skill/rubric text explicitly to each role;
automatic operation does not depend on whether an interactive client has
refreshed its skill list. It invokes no extra roles beyond explainer and grader.

## Task setup

Choose the reference artifact and its matching replay runtime. A task-specific
trusted evaluator defines available probes and their semantics. Existing
`biomarl.analysis.policy_probe.load_artifact` and `prepare_env_and_adapters`
can load supported policy artifacts inside that runtime; the controller itself
does not substitute the current checkout for an artifact's recorded framework.

Create a JSON configuration with:

- `reference_identity`: a verified artifact/checkpoint + environment identity.
- `context`: task objectives, available observations/actions, policy sampling
  contract, environment equations/source, allowed scope, and development data.
  Keep evaluator-only final conditions out of this object.
- Optional `context_files`: mapping from display names to text-file paths
  relative to the configuration. The CLI snapshots their contents into context.
  Supply inspected source and policy profiles, not a live directory containing
  hidden outcomes. Larger artifact access belongs in a task-specific backend.
- `probes`: a map from probe names to `metric`, positive `tolerance`, allowed
  `criteria`, description, and parameter documentation. Metrics/tolerances are
  fixed before the grader sees outcomes. The evaluator validates parameter
  ranges, resource limits, and scientific semantics.
- `development_tests`: mandatory starting tests. Include both consequential
  action/distribution fidelity and autonomous rollout observables, with relevant
  strata and reward reductions. The controller retains them across rounds.
- `final_assessment`: the `assess` schema, reserved until candidate selection.
  Use fresh **condition families**, not merely new seeds for the same cases.
  Include fidelity and predictive tests plus the causal/scope/dynamics coverage
  needed to support the mechanism. The exact final suite never enters development
  role requests; the public rubric remains visible to both roles.
- `budget`: optional overrides of `controller.Budget`. Defaults: 4 rounds,
  12 tests per suite, 2 measurement replicates, 160 candidate-test batches,
  40 role calls, patience 2, >1 point meaningful improvement, >=8 independent
  units per measurement. Failures consume call budgets; final testing is reserved.
  Optional `stop_on_supported: true` or `target_score` stops discovery after the
  required evidence floors (and the requested conservative score) are reached.
  Fresh final evaluation still runs and can disagree with development evidence.
- `diagnostic_probes`: optional evaluator-owned capability catalog. Register
  only implemented `diagnose` operations, including bounded collection parameters
  and supported ordinary probe conditions. The evaluator retains responsibility
  for physical semantics, allowed development regimes, and runtime/sample limits.
- `diagnostic_budget`: independent limits (default 3 requests/round, 12 total,
  4 planning calls, 4 conditions/request, 256 records/request, 262144 response
  bytes). It never spends the ordinary scoring/final reserve. An empty diagnostic
  catalog performs no diagnostic calls. Avoid a second conflicting suite cap in
  catalog prose; `tests_per_suite` and the supplied `max_tests` govern scoring.
- `agents`: `{"kind":"codex"}` (optionally `model`, `reasoning_effort`,
  `timeout`, `max_bytes`), `{"kind":"file"}`, or a trusted command transport.
  An unspecified Codex model uses configured defaults.
- `evaluator`: `{"kind":"command","argv":["/absolute/python", "/absolute/evaluator.py"]}`
  or `{"kind":"file"}`. A Codex grader is not a measurement evaluator.

Get exact machine-readable schemas with:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism schema explain
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism schema assess
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism schema evaluate
```

`example.configuration()` provides a fully populated small task contract, and
`example.ExampleEvaluator` demonstrates executable probe semantics. Its final
cases are only a protocol fixture, not a recommended scientific benchmark.
No universal adapter is claimed for arbitrary biological interventions: choose
and verify the task adapter before a real extraction.

Initialize, then run/resume:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism init --config /absolute/task-mechanism.json --run /absolute/task-owned/mechanism-run
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism run --run /absolute/task-owned/mechanism-run
```

The package also exposes `MechanismLoop.create(...).run()` for Python callers.
The installed console entrypoint is `biomarl-mechanism`; the module invocation
works without refreshing the existing editable install's console scripts.

## Transport and evaluator contract

A backend receives a JSON request with mode, phase, input, reference identity,
and response schema. Agent requests also contain the frozen role instructions,
rubric, and explicit evidence/tool-access rules. A command reads the request
on stdin and emits `{"output": <schema-conforming object>, "audit": {...}}`
on stdout; send logs to stderr. Use absolute executable/script paths because
each command starts in a fresh temporary directory. Invocation uses argv,
never shell interpolation. Runtime and output are bounded.

Modes are `diagnostic_plan`, `diagnose`, `explain`, `assess`, `predict`,
`evaluate`, and `judge`. `diagnostic_plan` is a grader call; `diagnose` is a
development-only evaluator call. Both use separate strict schemas and budgets.
The ordinary evaluator
receives only candidate, tests, replicate index, scientific context, and the
reference identity. It does not receive predictions or grader verdicts and
cannot itself call the agent backend through the controller.

For each test it returns reference and symbolic arrays, one number per
independent unit. Derive scalar observables per episode (transition counts,
recovery time, type-specific organization, reward, etc.); do not flatten
correlated cells/timesteps into independent units. Use additional registered
tests to cover distribution tails or scientifically different observables.
Prediction observations are target outcomes under the stated reference-system
intervention. Bernoulli events must be binary; quantity predictions target
conditional means with squared loss. Paired/distribution comparison arrays
must be equal size. Report actual randomness coupling, limitations, admissibility
checks, and verified reference identity. An inadmissible candidate may return
no observations; it receives score zero and explicit repair feedback.

Stochastic symbolic entrypoints belong to the evaluator contract. They may
accept a per-cell RNG and sample any appropriate distribution. Do not route
them through the existing deterministic proposal adapter and silently discard
their stochasticity. Validate information access, memory, action support,
normalization/clipping, and relevant dependence under the actual runtime.

Final score profiles and numerical ceilings are computed in code. Grader levels
can lower a numerical ceiling when evidence is scientifically inadequate.
Measurement intervals account for sampled evaluator units, **not** uncertainty
in the grader's ordinal judgments. All committed prediction failures are kept.

## Manual stages, resumption, and access boundary

With a file backend, `run` writes the next `stages/<stage>/request.json` and
returns `awaiting_response`. Give only that request to the appropriate skill or
evaluator session. Place its `output`/`audit` response in the sibling
`response.json`, then run again. A pending file request consumes no call budget.
This supports interactive extraction without launching additional model jobs.

Completed stage requests/results are digest checked and reused. Candidates
are content addressed, with a reviewable `policy.py` and full `candidate.json`.
Semantically invalid role responses are not sealed; correct the pending
response or backend and resume. A backend failure is retried only on a later
explicit run invocation and consumes the bounded call budget. Concurrent
controllers are rejected. Controller/scoring source digests must match on resume.
Backend identity, task contract, and rubric changes require a new run. Record runtime/module identities in context; command argv
alone is not a package-version fingerprint.

`rounds/` contains comparable development assessments and feedback;
`selection.json` is written before final challenges; `result.json` reports the
selected candidate and final evidence. Final results cannot be used to revise
or reselect in the same run. If budgets interrupt a challenger assessment, the
last completed incumbent is retained for reserved final testing.

The local Codex backend uses fresh ephemeral sessions, read-only sandboxing,
explicit source bundles, and event logs. It does not grant access to hidden
outcomes, but a read-only sandbox does **not** prevent reading other host files.
Likewise command evaluators execute trusted local Python, not sandboxed hostile
programs. Protocol separation is audited, not a claim of OS-enforced secrecy.
Use a separately isolated command/backend with only the request mounted when
that stronger guarantee is required. No live model jobs or HPC runs are launched
merely by installing the skills.

An additional offline exercise executes diagnostics on the same two-type system,
including same-state channel errors, physical divergence and reference labels
on candidate trajectories, and uses the labels in its scripted revision:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline python -m biomarl.analysis.mechanism.diagnostic_example /tmp/mechanism-diagnostic-demo
```

It validates protocol/dataflow, not biological mechanisms. Protocol v2 and rubric
1.1 add diagnostics and clarify intervention interpretation without changing
numeric weights or thresholds. Source changes still invalidate frozen-run resume;
start a new run or use its original source rather than editing sealed records.
Rubric 1.2 additionally requires the policy-specific mathematical hierarchy and
quantitative cross-level validation described above; the numeric weights and
thresholds remain unchanged.

Official invocation/discovery references:
[Codex non-interactive mode](https://developers.openai.com/codex/noninteractive),
[local skills](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills).
