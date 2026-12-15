# LLM symbolic policy proposals

This package generates ordinary Python/JAX symbolic policies for a verified
Teloscope task variant, seals them after synthetic interface checks, and
evaluates them in isolated rollout stages. It supports both blinded one-shot
proposals and an explicit multi-round refinement controller. It is a library
API alongside MAPPO and GRPO; it is not a Hydra training algorithm or a
user-facing CLI.

The one-shot workflow remains deliberately one way:

```text
task variant -> context -> optional summary + Codex proposal -> synthetic validation -> seal

sealed candidate -> separately invoked rollout worker -> reward report
```

The blinded proposal paths never construct or step an environment. The evaluation
API accepts no proposal backend and cannot itself trigger a model call. The
opt-in refinement controller described below may copy a completed evaluation's
published evidence and associated policy source into a sealed read-only
snapshot for a later, separate proposal call. An explicitly labeled
full-workspace path permits source inspection and synthetic policy checks inside
staged framework/task copies. Environment rollouts, training, and candidate
scoring remain reserved for the outer controller in every round.

## Library workflow

```python
from biomarl.train.symbolic_proposals import (
    CodexExecBackend,
    EvaluationConfig,
    LocalProcessBackend,
    OCISandboxBackend,
    ProposalConfig,
    SummaryConfig,
    ValidationConfig,
    build_task_context,
    create_proposal_run,
    evaluate_sealed_proposals,
    load_proposal_run,
    propose_symbolic_policies,
    resolve_symbolic_variant,
    summarize_task,
    validate_and_seal_proposals,
)

binding = resolve_symbolic_variant(
    task_root=task_root,
    variant_id=variant_id,
    framework_root=framework_root,
)
run = create_proposal_run(binding)
context = build_task_context(binding, proposal_run=run)

sandbox = OCISandboxBackend(
    engine="podman",
    provider_network="codex-provider-only",
    images={
        "proposal_codex": "biomarl-symbolic-proposal@sha256:...",
        "proposal_codex_analysis": "biomarl-symbolic-proposal-analysis@sha256:...",
        "proposal_codex_workspace": "biomarl-symbolic-proposal-analysis@sha256:...",
        "policy_validate": "biomarl-symbolic-worker@sha256:...",
        "policy_evaluate": "biomarl-symbolic-worker@sha256:...",
    },
    secrets={"CODEX_API_KEY": codex_api_key},
)
backend = CodexExecBackend(proposal_run=run, sandbox_backend=sandbox)
summary = summarize_task(context, backend, SummaryConfig(), proposal_run=run)
batch = propose_symbolic_policies(
    context,
    summary,
    backend,
    ProposalConfig(candidate_count=4, prompt_shape="plan_then_implement"),
)
sealed = validate_and_seal_proposals(
    batch,
    context,
    sandbox,
    ValidationConfig(),
)
```

`SummaryConfig` defaults to medium reasoning, no automatic follow-up call, an
approximately 2,200-word summary, and at most eight bounded source reads. The
summary-backed strategy, proposal, and repair prompts do not permit source
tools; they use the sealed summary and exact runtime interface. Direct-context
proposals retain the same bounded source-reading allowance because they have no
summary prelude. In feedback-conditioned refinement rounds, strategy and
proposal calls automatically use the programmatic analysis profile. They may
make up to `max_prior_result_reads` inspection calls (12 by default) against
the sealed prior-results snapshot and must calculate compact trajectory
diagnostics before responding. The former read/search-only configuration is
not available for new runs.
Structural repairs never receive that snapshot. `ProposalConfig` defaults to
high reasoning for policy design.

Each call writes `usage.json` beside its prompt and response. It separates the
initial prompt size from cumulative provider input tokens and reports cached
input fraction, completed tool calls, tool-output bytes, intermediate agent
messages, and any configured usage-limit warnings.

To skip the summary model call and request strategy, implementation, and
rationale directly from the exact unsummarized context, use the third prompt
shape:

```python
batch = propose_symbolic_policies(
    context,
    backend=backend,
    config=ProposalConfig(
        prompt_shape="direct_from_context",
        candidate_count=4,
    ),
    proposal_run=run,
)
sealed = validate_and_seal_proposals(
    batch,
    context,
    sandbox,
    ValidationConfig(),
)
```

This path creates no `task_summary.md` or `task_summary.json`; each candidate
uses one fresh proposal call containing the exact context bundle.

For a tool-enabled baseline with no summary prelude, use:

```python
batch = propose_symbolic_policies(
    context,
    backend=backend,
    config=ProposalConfig(prompt_shape="full_workspace_programmatic"),
    proposal_run=run,
)
```

Each call receives an ephemeral writable copy at
`/proposal-workspace/framework` plus the exact bound task execution inputs at
`/proposal-workspace/task`. Codex still runs with its `workspace-write`
sandbox, provider-only network, and backend-managed credentials; the live
framework and task roots are never mounted. VCS internals, virtual
environments, caches, symlinks, and `wandb` outputs are excluded and recorded
in `inputs/workspace-manifest.json`, alongside individual file hashes. The snapshot
includes framework source, tests, scripts, and docs; it excludes local outputs,
notebooks, historical plans/reviews, alternate virtual environments, and agent
configuration. Synthetic checks use fabricated obs/TF inputs; saved evaluator
traces may be analyzed. No design round may reset or step an environment, invoke
training, or score candidates. This is a prompt-level execution boundary; access
to Python and source is not an OS-level prohibition on calling those functions.

Stop the proposal process here. A different invocation can resolve the same
binding, call `load_proposal_run()`, and evaluate selected sealed IDs:

```python
# Re-resolve these in the later process; no ProposalBackend is constructed.
binding = resolve_symbolic_variant(
    task_root=task_root,
    variant_id=variant_id,
    framework_root=framework_root,
)
run = load_proposal_run(binding, proposal_run_id)
publication = evaluate_sealed_proposals(
    run,
    ["000", "001"],
    EvaluationConfig(
        episodes=32,
        num_envs=8,
        # Omit horizon to use the bound task runner training.horizon,
        reward_schedule_step=0,
        baselines=("noop", "random_valid"),
    ),
    sandbox,
)
```

## Opt-in generation/evaluation refinement loop

`run_symbolic_policy_refinement_loop()` repeats generation, validation,
sealing, and evaluation for exactly `RefinementLoopConfig.rounds` cycles.
Round 0 receives no rollout feedback. Each later round receives either the
immediately previous round or all previous rounds through a curated snapshot.
The prompt contains only a small orientation record; the worker may use
read/search tools to inspect exact prior policies, published reward summaries,
episode records, and retained trajectories as needed. `incumbent_and_latest` is the
default: include the best round so far plus the latest round, with at most two
rounds of evidence. `previous_round` keeps only the latest and `all_previous_rounds` exposes all
earlier rounds.

```python
from biomarl.train.symbolic_proposals import (
    RefinementLoopConfig,
    run_symbolic_policy_refinement_loop,
)

# Use a fresh proposal run that has no one-shot proposal_manifest.json.
run = create_proposal_run(binding, proposal_run_id="symbolic-refinement")
context = build_task_context(binding, proposal_run=run)
backend = CodexExecBackend(proposal_run=run, sandbox_backend=sandbox)

refinement = run_symbolic_policy_refinement_loop(
    context,
    backend,
    sandbox,
    RefinementLoopConfig(
        rounds=4,
        feedback_scope="all_previous_rounds",  # or "previous_round"
        summary=SummaryConfig(model="gpt-5.6-luna", reasoning_effort="medium"),
        proposal=ProposalConfig(model="gpt-5.6-luna", reasoning_effort="high"),
        evaluation=EvaluationConfig(
            episodes=32,
            num_envs=8,
            # Omit horizon to use the bound task runner training.horizon,
            baselines=("noop", "random_valid"),
        ),
    ),
    proposal_run=run,
)
print(refinement.best_candidate)
```

Here `rounds=4` means four total proposal/evaluation rounds, not one initial
round plus four revisions. All structurally valid candidates in each round are
evaluated. The reported `best_candidate` is the generated candidate with the
highest configured primary mean return; baselines are visible to the model but
are never selected as the loop's policy candidate.

The controller keeps one context and optional task summary for the run, then
namespaces candidates and evaluations under `round-000`, `round-001`, and so
on. `loop_manifest.json`, each round's `round.json`, and
`generation_feedback.json` record the exact feedback lineage and digests.
Each feedback-conditioned round also has `prior_results/manifest.json`; its
inventory lists every copied file, digest, and byte size. Candidate metadata,
queries, manifests, and seals bind the complete snapshot digest. Every
evaluation still runs without a proposal backend, Codex executable, provider
credential, or provider network. Only after evaluation publication does
trusted host code construct the next evidence snapshot. The proposal sandbox
receives only that curated snapshot—not live evaluation directories, task
runtime inputs, worker requests, launch records, or arbitrary candidate
folders. The prompt permits text inspection but continues to prohibit policy
execution, task imports, reward execution, environment construction, and new
rollouts.

Retained `trajectories.jsonl` records include the exact masked, pre-action
observation and TF vectors passed to every controlled cell policy, the
corresponding `alive_at_action` masks, packed actions, rewards, and population
history. `trajectory_schema.json` records tensor axes and the exact per-type
observation, TF, and action layouts. Dead slots are zero-masked. The trajectory
file has no episode rows when `retain_trajectories="none"`; use `sampled` or
`full` when later refinement should inspect temporal policy inputs.

The same retained episodes are also saved through the repository's existing
`collect_snapshot()`, `Trajectory`, and `save_trajectory()` utilities. Each
evaluation target publishes `renderer_trajectory_index.json` plus one
pickle-backed renderer-compatible archive beneath `renderer_trajectories/` per
retained episode. An archive contains the complete initial state followed by
one post-step snapshot per action, including populations, positions, lineage
and lifecycle events, biochemical state, full fields, actions, and reward
records. These exact archives and their index are copied into later rounds'
digest-bound prior-results snapshots along with the readable policy-input
JSONL. Load trusted archives only with
`biomarl.utils.trajectory.load_trajectory()`; do not generically unpickle
untrusted files.

The feedback prompt directs the worker to start with the snapshot manifest,
inspect the policy-input schema and renderer-trajectory index, and calculate
relevant temporal or candidate/baseline diagnostics. It still prohibits policy
execution, task/reward execution, environment construction, and additional
rollouts. The first round receives no prior-results tools or analysis profile.

This mode changes the scientific interpretation: rounds after the first are
feedback-conditioned search results, not blinded proposal samples. Use the
one-shot API for independent prompt/model comparisons. In local-process mode,
the loop still requires `allow_nonisolated=True` because generated policy
workers are not host-isolated; this does not remove the `codex exec` sandbox
(`read-only` for curated calls and `workspace-write` only for the copied
workspace).

Outputs are always placed below
`<task-root>/variants/<variant-id>/symbolic_proposals/<proposal-run-id>/`.
`load_summary_artifact()` and `load_proposal_batch()` resume a completed
summary or an unsealed proposal batch without another model call.
Pass `resume=True` to `run_symbolic_policy_refinement_loop` with the same run,
context, and config to reuse recorded model responses, sealed candidates, and
published evaluations. Changed queries/configs and corrupt digests are rejected.
Interrupted backend directories are retained; a call interrupted before recording
its response may be repeated, and unfinished validation/evaluation workers may
run again. Published evaluation failures remain recorded as failures.

The controller freezes its best search candidate and evaluates it on 32 separate
reset/policy seeds by default. Configure `heldout_episodes` (zero disables this
final check). The final publication is available as `result.heldout_evaluation`
and never enters proposal feedback or candidate selection. Distinct seeds are a
basic held-out check, not proof of generalization to different task distributions.

## Reward comparison and shaping

`EvaluationConfig.horizon=None` resolves to `training.horizon` in the bound
runner before worker dispatch. An explicit horizon still overrides it. Discount
remains explicit (`1.0` by default); choose the task's discount for discounted
returns, especially for shaped rewards. Individual and global episode-hook
updates use scientific trajectory buffers, including pre-action observations,
actions, alive masks, life IDs, compact critic features, and episode boundaries.
Symbolic policies have no learned values or action likelihoods; reward hooks must
not depend on those trainer-specific quantities.

Reports preserve full configured rewards and per-term returns. The separate
`episode_diagnostics` values preserve task-provided terminal measurements without
changing selection returns. Reports include per-episode values, finite-value
summary statistics and missing counts; invalid measurements are JSON null.
The separate
`training_reward_means` values match the trainer's per-environment averaging:
global reward over rollout time, individual reward over pre-action alive cell-time.
Raw individual episode sums still sum all slots, preserving the existing report
semantics. Compare identical horizons, task settings, schedule step, and reward
reductions when comparing symbolic and trained policies.

Use `EvaluationConfig(excluded_reward_terms=("auxiliary_shaping",))` to subtract
those configured, weighted term contributions **only from the selection score**.
The controller tells the design model the stream, reducer, horizon, discount, and
exclusions. Unknown term names fail evaluation. Nothing is inferred from names:
the current provider API does not label shaping. A term combining base reward and
shaping cannot be split by this switch; its provider must expose them separately.
For example, dropping the entire relay correlation term would also drop its
terminal objective. Full reward reports remain available for training comparison.

Subprocess stdout/stderr capture is bounded while reading; output exhaustion or
timeout terminates the process group. Token/tool-count thresholds remain usage
warnings rather than a new budget scheduler.

## Generated policy contract

Every controlled cell type has a pure single-cell function taking only that
cell's observation and TF vectors. It returns configured named action heads:

```python
import jax.numpy as jnp

TASK_CONTEXT_DIGEST = "sha256:..."

def policy_A(obs, tf):
    return {"sec_release": jnp.zeros((1,), dtype=obs.dtype)}

POLICIES = {"A": policy_A}
```

The trusted adapter applies `jax.vmap` across cells and environments, fills
omitted heads with neutral values, owns lifecycle sampling, and packs actions
in BioMARL's canonical order. Generated functions never receive multiple
cells' dynamic inputs in one invocation. The environment owns configured static
overrides and clipping.

The provider-facing structured schemas represent per-type summaries and
rationales as strict arrays of records such as
`{"type_name": "A", "rationale": "..."}`. This avoids dynamic JSON object
keys that strict structured-output providers cannot validate. The parser turns
those arrays back into type-keyed mappings in persisted policy artifacts.

## Sandbox/worker deployment contract

`OCISandboxBackend` maps five fixed profiles to Docker- or Podman-compatible
containers. Image references should be immutable digests.

- `proposal_codex` contains the Codex executable and source-reading utilities,
  but no runnable BioMARL/JAX environment or `uv`. It receives one curated,
  instruction-free source bundle rather than the complete BioMARL and task
  checkouts. Feedback-conditioned calls additionally receive the curated
  prior-results snapshot at `/prior-results`, read-only. Its externally
  configured network must restrict egress to the model provider. It receives
  the API key only as a backend-managed secret.
- `proposal_codex_analysis` has the same mounts, provider-only network,
  read-only Codex sandbox, and secret boundary as `proposal_codex`, plus a
  minimal analysis runtime for read-only JSON/JSONL calculations. Its image
  must provide `/analysis-bin/python3` and the fixed
  `biomarl.utils.trajectory.load_trajectory()` loader for trusted,
  manifest-listed renderer archives, but must not mount task
  inputs or policy/evaluation entrypoints.
- `proposal_codex_workspace` receives one ephemeral writable mount containing
  copied BioMARL source and exact variant execution inputs. Codex uses
  `--sandbox workspace-write`; all other host paths remain outside that
  writable root. The image needs BioMARL's Python dependencies, but no live
  checkout, live task root, evaluation credentials, or container-engine socket.
- `policy_validate` contains Python, JAX, BioMARL's symbolic policy adapter,
  and `/runtime/identity.json`; it receives only policy source, the generated
  interface, and a fresh output directory. It has no network or credentials.
- `policy_evaluate` contains the exact BioMARL runtime and dependencies plus
  `/runtime/identity.json`; it receives task inputs, a sealed candidate, and a
  fresh output directory. It has no Codex binary, network, or credentials.

The worker image identity file is JSON:

```json
{
  "framework_digest": "sha256:...",
  "environment_id": "env-...",
  "image_digest": "sha256:..."
}
```

The evaluator rejects an image whose framework or environment identity differs
from the immutable variant. Container roots are read-only, `/scratch` is a
bounded tmpfs, inputs are read-only bind mounts, and only `/outputs` is
writable. The backend-neutral schemas are `SandboxLaunchSpecV1`,
`SymbolicWorkerRequestV1`, and `SymbolicWorkerResultV1` in `protocol.py`.

`SubprocessSandboxBackend` exists only for trusted local tests. It records
`isolation=false`; production evaluation refuses it unless the caller opts in
explicitly.

## Local-process worker mode (no Docker/Podman)

`LocalProcessBackend` runs the same profile requests as ordinary local
subprocesses. It requires no Docker/Podman images or provider-only container
network:

```python
local = LocalProcessBackend(
    secrets={"CODEX_API_KEY": codex_api_key},
)
backend = CodexExecBackend(proposal_run=run, sandbox_backend=local)

summary = summarize_task(context, backend, SummaryConfig(), proposal_run=run)
batch = propose_symbolic_policies(context, summary, backend, ProposalConfig())
sealed = validate_and_seal_proposals(
    batch,
    context,
    local,
    ValidationConfig(),
)

# Keep this as a later, separate invocation even in local-process mode.
publication = evaluate_sealed_proposals(
    load_proposal_run(binding, run.proposal_run_id),
    [item.candidate_id for item in sealed if item.status == "sealed_valid"],
    EvaluationConfig(),
    local,
    allow_nonisolated=True,
)
assert publication.comparison["execution"]["isolation"] is False
```

To use an existing logged-in Codex installation instead of an explicit API
key, construct `LocalProcessBackend(codex_home="~/.codex")` and construct
`CodexExecBackend(..., secret_refs=())`.

Every curated `codex exec` invocation still uses Codex's `--sandbox read-only`
mode. Full-workspace calls use `--sandbox workspace-write`, limited to their
ephemeral copied workspace. This option changes only the outer worker launcher:
generated-policy validation and evaluation run as ordinary local subprocesses
instead of in the configured Docker/Podman images.

Proposal source addressing is identical in OCI and local-process modes. The
working directory contains only `framework/...` and `task/...` files selected
by `context/source_manifest.json`. Every entry has a stable `source_id` and a
relative `access_path`; model responses return source IDs rather than host or
container paths. This avoids local-mode path translation inside prompts and
prevents checkout-level `AGENTS.md` instructions from affecting these focused
model calls. Local-process mode copies the curated bundle beneath its fresh
per-call scratch directory, and Codex uses `--skip-git-repo-check`, so it cannot
discover instructions from a parent Teloscope checkout.

Prior-result addressing is also portable: prompts start at
`../prior-results/manifest.json` from the curated source working directory.
Local-process mode copies that snapshot to a scratch sibling so the same path
works without exposing the enclosing task or repository. Unlike the OCI
proposal image, local-process mode cannot make the no-execution boundary an OS
security guarantee; the prohibition on new rollouts is prompt-level there,
while Codex's own sandbox remains enabled. Full-workspace prompts use
`../../prior-results/manifest.json` from the copied framework directory.

For analysis-capable local calls, `analysis-bin/python3` is a small launcher for
the exact configured Python executable. Its venv path is deliberately not
resolved to a base interpreter. The backend installs a scratch `.zprofile` that
restores this launcher after login-shell startup and preflights a bare
`python3` import through the same `-lc` boundary used by Codex tools. Prompts
also name the stable relative launcher path explicitly. Full-workspace calls
additionally verify that `biomarl` imports from the copied framework rather
than the live checkout. OCI analysis images must expose the corresponding
absolute `/analysis-bin/python3` launcher.

Consequently, this mode is intentionally unsafe for untrusted generated policy
source. Those policy-worker subprocesses have the host user's filesystem and
network authority. Mount modes, network policy, CPU/memory/PID limits,
read-only roots, and runtime-image identity are recorded requests but are not
OS-enforced. Only wall timeout and captured-output limits are enforced locally.
Model secrets are placed only in the proposal Codex process environment, not
policy-worker environments, but local filesystem access means that is not a
security guarantee. Evaluation artifacts and worker results record
`isolation=false` and `identity_source=local-process-nonisolated`.

Raw Codex JSONL is stored once in `events.jsonl`. `launch.json` and
`response.json` contain compact metadata plus artifact paths and digests rather
than embedding duplicate stdout/event streams.
