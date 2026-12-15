---
name: biomarl-run-assessor
description: Assess BioMARL artifacts, metrics, and learned behavior against a task specification. Use only when the user explicitly asks to assess, interpret, judge, or compare run results; completed runs never trigger assessment automatically.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# Biomarl Run Assessor

## Explicit-only boundary (highest-priority contract)

Run only for an explicit assessment request. Polling, fetching, terminal run
completion, dev launch, and canonicalization do not imply assessment. Absence of
an assessment remains `not_requested`, not failed or approved. Persist and link
an assessment only when the user asks for durable assessment evidence; linking
does not change the variant's dev/canonical level.

## Overview
Assess BioMARL training outcomes by inspecting saved artifacts, reward trends, term-level reward metrics, and short policy rollouts to compare behavior against the original task specification.

## Inputs
- `TASK_ROOT`: task capsule containing the specification, provider package, manifests, and assessments.
- `ARTIFACT_PATH`: artifact directory, normally below `<TASK_ROOT>/runs/` or recorded in a task-owned run registry.
- `RUN_REGISTRY_PATH` (optional): preferred source for remote workspace/output roots, TS, and artifact paths.
- `VARIANT_ID` (optional): preferred lifecycle lookup key. Resolve it first with
  `biomarl-experiment status --variant <VARIANT_ID>`.

## Workflow

### 0) Locate and fetch task-owned artifacts

Prefer `RUN_REGISTRY_PATH`: read `workspace.output_root` and each terminal run's `artifact_dir`. Do not search or sync a shared BioMARL `wandb/` tree.
When `VARIANT_ID` is available, obtain that registry and its terminal artifact
paths from the status command instead of asking the operator for more paths.

Assess the local fetched paths returned by status. If a completed remote run has
not been fetched, hand it back to the HPC polling workflow's registry-derived
terminal fetch. That workflow stages one allowlisted archive and transfers it
with one `scp`; do not reconstruct per-file SSH/SCP commands in the assessor.
The host, task root, and staging root must come from the matching ignored HPC
config and registry rather than user-specific literals.

### 1) Locate the artifact directory from ARTIFACT_PATH
Use the input `ARTIFACT_PATH` (local or remote). Accept either a local artifact dir or a W&B run dir and normalize it into an artifact directory you can reference in later steps.

If `resolve_artifact_dir` raises `FileNotFoundError`, it usually means the path is one level too high (for example pointing at `.../wandb/<run_id>/files` instead of the actual artifact folder). In that case, pass the specific artifact subdirectory instead, such as `wandb/<run_id>/files/artifacts/<artifact_name>`, then re-run the resolver.

Run inspection from `<TASK_ROOT>/.biomarl-workspace/.venv` so task providers are available for reconstruction/replay. Metadata and saved arrays may be inspected without loading providers; policy rollout requires verified replay compatibility.

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python - <<'PY'
from biomarl.analysis.policy_probe import resolve_artifact_dir
path = "<ARTIFACT_PATH>"  # local path or remote path if running on the login node
artifact_dir = resolve_artifact_dir(path)
print(artifact_dir)
PY
```

### 2) Map type order and config expectations
Type order is defined by the experiment config saved in the artifact.

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python - <<'PY'
import json
from pathlib import Path
artifact_dir = Path("<ARTIFACT_DIR>")
cfg = json.loads((artifact_dir / "configs/experiment.json").read_text())
print("types:", list(cfg.get("types", {}).keys()))
PY
```

### 3) Check reward trends per type
Use `metrics_time_env.npz` and compare early vs late performance. Reward arrays are `[T, E, types]`.

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
artifact_dir = Path("<ARTIFACT_DIR>")
path = artifact_dir / "metrics/metrics_time_env.npz"
data = np.load(path)
reward = data["reward"]  # [T, E, K]
T, E, K = reward.shape
mean_env = reward.mean(axis=1)  # [T, K]
q = max(1, T // 4)
first = mean_env[:q].mean(axis=0)
last = mean_env[-q:].mean(axis=0)
slopes = [np.polyfit(np.arange(T), mean_env[:, k], 1)[0] for k in range(K)]
print("first_quartile", first)
print("last_quartile", last)
print("delta", last - first)
print("slope_per_step", slopes)
PY
```

### 4) Check term-level reward metrics (if present)
When term metrics are enabled, `metrics_time_env.npz` contains:
- `reward_term/<name>` for individual terms
- `global_reward_term/<name>` for global terms

```bash
<TASK_ROOT>/.biomarl-workspace/.venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
artifact_dir = Path("<ARTIFACT_DIR>")
path = artifact_dir / "metrics/metrics_time_env.npz"
data = np.load(path)
term_keys = [k for k in data.keys() if k.startswith("reward_term/") or k.startswith("global_reward_term/")]
print("term_keys", term_keys)
for k in term_keys:
    arr = data[k]  # [T, E, K] for individual terms, [T, E, K] for globals
    T = arr.shape[0]
    q = max(1, T // 4)
    mean_env = arr.mean(axis=1)
    first = mean_env[:q].mean(axis=0)
    last = mean_env[-q:].mean(axis=0)
    print(k, "delta", (last - first))
PY
```

### 5) Probe learned actions with a short rollout
Use a short rollout (8-32 steps) to compute average action rates per type. This is the most direct check for whether the policy learned the intended behavior.

Notes:
- Build the policy using the metadata in `metadata.json` so the architecture matches saved params.

```bash
JAX_PLATFORMS=cpu <TASK_ROOT>/.biomarl-workspace/.venv/bin/python - <<'PY'
import numpy as np
import jax
from biomarl.utils.io import load_training_artifact
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.trajectory import run_trajectory
from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.agents.policies.packer import unpack_actions

artifact_dir = "<ARTIFACT_DIR>"
art = load_training_artifact(
    artifact_dir,
    load_params=True,
    load_train_state=False,
    compatibility_level="replay",
)
art.require("replay")
policy_meta = art.metadata.get("extra", {}).get("policy", {}) or {}
policy_kind = str(policy_meta.get("kind", "generic")).lower()
if policy_kind not in {"generic", "genericpolicy"}:
    raise SystemExit(
        f"Policy kind {policy_kind!r} is not in this BioMARL release; "
        "replay this artifact with its recorded framework revision."
    )
params_meta = policy_meta.get("params") or {}

env = BioMAREnv(art.experiment_config)

# Build matching policy module per type
activation_mode = str(params_meta.get("activation_mode", "mlp")).lower()
rate_cap = float(params_meta.get("rate_cap", 10.0))

def policy_ctor(env, tname: str):
    ts = env.type_static[tname]
    dims = dict(ts.action_dims)
    move_dim = int(dims.get("vel", 0))
    return GenericPolicy(
        dims=dims,
        tf_dim=int(ts.tf_dim),
        rec_dim=int(ts.R),
        move_dim=move_dim,
        spatial_dim=int(ts.D),
        activation_mode=activation_mode,
        receptor_gate=bool(params_meta.get("receptor_gate", False)),
        rate_cap=rate_cap,
        rec_activation_hidden=tuple(params_meta.get("rec_activation_hidden", [32, 32])),
        policy_hidden=tuple(params_meta.get("policy_hidden", [256, 256])),
        value_hidden=tuple(params_meta.get("value_hidden", [128, 128])),
        vmax=float(params_meta.get("vmax", ts.vmax)),
    )

traj = run_trajectory(
    env,
    steps=16,
    policy_ctor=policy_ctor,
    policy_params=art.params_by_type,
    rng=0,
    deterministic_birth_death=True,
    record_rewards=False,
)

per_type_dims = {t: dict(env.type_static[t].action_dims) for t in env.types}
per_type_move = {t: int(per_type_dims[t].get("vel", 0)) for t in env.types}
keys = ("sec_prod", "field_endocytosis")  # customize per task
series = {t: {k: [] for k in keys} for t in env.types}

for step_actions in traj.actions:
    for t in env.types:
        act = step_actions.get(t)
        if act is None:
            continue
        comps = unpack_actions(act, per_type_dims[t], per_type_move[t], move_key="vel")
        for k in keys:
            if k in comps:
                series[t][k].append(float(np.asarray(comps[k], dtype=np.float32).mean()))

for t in env.types:
    for k in keys:
        vals = np.asarray(series[t][k], dtype=np.float32)
        if vals.size:
            mid = vals.size // 2
            first = float(vals[:mid].mean()) if mid else float(vals.mean())
            last = float(vals[mid:].mean()) if mid else float(vals.mean())
            print(t, k, "mean", float(vals.mean()), "first_half", first, "last_half", last)
PY
```

### 6) Interpret against the task spec
Compare the measured trends to the original specification:
- Reward should increase for types intended to be positively reinforced; decrease (or stay negative) for penalized types.
- Term-specific rewards should move in the direction implied by the objective (e.g., a term targeting secretion should rise for the rewarded type).
- Action rates should reflect the desired behavior (e.g., higher `sec_prod` for secreting agents, higher `field_endocytosis` for scavenging agents).

When evidence is mixed, report it explicitly and recommend longer rollouts or multiple seeds.

### 7) If behavior is not learned, generate hypotheses and adjustments
Use the observed reward trends, term metrics, and action rollouts to form likely causes and specific changes.

Common hypotheses based on evidence patterns:
- Rewards flat or noisy for all types. The reward signal may be too weak or too sparse. Increase term weights, reduce competing penalties, or add shaping terms.
- One type improves while another stays near zero. The reward structure may be asymmetric or dominated by a shared field. Consider type-specific weights, normalization, or separating fields per type.
- Term metrics are flat while total reward moves. The agent may be exploiting a different term or a bug in term setup. Verify reward term names and scopes, and confirm term metrics exist.
- Actions stay low or saturate. The policy may be capped or the observation signal is insufficient. Check action caps, increase entropy, or add observables tied to the target behavior.
- Actions move opposite to the objective. The reward sign could be flipped or the policy is compensating for survival/death dynamics. Check reward signs, survival incentives, and birth/death settings.
- Global reward configured but two-stream weights are nonzero without `scope: global`. Either set `wG=0` or add global-scoped terms.

Suggested changes should tie directly to what was observed in metrics and rollouts.

## Output
Provide a concise report with:
- Task/workspace identity, artifact path, and framework/task/provider provenance summary
- `inspect`, `reconstruct`, `replay`, and `resume` compatibility, with reasons for any false state
- Reward trend summary per type (first/last quartile + slope)
- Any term-level reward trends (`reward_term/*`, `global_reward_term/*`)
- Action behavior summary from the short rollout
- A clear verdict on whether the task appears learned
- If not learned, hypotheses and concrete next-step adjustments linked to the observed evidence
- Save a durable assessment under `<TASK_ROOT>/assessments/` when operating inside an experiment cycle; keep generated bulk analysis under ignored task-owned output until explicitly promoted.
- Link the durable report to every assessed variant so one status lookup finds
  paired or shared reports without relying on filename conventions:

```bash
biomarl-experiment --task-root <TASK_ROOT> link-assessment \
  --variant <VARIANT_ID> \
  --assessment assessments/<REPORT>.md
```
