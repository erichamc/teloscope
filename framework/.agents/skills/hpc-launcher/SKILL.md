---
name: hpc-launcher
description: Set up a user's Slurm site and prepare or submit Teloscope task variants with the remote batch launcher. Use the tour for a first local run, dedicated GPU host or simple allocation. A setup or dry-run request ends before submission.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# HPC Launcher

## Pick up the user's compute setup

For setup, changing sites, or a new user's first batch, follow [site setup](references/site_setup.md).
It contains a local planning example from the Teloscope root. Reuse
answers from the tour and the selected ignored profile. Ask only about missing
settings. Keep personal site values in the ignored file, never in the skill.
For a simple Slurm job or dedicated GPU machine, use the matching branch of
`docs/compute.md` at the Teloscope root. Those jobs have no variant registry.

For batch work, distinguish **plan** from **submit**. Unless a submission has
been authorized, finish at `transport_planned` and show the proposed resources,
remote destinations and any unverified requirements. Transport and finalization
instructions below apply to authorized launches. If a user changes their mind
about the machine, regenerate the resource plan before sending anything.

Except in the linked site setup guide, the commands below assume `framework/` and the workspace environment. Use
`../.venv/bin/biomarl-experiment` or `../.venv/bin/python` there. Use absolute
paths for task, framework and selected profile. Pass the exact profile and the
returned deployment or wave registry, including its submission identity, to
the poller. Keep a site-specific profile associated with its original jobs.

## Launch policy

Default to one-shot `dev` deployment. Stage exact current config/task/framework
bytes into content-addressed caches, build or reuse the disposable remote
overlay, submit, and return one registry. Do not require `hpc.json`, a refreshed
framework lock, a private local environment, plausibility review, notebook,
assessment, or an HPC-bound child variant.

Use canonical artifacts only when the user explicitly requests a canonical
launch, and then verify the manifest/blobs rather than substituting current
source. Accelerator type/model is deployment metadata, never canonical
identity. For variants across tasks, create one wave payload with exactly four
visible top-level operations and one authoritative registry.

## Operating Contract

Use the locally generated, executable `launch_payload.pyz` as the login-node
controller. It contains the typed request, one digest-verified task capsule per
dev variant (or retained canonical blobs), and only the small operational
controller implementation. Execute it with the configured login-node controller
Python; it builds or reconstructs the requested worker overlay before deriving
the worker executable.

- `REMOTE_CONTROLLER_PAYLOAD`: submission-namespaced staged
  `launch_payload.pyz`; it is independent of every remote Git checkout.
- `REMOTE_TASK_ROOT`: independently copied task capsule and the root of every
  path named by its immutable manifest.
- `REMOTE_BASE_ENVIRONMENT_ROOT`: immutable ordinary `uv` environment selected
  by platform, Python, accelerator, and lock digest.
- `REMOTE_ENVIRONMENT_ROOT`: immutable runtime overlay selected by base,
  BioMARL wheel, and task wheel digests. It must expose executable
  `bin/biomarl-train`.
- `REMOTE_OUTPUT_ROOT`: submission-owned output below an allowlisted output
  store, separate from cached task inputs.
- `WORKSPACE_ID`: deployment/cache identity; it does not create a scientific
  variant identity.

The payload carries the locally validated root policy, revalidates all paths on
the remote host, imports only digest-matching missing immutable task files,
validates the manifest, inventory, bundle, config, and environment digests, and
derives the worker as
`<REMOTE_ENVIRONMENT_ROOT>/bin/biomarl-train`; and hands the typed override argv
to native Hydra multirun. Importing the controller must not import JAX.

The normal operator-facing artifacts are the deployment/wave-owned
`launch_request.json`, generated `launch_payload.pyz`, and `run_registry.json`.
`prepared_submission.json` and request-only transport remain legacy
compatibility inputs, not part of the normal typed launch path.
Mutable paths are namespaced by workspace, submission, Hydra sweep timestamp,
and job number. Human labels remain metadata.

## Readiness state machine

Treat dev readiness as three states:

1. `ready`: the current dev variant passed mechanical preparation; it is not
   pre-bound to an environment and makes no rerun guarantee.
2. `request_prepared`: the one-shot deployment request exists for composition
   into a larger wave.
3. `transport_planned`: the executable payload and four literal operations are
   ready.

Never edit `variant.json` or `capsule.json` to change deployment paths. A
macOS/Linux or CPU/CUDA difference belongs in the deployment record; do not
derive a scientific child variant.

Use one resumable command for both cold and warm paths:

```bash
biomarl-experiment --task-root <TASK_ROOT> deploy-hpc \
  --variant <SCIENTIFIC_VARIANT_ID> \
  --framework-root <FRAMEWORK_ROOT> \
  --local-config <LOCAL_CONFIG_PATH>
```

- On `transport_planned` for an authorized submission, execute the four operations, then run the reported
  finalize command for the unchanged source variant.
- If remote overlay construction fails, rerun the identical controller
  operation. Temporary builds are cleaned automatically and verified cache hits
  are reused; do not patch machine records or invent replacement roots.

## Inputs

- `LAUNCH_REQUEST_PATH`: a deployment-owned request below
  `<TASK_ROOT>/variants/<VARIANT_ID>/deployments/`, or the one authoritative
  multi-task wave request.
- `RUN_REGISTRY_PATH`: the matching deployment/wave registry.
- `LOCAL_CONFIG_PATH`: ignored HPC config defining `hpc.ssh_host`,
  `hpc.repo_dir`, `hpc.uv_bin`, and the
  allowed `hpc.capsule_roots`,
  `hpc.environment_roots`, and `hpc.output_roots`. Environment provisioning may
  additionally use `hpc.uv_cache_dir` and `hpc.base_environment_store`.

Use the typed entry shape:

```json
{
  "schema_version": 2,
  "workflow_level": "dev",
  "experiment_slug": "my_task",
  "wave_label": "baseline_s512",
  "batch_id": "human_readable_label",
  "workspace": {
    "workspace_id": "my-task-worker-01",
    "task_root": "/remote/workspaces/my-task-worker-01/task",
    "local_task_root": "/local/telescope/tasks/my-task",
    "framework_root": "/remote/workspaces/my-task-worker-01/framework-pinned",
    "environment_root": "/remote/workspaces/my-task-worker-01/environments/env-<digest>",
    "environment_id": "env-<digest>",
    "output_root": "/remote/workspaces/my-task-worker-01/task/runs"
  },
  "entries": [
    {
      "config_id": "baseline_s512",
      "variant_id": "baseline_s512",
      "capsule": {
        "root": "/remote/workspaces/my-task-worker-01/task",
        "manifest_path": "variants/baseline_s512/capsule.json",
        "manifest_digest": "sha256:<digest>",
        "config_path": "variants/baseline_s512/resolved_runner.yaml",
        "config_digest": "sha256:<digest>",
        "environment_root": "/remote/workspaces/my-task-worker-01/environments/env-<digest>",
        "environment_id": "env-<digest>",
        "output_root": "/remote/workspaces/my-task-worker-01/task/runs"
      },
      "hydra_overrides": [
        "hydra/launcher=submitit_biomarl",
        "run.seed=0,1",
        "run.name=my-task-baseline-s512-seed${run.seed}"
      ],
      "expected_run_count": 2,
      "preferred_gpu_type": "nvidia_h200",
      "allow_queue_if_full": true
    }
  ]
}
```

`hydra_overrides` is an argv array, not a shell string. The controller accepts
scientific and ordinary training overrides but allowlists controller-sensitive
Hydra launcher keys. It rejects executable fields, `runner_config_file`,
`experiment_file`, `run.artifact_root`, launcher targets/setup, and output-dir
redirection.

## W&B run naming

Read `references/wandb_run_naming.md` before a W&B-enabled launch.

## Preflight

Before transport:

1. Validate the task manifest, resolved config, declared inputs/providers, and tracked asset
   digests.
2. Run `biomarl-experiment --task-root <TASK_ROOT> verify --variant <ID>` and
   reject stale fingerprints or capsule validation errors.
3. Confirm capsule, environment, and output paths are absolute and under the
   controller's configured roots.
4. Confirm the requested environment/base/cache roots and source-qualified
   identity. The remote controller builds or reuses and verifies the overlay.
5. Inspect the exact parent and normalized diff. Invoke
   `experiment-plausibility` only when the user explicitly requested it; record
   `plausibility: skipped_small_diff` only within such a requested review for a verified seed/resource/ordinary
   training/logging/checkpoint-only child.
6. Confirm the typed capsule manifest covers the resolved config and every
   runtime input, and that manifest, bundle, config, and environment identities
   agree with the request.
7. Confirm the generated controller payload is executable with the configured
   controller Python; do not require the not-yet-built worker environment.
8. Confirm every W&B-enabled entry has an effective `run.name` that satisfies
   the W&B run-naming contract above after Hydra interpolation.

For a cold task/location, use the `deploy-hpc` state machine above. Keep the
`uv` cache and shared base store on the same configured filesystem. Build a
base only on a base-identity miss and an overlay only on a local-package-digest
miss.
Overlay installation must use the workspace builder's explicit package inputs
with enclosing uv configuration and source interpretation disabled. If uv
diagnoses an unrelated parent workspace member while building an overlay,
treat the workspace controller as stale or bypassed; do not add
catalog-specific exclusions as an HPC fix.
The deployment planner invokes `biomarl.workspace` from the staged exact
framework snapshot through the configured controller Python. Do not assume an
environment contains `bin/biomarl-workspace`; the workspace contract guarantees
only `bin/python` and `bin/biomarl-train`.

## Workflow

For one mechanically ready dev variant, prepare the explicit boundary:

```bash
biomarl-experiment --task-root <TASK_ROOT> deploy-hpc \
  --variant <VARIANT_ID> \
  --framework-root <FRAMEWORK_ROOT> \
  --local-config <LOCAL_CONFIG_PATH>
```

For variants across tasks, use one wave boundary. Do not run the four transport
operations once per task or variant:

```bash
biomarl-experiment --task-root <TASK_ROOT> launch-wave \
  --task-variant <TASK_A>:<VARIANT_A> \
  --task-variant <TASK_B>:<VARIANT_B> \
  --framework-root <FRAMEWORK_ROOT> \
  --batch-id <BATCH_ID> \
  --local-config <LOCAL_CONFIG_PATH>
```

This verifies every variant, composes their typed entries into one wave request,
plans the four transport operations once, and identifies one registry for
polling with task-local lifecycle links.

For manual inspection, print the same direct request plan without persisting a
prepared payload:

```bash
python scripts/hpc_launch_batch.py print-submit-command \
  --request <LAUNCH_REQUEST_PATH> \
  --registry <RUN_REGISTRY_PATH> \
  --local-config <LOCAL_CONFIG_PATH>
```

The result must contain exactly four literal top-level operations per batch, in
order:

1. SSH to create the fixed staging directory.
2. SCP the executable launch payload to that directory.
3. SSH to execute that payload's `remote-submit` with the configured controller
   Python; the controller creates or reconstructs the worker overlay.
4. SCP the atomically written registry back to the variant.

For an authorized submission execute those lines sequentially and exactly as top-level operations. Do not
pass `--execute` to `biomarl-experiment` or `biomarl-workspace`; embedded
network execution is disabled so the workflow stays within the existing narrow
`ssh`/`scp` approvals and does not request broader privilege escalation.

After the fourth line fetches the registry, use the plan's `finalize_command`
with the workspace executable. Preserve the full `--deployment` identifier
for one-shot dev deployments or the returned `--wave-root` for a wave.
Quote local paths with spaces. A variant ID alone may refer to another launch.

Then hand the registry to `hpc-poller`.

## Critical Command Policy

- Keep every network action as a literal one-line top-level `ssh` or `scp`
  call. Do not wrap SSH in Python, prepend shell setup, use local redirection,
  merge lines, or add control operators.
- Do not use the disabled `hpc_launch_batch.py submit` path.
- Do not hand-build worker, Submitit, `setsid`, or Slurm commands.
  `remote-submit` derives the worker and native Hydra handoff.
- Login-node submission executes the self-contained payload with the configured
  controller Python. Worker training uses the verified task overlay's
  installed runner and must not invoke `uv`, sync, or install packages.
- Never import operational controller code from the reviewed scientific
  framework checkout. Controller startup must not use `uv run`; independent
  batches otherwise can race while `uv` inspects or cleans a shared environment.
- Treat the native-Hydra Submitit success marker as the completed handoff. Once
  the controller has checked for recognized failure evidence and observed that
  marker, return the registry immediately. Do not wait for the Hydra launcher
  process to exit: it may remain attached for the lifetime of queued/running
  Slurm jobs.
- Expect launcher logs at `<REMOTE_OUTPUT_ROOT>/logs/runner.<TS>.log`, Hydra
  jobs at `<REMOTE_OUTPUT_ROOT>/multirun/<TS>/<idx>`, and artifacts below
  `<REMOTE_OUTPUT_ROOT>/artifacts`.
- For typed GPU GRES, let the controller set matching
  `hydra.launcher.additional_parameters.gres` and null
  `hydra.launcher.gpus_per_node`.
- For CPU jobs with more than one CPU, let the controller inject
  `hint=nomultithread`; the worker sets CPU-thread defaults from the composed
  config and Slurm allocation.
- A typed GPU needs the site probe described in the setup reference. Probe availability once per batch. If `allow_queue_if_full=true`,
  queue on the requested type even when currently full.

## Hydra Command Rules

- Hydra owns comma-sweep expansion and native Submitit launch.
- Prefer overrides for disposable screens; save a named task YAML when a
  variant becomes scientifically meaningful.
- Prefix a new key with `+` when it is absent from the selected config.
- Set `run.name` explicitly according to the W&B run-naming contract; do not put
  `hydra.job.num` in it.
- Set `compute.num_envs` explicitly for Slurm runs.
- Keep nested/free-text quoting out of override argv items when possible.

## Failure Handling

- If a literal `ssh`/`scp` line fails with sandbox or network symptoms, retry
  that identical line on the unrestricted lane.
- If submission partially succeeds, retain the registry and relaunch only
  missing entries with a new `submission_id`.
- If SSH session saturation occurs, stop new submissions until launcher
  sessions drain.

## Output

Return task/workspace roots and identity, request and registry paths, and one row
per entry with `config_id`, `ts`, task-owned log path, expected count, selected
environment/GPU, capsule/config digests, and launch status. Report corrections
and hand the registry to `hpc-poller`.

## Resources

Read `references/runner_commands.md` when converting legacy examples to typed
capsule entries.
Read `references/wandb_run_naming.md` for W&B-enabled launches.
