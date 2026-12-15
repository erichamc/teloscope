---
name: hpc-poller
description: Check a Teloscope training job on a remote GPU or Slurm cluster. Use the job ID and log for the onboarding job, or a deployment or wave registry for a batch. Use hpc-launcher to prepare a launch.
---

> In this repository the BioMARL checkout is the `framework/` folder. Commands and paths below are written from inside it unless they say otherwise. Task capsules are the `tasks/<task>/` folders beside it, and the paper's figure code is in `paper/`.

# HPC Poller

## Identify the job first

Reuse the site and job information from the tour or launcher. Ask for the
missing identifier when necessary. Preserve the distinction between a single
status check and a request to monitor through completion.

- **Dedicated GPU host.** Check the confirmed host, session, exact output
  folder and training summary. A disconnect does not establish completion.
- **Slurm starter job.** Follow the job ID and `teloscope-first-JOB_ID.log`
  using `docs/compute.md` in the Teloscope root. Match the summary under
  the printed job directory with the artifact and scheduler state. If the
  user wants the result, fetch only the agreed output and show the replay.
  The starter has no registry. Do not use the batch fetch commands for it.
- **Deployment or wave.** Use the exact fetched registry and local profile
  returned at handoff. Confirm the site's host and output roots match the
  submission before any remote check. Follow the workflow below. A local
  plan without submission is not an active job.

## Batch monitoring

Work from `framework/` using `../.venv/bin/python`. Use the deployment or
wave registry, or a task-level registry when that is the recorded path.
Keep the selected config path explicit even if the default site changes.
The profile needs `username@host-or-alias` in `hpc.ssh_host` to identify the scheduler user.
Read the registry's `workspace.output_root`, `workspace_id`, `submission_id`,
per-entry `ts`, `log_path`, and `expected_run_count`. The BioMARL checkout
contains the generic check script; task-owned logs, sweeps, summaries,
artifacts, and W&B data live below the output root.

Treat `TS + idx` as early run identity and enrich registry entries from structured `RUN_SUMMARY` records. For multiruns, require full expected index coverage; index `0` is never representative.
Variant-indexed registries append status transitions to
`variants/<variant-id>/events.jsonl` during merge. Do not copy those mutable
events into the scientific input manifest.

## Inputs

- `RUN_REGISTRY_PATH`: task-owned registry.
- `FETCHED_DIR`: task-owned `<TASK_ROOT>/launches/<VARIANT_ID>_fetched/`
  evidence directory.
- `HOST`: from the matching ignored local HPC config. Derive the remote user
  from this value; never hard-code an account or home path in tracked skill,
  request, or registry data.
- `LOCAL_PROBE_SCRIPT`: the current BioMARL
  `scripts/check_run_logs.sh`; each fetch plan stages this read-only script
  under the submission-namespaced remote probe directory and invokes it with
  `bash`. Do not depend on a synchronized remote BioMARL checkout.
- `REMOTE_OUTPUT_ROOT`: `registry.workspace.output_root`.
- `EXPECTED_RUN_COUNT`, `TS`, and `LOG_PATH`: from each registry entry.
- `MAX_MINUTES`: bounded poll duration.
- `CHECK_INTERVAL_SECONDS`: `60`.
- `MISSING_STALL_CHECKS`: `3` unless explicitly changed.

Do not substitute a canonical/shared repository path for a registry-provided task output root.

## Default Registry Workflow

For each polling cycle:

1. Prepare a local, network-free fetch plan:

```bash
python scripts/check_run_registry_batch.py \
  --registry <RUN_REGISTRY_PATH> \
  --config <IGNORED_LOCAL_CONFIG> \
  --fetched-dir <FETCHED_DIR> \
  --prepare-fetch
```

2. Execute the emitted literal top-level `ssh`/`scp` commands sequentially and exactly as printed.
   The plan stages the current probe script before collecting task-rooted
   summaries, so older remote checkouts cannot silently change probe semantics.
3. Merge locally:

```bash
python scripts/check_run_registry_batch.py \
  --registry <RUN_REGISTRY_PATH> \
  --config <IGNORED_LOCAL_CONFIG> \
  --fetched-dir <FETCHED_DIR> \
  --merge-fetched
```

4. Capture one scheduler snapshot for all registry job IDs, reconcile it with
   launcher/worker/task-output evidence, persist the updated registry, and emit
   one heartbeat per active TS.
5. If any entry is nonterminal, wait exactly 60 seconds before beginning the
   next cycle. Do not add separate per-job scheduler queries between cycles.

The batch refresher reads `workspace.output_root` automatically and passes it to the remote check script. Prefer this workflow for repeated polling even for modest waves because it keeps network calls approval-safe and task evidence local.

## Terminal Evidence Fetch

After the registry merge marks every run in an entry `completed`, generate one
allowlisted terminal bundle instead of rediscovering and copying individual
paths:

```bash
python scripts/check_run_registry_batch.py \
  --registry <RUN_REGISTRY_PATH> \
  --config <IGNORED_LOCAL_CONFIG> \
  --fetched-dir <FETCHED_DIR> \
  --prepare-terminal-fetch
```

Execute the two emitted commands exactly: one SSH command stages the artifact,
worker/launcher logs, Hydra snapshot, effective config, runtime provenance,
checksum, and scheduler accounting in a task-owned output directory; one SCP
command downloads them. Then run the network-free finalizer (it does not need
the HPC config):

```bash
python scripts/check_run_registry_batch.py \
  --registry <RUN_REGISTRY_PATH> \
  --fetched-dir <FETCHED_DIR> \
  --finalize-terminal-fetch
```

The finalizer verifies the archive digest, safely extracts the preserved
task-relative paths under `remote/`, copies local-only variant/launch/evidence
records under `local/`, updates exact fetched paths in the registry, and writes
`terminal_fetch_manifest.json`. Do not probe remote paths for local-only
bookkeeping, fetch the same artifact through several SCP calls, or construct a
manual remote file manifest. One plan handles every completed entry in the
registry without path rediscovery.

## Diagnose one sweep

Use the probe path staged by this submission's fetch plan and the registry's
output root. The remote checkout may have a different script or none. Inspect
the task log and scheduler evidence for the specific job. Keep remote probes
read-only and request a fresh fetch plan for missing evidence.

## Status State Machine

- `failed`: the scheduler is terminal-failed, launcher or worker logs contain
  terminal fatal evidence, or a structured summary reports failure. Scheduler
  failure must not be reported as `running` merely because no summary exists.
- `completed`: every expected index has a terminal successful `RUN_SUMMARY` and
  artifact/summary evidence, and scheduler evidence does not contradict it.
- `missing`: expected indices remain absent, the user's queue is empty, and no new index appears for `MISSING_STALL_CHECKS` consecutive polls.
- `running`: any other nonterminal state.
- `inconclusive`: the bounded polling window expires without a terminal classification.

Scan the task-owned launcher log for fatal markers before waiting for worker
logs. The early healthy native-Hydra handoff marker is
`Submitit 'slurm' sweep output dir`. Each started worker writes
`runner_job.json` with its Hydra job number and Slurm job/array identities; the
probe uses those records to recover every submitted scheduler ID.

## Heartbeat

Emit once per completed cycle (the next cycle begins after the exact 60-second
wait while active):

```text
HEARTBEAT workspace=<WORKSPACE_ID> submission=<SUBMISSION_ID> ts=<TS> poll=<N> expected=<EXPECTED> present=<PRESENT> bm_ok=<BM_OK> queue_active=<yes|no> status=<STATUS>
```

If a delegated poller misses two heartbeat intervals, the parent must interrupt it and continue the same registry workflow directly until a replacement is healthy.

## Command Policy

- Use fetch-plan plus merge rather than letting local Python open SSH internally.
- Stage and invoke the plan's current read-only probe script; `hpc.repo_dir` is
  not an operational code-deployment contract.
- Execute emitted network commands sequentially.
- Do not write fetched probes into BioMARL; keep them beside the task registry.
- Do not infer roots from the human batch/config/run labels.
- If a literal SSH/SCP command fails with sandbox/network symptoms, retry the identical line on the unrestricted lane.
- Use a bounded agent wait, not a blocking shell loop.
- While active, fetch only small probes, scheduler snapshots, and bounded log
  tails. After terminal classification, use the generated terminal bundle once;
  do not issue per-file SCP commands.

## Output

Return task/workspace identity, registry path, and one concise line per TS with terminal state and evidence: launcher fatal markers, present/expected indices, queue state, structured summaries, artifact path, and any registry fields added.

At any point, `biomarl-experiment --task-root <TASK_ROOT> status --variant
<VARIANT_ID>` must recover the launch request, registry, events, runs, fetched
artifacts recorded in the registry, and assessment links without additional path
arguments.

## Resources

Read `references/status_markers.md` for terminal markers and task-rooted paths.
