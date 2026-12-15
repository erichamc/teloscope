# Status Markers

## Error Patterns

- `Traceback`, `Exception`, `ERROR`, `FATAL`, `AssertionError`
- `LexerNoViableAltException`, `Error executing job`
- `Killed`, OOM/CUDA OOM, segmentation fault
- Slurm step failures, NCCL failures

Reconcile log markers with one scheduler snapshot per cycle. `FAILED`,
`CANCELLED`, `TIMEOUT`, `OUT_OF_MEMORY`, `NODE_FAIL`, and nonzero scheduler exit
codes are terminal failures even when no `runner_summary.json` was written.

## Completion Evidence

Use a combination of task-rooted signals:

- `<OUTPUT_ROOT>/logs/runner.<TS>.log` records all expected submitted indices without fatal markers.
- Every `<OUTPUT_ROOT>/multirun/<TS>/<idx>/runner_summary.json` reports terminal success.
- Every `<OUTPUT_ROOT>/multirun/<TS>/<idx>/runner_job.json` binds the Hydra job
  number to its Slurm job, array, and task identities.
- Every expected worker log exists; parse all indices rather than only `0`.
- Registry `runs[]` records artifact paths and terminal status.
- Scheduler accounting reports successful terminal state and exit code for the
  job and Python step.
- When W&B is enabled, use the W&B path recorded by `RUN_SUMMARY`; do not glob a shared BioMARL `wandb/` directory.

## Missing Indicators

- The task-owned launcher log is absent or empty after startup time.
- One or more expected indices never appear below `<OUTPUT_ROOT>/multirun/<TS>/`.
- Queue state is empty and index coverage does not increase for the configured consecutive checks.

Human labels may repeat across workspaces. Always match `workspace_id`, `submission_id`, `TS`, and the registry-provided output root.

The Hydra job's `.hydra/config.yaml`, `runner_job.json`, artifact metadata, and
saved effective config are complementary execution evidence. The artifact's
`runtime_provenance.execution_capsule` must reproduce the reviewed manifest,
bundle, config, executed-config, and environment identities. Do not treat a
launcher-only snapshot as the complete scientific provenance record.
