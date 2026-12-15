# W&B run naming

Set `run.name` explicitly for every W&B-enabled launch. BioMARL uses
`logging.wandb.run_name` when explicitly set and otherwise sends `run.name` to
W&B, so prefer `run.name` as the single human-facing label.

Build the name as `<task>-<variant-or-base>-<details>`:

- Use the shortest unambiguous lowercase task slug, for example
  `core-shell-assembly-core-shell` rather than the full task ID.
- Use the immutable variant label. Use `base` only when the canonical config is
  unchanged.
- Add only details needed to distinguish peers, normally one to three compact
  tokens such as `s512`, `fp32`, `lr3e5`, `h200`, or `rep2`.
- For a seed sweep, suffix `seed${run.seed}`. Use the scientific seed, never
  `hydra.job.num`.
- Normalize to lowercase ASCII letters, digits, and hyphens. Omit timestamps,
  full UUIDs/digests, prose, and redundant task or variant text.
- Keep the resolved name at or below 80 characters. Retain task and
  variant-or-base identity when shortening.

Examples:

- Unchanged base: `core-shell-assembly-core-shell-base-s512-seed3`
- Named variant: `core-shell-assembly-core-shell-noadh-s512-seed3`
- Precision screen: `pop-ratio-fp32-lr3e5-seed0`

Before transport, inspect the fully composed config and require the effective
name to be non-default, no longer than 80 characters, and consistent with the
task, variant/base status, and differentiating run details. Treat W&B's run ID
as the machine identity; put full hypotheses and provenance in task-owned
records.
