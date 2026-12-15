# Task Workspace Runner Requests

## Sources

Prefer, in order:

1. The selected deployment’s `launch_request.json` and the variant’s `capsule.json` and
   `resolved_runner.yaml`.
2. A packaged namespaced choice plus explicit Hydra overrides during local
   authoring.
3. A task-owned config under `<TASK_ROOT>/configs/` before variant preparation.
4. Retained history only as evidence to revalidate before reuse.

Do not create task research command files in BioMARL or copy task YAMLs into its
configuration tree.

## Typed Shape

Variant preparation resolves the scientific config and writes a capsule
manifest. A launch entry names that manifest and config by task-relative path
and digest, names a verified environment identity/root, names a task-owned
output root, and carries Hydra overrides as separate argv items.

The controller derives this command; operators do not author it:

```text
<ENVIRONMENT_ROOT>/bin/biomarl-train --multirun \
  --config-path <ABSOLUTE_VARIANT_CONFIG_DIR> \
  --config-name resolved_runner \
  hydra/launcher=submitit_biomarl <OVERRIDE_ARGV...>
```

Native Hydra expands comma sweeps and the configured Submitit launcher submits
jobs. The worker cwd and all Hydra/artifact destinations are controller-owned
derivations from the capsule.

Reject `run_command` in typed entries; arbitrary executable or shell fields;
`uv run`, syncing, installation, or environment creation; and overrides that
redirect the config, worker, launcher target/setup, or output roots.

## Validation

Run the full variant verifier and print the direct transport plan:

```bash
biomarl-experiment --task-root <TASK_ROOT> verify --variant <VARIANT_ID>

python scripts/hpc_launch_batch.py print-submit-command \
  --request <REQUEST_FROM_DEPLOYMENT_PLAN> \
  --registry <REGISTRY_FROM_DEPLOYMENT_PLAN> \
  --local-config <LOCAL_CONFIG_PATH>
```

Require the exact manifest, bundle, config, environment, and allowed-root
identities. `prepared_submission.json` and legacy `run_command` remain
compatibility-only inputs.

## Override Rules

- Each override is one JSON array item.
- Use `+` only for keys absent from the resolved YAML.
- Avoid comma-containing prose that Hydra could interpret as a sweep.
- `expected_run_count` must equal Hydra's expanded job count.
- Keep human labels descriptive; workspace, submission, sweep timestamp, and
  job number provide execution uniqueness.
- Save scientifically meaningful override sets as named task configs.
