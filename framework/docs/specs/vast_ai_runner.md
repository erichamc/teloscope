# Vast.ai Hydra Launcher Specification

## Summary

Add a Vast.ai-backed Hydra launcher that runs multirun jobs on on-demand GPUs, one job per instance by default, with optional batching. The launcher must support GPU type and budget constraints, publish W&B runs, and rsync completed run artifacts into the local `wandb/` folder.

## Goals

- Run Hydra multirun sweeps on Vast.ai instances instead of SLURM/local.
- Let users specify GPU type, pricing, and capacity constraints via config.
- Default to **1 job per instance**, with configurable batching.
- Always use W&B and rsync the completed `wandb/` run directories back to the local repo.
- Provide a Docker image that can run `scripts/runner.py` with existing configs.
- Keep the image synchronized with the `main` branch via GitHub Actions.

## Non-Goals

- No changes to experiment logic or training code.
- No new orchestration framework beyond Hydra’s launcher interface.

## Current State (Relevant)

- Entry point: `scripts/runner.py` (Hydra-driven).
- Compute configs: `configs/compute/local.yaml`, `configs/compute/slurm.yaml`.
- Hydra launcher config: `configs/hydra/launcher/submitit_biomarl.yaml` (SLURM).
- W&B logging already supported in `scripts/runner.py`.

## Proposed Files

- `configs/compute/vast.yaml` (new)
- `configs/hydra/launcher/vast_biomarl.yaml` (new)
- `hydra_plugins/hydra_vast_launcher/__init__.py` (new)
- `hydra_plugins/hydra_vast_launcher/vast_launcher.py` (new)
- `docker/Dockerfile.vast` (new)
- `.github/workflows/docker-vast.yml` (new)

## Configuration Schema

### `configs/compute/vast.yaml`

```yaml
# @package compute

device: gpu
num_envs: 8
slurm: null

vast:
  # GPU selection
  gpu_type: "nvidia_l40s"       # e.g., "A100", "H100", "RTX_4090"
  min_gpu_mem_gb: 24
  min_cpu_cores: 8
  min_ram_gb: 32

  # Budget and capacity
  max_price_per_hour: 2.50
  max_total_cost: 50.0          # optional cap for the sweep
  max_instance_count: 16        # parallel instance limit
  jobs_per_instance: 1          # default 1

  # Placement + storage
  region: "US"
  disk_gb: 200
  image: "ghcr.io/<org>/biomarl:main"

  # Runtime
  startup_timeout_min: 10
  job_timeout_min: 60
  idle_terminate_min: 10

  # Output sync
  output:
    mode: "wandb+rsync"         # fixed: wandb + rsync
    local_wandb_dir: "wandb"    # local repo folder
    remote_wandb_dir: "/workspace/biomarl/wandb"
  output_encryption:
    enabled: false
    key_env: "BIOMARL_ENCRYPTION_KEY"
    delete_plaintext: false

  # Security
  sensitive_env_keys: ["WANDB_API_KEY"]  # injected over SSH (in-memory only)
  ssh_known_hosts_file: ".ssh/known_hosts_vast"
  ssh_strict_host_key_checking: "accept-new"
  ssh_forward_agent: false
  lockdown: true
  lockdown_extra_inbound_ports: []
```

Notes:
- `jobs_per_instance` controls batching. If `>1`, each instance runs jobs sequentially.
- `local_wandb_dir` is the target for rsync (defaults to repo `wandb/`).
- `region` is a two-letter country code (e.g., `US`, `CA`).
- GPU names with spaces are normalized to underscores for Vast queries (e.g., `RTX 4090` → `RTX_4090`).

### `configs/hydra/launcher/vast_biomarl.yaml`

```yaml
# @package hydra.launcher
_target_: hydra_plugins.hydra_vast_launcher.vast_launcher.VastLauncher

# Vast core
image: ${compute.vast.image}
region: ${compute.vast.region}
disk_gb: ${compute.vast.disk_gb}

# GPU constraints
gpu_type: ${compute.vast.gpu_type}
min_gpu_mem_gb: ${compute.vast.min_gpu_mem_gb}
min_cpu_cores: ${compute.vast.min_cpu_cores}
min_ram_gb: ${compute.vast.min_ram_gb}

# Pricing / scaling
max_price_per_hour: ${compute.vast.max_price_per_hour}
max_total_cost: ${compute.vast.max_total_cost}
max_instance_count: ${compute.vast.max_instance_count}
jobs_per_instance: ${compute.vast.jobs_per_instance}

# Timeouts
startup_timeout_min: ${compute.vast.startup_timeout_min}
job_timeout_min: ${compute.vast.job_timeout_min}
idle_terminate_min: ${compute.vast.idle_terminate_min}

# Output sync
output_mode: ${compute.vast.output.mode}
local_wandb_dir: ${compute.vast.output.local_wandb_dir}
remote_wandb_dir: ${compute.vast.output.remote_wandb_dir}
output_encryption_enabled: ${compute.vast.output_encryption.enabled}
output_encryption_key_env: ${compute.vast.output_encryption.key_env}
output_encryption_delete_plaintext: ${compute.vast.output_encryption.delete_plaintext}

# Security
sensitive_env_keys: ${compute.vast.sensitive_env_keys}
ssh_known_hosts_file: ${compute.vast.ssh_known_hosts_file}
ssh_strict_host_key_checking: ${compute.vast.ssh_strict_host_key_checking}
ssh_forward_agent: ${compute.vast.ssh_forward_agent}
lockdown: ${compute.vast.lockdown}
lockdown_extra_inbound_ports: ${compute.vast.lockdown_extra_inbound_ports}

# Command template: the launcher injects overrides
command:
  - "bash"
  - "-lc"
  - "cd /workspace/biomarl && uv --cache-dir /workspace/.uv-cache run --no-sync --offline python scripts/runner.py ${hydra.job.override_dirname}"

env:
  WANDB_DIR: ${compute.vast.output.remote_wandb_dir}
```

## Launcher Behavior

### Core Flow

1. **Hydra multirun** invokes `VastLauncher.launch(...)` with job overrides.
2. For each job, the launcher:
   - Finds a Vast offer matching GPU + CPU + RAM + region + price caps.
   - Starts an instance with the configured Docker image and disk.
   - Runs the job command with the specific overrides.
   - On completion, rsyncs the remote W&B directory into the local `wandb/` folder.
   - Terminates the instance.

### Job Batching (jobs_per_instance)

- Default `jobs_per_instance=1`: one job per instance.
- If `>1`: assign multiple jobs to the same instance sequentially.
- Launcher should maintain a queue per instance and enforce `max_instance_count`.

### Cost Controls

- `max_price_per_hour` filters offers.
- `max_total_cost` is enforced by tracking the estimated hourly price * runtime per instance. When the cap is hit, stop launching new jobs and mark remaining jobs as skipped.

### Output Sync

- Always enable W&B logging.
- Always rsync completed `remote_wandb_dir` into local `local_wandb_dir`.
- If the same run already exists locally, rsync should merge safely (e.g., `--ignore-existing` or `--update`).

### Security Posture

- Never bake or persist secrets on the instance; inject sensitive env vars over SSH at runtime and keep them only in memory.
- Avoid passing secrets on the command line; use stdin-delivered scripts for remote execution.
- Use strict SSH options (`StrictHostKeyChecking=accept-new`, isolated known_hosts, disable password auth, disable agent forwarding by default).
- Apply a container firewall lockdown after boot (allow SSH + loopback + established connections only).
- Destroy instances in `finally` and on SIGINT/SIGTERM.
- Optionally encrypt rsynced W&B outputs at rest locally using a key provided via env (no secrets on disk).

### Metadata

- Extend `ComputeSection` in `scripts/runner.py` to include a `vast` sub-section for metadata serialization in run artifacts.

## Launcher API (Code-Adjacent)

`hydra_plugins/hydra_vast_launcher/vast_launcher.py`

- `class VastLauncher(Launcher)` with:
  - `launch(job_overrides: List[Sequence[str]], initial_job_idx: int)`
  - `cancel()`

Key helpers:
- `_select_offer()` to query Vast offers (CLI or API).
- `_create_instance(offer_id)` to start instance.
- `_run_job(instance_id, overrides)` to execute command.
- `_sync_wandb(instance_id)` to rsync output.
- `_terminate_instance(instance_id)` cleanup.

A minimal, reliable approach is to shell out to the Vast CLI (to avoid new dependencies). If a Python SDK is used, document the dependency and add it to `pyproject.toml`.

## Docker Image

`docker/Dockerfile.vast`

- Base: CUDA runtime image that matches `uv`/JAX CUDA extras.
- Install: Python, `uv`, `git`, `rsync`.
- Copy repository into `/workspace/biomarl`.
- Run `uv sync --extra cuda12` (or `cuda13`) in build stage.
- Default working dir: `/workspace/biomarl`.

## GitHub Sync (Image Build)

`.github/workflows/docker-vast.yml`

- On `main` push:
  - Build and push `ghcr.io/<org>/biomarl:main`
  - Tag with short SHA `ghcr.io/<org>/biomarl:<sha>`
  - Delete older GHCR container versions so only the newest `main` build remains
- On tag: build and push tag name.

`compute.vast.image` can be pinned to `:main` for latest or `:<sha>` for reproducibility.

## Example Usage

```bash
uv run python scripts/runner.py --multirun \
  hydra/launcher=vast_biomarl \
  compute=vast \
  compute.vast.gpu_type=nvidia_l40s \
  compute.vast.max_price_per_hour=2.0 \
  run.seed=0,1,2,3 \
  experiment=growth_rate_detection_ligand_split \
  logging=wandb
```

## Validation Plan

- Unit test: config parsing and command assembly for overrides.
- Unit test: job queueing honors `max_instance_count` and `jobs_per_instance`.
- Integration test (mocked): simulate instance creation + run completion + rsync call.

## Open Decisions

- Prefer Vast CLI vs direct API for the first iteration.
+ Vast CLI
- Exact rsync flags for conflict resolution.
+ --ignore-existing
- Whether to pre-pull the image on instance startup or rely on Vast’s cached images.
+ Whichever will result in faster startup of the instance with an up-to-date instance (which we can assume if the image is updated on github main push).
