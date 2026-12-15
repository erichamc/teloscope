# BioMARL — Project Overview 

A modular multi‑agent reinforcement learning (MARL) toolkit for simulating and learning biologically inspired behaviors in 0D/1D/2D worlds. BioMARL uses fast JAX‑based environment rollouts and learning, shared‑policy agents, and a config‑first workflow for composing worlds, agent types, observation pipelines, actions, perturbations, and rewards.

We formalize an **agent biochemical state model** and **trainable network blocks** that drive actions (production and decay rates, secretion, receptor activation, division and death probabilities, motion, etc) within a `MARL` framework. The goal of this framework is to explore the space of collective agent behaviors that optimize rewards in a given environment. This framework also provides tools to analyze the learned networks and resulting behaviors to understand how a given environment and its parameters shape cellular and multi-cellular coordination in tasks that are representative of real challenges cells and cell systems face in biology.

---

## Mission & Scope

- **Goal.** Provide a performant, hardware acceleratable, extensible stack to study biological control principles via MARL in spatial and non‑spatial settings.
- **Stack.** **JAX** for environments/learners; **OmegaConf** and **Hydra** for managing configuration variants; optional **SLURM** for sweeps/cluster; runs on CPU or CUDA GPUs.
- **Constraints.** Agents sense only local fields/gradients, contact‑mediated signals, and self‑state. Agents of a given type (analgous to cell type) share that type's policy network.

---

## High‑Level Architecture

```
Experiment Config (YAML files, Hydra) → World/Agents/Rewards factories → Env →
Learners (MAPPO) → Rollouts/Logging → Viz & Analysis
```

- **Environment config.** YAML files specify a given environment, including global properties and per-agent-type properties.
- **Environment core.** 0D/1D/2D worlds with fields (diffusion/decay), neighbor/contact queries, and per‑step physics.
- **Policies.** One shared network (composed of multiple network blocks) module per type; actions scattered back to agents.
- **Training.** PPO-based RL.
- **Visualization.** Visualizations include trajectory rendering (to movies); summary plotting of population dynamics across a trajectory; agent-centric visualizations that characterize behaviors in response to local environment; plotting utilities for assessing training outcomes.

### Rendering Rollout Videos

Use `biomarl-animate` to render rollout videos from saved training artifacts:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline \
  biomarl-animate wandb/run-.../files/artifacts/<artifact_name> \
  --steps 512 --fps 30 --pixels 1080 --preset balanced --backend auto
```

For artifacts inside an initialized external task capsule, the command selects
and verifies that capsule's local `.biomarl-workspace` environment before
rendering. It never executes remote paths recorded in artifact provenance.
When the local replay runtime is missing, it prepares one offline using the
selected framework snapshot and task package. If an artifact has been copied
outside its capsule, identify the local capsule explicitly with
`--task-root /path/to/task`. `scripts/run_animate.py` remains as a compatibility
shim with the same runtime-selection behavior.

Local replay shares dependency bases under
`${XDG_CACHE_HOME:-~/.cache}/biomarl/replay/bases`, independently of the selected
framework directory. Set `BIOMARL_BASE_ENVIRONMENT_STORE` to choose a different
base store. A base is reused only when its lockfile digest, Python version,
platform, and accelerator match. Existing task bindings and recorded legacy
base locations can also be reused; no experiment-directory scan is performed.
Framework/task packages remain in task-specific overlays.

`UV_CACHE_DIR` takes precedence for package caching, including a directory that
does not exist yet. Otherwise replay reuses its recorded cache or asks `uv cache
dir` for uv's default. Base and cache locations persist in the environment record.
Preparation stays offline: on a cold cache, populate the reported cache with the
locked dependencies using network-enabled uv, then retry. A cache miss does not
require selecting different framework code. Cache, bases, and task overlays must
be on the same filesystem under the existing workspace contract.

Dev artifacts may record `provenance.framework_lock: null`; animation does not
require a strict lock, while replay compatibility still compares the artifact's
recorded framework package digest with the selected runtime. To render from an
explicit canonical target with no dependency on the current task or framework
checkout, reconstruct it into an empty destination:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline \
  biomarl-animate <artifact_dir> \
  --canonical-manifest <canonical_manifest.json> \
  --canonical-destination-root /tmp/biomarl-animation-runtime \
  --steps 512 --backend auto
```

The canonical selector and destination are dispatcher-only options; the
reconstructed environment executes the normal packaged renderer. A partial
artifact from an interrupted metadata-finalization step still needs a truthful
`metadata.json` recovery before animation.

`--backend auto` is the default and prefers the `wgpu` GPU compositor when available, falling back to CPU when a compatible adapter is not present.

CPU circle, field, and contour drawing uses Numba, installed with BioMARL.
These kernels compile on first use and cache the compiled code for later runs;
the first frame in a fresh runtime can take longer. The GPU path uses spatial
bins for circles, labels, and velocity vectors, and retains RGBA frames through
readback and composition. Diagnostic contours use the compiled CPU kernel to
preserve their existing sampling and overlay behavior.

Benchmark rendering separately from simulation with moving synthetic trajectories:

```bash
uv --cache-dir "$PWD/.uv-cache" run scripts/run_render_benchmark.py \
  --backend wgpu --preset balanced --widths 512,1024 --field-grid 64 \
  --frames 120 --trials 3 --json-out .perf_runs/renderer.json
```

Use `--backend cpu` to measure CPU kernels or `--preset diagnostic` to include
labels, arrows, and contours. Results include first-frame latency, warmed
single-frame timing, pipelined trajectory throughput, and complete movie
throughput including encoding. Source field resolution is independent of output
resolution. Timings exclude rollout generation and policy evaluation.

Set `--body-alpha` to a value from `0` (transparent) to `1` (opaque) to control agent body fill opacity while keeping other render layers unchanged.

Select a subset of fields with `--field-channels secA,secB`. For one field,
`--field-layer secA` / `--field-name secA` also work. Use one selection option
at a time; names must match available fields.
Default palette colors stay attached to their field names when selecting a
subset. `--field-colors ff0000,00ff00` assigns colors in selection order.

Fields are normalized **independently**, not against other fields. The default
`--field-normalize global` holds each field's bounds across the trajectory,
using the lowest lower percentile and highest upper percentile among frames
after `--field-scale-burn-in` (default 16; shorter trajectories use all frames).
`--field-normalize frame` recomputes each field's bounds every frame. Thus equal
brightness does not imply equal absolute concentrations across fields.

The default `--field-blend scaled-additive` adds field RGB contributions, then
applies one fixed scale to the sum everywhere in the movie. The scale is
`1 / max(1, max_rgb(sum(selected_colors / 255)))`: even if all selected fields
reach maximum intensity together, no RGB component clips. This preserves
additive contributions, single-field appearance, and consistent exposure across
pixels and frames. It can leave brightness unused when fields never overlap.
The opacity still follows the strongest field. `--field-blend additive` retains
the previous unscaled sum. Both modes retain independent per-field normalization;
use `--field-normalize global` for consistent field scales across time. Changing
the selected fields or custom colors can change the fixed RGB scale.

For example, select two fields with the default scaled additive blend:

```bash
biomarl-animate <artifact_dir> --field-channels secA,secB --field-normalize global
```

Blended colors still combine multiple signals; render a smaller subset or
separate movies to inspect individual fields.

To render the same artifact with a freshly initialized policy network instead of the learned weights, add `--random-policy`. For uniform random action rollouts, use `--random-actions`.

For analysis-first outputs (quantitatively faithful field scaling, no decorative trails), add `--scientific`:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline \
  biomarl-animate <artifact_dir> \
  --scientific --field-normalize global --field-percentile-low 0 --field-percentile-high 100
```

For config-first sanity checks without a saved artifact, use `scripts/run_random_animate.py` to render a random-policy rollout directly from an experiment YAML:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline \
  python scripts/run_random_animate.py configs/experiment/quorum.yaml \
  --backend wgpu --fps 24 --pixels 512 --layers background,fields,agent_bodies,ligands \
  --body-radius-scale 1 --seed 0 --steps 256 --field-percentile-low 0 --field-percentile-high 99
```

The script now initializes a fresh policy network and samples actions through real forward passes. It defaults to `--policy-kind biopolicy`; pass `--policy-kind generic` plus any needed `--policy-param KEY=VALUE` overrides to mirror generic-policy runs.

---


## RL Stack & Scaling

- **RL in Jax** Env implements dict‑keyed API; steps are performed in Jax; learners (e.g., MAPPO) use Flax for networks and optax for training.
- **Rollouts.** `vmap` over environments; `lax.scan` over time; optional `pmap/pjit` for multi‑device learners.
- **Determinism & tests.** Seeded PRNG trees; parity checks with `jax_disable_jit=1` for debug.

---

## Example Tasks

- **Quorum behaviors (0D/1D/2D).** Aggregate together with agents of the same type.
- **Population size control / homeostasis.** Maintain a target population size, subject to perturbations.

---

## Runtime & Hardware Notes

- **CPU.** Fallback to CPU-only if jax-compatible accelerator not available.
- **CUDA.** Official `jaxlib` wheels matched to cluster CUDA/cuDNN.
- **SLURM.** Hydra to stand up SLURM workers and run parameter sweeps at scale.

## Installation

BioMARL pins dependencies in `pyproject.toml` and `uv.lock`, and expects environments to be managed with [uv](https://github.com/astral-sh/uv).

```bash
# Install uv if it is not already available
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create an isolated virtual environment in .venv (Python ≥3.10)
uv venv --python 3.13
source .venv/bin/activate

# Sync the locked dependencies (CPU build)
uv sync

# Include the matching CUDA extras when targeting GPUs (Python ≥3.11 on Linux)
uv sync --extra cuda12   # or: uv sync --extra cuda13
```

Run tooling through uv so the lockfile stays authoritative and cached wheels live under `.uv-cache`:

```bash
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline pytest tests
uv --cache-dir "$PWD/.uv-cache" run --no-sync --offline biomarl-train \
  experiment=core_0d_minimal logging=off run.steps=1
```

`biomarl-train` and its core Hydra configuration are included in the installed
wheel, so reference tasks work outside a source checkout. `scripts/runner.py`
remains a source-tree compatibility wrapper. An arbitrary local task can be
loaded with `experiment_file=/absolute/or/relative/task.yaml` while retaining
the normal policy, training, logging, compute, multirun, and Submitit options.

### Resuming interrupted training

Rerun the original training command with `run.resume` pointing to its artifact
directory. The runner selects the latest checkpoint recorded in `metadata.json`:

```bash
biomarl-train experiment=core_0d_minimal logging=off run.steps=1024 \
  run.checkpoint_interval=64 run.resume=/absolute/path/to/interrupted-artifact
```

Use the original experiment, policy, seed, training settings, and total
`run.steps`. A checkpoint at update 640 of 1024 runs the remaining 384 updates.
Resume restores optimizer and critic state, value normalization, update counts,
and saved RNG state. Schedules and logging continue from the saved update.
MAPPO and GRPO are supported, one artifact/seed per invocation.

The continuation writes a new artifact and logging run, with cumulative metrics
and source-checkpoint provenance in `extra.resume`. The source artifact remains
unchanged. Reusing the source's `run.instance_id` or an already reserved ID
generates a new continuation ID automatically. Resume also works alongside
`runner_config_file=/path/to/resolved_runner.yaml`.

Periodic checkpoints require `run.save_train_state=true` (the default) and a
positive `run.checkpoint_interval`. When W&B is enabled, find the artifact under
the original W&B run's `files/artifacts/` directory. Resume does not require
parameter NPZ files, and can run with checkpointing disabled for the continuation.
Missing checkpoints, completed runs, and incompatible configurations fail
before training starts.

Older MAPPO checkpoints lack RNG state. They can restore optimizer state and
update counts, but issue a warning because stochastic continuation will differ
from uninterrupted training. New runner checkpoints include RNG state. If the
framework code has changed since the checkpoint, explicitly opt in with
`run.resume_allow_code_change=true`; this is recorded in the new artifact and
does not bypass provider, optimizer, or configuration compatibility checks.

External research packages can publish namespaced Hydra choices and lazy reward
providers through the `biomarl.reward_providers` entry-point group. A reward
configuration explicitly authorizes its provider and separates the stable
implementation kind from the term's logging identity:

```yaml
rewards:
  providers: [example]
  terms:
    population_control:
      kind: example.population_fraction_band
      scope: global
      weight: 1.0
      params:
        types: [A]
        target_fraction: 0.5
        permissivity: 0.1
```

Providers return immutable `RewardProvider`/`RewardDefinition` values from
`biomarl.rewards`. BioMARL resolves only providers named by the task, validates
their API and parameter schemas before JIT tracing, and records provider and
reward semantic versions in artifact-v2 metadata.

Canonical research tasks no longer live in this repository. They are owned by
the adjacent `teloscope-experiments/experiments/<task>/` capsules; BioMARL keeps
only framework examples and generic regression fixtures. The complete retired
path map is `../teloscope-experiments/migration_map.yaml`.

Intentionally isolated local copies belong under the adjacent
`teloscope-experiments/workspaces/<wave>/<task>/` tree, never under this
repository's `experiments/` directory.

Task development has two levels. `dev` is the default for new baselines and
ordinary variants. It resolves the requested config and validates current
task/framework inputs, but does not require a refreshed framework lock, private
environment, notebook, scientific review, or durable rerun guarantee:

```bash
biomarl-experiment --task-root <TASK_ROOT> continue \
  --framework-root "$PWD" \
  --parent config:configs/<BASE>.yaml \
  --override run.seed=1 \
  --label seed-1
```

Plausibility review, task evaluation, run assessment, and experiment notebooks
are separate opt-in operations. A dev record says `rerun_guarantee: none` even
though its resolved config and transported bytes are digest-checked.

Create a private strict workspace only when it is otherwise useful or before an
explicit canonicalization operation:

```bash
biomarl-workspace validate --task-root ../teloscope-experiments/experiments/cell_competition
biomarl-workspace init \
  --task-root ../teloscope-experiments/experiments/cell_competition \
  --framework-root "$PWD" \
  --workspace-id cell-competition-local
uv sync --directory \
  ../teloscope-experiments/experiments/cell_competition/.biomarl-workspace
```

Task distributions must not rely on setuptools flat-layout auto-discovery:
task roots contain evidence and runtime directories that are not Python
packages. For a metadata-only task with no provider or packaged Hydra choice,
declare the distribution explicitly empty:

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = []
```

`biomarl-workspace init` adds this declaration when initializing a new,
unambiguously metadata-only setuptools task. Source-backed tasks should instead
select their package tree explicitly with `[tool.setuptools.packages.find]` and
`where = ["src"]`.

The generated environment and descriptor are private to the task. Training
launches accept explicit task, environment, and output roots; mutable outputs
stay below the task's `runs/`. `run.name` is only a human label—artifacts use a
collision-resistant instance ID and ownership token. `biomarl-workspace
export`/`import` provides digest-verified task promotion and carries dirty
framework work as a separate patch instead of silently vendoring it.

HPC variants use a typed execution capsule rather than an authored shell
command. `deploy-hpc` performs one-shot dev deployment: one executable payload
contains the exact task/framework bytes and lets the fixed packaged controller
build or reuse the digest-qualified remote overlay before submission. It emits
exactly four literal top-level `ssh`/`scp` operations and one registry; it does
not fetch `hpc.json` or create an HPC-bound child variant. Use
`--sweep-override run.seed=0,1` during `continue` when Hydra should own sweep
parsing and expansion.

```bash
biomarl-experiment --task-root <TASK_ROOT> deploy-hpc \
  --variant <VARIANT_ID> \
  --framework-root "$PWD" \
  --local-config configs/local_config.yaml
```

Use `launch-wave --task-variant <TASK_ROOT>:<VARIANT_ID> ...` to combine
variants from multiple tasks into the same four-operation boundary and one
authoritative wave registry.

`canonical` is explicit. It captures the resolved config, task/provider and
framework source, declared inputs, and an offline reconstructable software
environment, then verifies reconstruction in a clean root. Canonicalization
attaches to the same variant and remains accelerator-agnostic; selected hardware
is recorded only in each deployment/run record.

```bash
biomarl-experiment --task-root <TASK_ROOT> canonicalize \
  --variant <VARIANT_ID> \
  --framework-root "$PWD" \
  --artifact-store <CANONICAL_STORE>

biomarl-experiment --task-root <TASK_ROOT> deploy-canonical \
  --manifest <TASK_ROOT>/variants/<VARIANT_ID>/canonical/<TARGET>/manifest.json \
  --accelerator cuda13 \
  --local-config configs/local_config.yaml
```

The helper script `uv run scripts/sync_env.py` wraps the same flow, inspecting `nvidia-smi` to choose the correct extra for the default project environment (`.venv`). `--force-cpu`, `--force-cuda[=12|13]`, and `--dry-run` override the detection.

For shared HPC installs that must support both older CUDA 12 GPUs (for example `p100` / `v100`) and newer CUDA 13 GPUs (for example `h100`, `nvidia_l40s`, or `nvidia_h200`), run:

```bash
uv run scripts/sync_env.py --all-envs
```

That single command materializes three locked environments side-by-side:

- `.venv` for CPU/login-node workflows
- `.venv-cuda12` for CUDA 12 GPU jobs
- `.venv-cuda13` for CUDA 13 GPU jobs

The HPC launcher will then pick the matching environment automatically from the selected GPU type.

## Environment Setup

- `uv run scripts/sync_env.py` resolves dependencies using uv and prints the `uv sync` command before executing it.
- Provide `--force-cpu` or `--force-cuda[=12|13]` to override automatic detection for the default `.venv`, or `--dry-run` to inspect the command without running it.
- Provide `--all-envs` to build the CPU, CUDA 12, and CUDA 13 project environments in one invocation for mixed-GPU HPC filesystems.
- For custom environments (e.g., alternate `uv` caches or mirrors), run the manual steps listed in **Installation** instead of the helper script.

---

## Repository Layout (Summary)

```
biomarl/
  biomarl/
    agents/        # policy modules and trainable blocks
    analysis/      # attribution, probing, dynamics-fit tooling
    config/        # Hydra schemas, structured config helpers, validation
    envs/          # core worlds and MARL adapters
    perf/          # profiling and benchmark helpers
    rewards/       # reward terms and composition utilities
    train/         # MAPPO learner implementation
    utils/         # IO, validation, serialization utilities
    viz/           # renderers and plotting helpers
  configs/
    compute/       # compute backends (local, slurm, submitit)
    experiment/    # experiment templates and overrides
    hydra/         # launcher defaults
    logging/       # wandb/tensorboard/off settings
    policy/        # policy configuration groups
    run/           # runner configuration groups
    training/      # PPO & optimization defaults
  scripts/
    runner.py      # training entrypoint
    experiments/   # generic framework benchmarks/templates only
    analysis/      # analysis/report entrypoints
  notebooks/       # exploratory notebooks and demos
  tests/           # env, policy, reward, and runner tests
```

### Reward library (quick reference)

Various reward functions are implemented in as stand alone files and are combined in compose.py based on the reward configuration.

---

## SO(2) observations and steering

In a 2-D world, a cell type can sense the relationships between local directions
without receiving the world axes. Set its `observables` block as shown below.
The default `directional_encoding` is `cartesian`.

```yaml
observables:
  directional_encoding: so2
  features:
    - field:F:mean
    - contact:L:sum
    - grad:F
    - contactdir:L
```

Here `F` is a world field and `L` is a surface ligand. Each gradient or
ligand-weighted contact direction contributes one vector. The example emits
six columns in order: the two measured scalars, the two vector lengths, their
dot product, and their signed cross product (`x1*y2 - y1*x2`). For multiple
vectors, each product block uses declaration order over pairs `i < j`.
Rotating all cues together preserves every column. Reflection reverses the
sign of the cross products. Six scalars and six vectors give 42 observations.

With `actions.velocity: true`, a mobile cell uses `policy.kind: generic` and
at least one vector. The policy combines the measured vectors, bounds speed
by `physics.vmax`, and packs velocity parallel and perpendicular to the
strongest cue. The environment maps those coordinates to world `(y, x)`
before applying mechanics. Collinear cues allow motion along their line, and
all-zero cues give zero active velocity. Use `static_actions.random_move_scale: 0`
with this steering mode. The physical contact gate below also applies.

Sensing noise can target a declared vector such as `grad:F`. One gain scales
both components. Observation mutations can target any declared scalar or
vector. Both act before encoding and choosing the steering frame.

## Contact-gated active movement

Set `types.A.actions.velocity_requires_contact: true` to allow active movement
only while a cell touches another living cell. Enable `actions.velocity` and
choose a positive `physics.vmax` as usual. The flag defaults to `false`.

Contact uses center distance ≤ the sum of the cells' current radii, including
across periodic boundaries and between different cell types. It does not depend
on ligand expression, `contactdir`, or `contact.radius`; the adhesion padding
shell alone does not qualify. All existing observations and steering directions
remain available when the gate is open, including field gradients.

The gate is checked at the start of each environment step and applies to both
policy velocity and `static_actions.random_move_scale`. Passive mechanical
displacement and division placement still occur. A cell can move away from its
neighbor during that step and is gated again on the next step. This option does
not introduce tangential friction or enforce continuous attachment.

## Testing Strategy (Highlights)

- **Config/validation.** Structured configs load; validation catches issues in config settings.
- **Env.** Environment stepping. Agent proliferation and death. Application of perturbations.
- **Specs & shapes.** Obs/action specs match tensors; policy shapes adapt to config.
- **Performance.** Microbenchmarks of `step_core()`; memory stable per step. Microbenchmarks of training.
- **Viz.** Plotting utilities run when passed valid environments, trajectories, training results, parameters.

---

## Agent Biochemical State (visibility & semantics)

Each agent maintains the following **typed state**. Visibility is enforced by the observation pipeline and the contact/field samplers.

### Surface ligands
- **Concentrations:** one variable per named surface ligand `surf[L].conc`.  
  **Visibility:** visible to the **agent** and to **neighbors in contact** via contact reducers.
- **Production rates:** `surf[L].prod_rate`. **Visibility:** internal only.
- **Decay rates:** `surf[L].decay_rate`. **Visibility:** internal only.

### Secreted proteins
- **Internal concentrations:** one per channel `sec[P].conc`. **Visibility:** internal only.
- **Release rates:** `sec[P].release_rate`. **Visibility:** internal only. Each step, the **outward flux** deposited into the field at the agent’s location is `flux = release_rate * conc`.
- **Production rates:** `sec[P].prod_rate`. **Visibility:** internal only (adds to internal concentration).
- **Decay rates:** `sec[P].decay_rate`. **Visibility:** internal only (removes from internal concentration).

### Endocytosis (field uptake)
- **Per-field uptake rates:** `endo[F].rate`. **Visibility:** internal only. Each rate specifies the **per-step uptake demand** applied to the corresponding world field channel wherever the agent is in contact with the field (same contact radius used for sampling). The environment subtracts the alive agents’ demand from the local field concentration prior to diffusion/decay, clamping at zero.

### Receptors
- **Activation states:** `rec[R].act`. **Visibility:** internal only.
- **Concentrations:** `rec[R].conc`. **Visibility:** internal only.
- **Production/Decay rates:** `rec[R].prod_rate`, `rec[R].decay_rate`. **Visibility:** internal only.

### Transcription factors (TFs)
- **Vector of concentrations:** `tf[k]` for `k=1…K`. **Visibility:** internal only.
- **Initialization:** `biochem.tf_init_mode` supports type-shared, independently
  random, field-proportional, and structured per-agent initialization. The
  `maximally_spaced_by_agent` mode uses `tf_init_state_count` Gaussian state
  distributions with configurable `tf_init_state_std`. Their means form a
  centered regular simplex—and therefore have equal pairwise distances—when
  the TF dimension can represent one; larger state sets use a deterministic
  symmetric approximation. Sampled values are clipped to `[0, 1]`.
  The same mode semantics initialize parentless spawns and the target cell in
  cross-type differentiation or asymmetric division. Type-shared,
  orthogonal, and field-proportional modes reuse the target type's reset-time
  template, while per-agent modes draw a fresh target-agent state. Same-type
  proliferation instead inherits the parent's current TF vector.

### Division & death
- **Cell division probability head:** `p_birth`. **Visibility:** internal only. The policy head parameterizes a Bernoulli division probability per step. The environment only realizes division on eligible steps once the configured minimum division time has elapsed.
- **Cell death probability head:** `p_die`. **Visibility:** internal only. The policy head parameterizes a Bernoulli death probability per step. The environment only realizes death on eligible steps once the configured minimum death time has elapsed.

> **Note.** World **field channels** represent diffusing/decaying extracellular concentrations and are sampled locally by all agents; surface ligand *concentrations* are shared **only through contact** samplers.

### World-field physical units and grid refinement

- `world.fields.<name>.diffusion` is a physical coefficient in squared world
  units per `time.step_unit`; `decay` is inverse `time.step_unit`.
- Spatial field values are concentrations. `field_efflux` and `field_decay`
  are physical amounts. The environment divides deposited amounts by voxel
  measure and multiplies concentration totals by voxel measure for mass
  accounting.
- Two-dimensional grids must use square physical voxels:
  `world.size[0] / world.grid[0] == world.size[1] / world.grid[1]`. Rectangular
  worlds are supported when grid counts follow the world aspect ratio.
- The runtime derives the grid-index diffusion coefficient as
  `D_internal = D_physical / voxel_length**2`, reports gradients per world
  unit, and uses cell-centered multilinear scatter/gather. Refining a grid
  therefore changes discretization error and cost rather than configured
  physical transport.
- To migrate a legacy grid-unit coefficient without changing an established
  task at voxel length `h`, use `D_physical = D_legacy * h**2`. If a task was
  previously hand-scaled by a grid-refinement factor, undo that manual scaling
  before relying on the automatic conversion.

---

## Dependency Graph

1. **Rates & life events.**  
  - `p_birth, p_die` are per-step event probabilities output by the policy network.  
   (By default this includes surface, secreted, and receptor production/decay rates; you can disable/override by config.)

2. **Material concentrations from their rates.**  
   - `surf[L].conc` depends on its **initial value** and on `surf[L].prod_rate`, `surf[L].decay_rate` as output from the policy network.  
   - `sec[P].conc` depends on its **initial value** and on `sec[P].prod_rate`, `sec[P].decay_rate`, as output from the policy network, and **loss by release**.  
   - `rec[R].conc` depends on its **initial value** and on `rec[R].prod_rate`, `rec[R].decay_rate` as set by the policy network.

3. **Receptor activation from environment + receptor concentration.**  
   `rec[R].act` depends **only** on local **field concentrations** (e.g., secreted proteins) and on `rec[R].conc`. For surface‑bound ligands, the **external ligand concentration** is computed via **contact reducers (e.g., mean across contacts)**.

4. **Receptor activation → Field uptake demand.**  
  Endocytosis heads consume receptor activations (pooled across spatial samples) to produce per-field uptake rates; these act on the world fields before diffusion/decay (semi-TODO).

5. **TF dynamics from TFs + receptor activation.**  
  `tf_next` depends on `tf_current` and `{rec[R].act}` (optional).

6. **Motion from receptor activation.**
  Agents movement actions are output by the policy network.

7. **Configurable susceptibility deaths from local exposure (YAML only, non‑trainable).**
   - Each agent type may declare a `susceptibility` map in its YAML: `field: {channel: {midpoint, steepness}}` for world fields and `surface: {channel: {midpoint, steepness}}` for summed neighbor surface ligands. Exposure is converted to a per-channel death probability via `sigmoid(steepness * (exposure - midpoint))`; channels combine as `1 - Π(1 - p_channel)` and are applied each step before any configured perturbation `death_prob`.

These defaults provide biologically motivated **arrows** while keeping the system **modular**—edges can be added/removed per‑type via YAML without changing code.

---

## Trainable Network Blocks

The trainable networks per cell type consist of at least three trainable modules (Flax) that produce action/state updates.

1. **Environment/Contacts → Receptor Activation (N₂).**  
  Inputs: local field/contact features and `rec[R].conc`.  
  Outputs: directional receptor activations with shape `(R, D)` where `D = spatial_dim` (degenerates to `D=1` if unspecified). Implementation: sigmoid head; internal flattening `(R×D)` is used by downstream modules.

2. **Policy network.**  
  Inputs: Latents from the N2 block corresponding to receptor activations (directional).  
  Output: A latent feature vector. This is decoded by different dense network heads into each of the configured actions.

3. **Value network.**  
  Inputs: local field/contact featrues per agent; agent state; population state.  
  Output: A number corresponding to the predicted value of the current state. Unlike the policy network, the value network has access to the global population state.

All networks are **shared per agent type**, batched, and trained end‑to‑end.

### Policy Modules

- **BioPolicy.** A policy module composed of five biological blocks inside `biomarl/agents/policies/biopolicy.py`. It precomputes action packing layouts, reuses the block outputs across sampling and log‑prob evaluation, and exposes fast batched `log_prob`/`value_entropy_and_log_prob` methods for PPO. Each head is toggled by the configured action dimensions, and the module threads optional population features into the value function while returning auxiliary tensors such as the next TF state and receptor activations.
- **GenericPolicy.** A default `GenericPolicy` implementation in the BioPolicy module collapses observations, TFs, and receptor concentrations into a single MLP actor‑critic. It emits the same action heads/distributions (LogNormal rates, Bernoulli birth/death, Normal velocity) and shares the pack/unpack utilities with `BioPolicy`, but skips the structured biochemical blocks—allowing ablation or baseline runs where a general‑purpose policy is preferred. The value network optionally concatenates global population features, and the module still surfaces batched entropy/log‑prob routines so the training loop remains unchanged.

## Per‑Step Update Equations (discrete Δt)

Let `Δt` be the environment step size. For each channel:

- **Surface ligand L**
  - `surf[L].conc_{t+1} = surf[L].conc_t + Δt * (prod_rate[L]_t − decay_rate[L]_t * surf[L].conc_t)`

- **Secreted protein P (internal) + release to field F[P]**
  - `flux_to_field = release_rate[P]_t * sec[P].conc_t`
  - `sec[P].conc_{t+1} = sec[P].conc_t + Δt * (prod_rate[P]_t − decay_rate[P]_t * sec[P].conc_t − flux_to_field)`
  - The released physical amount is cloud-in-cell deposited at the agent
    position and divided by voxel measure before it is added to field
    concentration.

- **World field channel F**
  - `uptake = Σ_agents (endo[F].rate_t * sample_field[F]_t)` aggregated over agents within the configured contact radius.
  - Uptake is a physical amount limited by `concentration * voxel_measure`
    in each stencil voxel; the realized amount divided by voxel measure is
    removed from concentration before physical diffusion and exponential decay.

- **Receptor R**
  - `rec[R].conc_{t+1} = rec[R].conc_t + Δt * (prod_rate[R]_t − decay_rate[R]_t * rec[R].conc_t)`
  - `rec[R].act_t = N₂(inputs_t, rec[R].conc_t)` (no direct self‑excitation beyond inputs configured)

- **Transcription factors**
  - Transcription factors are updated on each timestep by the policy network.

- **Life events**
  - Division and death Bernoulli probabilities are parameterized by the policy network. The environment enforces the configured minimum division/death times as hard refractory intervals before realizing policy births/deaths, and it applies the same timer gating to perturbation `proliferation_prob` / `death_prob`. When a division event is realized and capacity is available, the parent is copied into a new agent that shares its state. A realized death event removes the agent from the environment.

- **Mutations**
  - See perturbation section below. Mutations are randomly selected according to the configured probabilities for the configured biochemical channels. The mutation mode and timing variables set how a given mutation is applied (knockout, etc) and when (at environment reset, during the episode, or only on first-step newborns via `growth`).

Clamp all concentrations to configured `[min,max]`, and rates to non‑negative ranges. Numerical stability is maintained by output constraints and optional per‑type `max_rate` caps in config. Update 

---

## Resource-Limited Machinery

`biophysics.machinery` adds optional per-cell machinery limits on top of the existing action heads. It is disabled by default. When enabled, the policy samples the proposed action vector and `BioMAREnv` transforms proposed rates into effective rates before biochemical state updates, field release, endocytosis, reward signals, and population summaries.

This differs from `biophysics.constraints`: constraints resolve physical units into per-channel action-family caps, while machinery models shared cellular capacity within a function. Multiple channels demanding the same machinery therefore interfere even if each individual action is below its per-channel cap.

For a machinery group with total proposed demand `S`, capacity `C`, and Hill sharpness `h`, the shared soft-cap scale is:

```text
scale = (1 + (S / C)^h)^(-1 / h)
effective_rate_i = proposed_rate_i * scale
```

Production machinery treats surface, secreted, and receptor production as one shared capacity. Surface and secreted production can also receive a direct diversity interference penalty before the shared cap:

```text
q_i = proposed_ligand_or_secreted_rate_i / sum_ligand_and_secreted_rates
diversity_factor = (sum_i q_i^2)^strength
```

With `strength=0`, this term is disabled. With `strength=1`, one dominant ligand/secreted channel is efficient, while splitting demand evenly across `n` ligand/secreted channels scales that ligand/secreted production by about `1/n`. Receptor production shares the final production capacity but is not included in the diversity penalty.

Secretion machinery caps the cumulative secreted-release rates, including any configured fixed stress release. Endocytosis machinery caps the cumulative field-endocytosis rates before field depletion is applied. All machinery transforms are precomputed per type and run on already-aligned dense arrays in the env hot path; disabled groups skip the extra transform.

### Stress Reporter

Each type may configure at most one stress reporter through `biophysics.machinery.stress.<type>`. Stress is a single scalar per cell:

```text
stress = effective_total_production / production_capacity
```

The value is clipped to `[0, 1]` and overwrites one configured surface or secreted biochemical channel. Stress channels are reporter-only: they must exist in `biochem.surface` or `biochem.secreted`, but they cannot also appear in production, decay, release, static-action, or mutation controls. A surface stress channel can be sensed through contact observables like any other surface channel. A secreted stress channel can optionally use fixed first-order release:

```text
field_deposit = stress * effective_release_rate * Δt
```

The fixed release is emitted to the configured world field without adding a learned release action head. If secretion machinery is enabled, this fixed stress release shares the secretion capacity with learned secreted-release heads.

## Actions

The environment **packs** actions per type; these heads are either **direct network outputs** or **derived from internal state** as noted below.

- `a_vel(d)` — Locomotion (from N₄). Distribution: multivariate Normal with learned mean and diagonal log‑std.
- `a_surface_prod(|L|)` — production rates for surface ligands (from N₁). Distribution: LogNormal (cap applied).
- `a_surface_decay(|L|)` — decay rates for surface ligands (from N₁). Distribution: LogNormal (cap applied).
- `a_secreted_prod(|P|)` — production rates for secreted proteins (from N₁). Distribution: LogNormal (cap applied).
- `a_secreted_decay(|P|)` — decay rates for secreted proteins (from N₁). Distribution: LogNormal (cap applied).
- `a_secreted_release(|P|)` — release rates for secreted proteins (from N₁); env multiplies by internal `sec[P].conc` each step to emit to fields. Distribution: LogNormal (cap applied).
- `a_field_endocytosis(|F|)` — per-field endocytosis rates (from N₅). Distribution: LogNormal (cap applied); alive agents demand `rate * field_value * Δt` from local field samples within their contact radius, with the environment clamping depletion at zero.
- `a_receptor_prod(|R|)` — production rates for receptors (from N₁). Distribution: LogNormal (cap applied).
- `a_receptor_decay(|R|)` — decay rates for receptors (from N₁). Distribution: LogNormal (cap applied).
- `p_birth` — division event head (from N₁). Distribution: Bernoulli.
- `p_die` — death event head (from N₁). Distribution: Bernoulli.
- `p_transdiff(M)` — differentiation probabilities over the parent type's allowed child set (categorical). When `actions.transdiff_targets=[]`, the local child order follows the global type order; when targets are listed, the local order is `[self] + transdiff_targets`.
---

## Observations & Sensors (what the policy can see)

- **Fields & gradients:** local samples/gradients of named world fields (e.g., secreted proteins).  
- **Contacts:** contact reducers (`mean|max|sum|count|quantile`) over **neighbor surface ligand concentrations**; use `mean` to provide the “external ligand concentration (mean across contacts)” required by N₂.  
- **Self‑state:** selected slots (e.g., velocity, optional energy). Internal biochemical **rates/concentrations remain hidden** unless explicitly exported via `observables.features` for ablations.

---

## Perturbations

A given environment can be subjected on each step to perturbations, defined in the environment configuration YAML file, schemas.py, and perturbations.py. These perturbations can consist of any of the following and are by definition not controlled by the agent policies:
  1. Probabilistic death of agents via perturbation `death_prob`, gated by the death timer.
  2. Probabilistic proliferation of agents via perturbation `proliferation_prob`, gated by the division timer.
  3. Mutation perturbations.
    - A mutation is a randomly occurring change to a given agent channel (receptor, surface ligand, secreted ligand, TF) in which its value is pinned to a random number within that channel's valid range for all subsequent timesteps in that environment.
    - Channels that can mutate are defined for each agent type in the YAML, along with a corresponding probability of mutating per type. Mutations apply only to the agent instance that has mutated, not to all agents in the type.
    - `timing: growth` mutations normally apply only to agents born after reset. Set `perturbations.mutations.apply_at_initialization: true` for a type to also let growth-timing mutations apply to reset-time initial agents.
    - Growth-timing mutations can use distinct reset and newborn frequencies. `per_agent_prob` and `per_step_prob` remain the growth-time probabilities; optional `initialization_per_agent_prob` and `initialization_per_step_prob` override them only at reset. Each omitted initialization override falls back independently to its corresponding existing probability, preserving older configurations.
    - Agents that have mutated and proliferate carry the mutational state into their progeny.
  4. Per-field environment perturbations:
    - `environment_noise` applies resampled mean-preserving multiplicative noise to a field on reset and after every step.
    - `spatial_noise` samples one Gaussian spatial multiplier per environment reset, smooths it with an odd grid-cell `kernel_size`, normalizes its mean to `1` with spread set by `scale`, and reapplies the same multiplier after every field update.
