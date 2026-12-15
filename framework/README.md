# BioMARL

BioMARL is the simulation and training framework in [Teloscope](../README.md).
It uses JAX to simulate cells in well-mixed, one-dimensional or two-dimensional
worlds. Cells of the same type share a policy, a rule that turns local cues
and internal state into actions. Multi-agent reinforcement learning adjusts
that rule using rewards for individual cells, the population or both.

For example, in [Population size control](examples/population_size/population_size.yaml)
a cell senses a target and a signal the cells release. The simulator counts
the cells to compute the reward. The policy has to decide when to divide or
die without seeing that count.

[Run an example](#run-an-example) · [Train a task](#train-a-task) ·
[Replay a saved run](#replay-a-saved-run) · [How the model works](#how-the-model-works) ·
[Extend the framework](#extend-the-framework) · [Run tests](#run-tests)

## Run an example

Start in the **Teloscope repository root**, the directory containing
`framework/`, `tasks/`, `runtimes/` and `paper/`. All shell examples on this
page start there. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
and run the following commands. The first sync downloads dependencies into
the shared `.venv` using the [workspace lock](../uv.lock). The lock inside
`framework/` is for standalone snapshots.

```sh
uv sync --locked
uv run --locked biomarl-example list
uv run --locked biomarl-example check population_size
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example watch population_size
```

Compare `untrained.png` and `trained.png` in `runs/examples/population_size/`.
Both replays use seed 7. Black triangles mark the scheduled disturbances
at hours 200 and 400. Just after the first one, the trained population falls
to one cell. Follow the count as it recovers toward the target of nine.
The bundled weights can trigger a [version warning](../runtimes/README.md#what-the-checks-establish).

For a movie, run `uv run --locked biomarl-example watch find_the_source`.
Open `runs/examples/find_the_source/trained.mp4` to see how cells respond
to a signal from a fixed source. The [two example cards](examples/README.md)
explain what each cell senses and how the task is scored.

The [first experiment](../docs/start/README.md) walks through training on a
CPU. You can also open Teloscope in a coding assistant and ask **“How do I
get started?”** for the [guided tour](.agents/skills/tour/SKILL.md).
See the [compute guide](../docs/compute.md) for a separate GPU environment,
a remote machine or a Slurm job.

## Train a task

### Start from an example

Each starter pairs an experiment file such as
[`population_size.yaml`](examples/population_size/population_size.yaml)
with an [`example.yaml`](examples/population_size/example.yaml) that records
the training settings and replay seed. Copy the experiment to try a change
without editing the original.

```sh
uv run --locked biomarl-example copy population_size my_task.yaml
```

For example, change `min_division_time` from `16.0` to `32.0` in the copy.
Check that the new interval appears in the description, preview the
untrained cells and run one training update.

```sh
uv run --locked biomarl-example check my_task.yaml
uv run --locked biomarl-example preview my_task.yaml --steps 512 --seed 7
uv run --locked biomarl-example train population_size --task-file my_task.yaml --updates 1
```

One update checks that the trainer runs and saves a policy. For the first
experiment's training budget, change `--updates 1` to `--updates 128`.
Omit `--task-file my_task.yaml` to train the unchanged example for comparison.

**To see your own policy, run the `biomarl-animate` command printed at the
end of training.** It points to the new artifact and uses the example's
replay settings. `biomarl-example watch` always uses the bundled example.

### Inspect a cell's decisions

Immediately after the population training command above, you can inspect
the division and death probabilities of a type A cell at reset. This reads
the latest local run path from `runner_summary.json`. Save that path before
launching another run in the same directory.

```sh
uv run --locked python - <<'PY'
import json
from pathlib import Path
from biomarl.analysis.policy_probe import PolicyProbe

run = json.loads(Path("runner_summary.json").read_text())["artifact_dir"]
probe = PolicyProbe.from_run_dir(run)
inputs = probe.sample_inputs_from_reset(type_name="A", seed=7)
result = probe.evaluate(type_name="A", **inputs)
print(result.bd_probs)
PY
```

These are policy probabilities for one cell and one state. The simulator
also checks the division timer and whether a population slot is available.
See [`PolicyProbe`](biomarl/analysis/policy_probe.py) for the other action
outputs and [trajectory capture](biomarl/analysis/capture.py) for measurements
over time.

### Use the training runner directly

`biomarl-train` loads the [Hydra defaults](biomarl/conf/runner.yaml) and
accepts overrides on the command line. Use `experiment=` for a registered
choice or `experiment_file=` for a YAML path relative to where you run the
command. Reserve `task.yaml` for a task package's manifest.

```sh
uv run --locked biomarl-train experiment=teloscope/cued_aggregation run.steps=1 --cfg job
uv run --locked biomarl-train experiment=teloscope/cued_aggregation run.steps=1
uv run --locked biomarl-train experiment_file=tasks/population_size/configs/population_size_0d_renewal_rerun.yaml run.steps=1
```

The first line prints the composed Hydra configuration without training.
The next two each start a fresh CPU run. For the paper's settings, consult
the selected run's `configs/experiment.json` and `configs/training.json`.
Some tasks require [additional overrides](../README.md#train-other-tasks).
[Organizer election](../runtimes/README.md#train-organizer-election) needs
an archived framework with position history.

| Setting | What it controls |
| --- | --- |
| [`run.steps` and `run.seed`](biomarl/conf/run/default.yaml) | Total training updates and the training seed |
| [`compute.num_envs` and `compute.device`](biomarl/conf/compute/local.yaml) | Number of parallel simulations and the training device |
| [`training.horizon`](biomarl/conf/training/mappo.yaml) | Simulated steps collected per environment per update |
| [`policy.params`](biomarl/conf/policy/generic.yaml) | Network widths, receptor gating and rate limits |
| [`logging`](biomarl/conf/logging/) | Console progress with external logging off by default. Use `logging=tensorboard` or [opt in to W&B](../docs/start/README.md#optional-experiment-tracking). |

The packaged [experiment group](biomarl/conf/experiment/) includes
`proliferation` (the default) and `quorum`. The three `core_*_minimal`
configurations exercise the simulator without learnable actions.
The [paper tasks](../tasks/README.md) live in separate workspace packages.

### Save and resume training

By default each local run gets a directory under `runs/artifacts/`.
`metadata.json` records the configuration, parameter, metric and checkpoint
paths. The runner prints the artifact path and records it in
`runner_summary.json`. With W&B enabled the artifact can live under the
W&B run's `files/artifacts/` directory.

For periodic checkpoints set a positive `run.checkpoint_interval` in updates
and keep `run.save_train_state=true`. To continue an interrupted MAPPO run,
repeat its original command with `run.resume` pointing to the artifact
directory. Keep the experiment, policy, seed, training settings and **original
total** `run.steps`. For example, a checkpoint at update 640 of 1024 leaves
384 updates to run.

Resume one seed at a time. The [resume loader](biomarl/utils/training_resume.py)
uses the checkpoint listed in `metadata.json`. The continuation writes a new
artifact with cumulative metrics and a link to the source in `extra.resume`.
Checkpoint state includes the optimizer, critics, normalization and random
number generator. Older checkpoints without random state can diverge after
resume. A framework change requires explicit `run.resume_allow_code_change=true`
and still goes through configuration and provider checks. A published run
can include everything needed for replay while lacking the optimizer
checkpoint required to resume training.

## Replay a saved run

Pass the directory containing `metadata.json` to `biomarl-animate`. For a
published run, keep it in its original location under `tasks/<task>/runs/`
so Teloscope can select the registered runtime. The following commands
show which code will run and render the saved Cued aggregation policy.

```sh
uv run --locked biomarl-runtime check tasks/cued_aggregation/runs/seed2
uv run --locked biomarl-animate tasks/cued_aggregation/runs/seed2 \
  --steps 96 --pixels 512 --backend cpu --output cued_aggregation.mp4
```

This uses the [published seed 2 weights](../tasks/cued_aggregation/runs/seed2/run.yaml).
For your own run, pass the artifact path printed by the runner directly to
`biomarl-animate`. The `biomarl-runtime check` command only accepts published runs.
`--steps` counts simulation steps in this replay. Set `--seed` to compare
policies from the same initial draw.

| Goal | Options or output |
| --- | --- |
| Plot cell counts | Well-mixed runs produce `population.png` and `population.pdf` by default. Add `--population-plot` to a spatial replay for a plot alongside the movie. |
| Control the movie | `--pixels` sets the width and `--fps` sets playback speed. The default `--backend auto` tries wgpu and can fall back to CPU. |
| Compare with a baseline | `--random-policy` initializes a fresh network. `--random-actions` samples uniformly. Choose one. |
| Inspect signals | `--field-channels cue,secA` selects two fields in Cued aggregation. Use `--scientific` for linear intensity, the full percentile range and no field smoothing or trails. |

The [renderer](biomarl/viz/render_cli.py) scales each field independently.
The default `--field-normalize global` keeps each scale fixed across frames
by skipping the first 16 frames when estimating the range. Replays of 16
frames or fewer use all frames.
Set `--field-scale-burn-in 0` to include the initial transient or
`--field-normalize frame` to rescale each frame. Equal brightness across
channels can represent different concentrations.
The default `scaled-additive` blend uses a fixed RGB scale for the selected
colors. Render one channel at a time to separate overlapping signals.

### Which framework runs the policy?

A task's `framework.lock.json` identifies its current framework. A published
run's `run.yaml` preserves the recorded training identity. Most published
runs load with the current code and may warn about a different framework
digest. The [runtime index](../runtimes/index.json) selects verified archived
code for Organizer election and some Protuberance formation runs. The first
build of an archived package may need network access.

Use `biomarl-runtime script` to run an analysis in the selected runtime.
The [runtime guide](../runtimes/README.md) shows how to pass a script and
its arguments, train with a historical package and check compatibility.
Pass `logging=off` when training with an archived package to keep tracking off.

A successful load shows that the reader can use the saved weights. The
[paper's numerical replay checks](../paper/figures_manifest.md) separately
compare selected trajectories against saved references.

## How the model works

An experiment defines what is possible in the simulation and how to score it.
The runner defines how to train. To trace a task through the code, start with
the commented [Find the source experiment](examples/find_the_source/find_the_source.yaml).
Its source cell follows fixed rules. The moving cells learn how to use the
signal and its gradient to approach the source.

| Experiment section | What it specifies |
| --- | --- |
| `time`, `world` | Step duration, units, dimensions, boundaries, field grid and transport |
| `types.<name>` | Initial placement, population limits, trainability, mechanics and biochemical channels |
| `observables.features`, `contact` within a type | Local measurements and how to combine signals from neighbors |
| `actions`, `static_actions` within a type | Which actions exist and which the experiment fixes |
| `biophysics` | Physical limits, shared cellular resources and surface interactions |
| `perturbations` within a type, `exogenous` at the top level | Disturbances to cells and externally specified field inputs |
| `rewards` | Score terms, weights, individual or global scope and any unscored initial steps |

The [schemas](biomarl/config/schemas.py) define the available settings.
[Validation](biomarl/utils/validate.py) checks how they fit together.
[`BioMAREnv`](biomarl/envs/adapter/marl_env.py) builds the per-type observation
and action layouts, steps the simulation and supplies reward and critic
inputs. The [mechanics reference](docs/specs/marl_env_mechanics.md) describes
the transition order and state variables in detail.

### Policy and learning

The [generic policy](biomarl/agents/policies/biopolicy.py) uses a shared
Flax network for each trainable type. By default the actor receives the
configured observations and the cell's transcription factor (TF) state.
With `policy.params.receptor_gate=true`, receptor activations computed from
the observations and receptor concentrations replace the raw observations at
the actor input. Critics can use additional population information during
training. The actor still decides from its own inputs.

[Multi-agent PPO (MAPPO)](biomarl/train/mappo.py) collects batched rollouts
and updates the policy and value networks with Optax. The [default training
configuration](biomarl/conf/training/mappo.yaml) separates individual and
global rewards. With `global_credit_mode=env_shared`, individual credit
ends at the end of a cell's life while group credit can continue across
births and deaths. The runner also supports `agent_conditioned` and
`agent_life_gae` for assigning global credit. Check `wG` and `wG_schedule`
when comparing the contribution of the two rewards across training.

### Actions and cell state

The [action packer](biomarl/agents/policies/packer.py) includes only the
components enabled for a type. A trainable type can still have fixed actions.
For example, the population starter fixes receptor production and decay
while the cells control secretion.

| Component | How the generic policy and simulator use it |
| --- | --- |
| Production, decay, release and uptake | Logistic-normal samples bounded by the corresponding rate caps. Surface ligands signal through contact. Secreted molecules enter a shared field. |
| TF state | A positive `biochem.tf_update_alpha` enables a bounded change per TF and a noise scale. The updated state is clipped to `[0, 1]`. |
| Division and death | The policy normally samples Bernoulli decisions. Minimum division and death times gate events. Division also needs an available cell slot. |
| Differentiation | With `actions.differentiate`, the policy samples a Dirichlet vector over the parent type followed by `differentiate_targets`. Stem mode chooses a child's type on division. Otherwise the cell can change type itself. |
| Movement | The Cartesian policy samples bounded velocity components with a tanh transform. In 2D a type can instead steer relative to the cues it senses. |

`biochem.tf_init_mode` supports states shared by type, independent draws per
cell, field-proportional initialization and `maximally_spaced_by_agent`.
The last mode draws from `tf_init_state_count` clusters with spread
`tf_init_state_std`. A same-type daughter inherits the parent's current TF
state. A new cell of a different type uses the target type's initialization.

### Signals and physical units

For a surface ligand or receptor with constant production rate `p` and
effective decay rate `k`, the [biochemical update](biomarl/envs/core/biochem_update.py)
integrates the linear dynamics over the step. For an internal store of a
secreted molecule, `k` includes both decay and release. The implementation
floors the combined loss rate at `0.01`.

```text
c(t + Δt) = c(t) exp(−k Δt) + (p / k) (1 − exp(−k Δt))
amount released = release_rate × integral of c over the step
```

A living cell requests uptake equal to its endocytosis rate times the local
field concentration times the step duration. Each grid element can supply
only the amount present. Spatial fields store concentrations, so deposition
and removal convert between amounts and concentrations using the physical
size of a grid element. A [field solver](biomarl/envs/core/fields.py) can
advance transport in substeps using `world.field_solver.substep_duration`.

Use squared world units per `time.step_unit` for diffusion and inverse time
units for decay. In 2D the grid cells must be square in physical units,
so `size[0] / grid[0]` and `size[1] / grid[1]` must agree. For grid spacing
`h` the solver uses `D_physical / h²` internally. Keep the physical diffusion
coefficient fixed when refining the grid.

### SO(2) observations and steering

The default `directional_encoding` is `cartesian`. In a 2D task with field
`F` and surface ligand `L`, the following type-level block lets a cell sense
directions relative to each other without seeing the world's axes.

```yaml
observables:
  directional_encoding: so2
  features:
    - field:F:mean
    - contact:L:sum
    - grad:F
    - contactdir:L
```

The [encoder](biomarl/envs/core/so2.py) returns the two scalars, the two
vector lengths, their dot product and their signed cross product. A common
rotation preserves all six values. Reflection flips the sign of the cross
product. Sensing noise and observation mutations act on declared cues before
encoding, with one gain for both components of a vector.

For active [SO(2) steering](biomarl/agents/policies/so2_velocity.py), enable
`actions.velocity`, supply at least one vector and set
`static_actions.random_move_scale` to zero. The strongest cue defines the
local frame. Speed is bounded by `physics.vmax`. Collinear cues permit motion
along their line. If all vectors vanish, active velocity is zero.

### Contact-gated active movement

Set `actions.velocity_requires_contact: true` to restrict active movement
to cells touching another living cell at the start of a step. Contact means
the center distance is at most the sum of the current radii, including
across periodic boundaries and between types. The sensing radius and
adhesion padding do not extend this distance.

The gate applies to policy velocity and static random movement. It leaves
the steering cues, passive displacement and division placement intact.
A cell can move away and lose eligibility on the next step.

### Resource-limited machinery

`biophysics.constraints` sets physical limits for action families.
`biophysics.machinery` optionally makes channels compete for a cell's
production, secretion or endocytosis capacity. For total demand `S`,
capacity `C` and sharpness `h`, each participating rate is multiplied by
`(1 + (S / C)^h)^(-1 / h)`. All three groups are disabled by default.

Production can pool surface, secreted and receptor production. A positive
`interference_strength` can penalize splitting production among surface and
secreted channels before the shared limit. Receptors share the capacity
without contributing to that penalty. Secretion has its own interference
setting. A `biophysics.machinery.stress.<type>` reporter can expose effective
production divided by capacity, clipped to `[0, 1]`, on a reserved surface
or secreted channel. Fixed release of a secreted reporter shares the
secretion capacity.

### Perturbations

- Per-type `death_prob` and `proliferation_prob` are subject to the respective
  timers. `transient_population_pulse` can change the count on a schedule or
  target a [disc or rectangle](docs/specs/focal_population_perturbations.md).
  A type's `susceptibility` can make death depend on exposure to a field or
  a surface ligand.
- Mutation timing can be `initialized`, `during` or `growth`. Growth mutations
  affect newborns. Set `perturbations.mutations.apply_at_initialization` to
  include initial cells. Optional `initialization_per_agent_prob` and
  `initialization_per_step_prob` override the corresponding probabilities
  at reset. Biochemical mutations can pin a value or knock out a channel.
- `sensing_noise` perturbs a cell's measurements. On a world field,
  `environment_noise` resamples a multiplier at reset and each step, while
  `spatial_noise` uses a spatial pattern drawn once per episode.

## Extend the framework

### Find the implementation

| Start here | Follow the code to |
| --- | --- |
| [Console entry points](pyproject.toml) | [Starter examples](biomarl/example_cli.py), [Hydra submission](biomarl/submit.py) and the [training runner](biomarl/runner.py) |
| [Experiment loading](biomarl/config/experiments.py) | [Simulator kernels](biomarl/envs/core/), [environment adapters](biomarl/envs/adapter/) and [reward terms](biomarl/rewards/terms/) |
| [Policy construction](biomarl/agents/policies/constructor.py) | [Policy networks](biomarl/agents/policies/), [training](biomarl/train/) and [logging](biomarl/train/loggers.py) |
| [Artifact I/O](biomarl/utils/io.py) | [Runtime selection](biomarl/release_runtime.py), [rollouts](biomarl/utils/trajectory.py), [analysis](biomarl/analysis/) and [rendering](biomarl/viz/) |

The runner reads its packaged defaults from [`biomarl/conf/`](biomarl/conf/).
The separate [`configs/`](configs/) tree includes source-checkout fixtures
and the [local site template](configs/local_config.example.yaml). The
[`scripts/`](scripts/) directory holds utilities and benchmarks, including
a [rendering benchmark](scripts/run_render_benchmark.py) that uses synthetic
trajectories to time drawing and encoding separately from simulation.

### Add a reward or task package

List built-in scores with `uv run --locked biomarl-example rewards`.
The [registry](biomarl/rewards/registry.py) resolves implementations and
[reward composition](biomarl/rewards/compose.py) combines the selected
terms. A term's name identifies it in the results. Its `kind` selects the
implementation, so two terms can use the same function with different scopes.

[Cued aggregation](../tasks/cued_aggregation/) shows how to add a score
without editing the framework. Its [package](../tasks/cued_aggregation/pyproject.toml)
registers a [provider](../tasks/cued_aggregation/src/teloscope_cued_aggregation/rewards.py)
under `biomarl.reward_providers`. The [experiment](../tasks/cued_aggregation/configs/cued_aggregation_basic_environment.yaml)
enables `teloscope.cued-aggregation` in `rewards.providers` and uses the
connectivity score for both individuals and the group. The
[task manifest](../tasks/cued_aggregation/task.yaml) declares the provider,
Hydra choice and required framework capabilities.

Validate an installed task from the repository root.

```sh
uv run --locked biomarl-workspace validate --task-root tasks/cued_aggregation
```

For a new package, add its directory to the explicit [workspace members](../pyproject.toml),
update the root lock with `uv lock` and follow the [portable framework lock
instructions](../README.md#check-or-extend-the-repository) for the new task.
Preserve the training identity of previously published runs.

### Prepare variants and run batches

[`biomarl-experiment`](biomarl/experiment.py) can prepare a variant from a
configuration, artifact or existing variant. The `continue` subcommand
records the parent, overrides and resolved configuration. Use
`uv run --locked biomarl-experiment continue --help` to see the options.
A development variant records its inputs without promising an exact rerun.
`canonicalize` captures and checks a reconstructable environment when needed.

See the [remote launcher guide](../docs/compute.md#remote-launcher-for-research-tasks)
and [worked example](.agents/skills/hpc-launcher/references/site_setup.md)
for site configuration, single deployments and multi-task waves. The
[workspace tools](biomarl/workspace.py) also support isolated task environments.
For artifacts copied out of one, `biomarl-animate --task-root` identifies the
local task. For a canonical replay, supply `--canonical-manifest` and an
empty `--canonical-destination-root`.

## Run tests

Run the onboarding tests at the repository root. Start framework tests
inside `framework/` so that relative fixture paths resolve. Keep
`--all-packages` there to include the task providers.

```sh
uv run --locked pytest -q tests/test_onboarding.py
(cd framework && uv run --locked --all-packages pytest -q tests/test_example_cli.py tests/test_examples.py)
```

The [example tests](tests/test_examples.py) replay both policies and check
their behavior. For the full framework suite, task package tests and release
inventory checks, run the following commands from the root.

```sh
(cd framework && uv run --locked --all-packages pytest tests -n 4)
uv run --locked python scripts/test_tasks.py
uv run --locked python scripts/check_release.py
```

Set `BIOMARL_FULL_TRAIN_TEST=1` to opt into the longer training test in
[`test_train.py`](tests/test_train.py). The [release checker](../scripts/check_release.py)
verifies the task locks, run records and weights and loads each published
policy under its selected runtime.

[Authorship and citation](../README.md#authorship-and-citation) ·
[Apache License 2.0](../LICENSE) · [Notice](../NOTICE)
