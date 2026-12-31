# BioMARL

BioMARL is the simulation and training framework of [Teloscope](../README.md).
Teloscope designs multicellular circuits de novo: given a biological task, it
finds a circuit that performs the task by multi-agent reinforcement learning
and formalizes that circuit as an interpretable mathematical model. BioMARL
provides the multicellular model, the learning algorithm and the tools used
to analyze, perturb and render trained policies. It is implemented in JAX,
with Flax and Optax, and simulates cells in well-mixed, one-dimensional or
two-dimensional worlds.

Cells are simulated as individual agents. Each cell has an internal state,
senses only its local environment and acts on what it senses. All cells of a
type share one policy, a small neural network that maps what a cell senses to
a probability distribution over its actions. The policy stands in for the
cell's intracellular signaling network. Two cells of the same type therefore
behave differently only because of differences between their local
environments or internal states, and because actions are sampled.

For example, in [Population size control](examples/population_size/population_size.yaml)
a cell senses a target signal and a cytokine that the cells secrete. The
simulator counts the cells to compute the reward. The policy must decide when
to divide or die without access to that count.

**Using the framework** —
[Run an example](#run-an-example) · [Train a task](#train-a-task) ·
[Replay a saved run](#replay-a-saved-run) · [Extend the framework](#extend-the-framework) ·
[Run tests](#run-tests)

**Model and method** —
[The multicellular model](#the-multicellular-model) · [Learning](#learning) ·
[From trained policy to mechanism](#from-trained-policy-to-mechanism) ·
[Performance](#performance) · [Configuration reference](#configuration-reference)

## Overview of the method

Design proceeds in four stages, each of which corresponds to a part of this
framework.

| Stage | What happens | Where |
| --- | --- | --- |
| Task specification | An experiment file configures the environment, the capabilities and constraints of each cell type, and a reward that scores the collective outcome | [Schemas](biomarl/config/schemas.py), [reward terms](biomarl/rewards/terms/), [task packages](../tasks/README.md) |
| Learning | Reinforcement learning finds a policy for each cell type that achieves high reward, starting from random weights | [Environment](biomarl/envs/), [policies](biomarl/agents/policies/), [MAPPO](biomarl/train/mappo.py) |
| Formalization | Each trained policy is reduced to a small set of equations, which are tested by running them in the simulator in place of the policy | [Analysis](biomarl/analysis/), [mechanism skills](skills/) |
| Explanation | A mathematical model links the cell-level equations to the emergent behavior of the collective | [Mechanism records](../tasks/README.md) in each task's `runs/<run>/mechanism/` |

Language-model coding agents assist at each stage, working under written
instructions (skills) in [`.agents/skills/`](.agents/skills/) and
[`skills/`](skills/). The [task-config](.agents/skills/task-config/SKILL.md)
skill translates a plain-language description of a biological task into
reward terms, an environment configuration and tests. The
[task-evaluator](.agents/skills/task-evaluator/SKILL.md) skill assesses the
validity of the reward and the learnability of the task. Further skills
launch and monitor training and assess whether the learned behavior matches
the task specification. The [mechanism-explainer](skills/mechanism-explainer/SKILL.md)
and [mechanism-grader](skills/mechanism-grader/SKILL.md) skills extract and
validate mechanisms.

## Run an example

All shell examples on this page start in the **Teloscope repository root**,
the directory containing `framework/`, `tasks/`, `runtimes/` and `paper/`.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run
the following commands. The first sync downloads dependencies into the shared
`.venv` using the [workspace lock](../uv.lock). The lock inside `framework/`
is for standalone snapshots.

```sh
uv sync --locked
uv run --locked biomarl-example list
uv run --locked biomarl-example check population_size
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example watch population_size
```

The two simulations are written to `untrained.png` and `trained.png` in
`runs/examples/population_size/`. Both use seed 7. Black triangles mark the
scheduled perturbations at hours 200 and 400. Just after the first, the
trained population falls to one cell and then recovers toward the target of
nine. The bundled weights can trigger a
[version warning](../runtimes/README.md#what-the-checks-establish).

For a spatial example, run `uv run --locked biomarl-example watch find_the_source`
and open `runs/examples/find_the_source/trained.mp4`, in which cells move
toward a signal from a fixed source. The [two example cards](examples/README.md)
describe what each cell senses and how each task is scored.

The [first experiment](../docs/start/README.md) describes training on a CPU
step by step. Alternatively, open Teloscope in a coding assistant and ask
**“How do I get started?”** for the [guided tour](.agents/skills/tour/SKILL.md).
The [compute guide](../docs/compute.md) covers a separate GPU environment, a
remote machine and Slurm jobs.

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

**To simulate the newly trained policy, run the `biomarl-animate` command
printed at the end of training.** It points to the new artifact and uses the
example's replay settings. `biomarl-example watch` always uses the bundled
example.

### Inspect a cell's decisions

Immediately after the population training command above, the division and
death probabilities of a type A cell at reset can be inspected as follows.
This reads the latest local run path from `runner_summary.json`. Save that
path before launching another run in the same directory.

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
choice or `experiment_file=` for a YAML path relative to the directory in
which the command is run. Reserve `task.yaml` for a task package's manifest.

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
For a newly trained run, pass the artifact path printed by the runner directly
to `biomarl-animate`. The `biomarl-runtime check` command only accepts
published runs. `--steps` counts simulation steps in this replay. Set `--seed`
to compare policies from the same initial draw.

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

## The multicellular model

An experiment defines what is possible in the simulation and how it is
scored. The runner defines how to train. To trace a task through the code,
start with the commented
[Find the source experiment](examples/find_the_source/find_the_source.yaml).
The [mechanics reference](docs/specs/marl_env_mechanics.md) describes the
transition order and state variables in full detail.

### Cells and the simulation world

A simulation contains one or more cell types in a world that is either well
mixed (zero-dimensional) or spatial (one- or two-dimensional, with periodic
or no-flux boundaries). Time advances in steps of configurable length. The
paper uses 1 h throughout. Length units are typically dimensionless.

The world holds one extracellular field for each secreted ligand. Each field
has a diffusion coefficient *D*, a first-order decay rate *k* and an initial
condition. In a well-mixed world a field is a scalar concentration. A field
can also be driven by an external function of position and time that cells
do not control. External fields supply target values, cues and gradients.

Each cell carries the following state:

- an intracellular store of each ligand it can express, secreted or
  surface-bound;
- the time since its last division;
- its cell type and a transcription factor (TF) state vector;
- any heritable mutations;
- in spatial worlds, a position and a radius.

### What a cell senses

A policy receives only quantities available at its own cell:

- the concentration of each sensed field, which in spatial worlds is the
  value at the grid site containing the cell's center;
- in spatial worlds, the local gradient of each sensed field;
- for each sensed surface ligand, its level on the cells in contact and the
  direction toward those cells;
- the cell's own TF state.

Policies have no access to a cell's position, to cell counts or to the state
of any other cell.

Gradients and contact directions are supplied to the policy in one of two
forms, set by `observables.directional_encoding`. In the world-frame form
(`cartesian`, the default) they are given as *x* and *y* components, and the
cell sets its active velocity in the same frame. This assumes that all cells
share an orientation, as a tissue-wide polarity cue would provide. In the
rotation-invariant form (`so2`), the policy receives the magnitude of each
sensed vector and the dot and cross products of pairs of sensed vectors. A
cell can then compare the directions of different gradients but has no
external reference direction. The paper used the rotation-invariant form in
the protuberance task and the symmetry-breaking tasks. See
[SO(2) observations and steering](#so2-observations-and-steering).

### What a cell controls

At each step a policy sets the following actions for its cell, provided that
they are enabled for the cell type:

- the production rate and intracellular decay rate of each ligand, and the
  release rate of each secreted ligand;
- the uptake rate of each extracellular ligand;
- the probability of dividing and the probability of dying during the step;
- in spatial worlds, an active velocity;
- the probability of differentiating into each permitted cell type.

Each rate is bounded between zero and a configured maximum, and active speed
by a maximum speed. Any action can instead be fixed to a constant by the
configuration (`static_actions`). A cell type whose actions are all fixed is
not trained. Such non-player cells (NPCs) execute pre-defined programs, which
allows the design of circuits that interact with a pre-existing cellular
environment. The [action packer](biomarl/agents/policies/packer.py) includes
only the components enabled for a type.

### One time step

In each step the simulator performs nine operations in order.

1. **Actions.** The policy of each living cell is evaluated on the cell's
   current observations, and the cell's actions are sampled from the output.
   Fixed actions and mutations are applied, and rates are clipped to their
   maxima.
2. **Movement.** In spatial worlds, cells move according to their active
   velocities and contact forces.
3. **Intracellular stores.** Each ligand store is updated from its production
   and loss rates.
4. **Exchange with fields.** Released ligand is added to the extracellular
   field at the cell's position, and ligand taken up by the cell is removed
   from it.
5. **Death, division and differentiation.** These life-cycle events are
   sampled and applied in that order, subject to minimum cell cycle times and
   cell type capacities.
6. **Timers.** The time since last division advances and is reset for cells
   that divided.
7. **Fields.** Extracellular fields diffuse and decay.
8. **Perturbations.** Configured perturbations are applied.
9. **Observations and rewards.** Each cell's observations and the rewards are
   computed from the resulting state.

*Intracellular stores.* Within a step, the production rate *p* and loss rate
*k* of a store *x* are constant, so the store follows d*x*/d*t* = *p* − *kx*,
which the [biochemical update](biomarl/envs/core/biochem_update.py) integrates
exactly over the step. For a secreted ligand the loss rate is the sum of the
intracellular decay rate and the release rate. The implementation floors the
combined loss rate at `0.01`.

```text
x(t + Δt) = x(t) exp(−k Δt) + (p / k) (1 − exp(−k Δt))
amount released = release_rate × integral of x over the step
```

*Uptake.* A living cell requests uptake equal to its endocytosis rate times
the local field concentration times the step duration. Each grid element can
supply only the amount present. Spatial fields store concentrations, so
deposition and removal convert between amounts and concentrations using the
physical size of a grid element.

*Division and death.* Division and death are random events that occur with
the probabilities set by the policy but are constrained by the simulator. A
cell can divide only if the minimum division time has elapsed since its last
division and its cell type is below its maximum cell number. At division the
intracellular stores are split equally between the two daughters, and both
division timers are reset. In spatial worlds the daughter is displaced from
the parent in a random direction.

*Maximum cell number.* Each cell type has a maximum number of cells, and a
type at its maximum cannot divide. So that learned circuits do not rely on
this ceiling, the maximum should be set above the intended steady-state
population size and, where needed, the reward should penalize populations at
the maximum.

### Spatial mechanics

*Movement and contact forces.* Cell movement is overdamped. The velocity of
cell *i* is the sum of its active velocity, clipped to the maximum speed of
its type, and the forces from cells in contact with it. For two cells of
radii *r<sub>i</sub>* and *r<sub>j</sub>* whose centers are a distance
*d<sub>ij</sub>* apart, the force on *i* acts along the line between the
centers with signed strength

$$q_{ij} = \left(k_{\mathrm{adh}} + \mathbf{s}_i^{\mathsf{T}} A\, \mathbf{s}_j\right)\left[1 - \frac{d_{ij}}{r_i + r_j + a}\right]_+ - \left(k_{\mathrm{rep}} + \mathbf{s}_i^{\mathsf{T}} R\, \mathbf{s}_j\right)\left[r_i + r_j - d_{ij}\right]_+$$

Positive values attract and [*z*]₊ = max(*z*, 0). Here *a* is the distance
beyond contact over which adhesion acts, *k*<sub>adh</sub> and
*k*<sub>rep</sub> are baseline adhesion and repulsion strengths,
**s**<sub>*i*</sub> is the vector of surface ligand levels on cell *i*, and
*A* and *R* are matrices of adhesion and repulsion affinities between surface
ligands. The affinities are fixed constants of the task. However, because a
policy can set its cell's surface ligand levels, the adhesion between two
cells can nevertheless be learned. See
[surface mechanics](biomarl/envs/core/surface_mechanics.py).

*Fields.* Each field *c* obeys

$$\frac{\partial c}{\partial t} = D\nabla^2 c - kc$$

on a regular grid and is integrated with a [spectral solver](biomarl/envs/core/fields.py)
(Fourier modes for periodic boundaries, cosine modes for no-flux boundaries).
The solver can advance transport in substeps using
`world.field_solver.substep_duration`.

*Units.* Use squared world units per `time.step_unit` for diffusion and
inverse time units for decay. In 2D the grid cells must be square in physical
units, so `size[0] / grid[0]` and `size[1] / grid[1]` must agree. For grid
spacing `h` the solver uses `D_physical / h²` internally. Keep the physical
diffusion coefficient fixed when refining the grid. The length scale of a
field is √(*D*/*k*).

*Killing.* A cell type can be made susceptible to killing
(`susceptibility`). A susceptible cell dies with a probability that increases
with its exposure to a specified surface ligand or field. This was used in
the Immune surveillance task.

### Initial conditions, randomness and perturbations

*Initial conditions.* At the start of each simulation, the number of cells of
each type is drawn uniformly from a range of integers, or is fixed when the
two bounds are equal. In spatial worlds, initial positions are drawn at
random within the world or a specified region, or assigned with equal
spacing. The time since last division of each initial cell is drawn uniformly
between zero and the minimum division time, so that divisions are not
synchronized.

*Randomness.* Simulations are stochastic. Actions for each cell at each step
are sampled from the policy output distributions, both in training and in
simulations of trained policies. Cell divisions are randomly oriented, and
perturbations are applied according to configured random distributions.

*Perturbations.* Perturbations encourage policies that are robust and exhibit
active feedback control. Three kinds were used in the paper.

- **Population pulses.** At fixed or random intervals, a random number of
  cells is added to or removed from a cell type
  (`transient_population_pulse`). A pulse can also target a
  [disc or rectangle](docs/specs/focal_population_perturbations.md).
- **Background death and division.** Every cell dies, and divides, with a
  fixed baseline probability per step that is independent of its policy
  (`death_prob`, `proliferation_prob`), subject to the respective timers.
- **Heritable changes to sensing.** A cell's observation of one ligand is
  multiplied by a gain for the remainder of the cell's life and for the lives
  of its progeny. The gain can be zero (loss of sensing), drawn from a
  distribution (noisy sensing) or high (positive missensing).

Mutation timing can be `initialized`, `during` or `growth`. Growth mutations
affect newborns. Set `perturbations.mutations.apply_at_initialization` to
include initial cells. Optional `initialization_per_agent_prob` and
`initialization_per_step_prob` override the corresponding probabilities at
reset. Biochemical mutations can pin a value or knock out a channel. In
addition, `sensing_noise` perturbs a cell's measurements. On a world field,
`environment_noise` resamples a multiplier at reset and each step, while
`spatial_noise` uses a spatial pattern drawn once per episode.

## Learning

### Policies and value functions

*Policy network.* All cells of a type share one policy, a multilayer
perceptron implemented in Flax by the
[generic policy](biomarl/agents/policies/biopolicy.py). Its input is the
cell's observation vector concatenated with its TF state. Each hidden layer
is fully connected and is followed by layer normalization and a tanh
nonlinearity, with orthogonal weight initialization. The paper used two
hidden layers of 16 units in the well-mixed tasks and of 16 to 64 units in
the spatial tasks. With `policy.params.receptor_gate=true`, receptor
activations computed from the observations and receptor concentrations
replace the raw observations at the policy input.

*Action distributions.* The network outputs the parameters of a probability
distribution for each action, and the action is sampled from it at every
step. Hidden layers are shared across actions, and each group of actions has
its own output layer.

| Action | Distribution |
| --- | --- |
| Ligand production, decay, release and uptake rates | Logistic-normal, bounded between zero and the maximum rate |
| Division and death | Bernoulli |
| Active velocity, world frame | Tanh-squashed normal for each component, bounded by the maximum speed |
| Active velocity, rotation-invariant | One weight for each vector the cell senses. The velocity is the weighted sum of these vectors plus noise along them, rescaled to stay below the maximum speed |
| Differentiation | Dirichlet over the parent type followed by the permitted target types (`differentiate_targets`). In stem mode the choice sets a child's type on division. Otherwise the cell itself changes type |
| TF state update | Bounded increment and noise amplitude |

*Memory.* Policies have no recurrent state. Intracellular memory is
represented explicitly by the TF state, a vector **T** with entries between 0
and 1. When TF updates are enabled by a positive `biochem.tf_update_alpha`
(α), the policy also outputs an increment **δ** and a noise amplitude **σ**,
each bounded by α, and the state is updated as

$$\mathbf{T} \leftarrow \mathrm{clip}\left(\mathbf{T} + \boldsymbol{\delta} + \boldsymbol{\sigma}\,\boldsymbol{\xi},\; 0,\; 1\right), \qquad \boldsymbol{\xi} \sim \mathcal{N}(0, I)$$

With TF updates disabled, as in the population size, cell type ratio and
protuberance policies of the paper, the TF vector is a constant label of cell
type, and the only memory in the system is in intracellular stores,
extracellular fields, cell positions and division timers.
`biochem.tf_init_mode` supports states shared by type, independent draws per
cell, field-proportional initialization and `maximally_spaced_by_agent`,
which draws from `tf_init_state_count` clusters with spread
`tf_init_state_std`. A same-type daughter inherits the parent's current TF
state. A new cell of a different type uses the target type's initialization.

*Value functions.* The value functions used in training are separate
multilayer perceptrons with the same layer structure. They can use a summary
of the population during training. The policy still decides from its own
inputs.

### Rewards

One complete simulation of a task, starting from a random initial condition
and running for a fixed number of steps, is an episode. The reward is a
number computed at the end of every step from the state of the simulation,
for example from the number, types or positions of the living cells. A reward
is a weighted sum of terms, and each term belongs to one of two streams. The
**individual** stream gives each cell its own reward at each step. The
**global** stream gives one reward per simulation at each step, shared by all
cells. A term can be restricted to selected cell types. An objective can
therefore apply to single cells, to one cell type or to the whole population.

Some objectives depend on behavior over time, such as persistence of an
elected organizer or traveling waves of secretion. These use terms computed
from the recorded trajectory of the whole episode and then added to either
stream.

Rewards are best specified at a high level. A reward should state what the
collective must achieve and not how to achieve it, since fine-grained terms
can prescribe a mechanism and exclude solutions that would have succeeded.
The most common failure is a reward that favors a degenerate solution, such
as population collapse or saturation.

### Credit assignment across cell birth and death

Learning requires an estimate, for each action, of how much better the
outcome was than expected. This estimate, the advantage, compares the rewards
that follow an action with the prediction of a value function. Advantages are
computed by generalized advantage estimation (GAE), with discount factor γ
and parameter λ.

Because cells are born and die during an episode, an action can benefit the
population after the cell that took it has died. Cell death itself is the
clearest case: a cell that dies to the benefit of the population collects no
further reward. [MAPPO](biomarl/train/mappo.py) therefore maintains the two
reward streams separately (`training.use_two_stream_rewards`), each with its
own value function and advantage. The
[two-stream specification](docs/specs/mappo_two_stream_rewards_and_gae.md)
gives the design in detail.

*Individual stream.* Each cell type has an individual value function that
predicts future individual reward. The individual advantage calculation for a
cell ends when the cell dies or at the end of the episode.

*Global stream.* The treatment of the global stream is selected by
`training.global_credit_mode`.

| Mode | Global advantage | Used for |
| --- | --- | --- |
| `env_shared` | A global value function takes a summary of the population and gives one value and one advantage for each simulation at each step. This advantage is assigned to every cell that was alive and acted at that step. The calculation runs to the end of the episode whatever happens to the acting cell, so that an action is credited with global rewards earned after the cell has died | Well-mixed tasks |
| `agent_life_gae` | Each cell type has an additional value function *V<sub>i</sub>* that predicts the global return from the state of cell *i* together with the population summary. The advantage of cell *i* follows the cell for as long as it lives and then switches to the estimate for the whole simulation | Spatial tasks, in which cells in different locations have different prospects for the population's reward |
| `agent_conditioned` | A per-cell value function is trained against the simulation-level global return, without following the cell through time | Alternative for comparison |

In `agent_life_gae`, with global reward *r*<sub>G</sub>,

$$A_i(t) = r_G(t) + \gamma V_{\mathrm{next}} - V_i(t) + \gamma\lambda A_{\mathrm{next}}$$

where (*V*<sub>next</sub>, *A*<sub>next</sub>) are those of cell *i* at
*t* + 1 if the cell is still alive, and those of the whole simulation
otherwise. The switch is made when a cell dies or differentiates, or when its
place in the population array is taken by a newborn cell within the same
step.

### Policy update

Policies are trained with a variant of multi-agent proximal policy
optimization (MAPPO), implemented in JAX with Flax and Optax. The individual
and global advantages each enter their own clipped surrogate objective,
*S*<sub>I</sub> and *S*<sub>G</sub>. The two are combined with a weight
*w*<sub>G</sub> (`training.wG`) between 0 (individual advantage only) and 1
(global advantage only):

$$L_{\mathrm{actor}} = -(1 - w_G)\,\mathbb{E}[S_I] - w_G\,\mathbb{E}[S_G] - c_H\,\mathbb{E}[H]$$

*H* is the entropy of the policy and *c*<sub>H</sub> its coefficient.
Expectations are taken over living cells only. Advantages are normalized
separately for the two streams, and the targets of each value function are
normalized with running statistics.

The two streams have complementary weaknesses as training signals. Individual
rewards cannot directly reinforce behavior that benefits the collective but
not the acting cell. Global rewards can, but every cell receives the same
signal whatever its own contribution, which makes learning less efficient.
The weight *w*<sub>G</sub> can be held fixed or increased across training
updates (`training.wG_schedule`). Check both settings when comparing the
contribution of the two rewards across training.

### Training protocol

In each training update, a batch of episodes run in parallel
(`compute.num_envs`) is reset and simulated for a fixed number of steps
(`training.horizon`) with the current policies. The recorded observations,
actions and rewards are then used for several epochs of minibatch gradient
updates of the policies and value functions. In the paper, training used 32
to 512 parallel environments, horizons of 96 to 512 steps and 512 to 1,024
updates on a single GPU, with γ = 0.9, a learning rate of 5 × 10⁻⁴ and four
epochs per update unless stated otherwise. Each task was trained from several
random seeds.

The [packaged defaults](biomarl/conf/training/mappo.yaml) differ from the
paper's settings in places. The settings of each published run are saved in
its `configs/training.json`.

## From trained policy to mechanism

A trained policy is a set of network weights. To obtain an interpretable
circuit, each policy is reduced to a small set of equations for how a cell
responds to what it senses, and these equations are tested by using them to
control the cells in the simulator.

### Simulating and perturbing trained policies

Trained policies are simulated from multiple random initializations, by
default in the environment used in training.
[Trajectory capture](biomarl/analysis/capture.py) records the observations
and actions of each cell over time. Causal interventions on the environment
or on policy inputs and outputs establish necessity and sufficiency for an
observed behavior. These include setting or scaling a sensed input, scaling
an action, setting cell counts at a chosen time, removing selected cells, and
blocking division or death.

### Response functions

The response function of a policy for an action is the mean action produced
by the network as a function of one or two sensed inputs, with the remaining
inputs held at typical values recorded from living cells in simulations
([`PolicyProbe`](biomarl/analysis/policy_probe.py),
[policy profiles](biomarl/analysis/symbolic.py)). Proliferation and death are
reported as effective probabilities per step, accounting for environment
constraints such as the minimum cell cycle time. Net growth is the
proliferation probability minus the death probability, and stable points are
the input values at which net growth crosses from positive to negative.

### Symbolic fitting and substitution

For well-mixed tasks, each response function is fit by a constant, a single
Hill term or a sum of Hill terms, where a Hill term is

$$h(x) = \frac{g\,x^{n}}{K^{n} + x^{n}}$$

with gain *g*, half-maximal concentration *K* (EC50) and Hill coefficient
*n*. A product of two Hill functions describes a biphasic response. To test a
symbolic circuit, the fitted functions are run in place of the neural network
policy in the same simulator, with the same division timer and perturbations.
A symbolic circuit is an adequate description of the learned behavior if it
performs the task in place of the network while using similar response
functions. The fits used in the paper are saved with their runs, for example
in [Population size control](../tasks/population_size/runs/naive/mechanism/).

### Agent-assisted extraction for spatial policies

In spatial tasks a cell's response depends on several inputs at once and on
its position in the tissue. Language-model coding agents therefore construct
mechanistic models of the trained policies, working under the
[mechanism-explainer](skills/mechanism-explainer/SKILL.md) instructions. An
agent is given the trained policy, the task configuration, the simulator
source code and tools to run the policy, and delivers three things:

1. a one-paragraph account of how cells change one another's conditions and
   how this feedback produces the collective behavior;
2. a symbolic controller for each cell type, consisting of a small number of
   equations with few parameters that map a cell's local observations to its
   actions;
3. a mathematical model that links these local rules to the behavior of the
   tissue.

The agent records the observations and actions of cells and their neighbors
across spatial contexts, keeps alternative explanations in play, and chooses
interventions in the simulator to discriminate among them.

The symbolic controller is required to reproduce the collective behavior of
the network policy and its response to interventions. It is not required to
match the network's outputs input by input. An extracted mechanism is
therefore the simplest supported account that was found of how the task is
performed. It is not a claim to be the unique or complete computation
implemented by the neural network.

### Validation of extracted mechanisms

Before final testing, the symbolic controller, the explanation, its
predictions and the criteria for agreement are fixed. A second agent, working
under the [mechanism-grader](skills/mechanism-grader/SKILL.md) instructions,
then assesses each mechanism against six requirements.

1. **Task performance.** The symbolic controller, run in the original
   simulator in place of the network, performs the task.
2. **Collective behavior.** Establishment, maintenance, recovery and failure
   of the behavior resemble those of the network policy.
3. **Compactness.** The stated rules, with few meaningful parameters, are the
   ones that operate.
4. **Mathematical model.** The model links cell rules to collective behavior
   and makes quantitative predictions that are confirmed in simulation.
5. **Causal support.** Interventions in both the network and symbolic systems
   favor the proposed mechanism over alternatives.
6. **Independent reconstruction.** A new implementation written from the
   short specification alone passes the same tests.

Symbolic and network policies are compared in simulations paired by random
seed. The mechanism of each survey task is saved with its run, for example in
[Noisy migration](../tasks/noisy_migration/), as a symbolic policy, its
mathematics and the record of its tests.

## Performance

The simulator advances an entire batch of simulations in one compiled,
vectorized call. Cell populations are held in arrays whose size is the
maximum cell number, with a mask marking living cells, so that division and
death change the mask and not the array shapes. Contacts between cells are
found by comparing all pairs for small populations and with a
[uniform grid of spatial bins](biomarl/envs/core/neighbors.py) for larger
ones. Fields are updated with spectral solvers, whose cost depends on the
grid size and not on the number of cells. Training handles multiple cell type
policies, hundreds of individually acting cells and hundreds of parallel
simulations. The [benchmarks](biomarl/perf/) measure training throughput and
simulator step time, and a [rendering benchmark](scripts/run_render_benchmark.py)
times drawing and encoding separately from simulation.

## Configuration reference

| Experiment section | What it specifies |
| --- | --- |
| `time`, `world` | Step duration, units, dimensions, boundaries, field grid and transport |
| `types.<name>` | Initial placement, population limits, trainability, mechanics and biochemical channels |
| `observables.features`, `contact` within a type | Local measurements and how to combine signals from neighbors |
| `actions`, `static_actions` within a type | Which actions exist and which the experiment fixes |
| `biophysics` | Physical limits, shared cellular resources and surface interactions |
| `perturbations` within a type, `exogenous` at the top level | Perturbations to cells and externally specified field inputs |
| `rewards` | Reward terms, weights, individual or global stream and any unscored initial steps |

The [schemas](biomarl/config/schemas.py) define the available settings.
[Validation](biomarl/utils/validate.py) checks how they fit together.
[`BioMAREnv`](biomarl/envs/adapter/marl_env.py) builds the per-type
observation and action layouts, steps the simulation and supplies reward and
value function inputs.

### SO(2) observations and steering

In a 2D task with field `F` and surface ligand `L`, the following type-level
block lets a cell sense directions relative to each other without access to
the world's axes.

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
to cells touching another living cell at the start of a step, as in the
protuberance task. Contact means the center distance is at most the sum of
the current radii, including across periodic boundaries and between types.
The sensing radius and adhesion padding do not extend this distance.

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
[`scripts/`](scripts/) directory holds utilities and benchmarks. The
[symbolic proposals](biomarl/train/symbolic_proposals/README.md) package
generates candidate symbolic policies for a task with a language model and
evaluates them in isolated simulations.

### Add a reward or task package

List built-in reward terms with `uv run --locked biomarl-example rewards`.
The [registry](biomarl/rewards/registry.py) resolves implementations and
[reward composition](biomarl/rewards/compose.py) combines the selected
terms. A term's name identifies it in the results. Its `kind` selects the
implementation, so two terms can use the same function in different streams.

[Cued aggregation](../tasks/cued_aggregation/) shows how to add a reward
without editing the framework. Its [package](../tasks/cued_aggregation/pyproject.toml)
registers a [provider](../tasks/cued_aggregation/src/teloscope_cued_aggregation/rewards.py)
under `biomarl.reward_providers`. The [experiment](../tasks/cued_aggregation/configs/cued_aggregation_basic_environment.yaml)
enables `teloscope.cued-aggregation` in `rewards.providers` and uses the
connectivity term in both the individual and global streams. The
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

Run the default tests at the repository root with `uv run --locked pytest -n 4`.
They cover the core of the framework in about 40 seconds. Start the other
framework tests inside `framework/` so that relative fixture paths resolve,
and keep `--all-packages` there to include the task providers. After a change
to the environment, for example, add `tests/test_env.py`, or
only the part concerned, as in `pytest tests/test_env.py -k mutation`.
Run the onboarding and example tests with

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
