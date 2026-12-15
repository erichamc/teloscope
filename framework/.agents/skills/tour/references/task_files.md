# Task files: anatomy and a first task of your own

Read this when the person wants more than a changed number in a copied
example. It covers what each part of a task file does, the built-in scores,
and a recipe that keeps a first task small enough to succeed.

## Anatomy

A task file is one YAML document with five parts. The two starter files,
`framework/examples/population_size/population_size.yaml` and
`framework/examples/find_the_source/find_the_source.yaml`, are commented line by line
and are the best reference: copy from them instead of writing from memory.

| Part | What it sets | Things a newcomer changes |
|---|---|---|
| `time` | How long one simulated step is | rarely |
| `world` | `dim: 0` (well mixed) or `dim: 2` with `size`, `grid` and `boundary`; the `fields` (signals) with how fast each spreads (`diffusion`) and fades (`decay`) | world size, signal spread and decay, sensing noise (`environment_noise`) |
| `types` | One block per cell type: how many (`min_initial`, `max_initial`, `max_agents`), where they start (`initial_placement`), how they move (`physics`), what they sense (`observables.features`), what they control (`actions`), fixed rates (`static_actions`) and disturbances (`perturbations`) | numbers of cells, speed, what is sensed, what is controlled, disturbances |
| `rewards` | The score: named `terms`, each with a `weight` and a `scope` (`global` = one score for the whole group, `individual` = each cell its own) | targets, weights |
| `biophysics` | Limits on rates, and contact mechanics | rarely |

Conventions that trip people up:

- Positions are `[y, x]`, with y pointing down the picture. `size: [10, 20]` is
  10 tall and 20 wide.
- A sense is written `field:<signal>:mean` (level where the cell is),
  `grad:<signal>:x` / `grad:<signal>:y` (which way it rises), or
  `contact:<surface molecule>:sum` (what touching neighbours display).
- A control is on when its channel list is non-empty or its flag is true. A
  channel named under `static_actions` is held at that fixed rate and is not
  learned.
- `trainable: false` makes a type follow its `static_actions` only. Use it for
  sources, obstacles and other scenery.
- Do not name a task file `task.yaml`. That name is reserved for the manifest
  of a task package, and training stops at the start with a message saying so.

## Built-in scores

`uv run --locked biomarl-example rewards` prints every built-in term and whether it can
score the whole group, each cell, or both. The ones below are used by the
starter examples or are simple enough for a first task. Their formulas were
read from the code in `framework/biomarl/rewards/terms/`.

| Term | Scope | Score |
|---|---|---|
| `variable_population_size` | group | `exp(-abs(living cells - target) / permissivity)`, with the target read from the starting value of the world field named by `field` (permissivity 2 unless set) |
| `proliferation` | group | the same shape, with a fixed `target` per cell type |
| `population_band` | group | 1 while the number of living cells is within `target` plus or minus `permissivity`, else 0 |
| `count_ratio` | group | `exp(-abs(ratio - target) / permissivity)`, where the ratio is living `numerator_types` over living `denominator_types` |
| `variable_count_ratio` | group | the same, with the target ratio read from a world field |
| `global_proximity` | group | the average over living cells of `types` of `exp(-distance to the nearest living target_type cell / radius)` |
| `quorum` | each cell | the number of neighbours in contact |
| `survival` | each cell | 1 for every step the cell stays alive |
| `energy` | each cell | minus the squared speed: a cost for moving |

For any other term, read its function in `framework/biomarl/rewards/terms/` before using
it, and test it as described below. Several terms need companion settings
(a target type, a field, a radius) and fail validation with a message that
names what is missing.

## Recipe for a first task

1. **Start from the nearest example.** `uv run --locked biomarl-example copy <name> my_task.yaml`.
   Keep the original; change the copy.
2. **Write the task as three sentences** before editing: what the group should
   achieve and under what challenge; what one cell can sense and control; how
   success is scored. If a sentence is hard to write, the task is not ready.
3. **Change the file to match**, one part at a time, running
   `uv run --locked biomarl-example check my_task.yaml` after each change. The check
   names the first problem in plain words (an unknown signal, a misspelt
   setting, a score that needs a target).
4. **Preview** with `uv run --locked biomarl-example preview my_task.yaml --steps N`,
   with N long enough to include every disturbance. Look at the starting
   layout and what untrained cells do. If untrained cells already score well,
   the score is too easy; if nothing a cell can do changes the score, it is
   impossible.
5. **Ask what the cheapest way to score is.** If the answer is not the
   behaviour of interest, change the task until it is. The usual tools:
   randomise what the cells must respond to (positions, targets, timing), add
   a disturbance the behaviour must survive, or add a small cost for the
   shortcut.
6. **Match the first run’s training length.** For the tour use
   `uv run --locked biomarl-example train population_size --task-file my_task.yaml --updates 128`.
   For a shorter comparison use `--quick` on both runs.
   If the score stays flat in a quick run, possible
   causes are a sense that carries no information (a signal that does not
   reach the cells within a run), a score that is zero almost everywhere (use
   a smooth score such as the `exp(...)` forms above before a 0-or-1 one), or
   a run too short for the behaviour to finish.
7. **Compare trained with untrained** on the same random draw:
   run the replay command printed at the end of training. Repeat it with
   `--random-policy` and a separate `--output` path for comparison.
   Then try a few other seeds. Say what the comparison shows, and what would
   be needed to believe the mechanism (more seeds, a held-out condition, a
   control with the cue removed).

The training settings come from the example named in the `train` command
(simulated groups per round, hours per round, learning settings). They are
listed in `framework/examples/<name>/example.yaml`. A task very different in size from
its parent example may need different settings; the `task-evaluator` skill
reviews that.

## When to leave the tour

For a reusable research package with new rules or interactions, use
`task-config` and study the installed `tasks/` packages. For GPU or cluster
training use `docs/compute.md` from the Teloscope root. An exploratory file
can run on a GPU before it is packaged.
