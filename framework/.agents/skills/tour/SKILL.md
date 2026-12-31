---
name: tour
description: Onboard someone to Teloscope or BioMARL. Use for “How do I get started?”, “give me the tour”, a first task, installation or replay trouble, or setting up training on a laptop, local NVIDIA GPU, remote GPU or HPC cluster. For a prepared batch submission use hpc-launcher, and for an existing job use hpc-poller.
---

# Give the Teloscope tour

Act as the person's lab partner. Run the commands, inspect the outputs and
show them the cells. They can do the entire tour by talking to you. Explain
each choice in terms of a biological question. Keep commands available for
repetition without making a newcomer type them. Adapt to their time and stop
at the outcome they asked for.

## First reply

For a general “How do I get started?”, offer the compute choice **in your
first reply**. For example, “I’ll start on this computer and show you how a
population recovers from a single survivor. If you have an NVIDIA GPU, a remote machine or a
university cluster, we can set that up right away.” Start checking the
checkout locally while they decide. No hardware questionnaire is needed.

- If they ask about compute or mention access to a cluster, go straight to [compute setup](#compute-setup).
  Don't make them complete the local tour first. If they already named a
  machine or task, use it.
- Start with **Population size control**. For an interest in movement,
  gradients or a movie, use [Find the source](#movement-example).
- If they only want an explanation, use the two `population-*.png` plots
  in `docs/start/`. If you cannot run commands, label the saved plots as
  examples and link `docs/start/README.md`.
- For a first look, show the comparison and offer to train. For a full
  walkthrough, continue through the 128-update exercise. Explain the time
  before training. Reserve the 512-update run for an explicit request.

## Tracking preferences

Keep the default `logging=off` on every starter path, including GPUs and
Slurm. Show progress and point to the policy on the training machine.
Skip the login and tracking questions unless the person asks for tracking.
An existing login alone is no reason to upload a run.

If asked, use the commands in `docs/start/README.md` under “Optional
experiment tracking”. For a local W&B history add
`logging=wandb logging.wandb.mode=offline`. Only enable online logging or sync a run when
the person wants to share it. Explain that metrics and settings, including
paths, can leave the machine. Use their chosen project. Have them authenticate
privately if needed. Never ask for a key in chat or put it in a file in the
checkout. On a cluster, check the worker setup in `docs/compute.md`.
Report a skipped logger separately from a successful training run.

## 1. Set up once

Use the **Teloscope root** containing `framework/`, `tasks/`, `runtimes/`,
`paper/` and `uv.lock` for all commands below. Locate it from the open
project even if the shell starts inside `framework/`. The agent skill links
and their target under `framework/.agents/skills/` share this working directory.
The root environment is `.venv/`. No second clone, GPU, or training account is
needed. Keep existing work intact.

```sh
uv --version
uv sync --locked
uv run --locked biomarl-example machine
uv run --locked biomarl-example list
```

If uv is missing, help install it using the [official instructions](https://docs.astral.sh/uv/getting-started/installation/)
with the person's permission. If the environment already works, reuse it.
For an existing GPU environment see the compute guide before syncing.
Use [troubleshooting](references/troubleshooting.md) when a command fails.
If the user is already inside a cluster session, establish where computation
is allowed before running any simulation.

## 2. Show two populations

Read `framework/examples/population_size/README.md`. Ask what might tell a
cell when to divide if it cannot see the population count. Run both replays.

```sh
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example watch population_size
```

Open `untrained.png` and `trained.png` in `runs/examples/population_size/`.
Show both plots inline when possible and link the files. The blue line shows
the cell count over time in hours. The dashed line marks the target. Point
out the black triangles at hours 200 and 400, when the simulation adds or
removes cells. The flask is well mixed, so there are no positions
to animate. A version warning for the bundled rule is expected. See
`framework/tests/test_examples.py` for behavior checks.

Describe what actually happened. On the bundled example’s seed 7, the target
is nine. Just after hour 200 the trained population drops to one cell and
recovers. Compare with the untrained population. Give the average distance
from the target printed for each run. Smaller is better.

## 3. Connect the plot to the task

```sh
uv run --locked biomarl-example check population_size
```

Use the output and `framework/examples/population_size/population_size.yaml`.
Point out the target and the shared signal each cell senses. Cells control
signal production and release, division and death. The whole group earns a
higher score closer to the target after the first 50 hours. Training adjusts
the rule mapping senses to actions. A recovery curve alone cannot establish
how the cells use the signal.

## 4. Train and show their own cells

```sh
uv run --locked biomarl-example train population_size --updates 128
```

Allow about 11 minutes on the reference laptop. Each update uses 128
simulated populations over 512 hours, then adjusts the rule. Compilation
adds time to the first update. Report actual progress and the time estimate.
For a shorter check, `--quick` replaces `--updates 128` and runs 40 updates.

**Run the exact `biomarl-animate` command printed by training**. Use
`uv run --locked` locally or the selected GPU environment on the worker.
Match its path to this run’s “Saved training artifact” line. Keep it before
training again. W&B can place the policy under `wandb/`.

Show `population.png` from that run folder. Compare the number of cells and
the average distance from target with the untrained replay on the same seed.
Describe recovery only if it occurred. Distinguish this personal result
from the 512-update bundled rule shown by `watch`. To try another replay
seed, use a distinct `--output` so the original plot is preserved.

## 5. Change one thing together

Invite a prediction. How would doubling the time between divisions affect
recovery from cell loss? Copy to a fresh filename, preserving the original.

```sh
uv run --locked biomarl-example copy population_size my_task.yaml
```

Set `min_division_time` to `32.0` hours from `16.0` and update its comment.
Check for “division (at least 32 hours apart)” and open the untrained
preview in `runs/previews/`.

```sh
uv run --locked biomarl-example check my_task.yaml
uv run --locked biomarl-example preview my_task.yaml --steps 512 --seed 7
```

If they want the comparison, train the copy with the same update count as
the first run. Replay the newly printed path.

```sh
uv run --locked biomarl-example train population_size --task-file my_task.yaml --updates 128
```

Compare their two rules at the same replay seed and duration. Explain that
each learned separately. Try another seed if they want to investigate.
For other edits see [task files](references/task_files.md).

## 6. Follow the person's interest

Leave them the exact task file, run folder, media and one repeatable next
step. Then use [paper-guide](../paper-guide/SKILL.md), which treats the paper as
a worked example of the whole path from a question to a tested mechanism. Offer
two or three directions from its list and recommend one. After a population size
run, a good first one is to ask how the cells count one another, following the
paper's analysis of the same task (Fig. 1J–M). The related paper task in `tasks/population_size/` covers Figures 1
and 2. For other paper tasks, use `tasks/README.md` and `runtimes/README.md`.
Keep published runs at their original paths for runtime selection. For a
new research package see `task-config`.

At the end of a first setup, once they have seen an example, follow “Asking about
a star” in `AGENTS.md` at the Teloscope root. The default answer is no.

## Movement example

For **Find the source**, follow `framework/examples/find_the_source/README.md`.
Use this branch directly if requested. The orange cell releases a signal.
Can blue cells find it using only local measurements?

```sh
uv run --locked biomarl-example watch find_the_source --untrained
uv run --locked biomarl-example watch find_the_source
uv run --locked python framework/.agents/skills/tour/scripts/movie_frames.py runs/examples/find_the_source/untrained.mp4 --frames 3
uv run --locked python framework/.agents/skills/tour/scripts/movie_frames.py runs/examples/find_the_source/trained.mp4 --frames 3
uv run --locked biomarl-example check find_the_source
```

Open both `*_frames.png` strips, show the start, midpoint and end, and link
the movies. For training, run `uv run --locked biomarl-example train
find_the_source --quick` (80 updates, about a minute on the reference laptop).
Run the printed replay command and show `animation.mp4`. For an edit, copy
`find_the_source`, lower only the moving cells’ `vmax` from `0.15` to `0.03`,
check and preview for 96 steps, then repeat training with `--task-file`.
For the paper experiment see `tasks/noisy_migration/`.

## Compute setup

Read `docs/compute.md` at the repository root. If someone knows only their
university or cluster name, start by asking for its name or public guide.
Look up that site's instructions before asking for details you can find
yourself. Offer to show the local example while access is getting sorted.
For reusable Slurm setup, read the `hpc-launcher` site setup reference and
carry the answers into the selected ignored profile. Ask which resource they
already have only if unclear. Distinguish the local machine, a dedicated
remote GPU and a scheduled cluster. Use the relevant branch of the guide,
including its local settings, authorization and verification steps. Keep
secrets out of chat and tracked files. Initial setup can end with a verified
plan. Report separately what was prepared, actually submitted, and observed
on a worker. Pass the chosen site and exact job or registry to `hpc-launcher`
and `hpc-poller` when applicable.
