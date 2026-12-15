# Starter examples

Small tasks that run on a laptop, each with a commented task file, tested
training settings, a trained policy you can replay at once, and a short card
that says what to look for. They are the quickest way to see what BioMARL does
and the easiest place to start a task of your own.

| Example | Question | You get | Full training |
|---|---|---|---|
| [`population_size`](population_size/README.md) | Can dividing cells hold their number at a target, and recover after cells are added or removed? | a plot of cell numbers over time | 40 to 50 minutes on a laptop CPU |
| [`find_the_source`](find_the_source/README.md) | Can moving cells follow a signal to a source that lies in a new direction in every run? | a movie | about 6 minutes on a laptop CPU |

## Ask for the tour

From the Teloscope root, ask your coding assistant **“How do I get started?”**
Tell it if you have access to a [GPU or cluster](../../docs/compute.md).
The [tour](../.agents/skills/tour/SKILL.md) can run the examples, show you
the plots or movies, and help you change one thing. Start with **Population
size control** for a first training run (128 updates). For a movie, ask
for **Find the source**. The
[manual walkthrough](../../docs/start/README.md) follows the same steps.

## Quick reference

Run from the **Teloscope root** beside `framework/` and `tasks/`.
Run the `biomarl-animate` line printed after each training run to see your
own rule. The two `watch` commands always use the bundled example.

```sh
uv sync --locked
uv run --locked biomarl-example list
uv run --locked biomarl-example watch population_size
uv run --locked biomarl-example watch population_size --untrained
uv run --locked biomarl-example check population_size
uv run --locked biomarl-example train population_size --updates 128
```

For a shorter run, use `--quick` in place of `--updates 128` (40 updates).
To try slower division, copy the task, change `min_division_time` to `32.0`
hours and check the changed value before training again.

```sh
uv run --locked biomarl-example copy population_size my_task.yaml
```

```sh
uv run --locked biomarl-example check my_task.yaml
uv run --locked biomarl-example preview my_task.yaml --steps 512 --seed 7
uv run --locked biomarl-example train population_size --task-file my_task.yaml --updates 128
```

Use `uv run --locked biomarl-example show population_size` for the example card.
The `machine` and `rewards` commands list available devices and built-in scores.

## What is in an example folder

| File | What it is |
|---|---|
| `README.md` | The card: the question, what to look for, what was measured, things to try |
| `<name>.yaml` | The task file: world, cell types, what cells sense and control, the score |
| `example.yaml` | Tested training settings and the measured training time |
| `trained/` | A trained policy and the configuration it was trained with |

## What the examples show, and what they do not

Training searches for a rule that raises the score, using only what the cells
were allowed to sense and control. A good score says the rule works on this
task. It does not say how the rule works, or that real cells use it. Each card
reports one training run with one random seed, checked on a handful of
replays; treat it as an illustration. To study a mechanism, train several
seeds, test conditions the cells never trained on, and remove the cue you
think they rely on.

[behavior tests](../tests/test_examples.py) replays every included policy and checks that it
still behaves as recorded, so a change to the simulator that breaks an example
is caught.

## Where next

The [task index](../../tasks/README.md) holds the research tasks as
installable packages, including the paper's cell-type ratio control,
protuberance formation and the eighteen survey tasks. Most are larger than
these examples and are trained on a GPU.

To add an example here: make a folder with a task file (any name except
`task.yaml`), an `example.yaml` and a card, train it, then publish the policy
with `uv run --locked python framework/scripts/package_example_policy.py <run folder> framework/examples/<name>`
and add its check to [behavior tests](../tests/test_examples.py).
