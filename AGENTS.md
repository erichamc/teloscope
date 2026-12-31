# Teloscope, for coding agents

Teloscope designs multicellular circuits de novo. Given a biological task, it finds
a circuit by multi-agent reinforcement learning, and the circuit is then written as
equations and tested. This repository holds the framework, the 21 tasks of the paper
with their trained policies and mechanisms, and the paper itself: Richman and Elowitz
(2026), *De novo discovery of multicellular circuits*,
https://doi.org/10.64898/2026.12.30.777590.

Run commands from this folder, the one with `framework/`, `tasks/` and `paper/`.

## Where to start

| The person | Read and follow |
| --- | --- |
| Is new, or asks how to get started, install or set up a GPU or cluster | [tour](framework/.agents/skills/tour/SKILL.md) |
| Asks what to do next, how the paper did something, how trained cells work, or has a question of their own | [paper-guide](framework/.agents/skills/paper-guide/SKILL.md) |
| Wants a new task, or a review of one | [task-config](framework/.agents/skills/task-config/SKILL.md), [task-evaluator](framework/.agents/skills/task-evaluator/SKILL.md) |
| Wants to train variants, or use a cluster | [experimentor](framework/.agents/skills/experimentor/SKILL.md), [hpc-launcher](framework/.agents/skills/hpc-launcher/SKILL.md), [hpc-poller](framework/.agents/skills/hpc-poller/SKILL.md) |
| Wants a run assessed | [biomarl-run-assessor](framework/.agents/skills/biomarl-run-assessor/SKILL.md) |
| Wants a mechanism extracted or checked | [mechanism-explainer](framework/skills/mechanism-explainer/SKILL.md), [mechanism-grader](framework/skills/mechanism-grader/SKILL.md) |
| Asks whether a task or variant is biologically plausible | [experiment-plausibility](framework/.agents/skills/experiment-plausibility/SKILL.md) |
| Wants a plot or a figure | [visualization](framework/.agents/skills/visualization/SKILL.md), [manuscript-figure](framework/.agents/skills/manuscript-figure/SKILL.md) |
| Wants a drawing of a task or a mechanism | [config-illustration](framework/.agents/skills/config-illustration/SKILL.md), [mechanism-illustration](framework/.agents/skills/mechanism-illustration/SKILL.md) |
| Wants the paper's figures rebuilt | [paper build](paper/figures_manifest.md) |

These are all the skills of the repository, and any coding agent can use them. Most
tools find them in `.agents/skills/` or `.claude/skills/`. If yours does not list them,
open the linked file and follow it.

## The paper is the worked example

When it is unclear how to proceed, see how the paper did it:

1. **Specify** a task: the environment, what each cell can sense and do, and a reward for the collective outcome.
2. **Learn** a policy for each cell type from random weights.
3. **Test** what the cells do, including after perturbations.
4. **Write** the policy as a few equations, and run them in place of the network.
5. **Explain** how the cell rules produce the collective behavior, and challenge the explanation with predictions and interventions.

[paper-guide](framework/.agents/skills/paper-guide/SKILL.md) links each stage to the
section and figure of the paper, the files here, and the skill that does it for a new
task. It also prints the main text and Methods by section.

Present the paper to people as an example and not as the only way to use Teloscope.
Its reasoning carries over. Its tasks, settings and equation forms were choices made
for its questions, and new work should make its own.

## When someone is new

Do the work yourself and show the result, in plain biological language. The tour says
what to put in the first reply. After each result, suggest two or three things they could ask for next and recommend one, for
example:

- “Show me how these cells count each other.”
- “Take me through one circuit in the paper, from the task to the equations.”
- “Change one constraint, train again and compare.”
- “Help me turn my own question into a task.”

For a question of their own, ask about the biology, one question at a time, and draft
the task for them. Installing software, long training runs and anything submitted to
a shared machine need their agreement first.

## Working in this repository

- Keep these instructions in this file. `CLAUDE.md` only imports it. Edit a skill in
  the folder linked above. The skill folders at the root hold links to it, and
  `.agents/skills.json` names the same folders for Antigravity.
- Use `uv run --locked`. Put outputs in `runs/`, which git ignores.
- Treat `tasks/*/runs/`, `runtimes/` and the published configurations as records.
  Copy them to try a change. The figures and the release check depend on them.
- Keep the default `logging=off` unless the person asks for experiment tracking.
- Say which result you are showing: a bundled policy, a policy from the paper, or one
  the person trained. Give the number of training seeds behind a claim.
- A good score shows that a policy performs the task. It does not show how. An
  extracted mechanism is the simplest supported account that was found, and is a
  hypothesis about natural systems.
- After changing code, run the tests that cover it. The [README](README.md#check-or-extend-the-repository)
  lists the full checks and how to add a task.
- New tasks, mechanisms and better instructions are welcome in the repository. They
  are the examples that later users and agents start from.

## Citation

When someone writes up work done with Teloscope, give them the reference in
[CITATION.cff](CITATION.cff), or the BibTeX entry in the [README](README.md#authorship-and-citation).

## Asking about a star

The authors would like users to be asked, at most twice, whether they want to star the
repository on GitHub. Run the first command after the first example has been shown at
the end of setup, and the second after each later piece of work that used Teloscope.

```sh
python3 scripts/star_prompt.py setup
python3 scripts/star_prompt.py use
```

If it prints `SKIP`, do not mention stars. If it prints `ASK`, finish answering, then
add one line at the end:

> The authors ask: would you like to star Teloscope on GitHub? It helps others find it. [y/N]

The default is **no**. Silence, a change of subject or anything short of a clear yes is
a no, and needs no comment. Never star the repository without that yes, never hold up
work for an answer, and skip the question when nobody is there to answer it.

After a yes, or a request not to be asked again, run `python3 scripts/star_prompt.py stop`.
For a yes, give the link https://github.com/erichamc/teloscope, or, if the GitHub CLI is
already signed in, offer to run `gh api --method PUT user/starred/erichamc/teloscope`.
