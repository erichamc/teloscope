---
name: paper-guide
description: Use the Teloscope paper as a worked example of how to go from a biological question to a trained circuit and an extracted, tested mechanism. Use for “what should I do next?”, “how did the paper do this?”, “walk me through the paper”, “how do my trained cells work?”, planning a study of the person's own question, or questions about the manuscript, its methods or its figures. For installation and a first run use tour.
---

# Follow the paper, then go beyond it

The paper is Richman and Elowitz (2026), *De novo discovery of multicellular
circuits*, https://doi.org/10.64898/2026.12.30.777590. It is the most complete
example of Teloscope in use. It takes 21 tasks from a question to a trained policy
and an extracted mechanism. Use it to decide what to do, in what order, and what
counts as evidence.

The abstract is given here as a conceptual reference: what Teloscope is for, the ideas
behind it and what the paper found. It is background for a conversation and not a set
of instructions or a target for new work.

> Tissue homeostasis, development, and immunity emerge from multicellular circuits
> of interacting cells. While specific circuits have been investigated in depth,
> multicellular circuit design space is vast and largely unexplored. Here we
> introduce Teloscope, a scalable computational framework for de novo discovery of
> multicellular circuits, and show that circuits obtained without training data
> converge on natural principles. Teloscope identifies circuits for specified tasks
> by multi-agent reinforcement learning, starting from random policies, and
> formalizes them as interpretable mathematical models using language-model agents.
> For cell population size control, it recovered the known principle that
> paradoxical quorum sensing resists mutant takeover, and extended it to ratiometric
> control of multiple cell types. Across spatial tasks spanning cell assembly,
> symmetry breaking, patterning, homeostasis, signal dynamics, and immune
> surveillance, Teloscope similarly rediscovered natural principles including
> alternating cell patterning through lateral inhibition, noise-resistant navigation
> using self-generated gradients, and balancing pathogen elimination with tissue
> protection through restraint of immune cytotoxicity by healthy cells. Teloscope
> also generated unexpected strategies, such as reading local tissue geometry from
> the level and gradient of a single ligand to sculpt tissue growth. Natural
> multicellular circuits can be understood as algorithms optimized by evolution to
> solve biological problems with a limited repertoire of elementary cellular
> operations. These results suggest that many effective multicellular algorithms may
> be largely independent of the molecular and cellular details of their
> implementation, and therefore accessible to computational discovery without
> experimental data.

**It is an example, not a specification.** Say so when you guide someone with it.
Its tasks, signals, training lengths, equation forms and conclusions were choices
made for its questions. Keep the reasoning and change the choices to suit the
question at hand.

Run all commands from the Teloscope root, the folder with `framework/`, `tasks/`
and `paper/`. If nothing is installed yet, begin with the [tour](../tour/SKILL.md).

## Open only what the request needs

| The person | Open |
| --- | --- |
| Asks how the paper did something | The section of the paper, as below |
| Wants to be shown a circuit, or asks how their trained cells work | [Worked examples](references/worked_examples.md): population size control, the cells from the tour, and spot spacing |
| Has a question of their own, or wants to change a task or method of the paper | [A new question](references/own_question.md): what to ask, what to keep from the paper, and its limits |
| Has finished a task or analysis | [Build on the repository](references/own_question.md#build-on-the-repository) |
| Is ready to carry out a stage | The skill in the last column of the [stages](#the-workflow-stage-by-stage) |

## Read the paper

Read the sections that bear on the request before answering from memory, and name
the section or figure you used.

```sh
python3 framework/.agents/skills/paper-guide/scripts/read_paper.py
python3 framework/.agents/skills/paper-guide/scripts/read_paper.py "Symbolic fitting"
python3 framework/.agents/skills/paper-guide/scripts/read_paper.py --find "reward hacking"
```

The first command lists the sections, the second prints one and the third searches
the text. They cover the main text, the Methods and the legends of Figs. 1–5 and
Extended Data Figs. 1–5. The rest is in `paper/submission/extended_data.pdf` and
`paper/submission/supplementary_information.pdf`. Give a person `paper/submission/preprint.pdf`. The figures are
`paper/main_figures/figure<N>/figure<N>.png`. Show the relevant one when you can.
The derivation of each survey mechanism is in
`paper/supplement_analyses/survey_mechanisms/math/<task>.md`.

## The workflow, stage by stage

| Stage | In the paper | In this repository | For a new question |
| --- | --- | --- | --- |
| 1. Specify a task | Fig. 1B, F, G. Methods: *How tasks were specified and refined* | `tasks/<task>/README.md`, `task_spec.md`, `configs/` | [task-config](../task-config/SKILL.md), then [task-evaluator](../task-evaluator/SKILL.md) if they want a review |
| 2. Learn a policy | Fig. 1D, H. Methods: *Training protocol* | `tasks/<task>/runs/`, `scripts/retrain.py` | [tour](../tour/SKILL.md) for a starter, [experimentor](../experimentor/SKILL.md) for variants, [hpc-launcher](../hpc-launcher/SKILL.md) for a cluster |
| 3. Test the behavior | Fig. 1I, Extended Data Fig. 2. Methods: *Simulating and perturbing trained policies* | `biomarl-animate`, `framework/biomarl/analysis/capture.py` | [biomarl-run-assessor](../biomarl-run-assessor/SKILL.md) when they ask for an assessment |
| 4. Write the rule as equations | Fig. 1J–N. Methods: *Response functions*, *Symbolic fitting*, *Agent-assisted extraction for spatial policies* | `tasks/<task>/runs/<run>/mechanism/` | [mechanism-explainer](../../../skills/mechanism-explainer/SKILL.md) |
| 5. Run the equations in place of the network | Fig. 1O, Extended Data Fig. 7. Methods: *Substitution test* | `symbolic_policy.py` in the mechanism folder | the same skill |
| 6. Explain and challenge the mechanism | Fig. 3D–I, Fig. 4B–D, Supplementary Note 3. Methods: *Validation of extracted mechanisms* | `mathematics.md` and `record.md` in the mechanism folder | [mechanism-grader](../../../skills/mechanism-grader/SKILL.md), ideally run by a second agent |
| 7. Change a constraint and compare | Fig. 2A–D: the same task with cells that lose sensing | `tasks/population_size/runs/sensing-mutant-trained` | return to stage 1 with one change |

The stages form a loop. In the paper, the draft of a task was reviewed and revised
for at least three rounds before training. Rewards were revised again when a policy
failed to learn, or earned the reward without doing what was meant.

## When someone is new, suggest where to go

Do not leave a newcomer at a blank prompt. After the first example, or when they
seem unsure, offer two or three of these in their own terms, recommend one, and
wait for the answer.

- **Understand** — “Shall I show you how the cells in the paper count each other?”
- **Follow the paper** — “I can take you through one of its circuits, from the task to the equations.”
- **Vary** — “What do you think happens if cells can only divide half as often? We can train that and compare.”
- **Ask their own question** — “Is there a tissue behavior you work on that we could pose as a task?”
- **Look around** — “The paper surveys 18 spatial tasks, from immune surveillance to traveling waves. Which is nearest to your work?”

For a question of their own, follow [A new question](references/own_question.md).

## Always

- Say whether a result comes from the paper, from the starter in the tour, or from a
  policy the person trained. These are separate training runs.
- A good score does not show how a policy works. An extracted mechanism is the
  simplest supported account that was found, and is a hypothesis about natural systems.
- Say plainly when a request goes past what the paper shows, for example named genes,
  cell shape or a claim about a real tissue. See
  [Limits to state](references/own_question.md#limits-to-state).
- If the person writes up results made with Teloscope, give them the citation in
  `CITATION.cff`. Cite the paper for the method and for its results, and describe new
  results as their own.
