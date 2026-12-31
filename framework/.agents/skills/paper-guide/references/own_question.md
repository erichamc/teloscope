# Take on a new question

Open this when someone brings a question of their own, or wants to change a task or an
analysis from the paper. Paths are from the Teloscope root.

## Turn the question into a task

Begin with the first question below that they have not already answered. Ask one at a
time, in biological terms.

1. What should the cells achieve together, and how would you recognize success?
2. Which cell types take part, and which are fixed surroundings?
3. What can one cell sense, and what can it do?
4. What must the behavior survive: injury, mutation, noise, a changing target?
5. What answer would surprise you, or tell two hypotheses apart?

Once the first three are clear, draft the task yourself in three sentences: the goal,
what one cell senses and does, and the score. Fill in what they left open and say what
you assumed. Name the closest task in the table “The paper's tasks” of the root
`README.md`, and what differs from it.
Suggest the smallest version that could answer the question. Continue once they
agree. A first version can be an edited starter
([task files](../../tour/references/task_files.md)). A reusable task package belongs to
[task-config](../../task-config/SKILL.md).

## Keep the reasoning, change the choices

The paper is an example. Its reasoning carries over to other questions, and its
choices need not.

| Keep | Change freely |
| --- | --- |
| Reward the collective outcome and leave the strategy open. A reward that describes the expected mechanism can only return that mechanism | The goal, the reward terms and their weights |
| Look for the cheapest way to earn the reward before training, and inspect behavior and not only the score afterward | World size, time step, number of cells, which signals exist and how they spread |
| Allow only the capabilities the question needs. Constraints are part of the hypothesis | Which of sensing, secretion, movement, division, death, differentiation and killing are allowed |
| Compare with untrained cells, and train several seeds before a general claim | Three seeds, 512 or 1,024 updates, the network size and the learning settings |
| Test the equations by running them in place of the network, in starting conditions not used to write them | Hill functions, piecewise rules or any other compact form |
| Intervene in both systems, and fix the prediction and the criterion before the final test | The interventions, measures and tolerances |
| Call the result the simplest supported account that was found, and list what it does not explain | The kind of mathematical model |

## Limits to state

Say plainly when a request goes past what the paper shows. The present framework
has up to two spatial dimensions, and cells without detailed shape, polarity or
metabolism. Signals are not tied to named genes or proteins. A learned circuit is
a hypothesis about a natural system and is not evidence that the system uses it.
Read the *Discussion* section before discussing limits or natural systems.

## Build on the repository

New work can become the next example. Suggest, without pressing, that a finished
task be kept in the same form as the published ones, so that a later user or agent
can start from it: a task package under `tasks/<task>/`, its trained runs, and a
`mechanism/` folder with the rule, the mathematics and an honest record of its
tests. The root README, under “Check or extend the repository”, gives the commands.
Never edit or move the published tasks, runs or `runtimes/`, because the figures and
checks depend on them. Copy instead.

A new analysis tool or better agent instructions are also worth keeping. Later
agents should improve on this guide where their own work shows a better way.
