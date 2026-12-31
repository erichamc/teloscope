# How Figures 1–5 are organized

Read this when you plan the rows of a new figure or choose a form for a panel. Each table gives what a row argues and how its panels divide the work. Open the PNG previews beside this file's descriptions: [Figure 1](../../../../paper/main_figures/figure1/figure1.png), [Figure 2](../../../../paper/main_figures/figure2/figure2.png), [Figure 3](../../../../paper/main_figures/figure3/figure3.png), [Figure 4](../../../../paper/main_figures/figure4/figure4.png), [Figure 5](../../../../paper/main_figures/figure5/figure5.png). Panel sources are listed in each figure's README ([1](../../../../paper/main_figures/figure1/README.md), [2](../../../../paper/main_figures/figure2/README.md), [3](../../../../paper/main_figures/figure3/README.md), [4](../../../../paper/main_figures/figure4/README.md), [5](../../../../paper/main_figures/figure5/README.md)).

## Figure 1 · the problem, the framework, then one worked task

| Rows | What they argue | Panels |
| --- | --- | --- |
| A | The problem | Cellular capabilities, circuit designs and multicellular functions from left to right, with the inverse design problem as the arrow back. The designs and functions are stacks of cards, and only the front card is drawn in full. A stands beside both rows of B–E |
| B–E | The framework as four numbered steps | B the goal and the environment rules. C what a cell may sense and do, as ticked boxes on each side of its network. D learning, as a loop of simulations, reward and updated weights. E the explanation, from the learned network to equations and their test |
| F–I | Steps 1 to 3 for one task | F the task as an idealized sketch, with its reward below. G what its cells sense and do, with question marks on the links to be learned. H reward over training. I the trained behavior under perturbation, at four targets |
| J–O | Step 4 for the same task | J–M four response functions on like axes. N the symbolic circuit. O its test in the simulator |

The step titles above F–O repeat the numerals of B–E. A title that heads several panels continues as a thin line to the end of the last one.

## Figure 2 · a question, answered in two tasks

| Row | What the row argues | Panels |
| --- | --- | --- |
| A–E | The question, and its answer in size control | A the question as a heading, over the comparison that answers it: training without and with cells that cannot sense, and the two circuits. B the two circuits' behavior. C the response that differs. D the naive circuit with that response replaced. E opens the second task as an idealized sketch |
| F–J | The second task works, and how | F what its cells sense and do, with its reward below. G the observed dynamics. H–I the learned response maps of the two cell types, side by side with one color key. J the behavior across a parameter |
| K–M | The question again, in the second task | K trajectories of the two circuits. L the response map that changed, with an arrowhead at the point of difference. M the two circuits side by side, each over its own response and one line that states its mechanism |

## Figure 3 · a spatial task and its mechanism

| Row | What the row argues | Panels |
| --- | --- | --- |
| A–C | The task, what its cells can do, and that they solve it | A start and goal frames under one sentence that states the task, with the reward of each and a cell key. B the four spatial capabilities the task uses, one small drawing each, with the cell color saying who has it. C six rollout frames in a 2 × 3 grid |
| D–F | The mechanism | D two signal maps and, below them, the analytical relation between them. E four numbered stages in a 2 × 2 block, each with a heading above and a two-line caption below, and the color key at the foot. F a summary drawing with callouts and a key line |
| G–I | The evidence for its last step | G the paired measurement. H where the two groups lie in signal space. I why, from simulated neighborhoods |

A main figure shows what its own task uses. All nine spatial capabilities of the framework, and the full configuration of the task, are in Extended Data Fig. 4.

## Figure 4 · many tasks, then three mechanisms

| Panel | What it argues | Parts |
| --- | --- | --- |
| A | One framework solves 18 tasks | Two rows of nine tasks in six groups. Each group has a name over a rule in its color. Each task has a name and an early frame above a late one. A key to the frames closes the panel. The tasks explained below are boxed in the color of their group |
| B, C, D | How the cells solve one task each | The first line states the task, underlined in the color of its group, with the key of the row at the right. Three numbered steps follow, each with a heading, a drawing and a caption of one or two lines. The last drawing shows the same tissue without the key step, under a grey heading |

The rows of B–D use one grid, so that like steps stand below one another.

## Figure 5 · how the framework is used

One schematic without panel letters. Teloscope and its designs stand at the top, and the experiments below, where the drawing divides into synthetic and natural systems. The two halves mirror each other. Each experiment is a card that holds a circuit beside a plot of what it predicts, and two arrows return to the start. Brackets at the right name the two places of work, the computer and the experiment.

## Patterns to reuse

- **A row is one step of the argument.** Rows read left to right, and the page reads top to bottom. A reader who looks only at the first panel of each row should get the outline of the figure.
- **Fill a row before starting another.** A short step of the argument shares its row with the start of the next step (Figure 2E). The last step does not get a row of its own unless it fills one.
- **Open each step with a drawing.** The first panel says what is being asked or compared (a task sketch, a comparison schematic, a summary drawing). The panels that follow give the evidence, ending with the most reduced statement (a fit, a model, a slice).
- **Task, configuration, behavior, mechanism.** Every task is introduced in that order: an idealized sketch of the goal, what the cells can sense and do, then rollouts or trajectories, then response functions and models.
- **Pair a schematic with its measurement.** A drawn claim sits beside the plot that tests it (2A with 2B, 2L with 2M, 3F with 3G). The drawing and the plot use the same colors and the same nouns.
- **Repeat a form to invite comparison.** Panels that show the same kind of quantity share axes size, limits, ticks and x label where the quantity allows it, and sit side by side (1 J–M, 2 B and D, 2 H–I). They need no grey band and no group title when their headings name them.
- **Go from many to few.** A family of curves (four targets, five scales) comes first, then a two-series comparison, then a single model curve.
- **Say only what the title promises.** What a neighbor already implies goes to the legend. Figure 3B leaves out division and death, which A shows as growth.
- **One idea per panel.** A panel answers one question. Split a plot that needs two headings.
- **Let schematics take the space they need.** Data plots stay small and uniform. Schematics and rollouts are wider, and they set the row height.

## Choosing a form for a new analysis

| The analysis shows | Form used in the main figures | Example |
| --- | --- | --- |
| A response function at several conditions | Small line plot, one color step per condition, compact key inside the axes | 1 J–M |
| Behavior over time at several conditions | Line plot with a direct label at the end of each line | 1I, 1O |
| Two policies or circuits compared over time | Two lines with direct labels in the right gutter, dashed target line | 2B |
| A response to two inputs | Square map with a diverging scale centered on zero, shared color key at the end of the family | 2H, 2I, 2L |
| Where one map differs from another | The same axes and scale, with one arrowhead above the map at the point of difference | 2L against 2H |
| A slice through a map | A small line plot under the circuit it explains, or line plots beside the map | 2M, Extended Data Fig. 3 J–L |
| Dynamics in a two-variable state space | Square phase portrait with streamlines over a density, or count trajectories with start and end markers | 2G, 2K |
| A model across a parameter | Contours colored along one ramp, with a vertical ramp key | 2J |
| A paired comparison across replicates | One grey line per replicate, black mean with a 95% interval | 3G |
| Where groups lie in a measured space | Binned mean map with group density contours, or filled contours per group | 3H, 3I |
| A rollout | Frames with identical crop and field scaling, “t = N h” at the upper right of each | 3C |
| Many tasks at once | One column per task, an early frame above a late one, grouped under colored rules | 4A |
| Stages of a process | Equal slots, circled numeral and heading above, caption below | 3E, 4 B–D |
| What a step of a mechanism does | The same tissue without that step, under a grey heading | 4 B–D |
| Where events occur in a tissue | Lattice drawing with marked cells, leader-line callouts spread over its height, and a key line | 3F |
| What the cells of a task can do | One small drawing per capability with an italic verb, cell color saying who has it, or the signals above the actions with dotted links for what is learned | 3B, 1G, 2F |
| A question or comparison | The question as heading, the two conditions side by side below it | 2A |
| A problem and its inverse | The parts from left to right, and an arrow back that carries the name of the problem | 1A |
| A procedure with an example | Numbered steps, and the same numerals as step titles over the rows of the example | 1 B–O |
| A cycle between design and experiment | Cards that pair a circuit with its predicted plot, joined by one style of arrow | 5 |
| Scaling or throughput | Log–log lines with markers, two plots sharing a y axis, one frameless legend | Extended Data Fig. 1H |
| A training curve | Single dark line, three ticks per axis | 1H |
