# How Figures 1–3 are organized

Read this when you plan the rows of a new figure or choose a form for a panel. Each table gives what a row argues and how its panels divide the work. Open the PNG previews beside this file's descriptions: [Figure 1](../../../../paper/main_figures/figure1/figure1.png), [Figure 2](../../../../paper/main_figures/figure2/figure2.png), [Figure 3](../../../../paper/main_figures/figure3/figure3.png). Panel sources are listed in each figure's README ([1](../../../../paper/main_figures/figure1/README.md), [2](../../../../paper/main_figures/figure2/README.md), [3](../../../../paper/main_figures/figure3/README.md)).

## Figure 1 · the framework, then one worked task

| Row | What the row argues | Panels |
| --- | --- | --- |
| A–E | The problem and the model of a cell | A the open design problem (behaviors, candidate circuits, a question-mark arrow). B one solved example, read right to left by an "Inverse design" arrow. C the workflow as four text steps and a return arrow. D what a cell senses and stores. E the policy from sensed ligands to actions |
| F–H | How a simulation runs and trains | F one timestep inside a dashed box. G training, with a boxed inset for the one idea that needs explaining. H throughput, two plots sharing a y axis under one heading |
| I–M | One task from statement to result | I the task as an idealized sketch. J its observations, actions and reward. K reward over training. L behavior at checkpoints. M the trained behavior under perturbation |

## Figure 2 · what was learned, and how it changes with the problem

| Row | What the row argues | Panels |
| --- | --- | --- |
| A–E | The learned circuit, read out function by function | A–D four response functions on one grey band with the group title "Learned response functions". Each has an action glyph and a one-word heading, and all share the x axis. E a symbolic fit reproduces the behavior |
| F–J | Changing the problem changes the circuit | F the comparison as a two-step schematic with circled numerals. G the two circuits' behavior. H the response that differs. I the symbolic patch as a schematic. J the patched circuit's behavior |
| K–O | A second task | K the task as an idealized sketch. L its configuration and reward. M observed dynamics. N–O learned response maps on a grey band with the group title "Learned growth response" and one shared color key |
| P–T | A reduced model of the second task, then its variation | P the simplified circuit. Q the model's behavior across a parameter. R trajectories of the two circuits. S the changed response map with a dashed slice. T the two circuits along that slice |

## Figure 3 · a spatial task and its mechanism

| Row | What the row argues | Panels |
| --- | --- | --- |
| A | What the framework adds | A strip of nine icon tiles, each with a two-line caption beneath, under one 7 pt strip title on the letter line |
| B–D | The task and what the trained cells do | B start and high-reward states. C actions, adhesion and ligand rates. A reward block spans beneath B and C. D six rollout frames in a 2 × 3 grid |
| E–F | The first half of the mechanism | E two signal maps and the analytical relation between them. F four numbered stages, each with a heading above and a two-line caption below, and one color key under the row |
| G–J | The second half of the mechanism | G a summary drawing with callouts and a key line. H the paired measurement behind it. I where the measured quantity lies in signal space. J why, from simulated neighborhoods |

## Patterns to reuse

- **A row is one step of the argument.** Rows read left to right, and the page reads top to bottom. A reader who looks only at the first panel of each row should get the outline of the figure.
- **Fill a row before starting another.** A short step of the argument shares its row with the start of the next step (Figure 2 A–E, Figure 3 G–J). The last step does not get a row of its own unless it fills one.
- **Open each row with a drawing.** The first panel says what is being asked or compared (a task sketch, a comparison schematic, a summary drawing). The panels to its right give the evidence, ending with the most reduced statement (a fit, a model, a slice).
- **Task, configuration, behavior, mechanism.** Every task is introduced in that order: an idealized sketch of the goal, the cell's observations, actions and reward, then rollouts or trajectories, then response functions and models.
- **Pair a schematic with its measurement.** A drawn claim sits beside the plot that tests it (2F with 2G, 2I with 2J, 3G with 3H). The drawing and the plot use the same colors and the same nouns.
- **Repeat a form to invite comparison.** Panels that show the same kind of quantity share axes size, limits, ticks and x label, and sit side by side (2 A–D, 2 N–O, 1 L–M). Put them on one grey band when they form a family.
- **Go from many to few.** A family of curves (four targets, five scales) comes first, then a two-series comparison, then a single model curve.
- **One idea per panel.** A panel answers one question. Split a plot that needs two headings.
- **Let schematics take the space they need.** Data plots stay small and uniform. Schematics and rollouts are wider, and they set the row height.

## Choosing a form for a new analysis

| The analysis shows | Form used in Figures 1–3 | Example |
| --- | --- | --- |
| A response function at several conditions | Small line plot, one color step per condition, compact key inside the axes | 2A–D |
| Behavior over time at several conditions | Small line plot with a direct label at the end of each line | 1M, 2E |
| Two policies or circuits compared over time | Two lines with direct labels in the right gutter, dashed target line | 2G, 2J |
| A response to two inputs | Square map with a diverging scale centered on zero, shared color key at the end of the row | 2N, 2O, 2S |
| A slice through a map | Dashed line on the map, then a line plot of the slice beside it | 2S, 2T |
| Dynamics in a two-variable state space | Square phase portrait with streamlines over a density, or count trajectories with start and end markers | 2M, 2R |
| A model across a parameter | Contours colored along one ramp, with a vertical ramp key | 2Q |
| A paired comparison across replicates | One grey line per replicate, black mean with a 95% interval | 3H |
| Where groups lie in a measured space | Binned mean map with group density contours, or filled contours per group | 3I, 3J |
| A rollout | Frames with identical crop and field scaling, "t = N" at the upper right of each | 3D |
| Stages of a process | Equal slots, circled numeral and heading above, two-line caption below | 3F |
| Where events occur in a tissue | Lattice drawing with marked cells, leader-line callouts and a key line | 3G |
| Scaling or throughput | Log–log lines with markers, two plots sharing a y axis, one frameless legend | 1H |
| A training curve | Single dark line, three ticks per axis | 1K |
