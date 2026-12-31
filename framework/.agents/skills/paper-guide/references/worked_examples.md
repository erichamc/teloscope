# Walk through one example

Open this after the tour, when someone asks what the paper did, or when they ask how
their own trained cells work. Choose one of the parts below. Each takes a few
minutes on a laptop, with no training. Run commands from the Teloscope root. Give
each result in a sentence or two, show the picture, and stop when their question is
answered.

## A well-mixed circuit: population size control (Fig. 1F–O)

Read `tasks/population_size/README.md` for the task and its reward. The paper then
asks how a cell responds to each thing it senses: it varies one input of the trained
network, holds the others at typical values, and records how likely the cell is to
divide or die and how much it secretes. Where division and death balance, the
population is stable. That balance point moves in proportion to the target, so cells
that secrete steadily can count one another, which is quorum sensing. Show Fig.
1J–M, and see the sections *Response functions*, *Symbolic fitting* and
*Substitution test* for how the responses were measured, written as equations and
tested. `tasks/population_size/runs/naive/mechanism/` holds the coefficients of the
fitted equations (`fit.json`) and compares the equations with the network in
simulation (`README.md`).

## The cells from the tour, or a policy the person trained

The figures of population size control show the policy of the paper. The starter in
the tour, and any policy the person trained, are separate training runs, so say that
before carrying the explanation over. The same question can be asked of them. Use
the paper's analysis as the example, and write the analysis that suits their task
and what its cells sense. Compare the form of the response with the paper and not
the numbers, because two training runs can solve a task with different signal
levels. A short run may show no clear balance, which is a finding about that run.

## A spatial circuit: spot spacing (Fig. 4C)

Here a cell's response depends on its neighbors, so a plot against one input is not
enough. Read `tasks/spot_spacing/README.md`, then `mathematics.md`,
`symbolic_policy.py` and `record.md` in `tasks/spot_spacing/runs/seed1/mechanism/`.
Show Fig. 4C, or make a movie of the trained policy. Give `--pixels`, because the
default size is too small to see. A version warning is expected
(`runtimes/README.md`).

```sh
uv run --locked biomarl-animate tasks/spot_spacing/runs/seed1 --steps 256 --pixels 480 --output runs/paper-guide/spot_spacing.mp4
```

Then run the network and the equations in the same two starting conditions, about 15
seconds each.

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/pages/tools/score.py spot_spacing --arm neural --worlds 2 --out runs/paper-guide/spot_spacing
uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/pages/tools/score.py spot_spacing --arm symbolic --worlds 2 --out runs/paper-guide/spot_spacing
```

The two mean scores should be close. A matching score alone does not establish the
mechanism. `record.md` lists the interventions made in both systems and the
differences that remain. The other survey tasks accept the same command.
