# Population size control

**Can dividing cells hold their number at a target, and recover after cells are added or removed?**

Up to 24 cells share one well-mixed compartment, like a stirred flask: there
are no positions, and every cell reads the same signal level. Each run draws a
target number between 4 and 16 and starts with 6 to 18 cells. Every 200 hours
the simulation adds or removes up to 10 cells at once. The included picture
covers 512 simulated hours, so it shows two of these disturbances.

| | |
|---|---|
| A cell can sense | the level of one shared signal (`secA`), and the target number |
| A cell can control | making, breaking down and releasing that signal; dividing (at most once every 16 hours); dying |
| The group is scored on | how close the number of living cells is to the target: `exp(-abs(cells - target) / 2)`, so 1.0 is an exact match and being 2 cells off scores 0.37 |
| In the paper | the population-size task of Figures 1 and 2, with the same settings |

No cell is told how many cells there are. The only route to that number is the
shared signal: if every cell releases some, its level rises with the number of
cells.

## See it

Run these commands from the Teloscope root. For setup or an agent-led tour,
start with the [walkthrough](../../../docs/start/README.md).

```bash
uv run --locked biomarl-example watch population_size
```

```bash
uv run --locked biomarl-example watch population_size --untrained
```

Each command saves a plot in `runs/examples/population_size/`. The blue line
shows the cell count and the dashed line marks the target. Black triangles
mark the perturbations at hours 200 and 400. A well-mixed task has no movie
because there is nothing to place on a map.

**What to look for.** With the included trained policy the group falls from 14
cells to its target of 9 within 18 hours. At the first triangle the simulation
removes cells. One remains at hour 201. The population then doubles about
every 17 hours (1, 2, 4, 8 cells), close to the 16-hour limit on division.
Within 36 hours of the loss, the count is back within one cell of the target.
It briefly reaches 11 before settling on 9. Untrained cells on the same run
die out by hour 136. The few cells added at hours 200 and 400 also die out.

## How much does the first training run help?

The 128-update exercise took 10 minutes 48 seconds on a laptop CPU. With
training seed 101, the new rule averaged **1.2 cells from target**, compared
with **10.0** for untrained cells. It stayed within one cell of target for
77% of the time, compared with 3% before training.

That comparison used three 512-hour replays (seeds 7, 11 and 23), measuring
from hour 50 onward. It tests one training run on three starting conditions.
The plots at the start of the tour use the longer training run below.

## What was measured for the bundled rule

One training run (512 updates, seed 101) took 48 minutes on a 14-core Apple
M4 Pro laptop CPU while other jobs were running, at 4.8 to 5.7 seconds per
update. The group score rose from 0.01 in the first update to 0.43 after 40
updates and 0.80 at the end.

Replaying 16 runs of 512 hours, each with its own target, starting number and
disturbances:

| | Average distance from the target after hour 50 | Hours within one cell of the target | Runs that end with no cells |
|---|---:|---:|---:|
| Trained | 0.46 cells (0.13 to 0.81 across runs) | 94% | 0 of 16 |
| Untrained | 10.2 cells (4.3 to 17.9) | 2% | 7 of 16 |

In those runs the simulation added or removed three or more cells 24 times.
The trained group came back to within one cell of its target every time: a
median of 2 hours after cells were added (a cell can die at once) and 20 hours
after cells were removed (a cell must wait 16 hours between divisions), 35
hours at the longest.

This is one training run with one random seed. It shows that these cells hold
a target they can read and recover from a sudden gain or loss. It does not
show how. Whether they count themselves through the shared signal is a
question for the first two experiments under "Things to try"; the paper's
Figure 2 takes its own trained policy apart to answer it.

## Train it yourself

```bash
uv run --locked biomarl-example train population_size --updates 128
```

The tour uses 128 training updates. Each one simulates 128 populations for
512 hours. On the reference laptop, allow about 11 minutes. Replace
`--updates 128` with `--quick` for a shorter check (40 updates, about
3 minutes). Omitting both options runs 512 updates, the length used for
the bundled rule (40 to 50 minutes).

Run the `biomarl-animate` command printed by training. Open `population.png`
in the new run folder. Compare its recovery curve and average distance from
target with `untrained.png`. The bundled `watch` example stays the same.

## Things to try

Copy the task file, change one thing, predict what will happen, then check,
preview and train:

```bash
uv run --locked biomarl-example copy population_size my_population.yaml
```

- **Take away the target sense**: remove `"field:target:mean"` from
  `features`. The cells can still sense how crowded they are, but not what
  number is wanted. What is the best they can do?
- **Take away the signal**: remove `"field:secA:mean"` from `features`. Now a
  cell knows the target but has no way to count. Does the group still settle?
- **Make the disturbance bigger or more frequent**: change `delta` or
  `interval_steps` under `transient_population_pulse`. A preview must run past
  the first disturbance to show it (`--steps 512`).
- **Slow the cells down**: raise `min_division_time`. Recovery after cells are
  removed can be no faster than division allows.
- **Widen the range of targets** (`init_min` and `init_max` of the `target`
  field, up to the 24 cells the task has room for).
