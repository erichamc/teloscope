# Find the source

**Can moving cells follow a signal to a source that lies in a new direction in every run?**

Sixteen moving cells start in a cluster at the centre of a walled square,
10 units on a side. One fixed source cell sits 3.5 to 4 units away, in a
direction drawn at random for each run, and releases a signal that spreads and
decays. A run lasts 96 simulated hours.

| | |
|---|---|
| A cell can sense | the level of the source's signal where it is, and which way that level rises; the same for a second signal the moving cells can make themselves |
| A cell can control | its movement (top speed 0.15 units per hour), and making and releasing its own signal |
| The group is scored on | closeness to the source: the average over cells of `exp(-distance / 2)`, so 1.0 means every cell sits on the source, and cells that never left the start would score about 0.15 |
| In the paper | the geometry of the survey's noisy-migration task (Figure 4), here without the noise |

## See it

Run these commands from the Teloscope root. For setup or an agent-led tour,
start with the [walkthrough](../../../docs/start/README.md).

```bash
uv run --locked biomarl-example watch find_the_source
```

```bash
uv run --locked biomarl-example watch find_the_source --untrained
```

Each command writes a movie to `runs/examples/find_the_source/`, one frame per
simulated hour. The edge of the picture is the wall. The source is the orange
cell and its signal is the reddish glow. The moving cells are blue, the
blue-white haze around them is the signal they make themselves, and the dotted
trails show where each cell has just been.

**What to look for.** With the included trained policy the cluster heads
straight for the source and settles around it within about 50 hours.
Untrained cells drift off in whatever direction their random starting rule
happens to prefer, usually to a wall.

## What was measured

One training run (600 updates, seed 0, 5 minutes 15 seconds on a 14-core Apple
M4 Pro laptop CPU while another job was running). The group score rose from
0.12 in the first update to 0.58 in the last.

Replaying 16 runs with the source at 16 different bearings around the circle:

| | Mean distance to the source at the start | At hour 96 | Cells within 1 unit of the source at hour 96 | Direction of travel against direction of the source (1 = straight at it) |
|---|---:|---:|---:|---:|
| Trained | 3.75 | 0.77 (0.69 to 0.91 across runs) | 82% | 1.00 (lowest 0.99) |
| Untrained | 3.75 | 5.94 (2.45 to 8.27) | 0% | -0.12 (lowest -0.94) |

The direction test is the one that matters. An earlier draft of this example
kept the source in one part of the world, and cells trained on it learned to
walk in that direction without using the signal: the score rose, but the
group's end point did not follow the source when it moved. Drawing a new
direction for every run removes that shortcut.

This is one training run. In these 16 replays, the trained group approached the source from each
tested direction. It does not show which of their senses they rely on,
or whether their own signal plays any part.

## Train it yourself

```bash
uv run --locked biomarl-example train find_the_source --quick
```

The quick run takes about a minute for 80 updates on the reference CPU.
Watch for changes in the score. The full run is `uv run --locked biomarl-example train find_the_source`.

Run the `biomarl-animate` command printed by training to see your own result.
The bundled `watch` example stays the same.

## Things to try

Copy the task file, change one thing, predict what will happen, then check,
preview and train:

```bash
uv run --locked biomarl-example copy find_the_source my_source.yaml
```

- **Add sensing noise**, as the paper's version does: on the `source_cue`
  field add `environment_noise: {scale: 2.0}`. Single cells now read the
  direction badly. Does the group still arrive, and do the cells stay closer
  together?
- **Take away the direction sense**: delete the two `grad:source_cue` lines so
  a cell knows only the level where it is. Can a group still climb a gradient
  that no single cell can read?
- **Move the source further out** (`radius_min` and `radius_max` of its
  starting ring) or **slow the cells** (`vmax`). When does a 96-hour run stop
  being long enough?
- **Blind the cells to their own signal**: delete the three `cell_signal`
  lines under `features`. The cells still make the signal but can no longer
  read it. Could the cells learn another strategy without that information?
