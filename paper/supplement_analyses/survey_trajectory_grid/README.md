# Task observables of the survey policies

Panel A of Supplementary Figs. 2.1–2.18 plots one observable of each task over time, such as the number of cells or the distance to a target, in one simulation of each of the three trained policies.

[generate.py](generate.py) replays the 54 simulations, or reads them from the cache, computes the observables defined in [metrics.py](metrics.py), and writes them to [survey_trajectory_grid.json](survey_trajectory_grid.json) with the times of the external cues and of scheduled population pulses. Run from the repository root with

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_trajectory_grid/generate.py
```

`--out DIR` writes to another folder. The measurement takes one to two minutes once the [simulations](../survey_task_grid) are cached.

[selection.json](selection.json) is data that no program computes. It names the three trained policies of each task and holds the scores recorded for them, including the 64 simulations in which each trained signal relay policy was scored. The three series named rod growth belong to a task outside the paper, and no figure shows them.
