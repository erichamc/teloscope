# Performance and simulations of the survey policies

Extended Data Fig. 6C compares the scores of untrained and trained policies. Supplementary Figs. 2.1–2.18 show each task in detail: the behavior of three trained policies, their scores before and after training, the pictured policy in 24 worlds, and three simulations as filmstrips. Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py survey_rollouts
```

| File | Contents | Origin |
| --- | --- | --- |
| [survey_trajectory_grid.json](../survey_trajectory_grid) | Observable of each task over time | Measured from replays of the published policies |
| [normalized_seed_scores.json](../survey_reward_normalization) | Upper bounds of the rewards | Computed from the task configurations |
| [relay_controls.json](relay_controls.json) | Scores of three untrained signal relay policies in 64 simulations | Measured by [relay_controls.py](relay_controls.py) |
| [training_batches.json](training_batches.json) | Score of every simulation in the first and last training batch | Record of training |
| [world_measurements.csv](world_measurements.csv) | Score and one measurement of tissue behavior of the pictured policy in 24 worlds | Measured by [measure_worlds.py](measure_worlds.py) |

The first training batch was collected before any update, so it scores the untrained policy. The training metrics are not part of the repository. [collect_baselines.py](collect_baselines.py) is the program that reduced them, and it needs the original metrics files.

For signal relay, the untrained policies are three random initializations of the network. To score them again, together with the three trained policies, run

```sh
uv run --locked --group paper python paper/supplement_analyses/s_survey_rollouts/relay_controls.py
```

This takes about one minute. The program stops if the mean score of a trained policy differs from its record by more than 0.001. `--out DIR` writes to another folder.

[prepare_films.py](prepare_films.py) replays the simulations of the filmstrips from random seeds 0, 1 and 2, and [render_films.py](render_films.py) draws them at nine evenly spaced times with the camera of Fig. 4A. [data.py](data.py) joins the measurements and checks that they describe the same policies, and [generate.py](generate.py) draws the pages.
