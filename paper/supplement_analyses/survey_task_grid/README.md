# Simulations of the survey tasks

The simulations behind Fig. 4A, Extended Data Fig. 6C and Supplementary Figs. 2.1–2.18. The repository holds the trained policies. Each simulation is replayed from its policy and random seed when a figure needs it.

[replays.json](replays.json) lists 97 simulations of 54 trained policies, with their random seeds, their lengths and a digest of every array. [rollout_store.py](rollout_store.py) replays them on the CPU, in the framework version that trained each policy, and stops if any array differs from the digest. Run from the repository root with

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_task_grid/rollout_store.py --jobs 4
```

Add names such as `organizer_election spot_spacing` to replay only those tasks. The replays take about ten minutes and 1.5 GB, in the `cache/` folders of this folder, [survey_trajectory_grid](../survey_trajectory_grid) and [s_survey_rollouts](../s_survey_rollouts).

## Choices of the authors

These files are data, and no program computes them.

| File | Choice |
| --- | --- |
| [survey_task_grid_centered.json](survey_task_grid_centered.json) | The pictured policy of each task, which had the highest training score of the three training seeds, and the camera and color settings |
| [symmetry_breaking_best_seeds.json](symmetry_breaking_best_seeds.json) | The same for axis selection, organizer election and spot spacing |
| [progression_frames.json](progression_frames.json) | The three pictured times of each task and the reason for each choice |
| [settings.json](settings.json) | Rendering settings shared with the filmstrips and the replays of protuberance formation |

[generate.py](generate.py) and [generate_time_layouts.py](generate_time_layouts.py) render the frames of Fig. 4A, and [movie.py](movie.py) animates them. The [task diagrams](configuration_diagrams) are drawn from the configurations of the same policies. [replay_worker.py](replay_worker.py) is kept unchanged because its digest is part of the identity of every simulation.
