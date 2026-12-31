# Scores as a fraction of the reward bound

Extended Data Fig. 6C divides the training score of each policy by an analytical upper bound on the reward of its task. The bound follows from the reward terms, the length of an episode and the initial steps that are not rewarded.

[generate.py](generate.py) computes the bounds, checks them against the configurations of the 54 published policies, and writes the bounds and the normalized scores to [normalized_seed_scores.json](normalized_seed_scores.json). Run from the repository root with

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_reward_normalization/generate.py
```

`--out DIR` writes to another folder. The program takes less than a second.

[inputs.json](inputs.json) holds the reward definitions and the mean score of the final training batch of each policy. The scores are records of training and are not measured again. For axis selection, organizer election and spot spacing these are scores of earlier training runs. The scores of the published policies of these three tasks are in [selection.json](../survey_trajectory_grid/selection.json), and the figure uses those.
