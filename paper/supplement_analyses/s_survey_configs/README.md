# Configurations of the survey tasks

Extended Data Fig. 6A, B and Supplementary Figs. 1.1–1.18 show the cell types, capabilities, ligands, rewards and training settings of each survey task. [generate.py](generate.py) reads them from the configurations saved with the [published policies](../../../tasks), so the pages show what was trained. It uses the pictured policy of each task, which is chosen in [survey_task_grid](../survey_task_grid). Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py survey_configs
```

The build also writes [inputs.json](inputs.json), a record of the policy, the training settings and the configuration digests behind each page.
