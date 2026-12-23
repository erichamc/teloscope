# Analyses behind the task pages

Each task page of Fig. S_survey_mechanisms is drawn from the measurements in [pages/data](../data). This folder holds the code that defined and summarized those measurements.

- `study_<task>.py` defines the probes of single cells and the interventions on whole tissues.
- `model_<task>.py` computes the reduced model of a task and writes its page data.
- `align_*.py`, `fit_*.py`, `film_*.py` and `run_*.py` hold further comparisons for individual tasks.

## What is included

The repository includes the trained policies, the symbolic policies ([refinements](../../refinements)), the score and endpoints of each policy in every survey world ([refined_replays.json](../../refined_replays.json)) and the page data. The pages are drawn from these files with the following command.

```sh
uv run --locked --group paper python paper/build.py mechanisms
```

The hourly replays from which the page data were measured are not included. The programs that produced them (`pages/tools/sim.py`, `pages/tools/score.py` and `refinements/replay.py`) are also not included, because they depend on the original study environments. The commands in the page modules, the studies and the older notes record the conditions, seeds and options of each replay. They cannot be run from this repository. In these commands, `<raw>` and `analysis_outputs` refer to the folder of hourly replays.

A trained policy can be simulated and rendered from this repository with `biomarl-animate`, as shown in the README of each [task](../../../../../tasks/README.md).

## Task numbers

The commands and data files identify each task by number.

| Number | Task | Page |
|---|---|---|
| 001 | Cued aggregation | [task_cued_aggregation.py](../task_cued_aggregation.py) |
| 002 | Group sizing | [task_group_sizing.py](../task_group_sizing.py) |
| 003 | Partner sorting | [task_partner_sorting.py](../task_partner_sorting.py) |
| 004 | Core–shell assembly | [task_core_shell_assembly.py](../task_core_shell_assembly.py) |
| 009 | Axis selection | [task_axis_selection.py](../task_axis_selection.py) |
| 014 | Organizer election | [task_organizer_election.py](../task_organizer_election.py) |
| 017 | Spot spacing | [task_spot_spacing.py](../task_spot_spacing.py) |
| 020 | Positional domains | [task_positional_domains.py](../task_positional_domains.py) |
| 023 | Scale-invariant morphogen | [task_scale_invariant_morphogen.py](../task_scale_invariant_morphogen.py) |
| 025 | Stem proportioning | [task_stem_proportioning.py](../task_stem_proportioning.py) |
| 032 | Population control | [task_population_control.py](../task_population_control.py) |
| 101 | Developmental zonation | [task_developmental_zonation.py](../task_developmental_zonation.py) |
| 102 | Protuberance formation | [task_protuberance_formation.py](../task_protuberance_formation.py) |
| 104 | Scale-dependent gradient | [task_scale_dependent_gradient.py](../task_scale_dependent_gradient.py) |
| 105 | Synchronized oscillation | [task_synchronized_oscillation.py](../task_synchronized_oscillation.py) |
| 108 | Traveling waves | [task_traveling_waves.py](../task_traveling_waves.py) |
| 109 | Noisy migration | [task_noisy_migration.py](../task_noisy_migration.py) |
| 110 | Signal relay | [task_signal_relay.py](../task_signal_relay.py) |
| 123 | Immune surveillance | [task_immune_surveillance.py](../task_immune_surveillance.py) |
