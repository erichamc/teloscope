# Analyses behind the task pages

Each task page of Fig. S_survey_mechanisms is drawn from the measurements in [pages/data](../data). This folder holds the programs that make those measurements from the published trained policies and symbolic policies.

```sh
uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/pages/analysis/measure.py group_sizing --jobs 4
```

measures one task and writes its page data. Without a task name, [measure.py](measure.py) measures all 18 tasks, which needs about 11 GB and several hours on a laptop. `--replays` leaves the page data as they are, and `--plan` prints the commands. The pages are then drawn with

```sh
uv run --locked --group paper python paper/build.py mechanisms
```

## Programs

- [measure.py](measure.py) lists every replay of a task, with its conditions, worlds and policies, and runs them in order.
- `study_<task>.py` defines the probes of single cells and the interventions on whole tissues. [sim.py](../tools/sim.py) runs them.
- `model_<task>.py` computes the reduced model of a task from the replays and writes its page data.
- `run_*.py`, `tags_noisy_migration.py`, `exchange_spot_spacing.py` and `bath_stem_proportioning.py` measure single tasks in a changed medium, on tagged ligand or with exchanged markers. `film_developmental_zonation.py` records the positions of all cells.
- `fields_noisy_migration.py` and `encounter_immune_surveillance.py` prepare the examples drawn in the cell-rule panels.
- [score.py](../tools/score.py) scores a policy in the survey's 24 worlds with the endpoints defined in [endpoints.py](../tools/endpoints.py).

`fit_*.py` and `align_*.py` were used to develop the symbolic policies. They are kept as a record, and the measurements and the figure do not run them. The exception is [align_noisy_migration.py](align_noisy_migration.py), which also defines the conditions that test steering along each arena axis. measure.py replays them.

## What is included

The repository includes the trained policies, the symbolic policies ([refinements](../../refinements)), the score and endpoints of each policy in every survey world ([refined_replays.json](../../refined_replays.json) and [matched-worlds.csv](../../measurements/current_figures/matched-worlds.csv)) and the page data. The figure is drawn from these files.

The hourly replays are not included because of their size. measure.py makes them again in `pages/cache`, or in the folder named by the environment variable `TELOSCOPE_REPLAYS`. Replays that are already there are not repeated. Each policy runs in the version of the framework that trained it.

Protuberance formation is not a page of the figure. Its trained run here is not among the published ones, so measure.py does not measure it, and its page data are kept as saved. The programs that ran the earlier studies described in the older notes of [refinements](../../refinements) are not included. The commands in those notes record the conditions, seeds and options, and cannot be run from this repository.

A trained policy can also be simulated and rendered with `biomarl-animate`, as shown in the README of each [task](../../../../../tasks/README.md).

## Task numbers

The data files identify each task by number. The programs accept the name or the number.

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
