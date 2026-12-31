# Mechanisms across the survey

[Figure 4](../../main_figures/figure4/README.md) summarizes the survey. The [atlas overview](survey_mechanisms_01.png) links the neural and symbolic measurements to the task accounts. The [page index](page_index.json) and [legends](task_legends.md) identify each page. The overview also gives, for each task, how well the symbolic policy predicts the effects of interventions and the responses of single cells. [collect.py](fidelity/collect.py) computes both scores from the task data. See [measurements](measurements), [task data](pages/data), [symbolic policies](refinements) and [mathematics](math).

Build the atlas with `uv run --locked --group paper python paper/build.py mechanisms`. The build draws from saved measurements and runs no simulation. Matched worlds, policy identities, selected checkpoints and page layout are checked during assembly. The published Population control policy embeds its original coefficient table. The archived fingerprint and the fingerprint of the portable source are both recorded. Historical study notes describe additional investigations that are outside the figure build.

## Repeat the measurements

The measurements of the figure are made by programs in this folder, from the published trained policies ([tasks](../../../tasks/README.md)) and the published symbolic policies ([refinements](refinements)). None of these programs trains, fits or changes a policy. Run them from the root of the repository with `uv run --locked --group paper python <program>`. The programs below that write score tables also take the names of single tasks, and `--out DIR` writes the result to another folder.

| Saved measurement | Program |
|---|---|
| [refined_replays.json](refined_replays.json): scores and endpoints of the symbolic policies in the survey's 24 worlds | [refined_replays.py](refined_replays.py) |
| [matched-worlds.csv](measurements/current_figures/matched-worlds.csv) and [summary.json](measurements/current_figures/summary.json): the same for the trained policies | [measure_worlds.py](measurements/current_figures/measure_worlds.py) |
| [clearance_aligned_effector.csv](measurements/clearance_aligned_effector.csv): killing ligand after a target is cleared | [measure_clearance.py](measurements/measure_clearance.py) |
| [pages/data](pages/data): measurements and reduced model of each task page | [measure.py](pages/analysis/measure.py) |
| [fidelity/data.json](fidelity/data.json): agreement of the symbolic with the trained policies | [collect.py](fidelity/collect.py), from the page data |
| [filmstrips](filmstrips): the tissues drawn on the pages | [film_replay.py](film_replay.py), then [filmstrips.py](filmstrips.py) |

Replays are kept in `pages/cache`, which is not part of the repository, and are not repeated when they are already there. The environment variable `TELOSCOPE_REPLAYS` names another folder.

Some entries are kept as saved, because they were measured with policies or trained runs that are not part of the published figure. In matched-worlds.csv these are the rows of the comparison policies written from the literature, of the earlier symbolic policies and of their versions without one interaction, and all rows of protuberance formation. The comparison with the literature policies enters [matched_comparisons.csv](matched_comparisons.csv) but is not drawn. The entry of protuberance formation in refined_replays.json is kept for the same reason. That file also keeps the hourly series of positional domains in all 24 worlds, which the figure does not use.
