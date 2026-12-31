# Manuscript and supplementary files

*De novo discovery of multicellular circuits*, Ethan Richman and Michael B. Elowitz.

| File | Contents |
| --- | --- |
| [preprint.pdf](preprint.pdf) | The complete paper in one file: manuscript, Extended Data and Supplementary Information, with links between them |
| [main.pdf](main.pdf) | The manuscript and the Extended Data in one file, with links between them |
| [manuscript.pdf](manuscript.pdf) | Main text, Figures 1–5, Methods and references |
| [manuscript.docx](manuscript.docx) | The manuscript as a Word file |
| [extended_data.pdf](extended_data.pdf) | Extended Data Figs. 1–10 with their legends |
| [supplementary_information.pdf](supplementary_information.pdf) | Supplementary Tables 1–3 and Supplementary Notes 1–3 |
| [supplementary_video_1.mp4](supplementary_video_1.mp4) | Protuberance formation, the simulation of Fig. 3C from 0 to 256 hours |
| [supplementary_video_2.mp4](supplementary_video_2.mp4) | The 18 survey tasks, the simulations of Fig. 4A over their whole episodes |

## Building the files

The text of the paper and the scripts that set it are in this folder. Build the figures first, then the submission. The files go to `paper/submission/build/`, and the ones above are not changed.

```sh
uv sync --locked --group paper
uv run --locked --group paper python paper/build.py
uv run --locked --group paper python paper/build.py submission
uv run --locked --group paper python paper/build.py videos
```

The submission takes about a minute once the figures exist, and the videos about three. Both need macOS for its fonts. The submission also needs Google Chrome, which lays out the pages. Set `CHROME` to the executable if it is outside the usual search paths. The Word file needs Microsoft Word as well, whose stylesheet converts the equations, and is left out where Word is not installed. The text is set in Book Antiqua, which comes with Word, and otherwise in Palatino.

| File | Contents |
| --- | --- |
| [text/manuscript.json](text/manuscript.json) | Main text, Methods with Supplementary Tables 1–3, references, and the legends of Figures 1–5 and Extended Data Figs. 1–5 |
| [text/extended_data_legends.html](text/extended_data_legends.html) | Legends of Extended Data Figs. 6, 7 and 10 |
| [text/supplementary_notes.md](text/supplementary_notes.md) | Openings and shared legends of Supplementary Notes 1–3, and the Supplementary References |
| [survey_mechanisms](../supplement_analyses/survey_mechanisms/) | Legends of Extended Data Figs. 8 and 9, and the [legends](../supplement_analyses/survey_mechanisms/task_legends.md) and [derivations](../supplement_analyses/survey_mechanisms/math/) of Supplementary Note 3 |
| [template/](template/) | The page design of the HHMI preprint template, as an empty Word file and the band of the first page |
| [build.py](build.py) | Builds the Extended Data and the Supplementary Information, runs the other two scripts, joins the files and checks them |
| [manuscript.py](manuscript.py), [word.py](word.py) | Set the manuscript as a PDF and as a Word file |
| [videos.py](videos.py) | Makes the two videos from the simulations of Figs. 3C and 4A |

To build one part, or into another folder, run the script itself:

```sh
uv run --locked --group paper python paper/submission/build.py --only manuscript --out tmp/submission
```

`--only` takes `extended_data`, `supplement` or `manuscript`. The last one also joins the parts, so build the other two into the same folder first. `--render DIR` writes one PNG per page.

The build stops if a citation of a figure, note, table or reference has no target, if a panel letter of an Extended Data or Supplementary figure is missing from its legend, if a paragraph is not on the page as written, or if a placed figure differs from its source. The measurements are in `build/layout/report.json`.

## Where each figure is made

The scripts and measurements for the figures are in this repository. The [paper build](../figures_manifest.md) gives the commands.

| Figure | Source |
| --- | --- |
| Figures 1–5 | [main_figures](../main_figures/) |
| Extended Data Fig. 1 | [s_environment](../supplement_analyses/s_environment/) |
| Extended Data Fig. 2 | [s_sizecontrol](../supplement_analyses/s_sizecontrol/) |
| Extended Data Fig. 3 | [s_ratio](../supplement_analyses/s_ratio/) |
| Extended Data Fig. 4 | [s_spatial_optimization](../supplement_analyses/s_spatial_optimization/) |
| Extended Data Fig. 5 | [s_bud](../supplement_analyses/s_bud/) |
| Extended Data Fig. 6 | A and B, [s_survey_configs](../supplement_analyses/s_survey_configs/). C, [s_survey_rollouts](../supplement_analyses/s_survey_rollouts/) |
| Extended Data Figs. 7–10 | [survey_mechanisms](../supplement_analyses/survey_mechanisms/) |
| Supplementary Figs. 1.1–1.18 | [s_survey_configs](../supplement_analyses/s_survey_configs/) |
| Supplementary Figs. 2.1–2.18 | [s_survey_rollouts](../supplement_analyses/s_survey_rollouts/) |
| Supplementary Figs. 3.1–3.18 and Supplementary Note 3 | [survey_mechanisms](../supplement_analyses/survey_mechanisms/) and its [mathematical treatments](../supplement_analyses/survey_mechanisms/math/) |

Supplementary Figs. 1.*k*, 2.*k* and 3.*k* show the configuration, the rollouts and the mechanism of the same survey task.
