# Website

This folder is the website of the paper. It opens with the 18 survey tasks of [Figure 4A](../paper/main_figures/figure4/figure4.png), each running its trained policies in the browser, and continues with the text and figures of the paper. Each picture is a new simulation, computed on the page from the settings of a task and the policy of each of its cell types. Pictures start from random conditions, so they show the behavior of the circuits and do not replay the simulations of the figures. Colors, brightness scales and the hours shown are those of Figures 3C and 4A.

Choosing a task opens a larger view, which states the goal of the task, what its cells sense and do, the extracted mechanism and a related design principle, and plots the global reward over time. For the survey tasks, it also gives the evidence and the mathematical treatment of the mechanism from Supplementary Note 3. In this view, cells can be removed or made unable to sense a ligand.

The How-to page follows one survey task, Population control, from its description to a trained policy and a tested mechanism.

To view the website, serve this folder from the repository root and open <http://localhost:8000>.

```sh
uv run --locked python -m http.server 8000 --directory website
```

The website consists of static files. The live pictures require a browser with WebGL 2, and a still image takes the place of the gallery where it is missing. Simulation of pictures that are off the screen stops, and all clocks slow down together when a device cannot keep up.

## Contents

| Path | Contents |
| --- | --- |
| `index.html` | The page, written by `tools/build_page.py` from `tools/page.html` and the manuscript text. Edit those instead |
| `howto.html`, `howto.css` | The How-to page and its style. The page is written by `tools/build_howto.py` from `tools/howto.html` and the training history in `tools/howto_training.csv`. Edit those instead |
| `howto/` | Population control with untrained policy weights, written by `tools/export.py --untrained 0` |
| `site.json` | Address of the website, repository, preprint and data, and the branches that hold the repository and the website |
| `page.css`, `page.js` | Style, references and section list, also used by the How-to page |
| `main.js`, `gallery.js`, `gallery.css`, `live.js` | The gallery and the live pictures beside the text |
| `task.js`, `task.css`, `about.json` | The larger view of a task and its text |
| `mechanism.js` | The evidence and mathematical treatment in the larger view, loaded as the reader reaches it |
| `mechanisms/`, `katex/` | Text, equations and figure panels of each mechanism, and the style and fonts of the equations, written by `tools/build_mechanisms.py` |
| `figures/`, `card.jpg` | Compressed Figures 1–5, the still image of the gallery, and the image shown with shared links |
| `engine/sim.js` | The simulator: sensing, policies, movement, adhesion, ligand exchange and diffusion, division, death, differentiation and perturbations |
| `engine/reward.js` | The global reward of each task |
| `engine/view.js`, `engine/draw.js` | One task as it is shown, and its drawing |
| `tasks/` | Settings, global reward and policy weights of each task, written by `tools/export.py` |
| `survey.json` | Colors, brightness scales, hours shown and task families, written by `tools/looks.py` |
| `tools/` | Page builders, export and comparison with the Python simulator |

## Building the page

```sh
uv run --locked python website/tools/build_page.py            # after a change to the text, the template or site.json
uv run --locked python website/tools/build_page.py --figures  # also after a change to Figures 1-5
uv run --locked python website/tools/build_page.py --links    # linked files that git does not hold yet
uv run --locked --group paper python website/tools/build_mechanisms.py    # after a change to Supplementary Note 3
uv run --locked python website/tools/build_howto.py           # after a change to the How-to template, its training history or a file it quotes
```

The first build stops if a paragraph, legend or reference is missing from the page, or if a linked file does not exist. The mechanisms are built from the sources of Supplementary Note 3. Their panels are cut from its vector figures, and the build stops if a cut would pass through a drawing. It needs [Node.js](https://nodejs.org) for the equations. The build of the How-to page stops if a line that it quotes from a task file is no longer in that file. With `--check`, all three tools only report whether their output is up to date.

In both pages, a live picture beside the text is a `<figure class="live">` whose `data-task` names the task. `data-pack` runs another policy file for that task, `data-blind` names a ligand that no cell senses, `data-still` keeps the view fixed on the world, and `data-count` shows the number of living cells.

## Publishing

The [publishing workflow](../.github/workflows/website.yml) places this folder on GitHub Pages, without `tools/`. The website is kept on the `website` branch, and each push to that branch that changes this folder publishes it. "GitHub Actions" must first be chosen as the source under Settings, Pages, and the `website` branch allowed under Settings, Environments, `github-pages`.

GitHub Pages has a soft limit of 100 GB of traffic a month. A first screen takes about 0.45 MB on a computer and 0.2 MB on a phone, and reading to the end takes 0.9 to 1.1 MB. The limit therefore allows about 90,000 complete readings a month. The How-to page takes about 0.25 MB. The evidence and mathematical treatment of one mechanism add 0.3 to 0.5 MB when every part is opened, and the fonts of the equations up to 0.1 MB once. A reading of the page and one full mechanism takes at most 1.7 MB, which the limit allows about 60,000 times a month. Policies and figures are loaded only as they approach the screen. PDFs, videos and full-size figures open on GitHub and do not count toward the limit.

## The larger view of a task

**Reward.** The plot shows the global reward of the paper, which gives one value per simulation at each step, shared by all cells. It is the weighted sum of the global terms of the task, with their weights at the end of training. Terms that reward cells individually are not plotted. Two tasks need a further note.

- Signal relay is rewarded for how well release has followed the cue in all hours so far, and training pays this score as it changes. The plot shows the score itself.
- In training, the rewards of Synchronized oscillation and Signal relay are zero if any cell has died. A reader can remove cells, so the page computes these rewards from the cells that are alive. The two agree as long as no cell is removed.

**Loss of sensing.** The Perturb menu lists the ligands that the policies of a task sense, including those on cell surfaces. A ligand that is knocked out reads zero, both its level and its gradient, in every decision of the chosen cells and of their daughters. Many interventions of Supplementary Note 3 instead hide an input from a single decision, such as movement, so their outcomes can differ from those on the page. A knockout in all cells continues in new starts until sensing is restored.

**Ligands.** Every ligand of the medium can be shown. Those that Figure 4A leaves out are switched off at first. The figure has no brightness scale for them, so `tools/looks.py` computes one with the same procedure, from the simulation that the figure shows.

## Exporting a task

The engine implements the parts of the simulator that these tasks use. `tools/export.py` stops if a run needs anything else.

```sh
run=tasks/partner_sorting/runs/seed2
uv run --locked biomarl-runtime script "$run" website/tools/export.py "$run" website/tasks/partner_sorting.json
```

With `--untrained SEED`, the file holds randomly initialized weights in place of the trained ones, and the seed under the key `untrained`. The How-to page uses one such file.

```sh
run=tasks/population_control/runs/seed1
uv run --locked biomarl-runtime script "$run" website/tools/export.py "$run" website/howto/untrained.json --untrained 0
```

Policy weights are stored in three bytes each. Two tasks, Traveling waves and Scale-dependent gradient, keep four, because three did not meet the tolerance of the first comparison below. Protuberance formation is shown in the taller world of Figure 3C, which `--height 30` sets in both `export.py` and `record.py`.

## Agreement with the simulator

The browser engine is compared with the Python simulator in three ways. The comparisons need [Node.js](https://nodejs.org) and were run with version 24.

1. **Single steps.** Each step of a recorded simulation is repeated from the same state, with the same actions and random draws. The engine must reproduce the next state, including which cells divide, die and differentiate, and the global reward, and the policy must give the same outputs. Rewards that depend on earlier hours are compared with those that training computes from the whole simulation. The reward of Protuberance formation is compared in the world in which its policy was trained, by leaving out `--height` in both tools. In Axis selection, one cell lies at the center of the disk, and only rounding gives it a direction from the center. There the reward must lie within the range that all directions of this cell allow.
2. **Whole simulations.** Both engines run from their own random starting conditions. Cell numbers, contacts between cells, groups, positions and ligand fields must agree on average over many simulations.
3. **Drawing.** The browser and the Python renderer draw the same frame of each simulation in Figures 3C and 4A. This comparison also needs Google Chrome.

```sh
uv run --locked biomarl-runtime script "$run" website/tools/record.py steps "$run" /tmp/steps
node website/tools/check_steps.mjs website/tasks/partner_sorting.json /tmp/steps

uv run --locked biomarl-runtime script "$run" website/tools/record.py runs "$run" /tmp/runs 40
node website/tools/check_runs.mjs website/tasks/partner_sorting.json /tmp/runs

uv run --locked --group paper python website/tools/looks.py website/survey.json /tmp/frames
node website/tools/check_frames.mjs /tmp/frames
```

`tests/test_website.py` repeats the first comparison for six tasks that together cover the events the engine implements and a reward that depends on earlier hours. It also checks the loss of sensing, that every survey task has its mechanism, that the built pages are up to date, and that the files and tasks named in the How-to page exist.
