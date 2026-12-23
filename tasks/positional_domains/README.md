# Positional domains

*Positional patterning*

A sheet of cells learns to form three bands, each marked by a different secreted signal, and to hold them after the guiding gradient has disappeared.

## Task

**Initial state and perturbations.** 91 cells occupy a hexagonal patch. An external linear gradient of secD is present for the first 64 h and is then withdrawn.

**Cells.** Cells sense the level and gradient of secA–D, and the amount and direction of two surface ligands on the cells they touch. They control the release and uptake of secA, secB and secC and the display of each surface ligand. They do not move.

**Reward.**

$$R_i = m_i\,e^{-2f_i}, \qquad R_g = \mathrm{mean}(m_i)\,e^{-2f}, \qquad m_i = e^{-\mathrm{MSE}_i/0.25}$$

$\mathrm{MSE}_i$ compares the local secA, secB and secC concentrations with the target of the zone in which the cell lies. $f_i$ and $f$ measure how often outputs cross the on/off threshold, for each cell and across the tissue.

The [task specification](task_spec.md) gives the full definition and the reasoning behind it.

## Configuration

The published policies were trained with [`configs/positional_domains_paper.yaml`](configs/positional_domains_paper.yaml), selected by the name `teloscope/positional_domains_paper`. The default configuration, `teloscope/positional_domains`, is an earlier version that rewards four alternating on/off bands of secA without an external gradient. `teloscope/positional_domains_coarse_persistent` adds a term for persistence to that version. `teloscope/positional_domains_three_zone_flag_simple_persistent` introduces the three bands and the transient gradient, and scores the outputs of cells instead of extracellular concentrations. None of these versions was used for the published policies.

## Trained policies

[seed1](runs/seed1) (training seed 1) is the policy analyzed in Fig. 4. Its [mathematical model](runs/seed1/mechanism/mathematics.md), [symbolic policy](runs/seed1/mechanism/symbolic_policy.py) and [validation record](runs/seed1/mechanism/record.md) describe the extracted mechanism. The other training seeds are [2](runs/field-target1-broad-s1024-seed2) and [3](runs/field-target1-broad-s1024-seed3).

The following commands, run from the repository root, render a movie of the analyzed policy and train it again from its saved settings.

```sh
uv run --locked biomarl-animate tasks/positional_domains/runs/seed1 --output positional_domains.mp4
uv run --locked python scripts/retrain.py tasks/positional_domains/runs/seed1
```

The second command repeats the full training and needs a GPU. Add `run.steps=1 compute.device=cpu compute.num_envs=2` for a short test on a CPU. To train on this task with other settings, begin with

```sh
uv run --locked biomarl-train experiment=teloscope/positional_domains_paper run.steps=1
```
