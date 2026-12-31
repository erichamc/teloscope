# Figure 1 — De novo discovery of multicellular circuits

The figure states the inverse design problem (A), the four steps of the framework (B–E), and their application to the control of population size (F–O).

| Panels | Kind | Source |
| --- | --- | --- |
| A | Illustration | [opening.py](opening.py), with the glyphs of [circuits.py](circuits.py). The circuit shows how cellular capabilities combine. It is not a learned circuit, and it does not produce the function beside it |
| B | Illustration | [multi_agent_problem.py](multi_agent_problem.py). The tissues are states of [protuberance formation](../../../tasks/protuberance_formation), the task of Figure 3 |
| C–E | Illustration | [framework_drawings.py](framework_drawings.py). The curves are schematic |
| F, G | Illustration | [schematics.py](population_size/schematics.py) and [framework_drawings.py](framework_drawings.py) |
| H | Training record | Mean reward across 128 parallel simulations over the 512 updates of the [training-checkpoints](../../../tasks/population_size/runs/training-checkpoints) run |
| I | Simulation | [Saved replay](population_size/perturbations.npz) of the [naive policy](../../../tasks/population_size/runs/naive) at four target sizes, with cells added every 200 hours, made by [replay.py](population_size/replay.py) |
| J–M | Policy response | [Saved series](../figure2/population_size.npz) of the naive policy at four target sizes |
| N | Fitted circuit | The [symbolic fit](../../supplement_analyses/fig2e_symbolic_refit) drawn by [symbolic.py](../../supplement_analyses/s_sizecontrol/symbolic.py), as in Extended Data Fig. 2G |
| O | Simulation | [Saved replays](../../supplement_analyses/fig2e_symbolic_refit/replays.npz) of the symbolic circuit at five values of *k* |

The [layout](page_layout.py) sets every position, the [build](build_page.py) draws the panels, and [page.py](../page.py) holds the helpers and layout checks shared by the main figures.

Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py 1
```

The [simulation loop](../fig1_simulation_loop), [policy training](policy_training) and [training benchmark](training_scaling) are shown in Extended Data Fig. 1. The benchmark inputs retain their original digests. An export record binds the redacted training configuration to the historical digest.

[Reference image](figure1.png) · [Figure index](../../figures_manifest.md)
