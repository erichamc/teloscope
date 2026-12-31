# Extended Data Fig. 1 — The simulation environment and training

| Panels | Kind | Source |
| --- | --- | --- |
| A–D, F | Simulation | [demonstrations.json](demonstrations.json), measured by [simulate.py](simulate.py) and drawn by [generate.py](generate.py) |
| E, G | Illustration | The [simulation loop](../../main_figures/fig1_simulation_loop) and [policy training](../../main_figures/figure1/policy_training) |
| H | Timing record | [Training speed](../../main_figures/figure1/training_scaling) on a CPU and a GPU |

The simulations need no trained policy. The cells take fixed actions, which show how the simulator applies its settings, limits, perturbations and mutations. Measure them again and build the page from the repository root with

```sh
uv run --locked --group paper python paper/supplement_analyses/s_environment/build_page.py --simulate
```

Without `--simulate`, the build reads the saved simulations and checks that they come from the current simulator. The [layout](page_layout.py) sets every position.
