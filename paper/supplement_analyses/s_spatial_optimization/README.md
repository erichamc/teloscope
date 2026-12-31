# Extended Data Fig. 4 — The spatial simulator and the protuberance task

| Panels | Kind | Source |
| --- | --- | --- |
| A | Illustration | [Spatial capabilities](../../main_figures/fig3a_spatial_mechanics) |
| B–E | Timing record | [scaling.py](scaling.py) draws the [saved timings](../environment_runtime_scaling) of the simulator on a CPU and a GPU and writes `endpoint_scaling.csv` |
| F–H | Configuration | The task of the policy of Fig. 3, read from its [saved configuration](../../../tasks/protuberance_formation) |

The [layout](layout.py) sets every position, and [draw.py](draw.py) draws the page. Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py spatial_optimization
```

The saved timings are not measured again. Their folder describes how to run the benchmark.
