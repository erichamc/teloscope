# Figure 5 — Design and analysis of synthetic and natural systems

The figure is a schematic of the cycles between Teloscope and experiments. Variants of a task give different circuit designs. Synthetic designs can be constructed and compared, and natural designs can be tested by perturbation. The results adjust the constraints and parameters of the next task.

The circuit of Design #1 is the naive ratio circuit of [Figure 2M](../figure2/README.md). The second synthetic design, the perturbations and all curves are illustrative and were not simulated.

The [layout](cycle_layout.py) sets every position, the [drawings](cycle_drawings.py) and the [build](build_page.py) make the figure, and [page.py](../page.py) holds the helpers and layout checks shared by the main figures.

Run from the repository root with

```sh
uv run --locked --group paper python paper/build.py 5
```

[Reference image](figure5.png) · [Figure index](../../figures_manifest.md)
