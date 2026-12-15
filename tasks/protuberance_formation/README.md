# Protuberance formation

The starter configuration and the paper’s trained policies use different growth objectives. Choose the one that matches what you want to reproduce.

| Goal | Where to start |
| --- | --- |
| Train the original rod-growth task | [Starter environment](configs/protuberance_formation_basic_environment.yaml) and [task specification](task_spec.md) |
| Reproduce the paper’s protuberance study | [Two-signal checkpoint](runs/two-signal), its [saved experiment](runs/two-signal/configs/experiment.json) and [mechanism](runs/two-signal/mechanism/README.md) |

In the starter task, cells begin in a central disk and grow into a single connected rod. The reward measures elongation, span, connectivity and growth. The Hydra choice `experiment=teloscope/protuberance_formation` selects this starter.

Figure 3 and the growth supplement study a protrusion that grows from a sheet attached to a stationary base. All 112 [saved runs](runs) use the anchored protrusion objective (`anchored_protrusion_v4`). Their saved configurations specify the boundary conditions, cell types and signaling rules for each experiment. Use those configurations when interpreting a checkpoint.

To watch the two-signal policy, run this command from the repository root.

```sh
uv run --locked biomarl-animate tasks/protuberance_formation/runs/two-signal --backend cpu --output protuberance.mp4
```

See the [figure guide](../../paper/figures_manifest.md) to rebuild Figure 3 or the supplement.
