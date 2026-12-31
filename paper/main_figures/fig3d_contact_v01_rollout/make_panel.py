# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose the drop-in grid for the existing Figure 3D label."""
import argparse
import json
from pathlib import Path

import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import ImageColor
from biomarl.viz.task_diagram import CELL_FILLS
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from PIL import Image

from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parents[1] / "supplement_analyses"
SELECTION = ANALYSES / "protuberance_formation/movies/two-signal/best-rollouts/secad-move-train2.json"
STEPS = (0, 51, 102, 154, 205, 256)


sys.path.insert(0, str(HERE.parent))
from protrusion_mechanism.initiation_panels import SHORT_COLOR, LONG_COLOR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tall-world", action="store_true", help="Replay in a 30 × 10 world and crop to the original view.")
    parser.add_argument("--frames-only", action="store_true", help="Render the six figure frames and skip the movie export.")
    args = parser.parse_args()
    tall_world = args.tall_world
    steps = tuple(round(i * 192 / 5) for i in range(6)) if tall_world else STEPS
    output = HERE / ("fig3d_tall_world_trial" if tall_world else "fig3d_contact_v01_rollout")
    task = HERE.parents[2] / "tasks/protuberance_formation"
    runtime = sys.executable
    colors = {"A": CELL_FILLS["A"], "Base": CELL_FILLS["B"],
              "secA": SHORT_COLOR, "secD": LONG_COLOR}
    with TemporaryDirectory() as tmp:
        subprocess.run([runtime, HERE / "render_frames.py", task, SELECTION, tmp, json.dumps(steps),
                        json.dumps({key: ImageColor.getrgb(value) for key, value in colors.items()}),
                        *(["--tall-world"] if tall_world else []),
                        *(["--movie", str(output.with_suffix(".mp4"))] if tall_world and not args.frames_only else [])],
                       cwd=HERE.parents[2], check=True)
        compose(Path(tmp), output, steps)


def compose(frames, output, steps):
    selection = json.loads(SELECTION.read_text())
    movie = (SELECTION.parent / selection["movie"])
    record = json.loads(movie.with_suffix(".json").read_text())
    assert record["artifact"] == selection["artifact"] and record["seed"] == selection["best_rollout_seed"]
    assert record["steps"] == 256 and record["frames"] == 257
    experiment = json.loads((Path(record["artifact"]) / "configs/experiment.json").read_text())
    assert experiment["world"]["size"] == [10, 10] and "replay_geometry" not in record
    assert experiment["time"]["step_duration"] == 1 and experiment["time"]["step_unit"] == "hour"

    settings = json.loads((ANALYSES / "survey_task_grid/settings.json").read_text())
    layout, label = settings["layout"], settings["label"]
    dpi = layout["dpi"]
    tile = round(layout["panel_inches"] * dpi)
    gap = round(layout["gap_points"] * dpi / 72)
    width = 3 * tile + 2 * gap
    with Image.open(frames / "0.png") as first:
        tile_height = round(tile * first.height / first.width)
    height = 2 * tile_height + gap
    plotting.apply_style()
    plotting.set_plot_params(font_size=label["size"], dpi=dpi)
    fig = plt.figure(figsize=(width / dpi, height / dpi), facecolor="white")

    for index, step in enumerate(steps):
        row, col = divmod(index, 3)
        left = col * (tile + gap)
        bottom = (1 - row) * (tile_height + gap)
        ax = fig.add_axes([left / width, bottom / height, tile / width, tile_height / height])
        frame = Image.open(frames / f"{step}.png")
        ax.imshow(frame, interpolation="lanczos")
        ax.set_axis_off()
        ax.text(1 - label["position"][0], label["position"][1], f"t = {step}",
                transform=ax.transAxes, ha="right", va="top", color="white",
                fontfamily=label["font"], fontsize=label["size"], weight=label["weight"],
                path_effects=[effects.withStroke(linewidth=label["stroke_width"],
                                                  foreground=label["stroke_color"])])
    assert len(fig.axes) == len(steps)
    with plotting.temporary_style(**{"savefig.bbox": None, "savefig.pad_inches": 0}):
        plotting.save_figure(fig, output, dpi=dpi, transparent=False)


if __name__ == "__main__":
    main()
