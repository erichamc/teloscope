#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Animate the 18 survey rollouts of Figure 4A as one looping grid for the README.

Each tile plays the rollout, policy and render settings of its Figure 4A panel. A tile spans the times
of that panel's first to last frame unless WINDOWS widens it, so tasks play at different speeds and
each tile carries its own clock. Periodic worlds keep one camera position throughout a tile. Run from the repository root with

    uv run --locked --group paper python paper/supplement_analyses/survey_task_grid/movie.py
"""
from __future__ import annotations

import argparse
from collections import deque
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "survey_mechanisms"))
import survey_figure as figure  # noqa: E402

grid, layouts = figure.grid, figure.layouts
OUTPUT = HERE.parents[2] / "docs/survey.webp"

# First and last step shown, where the three stills of the figure span too little time for a movie.
WINDOWS = {"001": (96, 256), "105": (60, 108), "108": (120, 168), "110": (0, 60), "123": (60, 200)}
COLUMNS, TILE, SCALE = 6, 200, 2          # tiles are rendered SCALE times larger, then reduced
GAP, MARGIN, TITLE, RULE, CLOCK, KEY = 10, 8, 20, 4, 18, 24
TEXT = 13
INK = (32, 36, 41)


def font():
    from PIL import ImageFont
    from matplotlib import font_manager
    for name in ("Helvetica", "Arial", "DejaVu Sans"):
        try:
            return ImageFont.truetype(font_manager.findfont(name, fallback_to_default=False), TEXT)
        except (ValueError, OSError):
            continue
    return ImageFont.load_default(TEXT)


def tasks():
    """Each task of Figure 4A with its rollout, render settings, label, family color and hours per step."""
    source = layouts.progression_source(grid.read_json(layouts.SOURCE))
    source = dict(source, panels=[p for p in source["panels"]
                                  if not p.get("placeholder") and p["survey"] in figure.ENDPOINTS])
    selection = grid.read_json(HERE / "progression_frames.json")
    figure.uniform_field_colors(source, selection)
    settings = source["settings"]
    color = {m: c["color"] for c in settings["categories"] for m in c["members"]}
    found = {}
    for panel in source["panels"]:
        task = panel["survey"]
        record = panel["rollout_provenance"]
        rollout = panel.get("rollout_cache", HERE / "cache/rollouts") / Path(panel["frame_provenance"]["rollout"]).name
        if "rollout_seed" in selection[task]:
            row = next(row for row in grid.pinned_runs(source) if row["survey"] == task)
            artifact = grid.store.run_folder(row["local_artifact_dir"]).resolve()
            # The replay index names the rollout of this run at the figure's seed.
            names = [name for name, entry in grid.store.index().items()
                     if (entry["run"], entry["seed"], entry["steps"]) ==
                     (artifact.name, selection[task]["rollout_seed"], record["steps"])
                     and grid.store.REPO / "tasks" / entry["task"] == artifact.parents[1]]
            if len(names) != 1:
                raise ValueError(f"Expected one saved rollout for {task}, got {len(names)}")
            rollout = grid.store.rollout(HERE / "cache/rollouts" / names[0])
            record = grid.read_json(rollout.with_suffix(".json"))
        rollout = grid.store.rollout(rollout)
        if grid.store.rollout_sha256(rollout) != record["npz_sha256"]:
            raise ValueError(f"Rollout differs from the manuscript rollout for {task}")
        render = grid.merge(settings["render"], settings["tasks"][task].get("render", {}))
        render["extra_args"] = render.get("extra_args", []) + selection[task].get("extra_render_args", [])
        artifact = grid.store.run_folder(panel["selection"]["local_artifact"])
        experiment = grid.read_json(artifact / "configs/experiment.json")
        time = experiment["time"]
        hours = time["step_duration"] * {"hour": 1, "minute": 1/60, "second": 1/3600, "day": 24}[time["step_unit"]]
        chosen = selection[task]["frames"]
        found[task] = dict(rollout=rollout, render=render, flip=panel["flip_vertical"], hours=hours,
                           label=selection[task].get("label", panel["label"]), color=color[task],
                           window=WINDOWS.get(task, (chosen[0], chosen[-1])),
                           wrapped=experiment["world"]["boundary"] == "wrap")
    families = [c for c in settings["categories"] if any(m in found for m in c["members"])]
    families.sort(key=lambda c: figure.TASKS.index(next(m for m in c["members"] if m in found)))
    return {task: found[task] for task in figure.TASKS}, families


def frames(task, count):
    """`count` frames of one task across its window, with the field scales of the whole rollout."""
    import numpy as np
    from PIL import Image
    from biomarl.viz.renderer import FrameSpec, TrajectoryRenderer

    details = grid.read_json(task["rollout"].with_suffix(".json"))
    total = details["frame_count"]
    config = grid.render_config(dict(task["render"], pixels=TILE * SCALE))
    with np.load(task["rollout"], allow_pickle=False) as arrays:
        pops, bio = [{} for _ in range(total)], [{} for _ in range(total)]
        for name in arrays.files:
            if name == "fields":
                continue
            group, cell_type, variable = name.split("/")
            for i, value in enumerate(arrays[name]):
                (pops if group == "populations" else bio)[i].setdefault(cell_type, {})[variable] = value
        fields = list(arrays["fields"]) if "fields" in arrays else [None] * total
    alpha, gamma = config.fields.alpha, config.fields.gamma
    centered = task["render"].get("center_wrapped", False) and task["wrapped"]
    renderer_type = TrajectoryRenderer
    if centered:
        spec = importlib.util.spec_from_file_location("survey_periodic_view", HERE / "periodic_view.py")
        periodic = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(periodic)
        renderer_type = periodic.PeriodicRenderer
    renderer = renderer_type(FrameSpec(**details["spec"]), config)
    renderer.config.fields.alpha, renderer.config.fields.gamma = alpha, gamma    # as in generate.ensure_frame
    renderer._prepare_field_scale(fields)
    renderer._prepare_signal_scales(pops, bio)
    contexts = renderer._prepare_frame_contexts(pops)
    first, last = task["window"]
    if centered:
        # One camera for the whole tile, centered on the cells of the last frame. Centering each frame
        # on its own cells, as the stills do, would make the view jump between frames.
        view = periodic.periodic_center(pops[last], renderer.view_world_size)
        periodic.periodic_center = lambda populations, world_size: dict(view)
    wanted = [round(first + (last - first) * i / (count - 1)) for i in range(count)]
    length = max(1, renderer.config.agents.trail_length)
    for index in wanted:
        trails = {name: deque(maxlen=length) for name in renderer.spec.agent_types}
        for previous in pops[max(0, index - length):index]:
            renderer._update_trail_histories(previous, trails)
        draw = renderer.render_centered_frame if centered else renderer.render_frame
        pixels = draw(pops[index], bio[index], fields[index], t=index, trail_histories=trails,
                      frame_context=contexts[index])
        if centered:
            pixels = pixels[0]
        image = Image.fromarray(pixels).convert("RGB").resize((TILE, TILE), Image.Resampling.LANCZOS)
        if task["flip"]:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        yield index, image


def main():
    from PIL import Image, ImageDraw

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=96, help="frames in the loop")
    parser.add_argument("--fps", type=float, default=12)
    parser.add_argument("--quality", type=int, default=70, help="WebP quality")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    selected, families = tasks()
    rows = -(-len(selected) // COLUMNS)
    cell = TITLE + RULE + TILE + CLOCK
    width = 2 * MARGIN + COLUMNS * TILE + (COLUMNS - 1) * GAP
    height = 2 * MARGIN + rows * cell + (rows - 1) * GAP + KEY
    face = font()
    page = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(page)
    origin = {}
    for i, (key, task) in enumerate(selected.items()):
        row, column = divmod(i, COLUMNS)
        x, y = MARGIN + column * (TILE + GAP), MARGIN + row * (cell + GAP)
        origin[key] = (x, y + TITLE + RULE)
        pen.text((x + TILE / 2, y + TITLE / 2 - 1), task["label"], font=face, fill=INK, anchor="mm")
        pen.rectangle([x, y + TITLE, x + TILE - 1, y + TITLE + RULE - 1], fill=task["color"])
    # One key for the colored rules, in the reading order of the grid.
    x, y = MARGIN, height - MARGIN - KEY / 2 + 2
    for family in families:
        pen.rectangle([x, y - 2, x + 13, y + 1], fill=family["color"])
        pen.text((x + 19, y), family["name"], font=face, fill=INK, anchor="lm")
        x += 19 + pen.textlength(family["name"], font=face) + 22

    pages = [page.copy() for _ in range(args.frames)]
    for key, task in selected.items():
        x, y = origin[key]
        for canvas, (index, image) in zip(pages, frames(task, args.frames), strict=True):
            canvas.paste(image, (x, y))
            ImageDraw.Draw(canvas).text((x + TILE / 2, y + TILE + CLOCK / 2), f"t = {index * task['hours']:g} h",
                                        font=face, fill=INK, anchor="mm")
        print(f"{task['label']}: steps {task['window'][0]} to {task['window'][1]}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pages[0].save(args.output, save_all=True, append_images=pages[1:], duration=round(1000 / args.fps),
                  loop=0, quality=args.quality, method=6)
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB, {width} x {height})")


if __name__ == "__main__":
    main()
