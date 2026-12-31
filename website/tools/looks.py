# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Write how each survey task is shown in the gallery, from the render settings of Figure 4A.

    looks.py OUT.json            colors, brightness scales, time window and family of each task
    looks.py OUT.json FRAMES     also one frame per picture, as numbers and as the renderer draws it, for check_frames.mjs

The brightness of a ligand is scaled over the whole rollout of Figure 4A, as in the figure. A live rollout
keeps that scale, so its colors mean the same levels. Protuberance formation is shown as in Figure 3C, from the
same simulation in a world three times as tall as the one the policy was trained in.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import re
import sys

import numpy as np

SITE = Path(__file__).resolve().parents[1]
GRID = SITE.parent / "paper/supplement_analyses/survey_task_grid"
sys.path[:0] = [str(GRID), str(GRID.parent / "survey_mechanisms")]
import movie  # noqa: E402
from atlas import PRINTED  # noqa: E402

PIXELS = 400


def replay(path):
    """The saved rollout as the renderer takes it: cells and internal levels per frame, and the fields."""
    details = json.loads(path.with_suffix(".json").read_text())
    total = details["frame_count"]
    cells, levels = [{} for _ in range(total)], [{} for _ in range(total)]
    with np.load(path, allow_pickle=False) as arrays:
        fields = list(arrays["fields"])
        for name in arrays.files:
            if name != "fields":
                group, cell_type, variable = name.split("/")
                for i, value in enumerate(arrays[name]):
                    (cells if group == "populations" else levels)[i].setdefault(cell_type, {})[variable] = value
    return details["spec"], cells, levels, fields


def periodic():
    spec = importlib.util.spec_from_file_location("survey_periodic_view", GRID / "periodic_view.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def appearance(renderer, config, names, types):
    """Colors and brightness scales of a renderer whose field scale is prepared."""
    scale, layers = renderer._field_scale, renderer._field_indices
    return {
        "fields": [{"name": names[f], "color": [int(c) for c in renderer._field_color(k, f)],
                    "range": [float(f"{scale.lo[k]:.6g}"), float(f"{scale.hi[k]:.6g}")]} for k, f in enumerate(layers)],
        "cells": {t: [int(c) for c in renderer.agent_type_colors[t]] for t in types},
        "alpha": config.fields.alpha, "gamma": config.fields.gamma, "smooth": config.fields.smooth_strength,
        "body": renderer.config.agents.body_alpha,
    }


LIGANDS = {"secA": (237, 98, 82), "secB": (94, 155, 255), "secC": (86, 214, 144), "secD": (255, 191, 81)}


def unseen(look, config, spec, fields, make):
    """The ligands that the figure does not draw, for the larger view of a task, which starts with them switched off.

    Their brightness is scaled by the same procedure on the same rollout, in the standard color of each ligand."""
    shown = {f["name"] for f in look["fields"]}
    names = [name for name in spec.field_names if name not in shown]
    if not names:
        return look
    config = deepcopy(config)
    config.fields.channels, config.fields.colors = names, [LIGANDS[name] for name in names]
    renderer = make(spec, config)
    renderer._prepare_field_scale(fields)
    return look | {"more": appearance(renderer, config, spec.field_names, ())["fields"]}


def save_frame(path, at, center, cells, levels, contexts, types, unit):
    """One frame as numbers: living cells as rows of y, x, type and glow of a new cell; dying ones as y, x, radius, opacity and color."""
    living = [[float(y), float(x), t, float(g)] for t in types for y, x, a, g in
              zip(*cells[t]["pos"].T, cells[t]["alive"], contexts.birth_alpha_mix[t]) if a]
    dying = [(row[:7] * np.array([unit] * 3 + [1] + [255] * 3)).tolist() for batch in contexts.death_burst_batches for row in batch]
    path.write_text(json.dumps({"at": at, "center": center, "living": living, "dying": dying,
                                "levels": base64.b64encode(np.stack(levels).astype("<f4").tobytes()).decode()}))


def protuberance(frames):
    """Figure 3C: hours 0 to 192, framed on the sheet and the space above it."""
    from PIL import Image, ImageColor
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.utils.io import load_training_artifact
    from biomarl.utils.trajectory import build_frame_spec
    from biomarl.viz.renderer import RenderConfig, TrajectoryRenderer
    panel = SITE.parent / "paper/main_figures/fig3d_contact_v01_rollout"
    sys.path[:0] = [str(panel), str(GRID.parent / "protuberance_formation/replay_panel"), str(SITE / "tools")]
    import make_panel
    from evaluate import make_trajectory
    from export import heighten
    from protrusion_camera import visible_growth_camera

    pack = json.loads((SITE / "tasks/protuberance_formation.json").read_text())
    selection = json.loads(make_panel.SELECTION.read_text())
    record = json.loads((make_panel.SELECTION.parent / selection["movie"]).with_suffix(".json").read_text())
    saved = load_training_artifact(SITE.parent / selection["artifact"], load_params=True, load_train_state=False,
                                   compatibility_level="replay", allow_framework_mismatch=True)
    cfg, extra = heighten(deepcopy(saved.experiment_config), pack["size"][0]), saved.metadata["extra"]
    env = BioMAREnv(cfg, policy_params=extra["policy"]["params"], resolved_biophysics=extra["biophysics"]["resolved"])
    trajectory = make_trajectory(saved, env, selection["best_rollout_seed"])
    config = RenderConfig()
    for key, value in record["render_config"].items():
        setattr(config, key, type(getattr(config, key))(**value) if isinstance(value, dict) else value)
    config.backend, config.width, config.height = "auto", 480, 1440
    spec, names = build_frame_spec(env, cfg), ("secA", "secD")
    cell = {"A": make_panel.CELL_FILLS["A"], "Base": make_panel.CELL_FILLS["B"]}
    config.fields.channels, config.fields.colors = names, [ImageColor.getrgb(c) for c in (make_panel.SHORT_COLOR, make_panel.LONG_COLOR)]
    config.style.agent_colors = [ImageColor.getrgb(cell[t]) for t in spec.agent_types]
    renderer, camera = visible_growth_camera(spec, config, trajectory.populations)
    renderer.config.fields.alpha, renderer.config.fields.gamma = config.fields.alpha, config.fields.gamma
    cells, levels, fields = trajectory.summary_inputs()
    renderer._prepare_field_scale(fields)
    scale = renderer._field_scale
    scale.hi[0] = scale.lo[0] + (scale.hi[0] - scale.lo[0]) / 3       # the gain of the A ligand in Figure 3C
    renderer._prepare_signal_scales(cells, levels)
    base = pack["types"][1]["placements"][0]["min"][0]
    region = [base - 10.75, 0, base + 0.25, 10]                       # one unit more than the figure, so that no tip is cut
    look = appearance(renderer, config, spec.field_names, spec.agent_types) | {
        "flip": False, "window": [0, 192], "region": region, "follow": {"type": "A", "above": base - 0.75}}
    look = unseen(look, config, spec, fields, TrajectoryRenderer)
    if frames:
        contexts, at = renderer._prepare_frame_contexts(cells), 154
        pixels, _ = renderer.render_centered_frame(cells[at], levels[at], fields[at], t=at, trail_histories=None, frame_context=contexts[at])
        unit = cfg.world.size[1] / config.width
        Image.fromarray(pixels[round(region[0] / unit):round(region[2] / unit)]).convert("RGB").save(frames / "protuberance_formation.png")
        save_frame(frames / "protuberance_formation.json", at, [camera["center_y"], camera["center_x"]], cells[at],
                   [fields[at][f] for f in renderer._field_indices], contexts[at], spec.agent_types, unit)
    return {"task": "protuberance_formation", "label": "Protuberance formation", "family": None} | look


def main():
    from PIL import Image
    from biomarl.viz.renderer import FrameSpec, TrajectoryRenderer

    out, frames = Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else None
    selected, families = movie.tasks()
    family = {code: f["name"] for f in families for code in f["members"]}
    rows, view = [], periodic()
    for code, task in selected.items():
        name = re.sub(r"\W+", "_", task["label"].lower())
        pack = json.loads((SITE / f"tasks/{name}.json").read_text())
        spec, cells, levels, fields = replay(task["rollout"])
        if spec["field_names"] != [f["name"] for f in pack["fields"]] or list(spec["agent_types"]) != [t["name"] for t in pack["types"]]:
            raise ValueError(f"{name}: the rollout of Figure 4A and the exported task differ")
        config = movie.grid.render_config(dict(task["render"], pixels=PIXELS))
        alpha, gamma = config.fields.alpha, config.fields.gamma
        centered = task["render"].get("center_wrapped", False) and task["wrapped"]
        make = view.PeriodicRenderer if centered else TrajectoryRenderer
        renderer = make(FrameSpec(**spec), config)
        renderer.config.fields.alpha, renderer.config.fields.gamma = alpha, gamma
        renderer._prepare_field_scale(fields)
        renderer._prepare_signal_scales(cells, levels)
        look = appearance(renderer, config, spec["field_names"], spec["agent_types"]) | {
            "flip": bool(task["flip"]), "window": [int(v) for v in task["window"]]}
        look = unseen(look, config, FrameSpec(**spec), fields, make)
        rows.append({"task": name, "label": task["label"], "family": PRINTED.get(family[code], family[code])} | look)
        if frames:
            frames.mkdir(parents=True, exist_ok=True)
            contexts, at = renderer._prepare_frame_contexts(cells), task["window"][1]
            births = [i for i in range(task["window"][0], at) if contexts[i].death_burst_batches or any(m.any() for m in contexts[i].birth_alpha_mix.values())]
            at = births[len(births) * 3 // 4] if births else at     # show new and dying cells where the task has them
            draw = renderer.render_centered_frame if centered else renderer.render_frame
            pixels = draw(cells[at], levels[at], fields[at], t=at, trail_histories=None, frame_context=contexts[at])
            image = Image.fromarray(pixels[0] if centered else pixels).convert("RGB")
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM) if task["flip"] else image
            image.save(frames / f"{name}.png")
            center = view.periodic_center(cells[at], spec["world_size"])["center_world_yx"] if centered else [v / 2 for v in spec["world_size"]]
            save_frame(frames / f"{name}.json", at, center, cells[at], [fields[at][f] for f in renderer._field_indices],
                       contexts[at], spec["agent_types"], spec["world_size"][0] / PIXELS)
        print(f"{task['label']}: hours {look['window']}, " + ", ".join(f"{f['name']} {f['range'][1]:.3g}" for f in look["fields"] + look.get("more", [])), flush=True)
    out.write_text(json.dumps({"families": [{"name": PRINTED.get(f["name"], f["name"]), "color": f["color"]} for f in families],
                               "tasks": rows, "others": [protuberance(frames)]}, indent=1) + "\n")


if __name__ == "__main__":
    main()
