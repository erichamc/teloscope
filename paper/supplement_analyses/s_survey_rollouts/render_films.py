# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render three native survey rollouts using the exact Figure 4A camera and color scales."""
import argparse
from collections import deque
from dataclasses import asdict
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_films import GRID, HERE, SEEDS, get_rollout, grid, selected_panels
from biomarl.viz.renderer import FrameSpec, TrajectoryRenderer

FRAMES = HERE / "film_frames"


@cache
def renderer_hashes():
    return {p.name: grid.sha256(p) for p in (
        Path(__file__), GRID / "generate.py", GRID / "periodic_view.py",
        grid.ROOT / "biomarl/viz/renderer.py", grid.ROOT / "biomarl/viz/_raster.py",
    )}


@cache
def periodic_renderer():
    spec = spec_from_file_location("survey_film_periodic", GRID / "periodic_view.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PeriodicRenderer


def read_arrays(path, nframes):
    # Recover full histories so birth, death, and preceding trails have the same
    # temporal context as a frame rendered directly from the Figure 4A movie.
    seq = {group: [{} for _ in range(nframes)] for group in ("populations", "biochem")}
    with np.load(path, allow_pickle=False) as arrays:
        fields = arrays["fields"] if "fields" in arrays else [None] * nframes
        if len(fields) != nframes:
            raise ValueError(f"Field history length differs from provenance for {path}")
        for name in arrays.files:
            if name == "fields":
                continue
            group, cell, var = name.split("/")
            for state, array in zip(seq[group], arrays[name], strict=True):
                state.setdefault(cell, {})[var] = array
    return seq["populations"], seq["biochem"], fields


def reference_rollout(panel, progression):
    record = panel["rollout_provenance"]
    seed = progression.get("rollout_seed", record["seed"])
    identity = dict(record["identity"], seed=seed)
    identity.pop("artifact", None)
    key = grid.store.rollout_key(identity)
    root = Path(panel.get("rollout_cache", GRID / "cache/rollouts"))
    path = root / f"{panel['survey']}_{key}.npz"
    entry = grid.store.index()[path.name]
    path = grid.store.rollout(GRID.parents[1] / entry["cache"] / path.name)
    if not grid.cache_valid(path, key, "npz_sha256"):
        raise ValueError(f"Missing or changed Figure 4A scale reference: {path}")
    ref = grid.read_json(path.with_suffix(".json"))
    if ref["identity"] != identity or ref["steps"] != record["steps"] or ref["seed"] != seed:
        raise ValueError(f"Invalid Figure 4A scale reference: {path}")
    return path, ref


def render_row(renderer, centered, arrays, steps, panel, seed, directory):
    populations, biochem, fields = arrays
    contexts = renderer._prepare_frame_contexts(populations)
    row = []
    for step in steps:
        trail_length = renderer.config.agents.trail_length
        trails = {t: deque(maxlen=max(1, trail_length)) for t in renderer.spec.agent_types}
        for previous in populations[max(0, step - trail_length):step]:
            renderer._update_trail_histories(previous, trails)
        args = (populations[step], biochem[step], fields[step])
        kwargs = dict(t=step, trail_histories=trails, frame_context=contexts[step])
        view = None
        if centered:
            pixels, view = renderer.render_centered_frame(*args, **kwargs)
        else:
            pixels = renderer.render_frame(*args, **kwargs)
        tile = Image.fromarray(pixels).convert("RGB")
        crop = tuple(round(v * s) for v, s in zip(panel["crop"], tile.size * 2, strict=True))
        tile = tile.crop(crop)
        if panel["flip_vertical"]:
            tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        path = directory / f"seed-{seed}-step-{step:03}.png"
        tmp = path.with_suffix(".tmp.png")
        tile.save(tmp)
        tmp.replace(path)
        row.append(dict(file=path.name, sha256=grid.sha256(path), step=step, camera=view))
    return row


def provenance(path, record):
    return dict(archive=path.name, seed=record["seed"], sha256=record["npz_sha256"],
                cache_key=record["cache_key"], frame_count=record["frame_count"])


def build(panel):
    task = panel["survey"]
    settings = grid.read_json(GRID / "survey_task_grid_centered.json")["settings"]
    progression = grid.read_json(GRID / "progression_frames.json")[task]
    style = grid.merge(settings["render"], settings["tasks"][task].get("render", {}))
    style["extra_args"] = style.get("extra_args", []) + progression.get("extra_render_args", [])
    config = grid.render_config(style)
    artifact = Path(panel["selection"]["local_artifact"])
    experiment = grid.read_json(grid.store.run_folder(artifact) / "configs/experiment.json")
    ref_path, ref = reference_rollout(panel, progression)
    if experiment["time"]["step_unit"] != "hour" or ref["reset_frame"] != 0:
        raise ValueError(f"Unsupported time base for {grid.task_label(task)}")
    steps = [round(i * ref["steps"] / 8) for i in range(9)]
    if len(set(steps)) != 9:
        raise ValueError(f"{grid.task_label(task)} has fewer than nine distinct frames")
    hours = [i * experiment["time"]["step_duration"] for i in steps]
    rollouts = [get_rollout(panel, seed) for seed in SEEDS]
    centered = bool(style.get("center_wrapped") and experiment["world"]["boundary"] == "wrap")
    sources = [provenance(p, r) for p, r in rollouts]
    meta = dict(task=task, label=progression.get("label", panel["label"]), seeds=list(SEEDS),
                steps=steps, hours=hours, horizon=ref["steps"], checkpoint=artifact.name,
                checkpoint_files=ref["identity"]["files"], training_seed=panel["selection"]["training_seed"],
                reference=provenance(ref_path, ref), rollouts=sources, config=asdict(config),
                centered=centered, crop=panel["crop"], flip_vertical=panel["flip_vertical"],
                renderer_sha256=renderer_hashes())
    # JSON round trip makes tuples in the native RenderConfig comparable on reload.
    key = grid.digest(meta)
    directory = FRAMES / task
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        old = grid.read_json(manifest_path)
        if old["cache_key"] == key and valid_tiles(directory, old):
            return
    directory.mkdir(exist_ok=True, parents=True)
    alpha, gamma = config.fields.alpha, config.fields.gamma
    renderer_cls = periodic_renderer() if centered else TrajectoryRenderer
    renderer = renderer_cls(FrameSpec(**ref["spec"]), config)
    renderer.config.fields.alpha, renderer.config.fields.gamma = alpha, gamma
    # Reuse Figure 4A's *entire selected rollout* as the reference for all rows.
    # This also preserves its special reference worlds for 020, 110 and 123.
    reference = read_arrays(ref_path, ref["frame_count"])
    renderer._prepare_field_scale(reference[2])
    renderer._prepare_signal_scales(reference[0], reference[1])
    field_scale = renderer._field_scale
    if field_scale is None and renderer._field_indices:
        raise ValueError(f"{grid.task_label(task)} requires a fixed field scale")
    scales = {} if field_scale is None else {
        ref["spec"]["field_names"][j]: [float(lo), float(hi)]
        for j, lo, hi in zip(renderer._field_indices, field_scale.lo, field_scale.hi, strict=True)
    }
    rows = []
    for seed, (path, record) in zip(SEEDS, rollouts, strict=True):
        if (record["spec"] != ref["spec"] or record["frame_count"] != ref["frame_count"]
                or record["seed"] != seed or record["steps"] != ref["steps"]):
            raise ValueError(f"World {seed} differs in time base or scene spec for {grid.task_label(task)}")
        arrays = reference if record["npz_sha256"] == ref["npz_sha256"] else read_arrays(path, record["frame_count"])
        rows.append(render_row(renderer, centered, arrays, steps, panel, seed, directory))
        del arrays
    grid.write_json(manifest_path, dict(meta, cache_key=key, backend=renderer.backend_active,
        field_scales=scales, scale_method="Figure 4A selected rollout, full episode; min of per-frame lower "
        "percentiles and max of upper percentiles after the configured burn-in, shared by all three seeds.",
        frames=rows))
    print(f"Rendered {grid.task_label(task)}: {len(rows)} worlds × {len(steps)} frames", flush=True)


def valid_tiles(directory, manifest):
    return (manifest["seeds"] == list(SEEDS) and len(manifest["steps"]) == 9
            and len(manifest["frames"]) == len(SEEDS) and all(
                [f["step"] for f in row] == manifest["steps"] and all(
                    (directory / f["file"]).is_file() and grid.sha256(directory / f["file"]) == f["sha256"]
                    for f in row) for row in manifest["frames"]))


def load_film(task):
    """Load three verified rows of nine PNG paths plus the time coordinates and render record."""
    directory = FRAMES / task
    meta = grid.read_json(directory / "manifest.json")
    if meta["task"] != task or not valid_tiles(directory, meta):
        raise ValueError(f"Invalid {grid.task_label(task)} filmstrips; rebuild with render_films.py")
    return [[directory / f["file"] for f in row] for row in meta["frames"]], meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", help="Task directory names (default: all)")
    args = parser.parse_args()
    selected = selected_panels()
    from atlas import task_slug
    panels = {task_slug(p["survey"]): p for p in selected}
    if bad := set(args.tasks) - panels.keys():
        parser.error(f"Unknown tasks: {sorted(bad)}")
    for task in args.tasks or panels:
        build(panels[task])


if __name__ == "__main__":
    main()
