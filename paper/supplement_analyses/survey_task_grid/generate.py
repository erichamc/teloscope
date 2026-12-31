#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render the survey figures from the pinned policies and measured rollout identities."""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rollout_store as store  # noqa: E402

CATALOG = HERE.parents[2]
ROOT = store.FRAMEWORK
sys.path.insert(0, str(ROOT))


def task_label(key):
    sys.path.insert(0, str(HERE.parent / "survey_mechanisms"))
    try:
        from atlas import ENDPOINTS
    finally:
        sys.path.pop(0)
    return ENDPOINTS[key][0]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()[:24]


def merge(base, update):
    result = dict(base)
    for key, value in update.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def pinned_runs(manifest):
    """Retain an existing figure's artifacts when editing its appearance."""
    selection = manifest["selection"]
    return [dict(selection["conditions"], survey=item["survey"],
                 seed=item["training_seed"], status="completed",
                 remote_artifact_dir=item["remote_artifact"],
                 local_artifact_dir=item["local_artifact"],
                 training_global_reward=item["metric"],
                 attempts=[item["attempt"]], preferred_attempt=0,
                 **{key: item[key] for key in ("canonical_reference", "registry_provenance") if key in item})
            for item in selection["selected"]]


def artifact_identity(path):
    saved = store.saved_files(path)
    if saved is not None:           # a public run: identify it by its files as training saved them
        return saved
    metadata = read_json(path / "metadata.json")
    files = [path / "metadata.json"]
    for key in ("configs", "params"):
        directory = (path / metadata["paths"][key]).resolve()
        if path not in directory.parents:
            raise ValueError(f"Artifact {key} path escapes artifact directory")
        files.extend(sorted(p for p in directory.rglob("*") if p.is_file()))
    return {str(p.relative_to(path)): sha256(p) for p in files}


def cache_valid(path, key, file_hash_key):
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        return False
    try:
        record = read_json(sidecar)
        own = store.rollout_sha256(path) if file_hash_key == "npz_sha256" else sha256(path)
        return record.get("cache_key") == key and record.get(file_hash_key) == own
    except (ValueError, OSError):
        return False


def ensure_rollout(row, artifact, settings, cache, mode):
    training = read_json(artifact / "configs/training.json")
    steps = settings.get("steps") or training["horizon"]
    identity = {"files": artifact_identity(artifact),
                "steps": steps, "seed": settings["seed"], "worker": store.replay_worker_sha256()}
    key = store.rollout_key(identity)
    path = cache / "rollouts" / f"{row['survey']}_{key}.npz"
    if mode != "replay" and cache_valid(path, key, "npz_sha256"):
        return path
    if store.replayable(path):
        # The public repository: replay the shipped weights and check the arrays against the paper's rollout.
        path.unlink(missing_ok=True)
        return store.rollout(path)
    raise FileNotFoundError(f"Unknown published rollout {path}")


def frame_index(settings, frame_count):
    if settings.get("frame") is not None:
        frame = int(settings["frame"])
        if frame < 0:
            frame += frame_count
    else:
        fraction = settings.get("fraction", 0.8)
        if not 0 <= fraction <= 1:
            raise ValueError("Frame fraction must lie in [0, 1]")
        frame = round(fraction * (frame_count - 1))
    if not 0 <= frame < frame_count:
        raise ValueError(f"Frame {frame} outside 0..{frame_count - 1}")
    return frame


def render_config(settings):
    from biomarl.viz.render_cli import add_render_style_arguments, build_render_config
    parser = argparse.ArgumentParser()
    add_render_style_arguments(parser)
    args = parser.parse_args(settings["args"] + settings.get("extra_args", []))
    config = build_render_config(args, width=settings["pixels"], height=settings["pixels"])
    config.backend = "auto"
    return config


def ensure_frame(row, rollout, settings, cache, mode, *, artifact=None):
    import numpy as np
    from PIL import Image
    from biomarl.viz.renderer import FrameSpec, TrajectoryRenderer
    details = read_json(rollout.with_suffix(".json"))
    index = frame_index(settings, details["frame_count"])
    config = render_config(settings)
    identity = {"rollout": details["npz_sha256"], "frame": index, "config": asdict(config),
                "renderer": sha256(ROOT / "biomarl/viz/renderer.py"),
                "raster": sha256(ROOT / "biomarl/viz/_raster.py"), "version": 2}
    centered = False
    if settings.get("center_wrapped", False):
        artifact = store.run_folder(artifact or details["runtime"]["artifact_dir"])
        boundary = read_json(artifact / "configs/experiment.json")["world"]["boundary"]
        centered = boundary == "wrap"
        if centered:
            identity["periodic_view"] = {"boundary": boundary,
                "source_sha256": sha256(HERE / "periodic_view.py")}
    key = digest(identity)
    path = cache / "frames" / f"{row['survey']}_{key}.png"
    if mode not in ("render", "replay") and cache_valid(path, key, "png_sha256"):
        return path
    if mode == "reuse":
        raise FileNotFoundError(f"No matching rendered frame for {task_label(row['survey'])}; use --mode auto or render")
    path.parent.mkdir(parents=True, exist_ok=True)
    with np.load(rollout, allow_pickle=False) as arrays:
        sequences = {"populations": [{} for _ in range(details["frame_count"])],
                     "biochem": [{} for _ in range(details["frame_count"])]}
        for name in arrays.files:
            if name == "fields":
                continue
            group, cell_type, variable = name.split("/")
            for i, value in enumerate(arrays[name]):
                sequences[group][i].setdefault(cell_type, {})[variable] = value
        fields = list(arrays["fields"]) if "fields" in arrays else [None] * details["frame_count"]
    pops, bio = sequences["populations"], sequences["biochem"]
    field_alpha, field_gamma = config.fields.alpha, config.fields.gamma
    renderer_type = TrajectoryRenderer
    if centered:
        module_spec = importlib.util.spec_from_file_location("survey_periodic_view", HERE / "periodic_view.py")
        periodic = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(periodic)
        renderer_type = periodic.PeriodicRenderer
    renderer = renderer_type(FrameSpec(**details["spec"]), config)
    # Renderer presets currently overwrite these explicit CLI values. Honor
    # the figure's requested settings after applying the rest of the preset.
    renderer.config.fields.alpha = field_alpha
    renderer.config.fields.gamma = field_gamma
    # Preserve the movie renderer's whole-trajectory normalization, event
    # contexts and preceding trails while rasterizing only the requested frame.
    renderer._prepare_field_scale(fields)
    renderer._prepare_signal_scales(pops, bio)
    contexts = renderer._prepare_frame_contexts(pops)
    trails = {name: deque(maxlen=max(1, renderer.config.agents.trail_length)) for name in renderer.spec.agent_types}
    for previous in pops[max(0, index - renderer.config.agents.trail_length):index]:
        renderer._update_trail_histories(previous, trails)
    view = None
    if centered:
        pixels, view = renderer.render_centered_frame(pops[index], bio[index], fields[index], t=index,
                                                      trail_histories=trails, frame_context=contexts[index])
    else:
        pixels = renderer.render_frame(pops[index], bio[index], fields[index], t=index,
                                       trail_histories=trails, frame_context=contexts[index])
    temporary = path.with_suffix(".tmp.png")
    Image.fromarray(pixels).save(temporary)
    temporary.replace(path)
    write_json(path.with_suffix(".json"), {"cache_key": key, "identity": identity,
               "png_sha256": sha256(path), "frame": index, "rollout": str(rollout),
               "backend": renderer.backend_active, **({"periodic_view": view} if view else {})})
    print(f"{task_label(row['survey'])}: rendered frame {index}", flush=True)
    return path
