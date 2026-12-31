# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render the selected filmstrip frames in the checkpoint's replay environment."""
import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import load_training_artifact
from biomarl.utils.trajectory import build_frame_spec
from biomarl.viz.renderer import RenderConfig


def render(task, selection_path, destination, steps, colors, trial_movie=None, *, tall_world=False):
    tall_world = tall_world or trial_movie is not None
    from protrusion_camera import _fixed_renderer, visible_growth_camera
    sys.path.insert(0, str(selection_path.parents[3] / "replay_panel"))
    from evaluate import make_trajectory, metric_function, summarize_trajectory

    selection = json.loads(selection_path.read_text())
    record = json.loads((selection_path.parent / selection["movie"]).with_suffix(".json").read_text())
    saved = load_training_artifact(selection["artifact"], load_params=True, load_train_state=False,
                                   compatibility_level="replay", allow_framework_mismatch=True)
    cfg = deepcopy(saved.experiment_config)
    if tall_world:
        assert list(cfg.world.size) == [10, 10] and list(cfg.world.grid) == [64, 64]
        cfg.world.size = [30, 10]
        cfg.world.grid = [192, 64]
        for cell_type in cfg.types.values():
            placement = cell_type.initial_placement
            placement.min = [placement.min[0] + 10, placement.min[1]]
            placement.max = [placement.max[0] + 10, placement.max[1]]
    extra = saved.metadata["extra"]
    env = BioMAREnv(cfg, policy_params=extra["policy"]["params"],
                    resolved_biophysics=extra["biophysics"]["resolved"])
    trajectory = make_trajectory(saved, env, selection["best_rollout_seed"])
    scores, _ = summarize_trajectory(trajectory, metric_function(cfg))
    if not tall_world:
        np.testing.assert_allclose(scores.mean(dtype=float), selection["best_rollout_score"], rtol=1e-6)

    config = RenderConfig()
    for key, value in record["render_config"].items():
        if isinstance(value, dict):
            setattr(config, key, type(getattr(config, key))(**value))
        else:
            setattr(config, key, value)
    config.backend = "auto"
    if tall_world:
        # Render all 30 vertical units at the same pixels per unit in x and y.
        config.width, config.height = 480, 1440
        assert all(f.shape[-2:] == tuple(cfg.world.grid) for f in trajectory.fields)
        for name in cfg.types:
            initial = trajectory.populations[0][name]
            np.testing.assert_allclose(initial["pos"][initial["alive"].astype(bool), 0],
                                       cfg.types[name].initial_placement.min[0])
    spec = build_frame_spec(env, cfg)
    config.fields.channels = ("secA", "secD")
    config.fields.colors = [colors[name] for name in config.fields.channels]
    config.style.agent_colors = [colors[name] for name in spec.agent_types]
    if tall_world:
        renderer, _ = visible_growth_camera(spec, config, trajectory.populations)
    else:
        renderer = _fixed_renderer(spec, config, record["camera"]["center_x"])
    renderer.config.fields.alpha = config.fields.alpha
    renderer.config.fields.gamma = config.fields.gamma
    states, biochem, fields = trajectory.summary_inputs()
    renderer._prepare_field_scale(fields)
    # Apply a fixed 3× gain to normalized secA before gamma correction.
    sec_a = config.fields.channels.index("secA")
    scale = renderer._field_scale
    scale.hi[sec_a] = scale.lo[sec_a] + (scale.hi[sec_a] - scale.lo[sec_a]) / 3
    renderer._prepare_signal_scales(states, biochem)
    contexts = renderer._prepare_frame_contexts(states)
    assert not config.layers.trails
    trails = {name: deque(maxlen=config.agents.trail_length) for name in spec.agent_types}
    def frame(step):
        pixels, _ = renderer.render_centered_frame(
            states[step], biochem[step], fields[step], t=step,
            trail_histories=trails, frame_context=contexts[step])
        assert pixels.shape[:2] == (config.height, config.width)
        # Fixed y interval [5, 20] in the taller trial, including the base at 19.75.
        return pixels[config.height // 6:2 * config.height // 3] if tall_world else pixels

    if trial_movie:
        def movie_frames():
            for step in range(len(states)):
                pixels = frame(step)
                if step in steps:
                    # Bottom 10 × 10 world units of the 15 × 10 movie, y = 10–20.
                    Image.fromarray(pixels[-config.width:]).save(destination / f"{step}.png")
                yield pixels
        count = renderer.write_movie_stream(movie_frames(), str(trial_movie), fps=24)
        assert count == 257
        living_y = np.concatenate([state["A"]["pos"][state["A"]["alive"].astype(bool), 0]
                                   for state in states])
        print(f"Trial: {count} frames, living A center y range {living_y.min():.3f}–{living_y.max():.3f}")
    else:
        for step in steps:
            pixels = frame(step)
            if tall_world:
                pixels = pixels[-config.width:]
            Image.fromarray(pixels).save(destination / f"{step}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("steps", type=json.loads)
    parser.add_argument("colors", type=json.loads)
    parser.add_argument("legacy_movie", nargs="?", type=Path)
    parser.add_argument("--tall-world", action="store_true")
    parser.add_argument("--movie", type=Path)
    args = parser.parse_args()
    render(args.task, args.selection, args.destination, args.steps, args.colors,
           args.movie or args.legacy_movie, tall_world=args.tall_world)
