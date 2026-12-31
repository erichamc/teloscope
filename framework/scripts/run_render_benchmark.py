#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import collections as c
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from biomarl.viz.renderer import RenderConfig, FrameSpec, TrajectoryRenderer, VALID_BACKENDS, VALID_PRESETS


def _parse_widths(value: str) -> tuple[int, ...]:
    if not value:
        raise ValueError("width list must be non-empty")
    parsed = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        width = int(item)
        if width <= 0:
            raise ValueError("all widths must be positive")
        parsed.append(width)
    if not parsed:
        raise ValueError("width list must contain at least one positive integer")
    return tuple(parsed)


def _make_spec(num_channels: int) -> FrameSpec:
    receptor_names = tuple(f"r{i}" for i in range(num_channels))
    return FrameSpec(
        world_size=(64.0, 64.0),
        dim=2,
        field_names=("f0", "f1"),
        agent_types=("A",),
        receptor_channels={"A": receptor_names},
    )


def _make_states(*, n_agents: int, n_channels: int, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    pop_state = {
        "A": {
            "pos": rng.uniform(0.0, 64.0, size=(n_agents, 2)).astype(np.float32),
            "vel": rng.normal(0.0, 0.25, size=(n_agents, 2)).astype(np.float32),
            "alive": np.ones((n_agents,), dtype=bool),
        }
    }
    biochem_state = {
        "A": {
            "surf": rng.random((n_agents, n_channels)).astype(np.float32),
            "rec": rng.random((n_agents, n_channels)).astype(np.float32),
            "rec_act": rng.random((n_agents, n_channels)).astype(np.float32),
        }
    }
    return pop_state, biochem_state


def _make_fields(width: int) -> np.ndarray:
    x = np.linspace(0, 2 * np.pi, width, dtype=np.float32)
    y = np.linspace(0, 2 * np.pi, width, dtype=np.float32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.stack(
        [
            np.sin(1.3 * xx) + np.cos(0.9 * yy),
            np.cos(0.7 * xx) + np.sin(1.1 * yy),
        ],
        axis=0,
    ).astype(np.float32)


def _bench_one(
    *,
    width: int,
    frames: int,
    backend: str,
    preset: str,
    agents: int,
    channels: int,
    seed: int,
    fps: int,
    codec: str,
    crf: int,
    field_grid: int = 64,
    warmup: int = 5,
    trials: int = 3,
) -> dict:
    spec = _make_spec(channels)
    pop, bio = _make_states(n_agents=agents, n_channels=channels, seed=seed)
    fields = _make_fields(field_grid)
    states = [
        {"A": {**pop["A"], "pos": (pop["A"]["pos"] + i * pop["A"]["vel"] * 0.2) % 64}}
        for i in range(frames)
    ]
    field_states = [fields * np.float32(1 + 0.1 * np.sin(i * 0.07)) for i in range(frames)]
    biochem = [bio] * frames

    cfg = RenderConfig(width=width, height=width, backend=backend, preset=preset)
    renderer = TrajectoryRenderer(spec, cfg)

    def _new_trails() -> dict:
        return {t: c.deque(maxlen=max(1, renderer.config.agents.trail_length)) for t in spec.agent_types}

    renderer._prepare_field_scale(field_states)
    renderer._prepare_signal_scales(states, biochem)
    trails = _new_trails()
    start = time.perf_counter()
    renderer.render_frame(pop, bio, fields, t=0, trail_histories=trails)
    first_frame_ms = (time.perf_counter() - start) * 1000
    for i in range(max(warmup, renderer.config.agents.trail_length)):
        renderer.render_frame(states[i % frames], bio, field_states[i % frames], t=i, trail_histories=trails)

    sync_ms = []
    render_ms = []
    movie_ms = []
    with tempfile.TemporaryDirectory(prefix="biomarl-render-benchmark-") as directory:
        for trial in range(trials):
            start = time.perf_counter()
            for i in range(frames):
                renderer.render_frame(states[i], bio, field_states[i], t=i, trail_histories=trails)
            sync_ms.append(1000 * (time.perf_counter() - start) / frames)

            start = time.perf_counter()
            for _ in renderer.iter_frames_from_trajectory(states, biochem, field_states):
                pass
            render_ms.append(1000 * (time.perf_counter() - start) / frames)

            start = time.perf_counter()
            count = renderer.write_movie_stream(
                renderer.iter_frames_from_trajectory(states, biochem, field_states),
                str(Path(directory) / f"trial-{trial}.mp4"), fps=fps, codec=codec, crf=crf,
            )
            assert count == frames
            movie_ms.append(1000 * (time.perf_counter() - start) / frames)

    return {
        "req": backend,
        "active": renderer.backend_active,
        "width": int(width),
        "preset": preset,
        "agents": agents,
        "channels": channels,
        "field_grid": field_grid,
        "frames": frames,
        "first_frame_ms": round(first_frame_ms, 3),
        "sync_ms": round(statistics.median(sync_ms), 3),
        "render_ms": round(statistics.median(render_ms), 3),
        "render_fps": round(1000 / statistics.median(render_ms), 2),
        "movie_ms": round(statistics.median(movie_ms), 3),
        "movie_fps": round(1000 / statistics.median(movie_ms), 2),
        "trials_ms": {"sync": sync_ms, "render": render_ms, "movie": movie_ms},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark warmed rendering and complete moving-trajectory movie throughput.")
    parser.add_argument("--backend", choices=VALID_BACKENDS, default="wgpu", help="Requested renderer backend.")
    parser.add_argument("--preset", choices=VALID_PRESETS, default="balanced", help="Renderer visual preset.")
    parser.add_argument(
        "--widths",
        type=str,
        default="512,1024,1080",
        help="Comma-separated square output widths to benchmark.",
    )
    parser.add_argument("--frames", type=int, default=180, help="Number of frames per width benchmark.")
    parser.add_argument("--agents", type=int, default=256, help="Synthetic agent count.")
    parser.add_argument("--channels", type=int, default=8, help="Synthetic receptor/surface channel count.")
    parser.add_argument("--field-grid", type=int, default=64, help="Source field grid size, independent of output pixels.")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup frames (also fills the trail history).")
    parser.add_argument("--trials", type=int, default=3, help="Repeated timing trials; report medians and raw timings.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for synthetic state generation.")
    parser.add_argument("--fps", type=int, default=30, help="Encode FPS used for movie writing benchmark.")
    parser.add_argument("--codec", type=str, default="libx264", help="Codec passed to imageio/ffmpeg.")
    parser.add_argument("--crf", type=int, default=22, help="CRF value for encode benchmark.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON benchmark results.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    widths = _parse_widths(args.widths)
    if args.frames <= 0:
        raise ValueError("--frames must be positive")
    if args.agents <= 0:
        raise ValueError("--agents must be positive")
    if args.channels <= 0:
        raise ValueError("--channels must be positive")
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.field_grid <= 0 or args.warmup <= 0 or args.trials <= 0:
        raise ValueError("--field-grid, --warmup and --trials must be positive")

    results = []
    for width in widths:
        result = _bench_one(
            width=width,
            frames=int(args.frames),
            backend=str(args.backend),
            preset=str(args.preset),
            agents=int(args.agents),
            channels=int(args.channels),
            seed=int(args.seed),
            fps=int(args.fps),
            codec=str(args.codec),
            crf=int(args.crf),
            field_grid=int(args.field_grid),
            warmup=int(args.warmup),
            trials=int(args.trials),
        )
        print(result)
        results.append(result)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
