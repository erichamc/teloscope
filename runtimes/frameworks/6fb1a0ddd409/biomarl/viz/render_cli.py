# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Shared CLI helpers for BioMARL rollout rendering scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

from .renderer import (
    LAYER_ORDER,
    VALID_BACKENDS,
    VALID_BACKGROUND_COLORS,
    VALID_PRESETS,
    DashboardConfig,
    FieldLayerConfig,
    RenderConfig,
    RenderLayerToggles,
    TrajectoryRenderer,
)


def add_common_movie_arguments(
    parser: argparse.ArgumentParser,
    *,
    output_help: str,
    steps_default: Optional[int] = None,
    seed_default: Optional[int] = None,
) -> argparse.ArgumentParser:
    """Attach movie-output arguments shared across rollout renderers."""
    parser.add_argument("--steps", type=int, default=steps_default, help="Number of environment steps to animate.")
    parser.add_argument("--fps", type=int, default=24, help="Frames per second in the output movie.")
    parser.add_argument("--pixels", type=int, default=None, help="Output width in pixels.")
    parser.add_argument("--height", type=int, default=None, help="Optional output height in pixels (default=square).")
    parser.add_argument("--output", type=Path, default=None, help=output_help)
    parser.add_argument("--seed", type=int, default=seed_default, help="PRNG seed for rollout.")
    return parser


def add_render_style_arguments(
    parser: argparse.ArgumentParser,
    *,
    default_backend: str = "auto",
    default_preset: str = "balanced",
) -> argparse.ArgumentParser:
    """Attach renderer style and encoding arguments."""
    parser.add_argument("--backend", type=str, choices=VALID_BACKENDS, default=default_backend, help="Rendering backend policy.")
    parser.add_argument("--preset", type=str, choices=VALID_PRESETS, default=default_preset, help="Visual preset.")
    parser.add_argument(
        "--background-color",
        choices=VALID_BACKGROUND_COLORS,
        default="black",
        help="World background color.",
    )

    parser.add_argument("--layers", type=str, default=None, help="Comma-separated exact set of enabled layers.")
    parser.add_argument("--disable-layers", type=str, default=None, help="Comma-separated layers to disable.")

    field_group = parser.add_mutually_exclusive_group()
    field_group.add_argument("--field-channels", type=str, default="all", help="Comma-separated field channels or 'all'.")
    field_group.add_argument(
        "--field-layer",
        "--field-name",
        dest="field_name",
        type=str,
        default=None,
        metavar="NAME",
        help="Render only the named field layer.",
    )
    parser.add_argument("--field-normalize", choices=("global", "frame"), default="global", help="Normalize each field independently: across the trajectory (global) or per frame (frame).")
    parser.add_argument(
        "--field-blend",
        choices=("scaled-additive", "additive"),
        default="scaled-additive",
        help="Scaled-additive uses a fixed selected-palette scale to prevent clipping (default); additive retains the unscaled RGB sum.",
    )
    parser.add_argument("--field-percentile-low", type=float, default=0.0, help="Lower percentile for field normalization.")
    parser.add_argument("--field-percentile-high", type=float, default=100.0, help="Upper percentile for field normalization.")
    parser.add_argument("--field-gamma", type=float, default=0.8, help="Gamma applied after normalization.")
    parser.add_argument(
        "--field-alpha",
        type=float,
        default=0.72,
        help="Scale field RGB contributions and background opacity.",
    )
    parser.add_argument(
        "--field-colors",
        type=str,
        default=None,
        help="Comma-separated RGB hex colors, one per selected field in selection order.",
    )
    parser.add_argument(
        "--field-scale-burn-in",
        type=int,
        default=16,
        help="Number of initial frames to omit when computing global field percentile scales.",
    )
    parser.add_argument("--field-smooth-strength", type=float, default=0.35, help="One-pass field smoothing blend in [0,1].")
    smooth_group = parser.add_mutually_exclusive_group()
    smooth_group.add_argument(
        "--field-smooth-pass",
        dest="field_smooth_pass",
        action="store_true",
        default=True,
        help="Enable one-pass field smoothing (default).",
    )
    smooth_group.add_argument(
        "--no-field-smooth-pass",
        dest="field_smooth_pass",
        action="store_false",
        help="Disable field smoothing.",
    )

    parser.add_argument("--trail-length", type=int, default=None, help="Trail length in frames.")
    parser.add_argument("--annotation-scale", type=float, default=None, help="Scale factor for ligand/receptor annotation size and spacing.")
    parser.add_argument("--body-radius-scale", type=float, default=None, help="Scale multiplier for visual body marker radius.")
    parser.add_argument(
        "--body-alpha",
        type=float,
        default=None,
        help="Agent body fill opacity in [0,1] (default: preset value).",
    )
    parser.add_argument(
        "--highlight-mutants",
        action="store_true",
        help="Tint cells with any active mutation red.",
    )
    parser.add_argument(
        "--cell-type-colors",
        "--agent-colors",
        dest="cell_type_colors",
        type=str,
        default=None,
        help="Comma-separated RGB hex colors for cell types in order, e.g. 91d3f0,c35ea4.",
    )
    parser.add_argument(
        "--contact-ring-thickness",
        "--body-ring-thickness",
        dest="contact_ring_thickness",
        type=float,
        default=None,
        help="Ring thickness in pixels for the contact-radius overlay.",
    )
    parser.add_argument("--velocity-vectors", action="store_true", help="Enable velocity vector layer.")
    parser.add_argument("--labels", action="store_true", help="Enable per-agent ID labels.")
    parser.add_argument("--highlight-agent", type=str, default=None, help="Highlight agent, e.g. 'cell:3'.")

    parser.add_argument("--dashboard", action="store_true", help="Enable dashboard panel.")
    parser.add_argument("--dashboard-width", type=int, default=360, help="Dashboard width in pixels.")
    parser.add_argument("--dashboard-rows", type=int, default=5, help="Maximum dashboard rows.")
    parser.add_argument("--dashboard-metrics", type=str, default=None, help="Comma-separated dashboard metrics.")

    stream_group = parser.add_mutually_exclusive_group()
    stream_group.add_argument("--stream", dest="stream", action="store_true", default=True, help="Stream encode frames to ffmpeg (default).")
    stream_group.add_argument("--no-stream", dest="stream", action="store_false", help="Disable streaming; materialize all frames before encode.")
    parser.add_argument("--codec", type=str, default="libx264", help="ffmpeg codec name.")
    parser.add_argument("--crf", type=int, default=20, help="ffmpeg CRF quality parameter.")
    parser.add_argument("--bitrate", type=str, default=None, help="Optional ffmpeg bitrate (e.g. 8M).")

    parser.add_argument(
        "--scientific",
        action="store_true",
        help="Prioritize quantitative faithfulness: disable trails/contours and force full-range field normalization.",
    )
    return parser


def _split_csv(value: Optional[str]) -> Tuple[str, ...]:
    if not value:
        return tuple()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _validate_layer_names(layers: Iterable[str]) -> None:
    valid = set(LAYER_ORDER)
    invalid = [name for name in layers if name not in valid]
    if invalid:
        raise ValueError(f"Unknown layer(s): {', '.join(invalid)}. Valid layers: {', '.join(LAYER_ORDER)}")


def _parse_hex_color(value: str) -> Tuple[int, int, int]:
    token = value.strip()
    if token.startswith("#"):
        token = token[1:]
    if len(token) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in token):
        raise ValueError(f"Invalid hex color '{value}'. Expected six hex digits, e.g. 91d3f0.")
    return tuple(int(token[idx : idx + 2], 16) for idx in (0, 2, 4))


def _parse_hex_color_csv(value: Optional[str]) -> Optional[Tuple[Tuple[int, int, int], ...]]:
    colors = _split_csv(value)
    if not colors:
        return None
    return tuple(_parse_hex_color(color) for color in colors)


def build_layers(args: argparse.Namespace) -> RenderLayerToggles:
    """Build render layer toggles from parsed CLI arguments."""
    layer_cfg = RenderLayerToggles()

    enabled = _split_csv(args.layers)
    disabled = _split_csv(args.disable_layers)
    _validate_layer_names(enabled)
    _validate_layer_names(disabled)

    if enabled:
        for layer in LAYER_ORDER:
            layer_cfg.set_enabled(layer, False)
        for layer in enabled:
            layer_cfg.set_enabled(layer, True)

    for layer in disabled:
        layer_cfg.set_enabled(layer, False)

    if args.dashboard:
        layer_cfg.dashboard = True

    if args.velocity_vectors:
        layer_cfg.velocity_vectors = True

    if args.labels:
        layer_cfg.labels = True

    if args.scientific:
        layer_cfg.trails = False
        layer_cfg.field_contours = False
        layer_cfg.contact_rings = True

    return layer_cfg


def build_render_config(args: argparse.Namespace, *, width: int, height: Optional[int] = None) -> RenderConfig:
    """Build a renderer configuration from shared CLI arguments."""
    layers = build_layers(args)

    channels = None
    field_name = getattr(args, "field_name", None)
    field_channels = getattr(args, "field_channels", None)
    if field_name is not None:
        field_name = str(field_name).strip()
        if not field_name:
            raise ValueError("field name must be non-empty")
        if field_channels and str(field_channels).lower().strip() != "all":
            raise ValueError("field name cannot be combined with field channels")
    elif field_channels and str(field_channels).lower().strip() != "all":
        channels = _split_csv(field_channels)

    low = float(args.field_percentile_low)
    high = float(args.field_percentile_high)
    if not (0.0 <= low < high <= 100.0):
        raise ValueError("field percentiles must satisfy 0 <= low < high <= 100")
    field_scale_burn_in = int(getattr(args, "field_scale_burn_in", 16))
    if field_scale_burn_in < 0:
        raise ValueError("field scale burn-in must be >= 0")
    if not (0.0 <= float(args.field_smooth_strength) <= 1.0):
        raise ValueError("field smooth strength must be in [0, 1]")

    gamma = float(args.field_gamma)
    smooth_pass = bool(args.field_smooth_pass)
    smooth_strength = float(args.field_smooth_strength)
    if args.scientific:
        gamma = 1.0
        low = 0.0
        high = 100.0
        smooth_pass = False

    dashboard = DashboardConfig(
        enabled=bool(args.dashboard),
        width=int(args.dashboard_width),
        metrics=_split_csv(args.dashboard_metrics) if args.dashboard_metrics else ("alive_total", "field_total"),
        max_rows=int(args.dashboard_rows),
    )

    fields = FieldLayerConfig(
        alpha=float(args.field_alpha),
        gamma=gamma,
        percentile_clip=(low, high),
        normalize_mode=str(args.field_normalize),
        blend_mode=str(getattr(args, "field_blend", "scaled-additive")),
        scale_burn_in=field_scale_burn_in,
        field_name=field_name,
        channels=tuple(channels) if channels else None,
        colors=_parse_hex_color_csv(getattr(args, "field_colors", None)),
        smooth_pass=smooth_pass,
        smooth_strength=smooth_strength,
    )

    config = RenderConfig(
        width=int(width),
        height=int(height) if height is not None else None,
        backend=str(args.backend),
        preset=str(args.preset),
        background_color=str(getattr(args, "background_color", "black")),
        layers=layers,
        fields=fields,
        dashboard=dashboard,
        highlight_agent=args.highlight_agent,
    )

    if args.trail_length is not None:
        config.agents.trail_length = int(args.trail_length)
    if args.annotation_scale is not None:
        config.agents.annotation_scale = float(args.annotation_scale)
    if args.body_radius_scale is not None:
        config.agents.body_radius_scale = float(args.body_radius_scale)
    body_alpha = getattr(args, "body_alpha", None)
    if body_alpha is not None:
        body_alpha = float(body_alpha)
        if not (0.0 <= body_alpha <= 1.0):
            raise ValueError("body alpha must be in [0, 1]")
        config.agents.body_alpha_override = body_alpha
    config.agents.highlight_mutants = bool(getattr(args, "highlight_mutants", False))
    custom_agent_colors = _parse_hex_color_csv(getattr(args, "cell_type_colors", None))
    if custom_agent_colors is not None:
        config.style.agent_colors = custom_agent_colors
    if args.contact_ring_thickness is not None:
        config.agents.body_ring_thickness = float(args.contact_ring_thickness)

    return config


def write_trajectory_movie(
    renderer: TrajectoryRenderer,
    populations: Sequence[object],
    biochem: Sequence[object],
    fields: Sequence[object],
    *,
    output_path: Path,
    fps: int,
    stream: bool,
    codec: str,
    crf: int,
    bitrate: Optional[str],
) -> int:
    """Encode a rendered trajectory movie using the requested renderer settings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if stream:
        frame_iter = renderer.iter_frames_from_trajectory(populations, biochem, fields)
        return renderer.write_movie_stream(
            frame_iter,
            str(output_path),
            fps=int(fps),
            codec=codec,
            crf=int(crf),
            bitrate=bitrate,
        )

    frames = renderer.frames_from_trajectory(populations, biochem, fields)
    return renderer.write_movie(
        frames,
        str(output_path),
        fps=int(fps),
        codec=codec,
        crf=int(crf),
        bitrate=bitrate,
    )


__all__ = [
    "add_common_movie_arguments",
    "add_render_style_arguments",
    "build_layers",
    "build_render_config",
    "write_trajectory_movie",
]
