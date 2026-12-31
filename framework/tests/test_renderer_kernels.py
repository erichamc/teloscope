# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compare optimized rasterization with the previous NumPy drawing semantics."""

from collections import deque

import numpy as np
import pytest

import biomarl.viz.renderer as renderer_mod
from biomarl.viz.renderer import FrameSpec, RenderConfig, TrajectoryRenderer, _WGPUCompositor


def _renderer(*, width=23, height=17, dim=2, backend="cpu"):
    spec = FrameSpec(
        world_size=(16.0, 16.0) if dim == 2 else (16.0,), dim=dim,
        field_names=("f0", "f1", "f2"), agent_types=("A",),
        receptor_channels={"A": ("r0", "r1", "r2")},
    )
    return TrajectoryRenderer(spec, RenderConfig(width=width, height=height, backend=backend))


def _reference_fields(renderer, image, fields, *, contours=False):
    """Original output-grid normalization and NumPy blending, without kernels."""
    rgb = np.zeros((*image.shape[:2], 3), np.float32)
    opacity = np.zeros(image.shape[:2], np.float32)
    for selected, field_idx in enumerate(renderer._field_indices):
        channel = renderer._resample_field(fields[field_idx], *image.shape[:2])
        norm = renderer._normalize_field_channel(channel, selected)
        norm = renderer._smooth_field_once(norm)
        color = renderer._field_color(selected, field_idx)
        if contours:
            color = np.clip(color + 25.0, 0, 255)
            alpha = float(np.clip(renderer.config.fields.contour_alpha, 0, 1))
            for level in renderer.config.fields.contour_levels:
                if not 0 < float(level) < 1:
                    continue
                mask = norm >= float(level)
                edges = np.zeros_like(mask)
                edges[1:] |= mask[1:] ^ mask[:-1]
                edges[:, 1:] |= mask[:, 1:] ^ mask[:, :-1]
                old = image[edges, :3].astype(np.float32)
                image[edges, :3] = np.clip((1 - alpha) * old + alpha * color, 0, 255).astype(np.uint8)
                image[edges, 3] = 255
        else:
            alpha = norm * float(np.clip(renderer.config.fields.alpha, 0, 1))
            rgb += alpha[..., None] * color
            opacity = np.maximum(opacity, alpha)
    if not contours:
        mask = opacity > 1e-4
        rgb *= renderer._field_blend_scale()
        old = image[mask, :3].astype(np.float32)
        image[mask, :3] = np.clip((1 - opacity[mask, None]) * old + rgb[mask], 0, 255).astype(np.uint8)
        image[mask, 3] = 255


@pytest.mark.parametrize("shape", [(3, 7, 9), (3, 31, 29), (3, 9)])
@pytest.mark.parametrize("normalization", ["global", "frame", "unprepared"])
@pytest.mark.parametrize("strength", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("contours", [False, True])
def test_field_kernels_match_numpy(shape, normalization, strength, contours):
    rng = np.random.default_rng(173)
    fields = rng.uniform(-1, 4, shape).astype(np.float32)
    fields.flat[:3] = [np.nan, np.inf, -np.inf]
    renderer = _renderer(dim=1 if len(shape) == 2 else 2)
    renderer.config.fields.normalize_mode = "frame" if normalization == "frame" else "global"
    renderer.config.fields.percentile_clip = (7.0, 86.0)
    renderer.config.fields.smooth_strength = strength
    renderer.config.fields.contour_levels = (0.5, 0.25, 0.5, -1.0, 1.0, 0.75)
    renderer._field_indices = (2, 0)
    renderer._selected_field_colors = np.array([[255, 33, 171], [10, 240, 13]], dtype=np.float32)
    if normalization == "global":
        renderer._prepare_field_scale([fields * 2, fields])
    # A non-contiguous world view inside a dashboard canvas, including alpha.
    canvas = rng.integers(0, 256, (17, 32, 4), dtype=np.uint8)
    expected = canvas.copy()
    _reference_fields(renderer, expected[:, :23], fields, contours=contours)
    if contours:
        renderer._draw_field_contours(canvas[:, :23], fields)
    else:
        renderer._draw_fields(canvas[:, :23], fields)
    np.testing.assert_array_equal(canvas, expected)


@pytest.mark.parametrize("normalization", ["global", "frame"])
def test_downsampling_ignores_finite_voxels_that_are_never_sampled(normalization):
    renderer = _renderer(width=2, height=2)
    renderer.config.fields.normalize_mode = normalization
    fields = np.full((3, 4, 4), np.inf, np.float32)
    fields[:, 0, 0] = 1.0  # The output samples indices 1 and 3 on each axis.
    renderer._prepare_field_scale([fields])
    expected = np.full((2, 2, 4), 41, np.uint8)
    actual = expected.copy()
    renderer._draw_fields(actual, fields)
    np.testing.assert_array_equal(actual, expected)


def test_compiled_circles_preserve_rounding_rings_overlap_and_clipping():
    renderer = _renderer()
    rng = np.random.default_rng(18)
    circles = np.column_stack((
        rng.uniform(-5, 25, (100, 2)), rng.uniform(0.05, 14, 100),
        rng.uniform(0, 1.2, 100), rng.random((100, 3)), rng.choice([0.0, 0.2, 0.8], 100),
    )).astype(np.float32)
    circles[:4, :3] = [[4.5, 3.5, 0.5], [5.5, 4.5, 1.5], [6.5, 5.5, 2.5], [7.5, 6.5, 3.5]]
    actual = rng.integers(0, 256, (17, 32, 4), dtype=np.uint8)
    expected = actual.copy()
    for cy, cx, radius, alpha, red, green, blue, inner in circles:
        thickness = max(1, round(float(radius) - float(radius) * float(inner)))
        renderer._draw_circle(
            expected[:, :23], (float(cy), float(cx)), float(radius),
            np.array([red, green, blue], np.float32) * 255,
            float(alpha), outline=bool(inner > 0), border_thickness=thickness,
        )
    renderer._draw_packed_circles(actual[:, :23], circles)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("activation_dim", [2, 3])
def test_batched_receptors_keep_sparse_alive_indices_and_channel_order(activation_dim):
    renderer = _renderer()
    centers = np.array([[4, 5], [11, 14]], np.float32)
    radii = np.array([2, 4], np.float32)
    rec = np.ones((2, 3), np.float32)
    activations = np.arange(12, dtype=np.float32).reshape(4, 3) / 12
    if activation_dim == 3:
        activations = np.stack((activations, activations), axis=-1)
    circles = renderer._collect_receptor_circles("A", centers, radii, rec, activations, np.array([1, 5]))[0]
    assert circles.shape == (6, 8)
    selected = np.linalg.norm(activations[1], axis=-1) if activation_dim == 3 else activations[1]
    np.testing.assert_allclose(circles[:3, 3], 0.2 + 0.72 * np.clip(selected, 0, 1))
    np.testing.assert_array_equal(circles[3:, 3], np.full(3, 0.2, np.float32))
    np.testing.assert_array_equal(circles[:3, 4:7], circles[3:, 4:7])


def test_scene_bins_preserve_order_and_cover_diagnostic_bounds():
    compositor = object.__new__(_WGPUCompositor)
    compositor.tile_size = 16
    circles = np.array([[16, 16, 4, 1, 1, 0, 0, 0]], np.float32)
    vectors = np.array([[0, 0, 32, 32], [16, 16, -12, 8], [16, 16, 0, 0]], np.float32)
    labels = np.array([[15, 15, 8], [15, 15, 99], [-6, -12, 0]], np.float32)
    offsets, indices, nx, ny = compositor._build_scene_bins(35, 33, circles, vectors, labels)
    stride = nx * ny + 1
    boxes = [
        (circles[:, :2] - circles[:, 2:3], circles[:, :2] + circles[:, 2:3]),
        (np.minimum(vectors[:, :2], vectors[:, :2] + vectors[:, 2:]) - 7,
         np.maximum(vectors[:, :2], vectors[:, :2] + vectors[:, 2:]) + 7),
        (labels[:, :2] - 1, labels[:, :2] + [7, 13]),
    ]
    for group, (lower, upper) in enumerate(boxes):
        for y in range(33):
            for x in range(35):
                tile = (y // 16) * nx + x // 16
                base = group * stride + tile
                ids = indices[offsets[base]:offsets[base + 1]]
                assert np.all(np.diff(ids) > 0)
                for primitive in np.flatnonzero(np.all([y + .5, x + .5] >= lower, axis=1) & np.all([y + .5, x + .5] <= upper, axis=1)):
                    assert primitive in ids


def test_readback_frames_own_their_storage_after_slot_reuse():
    class Promise:
        def sync_wait(self):
            pass

    class Buffer:
        def __init__(self):
            self.data = bytearray(range(24))

        def read_mapped(self, offset, size, *, copy):
            assert copy
            return memoryview(bytearray(self.data[offset:offset + size]))

        def unmap(self):
            self.data[:] = bytes([255]) * len(self.data)

    compositor = object.__new__(_WGPUCompositor)
    compositor._readback_buffers = [Buffer()]
    first = compositor._read_pending((0, 3, 2, 24, Promise()))
    second = compositor._read_pending((0, 3, 2, 24, Promise()))
    assert first.shape == (2, 3, 4)
    assert first.flags.c_contiguous and first.flags.writeable
    np.testing.assert_array_equal(first.reshape(-1), np.arange(24, dtype=np.uint8))
    assert np.all(second == 255)


@pytest.mark.parametrize("stream", [False, True])
def test_real_gpu_tiled_diagnostics_match_full_scene_scan(monkeypatch, stream):
    available, reason = renderer_mod._probe_wgpu_available()
    if not available:
        pytest.skip(reason)
    rng = np.random.default_rng(240)
    pop = {"A": {
        "pos": rng.uniform(-4, 20, (65, 2)).astype(np.float32),
        "vel": rng.uniform(-16, 16, (65, 2)).astype(np.float32),
        "alive": np.ones(65, bool),
    }}
    # Include overlapping labels/arrows, degenerate vectors and tile boundaries.
    pop["A"]["pos"][:5] = [[0, 0], [16, 16], [8, 8], [8, 8], [4, 4]]
    pop["A"]["vel"][:3] = 0
    fields = rng.random((3, 7, 9), dtype=np.float32)

    def render():
        renderer = _renderer(width=83, height=67, backend="wgpu")
        renderer.config.layers.labels = True
        renderer.config.layers.velocity_vectors = True
        renderer.config.layers.field_contours = True
        renderer.config.layers.contact_rings = True
        renderer.config.highlight_agent = "A:3"
        if stream:
            return list(renderer.iter_frames_from_trajectory([pop] * 5, [{}] * 5, [fields] * 5))
        return [renderer.render_frame(pop, {}, fields, t=0, trail_histories={"A": deque()})]

    actual = render()
    # Reference uses identical analytic strokes but tests every entry at every
    # pixel, without the optimized tile lists or bounding-box early exits.
    shader = renderer_mod._WGPU_COMPUTE_SHADER
    shader = shader.replace(
        "for (var slot: u32 = vector_start; slot < vector_end; slot = slot + 1u) {\n        let vi = u32(tile_indices[slot]);",
        "for (var vi: u32 = 0u; vi < num_vectors; vi = vi + 1u) {",
    ).replace(
        "for (var slot: u32 = label_start; slot < label_end; slot = slot + 1u) {\n        let li = u32(tile_indices[slot]);",
        "for (var li: u32 = 0u; li < num_labels; li = li + 1u) {",
    ).replace(
        "if (any(p < min(a, b) - vec2<f32>(7.0)) || any(p > max(a, b) + vec2<f32>(7.0))) {\n            continue;\n        }",
        "",
    ).replace(
        "if (py < top_y - 1.0 || py > top_y + 7.0 || px < top_x - 1.0 || px > top_x + 13.0) {\n            continue;\n        }",
        "",
    )
    assert "let vi = u32(tile_indices[slot])" not in shader
    assert "let li = u32(tile_indices[slot])" not in shader
    assert "any(p < min(a, b)" not in shader
    assert "py < top_y - 1.0" not in shader
    monkeypatch.setattr(renderer_mod, "_WGPU_COMPUTE_SHADER", shader)
    expected = render()
    for frame, reference in zip(actual, expected):
        np.testing.assert_array_equal(frame, reference)


def test_rgba_composition_preserves_dashboard_and_contour_order():
    renderer = _renderer()
    renderer.config.layers.field_contours = True
    fields = np.random.default_rng(84).random((3, 7, 9), dtype=np.float32)
    world = np.full((17, 23, 4), 38, np.uint8)
    expected = world.copy()
    renderer._draw_field_contours(expected, fields)
    frame = renderer._compose_frame_from_world_rgba(world, fields=fields, t=0)
    assert frame is world
    np.testing.assert_array_equal(frame, expected)

    renderer.config.layers.dashboard = True
    renderer.config.dashboard.enabled = True
    renderer.config.dashboard.width = 64
    world = np.full((17, 23, 4), 38, np.uint8)
    untouched = world.copy()
    frame = renderer._compose_frame_from_world_rgba(world, fields=fields, t=0, highlight_series={"alive_total": np.array([3.0])})
    assert frame.shape == (17, 87, 4)
    np.testing.assert_array_equal(frame[:, :23], expected)
    np.testing.assert_array_equal(world, untouched)
