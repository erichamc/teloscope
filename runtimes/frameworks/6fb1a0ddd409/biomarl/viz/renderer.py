# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Trajectory rendering helpers with explicit layers and style presets.

This module exposes a config-first renderer API used by `biomarl-animate`
and `biomarl.utils.trajectory.render_movie`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np


DEFAULT_FIELD_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (237, 98, 82),
    (94, 155, 255),
    (86, 214, 144),
    (255, 191, 81),
    (177, 133, 255),
    (64, 214, 216),
)

DEFAULT_AGENT_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (255, 160, 122),
    (118, 188, 255),
    (132, 230, 171),
    (255, 206, 125),
    (201, 165, 255),
    (120, 226, 224),
    (243, 247, 110),
    (190, 202, 215),
)

NUCLEUS_RADIUS_FRAC = 0.52
NUCLEUS_COLOR_SCALE = 0.50
NUCLEUS_ALPHA_FRAC = 0.28
BIRTH_ALPHA_MIXES: Tuple[float, ...] = (1.00, 2.0 / 3.0, 1.0 / 3.0, 0.00)
DEATH_BURST_RADIUS_SCALES: Tuple[float, ...] = (1.10, 1.20)
DEATH_BURST_ALPHAS: Tuple[float, ...] = (0.50, 0.22)
MUTANT_TINT_COLOR: Tuple[int, int, int] = (255, 32, 32)
MUTANT_TINT_STRENGTH = 0.65

LAYER_ORDER: Tuple[str, ...] = (
    "background",
    "fields",
    "field_contours",
    "trails",
    "agent_bodies",
    "contact_rings",
    "ligands",
    "receptors",
    "velocity_vectors",
    "labels",
    "highlight",
    "dashboard",
)

VALID_BACKENDS: Tuple[str, ...] = ("auto", "cpu", "wgpu")
VALID_PRESETS: Tuple[str, ...] = ("balanced", "cinematic", "diagnostic")
VALID_BACKGROUND_COLORS: Tuple[str, ...] = ("black", "white")

_DIGIT_SEGMENTS: Dict[int, Tuple[int, int, int, int, int, int, int]] = {
    0: (1, 1, 1, 0, 1, 1, 1),
    1: (0, 0, 1, 0, 0, 1, 0),
    2: (1, 0, 1, 1, 1, 0, 1),
    3: (1, 0, 1, 1, 0, 1, 1),
    4: (0, 1, 1, 1, 0, 1, 0),
    5: (1, 1, 0, 1, 0, 1, 1),
    6: (1, 1, 0, 1, 1, 1, 1),
    7: (1, 0, 1, 0, 0, 1, 0),
    8: (1, 1, 1, 1, 1, 1, 1),
    9: (1, 1, 1, 1, 0, 1, 1),
}

_WGPU_COMPUTE_SHADER = """
@group(0) @binding(0) var<storage, read> params: array<f32>;
@group(0) @binding(1) var<storage, read> field_values: array<f32>;
@group(0) @binding(2) var<storage, read> field_colors: array<f32>;
@group(0) @binding(3) var<storage, read> circles: array<f32>;
@group(0) @binding(4) var<storage, read> tile_offsets: array<i32>;
@group(0) @binding(5) var<storage, read> tile_indices: array<i32>;
@group(0) @binding(6) var<storage, read> field_los: array<f32>;
@group(0) @binding(7) var<storage, read> field_his: array<f32>;
@group(0) @binding(8) var<storage, read> field_gammas: array<f32>;
@group(0) @binding(9) var<storage, read> vectors: array<f32>;
@group(0) @binding(10) var<storage, read> labels: array<f32>;
@group(0) @binding(11) var<storage, read> highlights: array<f32>;
@group(0) @binding(12) var<storage, read_write> out_pixels: array<u32>;

fn blend(base: vec3<f32>, top: vec3<f32>, alpha: f32) -> vec3<f32> {
    return base * (1.0 - alpha) + top * alpha;
}

fn point_segment_distance(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let denom = max(dot(ab, ab), 1e-6);
    let t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
    let q = a + t * ab;
    return length(p - q);
}

fn pack_rgba8(color: vec3<f32>) -> u32 {
    let r = u32(clamp(color.x, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(color.y, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(color.z, 0.0, 1.0) * 255.0 + 0.5);
    return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

fn digit_segment_enabled(digit: u32, seg: u32) -> bool {
    switch digit {
        case 0u: { return seg == 0u || seg == 1u || seg == 2u || seg == 4u || seg == 5u || seg == 6u; }
        case 1u: { return seg == 2u || seg == 5u; }
        case 2u: { return seg == 0u || seg == 2u || seg == 3u || seg == 4u || seg == 6u; }
        case 3u: { return seg == 0u || seg == 2u || seg == 3u || seg == 5u || seg == 6u; }
        case 4u: { return seg == 1u || seg == 2u || seg == 3u || seg == 5u; }
        case 5u: { return seg == 0u || seg == 1u || seg == 3u || seg == 5u || seg == 6u; }
        case 6u: { return seg == 0u || seg == 1u || seg == 3u || seg == 4u || seg == 5u || seg == 6u; }
        case 7u: { return seg == 0u || seg == 2u || seg == 5u; }
        case 8u: { return true; }
        case 9u: { return seg == 0u || seg == 1u || seg == 2u || seg == 3u || seg == 5u || seg == 6u; }
        default: { return seg == 0u || seg == 1u || seg == 2u || seg == 4u || seg == 5u || seg == 6u; }
    }
}

fn digit_segment_endpoints(top_left: vec2<f32>, seg: u32) -> vec4<f32> {
    let y = top_left.x;
    let x = top_left.y;
    switch seg {
        case 0u: { return vec4<f32>(y, x, y, x + 4.0); }
        case 1u: { return vec4<f32>(y, x, y + 3.0, x); }
        case 2u: { return vec4<f32>(y, x + 4.0, y + 3.0, x + 4.0); }
        case 3u: { return vec4<f32>(y + 3.0, x, y + 3.0, x + 4.0); }
        case 4u: { return vec4<f32>(y + 3.0, x, y + 6.0, x); }
        case 5u: { return vec4<f32>(y + 3.0, x + 4.0, y + 6.0, x + 4.0); }
        default: { return vec4<f32>(y + 6.0, x, y + 6.0, x + 4.0); }
    }
}

fn sample_field_raw(fi: u32, sx: u32, sy: u32, field_src_w: u32, wh: u32) -> f32 {
    let idx = fi * wh + sy * field_src_w + sx;
    return field_values[idx];
}

fn sample_field_norm(fi: u32, fx: f32, fy: f32, field_src_w: u32, field_src_h: u32, wh: u32) -> f32 {
    let x = clamp(fx, 0.0, f32(max(field_src_w, 1u) - 1u));
    let y = clamp(fy, 0.0, f32(max(field_src_h, 1u) - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, max(field_src_w, 1u) - 1u);
    let y1 = min(y0 + 1u, max(field_src_h, 1u) - 1u);
    let tx = clamp(x - f32(x0), 0.0, 1.0);
    let ty = clamp(y - f32(y0), 0.0, 1.0);

    let raw00 = sample_field_raw(fi, x0, y0, field_src_w, wh);
    let raw10 = sample_field_raw(fi, x1, y0, field_src_w, wh);
    let raw01 = sample_field_raw(fi, x0, y1, field_src_w, wh);
    let raw11 = sample_field_raw(fi, x1, y1, field_src_w, wh);
    let raw0 = mix(raw00, raw10, tx);
    let raw1 = mix(raw01, raw11, tx);
    let raw = mix(raw0, raw1, ty);

    let lo = field_los[fi];
    let hi = field_his[fi];
    let gamma = max(0.0001, field_gammas[fi]);
    var v = clamp((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
    if (gamma > 1.0001 || gamma < 0.9999) {
        v = pow(v, gamma);
    }
    return v;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u32(params[0]);
    let height = u32(params[1]);
    let num_fields = u32(params[2]);
    let num_circles = u32(params[3]);
    let field_alpha = params[4];
    let tile_size = u32(params[5]);
    let tiles_x = u32(params[6]);
    let field_src_h = max(1u, u32(params[14]));
    let field_src_w = max(1u, u32(params[15]));
    let num_vectors = u32(params[16]);
    let num_labels = u32(params[17]);
    let num_highlights = u32(params[18]);
    let smooth_enabled = params[19] > 0.5;
    let smooth_strength = clamp(params[20], 0.0, 1.0);

    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let idx = gid.y * width + gid.x;
    let denom = max(1.0, f32(max(height, 1u) - 1u));
    let t = f32(gid.y) / denom;

    let bg_top = vec3<f32>(params[8], params[9], params[10]);
    let bg_bottom = vec3<f32>(params[11], params[12], params[13]);
    var color = bg_top * (1.0 - t) + bg_bottom * t;

    let wh = field_src_h * field_src_w;
    // Field entries are finite-volume voxel values, not samples at the world
    // endpoints. Map canvas pixel centers into the source grid's cell-center
    // coordinate system so field voxels align with continuous agent positions.
    let fx = (f32(gid.x) + 0.5) * f32(field_src_w) / f32(max(width, 1u)) - 0.5;
    let fy = (f32(gid.y) + 0.5) * f32(field_src_h) / f32(max(height, 1u)) - 0.5;
    // Accumulate all field colors before applying them so channel order does
    // not change the displayed RGB value.
    var field_rgb = vec3<f32>(0.0, 0.0, 0.0);
    var field_opacity = 0.0;
    for (var fi: u32 = 0u; fi < num_fields; fi = fi + 1u) {
        var v = sample_field_norm(fi, fx, fy, field_src_w, field_src_h, wh);
        if (smooth_enabled && smooth_strength > 1e-6) {
            let vx_p = sample_field_norm(fi, fx + 1.0, fy, field_src_w, field_src_h, wh);
            let vx_m = sample_field_norm(fi, fx - 1.0, fy, field_src_w, field_src_h, wh);
            let vy_p = sample_field_norm(fi, fx, fy + 1.0, field_src_w, field_src_h, wh);
            let vy_m = sample_field_norm(fi, fx, fy - 1.0, field_src_w, field_src_h, wh);
            let blur = (v + vx_p + vx_m + vy_p + vy_m) * 0.2;
            v = mix(v, blur, smooth_strength);
        }
        let a = clamp(v * field_alpha, 0.0, 1.0);
        let c_base = fi * 3u;
        let field_col = vec3<f32>(
            field_colors[c_base + 0u],
            field_colors[c_base + 1u],
            field_colors[c_base + 2u]
        );
        field_rgb = field_rgb + field_col * a;
        field_opacity = max(field_opacity, a);
    }
    // One palette-derived scale applies at every pixel and frame.
    field_rgb = field_rgb * params[21];
    color = color * (1.0 - field_opacity) + field_rgb;

    let px = f32(gid.x) + 0.5;
    let py = f32(gid.y) + 0.5;
    let tx = gid.x / max(1u, tile_size);
    let ty = gid.y / max(1u, tile_size);
    let tile = ty * max(1u, tiles_x) + tx;
    let start = u32(max(0, tile_offsets[tile]));
    let end = u32(max(0, tile_offsets[tile + 1u]));

    let stride = 8u;
    for (var slot: u32 = start; slot < end; slot = slot + 1u) {
        let circle_idx_i = tile_indices[slot];
        if (circle_idx_i < 0) {
            continue;
        }
        let ci = u32(circle_idx_i);
        if (ci >= num_circles) {
            continue;
        }
        let base = ci * stride;
        let cy = circles[base + 0u];
        let cx = circles[base + 1u];
        let radius = circles[base + 2u];
        let alpha = clamp(circles[base + 3u], 0.0, 1.0);
        let inner_frac = clamp(circles[base + 7u], 0.0, 1.0);
        let inner_r = radius * inner_frac;
        if (alpha <= 0.0 || radius <= 0.0) {
            continue;
        }
        let dy = py - cy;
        let dx = px - cx;
        let d2 = dx * dx + dy * dy;
        if (d2 <= radius * radius && d2 >= inner_r * inner_r) {
            let overlay = vec3<f32>(
                circles[base + 4u],
                circles[base + 5u],
                circles[base + 6u]
            );
            color = blend(color, overlay, alpha);
        }
    }

    let p = vec2<f32>(py, px);
    // Offsets contain three (tile_count + 1) tables: circles, vectors, labels.
    // All reference ranges address the shared index buffer in painter order.
    let offset_stride = max(1u, tiles_x) * u32(params[7]) + 1u;
    let vector_stride = 4u;
    let vector_start = u32(tile_offsets[offset_stride + tile]);
    let vector_end = u32(tile_offsets[offset_stride + tile + 1u]);
    for (var slot: u32 = vector_start; slot < vector_end; slot = slot + 1u) {
        let vi = u32(tile_indices[slot]);
        let vbase = vi * vector_stride;
        let cy = vectors[vbase + 0u];
        let cx = vectors[vbase + 1u];
        let dy = vectors[vbase + 2u];
        let dx = vectors[vbase + 3u];
        let a = vec2<f32>(cy, cx);
        let b = vec2<f32>(cy + dy, cx + dx);
        // Includes arrow wings (head length <= 5) and stroke thickness.
        if (any(p < min(a, b) - vec2<f32>(7.0)) || any(p > max(a, b) + vec2<f32>(7.0))) {
            continue;
        }
        if (point_segment_distance(p, a, b) <= 0.75) {
            color = blend(color, vec3<f32>(0.96, 0.96, 0.96), 0.92);
        }
        let dir = b - a;
        let vlen = length(dir);
        if (vlen > 1e-4) {
            let unit = dir / vlen;
            let ortho = vec2<f32>(-unit.y, unit.x);
            let head_len = min(5.0, max(2.2, vlen * 0.3));
            let wing_scale = head_len * 0.45;
            let stem = b - unit * head_len;
            let left = stem + ortho * wing_scale;
            let right = stem - ortho * wing_scale;
            let d_left = point_segment_distance(p, b, left);
            let d_right = point_segment_distance(p, b, right);
            if (min(d_left, d_right) <= 0.7) {
                color = blend(color, vec3<f32>(0.96, 0.96, 0.96), 0.92);
            }
        }
    }

    let label_stride = 3u;
    let label_start = u32(tile_offsets[2u * offset_stride + tile]);
    let label_end = u32(tile_offsets[2u * offset_stride + tile + 1u]);
    for (var slot: u32 = label_start; slot < label_end; slot = slot + 1u) {
        let li = u32(tile_indices[slot]);
        let lbase = li * label_stride;
        let top_y = labels[lbase + 0u];
        let top_x = labels[lbase + 1u];
        if (py < top_y - 1.0 || py > top_y + 7.0 || px < top_x - 1.0 || px > top_x + 13.0) {
            continue;
        }
        let raw_label = max(0.0, labels[lbase + 2u]);
        let label_u = u32(raw_label + 0.5);
        let tens = (label_u / 10u) % 10u;
        let ones = label_u % 10u;
        let top_left_tens = vec2<f32>(top_y, top_x);
        let top_left_ones = vec2<f32>(top_y, top_x + 8.0);
        var hit = false;
        for (var seg: u32 = 0u; seg < 7u; seg = seg + 1u) {
            if (digit_segment_enabled(tens, seg)) {
                let ep = digit_segment_endpoints(top_left_tens, seg);
                if (point_segment_distance(p, vec2<f32>(ep.x, ep.y), vec2<f32>(ep.z, ep.w)) <= 0.55) {
                    hit = true;
                }
            }
            if (digit_segment_enabled(ones, seg)) {
                let ep = digit_segment_endpoints(top_left_ones, seg);
                if (point_segment_distance(p, vec2<f32>(ep.x, ep.y), vec2<f32>(ep.z, ep.w)) <= 0.55) {
                    hit = true;
                }
            }
        }
        if (hit) {
            color = blend(color, vec3<f32>(0.94, 0.94, 0.94), 0.96);
        }
    }

    let highlight_stride = 7u;
    for (var hi_idx: u32 = 0u; hi_idx < num_highlights; hi_idx = hi_idx + 1u) {
        let hbase = hi_idx * highlight_stride;
        let hcy = highlights[hbase + 0u];
        let hcx = highlights[hbase + 1u];
        let hr = max(0.0, highlights[hbase + 2u]);
        let ha = clamp(highlights[hbase + 3u], 0.0, 1.0);
        if (ha <= 0.0 || hr <= 0.0) {
            continue;
        }
        let hcol = vec3<f32>(
            clamp(highlights[hbase + 4u], 0.0, 1.0),
            clamp(highlights[hbase + 5u], 0.0, 1.0),
            clamp(highlights[hbase + 6u], 0.0, 1.0)
        );
        let d_ring = abs(length(p - vec2<f32>(hcy, hcx)) - hr);
        if (d_ring <= 1.1) {
            color = blend(color, hcol, ha);
        }
    }

    out_pixels[idx] = pack_rgba8(color);
}
"""


class _WGPUCompositor:
    """Compute-shader compositor for background, fields, and overlays."""

    def __init__(self):
        import wgpu  # type: ignore

        self.wgpu = wgpu
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if adapter is None:
            raise RuntimeError("No GPU adapter available for wgpu compositor")
        self.device = adapter.request_device_sync(required_features=[], required_limits={})

        self.shader = self.device.create_shader_module(code=_WGPU_COMPUTE_SHADER)
        self.bind_group_layout = self.device.create_bind_group_layout(
            entries=[
                {"binding": 0, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 1, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 2, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 3, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 4, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 5, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 6, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 7, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 8, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 9, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 10, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 11, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.read_only_storage, "has_dynamic_offset": False}},
                {"binding": 12, "visibility": wgpu.ShaderStage.COMPUTE, "buffer": {"type": wgpu.BufferBindingType.storage, "has_dynamic_offset": False}},
            ],
        )
        self.pipeline_layout = self.device.create_pipeline_layout(bind_group_layouts=[self.bind_group_layout])
        self.pipeline = self.device.create_compute_pipeline(layout=self.pipeline_layout, compute={"module": self.shader, "entry_point": "main"})
        self.tile_size = 16
        self._buffers: Dict[str, object] = {}
        self._buffer_sizes: Dict[str, int] = {}
        self._bind_group = None
        self._bind_group_dirty = True
        self._readback_buffers: List[object] = []
        self._readback_sizes: List[int] = []
        self._next_readback_slot = 0
        self._inflight: Deque[Tuple[int, int, int, int, object]] = deque()

    @staticmethod
    def _ensure_non_empty_f32(arr: np.ndarray) -> np.ndarray:
        out = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        if out.size == 0:
            return np.zeros((1,), dtype=np.float32)
        return out

    @staticmethod
    def _ensure_non_empty_i32(arr: np.ndarray) -> np.ndarray:
        out = np.ascontiguousarray(arr, dtype=np.int32).reshape(-1)
        if out.size == 0:
            return np.zeros((1,), dtype=np.int32)
        return out

    @staticmethod
    def _next_capacity(size: int) -> int:
        size = max(4, int(size))
        cap = 4
        while cap < size:
            cap *= 2
        return cap

    def _ensure_buffer(self, name: str, required_nbytes: int, usage: int) -> None:
        required = self._next_capacity(required_nbytes)
        current = self._buffer_sizes.get(name, 0)
        if current >= required and name in self._buffers:
            return
        buffer = self.device.create_buffer(size=required, usage=usage)
        self._buffers[name] = buffer
        self._buffer_sizes[name] = required
        self._bind_group_dirty = True

    def _ensure_bind_group(self) -> None:
        if not self._bind_group_dirty and self._bind_group is not None:
            return
        self._bind_group = self.device.create_bind_group(
            layout=self.bind_group_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._buffers["params"], "offset": 0, "size": self._buffers["params"].size}},
                {"binding": 1, "resource": {"buffer": self._buffers["fields"], "offset": 0, "size": self._buffers["fields"].size}},
                {"binding": 2, "resource": {"buffer": self._buffers["colors"], "offset": 0, "size": self._buffers["colors"].size}},
                {"binding": 3, "resource": {"buffer": self._buffers["circles"], "offset": 0, "size": self._buffers["circles"].size}},
                {"binding": 4, "resource": {"buffer": self._buffers["tile_offsets"], "offset": 0, "size": self._buffers["tile_offsets"].size}},
                {"binding": 5, "resource": {"buffer": self._buffers["tile_indices"], "offset": 0, "size": self._buffers["tile_indices"].size}},
                {"binding": 6, "resource": {"buffer": self._buffers["field_los"], "offset": 0, "size": self._buffers["field_los"].size}},
                {"binding": 7, "resource": {"buffer": self._buffers["field_his"], "offset": 0, "size": self._buffers["field_his"].size}},
                {"binding": 8, "resource": {"buffer": self._buffers["field_gammas"], "offset": 0, "size": self._buffers["field_gammas"].size}},
                {"binding": 9, "resource": {"buffer": self._buffers["vectors"], "offset": 0, "size": self._buffers["vectors"].size}},
                {"binding": 10, "resource": {"buffer": self._buffers["labels"], "offset": 0, "size": self._buffers["labels"].size}},
                {"binding": 11, "resource": {"buffer": self._buffers["highlights"], "offset": 0, "size": self._buffers["highlights"].size}},
                {"binding": 12, "resource": {"buffer": self._buffers["out"], "offset": 0, "size": self._buffers["out"].size}},
            ],
        )
        self._bind_group_dirty = False

    def _ensure_readback_buffers(self, required_nbytes: int) -> None:
        required = self._next_capacity(required_nbytes)
        usage = self.wgpu.BufferUsage.COPY_DST | self.wgpu.BufferUsage.MAP_READ
        while len(self._readback_buffers) < 2:
            self._readback_buffers.append(None)
            self._readback_sizes.append(0)
        for slot in range(2):
            if self._readback_buffers[slot] is not None and self._readback_sizes[slot] >= required:
                continue
            self._readback_buffers[slot] = self.device.create_buffer(size=required, usage=usage)
            self._readback_sizes[slot] = required

    def _build_tile_bins(self, width: int, height: int, circles: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int, int]:
        radii = np.maximum(circles[:, 2:3], 0.0)
        return self._build_bounds_bins(width, height, circles[:, :2] - radii, circles[:, :2] + radii)

    def _build_bounds_bins(
        self, width: int, height: int, lower: np.ndarray, upper: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        """Bin bounding boxes, retaining input order for alpha compositing."""
        tile = self.tile_size
        tiles_x = max(1, (width + tile - 1) // tile)
        tiles_y = max(1, (height + tile - 1) // tile)
        num_tiles = tiles_x * tiles_y
        if lower.shape[0] == 0:
            return np.zeros((num_tiles + 1,), dtype=np.int32), np.zeros((0,), dtype=np.int32), tiles_x, tiles_y

        min_tx = np.clip(np.floor(lower[:, 1] / tile).astype(np.int32), 0, tiles_x - 1)
        max_tx = np.clip(np.floor(upper[:, 1] / tile).astype(np.int32), 0, tiles_x - 1)
        min_ty = np.clip(np.floor(lower[:, 0] / tile).astype(np.int32), 0, tiles_y - 1)
        max_ty = np.clip(np.floor(upper[:, 0] / tile).astype(np.int32), 0, tiles_y - 1)

        span_x = (max_tx - min_tx + 1).astype(np.int64)
        span_y = (max_ty - min_ty + 1).astype(np.int64)
        areas = span_x * span_y
        total_refs = int(np.sum(areas, dtype=np.int64))
        if total_refs <= 0:
            return np.zeros((num_tiles + 1,), dtype=np.int32), np.zeros((0,), dtype=np.int32), tiles_x, tiles_y

        if total_refs > 25_000_000:
            counts = np.zeros((num_tiles,), dtype=np.int32)
            for ci in range(lower.shape[0]):
                for ty in range(int(min_ty[ci]), int(max_ty[ci]) + 1):
                    row = ty * tiles_x
                    for tx in range(int(min_tx[ci]), int(max_tx[ci]) + 1):
                        counts[row + tx] += 1
            offsets = np.zeros((num_tiles + 1,), dtype=np.int32)
            offsets[1:] = np.cumsum(counts, dtype=np.int32)
            indices = np.empty((int(offsets[-1]),), dtype=np.int32)
            cursor = offsets[:-1].copy()
            for ci in range(lower.shape[0]):
                for ty in range(int(min_ty[ci]), int(max_ty[ci]) + 1):
                    row = ty * tiles_x
                    for tx in range(int(min_tx[ci]), int(max_tx[ci]) + 1):
                        tile_idx = row + tx
                        at = int(cursor[tile_idx])
                        indices[at] = ci
                        cursor[tile_idx] += 1
            return offsets, indices, tiles_x, tiles_y

        area_i32 = areas.astype(np.int32, copy=False)
        primitive_ids = np.repeat(np.arange(lower.shape[0], dtype=np.int32), area_i32)
        starts = np.cumsum(np.r_[0, areas[:-1]], dtype=np.int64)
        local = np.arange(total_refs, dtype=np.int64) - np.repeat(starts, area_i32)
        span_x_rep = np.repeat(span_x, area_i32)
        min_tx_rep = np.repeat(min_tx.astype(np.int64), area_i32)
        min_ty_rep = np.repeat(min_ty.astype(np.int64), area_i32)
        tx = min_tx_rep + (local % span_x_rep)
        ty = min_ty_rep + (local // span_x_rep)
        tile_idx = (ty * int(tiles_x) + tx).astype(np.int64)
        order = np.argsort(tile_idx, kind="stable")
        tile_sorted = tile_idx[order]
        indices = primitive_ids[order].astype(np.int32, copy=False)
        counts = np.bincount(tile_sorted, minlength=num_tiles).astype(np.int64, copy=False)
        offsets = np.zeros((num_tiles + 1,), dtype=np.int32)
        offsets[1:] = np.cumsum(counts, dtype=np.int64).astype(np.int32, copy=False)
        return offsets, indices, tiles_x, tiles_y

    def _build_scene_bins(
        self, width: int, height: int, circles: np.ndarray, vectors: np.ndarray, labels: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, int, int]:
        circle_offsets, circle_indices, tiles_x, tiles_y = self._build_tile_bins(width, height, circles)
        starts = vectors[:, :2]
        ends = starts + vectors[:, 2:4]
        vector_offsets, vector_indices, _, _ = self._build_bounds_bins(
            width, height, np.minimum(starts, ends) - 7.0, np.maximum(starts, ends) + 7.0,
        )
        label_offsets, label_indices, _, _ = self._build_bounds_bins(
            width, height, labels[:, :2] - 1.0, labels[:, :2] + np.array([7.0, 13.0], dtype=np.float32),
        )
        offsets = np.concatenate((circle_offsets, vector_offsets + len(circle_indices), label_offsets + len(circle_indices) + len(vector_indices)))
        indices = np.concatenate((circle_indices, vector_indices, label_indices))
        return offsets, indices, tiles_x, tiles_y

    def _dispatch_render(
        self,
        *,
        width: int,
        height: int,
        bg_top: np.ndarray,
        bg_bottom: np.ndarray,
        field_layers: np.ndarray,
        field_colors: np.ndarray,
        field_los: np.ndarray,
        field_his: np.ndarray,
        field_gammas: np.ndarray,
        field_alpha: float,
        field_rgb_scale: float = 1.0,
        circles: np.ndarray,
        vectors: np.ndarray,
        labels: np.ndarray,
        highlights: np.ndarray,
        smooth_enabled: bool,
        smooth_strength: float,
    ) -> Tuple[int, int, int, int, object]:
        wgpu = self.wgpu
        width = int(width)
        height = int(height)
        if field_layers.ndim == 3:
            num_fields = int(field_layers.shape[0])
            field_src_h = int(field_layers.shape[1])
            field_src_w = int(field_layers.shape[2])
        else:
            num_fields = 0
            field_src_h = 1
            field_src_w = 1
        num_circles = int(circles.shape[0]) if circles.ndim == 2 else 0
        num_vectors = int(vectors.shape[0]) if vectors.ndim == 2 else 0
        num_labels = int(labels.shape[0]) if labels.ndim == 2 else 0
        num_highlights = int(highlights.shape[0]) if highlights.ndim == 2 else 0
        tile_offsets, tile_indices, tiles_x, tiles_y = self._build_scene_bins(width, height, circles, vectors, labels)
        output_nbytes = int(width * height * 4)
        self._ensure_readback_buffers(output_nbytes)
        readback_slot = int(self._next_readback_slot)
        self._next_readback_slot = (readback_slot + 1) % 2

        params = np.array(
            [
                float(width),
                float(height),
                float(num_fields),
                float(num_circles),
                float(field_alpha),
                float(self.tile_size),
                float(tiles_x),
                float(tiles_y),
                float(bg_top[0]),
                float(bg_top[1]),
                float(bg_top[2]),
                float(bg_bottom[0]),
                float(bg_bottom[1]),
                float(bg_bottom[2]),
                float(field_src_h),
                float(field_src_w),
                float(num_vectors),
                float(num_labels),
                float(num_highlights),
                1.0 if bool(smooth_enabled) else 0.0,
                float(np.clip(smooth_strength, 0.0, 1.0)),
                float(field_rgb_scale),
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

        fields_flat = self._ensure_non_empty_f32(field_layers)
        colors_flat = self._ensure_non_empty_f32(field_colors)
        los_flat = self._ensure_non_empty_f32(field_los)
        his_flat = self._ensure_non_empty_f32(field_his)
        gammas_flat = self._ensure_non_empty_f32(field_gammas)
        circles_flat = self._ensure_non_empty_f32(circles)
        vectors_flat = self._ensure_non_empty_f32(vectors)
        labels_flat = self._ensure_non_empty_f32(labels)
        highlights_flat = self._ensure_non_empty_f32(highlights)
        tile_offsets_flat = self._ensure_non_empty_i32(tile_offsets)
        tile_indices_flat = self._ensure_non_empty_i32(tile_indices)

        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        self._ensure_buffer("params", params.nbytes, usage)
        self._ensure_buffer("fields", fields_flat.nbytes, usage)
        self._ensure_buffer("colors", colors_flat.nbytes, usage)
        self._ensure_buffer("field_los", los_flat.nbytes, usage)
        self._ensure_buffer("field_his", his_flat.nbytes, usage)
        self._ensure_buffer("field_gammas", gammas_flat.nbytes, usage)
        self._ensure_buffer("circles", circles_flat.nbytes, usage)
        self._ensure_buffer("vectors", vectors_flat.nbytes, usage)
        self._ensure_buffer("labels", labels_flat.nbytes, usage)
        self._ensure_buffer("highlights", highlights_flat.nbytes, usage)
        self._ensure_buffer("tile_offsets", tile_offsets_flat.nbytes, usage)
        self._ensure_buffer("tile_indices", tile_indices_flat.nbytes, usage)
        self._ensure_buffer("out", output_nbytes, wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
        self._ensure_bind_group()

        self.device.queue.write_buffer(self._buffers["params"], 0, params)
        self.device.queue.write_buffer(self._buffers["fields"], 0, fields_flat)
        self.device.queue.write_buffer(self._buffers["colors"], 0, colors_flat)
        self.device.queue.write_buffer(self._buffers["field_los"], 0, los_flat)
        self.device.queue.write_buffer(self._buffers["field_his"], 0, his_flat)
        self.device.queue.write_buffer(self._buffers["field_gammas"], 0, gammas_flat)
        self.device.queue.write_buffer(self._buffers["circles"], 0, circles_flat)
        self.device.queue.write_buffer(self._buffers["vectors"], 0, vectors_flat)
        self.device.queue.write_buffer(self._buffers["labels"], 0, labels_flat)
        self.device.queue.write_buffer(self._buffers["highlights"], 0, highlights_flat)
        self.device.queue.write_buffer(self._buffers["tile_offsets"], 0, tile_offsets_flat)
        self.device.queue.write_buffer(self._buffers["tile_indices"], 0, tile_indices_flat)

        command_encoder = self.device.create_command_encoder()
        compute_pass = command_encoder.begin_compute_pass()
        compute_pass.set_pipeline(self.pipeline)
        compute_pass.set_bind_group(0, self._bind_group)
        compute_pass.dispatch_workgroups((width + 7) // 8, (height + 7) // 8, 1)
        compute_pass.end()
        readback = self._readback_buffers[readback_slot]
        command_encoder.copy_buffer_to_buffer(self._buffers["out"], 0, readback, 0, output_nbytes)
        self.device.queue.submit([command_encoder.finish()])
        promise = readback.map_async("READ_NOSYNC", 0, output_nbytes)
        return readback_slot, width, height, output_nbytes, promise

    def _read_pending(self, pending: Tuple[int, int, int, int, object]) -> np.ndarray:
        slot, width, height, output_nbytes, promise = pending
        promise.sync_wait()
        readback = self._readback_buffers[slot]
        raw = readback.read_mapped(0, output_nbytes, copy=True)
        readback.unmap()
        packed = np.frombuffer(raw, dtype=np.uint32, count=width * height).reshape(height, width)
        # read_mapped(copy=True) owns this storage after unmap and slot reuse.
        # Keep RGBA all the way to the public frame instead of repacking RGB.
        return packed.view(np.uint8).reshape(height, width, 4)

    def submit(
        self,
        *,
        width: int,
        height: int,
        bg_top: np.ndarray,
        bg_bottom: np.ndarray,
        field_layers: np.ndarray,
        field_colors: np.ndarray,
        field_los: np.ndarray,
        field_his: np.ndarray,
        field_gammas: np.ndarray,
        field_alpha: float,
        field_rgb_scale: float = 1.0,
        circles: np.ndarray,
        vectors: np.ndarray,
        labels: np.ndarray,
        highlights: np.ndarray,
        smooth_enabled: bool,
        smooth_strength: float,
    ) -> None:
        self._inflight.append(
            self._dispatch_render(
                width=width,
                height=height,
                bg_top=bg_top,
                bg_bottom=bg_bottom,
                field_layers=field_layers,
                field_colors=field_colors,
                field_los=field_los,
                field_his=field_his,
                field_gammas=field_gammas,
                field_alpha=field_alpha,
                field_rgb_scale=field_rgb_scale,
                circles=circles,
                vectors=vectors,
                labels=labels,
                highlights=highlights,
                smooth_enabled=smooth_enabled,
                smooth_strength=smooth_strength,
            )
        )

    def collect(self, *, block: bool = False) -> Optional[np.ndarray]:
        if not self._inflight:
            return None
        if not block and len(self._inflight) < 2:
            return None
        return self._read_pending(self._inflight.popleft())

    def drain(self) -> Iterator[np.ndarray]:
        while self._inflight:
            yield self._read_pending(self._inflight.popleft())

    def render(
        self,
        *,
        width: int,
        height: int,
        bg_top: np.ndarray,
        bg_bottom: np.ndarray,
        field_layers: np.ndarray,
        field_colors: np.ndarray,
        field_los: np.ndarray,
        field_his: np.ndarray,
        field_gammas: np.ndarray,
        field_alpha: float,
        field_rgb_scale: float = 1.0,
        circles: np.ndarray,
        vectors: np.ndarray,
        labels: np.ndarray,
        highlights: np.ndarray,
        smooth_enabled: bool,
        smooth_strength: float,
    ) -> np.ndarray:
        if self._inflight:
            raise RuntimeError("Cannot call render() while pipelined frames are inflight; call drain() first.")
        return self._read_pending(
            self._dispatch_render(
                width=width,
                height=height,
                bg_top=bg_top,
                bg_bottom=bg_bottom,
                field_layers=field_layers,
                field_colors=field_colors,
                field_los=field_los,
                field_his=field_his,
                field_gammas=field_gammas,
                field_alpha=field_alpha,
                field_rgb_scale=field_rgb_scale,
                circles=circles,
                vectors=vectors,
                labels=labels,
                highlights=highlights,
                smooth_enabled=smooth_enabled,
                smooth_strength=smooth_strength,
            )
        )


@dataclass
class FrameSpec:
    world_size: Tuple[float, ...]
    dim: int
    field_names: Sequence[str]
    agent_types: Sequence[str]
    receptor_channels: Dict[str, Sequence[str]]
    surface_channels: Dict[str, Sequence[str]] = field(default_factory=dict)
    surface_production_channels: Dict[str, Sequence[str]] = field(default_factory=dict)
    body_radii: Dict[str, float] = field(default_factory=dict)
    interaction_radii: Dict[str, float] = field(default_factory=dict)
    contact_radii: Dict[str, float] = field(default_factory=dict)
    highlight_agent: Optional[str] = None
    dashboard_width: int = 360


@dataclass
class RenderLayerToggles:
    background: bool = True
    fields: bool = True
    field_contours: bool = False
    trails: bool = True
    agent_bodies: bool = True
    contact_rings: bool = False
    ligands: bool = True
    receptors: bool = True
    velocity_vectors: bool = False
    labels: bool = False
    highlight: bool = True
    dashboard: bool = False

    def set_enabled(self, layer: str, enabled: bool) -> None:
        if layer not in LAYER_ORDER:
            raise ValueError(f"Unknown layer '{layer}'. Valid layers: {', '.join(LAYER_ORDER)}")
        setattr(self, layer, bool(enabled))

    def enabled(self, layer: str) -> bool:
        if layer not in LAYER_ORDER:
            return False
        return bool(getattr(self, layer))


@dataclass
class FieldLayerConfig:
    alpha: float = 0.72
    gamma: float = 0.8
    percentile_clip: Tuple[float, float] = (0.0, 100.0)
    normalize_mode: str = "global"  # "global" or "frame"
    scale_burn_in: int = 16
    field_name: Optional[str] = None
    channels: Optional[Tuple[str, ...]] = None
    colors: Optional[Tuple[Tuple[int, int, int], ...]] = None
    contour_levels: Tuple[float, ...] = (0.25, 0.5, 0.75)
    contour_alpha: float = 0.35
    smooth_pass: bool = True
    smooth_strength: float = 0.35
    blend_mode: str = "scaled-additive"  # "scaled-additive" or legacy "additive"


@dataclass
class AgentLayerConfig:
    body_alpha: float = 0.8
    body_alpha_override: Optional[float] = None
    body_alpha_reference: Optional[float] = None
    outline_alpha: float = 0.95
    min_radius: float = 4.0
    max_radius: float = 12.0
    body_radius_scale: float = 1.0
    body_ring_thickness: float = 2.0
    annotation_scale: float = 1.35
    ligand_radius_frac: float = 0.18
    receptor_radius_frac: float = 0.12
    signal_normalize_mode: str = "global"  # "global" or "frame"
    signal_percentile_clip: Tuple[float, float] = (0.0, 99.0)
    signal_min_radius_frac: float = 0.25
    rec_alpha_scale: float = 0.92
    vector_scale: float = 2.5
    trail_length: int = 24
    trail_alpha: float = 0.32
    highlight_mutants: bool = False
    mutant_tint_color: Tuple[int, int, int] = MUTANT_TINT_COLOR
    mutant_tint_strength: float = MUTANT_TINT_STRENGTH


@dataclass
class StyleConfig:
    background_color_top: Tuple[int, int, int] = (14, 18, 28)
    background_color_bottom: Tuple[int, int, int] = (6, 8, 14)
    dashboard_bg_color: Tuple[int, int, int] = (16, 18, 24)
    field_colors: Tuple[Tuple[int, int, int], ...] = DEFAULT_FIELD_COLORS
    agent_colors: Tuple[Tuple[int, int, int], ...] = DEFAULT_AGENT_COLORS
    highlight_color: Tuple[int, int, int] = (255, 255, 255)


@dataclass
class DashboardConfig:
    enabled: bool = False
    width: int = 360
    metrics: Tuple[str, ...] = ("alive_total", "field_total")
    max_rows: int = 5


@dataclass
class RenderConfig:
    width: int = 640
    height: Optional[int] = None
    backend: str = "auto"
    preset: str = "balanced"
    background_color: str = "black"
    layers: RenderLayerToggles = field(default_factory=RenderLayerToggles)
    fields: FieldLayerConfig = field(default_factory=FieldLayerConfig)
    agents: AgentLayerConfig = field(default_factory=AgentLayerConfig)
    style: StyleConfig = field(default_factory=StyleConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    highlight_agent: Optional[str] = None


@dataclass
class _FieldScale:
    lo: np.ndarray
    hi: np.ndarray


@dataclass
class _CPUFields:
    values: np.ndarray
    iy: np.ndarray
    ix: np.ndarray
    colors: np.ndarray


@dataclass
class _SignalScale:
    lo: Dict[str, np.ndarray]
    hi: Dict[str, np.ndarray]


@dataclass
class _RenderFrameContext:
    birth_alpha_mix: Dict[str, np.ndarray]
    death_burst_batches: List[np.ndarray] = field(default_factory=list)


@dataclass
class _ActiveBirthFade:
    tname: str
    life_ids: np.ndarray
    stage: int = 0


@dataclass
class _ActiveDeathBurst:
    tname: str
    centers: np.ndarray
    radii: np.ndarray
    stage: int = 0


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _finite_channel_values(channel: np.ndarray) -> np.ndarray:
    arr = np.asarray(channel, dtype=np.float32)
    mask = np.isfinite(arr)
    if not np.any(mask):
        return np.zeros((0,), dtype=np.float32)
    return arr[mask].reshape(-1)


def _parse_highlight_agent(value: Optional[str]) -> Optional[Tuple[str, int]]:
    if not value:
        return None
    tname, sep, idx = value.partition(":")
    if sep != ":":
        return None
    try:
        return tname, int(idx)
    except ValueError:
        return None


def _probe_wgpu_available() -> Tuple[bool, str]:
    try:
        import wgpu  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised via tests with monkeypatch
        return False, f"import failed: {exc}"

    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception as exc:  # pragma: no cover
        return False, f"adapter request failed: {exc}"

    if adapter is None:
        return False, "no compatible adapter found"
    return True, "ok"


def _apply_preset(config: RenderConfig) -> RenderConfig:
    preset = config.preset.lower().strip()
    if preset not in VALID_PRESETS:
        raise ValueError(f"Unknown preset '{config.preset}'. Valid presets: {', '.join(VALID_PRESETS)}")
    background_color = config.background_color.lower().strip()
    if background_color not in VALID_BACKGROUND_COLORS:
        raise ValueError(
            f"Unknown background color '{config.background_color}'. "
            f"Valid background colors: {', '.join(VALID_BACKGROUND_COLORS)}"
        )
    config.background_color = background_color

    layers = config.layers
    fields = config.fields
    agents = config.agents
    dashboard = config.dashboard

    if preset == "balanced":
        fields.alpha = 0.72
        fields.gamma = 0.8
        agents.trail_length = max(agents.trail_length, 20)
        layers.field_contours = False if not layers.field_contours else True
    elif preset == "cinematic":
        fields.alpha = 0.62
        fields.gamma = 0.72
        agents.body_alpha = 0.86
        agents.trail_alpha = 0.40
        agents.trail_length = max(agents.trail_length, 28)
        layers.field_contours = False
        layers.labels = False
        layers.velocity_vectors = False
        layers.contact_rings = False
        dashboard.enabled = False
        layers.dashboard = False
        config.style.background_color_top = (10, 14, 24)
        config.style.background_color_bottom = (3, 5, 10)
    elif preset == "diagnostic":
        fields.alpha = 0.82
        fields.gamma = 0.95
        layers.field_contours = True
        layers.velocity_vectors = True
        layers.labels = True
        layers.trails = False
        layers.contact_rings = True
        dashboard.enabled = True
        layers.dashboard = True

    if agents.body_alpha_reference is None:
        agents.body_alpha_reference = float(agents.body_alpha)
    if agents.body_alpha_override is not None:
        agents.body_alpha = float(agents.body_alpha_override)

    if background_color == "white":
        config.style.background_color_top = (255, 255, 255)
        config.style.background_color_bottom = (255, 255, 255)

    return config


class TrajectoryRenderer:
    """Trajectory renderer using explicit layers and preset-driven style."""

    def __init__(self, spec: FrameSpec, config: RenderConfig):
        if spec.dim not in (1, 2):
            raise ValueError("Only 1D/2D worlds are supported.")
        self.spec = spec
        self.config = _apply_preset(config)
        self._validate_config()
        self.width = int(self.config.width)
        self.height = int(self.config.height if self.config.height is not None else self.config.width)

        # If dashboard is enabled at config level, force the layer on.
        if self.config.dashboard.enabled:
            self.config.layers.dashboard = True

        self.backend_requested = self.config.backend
        self.backend_active = self._resolve_backend(self.backend_requested)
        self._wgpu_compositor: Optional[_WGPUCompositor] = None
        if self.backend_active == "wgpu":
            try:
                self._wgpu_compositor = _WGPUCompositor()
            except Exception as exc:
                if self.backend_requested == "auto":
                    warnings.warn(f"wgpu compositor init failed ({exc}); falling back to cpu", RuntimeWarning)
                    self.backend_active = "cpu"
                else:
                    raise

        self._field_scale: Optional[_FieldScale] = None
        self._ligand_scale: Optional[_SignalScale] = None
        self._frame_ligand_scale: Optional[_SignalScale] = None
        self._receptor_scale: Optional[_SignalScale] = None
        self._field_indices = self._resolve_field_indices()

        self.field_colors = np.array(
            [self.config.style.field_colors[i % len(self.config.style.field_colors)] for i in range(max(1, len(self.spec.field_names)))],
            dtype=np.float32,
        )
        self._selected_field_colors: Optional[np.ndarray] = None
        if self.config.fields.colors is not None:
            if len(self.config.fields.colors) != len(self._field_indices):
                raise ValueError(
                    "fields.colors must provide one color per selected field "
                    f"(expected {len(self._field_indices)}, got {len(self.config.fields.colors)})."
                )
            selected_colors = np.asarray(self.config.fields.colors, dtype=np.float32)
            if selected_colors.ndim != 2 or selected_colors.shape[1] != 3:
                raise ValueError("Each fields.colors entry must contain exactly three RGB components.")
            if np.any((selected_colors < 0.0) | (selected_colors > 255.0)):
                raise ValueError("fields.colors RGB components must be in [0, 255].")
            self._selected_field_colors = selected_colors
        self.agent_type_colors = {
            t: np.array(self.config.style.agent_colors[i % len(self.config.style.agent_colors)], dtype=np.float32)
            for i, t in enumerate(self.spec.agent_types)
        }
        self.receptor_colors = {
            t: self._assign_colors(len(self.spec.receptor_channels.get(t, ())), shift=2)
            for t in self.spec.agent_types
        }
        self.surface_colors = {
            t: self._assign_colors(32, shift=1)  # enough channels for typical configs
            for t in self.spec.agent_types
        }

        self._circle_cache: Dict[Tuple[int, bool, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._circle_batch_scratch = np.zeros((0, 8), dtype=np.float32)
        self._field_sample_key: Optional[Tuple[int, int, int, int]] = None
        self._field_sample_indices: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.backend not in VALID_BACKENDS:
            raise ValueError(f"Invalid backend '{cfg.backend}'. Valid: {', '.join(VALID_BACKENDS)}")
        if cfg.preset not in VALID_PRESETS:
            raise ValueError(f"Invalid preset '{cfg.preset}'. Valid: {', '.join(VALID_PRESETS)}")
        if cfg.background_color not in VALID_BACKGROUND_COLORS:
            raise ValueError(
                f"Invalid background color '{cfg.background_color}'. "
                f"Valid: {', '.join(VALID_BACKGROUND_COLORS)}"
            )
        if int(cfg.width) <= 0:
            raise ValueError("Render width must be positive.")
        if cfg.height is not None and int(cfg.height) <= 0:
            raise ValueError("Render height must be positive.")
        if cfg.fields.normalize_mode not in ("global", "frame"):
            raise ValueError("fields.normalize_mode must be 'global' or 'frame'.")
        if cfg.fields.blend_mode not in ("scaled-additive", "additive"):
            raise ValueError("fields.blend_mode must be 'scaled-additive' or 'additive'.")
        lo, hi = cfg.fields.percentile_clip
        if not (0.0 <= lo < hi <= 100.0):
            raise ValueError("fields.percentile_clip must satisfy 0 <= low < high <= 100.")
        if int(cfg.fields.scale_burn_in) < 0:
            raise ValueError("fields.scale_burn_in must be >= 0.")
        if not (0.0 <= float(cfg.fields.smooth_strength) <= 1.0):
            raise ValueError("fields.smooth_strength must be in [0, 1].")
        if cfg.agents.trail_length < 0:
            raise ValueError("agents.trail_length must be >= 0.")
        if not (0.0 <= float(cfg.agents.body_alpha) <= 1.0):
            raise ValueError("agents.body_alpha must be in [0, 1].")
        if float(cfg.agents.body_radius_scale) <= 0:
            raise ValueError("agents.body_radius_scale must be positive.")
        if float(cfg.agents.body_ring_thickness) <= 0:
            raise ValueError("agents.body_ring_thickness must be positive.")
        if float(cfg.agents.annotation_scale) <= 0:
            raise ValueError("agents.annotation_scale must be positive.")
        if cfg.agents.signal_normalize_mode not in ("global", "frame"):
            raise ValueError("agents.signal_normalize_mode must be 'global' or 'frame'.")
        lo, hi = cfg.agents.signal_percentile_clip
        if not (0.0 <= lo < hi <= 100.0):
            raise ValueError("agents.signal_percentile_clip must satisfy 0 <= low < high <= 100.")
        if not (0.0 <= float(cfg.agents.signal_min_radius_frac) <= 1.0):
            raise ValueError("agents.signal_min_radius_frac must be in [0, 1].")
        if not (0.0 <= float(cfg.agents.mutant_tint_strength) <= 1.0):
            raise ValueError("agents.mutant_tint_strength must be in [0, 1].")
        if cfg.dashboard.max_rows <= 0:
            raise ValueError("dashboard.max_rows must be positive.")

    def _resolve_backend(self, backend: str) -> str:
        if backend == "cpu":
            return "cpu"

        ok, reason = _probe_wgpu_available()
        if ok:
            return "wgpu"

        if backend == "auto":
            warnings.warn(f"wgpu backend unavailable ({reason}); falling back to cpu", RuntimeWarning)
            return "cpu"

        raise RuntimeError(f"Requested backend 'wgpu' is unavailable: {reason}")

    def _resolve_field_indices(self) -> Tuple[int, ...]:
        channels = self.config.fields.channels
        field_name = self.config.fields.field_name
        if field_name is not None:
            field_name = str(field_name).strip()
            if not field_name:
                raise ValueError("fields.field_name must be non-empty.")
            if channels is not None:
                raise ValueError("fields.field_name cannot be combined with fields.channels.")
            channels = (field_name,)
        if channels is None:
            return tuple(range(len(self.spec.field_names)))

        name_to_idx = {name: i for i, name in enumerate(self.spec.field_names)}
        resolved: List[int] = []
        for name in channels:
            if name not in name_to_idx:
                raise ValueError(f"Unknown field '{name}'. Available fields: {', '.join(self.spec.field_names)}")
            resolved.append(name_to_idx[name])
        return tuple(resolved)

    def _assign_colors(self, n: int, shift: int = 0) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, 3), dtype=np.float32)
        base = np.array(self.config.style.field_colors, dtype=np.float32)
        return np.vstack([base[(i + shift) % len(base)] for i in range(n)])

    def _field_color(self, selected_index: int, field_index: int) -> np.ndarray:
        if self._selected_field_colors is not None:
            return self._selected_field_colors[selected_index]
        return self.field_colors[field_index % len(self.field_colors)]

    def _field_blend_scale(self) -> float:
        """Bound the RGB sum using a single exposure for the selected palette.

        Each normalized field lies in [0, 1], so its contribution to any RGB
        component is at most strongest-field opacity times its palette color.
        Scaling the largest palette sum to one therefore prevents clipping,
        including the background blend, without pixel- or frame-local division.
        """
        if self.config.fields.blend_mode == "additive" or not self._field_indices:
            return 1.0
        colors = np.asarray([
            self._field_color(ii, fidx)
            for ii, fidx in enumerate(self._field_indices)
        ], dtype=np.float64) / 255.0
        return 1.0 / max(1.0, float(np.max(np.sum(colors, axis=0))))

    def _surface_ligand_indices(self, tname: str, channel_count: int) -> np.ndarray:
        """Return surface-channel indices that should be drawn for an agent type."""
        if channel_count <= 0:
            return np.zeros((0,), dtype=np.int32)
        if tname not in self.spec.surface_channels:
            return np.arange(channel_count, dtype=np.int32)

        surface_names = tuple(self.spec.surface_channels.get(tname, ()))
        produced_names = set(self.spec.surface_production_channels.get(tname, ()))
        if not surface_names or not produced_names:
            return np.zeros((0,), dtype=np.int32)

        return np.asarray(
            [
                idx
                for idx, name in enumerate(surface_names[:channel_count])
                if name in produced_names
            ],
            dtype=np.int32,
        )

    def _filter_surface_ligands(self, tname: str, surf: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(surf)
        if arr.ndim != 2 or arr.shape[1] <= 0:
            return np.zeros((arr.shape[0] if arr.ndim == 2 else 0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int32)
        visible_idx = self._surface_ligand_indices(tname, int(arr.shape[1]))
        if visible_idx.shape[0] == 0:
            return arr[:, :0], visible_idx
        return arr[:, visible_idx], visible_idx

    def _default_agent_radius_px(self) -> float:
        return float(np.clip((self.config.agents.min_radius + self.config.agents.max_radius) * 0.5, 1.0, 160.0))

    def _contact_radius_px(self, tname: str) -> float:
        contact = float(
            self.spec.interaction_radii.get(
                tname,
                self.spec.contact_radii.get(tname, 0.0),
            )
        )
        if contact <= 0.0:
            base = self._default_agent_radius_px()
            scale = float(max(0.05, self.config.agents.body_radius_scale))
            return float(np.clip(base * scale, 1.0, 240.0))
        if self.spec.dim == 2 and len(self.spec.world_size) >= 2:
            sy = self.height / max(1e-6, float(self.spec.world_size[0]))
            sx = self.width / max(1e-6, float(self.spec.world_size[1]))
            scale = min(sy, sx)
        else:
            scale = self.width / max(1e-6, float(self.spec.world_size[0]))
        radius_px = contact * scale
        return float(np.clip(radius_px, 1.0, 240.0))

    def _body_radius_px(self, tname: str) -> float:
        body = float(self.spec.body_radii.get(tname, 0.0))
        if body <= 0.0:
            contact = float(
                self.spec.interaction_radii.get(
                    tname,
                    self.spec.contact_radii.get(tname, 0.0),
                )
            )
            if contact <= 0.0:
                return self._contact_radius_px(tname)
            base = self._contact_radius_px(tname)
        else:
            if self.spec.dim == 2 and len(self.spec.world_size) >= 2:
                sy = self.height / max(1e-6, float(self.spec.world_size[0]))
                sx = self.width / max(1e-6, float(self.spec.world_size[1]))
                scale_px = min(sy, sx)
            else:
                scale_px = self.width / max(1e-6, float(self.spec.world_size[0]))
            base = body * scale_px
        scale = float(max(0.05, self.config.agents.body_radius_scale))
        return float(np.clip(base * scale, 1.0, 240.0))

    @staticmethod
    def _aligned_bool_mask(raw: Optional[np.ndarray], count: int) -> np.ndarray:
        if count <= 0:
            return np.zeros((0,), dtype=bool)
        if raw is None:
            return np.zeros((count,), dtype=bool)
        arr = np.asarray(raw).astype(bool).reshape(-1)
        if arr.shape[0] == count:
            return arr
        out = np.zeros((count,), dtype=bool)
        take = min(count, arr.shape[0])
        out[:take] = arr[:take]
        return out

    @staticmethod
    def _aligned_float_scale(raw: Optional[np.ndarray], count: int, fill: float = 1.0) -> np.ndarray:
        if count <= 0:
            return np.zeros((0,), dtype=np.float32)
        if raw is None:
            return np.full((count,), fill, dtype=np.float32)
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        if arr.shape[0] == count:
            return arr
        out = np.full((count,), fill, dtype=np.float32)
        take = min(count, arr.shape[0])
        out[:take] = arr[:take]
        return out

    def _empty_frame_context(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> _RenderFrameContext:
        mixes: Dict[str, np.ndarray] = {}
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname, {})
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).reshape(-1)
            count = int(max(pos.shape[0], alive.shape[0]))
            mixes[tname] = np.zeros((count,), dtype=np.float32)
        return _RenderFrameContext(birth_alpha_mix=mixes)

    def _apply_birth_alpha(self, base_alpha: float, birth_alpha_mix: np.ndarray) -> np.ndarray:
        base = float(_clamp01(base_alpha))
        mix = np.asarray(birth_alpha_mix, dtype=np.float32)
        if self.config.agents.body_alpha_override is not None:
            reference = float(self.config.agents.body_alpha_reference or 0.0)
            target = float(self.config.agents.body_alpha)
            if reference <= 0.0 or target <= 0.0:
                return np.zeros(mix.shape, dtype=np.float32)
            opacity_scale = target / reference
            reference_base = base / opacity_scale
            animated = (reference_base + (1.0 - reference_base) * mix) * opacity_scale
            return np.clip(animated, 0.0, 1.0).astype(np.float32)
        return np.clip(base + (1.0 - base) * mix, 0.0, 1.0).astype(np.float32)

    def _mutation_highlight_mask(
        self,
        pdata: Mapping[str, np.ndarray],
        count: int,
    ) -> np.ndarray:
        if not bool(self.config.agents.highlight_mutants) or count <= 0:
            return np.zeros((max(0, count),), dtype=bool)

        mask = np.zeros((count,), dtype=bool)
        for key, raw in pdata.items():
            if key.startswith("mutation_") and key.endswith("_mask"):
                arr = np.asarray(raw).astype(bool)
            elif key.startswith("action_scale_") and key.endswith("_mask"):
                arr = np.asarray(raw).astype(bool)
            else:
                continue

            if arr.ndim == 0 or arr.shape[0] <= 0:
                continue
            per_agent = arr.reshape(arr.shape[0], -1).any(axis=1)
            take = min(count, per_agent.shape[0])
            if take > 0:
                mask[:take] |= per_agent[:take]
        return mask

    def _tint_mutant_colors(
        self,
        colors: np.ndarray,
        mutant_mask: np.ndarray,
    ) -> np.ndarray:
        color_arr = np.asarray(colors, dtype=np.float32)
        mask = np.asarray(mutant_mask, dtype=bool).reshape(-1)
        if color_arr.ndim != 2 or color_arr.shape[0] == 0 or not np.any(mask):
            return color_arr
        out = color_arr.copy()
        take = min(out.shape[0], mask.shape[0])
        if take <= 0:
            return out
        tint = np.asarray(self.config.agents.mutant_tint_color, dtype=np.float32)
        strength = float(np.clip(self.config.agents.mutant_tint_strength, 0.0, 1.0))
        active = mask[:take]
        target = out[:take]
        target[active] = (1.0 - strength) * target[active] + strength * tint
        return out

    def _birth_fade_life_ids(
        self,
        pdata: Mapping[str, np.ndarray],
    ) -> np.ndarray:
        pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
        alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
        count = int(max(pos.shape[0], alive.shape[0]))
        if count <= 0:
            return np.zeros((0,), dtype=np.int32)
        birth_parent = self._aligned_bool_mask(pdata.get("birth_parent"), count)
        division_elapsed = np.asarray(
            pdata.get("division_elapsed", np.zeros((count,), dtype=np.float32)),
            dtype=np.float32,
        ).reshape(-1)
        life_id = np.asarray(
            pdata.get("life_id", np.full((count,), -1, dtype=np.int32)),
        ).reshape(-1)
        parent_id = np.asarray(
            pdata.get("parent_id", np.full((count,), -1, dtype=np.int32)),
        ).reshape(-1)
        newborn = alive & np.isclose(division_elapsed[:count], 0.0, atol=1e-6) & (parent_id[:count] >= 0)
        target = life_id[(birth_parent | newborn) & alive & (life_id >= 0)]
        if target.size == 0:
            return np.zeros((0,), dtype=np.int32)
        return np.unique(target.astype(np.int32, copy=False))

    def _detect_death_bursts(
        self,
        prev_state: Mapping[str, Mapping[str, np.ndarray]],
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        tname: str,
    ) -> Optional[_ActiveDeathBurst]:
        prev_pdata = prev_state.get(tname)
        if not prev_pdata:
            return None
        prev_pos = np.asarray(prev_pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
        prev_alive = np.asarray(prev_pdata.get("alive", np.zeros((prev_pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
        if prev_pos.shape[0] == 0 or not np.any(prev_alive):
            return None
        prev_life_id = np.asarray(
            prev_pdata.get("life_id", np.full((prev_pos.shape[0],), -1, dtype=np.int32)),
        ).reshape(-1)

        pdata = pop_state.get(tname, {})
        curr_pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
        curr_alive = np.asarray(pdata.get("alive", np.zeros((curr_pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
        curr_life_id = np.asarray(
            pdata.get("life_id", np.full((curr_pos.shape[0],), -1, dtype=np.int32)),
        ).reshape(-1)
        present_life_ids = curr_life_id[curr_alive] if curr_life_id.shape[0] == curr_alive.shape[0] else np.zeros((0,), dtype=np.int32)

        disappeared = prev_alive & (prev_life_id >= 0)
        if present_life_ids.size > 0:
            disappeared &= ~np.isin(prev_life_id, present_life_ids, assume_unique=False)

        suppress = self._aligned_bool_mask(pdata.get("differentiate_parent"), prev_alive.shape[0])
        disappeared &= ~suppress
        if not np.any(disappeared):
            return None

        centers = self._world_to_px(prev_pos[disappeared]).astype(np.float32, copy=False)
        radii = np.full((centers.shape[0],), self._body_radius_px(tname), dtype=np.float32)
        return _ActiveDeathBurst(tname=tname, centers=centers, radii=radii, stage=0)

    def _pack_death_burst_primitives(
        self,
        tname: str,
        centers: np.ndarray,
        radii: np.ndarray,
        stage: int,
    ) -> np.ndarray:
        if centers.size == 0 or radii.size == 0:
            return np.zeros((0, 8), dtype=np.float32)
        stage_idx = int(np.clip(stage, 0, len(DEATH_BURST_RADIUS_SCALES) - 1))
        color = self.agent_type_colors.get(tname, np.array((210, 210, 220), dtype=np.float32))
        colors = np.repeat(color[None, :], centers.shape[0], axis=0)
        outer = np.asarray(radii, dtype=np.float32) * float(DEATH_BURST_RADIUS_SCALES[stage_idx])
        alpha = float(DEATH_BURST_ALPHAS[stage_idx])
        if self.config.agents.body_alpha_override is not None:
            reference = float(self.config.agents.body_alpha_reference or 0.0)
            if reference <= 0.0:
                alpha = 0.0
            else:
                alpha *= float(self.config.agents.body_alpha) / reference
        alphas = np.full((centers.shape[0],), alpha, dtype=np.float32)
        return self._pack_circle_primitives(centers, outer, colors, alphas)

    def _prepare_frame_contexts(
        self,
        states: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
    ) -> List[_RenderFrameContext]:
        contexts: List[_RenderFrameContext] = []
        active_birth_fades: List[_ActiveBirthFade] = []
        active_bursts: List[_ActiveDeathBurst] = []
        prev_state: Optional[Mapping[str, Mapping[str, np.ndarray]]] = None

        for pop_state in states:
            context = self._empty_frame_context(pop_state)
            next_birth_fades: List[_ActiveBirthFade] = []
            for tname in self.spec.agent_types:
                pdata = pop_state.get(tname, {})
                birth_mix = context.birth_alpha_mix[tname]
                count = birth_mix.shape[0]
                if count <= 0:
                    continue
                alive = np.asarray(pdata.get("alive", np.zeros((count,), dtype=bool))).astype(bool).reshape(-1)
                life_id = np.asarray(
                    pdata.get("life_id", np.full((count,), -1, dtype=np.int32)),
                ).reshape(-1)
                for fade in active_birth_fades:
                    if fade.tname != tname:
                        continue
                    stage_idx = int(np.clip(fade.stage, 0, len(BIRTH_ALPHA_MIXES) - 1))
                    fade_mask = alive & np.isin(life_id, fade.life_ids, assume_unique=False)
                    if np.any(fade_mask):
                        birth_mix[fade_mask] = np.maximum(birth_mix[fade_mask], float(BIRTH_ALPHA_MIXES[stage_idx]))
                    if fade.stage + 1 < len(BIRTH_ALPHA_MIXES):
                        next_birth_fades.append(
                            _ActiveBirthFade(
                                tname=fade.tname,
                                life_ids=fade.life_ids,
                                stage=fade.stage + 1,
                            )
                        )
                current_birth_life_ids = self._birth_fade_life_ids(pdata)
                if current_birth_life_ids.size > 0:
                    birth_mask = alive & np.isin(life_id, current_birth_life_ids, assume_unique=False)
                    if np.any(birth_mask):
                        birth_mix[birth_mask] = np.maximum(birth_mix[birth_mask], float(BIRTH_ALPHA_MIXES[0]))
                    if len(BIRTH_ALPHA_MIXES) > 1:
                        next_birth_fades.append(
                            _ActiveBirthFade(
                                tname=tname,
                                life_ids=current_birth_life_ids,
                                stage=1,
                            )
                        )
                context.birth_alpha_mix[tname] = birth_mix
            active_birth_fades = next_birth_fades

            if prev_state is not None:
                for tname in self.spec.agent_types:
                    burst = self._detect_death_bursts(prev_state, pop_state, tname)
                    if burst is not None:
                        active_bursts.append(burst)

            if active_bursts:
                for burst in active_bursts:
                    batch = self._pack_death_burst_primitives(
                        burst.tname,
                        burst.centers,
                        burst.radii,
                        burst.stage,
                    )
                    if batch.shape[0] > 0:
                        context.death_burst_batches.append(batch)
                next_active: List[_ActiveDeathBurst] = []
                for burst in active_bursts:
                    next_stage = burst.stage + 1
                    if next_stage < len(DEATH_BURST_RADIUS_SCALES):
                        next_active.append(
                            _ActiveDeathBurst(
                                tname=burst.tname,
                                centers=burst.centers,
                                radii=burst.radii,
                                stage=next_stage,
                            )
                        )
                active_bursts = next_active

            contexts.append(context)
            prev_state = pop_state

        return contexts

    def frames_from_trajectory(
        self,
        states: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        biochem: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        fields: Sequence[Optional[np.ndarray]],
        highlight_series: Optional[Mapping[str, np.ndarray]] = None,
    ) -> List[np.ndarray]:
        return list(self.iter_frames_from_trajectory(states, biochem, fields, highlight_series=highlight_series))

    def iter_frames_from_trajectory(
        self,
        states: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        biochem: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        fields: Sequence[Optional[np.ndarray]],
        highlight_series: Optional[Mapping[str, np.ndarray]] = None,
    ) -> Iterator[np.ndarray]:
        if self.backend_active == "wgpu" and self._wgpu_compositor is not None:
            yield from self._iter_frames_from_trajectory_wgpu_pipelined(states, biochem, fields, highlight_series=highlight_series)
            return

        self._prepare_field_scale(fields)
        self._prepare_signal_scales(states, biochem)
        frame_contexts = self._prepare_frame_contexts(states)

        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]] = {
            t: deque(maxlen=max(1, self.config.agents.trail_length)) for t in self.spec.agent_types
        }

        for t_idx, (pop_state, biochem_state, field_state) in enumerate(zip(states, biochem, fields)):
            frame = self.render_frame(
                pop_state,
                biochem_state,
                field_state,
                t=t_idx,
                trail_histories=trail_histories,
                highlight_series=highlight_series,
                frame_context=frame_contexts[t_idx],
            )
            yield frame

    def _iter_frames_from_trajectory_wgpu_pipelined(
        self,
        states: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        biochem: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        fields: Sequence[Optional[np.ndarray]],
        highlight_series: Optional[Mapping[str, np.ndarray]] = None,
    ) -> Iterator[np.ndarray]:
        if self._wgpu_compositor is None:
            return
        self._prepare_field_scale(fields)
        self._prepare_signal_scales(states, biochem)
        frame_contexts = self._prepare_frame_contexts(states)
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]] = {
            t: deque(maxlen=max(1, self.config.agents.trail_length)) for t in self.spec.agent_types
        }
        pending_meta: Deque[Tuple[int, Optional[np.ndarray]]] = deque()
        top = np.asarray(self.config.style.background_color_top, dtype=np.float32) / 255.0
        bottom = np.asarray(self.config.style.background_color_bottom, dtype=np.float32) / 255.0
        for t_idx, (pop_state, biochem_state, field_state) in enumerate(zip(states, biochem, fields)):
            if self.config.layers.trails:
                self._update_trail_histories(pop_state, trail_histories)
            field_layers, field_colors, field_los, field_his, field_gammas = self._collect_field_layers(field_state)
            circles = self._collect_circle_overlays(
                pop_state,
                biochem_state,
                trail_histories,
                frame_context=frame_contexts[t_idx],
            )
            vectors = self._collect_velocity_vector_entries(pop_state) if self.config.layers.velocity_vectors else np.zeros((0, 4), dtype=np.float32)
            labels = self._collect_label_entries(pop_state) if self.config.layers.labels else np.zeros((0, 3), dtype=np.float32)
            highlights = self._collect_highlight_entries(pop_state) if self.config.layers.highlight else np.zeros((0, 7), dtype=np.float32)
            self._wgpu_compositor.submit(
                width=self.width,
                height=self.height,
                bg_top=top,
                bg_bottom=bottom,
                field_layers=field_layers,
                field_colors=field_colors,
                field_los=field_los,
                field_his=field_his,
                field_gammas=field_gammas,
                field_alpha=float(self.config.fields.alpha) if self.config.layers.fields else 0.0,
                field_rgb_scale=self._field_blend_scale(),
                circles=circles,
                vectors=vectors,
                labels=labels,
                highlights=highlights,
                smooth_enabled=bool(self.config.fields.smooth_pass),
                smooth_strength=float(self.config.fields.smooth_strength),
            )
            pending_meta.append((t_idx, field_state))
            rgba = self._wgpu_compositor.collect(block=False)
            if rgba is None:
                continue
            frame_t, frame_fields = pending_meta.popleft()
            yield self._compose_frame_from_world_rgba(rgba, fields=frame_fields, t=frame_t, highlight_series=highlight_series)

        for rgba in self._wgpu_compositor.drain():
            frame_t, frame_fields = pending_meta.popleft()
            yield self._compose_frame_from_world_rgba(rgba, fields=frame_fields, t=frame_t, highlight_series=highlight_series)

    def _compose_frame_from_world_rgba(
        self,
        rgba: np.ndarray,
        *,
        fields: Optional[np.ndarray],
        t: int,
        highlight_series: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        dash_enabled = self.config.layers.dashboard and self.config.dashboard.enabled and highlight_series is not None
        dash_width = int(self.config.dashboard.width if self.config.dashboard.width > 0 else self.spec.dashboard_width)
        canvas_w = self.width + (dash_width if dash_enabled else 0)
        if not dash_enabled:
            if self.config.layers.field_contours:
                self._draw_field_contours(rgba, fields)
            return rgba
        canvas = np.zeros((self.height, canvas_w, 4), dtype=np.uint8)
        world = canvas[:, : self.width, :]
        world[:] = rgba
        if self.config.layers.field_contours:
            self._draw_field_contours(world, fields)
        if dash_enabled:
            self._draw_dashboard(canvas[:, self.width :, :], highlight_series, t)
        return canvas

    def write_movie(
        self,
        frames: Sequence[np.ndarray],
        path: str,
        fps: int = 24,
        codec: str = "libx264",
        crf: int = 20,
        bitrate: Optional[str] = None,
    ) -> int:
        return self.write_movie_stream(iter(frames), path, fps=fps, codec=codec, crf=crf, bitrate=bitrate)

    def write_movie_stream(
        self,
        frame_iter: Iterable[np.ndarray],
        path: str,
        fps: int = 24,
        codec: str = "libx264",
        crf: int = 20,
        bitrate: Optional[str] = None,
    ) -> int:
        import imageio.v2 as imageio

        ffmpeg_params = ["-crf", str(int(crf))]
        writer = imageio.get_writer(
            path,
            format="FFMPEG",
            mode="I",
            fps=int(fps),
            codec=codec,
            bitrate=bitrate,
            macro_block_size=1,
            ffmpeg_params=ffmpeg_params,
        )

        count = 0
        try:
            for frame in frame_iter:
                if frame.ndim != 3 or frame.shape[2] not in (3, 4):
                    raise ValueError("Each frame must have shape [H, W, 3 or 4].")
                writer.append_data(frame[..., :3])
                count += 1
        finally:
            writer.close()
        return count

    def render_frame(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        biochem_state: Mapping[str, Mapping[str, np.ndarray]],
        fields: Optional[np.ndarray],
        *,
        t: int,
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
        highlight_series: Optional[Mapping[str, np.ndarray]] = None,
        frame_context: Optional[_RenderFrameContext] = None,
    ) -> np.ndarray:
        dash_enabled = self.config.layers.dashboard and self.config.dashboard.enabled and highlight_series is not None
        dash_width = int(self.config.dashboard.width if self.config.dashboard.width > 0 else self.spec.dashboard_width)
        canvas_w = self.width + (dash_width if dash_enabled else 0)

        canvas = np.zeros((self.height, canvas_w, 4), dtype=np.uint8)
        world = canvas[:, : self.width, :]

        use_wgpu = self.backend_active == "wgpu" and self._wgpu_compositor is not None
        if use_wgpu:
            self._render_world_wgpu(world, pop_state, biochem_state, fields, trail_histories, frame_context=frame_context)
            if self.config.layers.field_contours:
                self._draw_field_contours(world, fields)
        else:
            self._render_world_cpu(world, pop_state, biochem_state, fields, trail_histories, frame_context=frame_context)
            if self.config.layers.velocity_vectors:
                self._overlay_velocity_vectors(world, pop_state)
            if self.config.layers.labels:
                self._overlay_labels(world, pop_state)
            if self.config.layers.highlight:
                self._draw_highlight(world, pop_state)

        if dash_enabled:
            self._draw_dashboard(canvas[:, self.width :, :], highlight_series, t)

        return canvas

    def _render_world_cpu(
        self,
        world: np.ndarray,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        biochem_state: Mapping[str, Mapping[str, np.ndarray]],
        fields: Optional[np.ndarray],
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
        *,
        frame_context: Optional[_RenderFrameContext] = None,
    ) -> None:
        if self.config.layers.background:
            self._draw_background(world)

        prepared_fields = None
        if self.config.layers.fields or self.config.layers.field_contours:
            prepared_fields = self._prepare_cpu_fields(fields, world.shape[0], world.shape[1])
        if self.config.layers.fields:
            self._draw_fields(world, fields, prepared=prepared_fields)

        if self.config.layers.field_contours:
            self._draw_field_contours(world, fields, prepared=prepared_fields)

        if self.config.layers.trails:
            self._update_trail_histories(pop_state, trail_histories)

        circles = self._collect_circle_overlays(
            pop_state,
            biochem_state,
            trail_histories,
            frame_context=frame_context,
        )
        self._draw_packed_circles(world, circles)

    def _render_world_wgpu(
        self,
        world: np.ndarray,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        biochem_state: Mapping[str, Mapping[str, np.ndarray]],
        fields: Optional[np.ndarray],
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
        *,
        frame_context: Optional[_RenderFrameContext] = None,
    ) -> None:
        if self._wgpu_compositor is None:
            self._render_world_cpu(
                world,
                pop_state,
                biochem_state,
                fields,
                trail_histories,
                frame_context=frame_context,
            )
            return

        if self.config.layers.trails:
            self._update_trail_histories(pop_state, trail_histories)

        field_layers, field_colors, field_los, field_his, field_gammas = self._collect_field_layers(fields)
        circles = self._collect_circle_overlays(
            pop_state,
            biochem_state,
            trail_histories,
            frame_context=frame_context,
        )
        vectors = self._collect_velocity_vector_entries(pop_state) if self.config.layers.velocity_vectors else np.zeros((0, 4), dtype=np.float32)
        labels = self._collect_label_entries(pop_state) if self.config.layers.labels else np.zeros((0, 3), dtype=np.float32)
        highlights = self._collect_highlight_entries(pop_state) if self.config.layers.highlight else np.zeros((0, 7), dtype=np.float32)
        top = np.asarray(self.config.style.background_color_top, dtype=np.float32) / 255.0
        bottom = np.asarray(self.config.style.background_color_bottom, dtype=np.float32) / 255.0

        rgba = self._wgpu_compositor.render(
            width=self.width,
            height=self.height,
            bg_top=top,
            bg_bottom=bottom,
            field_layers=field_layers,
            field_colors=field_colors,
            field_los=field_los,
            field_his=field_his,
            field_gammas=field_gammas,
            field_alpha=float(self.config.fields.alpha) if self.config.layers.fields else 0.0,
            field_rgb_scale=self._field_blend_scale(),
            circles=circles,
            vectors=vectors,
            labels=labels,
            highlights=highlights,
            smooth_enabled=bool(self.config.fields.smooth_pass),
            smooth_strength=float(self.config.fields.smooth_strength),
        )
        world[:] = rgba

    def _overlay_velocity_vectors(
        self,
        img: np.ndarray,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> None:
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            vel = np.asarray(pdata.get("vel", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or vel.shape[0] == 0 or not np.any(alive):
                continue
            centers = self._world_to_px(pos)[alive]
            velocities = vel[alive]
            self._draw_velocity_vectors(img, centers, velocities)

    def _overlay_labels(
        self,
        img: np.ndarray,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> None:
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or not np.any(alive):
                continue
            centers = self._world_to_px(pos)
            for idx in np.nonzero(alive)[0]:
                self._draw_label(img, centers[idx], int(idx))

    def _update_trail_histories(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
    ) -> None:
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0:
                trail_histories[tname].append((np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)))
                continue
            centers = self._world_to_px(pos)
            trail_histories[tname].append((centers, alive))

    def _collect_field_layers(
        self, fields: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.config.layers.fields or fields is None or getattr(fields, "size", 0) == 0:
            return (
                np.zeros((0, 1, 1), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        arr = np.asarray(fields)
        if arr.ndim not in (2, 3):
            return (
                np.zeros((0, 1, 1), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )

        layers: List[np.ndarray] = []
        colors: List[np.ndarray] = []
        los: List[float] = []
        his: List[float] = []
        gammas: List[float] = []
        gamma = max(1e-4, float(self.config.fields.gamma))
        target_shape: Optional[Tuple[int, int]] = None
        for ii, fidx in enumerate(self._field_indices):
            if fidx >= arr.shape[0]:
                continue
            raw = np.asarray(arr[fidx], dtype=np.float32)
            channel = raw[None, :] if raw.ndim == 1 else raw
            if channel.ndim != 2:
                continue
            if target_shape is None:
                target_shape = (int(channel.shape[0]), int(channel.shape[1]))
            if (int(channel.shape[0]), int(channel.shape[1])) != target_shape:
                channel = self._resample_field(channel, target_shape[0], target_shape[1])
            lo, hi, _has_finite = self._field_norm_bounds(channel, ii)
            channel_safe = np.nan_to_num(np.asarray(channel, dtype=np.float32), nan=lo, posinf=hi, neginf=lo)
            layers.append(channel_safe.astype(np.float32))
            colors.append((self._field_color(ii, fidx) / 255.0).astype(np.float32))
            los.append(float(lo))
            his.append(float(hi))
            gammas.append(float(gamma))

        if not layers:
            return (
                np.zeros((0, 1, 1), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        return (
            np.stack(layers, axis=0),
            np.stack(colors, axis=0),
            np.asarray(los, dtype=np.float32),
            np.asarray(his, dtype=np.float32),
            np.asarray(gammas, dtype=np.float32),
        )

    def _collect_circle_overlays(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        biochem_state: Mapping[str, Mapping[str, np.ndarray]],
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
        *,
        frame_context: Optional[_RenderFrameContext] = None,
    ) -> np.ndarray:
        circle_batches: List[np.ndarray] = []

        if self.config.layers.trails:
            trails = self._collect_trail_circles(
                pop_state,
                trail_histories,
                frame_context=frame_context,
            )
            if trails:
                circle_batches.extend(trails)

        if pop_state is None:
            self._frame_ligand_scale = None
            return np.zeros((0, 8), dtype=np.float32)
        if biochem_state is None:
            biochem_state = {}
        self._prepare_frame_ligand_scale(pop_state, biochem_state)

        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            bdata = biochem_state.get(tname, {})

            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            if pos.shape[0] == 0:
                continue
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if not np.any(alive):
                continue

            birth_alpha_mix = self._aligned_float_scale(
                None if frame_context is None else frame_context.birth_alpha_mix.get(tname),
                alive.shape[0],
                fill=0.0,
            )
            centers_all = self._world_to_px(pos)
            alive_idx = np.nonzero(alive)[0]
            centers = centers_all[alive_idx]
            body_radius = self._body_radius_px(tname)
            body_radii = np.full((centers.shape[0],), body_radius, dtype=np.float32)
            contact_radius = self._contact_radius_px(tname)
            body_color = self.agent_type_colors.get(tname, np.array((210, 210, 220), dtype=np.float32))
            contact_radii = np.full((centers.shape[0],), contact_radius, dtype=np.float32)
            mutant_mask = self._mutation_highlight_mask(pdata, alive.shape[0])[alive_idx]

            if self.config.layers.agent_bodies and centers.shape[0] > 0:
                color_arr = np.repeat(body_color[None, :], centers.shape[0], axis=0)
                color_arr = self._tint_mutant_colors(color_arr, mutant_mask)
                base_alpha = _clamp01(self.config.agents.body_alpha)
                body_alpha = self._apply_birth_alpha(base_alpha, birth_alpha_mix[alive_idx])
                circle_batches.append(self._pack_circle_primitives(centers, body_radii, color_arr, body_alpha))

                nucleus_colors = color_arr * NUCLEUS_COLOR_SCALE
                nucleus_base_alpha = (
                    base_alpha
                    if self.config.agents.body_alpha_override is not None
                    else base_alpha * NUCLEUS_ALPHA_FRAC
                )
                nucleus_alpha = self._apply_birth_alpha(nucleus_base_alpha, birth_alpha_mix[alive_idx])
                nucleus_radii = body_radii * NUCLEUS_RADIUS_FRAC
                circle_batches.append(self._pack_circle_primitives(centers, nucleus_radii, nucleus_colors, nucleus_alpha))

            if self.config.layers.contact_rings and centers.shape[0] > 0:
                color_arr = np.repeat(body_color[None, :], centers.shape[0], axis=0)
                color_arr = self._tint_mutant_colors(color_arr, mutant_mask)
                outline_alpha = np.full((centers.shape[0],), _clamp01(self.config.agents.outline_alpha), dtype=np.float32)
                thickness = float(max(0.5, self.config.agents.body_ring_thickness))
                inner = np.maximum(0.05, contact_radii - thickness)
                inner_frac = inner / np.maximum(contact_radii, 1e-6)
                circle_batches.append(
                    self._pack_circle_primitives(
                        centers,
                        contact_radii,
                        color_arr,
                        outline_alpha,
                        inner_fracs=inner_frac,
                    )
                )

            if self.config.layers.ligands and alive_idx.shape[0] > 0:
                surf = bdata.get("surf")
                if surf is not None:
                    surf_arr = np.asarray(surf)
                    if surf_arr.ndim == 2 and surf_arr.shape[0] >= np.max(alive_idx) + 1 and surf_arr.shape[1] > 0:
                        ligand_batches = self._collect_ligand_circles(
                            tname,
                            centers,
                            body_radii,
                            surf_arr[alive_idx],
                        )
                        if ligand_batches:
                            circle_batches.extend(ligand_batches)

            if self.config.layers.receptors and alive_idx.shape[0] > 0:
                rec = bdata.get("rec")
                rec_act = bdata.get("rec_act")
                if rec is not None:
                    rec_arr = np.asarray(rec)
                    rec_act_arr = np.asarray(rec_act) if rec_act is not None else None
                    if rec_arr.ndim == 2 and rec_arr.shape[0] >= np.max(alive_idx) + 1 and rec_arr.shape[1] > 0:
                        receptor_batches = self._collect_receptor_circles(
                            tname,
                            centers,
                            body_radii,
                            rec_arr[alive_idx],
                            rec_act_arr,
                            alive_idx,
                        )
                        if receptor_batches:
                            circle_batches.extend(receptor_batches)

        if (
            self.config.layers.agent_bodies
            and frame_context is not None
            and frame_context.death_burst_batches
        ):
            circle_batches.extend(frame_context.death_burst_batches)

        if not circle_batches:
            return np.zeros((0, 8), dtype=np.float32)
        return self._merge_circle_batches(circle_batches)

    def _collect_trail_circles(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
        *,
        frame_context: Optional[_RenderFrameContext] = None,
    ) -> List[np.ndarray]:
        del frame_context
        circles: List[np.ndarray] = []
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or not np.any(alive):
                continue
            color = self.agent_type_colors.get(tname, np.array((220, 220, 220), dtype=np.float32))
            history = list(trail_histories[tname])
            n_agents = pos.shape[0]
            for hist_idx, (hist_centers, hist_alive) in enumerate(history):
                if hist_centers.shape[0] != n_agents or hist_alive.shape[0] != n_agents:
                    continue
                age = len(history) - hist_idx
                age_factor = 1.0 - (age / (len(history) + 1.0))
                alpha = self.config.agents.trail_alpha * age_factor
                if alpha <= 0.0:
                    continue
                mask = hist_alive & alive
                if not np.any(mask):
                    continue
                draw_centers = hist_centers[mask]
                draw_radii = np.full((draw_centers.shape[0],), 1.8, dtype=np.float32)
                draw_colors = np.repeat(color[None, :], draw_centers.shape[0], axis=0)
                draw_alpha = np.full((draw_centers.shape[0],), float(alpha), dtype=np.float32)
                circles.append(self._pack_circle_primitives(draw_centers, draw_radii, draw_colors, draw_alpha))
        return circles

    def _collect_ligand_circles(
        self,
        tname: str,
        centers: np.ndarray,
        radii: np.ndarray,
        surf: np.ndarray,
    ) -> List[np.ndarray]:
        surf, visible_idx = self._filter_surface_ligands(tname, surf)
        n_agents, n_channels = surf.shape
        if n_channels == 0 or n_agents == 0:
            return []
        colors = self.surface_colors[tname]
        ann_scale = float(self.config.agents.annotation_scale)
        surf_norm = self._normalize_signal_channels(surf, tname, kind="ligand")
        angles = 2.0 * np.pi * np.arange(n_channels) / n_channels
        directions = np.stack([np.sin(angles), np.cos(angles)], axis=-1)
        ring = radii * (1.05 * ann_scale)
        children = centers[:, None, :] + directions[None, :, :] * ring[:, None, None]
        dots = (ann_scale * self.config.agents.ligand_radius_frac * radii)[:, None] * self._signal_radius_factors(surf_norm)
        palette_idx = visible_idx.astype(np.int32, copy=False) % max(1, len(colors))
        draw_colors = np.broadcast_to(colors[palette_idx], (n_agents, n_channels, 3))
        # Flatten in agent-major order, preserving the previous painter order.
        return [self._pack_circle_primitives(
            children.reshape(-1, 2), dots.reshape(-1), draw_colors.reshape(-1, 3),
            np.full((n_agents * n_channels,), 0.68, dtype=np.float32),
        )]

    def _collect_receptor_circles(
        self,
        tname: str,
        centers: np.ndarray,
        radii: np.ndarray,
        rec: np.ndarray,
        rec_act: Optional[np.ndarray],
        alive_idx: np.ndarray,
    ) -> List[np.ndarray]:
        n_agents, n_channels = rec.shape
        if n_channels == 0 or n_agents == 0:
            return []
        colors = self.receptor_colors[tname]
        ann_scale = float(self.config.agents.annotation_scale)
        rec_norm = self._normalize_signal_channels(rec, tname, kind="receptor")
        acts = np.zeros((n_agents, n_channels), dtype=np.float32)
        if rec_act is not None and rec_act.ndim in (2, 3) and rec_act.shape[1] == n_channels:
            valid = alive_idx < rec_act.shape[0]
            selected = rec_act[alive_idx[valid]]
            selected = np.linalg.norm(selected, axis=-1) if rec_act.ndim == 3 else selected
            acts = np.zeros((n_agents, n_channels), dtype=selected.dtype)
            acts[valid] = selected
        angles = 2.0 * np.pi * np.arange(n_channels) / n_channels + np.pi / n_channels
        directions = np.stack([np.sin(angles), np.cos(angles)], axis=-1)
        ring = radii * (1.35 * ann_scale)
        children = centers[:, None, :] + directions[None, :, :] * ring[:, None, None]
        dots = (ann_scale * self.config.agents.receptor_radius_frac * radii)[:, None] * self._signal_radius_factors(rec_norm)
        alpha = 0.2 + (self.config.agents.rec_alpha_scale - 0.2) * np.clip(acts, 0.0, 1.0)
        palette_idx = np.arange(n_channels, dtype=np.int32) % max(1, len(colors))
        draw_colors = np.broadcast_to(colors[palette_idx], (n_agents, n_channels, 3))
        return [self._pack_circle_primitives(
            children.reshape(-1, 2), dots.reshape(-1), draw_colors.reshape(-1, 3),
            alpha.reshape(-1),
        )]

    @staticmethod
    def _pack_circle_primitives(
        centers: np.ndarray,
        radii: np.ndarray,
        colors: np.ndarray,
        alphas: np.ndarray,
        inner_fracs: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        centers = np.asarray(centers, dtype=np.float32)
        if centers.size == 0:
            return np.zeros((0, 8), dtype=np.float32)
        radii = np.asarray(radii, dtype=np.float32).reshape(-1)
        colors = np.asarray(colors, dtype=np.float32)
        alphas = np.asarray(alphas, dtype=np.float32).reshape(-1)
        if inner_fracs is None:
            inner_fracs_arr = np.zeros((centers.shape[0],), dtype=np.float32)
        else:
            inner_fracs_arr = np.asarray(inner_fracs, dtype=np.float32).reshape(-1)
        if centers.shape[0] != radii.shape[0] or centers.shape[0] != colors.shape[0] or centers.shape[0] != alphas.shape[0]:
            raise ValueError("Circle primitive arrays must share the same leading dimension.")
        if centers.shape[0] != inner_fracs_arr.shape[0]:
            raise ValueError("inner_fracs must share the same leading dimension as circles.")
        color_f = colors / 255.0
        packed = np.concatenate(
            [
                centers[:, :2],
                radii[:, None],
                alphas[:, None],
                color_f[:, :3],
                inner_fracs_arr[:, None],
            ],
            axis=1,
        )
        return np.ascontiguousarray(packed, dtype=np.float32)

    def _merge_circle_batches(self, batches: Sequence[np.ndarray]) -> np.ndarray:
        total = int(sum(int(batch.shape[0]) for batch in batches if batch.ndim == 2 and batch.shape[1] >= 8))
        if total <= 0:
            return np.zeros((0, 8), dtype=np.float32)
        if self._circle_batch_scratch.shape[0] < total:
            cap = 1
            while cap < total:
                cap *= 2
            self._circle_batch_scratch = np.zeros((cap, 8), dtype=np.float32)
        offset = 0
        for batch in batches:
            if batch.ndim != 2 or batch.shape[0] == 0:
                continue
            n = int(batch.shape[0])
            self._circle_batch_scratch[offset : offset + n, :] = batch[:, :8]
            offset += n
        return np.ascontiguousarray(self._circle_batch_scratch[:offset, :], dtype=np.float32)

    def _collect_velocity_vector_entries(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> np.ndarray:
        entries: List[np.ndarray] = []
        scale = float(self.config.agents.vector_scale)
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            vel = np.asarray(pdata.get("vel", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or vel.shape[0] == 0 or not np.any(alive):
                continue
            centers = self._world_to_px(pos)[alive]
            velocities = vel[alive]
            dy = velocities[:, 0] * scale
            dx = velocities[:, 1] * scale if velocities.shape[1] > 1 else np.zeros((velocities.shape[0],), dtype=np.float32)
            entries.append(np.stack([centers[:, 0], centers[:, 1], dy, dx], axis=1).astype(np.float32))
        if not entries:
            return np.zeros((0, 4), dtype=np.float32)
        return np.concatenate(entries, axis=0).astype(np.float32, copy=False)

    def _collect_label_entries(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> np.ndarray:
        entries: List[np.ndarray] = []
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or not np.any(alive):
                continue
            centers = self._world_to_px(pos)
            alive_idx = np.nonzero(alive)[0]
            top_y = np.round(centers[alive_idx, 0]).astype(np.float32) - 10.0
            top_x = np.round(centers[alive_idx, 1]).astype(np.float32) + 8.0
            labels = alive_idx.astype(np.float32)
            entries.append(np.stack([top_y, top_x, labels], axis=1).astype(np.float32))
        if not entries:
            return np.zeros((0, 3), dtype=np.float32)
        return np.concatenate(entries, axis=0).astype(np.float32, copy=False)

    def _collect_highlight_entries(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> np.ndarray:
        target = self.config.highlight_agent or self.spec.highlight_agent
        parsed = _parse_highlight_agent(target)
        if parsed is None:
            return np.zeros((0, 7), dtype=np.float32)
        tname, idx = parsed
        pdata = pop_state.get(tname)
        if not pdata:
            return np.zeros((0, 7), dtype=np.float32)
        pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
        alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool)
        if idx < 0 or idx >= pos.shape[0] or not alive[idx]:
            return np.zeros((0, 7), dtype=np.float32)
        center = self._world_to_px(pos[idx : idx + 1])[0]
        color = np.asarray(self.config.style.highlight_color, dtype=np.float32) / 255.0
        return np.array(
            [[center[0], center[1], float(self.config.agents.max_radius + 4.0), 0.95, color[0], color[1], color[2]]],
            dtype=np.float32,
        )

    def _line_to_circle_primitives(
        self,
        start: np.ndarray,
        end: np.ndarray,
        *,
        color: np.ndarray,
        alpha: float,
        radius: float = 0.9,
        step_px: float = 1.0,
    ) -> np.ndarray:
        start = np.asarray(start, dtype=np.float32).reshape(2)
        end = np.asarray(end, dtype=np.float32).reshape(2)
        delta = end - start
        dist = float(np.linalg.norm(delta))
        if dist <= 1e-6:
            centers = start[None, :]
        else:
            n = max(2, int(np.ceil(dist / max(0.25, float(step_px)))) + 1)
            t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
            centers = start[None, :] + t * delta[None, :]

        radii = np.full((centers.shape[0],), float(max(0.2, radius)), dtype=np.float32)
        colors = np.repeat(np.asarray(color, dtype=np.float32).reshape(1, 3), centers.shape[0], axis=0)
        alphas = np.full((centers.shape[0],), float(_clamp01(alpha)), dtype=np.float32)
        return self._pack_circle_primitives(centers, radii, colors, alphas)

    def _collect_velocity_vector_circles(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> List[np.ndarray]:
        batches: List[np.ndarray] = []
        color = np.array((245.0, 245.0, 245.0), dtype=np.float32)
        scale = float(self.config.agents.vector_scale)
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            vel = np.asarray(pdata.get("vel", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or vel.shape[0] == 0 or not np.any(alive):
                continue

            centers = self._world_to_px(pos)[alive]
            velocities = vel[alive]
            for center, vec in zip(centers, velocities):
                dy = float(vec[0]) * scale
                dx = float(vec[1] if vec.shape[0] > 1 else 0.0) * scale
                start = center.astype(np.float32)
                end = np.array((center[0] + dy, center[1] + dx), dtype=np.float32)
                batches.append(
                    self._line_to_circle_primitives(
                        start,
                        end,
                        color=color,
                        alpha=0.92,
                        radius=0.7,
                        step_px=0.9,
                    )
                )

                vec_dir = end - start
                vec_norm = float(np.linalg.norm(vec_dir))
                if vec_norm <= 1e-6:
                    continue
                vec_unit = vec_dir / vec_norm
                ortho = np.array((-vec_unit[1], vec_unit[0]), dtype=np.float32)
                head_len = min(5.0, max(2.2, vec_norm * 0.3))
                wing_scale = head_len * 0.45
                stem = end - vec_unit * head_len
                left = stem + ortho * wing_scale
                right = stem - ortho * wing_scale
                batches.append(
                    self._line_to_circle_primitives(
                        end,
                        left,
                        color=color,
                        alpha=0.92,
                        radius=0.65,
                        step_px=0.8,
                    )
                )
                batches.append(
                    self._line_to_circle_primitives(
                        end,
                        right,
                        color=color,
                        alpha=0.92,
                        radius=0.65,
                        step_px=0.8,
                    )
                )
        return batches

    def _digit_to_circle_primitives(
        self,
        top_left: Tuple[int, int],
        digit: int,
        color: np.ndarray,
    ) -> List[np.ndarray]:
        seg = _DIGIT_SEGMENTS.get(int(digit), _DIGIT_SEGMENTS[0])
        y, x = top_left
        segment_lines = (
            ((y, x), (y, x + 4)),
            ((y, x), (y + 3, x)),
            ((y, x + 4), (y + 3, x + 4)),
            ((y + 3, x), (y + 3, x + 4)),
            ((y + 3, x), (y + 6, x)),
            ((y + 3, x + 4), (y + 6, x + 4)),
            ((y + 6, x), (y + 6, x + 4)),
        )
        out: List[np.ndarray] = []
        for enabled, (p1, p2) in zip(seg, segment_lines):
            if not enabled:
                continue
            out.append(
                self._line_to_circle_primitives(
                    np.array((float(p1[0]), float(p1[1])), dtype=np.float32),
                    np.array((float(p2[0]), float(p2[1])), dtype=np.float32),
                    color=color,
                    alpha=0.96,
                    radius=0.55,
                    step_px=0.7,
                )
            )
        return out

    def _collect_label_circles(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> List[np.ndarray]:
        batches: List[np.ndarray] = []
        color = np.array((240.0, 240.0, 240.0), dtype=np.float32)
        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0 or not np.any(alive):
                continue
            centers = self._world_to_px(pos)
            for idx in np.nonzero(alive)[0]:
                y = int(round(float(centers[idx, 0]))) - 10
                x = int(round(float(centers[idx, 1]))) + 8
                tens = (int(idx) // 10) % 10
                ones = int(idx) % 10
                batches.extend(self._digit_to_circle_primitives((y, x), tens, color))
                batches.extend(self._digit_to_circle_primitives((y, x + 8), ones, color))
        return batches

    def _ring_to_circle_primitives(
        self,
        center: np.ndarray,
        radius: float,
        *,
        color: np.ndarray,
        alpha: float,
        ring_dot_radius: float = 1.0,
        spacing_px: float = 1.2,
    ) -> np.ndarray:
        center = np.asarray(center, dtype=np.float32).reshape(2)
        radius = float(max(0.0, radius))
        circumference = max(1.0, 2.0 * np.pi * radius)
        n = max(12, int(np.ceil(circumference / max(0.5, spacing_px))))
        angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=np.float32)
        offsets = np.stack((np.sin(angles), np.cos(angles)), axis=1) * radius
        centers = center[None, :] + offsets
        radii = np.full((n,), float(max(0.4, ring_dot_radius)), dtype=np.float32)
        colors = np.repeat(np.asarray(color, dtype=np.float32).reshape(1, 3), n, axis=0)
        alphas = np.full((n,), float(_clamp01(alpha)), dtype=np.float32)
        return self._pack_circle_primitives(centers, radii, colors, alphas)

    def _collect_highlight_circles(
        self,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> Optional[np.ndarray]:
        target = self.config.highlight_agent or self.spec.highlight_agent
        parsed = _parse_highlight_agent(target)
        if parsed is None:
            return None
        tname, idx = parsed
        pdata = pop_state.get(tname)
        if not pdata:
            return None
        pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
        alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool)
        if idx < 0 or idx >= pos.shape[0] or not alive[idx]:
            return None

        center = self._world_to_px(pos[idx : idx + 1])[0]
        color = np.asarray(self.config.style.highlight_color, dtype=np.float32)
        return self._ring_to_circle_primitives(
            center,
            self.config.agents.max_radius + 4.0,
            color=color,
            alpha=0.95,
            ring_dot_radius=1.0,
            spacing_px=1.2,
        )

    def _draw_background(self, img: np.ndarray) -> None:
        top = np.array(self.config.style.background_color_top, dtype=np.float32)
        bottom = np.array(self.config.style.background_color_bottom, dtype=np.float32)
        h = img.shape[0]
        grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        rgb = (1.0 - grad) * top[None, None, :] + grad * bottom[None, None, :]
        img[:, :, :3] = rgb.clip(0, 255).astype(np.uint8)
        img[:, :, 3] = 255

    def _world_to_px(self, pos: np.ndarray) -> np.ndarray:
        if self.spec.dim == 2:
            y = (pos[..., 0] / float(self.spec.world_size[0])) * self.height
            x = (pos[..., 1] / float(self.spec.world_size[1])) * self.width
            return np.stack([y, x], axis=-1)

        x = (pos[..., 0] / float(self.spec.world_size[0])) * self.width
        y = np.full_like(x, self.height / 2.0)
        return np.stack([y, x], axis=-1)

    def _draw_circle(
        self,
        img: np.ndarray,
        center: Tuple[float, float],
        radius: float,
        color: Tuple[float, float, float],
        alpha: float,
        *,
        outline: bool = False,
        border_thickness: int = 2,
    ) -> None:
        if radius <= 0.0 or alpha <= 0.0:
            return

        y0, x0 = center
        r_int = int(round(radius))
        key = (r_int, outline, border_thickness if outline else 0)
        if key not in self._circle_cache:
            rr = r_int
            ys = np.arange(-rr - 2, rr + 3)[:, None]
            xs = np.arange(-rr - 2, rr + 3)[None, :]
            dist2 = ys * ys + xs * xs
            mask = dist2 <= rr * rr
            if outline:
                inner = max(0, rr - max(1, border_thickness))
                inner_mask = dist2 < inner * inner
                mask = mask & (~inner_mask)
            dy, dx = np.nonzero(mask)
            dy = dy - (rr + 2)
            dx = dx - (rr + 2)
            self._circle_cache[key] = (dy.astype(np.int16), dx.astype(np.int16))

        dy, dx = self._circle_cache[key]
        cy = int(round(y0))
        cx = int(round(x0))
        ys = cy + dy
        xs = cx + dx

        h, w = img.shape[0], img.shape[1]
        valid = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        if not np.any(valid):
            return

        ys = ys[valid]
        xs = xs[valid]

        a = _clamp01(alpha)
        col = np.array(color, dtype=np.float32)
        base = img[ys, xs, :3].astype(np.float32)
        out = (1.0 - a) * base + a * col
        img[ys, xs, :3] = out.clip(0, 255).astype(np.uint8)
        img[ys, xs, 3] = 255

    def _draw_circles_batch(
        self,
        img: np.ndarray,
        centers: np.ndarray,
        radii: np.ndarray,
        colors: np.ndarray,
        alphas: np.ndarray,
        inner_radii: Optional[np.ndarray] = None,
    ) -> None:
        if centers.size == 0:
            return
        use_outline = inner_radii is not None
        if use_outline:
            for (y0, x0), radius, color, alpha, inner in zip(centers, radii, colors, alphas, inner_radii):
                thickness = max(1, int(round(float(radius - inner))))
                self._draw_circle(
                    img,
                    (float(y0), float(x0)),
                    float(radius),
                    tuple(color),
                    float(alpha),
                    outline=True,
                    border_thickness=thickness,
                )
        else:
            for (y0, x0), radius, color, alpha in zip(centers, radii, colors, alphas):
                self._draw_circle(
                    img,
                    (float(y0), float(x0)),
                    float(radius),
                    tuple(color),
                    float(alpha),
                    outline=False,
                )

    def _draw_packed_circles(self, img: np.ndarray, circles: np.ndarray) -> None:
        if circles.ndim != 2 or circles.shape[0] == 0:
            return
        from ._raster import draw_circles

        draw_circles(img, circles)

    def _prepare_field_scale(self, fields_seq: Sequence[Optional[np.ndarray]]) -> None:
        selected = self._field_indices
        if not selected:
            self._field_scale = None
            return

        if self.config.fields.normalize_mode == "frame":
            self._field_scale = None
            return

        lo_q, hi_q = self.config.fields.percentile_clip
        lo = np.full((len(selected),), np.inf, dtype=np.float32)
        hi = np.full((len(selected),), -np.inf, dtype=np.float32)

        burn_in = int(self.config.fields.scale_burn_in)
        scale_fields_seq = fields_seq
        if 0 < burn_in < len(fields_seq):
            scale_fields_seq = fields_seq[burn_in:]

        for arr in scale_fields_seq:
            if arr is None or arr.size == 0:
                continue
            arr = np.asarray(arr)
            if arr.ndim == 2:
                # 1D fields [F, W]
                for ii, fidx in enumerate(selected):
                    if fidx >= arr.shape[0]:
                        continue
                    values = _finite_channel_values(arr[fidx])
                    if values.size == 0:
                        continue
                    lo[ii] = min(lo[ii], float(np.percentile(values, lo_q)))
                    hi[ii] = max(hi[ii], float(np.percentile(values, hi_q)))
            elif arr.ndim >= 3:
                for ii, fidx in enumerate(selected):
                    if fidx >= arr.shape[0]:
                        continue
                    values = _finite_channel_values(arr[fidx])
                    if values.size == 0:
                        continue
                    lo[ii] = min(lo[ii], float(np.percentile(values, lo_q)))
                    hi[ii] = max(hi[ii], float(np.percentile(values, hi_q)))

        lo = np.where(np.isfinite(lo), lo, 0.0).astype(np.float32)
        hi = np.where(np.isfinite(hi), hi, 1.0).astype(np.float32)
        hi = np.where(hi <= lo + 1e-6, lo + 1.0, hi)
        self._field_scale = _FieldScale(lo=lo, hi=hi)

    def _prepare_signal_scales(
        self,
        states_seq: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        biochem_seq: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
    ) -> None:
        if self.config.agents.signal_normalize_mode == "frame":
            self._ligand_scale = None
            self._receptor_scale = None
            return

        self._ligand_scale = self._build_signal_scale(
            states_seq,
            biochem_seq,
            signal_key="surf",
            shared_channel_scale=True,
            shared_type_scale=True,
        )
        self._receptor_scale = self._build_signal_scale(states_seq, biochem_seq, signal_key="rec")

    def _build_signal_scale(
        self,
        states_seq: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        biochem_seq: Sequence[Mapping[str, Mapping[str, np.ndarray]]],
        *,
        signal_key: str,
        shared_channel_scale: bool = False,
        shared_type_scale: bool = False,
    ) -> Optional[_SignalScale]:
        lo_map: Dict[str, np.ndarray] = {}
        hi_map: Dict[str, np.ndarray] = {}
        shared_lo = np.inf
        shared_hi = -np.inf
        shared_counts: Dict[str, int] = {}

        for pop_state, biochem_state in zip(states_seq, biochem_seq):
            for tname in self.spec.agent_types:
                bdata = biochem_state.get(tname, {})
                signal = bdata.get(signal_key)
                if signal is None:
                    continue
                arr = np.asarray(signal, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] <= 0:
                    continue
                if signal_key == "surf":
                    arr, _visible_idx = self._filter_surface_ligands(tname, arr)
                    if arr.shape[1] <= 0:
                        continue

                pdata = pop_state.get(tname, {})
                alive = np.asarray(pdata.get("alive", np.ones((arr.shape[0],), dtype=bool))).astype(bool).reshape(-1)
                if alive.shape[0] == arr.shape[0]:
                    arr = arr[alive]
                if arr.shape[0] == 0:
                    continue

                if shared_channel_scale and shared_type_scale:
                    values = _finite_channel_values(arr.reshape(-1))
                    if values.size == 0:
                        continue
                    lo_q, hi_q = self.config.agents.signal_percentile_clip
                    shared_lo = min(shared_lo, float(np.percentile(values, lo_q)))
                    shared_hi = max(shared_hi, float(np.percentile(values, hi_q)))
                    shared_counts[tname] = arr.shape[1]
                    continue

                lo, hi = self._signal_percentile_bounds(arr, shared_channels=shared_channel_scale)
                if tname not in lo_map or lo_map[tname].shape[0] != arr.shape[1]:
                    lo_map[tname] = lo
                    hi_map[tname] = hi
                    continue

                lo_map[tname] = np.minimum(lo_map[tname], lo)
                hi_map[tname] = np.maximum(hi_map[tname], hi)

        if shared_channel_scale and shared_type_scale:
            if not shared_counts:
                return None
            lo_scalar, hi_scalar = self._finalize_signal_bounds(
                np.array([shared_lo], dtype=np.float32),
                np.array([shared_hi], dtype=np.float32),
            )
            lo_value = float(lo_scalar[0])
            hi_value = float(hi_scalar[0])
            return _SignalScale(
                lo={
                    tname: np.full((count,), lo_value, dtype=np.float32)
                    for tname, count in shared_counts.items()
                },
                hi={
                    tname: np.full((count,), hi_value, dtype=np.float32)
                    for tname, count in shared_counts.items()
                },
            )

        if not lo_map:
            return None

        for tname in tuple(lo_map.keys()):
            lo_map[tname], hi_map[tname] = self._finalize_signal_bounds(lo_map[tname], hi_map[tname])
        return _SignalScale(lo=lo_map, hi=hi_map)

    def _signal_percentile_bounds(
        self,
        signal: np.ndarray,
        *,
        shared_channels: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(signal, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] <= 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        lo_q, hi_q = self.config.agents.signal_percentile_clip
        if shared_channels:
            values = _finite_channel_values(arr.reshape(-1))
            if values.size == 0:
                return (
                    np.full((arr.shape[1],), np.inf, dtype=np.float32),
                    np.full((arr.shape[1],), -np.inf, dtype=np.float32),
                )
            lo = float(np.percentile(values, lo_q))
            hi = float(np.percentile(values, hi_q))
            return (
                np.full((arr.shape[1],), lo, dtype=np.float32),
                np.full((arr.shape[1],), hi, dtype=np.float32),
            )

        lo = np.full((arr.shape[1],), np.inf, dtype=np.float32)
        hi = np.full((arr.shape[1],), -np.inf, dtype=np.float32)
        for idx in range(arr.shape[1]):
            values = _finite_channel_values(arr[:, idx])
            if values.size == 0:
                continue
            lo[idx] = float(np.percentile(values, lo_q))
            hi[idx] = float(np.percentile(values, hi_q))
        return lo, hi

    @staticmethod
    def _finalize_signal_bounds(lo: np.ndarray, hi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lo = np.where(np.isfinite(lo), lo, 0.0).astype(np.float32)
        lo = np.maximum(lo, 0.0)
        hi = np.where(np.isfinite(hi), hi, 0.0).astype(np.float32)
        degenerate = hi <= lo + 1e-6
        lo = np.where(degenerate, 0.0, lo)
        hi = np.where(degenerate, np.maximum(hi, 1e-6), hi)
        hi = np.where(hi <= lo + 1e-6, lo + 1.0, hi)
        return lo.astype(np.float32), hi.astype(np.float32)

    def _signal_scale_for_kind(self, kind: str) -> Optional[_SignalScale]:
        if kind == "ligand":
            if self.config.agents.signal_normalize_mode == "frame" and self._frame_ligand_scale is not None:
                return self._frame_ligand_scale
            return self._ligand_scale
        if kind == "receptor":
            return self._receptor_scale
        raise ValueError(f"Unknown signal kind '{kind}'")

    def _prepare_frame_ligand_scale(
        self,
        pop_state: Optional[Mapping[str, Mapping[str, np.ndarray]]],
        biochem_state: Optional[Mapping[str, Mapping[str, np.ndarray]]],
    ) -> None:
        self._frame_ligand_scale = None
        if self.config.agents.signal_normalize_mode != "frame" or not self.config.layers.ligands:
            return
        self._frame_ligand_scale = self._build_signal_scale(
            [pop_state or {}],
            [biochem_state or {}],
            signal_key="surf",
            shared_channel_scale=True,
            shared_type_scale=True,
        )

    def _signal_norm_bounds(
        self,
        signal: np.ndarray,
        tname: str,
        *,
        kind: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(signal, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] <= 0:
            return np.zeros((0,), dtype=np.float32), np.ones((0,), dtype=np.float32)

        scale = self._signal_scale_for_kind(kind)
        if (
            scale is None
            or tname not in scale.lo
            or scale.lo[tname].shape[0] != arr.shape[1]
        ):
            lo, hi = self._signal_percentile_bounds(arr, shared_channels=(kind == "ligand"))
        else:
            lo = scale.lo[tname]
            hi = scale.hi[tname]
        return self._finalize_signal_bounds(lo, hi)

    def _normalize_signal_channels(
        self,
        signal: np.ndarray,
        tname: str,
        *,
        kind: str,
    ) -> np.ndarray:
        arr = np.asarray(signal, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] <= 0:
            return np.zeros_like(arr, dtype=np.float32)

        lo, hi = self._signal_norm_bounds(arr, tname, kind=kind)
        lo_row = lo[None, :]
        hi_row = hi[None, :]
        safe = np.where(np.isfinite(arr), arr, lo_row)
        norm = (safe - lo_row) / (hi_row - lo_row + 1e-6)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    def _signal_radius_factors(self, normalized_signal: np.ndarray) -> np.ndarray:
        base = float(np.clip(self.config.agents.signal_min_radius_frac, 0.0, 1.0))
        values = np.clip(np.asarray(normalized_signal, dtype=np.float32), 0.0, 1.0)
        return (base + (1.0 - base) * values).astype(np.float32)

    def _field_norm_bounds(self, channel: np.ndarray, idx: int) -> Tuple[float, float, bool]:
        finite_vals = _finite_channel_values(channel)
        if finite_vals.size == 0:
            return 0.0, 1.0, False

        if self.config.fields.normalize_mode == "frame" or self._field_scale is None:
            lo_q, hi_q = self.config.fields.percentile_clip
            lo = float(np.percentile(finite_vals, lo_q))
            hi = float(np.percentile(finite_vals, hi_q))
            if hi <= lo + 1e-6:
                hi = lo + 1.0
        else:
            lo = float(self._field_scale.lo[idx])
            hi = float(self._field_scale.hi[idx])
        return lo, hi, True

    def _normalize_field_channel(
        self, channel: np.ndarray, idx: int, *, bounds: Optional[Tuple[float, float, bool]] = None,
    ) -> np.ndarray:
        gamma = max(1e-4, float(self.config.fields.gamma))
        lo, hi, has_finite = self._field_norm_bounds(channel, idx) if bounds is None else bounds
        if not has_finite:
            return np.zeros_like(channel, dtype=np.float32)

        channel_safe = np.nan_to_num(np.asarray(channel, dtype=np.float32), nan=lo, posinf=hi, neginf=lo)
        norm = (channel_safe - lo) / (hi - lo + 1e-6)
        norm = np.clip(norm, 0.0, 1.0)
        if abs(gamma - 1.0) > 1e-6:
            norm = np.power(norm, gamma)
        return norm.astype(np.float32)

    def _smooth_field_once(self, channel: np.ndarray) -> np.ndarray:
        if not bool(self.config.fields.smooth_pass):
            return channel.astype(np.float32, copy=False)
        strength = float(np.clip(self.config.fields.smooth_strength, 0.0, 1.0))
        if strength <= 1e-6:
            return channel.astype(np.float32, copy=False)
        arr = np.asarray(channel, dtype=np.float32)
        if arr.ndim != 2:
            return arr
        p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
        blur = (p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.2
        return ((1.0 - strength) * arr + strength * blur).astype(np.float32, copy=False)

    def _resample_field(self, channel: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        if channel.ndim == 1:
            # For 1D worlds, render as a horizontal strip.
            src_w = int(channel.shape[0])
            x = np.floor(
                (np.arange(out_w, dtype=np.float64) + 0.5) * src_w / out_w
            ).astype(np.int64)
            x = np.clip(x, 0, src_w - 1)
            line = channel[x]
            return np.repeat(line[None, :], out_h, axis=0)

        h, w = channel.shape
        if h == out_h and w == out_w:
            return channel
        # Field arrays hold values for finite-volume voxels whose edges divide
        # the world uniformly. Sample the voxel containing each output pixel
        # center; endpoint-based linspace sampling shifts voxel centers toward
        # the lower-right and collapses the final row/column to one pixel.
        iy = np.floor(
            (np.arange(out_h, dtype=np.float64) + 0.5) * h / out_h
        ).astype(np.int64)
        ix = np.floor(
            (np.arange(out_w, dtype=np.float64) + 0.5) * w / out_w
        ).astype(np.int64)
        iy = np.clip(iy, 0, h - 1)
        ix = np.clip(ix, 0, w - 1)
        return channel[iy[:, None], ix[None, :]]

    def _prepare_cpu_fields(self, fields: Optional[np.ndarray], h: int, w: int) -> Optional[_CPUFields]:
        """Normalize source voxels; kernels sample and smooth output pixels.

        Pointwise normalization commutes with nearest sampling only when its
        bounds are held fixed. In frame mode the percentiles still use the
        resampled grid, including its unequal voxel weights and omitted voxels.
        """
        if fields is None or getattr(fields, "size", 0) == 0:
            return None
        arr = np.asarray(fields)
        if arr.ndim not in (2, 3):
            return None
        source_h, source_w = (1, arr.shape[1]) if arr.ndim == 2 else arr.shape[1:]
        if source_h == 0 or source_w == 0:
            return None
        key = (source_h, source_w, h, w)
        if self._field_sample_key != key:
            iy = np.clip(np.floor((np.arange(h, dtype=np.float64) + 0.5) * source_h / h).astype(np.int64), 0, source_h - 1)
            ix = np.clip(np.floor((np.arange(w, dtype=np.float64) + 0.5) * source_w / w).astype(np.int64), 0, source_w - 1)
            self._field_sample_key = key
            self._field_sample_indices = (iy, ix)
        iy, ix = self._field_sample_indices
        values = []
        colors = []
        frame_bounds = self.config.fields.normalize_mode == "frame" or self._field_scale is None
        for ii, fidx in enumerate(self._field_indices):
            if fidx >= arr.shape[0]:
                continue
            raw = arr[fidx].reshape(source_h, source_w)
            # In global mode only finiteness of sampled voxels matters here;
            # avoid expanding the source grid just to test that condition.
            sampled = raw[iy[:, None], ix[None, :]] if frame_bounds else raw[np.ix_(np.unique(iy), np.unique(ix))]
            bounds = self._field_norm_bounds(sampled, ii)
            values.append(self._normalize_field_channel(raw, ii, bounds=bounds))
            colors.append(self._field_color(ii, fidx))
        if not values:
            return None
        return _CPUFields(np.stack(values), iy, ix, np.asarray(colors, dtype=np.float32))

    def _cpu_smoothing(self) -> Tuple[np.float32, np.float32]:
        strength = float(np.clip(self.config.fields.smooth_strength, 0.0, 1.0)) if self.config.fields.smooth_pass else 0.0
        if strength <= 1e-6:
            strength = 0.0
        return np.float32(strength), np.float32(1.0 - strength)

    def _draw_fields(
        self, img: np.ndarray, fields: Optional[np.ndarray], *, prepared: Optional[_CPUFields] = None,
    ) -> None:
        prepared = prepared if prepared is not None else self._prepare_cpu_fields(fields, img.shape[0], img.shape[1])
        if prepared is None:
            return
        from ._raster import draw_fields

        strength, inverse = self._cpu_smoothing()
        draw_fields(
            img, prepared.values, prepared.iy, prepared.ix, prepared.colors,
            np.float32(_clamp01(self.config.fields.alpha)), np.float32(self._field_blend_scale()), strength, inverse,
        )

    def _draw_field_contours(
        self, img: np.ndarray, fields: Optional[np.ndarray], *, prepared: Optional[_CPUFields] = None,
    ) -> None:
        prepared = prepared if prepared is not None else self._prepare_cpu_fields(fields, img.shape[0], img.shape[1])
        if prepared is None:
            return
        from ._raster import draw_contours

        strength, inverse = self._cpu_smoothing()
        alpha = _clamp01(self.config.fields.contour_alpha)
        levels = np.asarray([float(level) for level in self.config.fields.contour_levels if 0.0 < float(level) < 1.0], dtype=np.float32)
        draw_contours(
            img, prepared.values, prepared.iy, prepared.ix, prepared.colors,
            levels, np.float32(alpha), np.float32(1.0 - alpha), strength, inverse,
        )

    def _draw_trails(
        self,
        img: np.ndarray,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        trail_histories: Dict[str, Deque[Tuple[np.ndarray, np.ndarray]]],
    ) -> None:
        max_len = max(1, int(self.config.agents.trail_length))
        if max_len <= 1:
            return

        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool).reshape(-1)
            if pos.shape[0] == 0:
                trail_histories[tname].append((np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)))
                continue
            centers = self._world_to_px(pos)
            trail_histories[tname].append((centers, alive))

            if not np.any(alive):
                continue

            color = self.agent_type_colors.get(tname, np.array((220, 220, 220), dtype=np.float32))
            history = list(trail_histories[tname])
            n_agents = centers.shape[0]
            for hist_idx, (hist_centers, hist_alive) in enumerate(history):
                if hist_centers.shape[0] != n_agents or hist_alive.shape[0] != n_agents:
                    continue
                age = len(history) - hist_idx
                age_factor = 1.0 - (age / (len(history) + 1.0))
                alpha = self.config.agents.trail_alpha * age_factor
                if alpha <= 0:
                    continue
                mask = hist_alive & alive
                if not np.any(mask):
                    continue
                draw_centers = hist_centers[mask]
                radii = np.full((draw_centers.shape[0],), 1.8, dtype=np.float32)
                colors = np.repeat(color[None, :], draw_centers.shape[0], axis=0)
                alphas = np.full((draw_centers.shape[0],), alpha, dtype=np.float32)
                self._draw_circles_batch(img, draw_centers, radii, colors, alphas)

    def _draw_agents(
        self,
        img: np.ndarray,
        pop_state: Mapping[str, Mapping[str, np.ndarray]],
        biochem_state: Mapping[str, Mapping[str, np.ndarray]],
    ) -> None:
        if pop_state is None:
            self._frame_ligand_scale = None
            return
        if biochem_state is None:
            biochem_state = {}
        self._prepare_frame_ligand_scale(pop_state, biochem_state)

        for tname in self.spec.agent_types:
            pdata = pop_state.get(tname)
            if not pdata:
                continue
            bdata = biochem_state.get(tname, {})

            pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
            if pos.shape[0] == 0:
                continue

            alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool)
            if not np.any(alive):
                continue

            centers_all = self._world_to_px(pos)
            alive_idx = np.nonzero(alive)[0]
            centers = centers_all[alive_idx]

            body_radius = self._body_radius_px(tname)
            body_radii = np.full((centers.shape[0],), body_radius, dtype=np.float32)
            contact_radius = self._contact_radius_px(tname)
            contact_radii = np.full((centers.shape[0],), contact_radius, dtype=np.float32)
            mutant_mask = self._mutation_highlight_mask(pdata, alive.shape[0])[alive_idx]

            if self.config.layers.agent_bodies:
                body_color = self.agent_type_colors.get(tname, np.array((210, 210, 220), dtype=np.float32))
                colors = np.repeat(body_color[None, :], centers.shape[0], axis=0)
                colors = self._tint_mutant_colors(colors, mutant_mask)
                fill_alphas = np.full((centers.shape[0],), _clamp01(self.config.agents.body_alpha), dtype=np.float32)
                self._draw_circles_batch(img, centers, body_radii, colors, fill_alphas)

            if self.config.layers.contact_rings:
                body_color = self.agent_type_colors.get(tname, np.array((210, 210, 220), dtype=np.float32))
                colors = np.repeat(body_color[None, :], centers.shape[0], axis=0)
                colors = self._tint_mutant_colors(colors, mutant_mask)
                outline_alphas = np.full((centers.shape[0],), _clamp01(self.config.agents.outline_alpha), dtype=np.float32)
                thickness = float(max(0.5, self.config.agents.body_ring_thickness))
                outline_inner = np.maximum(0.0, contact_radii - thickness)
                self._draw_circles_batch(img, centers, contact_radii, colors, outline_alphas, inner_radii=outline_inner)

            if self.config.layers.ligands:
                surf = bdata.get("surf")
                if surf is not None:
                    surf_arr = np.asarray(surf)
                    if surf_arr.ndim == 2 and surf_arr.shape[0] >= np.max(alive_idx) + 1 and surf_arr.shape[1] > 0:
                        self._draw_ligands(img, tname, centers, body_radii, surf_arr[alive_idx])

            if self.config.layers.receptors:
                rec = bdata.get("rec")
                rec_act = bdata.get("rec_act")
                if rec is not None:
                    rec_arr = np.asarray(rec)
                    rec_act_arr = np.asarray(rec_act) if rec_act is not None else None
                    if rec_arr.ndim == 2 and rec_arr.shape[0] >= np.max(alive_idx) + 1 and rec_arr.shape[1] > 0:
                        self._draw_receptors(img, tname, centers, body_radii, rec_arr[alive_idx], rec_act_arr, alive_idx)

    def _draw_ligands(self, img: np.ndarray, tname: str, centers: np.ndarray, radii: np.ndarray, surf: np.ndarray) -> None:
        surf, visible_idx = self._filter_surface_ligands(tname, surf)
        n_channels = surf.shape[1]
        if n_channels <= 0:
            return

        lig_centers: List[np.ndarray] = []
        lig_radii: List[np.ndarray] = []
        lig_colors: List[np.ndarray] = []
        lig_alphas: List[np.ndarray] = []

        colors = self.surface_colors[tname]
        ann_scale = float(self.config.agents.annotation_scale)
        surf_norm = self._normalize_signal_channels(surf, tname, kind="ligand")
        for center, radius, vals_norm in zip(centers, radii, surf_norm):
            angles = 2.0 * np.pi * np.arange(n_channels) / max(1, n_channels)
            ring = radius * (1.05 * ann_scale)
            child = center + np.stack([np.sin(angles), np.cos(angles)], axis=-1) * ring
            dots = ann_scale * self.config.agents.ligand_radius_frac * radius * self._signal_radius_factors(vals_norm)
            lig_centers.append(child)
            lig_radii.append(dots)
            palette_idx = visible_idx.astype(np.int32, copy=False) % max(1, len(colors))
            lig_colors.append(colors[palette_idx])
            lig_alphas.append(np.full((n_channels,), 0.68, dtype=np.float32))

        if lig_centers:
            self._draw_circles_batch(
                img,
                np.concatenate(lig_centers, axis=0),
                np.concatenate(lig_radii, axis=0),
                np.concatenate(lig_colors, axis=0),
                np.concatenate(lig_alphas, axis=0),
            )

    def _draw_receptors(
        self,
        img: np.ndarray,
        tname: str,
        centers: np.ndarray,
        radii: np.ndarray,
        rec: np.ndarray,
        rec_act: Optional[np.ndarray],
        alive_idx: np.ndarray,
    ) -> None:
        n_channels = rec.shape[1]
        if n_channels <= 0:
            return

        rec_centers: List[np.ndarray] = []
        rec_radii: List[np.ndarray] = []
        rec_colors: List[np.ndarray] = []
        rec_alphas: List[np.ndarray] = []

        colors = self.receptor_colors[tname]
        ann_scale = float(self.config.agents.annotation_scale)
        rec_norm = self._normalize_signal_channels(rec, tname, kind="receptor")
        for source_idx, center, radius, vals_norm in zip(alive_idx, centers, radii, rec_norm):
            if rec_act is not None and rec_act.ndim == 3 and rec_act.shape[0] > source_idx and rec_act.shape[1] == n_channels:
                acts = np.linalg.norm(rec_act[source_idx], axis=-1)
            elif rec_act is not None and rec_act.ndim == 2 and rec_act.shape[0] > source_idx and rec_act.shape[1] == n_channels:
                acts = rec_act[source_idx]
            else:
                acts = np.zeros((n_channels,), dtype=np.float32)

            angles = 2.0 * np.pi * np.arange(n_channels) / max(1, n_channels) + (np.pi / max(1, n_channels))
            ring = radius * (1.35 * ann_scale)
            child = center + np.stack([np.sin(angles), np.cos(angles)], axis=-1) * ring
            dots = ann_scale * self.config.agents.receptor_radius_frac * radius * self._signal_radius_factors(vals_norm)
            alpha = 0.2 + (self.config.agents.rec_alpha_scale - 0.2) * np.clip(acts, 0.0, 1.0)

            rec_centers.append(child)
            rec_radii.append(dots)
            rec_colors.append(colors[:n_channels])
            rec_alphas.append(alpha.astype(np.float32))

        if rec_centers:
            self._draw_circles_batch(
                img,
                np.concatenate(rec_centers, axis=0),
                np.concatenate(rec_radii, axis=0),
                np.concatenate(rec_colors, axis=0),
                np.concatenate(rec_alphas, axis=0),
            )

    def _draw_velocity_vectors(self, img: np.ndarray, centers: np.ndarray, velocities: np.ndarray) -> None:
        scale = float(self.config.agents.vector_scale)
        color = (245, 245, 245)
        for center, vel in zip(centers, velocities):
            if vel.shape[0] == 0:
                continue
            dy = float(vel[0]) * scale
            dx = float(vel[1] if vel.shape[0] > 1 else 0.0) * scale
            p1 = (int(round(center[0])), int(round(center[1])))
            p2 = (int(round(center[0] + dy)), int(round(center[1] + dx)))
            self._draw_line(img, p1, p2, color)

    def _draw_highlight(self, img: np.ndarray, pop_state: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        target = self.config.highlight_agent or self.spec.highlight_agent
        parsed = _parse_highlight_agent(target)
        if parsed is None:
            return
        tname, idx = parsed
        pdata = pop_state.get(tname)
        if not pdata:
            return
        pos = np.asarray(pdata.get("pos", np.zeros((0, self.spec.dim), dtype=np.float32)))
        alive = np.asarray(pdata.get("alive", np.zeros((pos.shape[0],), dtype=bool))).astype(bool)
        if idx < 0 or idx >= pos.shape[0] or not alive[idx]:
            return

        center = self._world_to_px(pos[idx : idx + 1])[0]
        color = self.config.style.highlight_color
        self._draw_circle(img, (float(center[0]), float(center[1])), self.config.agents.max_radius + 4.0, color, 0.95, outline=True, border_thickness=2)

    def _draw_dashboard(self, img: np.ndarray, series: Mapping[str, np.ndarray], t: int) -> None:
        h, w = img.shape[0], img.shape[1]
        bg = np.array(self.config.style.dashboard_bg_color, dtype=np.uint8)
        img[:, :, :3] = bg[None, None, :]
        img[:, :, 3] = 255

        margin = 12
        row_h = max(38, int((h - 2 * margin) / max(1, self.config.dashboard.max_rows)))
        y_cursor = margin

        metric_order = [m for m in self.config.dashboard.metrics if m in series]
        if not metric_order:
            metric_order = list(series.keys())

        for name in metric_order[: self.config.dashboard.max_rows]:
            arr = np.asarray(series[name])
            if arr.ndim > 1:
                arr = arr.reshape(arr.shape[0], -1)[:, 0]
            arr = arr[: t + 1]
            if arr.size < 2:
                y_cursor += row_h
                continue

            lo = float(np.min(arr))
            hi = float(np.max(arr))
            if hi <= lo + 1e-9:
                hi = lo + 1.0
            norm = (arr - lo) / (hi - lo)

            x_left = margin
            x_right = w - margin
            y_top = y_cursor
            y_bottom = min(h - margin, y_cursor + row_h - 10)

            # border
            self._draw_line(img, (y_top, x_left), (y_top, x_right), (95, 100, 120))
            self._draw_line(img, (y_bottom, x_left), (y_bottom, x_right), (95, 100, 120))

            for i in range(1, norm.size):
                x1 = int(x_left + (i - 1) * (x_right - x_left) / max(1, norm.size - 1))
                x2 = int(x_left + i * (x_right - x_left) / max(1, norm.size - 1))
                y1 = int(y_bottom - norm[i - 1] * (y_bottom - y_top))
                y2 = int(y_bottom - norm[i] * (y_bottom - y_top))
                self._draw_line(img, (y1, x1), (y2, x2), (195, 212, 255))

            y_cursor += row_h
            if y_cursor >= h - margin:
                break

    def _draw_label(self, img: np.ndarray, center: np.ndarray, label_value: int) -> None:
        # Minimal 7-segment style two-digit renderer.
        y = int(round(center[0])) - 10
        x = int(round(center[1])) + 8
        color = (240, 240, 240)

        tens = (label_value // 10) % 10
        ones = label_value % 10
        self._draw_digit(img, (y, x), tens, color)
        self._draw_digit(img, (y, x + 8), ones, color)

    def _draw_digit(self, img: np.ndarray, top_left: Tuple[int, int], digit: int, color: Tuple[int, int, int]) -> None:
        seg = _DIGIT_SEGMENTS.get(int(digit), _DIGIT_SEGMENTS[0])
        y, x = top_left
        if seg[0]:
            self._draw_line(img, (y, x), (y, x + 4), color)
        if seg[1]:
            self._draw_line(img, (y, x), (y + 3, x), color)
        if seg[2]:
            self._draw_line(img, (y, x + 4), (y + 3, x + 4), color)
        if seg[3]:
            self._draw_line(img, (y + 3, x), (y + 3, x + 4), color)
        if seg[4]:
            self._draw_line(img, (y + 3, x), (y + 6, x), color)
        if seg[5]:
            self._draw_line(img, (y + 3, x + 4), (y + 6, x + 4), color)
        if seg[6]:
            self._draw_line(img, (y + 6, x), (y + 6, x + 4), color)

    def _draw_line(self, img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int]) -> None:
        y1, x1 = p1
        y2, x2 = p2
        dy = abs(y2 - y1)
        dx = abs(x2 - x1)
        sy = 1 if y1 < y2 else -1
        sx = 1 if x1 < x2 else -1
        err = dx - dy
        while True:
            if 0 <= y1 < img.shape[0] and 0 <= x1 < img.shape[1]:
                img[y1, x1, :3] = color
                img[y1, x1, 3] = 255
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy


__all__ = [
    "FrameSpec",
    "RenderLayerToggles",
    "FieldLayerConfig",
    "AgentLayerConfig",
    "StyleConfig",
    "DashboardConfig",
    "RenderConfig",
    "TrajectoryRenderer",
    "LAYER_ORDER",
    "VALID_BACKENDS",
    "VALID_PRESETS",
    "VALID_BACKGROUND_COLORS",
]
