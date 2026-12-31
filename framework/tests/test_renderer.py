# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import biomarl.viz.renderer as renderer_mod
from biomarl.viz.renderer import FrameSpec, RenderConfig, TrajectoryRenderer


def _toy_frame_spec() -> FrameSpec:
    return FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("f0",),
        agent_types=("A",),
        receptor_channels={"A": ("r0",)},
        highlight_agent=None,
    )


def _two_type_frame_spec() -> FrameSpec:
    return FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("f0",),
        agent_types=("A", "B"),
        receptor_channels={"A": ("r0", "r1"), "B": ("r0", "r1")},
        highlight_agent=None,
    )


def _toy_inputs():
    pop = {
        "A": {
            "pos": np.array([[8.0, 8.0]], dtype=np.float32),
            "vel": np.array([[0.2, -0.1]], dtype=np.float32),
            "alive": np.array([True], dtype=bool),
            "life_id": np.array([0], dtype=np.int32),
            "clone_id": np.array([0], dtype=np.int32),
            "parent_id": np.array([-1], dtype=np.int32),
            "division_elapsed": np.array([1.0], dtype=np.float32),
            "death_elapsed": np.array([1.0], dtype=np.float32),
            "birth_parent": np.array([False], dtype=bool),
            "differentiate_parent": np.array([False], dtype=bool),
            "self_destruct": np.array([False], dtype=bool),
            "prev_alive": np.array([True], dtype=bool),
        }
    }
    bio = {
        "A": {
            "surf": np.zeros((1, 0), dtype=np.float32),
            "rec": np.zeros((1, 0), dtype=np.float32),
            "rec_act": np.zeros((1, 0), dtype=np.float32),
        }
    }
    fields = np.zeros((1, 16, 16), dtype=np.float32)
    fields[0, 6:10, 6:10] = 1.0
    return pop, bio, fields


def _single_cell_state(
    *,
    alive: bool,
    life_id: int,
    pos=(8.0, 8.0),
    parent_id: int = -1,
    division_elapsed: float = 1.0,
    birth_parent: bool = False,
    differentiate_parent: bool = False,
):
    return {
        "A": {
            "pos": np.array([pos], dtype=np.float32),
            "vel": np.array([[0.0, 0.0]], dtype=np.float32),
            "alive": np.array([alive], dtype=bool),
            "life_id": np.array([life_id], dtype=np.int32),
            "clone_id": np.array([0 if life_id >= 0 else -1], dtype=np.int32),
            "parent_id": np.array([parent_id], dtype=np.int32),
            "division_elapsed": np.array([division_elapsed], dtype=np.float32),
            "death_elapsed": np.array([1.0], dtype=np.float32),
            "birth_parent": np.array([birth_parent], dtype=bool),
            "differentiate_parent": np.array([differentiate_parent], dtype=bool),
            "self_destruct": np.array([False], dtype=bool),
            "prev_alive": np.array([alive], dtype=bool),
        }
    }


class _QueueingDummyCompositor:
    def __init__(self):
        self.calls = 0
        self.last = None
        self._frames = []

    @staticmethod
    def _mk_frame(kwargs):
        h = kwargs["height"]
        w = kwargs["width"]
        frame = np.zeros((h, w, 4), dtype=np.uint8)
        frame[..., 3] = 255
        return frame

    def render(self, **kwargs):
        self.calls += 1
        self.last = kwargs
        return self._mk_frame(kwargs)

    def submit(self, **kwargs):
        self.calls += 1
        self.last = kwargs
        self._frames.append(self._mk_frame(kwargs))

    def collect(self, block: bool = False):
        if not self._frames:
            return None
        if not block and len(self._frames) < 2:
            return None
        return self._frames.pop(0)

    def drain(self):
        while self._frames:
            yield self._frames.pop(0)


def test_render_config_validation_rejects_bad_percentiles():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.percentile_clip = (95.0, 10.0)
    with pytest.raises(ValueError, match="percentile"):
        TrajectoryRenderer(spec, cfg)


def test_render_config_validation_rejects_bad_field_scale_burn_in():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.scale_burn_in = -1
    with pytest.raises(ValueError, match="scale_burn_in"):
        TrajectoryRenderer(spec, cfg)


def test_render_config_validation_rejects_bad_smooth_strength():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.smooth_strength = 1.5
    with pytest.raises(ValueError, match="smooth_strength"):
        TrajectoryRenderer(spec, cfg)


def test_render_config_validation_rejects_bad_body_radius_scale():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.body_radius_scale = 0.0
    with pytest.raises(ValueError, match="body_radius_scale"):
        TrajectoryRenderer(spec, cfg)


def test_render_config_validation_rejects_bad_signal_percentiles():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.signal_percentile_clip = (100.0, 99.0)
    with pytest.raises(ValueError, match="signal_percentile_clip"):
        TrajectoryRenderer(spec, cfg)


def test_field_layer_config_selects_single_field_by_name():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("secA", "secB"),
        agent_types=("A",),
        receptor_channels={"A": ()},
        highlight_agent=None,
    )
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.field_name = "secB"
    renderer = TrajectoryRenderer(spec, cfg)
    fields = np.zeros((2, 4, 4), dtype=np.float32)
    fields[0, :, :] = 1.0
    fields[1, :, :] = 7.0

    field_layers, field_colors, field_los, field_his, field_gammas = renderer._collect_field_layers(fields)

    assert renderer._field_indices == (1,)
    assert field_layers.shape == (1, 4, 4)
    assert field_colors.shape == (1, 3)
    assert field_los.shape == (1,)
    assert field_his.shape == (1,)
    assert field_gammas.shape == (1,)
    np.testing.assert_allclose(field_layers[0], 7.0)


def test_global_field_scale_omits_burn_in_frames():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.percentile_clip = (0.0, 100.0)
    cfg.fields.scale_burn_in = 16
    renderer = TrajectoryRenderer(spec, cfg)
    fields_seq = [np.full((1, 1, 1), 1000.0, dtype=np.float32) for _ in range(16)]
    fields_seq.extend(
        np.full((1, 1, 1), value, dtype=np.float32)
        for value in (2.0, 4.0, 6.0, 8.0)
    )

    renderer._prepare_field_scale(fields_seq)

    assert renderer._field_scale is not None
    assert float(renderer._field_scale.lo[0]) == pytest.approx(2.0)
    assert float(renderer._field_scale.hi[0]) == pytest.approx(8.0)


def test_body_radius_defaults_to_contact_radius_when_available():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("f0",),
        agent_types=("A",),
        receptor_channels={"A": ("r0",)},
        contact_radii={"A": 2.0},
        highlight_agent=None,
    )
    renderer = TrajectoryRenderer(spec, RenderConfig(width=64, backend="cpu"))
    assert renderer._contact_radius_px("A") == pytest.approx(8.0)
    assert renderer._body_radius_px("A") == pytest.approx(8.0)


def test_body_radius_scale_multiplies_contact_radius_based_default():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("f0",),
        agent_types=("A",),
        receptor_channels={"A": ("r0",)},
        contact_radii={"A": 2.0},
        highlight_agent=None,
    )
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.body_radius_scale = 1.5
    renderer = TrajectoryRenderer(spec, cfg)
    assert renderer._contact_radius_px("A") == pytest.approx(8.0)
    assert renderer._body_radius_px("A") == pytest.approx(12.0)


def test_explicit_body_and_interaction_radii_take_priority():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("f0",),
        agent_types=("A",),
        receptor_channels={"A": ("r0",)},
        body_radii={"A": 1.0},
        interaction_radii={"A": 1.5},
        contact_radii={"A": 2.0},
        highlight_agent=None,
    )
    renderer = TrajectoryRenderer(spec, RenderConfig(width=64, backend="cpu"))
    assert renderer._contact_radius_px("A") == pytest.approx(6.0)
    assert renderer._body_radius_px("A") == pytest.approx(4.0)


def test_layer_toggle_changes_rendered_output():
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()

    cfg_with_agents = RenderConfig(width=96, backend="cpu", preset="balanced")
    cfg_with_agents.layers.trails = False
    renderer_with_agents = TrajectoryRenderer(spec, cfg_with_agents)
    frame_with = renderer_with_agents.frames_from_trajectory([pop], [bio], [fields])[0]

    cfg_no_agents = RenderConfig(width=96, backend="cpu", preset="balanced")
    cfg_no_agents.layers.agent_bodies = False
    cfg_no_agents.layers.ligands = False
    cfg_no_agents.layers.receptors = False
    cfg_no_agents.layers.trails = False
    renderer_no_agents = TrajectoryRenderer(spec, cfg_no_agents)
    frame_without = renderer_no_agents.frames_from_trajectory([pop], [bio], [fields])[0]

    assert frame_with.shape == frame_without.shape
    assert np.any(frame_with != frame_without)


def test_field_smoothing_changes_field_output():
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()

    cfg_no_smooth = RenderConfig(width=96, backend="cpu", preset="balanced")
    cfg_no_smooth.layers.trails = False
    cfg_no_smooth.layers.agent_bodies = False
    cfg_no_smooth.layers.ligands = False
    cfg_no_smooth.layers.receptors = False
    cfg_no_smooth.fields.smooth_pass = False
    renderer_no = TrajectoryRenderer(spec, cfg_no_smooth)
    frame_no = renderer_no.frames_from_trajectory([pop], [bio], [fields])[0]

    cfg_smooth = RenderConfig(width=96, backend="cpu", preset="balanced")
    cfg_smooth.layers.trails = False
    cfg_smooth.layers.agent_bodies = False
    cfg_smooth.layers.ligands = False
    cfg_smooth.layers.receptors = False
    cfg_smooth.fields.smooth_pass = True
    cfg_smooth.fields.smooth_strength = 1.0
    renderer_yes = TrajectoryRenderer(spec, cfg_smooth)
    frame_yes = renderer_yes.frames_from_trajectory([pop], [bio], [fields])[0]

    assert frame_no.shape == frame_yes.shape
    assert np.any(frame_no != frame_yes)


def test_field_resampling_preserves_uniform_finite_volume_voxel_widths():
    renderer = TrajectoryRenderer(_toy_frame_spec(), RenderConfig(width=8, backend="cpu"))
    field = np.arange(16, dtype=np.float32).reshape(4, 4)

    resampled = renderer._resample_field(field, 8, 8)

    np.testing.assert_array_equal(
        resampled,
        np.repeat(np.repeat(field, 2, axis=0), 2, axis=1),
    )


def test_field_voxel_center_aligns_with_continuous_world_position():
    grid_size = 144
    render_size = 1024
    source_iy, source_ix = 109, 106
    spec = FrameSpec(
        world_size=(12.0, 12.0),
        dim=2,
        field_names=("secA",),
        agent_types=("A",),
        receptor_channels={"A": ()},
    )
    renderer = TrajectoryRenderer(
        spec,
        RenderConfig(width=render_size, height=render_size, backend="cpu"),
    )
    field = np.zeros((grid_size, grid_size), dtype=np.float32)
    field[source_iy, source_ix] = 1.0
    voxel_center_world = np.array(
        [
            [
                (source_iy + 0.5) * spec.world_size[0] / grid_size,
                (source_ix + 0.5) * spec.world_size[1] / grid_size,
            ]
        ],
        dtype=np.float32,
    )

    resampled = renderer._resample_field(field, render_size, render_size)
    ys, xs = np.nonzero(resampled)
    rendered_field_center = np.array([ys.mean() + 0.5, xs.mean() + 0.5])
    rendered_cell_center = renderer._world_to_px(voxel_center_world)[0]

    np.testing.assert_allclose(rendered_field_center, rendered_cell_center, atol=0.5)


def test_wgpu_field_sampling_uses_cell_center_coordinates():
    assert (
        "let fx = (f32(gid.x) + 0.5) * f32(field_src_w) / f32(max(width, 1u)) - 0.5;"
        in renderer_mod._WGPU_COMPUTE_SHADER
    )
    assert (
        "let fy = (f32(gid.y) + 0.5) * f32(field_src_h) / f32(max(height, 1u)) - 0.5;"
        in renderer_mod._WGPU_COMPUTE_SHADER
    )


def test_custom_field_colors_follow_selected_channel_order():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("secA", "secB", "sec_red", "sec_green", "sec_blue"),
        agent_types=(),
        receptor_channels={},
    )
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.normalize_mode = "frame"
    cfg.fields.channels = ("sec_red", "sec_green", "sec_blue")
    cfg.fields.colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
    renderer = TrajectoryRenderer(spec, cfg)

    _, colors, _, _, _ = renderer._collect_field_layers(
        np.ones((5, 16, 16), dtype=np.float32)
    )

    np.testing.assert_array_equal(
        colors,
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        ),
    )


def test_fields_add_rgb_contributions_instead_of_overlaying_by_order():
    spec = FrameSpec(
        world_size=(2.0, 2.0),
        dim=2,
        field_names=("red", "green", "blue"),
        agent_types=(),
        receptor_channels={},
    )
    cfg = RenderConfig(width=2, height=2, backend="cpu")
    cfg.style.background_color_top = (0, 0, 0)
    cfg.style.background_color_bottom = (0, 0, 0)
    cfg.fields.normalize_mode = "frame"
    cfg.fields.colors = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
    cfg.fields.smooth_pass = False
    cfg.fields.blend_mode = "additive"
    renderer = TrajectoryRenderer(spec, cfg)
    fields = np.array(
        [
            [[0.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    image = np.zeros((2, 2, 4), dtype=np.uint8)

    renderer._draw_fields(image, fields)

    rgb = image[0, 1, :3]
    np.testing.assert_allclose(rgb, np.array([183, 183, 183], dtype=np.uint8), atol=1)


@pytest.mark.parametrize("blend_mode", ["scaled-additive", "additive"])
def test_field_compositing_preserves_single_field_blend(blend_mode):
    spec = FrameSpec(
        world_size=(2.0, 2.0),
        dim=2,
        field_names=("red",),
        agent_types=(),
        receptor_channels={},
    )
    cfg = RenderConfig(width=2, height=2, backend="cpu")
    cfg.fields.normalize_mode = "frame"
    cfg.fields.colors = ((255, 0, 0),)
    cfg.fields.smooth_pass = False
    cfg.fields.blend_mode = blend_mode
    renderer = TrajectoryRenderer(spec, cfg)
    fields = np.array([[[0.0, 1.0], [0.0, 0.0]]], dtype=np.float32)
    image = np.full((2, 2, 4), 40, dtype=np.uint8)
    image[:, :, 3] = 255

    renderer._draw_fields(image, fields)

    alpha = renderer.config.fields.alpha
    expected = (1.0 - alpha) * np.array([40.0, 40.0, 40.0]) + alpha * np.array([255.0, 0.0, 0.0])
    np.testing.assert_allclose(image[0, 1, :3], expected.astype(np.uint8), atol=1)


def test_custom_field_color_count_must_match_selected_channels():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("sec_red", "sec_green", "sec_blue"),
        agent_types=(),
        receptor_channels={},
    )
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.fields.channels = ("sec_red", "sec_green", "sec_blue")
    cfg.fields.colors = ((255, 0, 0), (0, 255, 0))

    with pytest.raises(ValueError, match="one color per selected field"):
        TrajectoryRenderer(spec, cfg)


def test_global_signal_scaling_keeps_small_ligands_visibly_smaller():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.signal_percentile_clip = (0.0, 100.0)
    renderer = TrajectoryRenderer(spec, cfg)

    pop = {
        "A": {
            "pos": np.array([[8.0, 8.0]], dtype=np.float32),
            "vel": np.zeros((1, 2), dtype=np.float32),
            "alive": np.array([True], dtype=bool),
        }
    }
    bio_low = {
        "A": {
            "surf": np.array([[0.01]], dtype=np.float32),
            "rec": np.zeros((1, 0), dtype=np.float32),
            "rec_act": np.zeros((1, 0), dtype=np.float32),
        }
    }
    bio_high = {
        "A": {
            "surf": np.array([[0.2]], dtype=np.float32),
            "rec": np.zeros((1, 0), dtype=np.float32),
            "rec_act": np.zeros((1, 0), dtype=np.float32),
        }
    }

    renderer._prepare_signal_scales([pop, pop], [bio_low, bio_high])
    centers = np.array([[32.0, 32.0]], dtype=np.float32)
    radii = np.array([10.0], dtype=np.float32)

    circles_low = renderer._collect_ligand_circles("A", centers, radii, bio_low["A"]["surf"])
    circles_high = renderer._collect_ligand_circles("A", centers, radii, bio_high["A"]["surf"])

    low_radius = float(circles_low[0][0, 2])
    high_radius = float(circles_high[0][0, 2])

    assert low_radius < high_radius
    assert high_radius > low_radius * 2.0


def test_surface_ligands_draw_only_produced_channels_and_ignore_hidden_scaling():
    spec = FrameSpec(
        world_size=(16.0, 16.0),
        dim=2,
        field_names=("f0",),
        agent_types=("A",),
        receptor_channels={"A": ()},
        surface_channels={"A": ("hidden", "shown")},
        surface_production_channels={"A": ("shown",)},
        highlight_agent=None,
    )
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.signal_percentile_clip = (0.0, 100.0)
    renderer = TrajectoryRenderer(spec, cfg)

    pop = {
        "A": {
            "pos": np.array([[8.0, 8.0]], dtype=np.float32),
            "vel": np.zeros((1, 2), dtype=np.float32),
            "alive": np.array([True], dtype=bool),
        }
    }
    bio = {
        "A": {
            "surf": np.array([[100.0, 0.2]], dtype=np.float32),
            "rec": np.zeros((1, 0), dtype=np.float32),
            "rec_act": np.zeros((1, 0), dtype=np.float32),
        }
    }

    renderer._prepare_signal_scales([pop], [bio])
    centers = np.array([[32.0, 32.0]], dtype=np.float32)
    radii = np.array([10.0], dtype=np.float32)
    circles = renderer._collect_ligand_circles("A", centers, radii, bio["A"]["surf"])

    assert len(circles) == 1
    assert circles[0].shape == (1, 8)
    expected_radius = cfg.agents.annotation_scale * cfg.agents.ligand_radius_frac * radii[0]
    assert float(circles[0][0, 2]) == pytest.approx(float(expected_radius), rel=1e-4)
    np.testing.assert_allclose(
        circles[0][0, 4:7],
        renderer.surface_colors["A"][1] / 255.0,
    )


def test_global_ligand_signal_scaling_shares_channel_bounds_across_types():
    spec = _two_type_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.signal_percentile_clip = (0.0, 100.0)
    renderer = TrajectoryRenderer(spec, cfg)

    pop = {
        "A": {
            "pos": np.array([[8.0, 8.0]], dtype=np.float32),
            "vel": np.zeros((1, 2), dtype=np.float32),
            "alive": np.array([True], dtype=bool),
        },
        "B": {
            "pos": np.array([[9.0, 9.0]], dtype=np.float32),
            "vel": np.zeros((1, 2), dtype=np.float32),
            "alive": np.array([True], dtype=bool),
        },
    }
    bio = {
        "A": {
            "surf": np.array([[0.1, 0.2]], dtype=np.float32),
            "rec": np.array([[0.1, 10.0]], dtype=np.float32),
            "rec_act": np.zeros((1, 2), dtype=np.float32),
        },
        "B": {
            "surf": np.array([[10.0, 20.0]], dtype=np.float32),
            "rec": np.array([[0.1, 10.0]], dtype=np.float32),
            "rec_act": np.zeros((1, 2), dtype=np.float32),
        },
    }

    renderer._prepare_signal_scales([pop], [bio])

    ligand_norm_a = renderer._normalize_signal_channels(bio["A"]["surf"], "A", kind="ligand")
    ligand_norm_b = renderer._normalize_signal_channels(bio["B"]["surf"], "B", kind="ligand")
    receptor_norm = renderer._normalize_signal_channels(bio["A"]["rec"], "A", kind="receptor")

    np.testing.assert_allclose(ligand_norm_a, np.array([[0.0, 0.005025]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(ligand_norm_b, np.array([[0.497487, 1.0]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(receptor_norm, np.array([[1.0, 1.0]], dtype=np.float32), atol=1e-5)


def test_frame_ligand_signal_scaling_shares_channel_bounds_across_types():
    spec = _two_type_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.signal_normalize_mode = "frame"
    cfg.agents.signal_percentile_clip = (0.0, 100.0)
    renderer = TrajectoryRenderer(spec, cfg)

    pop = {
        "A": {
            "pos": np.array([[8.0, 8.0]], dtype=np.float32),
            "vel": np.zeros((1, 2), dtype=np.float32),
            "alive": np.array([True], dtype=bool),
        },
        "B": {
            "pos": np.array([[9.0, 9.0]], dtype=np.float32),
            "vel": np.zeros((1, 2), dtype=np.float32),
            "alive": np.array([True], dtype=bool),
        },
    }
    bio = {
        "A": {"surf": np.array([[0.1, 0.2]], dtype=np.float32)},
        "B": {"surf": np.array([[10.0, 20.0]], dtype=np.float32)},
    }

    renderer._prepare_frame_ligand_scale(pop, bio)

    ligand_norm_a = renderer._normalize_signal_channels(bio["A"]["surf"], "A", kind="ligand")
    ligand_norm_b = renderer._normalize_signal_channels(bio["B"]["surf"], "B", kind="ligand")

    np.testing.assert_allclose(ligand_norm_a, np.array([[0.0, 0.005025]], dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(ligand_norm_b, np.array([[0.497487, 1.0]], dtype=np.float32), atol=1e-6)


def test_frame_signal_scaling_uses_zero_baseline_for_single_nonzero_value():
    spec = _toy_frame_spec()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.signal_normalize_mode = "frame"
    cfg.agents.signal_percentile_clip = (0.0, 100.0)
    renderer = TrajectoryRenderer(spec, cfg)

    centers = np.array([[32.0, 32.0]], dtype=np.float32)
    radii = np.array([10.0], dtype=np.float32)
    surf = np.array([[0.2]], dtype=np.float32)
    circles = renderer._collect_ligand_circles("A", centers, radii, surf)

    expected = cfg.agents.annotation_scale * cfg.agents.ligand_radius_frac * radii[0]
    assert float(circles[0][0, 2]) == pytest.approx(float(expected), rel=1e-5)


def test_agent_body_primitives_draw_nucleus_after_cytoplasm_for_visibility():
    spec = _toy_frame_spec()
    pop, bio, _fields = _toy_inputs()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.layers.trails = False
    cfg.layers.contact_rings = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    renderer = TrajectoryRenderer(spec, cfg)

    circles = renderer._collect_circle_overlays(pop, bio, {"A": deque(maxlen=1)})

    assert circles.shape == (2, 8)
    body_radius = renderer._body_radius_px("A")
    assert float(circles[0, 2]) == pytest.approx(body_radius)
    assert float(circles[1, 2]) == pytest.approx(body_radius * renderer_mod.NUCLEUS_RADIUS_FRAC)
    np.testing.assert_allclose(
        circles[1, 4:7],
        renderer.agent_type_colors["A"] * renderer_mod.NUCLEUS_COLOR_SCALE / 255.0,
    )
    assert float(circles[1, 3]) < float(circles[0, 3])


def test_highlight_mutants_ignores_policy_mutants_but_tints_other_mutations():
    spec = _toy_frame_spec()
    pop = {
        "A": {
            "pos": np.array([[8.0, 8.0], [10.0, 10.0]], dtype=np.float32),
            "vel": np.zeros((2, 2), dtype=np.float32),
            "alive": np.array([True, True], dtype=bool),
            "policy_mutation_active": np.array([True, False], dtype=bool),
            "mutation_lifecycle_mask": np.array([False, True], dtype=bool),
        }
    }
    bio = {
        "A": {
            "surf": np.zeros((2, 0), dtype=np.float32),
            "rec": np.zeros((2, 0), dtype=np.float32),
            "rec_act": np.zeros((2, 0), dtype=np.float32),
        }
    }
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.layers.trails = False
    cfg.layers.contact_rings = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    cfg.agents.highlight_mutants = True
    renderer = TrajectoryRenderer(spec, cfg)

    circles = renderer._collect_circle_overlays(pop, bio, {"A": deque(maxlen=1)})

    base = renderer.agent_type_colors["A"]
    tint = np.asarray(cfg.agents.mutant_tint_color, dtype=np.float32)
    strength = float(cfg.agents.mutant_tint_strength)
    expected_mutant = ((1.0 - strength) * base + strength * tint) / 255.0
    np.testing.assert_allclose(circles[0, 4:7], base / 255.0)
    np.testing.assert_allclose(circles[1, 4:7], expected_mutant)
    np.testing.assert_allclose(circles[2, 4:7], base * renderer_mod.NUCLEUS_COLOR_SCALE / 255.0)
    np.testing.assert_allclose(
        circles[3, 4:7],
        expected_mutant * renderer_mod.NUCLEUS_COLOR_SCALE,
    )


def test_nucleus_is_visible_on_dark_background_before_fields_ramp():
    spec = _toy_frame_spec()
    pop, bio, _fields = _toy_inputs()
    cfg = RenderConfig(width=96, backend="cpu")
    cfg.layers.trails = False
    cfg.layers.contact_rings = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    renderer = TrajectoryRenderer(spec, cfg)

    frame = renderer.frames_from_trajectory(
        [pop],
        [bio],
        [np.zeros((1, 16, 16), dtype=np.float32)],
    )[0]
    center = renderer._world_to_px(pop["A"]["pos"])[0]
    cy = int(round(float(center[0])))
    cx = int(round(float(center[1])))
    cytoplasm_x = cx + int(round(renderer._body_radius_px("A") * 0.75))

    nucleus_luma = float(np.mean(frame[cy, cx, :3]))
    cytoplasm_luma = float(np.mean(frame[cy, cytoplasm_x, :3]))

    assert nucleus_luma < cytoplasm_luma - 3.0


def test_white_background_color_overrides_preset_background():
    spec = _toy_frame_spec()
    pop, bio, _fields = _toy_inputs()
    cfg = RenderConfig(width=32, backend="cpu", preset="cinematic", background_color="white")
    cfg.layers.fields = False
    cfg.layers.trails = False
    cfg.layers.agent_bodies = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    renderer = TrajectoryRenderer(spec, cfg)

    frame = renderer.frames_from_trajectory(
        [pop],
        [bio],
        [np.zeros((1, 16, 16), dtype=np.float32)],
    )[0]

    np.testing.assert_array_equal(frame[0, 0, :3], np.array([255, 255, 255], dtype=np.uint8))
    np.testing.assert_array_equal(frame[-1, -1, :3], np.array([255, 255, 255], dtype=np.uint8))


def test_explicit_body_alpha_overrides_cinematic_preset():
    cfg = RenderConfig(width=32, backend="cpu", preset="cinematic")
    cfg.agents.body_alpha = 0.25
    cfg.agents.body_alpha_override = 0.25

    renderer = TrajectoryRenderer(_toy_frame_spec(), cfg)

    assert renderer.config.agents.body_alpha == pytest.approx(0.25)


def test_explicit_body_alpha_reference_survives_reusing_render_config():
    cfg = RenderConfig(width=32, backend="cpu")
    cfg.agents.body_alpha_override = 0.25

    TrajectoryRenderer(_toy_frame_spec(), cfg)
    TrajectoryRenderer(_toy_frame_spec(), cfg)

    assert cfg.agents.body_alpha == pytest.approx(0.25)
    assert cfg.agents.body_alpha_reference == pytest.approx(0.8)


def test_explicit_body_alpha_does_not_change_field_layer_pixels():
    pop, bio, fields = _toy_inputs()
    frames = []
    for body_alpha_override in (None, 0.25):
        cfg = RenderConfig(width=64, backend="cpu")
        cfg.agents.body_alpha_override = body_alpha_override
        cfg.layers.trails = False
        cfg.layers.agent_bodies = False
        cfg.layers.contact_rings = False
        cfg.layers.ligands = False
        cfg.layers.receptors = False
        renderer = TrajectoryRenderer(_toy_frame_spec(), cfg)
        frames.append(renderer.frames_from_trajectory([pop], [bio], [fields])[0])

    np.testing.assert_array_equal(frames[0], frames[1])


def test_explicit_body_alpha_scales_birth_animation_opacity():
    cfg = RenderConfig(width=32, backend="cpu")
    cfg.agents.body_alpha_override = 0.25
    renderer = TrajectoryRenderer(_toy_frame_spec(), cfg)
    birth_mix = np.asarray(renderer_mod.BIRTH_ALPHA_MIXES, dtype=np.float32)

    body_alphas = renderer._apply_birth_alpha(renderer.config.agents.body_alpha, birth_mix)
    nucleus_alphas = renderer._apply_birth_alpha(
        renderer.config.agents.body_alpha,
        birth_mix,
    )
    opacity_scale = 0.25 / 0.8
    expected_body = (0.8 + (1.0 - 0.8) * birth_mix) * opacity_scale

    np.testing.assert_allclose(body_alphas, expected_body)
    np.testing.assert_allclose(nucleus_alphas, expected_body)
    assert float(np.max(body_alphas)) < 0.32


def test_explicit_body_alpha_keeps_nucleus_visible_at_body_opacity():
    pop, bio, _fields = _toy_inputs()
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.body_alpha_override = 0.2
    cfg.layers.trails = False
    cfg.layers.contact_rings = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    renderer = TrajectoryRenderer(_toy_frame_spec(), cfg)

    circles = renderer._collect_circle_overlays(
        pop,
        bio,
        {"A": deque(maxlen=1)},
    )

    assert circles.shape == (2, 8)
    np.testing.assert_allclose(circles[:, 3], np.array([0.2, 0.2], dtype=np.float32))


def test_birth_frame_alpha_ramp_preserves_annotations():
    spec = _toy_frame_spec()
    bio = {
        "A": {
            "surf": np.ones((2, 1), dtype=np.float32),
            "rec": np.ones((2, 1), dtype=np.float32),
            "rec_act": np.ones((2, 1), dtype=np.float32),
        }
    }
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.layers.trails = False
    cfg.layers.contact_rings = True
    cfg.layers.ligands = True
    cfg.layers.receptors = True
    renderer = TrajectoryRenderer(spec, cfg)

    states = []
    for frame_idx in range(5):
        states.append(
            {
                "A": {
                    "pos": np.array([[8.0, 8.0], [8.5, 8.5]], dtype=np.float32),
                    "vel": np.zeros((2, 2), dtype=np.float32),
                    "alive": np.array([True, True], dtype=bool),
                    "life_id": np.array([1, 2], dtype=np.int32),
                    "clone_id": np.array([1, 1], dtype=np.int32),
                    "parent_id": np.array([-1, 1], dtype=np.int32),
                    "division_elapsed": np.array(
                        [0.0, 0.0] if frame_idx == 0 else [1.0, 1.0],
                        dtype=np.float32,
                    ),
                    "death_elapsed": np.array([2.0, 0.0], dtype=np.float32),
                    "birth_parent": np.array([frame_idx == 0, False], dtype=bool),
                    "differentiate_parent": np.array([False, False], dtype=bool),
                    "self_destruct": np.array([False, False], dtype=bool),
                    "prev_alive": np.array([True, frame_idx > 0], dtype=bool),
                }
            }
        )

    renderer._prepare_signal_scales(states, [bio] * len(states))
    contexts = renderer._prepare_frame_contexts(states)
    expected_mixes = tuple(renderer_mod.BIRTH_ALPHA_MIXES) + (0.0,)
    body_radius = renderer._body_radius_px("A")
    normal_body_alpha = cfg.agents.body_alpha
    normal_nucleus_alpha = cfg.agents.body_alpha * renderer_mod.NUCLEUS_ALPHA_FRAC

    for frame_idx, expected_mix in enumerate(expected_mixes):
        np.testing.assert_allclose(
            contexts[frame_idx].birth_alpha_mix["A"],
            np.full((2,), expected_mix, dtype=np.float32),
        )
        circles = renderer._collect_circle_overlays(
            states[frame_idx],
            bio,
            {"A": deque(maxlen=1)},
            frame_context=contexts[frame_idx],
        )
        assert circles.shape == (10, 8)
        np.testing.assert_allclose(
            circles[:2, 3],
            np.full((2,), normal_body_alpha + (1.0 - normal_body_alpha) * expected_mix, dtype=np.float32),
        )
        np.testing.assert_allclose(
            circles[2:4, 2],
            np.full((2,), body_radius * renderer_mod.NUCLEUS_RADIUS_FRAC, dtype=np.float32),
        )
        np.testing.assert_allclose(
            circles[2:4, 3],
            np.full((2,), normal_nucleus_alpha + (1.0 - normal_nucleus_alpha) * expected_mix, dtype=np.float32),
        )

    birth_circles = renderer._collect_circle_overlays(
        states[0],
        bio,
        {"A": deque(maxlen=1)},
        frame_context=contexts[0],
    )
    np.testing.assert_allclose(
        birth_circles[:2, 3],
        np.full((2,), 1.0, dtype=np.float32),
    )
    np.testing.assert_allclose(
        birth_circles[2:4, 3],
        np.full((2,), 1.0, dtype=np.float32),
    )
    assert np.all(birth_circles[4:6, 7] > 0.0)
    assert birth_circles[6:10].shape == (4, 8)


def test_differentiation_parent_suppresses_death_burst():
    spec = _toy_frame_spec()
    renderer = TrajectoryRenderer(spec, RenderConfig(width=64, backend="cpu"))
    contexts = renderer._prepare_frame_contexts(
        [
            _single_cell_state(alive=True, life_id=5),
            _single_cell_state(alive=False, life_id=5, differentiate_parent=True),
        ]
    )

    assert contexts[1].death_burst_batches == []


def test_backend_auto_falls_back_when_wgpu_probe_fails(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (False, "probe failed"))
    renderer = TrajectoryRenderer(_toy_frame_spec(), RenderConfig(width=64, backend="auto"))
    assert renderer.backend_active == "cpu"


def test_backend_wgpu_raises_when_probe_fails(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (False, "probe failed"))
    with pytest.raises(RuntimeError, match="unavailable"):
        TrajectoryRenderer(_toy_frame_spec(), RenderConfig(width=64, backend="wgpu"))


def test_backend_auto_prefers_wgpu_when_available(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))

    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    renderer = TrajectoryRenderer(_toy_frame_spec(), RenderConfig(width=64, backend="auto"))
    assert renderer.backend_active == "wgpu"


def test_wgpu_backend_uses_compositor_render(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()
    renderer = TrajectoryRenderer(spec, RenderConfig(width=64, backend="auto"))
    frames = renderer.frames_from_trajectory([pop], [bio], [fields])
    assert renderer.backend_active == "wgpu"
    assert len(frames) == 1
    assert frames[0].shape == (64, 64, 4)
    assert renderer._wgpu_compositor is not None
    assert renderer._wgpu_compositor.calls == 1


@pytest.mark.parametrize("blend_mode", ["scaled-additive", "additive"])
@pytest.mark.parametrize("stream", [False, True])
def test_wgpu_receives_raw_field_layers_with_norm_params(monkeypatch: pytest.MonkeyPatch, blend_mode, stream):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()
    fields = np.zeros_like(fields)
    fields[0, 4:12, 4:12] = 10.0

    cfg = RenderConfig(width=64, backend="auto")
    cfg.fields.blend_mode = blend_mode
    renderer = TrajectoryRenderer(spec, cfg)
    if stream:
        renderer.frames_from_trajectory([pop], [bio], [fields])
    else:
        renderer.render_frame(pop, bio, fields, t=0, trail_histories={"A": deque()})

    payload = renderer._wgpu_compositor.last
    assert payload is not None
    assert payload["field_rgb_scale"] == renderer._field_blend_scale()
    assert float(np.max(payload["field_layers"])) >= 9.0
    assert payload["field_los"].shape == (1,)
    assert payload["field_his"].shape == (1,)
    assert payload["field_gammas"].shape == (1,)
    assert float(payload["field_his"][0]) > float(payload["field_los"][0])
    assert float(payload["field_gammas"][0]) == pytest.approx(float(renderer.config.fields.gamma))


def test_contact_ring_primitives_encode_ring_inner_radius(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()

    cfg = RenderConfig(width=64, backend="auto")
    cfg.layers.trails = False
    cfg.layers.agent_bodies = False
    cfg.layers.contact_rings = True
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    cfg.agents.body_ring_thickness = 2.0
    renderer = TrajectoryRenderer(spec, cfg)
    renderer.frames_from_trajectory([pop], [bio], [fields])

    circles = renderer._wgpu_compositor.last["circles"]
    assert circles.shape[0] > 0
    inner_fracs = circles[:, 7]
    assert np.any(inner_fracs > 0.0)


def test_agent_body_primitives_are_filled_without_contact_ring(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()

    cfg = RenderConfig(width=64, backend="auto")
    cfg.layers.trails = False
    cfg.layers.agent_bodies = True
    cfg.layers.contact_rings = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    renderer = TrajectoryRenderer(spec, cfg)
    renderer.frames_from_trajectory([pop], [bio], [fields])

    circles = renderer._wgpu_compositor.last["circles"]
    assert circles.shape[0] > 0
    inner_fracs = circles[:, 7]
    assert np.all(inner_fracs == 0.0)


def test_wgpu_path_skips_cpu_overlay_calls(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("CPU overlay path should not run for wgpu backend")

    monkeypatch.setattr(renderer_mod.TrajectoryRenderer, "_overlay_velocity_vectors", _forbidden)
    monkeypatch.setattr(renderer_mod.TrajectoryRenderer, "_overlay_labels", _forbidden)
    monkeypatch.setattr(renderer_mod.TrajectoryRenderer, "_draw_highlight", _forbidden)

    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()
    cfg = RenderConfig(width=64, backend="auto", highlight_agent="A:0")
    cfg.layers.velocity_vectors = True
    cfg.layers.labels = True
    cfg.layers.highlight = True
    renderer = TrajectoryRenderer(spec, cfg)
    frame = renderer.frames_from_trajectory([pop], [bio], [fields])[0]
    assert frame.shape == (64, 64, 4)


def test_gpu_overlay_layers_use_compact_payloads(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    spec = _toy_frame_spec()
    pop, bio, fields = _toy_inputs()

    base_cfg = RenderConfig(width=64, backend="auto")
    base_cfg.layers.trails = False
    base_cfg.layers.agent_bodies = False
    base_cfg.layers.ligands = False
    base_cfg.layers.receptors = False
    base_cfg.layers.velocity_vectors = False
    base_cfg.layers.labels = False
    base_cfg.layers.highlight = False
    base_renderer = TrajectoryRenderer(spec, base_cfg)
    base_renderer.frames_from_trajectory([pop], [bio], [fields])
    base_vectors = int(base_renderer._wgpu_compositor.last["vectors"].shape[0])
    base_labels = int(base_renderer._wgpu_compositor.last["labels"].shape[0])
    base_highlights = int(base_renderer._wgpu_compositor.last["highlights"].shape[0])

    overlay_cfg = RenderConfig(width=64, backend="auto", highlight_agent="A:0")
    overlay_cfg.layers.trails = False
    overlay_cfg.layers.agent_bodies = False
    overlay_cfg.layers.ligands = False
    overlay_cfg.layers.receptors = False
    overlay_cfg.layers.velocity_vectors = True
    overlay_cfg.layers.labels = True
    overlay_cfg.layers.highlight = True
    overlay_renderer = TrajectoryRenderer(spec, overlay_cfg)
    overlay_renderer.frames_from_trajectory([pop], [bio], [fields])
    overlay_vectors = int(overlay_renderer._wgpu_compositor.last["vectors"].shape[0])
    overlay_labels = int(overlay_renderer._wgpu_compositor.last["labels"].shape[0])
    overlay_highlights = int(overlay_renderer._wgpu_compositor.last["highlights"].shape[0])

    assert base_vectors == 0
    assert base_labels == 0
    assert base_highlights == 0
    assert overlay_vectors > 0
    assert overlay_labels > 0
    assert overlay_highlights == 1


def test_death_burst_lasts_two_frames_and_uses_filled_circle_payload(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(renderer_mod, "_probe_wgpu_available", lambda: (True, "ok"))
    monkeypatch.setattr(renderer_mod, "_WGPUCompositor", _QueueingDummyCompositor)
    spec = _toy_frame_spec()
    bio = {
        "A": {
            "surf": np.zeros((1, 0), dtype=np.float32),
            "rec": np.zeros((1, 0), dtype=np.float32),
            "rec_act": np.zeros((1, 0), dtype=np.float32),
        }
    }
    fields = np.zeros((1, 16, 16), dtype=np.float32)
    states = [
        _single_cell_state(alive=True, life_id=7),
        _single_cell_state(alive=False, life_id=7),
        _single_cell_state(alive=False, life_id=7),
    ]

    cpu_renderer = TrajectoryRenderer(spec, RenderConfig(width=64, backend="cpu"))
    contexts = cpu_renderer._prepare_frame_contexts(states)
    assert contexts[0].death_burst_batches == []
    assert len(contexts[1].death_burst_batches) == 1
    assert len(contexts[2].death_burst_batches) == 1
    burst_radius = cpu_renderer._body_radius_px("A")
    assert float(contexts[1].death_burst_batches[0][0, 2]) == pytest.approx(
        burst_radius * renderer_mod.DEATH_BURST_RADIUS_SCALES[0]
    )
    assert float(contexts[2].death_burst_batches[0][0, 2]) == pytest.approx(
        burst_radius * renderer_mod.DEATH_BURST_RADIUS_SCALES[1]
    )

    gpu_renderer = TrajectoryRenderer(spec, RenderConfig(width=64, backend="auto"))
    frames = gpu_renderer.frames_from_trajectory(states, [bio, bio, bio], [fields, fields, fields])

    assert len(frames) == 3
    circles = gpu_renderer._wgpu_compositor.last["circles"]
    assert circles.shape == (1, 8)
    assert float(circles[0, 2]) == pytest.approx(burst_radius * renderer_mod.DEATH_BURST_RADIUS_SCALES[1])
    assert float(circles[0, 3]) == pytest.approx(renderer_mod.DEATH_BURST_ALPHAS[1])
    assert float(circles[0, 7]) == pytest.approx(0.0)


def test_explicit_body_alpha_scales_death_burst_opacity():
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.agents.body_alpha_override = 0.25
    renderer = TrajectoryRenderer(_toy_frame_spec(), cfg)
    centers = np.array([[32.0, 32.0]], dtype=np.float32)
    radii = np.array([8.0], dtype=np.float32)

    for stage, death_alpha in enumerate(renderer_mod.DEATH_BURST_ALPHAS):
        circles = renderer._pack_death_burst_primitives("A", centers, radii, stage)

        assert float(circles[0, 3]) == pytest.approx(death_alpha * (0.25 / 0.8))


def test_agent_bodies_toggle_hides_death_burst():
    spec = _toy_frame_spec()
    bio = {
        "A": {
            "surf": np.zeros((1, 0), dtype=np.float32),
            "rec": np.zeros((1, 0), dtype=np.float32),
            "rec_act": np.zeros((1, 0), dtype=np.float32),
        }
    }
    states = [
        _single_cell_state(alive=True, life_id=7),
        _single_cell_state(alive=False, life_id=7),
    ]
    cfg = RenderConfig(width=64, backend="cpu")
    cfg.layers.trails = False
    cfg.layers.agent_bodies = False
    cfg.layers.contact_rings = False
    cfg.layers.ligands = False
    cfg.layers.receptors = False
    renderer = TrajectoryRenderer(spec, cfg)
    contexts = renderer._prepare_frame_contexts(states)

    circles = renderer._collect_circle_overlays(
        states[1],
        bio,
        {"A": deque(maxlen=1)},
        frame_context=contexts[1],
    )

    assert contexts[1].death_burst_batches
    assert circles.shape == (0, 8)


def test_wgpu_is_importable_as_mandatory_dependency():
    if importlib.util.find_spec("wgpu") is None:
        pytest.skip("wgpu is not installed in this offline test environment")
    importlib.import_module("wgpu")


def test_wgpu_is_declared_as_project_dependency():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    assert "wgpu>=" in text


def _overlapping_field_renderer(*, backend="cpu", blend_mode="scaled-additive", background="black", channels=None):
    spec = FrameSpec(
        world_size=(4.0, 4.0), dim=2,
        field_names=("a", "b", "c", "d", "e", "f"),
        agent_types=(), receptor_channels={},
    )
    cfg = RenderConfig(width=4, height=4, backend=backend, background_color=background)
    cfg.style.background_color_top = (0, 0, 0)
    cfg.style.background_color_bottom = (0, 0, 0)
    cfg.fields.gamma = 1.0
    cfg.fields.smooth_pass = False
    cfg.fields.normalize_mode = "frame"
    cfg.fields.blend_mode = blend_mode
    cfg.fields.channels = channels
    cfg.layers.field_contours = False
    return TrajectoryRenderer(spec, cfg)


@pytest.mark.parametrize("background", ["black", "white"])
def test_scaled_additive_overlap_preserves_gradient_without_clipping(background):
    renderer = _overlapping_field_renderer(background=background)
    gradient = np.tile(np.array([0.0, 0.5, 0.75, 1.0], dtype=np.float32), (4, 1))
    fields = np.repeat(gradient[None], 6, axis=0)
    bg = 255.0 if background == "white" else 0.0
    frame = np.full((4, 4, 4), bg, dtype=np.uint8)
    renderer._draw_fields(frame, fields)
    colors = renderer.field_colors.astype(np.float64)
    scaled_color_sum = colors.sum(axis=0) / max(1.0, float(colors.sum(axis=0).max() / 255.0))
    opacity = renderer.config.fields.alpha * gradient ** renderer.config.fields.gamma
    expected = bg * (1.0 - opacity[..., None]) + opacity[..., None] * scaled_color_sum
    np.testing.assert_allclose(frame[..., :3], expected, atol=1)
    assert np.all(frame[0, 1:, :3] <= 255)
    assert not np.array_equal(frame[0, 2, :3], frame[0, 3, :3])


def test_scaled_additive_overlap_is_order_independent_and_ignores_unselected_fields():
    rng = np.random.default_rng(123)
    fields = rng.random((6, 4, 4), dtype=np.float32)
    renderer = _overlapping_field_renderer(channels=("c", "a"))
    reverse = _overlapping_field_renderer(channels=("a", "c"))
    first = renderer.frames_from_trajectory([{}], [{}], [fields])[0]
    second = reverse.frames_from_trajectory([{}], [{}], [fields])[0]
    np.testing.assert_array_equal(first, second)
    fields[[1, 3, 4, 5]] = 1e6
    np.testing.assert_array_equal(first, renderer.frames_from_trajectory([{}], [{}], [fields])[0])
    assert renderer._field_indices == (2, 0)
    _, colors, _, _, _ = renderer._collect_field_layers(fields)
    np.testing.assert_allclose(colors, renderer.field_colors[[2, 0]] / 255.0)


@pytest.mark.parametrize("normalize_mode", ["frame", "global"])
def test_fields_normalize_independently_of_other_channel_amplitudes(normalize_mode):
    renderer = _overlapping_field_renderer(channels=("a", "b"))
    renderer.config.fields.normalize_mode = normalize_mode
    gradient = np.tile(np.linspace(0, 1, 4, dtype=np.float32), (4, 1))
    fields = np.stack([gradient, gradient * 1000])
    renderer._prepare_field_scale([fields])
    np.testing.assert_allclose(
        renderer._normalize_field_channel(fields[0], 0),
        renderer._normalize_field_channel(fields[1], 1), atol=2e-6,
    )


def test_field_subset_rejects_unknown_names():
    with pytest.raises(ValueError, match="Available fields"):
        _overlapping_field_renderer(channels=("missing",))


def test_field_blend_rejects_invalid_mode():
    with pytest.raises(ValueError, match="blend_mode"):
        _overlapping_field_renderer(blend_mode="invalid")


@pytest.mark.parametrize("blend_mode", ["scaled-additive", "additive"])
@pytest.mark.parametrize("stream", [False, True])
def test_real_wgpu_field_blending_matches_cpu(blend_mode, stream):
    available, reason = renderer_mod._probe_wgpu_available()
    if not available:
        pytest.skip(reason)
    cpu = _overlapping_field_renderer(blend_mode=blend_mode)
    gpu = _overlapping_field_renderer(backend="wgpu", blend_mode=blend_mode)
    rng = np.random.default_rng(77)
    fields = rng.random((6, 4, 4), dtype=np.float32)
    # Matching source/output grids and no smoothing isolate compositor parity
    # from the intentionally different CPU/GPU interpolation methods.
    if stream:
        expected = list(cpu.iter_frames_from_trajectory([{}, {}], [{}, {}], [fields, fields * 2]))
        actual = list(gpu.iter_frames_from_trajectory([{}, {}], [{}, {}], [fields, fields * 2]))
    else:
        expected = cpu.render_frame({}, {}, fields, t=0, trail_histories={})
        actual = gpu.render_frame({}, {}, fields, t=0, trail_histories={})
    np.testing.assert_allclose(actual, expected, atol=1)


def test_scaled_additive_preserves_superposition_and_fixed_temporal_exposure():
    renderer = _overlapping_field_renderer(channels=("a", "b", "c"))
    renderer._selected_field_colors = np.array([(255, 0, 0), (0, 255, 0), (255, 0, 0)], dtype=np.float32)
    renderer.config.fields.normalize_mode = "global"
    renderer.config.fields.scale_burn_in = 0
    renderer.config.fields.gamma = 1.0
    only_a = np.zeros((6, 4, 4), dtype=np.float32)
    only_b = np.zeros_like(only_a)
    only_a[0, 1, 1] = 0.4
    only_b[1, 1, 1] = 0.6
    both = only_a + only_b
    reference = np.zeros_like(only_a)
    reference[:3, 3, 3] = 1.0
    frames = renderer.frames_from_trajectory(
        [{}] * 5, [{}] * 5, [reference, only_a, only_b, both, both * 0.5],
    )
    assert renderer._field_blend_scale() == 0.5
    a, b, combined, half = [frame[1, 1, :3].astype(float) for frame in frames[1:]]
    # Adding green must leave the red contribution intact, unlike local weighting.
    np.testing.assert_allclose(combined, a + b, atol=1)
    np.testing.assert_allclose(half, combined * 0.5, atol=1)
    expected = 255 * renderer.config.fields.alpha * 0.5 * np.array([0.4, 0.6, 0.0])
    np.testing.assert_allclose(combined, expected, atol=1)


@pytest.mark.parametrize("colors, expected_scale", [
    ([(255, 0, 0), (0, 255, 0), (0, 0, 255)], 1.0),
    ([(255, 0, 0)] * 3, 1.0 / 3.0),
    ([(0, 0, 0)] * 3, 1.0),
])
def test_scaled_additive_scale_depends_on_palette_rgb_headroom(colors, expected_scale):
    renderer = _overlapping_field_renderer(channels=("c", "a", "b"))
    renderer._selected_field_colors = np.asarray(colors, dtype=np.float32)
    assert renderer._field_blend_scale() == pytest.approx(expected_scale)


def test_scaled_additive_empty_selection_and_zero_alpha_leave_background():
    renderer = _overlapping_field_renderer(channels=())
    assert renderer._field_blend_scale() == 1.0
    original = np.full((4, 4, 4), 40, dtype=np.uint8)
    fields = np.random.default_rng(2).random((6, 4, 4), dtype=np.float32)
    for renderer in (renderer, _overlapping_field_renderer()):
        renderer.config.fields.alpha = 0.0
        frame = original.copy()
        renderer._draw_fields(frame, fields)
        np.testing.assert_array_equal(frame, original)
