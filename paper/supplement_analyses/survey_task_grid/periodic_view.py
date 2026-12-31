# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A translated periodic camera for the manuscript's two-dimensional frames."""
from copy import deepcopy
from dataclasses import replace

import numpy as np

from biomarl.viz.renderer import TrajectoryRenderer


def periodic_center(populations, world_size):
    """Equal weight per living agent; circular means handle the original seam."""
    size = np.asarray(world_size, dtype=float)
    living = [np.asarray(p['pos'], dtype=float)[np.asarray(p['alive'], dtype=bool)]
              for p in populations.values()]
    positions = np.concatenate(living) if living else np.empty((0, len(size)))
    center = size / 2
    resultant = np.zeros_like(size)
    if len(positions):
        mean = np.exp(2j * np.pi * positions / size).mean(axis=0)
        resultant = np.abs(mean)
        defined = resultant > 1e-6
        center[defined] = (np.angle(mean[defined]) % (2 * np.pi)) * size[defined] / (2 * np.pi)
    return {'center_world_yx': center.tolist(), 'resultant_yx': resultant.tolist(),
            'alive_count': len(positions), 'undefined_axes': np.flatnonzero(resultant <= 1e-6).tolist()}


class PeriodicRenderer(TrajectoryRenderer):
    """Render 3x3 periodic copies, then expose a single translated world.

    Primitive replication preserves every agent's styling, identity, biochemical
    overlays, trails and birth/death context. Fields are tiled without changing
    their values. Normalization is prepared from the original trajectory.
    """

    def __init__(self, spec, config):
        if spec.dim != 2:
            raise ValueError('Periodic frame centering requires a 2D world')
        if config.layers.dashboard and config.dashboard.enabled:
            raise ValueError('Periodic frame centering requires the dashboard to be disabled')
        self.view_height = config.height or config.width
        self.view_width = config.width
        self.view_world_size = np.asarray(spec.world_size, dtype=float)
        self.copy_offsets = np.array([(y * self.view_height, x * self.view_width)
                                      for y in range(3) for x in range(3)])
        large_config = deepcopy(config)
        large_config.width *= 3
        large_config.height = self.view_height * 3
        super().__init__(replace(spec, world_size=tuple(3 * self.view_world_size)), large_config)

    def _repeat_entries(self, entries):
        copies = np.repeat(entries, 9, axis=0)
        copies[:, :2] += np.tile(self.copy_offsets, (len(entries), 1))
        return copies

    def _collect_circle_overlays(self, *args, **kwargs):
        return self._repeat_entries(super()._collect_circle_overlays(*args, **kwargs))

    def _collect_velocity_vector_entries(self, *args, **kwargs):
        return self._repeat_entries(super()._collect_velocity_vector_entries(*args, **kwargs))

    def _collect_label_entries(self, *args, **kwargs):
        return self._repeat_entries(super()._collect_label_entries(*args, **kwargs))

    def _collect_highlight_entries(self, *args, **kwargs):
        return self._repeat_entries(super()._collect_highlight_entries(*args, **kwargs))

    def _overlay_velocity_vectors(self, img, populations):
        self._draw_packed_circles(img, self._collect_velocity_vector_circles(populations))

    def _overlay_labels(self, img, populations):
        self._draw_packed_circles(img, self._collect_label_circles(populations))

    def _draw_highlight(self, img, populations):
        self._draw_packed_circles(img, self._collect_highlight_circles(populations))

    def render_centered_frame(self, populations, biochem, fields, **kwargs):
        info = periodic_center(populations, self.view_world_size)
        shape = np.array([self.view_height, self.view_width])
        center = np.array(info['center_world_yx']) / self.view_world_size * shape
        # The middle copy leaves a full periodic neighborhood around the crop.
        start = np.rint(center + shape / 2).astype(int)
        # Preserve the original screen-space background gradient in the crop.
        top = np.array(self.config.style.background_color_top, dtype=float)
        bottom = np.array(self.config.style.background_color_bottom, dtype=float)
        delta = (bottom - top) / max(1, self.view_height - 1)
        self.config.style.background_color_top = tuple(top - start[0] * delta)
        self.config.style.background_color_bottom = tuple(top + (self.height - 1 - start[0]) * delta)
        try:
            tiled = None if fields is None else np.tile(fields, (1, 3, 3))
            pixels = self.render_frame(populations, biochem, tiled, **kwargs)
        finally:
            self.config.style.background_color_top = tuple(top)
            self.config.style.background_color_bottom = tuple(bottom)
        y, x = start
        info.update(method='equal-agent circular mean; 3x3 periodic render; pixel-aligned camera crop',
                    crop_origin_pixels_yx=start.tolist(),
                    shift_world_yx=((shape - start) / shape * self.view_world_size).tolist(),
                    center_error_pixels_yx=(center + shape / 2 - start).tolist())
        return pixels[y:y + self.view_height, x:x + self.view_width].copy(), info
