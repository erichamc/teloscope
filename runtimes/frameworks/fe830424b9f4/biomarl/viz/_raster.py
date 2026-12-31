# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compiled CPU raster operations used by the trajectory renderer.

Keep fastmath disabled: primitive order, float32 rounding and per-overlay uint8
quantization are part of the existing image semantics. Kernels also accept
strided world views into a wider dashboard canvas. Numba's cache lives in
__pycache__, outside the source files included in framework provenance.
"""

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _blend_pixel(image, y, x, inverse, red, green, blue):
    red = inverse * np.float32(image[y, x, 0]) + red
    green = inverse * np.float32(image[y, x, 1]) + green
    blue = inverse * np.float32(image[y, x, 2]) + blue
    image[y, x, 0] = min(np.float32(255), max(np.float32(0), red))
    image[y, x, 1] = min(np.float32(255), max(np.float32(0), green))
    image[y, x, 2] = min(np.float32(255), max(np.float32(0), blue))
    image[y, x, 3] = 255


@njit(cache=True, nogil=True)
def draw_circles(image, circles):
    """Rasterize ordered filled circles/rings with the CPU's integer geometry."""
    height, width = image.shape[:2]
    for i in range(circles.shape[0]):
        circle = circles[i]
        radius = float(np.float64(circle[2]))
        alpha = min(1.0, float(np.float64(circle[3])))
        if radius <= 0.0 or alpha <= 0.0:
            continue
        cy = int(round(float(np.float64(circle[0]))))
        cx = int(round(float(np.float64(circle[1]))))
        r = int(round(radius))
        inner_squared = -1
        if circle[7] > 0.0:
            inner_radius = max(0.0, radius * np.float64(circle[7]))
            thickness = max(1, int(round(radius - inner_radius)))
            inner = max(0, r - thickness)
            inner_squared = inner * inner
        a = np.float32(alpha)
        inverse = np.float32(1.0 - alpha)
        red = a * (circle[4] * np.float32(255.0))
        green = a * (circle[5] * np.float32(255.0))
        blue = a * (circle[6] * np.float32(255.0))
        for y in range(max(0, cy - r), min(height, cy + r + 1)):
            for x in range(max(0, cx - r), min(width, cx + r + 1)):
                distance = (y - cy) ** 2 + (x - cx) ** 2
                if distance > r * r or distance < inner_squared:
                    continue
                _blend_pixel(image, y, x, inverse, red, green, blue)


@njit(cache=True, inline="always")
def _sample(source, iy, ix, y, x, strength, inverse_strength):
    """Nearest sampling followed by the existing five-point output-pixel blur."""
    center = source[iy[y], ix[x]]
    if strength <= np.float32(1e-6):
        return center
    top = source[iy[max(0, y - 1)], ix[x]]
    bottom = source[iy[min(len(iy) - 1, y + 1)], ix[x]]
    left = source[iy[y], ix[max(0, x - 1)]]
    right = source[iy[y], ix[min(len(ix) - 1, x + 1)]]
    blur = ((((center + top) + bottom) + left) + right) * np.float32(0.2)
    return inverse_strength * center + strength * blur


@njit(cache=True, nogil=True)
def draw_fields(image, sources, iy, ix, colors, alpha, rgb_scale, strength, inverse_strength):
    """Fuse nearest sampling, smoothing, additive accumulation and RGB blending."""
    for y in range(image.shape[0]):
        for x in range(image.shape[1]):
            red = np.float32(0)
            green = np.float32(0)
            blue = np.float32(0)
            opacity = np.float32(0)
            for fi in range(sources.shape[0]):
                a = _sample(sources[fi], iy, ix, y, x, strength, inverse_strength) * alpha
                red += a * colors[fi, 0]
                green += a * colors[fi, 1]
                blue += a * colors[fi, 2]
                opacity = max(opacity, a)
            if opacity <= np.float32(1e-4):
                continue
            inverse = np.float32(1) - opacity
            _blend_pixel(image, y, x, inverse, red * rgb_scale, green * rgb_scale, blue * rgb_scale)


@njit(cache=True, nogil=True)
def draw_contours(image, sources, iy, ix, colors, levels, alpha, inverse_alpha, strength, inverse_strength):
    """Draw threshold crossings using two rows of scratch, preserving layer order."""
    height, width = image.shape[:2]
    rows = np.empty((2, width), dtype=np.float32)
    for fi in range(sources.shape[0]):
        red = alpha * min(np.float32(255), max(np.float32(0), colors[fi, 0] + np.float32(25)))
        green = alpha * min(np.float32(255), max(np.float32(0), colors[fi, 1] + np.float32(25)))
        blue = alpha * min(np.float32(255), max(np.float32(0), colors[fi, 2] + np.float32(25)))
        for y in range(height):
            current = y % 2
            previous = 1 - current
            for x in range(width):
                rows[current, x] = _sample(sources[fi], iy, ix, y, x, strength, inverse_strength)
            for x in range(width):
                value = rows[current, x]
                for level in levels:
                    above = value >= level
                    edge = (y > 0 and above != (rows[previous, x] >= level)) or (
                        x > 0 and above != (rows[current, x - 1] >= level)
                    )
                    if edge:
                        _blend_pixel(image, y, x, inverse_alpha, red, green, blue)
