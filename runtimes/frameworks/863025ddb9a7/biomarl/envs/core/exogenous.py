# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import jax.random as jrandom
import jax.numpy as jnp
import jax.lax as lax


EXOGENOUS_FUNCTION_PROVIDER_ENTRY_POINT_GROUP = "biomarl.exogenous_function_providers"
EXOGENOUS_FUNCTION_PROVIDER_API_VERSION = 1
ExogenousValidator = Callable[[Any, Any, Sequence[str], int, str], None]


@dataclass(frozen=True)
class ExogenousFunctionDefinition:
    """A task- or framework-owned exogenous field implementation."""

    name: str
    function: Callable[..., jnp.ndarray]
    validator: ExogenousValidator | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Exogenous function definitions require a name")
        if not callable(self.function):
            raise ValueError(f"Exogenous function '{self.name}' must be callable")
        if self.validator is not None and not callable(self.validator):
            raise ValueError(f"Exogenous function '{self.name}' validator must be callable")


@dataclass(frozen=True)
class ExogenousFunctionProvider:
    """Explicitly installed extension point for task-owned field functions."""

    name: str
    definitions: tuple[ExogenousFunctionDefinition, ...]
    api_version: int = EXOGENOUS_FUNCTION_PROVIDER_API_VERSION
    version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "definitions", tuple(self.definitions))
        if not self.name:
            raise ValueError("Exogenous function providers require a name")
        if int(self.api_version) != EXOGENOUS_FUNCTION_PROVIDER_API_VERSION:
            raise ValueError(
                f"Exogenous function provider '{self.name}' uses API {self.api_version}; "
                f"BioMARL supports API {EXOGENOUS_FUNCTION_PROVIDER_API_VERSION}"
            )
        names = [definition.name for definition in self.definitions]
        if len(names) != len(set(names)):
            raise ValueError(
                f"Exogenous function provider '{self.name}' defines duplicate function names"
            )


def _coerce_exogenous_function_provider(
    value: Any,
    *,
    expected_name: str | None = None,
) -> ExogenousFunctionProvider:
    if callable(value) and not isinstance(value, ExogenousFunctionProvider):
        value = value()
    if not isinstance(value, ExogenousFunctionProvider):
        raise ValueError(
            "Exogenous function providers must return an ExogenousFunctionProvider"
        )
    if expected_name is not None and value.name != expected_name:
        raise ValueError(
            f"Exogenous function provider entry point '{expected_name}' returned "
            f"provider '{value.name}'"
        )
    return value


def available_exogenous_function_providers() -> tuple[str, ...]:
    """List task extension providers without importing their packages."""
    entry_points = importlib_metadata.entry_points()
    selected = entry_points.select(group=EXOGENOUS_FUNCTION_PROVIDER_ENTRY_POINT_GROUP)
    return tuple(sorted({entry_point.name for entry_point in selected}))


def load_exogenous_function_provider(name: str) -> ExogenousFunctionProvider:
    """Load one explicitly configured task extension provider."""
    entry_points = importlib_metadata.entry_points()
    matches = [
        entry_point
        for entry_point in entry_points.select(group=EXOGENOUS_FUNCTION_PROVIDER_ENTRY_POINT_GROUP)
        if entry_point.name == name
    ]
    if not matches:
        available = available_exogenous_function_providers()
        suffix = f" Available providers: {', '.join(available)}" if available else ""
        raise ValueError(
            f"Exogenous function provider '{name}' is not installed. Install the package "
            f"that publishes the '{name}' entry point or remove it from exogenous.providers."
            f"{suffix}"
        )
    if len(matches) > 1:
        raise ValueError(f"Multiple installed exogenous function providers publish '{name}'")
    return _coerce_exogenous_function_provider(matches[0].load(), expected_name=name)


def gaussian_kernel1d(
    sigma: float,
    *,
    truncate: float = 3.0,
    normalize: bool = True,
    dtype=jnp.float32,
) -> jnp.ndarray:
    """Return a 1D Gaussian kernel for circular convolution."""
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma <= 0.0:
        return jnp.array([1.0], dtype=dtype)
    radius = int(math.ceil(float(truncate) * sigma))
    xs = jnp.arange(-radius, radius + 1, dtype=dtype)
    sigma_arr = jnp.asarray(sigma, dtype=dtype)
    kernel = jnp.exp(-0.5 * (xs / sigma_arr) ** 2)
    if normalize:
        kernel = kernel / jnp.sum(kernel)
    return kernel


def _convolve_circular_1d_roll(x: jnp.ndarray, kernel: jnp.ndarray, axis: int) -> jnp.ndarray:
    if kernel.shape[0] == 1:
        return x * kernel[0]
    radius = kernel.shape[0] // 2

    def body(i, acc):
        offset = i - radius
        return acc + kernel[i] * jnp.roll(x, offset, axis=axis)

    return lax.fori_loop(0, kernel.shape[0], body, jnp.zeros_like(x))


def _convolve_circular_1d_grouped(x: jnp.ndarray, kernel: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Lower circular channel-wise convolution to one grouped GPU convolution."""
    if kernel.shape[0] == 1:
        return x * kernel[0]
    radius = kernel.shape[0] // 2
    if (
        kernel.shape[0] % 2 == 0
        or axis >= x.ndim
        or x.shape[0] == 0
        or radius > x.shape[axis]
    ):
        return _convolve_circular_1d_roll(x, kernel, axis)
    channels = x.shape[0]
    kernel = kernel[::-1].astype(x.dtype)
    if x.ndim == 2 and axis == 1:
        work = x[None, ...]
        work = jnp.concatenate(
            (work[:, :, -radius:], work, work[:, :, :radius]),
            axis=2,
        )
        weights = jnp.broadcast_to(
            kernel[None, None, :],
            (channels, 1, kernel.shape[0]),
        )
        out = lax.conv_general_dilated(
            work,
            weights,
            window_strides=(1,),
            padding="VALID",
            dimension_numbers=("NCW", "OIW", "NCW"),
            feature_group_count=channels,
        )
        return out[0]
    if x.ndim == 3 and axis in (1, 2):
        work = x[None, ...]
        if axis == 1:
            work = jnp.concatenate(
                (work[:, :, -radius:, :], work, work[:, :, :radius, :]),
                axis=2,
            )
            weights = jnp.broadcast_to(
                kernel[None, None, :, None],
                (channels, 1, kernel.shape[0], 1),
            )
        else:
            work = jnp.concatenate(
                (work[:, :, :, -radius:], work, work[:, :, :, :radius]),
                axis=3,
            )
            weights = jnp.broadcast_to(
                kernel[None, None, None, :],
                (channels, 1, 1, kernel.shape[0]),
            )
        out = lax.conv_general_dilated(
            work,
            weights,
            window_strides=(1, 1),
            padding="VALID",
            dimension_numbers=("NCHW", "OIHW", "NCHW"),
            feature_group_count=channels,
        )
        return out[0]
    return _convolve_circular_1d_roll(x, kernel, axis)


def _convolve_circular_1d(x: jnp.ndarray, kernel: jnp.ndarray, axis: int) -> jnp.ndarray:
    return lax.platform_dependent(
        x,
        kernel,
        default=lambda values, weights: _convolve_circular_1d_roll(values, weights, axis),
        cuda=lambda values, weights: _convolve_circular_1d_grouped(values, weights, axis),
    )


def gaussian_blur_circular(
    field: jnp.ndarray,
    kernel_y: jnp.ndarray,
    kernel_x: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Apply separable circular Gaussian blur to [L,W] or [L,H,W] field."""
    if field.ndim == 2:
        return _convolve_circular_1d(field, kernel_y, axis=1)
    if field.ndim == 3:
        blurred = _convolve_circular_1d(field, kernel_y, axis=1)
        kx = kernel_x if kernel_x is not None else kernel_y
        return _convolve_circular_1d(blurred, kx, axis=2)
    return field


def compute_surface_density(
    pos: jnp.ndarray,
    alive: jnp.ndarray,
    ligand_values: jnp.ndarray,
    *,
    world_dim: int,
    grid: tuple,
    size: tuple,
    kernel_y: Optional[jnp.ndarray],
    kernel_x: Optional[jnp.ndarray],
    normalize_by_occupancy: bool = False,
    normalize_by_voxel_measure: bool = False,
    grid_over_size: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Deposit ligand values onto grid and apply Gaussian smoothing.

    pos: [N,D], alive: [N], ligand_values: [N,L]
    Returns: 0D -> [L], 1D -> [L,W], 2D -> [L,H,W]

    ``normalize_by_voxel_measure`` converts summed ligand amount into a
    physical line/area density. Occupancy normalization instead returns the
    local per-cell mean and therefore takes precedence.
    """
    L = ligand_values.shape[1] if ligand_values.ndim == 2 else 0
    dtype = ligand_values.dtype if ligand_values.ndim == 2 else jnp.float16
    if L == 0:
        if world_dim == 2:
            return jnp.zeros((0, grid[0], grid[1]), dtype=dtype)
        if world_dim == 1:
            return jnp.zeros((0, grid[0]), dtype=dtype)
        return jnp.zeros((0,), dtype=dtype)

    alive_mask = alive.astype(dtype)[:, None]
    values = ligand_values * alive_mask

    if world_dim == 0:
        total_alive = jnp.maximum(alive_mask.sum(axis=0), jnp.asarray(1.0, dtype=dtype))
        return values.sum(axis=0) / total_alive

    N = pos.shape[0]
    if N == 0:
        if world_dim == 2:
            return jnp.zeros((L, grid[0], grid[1]), dtype=dtype)
        return jnp.zeros((L, grid[0]), dtype=dtype)

    if grid_over_size is None:
        size_arr = jnp.asarray(size[:world_dim], dtype=pos.dtype)
        grid_arr = jnp.asarray(grid[:world_dim], dtype=pos.dtype)
        scale = grid_arr / jnp.maximum(
            size_arr,
            jnp.asarray(1e-6, dtype=pos.dtype),
        )
    else:
        scale = jnp.asarray(grid_over_size[:world_dim], dtype=pos.dtype)

    fidx = jnp.arange(L, dtype=jnp.int32)

    if world_dim == 1:
        W = grid[0]
        ix = jnp.floor(pos[:, 0] * scale[0]).astype(jnp.int32) % W
        flat_idx = (
            jnp.broadcast_to(fidx[None, :], (N, L)) * W
            + jnp.broadcast_to(ix[:, None], (N, L))
        ).reshape(-1)
        field = jnp.zeros((L, W), dtype=dtype)
        field_flat = field.reshape(-1).at[flat_idx].add(values.reshape(-1))
        field = field_flat.reshape((L, W))
        if kernel_y is not None:
            field = gaussian_blur_circular(field, kernel_y)
        if normalize_by_occupancy:
            occupancy = jnp.zeros((W,), dtype=dtype)
            occupancy = occupancy.at[ix].add(alive.astype(dtype))
            if kernel_y is not None:
                occupancy = gaussian_blur_circular(occupancy[None, :], kernel_y)[0]
            safe_occupancy = jnp.maximum(occupancy, jnp.asarray(1e-6, dtype=dtype))
            field = jnp.where(
                occupancy[None, :] > 0,
                field / safe_occupancy[None, :],
                jnp.zeros_like(field),
            )
        elif normalize_by_voxel_measure:
            voxel_length = float(size[0]) / float(grid[0])
            field = field / jnp.asarray(voxel_length, dtype=field.dtype)
        return field

    H, W = grid
    iy = jnp.floor(pos[:, 0] * scale[0]).astype(jnp.int32) % H
    ix = jnp.floor(pos[:, 1] * scale[1]).astype(jnp.int32) % W
    flat_idx = (
        jnp.broadcast_to(fidx[None, :], (N, L)) * (H * W)
        + jnp.broadcast_to(iy[:, None], (N, L)) * W
        + jnp.broadcast_to(ix[:, None], (N, L))
    ).reshape(-1)
    field = jnp.zeros((L, H, W), dtype=dtype)
    field_flat = field.reshape(-1).at[flat_idx].add(values.reshape(-1))
    field = field_flat.reshape((L, H, W))
    if kernel_y is not None:
        field = gaussian_blur_circular(field, kernel_y, kernel_x)
    if normalize_by_occupancy:
        occupancy = jnp.zeros((H, W), dtype=dtype)
        occupancy = occupancy.at[iy, ix].add(alive.astype(dtype))
        if kernel_y is not None:
            occupancy = gaussian_blur_circular(
                occupancy[None, :, :], kernel_y, kernel_x
            )[0]
        safe_occupancy = jnp.maximum(occupancy, jnp.asarray(1e-6, dtype=dtype))
        field = jnp.where(
            occupancy[None, :, :] > 0,
            field / safe_occupancy[None, :, :],
            jnp.zeros_like(field),
        )
    elif normalize_by_voxel_measure:
        voxel_area = (float(size[0]) / float(grid[0])) * (
            float(size[1]) / float(grid[1])
        )
        field = field / jnp.asarray(voxel_area, dtype=field.dtype)
    return field


def compute_surface_occupancy(
    pos: jnp.ndarray,
    alive: jnp.ndarray,
    *,
    world_dim: int,
    grid: tuple,
    size: tuple,
    kernel_y: Optional[jnp.ndarray],
    kernel_x: Optional[jnp.ndarray],
    grid_over_size: Optional[jnp.ndarray] = None,
    dtype=jnp.float16,
) -> jnp.ndarray:
    """Deposit alive-cell occupancy onto the spatial grid."""
    alive_values = alive.astype(dtype)
    if world_dim == 0:
        return alive_values.sum()
    if pos.shape[0] == 0:
        if world_dim == 2:
            return jnp.zeros((grid[0], grid[1]), dtype=dtype)
        return jnp.zeros((grid[0],), dtype=dtype)

    if grid_over_size is None:
        size_arr = jnp.asarray(size[:world_dim], dtype=pos.dtype)
        grid_arr = jnp.asarray(grid[:world_dim], dtype=pos.dtype)
        scale = grid_arr / jnp.maximum(
            size_arr,
            jnp.asarray(1e-6, dtype=pos.dtype),
        )
    else:
        scale = jnp.asarray(grid_over_size[:world_dim], dtype=pos.dtype)

    if world_dim == 1:
        W = grid[0]
        ix = jnp.floor(pos[:, 0] * scale[0]).astype(jnp.int32) % W
        occupancy = jnp.zeros((W,), dtype=dtype)
        occupancy = occupancy.at[ix].add(alive_values)
        if kernel_y is not None:
            occupancy = gaussian_blur_circular(occupancy[None, :], kernel_y)[0]
        return occupancy

    H, W = grid
    iy = jnp.floor(pos[:, 0] * scale[0]).astype(jnp.int32) % H
    ix = jnp.floor(pos[:, 1] * scale[1]).astype(jnp.int32) % W
    occupancy = jnp.zeros((H, W), dtype=dtype)
    occupancy = occupancy.at[iy, ix].add(alive_values)
    if kernel_y is not None:
        occupancy = gaussian_blur_circular(occupancy[None, :, :], kernel_y, kernel_x)[0]
    return occupancy


def _time_value(
    step_idx: jnp.ndarray,
    params: Dict[str, Any],
    *,
    exogenous_key: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    mode = params.get("mode", "constant")
    if mode == "constant":
        step = jnp.asarray(step_idx, dtype=jnp.float32)
        value = params.get("value", params.get("base", 0.0))
        return jnp.asarray(value, dtype=jnp.float32)
    if mode == "linear":
        step = jnp.asarray(step_idx, dtype=jnp.float32)
        base = jnp.asarray(params.get("base", 0.0), dtype=jnp.float32)
        slope = jnp.asarray(params.get("slope", 0.0), dtype=jnp.float32)
        return base + slope * step
    if mode == "sine":
        step = jnp.asarray(step_idx, dtype=jnp.float32)
        base = jnp.asarray(params.get("base", 0.0), dtype=jnp.float32)
        amp = jnp.asarray(params.get("amp", 1.0), dtype=jnp.float32)
        period = jnp.asarray(params.get("period", 1.0), dtype=jnp.float32)
        phase = jnp.asarray(params.get("phase", 0.0), dtype=jnp.float32)
        omega = jnp.asarray(2.0 * jnp.pi, dtype=jnp.float32) / period
        return base + amp * jnp.sin(omega * step + phase)
    if mode == "sine_daily_noise":
        step = jnp.asarray(step_idx, dtype=jnp.float32)
        base = jnp.asarray(params.get("base", 0.0), dtype=jnp.float32)
        amp = jnp.asarray(params.get("amp", 1.0), dtype=jnp.float32)
        period = jnp.asarray(params.get("period", 1.0), dtype=jnp.float32)
        phase = jnp.asarray(params.get("phase", 0.0), dtype=jnp.float32)
        omega = jnp.asarray(2.0 * jnp.pi, dtype=jnp.float32) / period
        seasonal = amp * jnp.sin(omega * step + phase)

        noise_scale = jnp.asarray(params.get("noise_scale", 1.0), dtype=jnp.float32)
        noise_interval = jnp.maximum(
            jnp.asarray(params.get("noise_interval", 1.0), dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        noise_idx = jnp.floor(step / noise_interval).astype(jnp.int32)
        seed = params.get("noise_seed", params.get("seed", None))
        if seed is None:
            if exogenous_key is None:
                key = jrandom.PRNGKey(0)
            else:
                key = jnp.asarray(exogenous_key, dtype=jnp.uint32)
        else:
            key = jrandom.PRNGKey(int(seed))
        noise_key = jrandom.fold_in(key, noise_idx)
        centered_noise = jrandom.uniform(
            noise_key,
            shape=(),
            minval=jnp.asarray(-0.5, dtype=jnp.float32),
            maxval=jnp.asarray(0.5, dtype=jnp.float32),
            dtype=jnp.float32,
        )
        value = base + seasonal + noise_scale * centered_noise
        min_value = jnp.asarray(params.get("min_value", 1e-6), dtype=jnp.float32)
        return jnp.maximum(value, min_value)
    if mode == "random_steps":
        k = int(params.get("k", 0))
        if k <= 0:
            raise ValueError("random_steps mode requires k > 0")
        min_interval = int(params.get("min_interval", 0))
        max_interval = int(params.get("max_interval", 0))
        if min_interval <= 0 or max_interval < min_interval:
            raise ValueError(
                "random_steps mode requires 0 < min_interval <= max_interval"
            )
        min_value = float(params.get("min_value", 0.0))
        max_value = float(params.get("max_value", 1.0))
        if (not math.isfinite(min_value)) or (not math.isfinite(max_value)):
            raise ValueError("random_steps mode requires finite min_value/max_value")
        if max_value < min_value:
            raise ValueError("random_steps mode requires max_value >= min_value")
        seed = params.get("seed", None)
        if seed is None:
            if exogenous_key is None:
                key = jrandom.PRNGKey(0)
            else:
                key = jnp.asarray(exogenous_key, dtype=jnp.uint32)
        else:
            key = jrandom.PRNGKey(int(seed))
        key_val, key_interval = jrandom.split(key, 2)
        values = jrandom.uniform(
            key_val,
            shape=(k,),
            minval=jnp.asarray(min_value, dtype=jnp.float32),
            maxval=jnp.asarray(max_value, dtype=jnp.float32),
            dtype=jnp.float32,
        )
        intervals = jrandom.randint(
            key_interval,
            shape=(k,),
            minval=min_interval,
            maxval=max_interval + 1,
            dtype=jnp.int32,
        )
        cumulative_ends = jnp.cumsum(intervals, axis=0)
        step = jnp.asarray(step_idx, dtype=jnp.int32)
        idx = jnp.searchsorted(cumulative_ends, step, side="right")
        idx = jnp.clip(idx, 0, k - 1)
        return values[idx]
    raise ValueError(f"Unsupported time mode '{mode}'")


def time_signal(
    step_idx,
    input_fields,
    surface_density,
    cfg,
    *,
    exogenous_key=None,
    surface_occupancy=None,
    world_static,
    spatial_shape,
    dtype,
    step_duration=None,
    step_unit="hour",
):
    del input_fields, surface_density, surface_occupancy, world_static, step_duration, step_unit
    target = _time_value(step_idx, cfg.params, exogenous_key=exogenous_key)
    if spatial_shape:
        return jnp.full(spatial_shape, target, dtype=dtype)
    return jnp.asarray(target, dtype=dtype)


def abs_deviation(
    step_idx,
    input_fields,
    surface_density,
    cfg,
    *,
    exogenous_key=None,
    surface_occupancy=None,
    world_static,
    spatial_shape,
    dtype,
    step_duration=None,
    step_unit="hour",
):
    del surface_density, world_static, spatial_shape, step_duration, step_unit
    if input_fields.shape[0] == 0:
        return jnp.asarray(0.0, dtype=dtype)
    target_field = cfg.params.get("target_field", None)
    target_idx = -1
    if target_field is not None:
        input_names = tuple(getattr(cfg, "input_fields", ()))
        try:
            target_idx = input_names.index(str(target_field))
        except ValueError as exc:
            raise ValueError(
                f"abs_deviation target_field '{target_field}' must be listed in input_fields"
            ) from exc
        if input_fields.shape[0] <= 1:
            raise ValueError("abs_deviation target_field requires at least one non-target input field")
    reducer = cfg.params.get("reducer", "mean")
    if target_idx >= 0:
        base_fields = jnp.concatenate(
            [input_fields[:target_idx], input_fields[target_idx + 1 :]],
            axis=0,
        )
    else:
        base_fields = input_fields
    if reducer == "mean":
        base = jnp.mean(base_fields, axis=0)
    elif reducer == "sum":
        base = jnp.sum(base_fields, axis=0)
    elif reducer == "first":
        base = base_fields[0]
    elif reducer == "max":
        base = jnp.max(base_fields, axis=0)
    elif reducer == "min":
        base = jnp.min(base_fields, axis=0)
    else:
        raise ValueError(f"Unsupported reducer '{reducer}'")
    if target_idx >= 0:
        target = input_fields[target_idx]
    else:
        target = _time_value(step_idx, cfg.params, exogenous_key=exogenous_key)
    out = jnp.abs(base - target).astype(dtype)
    if bool(cfg.params.get("mask_unoccupied", False)) and surface_occupancy is not None:
        threshold = jnp.asarray(
            cfg.params.get("occupancy_threshold", 0.0),
            dtype=surface_occupancy.dtype,
        )
        mask = surface_occupancy > threshold
        out = jnp.where(mask, out, jnp.zeros_like(out))
    return out


def _target_random_key(
    exogenous_key: Optional[jnp.ndarray],
    params: Mapping[str, Any],
) -> jnp.ndarray:
    seed = params.get("target_seed", None)
    if seed is not None:
        return jrandom.PRNGKey(int(seed))
    if exogenous_key is None:
        return jrandom.PRNGKey(0)
    return jnp.asarray(exogenous_key, dtype=jnp.uint32)


def _palette_values(
    palette: Mapping[str, Sequence[float]],
    symbols: Sequence[str],
) -> jnp.ndarray:
    return jnp.asarray(
        [palette[str(symbol)] for symbol in symbols],
        dtype=jnp.float32,
    )


def _random_flag_target_endpoints(
    key: jnp.ndarray,
    params: Mapping[str, Any],
    *,
    height: int,
    width: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return two different uniformly sampled RGB-band permutations."""
    symbols = tuple(params.get("band_symbols", ("R", "G", "B")))
    colors = _palette_values(params["palette"], symbols)
    permutations = jnp.asarray(
        (
            (0, 1, 2),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 0),
            (2, 0, 1),
            (2, 1, 0),
        ),
        dtype=jnp.int32,
    )
    key_first, key_offset = jrandom.split(key, 2)
    first_index = jrandom.randint(
        key_first,
        shape=(),
        minval=0,
        maxval=permutations.shape[0],
        dtype=jnp.int32,
    )
    different_offset = jrandom.randint(
        key_offset,
        shape=(),
        minval=1,
        maxval=permutations.shape[0],
        dtype=jnp.int32,
    )
    second_index = (first_index + different_offset) % permutations.shape[0]

    # This partitions non-divisible grids into solid bands whose widths differ
    # by at most one cell.
    band_index = jnp.minimum(
        (jnp.arange(width, dtype=jnp.int32) * 3) // width,
        2,
    )

    def build(permutation_index: jnp.ndarray) -> jnp.ndarray:
        ordered_colors = colors[permutations[permutation_index]]
        columns = ordered_colors[band_index]  # [W, 3]
        grid = jnp.broadcast_to(columns[None, :, :], (height, width, 3))
        return jnp.moveaxis(grid, -1, 0)

    return build(first_index), build(second_index)


def _random_rgb_target_endpoints(
    key: jnp.ndarray,
    params: Mapping[str, Any],
    *,
    height: int,
    width: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return two spatially uniform random simplex compositions."""
    alpha = jnp.asarray(
        params.get("mixture_alpha", (1.0, 1.0, 1.0)),
        dtype=jnp.float32,
    )
    candidate_count = int(params.get("endpoint_candidate_count", 8))
    candidates = jrandom.dirichlet(
        key,
        alpha,
        shape=(candidate_count,),
        dtype=jnp.float32,
    )
    first = candidates[0]
    alternatives = candidates[1:]
    distances = 0.5 * jnp.sum(jnp.abs(alternatives - first[None, :]), axis=1)
    minimum_distance = jnp.asarray(
        params.get("min_endpoint_tv", 0.25),
        dtype=jnp.float32,
    )
    eligible = distances >= minimum_distance
    first_eligible = jnp.argmax(eligible.astype(jnp.int32))
    furthest = jnp.argmax(distances)
    selected = jnp.where(jnp.any(eligible), first_eligible, furthest)
    second = alternatives[selected]

    def broadcast(composition: jnp.ndarray) -> jnp.ndarray:
        return jnp.broadcast_to(
            composition[:, None, None],
            (composition.shape[0], height, width),
        )

    return broadcast(first), broadcast(second)


def spatial_composition_target(
    step_idx: jnp.ndarray,
    cfg: Any,
    *,
    exogenous_key: Optional[jnp.ndarray],
    spatial_shape: Sequence[int],
) -> jnp.ndarray:
    """Resolve the configured fixed or reset-randomized RGB target."""
    params = cfg.params
    family = str(params.get("target_family", "fixed_rows"))
    if family == "fixed_rows":
        rows = tuple(params["target_rows"])
        palette = params["palette"]
        target = jnp.asarray(
            [[palette[symbol] for symbol in row] for row in rows],
            dtype=jnp.float32,
        )
        return jnp.moveaxis(target, -1, 0)

    if len(spatial_shape) != 2:
        raise ValueError("Generated spatial composition targets require a 2D grid")
    height, width = int(spatial_shape[0]), int(spatial_shape[1])
    key = _target_random_key(exogenous_key, params)
    if family == "permuted_bands":
        first, second = _random_flag_target_endpoints(
            key,
            params,
            height=height,
            width=width,
        )
    elif family == "random_mixture":
        first, second = _random_rgb_target_endpoints(
            key,
            params,
            height=height,
            width=width,
        )
    else:
        raise ValueError(f"Unsupported target_family '{family}'")

    schedule = str(params.get("target_schedule", "static"))
    if schedule == "static":
        return first
    if schedule == "switch":
        switch_step = jnp.asarray(
            params.get("switch_step", 256),
            dtype=jnp.float32,
        )
        return jnp.where(
            jnp.asarray(step_idx, dtype=jnp.float32) < switch_step,
            first,
            second,
        )
    if schedule == "interpolate":
        horizon_steps = int(params.get("target_horizon_steps", 512))
        denominator = jnp.asarray(max(horizon_steps - 1, 1), dtype=jnp.float32)
        weight = jnp.clip(
            jnp.asarray(step_idx, dtype=jnp.float32) / denominator,
            0.0,
            1.0,
        )
        return first + weight * (second - first)
    raise ValueError(f"Unsupported target_schedule '{schedule}'")


def spatial_composition_deviation(
    step_idx,
    input_fields,
    surface_density,
    cfg,
    *,
    exogenous_key=None,
    surface_occupancy=None,
    world_static,
    spatial_shape,
    dtype,
    step_duration=None,
    step_unit="hour",
):
    """Compare normalized local compositions with an embedded spatial target.

    Total-variation distance is half the L1 distance between two normalized
    compositions. Optionally, a bounded relative error in the total input mass
    can be mixed in as a color-independent local-density penalty. Convex
    weights keep the compound result in ``[0, 1]``. Locations without any input
    signal receive maximal stress.
    """
    del surface_density, surface_occupancy, world_static, step_duration, step_unit
    params = cfg.params
    target = spatial_composition_target(
        step_idx,
        cfg,
        exogenous_key=exogenous_key,
        spatial_shape=spatial_shape,
    )

    nonnegative = jnp.maximum(input_fields.astype(jnp.float32), 0.0)
    total = jnp.sum(nonnegative, axis=0)
    epsilon = jnp.asarray(params.get("epsilon", 1e-8), dtype=jnp.float32)
    safe_total = jnp.maximum(total, epsilon)
    composition = nonnegative / safe_total[None, ...]
    composition_stress = 0.5 * jnp.sum(jnp.abs(composition - target), axis=0)
    zero_mass_value = jnp.asarray(
        params.get("zero_mass_value", 1.0),
        dtype=jnp.float32,
    )
    composition_stress = jnp.where(
        total > epsilon,
        composition_stress,
        zero_mass_value,
    )

    composition_weight = jnp.asarray(
        params.get("composition_weight", 1.0),
        dtype=jnp.float32,
    )
    density_weight = jnp.asarray(
        params.get("density_weight", 0.0),
        dtype=jnp.float32,
    )
    density_target = jnp.asarray(
        params.get("density_target", 1.0),
        dtype=jnp.float32,
    )
    safe_density_target = jnp.maximum(density_target, epsilon)
    density_stress = jnp.clip(
        jnp.abs(total - density_target) / safe_density_target,
        0.0,
        1.0,
    )
    stress = (
        composition_weight * composition_stress
        + density_weight * density_stress
    )
    return jnp.clip(stress, 0.0, 1.0).astype(dtype)


def surface_density(
    step_idx,
    input_fields,
    surface_density,
    cfg,
    *,
    exogenous_key=None,
    surface_occupancy=None,
    world_static,
    spatial_shape,
    dtype,
    step_duration=None,
    step_unit="hour",
):
    del input_fields, exogenous_key, surface_occupancy, world_static, step_duration, step_unit
    if surface_density is None or surface_density.shape[0] == 0:
        return jnp.zeros(spatial_shape, dtype=dtype) if spatial_shape else jnp.asarray(0.0, dtype=dtype)
    reducer = cfg.params.get("reducer", "mean")
    if surface_density.shape[0] == 1:
        base = surface_density[0]
    elif reducer == "sum":
        base = jnp.sum(surface_density, axis=0)
    elif reducer == "max":
        base = jnp.max(surface_density, axis=0)
    elif reducer == "min":
        base = jnp.min(surface_density, axis=0)
    else:
        base = jnp.mean(surface_density, axis=0)
    if cfg.params.get("zero_at_reset", False):
        base = jnp.where(jnp.asarray(step_idx) == 0, jnp.zeros_like(base), base)
    return base.astype(dtype)


EXOGENOUS_FUNCTIONS: Dict[str, Callable[..., jnp.ndarray]] = {
    "time_signal": time_signal,
    "abs_deviation": abs_deviation,
    "spatial_composition_deviation": spatial_composition_deviation,
    "surface_density": surface_density,
}

_BUILTIN_EXOGENOUS_DEFINITIONS = tuple(
    ExogenousFunctionDefinition(name=name, function=function)
    for name, function in EXOGENOUS_FUNCTIONS.items()
)


def resolve_exogenous_functions(exogenous_cfg: Any = None) -> Dict[str, ExogenousFunctionDefinition]:
    """Resolve built-ins plus only the task providers requested by configuration."""
    definitions = {
        definition.name: definition for definition in _BUILTIN_EXOGENOUS_DEFINITIONS
    }
    provider_names = getattr(exogenous_cfg, "providers", ()) if exogenous_cfg is not None else ()
    for provider_name in provider_names or ():
        provider = load_exogenous_function_provider(str(provider_name))
        for definition in provider.definitions:
            if definition.name in definitions:
                raise ValueError(
                    f"Exogenous function provider '{provider.name}' conflicts with existing "
                    f"function '{definition.name}'"
                )
            definitions[definition.name] = definition
    return definitions

__all__ = [
    "gaussian_kernel1d",
    "gaussian_blur_circular",
    "compute_surface_density",
    "compute_surface_occupancy",
    "spatial_composition_target",
    "spatial_composition_deviation",
    "EXOGENOUS_FUNCTION_PROVIDER_API_VERSION",
    "EXOGENOUS_FUNCTION_PROVIDER_ENTRY_POINT_GROUP",
    "ExogenousFunctionDefinition",
    "ExogenousFunctionProvider",
    "available_exogenous_function_providers",
    "load_exogenous_function_provider",
    "resolve_exogenous_functions",
    "EXOGENOUS_FUNCTIONS",
]
