# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Discrete field operators.

The ``D`` arguments in this module are internal grid-index coefficients. The
environment adapter converts configured physical diffusion with
``D_internal = D_physical / grid_spacing**2`` before calling these operators.
"""

import jax.numpy as jnp
from jax.lax.linalg import tridiagonal_solve

def spectral_wrap_kernel_2d(shape, D, decay, dt):
    _C, H, W = shape
    ky = jnp.arange(H, dtype=jnp.float32)
    kx = jnp.arange((W // 2) + 1, dtype=jnp.float32)
    mu_y = 2.0 - 2.0 * jnp.cos((2.0 * jnp.pi * ky) / float(H))
    mu_x = 2.0 - 2.0 * jnp.cos((2.0 * jnp.pi * kx) / float(W))
    mu = mu_y[None, :, None] + mu_x[None, None, :]
    rate = D.astype(jnp.float32)[:, None, None] * mu + decay.astype(jnp.float32)[:, None, None]
    return jnp.exp(-jnp.asarray(dt, dtype=jnp.float32) * rate)


def spectral_wrap_kernel_1d(shape, D, decay, dt):
    _C, W = shape
    kx = jnp.arange((W // 2) + 1, dtype=jnp.float32)
    mu = 2.0 - 2.0 * jnp.cos((2.0 * jnp.pi * kx) / float(W))
    rate = D.astype(jnp.float32)[:, None] * mu[None, :] + decay.astype(jnp.float32)[:, None]
    return jnp.exp(-jnp.asarray(dt, dtype=jnp.float32) * rate)


def _dct2_orthonormal_matrix(n):
    spatial = jnp.arange(n, dtype=jnp.float32)[None, :]
    modes = jnp.arange(n, dtype=jnp.float32)[:, None]
    mat = jnp.cos((jnp.pi / float(n)) * (spatial + 0.5) * modes)
    scale = jnp.full((n,), jnp.sqrt(2.0 / float(n)), dtype=jnp.float32)
    scale = scale.at[0].set(jnp.sqrt(1.0 / float(n)))
    return mat * scale[:, None]


def spectral_neumann_coefficients_1d(shape, D, decay, dt):
    _C, W = shape
    transform_x = _dct2_orthonormal_matrix(W)
    kx = jnp.arange(W, dtype=jnp.float32)
    mu = 2.0 - 2.0 * jnp.cos((jnp.pi * kx) / float(W))
    rate = D.astype(jnp.float32)[:, None] * mu[None, :] + decay.astype(jnp.float32)[:, None]
    kernel = jnp.exp(-jnp.asarray(dt, dtype=jnp.float32) * rate)
    return transform_x, kernel


def spectral_neumann_coefficients_2d(shape, D, decay, dt):
    _C, H, W = shape
    transform_y = _dct2_orthonormal_matrix(H)
    transform_x = _dct2_orthonormal_matrix(W)
    ky = jnp.arange(H, dtype=jnp.float32)
    kx = jnp.arange(W, dtype=jnp.float32)
    mu_y = 2.0 - 2.0 * jnp.cos((jnp.pi * ky) / float(H))
    mu_x = 2.0 - 2.0 * jnp.cos((jnp.pi * kx) / float(W))
    mu = mu_y[None, :, None] + mu_x[None, None, :]
    rate = D.astype(jnp.float32)[:, None, None] * mu + decay.astype(jnp.float32)[:, None, None]
    kernel = jnp.exp(-jnp.asarray(dt, dtype=jnp.float32) * rate)
    return transform_y, transform_x, kernel


def spectral_wrap_decay_2d_with_kernel(F, kernel):
    F32 = F.astype(jnp.float32)
    _C, H, W = F32.shape
    F_hat = jnp.fft.rfftn(F32, axes=(1, 2))
    out = jnp.fft.irfftn(F_hat * kernel.astype(F_hat.dtype), s=(H, W), axes=(1, 2))
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def spectral_wrap_decay_1d_with_kernel(F, kernel):
    F32 = F.astype(jnp.float32)
    _, W = F32.shape
    F_hat = jnp.fft.rfft(F32, axis=1)
    out = jnp.fft.irfft(F_hat * kernel.astype(F_hat.dtype), n=W, axis=1)
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def spectral_neumann_decay_1d_with_coefficients(F, coeffs):
    transform_x, kernel = coeffs
    F32 = F.astype(jnp.float32)
    coeff = jnp.einsum("cw,xw->cx", F32, transform_x)
    coeff = coeff * kernel
    out = jnp.einsum("cx,xw->cw", coeff, transform_x)
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def spectral_neumann_decay_2d_with_coefficients(F, coeffs):
    transform_y, transform_x, kernel = coeffs
    F32 = F.astype(jnp.float32)
    coeff_y = jnp.einsum("yh,chw->cyw", transform_y, F32)
    coeff = jnp.einsum("cyw,xw->cyx", coeff_y, transform_x)
    coeff = coeff * kernel
    out_y = jnp.einsum("yh,cyx->chx", transform_y, coeff)
    out = jnp.einsum("chx,xw->chw", out_y, transform_x)
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def _spectral_wrap_decay_2d(F, D, decay, dt):
    kernel = spectral_wrap_kernel_2d(F.shape, D, decay, dt)
    return spectral_wrap_decay_2d_with_kernel(F, kernel)


def _spectral_wrap_decay_1d(F, D, decay, dt):
    kernel = spectral_wrap_kernel_1d(F.shape, D, decay, dt)
    return spectral_wrap_decay_1d_with_kernel(F, kernel)


def _spectral_neumann_decay_2d(F, D, decay, dt):
    coeffs = spectral_neumann_coefficients_2d(F.shape, D, decay, dt)
    return spectral_neumann_decay_2d_with_coefficients(F, coeffs)


def _spectral_neumann_decay_1d(F, D, decay, dt):
    coeffs = spectral_neumann_coefficients_1d(F.shape, D, decay, dt)
    return spectral_neumann_decay_1d_with_coefficients(F, coeffs)


def _neumann_coefficients(alpha, n):
    C = alpha.shape[0]
    dtype = alpha.dtype
    ones = jnp.ones((C, n), dtype=dtype)
    lower = -alpha[:, None] * ones
    diag = ones + 2.0 * alpha[:, None]
    upper = -alpha[:, None] * ones
    lower = lower.at[:, 0].set(0.0)
    upper = upper.at[:, -1].set(0.0)
    diag = diag.at[:, 0].set(1.0 + alpha)
    diag = diag.at[:, -1].set(1.0 + alpha)
    return lower, diag, upper


def _implicit_lod_decay_1d(F, D, decay, dt):
    F32 = F.astype(jnp.float32)
    _, W = F32.shape
    if W <= 1:
        decayed = F32 * jnp.exp(-decay.astype(jnp.float32)[:, None] * jnp.asarray(dt, dtype=jnp.float32))
        return jnp.clip(decayed, 0.0, jnp.inf).astype(F.dtype)
    alpha = D.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32)
    lower, diag, upper = _neumann_coefficients(alpha, W)
    out = tridiagonal_solve(lower, diag, upper, F32[:, :, None])[:, :, 0]
    out = out * jnp.exp(-decay.astype(jnp.float32)[:, None] * jnp.asarray(dt, dtype=jnp.float32))
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def implicit_lod_coefficients_1d(shape, D, decay, dt):
    _C, W = shape
    alpha = D.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32)
    lower, diag, upper = _neumann_coefficients(alpha, W)
    decay_scale = jnp.exp(-decay.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32))
    return lower, diag, upper, decay_scale


def implicit_lod_coefficients_2d(shape, D, decay, dt):
    _C, H, W = shape
    alpha = D.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32)
    lower_x, diag_x, upper_x = _neumann_coefficients(alpha, W)
    lower_y, diag_y, upper_y = _neumann_coefficients(alpha, H)
    decay_scale = jnp.exp(-decay.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32))
    return lower_x, diag_x, upper_x, lower_y, diag_y, upper_y, decay_scale


def implicit_lod_decay_1d_with_coefficients(F, coeffs):
    lower, diag, upper, decay_scale = coeffs
    F32 = F.astype(jnp.float32)
    _, W = F32.shape
    if W <= 1:
        out = F32 * decay_scale[:, None]
        return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)
    out = tridiagonal_solve(lower, diag, upper, F32[:, :, None])[:, :, 0]
    out = out * decay_scale[:, None]
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def implicit_lod_decay_2d_with_coefficients(F, coeffs):
    lower_x, diag_x, upper_x, lower_y, diag_y, upper_y, decay_scale = coeffs
    F32 = F.astype(jnp.float32)
    _C, H, W = F32.shape
    if H <= 1 and W <= 1:
        out = F32 * decay_scale[:, None, None]
        return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)

    out = F32
    if W > 1:
        out_t = jnp.swapaxes(out, 1, 2)
        out_t = tridiagonal_solve(lower_x, diag_x, upper_x, out_t)
        out = jnp.swapaxes(out_t, 1, 2)
    if H > 1:
        out = tridiagonal_solve(lower_y, diag_y, upper_y, out)

    out = out * decay_scale[:, None, None]
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def _implicit_lod_decay_2d(F, D, decay, dt):
    F32 = F.astype(jnp.float32)
    C, H, W = F32.shape
    if H <= 1 and W <= 1:
        decayed = F32 * jnp.exp(-decay.astype(jnp.float32)[:, None, None] * jnp.asarray(dt, dtype=jnp.float32))
        return jnp.clip(decayed, 0.0, jnp.inf).astype(F.dtype)

    alpha = D.astype(jnp.float32) * jnp.asarray(dt, dtype=jnp.float32)
    out = F32
    if W > 1:
        lower_x, diag_x, upper_x = _neumann_coefficients(alpha, W)
        out_t = jnp.swapaxes(out, 1, 2)
        out_t = tridiagonal_solve(lower_x, diag_x, upper_x, out_t)
        out = jnp.swapaxes(out_t, 1, 2)
    if H > 1:
        lower_y, diag_y, upper_y = _neumann_coefficients(alpha, H)
        out = tridiagonal_solve(lower_y, diag_y, upper_y, out)

    out = out * jnp.exp(-decay.astype(jnp.float32)[:, None, None] * jnp.asarray(dt, dtype=jnp.float32))
    return jnp.clip(out, 0.0, jnp.inf).astype(F.dtype)


def diffuse_decay_2d(F, D, decay, dt, boundary="wrap", method="explicit"):
    """Diffuse and decay a 2D field stack.

    For large decay rates the previous Euler update (F + dt*(... - decay*F))
    became unstable (oscillating sign and blowing up when decay*dt > 2).
    Applying decay as an exponential multiplier keeps the step stable for any
    decay while retaining the existing explicit diffusion scheme.
    """
    if method == "spectral_wrap":
        if boundary != "wrap":
            raise ValueError("spectral_wrap field solver requires boundary='wrap'")
        return _spectral_wrap_decay_2d(F, D, decay, dt)
    if method == "implicit_lod":
        if boundary == "wrap":
            raise ValueError("implicit_lod field solver is for non-wrap no-flux boundaries")
        return _implicit_lod_decay_2d(F, D, decay, dt)
    if method == "spectral_neumann":
        if boundary == "wrap":
            raise ValueError("spectral_neumann field solver is for non-wrap no-flux boundaries")
        return _spectral_neumann_decay_2d(F, D, decay, dt)
    if method != "explicit":
        raise ValueError(f"Unknown field solver method '{method}'")
    if boundary == "wrap":
        up = jnp.roll(F, -1, axis=1)
        down = jnp.roll(F, 1, axis=1)
        left = jnp.roll(F, 1, axis=2)
        right = jnp.roll(F, -1, axis=2)
    else:
        padded = jnp.pad(F, ((0, 0), (1, 1), (1, 1)), mode="edge")
        up = padded[:, 2:, 1:-1]
        down = padded[:, :-2, 1:-1]
        left = padded[:, 1:-1, :-2]
        right = padded[:, 1:-1, 2:]
    lap = up + down + left + right - 4.0 * F
    diffused = F + dt * (D[:, None, None] * lap)
    decayed = diffused * jnp.exp(-decay[:, None, None] * dt)
    return jnp.clip(decayed, 0.0, jnp.inf)

def diffuse_decay_1d(F, D, decay, dt, boundary="wrap", method="explicit"):
    # F: [C,W]
    if method == "spectral_wrap":
        if boundary != "wrap":
            raise ValueError("spectral_wrap field solver requires boundary='wrap'")
        return _spectral_wrap_decay_1d(F, D, decay, dt)
    if method == "implicit_lod":
        if boundary == "wrap":
            raise ValueError("implicit_lod field solver is for non-wrap no-flux boundaries")
        return _implicit_lod_decay_1d(F, D, decay, dt)
    if method == "spectral_neumann":
        if boundary == "wrap":
            raise ValueError("spectral_neumann field solver is for non-wrap no-flux boundaries")
        return _spectral_neumann_decay_1d(F, D, decay, dt)
    if method != "explicit":
        raise ValueError(f"Unknown field solver method '{method}'")
    if boundary == "wrap":
        left = jnp.roll(F, 1, axis=1)
        right = jnp.roll(F, -1, axis=1)
    else:
        padded = jnp.pad(F, ((0, 0), (1, 1)), mode="edge")
        left = padded[:, :-2]
        right = padded[:, 2:]
    lap = left + right - 2.0 * F
    diffused = F + dt * (D[:, None] * lap)
    decayed = diffused * jnp.exp(-decay[:, None] * dt)
    return jnp.clip(decayed, 0.0, jnp.inf)

def central_grad_2d(F, boundary="wrap", spacing=1.0):
    """Return physical central gradients for a square-cell 2-D field grid.

    ``spacing`` is the common physical voxel length. Boundary-adjacent
    no-flux differences retain the existing edge padding and are expressed in
    concentration per world unit like interior differences.
    """
    inv_spacing = jnp.asarray(1.0, dtype=F.dtype) / jnp.asarray(spacing, dtype=F.dtype)
    if boundary == "wrap":
        dFy=0.5*(jnp.roll(F,-1,axis=1)-jnp.roll(F,1,axis=1)) * inv_spacing
        dFx=0.5*(jnp.roll(F,-1,axis=2)-jnp.roll(F,1,axis=2)) * inv_spacing
    else:
        padded = jnp.pad(F, ((0, 0), (1, 1), (1, 1)), mode="edge")
        dFy=0.5*(padded[:,2:,1:-1]-padded[:,:-2,1:-1]) * inv_spacing
        dFx=0.5*(padded[:,1:-1,2:]-padded[:,1:-1,:-2]) * inv_spacing
    return dFy, dFx
