# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Sequence, Any, Literal
import jax.numpy as jnp
from flax import linen as nn

POLICY_DTYPE = jnp.float16
PARAM_DTYPE = jnp.float32
_LIFECYCLE_BIRTH_INIT_PROBABILITY = 0.5


def renewal_step_count(*, refractory_time: float, step_duration: float) -> float:
    """Return the number of blocked steps before a renewal-gated event can fire."""

    refractory = max(float(refractory_time), 0.0)
    safe_step = max(float(step_duration), 1e-12)
    if refractory <= 0.0:
        return 1.0
    return float(max(1, math.ceil(refractory / safe_step)))


def lifecycle_init_probabilities(
    *,
    has_birth: bool,
    has_die: bool,
    birth_renewal_steps: float = 1.0,
    dtype=PARAM_DTYPE,
) -> jnp.ndarray:
    """Return separate hard-coded lifecycle init probabilities for birth and death."""

    birth_probability = jnp.asarray(_LIFECYCLE_BIRTH_INIT_PROBABILITY, dtype=dtype)
    renewal_steps = jnp.maximum(
        jnp.asarray(birth_renewal_steps, dtype=dtype),
        jnp.asarray(1.0, dtype=dtype),
    )
    death_probability = birth_probability / renewal_steps

    values = []
    if has_birth:
        values.append(birth_probability)
    if has_die:
        values.append(death_probability)
    if not values:
        return jnp.zeros((0,), dtype=dtype)
    return jnp.stack(values)


def lifecycle_init_biases(
    *,
    has_birth: bool,
    has_die: bool,
    birth_renewal_steps: float = 1.0,
    dtype=PARAM_DTYPE,
) -> jnp.ndarray:
    """Return separate hard-coded lifecycle init biases for birth and death.

    Birth keeps the old main-equivalent midpoint probability, while death starts
    at the birth probability divided by the number of blocked birth renewal steps.
    """

    probs = lifecycle_init_probabilities(
        has_birth=has_birth,
        has_die=has_die,
        birth_renewal_steps=birth_renewal_steps,
        dtype=dtype,
    )
    eps = jnp.asarray(1e-6, dtype=dtype)
    probs = jnp.clip(probs, eps, jnp.asarray(1.0, dtype=dtype) - eps)
    return jnp.log(probs) - jnp.log1p(-probs)

def ortho(scale=jnp.sqrt(2)):
    return nn.initializers.orthogonal(scale)


def scaled_partial_identity(scale=1.0):
    """Initializer that places a scaled identity on the shared min(in,out) diagonal."""
    def init(key, shape, dtype=PARAM_DTYPE):
        if len(shape) != 2:
            raise ValueError("scaled_partial_identity expects a 2D kernel shape")
        in_dim, out_dim = shape
        diag_dim = min(in_dim, out_dim)
        kernel = jnp.zeros((in_dim, out_dim), dtype)
        if diag_dim > 0:
            idx = jnp.arange(diag_dim)
            kernel = kernel.at[idx, idx].set(scale)
        return kernel
    return init


def MLP(
    hidden: Sequence[int],
    act=nn.tanh,
    *,
    compute_dtype=None,
    dot_precision=None,
):
    dtype = POLICY_DTYPE if compute_dtype is None else compute_dtype
    layers = []
    for h in hidden:
        layers.append(
            nn.Dense(
                h,
                kernel_init=ortho(),
                bias_init=nn.initializers.zeros_init(),
                dtype=dtype,
                param_dtype=PARAM_DTYPE,
                precision=dot_precision,
            )
        )
        layers.append(nn.LayerNorm(dtype=dtype, param_dtype=PARAM_DTYPE))
        layers.append(act)
    return nn.Sequential(layers)

class N2_Env_to_Rec(nn.Module):
    """Map environment observation + receptor concentrations to receptor activations.

    Produces one activation per receptor channel -> shape (B, R).
    """
    rec_dim: int
    spatial_dim: int = 1
    hidden: Sequence[int]=(128,128)
    activation_mode: Literal["mlp", "sigmoid", "hill"] = "mlp"
    hill_init_slope: float = 4.0
    hill_init_midpoint: float = 0.5
    compute_dtype: Any = None
    dot_precision: Any = None

    @nn.compact
    def __call__(self, obs_vec, rec_conc):
        # obs_vec: [B, O]; rec_conc: [B, R]
        dtype = POLICY_DTYPE if self.compute_dtype is None else self.compute_dtype
        obs_vec = obs_vec.astype(dtype)
        batch_size = obs_vec.shape[0]
        # Edge cases:
        # - If rec_dim == 0 we have no receptors -> return empty activations.
        if self.rec_dim <= 0:
            return jnp.zeros((batch_size, 0), dtype=dtype)

        if self.activation_mode == "mlp":
            x = MLP(
                self.hidden,
                compute_dtype=dtype,
                dot_precision=self.dot_precision,
            )(obs_vec)
            latent = nn.Dense(
                self.rec_dim,
                name="env_latent",
                dtype=dtype,
                param_dtype=PARAM_DTYPE,
                precision=self.dot_precision,
            )(x)  # [B, R]
            activations = nn.sigmoid(latent)
        elif self.activation_mode in {"sigmoid", "hill"}:
            # Independent per-receptor transfer functions from obs components to [0,1].
            if obs_vec.shape[-1] >= self.rec_dim:
                obs_in = obs_vec[:, : self.rec_dim]
            else:
                pad = jnp.zeros((batch_size, self.rec_dim - obs_vec.shape[-1]), dtype=obs_vec.dtype)
                obs_in = jnp.concatenate([obs_vec, pad], axis=-1)

            hill_slope = self.param(
                "hill_slope",
                lambda key: jnp.full((self.rec_dim,), self.hill_init_slope, dtype=PARAM_DTYPE),
            )
            slope = nn.softplus(hill_slope).astype(dtype)  # ensure monotonicity
            if self.activation_mode == "sigmoid":
                hill_mid = self.param(
                    "hill_midpoint",
                    lambda key: jnp.full((self.rec_dim,), self.hill_init_midpoint, dtype=PARAM_DTYPE),
                )
                mid = hill_mid.astype(dtype)
                # Legacy mode: sigmoid(slope * (x - midpoint)).
                logits = slope[None, :] * (obs_in - mid[None, :])
                activations = nn.sigmoid(logits)
            else:
                # Exact Hill form with safe clamping:
                # x^n / (K^n + x^n) == sigmoid(n * (log x - log K)).
                eps = jnp.asarray(1e-6, dtype=obs_in.dtype)
                x_pos = jnp.maximum(obs_in, eps)
                if self.has_variable("params", "hill_log_K"):
                    log_k_param = jnp.asarray(self.get_variable("params", "hill_log_K"), dtype=PARAM_DTYPE)
                elif self.has_variable("params", "hill_midpoint"):
                    legacy_mid = jnp.asarray(self.get_variable("params", "hill_midpoint"), dtype=PARAM_DTYPE)
                    legacy_k = jnp.maximum(nn.softplus(legacy_mid), jnp.asarray(1e-6, dtype=PARAM_DTYPE))
                    log_k_param = jnp.log(legacy_k)
                else:
                    init_mid = jnp.asarray(self.hill_init_midpoint, dtype=PARAM_DTYPE)
                    init_k = jnp.maximum(nn.softplus(init_mid), jnp.asarray(1e-6, dtype=PARAM_DTYPE))
                    init_log_k = jnp.log(init_k)
                    log_k_param = self.param(
                        "hill_log_K",
                        lambda key: jnp.full((self.rec_dim,), init_log_k, dtype=PARAM_DTYPE),
                    )
                log_k = log_k_param.astype(dtype)
                hill_logits = slope[None, :] * (jnp.log(x_pos) - log_k[None, :])
                activations = nn.sigmoid(hill_logits)
                # Ensure zero input yields exactly zero activation (not epsilon-leak).
                activations = jnp.where(obs_in <= 0.0, jnp.zeros_like(activations), activations)
        else:
            raise ValueError(
                f"activation_mode must be 'mlp', 'sigmoid', or 'hill', got {self.activation_mode}"
            )

        if rec_conc.shape[-1] == 0:
            # Without receptor concentrations, return the latent projections directly.
            gated = activations
        else:
            gated = activations * rec_conc.astype(dtype)

        return gated

class ValueFn(nn.Module):
    hidden: Sequence[int]=(128,128)
    compute_dtype: Any = None
    dot_precision: Any = None

    @nn.compact
    def __call__(self, features):
        dtype = POLICY_DTYPE if self.compute_dtype is None else self.compute_dtype
        x = MLP(
            self.hidden,
            compute_dtype=dtype,
            dot_precision=self.dot_precision,
        )(features.astype(dtype))
        v = nn.Dense(
            1,
            dtype=dtype,
            param_dtype=PARAM_DTYPE,
            precision=self.dot_precision,
        )(x)
        return jnp.squeeze(v, axis=-1).astype(dtype)  # (B,)
