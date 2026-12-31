# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from typing import Dict, Any, Sequence, Literal, Tuple
from dataclasses import field
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm
from jax.scipy.special import gammaln, digamma
from flax import linen as nn
from ...envs.core.perturbations import PolicyMutationState
from .policy_mutation import policy_mutation_deltas
from .blocks import (
    N1_TF_to_Rates,
    N2_Env_to_Rec,
    N3_RecTF_to_TF,
    N4_Spatial_to_Move,
    N5_TFandRec_to_Endocytosis,
    ValueFn,
    MLP,
    ortho,
    lifecycle_init_biases,
)
from .packer import pack_actions, unpack_actions, RATE_ORDER
from ...utils.biophysics import ordered_rate_cap_vector
from ...envs.core.action_scoring import sum_lifecycle_scores

POLICY_DTYPE = jnp.float16
PARAM_DTYPE = jnp.float32


_GENERIC_COMPUTE_DTYPES = {
    "fp32": jnp.float32,
    "bf16": jnp.bfloat16,
    "fp16": jnp.float16,
}
_GENERIC_DOT_PRECISIONS = {
    "default": jax.lax.Precision.DEFAULT,
    "high": jax.lax.Precision.HIGH,
    "highest": jax.lax.Precision.HIGHEST,
}


def resolve_generic_compute_dtype(name: str):
    normalized = str(name).strip().lower()
    try:
        return _GENERIC_COMPUTE_DTYPES[normalized]
    except KeyError as exc:
        raise ValueError(
            "GenericPolicy compute_dtype must be one of "
            f"{sorted(_GENERIC_COMPUTE_DTYPES)}, got {name!r}."
        ) from exc


def resolve_generic_dot_precision(name: str):
    normalized = str(name).strip().lower()
    try:
        return _GENERIC_DOT_PRECISIONS[normalized]
    except KeyError as exc:
        raise ValueError(
            "GenericPolicy dot_precision must be one of "
            f"{sorted(_GENERIC_DOT_PRECISIONS)}, got {name!r}."
        ) from exc


# ---------- existing helpers (unchanged) ----------
def gaussian_sample(mu, log_std, key):
    log_std = log_std.astype(PARAM_DTYPE)
    std = jnp.exp(log_std)
    eps = jax.random.normal(key, mu.shape, dtype=PARAM_DTYPE)
    x = mu.astype(PARAM_DTYPE) + eps * std
    logp = -0.5 * ( (eps.astype(PARAM_DTYPE)**2) + 2*log_std + jnp.log(jnp.asarray(2*jnp.pi, dtype=PARAM_DTYPE)) )
    return x.astype(POLICY_DTYPE), logp.sum(-1), std.astype(POLICY_DTYPE)

def lognormal_from_raw(raw_mu, raw_log_std, key, cap=None):
    x_norm, logp_norm, std = gaussian_sample(raw_mu, raw_log_std, key)
    x = jnp.exp(x_norm.astype(PARAM_DTYPE))
    if cap is not None:
        x = jnp.clip(x, 0.0, cap)
    logp = logp_norm - jnp.sum(jnp.log(jnp.clip(x,1e-30)), axis=-1)
    return x, logp

def bernoulli_from_logits(logits, key):
    logits32 = jnp.asarray(logits, dtype=PARAM_DTYPE)
    probs = jax.nn.sigmoid(logits32)
    sample_bool = jax.random.bernoulli(key, p=probs)
    sample32 = sample_bool.astype(PARAM_DTYPE)
    sample = sample32.astype(POLICY_DTYPE)
    log_p = jax.nn.log_sigmoid(logits32)
    log_one_minus_p = jax.nn.log_sigmoid(-logits32)
    logp = sample32 * log_p + (1.0 - sample32) * log_one_minus_p
    return sample, logp.squeeze(-1), probs

# ---------- NEW: analytic log-prob utilities ----------
def _sum_masked_last(values, mask=None):
    values = jnp.asarray(values, dtype=PARAM_DTYPE)
    if mask is not None:
        values = values * jnp.asarray(mask, dtype=values.dtype)
    return jnp.sum(values, axis=-1)


def _normal_logp_sum(x, mu, log_std, mask=None):
    x32 = jnp.asarray(x, dtype=jnp.float32)
    mu32 = jnp.asarray(mu, dtype=jnp.float32)
    log_std32 = jnp.asarray(log_std, dtype=jnp.float32)
    z = (x32 - mu32) / jnp.exp(log_std32)
    terms = -0.5 * (z * z + 2.0 * log_std32 + jnp.log(2.0 * jnp.pi))
    return _sum_masked_last(terms, mask)

def _lognormal_logp_sum(x_pos, mu, log_std, cap=None):
    x32 = jnp.asarray(x_pos, dtype=jnp.float32)
    mu32 = jnp.asarray(mu, dtype=jnp.float32)
    log_std32 = jnp.asarray(log_std, dtype=jnp.float32)
    cap32 = jnp.asarray(cap, dtype=jnp.float32) if cap is not None else jnp.asarray(jnp.inf, dtype=jnp.float32)
    x_clip = jnp.clip(x32, 1e-30, cap32)
    y = jnp.log(x_clip)
    sigma = jnp.exp(log_std32)
    log_pdf = -0.5 * (((y - mu32) / sigma) ** 2) - log_std32 - 0.5 * jnp.log(2 * jnp.pi) - y
    if cap is None:
        return jnp.sum(log_pdf, axis=-1)

    cap_hit = x32 >= (cap32 - 1e-6)
    log_cap = jnp.log(cap32)
    z_cap = (log_cap - mu32) / sigma
    log_tail = norm.logsf(z_cap)
    log_pdf = jnp.where(cap_hit, log_tail, log_pdf)
    return jnp.sum(log_pdf, axis=-1)

def _bernoulli_logp_sum(x01, logits, mask=None):
    logits32 = jnp.asarray(logits, dtype=jnp.float32)
    x32 = jnp.asarray(x01, dtype=jnp.float32)
    log_p = jax.nn.log_sigmoid(logits32)
    log_one_minus_p = jax.nn.log_sigmoid(-logits32)
    return _sum_masked_last(
        x32 * log_p + (1.0 - x32) * log_one_minus_p,
        mask,
    )

def _bernoulli_entropy_from_logits(logits, mask=None):
    logits32 = jnp.asarray(logits, dtype=jnp.float32)
    p = jax.nn.sigmoid(logits32)
    log_p = jax.nn.log_sigmoid(logits32)
    log_one_minus_p = jax.nn.log_sigmoid(-logits32)
    return _sum_masked_last(
        -(p * log_p + (1.0 - p) * log_one_minus_p),
        mask,
    )

def _lognormal_exploration_entropy(log_std, dim: int):
    """Entropy of the underlying Normal; ignores the lognormal shift parameter."""
    log_std32 = jnp.asarray(log_std, dtype=jnp.float32)
    base = 0.5 * (1.0 + jnp.log(2 * jnp.pi)) * dim
    return base + jnp.sum(log_std32, axis=-1)

def _log_sigmoid(x):
    return -jax.nn.softplus(-x)

def _log_one_minus_sigmoid(x):
    return -jax.nn.softplus(x)

def _logit_clip(p, eps=1e-6):
    eps_arr = jnp.asarray(eps, dtype=p.dtype)
    upper = jnp.asarray(1.0, dtype=p.dtype) - eps_arr
    p = jnp.clip(p, eps_arr, upper)
    return jnp.log(p) - jnp.log1p(-p)

_LOGISTIC_NORMAL_EPS = 1e-6

def _safe_bounded_cap(cap):
    return jnp.maximum(
        jnp.asarray(cap, dtype=PARAM_DTYPE),
        jnp.asarray(1e-12, dtype=PARAM_DTYPE),
    )

def _normalize_bounded_action(x, cap, eps=_LOGISTIC_NORMAL_EPS):
    cap_arr = _safe_bounded_cap(cap)
    eps_arr = jnp.asarray(eps, dtype=PARAM_DTYPE)
    upper = jnp.asarray(1.0, dtype=PARAM_DTYPE) - eps_arr
    scaled = jnp.asarray(x, dtype=PARAM_DTYPE) / cap_arr
    return jnp.clip(scaled, eps_arr, upper)

def _scale_bounded_action(normalized, cap, eps=_LOGISTIC_NORMAL_EPS):
    cap_arr = _safe_bounded_cap(cap)
    norm = jnp.clip(
        jnp.asarray(normalized, dtype=PARAM_DTYPE),
        jnp.asarray(eps, dtype=PARAM_DTYPE),
        jnp.asarray(1.0, dtype=PARAM_DTYPE) - jnp.asarray(eps, dtype=PARAM_DTYPE),
    )
    return cap_arr * norm

def _sample_logistic_normal(mu, log_std, key, cap, mask=None):
    """Sample from LogisticNormal(μ, σ) mapped to (0, cap)."""
    mu = mu.astype(PARAM_DTYPE)
    log_std = log_std.astype(PARAM_DTYPE)
    std = jnp.exp(log_std)
    eps = jax.random.normal(key, mu.shape, dtype=PARAM_DTYPE)
    y = mu + eps * std
    sig = jnp.clip(
        jax.nn.sigmoid(y),
        jnp.asarray(_LOGISTIC_NORMAL_EPS, dtype=PARAM_DTYPE),
        jnp.asarray(1.0 - _LOGISTIC_NORMAL_EPS, dtype=PARAM_DTYPE),
    )
    cap_arr = _safe_bounded_cap(cap)
    x = _scale_bounded_action(sig, cap_arr)
    log_sig = jnp.log(sig)
    log_one_minus = jnp.log1p(-sig)
    log_cap = jnp.log(cap_arr)
    # Compute rollout log-prob through the same action-space path used by PPO
    # reevaluation so saturated bounded samples stay numerically consistent.
    logp = _logistic_normal_log_prob(x, mu, log_std, cap_arr, mask=mask)
    if mask is None:
        dim = mu.shape[-1] if mu.ndim > 0 else 0
        base_entropy = 0.5 * (1.0 + jnp.log(2 * jnp.pi)) * dim
        entropy = base_entropy + jnp.sum(
            log_std + log_cap + log_sig + log_one_minus,
            axis=-1,
        )
        return x, logp, entropy
    entropy_terms = (
        0.5 * (1.0 + jnp.log(2 * jnp.pi))
        + log_std
        + log_cap
        + log_sig
        + log_one_minus
    )
    entropy = _sum_masked_last(entropy_terms, mask)
    return x, logp, entropy

def _logistic_normal_log_prob(x, mu, log_std, cap, mask=None):
    """Log prob of x in (0, cap) under LogisticNormal defined by μ, log σ."""
    cap_arr = _safe_bounded_cap(cap)
    scaled = _normalize_bounded_action(x, cap_arr)
    y = _logit_clip(scaled, _LOGISTIC_NORMAL_EPS)
    log_sig = _log_sigmoid(y)
    log_one_minus = _log_one_minus_sigmoid(y)
    log_cap = jnp.log(cap_arr)
    log_jac = log_cap + log_sig + log_one_minus
    if mask is None:
        return _normal_logp_sum(y, mu, log_std) - jnp.sum(log_jac, axis=-1)
    normal_terms = (
        -0.5
        * (
            jnp.square(
                (y - jnp.asarray(mu, dtype=PARAM_DTYPE))
                / jnp.exp(jnp.asarray(log_std, dtype=PARAM_DTYPE))
            )
            + 2.0 * jnp.asarray(log_std, dtype=PARAM_DTYPE)
            + jnp.log(2.0 * jnp.pi)
        )
    )
    return _sum_masked_last(normal_terms - log_jac, mask)

def _logistic_normal_entropy(mu, log_std, key, cap, mask=None):
    """Monte Carlo estimate of entropy for LogisticNormal via single sample."""
    _, _, entropy = _sample_logistic_normal(mu, log_std, key, cap, mask=mask)
    return entropy

def _sample_tanh_normal(mu, log_std, key, scale, mask=None, output_dtype=POLICY_DTYPE):
    """Sample from tanh-squashed Normal mapped to (-scale, scale)."""
    mu = jnp.asarray(mu, dtype=PARAM_DTYPE)
    log_std = jnp.asarray(log_std, dtype=PARAM_DTYPE)
    scale_arr = jnp.asarray(scale, dtype=PARAM_DTYPE)
    std = jnp.exp(log_std)
    eps = jax.random.normal(key, mu.shape, dtype=PARAM_DTYPE)
    y = mu + eps * std
    tanh_eps = jnp.asarray(1e-3, dtype=PARAM_DTYPE)
    tanh_y = jnp.clip(jnp.tanh(y), -1.0 + tanh_eps, 1.0 - tanh_eps)
    x = scale_arr * tanh_y
    log_scale = jnp.log(jnp.maximum(scale_arr, jnp.asarray(1e-12, dtype=PARAM_DTYPE)))
    log_jac = log_scale + jnp.log(jnp.clip(1.0 - jnp.square(tanh_y), 1e-30, 1.0))
    x_policy = x.astype(output_dtype)
    logp = _tanh_normal_log_prob(
        x_policy,
        mu,
        log_std,
        scale_arr,
        mask=mask,
    )
    if mask is None:
        dim = mu.shape[-1] if mu.ndim > 0 else 0
        base_entropy = 0.5 * (1.0 + jnp.log(2 * jnp.pi)) * dim
        entropy = base_entropy + jnp.sum(log_std + log_jac, axis=-1)
        return x_policy, logp, entropy
    entropy_terms = (
        0.5 * (1.0 + jnp.log(2 * jnp.pi))
        + log_std
        + log_jac
    )
    entropy = _sum_masked_last(entropy_terms, mask)
    return x_policy, logp, entropy

def _tanh_normal_log_prob(x, mu, log_std, scale, mask=None):
    """Log prob of x in (-scale, scale) under a tanh-squashed Normal."""
    x32 = jnp.asarray(x, dtype=PARAM_DTYPE)
    scale_arr = jnp.asarray(scale, dtype=PARAM_DTYPE)
    safe_scale = jnp.maximum(scale_arr, jnp.asarray(1e-12, dtype=PARAM_DTYPE))
    eps = jnp.asarray(1e-6, dtype=PARAM_DTYPE)
    normalized = jnp.clip(x32 / safe_scale, -1.0 + eps, 1.0 - eps)
    y = jnp.arctanh(normalized)
    log_scale = jnp.log(safe_scale)
    log_jac = log_scale + jnp.log(jnp.clip(1.0 - jnp.square(normalized), 1e-30, 1.0))
    if mask is None:
        return _normal_logp_sum(y, mu, log_std) - jnp.sum(log_jac, axis=-1)
    normal_terms = (
        -0.5
        * (
            jnp.square(
                (y - jnp.asarray(mu, dtype=PARAM_DTYPE))
                / jnp.exp(jnp.asarray(log_std, dtype=PARAM_DTYPE))
            )
            + 2.0 * jnp.asarray(log_std, dtype=PARAM_DTYPE)
            + jnp.log(2.0 * jnp.pi)
        )
    )
    return _sum_masked_last(normal_terms - log_jac, mask)

def _dirichlet_alpha(raw, min_alpha: float = 1e-3):
    raw32 = jnp.asarray(raw, dtype=PARAM_DTYPE)
    return jax.nn.softplus(raw32) + jnp.asarray(min_alpha, dtype=PARAM_DTYPE)

def _dirichlet_sample(alpha, key):
    alpha = jnp.asarray(alpha, dtype=PARAM_DTYPE)
    gamma = jax.random.gamma(key, alpha)
    gamma = jnp.clip(gamma, 1e-12, jnp.inf)
    norm = jnp.sum(gamma, axis=-1, keepdims=True)
    return gamma / norm

def _dirichlet_log_prob(p, alpha):
    alpha32 = jnp.asarray(alpha, dtype=PARAM_DTYPE)
    p32 = jnp.clip(jnp.asarray(p, dtype=PARAM_DTYPE), 1e-12, 1.0)
    sum_alpha = jnp.sum(alpha32, axis=-1)
    log_norm = gammaln(sum_alpha) - jnp.sum(gammaln(alpha32), axis=-1)
    logp = log_norm + jnp.sum((alpha32 - 1.0) * jnp.log(p32), axis=-1)
    return logp

def _dirichlet_entropy(alpha):
    alpha32 = jnp.asarray(alpha, dtype=PARAM_DTYPE)
    k = jnp.asarray(alpha32.shape[-1], dtype=PARAM_DTYPE)
    sum_alpha = jnp.sum(alpha32, axis=-1)
    log_norm = jnp.sum(gammaln(alpha32), axis=-1) - gammaln(sum_alpha)
    term = (sum_alpha - k) * digamma(sum_alpha) - jnp.sum((alpha32 - 1.0) * digamma(alpha32), axis=-1)
    return log_norm + term

# ---------- small utilities to mirror pack_actions order ----------
def _slice_map_from_dims(dims):
    """Build contiguous slices for each component in the flat action vector (pack_actions order)."""
    s_map, idx = {}, 0
    for name, size in dims.items():
        if size <= 0: 
            continue
        s_map[name] = slice(idx, idx + size)
        idx += size
    return s_map

def _canonical_action_slices(dims, move_dim: int, move_key: str = "vel"):
    """Build slices using the canonical pack_actions order."""
    s_map, idx = {}, 0
    for name in RATE_ORDER:
        size = int(dims.get(name, 0))
        if size <= 0:
            continue
        s_map[name] = slice(idx, idx + size)
        idx += size
    for name in ("p_birth", "p_differentiate", "p_die"):
        size = int(dims.get(name, 0))
        if size <= 0:
            continue
        s_map[name] = slice(idx, idx + size)
        idx += size
    if move_dim > 0:
        s_map[move_key] = slice(idx, idx + move_dim)
    return s_map

def _rate_names_in_order(dims):
    ordered = [
        k for k in RATE_ORDER
        if k not in ("field_endocytosis", "tf_dt", "tf_sigma") and dims.get(k, 0) > 0
    ]
    extras = [
        k for k, dim in dims.items()
        if dim > 0 and k not in ordered and k not in ("vel", "p_birth", "p_differentiate", "p_die", "field_endocytosis", "tf_dt", "tf_sigma")
    ]
    return tuple(ordered + extras)


_LIFECYCLE_PROBABILITY_CAP = 1.0
# Backwards-compatible alias retained for analysis/tests that still import the old name.
_LIFECYCLE_HAZARD_CAP = _LIFECYCLE_PROBABILITY_CAP

# --------------------------------------------------------------------------------------
class BioPolicy(nn.Module):
    """Stochastic biological policy with fast, vectorized log_prob."""
    dims: Dict[str, int]
    tf_dim: int
    rec_dim: int
    move_dim: int
    spatial_dim: int = 1  # number of spatial directional components per receptor activation (world dim)
    activation_mode: Literal["mlp", "sigmoid", "hill"] = "mlp"
    pop_feat_dim: int = 0  # new global population feature vector length (shared across all agents)
    rate_cap: float = 10.0
    production_cap: float | None = None
    decay_cap: float | None = None
    secreted_release_cap: float | None = None
    endocytosis_cap: float | None = None
    n1_hidden: Sequence[int]=(256,256)
    n2_hidden: Sequence[int]=(128,128)
    n3_hidden: Sequence[int]=(256,256)
    n4_hidden: Sequence[int]=(128,128)
    n5_hidden: Sequence[int]=(16,16)
    value_hidden: Sequence[int]=(128,128)
    vmax: float = 10.0
    birth_renewal_steps: float = 1.0
    differentiate_child_types: Tuple[str, ...] = ()

    # --------- precompute static packing/meta once ---------
    def setup(self):
        self._slices = _slice_map_from_dims(self.dims)
        self._rate_names = _rate_names_in_order(self.dims)
        self._rate_sizes = tuple(self.dims[n] for n in self._rate_names)
        self._rate_total = int(sum(self._rate_sizes))
        self._endo_dim = int(self.dims.get("field_endocytosis", 0))
        self._has_birth = self.dims.get("p_birth", 0) > 0
        self._has_die   = self.dims.get("p_die", 0) > 0
        self._bd_total  = int(self._has_birth) + int(self._has_die)
        self._differentiate_dim = int(self.dims.get("p_differentiate", 0))
        self._has_differentiate = self._differentiate_dim > 0
        self._production_cap = float(self.production_cap if self.production_cap is not None else self.rate_cap)
        self._decay_cap = float(self.decay_cap if self.decay_cap is not None else self.rate_cap)
        self._secreted_release_cap = float(
            self.secreted_release_cap if self.secreted_release_cap is not None else self.rate_cap
        )
        self._endocytosis_cap = float(self.endocytosis_cap if self.endocytosis_cap is not None else self.rate_cap)
        self._rate_cap_vector = (
            jnp.asarray(
                ordered_rate_cap_vector(
                    self.dims,
                    production_cap=self._production_cap,
                    decay_cap=self._decay_cap,
                    secreted_release_cap=self._secreted_release_cap,
                    default_cap=float(self.rate_cap),
                ),
                dtype=PARAM_DTYPE,
            )
            if self._rate_total > 0
            else None
        )
        if self.differentiate_child_types and len(self.differentiate_child_types) != self._differentiate_dim:
            raise ValueError(
                f"BioPolicy differentiate_child_types length {len(self.differentiate_child_types)} "
                f"does not match p_differentiate dim {self._differentiate_dim}."
            )

        # feature towers (reused across methods)
        self.n2 = N2_Env_to_Rec(
            self.rec_dim,
            spatial_dim=self.spatial_dim,
            hidden=self.n2_hidden,
            activation_mode=self.activation_mode,
            name="n2",
        )
        self.n3 = N3_RecTF_to_TF(self.tf_dim, hidden=self.n3_hidden, name="n3")
        self.n1 = N1_TF_to_Rates(
            self.dims,
            hidden=self.n1_hidden,
            rate_cap=self.rate_cap,
            rate_names=self._rate_names,
            birth_renewal_steps=float(self.birth_renewal_steps),
            name="n1",
        )
        if self._endo_dim > 0:
            self.n5 = N5_TFandRec_to_Endocytosis(self._endo_dim, hidden=self.n5_hidden, name="n5")
        self.value_fn = ValueFn(hidden=self.value_hidden, name="value_fn")
        if self.move_dim > 0:
            self.move_mu = N4_Spatial_to_Move(
                self.move_dim,
                hidden=self.n4_hidden,
                vmax=self.vmax,
                output_mode="raw",
                name="move_mu",
            )
            self.move_logstd = nn.Dense(
                self.move_dim,
                name="move_logstd",
                dtype=POLICY_DTYPE,
                param_dtype=PARAM_DTYPE,
            )

    # ----- shared feature pipeline -----
    def _features(self, obs_vec, tf, rec_conc):
        obs_vec = obs_vec.astype(POLICY_DTYPE)
        tf = tf.astype(POLICY_DTYPE)
        rec_conc = rec_conc.astype(POLICY_DTYPE)
        rec_act = self.n2(obs_vec, rec_conc)
        tf_next = self.n3(tf, rec_act)
        return rec_act.astype(POLICY_DTYPE), tf_next.astype(POLICY_DTYPE)

    # ----- consolidated params for all heads -----
    def _head_params(self, tf, rec_act):
        tf = tf.astype(POLICY_DTYPE)
        rec_act = rec_act.astype(POLICY_DTYPE)
        if self._rate_total > 0 or self._bd_total > 0 or self._has_differentiate:
            mu_rates, ls_rates, bd_logits, diff_logits = self.n1(tf)
        else:
            mu_rates = ls_rates = bd_logits = diff_logits = None

        if self._rate_total == 0:
            mu_rates = None
            ls_rates = None

        if self._endo_dim > 0:
            mu_endo, raw_ls_endo = self.n5(tf, rec_act)
            ls_endo = jnp.tanh(raw_ls_endo) - 1.0
        else:
            mu_endo = ls_endo = None

        if self.move_dim > 0:
            # flatten rec_act for logstd head if directional
            if rec_act.ndim == 3:
                B,R,D = rec_act.shape
                rec_flat = rec_act.reshape(B, R*D)
            else:
                rec_flat = rec_act
            mu_move = self.move_mu(rec_act)  # N4 module flattens internally if needed
            ls_move = jnp.tanh(self.move_logstd(rec_flat)) - 1.0
        else:
            mu_move = ls_move = None

        return mu_rates, ls_rates, mu_endo, ls_endo, bd_logits, diff_logits, mu_move, ls_move

    def _population_features(self, population_vec, batch_size):
        if population_vec is None:
            return None
        if population_vec.ndim == 1:
            return jnp.broadcast_to(population_vec[None, :], (batch_size, population_vec.shape[0])).astype(POLICY_DTYPE)
        if population_vec.ndim == 2:
            if population_vec.shape[0] == batch_size:
                return population_vec.astype(POLICY_DTYPE)
            if population_vec.shape[1] == batch_size:
                return population_vec.T.astype(POLICY_DTYPE)
            return jnp.broadcast_to(population_vec[0:1, :], (batch_size, population_vec.shape[-1])).astype(POLICY_DTYPE)
        flat = jnp.reshape(population_vec, (-1,))
        return jnp.broadcast_to(flat[None, :], (batch_size, flat.shape[0])).astype(POLICY_DTYPE)

    def _value_input(self, obs_vec, tf, population_vec):
        base = obs_vec.astype(POLICY_DTYPE)
        pop = self._population_features(population_vec, obs_vec.shape[0])
        if pop is not None and self.pop_feat_dim > 0 and pop.shape[-1] != self.pop_feat_dim:
            raise ValueError(
                f"Population feature length {pop.shape[-1]} does not match expected {self.pop_feat_dim}."
            )
        if pop is None or pop.shape[-1] == 0:
            return base
        if base.shape[-1] == 0:
            return pop
        return jnp.concatenate([base, pop], axis=-1).astype(POLICY_DTYPE)

    # ----------------------------------------------------------------------------------
    # Forward (sampling) — now uses consolidated heads (params shared with log_prob)
    def _sample_actor_outputs(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
    ):
        obs_vec = obs_vec.astype(POLICY_DTYPE)
        tf = tf.astype(POLICY_DTYPE)
        rec_conc = rec_conc.astype(POLICY_DTYPE)
        key_rates, key_move, key_bd, key_endo, key_diff, key_tf_dt, key_tf_sigma = jax.random.split(rng, 7)
        rec_act, tf_next = self._features(obs_vec, tf, rec_conc)
        mu_rates, ls_rates, mu_endo, ls_endo, bd_logits, diff_logits, mu_move, ls_move = self._head_params(tf, rec_act)

        components = {}
        logps = []
        entropies = []

        # Rates (LogNormal) — sample all at once, then split for packing
        if self._rate_total > 0:
            # sample underlying normal for all rate dims together
            std = jnp.exp(ls_rates)
            eps = jax.random.normal(key_rates, mu_rates.shape, dtype=POLICY_DTYPE)
            y = mu_rates + eps * std
            x = jnp.exp(y)
            if self._rate_cap_vector is not None:
                x = jnp.clip(x, 0.0, self._rate_cap_vector)
            logp_rates = _lognormal_logp_sum(x, mu_rates, ls_rates, cap=self._rate_cap_vector)
            # entropy (per-dim; sum over dims)
            ent_rates = _lognormal_exploration_entropy(ls_rates, self._rate_total)

            # split into named components for packing
            offs = jnp.cumsum(jnp.array((0,) + self._rate_sizes[:-1]))  # python tuple -> jnp for slicing
            # use python slicing for clarity
            i0 = 0
            for name, size in zip(self._rate_names, self._rate_sizes):
                components[name] = x[..., i0:i0+size]
                i0 += size
            logps.append(logp_rates)
            entropies.append(ent_rates)

        if self._endo_dim > 0:
            std_endo = jnp.exp(ls_endo)
            eps_endo = jax.random.normal(key_endo, mu_endo.shape, dtype=POLICY_DTYPE)
            y_endo = mu_endo + eps_endo * std_endo
            x_endo = jnp.exp(y_endo)
            x_endo = jnp.clip(x_endo, 0.0, self._endocytosis_cap)
            logp_endo = _lognormal_logp_sum(x_endo, mu_endo, ls_endo, cap=self._endocytosis_cap)
            ent_endo = _lognormal_exploration_entropy(ls_endo, self._endo_dim)
            components["field_endocytosis"] = x_endo
            logps.append(logp_endo)
            entropies.append(ent_endo)

        # Lifecycle Bernoulli probabilities
        if self._bd_total > 0:
            key_birth, key_die = jax.random.split(key_bd)
            if self._has_birth:
                birth_logits = bd_logits[..., :1]
                p_birth = jax.nn.sigmoid(jnp.asarray(birth_logits, dtype=PARAM_DTYPE))
                if deterministic_birth_death:
                    b = (p_birth >= 0.5).astype(POLICY_DTYPE)
                else:
                    b = jax.random.bernoulli(key_birth, p=p_birth).astype(POLICY_DTYPE)
                components["p_birth"] = b
                logps.append(_bernoulli_logp_sum(b, birth_logits))
                entropies.append(_bernoulli_entropy_from_logits(birth_logits))
            if self._has_die:
                die_logits = bd_logits[..., -1:]
                p_die = jax.nn.sigmoid(jnp.asarray(die_logits, dtype=PARAM_DTYPE))
                if deterministic_birth_death:
                    d = (p_die >= 0.5).astype(POLICY_DTYPE)
                else:
                    d = jax.random.bernoulli(key_die, p=p_die).astype(POLICY_DTYPE)
                components["p_die"] = d
                logps.append(_bernoulli_logp_sum(d, die_logits))
                entropies.append(_bernoulli_entropy_from_logits(die_logits))

        # Differentiation probabilities (Dirichlet)
        if self._has_differentiate:
            alpha = _dirichlet_alpha(diff_logits)
            probs = _dirichlet_sample(alpha, key_diff)
            components["p_differentiate"] = probs
            logps.append(_dirichlet_log_prob(probs, alpha))
            entropies.append(_dirichlet_entropy(alpha))

        # Movement (bounded tanh-normal)
        if self.move_dim > 0:
            x_m, logp_move, ent_move = _sample_tanh_normal(mu_move, ls_move, key_move, self.vmax)
            components["vel"] = x_m
            logps.append(logp_move)
            entropies.append(ent_move)

        act = pack_actions(components, self.dims)
        total_logp = jnp.sum(jnp.stack(logps, axis=-1), axis=-1) if logps else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)
        entropy = jnp.sum(jnp.stack(entropies, axis=-1), axis=-1) if entropies else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)

        return act, {
            "logp": total_logp.astype(jnp.float32),
            "entropy": entropy.astype(jnp.float32),
            "tf_next": tf_next,
            "rec_act": rec_act,
        }

    @nn.compact
    def actor_sample(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
    ):
        """Sample only actor outputs without evaluating ``value_fn``."""
        return self._sample_actor_outputs(
            obs_vec,
            tf,
            rec_conc,
            population_vec=population_vec,
            policy_mutation=policy_mutation,
            rng=rng,
            deterministic_birth_death=deterministic_birth_death,
        )

    @nn.compact  # compact is fine; we do not assign new submodules here
    def __call__(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
    ):
        act, outputs = self._sample_actor_outputs(
            obs_vec,
            tf,
            rec_conc,
            population_vec=population_vec,
            policy_mutation=policy_mutation,
            rng=rng,
            deterministic_birth_death=deterministic_birth_death,
        )
        v_in = self._value_input(obs_vec, tf, population_vec)
        v = self.value_fn(v_in).astype(jnp.float32)
        return act, v, outputs

    # ----------------------------------------------------------------------------------
    # FAST deterministic log-prob for arbitrary actions (no sampling, no loops)
    @nn.compact
    def log_prob(self, obs_vec, tf, rec_conc, actions, population_vec=None, policy_mutation: PolicyMutationState | None = None):
        rec_act, tf_next = self._features(obs_vec, tf, rec_conc)
        mu_rates, ls_rates, mu_endo, ls_endo, bd_logits, diff_logits, mu_move, ls_move = self._head_params(tf, rec_act)

        parts = []

        # Unpack using the same order the env/packer use
        comps = unpack_actions(actions, self.dims, self.move_dim, move_key="vel")  # returns dict

        # Rates (concatenate in RATE_ORDER)
        if self._rate_total > 0:
            rate_keys = [k for k in RATE_ORDER if self.dims.get(k, 0) > 0 and k != "field_endocytosis"]
            if rate_keys:
                x_rates = jnp.concatenate([comps[k] for k in rate_keys], axis=-1)
                parts.append(_lognormal_logp_sum(x_rates, mu_rates, ls_rates, cap=self._rate_cap_vector))
        if self._endo_dim > 0:
            parts.append(_lognormal_logp_sum(comps["field_endocytosis"], mu_endo, ls_endo, cap=self._endocytosis_cap))

        # Lifecycle Bernoulli probabilities
        if self._has_birth:
            parts.append(_bernoulli_logp_sum(comps["p_birth"], bd_logits[..., :1]))
        if self._has_die:
            parts.append(_bernoulli_logp_sum(comps["p_die"], bd_logits[..., -1:]))

        # Differentiation probabilities (Dirichlet)
        if self._has_differentiate:
            alpha = _dirichlet_alpha(diff_logits)
            parts.append(_dirichlet_log_prob(comps["p_differentiate"], alpha))

        # Movement
        if self.move_dim > 0:
            parts.append(_tanh_normal_log_prob(comps["vel"], mu_move, ls_move, self.vmax))

        if parts:
            return jnp.sum(jnp.stack(parts, axis=-1), axis=-1).astype(jnp.float32)
        return jnp.zeros((actions.shape[0],), dtype=jnp.float32)

    def actor_entropy_and_log_prob(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        actions,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
    ):
        rec_act, tf_next = self._features(obs_vec, tf, rec_conc)
        key_rates, _key_bd, key_endo, key_move = jax.random.split(rng, 4)
        mu_rates, ls_rates, mu_endo, ls_endo, bd_logits, diff_logits, mu_move, ls_move = self._head_params(tf, rec_act)
        # entropy terms (same as in __call__), no sampling
        ent_terms = []
        if self._rate_total > 0:
            ent_terms.append(_lognormal_exploration_entropy(ls_rates, self._rate_total))
        if self._endo_dim > 0:
            ent_terms.append(_lognormal_exploration_entropy(ls_endo, self._endo_dim))
        if self._bd_total > 0:
            ent_terms.append(_bernoulli_entropy_from_logits(bd_logits))
        if self._has_differentiate:
            alpha = _dirichlet_alpha(diff_logits)
            ent_terms.append(_dirichlet_entropy(alpha))
        if self.move_dim > 0:
            ent_terms.append(_sample_tanh_normal(mu_move, ls_move, key_move, self.vmax)[2])
        entropy = jnp.sum(jnp.stack(ent_terms, axis=-1), axis=-1) if ent_terms else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)

        # logp for provided actions (reuse log_prob implementation)
        logp = self.log_prob(obs_vec, tf, rec_conc, actions)  # allowed: same Module, shared params
        return logp.astype(jnp.float32), entropy.astype(jnp.float32)

    def value_entropy_and_log_prob(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        actions,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
    ):
        logp, entropy = self.actor_entropy_and_log_prob(
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            actions,
            policy_mutation=policy_mutation,
            rng=rng,
        )
        v_in = self._value_input(obs_vec, tf, population_vec)
        v = self.value_fn(v_in).astype(jnp.float32)
        return v, logp, entropy

class GenericPolicy(nn.Module):
    """Actor-critic with explicit compute and dot precision."""

    dims: Dict[str, int]
    tf_dim: int
    rec_dim: int
    move_dim: int
    spatial_dim: int = 1
    activation_mode: Literal["mlp", "sigmoid", "hill"] = "mlp"
    receptor_gate: bool = False
    rate_cap: float = 10.0
    production_cap: float | None = None
    decay_cap: float | None = None
    secreted_release_cap: float | None = None
    endocytosis_cap: float | None = None
    rec_activation_hidden: Sequence[int] = (32, 32)
    policy_hidden: Sequence[int] = (256, 256)
    value_hidden: Sequence[int] = (128, 128)
    # MAPPO owns this optional architecture setting.  ``None`` deliberately
    # leaves the historical GenericPolicy parameter tree unchanged.
    global_value_hidden: Sequence[int] | None = None
    vmax: float = 10.0
    tf_update_alpha: float = 0.0
    birth_renewal_steps: float = 1.0
    differentiate_child_types: Tuple[str, ...] = ()
    compute_dtype: Literal["fp32", "bf16", "fp16"] = "fp32"
    dot_precision: Literal["default", "high", "highest"] = "highest"

    # Bounded physical velocity in a frame defined by local directional cues.
    steering_layout: Any = None

    # Initial distribution for biochemical action heads. Endocytosis has its own mean.
    rate_mu_bias_init: float = -6.5
    rate_logstd_init: float = 1.5

    def setup(self):
        self._compute_dtype = resolve_generic_compute_dtype(self.compute_dtype)
        self._dot_precision = resolve_generic_dot_precision(self.dot_precision)
        self._action_slices = _canonical_action_slices(self.dims, self.move_dim, move_key="vel")
        self._action_dim = int(sum(self.dims.values()))
        self._rate_names = _rate_names_in_order(self.dims)
        self._rate_sizes = tuple(self.dims[name] for name in self._rate_names)
        self._rate_total = int(sum(self._rate_sizes))
        self._rate_slice = slice(0, self._rate_total) if self._rate_total > 0 else None
        self._endo_dim = int(self.dims.get("field_endocytosis", 0))
        self._has_birth = self.dims.get("p_birth", 0) > 0
        self._has_die = self.dims.get("p_die", 0) > 0
        self._bd_total = int(self._has_birth) + int(self._has_die)
        self._differentiate_dim = int(self.dims.get("p_differentiate", 0))
        self._has_differentiate = self._differentiate_dim > 0
        self._tf_dt_dim = int(self.dims.get("tf_dt", 0))
        self._tf_sigma_dim = int(self.dims.get("tf_sigma", 0))
        self._production_cap = float(self.production_cap if self.production_cap is not None else self.rate_cap)
        self._decay_cap = float(self.decay_cap if self.decay_cap is not None else self.rate_cap)
        self._secreted_release_cap = float(
            self.secreted_release_cap if self.secreted_release_cap is not None else self.rate_cap
        )
        self._endocytosis_cap = float(self.endocytosis_cap if self.endocytosis_cap is not None else self.rate_cap)
        self._rate_cap_vector = (
            jnp.asarray(
                ordered_rate_cap_vector(
                    self.dims,
                    production_cap=self._production_cap,
                    decay_cap=self._decay_cap,
                    secreted_release_cap=self._secreted_release_cap,
                    default_cap=float(self.rate_cap),
                ),
                dtype=PARAM_DTYPE,
            )
            if self._rate_total > 0
            else None
        )
        if self.differentiate_child_types and len(self.differentiate_child_types) != self._differentiate_dim:
            raise ValueError(
                f"GenericPolicy differentiate_child_types length {len(self.differentiate_child_types)} "
                f"does not match p_differentiate dim {self._differentiate_dim}."
            )
        if self._tf_dt_dim > 0 and self._tf_dt_dim != self.tf_dim:
            raise ValueError(
                f"GenericPolicy tf_dt dim {self._tf_dt_dim} does not match tf_dim {self.tf_dim}."
            )
        if self._tf_sigma_dim not in (0, 1):
            raise ValueError(f"GenericPolicy tf_sigma dim must be 0 or 1, got {self._tf_sigma_dim}.")

        if (self._rate_total > 0 or self._endo_dim > 0) and self.rate_cap is None:
            raise ValueError("GenericPolicy requires a finite rate_cap for LogisticNormal heads.")

        self.rec_activation_net = N2_Env_to_Rec(
            self.rec_dim,
            spatial_dim=self.spatial_dim,
            hidden=self.rec_activation_hidden,
            activation_mode=self.activation_mode,
            compute_dtype=self._compute_dtype,
            dot_precision=self._dot_precision,
            name="n2",
        )
        self.actor_net = MLP(
            self.policy_hidden,
            compute_dtype=self._compute_dtype,
            dot_precision=self._dot_precision,
        )

        if self._rate_total > 0:
            self.rates_mu = nn.Dense(
                self._rate_total,
                kernel_init=ortho(0.01),
                bias_init=nn.initializers.constant(self.rate_mu_bias_init),
                name="rates_mu",
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
            self.rates_logstd = self.param(
                "rates_logstd",
                lambda key: jnp.full((self._rate_total,), self.rate_logstd_init, dtype=PARAM_DTYPE),
            )
        else:
            self.rates_mu = None
            self.rates_logstd = None

        if self._endo_dim > 0:
            endo_mu_bias_init = -6.5
            self.endo_mu = nn.Dense(
                self._endo_dim,
                kernel_init=ortho(0.01),
                bias_init=nn.initializers.constant(endo_mu_bias_init),
                name="endo_mu",
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
            self.endo_logstd = self.param(
                "endo_logstd",
                lambda key: jnp.full((self._endo_dim,), self.rate_logstd_init, dtype=PARAM_DTYPE),
            )
        else:
            self.endo_mu = None
            self.endo_logstd = None

        if self._bd_total > 0:
            self.bd_head = nn.Dense(
                self._bd_total,
                name="bd_logits",
                bias_init=lambda key, shape, dtype=PARAM_DTYPE: lifecycle_init_biases(
                    has_birth=self._has_birth,
                    has_die=self._has_die,
                    birth_renewal_steps=self.birth_renewal_steps,
                    dtype=dtype,
                ),
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
        else:
            self.bd_head = None

        if self._has_differentiate:
            def diff_bias_init(key, shape, dtype=PARAM_DTYPE):
                return jnp.full(shape, jnp.array(0.5413249, dtype), dtype=dtype)
            self.differentiate_head = nn.Dense(
                self._differentiate_dim,
                name="differentiate_logits",
                bias_init=diff_bias_init,
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
        else:
            self.differentiate_head = None

        if self.move_dim > 0:
            width = len(self.steering_layout.vectors) if self.steering_layout else self.move_dim
            self.move_mu = nn.Dense(
                width,
                name="move_mu",
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
            self.move_logstd = self.param(
                "move_logstd",
                lambda key: jnp.full((width,), -1.0, dtype=PARAM_DTYPE),
            )
        else:
            self.move_mu = None
            self.move_logstd = None

        if self._tf_dt_dim > 0:
            self.tf_dt_mu = nn.Dense(
                self._tf_dt_dim,
                kernel_init=ortho(0.01),
                name="tf_dt_mu",
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
            self.tf_dt_logstd = self.param(
                "tf_dt_logstd",
                lambda key: jnp.full((self._tf_dt_dim,), -1.0, dtype=PARAM_DTYPE),
            )
        else:
            self.tf_dt_mu = None
            self.tf_dt_logstd = None

        if self._tf_sigma_dim > 0:
            self.tf_sigma_mu = nn.Dense(
                self._tf_sigma_dim,
                kernel_init=ortho(0.01),
                bias_init=nn.initializers.constant(-2.0),
                name="tf_sigma_mu",
                dtype=self._compute_dtype,
                param_dtype=PARAM_DTYPE,
                precision=self._dot_precision,
            )
            self.tf_sigma_logstd = self.param(
                "tf_sigma_logstd",
                lambda key: jnp.full((self._tf_sigma_dim,), -1.0, dtype=PARAM_DTYPE),
            )
        else:
            self.tf_sigma_mu = None
            self.tf_sigma_logstd = None

        self.value_fn = ValueFn(
            hidden=self.value_hidden,
            compute_dtype=self._compute_dtype,
            dot_precision=self._dot_precision,
            name="value_fn",
        )
        if self.global_value_hidden is None:
            self.global_value_fn = None
        else:
            self.global_value_fn = ValueFn(
                hidden=self.global_value_hidden,
                compute_dtype=self._compute_dtype,
                dot_precision=self._dot_precision,
                name="global_value_fn",
            )

    def _policy_input(self, features, tf):
        batch_size = features.shape[0]
        features = features.astype(self._compute_dtype)
        tf = tf.astype(self._compute_dtype)
        if features.ndim > 2:
            base = features.reshape(batch_size, -1)
        else:
            base = features

        feats = []
        if base.shape[-1] > 0:
            feats.append(base)
        if tf.shape[-1] > 0:
            feats.append(tf)
        if not feats:
            return jnp.zeros((batch_size, 0), dtype=self._compute_dtype)
        return jnp.concatenate(feats, axis=-1).astype(self._compute_dtype)

    def _population_features(self, population_vec, batch_size):
        if population_vec is None:
            return None
        if population_vec.ndim == 1:
            return jnp.broadcast_to(
                population_vec[None, :],
                (batch_size, population_vec.shape[0]),
            ).astype(self._compute_dtype)
        if population_vec.ndim == 2:
            if population_vec.shape[0] == batch_size:
                return population_vec.astype(self._compute_dtype)
            if population_vec.shape[1] == batch_size:
                return population_vec.T.astype(self._compute_dtype)
            return jnp.broadcast_to(
                population_vec[0:1, :],
                (batch_size, population_vec.shape[-1]),
            ).astype(self._compute_dtype)
        flat = jnp.reshape(population_vec, (-1,))
        return jnp.broadcast_to(
            flat[None, :],
            (batch_size, flat.shape[0]),
        ).astype(self._compute_dtype)

    def _value_input(self, obs_vec, tf, population_vec, policy_mutation: PolicyMutationState | None = None):
        base = jnp.concatenate(
            [
                obs_vec.astype(self._compute_dtype),
                tf.astype(self._compute_dtype),
            ],
            axis=-1,
        )
        pop = self._population_features(population_vec, obs_vec.shape[0])
        scale_feature = self._policy_scale_feature(policy_mutation, obs_vec.shape[0])
        feats = []
        if base.shape[-1] == 0:
            base = None
        else:
            feats.append(base)
        if pop is not None and pop.shape[-1] > 0:
            feats.append(pop)
        if scale_feature is not None:
            feats.append(scale_feature)
        if not feats:
            return jnp.zeros((obs_vec.shape[0], 0), dtype=self._compute_dtype)
        return jnp.concatenate(feats, axis=-1).astype(self._compute_dtype)

    def _agent_global_value_input(
        self,
        existing_value_input,
        rec_conc,
        critic_extras=None,
        time_to_go=None,
        critic_alive=None,
    ):
        """Append compact focal state without changing legacy critic inputs."""

        if critic_extras is None and time_to_go is None:
            return existing_value_input
        if critic_extras is None or time_to_go is None:
            raise ValueError(
                "Compact per-agent value input requires both critic_extras "
                "and time_to_go."
            )
        batch_size = existing_value_input.shape[0]
        rec = jnp.asarray(rec_conc, dtype=self._compute_dtype)
        extras = jnp.asarray(critic_extras, dtype=self._compute_dtype)
        horizon_context = jnp.asarray(time_to_go, dtype=self._compute_dtype)
        if rec.ndim != 2 or rec.shape[0] != batch_size:
            raise ValueError(
                f"rec_conc must have shape [N,R] aligned to N={batch_size}; "
                f"got {rec.shape}."
            )
        if extras.ndim != 2 or extras.shape[0] != batch_size:
            raise ValueError(
                "critic_extras must have shape [N,F] aligned to the existing "
                f"value input; got {extras.shape}."
            )
        if horizon_context.ndim == 1:
            horizon_context = horizon_context[:, None]
        if horizon_context.shape != (batch_size, 1):
            raise ValueError(
                f"time_to_go must have shape [N] or [N,1]; got "
                f"{horizon_context.shape}."
            )
        compact_alive = self._agent_global_alive_mask(
            critic_alive,
            time_to_go=horizon_context,
            batch_size=batch_size,
        )
        compact_alive_column = compact_alive[:, None]
        rec = jnp.where(compact_alive_column, rec, jnp.zeros_like(rec))
        extras = jnp.where(
            compact_alive_column,
            extras,
            jnp.zeros_like(extras),
        )
        horizon_context = jnp.where(
            compact_alive_column,
            horizon_context,
            jnp.zeros_like(horizon_context),
        )
        return jnp.concatenate(
            (existing_value_input, rec, extras, horizon_context),
            axis=-1,
        ).astype(self._compute_dtype)

    def _individual_value(
        self,
        existing_value_input,
        rec_conc,
        *,
        compact: bool = False,
        critic_extras=None,
        time_to_go=None,
        critic_alive=None,
    ):
        """Evaluate the individual head on its selected information profile."""

        value_input = existing_value_input
        if compact:
            value_input = self._agent_global_value_input(
                existing_value_input,
                rec_conc,
                critic_extras=critic_extras,
                time_to_go=time_to_go,
                critic_alive=critic_alive,
            )
        value = self.value_fn(value_input).astype(PARAM_DTYPE)
        if not compact:
            return value
        active = self._agent_global_alive_mask(
            critic_alive,
            time_to_go=time_to_go,
            batch_size=value.shape[0],
        )
        return jnp.where(active, value, jnp.zeros_like(value))

    @staticmethod
    def _resolved_global_critic_compact(
        global_critic_compact,
        *,
        critic_extras,
        time_to_go,
        critic_alive,
    ) -> bool:
        """Retain the original direct-call convention for compact global input."""

        if global_critic_compact is not None:
            return bool(global_critic_compact)
        return (
            critic_extras is not None
            or time_to_go is not None
        )

    def _agent_global_alive_mask(
        self,
        critic_alive,
        *,
        time_to_go,
        batch_size,
    ):
        """Resolve compact liveness without conflating it with horizon context.

        Direct callers from the original compact-state API may omit
        ``critic_alive``; retain their historical nonzero-time fallback. MAPPO
        production paths pass an explicit mask, including the zero-time
        life-GAE bootstrap state.
        """

        if critic_alive is None:
            if time_to_go is None:
                return None
            alive = jnp.asarray(time_to_go) != 0
        else:
            alive = jnp.asarray(critic_alive, dtype=jnp.bool_)
        if alive.ndim == 2 and alive.shape[-1] == 1:
            alive = alive[:, 0]
        elif alive.ndim != 1:
            raise ValueError(
                "critic_alive must have shape [N] or [N,1]; "
                f"got {alive.shape}."
            )
        if alive.shape[0] != batch_size:
            raise ValueError(
                f"critic_alive must align to N={batch_size}; got {alive.shape}."
            )
        return alive

    def _agent_global_value(
        self,
        value_input,
        time_to_go=None,
        critic_alive=None,
    ):
        """Evaluate and defensively zero compact dead rows at the head boundary."""

        value = self.global_value_fn(value_input).astype(PARAM_DTYPE)
        active = self._agent_global_alive_mask(
            critic_alive,
            time_to_go=time_to_go,
            batch_size=value.shape[0],
        )
        if active is None:
            return value
        return jnp.where(active, value, jnp.zeros_like(value))

    def _policy_scale_feature(self, policy_mutation: PolicyMutationState | None, batch_size):
        if policy_mutation is None:
            return None
        scale = jnp.asarray(policy_mutation.scale, dtype=self._compute_dtype)
        if scale.ndim == 0:
            scale = jnp.broadcast_to(scale[None], (batch_size,))
        elif scale.ndim == 2 and scale.shape[-1] == 1:
            scale = scale[:, 0]
        elif scale.ndim > 1:
            scale = scale.reshape((batch_size, -1))[:, 0]
        active = jnp.asarray(policy_mutation.active, dtype=jnp.bool_)
        if active.ndim == 0:
            active = jnp.broadcast_to(active[None], (batch_size,))
        elif active.ndim > 1:
            active = active.reshape((batch_size, -1))[:, 0]
        scale = jnp.where(active, scale, jnp.zeros_like(scale))
        return scale[:, None].astype(self._compute_dtype)

    def _policy_mutation_deltas(self, policy_mutation: PolicyMutationState | None, latent_width: int):
        return policy_mutation_deltas(policy_mutation, latent_width, dtype=PARAM_DTYPE)

    def _apply_policy_mutation(self, latent, policy_mutation: PolicyMutationState | None):
        if latent.ndim != 2 or latent.shape[-1] == 0 or policy_mutation is None:
            return latent
        delta_gamma, delta_beta = self._policy_mutation_deltas(policy_mutation, latent.shape[-1])
        if delta_gamma.shape[0] == 0:
            return latent
        gamma = jnp.asarray(1.0, dtype=PARAM_DTYPE) + delta_gamma
        return (
            latent.astype(PARAM_DTYPE) * gamma + delta_beta
        ).astype(self._compute_dtype)

    def _actor_latent(self, obs_vec, tf, rec_conc, policy_mutation: PolicyMutationState | None = None):
        obs_vec = obs_vec.astype(self._compute_dtype)
        tf = tf.astype(self._compute_dtype)
        rec_conc = rec_conc.astype(self._compute_dtype)
        receptor_activations = self.rec_activation_net(obs_vec, rec_conc)
        actor_source = receptor_activations if self.receptor_gate else obs_vec
        latent_input = self._policy_input(actor_source, tf)
        latent = self.actor_net(latent_input)
        latent = self._apply_policy_mutation(latent, policy_mutation)
        return latent, receptor_activations

    def _actor_heads(self, latent):
        latent = latent.astype(self._compute_dtype)
        mu_rates = log_std_rates = None
        if self._rate_total > 0:
            mu_rates = self.rates_mu(latent)
            log_std_rates = jnp.broadcast_to(
                jnp.asarray(self.rates_logstd, dtype=PARAM_DTYPE),
                mu_rates.shape,
            )
        mu_endo = log_std_endo = None
        if self._endo_dim > 0:
            mu_endo = self.endo_mu(latent)
            log_std_endo = jnp.broadcast_to(
                jnp.asarray(self.endo_logstd, dtype=PARAM_DTYPE),
                mu_endo.shape,
            )
        bd_logits = None
        if self._bd_total > 0:
            bd_logits = self.bd_head(latent)
        diff_logits = None
        if self._has_differentiate:
            diff_logits = self.differentiate_head(latent)
        mu_move = log_std_move = None
        if self.move_dim > 0:
            mu_move = self.move_mu(latent)
            log_std_move = jnp.broadcast_to(
                jnp.asarray(self.move_logstd, dtype=PARAM_DTYPE),
                mu_move.shape,
            )
        return mu_rates, log_std_rates, mu_endo, log_std_endo, bd_logits, diff_logits, mu_move, log_std_move

    def _sample_movement(self, obs, mu, log_std, key, mask):
        if self.steering_layout:
            from teloscope_survey_102_proliferative_rod_growth import velocity
            dist = velocity.distribution(obs, self.steering_layout, mu, log_std)
            move, logp, entropy = velocity.sample(dist, self.vmax, key)
            return move, jnp.where(jnp.all(mask), logp, 0), jnp.where(jnp.all(mask), entropy, 0)
        return _sample_tanh_normal(mu, log_std, key, self.vmax, mask=mask, output_dtype=PARAM_DTYPE)

    def _movement_log_prob(self, obs, action, mu, log_std, mask):
        if self.steering_layout:
            from teloscope_survey_102_proliferative_rod_growth import velocity
            dist = velocity.distribution(obs, self.steering_layout, mu, log_std)
            return jnp.where(jnp.all(mask), velocity.log_prob(action, dist, self.vmax), 0)
        return _tanh_normal_log_prob(action, mu, log_std, self.vmax, mask=mask)

    def _tf_actor_heads(self, latent):
        latent = latent.astype(self._compute_dtype)
        mu_tf_dt = log_std_tf_dt = None
        if self._tf_dt_dim > 0:
            mu_tf_dt = self.tf_dt_mu(latent)
            log_std_tf_dt = jnp.broadcast_to(
                jnp.asarray(self.tf_dt_logstd, dtype=PARAM_DTYPE),
                mu_tf_dt.shape,
            )
        mu_tf_sigma = log_std_tf_sigma = None
        if self._tf_sigma_dim > 0:
            mu_tf_sigma = self.tf_sigma_mu(latent)
            log_std_tf_sigma = jnp.broadcast_to(
                jnp.asarray(self.tf_sigma_logstd, dtype=PARAM_DTYPE),
                mu_tf_sigma.shape,
            )
        return mu_tf_dt, log_std_tf_dt, mu_tf_sigma, log_std_tf_sigma

    def _resolved_action_score_mask(self, action_score_mask):
        if action_score_mask is None:
            return jnp.ones((self._action_dim,), dtype=jnp.bool_)
        mask = jnp.asarray(action_score_mask, dtype=jnp.bool_)
        if mask.shape != (self._action_dim,):
            raise ValueError(
                f"GenericPolicy action_score_mask shape {mask.shape} does not "
                f"match action dim {(self._action_dim,)}."
            )
        return mask

    def _log_prob_parts_from_actions(
        self,
        actions,
        mu_rates,
        log_std_rates,
        mu_endo,
        log_std_endo,
        bd_logits,
        diff_logits,
        mu_move,
        log_std_move,
        mu_tf_dt,
        log_std_tf_dt,
        mu_tf_sigma,
        log_std_tf_sigma,
        *,
        obs_vec,
        batch_size,
        action_score_mask=None,
    ):
        score_mask = self._resolved_action_score_mask(action_score_mask)
        non_lifecycle_parts = []
        if self._rate_slice is not None:
            non_lifecycle_parts.append(
                _logistic_normal_log_prob(
                    actions[:, self._rate_slice],
                    mu_rates,
                    log_std_rates,
                    self._rate_cap_vector,
                    mask=score_mask[self._rate_slice],
                )
            )
        if self._endo_dim > 0:
            action_slice = self._action_slices["field_endocytosis"]
            non_lifecycle_parts.append(
                _logistic_normal_log_prob(
                    actions[:, action_slice],
                    mu_endo,
                    log_std_endo,
                    self._endocytosis_cap,
                    mask=score_mask[action_slice],
                )
            )
        if self._tf_dt_dim > 0:
            action_slice = self._action_slices["tf_dt"]
            non_lifecycle_parts.append(
                _tanh_normal_log_prob(
                    actions[:, action_slice],
                    mu_tf_dt,
                    log_std_tf_dt,
                    self.tf_update_alpha,
                    mask=score_mask[action_slice],
                )
            )
        if self._tf_sigma_dim > 0:
            action_slice = self._action_slices["tf_sigma"]
            non_lifecycle_parts.append(
                _logistic_normal_log_prob(
                    actions[:, action_slice],
                    mu_tf_sigma,
                    log_std_tf_sigma,
                    self.tf_update_alpha,
                    mask=score_mask[action_slice],
                )
            )
        zeros = jnp.zeros((batch_size,), dtype=PARAM_DTYPE)
        birth_logp = zeros
        if self._has_birth:
            action_slice = self._action_slices["p_birth"]
            birth_logp = _bernoulli_logp_sum(
                actions[:, action_slice],
                bd_logits[..., :1],
                mask=score_mask[action_slice],
            )
        differentiate_logp = zeros
        if self._has_differentiate:
            action_slice = self._action_slices["p_differentiate"]
            alpha = _dirichlet_alpha(diff_logits)
            differentiate_gate = jnp.all(score_mask[action_slice]).astype(PARAM_DTYPE)
            differentiate_logp = (
                _dirichlet_log_prob(actions[:, action_slice], alpha)
                * differentiate_gate
            )
        death_logp = zeros
        if self._has_die:
            offset = 1 if self._has_birth else 0
            action_slice = self._action_slices["p_die"]
            death_logp = _bernoulli_logp_sum(
                actions[:, action_slice],
                bd_logits[..., offset:offset + 1],
                mask=score_mask[action_slice],
            )
        if self.move_dim > 0:
            action_slice = self._action_slices["vel"]
            non_lifecycle_parts.append(
                self._movement_log_prob(
                    obs_vec, actions[:, action_slice], mu_move, log_std_move, score_mask[action_slice]
                )
            )
        non_lifecycle_logp = (
            jnp.sum(jnp.stack(non_lifecycle_parts, axis=-1), axis=-1)
            if non_lifecycle_parts
            else zeros
        )
        return (
            non_lifecycle_logp.astype(PARAM_DTYPE),
            birth_logp.astype(PARAM_DTYPE),
            differentiate_logp.astype(PARAM_DTYPE),
            death_logp.astype(PARAM_DTYPE),
        )

    def _log_prob_from_actions(
        self,
        *args,
        obs_vec,
        batch_size,
        action_score_mask=None,
        lifecycle_score_bits=None,
    ):
        (
            non_lifecycle_logp,
            birth_logp,
            differentiate_logp,
            death_logp,
        ) = self._log_prob_parts_from_actions(
            *args,
            obs_vec=obs_vec,
            batch_size=batch_size,
            action_score_mask=action_score_mask,
        )
        if lifecycle_score_bits is None:
            lifecycle_logp = birth_logp + differentiate_logp + death_logp
        else:
            lifecycle_logp = sum_lifecycle_scores(
                birth_logp,
                differentiate_logp,
                death_logp,
                lifecycle_score_bits,
            )
        return (
            non_lifecycle_logp
            + lifecycle_logp
        ).astype(PARAM_DTYPE)

    def _sample_actor_outputs(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
        action_score_mask=None,
    ):
        # Keep physical cue geometry in FP32, including when the MLP uses BF16.
        if not self.steering_layout:
            obs_vec = obs_vec.astype(self._compute_dtype)
        tf = tf.astype(self._compute_dtype)
        rec_conc = rec_conc.astype(self._compute_dtype)
        key_rates, key_move, key_bd, key_endo, key_diff, key_tf_dt, key_tf_sigma = jax.random.split(rng, 7)
        latent, receptor_activations = self._actor_latent(
            obs_vec,
            tf,
            rec_conc,
            policy_mutation=policy_mutation,
        )
        mu_rates, log_std_rates, mu_endo, log_std_endo, bd_logits, diff_logits, mu_move, log_std_move = self._actor_heads(latent)
        mu_tf_dt, log_std_tf_dt, mu_tf_sigma, log_std_tf_sigma = self._tf_actor_heads(latent)
        score_mask = self._resolved_action_score_mask(action_score_mask)

        components: Dict[str, jnp.ndarray] = {}
        non_lifecycle_logps = []
        non_lifecycle_entropies = []
        zeros = jnp.zeros((obs_vec.shape[0],), dtype=PARAM_DTYPE)
        birth_logp = birth_entropy = zeros
        differentiate_logp = differentiate_entropy = zeros
        death_logp = death_entropy = zeros

        if self._rate_total > 0:
            rates, logp_rates, ent_rates = _sample_logistic_normal(
                mu_rates,
                log_std_rates,
                key_rates,
                self._rate_cap_vector,
                mask=score_mask[self._rate_slice],
            )
            non_lifecycle_logps.append(logp_rates)
            non_lifecycle_entropies.append(ent_rates)
            idx = 0
            for name, size in zip(self._rate_names, self._rate_sizes):
                components[name] = rates[..., idx:idx + size]
                idx += size

        if self._endo_dim > 0:
            action_slice = self._action_slices["field_endocytosis"]
            endo, logp_endo, ent_endo = _sample_logistic_normal(
                mu_endo,
                log_std_endo,
                key_endo,
                self._endocytosis_cap,
                mask=score_mask[action_slice],
            )
            components["field_endocytosis"] = endo
            non_lifecycle_logps.append(logp_endo)
            non_lifecycle_entropies.append(ent_endo)

        if self._tf_dt_dim > 0:
            action_slice = self._action_slices["tf_dt"]
            tf_dt, logp_tf_dt, ent_tf_dt = _sample_tanh_normal(
                mu_tf_dt,
                log_std_tf_dt,
                key_tf_dt,
                self.tf_update_alpha,
                mask=score_mask[action_slice],
                output_dtype=PARAM_DTYPE,
            )
            components["tf_dt"] = tf_dt
            non_lifecycle_logps.append(logp_tf_dt)
            non_lifecycle_entropies.append(ent_tf_dt)

        if self._tf_sigma_dim > 0:
            action_slice = self._action_slices["tf_sigma"]
            tf_sigma, logp_tf_sigma, ent_tf_sigma = _sample_logistic_normal(
                mu_tf_sigma,
                log_std_tf_sigma,
                key_tf_sigma,
                self.tf_update_alpha,
                mask=score_mask[action_slice],
            )
            components["tf_sigma"] = tf_sigma
            non_lifecycle_logps.append(logp_tf_sigma)
            non_lifecycle_entropies.append(ent_tf_sigma)

        if self._bd_total > 0:
            key_birth, key_die = jax.random.split(key_bd)
            idx = 0
            if self._has_birth:
                action_slice = self._action_slices["p_birth"]
                logits_birth = bd_logits[..., idx:idx + 1]
                probs_birth = jax.nn.sigmoid(jnp.asarray(logits_birth, dtype=PARAM_DTYPE))
                if deterministic_birth_death:
                    sample_birth = (probs_birth >= 0.5).astype(PARAM_DTYPE)
                else:
                    sample_birth = jax.random.bernoulli(
                        key_birth,
                        p=probs_birth,
                    ).astype(PARAM_DTYPE)
                components["p_birth"] = sample_birth
                birth_logp = _bernoulli_logp_sum(
                    sample_birth,
                    logits_birth,
                    mask=score_mask[action_slice],
                )
                birth_entropy = _bernoulli_entropy_from_logits(
                    logits_birth,
                    mask=score_mask[action_slice],
                )
                idx += 1
            if self._has_die:
                action_slice = self._action_slices["p_die"]
                logits_die = bd_logits[..., idx:idx + 1]
                probs_die = jax.nn.sigmoid(jnp.asarray(logits_die, dtype=PARAM_DTYPE))
                if deterministic_birth_death:
                    sample_die = (probs_die >= 0.5).astype(PARAM_DTYPE)
                else:
                    sample_die = jax.random.bernoulli(
                        key_die,
                        p=probs_die,
                    ).astype(PARAM_DTYPE)
                components["p_die"] = sample_die
                death_logp = _bernoulli_logp_sum(
                    sample_die,
                    logits_die,
                    mask=score_mask[action_slice],
                )
                death_entropy = _bernoulli_entropy_from_logits(
                    logits_die,
                    mask=score_mask[action_slice],
                )

        if self._has_differentiate:
            action_slice = self._action_slices["p_differentiate"]
            alpha = _dirichlet_alpha(diff_logits)
            probs = _dirichlet_sample(alpha, key_diff)
            components["p_differentiate"] = probs
            differentiate_gate = jnp.all(score_mask[action_slice]).astype(PARAM_DTYPE)
            differentiate_logp = _dirichlet_log_prob(probs, alpha) * differentiate_gate
            differentiate_entropy = _dirichlet_entropy(alpha) * differentiate_gate

        if self.move_dim > 0:
            action_slice = self._action_slices["vel"]
            log_std_move32 = jnp.clip(log_std_move, -10.0, 6.0)
            move, logp_move, ent_move = self._sample_movement(
                obs_vec, mu_move, log_std_move32, key_move, score_mask[action_slice]
            )
            components["vel"] = move
            non_lifecycle_logps.append(logp_move)
            non_lifecycle_entropies.append(ent_move)

        non_lifecycle_logp = (
            jnp.sum(jnp.stack(non_lifecycle_logps, axis=-1), axis=-1)
            if non_lifecycle_logps
            else zeros
        )
        non_lifecycle_entropy = (
            jnp.sum(jnp.stack(non_lifecycle_entropies, axis=-1), axis=-1)
            if non_lifecycle_entropies
            else zeros
        )
        total_logp = (
            non_lifecycle_logp
            + birth_logp
            + differentiate_logp
            + death_logp
        )
        entropy = (
            non_lifecycle_entropy
            + birth_entropy
            + differentiate_entropy
            + death_entropy
        )

        act = pack_actions(components, self.dims)
        return act, {
            "logp": total_logp.astype(PARAM_DTYPE),
            "entropy": entropy.astype(PARAM_DTYPE),
            "non_lifecycle_logp": non_lifecycle_logp.astype(PARAM_DTYPE),
            "non_lifecycle_entropy": non_lifecycle_entropy.astype(PARAM_DTYPE),
            "birth_logp": birth_logp.astype(PARAM_DTYPE),
            "differentiate_logp": differentiate_logp.astype(PARAM_DTYPE),
            "death_logp": death_logp.astype(PARAM_DTYPE),
            "birth_entropy": birth_entropy.astype(PARAM_DTYPE),
            "differentiate_entropy": differentiate_entropy.astype(PARAM_DTYPE),
            "death_entropy": death_entropy.astype(PARAM_DTYPE),
            "rec_act": receptor_activations,
        }

    def actor_sample(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
        action_score_mask=None,
    ):
        """Sample only actor outputs without evaluating ``value_fn``."""
        return self._sample_actor_outputs(
            obs_vec,
            tf,
            rec_conc,
            population_vec=population_vec,
            policy_mutation=policy_mutation,
            rng=rng,
            deterministic_birth_death=deterministic_birth_death,
            action_score_mask=action_score_mask,
        )

    def __call__(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
        action_score_mask=None,
    ):
        act, outputs = self._sample_actor_outputs(
            obs_vec,
            tf,
            rec_conc,
            population_vec=population_vec,
            policy_mutation=policy_mutation,
            rng=rng,
            deterministic_birth_death=deterministic_birth_death,
            action_score_mask=action_score_mask,
        )
        v_in = self._value_input(
            obs_vec,
            tf,
            population_vec,
            policy_mutation=policy_mutation,
        )
        v = self.value_fn(v_in).astype(PARAM_DTYPE)
        return act, v, outputs

    def mappo_sample(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        deterministic_birth_death: bool = False,
        action_score_mask=None,
        critic_extras=None,
        time_to_go=None,
        critic_alive=None,
        individual_critic_compact: bool = False,
        global_critic_compact: bool | None = None,
    ):
        """Sample actions and expose the configured MAPPO value heads.

        This method keeps ``__call__`` and ordinary inference on the historical
        individual-value contract. It is selected when MAPPO configures an
        optional global head or a compact individual value input.
        """
        act, outputs = self._sample_actor_outputs(
            obs_vec,
            tf,
            rec_conc,
            population_vec=population_vec,
            policy_mutation=policy_mutation,
            rng=rng,
            deterministic_birth_death=deterministic_birth_death,
            action_score_mask=action_score_mask,
        )
        v_in = self._value_input(
            obs_vec,
            tf,
            population_vec,
            policy_mutation=policy_mutation,
        )
        value = self._individual_value(
            v_in,
            rec_conc,
            compact=individual_critic_compact,
            critic_extras=critic_extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )
        outputs = dict(outputs)
        if self.global_value_fn is not None:
            use_compact_global = self._resolved_global_critic_compact(
                global_critic_compact,
                critic_extras=critic_extras,
                time_to_go=time_to_go,
                critic_alive=critic_alive,
            )
            global_value_input = v_in
            if use_compact_global:
                global_value_input = self._agent_global_value_input(
                    v_in,
                    rec_conc,
                    critic_extras=critic_extras,
                    time_to_go=time_to_go,
                    critic_alive=critic_alive,
                )
            outputs["global_value"] = self._agent_global_value(
                global_value_input,
                time_to_go=(
                    time_to_go
                    if use_compact_global or global_critic_compact is None
                    else None
                ),
                critic_alive=(
                    critic_alive
                    if use_compact_global or global_critic_compact is None
                    else None
                ),
            )
        return act, value, outputs

    def log_prob(
        self,
        obs_vec,
        tf,
        rec_conc,
        actions,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        action_score_mask=None,
        lifecycle_score_bits=None,
    ):
        latent, _ = self._actor_latent(
            obs_vec,
            tf,
            rec_conc,
            policy_mutation=policy_mutation,
        )
        mu_rates, log_std_rates, mu_endo, log_std_endo, bd_logits, diff_logits, mu_move, log_std_move = self._actor_heads(latent)
        mu_tf_dt, log_std_tf_dt, mu_tf_sigma, log_std_tf_sigma = self._tf_actor_heads(latent)
        if log_std_move is not None:
            log_std_move = jnp.clip(log_std_move, -10.0, 6.0)
        return self._log_prob_from_actions(
            actions,
            mu_rates,
            log_std_rates,
            mu_endo,
            log_std_endo,
            bd_logits,
            diff_logits,
            mu_move,
            log_std_move,
            mu_tf_dt,
            log_std_tf_dt,
            mu_tf_sigma,
            log_std_tf_sigma,
            obs_vec=obs_vec,
            batch_size=actions.shape[0],
            action_score_mask=action_score_mask,
            lifecycle_score_bits=lifecycle_score_bits,
        )

    def actor_entropy_and_log_prob(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        actions,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        action_score_mask=None,
        lifecycle_score_bits=None,
    ):
        if rng is None:
            raise ValueError("GenericPolicy.actor_entropy_and_log_prob requires an RNG key.")
        latent, _ = self._actor_latent(
            obs_vec,
            tf,
            rec_conc,
            policy_mutation=policy_mutation,
        )
        mu_rates, log_std_rates, mu_endo, log_std_endo, bd_logits, diff_logits, mu_move, log_std_move = self._actor_heads(latent)
        mu_tf_dt, log_std_tf_dt, mu_tf_sigma, log_std_tf_sigma = self._tf_actor_heads(latent)
        if log_std_move is not None:
            log_std_move = jnp.clip(log_std_move, -10.0, 6.0)
        score_mask = self._resolved_action_score_mask(action_score_mask)
        logp = self._log_prob_from_actions(
            actions,
            mu_rates,
            log_std_rates,
            mu_endo,
            log_std_endo,
            bd_logits,
            diff_logits,
            mu_move,
            log_std_move,
            mu_tf_dt,
            log_std_tf_dt,
            mu_tf_sigma,
            log_std_tf_sigma,
            obs_vec=obs_vec,
            batch_size=actions.shape[0],
            action_score_mask=action_score_mask,
            lifecycle_score_bits=lifecycle_score_bits,
        )

        non_lifecycle_entropies = []
        key_rates, key_endo, key_tf_dt, key_tf_sigma, key_move = jax.random.split(rng, 5)
        if self._rate_total > 0:
            non_lifecycle_entropies.append(
                _logistic_normal_entropy(
                    mu_rates,
                    log_std_rates,
                    key_rates,
                    self._rate_cap_vector,
                    mask=score_mask[self._rate_slice],
                )
            )
        if self._endo_dim > 0:
            action_slice = self._action_slices["field_endocytosis"]
            non_lifecycle_entropies.append(
                _logistic_normal_entropy(
                    mu_endo,
                    log_std_endo,
                    key_endo,
                    self._endocytosis_cap,
                    mask=score_mask[action_slice],
                )
            )
        if self._tf_dt_dim > 0:
            action_slice = self._action_slices["tf_dt"]
            non_lifecycle_entropies.append(
                _sample_tanh_normal(
                    mu_tf_dt,
                    log_std_tf_dt,
                    key_tf_dt,
                    self.tf_update_alpha,
                    mask=score_mask[action_slice],
                    output_dtype=PARAM_DTYPE,
                )[2]
            )
        if self._tf_sigma_dim > 0:
            action_slice = self._action_slices["tf_sigma"]
            non_lifecycle_entropies.append(
                _logistic_normal_entropy(
                    mu_tf_sigma,
                    log_std_tf_sigma,
                    key_tf_sigma,
                    self.tf_update_alpha,
                    mask=score_mask[action_slice],
                )
            )
        zeros = jnp.zeros((obs_vec.shape[0],), dtype=PARAM_DTYPE)
        birth_entropy = zeros
        if self._has_birth:
            action_slice = self._action_slices["p_birth"]
            birth_entropy = _bernoulli_entropy_from_logits(
                bd_logits[..., :1],
                mask=score_mask[action_slice],
            )
        differentiate_entropy = zeros
        if self._has_differentiate:
            action_slice = self._action_slices["p_differentiate"]
            alpha = _dirichlet_alpha(diff_logits)
            differentiate_gate = jnp.all(score_mask[action_slice]).astype(PARAM_DTYPE)
            differentiate_entropy = _dirichlet_entropy(alpha) * differentiate_gate
        death_entropy = zeros
        if self._has_die:
            action_slice = self._action_slices["p_die"]
            offset = 1 if self._has_birth else 0
            death_entropy = _bernoulli_entropy_from_logits(
                bd_logits[..., offset:offset + 1],
                mask=score_mask[action_slice],
            )
        if self.move_dim > 0:
            action_slice = self._action_slices["vel"]
            non_lifecycle_entropies.append(
                self._sample_movement(
                    obs_vec, mu_move, log_std_move, key_move, score_mask[action_slice]
                )[2]
            )
        non_lifecycle_entropy = (
            jnp.sum(jnp.stack(non_lifecycle_entropies, axis=-1), axis=-1)
            if non_lifecycle_entropies
            else zeros
        )
        if lifecycle_score_bits is None:
            lifecycle_entropy = (
                birth_entropy + differentiate_entropy + death_entropy
            )
        else:
            lifecycle_entropy = sum_lifecycle_scores(
                birth_entropy,
                differentiate_entropy,
                death_entropy,
                lifecycle_score_bits,
            )
        entropy = (
            non_lifecycle_entropy
            + lifecycle_entropy
        ).astype(PARAM_DTYPE)

        return logp.astype(PARAM_DTYPE), entropy

    def value_entropy_and_log_prob(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        actions,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        action_score_mask=None,
        lifecycle_score_bits=None,
    ):
        logp, entropy = self.actor_entropy_and_log_prob(
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            actions,
            policy_mutation=policy_mutation,
            rng=rng,
            action_score_mask=action_score_mask,
            lifecycle_score_bits=lifecycle_score_bits,
        )
        v_in = self._value_input(
            obs_vec,
            tf,
            population_vec,
            policy_mutation=policy_mutation,
        )
        v = self.value_fn(v_in).astype(PARAM_DTYPE)
        return v, logp, entropy

    def mappo_value_entropy_and_log_prob(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec,
        actions,
        policy_mutation: PolicyMutationState | None = None,
        *,
        rng,
        action_score_mask=None,
        lifecycle_score_bits=None,
        critic_extras=None,
        time_to_go=None,
        critic_alive=None,
        individual_critic_compact: bool = False,
        global_critic_compact: bool | None = None,
    ):
        """Evaluate MAPPO's configured critics with actor diagnostics."""
        logp, entropy = self.actor_entropy_and_log_prob(
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            actions,
            policy_mutation=policy_mutation,
            rng=rng,
            action_score_mask=action_score_mask,
            lifecycle_score_bits=lifecycle_score_bits,
        )
        value_input = self._value_input(
            obs_vec,
            tf,
            population_vec,
            policy_mutation=policy_mutation,
        )
        individual_value = self._individual_value(
            value_input,
            rec_conc,
            compact=individual_critic_compact,
            critic_extras=critic_extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )
        if self.global_value_fn is None:
            return individual_value, logp, entropy
        use_compact_global = self._resolved_global_critic_compact(
            global_critic_compact,
            critic_extras=critic_extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )
        global_value_input = value_input
        if use_compact_global:
            global_value_input = self._agent_global_value_input(
                value_input,
                rec_conc,
                critic_extras=critic_extras,
                time_to_go=time_to_go,
                critic_alive=critic_alive,
            )
        global_value = self._agent_global_value(
            global_value_input,
            time_to_go=(
                time_to_go
                if use_compact_global or global_critic_compact is None
                else None
            ),
            critic_alive=(
                critic_alive
                if use_compact_global or global_critic_compact is None
                else None
            ),
        )
        return individual_value, global_value, logp, entropy

    def mappo_critic_values(
        self,
        obs_vec,
        tf,
        rec_conc,
        population_vec=None,
        policy_mutation: PolicyMutationState | None = None,
        *,
        critic_extras=None,
        time_to_go=None,
        critic_alive=None,
        individual_critic_compact: bool = False,
        global_critic_compact: bool | None = None,
    ):
        """Evaluate both MAPPO critics without constructing actor outputs.

        This method is intentionally separate from ``mappo_sample`` and the
        PPO loss evaluator.  Life-recursive MAPPO uses it only at a rollout
        bootstrap boundary, where sampling an action distribution would be
        wasted work and would make the estimator's critic-call accounting
        harder to audit.
        """
        value_input = self._value_input(
            obs_vec,
            tf,
            population_vec,
            policy_mutation=policy_mutation,
        )
        individual_value = self._individual_value(
            value_input,
            rec_conc,
            compact=individual_critic_compact,
            critic_extras=critic_extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )
        if self.global_value_fn is None:
            return individual_value, jnp.zeros_like(individual_value)
        use_compact_global = self._resolved_global_critic_compact(
            global_critic_compact,
            critic_extras=critic_extras,
            time_to_go=time_to_go,
            critic_alive=critic_alive,
        )
        global_value_input = value_input
        if use_compact_global:
            global_value_input = self._agent_global_value_input(
                value_input,
                rec_conc,
                critic_extras=critic_extras,
                time_to_go=time_to_go,
                critic_alive=critic_alive,
            )
        global_value = self._agent_global_value(
            global_value_input,
            time_to_go=(
                time_to_go
                if use_compact_global or global_critic_compact is None
                else None
            ),
            critic_alive=(
                critic_alive
                if use_compact_global or global_critic_compact is None
                else None
            ),
        )
        return individual_value, global_value
