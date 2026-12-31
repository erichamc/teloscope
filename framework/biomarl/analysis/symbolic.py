# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Symbolic regression helpers for trained policy profiles."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import jax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import optax

from biomarl.agents.policies import packer
from biomarl.analysis.adapters import PolicyAdapter, _action_dim, _population_pack_matrix
from biomarl.analysis.capture import Tracer
from biomarl.analysis.policy_probe import load_artifact, prepare_env_and_adapters
from biomarl.analysis.types import SymbolicModel, TraceDataset, TraceSpec
from biomarl.utils.biophysics import ordered_rate_cap_vector
from biomarl.utils.lifecycle import (
    steady_state_step_probability_from_probability,
)

PathLike = Union[str, Path]

ROLLOUT_EPISODES_CAP = 512
ROLLOUT_HORIZON_CAP = 1024
DEFAULT_HORIZON = 1000
DEFAULT_OBS_POINTS = 20000

TRACE_TENSORS: Tuple[str, ...] = (
    "obs",
    "rec_conc",
    "tf_pre",
    "population_pack",
    "done",
)


@dataclass(frozen=True)
class PolicyProfile:
    action_name: str
    obs_values: np.ndarray
    action_values: np.ndarray
    symbolic_model: Optional[SymbolicModel] = None


@dataclass(frozen=True)
class SymbolicPolicyResult:
    run_dir: Path
    type_name: str
    profiles: Dict[str, PolicyProfile]
    input_stats: Dict[str, np.ndarray]


def hill(
    x: jnp.ndarray,
    midpoint: jnp.ndarray,
    coefficient: jnp.ndarray | float = 2.0,
) -> jnp.ndarray:
    x = jnp.asarray(x)
    midpoint = jnp.asarray(midpoint)
    coefficient = jnp.asarray(coefficient)
    dtype = jnp.result_type(x, midpoint, coefficient, jnp.float32)
    eps = jnp.array(1e-6, dtype=dtype)
    x_abs = jnp.maximum(jnp.abs(x), eps)
    midpoint_abs = jnp.maximum(jnp.abs(midpoint), eps)
    coeff = coefficient.astype(dtype)
    x_pow = jnp.power(x_abs, coeff)
    midpoint_pow = jnp.power(midpoint_abs, coeff)
    denom = x_pow + midpoint_pow + eps
    return x_pow / denom


SAFE_GLOBALS: Dict[str, Any] = {
    "__builtins__": {},
    "jnp": jnp,
    "np": jnp,
    "sin": jnp.sin,
    "cos": jnp.cos,
    "tan": jnp.tan,
    "exp": jnp.exp,
    "log": jnp.log,
    "sqrt": jnp.sqrt,
    "abs": jnp.abs,
    "sign": jnp.sign,
    "tanh": jnp.tanh,
    "relu": jnn.relu,
    "sigmoid": jnn.sigmoid,
    "softplus": jnn.softplus,
    "maximum": jnp.maximum,
    "minimum": jnp.minimum,
    "where": jnp.where,
    "pow": jnp.power,
    "hill": hill,
}


def _compile_scalar_fn(model: SymbolicModel, do_sigmoid: bool = False) -> Callable[[jnp.ndarray], jnp.ndarray]:
    expr = model.params.get("expression_sanitized")
    sanitized_names = tuple(model.params.get("sanitized_feature_names", ()))
    if expr is None or not sanitized_names:
        raise ValueError("Symbolic model is missing sanitized feature metadata.")
    code = compile(expr, "<symbolic_expr>", "eval")
    index_lookup = {name: idx for idx, name in enumerate(sanitized_names)}
    used_pairs = []
    for name in sanitized_names:
        if re.search(rf"\\b{name}\\b", expr):
            used_pairs.append((name, index_lookup[name]))
    if not used_pairs:
        used_pairs = [(sanitized_names[0], index_lookup[sanitized_names[0]])]

    def scalar_single(features: jnp.ndarray) -> jnp.ndarray:
        locals_dict = {name: features[idx] for name, idx in used_pairs}
        result = eval(code, SAFE_GLOBALS, locals_dict)
        if do_sigmoid:
            result = jnn.sigmoid(result)
        return result

    return jax.vmap(scalar_single, in_axes=(0,), out_axes=0)


def _model_feature_names(model: SymbolicModel) -> Tuple[str, ...]:
    params = model.params or {}
    raw_names = params.get("raw_feature_names")
    if raw_names:
        return tuple(str(name) for name in raw_names)
    sanitized = params.get("sanitized_feature_names")
    if sanitized:
        alias_map = params.get("feature_aliases") or {}
        return tuple(str(alias_map.get(name, name)) for name in sanitized)
    return tuple()


def _canonical_feature_names(models: Iterable[SymbolicModel]) -> Tuple[str, ...]:
    canonical: Optional[Tuple[str, ...]] = None
    for model in models:
        names = _model_feature_names(model)
        if not names:
            continue
        if canonical is None:
            canonical = tuple(names)
        elif tuple(names) != canonical:
            raise ValueError("Symbolic models have inconsistent feature metadata; align feature_names.")
    return canonical or tuple()


def _feature_names_from_stats(stats: Mapping[str, np.ndarray]) -> Tuple[str, ...]:
    def _dim(key: str) -> int:
        arr = stats.get(key)
        if arr is None:
            return 0
        arr = np.asarray(arr)
        if arr.ndim == 0:
            return int(arr.size)
        return int(arr.shape[0])

    obs_dim = _dim("obs_max") or _dim("obs_median")
    rec_dim = _dim("rec_max") or _dim("rec_median")
    tf_dim = _dim("tf_max") or _dim("tf_median")

    names = [f"obs[{i}]" for i in range(obs_dim)]
    names.extend([f"rec[{i}]" for i in range(rec_dim)])
    names.extend([f"tf_pre[{i}]" for i in range(tf_dim)])
    return tuple(names)


def _action_component(name: str) -> Tuple[str, Optional[int]]:
    match = re.match(r"^(?P<label>.+)\[(?P<idx>[^\]]+)\]$", name)
    if not match:
        return name, None
    idx_text = match.group("idx")
    if idx_text.isdigit():
        return match.group("label"), int(idx_text)
    return match.group("label"), None


def _symbolic_blocks_from_profiles(
    profiles: Mapping[str, PolicyProfile],
) -> Dict[str, list[SymbolicModel]]:
    blocks: Dict[str, list[tuple[int, SymbolicModel]]] = {}
    for comp_name, profile in profiles.items():
        model = profile.symbolic_model
        if model is None:
            continue
        label, idx = _action_component(comp_name)
        if idx is None:
            idx = 0
        blocks.setdefault(label, []).append((idx, model))

    ordered: Dict[str, list[SymbolicModel]] = {}
    for label, entries in blocks.items():
        entries.sort(key=lambda item: item[0])
        ordered[label] = [model for _, model in entries]
    return ordered


def _selected_feature_indices(
    feature_names: Sequence[str],
    selected_feature_names: Sequence[str],
) -> np.ndarray:
    feature_index = {str(name): idx for idx, name in enumerate(feature_names)}
    missing = [name for name in selected_feature_names if name not in feature_index]
    if missing:
        raise ValueError(f"Feature names not found in inputs: {missing}")
    return np.asarray([feature_index[name] for name in selected_feature_names], dtype=np.int32)


def _sanitize_feature_names(feature_names: Sequence[str]) -> Tuple[Tuple[str, ...], Dict[str, str]]:
    def _sanitize(name: str) -> str:
        cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", name)
        if not cleaned:
            cleaned = "x"
        if cleaned[0].isdigit():
            cleaned = f"x_{cleaned}"
        return cleaned

    alias_map: Dict[str, str] = {}
    sanitized_names = []
    base_counts: Dict[str, int] = {}
    for name in feature_names:
        base = _sanitize(str(name))
        count = base_counts.get(base, 0)
        candidate = base if count == 0 else f"{base}_{count}"
        while candidate in alias_map:
            count += 1
            candidate = f"{base}_{count}"
        base_counts[base] = count + 1
        alias_map[candidate] = str(name)
        sanitized_names.append(candidate)

    return tuple(sanitized_names), alias_map


class SymbolicPolicyAdapter:
    def __init__(
        self,
        *,
        dims: Mapping[str, int],
        move_dim: int,
        rec_dim: int,
        spatial_dim: int,
        selected_feature_indices: np.ndarray,
        action_slices: Mapping[str, slice],
        symbolic_blocks: Mapping[str, Sequence[SymbolicModel]],
        sigmoid_labels: Optional[Iterable[str]] = None,
        rate_cap: Optional[Any] = None,
        endocytosis_cap: Optional[Any] = None,
    ) -> None:
        self._dims = dict(dims)
        self._move_dim = int(move_dim)
        self._rec_dim = int(rec_dim)
        self._spatial_dim = int(spatial_dim)
        self._action_dim = _action_dim(self._dims, self._move_dim)
        self._selected_idx = jnp.asarray(selected_feature_indices, dtype=jnp.int32)
        self._action_slices = dict(action_slices)
        self._rate_cap = None if rate_cap is None else jnp.asarray(rate_cap, dtype=jnp.float32)
        self._endocytosis_cap = (
            None if endocytosis_cap is None else jnp.asarray(endocytosis_cap, dtype=jnp.float32)
        )
        self._rate_labels = set(packer.RATE_ORDER)
        self._lifecycle_labels = {"p_birth", "p_death", "p_die"}
        self._rate_mu_slices = _rate_mu_slices(self._dims)
        self._block_functions: Dict[str, Callable[[jnp.ndarray], jnp.ndarray]] = {}

        sigmoid_set = {label for label in (sigmoid_labels or ())}
        for label, models in symbolic_blocks.items():
            if not models:
                continue
            do_sigmoid = label in sigmoid_set
            scalar_vecs = [_compile_scalar_fn(model, do_sigmoid) for model in models]

            def block_fn(batch_features: jnp.ndarray, scalar_vecs=scalar_vecs) -> jnp.ndarray:
                outputs = [fn(batch_features) for fn in scalar_vecs]
                return jnp.stack(outputs, axis=-1)

            self._block_functions[label] = block_fn

    @classmethod
    def from_symbolic_result(
        cls,
        result: SymbolicPolicyResult,
        *,
        dims: Mapping[str, int],
        move_dim: int,
        rec_dim: int,
        spatial_dim: int,
        feature_names: Optional[Sequence[str]] = None,
        action_slices: Optional[Mapping[str, slice]] = None,
        sigmoid_labels: Optional[Iterable[str]] = None,
        rate_cap: Optional[Any] = None,
        endocytosis_cap: Optional[Any] = None,
    ) -> "SymbolicPolicyAdapter":
        symbolic_blocks = _symbolic_blocks_from_profiles(result.profiles)
        if not symbolic_blocks:
            raise ValueError("No symbolic models found in result; run symbolic_policy_from_run first.")

        models = [model for models in symbolic_blocks.values() for model in models]
        canonical_features = _canonical_feature_names(models)
        if not canonical_features:
            raise ValueError("Symbolic models are missing feature metadata.")

        if feature_names is None:
            feature_names = _feature_names_from_stats(result.input_stats)
        if not feature_names:
            raise ValueError("Feature names required to map symbolic inputs; pass feature_names.")

        selected_idx = _selected_feature_indices(feature_names, canonical_features)
        if action_slices is None:
            action_slices = _build_action_slices(dims, move_dim)

        return cls(
            dims=dims,
            move_dim=move_dim,
            rec_dim=rec_dim,
            spatial_dim=spatial_dim,
            selected_feature_indices=selected_idx,
            action_slices=action_slices,
            symbolic_blocks=symbolic_blocks,
            sigmoid_labels=sigmoid_labels,
            rate_cap=rate_cap,
            endocytosis_cap=endocytosis_cap,
        )

    def _cap_for_label(self, label: str) -> Optional[jnp.ndarray]:
        if label == "field_endocytosis" and self._endocytosis_cap is not None:
            return self._endocytosis_cap
        if self._rate_cap is None:
            return None
        if self._rate_cap.ndim == 0:
            return self._rate_cap
        mu_slice = self._rate_mu_slices.get(label)
        if mu_slice is None:
            return self._rate_cap
        return self._rate_cap[mu_slice]

    def _select_features(
        self,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray],
        rec_conc: Optional[jnp.ndarray],
    ) -> jnp.ndarray:
        obs_vec = jnp.asarray(obs_vec)
        batch = obs_vec.shape[0]
        dtype = obs_vec.dtype
        if rec_conc is None:
            rec_conc = jnp.zeros((batch, 0), dtype=dtype)
        if tf is None:
            tf = jnp.zeros((batch, 0), dtype=dtype)
        base = jnp.concatenate([obs_vec, jnp.asarray(rec_conc), jnp.asarray(tf)], axis=-1)
        return base[:, self._selected_idx]

    def _empty_cid(
        self,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray],
        rec_conc: Optional[jnp.ndarray],
        population_vec: Optional[jnp.ndarray],
    ) -> Dict[str, jnp.ndarray]:
        obs_vec = jnp.asarray(obs_vec)
        batch = obs_vec.shape[0]
        dtype = obs_vec.dtype
        if rec_conc is None:
            rec_conc = jnp.zeros((batch, 0), dtype=dtype)
        if tf is None:
            tf = jnp.zeros((batch, 0), dtype=dtype)
        rec_act_shape = (batch, self._rec_dim)
        zeros_scalar = jnp.zeros((batch, 1), dtype=dtype)
        cid = {
            "obs": obs_vec,
            "tf_pre": jnp.asarray(tf),
            "tf_post": jnp.asarray(tf),
            "rec_conc": jnp.asarray(rec_conc),
            "rec_act": jnp.zeros(rec_act_shape, dtype=dtype),
            "logp": zeros_scalar,
            "entropy": zeros_scalar,
            "value": zeros_scalar,
            "value_latent": jnp.zeros((batch, 0), dtype=dtype),
            "population_pack": _population_pack_matrix(population_vec, batch, dtype),
        }
        return cid

    def intermediates(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        population_vec: Optional[jnp.ndarray] = None,
    ) -> Dict[str, jnp.ndarray]:
        cid = self._empty_cid(obs_vec, tf, rec_conc, population_vec)
        cid["packed_action"] = jnp.zeros((obs_vec.shape[0], self._action_dim), dtype=obs_vec.dtype)
        return cid

    def apply(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        population_vec: Optional[jnp.ndarray] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        cid = self.intermediates(params, obs_vec, tf, rec_conc, population_vec)
        value_latent = cid.get("value_latent", jnp.zeros((obs_vec.shape[0], 0), dtype=obs_vec.dtype))
        return {"heads": {}, "value": cid["value"], "value_latent": value_latent, "cid": cid}

    def sample_actions(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        population_vec: Optional[jnp.ndarray] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        selected = self._select_features(obs_vec, tf, rec_conc)
        batch = obs_vec.shape[0]
        dtype = obs_vec.dtype
        packed = jnp.zeros((batch, self._action_dim), dtype=dtype)
        lifecycle_labels = [
            label
            for label in self._action_slices
            if label in self._lifecycle_labels and label in self._block_functions
        ]
        lifecycle_keys = {}
        if rng is not None and lifecycle_labels:
            split_keys = jax.random.split(rng, len(lifecycle_labels))
            lifecycle_keys = dict(zip(lifecycle_labels, split_keys))
        for label, sl in self._action_slices.items():
            block_fn = self._block_functions.get(label)
            if block_fn is None:
                continue
            block_vals = block_fn(selected)
            if block_vals.ndim == 1:
                block_vals = block_vals[:, None]
            if label in self._rate_labels:
                cap = self._cap_for_label(label)
                if cap is None:
                    block_vals = jnp.maximum(block_vals, 0.0)
                else:
                    block_vals = jnp.clip(block_vals, 0.0, cap)
            elif label in self._lifecycle_labels:
                block_vals = jnp.clip(block_vals, 0.0, 1.0)
                key = lifecycle_keys.get(label)
                if key is not None:
                    block_vals = jax.random.bernoulli(key, p=block_vals).astype(dtype)
            packed = packed.at[:, sl].set(block_vals)

        components = packer.unpack_actions(packed, self._dims, self._move_dim, move_key="vel")
        components = {k: jnp.asarray(v) for k, v in components.items()}
        cid = self._empty_cid(obs_vec, tf, rec_conc, population_vec)
        cid.update({"packed_action": packed})
        logp = jnp.zeros((batch, 1), dtype=dtype)
        entropy = jnp.zeros((batch, 1), dtype=dtype)
        return {
            "components": components,
            "packed_action": packed,
            "logp": logp,
            "entropy": entropy,
            "value": cid["value"],
            "cid": cid,
        }


def _cast_policy_tree_to_float32(tree: Any) -> Any:
    def _cast(value: Any) -> Any:
        dtype = getattr(value, "dtype", None)
        if dtype is not None and np.issubdtype(dtype, np.floating):
            return jnp.asarray(value, dtype=jnp.float32)
        return value

    return jax.tree_util.tree_map(_cast, tree)


def _resolve_rollout_settings(
    training_cfg: object,
    *,
    episodes: Optional[int],
    max_steps: Optional[int],
) -> Tuple[int, int]:
    if episodes is None:
        episodes_cfg = int(getattr(training_cfg, "num_envs", None) or 1)
        episodes = int(max(1, min(ROLLOUT_EPISODES_CAP, episodes_cfg)))
    else:
        episodes = int(max(1, episodes))

    if max_steps is None:
        horizon_candidates = [getattr(training_cfg, "horizon", None), DEFAULT_HORIZON]
        horizon_cfg = max(
            int(val) for val in horizon_candidates if isinstance(val, (int, float))
        )
        max_steps = int(max(1, min(ROLLOUT_HORIZON_CAP, horizon_cfg)))
    else:
        max_steps = int(max(1, max_steps))

    return episodes, max_steps


def _finite_dim_stats(
    arr: Optional[np.ndarray],
    expected_dim: int = 0,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0:
        if expected_dim > 0:
            zeros = np.zeros((expected_dim,), dtype=np.float32)
            return zeros, zeros
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    else:
        arr = arr.reshape(-1, arr.shape[-1])

    if isinstance(mask, np.ndarray):
        mask = mask.reshape(-1).astype(bool)
        if mask.size == arr.shape[0]:
            arr = arr[mask]

    if arr.size == 0:
        if expected_dim > 0:
            zeros = np.zeros((expected_dim,), dtype=np.float32)
            return zeros, zeros
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    finite_mask = np.isfinite(arr)
    with np.errstate(invalid="ignore"):
        max_vals = np.nanmax(np.where(finite_mask, arr, np.nan), axis=0)
        median_vals = np.nanmedian(np.where(finite_mask, arr, np.nan), axis=0)

    max_vals = np.where(np.isfinite(max_vals), max_vals, 0.0).astype(np.float32, copy=False)
    median_vals = np.where(np.isfinite(median_vals), median_vals, 0.0).astype(np.float32, copy=False)

    def _fit(vec: np.ndarray) -> np.ndarray:
        if expected_dim <= 0:
            return vec
        out = np.zeros((expected_dim,), dtype=np.float32)
        limit = min(expected_dim, vec.shape[0])
        if limit > 0:
            out[:limit] = vec[:limit]
        return out

    return _fit(max_vals), _fit(median_vals)


def _policy_input_stats(
    rollout_data: Mapping[str, np.ndarray],
    ts,
    population_dim: int,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    obs_hint = len(getattr(ts, "obs_spec", [])) if hasattr(ts, "obs_spec") else int(getattr(ts, "obs_dim", 0) or 0)
    rec_hint = int(getattr(ts, "R", 0) or 0)
    tf_hint = int(getattr(ts, "tf_dim", 0) or 0)

    obs_max, obs_med = _finite_dim_stats(rollout_data.get("obs"), obs_hint, mask=mask)
    rec_max, rec_med = _finite_dim_stats(rollout_data.get("rec_conc"), rec_hint, mask=mask)
    tf_max, tf_med = _finite_dim_stats(rollout_data.get("tf_pre"), tf_hint, mask=mask)
    pop_max, pop_med = _finite_dim_stats(rollout_data.get("population_pack"), population_dim, mask=mask)

    return {
        "obs_max": obs_max,
        "obs_median": obs_med,
        "rec_max": rec_max,
        "rec_median": rec_med,
        "tf_max": tf_max,
        "tf_median": tf_med,
        "pop_max": pop_max,
        "pop_median": pop_med,
    }


def _positive_span(value: float) -> float:
    if not np.isfinite(value) or value <= 0.0:
        return 1e-3
    return float(value)


def _build_obs_sweep(
    stats: Mapping[str, np.ndarray],
    *,
    obs_points: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    obs_max = np.asarray(stats["obs_max"], dtype=np.float32)
    obs_median = np.asarray(stats["obs_median"], dtype=np.float32)
    rec_median = np.asarray(stats["rec_median"], dtype=np.float32)
    tf_median = np.asarray(stats["tf_median"], dtype=np.float32)
    pop_median = np.asarray(stats["pop_median"], dtype=np.float32)

    if obs_max.size == 0 or obs_median.size == 0 or rec_median.size == 0:
        return None

    obs_span = _positive_span(float(obs_max[0]))
    num_points = max(int(obs_points), 2)
    obs_centers = np.linspace(0.0, obs_span, num_points, dtype=np.float32)

    obs_vec = np.tile(obs_median, (num_points, 1)).astype(np.float32, copy=False)
    obs_vec[:, 0] = obs_centers

    rec_vec = np.tile(rec_median, (num_points, 1)).astype(np.float32, copy=False)
    if tf_median.size > 0:
        tf_vec = np.tile(tf_median, (num_points, 1)).astype(np.float32, copy=False)
    else:
        tf_vec = np.zeros((num_points, 0), dtype=np.float32)

    if pop_median.size > 0:
        pop_vec = np.tile(pop_median, (num_points, 1)).astype(np.float32, copy=False)
    else:
        pop_vec = np.zeros((num_points, 0), dtype=np.float32)

    return obs_centers, obs_vec, tf_vec, rec_vec, pop_vec


def _build_action_slices(dims: Mapping[str, int], move_dim: int) -> Dict[str, slice]:
    slices: Dict[str, slice] = {}
    idx = 0
    for key in packer.RATE_ORDER:
        width = int(dims.get(key, 0))
        if width > 0:
            slices[key] = slice(idx, idx + width)
            idx += width
    if int(dims.get("p_birth", 0)) > 0:
        width = int(dims["p_birth"])
        slices["p_birth"] = slice(idx, idx + width)
        idx += width
    if int(dims.get("p_differentiate", 0)) > 0:
        width = int(dims["p_differentiate"])
        slices["p_differentiate"] = slice(idx, idx + width)
        idx += width
    if int(dims.get("p_die", 0)) > 0:
        width = int(dims["p_die"])
        slices["p_die"] = slice(idx, idx + width)
        idx += width
    if move_dim > 0:
        slices["vel"] = slice(idx, idx + move_dim)
    return slices


def _action_component_name(label: str, offset: int, ts=None) -> str:
    if label == "p_death":
        label = "p_die"
    if label == "p_differentiate" and ts is not None:
        child_types = tuple(getattr(ts, "differentiate_child_types", ()))
        if offset < len(child_types):
            return f"p_differentiate[{child_types[offset]}]"
    return f"{label}[{offset}]"


def _get_action_slice(action_slices: Mapping[str, slice], label: str) -> Optional[slice]:
    sl = action_slices.get(label)
    if sl is not None:
        return sl
    if label == "p_die":
        return action_slices.get("p_death")
    if label == "p_death":
        return action_slices.get("p_die")
    return None


def _rate_mu_slices(dims: Mapping[str, int]) -> Dict[str, slice]:
    ordered = [
        key
        for key in packer.RATE_ORDER
        if key not in ("field_endocytosis", "tf_dt", "tf_sigma") and int(dims.get(key, 0)) > 0
    ]
    extras = [
        key
        for key, width in dims.items()
        if int(width) > 0 and key not in ordered and key not in ("field_endocytosis", "p_birth", "p_differentiate", "p_die", "vel", "tf_dt", "tf_sigma")
    ]
    names = ordered + extras
    slices: Dict[str, slice] = {}
    idx = 0
    for name in names:
        width = int(dims.get(name, 0))
        if width <= 0:
            continue
        slices[name] = slice(idx, idx + width)
        idx += width
    return slices


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(jax.nn.sigmoid(jnp.asarray(x, dtype=jnp.float32)))


def _compute_action_means(
    n1_mu: np.ndarray,
    n5_mu: np.ndarray,
    n4_mu: np.ndarray,
    bd_logits: np.ndarray,
    steps: int,
    agents: int,
    dims: Mapping[str, int],
    rate_cap: Any,
    action_slices: Mapping[str, slice],
    *,
    endocytosis_cap: Optional[Any] = None,
) -> np.ndarray:
    action_dim = 0
    for sl in action_slices.values():
        action_dim = max(action_dim, sl.stop or 0)
    base = np.zeros((steps, agents, action_dim), dtype=np.float32)

    rate_slices = _rate_mu_slices(dims)
    for name, mu_slice in rate_slices.items():
        target = action_slices.get(name)
        if target is None:
            continue
        block = n1_mu[..., mu_slice]
        if block.size == 0:
            continue
        cap = np.asarray(rate_cap, dtype=np.float32)
        block_cap = cap if cap.ndim == 0 else cap[mu_slice]
        base[..., target] = block_cap * _sigmoid(block.astype(np.float32))

    if n5_mu.size > 0 and "field_endocytosis" in action_slices:
        endo_cap = rate_cap if endocytosis_cap is None else endocytosis_cap
        base[..., action_slices["field_endocytosis"]] = np.asarray(endo_cap, dtype=np.float32) * _sigmoid(
            n5_mu.astype(np.float32)
        )

    if n4_mu.size > 0 and "vel" in action_slices:
        base[..., action_slices["vel"]] = n4_mu.astype(np.float32)

    if bd_logits.size > 0:
        offset = 0
        if "p_birth" in action_slices:
            sl = action_slices["p_birth"]
            width = sl.stop - sl.start
            base[..., sl] = _sigmoid(bd_logits[..., offset : offset + width].astype(np.float32))
            offset += width
        death_slice = _get_action_slice(action_slices, "p_die")
        if death_slice is not None:
            sl = death_slice
            width = sl.stop - sl.start
            base[..., sl] = _sigmoid(bd_logits[..., offset : offset + width].astype(np.float32))
    if "p_differentiate" in action_slices:
        sl = action_slices["p_differentiate"]
        width = sl.stop - sl.start
        if width > 0:
            base[..., sl] = np.full((steps, agents, width), 1.0 / float(width), dtype=np.float32)
    return base


def _renewal_probability_from_probability(
    probability: np.ndarray,
    *,
    step_duration: float,
    refractory_time: float,
) -> np.ndarray:
    probability_arr = np.clip(np.asarray(probability, dtype=np.float32), 0.0, 1.0)
    return np.asarray(
        steady_state_step_probability_from_probability(
            jnp.asarray(probability_arr, dtype=jnp.float32),
            jnp.asarray(float(refractory_time), dtype=jnp.float32),
            jnp.asarray(float(step_duration), dtype=jnp.float32),
        ),
        dtype=np.float32,
    )


def _apply_effective_lifecycle_probabilities_to_action_means(
    action_means: np.ndarray,
    action_slices: Mapping[str, slice],
    ts,
) -> np.ndarray:
    birth_slice = action_slices.get("p_birth")
    death_slice = _get_action_slice(action_slices, "p_die")
    if birth_slice is None and death_slice is None:
        return action_means

    step_duration = float(getattr(ts, "step_duration", 1.0) or 1.0)
    min_division_time = float(getattr(ts, "min_division_time", 0.0) or 0.0)
    min_death_time = float(getattr(ts, "min_death_time", 0.0) or 0.0)
    updated = np.array(action_means, copy=True)
    death_prob = None

    if death_slice is not None:
        death_prob = _renewal_probability_from_probability(
            np.asarray(action_means[..., death_slice], dtype=np.float32),
            step_duration=step_duration,
            refractory_time=min_death_time,
        )
        updated[..., death_slice] = death_prob

    if birth_slice is None:
        return updated

    birth_prob = _renewal_probability_from_probability(
        np.asarray(action_means[..., birth_slice], dtype=np.float32),
        step_duration=step_duration,
        refractory_time=min_division_time,
    )
    if death_prob is None:
        updated[..., birth_slice] = birth_prob
        return updated

    birth_width = birth_prob.shape[-1]
    death_width = death_prob.shape[-1]
    if death_width == 1 and birth_width > 1:
        paired_death = np.broadcast_to(death_prob[..., :1], birth_prob.shape)
    elif death_width == birth_width:
        paired_death = death_prob
    else:
        paired_death = np.empty_like(birth_prob)
        for offset in range(birth_width):
            paired_death[..., offset] = death_prob[..., min(offset, death_width - 1)]
    updated[..., birth_slice] = birth_prob * (1.0 - paired_death)
    return updated


def _apply_static_actions(
    action_means: np.ndarray,
    action_slices: Mapping[str, slice],
    ts,
) -> np.ndarray:
    if ts is None:
        return action_means

    static_fields = {
        "surf_prod": ("static_surf_prod", "static_surf_prod_mask"),
        "surf_decay": ("static_surf_decay", "static_surf_decay_mask"),
        "sec_prod": ("static_sec_prod", "static_sec_prod_mask"),
        "sec_decay": ("static_sec_decay", "static_sec_decay_mask"),
        "sec_release": ("static_sec_release", "static_sec_release_mask"),
        "rec_prod": ("static_rec_prod", "static_rec_prod_mask"),
        "rec_decay": ("static_rec_decay", "static_rec_decay_mask"),
    }

    out = action_means
    for name, (val_attr, mask_attr) in static_fields.items():
        sl = action_slices.get(name)
        if sl is None:
            continue
        static_vals = getattr(ts, val_attr, None)
        static_mask = getattr(ts, mask_attr, None)
        if static_vals is None or static_mask is None:
            continue
        static_vals = np.asarray(static_vals)
        static_mask = np.asarray(static_mask, dtype=bool)
        if static_vals.shape[0] == 0 or static_mask.shape[0] == 0:
            continue
        if static_vals.shape[0] != sl.stop - sl.start or static_mask.shape[0] != sl.stop - sl.start:
            continue
        segment = out[..., sl]
        segment = np.where(static_mask[None, None, :], static_vals[None, None, :].astype(segment.dtype), segment)
        out[..., sl] = segment

    differentiate_slice = action_slices.get("p_differentiate")
    static_differentiate = getattr(ts, "static_differentiate", None)
    static_differentiate_mask = bool(getattr(ts, "static_differentiate_mask", False))
    if differentiate_slice is not None and static_differentiate is not None and static_differentiate_mask:
        static_vals = np.asarray(static_differentiate)
        if static_vals.shape[0] == differentiate_slice.stop - differentiate_slice.start:
            out[..., differentiate_slice] = static_vals[None, None, :].astype(out.dtype)
    return out


def _aggregate_type_rollout(dataset: TraceDataset, type_name: str) -> Optional[Dict[str, np.ndarray]]:
    obs_batches: list[np.ndarray] = []
    rec_batches: list[np.ndarray] = []
    tf_batches: list[np.ndarray] = []
    done_batches: list[np.ndarray] = []
    alive_batches: list[np.ndarray] = []
    population_pack_batches: list[np.ndarray] = []

    for episode in dataset.episodes:
        try:
            obs_ep = episode.tensor(f"{type_name}/obs").astype(np.float32)
            rec_ep = episode.tensor(f"{type_name}/rec_conc").astype(np.float32)
        except KeyError:
            continue

        steps, agents, _ = obs_ep.shape

        def _maybe(name: str, fallback_dim: int = 0, *, dtype=np.float32) -> np.ndarray:
            try:
                arr = episode.tensor(f"{type_name}/{name}")
                return np.asarray(arr, dtype=dtype)
            except KeyError:
                if dtype == np.bool_:
                    return np.zeros((steps, agents), dtype=bool)
                return np.zeros((steps, agents, fallback_dim), dtype=np.float32)

        tf_ep = _maybe("tf_pre", 0)
        done_ep = _maybe("done", dtype=np.bool_)
        alive_ep = _maybe("alive", dtype=np.bool_)
        if alive_ep.shape != done_ep.shape:
            alive_ep = np.logical_not(done_ep)

        obs_batches.append(obs_ep)
        rec_batches.append(rec_ep)
        tf_batches.append(tf_ep)
        done_batches.append(done_ep.astype(bool))
        alive_batches.append(alive_ep.astype(bool))

        try:
            pop_pack = episode.tensor(f"{type_name}/population_pack")
        except KeyError:
            pop_pack = None
        if pop_pack is not None:
            pop_arr = np.asarray(pop_pack, dtype=np.float32)
            if pop_arr.ndim >= 2:
                pack_flat = pop_arr.reshape(pop_arr.shape[0], -1)
            else:
                pack_flat = pop_arr.reshape(-1, 1)
            population_pack_batches.append(pack_flat.astype(np.float32, copy=False))

    if not obs_batches:
        return None

    alive_mask = np.concatenate(alive_batches, axis=0) if alive_batches else np.zeros((0, 0), dtype=bool)
    done_arr = np.concatenate(done_batches, axis=0).astype(bool) if done_batches else np.zeros((0, 0), dtype=bool)
    population_pack_arr = (
        np.concatenate(population_pack_batches, axis=0).astype(np.float32, copy=False)
        if population_pack_batches
        else np.zeros((0, 0), dtype=np.float32)
    )

    return {
        "obs": np.concatenate(obs_batches, axis=0),
        "rec_conc": np.concatenate(rec_batches, axis=0),
        "tf_pre": np.concatenate(tf_batches, axis=0) if tf_batches else np.zeros((0, 0, 0), dtype=np.float32),
        "done": done_arr,
        "alive_mask": alive_mask,
        "population_pack": population_pack_arr,
    }


def _evaluate_policy_profiles(
    adapter: PolicyAdapter,
    params: Mapping[str, Any],
    ts: Any,
    dims: Mapping[str, int],
    move_dim: int,
    policy_meta: Mapping[str, Any],
    obs_vec: np.ndarray,
    tf_vec: np.ndarray,
    rec_vec: np.ndarray,
    pop_vec: np.ndarray,
    lifecycle_probability_mode: str = "raw",
) -> Dict[str, np.ndarray]:
    batch_size = obs_vec.shape[0]
    pop_input = None if pop_vec.size == 0 else jnp.asarray(pop_vec, dtype=jnp.float32)

    cid = adapter.intermediates(
        params,
        jnp.asarray(obs_vec, dtype=jnp.float32),
        jnp.asarray(tf_vec, dtype=jnp.float32),
        jnp.asarray(rec_vec, dtype=jnp.float32),
        population_vec=pop_input,
    )

    n1_mu = np.asarray(cid.get("n1_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    n5_mu = np.asarray(cid.get("n5_mu", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)
    velocity = cid.get("deterministic_velocity", cid.get("n4_mu"))
    if velocity is None:
        velocity = np.zeros((batch_size, 0), dtype=np.float32)
    bd_logits = np.asarray(cid.get("bd_logits", np.zeros((batch_size, 0), dtype=np.float32)), dtype=np.float32)

    n1_mu = n1_mu.reshape(batch_size, 1, -1)
    n5_mu = n5_mu.reshape(batch_size, 1, -1)
    velocity = np.asarray(velocity, dtype=np.float32).reshape(batch_size, 1, -1)
    bd_logits = bd_logits.reshape(batch_size, 1, -1)

    action_slices = _build_action_slices(dims, move_dim)
    policy_params = (policy_meta or {}).get("params", {}) if policy_meta else {}
    default_rate_cap = float(policy_params.get("rate_cap", 10.0))
    rate_cap = np.asarray(
        ordered_rate_cap_vector(
            dims,
            production_cap=float(getattr(ts, "production_cap", default_rate_cap)),
            decay_cap=float(getattr(ts, "decay_cap", default_rate_cap)),
            secreted_release_cap=float(getattr(ts, "secreted_release_cap", default_rate_cap)),
            default_cap=default_rate_cap,
        ),
        dtype=np.float32,
    )
    endocytosis_cap = float(getattr(ts, "endocytosis_cap", default_rate_cap))
    action_means = _compute_action_means(
        n1_mu,
        n5_mu,
        velocity,
        bd_logits,
        batch_size,
        1,
        dims,
        rate_cap,
        action_slices,
        endocytosis_cap=endocytosis_cap,
    )
    action_means = _apply_static_actions(action_means, action_slices, ts)
    mode = str(lifecycle_probability_mode).lower()
    if mode not in {"raw", "effective"}:
        raise ValueError(
            "lifecycle_probability_mode must be either 'raw' or 'effective', "
            f"got {lifecycle_probability_mode!r}."
        )
    if mode == "effective":
        action_means = _apply_effective_lifecycle_probabilities_to_action_means(
            action_means,
            action_slices,
            ts,
        )
    actions_flat = action_means.reshape(batch_size, -1)

    profiles: Dict[str, np.ndarray] = {}
    for label, sl in action_slices.items():
        width = (sl.stop or 0) - (sl.start or 0)
        if width <= 0:
            continue
        base = sl.start or 0
        for offset in range(width):
            comp_name = _action_component_name(label, offset, ts)
            comp_idx = base + offset
            if comp_idx >= actions_flat.shape[1]:
                continue
            profiles[comp_name] = actions_flat[:, comp_idx]

    return profiles


def evaluate_policy_profiles(
    run_dir_or_artifact_dir: PathLike,
    *,
    type_name: Optional[str] = None,
    episodes: Optional[int] = None,
    max_steps: Optional[int] = None,
    obs_points: int = DEFAULT_OBS_POINTS,
    seed: Optional[int] = None,
    exp_cfg_override: Optional[Callable[[Any], None]] = None,
    lifecycle_probability_mode: str = "raw",
) -> SymbolicPolicyResult:
    artifact = load_artifact(run_dir_or_artifact_dir, load_params=True)
    env, adapters, params_by_type, dims_meta, policy_meta = prepare_env_and_adapters(
        artifact,
        exp_cfg_override=exp_cfg_override,
    )

    resolved_type = type_name or (env.types[0] if env.types else None)
    if resolved_type is None:
        raise ValueError("No agent types available in the environment.")
    if resolved_type not in env.types:
        raise ValueError(f"Type '{resolved_type}' not found in environment types {env.types}.")

    episodes, max_steps = _resolve_rollout_settings(
        artifact.training_config,
        episodes=episodes,
        max_steps=max_steps,
    )
    reset_zero = bool(getattr(artifact.training_config, "reset_zero", True))
    rollout_seed = int(seed) if seed is not None else int(getattr(artifact.training_config, "seed", 0) or 0)

    params_by_type = {k: _cast_policy_tree_to_float32(v) for k, v in params_by_type.items()}

    trace_spec = TraceSpec(list(TRACE_TENSORS))
    tracer = Tracer(adapters, trace_spec)
    rng = jax.random.PRNGKey(rollout_seed)
    dataset = tracer.rollout(
        env,
        params_by_type,
        rng,
        episodes=episodes,
        max_steps=max_steps,
        save_traces=False,
        reset_zero=reset_zero,
    )

    if not dataset.episodes:
        raise ValueError("Rollout produced no episodes; cannot derive profile stats.")

    rollout_data = _aggregate_type_rollout(dataset, resolved_type)
    if rollout_data is None:
        raise ValueError(f"No rollout data recorded for type '{resolved_type}'.")

    alive_mask = rollout_data.get("alive_mask")
    if alive_mask is None:
        done_arr = rollout_data.get("done")
        if isinstance(done_arr, np.ndarray):
            alive_mask = ~done_arr.astype(bool)
    if alive_mask is None:
        steps, agents = rollout_data["obs"].shape[:2]
        alive_mask = np.ones((steps, agents), dtype=bool)

    ts = env.type_static[resolved_type]
    dims, move_dim = dims_meta[resolved_type]
    population_dim = int(getattr(env, "population_feature_dim", 0) or 0)
    stats = _policy_input_stats(rollout_data, ts, population_dim, mask=alive_mask.reshape(-1))

    sweep = _build_obs_sweep(stats, obs_points=obs_points)
    if sweep is None:
        raise ValueError("Unable to build obs sweep; missing observation statistics.")
    obs_centers, obs_vec, tf_vec, rec_vec, pop_vec = sweep

    profiles_raw = _evaluate_policy_profiles(
        adapters[resolved_type],
        params_by_type[resolved_type],
        ts,
        dims,
        move_dim,
        policy_meta,
        obs_vec,
        tf_vec,
        rec_vec,
        pop_vec,
        lifecycle_probability_mode=lifecycle_probability_mode,
    )

    profiles: Dict[str, PolicyProfile] = {}
    for action_name, values in profiles_raw.items():
        profiles[action_name] = PolicyProfile(
            action_name=action_name,
            obs_values=obs_centers.astype(np.float64, copy=False),
            action_values=np.asarray(values, dtype=np.float64),
        )

    if not profiles:
        raise ValueError(f"No action profiles computed for type '{resolved_type}'.")

    return SymbolicPolicyResult(
        run_dir=Path(run_dir_or_artifact_dir),
        type_name=resolved_type,
        profiles=profiles,
        input_stats=stats,
    )


@dataclass(frozen=True)
class _ParametricForm:
    name: str
    param_names: Tuple[str, ...]
    expression_template: str
    init_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    predict_fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
    extract_fn: Callable[[np.ndarray], Dict[str, float]]


def _softplus_np(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return np.log1p(np.exp(-np.abs(value))) + np.maximum(value, 0.0)


def _softplus_inv(value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        return -20.0
    if value > 50.0:
        return value
    return float(np.log(np.expm1(value)))


def _safe_float(value: float, default: float) -> float:
    value = float(value)
    if not np.isfinite(value):
        return float(default)
    return value


def _normalize_targets(y: np.ndarray, enable: bool) -> tuple[np.ndarray, float, float]:
    if not enable:
        return y, 0.0, 1.0
    if y.size == 0:
        return y, 0.0, 1.0
    mean = _safe_float(np.nanmean(y), 0.0)
    scale = _safe_float(np.nanstd(y), 1.0)
    min_scale = 1e-6
    if not np.isfinite(scale) or scale < min_scale:
        scale = min_scale
    return (y - mean) / scale, mean, scale


def _rescale_parametric_params(
    form: "_ParametricForm",
    params: np.ndarray,
    offset: float,
    scale: float,
) -> np.ndarray:
    if offset == 0.0 and scale == 1.0:
        return params
    params = np.asarray(params, dtype=np.float32).copy()
    name_to_idx = {name: idx for idx, name in enumerate(form.param_names)}
    if "a" in name_to_idx:
        params[name_to_idx["a"]] = offset + scale * params[name_to_idx["a"]]
    if "b" in name_to_idx:
        params[name_to_idx["b"]] = scale * params[name_to_idx["b"]]
    return params


def _format_float(value: float) -> str:
    if not np.isfinite(value):
        return "0.0"
    return f"{float(value):.6g}"


def _init_constant(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mean = _safe_float(np.nanmean(y), 0.0) if y.size else 0.0
    return np.array([mean], dtype=np.float32)


def _predict_constant(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    return params[0] + jnp.zeros_like(x)


def _extract_constant(params: np.ndarray) -> Dict[str, float]:
    return {"a": float(np.asarray(params, dtype=np.float32)[0])}


def _init_hill(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mean = _safe_float(np.nanmean(y), 0.0) if y.size else 0.0
    span = _safe_float(np.nanmax(y) - np.nanmin(y), 0.0) if y.size else 0.0
    if span <= 1e-6:
        span = 0.0
    midpoint = _safe_float(np.nanmedian(x), 1.0) if x.size else 1.0
    midpoint = max(abs(midpoint), 1e-3)
    coeff = 2.0
    return np.array(
        [mean, span, _softplus_inv(midpoint), _softplus_inv(coeff)],
        dtype=np.float32,
    )


def _predict_hill(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    a, b, mid_raw, coeff_raw = params
    midpoint = jnn.softplus(mid_raw) + 1e-6
    coeff = jnn.softplus(coeff_raw) + 1e-6
    return a + b * hill(x, midpoint, coeff)


def _extract_hill(params: np.ndarray) -> Dict[str, float]:
    params = np.asarray(params, dtype=np.float32)
    a, b, mid_raw, coeff_raw = params
    midpoint = float(_softplus_np(mid_raw) + 1e-6)
    coeff = float(_softplus_np(coeff_raw) + 1e-6)
    return {"a": float(a), "b": float(b), "c": midpoint, "d": coeff}


def _init_hill_product(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mean = _safe_float(np.nanmean(y), 0.0) if y.size else 0.0
    span = _safe_float(np.nanmax(y) - np.nanmin(y), 0.0) if y.size else 0.0
    if span <= 1e-6:
        span = 0.0
    amp = float(np.sqrt(span)) if span > 0.0 else 0.0
    midpoint = _safe_float(np.nanmedian(x), 1.0) if x.size else 1.0
    midpoint = max(abs(midpoint), 1e-3)
    coeff = 2.0
    return np.array(
        [
            mean,
            amp,
            _softplus_inv(midpoint),
            _softplus_inv(coeff),
            amp,
            _softplus_inv(midpoint),
            _softplus_inv(coeff),
        ],
        dtype=np.float32,
    )


def _predict_hill_product(params: jnp.ndarray, x: jnp.ndarray) -> jnp.ndarray:
    a, b, mid1_raw, coeff1_raw, e, mid2_raw, coeff2_raw = params
    mid1 = jnn.softplus(mid1_raw) + 1e-6
    coeff1 = jnn.softplus(coeff1_raw) + 1e-6
    mid2 = jnn.softplus(mid2_raw) + 1e-6
    coeff2 = jnn.softplus(coeff2_raw) + 1e-6
    return a + (b * hill(x, mid1, coeff1) * (1-(e * hill(x, mid2, coeff2))))


def _extract_hill_product(params: np.ndarray) -> Dict[str, float]:
    params = np.asarray(params, dtype=np.float32)
    a, b, mid1_raw, coeff1_raw, e, mid2_raw, coeff2_raw = params
    mid1 = float(_softplus_np(mid1_raw) + 1e-6)
    coeff1 = float(_softplus_np(coeff1_raw) + 1e-6)
    mid2 = float(_softplus_np(mid2_raw) + 1e-6)
    coeff2 = float(_softplus_np(coeff2_raw) + 1e-6)
    return {
        "a": float(a),
        "b": float(b),
        "c": mid1,
        "d": coeff1,
        "e": float(e),
        "f": mid2,
        "g": coeff2,
    }


_PARAMETRIC_FORMS: Dict[str, _ParametricForm] = {
    "constant": _ParametricForm(
        name="constant",
        param_names=("a",),
        expression_template="({a})",
        init_fn=_init_constant,
        predict_fn=_predict_constant,
        extract_fn=_extract_constant,
    ),
    "hill": _ParametricForm(
        name="hill",
        param_names=("a", "b", "c", "d"),
        expression_template="({a} + ({b} * hill({x}, {c}, {d})))",
        init_fn=_init_hill,
        predict_fn=_predict_hill,
        extract_fn=_extract_hill,
    ),
    "hill_product": _ParametricForm(
        name="hill_product",
        param_names=("a", "b", "c", "d", "e", "f", "g"),
        expression_template="({a} + ({b} * hill({x}, {c}, {d}) * (1-({e} * hill({x}, {f}, {g})))))",
        init_fn=_init_hill_product,
        predict_fn=_predict_hill_product,
        extract_fn=_extract_hill_product,
    ),
}


def _selection_score(
    mse: float,
    sample_count: int,
    param_count: int,
    selection: str,
    complexity_weight: float,
) -> float:
    selection = selection.lower()
    eps = 1e-8
    if selection == "mse":
        return float(mse)
    if selection == "aic":
        return float(sample_count) * float(np.log(mse + eps)) + 2.0 * float(param_count)
    if selection == "bic":
        return float(sample_count) * float(np.log(mse + eps)) + float(param_count) * float(
            np.log(max(sample_count, 1))
        )
    if selection == "mse+penalty":
        return float(mse) + float(complexity_weight) * float(param_count)
    raise ValueError(f"Unknown parametric selection mode '{selection}'.")


def _format_expression(
    template: str,
    var_name: str,
    params: Mapping[str, float],
) -> str:
    formatted = {name: _format_float(value) for name, value in params.items()}
    formatted["x"] = var_name
    return template.format(**formatted)


def fit_parametric(
    X: np.ndarray,
    y: np.ndarray,
    constraints: Optional[Dict[str, Any]] = None,
) -> SymbolicModel:
    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if X_arr.ndim != 2:
        raise ValueError("Parametric fit expects a 2D feature matrix.")
    if X_arr.shape[0] != y_arr.shape[0]:
        raise ValueError("Feature matrix and targets must align on the first axis.")
    if X_arr.shape[1] != 1:
        raise ValueError("Parametric fit currently supports a single input feature.")

    constraints = dict(constraints or {})
    raw_feature_names = constraints.get("feature_names", [f"x{i}" for i in range(X_arr.shape[1])])
    raw_feature_names = [str(name) for name in raw_feature_names]
    if len(raw_feature_names) != X_arr.shape[1]:
        raise ValueError("feature_names length must match number of input features.")
    sanitized_names, alias_map = _sanitize_feature_names(raw_feature_names)

    x_vec = X_arr[:, 0].reshape(-1)
    mask = np.isfinite(x_vec) & np.isfinite(y_arr)
    if np.count_nonzero(mask) < 2:
        raise ValueError("Parametric fit requires at least two finite samples.")
    x_vec = x_vec[mask]
    y_arr = y_arr[mask]

    normalize_targets = bool(constraints.get("normalize_targets", True))
    y_arr, y_offset, y_scale = _normalize_targets(y_arr, normalize_targets)

    forms = constraints.get("forms", ("constant", "hill", "hill_product"))
    form_names = [str(name) for name in forms]
    unknown = [name for name in form_names if name not in _PARAMETRIC_FORMS]
    if unknown:
        raise ValueError(f"Unknown parametric forms requested: {unknown}")

    selection = str(constraints.get("selection", "aic")).lower()
    complexity_weight = float(constraints.get("complexity_weight", 0.0))
    l2_weight = float(constraints.get("l2_weight", 0.0))
    max_iters = int(constraints.get("max_iters", 300))
    learning_rate = float(constraints.get("learning_rate", 0.05))
    if max_iters < 0:
        raise ValueError("max_iters must be non-negative.")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive.")

    x_j = jnp.asarray(x_vec, dtype=jnp.float32)
    y_j = jnp.asarray(y_arr, dtype=jnp.float32)

    forms_list = [_PARAMETRIC_FORMS[name] for name in form_names]
    if not forms_list:
        raise RuntimeError("Parametric fitting failed to evaluate any forms.")
    max_param_count = max(len(form.param_names) for form in forms_list)
    params_init = np.zeros((len(forms_list), max_param_count), dtype=np.float32)
    masks = np.zeros_like(params_init)
    param_counts: list[int] = []
    for idx, form in enumerate(forms_list):
        init = np.asarray(form.init_fn(x_vec, y_arr), dtype=np.float32)
        count = len(form.param_names)
        param_counts.append(count)
        params_init[idx, :count] = init
        masks[idx, :count] = 1.0

    params = jnp.asarray(params_init, dtype=jnp.float32)
    masks_j = jnp.asarray(masks, dtype=jnp.float32)
    form_indices = jnp.arange(len(forms_list), dtype=jnp.int32)

    predict_fns = []
    for form in forms_list:
        count = len(form.param_names)

        def _predict(
            params: jnp.ndarray,
            x: jnp.ndarray,
            form: _ParametricForm = form,
            count: int = count,
        ) -> jnp.ndarray:
            return form.predict_fn(params[:count], x)

        predict_fns.append(_predict)

    def predict_switch(params: jnp.ndarray, form_idx: jnp.ndarray) -> jnp.ndarray:
        return jax.lax.switch(form_idx, predict_fns, params, x_j)

    def loss_single(
        params_row: jnp.ndarray,
        form_idx: jnp.ndarray,
        mask_row: jnp.ndarray,
    ) -> jnp.ndarray:
        pred = predict_switch(params_row, form_idx)
        resid = pred - y_j
        mse = jnp.mean(resid * resid)
        l2 = jnp.sum((params_row * mask_row) ** 2)
        return mse + l2_weight * l2

    grad_batch = jax.vmap(jax.grad(loss_single), in_axes=(0, 0, 0))

    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    def step(
        _: int,
        state: tuple[jnp.ndarray, optax.OptState],
    ) -> tuple[jnp.ndarray, optax.OptState]:
        params, opt_state = state
        grads = grad_batch(params, form_indices, masks_j)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state

    if max_iters > 0:
        params, opt_state = jax.lax.fori_loop(0, max_iters, step, (params, opt_state))

    preds = jax.vmap(predict_switch, in_axes=(0, 0))(params, form_indices)
    mse = jnp.mean((preds - y_j) ** 2, axis=1)
    params_np = np.asarray(jax.device_get(params))
    mse_norm_np = np.asarray(jax.device_get(mse))
    mse_scale = float(y_scale)
    mse_np = mse_norm_np * (mse_scale**2)

    best_form: Optional[_ParametricForm] = None
    best_params: Optional[np.ndarray] = None
    best_mse = float("inf")
    best_mse_norm = float("inf")
    best_score = float("inf")
    for idx, form in enumerate(forms_list):
        mse_val = float(mse_np[idx])
        score = _selection_score(mse_val, x_vec.shape[0], param_counts[idx], selection, complexity_weight)
        if score < best_score:
            best_form = form
            best_params = params_np[idx, : param_counts[idx]]
            best_mse = mse_val
            best_mse_norm = float(mse_norm_np[idx])
            best_score = score

    if best_form is None or best_params is None:
        raise RuntimeError("Parametric fitting failed to evaluate any forms.")

    if normalize_targets:
        best_params = _rescale_parametric_params(best_form, best_params, y_offset, y_scale)

    param_values = best_form.extract_fn(best_params)
    sanitized_var = sanitized_names[0]
    expression_sanitized = _format_expression(
        best_form.expression_template,
        sanitized_var,
        param_values,
    )
    expression = expression_sanitized
    for sanitized, original in sorted(alias_map.items(), key=lambda item: -len(item[0])):
        expression = expression.replace(sanitized, original)

    params_out = {
        "backend": "parametric_optax",
        "form": best_form.name,
        "param_names": list(best_form.param_names),
        "param_values": {k: float(v) for k, v in param_values.items()},
        "raw_params": best_params.astype(np.float32).tolist(),
        "mse": float(best_mse),
        "mse_normalized": float(best_mse_norm),
        "selection": selection,
        "selection_score": float(best_score),
        "l2_weight": float(l2_weight),
        "learning_rate": float(learning_rate),
        "max_iters": int(max_iters),
        "normalize_targets": bool(normalize_targets),
        "target_offset": float(y_offset),
        "target_scale": float(y_scale),
        "feature_aliases": alias_map,
        "sanitized_feature_names": list(sanitized_names),
        "raw_feature_names": raw_feature_names,
        "expression_sanitized": expression_sanitized,
    }
    return SymbolicModel(expression=expression, params=params_out, score=float(best_score))


def fit_parametric_profiles(
    profiles: Mapping[str, PolicyProfile],
    *,
    obs_feature_name: str = "obs[0]",
    forms: Optional[Sequence[str]] = None,
    selection: str = "aic",
    complexity_weight: float = 0.0,
    l2_weight: float = 0.0,
    learning_rate: float = 0.05,
    max_iters: int = 300,
    normalize_targets: bool = True,
) -> Dict[str, SymbolicModel]:
    constraints: Dict[str, Any] = {
        "feature_names": [obs_feature_name],
        "selection": selection,
        "complexity_weight": complexity_weight,
        "l2_weight": l2_weight,
        "learning_rate": learning_rate,
        "max_iters": max_iters,
        "normalize_targets": normalize_targets,
    }
    if forms is not None:
        constraints["forms"] = list(forms)
    return fit_symbolic_profiles(
        profiles,
        obs_feature_name=obs_feature_name,
        constraints=constraints,
        fit_fn=fit_parametric,
    )


def parametric_policy_from_run(
    run_dir_or_artifact_dir: PathLike,
    *,
    type_name: Optional[str] = None,
    episodes: Optional[int] = None,
    max_steps: Optional[int] = None,
    obs_points: int = DEFAULT_OBS_POINTS,
    seed: Optional[int] = None,
    obs_feature_name: str = "obs[0]",
    forms: Optional[Sequence[str]] = None,
    selection: str = "aic",
    complexity_weight: float = 0.0,
    l2_weight: float = 0.0,
    learning_rate: float = 0.05,
    max_iters: int = 300,
    normalize_targets: bool = True,
    exp_cfg_override: Optional[Callable[[Any], None]] = None,
    lifecycle_probability_mode: str = "raw",
) -> SymbolicPolicyResult:
    constraints: Dict[str, Any] = {
        "feature_names": [obs_feature_name],
        "selection": selection,
        "complexity_weight": complexity_weight,
        "l2_weight": l2_weight,
        "learning_rate": learning_rate,
        "max_iters": max_iters,
        "normalize_targets": normalize_targets,
    }
    if forms is not None:
        constraints["forms"] = list(forms)

    return symbolic_policy_from_run(
        run_dir_or_artifact_dir,
        type_name=type_name,
        episodes=episodes,
        max_steps=max_steps,
        obs_points=obs_points,
        seed=seed,
        constraints=constraints,
        fit_fn=fit_parametric,
        exp_cfg_override=exp_cfg_override,
        lifecycle_probability_mode=lifecycle_probability_mode,
    )


def fit_symbolic_profiles(
    profiles: Mapping[str, PolicyProfile],
    *,
    obs_feature_name: str = "obs[0]",
    constraints: Optional[Dict[str, Any]] = None,
    fit_fn: Callable[[np.ndarray, np.ndarray, Optional[Dict[str, Any]]], SymbolicModel],
) -> Dict[str, SymbolicModel]:
    """Fit each profile with the supplied fitter. For built-in forms use fit_parametric_profiles."""
    results: Dict[str, SymbolicModel] = {}
    for name, profile in profiles.items():
        obs_values = np.asarray(profile.obs_values, dtype=np.float64).reshape(-1, 1)
        action_values = np.asarray(profile.action_values, dtype=np.float64).reshape(-1)
        fit_constraints = dict(constraints or {})
        fit_constraints.setdefault("feature_names", [obs_feature_name])
        results[name] = fit_fn(obs_values, action_values, constraints=fit_constraints)
    return results


def symbolic_policy_from_run(
    run_dir_or_artifact_dir: PathLike,
    *,
    type_name: Optional[str] = None,
    episodes: Optional[int] = None,
    max_steps: Optional[int] = None,
    obs_points: int = DEFAULT_OBS_POINTS,
    seed: Optional[int] = None,
    constraints: Optional[Dict[str, Any]] = None,
    fit_fn: Callable[[np.ndarray, np.ndarray, Optional[Dict[str, Any]]], SymbolicModel],
    exp_cfg_override: Optional[Callable[[Any], None]] = None,
    lifecycle_probability_mode: str = "raw",
) -> SymbolicPolicyResult:
    """Fit run profiles with the supplied fitter. For built-in forms use parametric_policy_from_run."""
    result = evaluate_policy_profiles(
        run_dir_or_artifact_dir,
        type_name=type_name,
        episodes=episodes,
        max_steps=max_steps,
        obs_points=obs_points,
        seed=seed,
        exp_cfg_override=exp_cfg_override,
        lifecycle_probability_mode=lifecycle_probability_mode,
    )

    models = fit_symbolic_profiles(
        result.profiles,
        obs_feature_name="obs[0]",
        constraints=constraints,
        fit_fn=fit_fn,
    )

    updated_profiles = {
        name: PolicyProfile(
            action_name=profile.action_name,
            obs_values=profile.obs_values,
            action_values=profile.action_values,
            symbolic_model=models.get(name),
        )
        for name, profile in result.profiles.items()
    }

    return SymbolicPolicyResult(
        run_dir=result.run_dir,
        type_name=result.type_name,
        profiles=updated_profiles,
        input_stats=result.input_stats,
    )


__all__ = [
    "DEFAULT_OBS_POINTS",
    "PolicyProfile",
    "SymbolicPolicyAdapter",
    "SymbolicPolicyResult",
    "evaluate_policy_profiles",
    "fit_parametric",
    "fit_parametric_profiles",
    "fit_symbolic_profiles",
    "parametric_policy_from_run",
    "symbolic_policy_from_run",
]
