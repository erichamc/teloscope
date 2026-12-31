# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Helpers for probing trained policies from saved run artifacts.

This module is intentionally lightweight so it can be imported from a Jupyter
notebook without pulling in the heavier analysis scripts.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import freeze, unfreeze

from biomarl.agents.policies import packer
from biomarl.agents.policies.constructor import DEFAULT_POLICY_KIND, build_policy_ctor
from biomarl.agents.policies.biopolicy import BioPolicy, GenericPolicy
from biomarl.agents.policies.blocks import scaled_partial_identity
from biomarl.analysis.adapters import BioPolicyAdapter, GenericPolicyAdapter, PolicyAdapter
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.registry import RewardRegistry
from biomarl.train.mappo import (
    configure_generic_policy_for_mappo,
    generic_policy_params_for_training,
)
from biomarl.utils.io import TrainingArtifact, load_training_artifact


PathLike = Union[str, Path]


def resolve_artifact_dir(run_dir_or_artifact_dir: PathLike) -> Path:
    """Return the artifact directory containing `metadata.json`.

    Supports passing:
      - an artifact directory directly, or
      - a W&B run directory like `wandb/run-...`, which contains `files/artifacts/*/metadata.json`.
    """

    base = Path(run_dir_or_artifact_dir)
    if not base.exists():
        raise FileNotFoundError(f"Path does not exist: {base}")

    if (base / "metadata.json").exists():
        return base

    artifact_root = base / "files" / "artifacts"
    if artifact_root.exists():
        metas = sorted(artifact_root.glob("*/metadata.json"))
        if metas:
            return metas[0].parent

    raise FileNotFoundError(
        "Could not find an artifact directory. "
        "Expected either `<path>/metadata.json` or `<wandb_run>/files/artifacts/*/metadata.json`."
    )


def load_artifact(
    run_dir_or_artifact_dir: PathLike,
    *,
    load_params: bool = True,
    reward_registry: RewardRegistry | None = None,
) -> TrainingArtifact:
    artifact_dir = resolve_artifact_dir(run_dir_or_artifact_dir)
    return load_training_artifact(
        artifact_dir,
        load_params=load_params,
        load_train_state=False,
        reward_registry=reward_registry,
    )


def _as_tuple(values: Any, *, default: Sequence[int]) -> Tuple[int, ...]:
    if values is None:
        values = default
    if isinstance(values, np.ndarray):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        return tuple(int(v) for v in values)
    return (int(values),)


def _build_generic_adapter(ts, dims: Dict[str, int], move_dim: int, params: Mapping[str, Any]) -> GenericPolicyAdapter:
    rate_cap = float(params.get("rate_cap", 10.0))
    policy_hidden = _as_tuple(params.get("policy_hidden"), default=(256, 256))
    rec_hidden = _as_tuple(params.get("rec_activation_hidden"), default=(32, 32))
    value_hidden = _as_tuple(params.get("value_hidden"), default=(128, 128))
    activation_mode = str(params.get("activation_mode", "mlp")).lower()
    if activation_mode not in {"mlp", "sigmoid", "hill"}:
        activation_mode = "mlp"
    receptor_gate = bool(params.get("receptor_gate", False))
    policy = GenericPolicy(
        dims=dims,
        tf_dim=int(ts.tf_dim),
        rec_dim=int(ts.R),
        move_dim=move_dim,
        spatial_dim=int(ts.D),
        activation_mode=activation_mode,
        receptor_gate=receptor_gate,
        rate_cap=rate_cap,
        rec_activation_hidden=rec_hidden,
        policy_hidden=policy_hidden,
        value_hidden=value_hidden,
        production_cap=float(getattr(ts, "production_cap", rate_cap)),
        decay_cap=float(getattr(ts, "decay_cap", rate_cap)),
        secreted_release_cap=float(getattr(ts, "secreted_release_cap", rate_cap)),
        endocytosis_cap=float(getattr(ts, "endocytosis_cap", rate_cap)),
        vmax=float(ts.vmax),
        tf_update_alpha=float(getattr(ts, "tf_update_alpha", 0.0)),
        differentiate_child_types=tuple(getattr(ts, "differentiate_child_types", ())),
        compute_dtype=str(params.get("compute_dtype", "fp32")),
        dot_precision=str(params.get("dot_precision", "highest")),
    )
    return GenericPolicyAdapter(policy)


def _build_bio_adapter(env: BioMAREnv, ts, dims: Dict[str, int], move_dim: int, params: Mapping[str, Any]) -> BioPolicyAdapter:
    rate_cap = float(params.get("rate_cap", 10.0))
    policy = BioPolicy(
        dims=dims,
        tf_dim=int(ts.tf_dim),
        rec_dim=int(ts.R),
        move_dim=move_dim,
        spatial_dim=int(ts.D),
        pop_feat_dim=getattr(env, "population_feature_dim", 0),
        rate_cap=rate_cap,
        differentiate_child_types=tuple(getattr(ts, "differentiate_child_types", ())),
        n1_hidden=_as_tuple(params.get("n1_hidden"), default=(256, 256)),
        n2_hidden=_as_tuple(params.get("n2_hidden"), default=(128, 128)),
        n3_hidden=_as_tuple(params.get("n3_hidden"), default=(256, 256)),
        n4_hidden=_as_tuple(params.get("n4_hidden"), default=(128, 128)),
        n5_hidden=_as_tuple(params.get("n5_hidden"), default=(16, 16)),
        value_hidden=_as_tuple(params.get("value_hidden"), default=(128, 128)),
        production_cap=float(getattr(ts, "production_cap", rate_cap)),
        decay_cap=float(getattr(ts, "decay_cap", rate_cap)),
        secreted_release_cap=float(getattr(ts, "secreted_release_cap", rate_cap)),
        endocytosis_cap=float(getattr(ts, "endocytosis_cap", rate_cap)),
        vmax=float(ts.vmax),
    )
    return BioPolicyAdapter(policy)


def _cast_policy_tree_to_float32(tree: Any) -> Any:
    def _cast(value: Any) -> Any:
        dtype = getattr(value, "dtype", None)
        if dtype is not None and np.issubdtype(dtype, np.floating):
            return jnp.asarray(value, dtype=jnp.float32)
        return value

    return jax.tree_util.tree_map(_cast, tree)


def _patch_params_for_adapter(
    params: Any,
    ts,
    policy_kind: str,
    policy_params: Optional[Mapping[str, Any]] = None,
) -> Any:
    """Apply minimal compatibility patches to saved parameters."""
    if policy_kind != "generic":
        return params

    def _dense_output_dim(block: Any) -> Optional[int]:
        if not isinstance(block, Mapping):
            return None
        bias = block.get("bias")
        if bias is not None:
            bias_arr = np.asarray(bias)
            if bias_arr.ndim >= 1:
                return int(bias_arr.shape[-1])
        kernel = block.get("kernel")
        if kernel is not None:
            kernel_arr = np.asarray(kernel)
            if kernel_arr.ndim >= 2:
                return int(kernel_arr.shape[-1])
        return None

    def _ensure_logstd_param(
        params_tree: Dict[str, Any],
        *,
        logstd_key: str,
        head_key: str,
        default: float = -1.0,
    ) -> None:
        if logstd_key in params_tree:
            return
        out_dim = _dense_output_dim(params_tree.get(head_key))
        if out_dim is None or out_dim <= 0:
            return
        params_tree[logstd_key] = np.full((out_dim,), default, dtype=np.float32)

    params = _cast_policy_tree_to_float32(params)
    params_mut = unfreeze(params)
    n2_block = params_mut.get("n2")
    if n2_block is not None and "obs_passthrough" not in n2_block:
        obs_dim = len(ts.obs_spec)
        spatial_dim = ts.D if ts.D > 0 else 1
        out_dim = ts.R * spatial_dim
        if obs_dim > 0 and out_dim > 0:
            kernel_shape = (obs_dim, out_dim)
            kernel = scaled_partial_identity(scale=4.0)(
                jax.random.PRNGKey(0),
                kernel_shape,
                dtype=jnp.float32,
            )
            n2_block["obs_passthrough"] = {"kernel": np.asarray(kernel, dtype=np.float32)}
            params_mut["n2"] = n2_block

    activation_mode = str((policy_params or {}).get("activation_mode", "mlp")).lower()
    if activation_mode in {"sigmoid", "hill"} and isinstance(n2_block, Mapping):
        block_mut = dict(n2_block)
        rec_dim = int(getattr(ts, "R", 0) or 0)
        if rec_dim > 0 and "hill_slope" not in block_mut:
            block_mut["hill_slope"] = np.full((rec_dim,), 4.0, dtype=np.float32)
        if activation_mode == "sigmoid":
            if rec_dim > 0 and "hill_midpoint" not in block_mut:
                block_mut["hill_midpoint"] = np.full((rec_dim,), 0.5, dtype=np.float32)
        else:
            if "hill_log_K" not in block_mut:
                if "hill_midpoint" in block_mut:
                    legacy_mid = np.asarray(block_mut["hill_midpoint"], dtype=np.float32)
                    legacy_k = np.maximum(np.log1p(np.exp(legacy_mid)), 1e-6)
                    block_mut["hill_log_K"] = np.log(legacy_k).astype(np.float32, copy=False)
                elif rec_dim > 0:
                    init_mid = np.full((rec_dim,), 0.5, dtype=np.float32)
                    init_k = np.maximum(np.log1p(np.exp(init_mid)), 1e-6)
                    block_mut["hill_log_K"] = np.log(init_k).astype(np.float32, copy=False)
        params_mut["n2"] = block_mut

    _ensure_logstd_param(params_mut, logstd_key="rates_logstd", head_key="rates_mu")
    _ensure_logstd_param(params_mut, logstd_key="endo_logstd", head_key="endo_mu")
    _ensure_logstd_param(params_mut, logstd_key="move_logstd", head_key="move_mu")
    _ensure_logstd_param(params_mut, logstd_key="tf_dt_logstd", head_key="tf_dt_mu")
    _ensure_logstd_param(params_mut, logstd_key="tf_sigma_logstd", head_key="tf_sigma_mu")
    return freeze(params_mut)


def prepare_env_and_adapters(
    artifact: TrainingArtifact,
    *,
    exp_cfg_override: Optional[Callable[[Any], None]] = None,
    reward_registry: RewardRegistry | None = None,
) -> Tuple[BioMAREnv, Dict[str, PolicyAdapter], Dict[str, Any], Dict[str, Tuple[Dict[str, int], int]], Mapping[str, Any]]:
    """Instantiate env, per-type adapters, and patched params from an artifact."""
    exp_cfg = copy.deepcopy(artifact.experiment_config)
    if exp_cfg_override is not None:
        exp_cfg_override(exp_cfg)

    policy_meta = artifact.metadata.get("extra", {}).get("policy", {}) or {}
    policy_kind = str(policy_meta.get("kind", DEFAULT_POLICY_KIND)).lower()
    policy_params = policy_meta.get("params") or {}
    if policy_kind in {"generic", "genericpolicy"}:
        policy_params = generic_policy_params_for_training(
            artifact.training_config,
            policy_params,
        )
    resolved_biophysics = None
    if exp_cfg_override is None:
        resolved_biophysics = artifact.metadata.get("extra", {}).get("biophysics", {}).get("resolved")
    env = BioMAREnv(
        exp_cfg,
        policy_params=policy_params,
        resolved_biophysics=resolved_biophysics,
        reward_registry=reward_registry,
    )
    params_by_type = artifact.params_by_type
    if not params_by_type:
        raise ValueError("Artifact is missing saved parameters.")

    adapters: Dict[str, PolicyAdapter] = {}
    patched_params: Dict[str, Any] = {}
    dims_meta: Dict[str, Tuple[Dict[str, int], int]] = {}
    policy_ctor = build_policy_ctor(kind=policy_kind, params=policy_params)

    for type_name in env.types:
        ts = env.type_static[type_name]
        dims = {key: int(val) for key, val in ts.action_dims.items()}
        move_dim = int(dims.get("vel", 0))
        dims_meta[type_name] = (dims, move_dim)
        policy = policy_ctor(env, type_name)
        if not isinstance(policy, GenericPolicy):
            raise TypeError(
                "Analysis policy bootstrap only supports GenericPolicy artifacts; "
                f"type '{type_name}' resolved to '{type(policy).__name__}'."
            )
        if str(getattr(artifact.training_config, "algorithm", "mappo")).lower() == "mappo":
            policy = configure_generic_policy_for_mappo(
                policy,
                artifact.training_config,
            )
        adapter = GenericPolicyAdapter(
            policy,
            individual_critic_input_profile=getattr(
                artifact.training_config,
                "individual_critic_input_profile",
                "existing",
            ),
        )

        params = params_by_type.get(type_name)
        if params is None:
            raise KeyError(f"No parameters found for agent type '{type_name}'.")
        patched_params[type_name] = _patch_params_for_adapter(
            params,
            ts,
            policy_kind,
            policy_params=policy_params,
        )
        adapters[type_name] = adapter

    return env, adapters, patched_params, dims_meta, policy_meta


def _rate_names_for_mu(dims: Mapping[str, int]) -> Tuple[str, ...]:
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
    return tuple(ordered + extras)


def packed_action_labels(
    dims: Mapping[str, int],
    move_dim: int,
    *,
    differentiate_child_types: Sequence[str] = (),
) -> Tuple[str, ...]:
    labels = []
    for key in packer.RATE_ORDER:
        width = int(dims.get(key, 0))
        for i in range(width):
            labels.append(f"{key}[{i}]")
    if int(dims.get("p_birth", 0)) > 0:
        labels.append("p_birth")
    if int(dims.get("p_differentiate", 0)) > 0:
        width = int(dims.get("p_differentiate", 0))
        child_types = tuple(differentiate_child_types)
        for i in range(width):
            if i < len(child_types):
                labels.append(f"p_differentiate[{child_types[i]}]")
            else:
                labels.append(f"p_differentiate[{i}]")
    if int(dims.get("p_die", 0)) > 0:
        labels.append("p_die")
    for i in range(int(move_dim)):
        labels.append(f"vel[{i}]")
    return tuple(labels)


def _deterministic_rate_from_mu(mu: jnp.ndarray, *, rate_cap: Any, mode: str) -> jnp.ndarray:
    mu32 = jnp.asarray(mu, dtype=jnp.float32)
    cap32 = jnp.asarray(rate_cap, dtype=jnp.float32)
    if mode == "lognormal":
        out = jnp.exp(mu32)
    elif mode == "logistic_normal":
        out = cap32 * jax.nn.sigmoid(mu32)
    else:
        raise ValueError(f"Unknown rate mode '{mode}'")
    if np.all(np.isfinite(np.asarray(cap32))):
        out = jnp.clip(out, 0.0, cap32)
    return out.astype(jnp.float32)


def _complete_deterministic_components_for_packing(
    components: Mapping[str, np.ndarray],
    dims: Mapping[str, int],
    *,
    batch_size: int,
) -> Dict[str, np.ndarray]:
    """Fill deterministic action components required by the packer.

    PolicyProbe currently reconstructs only the heads needed by most analysis
    code paths. TF-enabled runs still advertise `tf_dt`/`tf_sigma` in their
    action dims, so repacking deterministic components must tolerate those
    heads even when the current probe consumer does not use them.
    """
    completed = {key: np.asarray(value, dtype=np.float32) for key, value in components.items()}
    for key in ("tf_dt", "tf_sigma"):
        width = int(dims.get(key, 0))
        if width > 0 and key not in completed:
            completed[key] = np.zeros((batch_size, width), dtype=np.float32)
    return completed


@dataclass(frozen=True)
class PolicyProbeResult:
    """Outputs from a single policy forward pass."""

    value: np.ndarray  # [B, 1] or [B]
    heads: Dict[str, Any]
    cid: Dict[str, Any]
    deterministic_components: Dict[str, np.ndarray]
    deterministic_packed_action: np.ndarray
    bd_probs: Dict[str, np.ndarray]


class PolicyProbe:
    def __init__(
        self,
        *,
        env: BioMAREnv,
        adapters: Mapping[str, PolicyAdapter],
        params_by_type: Mapping[str, Any],
        dims_meta: Mapping[str, Tuple[Mapping[str, int], int]],
        policy_meta: Mapping[str, Any],
    ):
        self.env = env
        self.adapters = dict(adapters)
        self.params_by_type = dict(params_by_type)
        self.dims_meta = {k: (dict(d), int(m)) for k, (d, m) in dims_meta.items()}
        self.policy_meta = dict(policy_meta)

    @classmethod
    def from_run_dir(cls, run_dir_or_artifact_dir: PathLike) -> "PolicyProbe":
        artifact = load_artifact(run_dir_or_artifact_dir, load_params=True)
        env, adapters, params_by_type, dims_meta, policy_meta = prepare_env_and_adapters(artifact)
        return cls(
            env=env,
            adapters=adapters,
            params_by_type=params_by_type,
            dims_meta=dims_meta,
            policy_meta=policy_meta,
        )

    def sample_inputs_from_reset(
        self,
        *,
        type_name: str,
        agent_index: int = 0,
        seed: int = 0,
    ) -> Dict[str, np.ndarray]:
        key = jax.random.PRNGKey(int(seed))
        _, state = self.env.reset(key)
        obs_pack = self.env._observe_pack(state)
        pop_vec = self.env.population_pack(state) if hasattr(self.env, "population_pack") else None

        obs = np.asarray(jax.device_get(obs_pack[type_name])[int(agent_index)], dtype=np.float32)
        tf = np.asarray(jax.device_get(state.pops[type_name].biochem.tf)[int(agent_index)], dtype=np.float32)
        rec = np.asarray(jax.device_get(state.pops[type_name].biochem.rec)[int(agent_index)], dtype=np.float32)
        population = None if pop_vec is None else np.asarray(jax.device_get(pop_vec), dtype=np.float32)
        return {"obs_vec": obs, "tf": tf, "rec_conc": rec, "population_vec": population}

    def packed_action_labels_for_type(self, type_name: str) -> Tuple[str, ...]:
        dims, move_dim = self.dims_meta[type_name]
        ts = self.env.type_static[type_name]
        return packed_action_labels(
            dims,
            move_dim,
            differentiate_child_types=getattr(ts, "differentiate_child_types", ()),
        )

    def evaluate(
        self,
        *,
        type_name: str,
        obs_vec: Union[np.ndarray, jnp.ndarray, Sequence[float]],
        tf: Union[np.ndarray, jnp.ndarray, Sequence[float]],
        rec_conc: Union[np.ndarray, jnp.ndarray, Sequence[float]],
        population_vec: Optional[Union[np.ndarray, jnp.ndarray, Sequence[float]]] = None,
        batch_axis: bool = False,
    ) -> PolicyProbeResult:
        adapter = self.adapters[type_name]
        params = self.params_by_type[type_name]
        dims, move_dim = self.dims_meta[type_name]

        obs_arr = jnp.asarray(obs_vec, dtype=jnp.float32)
        tf_arr = jnp.asarray(tf, dtype=jnp.float32)
        rec_arr = jnp.asarray(rec_conc, dtype=jnp.float32)
        pop_arr = None if population_vec is None else jnp.asarray(population_vec, dtype=jnp.float32)

        if not batch_axis:
            obs_arr = obs_arr[None, :]
            tf_arr = tf_arr[None, :]
            rec_arr = rec_arr[None, :]

        out = adapter.apply(params, obs_arr, tf_arr, rec_arr, population_vec=pop_arr)
        cid = out["cid"]
        policy = getattr(adapter, "_policy", None)
        if isinstance(policy, BioPolicy):
            rate_mode = "lognormal"
            rate_cap = jnp.asarray(getattr(policy, "_rate_cap_vector", getattr(policy, "rate_cap", 10.0)))
            endocytosis_cap = jnp.asarray(getattr(policy, "_endocytosis_cap", getattr(policy, "rate_cap", 10.0)))
        elif isinstance(policy, GenericPolicy):
            rate_mode = "logistic_normal"
            rate_cap = jnp.asarray(getattr(policy, "_rate_cap_vector", getattr(policy, "rate_cap", 10.0)))
            endocytosis_cap = jnp.asarray(getattr(policy, "_endocytosis_cap", getattr(policy, "rate_cap", 10.0)))
        else:
            raise TypeError(f"Unsupported policy type for adapter: {type(adapter)}")

        deterministic_components: Dict[str, np.ndarray] = {}
        bd_probs: Dict[str, np.ndarray] = {}

        n1_mu = jnp.asarray(cid["n1_mu"], dtype=jnp.float32)
        rate_names = _rate_names_for_mu(dims)
        idx = 0
        for name in rate_names:
            width = int(dims.get(name, 0))
            if width <= 0:
                continue
            mu_slice = n1_mu[:, idx : idx + width]
            deterministic_components[name] = np.asarray(
                jax.device_get(_deterministic_rate_from_mu(mu_slice, rate_cap=rate_cap, mode=rate_mode))
            )
            idx += width

        if int(dims.get("field_endocytosis", 0)) > 0:
            n5_mu = jnp.asarray(cid["n5_mu"], dtype=jnp.float32)
            deterministic_components["field_endocytosis"] = np.asarray(
                jax.device_get(_deterministic_rate_from_mu(n5_mu, rate_cap=endocytosis_cap, mode=rate_mode))
            )

        bd_logits = jnp.asarray(cid["bd_logits"], dtype=jnp.float32)
        bd_idx = 0
        if int(dims.get("p_birth", 0)) > 0:
            logits = bd_logits[:, bd_idx : bd_idx + 1]
            probs = jax.nn.sigmoid(logits)
            bd_probs["p_birth"] = np.asarray(jax.device_get(probs))
            deterministic_components["p_birth"] = np.asarray(jax.device_get((probs >= 0.5).astype(jnp.float32)))
            bd_idx += 1
        if int(dims.get("p_die", 0)) > 0:
            logits = bd_logits[:, bd_idx : bd_idx + 1]
            probs = jax.nn.sigmoid(logits)
            bd_probs["p_die"] = np.asarray(jax.device_get(probs))
            deterministic_components["p_die"] = np.asarray(jax.device_get((probs >= 0.5).astype(jnp.float32)))

        if int(dims.get("p_differentiate", 0)) > 0:
            diff_logits = jnp.asarray(cid["differentiate_logits"], dtype=jnp.float32)
            alpha = jax.nn.softplus(diff_logits) + jnp.asarray(1e-3, dtype=jnp.float32)
            mean = alpha / jnp.sum(alpha, axis=-1, keepdims=True)
            deterministic_components["p_differentiate"] = np.asarray(jax.device_get(mean))

        if move_dim > 0:
            move = cid.get("deterministic_velocity", cid["n4_mu"])
            deterministic_components["vel"] = np.asarray(jax.device_get(move), dtype=np.float32)

        completed_components = _complete_deterministic_components_for_packing(
            deterministic_components,
            dims,
            batch_size=int(obs_arr.shape[0]),
        )
        components_jax = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in completed_components.items()}
        packed_det = packer.pack_actions(components_jax, dict(dims), move_key="vel")

        value = np.asarray(jax.device_get(out["value"]))
        return PolicyProbeResult(
            value=value,
            heads=out.get("heads", {}),
            cid={k: jax.device_get(v) if isinstance(v, jax.Array) else v for k, v in cid.items()},
            deterministic_components=deterministic_components,
            deterministic_packed_action=np.asarray(jax.device_get(packed_det)),
            bd_probs=bd_probs,
        )


__all__ = [
    "PolicyProbe",
    "PolicyProbeResult",
    "load_artifact",
    "prepare_env_and_adapters",
    "packed_action_labels",
    "resolve_artifact_dir",
]
