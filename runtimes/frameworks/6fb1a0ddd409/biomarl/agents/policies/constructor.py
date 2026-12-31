# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, Optional


DEFAULT_POLICY_KIND = "generic"
BIOPOLICY_KINDS = frozenset({"biopolicy", "bio"})
GENERIC_POLICY_KINDS = frozenset({"genericpolicy", "generic"})

BIOPOLICY_ALLOWED_PARAMS = (
    "rate_cap",
    "production_cap",
    "decay_cap",
    "secreted_release_cap",
    "endocytosis_cap",
    "n1_hidden",
    "n2_hidden",
    "n3_hidden",
    "n4_hidden",
    "n5_hidden",
    "value_hidden",
    "vmax",
    "activation_mode",
)
GENERIC_ALLOWED_PARAMS = (
    "rate_mu_bias_init",
    "rate_logstd_init",
    "rate_cap",
    "production_cap",
    "decay_cap",
    "secreted_release_cap",
    "endocytosis_cap",
    "policy_hidden",
    "value_hidden",
    "vmax",
    "rec_activation_hidden",
    "receptor_gate",
    "activation_mode",
    "compute_dtype",
    "dot_precision",
)
BIOPOLICY_SEQUENCE_KEYS = (
    "n1_hidden",
    "n2_hidden",
    "n3_hidden",
    "n4_hidden",
    "n5_hidden",
    "value_hidden",
)
GENERIC_SEQUENCE_KEYS = ("policy_hidden", "value_hidden", "rec_activation_hidden")


def _coerce_policy_cfg(
    policy_cfg: Optional[Any] = None,
    *,
    kind: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> tuple[str, Dict[str, Any]]:
    if policy_cfg is not None:
        if isinstance(policy_cfg, Mapping):
            cfg_kind = policy_cfg.get("kind", DEFAULT_POLICY_KIND)
            cfg_params = policy_cfg.get("params", {}) or {}
        else:
            cfg_kind = getattr(policy_cfg, "kind", DEFAULT_POLICY_KIND)
            cfg_params = getattr(policy_cfg, "params", {}) or {}
    else:
        cfg_kind = kind or DEFAULT_POLICY_KIND
        cfg_params = params or {}

    return str(cfg_kind or DEFAULT_POLICY_KIND), dict(cfg_params)


def prepare_policy_params(
    params: Mapping[str, Any],
    allowed: Iterable[str],
    sequence_keys: Iterable[str],
    policy_kind: str,
) -> Dict[str, Any]:
    allowed_set = set(allowed)
    unknown = set(params) - allowed_set
    if unknown:
        raise ValueError(f"Unknown {policy_kind} policy parameter(s): {sorted(unknown)}")

    sequence_key_set = set(sequence_keys)
    prepared: Dict[str, Any] = {}
    for key, value in params.items():
        if key in sequence_key_set and value is not None:
            if isinstance(value, (list, tuple)):
                prepared[key] = tuple(value)
            else:
                prepared[key] = (value,)
        else:
            prepared[key] = value
    return prepared


def _resolved_cap(
    prepared: Mapping[str, Any],
    ts: Any,
    name: str,
    fallback: float,
) -> float:
    if name in prepared and prepared[name] is not None:
        return float(prepared[name])
    return float(getattr(ts, name, fallback))


def build_policy_ctor(
    policy_cfg: Optional[Any] = None,
    *,
    kind: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> Callable[[Any, str], Any]:
    resolved_kind, resolved_params = _coerce_policy_cfg(policy_cfg, kind=kind, params=params)
    normalized_kind = (resolved_kind or DEFAULT_POLICY_KIND).lower()

    if normalized_kind in BIOPOLICY_KINDS:
        from biomarl.agents.policies.biopolicy import BioPolicy
        from biomarl.agents.policies.blocks import renewal_step_count

        prepared = prepare_policy_params(
            resolved_params,
            allowed=BIOPOLICY_ALLOWED_PARAMS,
            sequence_keys=BIOPOLICY_SEQUENCE_KEYS,
            policy_kind="BioPolicy",
        )

        def _ctor(env, type_name: str):
            ts = env.type_static[type_name]
            if bool(getattr(ts, "has_policy_mutation", False)):
                raise ValueError(
                    f"Type '{type_name}' enables perturbations.mutations.policy_mutation, "
                    "which requires `policy.kind=generic`."
                )
            dims = dict(ts.action_dims)
            move_dim = dims.get("vel", 0)
            birth_renewal_steps = renewal_step_count(
                refractory_time=float(getattr(ts, "min_division_time", 0.0)),
                step_duration=float(getattr(ts, "step_duration", 1.0)),
            )
            kwargs = {
                "dims": dims,
                "tf_dim": ts.tf_dim,
                "rec_dim": ts.R,
                "move_dim": move_dim,
                "spatial_dim": ts.D,
                "pop_feat_dim": getattr(env, "population_feature_dim", 0),
                "birth_renewal_steps": birth_renewal_steps,
                "differentiate_child_types": tuple(getattr(ts, "differentiate_child_types", ())),
            }
            kwargs.update(prepared)
            kwargs["vmax"] = float(ts.vmax)
            fallback_cap = float(kwargs.get("rate_cap", 10.0))
            kwargs["production_cap"] = _resolved_cap(prepared, ts, "production_cap", fallback_cap)
            kwargs["decay_cap"] = _resolved_cap(prepared, ts, "decay_cap", fallback_cap)
            kwargs["secreted_release_cap"] = _resolved_cap(prepared, ts, "secreted_release_cap", fallback_cap)
            kwargs["endocytosis_cap"] = _resolved_cap(prepared, ts, "endocytosis_cap", fallback_cap)
            if move_dim and getattr(ts, "so2_layout", None):
                raise ValueError(f"Type '{type_name}' uses SO(2) steering, which requires GenericPolicy")
            return BioPolicy(**kwargs)

        return _ctor

    if normalized_kind in GENERIC_POLICY_KINDS:
        from biomarl.agents.policies.biopolicy import (
            GenericPolicy,
            resolve_generic_compute_dtype,
            resolve_generic_dot_precision,
        )
        from biomarl.agents.policies.blocks import renewal_step_count

        prepared = prepare_policy_params(
            resolved_params,
            allowed=GENERIC_ALLOWED_PARAMS,
            sequence_keys=GENERIC_SEQUENCE_KEYS,
            policy_kind="GenericPolicy",
        )
        if "compute_dtype" in prepared:
            resolve_generic_compute_dtype(prepared["compute_dtype"])
        if "dot_precision" in prepared:
            resolve_generic_dot_precision(prepared["dot_precision"])

        def _ctor(env, type_name: str):
            ts = env.type_static[type_name]
            dims = dict(ts.action_dims)
            move_dim = dims.get("vel", 0)
            birth_renewal_steps = renewal_step_count(
                refractory_time=float(getattr(ts, "min_division_time", 0.0)),
                step_duration=float(getattr(ts, "step_duration", 1.0)),
            )
            kwargs = {
                "dims": dims,
                "tf_dim": ts.tf_dim,
                "rec_dim": ts.R,
                "move_dim": move_dim,
                "spatial_dim": ts.D,
                "tf_update_alpha": float(getattr(ts, "tf_update_alpha", 0.0)),
                "rec_activation_hidden": (32, 32),
                "birth_renewal_steps": birth_renewal_steps,
                "differentiate_child_types": tuple(getattr(ts, "differentiate_child_types", ())),
            }
            kwargs.update(prepared)
            kwargs["vmax"] = float(ts.vmax)
            fallback_cap = float(kwargs.get("rate_cap", 10.0))
            kwargs["production_cap"] = _resolved_cap(prepared, ts, "production_cap", fallback_cap)
            kwargs["decay_cap"] = _resolved_cap(prepared, ts, "decay_cap", fallback_cap)
            kwargs["secreted_release_cap"] = _resolved_cap(prepared, ts, "secreted_release_cap", fallback_cap)
            kwargs["endocytosis_cap"] = _resolved_cap(prepared, ts, "endocytosis_cap", fallback_cap)
            if bool(getattr(ts, "has_policy_mutation", False)) and len(tuple(kwargs.get("policy_hidden", (256, 256)))) == 0:
                raise ValueError(
                    f"Type '{type_name}' enables perturbations.mutations.policy_mutation, "
                    "but GenericPolicy.policy_hidden is empty."
                )
            if move_dim and getattr(ts, "so2_layout", None):
                kwargs["steering_layout"] = ts.so2_layout
            return GenericPolicy(**kwargs)

        return _ctor

    raise ValueError(
        f"Unsupported policy kind '{resolved_kind}'. Expected one of "
        f"{sorted(BIOPOLICY_KINDS | GENERIC_POLICY_KINDS)}."
    )


def instantiate_policy(
    env: Any,
    type_name: str,
    policy_cfg: Optional[Any] = None,
    *,
    kind: Optional[str] = None,
    params: Optional[Mapping[str, Any]] = None,
) -> Any:
    return build_policy_ctor(policy_cfg, kind=kind, params=params)(env, type_name)
