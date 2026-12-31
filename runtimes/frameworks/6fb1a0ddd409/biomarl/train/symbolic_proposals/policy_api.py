# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Generated module contract, structural validation, and trusted action adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import inspect
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Any, Callable, Mapping
import uuid

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.agents.policies.packer import pack_actions


_NON_IDENTIFIER = re.compile(r"\W+")


def policy_function_name(type_name: str) -> str:
    value = _NON_IDENTIFIER.sub("_", type_name).strip("_") or "cell_type"
    if value[0].isdigit():
        value = f"type_{value}"
    return f"policy_{value}"


def load_policy_module(path: str | Path, *, module_tag: str | None = None) -> ModuleType:
    policy_path = Path(path).expanduser().resolve()
    if not policy_path.is_file():
        raise FileNotFoundError(policy_path)
    name = f"biomarl_symbolic_{module_tag or uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, policy_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot construct module spec for {policy_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _type_interface(interface: Mapping[str, Any], type_name: str) -> Mapping[str, Any]:
    types = interface.get("types")
    if not isinstance(types, Mapping) or type_name not in types:
        raise ValueError(f"Runtime interface does not define type {type_name!r}")
    value = types[type_name]
    if not isinstance(value, Mapping):
        raise ValueError(f"Runtime interface type {type_name!r} is malformed")
    return value


def _head_records(type_interface: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    actions = type_interface.get("actions")
    if not isinstance(actions, Mapping):
        raise ValueError("Type interface is missing actions")
    heads = actions.get("heads", ())
    if not isinstance(heads, list):
        raise ValueError("Type action heads must be a list")
    if not all(isinstance(item, Mapping) for item in heads):
        raise ValueError("Type action-head records must be mappings")
    return tuple(heads)


def _dims(type_interface: Mapping[str, Any]) -> dict[str, int]:
    return {str(item["name"]): int(item["width"]) for item in _head_records(type_interface)}


def _policy_registry(module: ModuleType) -> Mapping[str, Callable[..., Any]]:
    value = getattr(module, "POLICIES", None)
    if not isinstance(value, Mapping):
        raise ValueError("policy module must define a POLICIES mapping")
    return value


def resolve_policy_function(module: ModuleType, type_name: str) -> Callable[..., Any]:
    registry = _policy_registry(module)
    value = registry.get(type_name)
    if not callable(value):
        expected = policy_function_name(type_name)
        raise ValueError(
            f"POLICIES must register callable {type_name!r} (normally {expected})"
        )
    signature = inspect.signature(value)
    parameters = list(signature.parameters.values())
    if len(parameters) != 2 or any(
        item.kind not in {
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        }
        for item in parameters
    ):
        raise ValueError(f"Policy {type_name!r} must have signature (obs, tf)")
    return value


def _neutral_head(
    head: Mapping[str, Any],
    batch_size: int,
    dtype: Any,
) -> jax.Array:
    width = int(head["width"])
    neutral = jnp.asarray(head.get("neutral_values", [0.0] * width), dtype=dtype)
    if neutral.shape != (width,):
        raise ValueError(f"action head {head['name']!r} has malformed neutral values")
    return jnp.broadcast_to(neutral[None, :], (batch_size, width))


def _neutral_named_actions(type_interface: Mapping[str, Any], batch_size: int, dtype: Any) -> dict[str, jax.Array]:
    return {
        str(item["name"]): _neutral_head(item, batch_size, dtype)
        for item in _head_records(type_interface)
    }


def _random_named_actions(
    type_interface: Mapping[str, Any],
    batch_size: int,
    dtype: Any,
    key: jax.Array,
) -> dict[str, jax.Array]:
    heads = _head_records(type_interface)
    keys = jax.random.split(key, max(len(heads), 1))
    result = {}
    for index, item in enumerate(heads):
        name = str(item["name"])
        width = int(item["width"])
        bounds = item.get("bounds", {})
        low = bounds.get("minimum") if isinstance(bounds, Mapping) else None
        high = bounds.get("maximum") if isinstance(bounds, Mapping) else None
        low_value = float(0.0 if low is None else low)
        high_value = float(1.0 if high is None else high)
        if high_value < low_value:
            raise ValueError(f"action head {name!r} has inverted bounds")
        if high_value == low_value:
            result[name] = jnp.full(
                (batch_size, width), low_value, dtype=dtype
            )
        else:
            result[name] = jax.random.uniform(
                keys[index],
                (batch_size, width),
                minval=jnp.asarray(low_value, dtype=dtype),
                maxval=jnp.asarray(high_value, dtype=dtype),
                dtype=dtype,
            )
    return result


def adapt_named_actions(
    outputs: Mapping[str, Any],
    type_interface: Mapping[str, Any],
    *,
    key: jax.Array,
    batch_size: int,
    dtype: Any = jnp.float32,
) -> jax.Array:
    """Validate static keys, realize lifecycle probabilities, and pack actions."""

    if not isinstance(outputs, Mapping):
        raise TypeError("symbolic policy must return a mapping of named action heads")
    heads = _head_records(type_interface)
    known = {str(item["name"]) for item in heads}
    unknown = sorted(set(outputs) - known)
    if unknown:
        raise ValueError(f"symbolic policy returned unknown action heads: {', '.join(unknown)}")
    keys = jax.random.split(key, max(len(heads), 1))
    components: dict[str, jax.Array] = {}
    for index, item in enumerate(heads):
        name = str(item["name"])
        width = int(item["width"])
        raw = outputs.get(name)
        value = (
            _neutral_head(item, batch_size, dtype)
            if raw is None
            else jnp.asarray(raw)
        )
        if value.shape != (batch_size, width):
            raise ValueError(
                f"action head {name!r} has shape {value.shape}, expected {(batch_size, width)}"
            )
        if not jnp.issubdtype(value.dtype, jnp.number):
            raise TypeError(f"action head {name!r} must have a numeric dtype")
        value = value.astype(dtype)
        if name in {"p_birth", "p_die"}:
            probability = jnp.clip(value, 0.0, 1.0)
            value = jax.random.bernoulli(keys[index], probability).astype(dtype)
        elif name == "p_differentiate":
            nonnegative = jnp.maximum(value, 0.0)
            denominator = jnp.sum(nonnegative, axis=-1, keepdims=True)
            neutral = _neutral_head(item, batch_size, dtype)
            value = jnp.where(
                denominator > 0.0,
                nonnegative / jnp.maximum(denominator, 1e-12),
                neutral,
            )
        components[name] = value
    if not heads:
        return jnp.zeros((batch_size, 0), dtype=dtype)
    return pack_actions(components, _dims(type_interface))


def build_symbolic_sampler(
    module: ModuleType | None,
    interface: Mapping[str, Any],
    type_name: str,
    *,
    kind: str = "generated",
    dtype: Any = jnp.float32,
) -> Callable[..., Mapping[str, Any]]:
    type_interface = _type_interface(interface, type_name)
    policy = resolve_policy_function(module, type_name) if kind == "generated" and module else None

    def _one(obs: jax.Array, tf: jax.Array, key: jax.Array) -> jax.Array:
        if kind == "noop":
            named = _neutral_named_actions(type_interface, obs.shape[0], obs.dtype)
        elif kind == "random_valid":
            named = _random_named_actions(type_interface, obs.shape[0], obs.dtype, key)
        else:
            if policy is None:
                raise ValueError("generated sampler requires a loaded policy module")
            # Generated functions are intentionally single-cell. Trusted
            # framework code owns vectorization so generated code never sees
            # multiple cells' dynamic inputs in one invocation.
            named = jax.vmap(policy, in_axes=(0, 0))(obs, tf)
        return adapt_named_actions(
            named,
            type_interface,
            key=key,
            batch_size=obs.shape[0],
            dtype=dtype,
        )

    batched = jax.jit(jax.vmap(_one, in_axes=(0, 0, 0)))

    def _sample(
        _params: Any,
        obs_E: jax.Array,
        tf_E: jax.Array,
        rec_E: jax.Array,
        _pop_vec_E: jax.Array,
        _policy_mutation_E: Any,
        keys_E: jax.Array,
        *_unused: Any,
    ) -> Mapping[str, Any]:
        actions = batched(obs_E, tf_E, keys_E)
        values = jnp.zeros(obs_E.shape[:2], dtype=jnp.float32)
        return {
            "actions": actions,
            "values": values,
            "logp": values,
            "entropy": values,
            "tf_next": tf_E,
            "rec_act": jnp.zeros_like(rec_E),
        }

    return _sample


@dataclass(frozen=True)
class PolicyDiagnostic:
    code: str
    type_name: str | None
    probe: str | None
    message: str


@dataclass(frozen=True)
class PolicyValidationResult:
    status: str
    context_digest: str
    controlled_types: tuple[str, ...]
    probe_batch_sizes: tuple[int, ...]
    require_jit: bool
    diagnostics: tuple[PolicyDiagnostic, ...]
    samples: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "controlled_types": list(self.controlled_types),
            "probe_batch_sizes": list(self.probe_batch_sizes),
            "diagnostics": [asdict(item) for item in self.diagnostics],
        }


def validate_policy_module(
    module: ModuleType,
    interface: Mapping[str, Any],
    *,
    context_digest: str,
    probe_batch_sizes: tuple[int, ...] = (1, 4),
    probe_seed: int = 0,
    require_jit: bool = True,
) -> PolicyValidationResult:
    diagnostics: list[PolicyDiagnostic] = []
    samples: dict[str, Any] = {}
    recorded_digest = getattr(module, "TASK_CONTEXT_DIGEST", None)
    if recorded_digest != context_digest:
        diagnostics.append(
            PolicyDiagnostic(
                code="context_digest_mismatch",
                type_name=None,
                probe=None,
                message=f"TASK_CONTEXT_DIGEST must equal {context_digest!r}",
            )
        )
    controlled_types = tuple(str(item) for item in interface.get("controlled_types", ()))
    for type_index, type_name in enumerate(controlled_types):
        try:
            policy = resolve_policy_function(module, type_name)
        except Exception as exc:
            diagnostics.append(
                PolicyDiagnostic("missing_policy", type_name, None, str(exc))
            )
            continue
        type_interface = _type_interface(interface, type_name)
        obs_shape = tuple(type_interface["observation"]["shape"])
        tf_shape = tuple(type_interface["tf"]["shape"])
        if len(obs_shape) != 1 or len(tf_shape) != 1:
            diagnostics.append(
                PolicyDiagnostic(
                    "malformed_single_cell_interface",
                    type_name,
                    None,
                    "observation and TF policy-input shapes must each be one-dimensional",
                )
            )
            continue
        obs_width = int(obs_shape[0])
        tf_width = int(tf_shape[0])
        for probe_index, batch_size in enumerate(probe_batch_sizes):
            probe_name = f"batch-{batch_size}"
            key = jax.random.PRNGKey(probe_seed + 1009 * type_index + probe_index)
            key_obs, key_tf, key_action = jax.random.split(key, 3)
            obs = jax.random.uniform(key_obs, (batch_size, obs_width), dtype=jnp.float32)
            tf = jax.random.uniform(key_tf, (batch_size, tf_width), dtype=jnp.float32)
            try:
                raw = jax.vmap(policy, in_axes=(0, 0))(obs, tf)
                if not isinstance(raw, Mapping):
                    raise TypeError("symbolic policy must return a mapping")
                known_heads = {
                    str(item["name"]): int(item["width"])
                    for item in _head_records(type_interface)
                }
                unknown_heads = sorted(set(raw) - set(known_heads))
                if unknown_heads:
                    raise ValueError(
                        "symbolic policy returned unknown action heads: "
                        + ", ".join(unknown_heads)
                    )
                for head_name, head_value in raw.items():
                    host = np.asarray(jax.device_get(head_value))
                    expected_shape = (batch_size, known_heads[head_name])
                    if host.shape != expected_shape:
                        raise ValueError(
                            f"action head {head_name!r} has shape {host.shape}, "
                            f"expected {expected_shape}"
                        )
                    if not np.issubdtype(host.dtype, np.number):
                        raise TypeError(f"action head {head_name!r} must be numeric")
                    if not np.isfinite(host).all():
                        raise ValueError(f"action head {head_name!r} contains nonfinite values")
                    if head_name in {"p_birth", "p_die"} and (
                        np.any(host < 0.0) or np.any(host > 1.0)
                    ):
                        raise ValueError(
                            f"action head {head_name!r} must contain probabilities in [0, 1]"
                        )
                    if head_name == "p_differentiate" and np.any(host < 0.0):
                        raise ValueError(
                            "action head 'p_differentiate' must contain nonnegative weights"
                        )
                packed = adapt_named_actions(
                    raw,
                    type_interface,
                    key=key_action,
                    batch_size=batch_size,
                )
                if require_jit:
                    packed = jax.jit(
                        lambda o, t, k: adapt_named_actions(
                            jax.vmap(policy, in_axes=(0, 0))(o, t),
                            type_interface,
                            key=k,
                            batch_size=o.shape[0],
                        )
                    )(obs, tf, key_action)
                packed_host = np.asarray(jax.device_get(packed))
                expected_width = int(type_interface["actions"]["packed_width"])
                if packed_host.shape != (batch_size, expected_width):
                    raise ValueError(
                        f"packed actions have shape {packed_host.shape}, expected "
                        f"{(batch_size, expected_width)}"
                    )
                if not np.isfinite(packed_host).all():
                    raise ValueError("packed actions contain nonfinite values")
                samples[f"{type_name}:{probe_name}"] = {
                    "shape": list(packed_host.shape),
                    "dtype": str(packed_host.dtype),
                    "minimum": float(packed_host.min()) if packed_host.size else None,
                    "maximum": float(packed_host.max()) if packed_host.size else None,
                }
            except Exception as exc:
                diagnostics.append(
                    PolicyDiagnostic(
                        code="jit_or_interface_failure" if require_jit else "interface_failure",
                        type_name=type_name,
                        probe=probe_name,
                        message=f"{type(exc).__name__}: {exc}",
                    )
                )
    return PolicyValidationResult(
        status="valid" if not diagnostics else "invalid",
        context_digest=context_digest,
        controlled_types=controlled_types,
        probe_batch_sizes=probe_batch_sizes,
        require_jit=require_jit,
        diagnostics=tuple(diagnostics),
        samples=samples,
    )


__all__ = [
    "PolicyDiagnostic",
    "PolicyValidationResult",
    "adapt_named_actions",
    "build_symbolic_sampler",
    "load_policy_module",
    "policy_function_name",
    "resolve_policy_function",
    "validate_policy_module",
]
