# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Global absolute A/B fate-count reward for Stem proportioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider


TASK_PROVIDER = "teloscope.stem-proportioning"
TASK_KIND = f"{TASK_PROVIDER}.balanced_fate_counts_v1"


@dataclass(frozen=True)
class BalancedFateCountParams:
    """Parameters for equal absolute counts of two terminal fates."""

    type_a: str = "A"
    type_b: str = "B"
    target_each: int = 48
    total_width: float = 16.0
    balance_width: float = 16.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "type_a", str(self.type_a))
        object.__setattr__(self, "type_b", str(self.type_b))
        object.__setattr__(self, "target_each", int(self.target_each))
        object.__setattr__(self, "total_width", float(self.total_width))
        object.__setattr__(self, "balance_width", float(self.balance_width))


def _alive_count(signals: Any, type_name: str) -> jnp.ndarray:
    return jnp.sum(jnp.asarray(signals["alive"][type_name], dtype=jnp.float32))


def _components(term: Any, signals: Any) -> dict[str, jnp.ndarray]:
    """Return a position-free score with a unique optimum at 48 A and 48 B.

    The total-count factor supplies acquisition pressure from the initial
    zero-daughter state. The balance factor makes balanced partial growth
    preferable to filling one lineage first. Their conjunction reaches one
    only when both absolute fate counts equal the target.
    """

    params = term.params
    count_a = _alive_count(signals, params.type_a)
    count_b = _alive_count(signals, params.type_b)
    target_each = jnp.asarray(params.target_each, dtype=jnp.float32)
    total_width = jnp.asarray(params.total_width, dtype=jnp.float32)
    balance_width = jnp.asarray(params.balance_width, dtype=jnp.float32)

    total_error = jnp.abs((count_a + count_b) - (2.0 * target_each))
    balance_error = jnp.abs(count_a - count_b)
    q_total = 1.0 / (1.0 + jnp.square(total_error / total_width))
    q_balance = 1.0 / (1.0 + jnp.square(balance_error / balance_width))
    score = jnp.clip(q_total * q_balance, 0.0, 1.0)
    return {
        "count_a": count_a,
        "count_b": count_b,
        "total_error": total_error,
        "balance_error": balance_error,
        "q_total": q_total,
        "q_balance": q_balance,
        "score": score,
    }


def _global_handler(term: Any, signals: Any, _types: Any) -> jnp.ndarray:
    weight = jnp.asarray(term.weight, dtype=jnp.float32)
    return weight * _components(term, signals)["score"]


def _term_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _validate(
    experiment: Any,
    instance_name: str,
    term: Any,
    params: BalancedFateCountParams,
) -> None:
    context = f"rewards.terms.{instance_name}.params"
    if params.type_a == params.type_b:
        raise ValueError(f"{context}.type_a and type_b must be distinct")
    for field_name, type_name in (("type_a", params.type_a), ("type_b", params.type_b)):
        if type_name not in experiment.types:
            raise ValueError(f"{context}.{field_name} references an unknown type")
        capacity = experiment.types[type_name].max_agents
        if params.target_each > capacity:
            raise ValueError(
                f"{context}.target_each must not exceed {type_name} capacity {capacity}"
            )
    if params.target_each < 1:
        raise ValueError(f"{context}.target_each must be >= 1")
    for field_name in ("total_width", "balance_width"):
        if getattr(params, field_name) <= 0.0:
            raise ValueError(f"{context}.{field_name} must be > 0")
    if float(_term_value(term, "weight", 1.0)) <= 0.0:
        raise ValueError(f"rewards.terms.{instance_name}.weight must be > 0")


def reward_provider() -> RewardProvider:
    return RewardProvider(
        name=TASK_PROVIDER,
        api_version=1,
        version="0.2.0",
        config_base="pkg://teloscope_stem_proportioning.conf",
        definitions=(
            RewardDefinition(
                kind=TASK_KIND,
                provider=TASK_PROVIDER,
                provider_api_version=1,
                supported_scopes=frozenset({"global"}),
                global_handler=_global_handler,
                validator=_validate,
                signal_requirements=frozenset(),
                parameter_type=BalancedFateCountParams,
                semantic_version="1",
            ),
        ),
    )


__all__ = [
    "BalancedFateCountParams",
    "TASK_KIND",
    "TASK_PROVIDER",
    "_components",
    "_global_handler",
    "reward_provider",
]
