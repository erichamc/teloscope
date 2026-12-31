# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

import jax.numpy as jnp

from ..common import term_types, term_weight


def _term_list_attr(term, name: str) -> list[str]:
    value = getattr(term, name, None)
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _scalar_term_value(term, name: str) -> float:
    value = getattr(term, name, None)
    if value is None:
        raise ValueError(f"{name} must be provided")
    if isinstance(value, Mapping):
        raise ValueError(f"{name} must be a numeric scalar")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric scalar") from exc


def _sum_alive_counts(alive_signals, selected_types, *, reward_name: str, role: str):
    total_alive = jnp.asarray(0.0, dtype=jnp.float32)
    for type_name in selected_types:
        if type_name not in alive_signals:
            raise KeyError(f"{reward_name} reward requires alive signals for {role} type '{type_name}'")
        total_alive = total_alive + jnp.sum(jnp.asarray(alive_signals[type_name], dtype=jnp.float32))
    return total_alive


def _count_ratio_alive_counts(term, signals, *, reward_name: str):
    numerator_types = _term_list_attr(term, "numerator_types")
    denominator_types = _term_list_attr(term, "denominator_types")
    if not numerator_types:
        raise ValueError(f"{reward_name} reward requires numerator_types")
    if not denominator_types:
        raise ValueError(f"{reward_name} reward requires denominator_types")

    alive_signals = signals.get("alive", {})
    numerator_alive = _sum_alive_counts(
        alive_signals,
        numerator_types,
        reward_name=reward_name,
        role="numerator",
    )
    denominator_alive = _sum_alive_counts(
        alive_signals,
        denominator_types,
        reward_name=reward_name,
        role="denominator",
    )
    return numerator_alive, denominator_alive


def _count_ratio_target_types(term, types):
    configured_types = _term_list_attr(term, "types")
    if configured_types:
        return configured_types
    denominator_types = _term_list_attr(term, "denominator_types")
    if denominator_types:
        return denominator_types
    return list(types)


def homeostatic_population_reward(count, threshold, target, off_scale=1.0, on_scale=10.0):
    """Reward with OFF/ON stability for population counts."""
    count = jnp.asarray(count, dtype=jnp.float32)
    threshold = jnp.asarray(threshold, dtype=jnp.float32)
    target = jnp.asarray(target, dtype=jnp.float32)
    off_scale = jnp.asarray(off_scale, dtype=jnp.float32)
    on_scale = jnp.asarray(on_scale, dtype=jnp.float32)

    off_reward = off_scale * (1.0 - jnp.square(count))
    on_reward = on_scale * (1.0 - jnp.square(count - target))
    return jnp.where(count < threshold, off_reward, on_reward)


def survival_term(term, signals, types):
    weight = term_weight(term)
    target_type = None
    if hasattr(term, "target_type"):
        target_type = term.target_type
    elif isinstance(term, Mapping):
        target_type = term.get("target_type")

    if target_type is not None:
        if target_type not in signals.get("alive", {}):
            raise KeyError(f"survival reward requires alive signals for target_type '{target_type}'")
        targets = (target_type,)
    else:
        targets = term_types(term, types)

    outputs = []
    for t in targets:
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        alive_now = signals["alive"][t]
        survived = jnp.asarray(alive_prev, dtype=jnp.bool_) & jnp.asarray(alive_now, dtype=jnp.bool_)
        rewards = weight * survived.astype(jnp.float32)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def elimination_deaths_term(term, signals, types):
    return _team_death_term(term, signals, types, sign=1.0, name="elimination_deaths")


def damage_deaths_term(term, signals, types):
    return _team_death_term(term, signals, types, sign=-1.0, name="damage_deaths")


def _team_death_term(term, signals, types, *, sign: float, name: str):
    weight = term_weight(term)
    target_type = getattr(term, "target_type", None)
    if target_type is None:
        raise ValueError(f"{name} reward requires target_type")
    death_by_type = signals.get("death_by_type", {})
    if target_type not in death_by_type:
        raise KeyError(f"{name} reward requires death_by_type for target_type '{target_type}'")
    death_mask = jnp.asarray(death_by_type[target_type], dtype=jnp.float32)
    capacity = death_mask.shape[0]
    denom = jnp.maximum(jnp.asarray(capacity, dtype=jnp.float32), jnp.asarray(1.0, dtype=jnp.float32))
    death_fraction = jnp.sum(death_mask) / denom

    outputs = []
    for t in term_types(term, types):
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        alive_mask = jnp.asarray(alive_prev, dtype=jnp.float32)
        rewards = sign * weight * death_fraction * alive_mask
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def _population_event_rate(signals, selected_types, event_signal_name):
    total_events = jnp.asarray(0.0, dtype=jnp.float32)
    total_parent_alive = jnp.asarray(0.0, dtype=jnp.float32)
    for t in selected_types:
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        parent_alive = jnp.asarray(alive_prev, dtype=jnp.float32)
        event_signal = signals.get(event_signal_name, {}).get(t)
        if event_signal is None:
            events = jnp.zeros_like(parent_alive)
        else:
            events = jnp.asarray(event_signal, dtype=jnp.float32)
        total_events = total_events + jnp.sum(events * parent_alive)
        total_parent_alive = total_parent_alive + jnp.sum(parent_alive)
    safe_alive = jnp.maximum(total_parent_alive, jnp.asarray(1.0, dtype=jnp.float32))
    has_alive = jnp.asarray(total_parent_alive > 0, dtype=jnp.float32)
    return (total_events / safe_alive) * has_alive


def proliferation_rate_term(term, signals, types):
    """Per-agent reward equal to the fraction of parent agents that proliferated.

    The value is: (number of agents that proliferated or differentiated)
                  / (total number of parent agents alive during the step across
                     all selected types).

    Each parent agent alive during the step receives this shared scalar; agents
    absent from the parent population receive 0.
    """
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    rate = _population_event_rate(signals, selected_types, "birth_parent")

    outputs = []
    for t in selected_types:
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        parent_alive = jnp.asarray(alive_prev, dtype=jnp.float32)
        rewards = weight * rate * parent_alive
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def death_rate_term(term, signals, types):
    """Per-agent reward equal to the fraction of parent agents that died."""
    weight = term_weight(term)
    selected_types = list(term_types(term, types))
    rate = _population_event_rate(signals, selected_types, "death_by_type")

    outputs = []
    for t in selected_types:
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        parent_alive = jnp.asarray(alive_prev, dtype=jnp.float32)
        rewards = weight * rate * parent_alive
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def count_ratio_term(term, signals, types):
    weight = term_weight(term)
    numerator_alive, denominator_alive = _count_ratio_alive_counts(
        term,
        signals,
        reward_name="count_ratio",
    )

    target = jnp.asarray(_scalar_term_value(term, "target"), dtype=jnp.float32)
    permissivity = jnp.asarray(_scalar_term_value(term, "permissivity"), dtype=jnp.float32)
    has_denominator = jnp.asarray(denominator_alive > 0.0, dtype=jnp.float32)
    safe_denominator = jnp.maximum(denominator_alive, jnp.asarray(1.0, dtype=jnp.float32))
    observed_ratio = numerator_alive / safe_denominator
    reward = weight * jnp.exp(-jnp.abs(observed_ratio - target) / permissivity)
    reward = reward * has_denominator

    outputs = []
    for t in _count_ratio_target_types(term, types):
        if t not in signals.get("agent_names", {}):
            raise KeyError(f"count_ratio reward requires agent_names for type '{t}'")
        if t not in signals.get("alive", {}):
            raise KeyError(f"count_ratio reward requires alive signals for type '{t}'")
        rewards = reward * jnp.ones_like(jnp.asarray(signals["alive"][t], dtype=jnp.float32))
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def boundary_term(term, signals, types):
    weight = term_weight(term)
    condition = getattr(term, "boundary_condition", None) or "either"
    if condition not in {"min", "max", "either"}:
        raise ValueError("boundary reward boundary_condition must be one of 'min', 'max', or 'either'")

    configured_types = _term_list_attr(term, "types")
    if configured_types:
        selected_types = configured_types
    else:
        target_type = getattr(term, "target_type", None)
        selected_types = [target_type] if target_type is not None else list(types)

    if not selected_types:
        raise ValueError("boundary reward requires types or target_type")

    outputs = []
    for target_type in selected_types:
        if target_type not in signals.get("agent_names", {}):
            raise KeyError(f"boundary reward requires agent_names for target type '{target_type}'")
        if target_type not in signals.get("alive", {}):
            raise KeyError(f"boundary reward requires alive signals for target type '{target_type}'")
        target_alive = jnp.asarray(signals["alive"][target_type], dtype=jnp.float32)
        capacity = target_alive.shape[0]
        alive_count = jnp.sum(target_alive)
        capacity_val = jnp.asarray(capacity, dtype=target_alive.dtype)
        at_min = jnp.logical_and(capacity_val > 0, alive_count <= 0.0)
        at_max = jnp.logical_and(capacity_val > 0, alive_count >= capacity_val)

        if condition == "min":
            hit = at_min
        elif condition == "max":
            hit = at_max
        else:
            hit = jnp.logical_or(at_min, at_max)
        penalty = -weight * jnp.asarray(hit, dtype=target_alive.dtype)
        rewards = penalty * jnp.ones_like(target_alive, dtype=jnp.float32)
        outputs.append((signals["agent_names"][target_type], rewards))
    return outputs


def homeostasis_term(term, signals, types):
    weight = term_weight(term)
    threshold_cfg = getattr(term, "threshold", None)
    target_cfg = getattr(term, "target", None)
    outputs = []
    for t in term_types(term, types):
        if isinstance(target_cfg, dict):
            target = target_cfg[t]
        else:
            target = target_cfg
        if isinstance(threshold_cfg, dict):
            threshold = threshold_cfg.get(t)
        else:
            threshold = threshold_cfg
        alive = signals["alive"][t].astype(jnp.float32)
        count = alive.sum()
        base_reward = weight * homeostatic_population_reward(count, threshold, target)
        rewards = base_reward * jnp.ones_like(alive)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs
