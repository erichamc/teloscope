# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from copy import copy
from dataclasses import replace

import jax.numpy as jnp

from .registry import (
    RewardRegistry,
    builtin_reward_registry,
    find_agent_handler,
    find_global_handler,
    resolve_reward_scope,
)
from ..utils.schedules import scheduled_scalar
from .terms.common import term_weight, term_types


def _term_weight_schedule(term):
    if hasattr(term, "weight_schedule"):
        return term.weight_schedule
    if isinstance(term, Mapping):
        return term.get("weight_schedule")
    return None


def _term_attr(term, name, default=None):
    if hasattr(term, name):
        return getattr(term, name)
    if isinstance(term, Mapping):
        return term.get(name, default)
    return default


def _term_attr_schedule(term, name):
    return _term_attr(term, f"{name}_schedule")


def _term_burn_in_steps(term):
    if hasattr(term, "burn_in_steps"):
        return term.burn_in_steps
    if isinstance(term, Mapping):
        return term.get("burn_in_steps")
    return None


def _apply_burn_in_mask(value, burn_in_step_idx, burn_in_steps):
    if not burn_in_steps or burn_in_step_idx is None:
        return value
    step_value = jnp.asarray(burn_in_step_idx)
    mask = jnp.asarray(step_value >= burn_in_steps, dtype=jnp.float32)
    return value * mask.astype(value.dtype)


def _apply_term_burn_in(value, term, burn_in_step_idx):
    return _apply_burn_in_mask(
        value,
        burn_in_step_idx,
        _term_burn_in_steps(term),
    )


def _effective_term_weight(term, schedule_step_idx):
    base_weight = term_weight(term)
    schedule = _term_weight_schedule(term)
    return scheduled_scalar(
        base_weight,
        schedule,
        schedule_step_idx,
        schedule_name="reward weight schedule",
    )


def _with_effective_weight(term, weight):
    if hasattr(term, "__dataclass_fields__"):
        return replace(term, weight=weight)
    if isinstance(term, Mapping):
        term_with_weight = dict(term)
        term_with_weight["weight"] = weight
        return term_with_weight
    return term


def _with_term_attr(term, name, value):
    if hasattr(term, "__dataclass_fields__"):
        return replace(term, **{name: value})
    if isinstance(term, Mapping):
        term_with_attr = dict(term)
        term_with_attr[name] = value
        return term_with_attr
    term_copy = copy(term)
    setattr(term_copy, name, value)
    return term_copy


def _with_effective_scheduled_values(term, schedule_step_idx):
    term_with_values = _with_effective_weight(term, _effective_term_weight(term, schedule_step_idx))
    for name, default in (("heterotypic_weight", 1.0),):
        schedule = _term_attr_schedule(term, name)
        if schedule is None:
            continue
        base_value = _term_attr(term_with_values, name, default)
        if base_value is None:
            base_value = default
        scheduled_value = scheduled_scalar(
            base_value,
            schedule,
            schedule_step_idx,
            schedule_name=f"reward {name} schedule",
        )
        term_with_values = _with_term_attr(term_with_values, name, scheduled_value)
    return term_with_values


def _with_term_types(term, types):
    if types is None:
        return term
    if hasattr(term, "__dataclass_fields__"):
        return replace(term, types=list(types))
    if isinstance(term, Mapping):
        term_with_types = dict(term)
        term_with_types["types"] = list(types)
        return term_with_types
    return term


def _combined_components(term):
    if hasattr(term, "terms"):
        return term.terms
    if isinstance(term, Mapping):
        return term.get("terms") or term.get("combined_terms")
    return None


def _combined_component_name(component):
    if isinstance(component, str):
        return component
    if hasattr(component, "term"):
        name = getattr(component, "term", None)
        if name:
            return name
    if hasattr(component, "name"):
        name = getattr(component, "name", None)
        if name:
            return name
    if isinstance(component, Mapping):
        return component.get("term") or component.get("name")
    return None


def _combined_component_types(component):
    if hasattr(component, "types"):
        return getattr(component, "types", None)
    if isinstance(component, Mapping):
        return component.get("types")
    return None


def _normalize_types(types_value):
    if types_value is None:
        return None
    if isinstance(types_value, str):
        return [types_value]
    try:
        return list(types_value)
    except TypeError:
        return [types_value]


def _combined_rewards(
    term,
    cfg_terms,
    signals,
    types,
    schedule_step_idx,
    reward_registry,
):
    components = _combined_components(term)
    if not components:
        raise ValueError("combined_rewards requires a non-empty terms list")

    target_types = term_types(term, types)
    if not target_types:
        return []

    combined_total = jnp.asarray(0.0, dtype=jnp.float32)
    for component in components:
        component_name = _combined_component_name(component)
        if not component_name:
            raise ValueError("combined_rewards component is missing a term name")
        if component_name == "combined_rewards":
            raise ValueError("combined_rewards cannot reference itself")
        source_term = cfg_terms.get(component_name)
        if source_term is None:
            raise KeyError(f"combined_rewards references missing term '{component_name}'")
        component_scope = resolve_reward_scope(
            component_name,
            source_term,
            context=f"combined_rewards term '{component_name}' scope",
            reward_registry=reward_registry,
        )
        if component_scope != "individual":
            raise ValueError(f"combined_rewards term '{component_name}' has global scope")
        handler = find_agent_handler(
            component_name,
            source_term,
            reward_registry=reward_registry,
        )
        if handler is None:
            raise ValueError(f"Unsupported reward term '{component_name}' for combined_rewards")

        component_types = _normalize_types(_combined_component_types(component))
        if not component_types:
            component_types = list(term_types(source_term, types))
        unknown_types = [t for t in component_types if t not in types]
        if unknown_types:
            raise KeyError(
                f"combined_rewards term '{component_name}' includes unknown types {unknown_types}"
            )

        term_with_values = _with_effective_scheduled_values(source_term, schedule_step_idx)
        term_with_values = _with_term_types(term_with_values, component_types)
        outputs = handler(term_with_values, signals, types)

        name_to_type = {id(signals["agent_names"][t]): t for t in component_types}
        for agent_names, per_agent in outputs:
            t = name_to_type.get(id(agent_names))
            if t is None:
                for candidate in component_types:
                    if agent_names == signals["agent_names"][candidate]:
                        t = candidate
                        break
            if t is None:
                raise ValueError(
                    f"combined_rewards term '{component_name}' returned agents outside configured types"
                )
            alive_prev = signals.get("alive_prev", {}).get(t)
            if alive_prev is None:
                alive_prev = signals["alive"][t]
            alive_prev = jnp.asarray(alive_prev, dtype=per_agent.dtype)
            denom = jnp.maximum(
                jnp.sum(alive_prev),
                jnp.asarray(1.0, dtype=per_agent.dtype),
            )
            mean_reward = jnp.sum(per_agent * alive_prev) / denom
            combined_total = combined_total + mean_reward

    combined_weight = _effective_term_weight(term, schedule_step_idx)
    combined_total = combined_total * combined_weight

    outputs = []
    for t in target_types:
        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        alive_prev = jnp.asarray(alive_prev, dtype=combined_total.dtype)
        rewards = combined_total * alive_prev
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def _individual_term_names(cfg_terms, reward_registry):
    return tuple(
        name
        for name in sorted(cfg_terms)
        if resolve_reward_scope(
            name,
            cfg_terms[name],
            context=f"reward term '{name}'",
            reward_registry=reward_registry,
        )
        != "global"
    )


def _compose_individual_rewards_by_type(
    cfg_terms,
    signals,
    types,
    *,
    schedule_step_idx=None,
    burn_in_step_idx=None,
    burn_in_steps=0,
    reward_registry: RewardRegistry = builtin_reward_registry,
):
    """Canonical individual reward composition using one array per type."""
    individual_term_names = _individual_term_names(cfg_terms, reward_registry)
    rewards_by_type = {
        t: jnp.zeros(signals["alive"][t].shape, dtype=jnp.float32)
        for t in types
    }
    term_rewards_by_name = {
        name: {
            t: jnp.zeros(signals["alive"][t].shape, dtype=jnp.float32)
            for t in types
        }
        for name in individual_term_names
    }

    def _output_type(agent_names):
        for type_name in types:
            expected_names = signals["agent_names"].get(type_name)
            if expected_names is None:
                continue
            if agent_names is expected_names or agent_names == expected_names:
                return type_name
        raise ValueError("Reward handler returned agents outside configured types")

    for name, term in cfg_terms.items():
        term_scope_val = resolve_reward_scope(
            name,
            term,
            context=f"reward term '{name}'",
            reward_registry=reward_registry,
        )
        if term_scope_val == "global":
            continue
        definition = reward_registry.resolve(name, term)
        if definition.kind == "biomarl.combined_rewards":
            outputs = _combined_rewards(
                term,
                cfg_terms,
                signals,
                types,
                schedule_step_idx,
                reward_registry,
            )
        else:
            handler = find_agent_handler(
                name,
                term,
                reward_registry=reward_registry,
            )
            if handler is None:
                raise ValueError(f"Unsupported reward term '{name}'")
            term_with_values = _with_effective_scheduled_values(
                term,
                schedule_step_idx,
            )
            outputs = handler(term_with_values, signals, types)

        for agent_names, per_agent in outputs:
            type_name = _output_type(agent_names)
            value = _apply_term_burn_in(
                jnp.asarray(per_agent, dtype=jnp.float32),
                term,
                burn_in_step_idx,
            )
            rewards_by_type[type_name] = rewards_by_type[type_name] + value
            term_rewards_by_name[name][type_name] = (
                term_rewards_by_name[name][type_name] + value
            )

    if burn_in_steps and burn_in_step_idx is not None:
        rewards_by_type = {
            type_name: _apply_burn_in_mask(
                value,
                burn_in_step_idx,
                burn_in_steps,
            )
            for type_name, value in rewards_by_type.items()
        }
        term_rewards_by_name = {
            name: {
                type_name: _apply_burn_in_mask(
                    value,
                    burn_in_step_idx,
                    burn_in_steps,
                )
                for type_name, value in values_by_type.items()
            }
            for name, values_by_type in term_rewards_by_name.items()
        }
    return rewards_by_type, term_rewards_by_name


def _stack_term_rewards_by_type(
    term_rewards_by_name,
    individual_term_names,
    signals,
    types,
):
    term_rewards_by_type = {}
    for type_name in types:
        if individual_term_names:
            term_rewards_by_type[type_name] = jnp.stack(
                [
                    term_rewards_by_name[name][type_name]
                    for name in individual_term_names
                ],
                axis=-1,
            )
        else:
            term_rewards_by_type[type_name] = jnp.zeros(
                (signals["alive"][type_name].shape[0], 0),
                dtype=jnp.float32,
            )
    return term_rewards_by_type


def compose_reward_packs(
    cfg_terms,
    signals,
    types,
    *,
    schedule_step_idx=None,
    burn_in_step_idx=None,
    burn_in_steps=0,
    reward_registry: RewardRegistry = builtin_reward_registry,
):
    """Compose individual rewards as dense per-type arrays for training."""
    rewards_by_type, term_rewards_by_name = _compose_individual_rewards_by_type(
        cfg_terms,
        signals,
        types,
        schedule_step_idx=schedule_step_idx,
        burn_in_step_idx=burn_in_step_idx,
        burn_in_steps=burn_in_steps,
        reward_registry=reward_registry,
    )
    individual_term_names = _individual_term_names(cfg_terms, reward_registry)

    term_rewards_by_type = _stack_term_rewards_by_type(
        term_rewards_by_name,
        individual_term_names,
        signals,
        types,
    )
    return rewards_by_type, term_rewards_by_type


def reward_packs_to_agent_dicts(
    cfg_terms,
    agent_names_by_type,
    types,
    agents,
    rewards_by_type,
    term_rewards_by_type,
    *,
    reward_registry: RewardRegistry = builtin_reward_registry,
):
    """Convert canonical type arrays to the legacy per-agent dictionary API."""
    individual_term_names = _individual_term_names(cfg_terms, reward_registry)
    rewards = {agent: jnp.array(0.0) for agent in agents}
    term_rewards = {
        name: {agent: jnp.array(0.0) for agent in agents}
        for name in cfg_terms
    }
    for type_name in types:
        agent_names = agent_names_by_type.get(type_name)
        if agent_names is None:
            continue
        reward_values = rewards_by_type[type_name]
        term_values = term_rewards_by_type[type_name]
        if term_values.shape[-1] != len(individual_term_names):
            raise ValueError(
                f"Packed reward-term width for type '{type_name}' is "
                f"{term_values.shape[-1]}, expected {len(individual_term_names)}"
            )
        for agent_index, agent_name in enumerate(agent_names):
            if agent_name not in rewards:
                continue
            rewards[agent_name] = rewards[agent_name] + reward_values[agent_index]
            for term_index, term_name in enumerate(individual_term_names):
                term_rewards[term_name][agent_name] = (
                    term_rewards[term_name][agent_name]
                    + term_values[agent_index, term_index]
                )
    return rewards, term_rewards


def compose_rewards(
    cfg_terms,
    signals,
    types,
    agents,
    *,
    schedule_step_idx=None,
    burn_in_step_idx=None,
    burn_in_steps=0,
    scope=None,
    reward_registry: RewardRegistry = builtin_reward_registry,
):
    """Compose individual rewards and expose the legacy per-agent dictionaries."""
    individual_term_names = _individual_term_names(cfg_terms, reward_registry)
    if scope == "global":
        rewards_by_type = {
            type_name: jnp.zeros(
                signals["alive"][type_name].shape,
                dtype=jnp.float32,
            )
            for type_name in types
        }
        term_rewards_by_type = {
            type_name: jnp.zeros(
                (signals["alive"][type_name].shape[0], len(individual_term_names)),
                dtype=jnp.float32,
            )
            for type_name in types
        }
    else:
        rewards_by_type, term_rewards_by_type = compose_reward_packs(
            cfg_terms,
            signals,
            types,
            schedule_step_idx=schedule_step_idx,
            burn_in_step_idx=burn_in_step_idx,
            burn_in_steps=burn_in_steps,
            reward_registry=reward_registry,
        )
    return reward_packs_to_agent_dicts(
        cfg_terms,
        signals["agent_names"],
        types,
        agents,
        rewards_by_type,
        term_rewards_by_type,
        reward_registry=reward_registry,
    )


def compose_global_reward(
    cfg_terms,
    signals,
    types,
    agents,
    *,
    schedule_step_idx=None,
    burn_in_step_idx=None,
    burn_in_steps=0,
    reward_registry: RewardRegistry = builtin_reward_registry,
):
    """Return total global reward and per-term contributions for global-scoped terms."""
    del agents
    total = jnp.array(0.0)
    term_rewards = {name: jnp.array(0.0) for name in cfg_terms.keys()}
    for name, term in cfg_terms.items():
        term_scope_val = resolve_reward_scope(
            name,
            term,
            context=f"reward term '{name}'",
            reward_registry=reward_registry,
        )
        if term_scope_val != "global":
            continue
        handler = find_global_handler(
            name,
            term,
            reward_registry=reward_registry,
        )
        if handler is None:
            continue
        term_with_values = _with_effective_scheduled_values(term, schedule_step_idx)
        value = handler(term_with_values, signals, types)
        value = _apply_term_burn_in(value, term, burn_in_step_idx)
        total = total + value
        term_rewards[name] = term_rewards[name] + value
    if burn_in_steps and burn_in_step_idx is not None:
        total = _apply_burn_in_mask(total, burn_in_step_idx, burn_in_steps)
        term_rewards = {
            name: _apply_burn_in_mask(value, burn_in_step_idx, burn_in_steps)
            for name, value in term_rewards.items()
        }
    return total, term_rewards
