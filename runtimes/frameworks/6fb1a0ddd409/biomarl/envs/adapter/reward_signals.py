# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Static analysis of reward terms used to prune environment signal work."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from biomarl.rewards.registry import (
    REWARD_SIGNAL_CONTACT_COUNTS,
    REWARD_SIGNAL_FIELD_VALUES,
    REWARD_SIGNAL_GRADIENTS,
    REWARD_SIGNAL_PREVIOUS_NEIGHBORS,
    RewardRegistry,
    builtin_reward_registry,
)


@dataclass(frozen=True)
class RewardSignalUsage:
    field_values: Dict[str, bool]
    grad: Dict[str, bool]
    contact_count: Dict[str, bool]
    prev_neighbors: Dict[str, bool]


def _combined_components(term) -> Optional[Tuple[Any, ...]]:
    if hasattr(term, "terms"):
        components = getattr(term, "terms")
    elif isinstance(term, Mapping):
        components = term.get("terms") or term.get("combined_terms")
    else:
        components = None
    if not components:
        return None
    try:
        return tuple(components)
    except TypeError:
        return None


def _component_name(component) -> Optional[str]:
    if isinstance(component, str):
        return component
    if hasattr(component, "term"):
        name = getattr(component, "term", None)
        if name:
            return str(name)
    if hasattr(component, "name"):
        name = getattr(component, "name", None)
        if name:
            return str(name)
    if isinstance(component, Mapping):
        name = component.get("term") or component.get("name")
        if name:
            return str(name)
    return None


def _component_types(component, all_types: List[str]) -> Optional[Tuple[str, ...]]:
    if hasattr(component, "types"):
        raw_types = getattr(component, "types")
    elif isinstance(component, Mapping):
        raw_types = component.get("types")
    else:
        raw_types = None
    if raw_types is None:
        return None
    if isinstance(raw_types, str):
        return (raw_types,) if raw_types in all_types else ()
    try:
        values = tuple(raw_types)
    except TypeError:
        values = (raw_types,)
    return tuple(type_name for type_name in values if type_name in all_types)


def _term_types(term, all_types: List[str]) -> Tuple[str, ...]:
    raw_types = getattr(term, "types", None)
    if raw_types is None and isinstance(term, Mapping):
        raw_types = term.get("types")
    if raw_types is None:
        return tuple(all_types)
    if isinstance(raw_types, str):
        return (raw_types,) if raw_types in all_types else ()
    try:
        selected = tuple(raw_types)
    except TypeError:
        selected = (raw_types,)
    return tuple(type_name for type_name in selected if type_name in all_types)


def analyze_reward_signal_usage(
    rewards_cfg,
    all_types: List[str],
    *,
    reward_registry: RewardRegistry = builtin_reward_registry,
) -> RewardSignalUsage:
    """Return per-type flags for expensive reward signals."""
    field_values = {t: False for t in all_types}
    grad = {t: False for t in all_types}
    contact_count = {t: False for t in all_types}
    prev_neighbors = {t: False for t in all_types}

    if rewards_cfg is None or not getattr(rewards_cfg, "terms", None):
        return RewardSignalUsage(
            field_values=field_values,
            grad=grad,
            contact_count=contact_count,
            prev_neighbors=prev_neighbors,
        )

    def mark(flags: Dict[str, bool], selected_types: Tuple[str, ...]):
        for type_name in selected_types:
            flags[type_name] = True

    def visit(term_name: str, term, selected_types: Optional[Tuple[str, ...]] = None):
        selected_types = selected_types or _term_types(term, all_types)
        if not selected_types:
            return
        definition = reward_registry.resolve(term_name, term)
        if definition.kind == "biomarl.combined_rewards":
            components = _combined_components(term)
            if components is None:
                mark(field_values, tuple(all_types))
                mark(grad, tuple(all_types))
                mark(contact_count, tuple(all_types))
                mark(prev_neighbors, tuple(all_types))
                return
            cfg_terms = rewards_cfg.terms
            for component in components:
                component_name = _component_name(component)
                if not component_name:
                    mark(field_values, tuple(all_types))
                    mark(grad, tuple(all_types))
                    mark(contact_count, tuple(all_types))
                    mark(prev_neighbors, tuple(all_types))
                    continue
                source_term = cfg_terms.get(component_name)
                if source_term is None:
                    mark(field_values, tuple(all_types))
                    mark(grad, tuple(all_types))
                    mark(contact_count, tuple(all_types))
                    mark(prev_neighbors, tuple(all_types))
                    continue
                component_types = _component_types(component, all_types)
                if component_types is None:
                    component_types = _term_types(source_term, all_types)
                visit(component_name, source_term, component_types)
            return
        requirements = definition.requirements_for(term)
        if REWARD_SIGNAL_FIELD_VALUES in requirements:
            mark(field_values, selected_types)
        if REWARD_SIGNAL_GRADIENTS in requirements:
            mark(grad, selected_types)
        if REWARD_SIGNAL_CONTACT_COUNTS in requirements:
            mark(contact_count, selected_types)
        if REWARD_SIGNAL_PREVIOUS_NEIGHBORS in requirements:
            mark(prev_neighbors, selected_types)

    for term_name, term in rewards_cfg.terms.items():
        visit(term_name, term)

    return RewardSignalUsage(
        field_values=field_values,
        grad=grad,
        contact_count=contact_count,
        prev_neighbors=prev_neighbors,
    )
