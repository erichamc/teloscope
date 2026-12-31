# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

import jax.numpy as jnp

from ..common import term_types, term_weight, resolve_mapping


_GROUP_MAP = {
    "surface": ("surface_names", "surf"),
    "secreted": ("secreted_names", "sec"),
    "receptor": ("receptor_names", "rec"),
    "receptors": ("receptor_names", "rec"),
}
_GROUP_SEARCH_ORDER = ("surface", "secreted", "receptor")


def _get_term_attr(term, name):
    if hasattr(term, name):
        return getattr(term, name)
    if isinstance(term, Mapping):
        return term.get(name)
    return None


def _resolve_species_group(term, type_name: str):
    group_cfg = _get_term_attr(term, "species_group")
    if group_cfg is None:
        group_cfg = _get_term_attr(term, "group")
    return resolve_mapping(group_cfg, type_name, default=None)


def _lookup_expression(signals, type_name: str, species: str, group: str | None):
    if group is not None:
        key = str(group).lower()
        if key not in _GROUP_MAP:
            raise ValueError(
                f"expression_target reward requires species_group in {sorted(_GROUP_MAP.keys())}, got '{group}'"
            )
        names_key, attr_name = _GROUP_MAP[key]
        names = signals.get(names_key, {}).get(type_name, ())
        if species not in names:
            raise ValueError(f"Unknown {key} species '{species}' for type '{type_name}'")
        biochem = signals.get("biochem", {}).get(type_name)
        data = getattr(biochem, attr_name, None) if biochem is not None else None
        if data is None:
            raise KeyError(f"Missing '{attr_name}' biochem signals for type '{type_name}'")
        idx = names.index(species)
        if idx >= data.shape[1]:
            raise ValueError(f"Species index out of range for '{species}' in type '{type_name}'")
        return data[:, idx]

    matches = []
    for key in _GROUP_SEARCH_ORDER:
        names_key, attr_name = _GROUP_MAP[key]
        names = signals.get(names_key, {}).get(type_name, ())
        if species not in names:
            continue
        biochem = signals.get("biochem", {}).get(type_name)
        data = getattr(biochem, attr_name, None) if biochem is not None else None
        if data is None:
            continue
        idx = names.index(species)
        matches.append((key, data, idx))

    if not matches:
        raise ValueError(f"Unknown species '{species}' for type '{type_name}'")
    if len(matches) > 1:
        groups = ", ".join(m[0] for m in matches)
        raise ValueError(
            f"Species '{species}' is ambiguous for type '{type_name}' (found in {groups}); "
            "specify species_group"
        )
    _key, data, idx = matches[0]
    return data[:, idx]


def expression_target_term(term, signals, types):
    weight = term_weight(term)
    species_cfg = _get_term_attr(term, "species")
    if species_cfg is None:
        raise ValueError("expression_target reward requires species")
    target_cfg = _get_term_attr(term, "target")
    if target_cfg is None:
        raise ValueError("expression_target reward requires target")
    sensitivity_cfg = _get_term_attr(term, "sensitivity")

    outputs = []
    for t in term_types(term, types):
        species = resolve_mapping(species_cfg, t, default=None)
        if species is None:
            continue
        group = _resolve_species_group(term, t)
        expr = _lookup_expression(signals, t, species, group)
        target = resolve_mapping(target_cfg, t, default=None)
        if target is None:
            raise ValueError(f"expression_target reward requires target for type '{t}'")
        sensitivity = resolve_mapping(sensitivity_cfg, t, default=1.0)

        expr = jnp.asarray(expr, dtype=jnp.float32)
        target_v = jnp.asarray(target, dtype=expr.dtype)
        sens = jnp.asarray(sensitivity, dtype=expr.dtype)
        sens = jnp.maximum(sens, jnp.asarray(1e-6, dtype=expr.dtype))
        diff = jnp.abs(expr - target_v)
        rewards = weight * jnp.exp(-diff / sens)

        alive_prev = signals.get("alive_prev", {}).get(t)
        if alive_prev is None:
            alive_prev = signals["alive"][t]
        rewards = rewards * jnp.asarray(alive_prev, dtype=rewards.dtype)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs
