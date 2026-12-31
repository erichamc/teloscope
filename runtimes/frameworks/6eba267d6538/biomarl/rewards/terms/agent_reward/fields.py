# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

import jax.numpy as jnp

from ..common import resolve_mapping, term_types, term_weight


def efflux_term(term, signals, types):
    weight = term_weight(term)
    field_cfg = getattr(term, "field", None)
    if field_cfg is None:
        raise ValueError("Efflux reward requires a field name")
    available_fields = list(signals.get("field_names", ()))
    outputs = []
    for t in term_types(term, types):
        field_name = field_cfg[t] if isinstance(field_cfg, Mapping) else field_cfg
        if field_name is None:
            continue
        if field_name not in available_fields:
            raise ValueError(f"Unknown efflux field '{field_name}' for type '{t}'")
        efflux_by_type = signals.get("field_efflux", {}).get(t)
        if efflux_by_type is None or efflux_by_type.shape[1] == 0:
            continue
        field_idx = available_fields.index(field_name)
        if field_idx >= efflux_by_type.shape[1]:
            continue
        alive_mask = jnp.asarray(signals["alive_prev"][t], dtype=efflux_by_type.dtype)
        efflux_vals = efflux_by_type[:, field_idx]
        rewards = weight * (efflux_vals * alive_mask)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def field_term(term, signals, types):
    weight = term_weight(term)
    field_cfg = getattr(term, "field", None)
    if field_cfg is None:
        raise ValueError("Field reward requires a field name")
    available_fields = list(signals.get("field_names", ()))
    if not available_fields:
        return []
    field_samples = signals.get("field_values", {})
    outputs = []
    for t in term_types(term, types):
        field_name = field_cfg[t] if isinstance(field_cfg, Mapping) else field_cfg
        if field_name is None:
            continue
        if field_name not in available_fields:
            raise ValueError(f"Unknown field '{field_name}' for type '{t}'")
        samples_for_type = field_samples.get(t)
        if samples_for_type is None or samples_for_type.shape[1] == 0:
            continue
        field_idx = available_fields.index(field_name)
        if field_idx >= samples_for_type.shape[1]:
            continue
        alive_mask = jnp.asarray(signals["alive_prev"][t], dtype=samples_for_type.dtype)
        field_vals = samples_for_type[:, field_idx]
        rewards = weight * (field_vals * alive_mask)
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def field_exponential_term(term, signals, types):
    weight = term_weight(term)
    field_cfg = getattr(term, "field", None)
    if field_cfg is None:
        raise ValueError("field_exponential reward requires field")
    permissivity_cfg = getattr(term, "permissivity", None)
    if permissivity_cfg is None:
        permissivity_cfg = getattr(term, "sensitivity", None)
    if permissivity_cfg is None:
        raise ValueError("field_exponential reward requires permissivity")
    target_cfg = getattr(term, "target", None)

    available_fields = list(signals.get("field_names", ()))
    if not available_fields:
        return []
    field_samples = signals.get("field_values", {})
    outputs = []
    for t in term_types(term, types):
        field_name = resolve_mapping(field_cfg, t, default=None)
        if field_name is None:
            continue
        if field_name not in available_fields:
            raise ValueError(f"Unknown field_exponential field '{field_name}' for type '{t}'")
        samples_for_type = field_samples.get(t)
        if samples_for_type is None or samples_for_type.shape[1] == 0:
            continue
        field_idx = available_fields.index(field_name)
        if field_idx >= samples_for_type.shape[1]:
            continue
        permissivity = resolve_mapping(permissivity_cfg, t, default=None)
        if permissivity is None:
            raise ValueError(f"field_exponential reward requires permissivity for type '{t}'")
        permissivity = jnp.maximum(
            jnp.asarray(permissivity, dtype=jnp.float32),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        target = jnp.asarray(resolve_mapping(target_cfg, t, default=0.0), dtype=jnp.float32)
        alive_mask = jnp.asarray(signals["alive_prev"][t], dtype=jnp.float32)
        field_vals = jnp.asarray(samples_for_type[:, field_idx], dtype=jnp.float32)
        rewards = weight * jnp.exp(-jnp.abs(field_vals - target) / permissivity) * alive_mask
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def production_cost_term(term, signals, types):
    weight = term_weight(term)
    prod_signals = signals.get("production_rates", {})
    outputs = []
    for t in term_types(term, types):
        if t not in prod_signals:
            continue
        rates = jnp.asarray(prod_signals[t], dtype=jnp.float32)
        if rates.ndim == 0:
            continue
        alive_prev = jnp.asarray(signals["alive_prev"][t], dtype=rates.dtype)
        rewards = -weight * rates * alive_prev
        outputs.append((signals["agent_names"][t], rewards))
    return outputs


def secreted_production_target_term(term, signals, types):
    """Reward selected post-machinery secreted production up to a target.

    The per-agent score is a bounded linear fraction of the requested target:
    ``weight * clip(sum(selected_rates) / target, 0, 1)``. Rates are the
    effective production controls after production machinery and before
    intracellular secreted-state updates.
    """

    weight = jnp.asarray(term_weight(term), dtype=jnp.float32)
    species_cfg = getattr(term, "species", None)
    target_cfg = getattr(term, "target", None)
    production_by_type = signals.get("secreted_production_rates", {})
    names_by_type = signals.get("secreted_names", {})
    outputs = []

    for t in term_types(term, types):
        rates = production_by_type.get(t)
        if rates is None:
            continue
        rates = jnp.asarray(rates, dtype=jnp.float32)
        names = tuple(names_by_type.get(t, ()))
        selected_species = resolve_mapping(species_cfg, t, default=None)
        if isinstance(selected_species, str):
            selected_species = [selected_species]
        if not selected_species:
            raise ValueError(
                "secreted_production_target requires at least one species "
                f"for type '{t}'"
            )
        unknown = [name for name in selected_species if name not in names]
        if unknown:
            raise ValueError(
                "secreted_production_target references unknown secreted "
                f"species for type '{t}': {unknown}"
            )
        indices = [names.index(name) for name in selected_species]
        selected_total = jnp.sum(rates[:, indices], axis=1)
        target = resolve_mapping(target_cfg, t, default=None)
        if target is None:
            raise ValueError(
                f"secreted_production_target requires target for type '{t}'"
            )
        target = jnp.maximum(
            jnp.asarray(target, dtype=jnp.float32),
            jnp.asarray(1e-12, dtype=jnp.float32),
        )
        alive_mask = jnp.asarray(
            signals["alive_prev"][t],
            dtype=jnp.float32,
        )
        rewards = weight * jnp.clip(selected_total / target, 0.0, 1.0)
        outputs.append((signals["agent_names"][t], rewards * alive_mask))
    return outputs
