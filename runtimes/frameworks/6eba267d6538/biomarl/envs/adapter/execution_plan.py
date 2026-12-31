# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Static feature planning used to specialize the JAX environment step."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Tuple


@dataclass(frozen=True)
class StepExecutionPlan:
    """Config-derived type groups that remove disabled work before JAX tracing."""

    policy_birth_types: Tuple[str, ...]
    policy_death_types: Tuple[str, ...]
    policy_replacement_differentiation_types: Tuple[str, ...]
    policy_lifecycle_rng_types: Tuple[str, ...]
    lifecycle_mutation_rng_types: Tuple[str, ...]
    perturbation_birth_types: Tuple[str, ...]
    policy_birth_type_set: FrozenSet[str]
    policy_death_type_set: FrozenSet[str]
    policy_replacement_differentiation_type_set: FrozenSet[str]
    policy_lifecycle_rng_type_set: FrozenSet[str]
    lifecycle_mutation_rng_type_set: FrozenSet[str]
    perturbation_birth_type_set: FrozenSet[str]
    type_susceptibility_needed: Dict[str, bool]
    type_step_mutations_needed: Dict[str, bool]
    has_step_perturbations: bool


def _type_has_step_mutations(type_static: Any) -> bool:
    channel_mutation = any(
        (
            idx.shape[0] > 0
            and timing in ("during", "growth")
            and (p_agent > 0.0 or p_step > 0.0)
        )
        for idx, timing, p_agent, p_step in (
            (
                type_static.mut_surf_idx,
                type_static.mut_surf_timing,
                type_static.mut_surf_p_agent,
                type_static.mut_surf_p_step,
            ),
            (
                type_static.mut_sec_idx,
                type_static.mut_sec_timing,
                type_static.mut_sec_p_agent,
                type_static.mut_sec_p_step,
            ),
            (
                type_static.mut_rec_idx,
                type_static.mut_rec_timing,
                type_static.mut_rec_p_agent,
                type_static.mut_rec_p_step,
            ),
            (
                type_static.mut_tf_idx,
                type_static.mut_tf_timing,
                type_static.mut_tf_p_agent,
                type_static.mut_tf_p_step,
            ),
            (
                type_static.mut_obs_idx,
                type_static.mut_obs_timing,
                type_static.mut_obs_p_agent,
                type_static.mut_obs_p_step,
            ),
        )
    )
    policy_mutation = bool(
        type_static.has_policy_mutation
        and type_static.mut_policy_timing in ("during", "growth")
        and (
            type_static.mut_policy_p_agent > 0.0
            or type_static.mut_policy_p_step > 0.0
        )
    )
    lifecycle_mutation = bool(
        type_static.has_lifecycle_mutation
        and type_static.mut_lifecycle_timing in ("during", "growth")
        and (
            type_static.mut_lifecycle_p_agent > 0.0
            or type_static.mut_lifecycle_p_step > 0.0
        )
    )
    action_scale_mutation = bool(
        type_static.has_action_scale_mutation
        and type_static.mut_action_scale_timing in ("during", "growth")
        and (
            type_static.mut_action_scale_p_agent > 0.0
            or type_static.mut_action_scale_p_step > 0.0
        )
    )
    return bool(
        channel_mutation
        or policy_mutation
        or lifecycle_mutation
        or action_scale_mutation
    )


def _type_has_step_perturbations(type_static: Any) -> bool:
    return bool(
        type_static.sus_field_idx.shape[0] > 0
        or type_static.sus_surface_idx.shape[0] > 0
        or type_static.death_prob > 0.0
        or (type_static.spawn_prob > 0.0 and type_static.spawn_count > 0)
        or type_static.prolif_prob > 0.0
        or type_static.pulse_enabled
        or _type_has_step_mutations(type_static)
    )


def build_step_execution_plan(
    types: Sequence[str],
    type_static: Mapping[str, Any],
) -> StepExecutionPlan:
    """Analyze static type capabilities once, before `step_core` is traced."""
    ordered_types = tuple(types)
    policy_birth_types = tuple(
        type_name
        for type_name in ordered_types
        if type_static[type_name].action_dims["p_birth"] > 0
    )
    policy_death_types = tuple(
        type_name
        for type_name in ordered_types
        if type_static[type_name].action_dims["p_die"] > 0
    )
    policy_replacement_types = tuple(
        type_name
        for type_name in ordered_types
        if type_static[type_name].differentiate_enabled
        and not type_static[type_name].differentiate_stem
    )
    policy_lifecycle_rng_types = tuple(
        type_name
        for type_name in ordered_types
        if type_name in policy_birth_types or type_name in policy_replacement_types
    )
    lifecycle_mutation_rng_types = tuple(
        type_name
        for type_name in ordered_types
        if type_static[type_name].has_lifecycle_mutation
    )
    perturbation_birth_types = tuple(
        type_name
        for type_name in ordered_types
        if type_static[type_name].prolif_prob > 0.0
    )
    type_susceptibility_needed = {
        type_name: bool(
            type_static[type_name].sus_field_idx.shape[0] > 0
            or type_static[type_name].sus_surface_idx.shape[0] > 0
        )
        for type_name in ordered_types
    }
    type_step_mutations_needed = {
        type_name: _type_has_step_mutations(type_static[type_name])
        for type_name in ordered_types
    }
    return StepExecutionPlan(
        policy_birth_types=policy_birth_types,
        policy_death_types=policy_death_types,
        policy_replacement_differentiation_types=policy_replacement_types,
        policy_lifecycle_rng_types=policy_lifecycle_rng_types,
        lifecycle_mutation_rng_types=lifecycle_mutation_rng_types,
        perturbation_birth_types=perturbation_birth_types,
        policy_birth_type_set=frozenset(policy_birth_types),
        policy_death_type_set=frozenset(policy_death_types),
        policy_replacement_differentiation_type_set=frozenset(policy_replacement_types),
        policy_lifecycle_rng_type_set=frozenset(policy_lifecycle_rng_types),
        lifecycle_mutation_rng_type_set=frozenset(lifecycle_mutation_rng_types),
        perturbation_birth_type_set=frozenset(perturbation_birth_types),
        type_susceptibility_needed=type_susceptibility_needed,
        type_step_mutations_needed=type_step_mutations_needed,
        has_step_perturbations=any(
            _type_has_step_perturbations(type_static[type_name])
            for type_name in ordered_types
        ),
    )
