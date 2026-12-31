# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

from biomarl.agents.policies.packer import RATE_ORDER
from biomarl.config.schemas import AgentTypeCfg, BiophysicalConstraintCfg, ExperimentCfg
from biomarl.envs.core.biochem_update import MIN_DECAY_RATE
from biomarl.utils.lifecycle import TIME_UNIT_TO_SECONDS


_RATE_UNIT_RE = re.compile(r"^(?P<prefix>molecule|micron|1)/(?P<time_unit>second|minute|hour|day)$")
_PRODUCTION_KEYS = frozenset({"surf_prod", "sec_prod", "rec_prod"})
_DECAY_KEYS = frozenset({"surf_decay", "sec_decay", "rec_decay"})
_SECRETED_RELEASE_KEYS = frozenset({"sec_release"})


@dataclass(frozen=True)
class ResolvedTypeCaps:
    production_cap: float
    decay_cap: float
    secreted_release_cap: float
    endocytosis_cap: float
    velocity_cap: float
    cell_radius: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "production_cap": float(self.production_cap),
            "decay_cap": float(self.decay_cap),
            "secreted_release_cap": float(self.secreted_release_cap),
            "endocytosis_cap": float(self.endocytosis_cap),
            "velocity_cap": float(self.velocity_cap),
            "cell_radius": float(self.cell_radius),
        }


def base_rate_cap_from_policy_params(policy_params: Optional[Mapping[str, Any]]) -> float:
    params = dict(policy_params or {})
    return float(params.get("rate_cap", 10.0))


def base_rate_family_caps_from_policy_params(policy_params: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    params = dict(policy_params or {})
    base = base_rate_cap_from_policy_params(params)
    return {
        "production_cap": float(params.get("production_cap", base)),
        "decay_cap": float(params.get("decay_cap", base)),
        "secreted_release_cap": float(params.get("secreted_release_cap", base)),
        "endocytosis_cap": float(params.get("endocytosis_cap", base)),
    }


def _parse_unit(unit: str) -> tuple[str, str]:
    match = _RATE_UNIT_RE.fullmatch(str(unit))
    if match is None:
        raise ValueError(f"Unsupported biophysical unit '{unit}'")
    return match.group("prefix"), match.group("time_unit")


def convert_real_rate_to_step_unit(value: float, unit: str, step_unit: str) -> float:
    _, time_unit = _parse_unit(unit)
    value_f = float(value)
    if time_unit not in TIME_UNIT_TO_SECONDS:
        raise ValueError(f"Unsupported time unit '{time_unit}'")
    if step_unit not in TIME_UNIT_TO_SECONDS:
        raise ValueError(f"Unsupported step unit '{step_unit}'")
    return value_f * (TIME_UNIT_TO_SECONDS[step_unit] / TIME_UNIT_TO_SECONDS[time_unit])


def convert_real_distance_unit(value: float, unit: str) -> float:
    if str(unit) != "micron":
        raise ValueError(f"Unsupported distance unit '{unit}'")
    return float(value)


def default_cell_radius_from_config(cfg: AgentTypeCfg, *, world_dim: int) -> float:
    if cfg.physics.cell_radius is not None:
        return float(cfg.physics.cell_radius)
    if int(world_dim) > 0:
        return 0.5 * float(cfg.contact.radius)
    return 0.0


def family_cap_lookup(
    rate_name: str,
    *,
    production_cap: float,
    decay_cap: float,
    secreted_release_cap: float,
    default_cap: float,
) -> float:
    if rate_name in _PRODUCTION_KEYS:
        return float(production_cap)
    if rate_name in _DECAY_KEYS:
        return float(decay_cap)
    if rate_name in _SECRETED_RELEASE_KEYS:
        return float(secreted_release_cap)
    return float(default_cap)


def ordered_rate_cap_vector(
    dims: Mapping[str, int],
    *,
    production_cap: float,
    decay_cap: float,
    secreted_release_cap: float,
    default_cap: float,
) -> list[float]:
    ordered = [
        key
        for key in RATE_ORDER
        if key not in ("field_endocytosis", "tf_dt", "tf_sigma") and int(dims.get(key, 0)) > 0
    ]
    extras = [
        key
        for key, width in dims.items()
        if int(width) > 0 and key not in ordered and key not in ("vel", "p_birth", "p_differentiate", "p_die", "field_endocytosis", "tf_dt", "tf_sigma")
    ]
    caps: list[float] = []
    for key in tuple(ordered + extras):
        caps.extend(
            [
                family_cap_lookup(
                    key,
                    production_cap=production_cap,
                    decay_cap=decay_cap,
                    secreted_release_cap=secreted_release_cap,
                    default_cap=default_cap,
                )
            ]
            * int(dims[key])
        )
    return caps


def type_caps_from_resolved_metadata(
    type_name: str,
    *,
    resolved_metadata: Optional[Mapping[str, Any]],
    default_rate_cap: float,
    default_velocity_cap: float,
    default_cell_radius: float,
) -> ResolvedTypeCaps:
    type_data = (((resolved_metadata or {}).get("types") or {}).get(type_name) or {})
    return ResolvedTypeCaps(
        production_cap=float(type_data.get("production_cap", default_rate_cap)),
        decay_cap=float(type_data.get("decay_cap", default_rate_cap)),
        secreted_release_cap=float(type_data.get("secreted_release_cap", default_rate_cap)),
        endocytosis_cap=float(type_data.get("endocytosis_cap", default_rate_cap)),
        velocity_cap=float(type_data.get("velocity_cap", default_velocity_cap)),
        cell_radius=float(type_data.get("cell_radius", default_cell_radius)),
    )


def biophysical_analysis_metadata(
    *,
    step_duration: float,
    step_unit: str,
    resolved_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    if step_unit not in TIME_UNIT_TO_SECONDS:
        raise ValueError(f"Unsupported step unit '{step_unit}'")

    step_duration_f = float(step_duration)
    seconds_per_unit = float(TIME_UNIT_TO_SECONDS[step_unit])
    seconds_per_step = float(step_duration_f * seconds_per_unit)
    resolved = dict(resolved_metadata or {})
    material_unit_raw = resolved.get("material_unit")
    distance_unit_raw = resolved.get("distance_unit")
    material_unit = None if material_unit_raw is None else float(material_unit_raw)
    distance_unit = None if distance_unit_raw is None else float(distance_unit_raw)
    inverse_time_unit = f"1/{step_unit}"
    material_rate_unit = None if material_unit is None else f"molecule/{step_unit}"
    distance_rate_unit = None if distance_unit is None else f"micron/{step_unit}"

    return {
        "time": {
            "step_duration": step_duration_f,
            "step_unit": str(step_unit),
            "seconds_per_step_unit": seconds_per_unit,
            "seconds_per_step": seconds_per_step,
            "elapsed_time_per_step": step_duration_f,
            "elapsed_time_unit": str(step_unit),
        },
        "state_quantities": {
            "material_amount": {
                "numeric_to_real_multiplier": material_unit,
                "real_unit": "molecule" if material_unit is not None else None,
            },
            "distance": {
                "numeric_to_real_multiplier": distance_unit,
                "real_unit": "micron" if distance_unit is not None else None,
            },
            "cell_radius": {
                "numeric_to_real_multiplier": distance_unit,
                "real_unit": "micron" if distance_unit is not None else None,
            },
        },
        "action_families": {
            "production": {
                "numeric_to_real_multiplier": material_unit,
                "real_unit": material_rate_unit,
            },
            "decay": {
                "numeric_to_real_multiplier": 1.0,
                "real_unit": inverse_time_unit,
            },
            "secreted_release": {
                "head_numeric_to_real_multiplier": 1.0,
                "head_real_unit": inverse_time_unit,
                "realized_flux_amount_multiplier": material_unit,
                "realized_flux_unit": material_rate_unit,
                "realized_flux_state_quantity": "secreted_internal_amount",
            },
            "endocytosis": {
                "head_numeric_to_real_multiplier": 1.0,
                "head_real_unit": inverse_time_unit,
                "realized_flux_amount_multiplier": material_unit,
                "realized_flux_unit": material_rate_unit,
                "realized_flux_state_quantity": "sampled_field_amount",
            },
            "velocity": {
                "numeric_to_real_multiplier": distance_unit,
                "real_unit": distance_rate_unit,
            },
        },
        "resolved": {
            **resolved,
            "material_unit": material_unit,
            "distance_unit": distance_unit,
        },
    }


def biophysical_analysis_metadata_from_env(env: Any) -> Dict[str, Any]:
    resolved_metadata = None
    if hasattr(env, "biophysical_resolution_metadata"):
        try:
            resolved_metadata = env.biophysical_resolution_metadata()
        except Exception:
            resolved_metadata = None
    return biophysical_analysis_metadata(
        step_duration=float(getattr(env, "step_duration", 1.0)),
        step_unit=str(getattr(env, "step_unit", "hour")),
        resolved_metadata=resolved_metadata,
    )


def resolve_biophysical_constraints(
    exp: ExperimentCfg,
    policy_params: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    constraints = tuple(getattr(getattr(exp, "biophysics", None), "constraints", ()) or ())
    base_caps = base_rate_family_caps_from_policy_params(policy_params)
    base_rate_cap = base_rate_cap_from_policy_params(policy_params)
    types = tuple(exp.types.keys())
    type_caps: Dict[str, ResolvedTypeCaps] = {
        type_name: ResolvedTypeCaps(
            production_cap=base_caps["production_cap"],
            decay_cap=base_caps["decay_cap"],
            secreted_release_cap=base_caps["secreted_release_cap"],
            endocytosis_cap=base_caps["endocytosis_cap"],
            velocity_cap=float(exp.types[type_name].physics.vmax),
            cell_radius=default_cell_radius_from_config(exp.types[type_name], world_dim=exp.world.dim),
        )
        for type_name in types
    }
    material_unit: Optional[float] = None
    distance_unit: Optional[float] = None
    records: list[dict[str, Any]] = []
    step_unit = str(exp.time.step_unit)

    for index, constraint in enumerate(constraints):
        assert isinstance(constraint, BiophysicalConstraintCfg)
        targets = _constraint_targets(exp, constraint)
        anchored_unit: Optional[str] = None
        anchor_type: Optional[str] = None
        for type_name in targets:
            current = type_caps[type_name]
            if constraint.category == "production":
                real_value = convert_real_rate_to_step_unit(constraint.value, constraint.unit, step_unit)
                if material_unit is None:
                    material_unit = _anchor_unit(real_value, current.production_cap, constraint, type_name)
                    anchored_unit = "material_unit"
                    anchor_type = type_name
                next_cap = _tighten_cap(real_value / material_unit, current.production_cap)
                type_caps[type_name] = ResolvedTypeCaps(
                    production_cap=next_cap,
                    decay_cap=current.decay_cap,
                    secreted_release_cap=current.secreted_release_cap,
                    endocytosis_cap=current.endocytosis_cap,
                    velocity_cap=current.velocity_cap,
                    cell_radius=current.cell_radius,
                )
            elif constraint.category == "decay":
                real_value = convert_real_rate_to_step_unit(constraint.value, constraint.unit, step_unit)
                next_cap = _tighten_cap(real_value, current.decay_cap)
                type_caps[type_name] = ResolvedTypeCaps(
                    production_cap=current.production_cap,
                    decay_cap=next_cap,
                    secreted_release_cap=current.secreted_release_cap,
                    endocytosis_cap=current.endocytosis_cap,
                    velocity_cap=current.velocity_cap,
                    cell_radius=current.cell_radius,
                )
            elif constraint.category == "velocity":
                real_value = convert_real_rate_to_step_unit(constraint.value, constraint.unit, step_unit)
                if distance_unit is None:
                    distance_unit = _anchor_unit(real_value, current.velocity_cap, constraint, type_name)
                    anchored_unit = "distance_unit"
                    anchor_type = type_name
                next_cap = _tighten_cap(real_value / distance_unit, current.velocity_cap)
                type_caps[type_name] = ResolvedTypeCaps(
                    production_cap=current.production_cap,
                    decay_cap=current.decay_cap,
                    secreted_release_cap=current.secreted_release_cap,
                    endocytosis_cap=current.endocytosis_cap,
                    velocity_cap=next_cap,
                    cell_radius=current.cell_radius,
                )
            elif constraint.category == "secreted_flux":
                real_value = convert_real_rate_to_step_unit(constraint.value, constraint.unit, step_unit)
                source_max = _secreted_source_envelope_numeric(type_name, type_caps)
                baseline_flux = current.secreted_release_cap * source_max
                if material_unit is None:
                    material_unit = _anchor_unit(real_value, baseline_flux, constraint, type_name)
                    anchored_unit = "material_unit"
                    anchor_type = type_name
                next_cap = _tighten_cap(real_value / (source_max * material_unit), current.secreted_release_cap)
                type_caps[type_name] = ResolvedTypeCaps(
                    production_cap=current.production_cap,
                    decay_cap=current.decay_cap,
                    secreted_release_cap=next_cap,
                    endocytosis_cap=current.endocytosis_cap,
                    velocity_cap=current.velocity_cap,
                    cell_radius=current.cell_radius,
                )
            elif constraint.category == "endocytosis":
                real_value = convert_real_rate_to_step_unit(constraint.value, constraint.unit, step_unit)
                field_max = _endocytosed_field_envelope_numeric(exp, type_name, type_caps)
                baseline_flux = current.endocytosis_cap * field_max
                if material_unit is None:
                    material_unit = _anchor_unit(real_value, baseline_flux, constraint, type_name)
                    anchored_unit = "material_unit"
                    anchor_type = type_name
                next_cap = _tighten_cap(real_value / (field_max * material_unit), current.endocytosis_cap)
                type_caps[type_name] = ResolvedTypeCaps(
                    production_cap=current.production_cap,
                    decay_cap=current.decay_cap,
                    secreted_release_cap=current.secreted_release_cap,
                    endocytosis_cap=next_cap,
                    velocity_cap=current.velocity_cap,
                    cell_radius=current.cell_radius,
                )
            elif constraint.category == "cell_radius":
                real_value = convert_real_distance_unit(constraint.value, constraint.unit)
                if distance_unit is None:
                    distance_unit = _anchor_unit(real_value, current.cell_radius, constraint, type_name)
                    anchored_unit = "distance_unit"
                    anchor_type = type_name
                next_radius = max(real_value / distance_unit, 0.0)
                type_caps[type_name] = ResolvedTypeCaps(
                    production_cap=current.production_cap,
                    decay_cap=current.decay_cap,
                    secreted_release_cap=current.secreted_release_cap,
                    endocytosis_cap=current.endocytosis_cap,
                    velocity_cap=current.velocity_cap,
                    cell_radius=next_radius,
                )
            else:  # pragma: no cover - validated upstream
                raise ValueError(f"Unsupported biophysical category '{constraint.category}'")

        records.append(
            {
                "index": int(index),
                "scope": str(constraint.scope),
                "type": None if constraint.type is None else str(constraint.type),
                "category": str(constraint.category),
                "value": float(constraint.value),
                "unit": str(constraint.unit),
                "applied_types": list(targets),
                "anchored_unit": anchored_unit,
                "anchor_type": anchor_type,
            }
        )

    return {
        "material_unit": None if material_unit is None else float(material_unit),
        "distance_unit": None if distance_unit is None else float(distance_unit),
        "base_rate_cap": float(base_rate_cap),
        "base_velocity_caps": {
            type_name: float(exp.types[type_name].physics.vmax)
            for type_name in types
        },
        "base_cell_radii": {
            type_name: float(default_cell_radius_from_config(exp.types[type_name], world_dim=exp.world.dim))
            for type_name in types
        },
        "types": {
            type_name: type_caps[type_name].to_dict()
            for type_name in types
        },
        "constraints": records,
    }


def _tighten_cap(candidate: float, current: float) -> float:
    return float(min(float(current), max(float(candidate), 0.0)))


def _anchor_unit(real_value: float, numeric_upper_bound: float, constraint: BiophysicalConstraintCfg, type_name: str) -> float:
    numeric_upper_bound_f = float(numeric_upper_bound)
    if not math.isfinite(numeric_upper_bound_f) or numeric_upper_bound_f <= 0.0:
        raise ValueError(
            f"Cannot anchor shared biophysical unit from constraint '{constraint.category}' on type '{type_name}' "
            f"because the current numeric upper bound is {numeric_upper_bound_f}."
        )
    return float(real_value) / numeric_upper_bound_f


def _constraint_targets(exp: ExperimentCfg, constraint: BiophysicalConstraintCfg) -> tuple[str, ...]:
    if constraint.scope == "type":
        return (str(constraint.type),)
    return tuple(
        type_name
        for type_name, cfg in exp.types.items()
        if _type_supports_category(cfg, str(constraint.category), world_dim=exp.world.dim)
    )


def _type_supports_category(cfg: AgentTypeCfg, category: str, *, world_dim: int) -> bool:
    actions = cfg.actions
    if category == "production":
        return bool(actions.surface_prod_channels or actions.secreted_prod_channels or actions.receptor_prod_channels)
    if category == "decay":
        return bool(actions.surface_decay_channels or actions.secreted_decay_channels or actions.receptor_decay_channels)
    if category == "secreted_flux":
        return bool(actions.secreted_release_channels)
    if category == "endocytosis":
        return bool(actions.field_endocytosis_channels)
    if category == "velocity":
        return bool(actions.velocity) and not bool(cfg.physics.stationary)
    if category == "cell_radius":
        return int(world_dim) > 0
    return False


def _secreted_source_envelope_numeric(type_name: str, type_caps: Mapping[str, ResolvedTypeCaps]) -> float:
    source_max = float(type_caps[type_name].production_cap) / float(MIN_DECAY_RATE)
    if not math.isfinite(source_max) or source_max <= 0.0:
        raise ValueError(
            f"Cannot derive a positive secreted source envelope for type '{type_name}'. "
            "Secreted-flux constraints require a positive production cap."
        )
    return source_max


def _endocytosed_field_envelope_numeric(
    exp: ExperimentCfg,
    type_name: str,
    type_caps: Mapping[str, ResolvedTypeCaps],
) -> float:
    actions = exp.types[type_name].actions
    field_names = tuple(actions.field_endocytosis_channels)
    envelopes = [
        _field_envelope_numeric(exp, field_name, type_caps)
        for field_name in field_names
    ]
    if not envelopes:
        raise ValueError(f"Type '{type_name}' has no endocytosed fields.")
    finite = [float(v) for v in envelopes if math.isfinite(float(v))]
    if not finite:
        raise ValueError(f"Could not derive a finite field envelope for type '{type_name}'.")
    max_envelope = max(finite)
    if max_envelope <= 0.0:
        raise ValueError(
            f"Cannot derive a positive endocytosis field envelope for type '{type_name}'."
        )
    return max_envelope


def _field_envelope_numeric(
    exp: ExperimentCfg,
    field_name: str,
    type_caps: Mapping[str, ResolvedTypeCaps],
) -> float:
    field_cfg = exp.world.fields[field_name]
    if getattr(field_cfg, "environment_noise", None) is not None and float(field_cfg.environment_noise.scale) > 0.0:
        raise ValueError(
            f"Field '{field_name}' has multiplicative environment noise, so its maximum value cannot be bounded."
        )
    if getattr(field_cfg, "spatial_noise", None) is not None and float(field_cfg.spatial_noise.scale) > 0.0:
        raise ValueError(
            f"Field '{field_name}' has multiplicative spatial noise, so its maximum value cannot be bounded."
        )
    for fn_cfg in getattr(exp.exogenous, "functions", ()) or ():
        output_fields = list(getattr(fn_cfg, "output_fields", None) or ())
        if not output_fields and getattr(fn_cfg, "output_field", None):
            output_fields = [str(fn_cfg.output_field)]
        if field_name in output_fields:
            raise ValueError(
                f"Field '{field_name}' is driven by an exogenous function, so its maximum value cannot be bounded."
            )

    init_max = _field_init_max_numeric(exp, field_name)
    aggregate_flux = 0.0
    for producer_name, cfg in exp.types.items():
        if field_name not in cfg.actions.secreted_release_channels:
            continue
        source_max = _secreted_source_envelope_numeric(producer_name, type_caps)
        per_agent_flux = float(type_caps[producer_name].secreted_release_cap) * source_max
        aggregate_flux += float(cfg.max_agents) * per_agent_flux

    decay = float(field_cfg.decay)
    if aggregate_flux > 0.0 and decay <= 0.0:
        raise ValueError(
            f"Field '{field_name}' has non-positive decay but positive bounded secretion, so the field envelope is unbounded."
        )
    if aggregate_flux <= 0.0:
        return init_max
    steady_state = aggregate_flux / decay
    return float(max(init_max, steady_state))


def _field_init_max_numeric(exp: ExperimentCfg, field_name: str) -> float:
    field_cfg = exp.world.fields[field_name]
    if field_cfg.init_max is not None:
        return float(field_cfg.init_max)
    mode = str(field_cfg.init)
    if mode == "zero":
        return 0.0
    if mode == "one":
        return 1.0
    if mode == "random":
        return 1.0
    if mode == "proportional":
        return 4.0
    raise ValueError(f"Unsupported world field init mode '{mode}' for field '{field_name}'")
