# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence, Union

import yaml

from biomarl.config.schemas import (
    ActionsCfg,
    ActionScaleMutationCfg,
    AgentTypeCfg,
    StaticActionsCfg,
    BiochemChannelsCfg,
    BiophysicalConstraintCfg,
    ExperimentCfg,
    ExperimentTimeCfg,
    LifecycleMutationCfg,
    ObservationMutationCfg,
    PolicyMutationCfg,
    RewardsTermCfg,
    SensingNoiseCfg,
    SigmoidCfg,
    SusceptibilityCfg,
    MutationGroupCfg,
    TypeMutationsCfg,
    TypePerturbationsCfg,
    TransientPopulationPulseCfg,
    WorldCfg,
)
from biomarl.envs.core.exogenous import resolve_exogenous_functions
from biomarl.rewards.registry import (
    ALLOWED_REWARD_SCOPES,
    RewardRegistry,
    builtin_reward_registry,
    canonical_global_term_name,
    resolve_reward_registry,
    resolve_reward_scope,
)
from biomarl.utils.lifecycle import TIME_UNIT_TO_SECONDS, duration_in_unit

ALLOWED_CONTACT_REDUCERS = {"mean", "max", "sum", "count", "quantile"}
ALLOWED_AXES = {"x", "y"}
ALLOWED_MUTATION_MODES = {"sampled", "knockout", "lower quintile", "upper quintile", "one_hot"}
ALLOWED_TF_INIT_MODES = {
    "orthogonal_by_type",
    "random_by_type",
    "random_by_agent",
    "maximally_spaced_by_agent",
    "proportional",
}
ALLOWED_EXO_TIME_MODES = {"constant", "linear", "sine", "sine_daily_noise", "random_steps"}
ALLOWED_EXO_REDUCERS = {"mean", "sum", "first", "max", "min"}
ALLOWED_OBSERVATION_MUTATION_TIMINGS = {"initialized", "during", "growth"}
ALLOWED_LIFECYCLE_MUTATION_TIMINGS = {
    "initialized",
    "during",
    "growth",
    "introduction",
}
ALLOWED_OBSERVATION_MUTATION_MODES = {"gaussian", "lognormal", "scale"}
ACTION_SCALE_TARGET_HEADS = {
    "surface_prod": "surface_prod_channels",
    "surface_decay": "surface_decay_channels",
    "secreted_prod": "secreted_prod_channels",
    "secreted_decay": "secreted_decay_channels",
    "secreted_release": "secreted_release_channels",
    "receptor_prod": "receptor_prod_channels",
    "receptor_decay": "receptor_decay_channels",
    "field_endocytosis": "field_endocytosis_channels",
}
ALLOWED_TIME_UNITS = set(TIME_UNIT_TO_SECONDS.keys())
ALLOWED_BIOPHYSICAL_SCOPES = {"global", "type"}
ALLOWED_BIOPHYSICAL_CATEGORIES = {"production", "decay", "secreted_flux", "endocytosis", "velocity", "cell_radius"}
ALLOWED_MACHINERY_STRESS_FAMILIES = {"surface", "secreted"}
ALLOWED_WORLD_BOUNDARIES = {"wrap", "reflect", "clamp"}
ALLOWED_FIELD_SOLVERS = {"explicit", "spectral_wrap", "implicit_lod", "spectral_neumann"}
ALLOWED_WORLD_SYMMETRIES = {"all", "x", "y"}
_BIOPHYSICAL_RATE_UNIT_RE = re.compile(r"^(?P<prefix>molecule|micron|1)/(?P<time_unit>second|minute|hour|day)$")


def assert_subset(sub: Iterable[str], sup: Iterable[str], msg: str) -> None:
    sup_set = set(sup)
    missing = [k for k in sub if k not in sup_set]
    if missing:
        raise ValueError(f"{msg}: {missing}")


def _ensure_unique(names: Sequence[str], context: str) -> None:
    seen = set()
    duplicates = sorted({name for name in names if name in seen or seen.add(name)})
    if duplicates:
        raise ValueError(f"{context} contains duplicates: {duplicates}")


def _ensure_probability(value: float, context: str) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{context} must be in [0, 1], got {value}")


def _ensure_nonnegative_finite(value: float, context: str) -> None:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{context} must be finite, got {value}")
    if fval < 0.0:
        raise ValueError(f"{context} must be >= 0, got {value}")


def _ensure_time_unit(value: str, context: str) -> None:
    if value not in ALLOWED_TIME_UNITS:
        allowed = "', '".join(sorted(ALLOWED_TIME_UNITS))
        raise ValueError(f"{context} must be one of '{allowed}', got '{value}'")

def _ensure_int(value: int, context: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be an int, got {value!r}") from exc

def _ensure_nonnegative_int(value: int, context: str) -> None:
    iv = _ensure_int(value, context)
    if iv < 0:
        raise ValueError(f"{context} must be >= 0, got {iv}")

def _validate_int_range(cfg, context: str, *, min_value: int = 0) -> None:
    _ensure_nonnegative_int(cfg.min, f"{context}.min")
    _ensure_nonnegative_int(cfg.max, f"{context}.max")
    if int(cfg.min) < int(min_value):
        raise ValueError(f"{context}.min must be >= {min_value}, got {cfg.min}")
    if int(cfg.max) < int(cfg.min):
        raise ValueError(f"{context}.max must be >= {context}.min, got min={cfg.min} max={cfg.max}")

def _validate_signed_int_range(cfg, context: str) -> None:
    min_v = _ensure_int(cfg.min, f"{context}.min")
    max_v = _ensure_int(cfg.max, f"{context}.max")
    if max_v < min_v:
        raise ValueError(f"{context}.max must be >= {context}.min, got min={min_v} max={max_v}")

def _validate_transient_population_pulse(
    name: str, cfg: TransientPopulationPulseCfg, *, max_agents: int, world_dim: int
) -> None:
    if not cfg.enabled:
        return
    context = f"[{name}] perturbations.transient_population_pulse"
    if cfg.kind not in ("size", "disc", "rectangle"):
        raise ValueError(f"{context}.kind must be 'size', 'disc', or 'rectangle'")
    _validate_signed_int_range(cfg.delta, f"[{name}] perturbations.transient_population_pulse.delta")
    _validate_int_range(cfg.interval_steps, f"[{name}] perturbations.transient_population_pulse.interval_steps", min_value=1)
    if cfg.step_windows:
        if cfg.repeat:
            raise ValueError(f"{context}.step_windows requires repeat=False")
        previous_max = 0
        for index, window in enumerate(cfg.step_windows):
            _validate_int_range(window, f"{context}.step_windows[{index}]", min_value=1)
            if window.min <= previous_max:
                raise ValueError(f"{context}.step_windows must be ordered and disjoint")
            previous_max = window.max
    if cfg.kind != "size":
        if world_dim != 2:
            raise ValueError(f"{context} focal regions require world.dim == 2")
        if cfg.delta.min != 0 or cfg.delta.max != 0 or cfg.clamp_after is not None:
            raise ValueError(f"{context} focal regions require zero delta and no clamp_after")
        for axis in ("x", "y"):
            value = getattr(cfg, axis)
            bounds = getattr(cfg, f"{axis}_range")
            if (value is None) == (bounds is None):
                raise ValueError(f"{context}.{axis} must specify exactly one of {axis} or {axis}_range")
            if bounds is None:
                if not math.isfinite(float(value)):
                    raise ValueError(f"{context}.{axis} must be finite")
            else:
                if not all(math.isfinite(float(v)) for v in (bounds.min, bounds.max)):
                    raise ValueError(f"{context}.{axis}_range endpoints must be finite")
                if float(bounds.max) < float(bounds.min):
                    raise ValueError(f"{context}.{axis}_range.max must be >= min")
        required = ("radius",) if cfg.kind == "disc" else ("width", "height")
        for attr in (*required, "angle_degrees"):
            value = getattr(cfg, attr)
            if value is None or not math.isfinite(float(value)):
                raise ValueError(f"{context}.{attr} must be finite and specified")
        for attr in required:
            if float(getattr(cfg, attr)) <= 0:
                raise ValueError(f"{context}.{attr} must be > 0")
    unused = {
        "size": ("x", "y", "x_range", "y_range", "radius", "width", "height"),
        "disc": ("width", "height"),
        "rectangle": ("radius",),
    }[cfg.kind]
    if any(getattr(cfg, attr) is not None for attr in unused):
        raise ValueError(f"{context}: {', '.join(unused)} do not apply to kind '{cfg.kind}'")
    if cfg.kind != "rectangle" and cfg.angle_degrees != 0:
        raise ValueError(f"{context}.angle_degrees applies only to kind 'rectangle'")
    if cfg.clamp_after is not None:
        clamp = cfg.clamp_after
        _ensure_nonnegative_int(clamp.min_alive, f"[{name}] perturbations.transient_population_pulse.clamp_after.min_alive")
        _ensure_nonnegative_int(clamp.max_alive, f"[{name}] perturbations.transient_population_pulse.clamp_after.max_alive")
        if int(clamp.max_alive) < int(clamp.min_alive):
            raise ValueError(
                f"[{name}] perturbations.transient_population_pulse.clamp_after.max_alive must be >= min_alive"
            )
        if int(clamp.max_alive) > int(max_agents):
            raise ValueError(
                f"[{name}] perturbations.transient_population_pulse.clamp_after.max_alive must be <= max_agents"
            )


def _validate_initial_placement(name: str, cfg, world: WorldCfg) -> None:
    if int(world.dim) == 0:
        placements = getattr(cfg, "placements", None)
        if placements:
            raise ValueError(f"[{name}] initial_placement.placements requires a spatial world")
        mode = getattr(cfg, "mode", "uniform")
        if mode != "uniform":
            raise ValueError(f"[{name}] initial_placement mode '{mode}' requires a spatial world")
        return

    dim = int(world.dim)
    world_size = [float(v) for v in world.size[:dim]]

    def _validate_region(region, path: str, *, allow_fraction: bool) -> Optional[float]:
        mode = getattr(region, "mode", "uniform")
        if mode not in {"uniform", "box", "point", "annulus"}:
            raise ValueError(
                f"[{name}] {path}.mode must be one of 'uniform', 'box', 'point', or 'annulus'"
            )

        spacing = getattr(region, "spacing", "random")
        if spacing not in {"random", "equal", "hex"}:
            raise ValueError(
                f"[{name}] {path}.spacing must be one of 'random', 'equal', or 'hex'"
            )
        if spacing == "equal" and mode not in {"box", "annulus"}:
            raise ValueError(f"[{name}] {path}.spacing='equal' is supported for box or annulus placements")
        if spacing == "hex" and mode != "annulus":
            raise ValueError(
                f"[{name}] {path}.spacing='hex' is supported only for annulus placements"
            )

        fraction = getattr(region, "fraction", None)
        if fraction is not None:
            if not allow_fraction:
                raise ValueError(f"[{name}] {path}.fraction is only supported inside initial_placement.placements")
            _ensure_nonnegative_finite(fraction, f"[{name}] {path}.fraction")
            if float(fraction) <= 0.0:
                raise ValueError(f"[{name}] {path}.fraction must be > 0")
            if float(fraction) > 1.0:
                raise ValueError(f"[{name}] {path}.fraction must be <= 1.0")

        def _validate_coord(values, context: str) -> list[float]:
            coord_path = f"{path}.{context}"
            if values is None:
                raise ValueError(f"[{name}] {coord_path} must be provided for mode '{mode}'")
            vals = list(values)
            if len(vals) != dim:
                raise ValueError(f"[{name}] {coord_path} must have {dim} entries")
            out = []
            for axis, value in enumerate(vals):
                _ensure_nonnegative_finite(value, f"[{name}] {coord_path}[{axis}]")
                fval = float(value)
                if fval > world_size[axis]:
                    raise ValueError(
                        f"[{name}] {coord_path}[{axis}] must be <= world.size[{axis}]"
                    )
                out.append(fval)
            return out

        if mode == "uniform":
            return fraction
        if mode == "point":
            _validate_coord(getattr(region, "point", None), "point")
            return fraction
        if mode == "annulus":
            if dim != 2:
                raise ValueError(f"[{name}] {path} mode 'annulus' requires a 2D world")
            center = getattr(region, "center", None)
            if center is not None:
                _validate_coord(center, "center")
            radius_min = getattr(region, "radius_min", None)
            radius_max = getattr(region, "radius_max", None)
            if radius_min is None:
                raise ValueError(f"[{name}] {path}.radius_min must be provided for mode 'annulus'")
            if radius_max is None:
                raise ValueError(f"[{name}] {path}.radius_max must be provided for mode 'annulus'")
            _ensure_nonnegative_finite(radius_min, f"[{name}] {path}.radius_min")
            _ensure_nonnegative_finite(radius_max, f"[{name}] {path}.radius_max")
            if float(radius_max) < float(radius_min):
                raise ValueError(
                    f"[{name}] {path}.radius_max must be >= initial_placement.radius_min"
                )
            if spacing == "hex" and float(radius_min) != 0.0:
                raise ValueError(
                    f"[{name}] {path}.spacing='hex' requires radius_min=0"
                )
            if spacing == "hex" and float(radius_max) <= 0.0:
                raise ValueError(
                    f"[{name}] {path}.spacing='hex' requires radius_max > 0"
                )
            return fraction

        low = _validate_coord(getattr(region, "min", None), "min")
        high = _validate_coord(getattr(region, "max", None), "max")
        for axis, (lo, hi) in enumerate(zip(low, high)):
            if hi < lo:
                raise ValueError(
                    f"[{name}] {path}.max[{axis}] must be >= initial_placement.min[{axis}]"
                )
        return fraction

    placements = getattr(cfg, "placements", None)
    if placements is not None:
        if not placements:
            raise ValueError(f"[{name}] initial_placement.placements must be non-empty")
        fractions = []
        for idx, placement in enumerate(placements):
            fractions.append(
                _validate_region(
                    placement,
                    f"initial_placement.placements[{idx}]",
                    allow_fraction=True,
                )
            )
        provided = [fraction is not None for fraction in fractions]
        if any(provided) and not all(provided):
            raise ValueError(f"[{name}] initial_placement.placements fractions must be all provided or all omitted")
        if all(provided):
            total = sum(float(fraction) for fraction in fractions if fraction is not None)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"[{name}] initial_placement.placements fractions must sum to 1.0")
        return

    _validate_region(cfg, "initial_placement", allow_fraction=False)


def _validate_world_field_perturbation(world: WorldCfg) -> None:
    cfg = getattr(world, "field_perturbation", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return

    _validate_int_range(cfg.interval_steps, "world.field_perturbation.interval_steps", min_value=1)
    if not cfg.field_scales:
        raise ValueError("world.field_perturbation.field_scales must specify at least one world field")

    for field_name, scale in cfg.field_scales.items():
        if str(field_name) not in world.fields:
            raise ValueError(
                f"world.field_perturbation.field_scales references unknown world field '{field_name}'"
            )
        _ensure_nonnegative_finite(
            scale,
            f"world.field_perturbation.field_scales['{field_name}']",
        )
        if float(scale) > 1.0:
            raise ValueError(
                f"world.field_perturbation.field_scales['{field_name}'] must be <= 1"
            )


def _validate_biochem(name: str, channels: BiochemChannelsCfg, world: WorldCfg) -> None:
    _ensure_unique(channels.surface, f"[{name}] biochem.surface")
    _ensure_unique(channels.secreted, f"[{name}] biochem.secreted")
    _ensure_unique(channels.receptors, f"[{name}] biochem.receptors")
    if channels.tf_dim <= 0:
        raise ValueError(f"[{name}] biochem.tf_dim must be > 0")
    _ensure_nonnegative_finite(channels.tf_update_alpha, f"[{name}] biochem.tf_update_alpha")
    if channels.tf_init_mode not in ALLOWED_TF_INIT_MODES:
        allowed = "', '".join(sorted(ALLOWED_TF_INIT_MODES))
        raise ValueError(
            f"[{name}] biochem.tf_init_mode must be one of '{allowed}', got '{channels.tf_init_mode}'"
        )
    tf_init_field = getattr(channels, "tf_init_field", None)
    if channels.tf_init_mode == "proportional":
        if not isinstance(tf_init_field, str) or not tf_init_field.strip():
            raise ValueError(f"[{name}] biochem.tf_init_field is required when tf_init_mode is proportional")
        tf_init_field = tf_init_field.strip()
        if tf_init_field not in world.fields:
            raise ValueError(
                f"[{name}] biochem.tf_init_field references unknown world field '{tf_init_field}'"
            )
        field_cfg = world.fields[tf_init_field]
        if field_cfg.init_min is None or field_cfg.init_max is None:
            raise ValueError(
                f"[{name}] biochem.tf_init_field '{tf_init_field}' requires source world field init_min/init_max"
            )
        if not math.isfinite(float(field_cfg.init_max)) or float(field_cfg.init_max) <= 0.0:
            raise ValueError(
                f"[{name}] biochem.tf_init_field '{tf_init_field}' requires source world field init_max > 0"
            )
    elif tf_init_field is not None:
        raise ValueError(f"[{name}] biochem.tf_init_field is only valid when tf_init_mode is proportional")

    tf_init_state_count = getattr(channels, "tf_init_state_count", None)
    tf_init_state_std = getattr(channels, "tf_init_state_std", None)
    if channels.tf_init_mode == "maximally_spaced_by_agent":
        if (
            isinstance(tf_init_state_count, bool)
            or not isinstance(tf_init_state_count, int)
            or tf_init_state_count <= 0
        ):
            raise ValueError(
                f"[{name}] biochem.tf_init_state_count must be a positive integer when "
                "tf_init_mode is maximally_spaced_by_agent"
            )
        if tf_init_state_std is None:
            raise ValueError(
                f"[{name}] biochem.tf_init_state_std is required when "
                "tf_init_mode is maximally_spaced_by_agent"
            )
        _ensure_nonnegative_finite(tf_init_state_std, f"[{name}] biochem.tf_init_state_std")
    elif tf_init_state_count is not None or tf_init_state_std is not None:
        raise ValueError(
            f"[{name}] biochem.tf_init_state_count and biochem.tf_init_state_std are only valid "
            "when tf_init_mode is maximally_spaced_by_agent"
        )


def resolve_differentiate_child_names(
    parent_name: str,
    actions: ActionsCfg,
) -> tuple[str, ...]:
    """Return the local child ordering for differentiation actions."""
    if not actions.differentiate:
        return ()
    return (parent_name, *tuple(actions.differentiate_targets))


def _validate_actions(
    name: str,
    actions: ActionsCfg,
    channels: BiochemChannelsCfg,
    world: WorldCfg,
    *,
    type_names: Sequence[str],
    secreted_release_exemptions: Sequence[str] = (),
) -> None:
    surface = channels.surface
    secreted = channels.secreted
    receptors = channels.receptors
    release_exempt = set(secreted_release_exemptions)

    if not isinstance(actions.velocity_requires_contact, bool):
        raise ValueError(f"[{name}] actions.velocity_requires_contact must be boolean")
    if actions.velocity_requires_contact and world.dim == 0:
        raise ValueError(f"[{name}] actions.velocity_requires_contact requires a spatial world")

    assert_subset(actions.surface_prod_channels, surface, f"[{name}] surface_prod_channels not found in biochem.surface")
    assert_subset(actions.surface_decay_channels, surface, f"[{name}] surface_decay_channels not found in biochem.surface")
    assert_subset(actions.secreted_prod_channels, secreted, f"[{name}] secreted_prod_channels not found in biochem.secreted")
    assert_subset(actions.secreted_decay_channels, secreted, f"[{name}] secreted_decay_channels not found in biochem.secreted")
    assert_subset(actions.receptor_prod_channels, receptors, f"[{name}] receptor_prod_channels not found in biochem.receptors")
    assert_subset(actions.receptor_decay_channels, receptors, f"[{name}] receptor_decay_channels not found in biochem.receptors")

    if secreted:
        expected_release_channels = [channel for channel in secreted if channel not in release_exempt]
        if actions.secreted_release_channels != expected_release_channels:
            raise ValueError(
                f"[{name}] secreted_release_channels must match non-stress biochem.secreted channels to align efflux deposition"
            )
    elif actions.secreted_release_channels:
        raise ValueError(f"[{name}] secreted_release_channels configured without biochem.secreted channels")

    assert_subset(
        actions.secreted_release_channels,
        world.fields.keys(),
        f"[{name}] secreted_release_channels must exist in world.fields",
    )

    _ensure_unique(actions.field_endocytosis_channels, f"[{name}] field_endocytosis_channels")
    assert_subset(
        actions.field_endocytosis_channels,
        world.fields.keys(),
        f"[{name}] field_endocytosis_channels must exist in world.fields",
    )

    if actions.clip_rates is not None and actions.clip_rates < 0:
        raise ValueError(f"[{name}] actions.clip_rates must be non-negative")

    _ensure_nonnegative_finite(actions.proliferation.min_division_time, f"[{name}] actions.proliferation.min_division_time")
    _ensure_nonnegative_finite(actions.death.min_death_time, f"[{name}] actions.death.min_death_time")
    _ensure_time_unit(actions.proliferation.min_division_time_unit, f"[{name}] actions.proliferation.min_division_time_unit")
    _ensure_time_unit(actions.death.min_death_time_unit, f"[{name}] actions.death.min_death_time_unit")

    if actions.stem and not actions.differentiate:
        raise ValueError(f"[{name}] actions.stem requires actions.differentiate")
    if actions.stem and not actions.proliferation.enabled:
        raise ValueError(f"[{name}] actions.stem requires actions.proliferation")

    if actions.differentiate_targets:
        if not actions.differentiate:
            raise ValueError(f"[{name}] actions.differentiate_targets requires actions.differentiate")
        _ensure_unique(actions.differentiate_targets, f"[{name}] actions.differentiate_targets")
        assert_subset(
            actions.differentiate_targets,
            type_names,
            f"[{name}] actions.differentiate_targets references unknown types",
        )
        if name in actions.differentiate_targets:
            raise ValueError(f"[{name}] actions.differentiate_targets must exclude the parent type '{name}'")

def _validate_static_actions(
    name: str,
    trainable: bool,
    has_policy_init: bool,
    static_cfg: StaticActionsCfg,
    actions: ActionsCfg,
    channels: BiochemChannelsCfg,
    *,
    type_names: Sequence[str],
) -> None:
    if static_cfg.random_move_scale < 0:
        raise ValueError(f"[{name}] static_actions.random_move_scale must be >= 0")

    def _check_block(label: str, channel_list: Sequence[str], values: dict, require_all: bool):
        assert_subset(values.keys(), channel_list, f"[{name}] static_actions.{label} references unknown channels")
        negatives = [k for k, v in values.items() if float(v) < 0]
        if negatives:
            raise ValueError(f"[{name}] static_actions.{label} must be non-negative, got negatives for {negatives}")
        if require_all:
            missing = [c for c in channel_list if c not in values]
            if missing:
                raise ValueError(f"[{name}] static_actions.{label} missing values for channels: {missing}")

    require_all = (not trainable) and (not has_policy_init)
    _check_block("surface_prod", actions.surface_prod_channels, static_cfg.surface_prod, require_all)
    _check_block("surface_decay", actions.surface_decay_channels, static_cfg.surface_decay, require_all)
    _check_block("secreted_prod", actions.secreted_prod_channels, static_cfg.secreted_prod, require_all)
    _check_block("secreted_decay", actions.secreted_decay_channels, static_cfg.secreted_decay, require_all)
    _check_block("secreted_release", actions.secreted_release_channels, static_cfg.secreted_release, require_all)
    _check_block("field_endocytosis", actions.field_endocytosis_channels, static_cfg.field_endocytosis, require_all)
    _check_block("receptor_prod", actions.receptor_prod_channels, static_cfg.receptor_prod, require_all)
    _check_block("receptor_decay", actions.receptor_decay_channels, static_cfg.receptor_decay, require_all)

    if static_cfg.differentiate:
        if not actions.differentiate:
            raise ValueError(f"[{name}] static_actions.differentiate requires actions.differentiate")
        assert_subset(
            static_cfg.differentiate.keys(),
            type_names,
            f"[{name}] static_actions.differentiate references unknown types",
        )
        allowed_children = set(resolve_differentiate_child_names(name, actions))
        total = 0.0
        for key, value in static_cfg.differentiate.items():
            _ensure_probability(value, f"[{name}] static_actions.differentiate[{key}]")
            if key not in allowed_children:
                raise ValueError(
                    f"[{name}] static_actions.differentiate[{key}] is not allowed by actions.differentiate_targets"
                )
            total += float(value)
        if abs(total - 1.0) > 1e-3:
            raise ValueError(
                f"[{name}] static_actions.differentiate probabilities must sum to 1 (got {total})"
            )

    if trainable or has_policy_init:
        return
    # Untrainable types must not emit proliferation/death via actions
    if actions.proliferation.enabled:
        raise ValueError(f"[{name}] untrainable types must not enable actions.proliferation")
    if actions.death.enabled:
        raise ValueError(f"[{name}] untrainable types must not enable actions.death")


def _validate_observables(name: str, cfg: AgentTypeCfg, world: WorldCfg) -> None:
    surface = set(cfg.biochem.surface)
    fields = set(world.fields.keys())
    layout = cfg.observables.so2_layout(world.dim)
    if layout and cfg.actions.velocity and not cfg.physics.stationary:
        if not layout.vectors:
            raise ValueError("SO(2) steering requires a grad or contactdir source")
        if cfg.static_actions.random_move_scale > 0:
            raise ValueError("SO(2) steering is incompatible with the Cartesian random move override")
    for feature in layout.sources if layout else cfg.observables.features:
        if feature.startswith("field:"):
            parts = feature.split(":")
            if len(parts) < 2 or not parts[1]:
                raise ValueError(f"[{name}] invalid field observable '{feature}'")
            chan = parts[1]
            if chan not in fields:
                raise ValueError(f"[{name}] field observable references unknown field '{chan}'")
        elif feature.startswith("grad:"):
            parts = feature.split(":")
            if len(parts) < 3:
                raise ValueError(f"[{name}] invalid grad observable '{feature}'")
            chan, axis = parts[1], parts[2]
            if chan not in fields:
                raise ValueError(f"[{name}] grad observable references unknown field '{chan}'")
            if axis not in ALLOWED_AXES:
                raise ValueError(f"[{name}] grad observable uses unsupported axis '{axis}'")
        elif feature.startswith("contact:"):
            parts = feature.split(":")
            if len(parts) < 3:
                raise ValueError(f"[{name}] invalid contact observable '{feature}'")
            ligand, reducer = parts[1], parts[2]
            if ligand not in surface:
                raise ValueError(f"[{name}] contact observable references unknown surface channel '{ligand}'")
            if reducer not in ALLOWED_CONTACT_REDUCERS:
                raise ValueError(f"[{name}] contact observable uses unsupported reducer '{reducer}'")
        elif feature.startswith("contactdir:"):
            parts = feature.split(":")
            if len(parts) != 3:
                raise ValueError(f"[{name}] invalid contactdir observable '{feature}'")
            ligand, axis = parts[1], parts[2]
            if ligand not in surface:
                raise ValueError(f"[{name}] contactdir observable references unknown surface channel '{ligand}'")
            if axis not in ALLOWED_AXES:
                raise ValueError(f"[{name}] contactdir observable uses unsupported axis '{axis}'")
        elif feature.startswith("self:vel:"):
            axis = feature.split(":")[-1]
            if axis not in ALLOWED_AXES:
                raise ValueError(f"[{name}] self velocity observable uses unsupported axis '{axis}'")
        elif feature.startswith("population:count"):
            pass
        else:
            raise ValueError(f"[{name}] unknown observable feature '{feature}'")


def _tf_channel_names(tf_dim: int) -> Sequence[str]:
    return [f"TF{i}" for i in range(tf_dim)]


def _validate_sigmoid(name: str, cfg: SigmoidCfg) -> None:
    if cfg.steepness <= 0:
        raise ValueError(f"[{name}] susceptibility steepness must be > 0")
    if getattr(cfg, "reducer", "mean") not in {"mean", "sum"}:
        raise ValueError(f"[{name}] susceptibility reducer must be one of ['mean', 'sum']")


def _validate_susceptibility(name: str, sus: SusceptibilityCfg, channels: BiochemChannelsCfg, world: WorldCfg) -> None:
    if sus is None:
        return
    if sus.surface:
        assert_subset(
            sus.surface.keys(),
            channels.surface,
            f"[{name}] susceptibility.surface references unknown surface channels",
        )
        for chan, cfg in sus.surface.items():
            _validate_sigmoid(f"{name}.susceptibility.surface[{chan}]", cfg)
    if sus.field:
        assert_subset(
            sus.field.keys(),
            world.fields.keys(),
            f"[{name}] susceptibility.field references unknown world fields",
        )
        for chan, cfg in sus.field.items():
            _validate_sigmoid(f"{name}.susceptibility.field[{chan}]", cfg)


def _field_substep_count(exp: ExperimentCfg) -> int:
    solver = getattr(getattr(exp, "world", None), "field_solver", None)
    substep_duration = getattr(solver, "substep_duration", None)
    if substep_duration is None:
        return 1
    _ensure_nonnegative_finite(substep_duration, "world.field_solver.substep_duration")
    if float(substep_duration) <= 0.0:
        raise ValueError(
            f"world.field_solver.substep_duration must be > 0, got {substep_duration}"
        )
    substep_unit = str(getattr(solver, "substep_unit", "hour"))
    _ensure_time_unit(substep_unit, "world.field_solver.substep_unit")
    substep_in_step_unit = duration_in_unit(
        float(substep_duration),
        substep_unit,
        exp.time.step_unit,
    )
    outer_dt = float(exp.time.step_duration)
    if substep_in_step_unit <= 0.0:
        raise ValueError("world.field_solver.substep_duration must be > 0")
    ratio = outer_dt / substep_in_step_unit
    rounded = int(round(ratio))
    if rounded < 1:
        raise ValueError(
            "world.field_solver.substep_duration must be <= time.step_duration"
        )
    tolerance = 1e-9 * max(1.0, abs(ratio))
    if abs(ratio - float(rounded)) > tolerance:
        raise ValueError(
            "time.step_duration must be an integer multiple of "
            "world.field_solver.substep_duration"
        )
    return rounded


def _validate_exogenous(exp: ExperimentCfg) -> None:
    exo = getattr(exp, "exogenous", None)
    if exo is None:
        return
    field_names = set(exp.world.fields.keys())
    surface_names = set()
    for cfg in exp.types.values():
        surface_names.update(cfg.biochem.surface)

    if exo.surface_density is not None and exo.surface_density.gaussian_sigma_scale < 0:
        raise ValueError("exogenous.surface_density.gaussian_sigma_scale must be >= 0")

    field_substeps = _field_substep_count(exp)
    _ensure_unique(getattr(exo, "providers", ()), "exogenous.providers")
    exogenous_functions = resolve_exogenous_functions(exo)
    valid_funcs = set(exogenous_functions.keys())
    for idx, fn in enumerate(exo.functions):
        if fn.name not in valid_funcs:
            raise ValueError(f"exogenous.functions[{idx}] unknown function '{fn.name}'")
        output_fields = list(fn.output_fields) if fn.output_fields else ([fn.output_field] if fn.output_field else [])
        if not output_fields:
            raise ValueError(
                f"exogenous.functions[{idx}] must define output_field or output_fields"
            )
        _ensure_unique(output_fields, f"exogenous.functions[{idx}].output_fields")
        for fld in output_fields:
            if fld not in field_names:
                raise ValueError(
                    f"exogenous.functions[{idx}].output_fields references unknown world field '{fld}'"
                )
        if fn.output_field and fn.output_field not in field_names:
            raise ValueError(
                f"exogenous.functions[{idx}].output_field references unknown world field '{fn.output_field}'"
            )
        for fld in fn.input_fields:
            if fld not in field_names:
                raise ValueError(
                    f"exogenous.functions[{idx}].input_fields references unknown world field '{fld}'"
                )
        for lig in fn.surface_ligands:
            if lig in surface_names:
                continue
            source_parts = str(lig).split(":")
            is_lifecycle_mutation_source = (
                len(source_parts) == 3
                and source_parts[0] == "mutation"
                and source_parts[1] in exp.types
                and source_parts[2] == "lifecycle"
            )
            if not is_lifecycle_mutation_source:
                raise ValueError(
                    f"exogenous.functions[{idx}].surface_ligands references unknown ligand "
                    f"or mutation-density source '{lig}'"
                )
            source_type = source_parts[1]
            mutations = exp.types[source_type].perturbations.mutations
            if mutations.lifecycle is None:
                raise ValueError(
                    f"exogenous.functions[{idx}].surface_ligands mutation-density source "
                    f"'{lig}' requires lifecycle mutations on type '{source_type}'"
                )
        if fn.mode not in ("set", "add"):
            raise ValueError(
                f"exogenous.functions[{idx}].mode must be 'set' or 'add' (got '{fn.mode}')"
            )

        definition = exogenous_functions[fn.name]
        if definition.validator is not None:
            definition.validator(
                exp,
                fn,
                output_fields,
                field_substeps,
                f"exogenous.functions[{idx}]",
            )

        if fn.name == "abs_deviation" and not fn.input_fields:
            raise ValueError(f"exogenous.functions[{idx}] 'abs_deviation' requires input_fields")
        if fn.name == "abs_deviation":
            target_field = fn.params.get("target_field", None)
            if target_field is not None:
                if str(target_field) not in fn.input_fields:
                    raise ValueError(
                        f"exogenous.functions[{idx}] target_field '{target_field}' must be listed in input_fields"
                    )
                if len(fn.input_fields) < 2:
                    raise ValueError(
                        f"exogenous.functions[{idx}] target_field requires at least one non-target input field"
                    )
        if fn.name == "spatial_composition_deviation":
            context = f"exogenous.functions[{idx}] 'spatial_composition_deviation'"
            if exp.world.dim != 2:
                raise ValueError(f"{context} requires a 2D world")
            if len(fn.input_fields) != 3:
                raise ValueError(f"{context} requires exactly 3 input_fields")
            if len(output_fields) != 1:
                raise ValueError(f"{context} requires exactly one output field")
            metric = str(fn.params.get("metric", "total_variation"))
            if metric != "total_variation":
                raise ValueError(f"{context} metric must be 'total_variation'")
            palette = fn.params.get("palette")
            if not isinstance(palette, Mapping) or not palette:
                raise ValueError(f"{context} palette must be a non-empty mapping")
            for symbol, values in palette.items():
                if not isinstance(symbol, str) or len(symbol) != 1:
                    raise ValueError(f"{context} palette keys must be single-character strings")
                if not isinstance(values, (list, tuple)) or len(values) != len(fn.input_fields):
                    raise ValueError(
                        f"{context} palette['{symbol}'] must contain {len(fn.input_fields)} values"
                    )
                numeric = [float(value) for value in values]
                if any(not math.isfinite(value) or value < 0.0 for value in numeric):
                    raise ValueError(f"{context} palette['{symbol}'] values must be finite and >= 0")
                if not math.isclose(sum(numeric), 1.0, rel_tol=0.0, abs_tol=1e-6):
                    raise ValueError(f"{context} palette['{symbol}'] must sum to 1")
            target_family = str(fn.params.get("target_family", "fixed_rows"))
            if target_family not in ("fixed_rows", "permuted_bands", "random_mixture"):
                raise ValueError(
                    f"{context} target_family must be 'fixed_rows', "
                    "'permuted_bands', or 'random_mixture'"
                )
            target_schedule = str(fn.params.get("target_schedule", "static"))
            if target_schedule not in ("static", "switch", "interpolate"):
                raise ValueError(
                    f"{context} target_schedule must be 'static', 'switch', "
                    "or 'interpolate'"
                )
            height, width = exp.world.grid
            if target_family == "fixed_rows":
                if target_schedule != "static":
                    raise ValueError(
                        f"{context} fixed_rows supports only target_schedule='static'"
                    )
                rows = fn.params.get("target_rows")
                if not isinstance(rows, (list, tuple)):
                    raise ValueError(f"{context} target_rows must be a sequence")
                if len(rows) != height:
                    raise ValueError(f"{context} target_rows must have {height} rows")
                for row_idx, row in enumerate(rows):
                    if not isinstance(row, str) or len(row) != width:
                        raise ValueError(
                            f"{context} target_rows[{row_idx}] must be a string of width {width}"
                        )
                symbols = set("".join(rows))
                unknown_symbols = symbols - set(palette)
                if unknown_symbols:
                    unknown = "', '".join(sorted(unknown_symbols))
                    raise ValueError(
                        f"{context} target_rows contain unknown palette symbol(s) '{unknown}'"
                    )
            elif target_family == "permuted_bands":
                if width < 3:
                    raise ValueError(f"{context} permuted_bands requires grid width >= 3")
                band_symbols = fn.params.get("band_symbols", ["R", "G", "B"])
                if (
                    not isinstance(band_symbols, (list, tuple))
                    or len(band_symbols) != 3
                    or len(set(str(symbol) for symbol in band_symbols)) != 3
                ):
                    raise ValueError(
                        f"{context} band_symbols must contain exactly 3 unique symbols"
                    )
                missing = [
                    str(symbol)
                    for symbol in band_symbols
                    if str(symbol) not in palette
                ]
                if missing:
                    raise ValueError(
                        f"{context} band_symbols reference unknown palette symbol(s) "
                        f"{missing}"
                    )
            else:
                alpha = fn.params.get("mixture_alpha", [1.0, 1.0, 1.0])
                if not isinstance(alpha, (list, tuple)) or len(alpha) != 3:
                    raise ValueError(
                        f"{context} mixture_alpha must contain exactly 3 values"
                    )
                alpha_values = [float(value) for value in alpha]
                if any(not math.isfinite(value) or value <= 0.0 for value in alpha_values):
                    raise ValueError(
                        f"{context} mixture_alpha values must be finite and > 0"
                    )
                candidate_count = int(fn.params.get("endpoint_candidate_count", 8))
                if candidate_count < 2 or candidate_count > 64:
                    raise ValueError(
                        f"{context} endpoint_candidate_count must be in [2, 64]"
                    )
                min_endpoint_tv = float(fn.params.get("min_endpoint_tv", 0.25))
                if (
                    not math.isfinite(min_endpoint_tv)
                    or min_endpoint_tv < 0.0
                    or min_endpoint_tv > 1.0
                ):
                    raise ValueError(
                        f"{context} min_endpoint_tv must be finite and in [0, 1]"
                    )
            if target_schedule in ("switch", "interpolate"):
                horizon_steps = int(fn.params.get("target_horizon_steps", 512))
                if horizon_steps < 2:
                    raise ValueError(
                        f"{context} target_horizon_steps must be >= 2"
                    )
                if target_schedule == "switch":
                    switch_step = int(fn.params.get("switch_step", horizon_steps // 2))
                    if switch_step <= 0 or switch_step >= horizon_steps:
                        raise ValueError(
                            f"{context} switch_step must be in "
                            "[1, target_horizon_steps - 1]"
                        )
            target_seed = fn.params.get("target_seed", None)
            if target_seed is not None:
                try:
                    int(target_seed)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{context} target_seed must be an integer") from exc
            epsilon = float(fn.params.get("epsilon", 1e-8))
            if not math.isfinite(epsilon) or epsilon <= 0.0:
                raise ValueError(f"{context} epsilon must be finite and > 0")
            zero_mass_value = float(fn.params.get("zero_mass_value", 1.0))
            if not math.isclose(zero_mass_value, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"{context} zero_mass_value must be 1.0")
            composition_weight = float(fn.params.get("composition_weight", 1.0))
            density_weight = float(fn.params.get("density_weight", 0.0))
            if not math.isfinite(composition_weight) or composition_weight < 0.0:
                raise ValueError(
                    f"{context} composition_weight must be finite and >= 0"
                )
            if not math.isfinite(density_weight) or density_weight < 0.0:
                raise ValueError(
                    f"{context} density_weight must be finite and >= 0"
                )
            if not math.isclose(
                composition_weight + density_weight,
                1.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    f"{context} composition_weight and density_weight must sum to 1"
                )
            if density_weight > 0.0:
                density_target = fn.params.get("density_target")
                if density_target is None:
                    raise ValueError(
                        f"{context} density_target is required when density_weight > 0"
                    )
                density_target = float(density_target)
                if not math.isfinite(density_target) or density_target <= 0.0:
                    raise ValueError(
                        f"{context} density_target must be finite and > 0"
                    )
        if fn.name == "surface_density" and not fn.surface_ligands:
            raise ValueError(f"exogenous.functions[{idx}] 'surface_density' requires surface_ligands")
        if fn.name in ("time_signal", "abs_deviation"):
            mode = fn.params.get("mode", "constant")
            if mode not in ALLOWED_EXO_TIME_MODES:
                raise ValueError(
                    f"exogenous.functions[{idx}] unsupported time mode '{mode}'"
                )
            if mode in ("sine", "sine_daily_noise"):
                period = fn.params.get("period", None)
                if period is None or float(period) <= 0:
                    raise ValueError(
                        f"exogenous.functions[{idx}] {mode} mode requires period > 0"
                    )
                if mode == "sine_daily_noise":
                    noise_interval = float(fn.params.get("noise_interval", 1.0))
                    if noise_interval <= 0:
                        raise ValueError(
                            f"exogenous.functions[{idx}] sine_daily_noise mode requires noise_interval > 0"
                        )
            if mode == "random_steps":
                k = fn.params.get("k", None)
                if k is None or int(k) <= 0:
                    raise ValueError(
                        f"exogenous.functions[{idx}] random_steps mode requires k > 0"
                    )
                min_interval = fn.params.get("min_interval", None)
                max_interval = fn.params.get("max_interval", None)
                if min_interval is None or max_interval is None:
                    raise ValueError(
                        f"exogenous.functions[{idx}] random_steps mode requires min_interval and max_interval"
                    )
                min_interval = int(min_interval)
                max_interval = int(max_interval)
                if min_interval <= 0 or max_interval < min_interval:
                    raise ValueError(
                        f"exogenous.functions[{idx}] random_steps mode requires 0 < min_interval <= max_interval"
                    )
                min_value = fn.params.get("min_value", None)
                max_value = fn.params.get("max_value", None)
                if min_value is None or max_value is None:
                    raise ValueError(
                        f"exogenous.functions[{idx}] random_steps mode requires min_value and max_value"
                    )
                min_value = float(min_value)
                max_value = float(max_value)
                if (not math.isfinite(min_value)) or (not math.isfinite(max_value)):
                    raise ValueError(
                        f"exogenous.functions[{idx}] random_steps mode requires finite min_value/max_value"
                    )
                if max_value < min_value:
                    raise ValueError(
                        f"exogenous.functions[{idx}] random_steps mode requires max_value >= min_value"
                    )
                seed = fn.params.get("seed", None)
                if seed is not None:
                    try:
                        int(seed)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"exogenous.functions[{idx}] random_steps mode seed must be an int"
                        ) from exc
        if "zero_at_reset" in fn.params:
            label = f"exogenous.functions[{idx}].params.zero_at_reset"
            if fn.name != "surface_density":
                raise ValueError(f"{label} requires surface_density")
            if not isinstance(fn.params["zero_at_reset"], bool):
                raise ValueError(f"{label} must be a boolean")
        if "absolute_deviation_target" in fn.params:
            label = f"exogenous.functions[{idx}].params.absolute_deviation_target"
            if fn.name != "surface_density" or not fn.surface_ligands:
                raise ValueError(f"{label} requires surface_density with surface_ligands")
            target = fn.params["absolute_deviation_target"]
            try:
                valid_target = not isinstance(target, bool) and math.isfinite(float(target))
            except (TypeError, ValueError):
                valid_target = False
            if not valid_target:
                raise ValueError(f"{label} must be a finite number")
        if fn.name in ("abs_deviation", "surface_density"):
            reducer = fn.params.get("reducer", "mean")
            if reducer not in ALLOWED_EXO_REDUCERS:
                raise ValueError(
                    f"exogenous.functions[{idx}] reducer must be one of {sorted(ALLOWED_EXO_REDUCERS)}"
                )


def _validate_initialization_mutation_probabilities(name: str, cfg: Any, label: str) -> None:
    initialization_per_agent_prob = getattr(cfg, "initialization_per_agent_prob", None)
    if initialization_per_agent_prob is not None:
        _ensure_probability(
            initialization_per_agent_prob,
            f"[{name}] {label} initialization_per_agent_prob",
        )
    initialization_per_step_prob = getattr(cfg, "initialization_per_step_prob", None)
    if initialization_per_step_prob is not None:
        _ensure_probability(
            initialization_per_step_prob,
            f"[{name}] {label} initialization_per_step_prob",
        )


def _validate_mutation_group(name: str, group: MutationGroupCfg, available: Sequence[str]) -> None:
    assert_subset(group.channels, available, f"[{name}] mutation channels must exist")
    _ensure_probability(group.per_agent_prob, f"[{name}] mutation per_agent_prob")
    _ensure_probability(group.per_step_prob, f"[{name}] mutation per_step_prob")
    _validate_initialization_mutation_probabilities(name, group, "mutation")
    if group.mode not in ALLOWED_MUTATION_MODES:
        allowed = "', '".join(sorted(ALLOWED_MUTATION_MODES))
        raise ValueError(f"[{name}] mutation mode must be one of '{allowed}', got '{group.mode}'")
    if group.mode == "one_hot":
        _ensure_unique(group.channels, f"[{name}] one_hot mutation channels")
        if len(group.channels) < 2:
            raise ValueError(f"[{name}] one_hot mutation requires at least two channels")
        if not math.isfinite(float(group.active_value)) or float(group.active_value) <= 0.0:
            raise ValueError(f"[{name}] one_hot mutation active_value must be finite and > 0")
    has_min = group.min_value is not None
    has_max = group.max_value is not None
    if has_min != has_max:
        raise ValueError(f"[{name}] mutation min_value and max_value must be provided together")
    if has_min and has_max:
        if group.mode == "one_hot":
            raise ValueError(f"[{name}] one_hot mutation does not support min_value/max_value")
        min_value = float(group.min_value)
        max_value = float(group.max_value)
        if not math.isfinite(min_value) or not math.isfinite(max_value):
            raise ValueError(f"[{name}] mutation min_value/max_value must be finite")
        if max_value < min_value:
            raise ValueError(
                f"[{name}] mutation max_value must be >= min_value, got min={min_value} max={max_value}"
            )


def _validate_scale_map(name: str, scale_map: dict[str, float], available: Sequence[str], *, label: str) -> None:
    assert_subset(scale_map.keys(), available, f"[{name}] {label} references unknown features")
    for feature, scale in scale_map.items():
        _ensure_nonnegative_finite(scale, f"[{name}] {label}[{feature}]")


def _validate_observation_mutation(name: str, cfg: ObservationMutationCfg, features: Sequence[str]) -> None:
    _ensure_probability(cfg.per_agent_prob, f"[{name}] observation mutation per_agent_prob")
    _ensure_probability(cfg.per_step_prob, f"[{name}] observation mutation per_step_prob")
    _validate_initialization_mutation_probabilities(name, cfg, "observation mutation")
    if cfg.timing not in ALLOWED_OBSERVATION_MUTATION_TIMINGS:
        allowed = "', '".join(sorted(ALLOWED_OBSERVATION_MUTATION_TIMINGS))
        raise ValueError(
            f"[{name}] observation mutation timing must be one of '{allowed}', got '{cfg.timing}'"
        )
    if cfg.mode not in ALLOWED_OBSERVATION_MUTATION_MODES:
        allowed = "', '".join(sorted(ALLOWED_OBSERVATION_MUTATION_MODES))
        raise ValueError(
            f"[{name}] observation mutation mode must be one of '{allowed}', got '{cfg.mode}'"
        )
    _validate_scale_map(name, cfg.feature_scales, features, label="observation mutation")
    pairs = cfg.initialized_ko_pairs
    if pairs:
        if cfg.mode != "scale" or cfg.timing != "initialized":
            raise ValueError(f"[{name}] Paired founder KOs require initialized scale mutations")
        if set(pairs).intersection(pairs.values()):
            raise ValueError(f"[{name}] Paired KO targets must be distinct from sources")
        if any(cfg.feature_scales.get(key) != 0 for key in (*pairs, *pairs.values())):
            raise ValueError(f"[{name}] Both readouts of a paired KO must have gain zero")



def _validate_policy_mutation(name: str, cfg: PolicyMutationCfg) -> None:
    _ensure_probability(cfg.per_agent_prob, f"[{name}] policy mutation per_agent_prob")
    _ensure_probability(cfg.per_step_prob, f"[{name}] policy mutation per_step_prob")
    _validate_initialization_mutation_probabilities(name, cfg, "policy mutation")
    if cfg.timing not in ALLOWED_OBSERVATION_MUTATION_TIMINGS:
        allowed = "', '".join(sorted(ALLOWED_OBSERVATION_MUTATION_TIMINGS))
        raise ValueError(
            f"[{name}] policy mutation timing must be one of '{allowed}', got '{cfg.timing}'"
        )
    _ensure_nonnegative_finite(cfg.scale_min, f"[{name}] policy mutation scale_min")
    _ensure_nonnegative_finite(cfg.scale_max, f"[{name}] policy mutation scale_max")
    if float(cfg.scale_max) < float(cfg.scale_min):
        raise ValueError(
            f"[{name}] policy mutation scale_max must be >= scale_min, "
            f"got scale_min={cfg.scale_min} scale_max={cfg.scale_max}"
        )


def _validate_lifecycle_mutation(name: str, cfg: LifecycleMutationCfg, actions: ActionsCfg) -> None:
    _ensure_probability(cfg.per_agent_prob, f"[{name}] lifecycle mutation per_agent_prob")
    _ensure_probability(cfg.per_step_prob, f"[{name}] lifecycle mutation per_step_prob")
    _validate_initialization_mutation_probabilities(name, cfg, "lifecycle mutation")
    if cfg.timing not in ALLOWED_LIFECYCLE_MUTATION_TIMINGS:
        allowed = "', '".join(sorted(ALLOWED_LIFECYCLE_MUTATION_TIMINGS))
        raise ValueError(
            f"[{name}] lifecycle mutation timing must be one of '{allowed}', got '{cfg.timing}'"
        )
    has_birth = cfg.p_birth is not None
    has_die = cfg.p_die is not None
    if not has_birth and not has_die:
        raise ValueError(f"[{name}] lifecycle mutation must set at least one of p_birth or p_die")
    if has_birth:
        _ensure_probability(float(cfg.p_birth), f"[{name}] lifecycle mutation p_birth")
        if not actions.proliferation.enabled:
            raise ValueError(
                f"[{name}] lifecycle mutation p_birth requires actions.proliferation.enabled"
            )
    if has_die:
        _ensure_probability(float(cfg.p_die), f"[{name}] lifecycle mutation p_die")
        if not actions.death.enabled:
            raise ValueError(f"[{name}] lifecycle mutation p_die requires actions.death.enabled")


def _validate_action_scale_mutation(name: str, cfg: ActionScaleMutationCfg, actions: ActionsCfg) -> None:
    _ensure_probability(cfg.per_agent_prob, f"[{name}] action scale mutation per_agent_prob")
    _ensure_probability(cfg.per_step_prob, f"[{name}] action scale mutation per_step_prob")
    _validate_initialization_mutation_probabilities(name, cfg, "action scale mutation")
    if cfg.timing not in ALLOWED_OBSERVATION_MUTATION_TIMINGS:
        allowed = "', '".join(sorted(ALLOWED_OBSERVATION_MUTATION_TIMINGS))
        raise ValueError(
            f"[{name}] action scale mutation timing must be one of '{allowed}', got '{cfg.timing}'"
        )
    _ensure_nonnegative_finite(cfg.std, f"[{name}] action scale mutation std")
    if not cfg.targets:
        raise ValueError(f"[{name}] action scale mutation targets must specify at least one target")
    for head, channels in cfg.targets.items():
        if head not in ACTION_SCALE_TARGET_HEADS:
            allowed = "', '".join(sorted(ACTION_SCALE_TARGET_HEADS))
            raise ValueError(
                f"[{name}] action scale mutation target head must be one of '{allowed}', got '{head}'"
            )
        if not channels:
            raise ValueError(f"[{name}] action scale mutation targets.{head} must be non-empty")
        action_channels = getattr(actions, ACTION_SCALE_TARGET_HEADS[head])
        assert_subset(
            channels,
            action_channels,
            f"[{name}] action scale mutation targets.{head} references unknown channels",
        )


def _validate_mutations(
    name: str,
    cfg: TypeMutationsCfg,
    channels: BiochemChannelsCfg,
    features: Sequence[str],
    actions: ActionsCfg,
) -> None:
    if cfg.surface:
        _validate_mutation_group(name, cfg.surface, channels.surface)
    if cfg.secreted:
        _validate_mutation_group(name, cfg.secreted, channels.secreted)
    if cfg.receptors:
        _validate_mutation_group(name, cfg.receptors, channels.receptors)
    if cfg.tf:
        _validate_mutation_group(name, cfg.tf, _tf_channel_names(channels.tf_dim))
    if cfg.observations:
        _validate_observation_mutation(name, cfg.observations, features)
    if cfg.policy_mutation:
        _validate_policy_mutation(name, cfg.policy_mutation)
    if cfg.lifecycle:
        _validate_lifecycle_mutation(name, cfg.lifecycle, actions)
    if cfg.action_scale:
        _validate_action_scale_mutation(name, cfg.action_scale, actions)

def _validate_sensing_noise(name: str, cfg: SensingNoiseCfg, features: Sequence[str]) -> None:
    _validate_scale_map(name, cfg.feature_scales, features, label="sensing noise")


def _validate_perturbations(
    name: str,
    cfg: TypePerturbationsCfg,
    channels: BiochemChannelsCfg,
    features: Sequence[str],
    actions: ActionsCfg,
    *,
    max_agents: int,
    world_dim: int,
) -> None:
    _ensure_nonnegative_finite(cfg.death_prob, f"[{name}] perturbations.death_prob")
    _ensure_nonnegative_finite(cfg.proliferation_prob, f"[{name}] perturbations.proliferation_prob")
    if cfg.mutations:
        _validate_mutations(name, cfg.mutations, channels, features, actions)
    if cfg.sensing_noise is not None:
        _validate_sensing_noise(name, cfg.sensing_noise, features)
    pulse = getattr(cfg, "transient_population_pulse", None)
    if pulse is not None:
        _validate_transient_population_pulse(name, pulse, max_agents=max_agents, world_dim=world_dim)
    lifecycle = getattr(getattr(cfg, "mutations", None), "lifecycle", None)
    if lifecycle is not None and lifecycle.timing == "introduction":
        if pulse is None or not pulse.enabled:
            raise ValueError(
                f"[{name}] lifecycle mutation timing 'introduction' requires an enabled "
                "transient_population_pulse"
            )
        if int(pulse.delta.max) <= 0:
            raise ValueError(
                f"[{name}] lifecycle mutation timing 'introduction' requires a pulse "
                "with a positive delta"
            )


def validate_agent_type(
    name: str,
    cfg: AgentTypeCfg,
    world: WorldCfg,
    *,
    type_names: Sequence[str],
    secreted_release_exemptions: Sequence[str] = (),
) -> None:
    if cfg.max_agents <= 0:
        raise ValueError(f"[{name}] max_agents must be positive")
    if not isinstance(cfg.trainable, bool):
        raise ValueError(f"[{name}] trainable must be boolean")
    if cfg.init_params_path is not None:
        if not isinstance(cfg.init_params_path, str) or not cfg.init_params_path.strip():
            raise ValueError(f"[{name}] init_params_path must be a non-empty string when provided")
    if cfg.init_params_type is not None:
        if not isinstance(cfg.init_params_type, str) or not cfg.init_params_type.strip():
            raise ValueError(f"[{name}] init_params_type must be a non-empty string when provided")
        if cfg.init_params_path is None:
            raise ValueError(f"[{name}] init_params_type requires init_params_path")
    if cfg.min_initial is None and cfg.max_initial is not None:
        raise ValueError(f"[{name}] max_initial provided without min_initial")
    if cfg.max_initial is None and cfg.min_initial is not None:
        raise ValueError(f"[{name}] min_initial provided without max_initial")
    if cfg.min_initial is not None and cfg.max_initial is not None:
        if cfg.min_initial < 0 or cfg.max_initial < 0:
            raise ValueError(f"[{name}] min_initial/max_initial must be non-negative")
        if cfg.max_initial > cfg.max_agents:
            raise ValueError(f"[{name}] max_initial must be <= max_agents")
        if cfg.min_initial > cfg.max_initial:
            raise ValueError(f"[{name}] min_initial must be <= max_initial")
    if cfg.init_count is not None:
        if cfg.init_count < 0 or cfg.init_count > cfg.max_agents:
            raise ValueError(f"[{name}] init_count must be in [0, max_agents]")
        if cfg.min_initial is not None or cfg.max_initial is not None:
            raise ValueError(f"[{name}] init_count cannot be combined with min_initial/max_initial")
    if cfg.physics.vmax < 0:
        raise ValueError(f"[{name}] physics.vmax must be non-negative")
    if cfg.physics.drag < 0:
        raise ValueError(f"[{name}] physics.drag must be non-negative")
    if cfg.physics.cell_radius is not None and cfg.physics.cell_radius < 0:
        raise ValueError(f"[{name}] physics.cell_radius must be non-negative when provided")
    _validate_initial_placement(name, cfg.initial_placement, world)

    if cfg.contact.radius < 0:
        raise ValueError(f"[{name}] contact.radius must be non-negative")
    if cfg.contact.neighbor_limit <= 0:
        raise ValueError(f"[{name}] contact.neighbor_limit must be positive")
    invalid_reducers = [r for r in cfg.contact.reducers if r not in ALLOWED_CONTACT_REDUCERS]
    if invalid_reducers:
        raise ValueError(f"[{name}] contact.reducers contain unsupported values: {invalid_reducers}")

    _validate_biochem(name, cfg.biochem, world)
    _validate_actions(
        name,
        cfg.actions,
        cfg.biochem,
        world,
        type_names=type_names,
        secreted_release_exemptions=secreted_release_exemptions,
    )
    _validate_static_actions(
        name,
        cfg.trainable,
        cfg.init_params_path is not None,
        cfg.static_actions,
        cfg.actions,
        cfg.biochem,
        type_names=type_names,
    )
    _validate_observables(name, cfg, world)
    layout = cfg.observables.so2_layout(world.dim)
    perturbable = cfg.observables.features
    if layout:
        perturbable = layout.names
        if cfg.actions.velocity and not cfg.physics.stationary:
            # Perturb a sensed vector's magnitude before evaluating its products.
            # A steering basis must correspond to a realizable set of local cues.
            perturbable = perturbable[:len(layout.scalars) + len(layout.vectors)]
    _validate_susceptibility(name, cfg.susceptibility, cfg.biochem, world)
    _validate_perturbations(
        name,
        cfg.perturbations,
        cfg.biochem,
        perturbable,
        cfg.actions,
        max_agents=cfg.max_agents,
        world_dim=world.dim,
    )


def _validate_time_cfg(time_cfg: ExperimentTimeCfg) -> None:
    _ensure_nonnegative_finite(time_cfg.step_duration, "time.step_duration")
    if float(time_cfg.step_duration) <= 0.0:
        raise ValueError(f"time.step_duration must be > 0, got {time_cfg.step_duration}")
    _ensure_time_unit(time_cfg.step_unit, "time.step_unit")


def _type_supports_biophysical_category(cfg: AgentTypeCfg, category: str, *, world_dim: int) -> bool:
    actions = cfg.actions
    if category == "production":
        return any(
            (
                actions.surface_prod_channels,
                actions.secreted_prod_channels,
                actions.receptor_prod_channels,
            )
        )
    if category == "decay":
        return any(
            (
                actions.surface_decay_channels,
                actions.secreted_decay_channels,
                actions.receptor_decay_channels,
            )
        )
    if category == "secreted_flux":
        return bool(actions.secreted_release_channels)
    if category == "endocytosis":
        return bool(actions.field_endocytosis_channels)
    if category == "velocity":
        return bool(actions.velocity) and not bool(cfg.physics.stationary)
    if category == "cell_radius":
        return int(world_dim) > 0
    return False


def _validate_biophysical_unit(context: str, category: str, unit: str) -> None:
    if category == "cell_radius":
        if unit != "micron":
            raise ValueError(f"{context}.unit must be 'micron' for category 'cell_radius', got '{unit}'")
        return
    match = _BIOPHYSICAL_RATE_UNIT_RE.fullmatch(unit)
    if match is None:
        raise ValueError(f"{context}.unit must be one of molecule/<time>, 1/<time>, or micron/<time>; got '{unit}'")
    prefix = match.group("prefix")
    expected_prefix = {
        "production": "molecule",
        "secreted_flux": "molecule",
        "endocytosis": "molecule",
        "decay": "1",
        "velocity": "micron",
        "cell_radius": "micron",
    }[category]
    if prefix != expected_prefix:
        raise ValueError(f"{context}.unit must use prefix '{expected_prefix}' for category '{category}', got '{unit}'")


def _validate_surface_mechanics(exp: ExperimentCfg) -> None:
    cfg = getattr(getattr(exp, "biophysics", None), "surface_mechanics", None)
    if cfg is None:
        return

    _ensure_nonnegative_finite(cfg.adhesion_scale, "biophysics.surface_mechanics.adhesion_scale")
    _ensure_nonnegative_finite(cfg.repulsion_scale, "biophysics.surface_mechanics.repulsion_scale")
    if cfg.max_pair_strength is not None:
        _ensure_nonnegative_finite(
            cfg.max_pair_strength,
            "biophysics.surface_mechanics.max_pair_strength",
        )

    if not bool(getattr(cfg, "enabled", False)):
        return

    molecules = list(getattr(cfg, "molecules", ()) or ())
    if not molecules:
        raise ValueError("biophysics.surface_mechanics.molecules must specify at least one molecule when enabled")
    _ensure_unique(molecules, "biophysics.surface_mechanics.molecules")

    available_surface = set()
    for type_cfg in exp.types.values():
        available_surface.update(type_cfg.biochem.surface)
    assert_subset(
        molecules,
        available_surface,
        "biophysics.surface_mechanics.molecules references unknown surface channels",
    )

    molecule_set = set(molecules)

    def _validate_matrix(matrix, label: str) -> None:
        if matrix is None:
            return
        if not isinstance(matrix, Mapping):
            raise ValueError(f"biophysics.surface_mechanics.{label} must be a mapping")
        for src, row in matrix.items():
            src = str(src)
            if src not in molecule_set:
                raise ValueError(
                    f"biophysics.surface_mechanics.{label} references unknown molecule '{src}'"
                )
            if isinstance(row, Mapping):
                for dst, value in row.items():
                    dst = str(dst)
                    if dst not in molecule_set:
                        raise ValueError(
                            f"biophysics.surface_mechanics.{label}['{src}'] references unknown molecule '{dst}'"
                        )
                    _ensure_nonnegative_finite(
                        value,
                        f"biophysics.surface_mechanics.{label}['{src}']['{dst}']",
                    )
                continue
            if isinstance(row, str):
                raise ValueError(
                    f"biophysics.surface_mechanics.{label}['{src}'] must be a mapping or vector"
                )
            try:
                values = list(row)
            except TypeError as exc:
                raise ValueError(
                    f"biophysics.surface_mechanics.{label}['{src}'] must be a mapping or vector"
                ) from exc
            if len(values) != len(molecules):
                raise ValueError(
                    f"biophysics.surface_mechanics.{label}['{src}'] vector must have {len(molecules)} values"
                )
            for dst, value in zip(molecules, values):
                _ensure_nonnegative_finite(
                    value,
                    f"biophysics.surface_mechanics.{label}['{src}']['{dst}']",
                )

    _validate_matrix(cfg.adhesion_affinity, "adhesion_affinity")
    _validate_matrix(cfg.repulsion_affinity, "repulsion_affinity")


def _validate_biophysics(exp: ExperimentCfg, *, type_names: Sequence[str]) -> None:
    _ensure_nonnegative_finite(exp.biophysics.adhesion_pad, "biophysics.adhesion_pad")
    _ensure_nonnegative_finite(exp.biophysics.k_repulsion, "biophysics.k_repulsion")
    _ensure_nonnegative_finite(exp.biophysics.k_adhesion, "biophysics.k_adhesion")
    _validate_surface_mechanics(exp)
    _validate_machinery(exp, type_names=type_names)

    constraints = tuple(getattr(getattr(exp, "biophysics", None), "constraints", ()) or ())
    if not constraints:
        return

    for idx, constraint in enumerate(constraints):
        assert isinstance(constraint, BiophysicalConstraintCfg)
        context = f"biophysics.constraints[{idx}]"
        scope = str(constraint.scope)
        category = str(constraint.category)
        if scope not in ALLOWED_BIOPHYSICAL_SCOPES:
            allowed = "', '".join(sorted(ALLOWED_BIOPHYSICAL_SCOPES))
            raise ValueError(f"{context}.scope must be one of '{allowed}', got '{scope}'")
        if category not in ALLOWED_BIOPHYSICAL_CATEGORIES:
            allowed = "', '".join(sorted(ALLOWED_BIOPHYSICAL_CATEGORIES))
            raise ValueError(f"{context}.category must be one of '{allowed}', got '{category}'")
        _ensure_nonnegative_finite(constraint.value, f"{context}.value")
        if float(constraint.value) <= 0.0:
            raise ValueError(f"{context}.value must be > 0, got {constraint.value}")
        _validate_biophysical_unit(context, category, str(constraint.unit))

        if scope == "global":
            if constraint.type is not None:
                raise ValueError(f"{context}.type must be omitted when scope='global'")
            matches = [
                type_name
                for type_name in type_names
                if _type_supports_biophysical_category(exp.types[type_name], category, world_dim=exp.world.dim)
            ]
            if not matches:
                raise ValueError(
                    f"{context} applies to no agent types because no type exposes category '{category}'"
                )
            continue

        if constraint.type is None:
            raise ValueError(f"{context}.type must be provided when scope='type'")
        if constraint.type not in exp.types:
            raise ValueError(f"{context}.type references unknown agent type '{constraint.type}'")
        if not _type_supports_biophysical_category(
            exp.types[constraint.type],
            category,
            world_dim=exp.world.dim,
        ):
            raise ValueError(
                f"{context}.type='{constraint.type}' does not expose category '{category}'"
            )


def _validate_machinery(exp: ExperimentCfg, *, type_names: Sequence[str]) -> None:
    machinery = getattr(getattr(exp, "biophysics", None), "machinery", None)
    if machinery is None:
        return

    group_specs = (
        ("production", getattr(machinery, "production", None), "production"),
        ("secretion", getattr(machinery, "secretion", None), "secreted_flux"),
        ("endocytosis", getattr(machinery, "endocytosis", None), "endocytosis"),
    )
    enabled_categories = set()
    for label, group, category in group_specs:
        if group is None:
            continue
        context = f"biophysics.machinery.{label}"
        enabled = bool(getattr(group, "enabled", False))
        capacity = getattr(group, "capacity", None)
        if capacity is not None:
            _ensure_nonnegative_finite(capacity, f"{context}.capacity")
            if float(capacity) <= 0.0:
                raise ValueError(f"{context}.capacity must be > 0, got {capacity}")
        sharpness = float(getattr(group, "sharpness", 4.0))
        _ensure_nonnegative_finite(sharpness, f"{context}.sharpness")
        if sharpness <= 0.0:
            raise ValueError(f"{context}.sharpness must be > 0, got {sharpness}")
        per_type_capacity = getattr(group, "per_type_capacity", {}) or {}
        for type_name, type_capacity in per_type_capacity.items():
            if type_name not in exp.types:
                raise ValueError(f"{context}.per_type_capacity references unknown type '{type_name}'")
            _ensure_nonnegative_finite(type_capacity, f"{context}.per_type_capacity[{type_name}]")
            if float(type_capacity) <= 0.0:
                raise ValueError(f"{context}.per_type_capacity[{type_name}] must be > 0, got {type_capacity}")
        strength = float(getattr(group, "interference_strength", 0.0))
        _ensure_nonnegative_finite(strength, f"{context}.interference_strength")
        if label == "endocytosis" and strength > 0.0:
            raise ValueError(
                f"{context}.interference_strength is only supported for production and secretion"
            )

        configured_channels = getattr(group, "channels", None)
        if configured_channels is not None:
            configured_channels = [str(channel) for channel in configured_channels]
            if len(configured_channels) != len(set(configured_channels)):
                raise ValueError(f"{context}.channels must not contain duplicates")

            available_by_type = {}
            for type_name in type_names:
                cfg_t = exp.types[type_name]
                if label == "production":
                    available = (
                        list(cfg_t.actions.surface_prod_channels)
                        + list(cfg_t.actions.secreted_prod_channels)
                        + list(cfg_t.actions.receptor_prod_channels)
                    )
                elif label == "secretion":
                    available = list(cfg_t.actions.secreted_release_channels)
                else:
                    available = list(cfg_t.actions.field_endocytosis_channels)
                available_by_type[type_name] = set(available)

            available_union = set().union(*available_by_type.values()) if available_by_type else set()
            unknown_channels = sorted(set(configured_channels) - available_union)
            if unknown_channels:
                raise ValueError(
                    f"{context}.channels references unavailable {label} action channels "
                    f"{unknown_channels}"
                )
        if enabled:
            matches = [
                type_name
                for type_name in type_names
                if _type_supports_biophysical_category(exp.types[type_name], category, world_dim=exp.world.dim)
                and (
                    configured_channels is None
                    or bool(available_by_type[type_name].intersection(configured_channels))
                )
            ]
            if not matches:
                raise ValueError(f"{context}.enabled applies to no agent types")
            enabled_categories.add(label)

    stress = getattr(machinery, "stress", {}) or {}
    for type_name, stress_cfg in stress.items():
        context = f"biophysics.machinery.stress[{type_name}]"
        if type_name not in exp.types:
            raise ValueError(f"{context} references unknown type '{type_name}'")
        if "production" not in enabled_categories:
            raise ValueError(f"{context} requires biophysics.machinery.production.enabled=true")
        cfg_t = exp.types[type_name]
        if not _type_supports_biophysical_category(cfg_t, "production", world_dim=exp.world.dim):
            raise ValueError(f"{context} requires type '{type_name}' to expose production actions")
        family = str(getattr(stress_cfg, "family", ""))
        channel = str(getattr(stress_cfg, "channel", ""))
        if family not in ALLOWED_MACHINERY_STRESS_FAMILIES:
            allowed = "', '".join(sorted(ALLOWED_MACHINERY_STRESS_FAMILIES))
            raise ValueError(f"{context}.family must be one of '{allowed}', got '{family}'")
        if not channel:
            raise ValueError(f"{context}.channel must be non-empty")
        channel_list = cfg_t.biochem.surface if family == "surface" else cfg_t.biochem.secreted
        if channel not in channel_list:
            raise ValueError(f"{context}.channel '{channel}' must exist in biochem.{family}")

        release_rate = float(getattr(stress_cfg, "release_rate", 0.0))
        _ensure_nonnegative_finite(release_rate, f"{context}.release_rate")
        field_name = getattr(stress_cfg, "field", None) or channel
        if family == "surface" and release_rate > 0.0:
            raise ValueError(f"{context}.release_rate is only valid for secreted stress channels")
        if family == "secreted" and release_rate > 0.0 and field_name not in exp.world.fields:
            raise ValueError(f"{context}.field '{field_name}' must exist in world.fields for fixed stress release")
        _validate_stress_channel_not_controlled(context, cfg_t, family, channel)


def _validate_stress_channel_not_controlled(context: str, cfg: AgentTypeCfg, family: str, channel: str) -> None:
    actions = cfg.actions
    static_cfg = cfg.static_actions
    mutations = cfg.perturbations.mutations
    conflicts: list[str] = []
    if family == "surface":
        if channel in actions.surface_prod_channels:
            conflicts.append("actions.surface_prod_channels")
        if channel in actions.surface_decay_channels:
            conflicts.append("actions.surface_decay_channels")
        if channel in static_cfg.surface_prod:
            conflicts.append("static_actions.surface_prod")
        if channel in static_cfg.surface_decay:
            conflicts.append("static_actions.surface_decay")
        mut_group = mutations.surface
    else:
        if channel in actions.secreted_prod_channels:
            conflicts.append("actions.secreted_prod_channels")
        if channel in actions.secreted_decay_channels:
            conflicts.append("actions.secreted_decay_channels")
        if channel in actions.secreted_release_channels:
            conflicts.append("actions.secreted_release_channels")
        if channel in static_cfg.secreted_prod:
            conflicts.append("static_actions.secreted_prod")
        if channel in static_cfg.secreted_decay:
            conflicts.append("static_actions.secreted_decay")
        if channel in static_cfg.secreted_release:
            conflicts.append("static_actions.secreted_release")
        mut_group = mutations.secreted
    if mut_group is not None and channel in tuple(getattr(mut_group, "channels", ()) or ()):
        conflicts.append(f"perturbations.mutations.{family}")
    if conflicts:
        joined = ", ".join(conflicts)
        raise ValueError(f"{context}.channel '{channel}' must be reporter-only; remove it from {joined}")


def validate_world(world: WorldCfg) -> None:
    if world.dim not in (0, 1, 2):
        raise ValueError("world.dim must be 0, 1, or 2")
    if world.boundary not in ALLOWED_WORLD_BOUNDARIES:
        allowed = "', '".join(sorted(ALLOWED_WORLD_BOUNDARIES))
        raise ValueError(f"world.boundary must be one of '{allowed}', got '{world.boundary}'")
    field_solver = getattr(getattr(world, "field_solver", None), "method", "explicit")
    if field_solver not in ALLOWED_FIELD_SOLVERS:
        allowed = "', '".join(sorted(ALLOWED_FIELD_SOLVERS))
        raise ValueError(f"world.field_solver.method must be one of '{allowed}', got '{field_solver}'")
    if field_solver == "spectral_wrap" and world.boundary != "wrap":
        raise ValueError("world.field_solver.method='spectral_wrap' requires world.boundary='wrap'")
    if field_solver == "implicit_lod" and world.boundary == "wrap":
        raise ValueError("world.field_solver.method='implicit_lod' requires a non-wrap world.boundary")
    if field_solver == "spectral_neumann" and world.boundary == "wrap":
        raise ValueError("world.field_solver.method='spectral_neumann' requires a non-wrap world.boundary")
    if field_solver != "explicit" and world.dim == 0:
        raise ValueError(f"world.field_solver.method='{field_solver}' requires a spatial world")
    symmetry = getattr(world, "symmetry", None)
    if symmetry is not None:
        if symmetry not in ALLOWED_WORLD_SYMMETRIES:
            allowed = "', '".join(sorted(ALLOWED_WORLD_SYMMETRIES))
            raise ValueError(f"world.symmetry must be one of '{allowed}', got '{symmetry}'")
        if world.dim == 0:
            raise ValueError("world.symmetry requires a spatial world")
        if world.dim == 1 and symmetry == "y":
            raise ValueError("world.symmetry='y' requires a 2D world")
    if world.dim == 2 and len(world.grid) != 2:
        raise ValueError("2D world.grid must have two entries [H, W]")
    if world.dim == 1 and len(world.grid) != 1:
        raise ValueError("1D world.grid must have one entry [W]")
    if world.dim == 0 and len(world.grid) == 0:
        raise ValueError("0D world.grid must provide at least one entry")
    if any(g <= 0 for g in world.grid):
        raise ValueError("world.grid entries must be positive")

    needed = max(1, world.dim)
    if len(world.size) < needed:
        raise ValueError("world.size must provide at least dim entries")
    if any(s <= 0 for s in world.size[:needed]):
        raise ValueError("world.size entries must be positive")
    if world.dim == 2:
        voxel_y = float(world.size[0]) / float(world.grid[0])
        voxel_x = float(world.size[1]) / float(world.grid[1])
        if not math.isclose(voxel_y, voxel_x, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(
                "2D world fields require equal physical voxel lengths: "
                "world.size[0] / world.grid[0] must equal "
                "world.size[1] / world.grid[1] "
                f"(got {voxel_y:.9g} and {voxel_x:.9g})"
            )

    for fname, field_cfg in world.fields.items():
        if field_cfg.diffusion < 0:
            raise ValueError(f"world field '{fname}' diffusion must be non-negative")
        if field_cfg.decay < 0:
            raise ValueError(f"world field '{fname}' decay must be non-negative")
        if field_cfg.environment_noise is not None:
            _ensure_nonnegative_finite(
                field_cfg.environment_noise.scale,
                f"world field '{fname}' environment_noise.scale",
            )
        if field_cfg.spatial_noise is not None:
            _ensure_nonnegative_finite(
                field_cfg.spatial_noise.scale,
                f"world field '{fname}' spatial_noise.scale",
            )
            kernel_size = float(field_cfg.spatial_noise.kernel_size)
            if (
                not math.isfinite(kernel_size)
                or kernel_size < 1.0
                or not kernel_size.is_integer()
                or int(kernel_size) % 2 == 0
            ):
                raise ValueError(
                    f"world field '{fname}' spatial_noise.kernel_size must be a positive odd integer"
                )
            if world.dim == 0 and float(field_cfg.spatial_noise.scale) > 0.0:
                raise ValueError(
                    f"world field '{fname}' spatial_noise requires a spatial world"
                )
        has_init_min = field_cfg.init_min is not None
        has_init_max = field_cfg.init_max is not None
        if has_init_min != has_init_max:
            raise ValueError(
                f"world field '{fname}' must set both init_min and init_max when using ranged init"
            )
        if has_init_min and float(field_cfg.init_min) > float(field_cfg.init_max):
            raise ValueError(
                f"world field '{fname}' requires init_min <= init_max (got {field_cfg.init_min} > {field_cfg.init_max})"
            )
        if field_cfg.init_integer and not has_init_min:
            raise ValueError(
                f"world field '{fname}' init_integer requires init_min/init_max to be set"
            )
        if field_cfg.init_integer and has_init_min:
            if not float(field_cfg.init_min).is_integer() or not float(field_cfg.init_max).is_integer():
                raise ValueError(
                    f"world field '{fname}' init_integer requires integer-valued init_min/init_max"
                )

    _validate_world_field_perturbation(world)


def _normalize_reward_type_list(value):
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return list(value)


def _validate_known_reward_types(values, valid_types: Sequence[str], context: str) -> list[str]:
    normalized = _normalize_reward_type_list(values)
    if normalized is None:
        return []
    assert_subset(normalized, valid_types, context)
    return normalized


def _reward_numeric_scalar(value, context: str) -> float:
    if isinstance(value, dict):
        raise ValueError(f"{context} must be a numeric scalar, not a mapping")
    if value is None:
        raise ValueError(f"{context} must be provided")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be a numeric scalar, got {value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return numeric


def _reward_positive_scalar_or_mapping(value, context: str, *, type_names: Sequence[str]) -> None:
    if value is None:
        raise ValueError(f"{context} must be provided")
    if isinstance(value, Mapping):
        _validate_known_reward_types(
            value.keys(),
            type_names,
            f"{context} mapping references unknown agent types",
        )
        for key, entry in value.items():
            numeric = _reward_numeric_scalar(entry, f"{context}.{key}")
            if numeric <= 0.0:
                raise ValueError(f"{context}.{key} must be > 0")
        return
    numeric = _reward_numeric_scalar(value, context)
    if numeric <= 0.0:
        raise ValueError(f"{context} must be > 0")


def _validate_nonnegative_reward_schedule_endpoints(schedule, context: str) -> None:
    if schedule is None:
        return
    for key in ("start", "end"):
        value = getattr(schedule, key, None)
        if value is None:
            continue
        numeric = _reward_numeric_scalar(value, f"{context}.{key}")
        if numeric < 0.0:
            raise ValueError(f"{context}.{key} must be >= 0")


def _validate_compatible_pairs(
    value,
    context: str,
    *,
    configured_types: Sequence[str],
    allow_unpaired_types: bool = False,
) -> None:
    if value is None:
        raise ValueError(f"{context} must be provided")
    configured_set = set(configured_types)
    paired_types: set[str] = set()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{context} must be a list of type pairs")
    for idx, pair in enumerate(value):
        pair_context = f"{context}[{idx}]"
        if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)):
            raise ValueError(f"{pair_context} must contain two types")
        pair_items = [str(item) for item in pair]
        if len(pair_items) != 2:
            raise ValueError(f"{pair_context} must contain two types")
        left, right = pair_items
        if left == right:
            raise ValueError(f"{pair_context} cannot pair a type with itself")
        unknown = [type_name for type_name in pair_items if type_name not in configured_set]
        if unknown:
            raise ValueError(f"{pair_context} references unknown or unconfigured agent types")
        paired_types.update(pair_items)
    if not paired_types:
        raise ValueError(f"{context} must include at least one pair")
    missing = [type_name for type_name in configured_types if type_name not in paired_types]
    if missing and not allow_unpaired_types:
        raise ValueError(f"{context} must include every configured type")


def _validate_rewards(
    exp: ExperimentCfg,
    *,
    type_names: Sequence[str],
    reward_registry: RewardRegistry,
) -> None:
    rewards_cfg = getattr(exp, "rewards", None)
    if rewards_cfg is None or not getattr(rewards_cfg, "terms", None):
        return

    for reward_key, term in rewards_cfg.terms.items():
        assert isinstance(term, RewardsTermCfg)
        definition = reward_registry.resolve(reward_key, term)
        reward_name = canonical_global_term_name(
            reward_key,
            term,
            reward_registry=reward_registry,
        )
        scope = getattr(term, "scope", None)
        if scope is None:
            raise ValueError(f"rewards.terms.{reward_key}.scope must be provided")
        if scope not in ALLOWED_REWARD_SCOPES:
            allowed = "', '".join(sorted(ALLOWED_REWARD_SCOPES))
            raise ValueError(f"rewards.terms.{reward_key}.scope must be one of '{allowed}'")

        resolve_reward_scope(
            reward_key,
            term,
            context=f"rewards.terms.{reward_key}.scope",
            reward_registry=reward_registry,
        )

        selected_types = getattr(term, "types", None)
        if selected_types is not None:
            _validate_known_reward_types(
                selected_types,
                type_names,
                f"rewards.terms.{reward_key}.types references unknown agent types",
            )
        reward_registry.validate_term(exp, reward_key, term)
        if definition.provider != "biomarl":
            continue

        if reward_name == "secreted_production_target":
            reward_path = f"rewards.terms.{reward_key}"
            selected_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            if not selected_types:
                selected_types = list(type_names)
            species_cfg = getattr(term, "species", None)
            if species_cfg is None:
                raise ValueError(f"{reward_path}.species must be provided")
            for type_name in selected_types:
                if isinstance(species_cfg, Mapping):
                    selected_species = species_cfg.get(
                        type_name,
                        species_cfg.get("default"),
                    )
                else:
                    selected_species = species_cfg
                if isinstance(selected_species, str):
                    selected_species = [selected_species]
                if (
                    not isinstance(selected_species, Sequence)
                    or isinstance(selected_species, (str, bytes))
                    or not selected_species
                ):
                    raise ValueError(
                        f"{reward_path}.species must select at least one "
                        f"secreted species for type '{type_name}'"
                    )
                selected_species = [str(species) for species in selected_species]
                if len(selected_species) != len(set(selected_species)):
                    raise ValueError(
                        f"{reward_path}.species must not contain duplicates "
                        f"for type '{type_name}'"
                    )
                available = set(exp.types[type_name].biochem.secreted)
                unknown = [
                    species
                    for species in selected_species
                    if species not in available
                ]
                if unknown:
                    raise ValueError(
                        f"{reward_path}.species references unknown secreted "
                        f"species for type '{type_name}': {unknown}"
                    )
            target_cfg = getattr(term, "target", None)
            if isinstance(target_cfg, Mapping):
                allowed_target_keys = set(selected_types) | {"default"}
                unknown_target_keys = sorted(
                    str(key)
                    for key in target_cfg
                    if key not in allowed_target_keys
                )
                if unknown_target_keys:
                    raise ValueError(
                        f"{reward_path}.target mapping references unknown agent "
                        f"types: {unknown_target_keys}"
                    )
                for type_name in selected_types:
                    target_value = target_cfg.get(
                        type_name,
                        target_cfg.get("default"),
                    )
                    numeric_target = _reward_numeric_scalar(
                        target_value,
                        f"{reward_path}.target.{type_name}",
                    )
                    if numeric_target <= 0.0:
                        raise ValueError(
                            f"{reward_path}.target.{type_name} must be > 0"
                        )
            else:
                _reward_positive_scalar_or_mapping(
                    target_cfg,
                    f"{reward_path}.target",
                    type_names=selected_types,
                )
            continue

        field_aggregation = getattr(term, "field_aggregation", None)
        if field_aggregation is not None:
            if reward_name != "field_exponential":
                raise ValueError(
                    f"rewards.terms.{reward_key}.field_aggregation is only supported "
                    "for field_exponential rewards"
                )
            if field_aggregation != "full":
                raise ValueError(
                    f"rewards.terms.{reward_key}.field_aggregation must be 'full'"
                )
            if scope != "global":
                raise ValueError(
                    f"rewards.terms.{reward_key}.field_aggregation='full' requires scope='global'"
                )

        if reward_name in {"clonal_diversity", "clonal_entropy"}:
            _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"rewards.terms.{reward_name}.types references unknown agent types",
            )

        if reward_name == "lyapunov_population":
            reward_path = "rewards.terms.lyapunov_population"
            selected_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            if not selected_types:
                selected_types = [
                    type_name
                    for type_name in type_names
                    if bool(getattr(exp.types[type_name], "trainable", True))
                ]
            if len(selected_types) < 2:
                raise ValueError(f"{reward_path}.types must include at least two trainable types")
            non_trainable = [
                type_name
                for type_name in selected_types
                if not bool(getattr(exp.types[type_name], "trainable", True))
            ]
            if non_trainable:
                raise ValueError(f"{reward_path}.types must all be trainable in v1")

            objective = getattr(term, "objective", None) or "steady"
            if objective not in {"steady", "divergent", "convergent"}:
                raise ValueError(
                    f"{reward_path}.objective must be one of 'steady', 'divergent', or 'convergent'"
                )
            normalization = getattr(term, "normalization", None) or "total_live"
            if normalization != "total_live":
                raise ValueError(f"{reward_path}.normalization must be 'total_live'")

            def _int_param(name: str, default: int, *, minimum: int) -> int:
                raw = getattr(term, name, None)
                if raw is None:
                    raw = default
                value = _reward_numeric_scalar(raw, f"{reward_path}.{name}")
                if not float(value).is_integer():
                    raise ValueError(f"{reward_path}.{name} must be an integer")
                value_i = int(value)
                if value_i < minimum:
                    raise ValueError(f"{reward_path}.{name} must be >= {minimum}")
                return value_i

            window = _int_param("window", 64, minimum=1)
            embedding_dim = _int_param("embedding_dim", 2, minimum=1)
            delay = _int_param("delay", 1, minimum=1)
            prediction_horizon = _int_param("prediction_horizon", 1, minimum=1)
            theiler_window = _int_param("theiler_window", 1, minimum=0)
            _int_param("top_k", 1, minimum=1)

            anchors = window - (embedding_dim - 1) * delay - prediction_horizon
            if anchors < theiler_window + 2:
                raise ValueError(
                    f"{reward_path}.window must leave at least two comparable anchors outside the Theiler window"
                )
            if getattr(term, "target", None) is not None:
                _reward_numeric_scalar(getattr(term, "target"), f"{reward_path}.target")
            permissivity = getattr(term, "permissivity", None)
            if permissivity is not None:
                permissivity_val = _reward_numeric_scalar(permissivity, f"{reward_path}.permissivity")
                if permissivity_val <= 0.0:
                    raise ValueError(f"{reward_path}.permissivity must be > 0")
            lambda_clip = getattr(term, "lambda_clip", None)
            if lambda_clip is not None:
                lambda_clip_val = _reward_numeric_scalar(lambda_clip, f"{reward_path}.lambda_clip")
                if lambda_clip_val <= 0.0:
                    raise ValueError(f"{reward_path}.lambda_clip must be > 0")
            eps = getattr(term, "eps", None)
            if eps is not None:
                eps_val = _reward_numeric_scalar(eps, f"{reward_path}.eps")
                if eps_val <= 0.0:
                    raise ValueError(f"{reward_path}.eps must be > 0")
            continue

        if reward_name == "population_correlation":
            reward_path = "rewards.terms.population_correlation"
            selected_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            if not selected_types:
                selected_types = [
                    type_name
                    for type_name in type_names
                    if bool(getattr(exp.types[type_name], "trainable", True))
                ]
            if len(selected_types) < 2:
                raise ValueError(f"{reward_path}.types must include at least two trainable types")
            non_trainable = [
                type_name
                for type_name in selected_types
                if not bool(getattr(exp.types[type_name], "trainable", True))
            ]
            if non_trainable:
                raise ValueError(f"{reward_path}.types must all be trainable in v1")

            normalization = getattr(term, "normalization", None) or "none"
            if normalization not in {"none", "total_live"}:
                raise ValueError(f"{reward_path}.normalization must be 'none' or 'total_live'")

            window_raw = getattr(term, "window", None)
            if window_raw is None:
                window_raw = 32
            window = _reward_numeric_scalar(window_raw, f"{reward_path}.window")
            if not float(window).is_integer():
                raise ValueError(f"{reward_path}.window must be an integer")
            if int(window) < 2:
                raise ValueError(f"{reward_path}.window must be >= 2")

            permissivity = getattr(term, "permissivity", None)
            if permissivity is not None:
                permissivity_val = _reward_numeric_scalar(permissivity, f"{reward_path}.permissivity")
                if permissivity_val <= 0.0:
                    raise ValueError(f"{reward_path}.permissivity must be > 0")
            eps = getattr(term, "eps", None)
            if eps is not None:
                eps_val = _reward_numeric_scalar(eps, f"{reward_path}.eps")
                if eps_val <= 0.0:
                    raise ValueError(f"{reward_path}.eps must be > 0")

            selected_set = set(selected_types)
            pair_targets = getattr(term, "pair_targets", None)
            target = getattr(term, "target", None)
            if pair_targets is None and isinstance(target, Mapping):
                pair_targets = target

            def _validate_correlation_target(value, context: str) -> None:
                corr = _reward_numeric_scalar(value, context)
                if corr < -1.0 or corr > 1.0:
                    raise ValueError(f"{context} must be in [-1, 1]")

            def _split_pair_key(raw_key) -> tuple[str, str]:
                if isinstance(raw_key, (tuple, list)) and len(raw_key) == 2:
                    return str(raw_key[0]), str(raw_key[1])
                key_s = str(raw_key)
                for separator in (":", "/", "|", ","):
                    if separator in key_s:
                        left, right = key_s.split(separator, 1)
                        return left.strip(), right.strip()
                raise ValueError(
                    f"{reward_path}.pair_targets keys must use one of ':', '/', '|', or ','"
                )

            if pair_targets is None:
                target_scalar = 0.0 if target is None else target
                _validate_correlation_target(target_scalar, f"{reward_path}.target")
            else:
                if not isinstance(pair_targets, Mapping):
                    raise ValueError(f"{reward_path}.pair_targets must be a mapping")
                if not pair_targets:
                    raise ValueError(f"{reward_path}.pair_targets must include at least one pair")
                seen_pairs: set[tuple[str, str]] = set()
                for raw_pair, raw_target in pair_targets.items():
                    left, right = _split_pair_key(raw_pair)
                    pair_context = f"{reward_path}.pair_targets[{raw_pair!r}]"
                    if left == right:
                        raise ValueError(f"{pair_context} cannot pair a type with itself")
                    unknown = [
                        type_name
                        for type_name in (left, right)
                        if type_name not in selected_set
                    ]
                    if unknown:
                        raise ValueError(f"{pair_context} must reference selected types")
                    pair_key = tuple(sorted((left, right)))
                    if pair_key in seen_pairs:
                        raise ValueError(f"{reward_path}.pair_targets contains duplicate unordered pairs")
                    seen_pairs.add(pair_key)
                    _validate_correlation_target(raw_target, pair_context)
            continue

        if reward_name == "directional_drift":
            reward_path = "rewards.terms.directional_drift"
            if int(exp.world.dim) <= 0:
                raise ValueError(f"{reward_path} requires a spatial world")
            _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            continue

        if reward_name == "global_spatial_density_deviation":
            reward_path = f"rewards.terms.{reward_name}"
            if int(exp.world.dim) <= 0:
                raise ValueError(f"{reward_path} requires a spatial world")
            selected_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            source_types = _validate_known_reward_types(
                getattr(term, "source_types", None),
                type_names,
                f"{reward_path}.source_types references unknown agent types",
            )
            if not source_types:
                source_types = selected_types or list(type_names)
            if not source_types:
                raise ValueError(f"{reward_path}.source_types must be non-empty")
            kernel = getattr(term, "kernel", None)
            if kernel is not None and kernel != "gaussian":
                raise ValueError(f"{reward_path}.kernel must be 'gaussian'")
            radius = _reward_numeric_scalar(
                getattr(term, "radius", None),
                f"{reward_path}.radius",
            )
            if radius <= 0.0:
                raise ValueError(f"{reward_path}.radius must be > 0")
            target = _reward_numeric_scalar(
                getattr(term, "target", None),
                f"{reward_path}.target",
            )
            if target < 0.0:
                raise ValueError(f"{reward_path}.target must be >= 0")
            continue

        if reward_name in {"local_density_ratio", "global_local_density_ratio"}:
            reward_path = f"rewards.terms.{reward_name}"
            if int(exp.world.dim) <= 0:
                raise ValueError(f"{reward_path} requires a spatial world")
            _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            numerator_types = _validate_known_reward_types(
                getattr(term, "numerator_types", None),
                type_names,
                f"{reward_path}.numerator_types references unknown agent types",
            )
            denominator_types = _validate_known_reward_types(
                getattr(term, "denominator_types", None),
                type_names,
                f"{reward_path}.denominator_types references unknown agent types",
            )
            if not numerator_types:
                raise ValueError(f"{reward_path}.numerator_types must be non-empty")
            if not denominator_types:
                raise ValueError(f"{reward_path}.denominator_types must be non-empty")
            denominator_set = set(denominator_types)
            if any(type_name not in denominator_set for type_name in numerator_types):
                raise ValueError(f"{reward_path}.numerator_types must be a subset of denominator_types")
            kernel = getattr(term, "kernel", None)
            if kernel is not None and kernel != "gaussian":
                raise ValueError(f"{reward_path}.kernel must be 'gaussian'")
            radius = _reward_numeric_scalar(getattr(term, "radius", None), f"{reward_path}.radius")
            if radius <= 0.0:
                raise ValueError(f"{reward_path}.radius must be > 0")
            target = _reward_numeric_scalar(getattr(term, "target", None), f"{reward_path}.target")
            if not 0.0 <= target <= 1.0:
                raise ValueError(f"{reward_path}.target must be in [0, 1]")
            permissivity = _reward_numeric_scalar(
                getattr(term, "permissivity", None),
                f"{reward_path}.permissivity",
            )
            if permissivity <= 0.0:
                raise ValueError(f"{reward_path}.permissivity must be > 0")
            continue

        if reward_name == "global_proximity":
            _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                "rewards.terms.global_proximity.types references unknown agent types",
            )
            target_type = getattr(term, "target_type", None)
            if target_type is None:
                raise ValueError("rewards.terms.global_proximity.target_type must be provided")
            if target_type not in type_names:
                raise ValueError("rewards.terms.global_proximity.target_type references unknown agent type")
            if getattr(term, "radius", None) is None:
                raise ValueError("rewards.terms.global_proximity.radius must be provided")
            radius = _reward_numeric_scalar(term.radius, "rewards.terms.global_proximity.radius")
            if radius <= 0.0:
                raise ValueError("rewards.terms.global_proximity.radius must be > 0")
            continue

        if reward_name == "global_fraction_near_target":
            _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                "rewards.terms.global_fraction_near_target.types references unknown agent types",
            )
            target_type = getattr(term, "target_type", None)
            if target_type is None:
                raise ValueError("rewards.terms.global_fraction_near_target.target_type must be provided")
            if target_type not in type_names:
                raise ValueError(
                    "rewards.terms.global_fraction_near_target.target_type references unknown agent type"
                )
            if getattr(term, "radius", None) is None:
                raise ValueError("rewards.terms.global_fraction_near_target.radius must be provided")
            radius = _reward_numeric_scalar(
                term.radius,
                "rewards.terms.global_fraction_near_target.radius",
            )
            if radius <= 0.0:
                raise ValueError("rewards.terms.global_fraction_near_target.radius must be > 0")
            target = _reward_numeric_scalar(
                term.target,
                "rewards.terms.global_fraction_near_target.target",
            )
            if not 0.0 <= target <= 1.0:
                raise ValueError("rewards.terms.global_fraction_near_target.target must be in [0, 1]")
            permissivity = _reward_numeric_scalar(
                term.permissivity,
                "rewards.terms.global_fraction_near_target.permissivity",
            )
            if permissivity <= 0.0:
                raise ValueError("rewards.terms.global_fraction_near_target.permissivity must be > 0")
            continue

        if reward_name in {"homotypic_aggregation", "global_homotypic_aggregation"}:
            reward_path = f"rewards.terms.{reward_name}"
            if int(exp.world.dim) <= 0:
                raise ValueError(f"{reward_path} requires a spatial world")
            configured_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            if not configured_types:
                configured_types = list(type_names)
            if len(configured_types) < 2:
                raise ValueError(f"{reward_path}.types must include at least two types")
            same_radius = getattr(term, "same_radius", None)
            if same_radius is None:
                same_radius = getattr(term, "radius", None)
            different_radius = getattr(term, "different_radius", None)
            if different_radius is None:
                different_radius = same_radius
            _reward_positive_scalar_or_mapping(
                same_radius,
                f"{reward_path}.same_radius",
                type_names=configured_types,
            )
            _reward_positive_scalar_or_mapping(
                different_radius,
                f"{reward_path}.different_radius",
                type_names=configured_types,
            )
            heterotypic_weight = getattr(term, "heterotypic_weight", None)
            if heterotypic_weight is not None:
                heterotypic_weight = _reward_numeric_scalar(
                    heterotypic_weight,
                    f"{reward_path}.heterotypic_weight",
                )
                if heterotypic_weight < 0.0:
                    raise ValueError(f"{reward_path}.heterotypic_weight must be >= 0")
            _validate_nonnegative_reward_schedule_endpoints(
                getattr(term, "heterotypic_weight_schedule", None),
                f"{reward_path}.heterotypic_weight_schedule",
            )
            continue

        if reward_name in {"paired_aggregation", "global_paired_aggregation"}:
            reward_path = f"rewards.terms.{reward_name}"
            if int(exp.world.dim) <= 0:
                raise ValueError(f"{reward_path} requires a spatial world")
            configured_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            if not configured_types:
                configured_types = list(type_names)
            if len(configured_types) < 2:
                raise ValueError(f"{reward_path}.types must include at least two types")
            _validate_compatible_pairs(
                getattr(term, "compatible_pairs", None),
                f"{reward_path}.compatible_pairs",
                configured_types=configured_types,
                allow_unpaired_types=bool(getattr(term, "allow_unpaired_types", False)),
            )
            same_radius = getattr(term, "same_radius", None)
            if same_radius is None:
                same_radius = getattr(term, "radius", None)
            different_radius = getattr(term, "different_radius", None)
            if different_radius is None:
                different_radius = same_radius
            _reward_positive_scalar_or_mapping(
                same_radius,
                f"{reward_path}.same_radius",
                type_names=configured_types,
            )
            _reward_positive_scalar_or_mapping(
                different_radius,
                f"{reward_path}.different_radius",
                type_names=configured_types,
            )
            heterotypic_weight = getattr(term, "heterotypic_weight", None)
            if heterotypic_weight is not None:
                heterotypic_weight = _reward_numeric_scalar(
                    heterotypic_weight,
                    f"{reward_path}.heterotypic_weight",
                )
                if heterotypic_weight < 0.0:
                    raise ValueError(f"{reward_path}.heterotypic_weight must be >= 0")
            _validate_nonnegative_reward_schedule_endpoints(
                getattr(term, "heterotypic_weight_schedule", None),
                f"{reward_path}.heterotypic_weight_schedule",
            )
            continue

        if reward_name == "population_damage_hinge":
            reward_path = f"rewards.terms.{reward_key}"
            configured_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            if not configured_types:
                raise ValueError(f"{reward_path}.types must include at least one type")
            _reward_positive_scalar_or_mapping(
                getattr(term, "target", None),
                f"{reward_path}.target",
                type_names=configured_types,
            )
            threshold = _reward_numeric_scalar(
                getattr(term, "threshold", None),
                f"{reward_path}.threshold",
            )
            if threshold < 0.0:
                raise ValueError(f"{reward_path}.threshold must be >= 0")
            normalization = _reward_numeric_scalar(
                getattr(term, "capacity", None),
                f"{reward_path}.capacity",
            )
            if normalization <= 0.0:
                raise ValueError(f"{reward_path}.capacity must be > 0")
            continue

        if reward_name == "population_band":
            reward_path = f"rewards.terms.{reward_key}"
            _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                f"{reward_path}.types references unknown agent types",
            )
            _reward_positive_scalar_or_mapping(
                getattr(term, "target", None),
                f"{reward_path}.target",
                type_names=type_names,
            )
            _reward_positive_scalar_or_mapping(
                getattr(term, "permissivity", None),
                f"{reward_path}.permissivity",
                type_names=type_names,
            )
            continue

        if reward_name == "boundary":
            boundary_types = _validate_known_reward_types(
                getattr(term, "types", None),
                type_names,
                "rewards.terms.boundary.types references unknown agent types",
            )
            target_type = getattr(term, "target_type", None)
            if boundary_types:
                if target_type is not None and target_type not in type_names:
                    raise ValueError("rewards.terms.boundary.target_type references unknown agent type")
            else:
                if target_type is None:
                    raise ValueError("rewards.terms.boundary.types or target_type must be provided")
                if target_type not in type_names:
                    raise ValueError("rewards.terms.boundary.target_type references unknown agent type")

            condition = getattr(term, "boundary_condition", None) or "either"
            if condition not in {"min", "max", "either"}:
                raise ValueError(
                    "rewards.terms.boundary.boundary_condition must be one of 'min', 'max', or 'either'"
                )
            continue

        if reward_name not in {
            "count_ratio",
            "variable_count_ratio",
            "capacity_count_ratio",
            "variable_capacity_count_ratio",
        }:
            continue

        _validate_known_reward_types(
            getattr(term, "types", None),
            type_names,
            f"rewards.terms.{reward_name}.types references unknown agent types",
        )
        numerator_types = _validate_known_reward_types(
            getattr(term, "numerator_types", None),
            type_names,
            f"rewards.terms.{reward_name}.numerator_types references unknown agent types",
        )
        denominator_types = _validate_known_reward_types(
            getattr(term, "denominator_types", None),
            type_names,
            f"rewards.terms.{reward_name}.denominator_types references unknown agent types",
        )

        if not numerator_types:
            raise ValueError(f"rewards.terms.{reward_name}.numerator_types must be non-empty")
        if not denominator_types:
            raise ValueError(f"rewards.terms.{reward_name}.denominator_types must be non-empty")

        denominator_set = set(denominator_types)
        if any(type_name not in denominator_set for type_name in numerator_types):
            raise ValueError(
                f"rewards.terms.{reward_name}.numerator_types must be a subset of denominator_types"
            )

        if reward_name == "count_ratio":
            target = _reward_numeric_scalar(term.target, "rewards.terms.count_ratio.target")
            if not 0.0 <= target <= 1.0:
                raise ValueError("rewards.terms.count_ratio.target must be in [0, 1]")
        elif reward_name == "variable_count_ratio":
            field_name = getattr(term, "field", None)
            if field_name is None or isinstance(field_name, Mapping):
                raise ValueError("rewards.terms.variable_count_ratio.field must be a field name")
            if str(field_name) not in exp.world.fields:
                raise ValueError("rewards.terms.variable_count_ratio.field references unknown world field")
            if getattr(term, "target", None) is not None:
                raise ValueError(
                    "rewards.terms.variable_count_ratio.target is not supported; use field"
                )
        elif reward_name == "capacity_count_ratio":
            target = _reward_numeric_scalar(
                term.target,
                "rewards.terms.capacity_count_ratio.target",
            )
            if not 0.0 <= target <= 1.0:
                raise ValueError("rewards.terms.capacity_count_ratio.target must be in [0, 1]")
            capacity = _reward_numeric_scalar(
                getattr(term, "capacity", None),
                "rewards.terms.capacity_count_ratio.capacity",
            )
            if capacity <= 0.0:
                raise ValueError("rewards.terms.capacity_count_ratio.capacity must be > 0")
        else:
            field_name = getattr(term, "field", None)
            if field_name is None or isinstance(field_name, Mapping):
                raise ValueError("rewards.terms.variable_capacity_count_ratio.field must be a field name")
            if str(field_name) not in exp.world.fields:
                raise ValueError("rewards.terms.variable_capacity_count_ratio.field references unknown world field")
            if getattr(term, "target", None) is not None:
                raise ValueError(
                    "rewards.terms.variable_capacity_count_ratio.target is not supported; use field"
                )
            capacity = _reward_numeric_scalar(
                getattr(term, "capacity", None),
                "rewards.terms.variable_capacity_count_ratio.capacity",
            )
            if capacity <= 0.0:
                raise ValueError("rewards.terms.variable_capacity_count_ratio.capacity must be > 0")

        permissivity = _reward_numeric_scalar(
            term.permissivity,
            f"rewards.terms.{reward_name}.permissivity",
        )
        if permissivity <= 0.0:
            raise ValueError(f"rewards.terms.{reward_name}.permissivity must be > 0")


def validate_experiment(
    exp: ExperimentCfg,
    *,
    reward_registry: RewardRegistry | None = None,
) -> ExperimentCfg:
    if not exp.types:
        raise ValueError("Experiment must define at least one agent type")

    _validate_time_cfg(exp.time)
    validate_world(exp.world)
    _field_substep_count(exp)
    type_names = tuple(exp.types.keys())
    machinery_stress = getattr(getattr(exp.biophysics, "machinery", None), "stress", {}) or {}
    for name, cfg in exp.types.items():
        if cfg.physics.dt is not None:
            dt_in_step_unit = duration_in_unit(cfg.physics.dt, exp.time.step_unit, exp.time.step_unit)
            if abs(float(dt_in_step_unit) - float(exp.time.step_duration)) > 1e-9:
                raise ValueError(
                    f"[{name}] legacy physics.dt must match time.step_duration when provided"
                )
        stress_cfg = machinery_stress.get(name)
        secreted_release_exemptions = (
            [str(stress_cfg.channel)]
            if stress_cfg is not None and str(getattr(stress_cfg, "family", "")) == "secreted"
            else ()
        )
        validate_agent_type(
            name,
            cfg,
            exp.world,
            type_names=type_names,
            secreted_release_exemptions=secreted_release_exemptions,
        )

    pulse_groups: dict[str, tuple[str, TransientPopulationPulseCfg]] = {}
    for name, cfg in exp.types.items():
        pulse = cfg.perturbations.transient_population_pulse
        if pulse is None or pulse.event_group is None:
            continue
        if not isinstance(pulse.event_group, str) or not pulse.event_group.strip():
            raise ValueError(f"[{name}] focal event_group must be a nonempty string")
        if not pulse.enabled or pulse.kind == "size":
            raise ValueError(f"[{name}] event_group requires an enabled focal pulse")
        previous_name, previous = pulse_groups.setdefault(pulse.event_group, (name, pulse))
        if pulse != previous:
            raise ValueError(
                f"[{name}] shared focal event_group {pulse.event_group!r} requires identical "
                f"pulse configuration (differs from [{previous_name}])"
            )

    tf_dims = {cfg.biochem.tf_dim for cfg in exp.types.values()}
    if len(tf_dims) != 1:
        raise ValueError(f"All agent types must share the same tf_dim, got {sorted(tf_dims)}")
    shared_tf_dim = tf_dims.pop()
    orthogonal_types = [
        name
        for name, cfg in exp.types.items()
        if cfg.biochem.tf_init_mode == "orthogonal_by_type"
    ]
    if shared_tf_dim < len(orthogonal_types):
        raise ValueError(
            f"biochem.tf_dim ({shared_tf_dim}) must be >= number of orthogonal TF-init types "
            f"({len(orthogonal_types)}) to enable orthogonal TF init"
        )

    if len(exp.types) < 2:
        for name, cfg in exp.types.items():
            if cfg.actions.differentiate:
                raise ValueError(
                    f"[{name}] actions.differentiate requires at least two agent types"
                )

    effective_reward_registry = resolve_reward_registry(
        exp.rewards,
        reward_registry=reward_registry or builtin_reward_registry,
    )
    _validate_rewards(
        exp,
        type_names=type_names,
        reward_registry=effective_reward_registry,
    )
    _validate_exogenous(exp)
    _validate_biophysics(exp, type_names=type_names)

    return exp


def validate_experiment_file(
    path: Union[str, Path],
    *,
    reward_registry: RewardRegistry | None = None,
) -> ExperimentCfg:
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        raise ValueError(f"Experiment config {cfg_path} is empty")
    # Ignore legacy training-only sections if present.
    data.pop("runtime", None)
    data.pop("alg", None)
    _reject_legacy_lifecycle_config(data)
    exp = ExperimentCfg(**data)
    return validate_experiment(exp, reward_registry=reward_registry)


def _reject_legacy_lifecycle_config(data: dict) -> None:
    for type_name, type_cfg in (data.get("types") or {}).items():
        physics_cfg = type_cfg.get("physics") or {}
        if "dt" in physics_cfg:
            raise ValueError(f"[{type_name}] physics.dt is no longer supported; use time.step_duration")

        actions_cfg = type_cfg.get("actions") or {}
        for action_name in ("proliferation", "death"):
            if action_name in actions_cfg and isinstance(actions_cfg[action_name], bool):
                raise ValueError(
                    f"[{type_name}] actions.{action_name} must be a mapping with enabled and refractory settings"
                )

        perturbations_cfg = type_cfg.get("perturbations") or {}
        if "basal_death_hazard" in perturbations_cfg:
            raise ValueError(
                f"[{type_name}] perturbations.basal_death_hazard is no longer supported; use death_prob"
            )
        if "basal_division_hazard" in perturbations_cfg:
            raise ValueError(
                f"[{type_name}] perturbations.basal_division_hazard is no longer supported; use proliferation_prob"
            )
