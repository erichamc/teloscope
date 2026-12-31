#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Generate a pre-launch plausibility report for a BioMARL variant."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import math
import shlex
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omegaconf import OmegaConf

from biomarl.config.runner_validation import (
    compose_and_validate_runner_config,
    validate_runner_config,
)
from biomarl.rewards.registry import resolve_reward_scope
from biomarl.utils.biophysics import resolve_biophysical_constraints
from biomarl.utils.lifecycle import TIME_UNIT_TO_SECONDS


CANONICAL_BOOL_SETTINGS = {
    "use_two_stream_rewards": True,
    "use_value_normalization": True,
    "mask_alive": True,
    "reset_zero": True,
    "deterministic_birth_death": False,
}


def _to_plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {k: _to_plain(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(k): _to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain(v) for v in value]
    return value


def _json_stable(value: Any) -> str:
    return json.dumps(_to_plain(value), sort_keys=True, separators=(",", ":"), default=str)


def _sha256_short(value: Any) -> str:
    return hashlib.sha256(_json_stable(value).encode("utf-8")).hexdigest()[:16]


def _read_task_spec(args: argparse.Namespace) -> str:
    if args.task_spec and args.task_spec_file:
        raise ValueError("Provide either --task-spec or --task-spec-file, not both.")
    if args.task_spec:
        return args.task_spec.strip()
    if args.task_spec_file:
        return Path(args.task_spec_file).expanduser().resolve().read_text(encoding="utf-8").strip()
    return ""


def _extract_overrides_from_command(command: str) -> list[str]:
    tokens = shlex.split(command, comments=True, posix=True)
    runner_idx = None
    for idx, token in enumerate(tokens):
        if (
            token.endswith("scripts/runner.py")
            or token.endswith("runner.py")
            or Path(token).name == "biomarl-train"
        ):
            runner_idx = idx
            break
    if runner_idx is None:
        return []

    overrides: list[str] = []
    for token in tokens[runner_idx + 1 :]:
        if token in {"|", ">", ">>", "2>", "2>>"}:
            break
        if token.startswith("-"):
            continue
        if "=" in token or token.startswith("+") or token.startswith("~"):
            overrides.append(token)
    return overrides


def overrides_from_runner_command_file(path: Path, *, command_index: int = 0) -> list[str]:
    text = path.read_text(encoding="utf-8")
    commands: list[str]
    if path.suffix.lower() == ".json":
        document = json.loads(text)
        entries = document.get("entries", []) if isinstance(document, Mapping) else []
        commands = [
            str(entry.get("run_command", "")).strip()
            for entry in entries
            if isinstance(entry, Mapping) and str(entry.get("run_command", "")).strip()
        ]
    else:
        commands = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "runner.py" in line or "biomarl-train" in line:
                commands.append(line)
    if not commands:
        raise ValueError(f"No BioMARL runner command found in {path}")
    if command_index < 0 or command_index >= len(commands):
        raise IndexError(
            f"--command-index {command_index} is outside the {len(commands)} runner commands in {path}"
        )
    overrides = _extract_overrides_from_command(commands[command_index])
    if not overrides:
        raise ValueError(
            f"Could not extract Hydra overrides from command {command_index} in {path}"
        )
    return overrides


def resolve_overrides(args: argparse.Namespace) -> list[str]:
    overrides: list[str] = []
    if args.runner_command_file:
        overrides.extend(
            overrides_from_runner_command_file(
                Path(args.runner_command_file).expanduser().resolve(),
                command_index=int(args.command_index),
            )
        )
    overrides.extend(args.overrides or [])
    if not overrides and not args.variant_record:
        raise ValueError("Provide Hydra overrides, --runner-command-file, or --variant-record.")
    return overrides


def resolved_config_from_variant_record(path: Path) -> tuple[dict[str, Any], Path]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, Mapping):
        raise ValueError(f"Variant record must be a JSON object: {path}")
    resolved_config = record.get("resolved_config")
    if not isinstance(resolved_config, Mapping):
        raise ValueError(f"Variant record has no resolved_config object: {path}")
    if path.name != "variant.json" or path.parent.parent.name != "variants":
        raise ValueError(
            "--variant-record must point to <TASK_ROOT>/variants/<variant-id>/variant.json"
        )
    return copy.deepcopy(dict(resolved_config)), path.parents[2]


def _safe_cfg_container(cfg: Any) -> dict[str, Any]:
    try:
        return dict(OmegaConf.to_container(cfg, resolve=True))
    except Exception:
        return dict(OmegaConf.to_container(cfg, resolve=False))


def _seconds(value: float, unit: str) -> float:
    return float(value) * float(TIME_UNIT_TO_SECONDS[str(unit)])


def _duration_to_steps(value: float, unit: str, *, step_duration: float, step_unit: str) -> float:
    step_seconds = _seconds(step_duration, step_unit)
    if step_seconds <= 0.0:
        return math.inf
    return _seconds(value, unit) / step_seconds


def _finite_or_none(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _feature_mentions_field(feature: str, field_name: str) -> bool:
    return f"field:{field_name}" in feature or feature == field_name


def summarize_types(exp: Any, caps: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    type_caps = dict((caps or {}).get("types") or {})
    for type_name, cfg in exp.types.items():
        actions = cfg.actions
        static_actions = cfg.static_actions
        perturbations = cfg.perturbations
        entries.append(
            {
                "name": type_name,
                "trainable": bool(cfg.trainable),
                "max_agents": int(cfg.max_agents),
                "initial_count": {
                    "init_count": cfg.init_count,
                    "min_initial": cfg.min_initial,
                    "max_initial": cfg.max_initial,
                },
                "movement": {
                    "actions_velocity": bool(actions.velocity),
                    "stationary": bool(cfg.physics.stationary),
                    "vmax": float(cfg.physics.vmax),
                    "drag": float(cfg.physics.drag),
                    "random_move_scale": float(static_actions.random_move_scale),
                },
                "contact": {
                    "radius": float(cfg.contact.radius),
                    "neighbor_limit": int(cfg.contact.neighbor_limit),
                    "reducers": list(cfg.contact.reducers),
                },
                "biochem": {
                    "surface": list(cfg.biochem.surface),
                    "secreted": list(cfg.biochem.secreted),
                    "receptors": list(cfg.biochem.receptors),
                    "tf_dim": int(cfg.biochem.tf_dim),
                    "tf_update_alpha": float(getattr(cfg.biochem, "tf_update_alpha", 0.0) or 0.0),
                },
                "observables": list(cfg.observables.features),
                "actions": {
                    "surface_prod_channels": list(actions.surface_prod_channels),
                    "surface_decay_channels": list(actions.surface_decay_channels),
                    "secreted_prod_channels": list(actions.secreted_prod_channels),
                    "secreted_decay_channels": list(actions.secreted_decay_channels),
                    "secreted_release_channels": list(actions.secreted_release_channels),
                    "field_endocytosis_channels": list(actions.field_endocytosis_channels),
                    "receptor_prod_channels": list(actions.receptor_prod_channels),
                    "receptor_decay_channels": list(actions.receptor_decay_channels),
                    "proliferation": _to_plain(actions.proliferation),
                    "death": _to_plain(actions.death),
                    "differentiate": bool(actions.differentiate),
                    "differentiate_targets": list(actions.differentiate_targets),
                    "clip_rates": actions.clip_rates,
                },
                "static_actions": _to_plain(static_actions),
                "perturbations": _to_plain(perturbations),
                "resolved_caps": type_caps.get(type_name, {}),
            }
        )
    return entries


def summarize_fields(exp: Any) -> list[dict[str, Any]]:
    fields = []
    step_duration = float(exp.time.step_duration)
    world_dim = int(exp.world.dim)
    grid_spacing = None
    if world_dim > 0:
        grid_spacing = [
            float(size) / float(grid)
            for size, grid in zip(list(exp.world.size)[:world_dim], list(exp.world.grid)[:world_dim])
            if float(grid) > 0.0
        ]

    for field_name, field_cfg in exp.world.fields.items():
        diffusion = float(field_cfg.diffusion)
        decay = float(field_cfg.decay)
        half_life_units = math.log(2.0) / decay if decay > 0.0 else math.inf
        half_life_steps = half_life_units / step_duration if step_duration > 0.0 else math.inf
        diffusion_length = math.sqrt(4.0 * diffusion / decay) if decay > 0.0 and diffusion > 0.0 else math.inf if decay == 0.0 and diffusion > 0.0 else 0.0
        diffusion_step_radius = math.sqrt(max(0.0, 4.0 * diffusion * step_duration))
        retention_per_step = math.exp(-decay * step_duration) if decay >= 0.0 else None

        producers = []
        releasers = []
        endocytosis = []
        observers = []
        for type_name, type_cfg in exp.types.items():
            actions = type_cfg.actions
            if field_name in actions.secreted_prod_channels:
                producers.append(type_name)
            if field_name in actions.secreted_release_channels:
                releasers.append(type_name)
            if field_name in actions.field_endocytosis_channels:
                endocytosis.append(type_name)
            if any(_feature_mentions_field(str(feature), field_name) for feature in type_cfg.observables.features):
                observers.append(type_name)

        fields.append(
            {
                "name": field_name,
                "diffusion": diffusion,
                "decay": decay,
                "init": str(field_cfg.init),
                "init_min": field_cfg.init_min,
                "init_max": field_cfg.init_max,
                "half_life_time_units": _finite_or_none(half_life_units),
                "half_life_steps": _finite_or_none(half_life_steps),
                "retention_per_step": retention_per_step,
                "diffusion_step_radius": diffusion_step_radius,
                "approx_interaction_radius": _finite_or_none(diffusion_length),
                "approx_interaction_radius_infinite": not math.isfinite(diffusion_length),
                "grid_spacing": grid_spacing,
                "producers": producers,
                "releasers": releasers,
                "endocytosis": endocytosis,
                "observers": observers,
            }
        )
    return fields


def summarize_rewards(exp: Any) -> list[dict[str, Any]]:
    rewards = []
    for name, term in exp.rewards.terms.items():
        try:
            scope = resolve_reward_scope(name, term, context=f"reward term '{name}'")
        except Exception:
            scope = getattr(term, "scope", None)
        rewards.append(
            {
                "name": name,
                "scope": scope,
                "weight": getattr(term, "weight", 1.0),
                "types": getattr(term, "types", None),
                "source_types": getattr(term, "source_types", None),
                "numerator_types": getattr(term, "numerator_types", None),
                "denominator_types": getattr(term, "denominator_types", None),
                "target": getattr(term, "target", None),
                "radius": getattr(term, "radius", None),
                "same_radius": getattr(term, "same_radius", None),
                "different_radius": getattr(term, "different_radius", None),
                "burn_in_steps": getattr(term, "burn_in_steps", None),
                "weight_schedule": _to_plain(getattr(term, "weight_schedule", None)),
                "heterotypic_weight_schedule": _to_plain(
                    getattr(term, "heterotypic_weight_schedule", None)
                ),
            }
        )
    return rewards


def _term_weight_is_active(reward: Mapping[str, Any]) -> bool:
    try:
        return abs(float(reward.get("weight", 1.0) or 0.0)) > 0.0
    except Exception:
        return True


def _infer_lam_target(task_spec: str, rewards: Sequence[Mapping[str, Any]], config_id: str) -> tuple[float | None, str]:
    text = " ".join(
        [
            task_spec,
            config_id,
            " ".join(str(reward.get("name", "")) for reward in rewards),
        ]
    ).lower()
    if "aggregation" in text or "ratio" in text or "count_ratio" in text or "local_density_ratio" in text:
        return 0.9, "aggregation or ratio-like task"
    if "population size" in text or "population_size" in text or "control" in text or "proliferation" in text:
        return 0.95, "population-size/control-like task"
    return None, "task family not inferred"


def _issue(severity: str, code: str, message: str, evidence: Any = None, recommendation: str = "") -> dict[str, Any]:
    return {
        "severity": severity,
        "code": code,
        "message": message,
        "evidence": evidence,
        "recommendation": recommendation,
    }


def _schedule_enabled(schedule: Any) -> bool:
    return bool(isinstance(schedule, Mapping) and schedule.get("enabled", False))


def _collect_reward_radii(rewards: Sequence[Mapping[str, Any]]) -> list[float]:
    radii: list[float] = []
    for reward in rewards:
        for key in ("radius", "same_radius", "different_radius"):
            value = reward.get(key)
            if value is not None:
                try:
                    radii.append(float(value))
                except (TypeError, ValueError):
                    pass
    return radii


def compute_minibatch_summary(type_summaries: Sequence[Mapping[str, Any]], training: Mapping[str, Any]) -> list[dict[str, Any]]:
    horizon = int(training.get("horizon", 1) or 1)
    num_envs = int(training.get("num_envs", 1) or 1)
    minibatch_size = int(training.get("minibatch_size", 1) or 1)
    entries: list[dict[str, Any]] = []
    for type_entry in type_summaries:
        if not bool(type_entry.get("trainable", True)):
            continue
        max_agents = int(type_entry.get("max_agents", 0) or 0)
        batch_size = horizon * num_envs * max_agents
        num_minibatches = max(1, batch_size // minibatch_size) if minibatch_size > 0 else 1
        actual_minibatch_size = batch_size // num_minibatches if num_minibatches > 0 else batch_size
        entries.append(
            {
                "type": type_entry.get("name"),
                "batch_size": batch_size,
                "configured_minibatch_size": minibatch_size,
                "num_minibatches": num_minibatches,
                "actual_minibatch_size": actual_minibatch_size,
            }
        )
    return entries


def collect_issue_candidates(
    *,
    task_spec: str,
    config_id: str,
    type_summaries: Sequence[Mapping[str, Any]],
    field_summaries: Sequence[Mapping[str, Any]],
    reward_summaries: Sequence[Mapping[str, Any]],
    training: Mapping[str, Any],
    policy: Mapping[str, Any],
    run: Mapping[str, Any],
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []

    for key, expected in CANONICAL_BOOL_SETTINGS.items():
        actual = training.get(key)
        if actual is not expected:
            issues.append(
                _issue(
                    "warning",
                    f"noncanonical_{key}",
                    f"`training.{key}` differs from canonical default.",
                    {"expected": expected, "actual": actual},
                    "Confirm this deviation is intentional before launch.",
                )
            )

    gamma = float(training.get("gamma", 0.0) or 0.0)
    if abs(gamma - 0.9) > 1e-8:
        issues.append(
            _issue(
                "warning",
                "noncanonical_gamma",
                "`training.gamma` differs from canonical 0.9.",
                {"actual": gamma},
                "Use gamma=0.9 unless temporal credit assignment is the tested hypothesis.",
            )
        )

    lam_target, lam_reason = _infer_lam_target(task_spec, reward_summaries, config_id)
    lam_actual = float(training.get("lam", 0.0) or 0.0)
    if lam_target is not None and abs(lam_actual - lam_target) > 1e-8:
        issues.append(
            _issue(
                "warning",
                "noncanonical_lam",
                f"`training.lam` differs from the guideline for {lam_reason}.",
                {"expected": lam_target, "actual": lam_actual},
                "Document the credit-assignment rationale if keeping this setting.",
            )
        )

    policy_params = dict(policy.get("params") or {})
    if bool(policy_params.get("receptor_gate", False)):
        issues.append(
            _issue(
                "critical",
                "receptor_gate_true",
                "`policy.params.receptor_gate=true` is noncanonical.",
                {"actual": policy_params.get("receptor_gate")},
                "Use `policy.params.receptor_gate=false` or get explicit user risk acceptance.",
            )
        )

    run_steps = int(run.get("steps", 0) or 0)
    if run_steps == 512:
        issues.append(
            _issue(
                "warning",
                "calibration_budget",
                "`run.steps=512` should be treated as calibration unless prior evidence shows sufficiency.",
                {"run_steps": run_steps},
                "Record the run as screening/calibration or justify 512-step sufficiency.",
            )
        )
    elif 0 < run_steps < 512:
        issues.append(
            _issue(
                "critical",
                "underpowered_budget",
                "`run.steps` is below the normal calibration budget.",
                {"run_steps": run_steps},
                "Increase run.steps or label the run as a smoke test.",
            )
        )

    horizon = int(training.get("horizon", 1) or 1)
    step_duration = float(training.get("step_duration", 1.0) or 1.0)
    # Training configs do not store step units, so lifecycle checks below use experiment-derived steps
    # passed through each type summary when available.
    del step_duration

    for type_entry in type_summaries:
        action_summary = type_entry.get("actions", {})
        for action_name, time_key, unit_key in (
            ("proliferation", "min_division_time", "min_division_time_unit"),
            ("death", "min_death_time", "min_death_time_unit"),
        ):
            action_cfg = action_summary.get(action_name) or {}
            if not action_cfg or not bool(action_cfg.get("enabled", False)):
                continue
            steps = action_cfg.get("min_time_steps")
            if steps is None:
                continue
            if float(steps) > float(horizon):
                issues.append(
                    _issue(
                        "warning",
                        f"{action_name}_floor_exceeds_horizon",
                        f"{type_entry.get('name')} {action_name} timing floor exceeds rollout horizon.",
                        {
                            "type": type_entry.get("name"),
                            "required_steps": steps,
                            "horizon": horizon,
                            "raw_time": action_cfg.get(time_key),
                            "unit": action_cfg.get(unit_key),
                        },
                        "Increase horizon or document why single-rollout lifecycle credit is not needed.",
                    )
                )

    minibatches = compute_minibatch_summary(type_summaries, training)
    for entry in minibatches:
        if int(entry["num_minibatches"]) > 128:
            issues.append(
                _issue(
                    "warning",
                    "many_minibatches",
                    "This type has many PPO minibatches; prefer fewer subject to memory limits.",
                    entry,
                    "Confirm this is memory-driven or increase minibatch_size.",
                )
            )

    learning_rate = float(training.get("learning_rate", 0.0) or 0.0)
    lr_schedule = training.get("learning_rate_schedule")
    target_kl = training.get("target_kl")
    if learning_rate > 0.001:
        issues.append(
            _issue(
                "critical",
                "very_high_learning_rate",
                "Learning rate is above the canonical high-LR exception.",
                {"learning_rate": learning_rate},
                "Lower LR or provide explicit schedule and stability rationale.",
            )
        )
    elif learning_rate > 0.0005 and (not _schedule_enabled(lr_schedule) or target_kl is None):
        issues.append(
            _issue(
                "warning",
                "high_lr_without_guard",
                "Learning rate above 5e-4 should usually have an explicit schedule and KL guard.",
                {"learning_rate": learning_rate, "schedule": lr_schedule, "target_kl": target_kl},
                "Add LR schedule plus target_kl or justify persistent high learning.",
            )
        )

    entropy_coef = float(training.get("entropy_coef", 0.0) or 0.0)
    entropy_schedule = training.get("entropy_coef_schedule")
    if entropy_coef > 0.002:
        issues.append(
            _issue(
                "warning",
                "high_entropy",
                "Entropy coefficient is above the usual canonical range.",
                {"entropy_coef": entropy_coef},
                "Confirm persistent exploration is intended.",
            )
        )
    elif entropy_coef >= 0.002 and not _schedule_enabled(entropy_schedule) and run_steps <= 512:
        issues.append(
            _issue(
                "warning",
                "short_run_entropy_not_scheduled",
                "Short/calibration runs usually decay entropy from 0.002.",
                {"entropy_coef": entropy_coef, "schedule": entropy_schedule},
                "Enable entropy decay or justify fixed exploration pressure.",
            )
        )

    active_global = [r for r in reward_summaries if r.get("scope") == "global" and _term_weight_is_active(r)]
    active_individual = [
        r for r in reward_summaries if r.get("scope") == "individual" and _term_weight_is_active(r)
    ]
    wG = float(training.get("wG", 0.0) or 0.0)
    wG_schedule = training.get("wG_schedule")
    if active_global and abs(wG) <= 1e-8 and not _schedule_enabled(wG_schedule):
        issues.append(
            _issue(
                "blocker",
                "global_rewards_inactive",
                "Meaningful global rewards are configured but `wG=0` with no active schedule.",
                {"global_rewards": [r["name"] for r in active_global], "wG": wG},
                "Set an active wG value/schedule or move rewards to the individual stream.",
            )
        )
    if active_global and not active_individual:
        if abs(wG - 1.0) > 1e-8 or _schedule_enabled(wG_schedule):
            issues.append(
                _issue(
                    "warning",
                    "global_only_noncanonical_wg",
                    "Global-only tasks normally use `wG=1.0` with schedule disabled.",
                    {"wG": wG, "wG_schedule": wG_schedule},
                    "Use fixed wG=1.0 or justify the schedule.",
                )
            )
    if active_global and active_individual:
        if not _schedule_enabled(wG_schedule):
            issues.append(
                _issue(
                    "warning",
                    "mixed_stream_without_wg_ramp",
                    "Mixed individual/global rewards usually use a wG ramp.",
                    {"wG": wG, "wG_schedule": wG_schedule},
                    "Use a ramp such as 0 -> 0.5/0.7 unless fixed mixing is intentional.",
                )
            )
        if abs(wG - 1.0) <= 1e-8 and not _schedule_enabled(wG_schedule):
            issues.append(
                _issue(
                    "critical",
                    "mixed_stream_global_only_optimization",
                    "Mixed rewards with fixed wG=1.0 leave individual terms diagnostic-only.",
                    {"individual_rewards": [r["name"] for r in active_individual]},
                    "Use a wG ramp or explicitly accept individual reward terms as diagnostics.",
                )
            )

    reward_radii = _collect_reward_radii(reward_summaries)
    max_reward_radius = max(reward_radii) if reward_radii else None
    for field_entry in field_summaries:
        producers = list(field_entry.get("producers") or [])
        releasers = list(field_entry.get("releasers") or [])
        decay = float(field_entry.get("decay", 0.0) or 0.0)
        if decay <= 0.0 and (producers or releasers):
            issues.append(
                _issue(
                    "warning",
                    "field_saturation_risk",
                    "A produced/released field has non-positive decay and may saturate or persist indefinitely.",
                    {"field": field_entry.get("name"), "producers": producers, "releasers": releasers},
                    "Add decay or document that persistent/global memory is intended.",
                )
            )
        if releasers and not producers:
            issues.append(
                _issue(
                    "warning",
                    "field_release_without_production",
                    "A field has releasers but no matching secreted production action.",
                    {"field": field_entry.get("name"), "releasers": releasers},
                    "Confirm initial/internal stores or static production make release meaningful.",
                )
            )
        radius = field_entry.get("approx_interaction_radius")
        if max_reward_radius is not None and radius is not None and float(radius) < 0.5 * max_reward_radius:
            issues.append(
                _issue(
                    "warning",
                    "field_shorter_than_reward_window",
                    "Field interaction radius is much shorter than a configured reward/contact window.",
                    {
                        "field": field_entry.get("name"),
                        "approx_interaction_radius": radius,
                        "max_reward_radius": max_reward_radius,
                    },
                    "Confirm communication only needs very local neighbors or adjust diffusion/decay.",
                )
            )

    return issues


def _add_lifecycle_steps(type_summaries: list[dict[str, Any]], exp: Any) -> None:
    step_duration = float(exp.time.step_duration)
    step_unit = str(exp.time.step_unit)
    by_name = {entry["name"]: entry for entry in type_summaries}
    for type_name, cfg in exp.types.items():
        entry = by_name.get(type_name)
        if entry is None:
            continue
        for action_name, time_key, unit_key in (
            ("proliferation", "min_division_time", "min_division_time_unit"),
            ("death", "min_death_time", "min_death_time_unit"),
        ):
            action_cfg = entry["actions"].get(action_name)
            source_cfg = getattr(cfg.actions, action_name)
            if not action_cfg:
                continue
            duration = float(getattr(source_cfg, time_key))
            unit = str(getattr(source_cfg, unit_key))
            action_cfg["min_time_steps"] = _duration_to_steps(
                duration,
                unit,
                step_duration=step_duration,
                step_unit=step_unit,
            )


def build_reward_hack_prompts(reward_summaries: Sequence[Mapping[str, Any]]) -> list[str]:
    names = {str(reward.get("name")) for reward in reward_summaries}
    prompts = [
        "Can agents maximize the configured terms by doing nothing, dying out, or keeping helper populations inert?",
        "Can agents saturate all live slots or fields while still scoring well?",
        "Can agents exploit boundary/contact geometry instead of the intended biological circuit?",
    ]
    if "boundary" in names:
        prompts.append("Does the boundary term only penalize exact edge cases while allowing near-extinction or near-capacity solutions?")
    if any("ratio" in name for name in names):
        prompts.append("Can the ratio target be met with too few live agents or one uninformative spatial cluster?")
    if any("production_cost" in name or "energy" in name for name in names):
        prompts.append("Can cost terms suppress the very secretion, movement, or expression required by the task?")
    return prompts


def ledger_status(path: Path | None, fingerprint: str) -> dict[str, Any]:
    if path is None:
        return {"status": "not_checked", "path": None, "fingerprint_found": False}
    if not path.exists():
        return {"status": "missing_notebook", "path": str(path), "fingerprint_found": False}
    text = path.read_text(encoding="utf-8")
    found = fingerprint in text
    if found:
        status = "matched"
    elif "Plausibility Validation Ledger" in text:
        status = "stale_or_missing_fingerprint"
    else:
        status = "ledger_absent"
    return {"status": status, "path": str(path), "fingerprint_found": found}


def verdict_from_issues(issues: Sequence[Mapping[str, Any]]) -> str:
    severities = {str(issue.get("severity")) for issue in issues}
    if "blocker" in severities:
        return "blocked_until_revised"
    if "critical" in severities:
        return "needs_user_risk_acceptance"
    if "warning" in severities:
        return "plausible_with_warnings"
    return "plausible"


def build_report(
    *,
    config_id: str,
    task_spec: str,
    overrides: Sequence[str] = (),
    experiment_notebook: Path | None = None,
    config_dir: Path | None = None,
    resolved_config: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    if resolved_config is not None:
        if overrides:
            raise ValueError("Hydra overrides cannot be combined with an immutable resolved config.")
        cfg = OmegaConf.create(copy.deepcopy(dict(resolved_config)))
        result = validate_runner_config(cfg, base_dir=base_dir)
        config_source = "variant_record"
    else:
        result = compose_and_validate_runner_config(
            list(overrides),
            config_dir=config_dir,
            config_name="runner",
        )
        config_source = "hydra_overrides"
    cfg_container = _safe_cfg_container(result.cfg)
    exp = result.experiment
    policy = _to_plain(result.policy)
    run = _to_plain(result.run)
    training = _to_plain(result.training)
    compute = _to_plain(result.compute)
    if compute.get("num_envs") is not None:
        training["num_envs"] = int(compute["num_envs"])

    caps = resolve_biophysical_constraints(exp, policy_params=policy.get("params") or {})
    type_summaries = summarize_types(exp, caps)
    _add_lifecycle_steps(type_summaries, exp)
    field_summaries = summarize_fields(exp)
    reward_summaries = summarize_rewards(exp)
    minibatches = compute_minibatch_summary(type_summaries, training)

    scientific_run = copy.deepcopy(cfg_container.get("run") or {})
    for key in (
        "name",
        "instance_id",
        "description",
        "artifact_root",
        "artifact_prefix",
        "metadata",
        "tags",
    ):
        scientific_run.pop(key, None)
    fingerprint_payload = {
        "task_spec": task_spec,
        "run": scientific_run,
        "num_envs": compute.get("num_envs"),
        "policy": cfg_container.get("policy"),
        "training": cfg_container.get("training"),
        "experiment": cfg_container.get("experiment"),
    }
    fingerprint = _sha256_short(fingerprint_payload)

    issues = collect_issue_candidates(
        task_spec=task_spec,
        config_id=config_id,
        type_summaries=type_summaries,
        field_summaries=field_summaries,
        reward_summaries=reward_summaries,
        training=training,
        policy=policy,
        run=run,
    )
    verdict = verdict_from_issues(issues)

    return {
        "config_id": config_id,
        "fingerprint": fingerprint,
        "verdict": verdict,
        "config_source": config_source,
        "overrides": list(overrides),
        "task_spec_present": bool(task_spec.strip()),
        "ledger": ledger_status(experiment_notebook, fingerprint),
        "run": run,
        "compute": compute,
        "policy": policy,
        "training": training,
        "experiment_summary": {
            "time": _to_plain(exp.time),
            "world": {
                "dim": int(exp.world.dim),
                "size": list(exp.world.size),
                "grid": list(exp.world.grid),
                "boundary": str(exp.world.boundary),
                "field_solver": _to_plain(exp.world.field_solver),
            },
            "biophysical_constraints": caps,
            "types": type_summaries,
            "fields": field_summaries,
            "rewards": reward_summaries,
        },
        "minibatches": minibatches,
        "issues": issues,
        "reward_hack_prompts": build_reward_hack_prompts(reward_summaries),
    }


def _format_issue(issue: Mapping[str, Any]) -> str:
    evidence = issue.get("evidence")
    evidence_text = "" if evidence in (None, "") else f" Evidence: `{json.dumps(evidence, default=str)}`"
    rec = issue.get("recommendation") or ""
    rec_text = "" if not rec else f" Recommendation: {rec}"
    return f"- [{issue.get('severity')}] `{issue.get('code')}`: {issue.get('message')}{evidence_text}{rec_text}"


def render_markdown(report: Mapping[str, Any]) -> str:
    issues = list(report.get("issues") or [])
    blockers = [issue for issue in issues if issue.get("severity") == "blocker"]
    warnings = [issue for issue in issues if issue.get("severity") == "warning"]
    critical = [issue for issue in issues if issue.get("severity") == "critical"]
    fields = report.get("experiment_summary", {}).get("fields", [])
    rewards = report.get("experiment_summary", {}).get("rewards", [])

    lines = [
        f"# Plausibility Report: {report.get('config_id')}",
        "",
        "## Verdict",
        f"- Verdict: `{report.get('verdict')}`",
        f"- Fingerprint: `{report.get('fingerprint')}`",
        f"- Notebook ledger: `{report.get('ledger', {}).get('status')}`",
        "",
        "## Resolved Config Evidence",
        f"- Source: `{report.get('config_source')}`",
        f"- Overrides: `{' '.join(report.get('overrides') or [])}`",
        f"- Run steps: `{report.get('run', {}).get('steps')}`",
        f"- Horizon: `{report.get('training', {}).get('horizon')}`",
        f"- Num envs: `{report.get('training', {}).get('num_envs')}`",
        f"- Policy kind: `{report.get('policy', {}).get('kind')}`",
        f"- Receptor gate: `{(report.get('policy', {}).get('params') or {}).get('receptor_gate', False)}`",
        "",
        "## Environment And Biophysics Plausibility",
    ]
    if fields:
        for field in fields:
            radius = field.get("approx_interaction_radius")
            radius_text = "infinite" if field.get("approx_interaction_radius_infinite") else f"{radius:.3g}" if radius is not None else "n/a"
            lines.append(
                f"- Field `{field.get('name')}`: D={field.get('diffusion')}, decay={field.get('decay')}, "
                f"half-life steps={field.get('half_life_steps')}, approx radius={radius_text}, "
                f"producers={field.get('producers')}, releasers={field.get('releasers')}, observers={field.get('observers')}"
            )
    else:
        lines.append("- No world fields configured.")

    lines.extend(["", "## Reward Assessment And Reward-Hack Attempt"])
    for reward in rewards:
        lines.append(
            f"- `{reward.get('name')}`: scope={reward.get('scope')}, weight={reward.get('weight')}, types={reward.get('types')}"
        )
    lines.append("")
    lines.append("Reward-hack prompts to answer in the final review:")
    for prompt in report.get("reward_hack_prompts") or []:
        lines.append(f"- {prompt}")

    lines.extend(["", "## Training And Policy Assessment"])
    for entry in report.get("minibatches") or []:
        lines.append(
            f"- `{entry.get('type')}` PPO batch={entry.get('batch_size')}, "
            f"configured minibatch={entry.get('configured_minibatch_size')}, "
            f"num minibatches={entry.get('num_minibatches')}, actual minibatch={entry.get('actual_minibatch_size')}"
        )

    lines.extend(["", "## Notebook Ledger Status"])
    lines.append(f"- `{json.dumps(report.get('ledger'), default=str)}`")

    lines.extend(["", "## Required Changes Before Launch"])
    if blockers or critical:
        for issue in blockers + critical:
            lines.append(_format_issue(issue))
    else:
        lines.append("- None from deterministic checks; still complete the biological reward-hack analysis.")

    lines.extend(["", "## Warnings To Record"])
    if warnings:
        for issue in warnings:
            lines.append(_format_issue(issue))
    else:
        lines.append("- None.")

    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides such as experiment=<name>.")
    parser.add_argument("--config-id", required=True, help="Stable ID for this config or variant.")
    parser.add_argument("--task-spec", help="Inline task specification.")
    parser.add_argument("--task-spec-file", help="Path to a task specification file.")
    parser.add_argument(
        "--runner-command-file",
        help="Text command file or launch_request.json containing BioMARL runner commands.",
    )
    parser.add_argument(
        "--variant-record",
        help="Immutable <TASK_ROOT>/variants/<variant-id>/variant.json to review directly.",
    )
    parser.add_argument("--command-index", type=int, default=0, help="Runner command index to parse from command file.")
    parser.add_argument("--experiment-notebook", help="Optional notebook path for ledger fingerprint check.")
    parser.add_argument("--config-dir", help="Hydra config directory. Defaults to <repo>/configs.")
    parser.add_argument("--json-output", help="Write JSON report to this path.")
    parser.add_argument("--markdown-output", help="Write Markdown report to this path.")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="Stdout format.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    task_spec = _read_task_spec(args)
    overrides = resolve_overrides(args)
    if args.variant_record and args.runner_command_file:
        raise ValueError("Provide either --variant-record or --runner-command-file, not both.")
    resolved_config = None
    base_dir = None
    if args.variant_record:
        if overrides:
            raise ValueError("Do not combine --variant-record with Hydra overrides.")
        variant_path = Path(args.variant_record).expanduser().resolve()
        resolved_config, base_dir = resolved_config_from_variant_record(variant_path)
    notebook_path = Path(args.experiment_notebook).expanduser().resolve() if args.experiment_notebook else None
    config_dir = Path(args.config_dir).expanduser().resolve() if args.config_dir else None

    report = build_report(
        config_id=args.config_id,
        task_spec=task_spec,
        overrides=overrides,
        experiment_notebook=notebook_path,
        config_dir=config_dir,
        resolved_config=resolved_config,
        base_dir=base_dir,
    )
    markdown = render_markdown(report)
    json_text = json.dumps(report, indent=2, sort_keys=True, default=str) + "\n"

    if args.json_output:
        Path(args.json_output).expanduser().resolve().write_text(json_text, encoding="utf-8")
    if args.markdown_output:
        Path(args.markdown_output).expanduser().resolve().write_text(markdown, encoding="utf-8")

    if args.format == "json":
        print(json_text, end="")
    else:
        print(markdown, end="")


if __name__ == "__main__":
    main()
