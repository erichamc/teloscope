# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Resolved task and runtime-interface context assembly."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

import numpy as np
from omegaconf import DictConfig, OmegaConf
import yaml

from biomarl.agents.policies.packer import RATE_ORDER
from biomarl.config.experiments import (
    LoadedExperiment,
    load_experiment,
    loaded_experiment_from_config,
)
from biomarl.config.schemas import ExperimentCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.terms.common import term_scope

from .artifacts import (
    ProposalRun,
    VariantBinding,
    atomic_write_bytes,
    atomic_write_json,
    digest_path,
    digest_value,
    json_ready,
)


CONTEXT_SCHEMA_VERSION = 3


def _source_root_for_imported_biomarl() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolved_mapping(node: Any) -> dict[str, Any]:
    if isinstance(node, DictConfig):
        value = OmegaConf.to_container(node, resolve=True, enum_to_str=True)
    else:
        value = node
    if not isinstance(value, Mapping):
        raise ValueError("Expected a resolved mapping")
    return dict(value)


def _load_runtime(binding: VariantBinding) -> tuple[dict[str, Any], LoadedExperiment, BioMAREnv]:
    imported_root = _source_root_for_imported_biomarl()
    if imported_root != binding.framework_root:
        raise ValueError(
            "Task context must be constructed by the bound BioMARL source tree; "
            f"imported {imported_root}, bound {binding.framework_root}"
        )
    cfg = OmegaConf.load(binding.resolved_runner)
    if not isinstance(cfg, DictConfig):
        raise ValueError("resolved_runner.yaml must contain a mapping")
    raw = yaml.safe_load(binding.resolved_runner.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("resolved_runner.yaml must contain a YAML mapping")

    experiment_file = cfg.get("experiment_file")
    if experiment_file:
        experiment_path = Path(str(experiment_file)).expanduser()
        if not experiment_path.is_absolute():
            experiment_path = binding.task_root / experiment_path
        loaded = load_experiment(
            experiment_path,
            task_name=str(cfg.get("experiment_choice") or experiment_path.stem),
            asset_root=binding.task_root,
        )
    else:
        if "experiment" not in cfg:
            raise ValueError("resolved runner has neither experiment nor experiment_file")
        experiment_mapping = _resolved_mapping(cfg.experiment)
        experiment = ExperimentCfg(**experiment_mapping)
        loaded = loaded_experiment_from_config(
            experiment,
            source_uri=binding.resolved_runner.as_uri(),
            base_dir=binding.task_root,
            task_name=str(cfg.get("experiment_choice") or binding.variant_id),
        )

    policy_params: Mapping[str, Any] = {}
    if "policy" in cfg and cfg.policy is not None and "params" in cfg.policy:
        policy_params = _resolved_mapping(cfg.policy.params)
    env = BioMAREnv(
        loaded.config,
        policy_params=dict(policy_params),
        reward_registry=loaded.reward_registry,
    )
    return dict(raw), loaded, env


def _array_values(value: Any) -> list[Any]:
    return json_ready(np.asarray(value))


def _head_channels(type_cfg: Any, type_static: Any, name: str) -> list[str]:
    attributes = {
        "surf_prod": "surface_prod_channels",
        "surf_decay": "surface_decay_channels",
        "sec_prod": "secreted_prod_channels",
        "sec_decay": "secreted_decay_channels",
        "sec_release": "secreted_release_channels",
        "rec_prod": "receptor_prod_channels",
        "rec_decay": "receptor_decay_channels",
        "field_endocytosis": "field_endocytosis_channels",
    }
    if name in attributes:
        return [str(item) for item in getattr(type_cfg.actions, attributes[name])]
    if name == "tf_dt":
        return [f"tf[{index}]" for index in range(type_static.tf_dim)]
    if name == "tf_sigma":
        return ["tf_noise_scale"]
    if name == "p_birth":
        return ["birth_probability"]
    if name == "p_die":
        return ["death_probability"]
    if name == "p_differentiate":
        return [str(item) for item in type_static.differentiate_child_types]
    if name == "vel":
        return [f"velocity[{index}]" for index in range(type_static.D)]
    return [f"{name}[{index}]" for index in range(int(type_static.action_dims[name]))]


def _static_head(type_static: Any, name: str) -> dict[str, Any] | None:
    mapping = {
        "surf_prod": ("static_surf_prod", "static_surf_prod_mask", "surf_prod_idx"),
        "surf_decay": ("static_surf_decay", "static_surf_decay_mask", "surf_decay_idx"),
        "sec_prod": ("static_sec_prod", "static_sec_prod_mask", "sec_prod_idx"),
        "sec_decay": ("static_sec_decay", "static_sec_decay_mask", "sec_decay_idx"),
        "sec_release": ("static_sec_release", "static_sec_release_mask", "sec_release_idx"),
        "rec_prod": ("static_rec_prod", "static_rec_prod_mask", "rec_prod_idx"),
        "rec_decay": ("static_rec_decay", "static_rec_decay_mask", "rec_decay_idx"),
        "field_endocytosis": (
            "static_field_endocytosis",
            "static_field_endocytosis_mask",
            None,
        ),
    }
    if name == "p_differentiate":
        return {
            "mask": [bool(type_static.static_differentiate_mask)]
            * int(type_static.action_dims.get(name, 0)),
            "values": _array_values(type_static.static_differentiate),
        }
    if name not in mapping:
        return None
    values_name, mask_name, index_name = mapping[name]
    values = np.asarray(getattr(type_static, values_name))
    mask = np.asarray(getattr(type_static, mask_name), dtype=bool)
    if index_name is not None:
        indices = np.asarray(getattr(type_static, index_name), dtype=int)
        values = values[indices]
        mask = mask[indices]
    return {"mask": json_ready(mask), "values": json_ready(values)}


def _head_bounds(type_static: Any, name: str) -> dict[str, float | None]:
    if name in {"surf_prod", "sec_prod", "rec_prod"}:
        return {"minimum": 0.0, "maximum": float(type_static.production_cap)}
    if name in {"surf_decay", "sec_decay", "rec_decay"}:
        return {"minimum": 0.0, "maximum": float(type_static.decay_cap)}
    if name == "sec_release":
        return {"minimum": 0.0, "maximum": float(type_static.secreted_release_cap)}
    if name == "field_endocytosis":
        return {"minimum": 0.0, "maximum": float(type_static.endocytosis_cap)}
    if name == "tf_dt":
        alpha = float(type_static.tf_update_alpha)
        return {"minimum": -alpha, "maximum": alpha}
    if name == "tf_sigma":
        return {"minimum": 0.0, "maximum": float(type_static.tf_update_alpha)}
    if name in {"p_birth", "p_die", "p_differentiate"}:
        return {"minimum": 0.0, "maximum": 1.0}
    if name == "vel":
        cap = float(type_static.velocity_cap)
        return {"minimum": -cap, "maximum": cap}
    return {"minimum": None, "maximum": None}


def build_runtime_policy_interface(env: BioMAREnv) -> dict[str, Any]:
    type_records: dict[str, Any] = {}
    controlled_types: list[str] = []
    canonical_order = [*RATE_ORDER, "p_birth", "p_differentiate", "p_die", "vel"]
    for type_name in env.types:
        type_static = env.type_static[type_name]
        type_cfg = env.cfg.types[type_name]
        policy_controlled = bool(
            type_static.trainable or type_static.policy_driven_when_untrainable
        )
        if policy_controlled:
            controlled_types.append(type_name)
        heads = []
        offset = 0
        for name in canonical_order:
            width = int(type_static.action_dims.get(name, 0))
            if width <= 0:
                continue
            static = _static_head(type_static, name)
            heads.append(
                {
                    "name": name,
                    "width": width,
                    "policy_output_shape": [width],
                    "slice": [offset, offset + width],
                    "features": _head_channels(type_cfg, type_static, name),
                    "bounds": _head_bounds(type_static, name),
                    "static_override": static,
                    "neutral_values": (
                        [
                            1.0 if index == int(type_static.differentiate_self_local_idx) else 0.0
                            for index in range(width)
                        ]
                        if name == "p_differentiate"
                        else [0.0] * width
                    ),
                    "runtime_semantics": (
                        "probability sampled by evaluator-owned JAX key"
                        if name in {"p_birth", "p_die"}
                        else "nonnegative target weights normalized by trusted adapter"
                        if name == "p_differentiate"
                        else "continuous value clipped/applied by BioMARL"
                    ),
                }
            )
            offset += width
        if offset != int(sum(type_static.action_dims.values())):
            raise ValueError(f"Canonical action layout mismatch for type {type_name}")
        type_records[type_name] = {
            "policy_controlled": policy_controlled,
            "trainable": bool(type_static.trainable),
            "policy_driven_when_untrainable": bool(
                type_static.policy_driven_when_untrainable
            ),
            "max_agents": int(type_static.N),
            "observation": {
                "shape": [int(type_static.obs_dim)],
                "runtime_batched_shape": ["cells", int(type_static.obs_dim)],
                "features": [
                    {"name": str(name), "index": index}
                    for index, name in enumerate(type_static.obs_spec)
                ],
                "sensing_noise_scale": _array_values(type_static.sensing_noise_scale),
            },
            "tf": {
                "shape": [int(type_static.tf_dim)],
                "runtime_batched_shape": ["cells", int(type_static.tf_dim)],
                "features": [f"tf[{index}]" for index in range(type_static.tf_dim)],
                "range": [0.0, 1.0],
                "update_alpha": float(type_static.tf_update_alpha),
            },
            "actions": {
                "packed_width": offset,
                "heads": heads,
                "canonical_order": [item["name"] for item in heads],
                "random_move_scale": float(type_static.random_move_scale),
            },
        }
    return {
        "schema_version": 2,
        "policy_function": "policy_<sanitized_cell_type>(obs, tf) -> dict[str, array]",
        "dynamic_inputs": ["obs", "tf"],
        "per_cell_independence": {
            "required": True,
            "generated_function_inputs": "one observation vector and one TF vector",
            "generated_function_outputs": "one vector per named action head",
            "runtime_vectorization": "trusted jax.vmap across cell slots and environments",
            "cross_cell_dynamic_access": False,
        },
        "framework_owned_internal_state": {
            "tf_next": (
                "current TF is preserved unless configured tf_dt/tf_sigma action heads "
                "cause the environment to update it"
            ),
            "receptor_activation": (
                "set to a zero-valued neutral internal record; it is not a symbolic "
                "policy input or action head"
            ),
        },
        "controlled_types": controlled_types,
        "types": type_records,
    }


def _manifest_entry(root: Path, path: Path, *, purpose: str, logical_prefix: str) -> dict[str, Any]:
    resolved = path.resolve()
    if root != resolved and root not in resolved.parents:
        raise ValueError(f"Source manifest path escapes root: {resolved}")
    relative = resolved.relative_to(root).as_posix()
    return {
        "source_id": f"{logical_prefix}:{relative}",
        "access_path": f"{logical_prefix}/{relative}",
        "digest": digest_path(resolved),
        "bytes": resolved.stat().st_size,
        "purpose": purpose,
    }


def _canonical_task_callable_source(
    binding: VariantBinding,
    callable_value: Any,
    inspected_source: Path,
) -> Path | None:
    """Prefer stable task-package source over an installed overlay copy."""

    module_name = str(getattr(callable_value, "__module__", "")).strip()
    if module_name:
        module_relative = Path(*module_name.split(".")).with_suffix(".py")
        for candidate in (
            binding.task_root / "src" / module_relative,
            binding.task_root / module_relative,
        ):
            if candidate.is_file():
                return candidate.resolve()
    if (
        inspected_source == binding.task_root
        or binding.task_root in inspected_source.parents
    ):
        return inspected_source
    return None


def build_source_manifest(
    binding: VariantBinding,
    loaded: LoadedExperiment,
) -> dict[str, Any]:
    framework = binding.framework_root
    seeds: dict[Path, str] = {
        framework / "biomarl/envs/adapter/marl_env.py": "environment construction, reset, observation, and step",
        framework / "biomarl/envs/adapter/execution_plan.py": "configured step execution plan",
        framework / "biomarl/agents/policies/packer.py": "canonical action packing",
        framework / "biomarl/agents/policies/rollout.py": "shared batched rollout path",
        framework / "biomarl/rewards/compose.py": "reward stream composition",
        framework / "biomarl/rewards/episode.py": "post-rollout episode reward hooks",
        framework / "biomarl/rewards/registry.py": "configured reward provider registry",
    }
    task_seeds: dict[Path, str] = {}
    mechanics = framework / "docs/specs/marl_env_mechanics_manifest.md"
    if mechanics.is_file():
        seeds[mechanics] = "environment mechanics specification"
    for term_name, term in sorted(loaded.config.rewards.terms.items()):
        definition = loaded.reward_registry.resolve(term_name, term)
        for callable_value, purpose in (
            (definition.individual_handler, f"reward term {term_name}"),
            (definition.global_handler, f"global reward term {term_name}"),
            (definition.episode_builder, f"episode reward term {term_name}"),
        ):
            if callable_value is None:
                continue
            source = inspect.getsourcefile(callable_value)
            if source:
                source_path = Path(source).resolve()
                if framework == source_path or framework in source_path.parents:
                    seeds[source_path] = purpose
                else:
                    canonical_task_source = _canonical_task_callable_source(
                        binding, callable_value, source_path
                    )
                    if canonical_task_source is not None:
                        task_seeds[canonical_task_source] = purpose
    entries = [
        _manifest_entry(framework, path, purpose=purpose, logical_prefix="framework")
        for path, purpose in sorted(seeds.items(), key=lambda item: str(item[0]))
        if path.is_file()
    ]
    task_entries = []
    for path, purpose in (
        (binding.task_root / "task.yaml", "task specification"),
        (binding.variant_manifest, "immutable variant provenance"),
        (binding.resolved_runner, "resolved execution configuration"),
    ):
        if path.is_file():
            task_entries.append(
                _manifest_entry(
                    binding.task_root,
                    path,
                    purpose=purpose,
                    logical_prefix="task",
                )
            )
    for path, purpose in sorted(task_seeds.items(), key=lambda item: str(item[0])):
        if path.is_file():
            task_entries.append(
                _manifest_entry(
                    binding.task_root,
                    path,
                    purpose=purpose,
                    logical_prefix="task",
                )
            )
    return {
        "schema_version": 2,
        "framework_digest": binding.framework_digest,
        "task_digest": binding.task_digest,
        "entries": [*entries, *task_entries],
    }


def _persist_proposal_source_bundle(
    context: "TaskContext",
    proposal_run: ProposalRun,
) -> Path:
    """Create the small, instruction-free source tree exposed to Codex."""

    destination = proposal_run.context_root / "proposal_source_bundle"
    inventory_path = destination / ".snapshot.json"
    source_manifest_digest = digest_value(context.source_manifest)
    if inventory_path.is_file():
        existing = json.loads(inventory_path.read_text(encoding="utf-8"))
        if existing.get("source_manifest_digest") != source_manifest_digest:
            raise ValueError("proposal source bundle does not match the task source manifest")
        return destination
    if destination.exists():
        raise ValueError(f"incomplete proposal source bundle already exists: {destination}")

    roots = {
        "framework": context.binding.framework_root,
        "task": context.binding.task_root,
    }
    staging = Path(
        tempfile.mkdtemp(
            prefix=".proposal-source-bundle-",
            dir=proposal_run.context_root,
        )
    )
    try:
        inventory = []
        for entry in context.source_manifest.get("entries", ()):
            if not isinstance(entry, Mapping):
                raise ValueError("source manifest entries must be mappings")
            source_id = str(entry.get("source_id", ""))
            access_path = Path(str(entry.get("access_path", "")))
            if not source_id or access_path.is_absolute() or ".." in access_path.parts:
                raise ValueError(f"invalid source manifest entry: {entry}")
            prefix, separator, relative_text = source_id.partition(":")
            if not separator or prefix not in roots:
                raise ValueError(f"invalid source ID: {source_id}")
            relative = Path(relative_text)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"source ID escapes its root: {source_id}")
            if access_path != Path(prefix) / relative:
                raise ValueError(f"source access path does not match source ID: {source_id}")
            source = roots[prefix] / relative
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"proposal source is missing or a symlink: {source_id}")
            if digest_path(source) != str(entry.get("digest")):
                raise ValueError(f"proposal source digest mismatch: {source_id}")
            target = staging / access_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            inventory.append(
                {
                    "source_id": source_id,
                    "access_path": access_path.as_posix(),
                    "digest": digest_path(target),
                    "bytes": target.stat().st_size,
                }
            )
        atomic_write_json(
            staging / ".snapshot.json",
            {
                "schema_version": 1,
                "source_manifest_digest": source_manifest_digest,
                "inventory": inventory,
            },
        )
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def _reward_context(loaded: LoadedExperiment) -> dict[str, Any]:
    terms = {}
    for name, term in sorted(loaded.config.rewards.terms.items()):
        definition = loaded.reward_registry.resolve(name, term)
        terms[name] = {
            "scope": term_scope(term),
            "configuration": json_ready(term),
            "provider": getattr(definition, "provider", None),
            "has_episode_hook": definition.episode_builder is not None,
        }
    return {
        "burn_in_steps": int(loaded.config.rewards.burn_in_steps),
        "terms": terms,
        "providers": json_ready(loaded.provider_provenance),
    }


@dataclass(frozen=True)
class TaskContext:
    binding: VariantBinding
    resolved_config: Mapping[str, Any]
    runtime_policy_interface: Mapping[str, Any]
    reward_context: Mapping[str, Any]
    source_manifest: Mapping[str, Any]
    context_digest: str
    loaded_experiment: LoadedExperiment
    environment: BioMAREnv

    def prompt_payload(self) -> dict[str, Any]:
        return {
            "schema_version": CONTEXT_SCHEMA_VERSION,
            "binding": {
                "variant_id": self.binding.variant_id,
                "variant_digest": self.binding.variant_digest,
                "resolved_runner_digest": self.binding.resolved_runner_digest,
                "framework_digest": self.binding.framework_digest,
                "environment_id": self.binding.environment_id,
                "framework_revision": self.binding.framework_revision,
            },
            "resolved_config": json_ready(self.resolved_config),
            "runtime_policy_interface": json_ready(self.runtime_policy_interface),
            "reward_context": json_ready(self.reward_context),
            "source_manifest": json_ready(self.source_manifest),
        }


def build_task_context(
    binding: VariantBinding,
    *,
    proposal_run: ProposalRun | None = None,
) -> TaskContext:
    resolved, loaded, env = _load_runtime(binding)
    interface = build_runtime_policy_interface(env)
    rewards = _reward_context(loaded)
    sources = build_source_manifest(binding, loaded)
    payload = {
        "schema_version": CONTEXT_SCHEMA_VERSION,
        "binding": {
            "variant_id": binding.variant_id,
            "variant_digest": binding.variant_digest,
            "resolved_runner_digest": binding.resolved_runner_digest,
            "framework_digest": binding.framework_digest,
            "environment_id": binding.environment_id,
            "framework_revision": binding.framework_revision,
        },
        "resolved_config": resolved,
        "runtime_policy_interface": interface,
        "reward_context": rewards,
        "source_manifest": sources,
    }
    context = TaskContext(
        binding=binding,
        resolved_config=resolved,
        runtime_policy_interface=interface,
        reward_context=rewards,
        source_manifest=sources,
        context_digest=digest_value(payload),
        loaded_experiment=loaded,
        environment=env,
    )
    if proposal_run is not None:
        persist_task_context(context, proposal_run)
    return context


def persist_task_context(context: TaskContext, proposal_run: ProposalRun) -> None:
    if proposal_run.binding.variant_digest != context.binding.variant_digest:
        raise ValueError("proposal run and task context refer to different variants")
    root = proposal_run.context_root
    atomic_write_bytes(
        root / "resolved_task.yaml", context.binding.resolved_runner.read_bytes()
    )
    atomic_write_json(root / "runtime_policy_interface.json", context.runtime_policy_interface)
    atomic_write_json(root / "reward_context.json", context.reward_context)
    atomic_write_json(root / "source_manifest.json", context.source_manifest)
    atomic_write_json(
        root / "context.json",
        {**context.prompt_payload(), "context_digest": context.context_digest},
    )
    _persist_proposal_source_bundle(context, proposal_run)


__all__ = [
    "CONTEXT_SCHEMA_VERSION",
    "TaskContext",
    "build_runtime_policy_interface",
    "build_source_manifest",
    "build_task_context",
    "persist_task_context",
]
