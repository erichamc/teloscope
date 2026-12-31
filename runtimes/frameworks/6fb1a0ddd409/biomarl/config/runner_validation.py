# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Lightweight validation for Hydra runner configs.

This module exists so config validation can avoid importing the full
`scripts.runner` training entrypoint and its heavyweight runtime dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from hydra import compose, initialize_config_dir, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from biomarl.config.schemas import ExperimentCfg
from biomarl.config.experiments import LoadedExperiment, load_experiment
from biomarl.agents.policies.constructor import (
    BIOPOLICY_ALLOWED_PARAMS,
    BIOPOLICY_KINDS,
    BIOPOLICY_SEQUENCE_KEYS,
    DEFAULT_POLICY_KIND,
    GENERIC_ALLOWED_PARAMS,
    GENERIC_POLICY_KINDS,
    GENERIC_SEQUENCE_KEYS,
    prepare_policy_params,
)
from biomarl.agents.policies.biopolicy import (
    resolve_generic_compute_dtype,
    resolve_generic_dot_precision,
)
from biomarl.train.mappo import (
    MAPPOConfig,
    _resolve_policy_precision,
    validate_mappo_config,
)
from biomarl.train.grpo import GRPOConfig, validate_grpo_config
from biomarl.rewards.registry import builtin_reward_registry
from biomarl.utils.validate import validate_experiment
from biomarl.utils.training_resume import validate_resume_options


SEED_EXECUTION_MODES = {"auto", "vmapped", "array"}


@dataclass
class RunSection:
    name: Optional[str] = None
    instance_id: Optional[str] = None
    description: str = ""
    steps: int = 256
    seed: Optional[int] = None
    artifact_root: str = "runs/artifacts"
    artifact_prefix: str = "mappo"
    save_train_state: bool = True
    save_params: bool = True
    checkpoint_interval: Optional[int] = None
    keep_all_checkpoints: bool = False
    resume: Optional[str] = None
    resume_allow_code_change: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    seeds: Optional[List[int]] = None
    seed_execution: str = "auto"

    def __post_init__(self) -> None:
        validate_resume_options(self.resume, self.resume_allow_code_change, self.seeds)
        if self.seeds is not None:
            self.seeds = [int(seed) for seed in self.seeds]
        if self.seed_execution is None:
            self.seed_execution = "auto"
        if isinstance(self.seed_execution, str):
            self.seed_execution = self.seed_execution.lower()
        if self.seed_execution not in SEED_EXECUTION_MODES:
            raise ValueError(
                f"Unsupported seed_execution='{self.seed_execution}'. "
                f"Expected one of {sorted(SEED_EXECUTION_MODES)}."
            )
        if self.checkpoint_interval is not None:
            self.checkpoint_interval = int(self.checkpoint_interval)
            if self.checkpoint_interval <= 0:
                self.checkpoint_interval = None


@dataclass
class TensorBoardSection:
    enabled: bool = False
    subdir: Optional[str] = None


@dataclass
class WandbSection:
    enabled: bool = True
    project: Optional[str] = None
    entity: Optional[str] = None
    run_name: Optional[str] = None
    notes: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    mode: Optional[str] = None
    sync_tensorboard: bool = False


@dataclass
class LoggingSection:
    tensorboard: TensorBoardSection = field(default_factory=TensorBoardSection)
    wandb: WandbSection = field(default_factory=WandbSection)
    log_dir: Optional[str] = None
    flush_interval: int = 10

    def __post_init__(self) -> None:
        if isinstance(self.tensorboard, dict):
            self.tensorboard = TensorBoardSection(**self.tensorboard)
        if isinstance(self.wandb, dict):
            self.wandb = WandbSection(**self.wandb)


@dataclass
class SlurmSection:
    account: Optional[str] = None
    partition: Optional[str] = None
    qos: Optional[str] = None
    constraint: Optional[str] = None
    time: Optional[str] = None
    nodes: int = 1
    tasks_per_node: int = 1
    gpus_per_node: int = 0
    cpus_per_task: int = 8
    array_parallelism: Optional[int] = None
    comment: Optional[str] = None
    additional_parameters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VastOutputSection:
    mode: str = "wandb+rsync"
    local_wandb_dir: str = "wandb"
    remote_wandb_dir: str = "/workspace/biomarl/wandb"


@dataclass
class VastSection:
    gpu_type: str = "nvidia_l40s"
    min_gpu_mem_gb: int = 24
    min_cpu_cores: int = 8
    min_ram_gb: int = 32
    max_price_per_hour: float = 2.5
    max_total_cost: float = 50.0
    max_instance_count: int = 16
    jobs_per_instance: int = 1
    region: str = "US"
    disk_gb: int = 200
    image: str = "ghcr.io/erichamc/biomarl:main"
    startup_timeout_min: int = 10
    job_timeout_min: int = 60
    idle_terminate_min: int = 10
    output: VastOutputSection = field(default_factory=VastOutputSection)
    output_encryption: Dict[str, Any] = field(default_factory=dict)
    sensitive_env_keys: List[str] = field(default_factory=list)
    ssh_known_hosts_file: str = ".ssh/known_hosts_vast"
    ssh_strict_host_key_checking: str = "accept-new"
    ssh_forward_agent: bool = False
    lockdown: bool = True
    lockdown_extra_inbound_ports: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.output, dict):
            self.output = VastOutputSection(**self.output)


@dataclass
class ComputeSection:
    device: str = "cpu"
    num_envs: Optional[int] = None
    slurm: Optional[SlurmSection] = None
    vast: Optional[VastSection] = None

    def __post_init__(self) -> None:
        if isinstance(self.slurm, dict):
            self.slurm = SlurmSection(**self.slurm)
        if isinstance(self.vast, dict):
            self.vast = VastSection(**self.vast)


@dataclass
class PolicySection:
    kind: str = DEFAULT_POLICY_KIND
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunnerValidationResult:
    cfg: DictConfig
    run: RunSection
    logging: LoggingSection
    compute: ComputeSection
    policy: PolicySection
    training: Union[MAPPOConfig, GRPOConfig]
    trainer_kind: str
    experiment: ExperimentCfg
    loaded_experiment: Optional[LoadedExperiment] = None


_BOOL_OVERRIDE_FIELDS = {"use_value_normalization"}
def _to_plain_dict(node: Any, *, resolve: bool = True) -> Dict[str, Any]:
    if node is None:
        return {}
    return dict(OmegaConf.to_container(node, resolve=resolve))  # type: ignore[arg-type]


def _convert_run_section(cfg: DictConfig) -> RunSection:
    return RunSection(**_to_plain_dict(cfg))  # type: ignore[arg-type]


def _convert_logging_section(cfg: DictConfig) -> LoggingSection:
    return LoggingSection(**_to_plain_dict(cfg, resolve=False))  # type: ignore[arg-type]


def _convert_compute_section(cfg: DictConfig) -> ComputeSection:
    raw = _to_plain_dict(cfg, resolve=False)
    profiles = raw.pop("profiles", {}) or {}
    profile_key = raw.pop("profile", None)
    selected = profiles.get(profile_key, {}) if isinstance(profiles, dict) else {}

    def _resolve_selected(value: Any, key: str) -> Any:
        if isinstance(value, str) and value.startswith("${selected_profile."):
            return selected.get(key)
        return value

    device = _resolve_selected(raw.get("device"), "device")
    num_envs = _resolve_selected(raw.get("num_envs"), "num_envs")
    slurm_value = raw.get("slurm")
    if isinstance(slurm_value, str):
        if slurm_value.startswith("${selected_profile."):
            slurm_value = selected.get("slurm")
        else:
            slurm_value = selected.get("slurm")

    resolved_device = device if device is not None else selected.get("device")
    resolved_num_envs = num_envs if num_envs is not None else selected.get("num_envs")
    resolved_slurm = slurm_value if slurm_value is not None else selected.get("slurm")
    if resolved_device is not None:
        raw["device"] = resolved_device
    else:
        raw.pop("device", None)
    if resolved_num_envs is not None:
        raw["num_envs"] = resolved_num_envs
    else:
        raw.pop("num_envs", None)
    if resolved_slurm is not None:
        raw["slurm"] = resolved_slurm
    else:
        raw.pop("slurm", None)
    raw.pop("selected_profile", None)
    raw.pop("hydra", None)
    return ComputeSection(**raw)  # type: ignore[arg-type]


def _convert_policy_section(cfg: DictConfig) -> PolicySection:
    return PolicySection(**_to_plain_dict(cfg))  # type: ignore[arg-type]


def _coerce_bool_override(field: str, value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        truthy = {"1", "true", "t", "yes", "y", "on"}
        falsy = {"0", "false", "f", "no", "n", "off"}
        if lowered in truthy:
            return True
        if lowered in falsy:
            return False
    raise ValueError(f"Expected a boolean value for '{field}', got {value!r}.")


def _apply_training_overrides(base: Any, overrides: Dict[str, Any]) -> Any:
    config_name = type(base).__name__
    for key, value in overrides.items():
        if value is None:
            continue
        if not hasattr(base, key):
            raise ValueError(f"Unknown {config_name} field override: {key}")
        if key in _BOOL_OVERRIDE_FIELDS:
            coerced = _coerce_bool_override(key, value)
            if coerced is None:
                continue
            value = coerced
        setattr(base, key, value)
    return base


def _build_training_config(overrides: Dict[str, Any]) -> Union[MAPPOConfig, GRPOConfig]:
    algorithm = str(overrides.get("algorithm", "mappo") or "mappo").strip().lower()
    if algorithm == "mappo":
        return _apply_training_overrides(MAPPOConfig(), overrides)
    if algorithm == "grpo":
        return _apply_training_overrides(GRPOConfig(), overrides)
    raise ValueError(
        f"Unsupported training.algorithm={algorithm!r}; expected 'mappo' or 'grpo'."
    )


def _type_uses_policy_mutation(type_cfg: Any) -> bool:
    perturbations = getattr(type_cfg, "perturbations", None)
    mutations = getattr(perturbations, "mutations", None) if perturbations is not None else None
    return getattr(mutations, "policy_mutation", None) is not None


def _type_uses_tf_updates(type_cfg: Any) -> bool:
    biochem = getattr(type_cfg, "biochem", None)
    if biochem is None:
        return False
    return float(getattr(biochem, "tf_update_alpha", 0.0) or 0.0) > 0.0


def _validate_policy_section(policy_cfg: PolicySection, experiment_cfg: ExperimentCfg) -> None:
    kind = (policy_cfg.kind or DEFAULT_POLICY_KIND).lower()
    params = dict(policy_cfg.params or {})
    tf_update_types = sorted(
        type_name for type_name, type_cfg in experiment_cfg.types.items() if _type_uses_tf_updates(type_cfg)
    )

    if kind in BIOPOLICY_KINDS:
        prepare_policy_params(
            params,
            allowed=BIOPOLICY_ALLOWED_PARAMS,
            sequence_keys=BIOPOLICY_SEQUENCE_KEYS,
            policy_kind="BioPolicy",
        )
        for name, cell in experiment_cfg.types.items():
            if (
                (cell.trainable or cell.init_params_path)
                and cell.actions.velocity
                and not cell.physics.stationary
                and cell.observables.directional_encoding == "so2"
            ):
                raise ValueError(f"Type '{name}' uses SO(2) steering, which requires `policy.kind=generic`.")
        if tf_update_types:
            joined = ", ".join(tf_update_types)
            raise ValueError(
                "Types "
                f"{joined} enable biochem.tf_update_alpha, which requires `policy.kind=generic`."
            )
        mutated_types = sorted(
            type_name for type_name, type_cfg in experiment_cfg.types.items() if _type_uses_policy_mutation(type_cfg)
        )
        if mutated_types:
            joined = ", ".join(mutated_types)
            raise ValueError(
                "Types "
                f"{joined} enable perturbations.mutations.policy_mutation, which requires `policy.kind=generic`."
            )
        return

    if kind in GENERIC_POLICY_KINDS:
        prepared = prepare_policy_params(
            params,
            allowed=GENERIC_ALLOWED_PARAMS,
            sequence_keys=GENERIC_SEQUENCE_KEYS,
            policy_kind="GenericPolicy",
        )
        mutated_types = sorted(
            type_name for type_name, type_cfg in experiment_cfg.types.items() if _type_uses_policy_mutation(type_cfg)
        )
        if mutated_types and len(tuple(prepared.get("policy_hidden", (256, 256)))) == 0:
            joined = ", ".join(mutated_types)
            raise ValueError(
                "Types "
                f"{joined} enable perturbations.mutations.policy_mutation, but GenericPolicy.policy_hidden is empty."
            )
        return

    raise ValueError(
        f"Unsupported policy kind '{policy_cfg.kind}'. Expected 'biopolicy' or 'generic'."
    )


def validate_runner_config(
    cfg: DictConfig,
    *,
    base_dir: Optional[Path] = None,
) -> RunnerValidationResult:
    run_section = _convert_run_section(cfg.run) if "run" in cfg else RunSection()
    logging_section = _convert_logging_section(cfg.logging) if "logging" in cfg else LoggingSection()
    compute_section = _convert_compute_section(cfg.compute) if "compute" in cfg else ComputeSection()
    policy_section = _convert_policy_section(cfg.policy) if "policy" in cfg else PolicySection()
    training_overrides = _to_plain_dict(cfg.training) if "training" in cfg else {}

    experiment_file = cfg.get("experiment_file") if "experiment_file" in cfg else None
    loaded_experiment = None
    if experiment_file:
        experiment_path = Path(str(experiment_file)).expanduser()
        if not experiment_path.is_absolute():
            experiment_path = (base_dir or Path.cwd()) / experiment_path
        loaded_experiment = load_experiment(experiment_path)
        experiment_cfg = loaded_experiment.config
    else:
        experiment_dict = _to_plain_dict(cfg.experiment)
        experiment_cfg = validate_experiment(ExperimentCfg(**experiment_dict))

    training_cfg = _build_training_config(training_overrides)
    if compute_section.num_envs is not None:
        training_cfg.num_envs = int(compute_section.num_envs)
    trainer_kind = str(training_cfg.algorithm).strip().lower()
    if trainer_kind == "mappo":
        _resolve_policy_precision(training_cfg)
        validate_mappo_config(
            training_cfg,
            experiment_cfg,
            policy_kind=policy_section.kind,
        )
    else:
        # Precision is checked by constructing the same GenericPolicy dtype
        # resolver used by the trainer.
        resolve_generic_compute_dtype(training_cfg.policy_compute_dtype or "fp32")
        resolve_generic_dot_precision(training_cfg.policy_dot_precision)
        registry = (
            loaded_experiment.reward_registry
            if loaded_experiment is not None
            else builtin_reward_registry
        )
        validate_grpo_config(
            training_cfg,
            experiment_cfg,
            reward_registry=registry,
        )
    _validate_policy_section(policy_section, experiment_cfg)

    return RunnerValidationResult(
        cfg=cfg,
        run=run_section,
        logging=logging_section,
        compute=compute_section,
        policy=policy_section,
        training=training_cfg,
        trainer_kind=trainer_kind,
        experiment=experiment_cfg,
        loaded_experiment=loaded_experiment,
    )


def compose_and_validate_runner_config(
    overrides: Optional[List[str]] = None,
    *,
    config_dir: Optional[Path] = None,
    config_name: str = "runner",
    job_name: str = "runner_validate",
) -> RunnerValidationResult:
    if config_dir is not None or (Path.cwd() / "configs").exists():
        config_root = (config_dir or Path.cwd() / "configs").resolve()
        context = initialize_config_dir(
            version_base=None,
            config_dir=str(config_root),
            job_name=job_name,
        )
        base_dir = config_root.parent
    else:
        context = initialize_config_module(
            version_base=None,
            config_module="biomarl.conf",
            job_name=job_name,
        )
        base_dir = Path.cwd()
    with context:
        cfg = compose(config_name=config_name, overrides=list(overrides or []))
    return validate_runner_config(cfg, base_dir=base_dir)
