# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Hydra-driven entrypoint for configuring and launching BioMARL training runs."""

from __future__ import annotations

import copy
import json
import hashlib
import importlib.util
import logging
import os
import shutil
import socket
import sys
import time
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from biomarl.utils.cpu_job_tuning import apply_cpu_job_env_defaults_from_argv


_SWEEP_TIMESTAMP: Optional[datetime] = None
_DEFAULT_SWEEP_FORMAT = "%Y%m%d_%H%M%S%3N"


def _get_sweep_timestamp() -> datetime:
    global _SWEEP_TIMESTAMP
    if _SWEEP_TIMESTAMP is None:
        _SWEEP_TIMESTAMP = datetime.now()
    return _SWEEP_TIMESTAMP


def _format_timestamp(ts: datetime, fmt: Optional[str]) -> str:
    if not fmt:
        fmt = "%Y-%m-%d_%H-%M-%S"
    if "%3N" not in fmt:
        return ts.strftime(fmt)
    placeholder = "__BIOMARL_MS__"
    ms = f"{ts.microsecond // 1000:03d}"
    return ts.strftime(fmt.replace("%3N", placeholder)).replace(placeholder, ms)


def _now_resolver(fmt: str = "%Y-%m-%d_%H-%M-%S") -> str:
    return _format_timestamp(_get_sweep_timestamp(), fmt)


def _print_submitter_timestamp() -> None:
    if os.environ.get("SLURM_JOB_ID"):
        return
    sweep_ts = _now_resolver(_DEFAULT_SWEEP_FORMAT)
    effective_sweep_ts = os.environ.setdefault("HYDRA_SWEEP_TS", sweep_ts)
    print(f"HYDRA_SWEEP_TS={effective_sweep_ts}", flush=True)


def _silence_jax_login_cuda_errors() -> None:
    hostname = socket.gethostname().split(".")[0]
    if hostname.startswith("login"):
        logging.getLogger("jax._src.xla_bridge").setLevel(logging.CRITICAL)


_silence_jax_login_cuda_errors()
_print_submitter_timestamp()

# Some JAX / BLAS runtime knobs must be in the environment before JAX imports.
apply_cpu_job_env_defaults_from_argv(sys.argv[1:])

import hydra
from hydra.core.hydra_config import HydraConfig
import jax
import jax.numpy as jnp
import numpy as np
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf, SCMode

OmegaConf.register_new_resolver("now", _now_resolver, replace=True)
from biomarl.agents.policies.constructor import DEFAULT_POLICY_KIND, build_policy_ctor
from biomarl.config.experiments import (
    LoadedExperiment,
    external_config_context,
    load_experiment,
    loaded_experiment_from_config,
)
from biomarl.config.schemas import ExperimentCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.episode import build_episode_reward_fn
from biomarl.rewards.registry import RewardRegistry, builtin_reward_registry
from biomarl.train.mappo import (
    MAPPOConfig,
    _StreamingMetricLogger,
    _TensorBoardLogger,
    _WandbLogger,
    _should_log_direct_wandb_metrics,
    build_runner as build_mappo_runner,
    train as mappo_train,
    train_multi_seed as mappo_train_multi_seed,
)
from biomarl.train.grpo import (
    GRPO_TYPE_METRIC_NAMES,
    GRPOConfig,
    GRPORunnerState,
    build_runner as build_grpo_runner,
    train as grpo_train,
    train_multi_seed as grpo_train_multi_seed,
    validate_grpo_config,
)
TrainingConfig = Union[MAPPOConfig, GRPOConfig]
SEED_EXECUTION_MODES = {"auto", "vmapped", "array"}
from biomarl.utils.io import (
    TrainingArtifact,
    create_training_artifact,
    generate_run_id,
    reserve_training_artifact,
)
from biomarl.utils.training_resume import (
    load_resume_artifact, restore_runner, resume_metadata, resume_step,
    validate_resume_options,
)


# ---------------------------------------------------------------------------
# Dataclasses describing Hydra config sections
# ---------------------------------------------------------------------------


@dataclass
class RunSection:
    """Run-level metadata and persistence settings."""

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
            self.seeds = [int(s) for s in self.seeds]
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


@dataclass
class RunnerContext:
    run: RunSection
    logging: LoggingSection
    compute: ComputeSection
    policy: PolicySection
    training_overrides: Dict[str, Any]
    experiment: ExperimentCfg
    experiment_choice: Optional[str]
    experiment_source: Optional[Path]
    hydra_cfg: DictConfig
    loaded_experiment: Optional[LoadedExperiment] = None
    reward_registry: RewardRegistry = builtin_reward_registry


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _to_plain_dict(node: Any, *, resolve: bool = True) -> Dict[str, Any]:
    if node is None:
        return {}
    return dict(OmegaConf.to_container(node, resolve=resolve))  # type: ignore[arg-type]


def _original_cwd() -> Path:
    """Return Hydra's invocation directory, with a programmatic-call fallback."""
    try:
        return Path(get_original_cwd())
    except ValueError:
        return Path.cwd()


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _build_wandb_config_payload(cfg: DictConfig) -> Dict[str, Any]:
    """Convert the Hydra DictConfig into a JSON-friendly dict for W&B."""
    try:
        container = OmegaConf.to_container(
            cfg,
            resolve=False,
            enum_to_str=True,
            structured_config_mode=SCMode.DICT,
        )
    except Exception as exc:  # pragma: no cover - defensive guard
        warnings.warn(f"Failed to convert Hydra config for W&B logging: {exc}", stacklevel=2)
        return {}
    return _json_ready(container)


def _load_resolved_runner_config(cfg: DictConfig) -> DictConfig:
    """Load an immutable runner config carried through a Submitit task override."""
    value = cfg.get("runner_config_file") if "runner_config_file" in cfg else None
    if not value:
        return cfg
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = _original_cwd() / path
    path = path.resolve()
    loaded = OmegaConf.load(path)
    if not isinstance(loaded, DictConfig):
        raise ValueError(f"Resolved runner config must be a mapping: {path}")
    # The file is the reviewed, fully resolved execution config.  Do not merge
    # it into Hydra's structured default config: that both rejects legitimate
    # task-specific keys and can leak unrelated defaults into the run.
    loaded.runner_config_file = str(path)
    # Resume is an execution control supplied when relaunching an immutable
    # config. Carry it across the file boundary without merging worker defaults.
    if OmegaConf.select(cfg, "run.resume") is not None:
        loaded.run.resume = cfg.run.resume
        loaded.run.resume_allow_code_change = bool(
            OmegaConf.select(cfg, "run.resume_allow_code_change", default=False)
        )
    return loaded


def _convert_run_section(cfg: DictConfig) -> RunSection:
    return RunSection(**_to_plain_dict(cfg))  # type: ignore[arg-type]


def _convert_logging_section(cfg: DictConfig) -> LoggingSection:
    return LoggingSection(**_to_plain_dict(cfg))  # type: ignore[arg-type]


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


def _determine_experiment_source(choice: Optional[str]) -> Optional[Path]:
    if not choice:
        return None
    origin = _original_cwd()
    candidate = origin / "configs" / "experiment" / f"{choice}.yaml"
    if candidate.exists():
        return candidate
    return None


def _determine_packaged_experiment_source(
    cfg: DictConfig,
    choice: Optional[str],
) -> tuple[str, Path] | None:
    """Resolve the selected Hydra choice against its installed package search path."""
    if not choice:
        return None
    config_sources = ()
    if "hydra" in cfg and "runtime" in cfg.hydra:
        config_sources = cfg.hydra.runtime.get("config_sources", ())
    elif HydraConfig.initialized():
        config_sources = HydraConfig.get().runtime.get("config_sources", ())
    for source in config_sources:
        if str(source.get("schema")) != "pkg":
            continue
        package_name = str(source.get("path", "")).strip().replace("/", ".")
        if not package_name:
            continue
        spec = importlib.util.find_spec(package_name)
        if spec is None:
            continue
        if spec.submodule_search_locations:
            package_root = Path(next(iter(spec.submodule_search_locations))).resolve()
        elif spec.origin:
            package_root = Path(spec.origin).resolve().parent
        else:
            continue
        candidate = package_root / "experiment" / f"{choice}.yaml"
        if candidate.is_file():
            return f"pkg://{package_name}/experiment/{choice}.yaml", candidate
    return None


def _build_runner_context(cfg: DictConfig) -> RunnerContext:
    run_section = _convert_run_section(cfg.run) if "run" in cfg else RunSection()
    logging_section = _convert_logging_section(cfg.logging) if "logging" in cfg else LoggingSection()
    compute_section = _convert_compute_section(cfg.compute) if "compute" in cfg else ComputeSection()
    policy_section = _convert_policy_section(cfg.policy) if "policy" in cfg else PolicySection()
    training_overrides = _to_plain_dict(cfg.training) if "training" in cfg else {}

    explicit_choice = cfg.get("experiment_choice") if "experiment_choice" in cfg else None
    experiment_choice = str(explicit_choice) if explicit_choice else None
    if experiment_choice is None and HydraConfig.initialized():
        runtime_choices = HydraConfig.get().runtime.choices
        if "experiment" in runtime_choices:
            experiment_choice = str(runtime_choices.experiment)
    elif experiment_choice is None:
        # Retain support for programmatic callers and tests that provide an
        # already-composed config without entering Hydra's execution context.
        hydra_choices = getattr(cfg, "hydra", None)
        if hydra_choices is not None and "runtime" in hydra_choices:
            runtime = hydra_choices.runtime
            if "choices" in runtime and "experiment" in runtime.choices:
                experiment_choice = str(runtime.choices.experiment)

    experiment_file = cfg.get("experiment_file") if "experiment_file" in cfg else None
    if experiment_file:
        experiment_path = Path(str(experiment_file)).expanduser()
        if not experiment_path.is_absolute():
            experiment_path = _original_cwd() / experiment_path
        loaded_experiment = load_experiment(
            experiment_path,
            task_name=experiment_choice or experiment_path.stem,
        )
        experiment_source = loaded_experiment.source_path
        experiment_cfg = loaded_experiment.config
    else:
        experiment_dict = _to_plain_dict(cfg.experiment)
        experiment_cfg = ExperimentCfg(**experiment_dict)
        experiment_source = _determine_experiment_source(experiment_choice)
        packaged_source = (
            _determine_packaged_experiment_source(cfg, experiment_choice)
            if experiment_source is None
            else None
        )
        source_uri = (
            experiment_source.resolve().as_uri()
            if experiment_source is not None
            else packaged_source[0]
            if packaged_source is not None
            else f"hydra://experiment/{experiment_choice or 'anonymous'}"
        )
        source_base = (
            experiment_source.parent
            if experiment_source is not None
            else packaged_source[1].parent
            if packaged_source is not None
            else _original_cwd()
        )
        loaded_experiment = loaded_experiment_from_config(
            experiment_cfg,
            source_uri=source_uri,
            base_dir=source_base,
            task_name=experiment_choice,
        )
        if packaged_source is not None:
            packaged_path = packaged_source[1]
            loaded_experiment = replace(
                loaded_experiment,
                source_path=packaged_path,
                content_digest=(
                    "sha256:" + hashlib.sha256(packaged_path.read_bytes()).hexdigest()
                ),
            )
            experiment_source = packaged_path
        external_context = external_config_context(
            loaded_experiment.reward_registry,
            experiment_choice=experiment_choice,
        )
        if experiment_source is None and external_context is not None:
            source_uri, source_base = external_context
            loaded_experiment = replace(
                loaded_experiment,
                source_uri=source_uri,
                base_dir=source_base,
            )

    return RunnerContext(
        run=run_section,
        logging=logging_section,
        compute=compute_section,
        policy=policy_section,
        training_overrides=training_overrides,
        experiment=experiment_cfg,
        experiment_choice=experiment_choice,
        experiment_source=experiment_source,
        hydra_cfg=cfg,
        loaded_experiment=loaded_experiment,
        reward_registry=loaded_experiment.reward_registry,
    )


# ---------------------------------------------------------------------------
# MAPPO configuration assembly
# ---------------------------------------------------------------------------


_BOOL_OVERRIDE_FIELDS = {"use_value_normalization"}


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


def _apply_training_overrides(base: TrainingConfig, overrides: Dict[str, Any]) -> TrainingConfig:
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


def _configure_logging(
    mappo_cfg: TrainingConfig,
    logging_cfg: LoggingSection,
    run_cfg: RunSection,
    hydra_cfg: DictConfig,
) -> TrainingConfig:
    # TensorBoard
    if logging_cfg.tensorboard.enabled:
        mappo_cfg.log_to_tensorboard = True
        if logging_cfg.tensorboard.subdir:
            mappo_cfg.log_dir = str(Path(logging_cfg.tensorboard.subdir))
    else:
        mappo_cfg.log_to_tensorboard = False

    # Global log_dir override if provided
    if logging_cfg.log_dir:
        mappo_cfg.log_dir = str(Path(logging_cfg.log_dir))

    # Weights & Biases
    wandb_cfg = logging_cfg.wandb
    if wandb_cfg.enabled:
        mappo_cfg.log_to_wandb = True
        mappo_cfg.wandb_project = wandb_cfg.project
        mappo_cfg.wandb_entity = wandb_cfg.entity
        mappo_cfg.wandb_run_name = wandb_cfg.run_name or run_cfg.name
        mappo_cfg.wandb_notes = wandb_cfg.notes
        mappo_cfg.wandb_tags = tuple(wandb_cfg.tags) if wandb_cfg.tags else None
        mappo_cfg.wandb_mode = wandb_cfg.mode
        mappo_cfg.wandb_sync_tensorboard = wandb_cfg.sync_tensorboard
        mappo_cfg.wandb_config = _build_wandb_config_payload(hydra_cfg)
    else:
        mappo_cfg.log_to_wandb = False
        mappo_cfg.wandb_project = None
        mappo_cfg.wandb_entity = None
        mappo_cfg.wandb_run_name = None
        mappo_cfg.wandb_notes = None
        mappo_cfg.wandb_tags = None
        mappo_cfg.wandb_mode = None
        mappo_cfg.wandb_sync_tensorboard = False
        mappo_cfg.wandb_config = None

    mappo_cfg.log_flush_interval = logging_cfg.flush_interval
    return mappo_cfg


def _configure_compute(mappo_cfg: TrainingConfig, compute_cfg: ComputeSection) -> TrainingConfig:
    if compute_cfg.num_envs is not None:
        mappo_cfg.num_envs = int(compute_cfg.num_envs)
    return mappo_cfg


def type_policy(policy_cfg: PolicySection) -> Callable[[Any, str], Any]:
    """Return a per-type policy constructor that honours the configured policy kind."""
    return build_policy_ctor(policy_cfg)


def build_mappo_config(ctx: RunnerContext) -> MAPPOConfig:
    mappo_cfg = MAPPOConfig()
    mappo_cfg = _apply_training_overrides(mappo_cfg, ctx.training_overrides)

    seeds = ctx.run.seeds or []
    seed_override: Optional[int] = None
    if seeds:
        if len(seeds) == 1:
            seed_override = int(seeds[0])
    elif ctx.run.seed is not None:
        seed_override = int(ctx.run.seed)

    if seed_override is not None:
        mappo_cfg.seed = seed_override
    else:
        mappo_cfg.seed = None

    mappo_cfg = _configure_logging(mappo_cfg, ctx.logging, ctx.run, ctx.hydra_cfg)
    mappo_cfg = _configure_compute(mappo_cfg, ctx.compute)
    mappo_cfg.episode_reward_fn = build_episode_reward_fn(
        ctx.experiment,
        reward_registry=ctx.reward_registry,
    )
    mappo_cfg.policy_ctor = type_policy(ctx.policy)
    source_base = (
        ctx.loaded_experiment.base_dir
        if ctx.loaded_experiment is not None
        else _original_cwd()
    )
    mappo_cfg.init_params_base_dir = str(source_base)
    return mappo_cfg


def build_grpo_config(ctx: RunnerContext) -> GRPOConfig:
    grpo_cfg = GRPOConfig()
    grpo_cfg = _apply_training_overrides(grpo_cfg, ctx.training_overrides)  # type: ignore[assignment]

    seeds = ctx.run.seeds or []
    seed_override: Optional[int] = None
    if seeds and len(seeds) == 1:
        seed_override = int(seeds[0])
    elif not seeds and ctx.run.seed is not None:
        seed_override = int(ctx.run.seed)
    grpo_cfg.seed = seed_override

    grpo_cfg = _configure_logging(grpo_cfg, ctx.logging, ctx.run, ctx.hydra_cfg)  # type: ignore[assignment]
    grpo_cfg = _configure_compute(grpo_cfg, ctx.compute)  # type: ignore[assignment]
    validate_grpo_config(
        grpo_cfg,
        ctx.experiment,
        reward_registry=ctx.reward_registry,
    )
    grpo_cfg.episode_reward_fn = build_episode_reward_fn(
        ctx.experiment,
        reward_registry=ctx.reward_registry,
    )
    grpo_cfg.policy_ctor = type_policy(ctx.policy)
    source_base = (
        ctx.loaded_experiment.base_dir
        if ctx.loaded_experiment is not None
        else _original_cwd()
    )
    grpo_cfg.init_params_base_dir = str(source_base)
    return grpo_cfg


def build_training_config(ctx: RunnerContext) -> TrainingConfig:
    algorithm = str(
        ctx.training_overrides.get("algorithm", "mappo") or "mappo"
    ).strip().lower()
    if algorithm == "mappo":
        return build_mappo_config(ctx)
    if algorithm == "grpo":
        return build_grpo_config(ctx)
    raise ValueError(
        f"Unsupported training.algorithm={algorithm!r}; expected 'mappo' or 'grpo'."
    )


# ---------------------------------------------------------------------------
# Execution helpers
# ---------------------------------------------------------------------------


def _prepare_env(ctx: RunnerContext, seed: Optional[int] = None) -> Tuple[BioMAREnv, ExperimentCfg]:
    exp_cfg = copy.deepcopy(ctx.experiment)
    env = BioMAREnv(
        exp_cfg,
        policy_params=ctx.policy.params,
        reward_registry=ctx.reward_registry,
    )
    return env, exp_cfg


def _resolve_artifact_root(run_cfg: RunSection, wandb_run_dir: Optional[str] = None) -> Path:
    if wandb_run_dir:
        root = Path(wandb_run_dir)
        if not root.is_absolute():
            root = _original_cwd() / root
        target = root / "artifacts"
        target.mkdir(parents=True, exist_ok=True)
        return target

    root = Path(run_cfg.artifact_root)
    if not root.is_absolute():
        root = _original_cwd() / root
    root.mkdir(parents=True, exist_ok=True)
    return root


def _ensure_hydra_configs_copied(wandb_run_dir: Optional[str]) -> Optional[Path]:
    if not wandb_run_dir:
        return None
    hydra_dir = Path.cwd() / ".hydra"
    if not hydra_dir.exists() or not hydra_dir.is_dir():
        return None

    dest = Path(wandb_run_dir)
    if not dest.is_absolute():
        dest = _original_cwd() / dest
    target_dir = dest / "configs" / "hydra"
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        for item in hydra_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, target_dir / item.name)
        return target_dir
    except Exception as exc:  # pragma: no cover - defensive guard
        warnings.warn(
            f"Failed to copy Hydra configs to W&B directory '{wandb_run_dir}': {exc}",
            stacklevel=2,
        )
        return None


def _select_run_id(run_cfg: RunSection, experiment_choice: Optional[str]) -> str:
    if run_cfg.instance_id:
        return run_cfg.instance_id
    prefix = run_cfg.name or run_cfg.artifact_prefix or (experiment_choice or "run")
    return generate_run_id(prefix=prefix)


def _extract_wandb_run_id(wandb_run_dir: Optional[str]) -> Optional[str]:
    if not wandb_run_dir:
        return None
    for part in reversed(Path(wandb_run_dir).parts):
        if part.startswith(("run-", "offline-run-")):
            return part
    return None


def _build_artifact_record(
    *,
    artifact_dir: str,
    run_id: str,
    seed: Optional[int],
    wandb_run_dir: Optional[str] = None,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {
        "artifact_dir": artifact_dir,
        "run_id": run_id,
    }
    if seed is not None:
        record["seed"] = int(seed)
    if wandb_run_dir is not None:
        record["wandb_run_dir"] = wandb_run_dir
        wandb_run_id = _extract_wandb_run_id(wandb_run_dir)
        if wandb_run_id is not None:
            record["wandb_run_id"] = wandb_run_id
    return record


def _attach_single_artifact_summary_fields(
    result: Dict[str, Any],
    artifacts: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    if len(artifacts) != 1:
        return result
    primary = artifacts[0]
    for key in ("seed", "wandb_run_dir", "wandb_run_id"):
        value = primary.get(key)
        if value is not None:
            result[key] = value
    return result


def _collect_extra_metadata(ctx: RunnerContext, artifact_path: Path) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    metadata.update(ctx.run.metadata)

    metadata["run"] = {
        "label": ctx.run.name,
        "description": ctx.run.description,
        "tags": list(ctx.run.tags),
        "steps": ctx.run.steps,
    }
    metadata["run"]["seed_execution"] = ctx.run.seed_execution
    if ctx.run.checkpoint_interval is not None:
        metadata["run"]["checkpoint_interval"] = ctx.run.checkpoint_interval
    if ctx.run.seed is not None:
        metadata["run"]["seed"] = ctx.run.seed
    if ctx.run.seeds:
        metadata["run"]["seeds"] = list(ctx.run.seeds)

    job_name: Optional[str] = None
    if "hydra" in ctx.hydra_cfg:
        hydra_cfg = ctx.hydra_cfg.hydra
        if hydra_cfg is not None and "job" in hydra_cfg and "name" in hydra_cfg.job:
            job_name = hydra_cfg.job.name

    metadata["hydra"] = {"job": {"name": job_name}, "output_dir": str(Path.cwd())}

    compute = ctx.compute
    metadata["compute"] = {
        "device": compute.device,
        "num_envs": compute.num_envs,
    }
    if compute.slurm:
        metadata["compute"]["slurm"] = {
            "account": compute.slurm.account,
            "partition": compute.slurm.partition,
            "qos": compute.slurm.qos,
            "constraint": compute.slurm.constraint,
            "time": compute.slurm.time,
            "nodes": compute.slurm.nodes,
            "tasks_per_node": compute.slurm.tasks_per_node,
            "gpus_per_node": compute.slurm.gpus_per_node,
            "cpus_per_task": compute.slurm.cpus_per_task,
            "array_parallelism": compute.slurm.array_parallelism,
            "comment": compute.slurm.comment,
            "additional_parameters": compute.slurm.additional_parameters,
        }

    metadata["policy"] = {
        "kind": ctx.policy.kind,
        "params": _json_ready(ctx.policy.params),
    }

    metadata["paths"] = {"artifact_dir": str(artifact_path)}
    if ctx.loaded_experiment is not None:
        metadata["task"] = {
            "name": ctx.loaded_experiment.task_name,
            "source_uri": ctx.loaded_experiment.source_uri,
            "digest": ctx.loaded_experiment.content_digest,
            "providers": list(ctx.loaded_experiment.provider_provenance),
        }
        metadata["assets"] = [
            asset.to_dict() for asset in ctx.loaded_experiment.configured_assets()
        ]
    return metadata


def _tree_index_seed(tree: Any, idx: int, total: int):
    def _maybe_index(x):
        if isinstance(x, (jax.Array, np.ndarray)):
            if x.ndim > 0 and x.shape[0] == total:
                return x[idx]
        return x

    return jax.tree_util.tree_map(_maybe_index, tree)


def _tree_device_get(tree: Any) -> Any:
    def _to_numpy(x):
        if isinstance(x, jax.Array):
            return np.asarray(x)
        return x

    return jax.tree_util.tree_map(_to_numpy, tree)


def _append_metrics_series(
    accum: Dict[str, Any],
    chunk: Dict[str, Any],
) -> Dict[str, Any]:
    if not chunk:
        return accum
    if not accum:
        return {k: chunk[k] for k in chunk}
    return {k: jnp.concatenate([accum[k], chunk[k]], axis=0) for k in chunk}


def _trainer_kind(config: TrainingConfig) -> str:
    return str(getattr(config, "algorithm", "mappo") or "mappo").strip().lower()


def _build_compiled_training_runner(
    env: BioMAREnv,
    exp_cfg: ExperimentCfg,
    *,
    steps: int,
    config: TrainingConfig,
    rng_key: Optional[jax.Array],
    log_callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]],
    log_seed: Optional[jax.Array],
) -> Any:
    if _trainer_kind(config) == "grpo":
        return build_grpo_runner(
            env,
            exp_cfg,
            steps=steps,
            config=config,
            rng_key=rng_key,
            log_callback=log_callback,
            log_seed=log_seed,
        )
    return build_mappo_runner(
        env,
        exp_cfg,
        steps=steps,
        config=config,
        rng_key=rng_key,
        log_callback=log_callback,
        log_seed=log_seed,
    )


def _runner_train_states(runner_state: Any) -> Mapping[str, Any]:
    if isinstance(runner_state, GRPORunnerState):
        return runner_state.train_state_by_type
    return runner_state[0]


def _runner_checkpoint_state(compiled_runner: Any, runner_state: Any) -> Any:
    checkpoint_builder = getattr(compiled_runner, "checkpoint_state", None)
    if callable(checkpoint_builder):
        return checkpoint_builder(runner_state)
    # Preserve the adapter for programmatic runners without continuation hooks.
    return None


def _artifact_metrics(
    config: TrainingConfig,
    metrics: Dict[str, Any],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    if _trainer_kind(config) != "grpo":
        return metrics, None
    metrics_time_env = {
        name: metrics[name][:, None, :]
        for name in GRPO_TYPE_METRIC_NAMES
        if name in metrics
    }
    return metrics_time_env, metrics


def _train_once(
    env: BioMAREnv,
    exp_cfg: ExperimentCfg,
    *,
    steps: int,
    config: TrainingConfig,
    rng_key: Optional[jax.Array],
) -> Dict[str, Any]:
    if _trainer_kind(config) == "grpo":
        return grpo_train(
            env,
            exp_cfg,
            steps=steps,
            config=config,
            rng_key=rng_key,
            return_runner_state=True,
        )
    return mappo_train(
        env,
        exp_cfg,
        steps=steps,
        config=config,
        rng_key=rng_key,
        return_runner_state=True,
    )


def _run_training_with_checkpoints(
    *,
    ctx: "RunnerContext",
    run_cfg: RunSection,
    env: BioMAREnv,
    exp_cfg: ExperimentCfg,
    steps: int,
    config: TrainingConfig,
    rng_key: Optional[jax.Array],
    checkpoint_interval: int,
    training_cfg_for_artifact: TrainingConfig,
    run_id: str,
    env_config_source: Optional[Path],
    save_train_state: bool,
    save_npz_params: bool,
    resume_artifact: Optional[TrainingArtifact] = None,
) -> Tuple[Dict[str, Any], Any]:
    train_config = config
    type_names_all = tuple(env.types)
    trainable_type_names = tuple(
        t for t in type_names_all if bool(getattr(env.type_static.get(t), "trainable", True))
    )

    needs_tensorboard = (
        train_config.log_to_tensorboard
        or (train_config.log_to_wandb and train_config.wandb_sync_tensorboard)
    )

    resolved_log_dir: Optional[Path] = None
    if train_config.log_dir is not None:
        resolved_log_dir = Path(train_config.log_dir)
    elif needs_tensorboard:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        resolved_log_dir = Path("runs") / _trainer_kind(train_config) / timestamp

    tensorboard_logger: Optional[_TensorBoardLogger] = None
    wandb_logger: Optional[_WandbLogger] = None
    log_buffer: Optional[_StreamingMetricLogger] = None
    log_callback: Optional[Callable[[Dict[str, jnp.ndarray]], None]] = None
    log_seed_value: Optional[jax.Array] = None
    wandb_run_dir: Optional[str] = None

    seed_for_wandb: Optional[int] = None
    if train_config.seed is not None:
        seed_for_wandb = int(train_config.seed)
    elif rng_key is not None:
        try:
            key_data = jax.random.key_data(rng_key)
            seed_for_wandb = int(np.asarray(key_data[1]).astype(np.uint32).item())
        except Exception:
            seed_for_wandb = None

    if train_config.log_to_wandb:
        wandb_logger = _WandbLogger(
            project=train_config.wandb_project,
            entity=train_config.wandb_entity,
            run_name=train_config.wandb_run_name,
            notes=train_config.wandb_notes,
            tags=train_config.wandb_tags,
            mode=train_config.wandb_mode,
            config=train_config.wandb_config,
            seed=seed_for_wandb,
            sync_tensorboard=train_config.wandb_sync_tensorboard,
            tensorboard_log_dir=resolved_log_dir,
        )
        wandb_run_dir = wandb_logger.run_dir
        _ensure_hydra_configs_copied(wandb_run_dir)

    artifact_root = _resolve_artifact_root(run_cfg, wandb_run_dir)
    artifact_reservation = reserve_training_artifact(
        artifact_root=artifact_root,
        run_id=run_id,
    )
    extra_metadata = _collect_extra_metadata(ctx, artifact_root / run_id)
    if resume_artifact is not None:
        extra_metadata["resume"] = resume_metadata(resume_artifact)

    if rng_key is not None:
        key_data = jax.random.key_data(rng_key)
        log_seed_value = key_data[1].astype(jnp.int32)
    elif train_config.seed is not None:
        log_seed_value = jnp.asarray(train_config.seed, dtype=jnp.int32)

    if needs_tensorboard and resolved_log_dir is not None:
        tensorboard_logger = _TensorBoardLogger(resolved_log_dir)

    direct_wandb_logger = (
        wandb_logger
        if _should_log_direct_wandb_metrics(
            wandb_logger,
            tensorboard_logger,
            sync_tensorboard=train_config.wandb_sync_tensorboard,
        )
        else None
    )

    if tensorboard_logger is not None or wandb_logger is not None:
        # Callback cadence already throttles logs; flush immediately to avoid squaring the interval.
        flush_interval = 1
        log_buffer = _StreamingMetricLogger(
            tb_logger=tensorboard_logger,
            wandb_logger=direct_wandb_logger,
            type_names=trainable_type_names,
            flush_interval=flush_interval,
        )

        def _host_log_callback(metrics: Dict[str, jnp.ndarray], buffer=log_buffer):
            if buffer is None:
                return
            numpy_metrics = {k: np.asarray(v) for k, v in metrics.items()}
            step_arr = numpy_metrics.pop("_step", None)
            if step_arr is None:
                raise ValueError("Streaming metric callback missing '_step' value.")
            step = int(np.asarray(step_arr).item())
            seed_arr = numpy_metrics.pop("_seed", None)
            seed_label: Optional[int] = None
            if seed_arr is not None:
                seed_val = int(np.asarray(seed_arr).item())
                if seed_val >= 0:
                    seed_label = seed_val
            buffer.on_step(seed_label, step, numpy_metrics)

        log_callback = _host_log_callback

    runner_state: Any = None
    metrics_accum: Dict[str, jnp.ndarray] = {}
    params_by_type: Dict[str, Any] = {}
    updates_completed = 0
    run_elapsed = 0.0
    artifact = None

    try:
        runner = _build_compiled_training_runner(
            env,
            exp_cfg,
            steps=steps,
            config=train_config,
            rng_key=rng_key,
            log_callback=log_callback,
            log_seed=log_seed_value,
        )
        runner_state = runner.initial_state
        if resume_artifact is not None:
            runner_state, metrics_accum = restore_runner(runner, resume_artifact)
            updates_completed = resume_step(resume_artifact)
        initial_updates = updates_completed
        run_start = time.perf_counter()

        while updates_completed < steps:
            steps_remaining = steps - updates_completed
            steps_chunk = int(min(checkpoint_interval, steps_remaining))
            runner_state, metrics_env_chunk, params_by_type = runner.run_steps(
                runner_state, steps_chunk
            )
            updates_completed += steps_chunk
            metrics_accum = _append_metrics_series(metrics_accum, metrics_env_chunk)

            if log_buffer is not None:
                log_buffer.flush()

            metrics_time_env, metrics_time_group = _artifact_metrics(
                train_config,
                metrics_accum,
            )
            training_outputs = {
                "metrics_time_env": metrics_time_env,
                "params_by_type": params_by_type,
                "updates_completed": updates_completed,
                "runner_state": runner_state,
                "train_state_by_type": (
                    _runner_train_states(runner_state)
                    if runner_state is not None
                    else None
                ),
                "checkpoint_state": (
                    _runner_checkpoint_state(runner, runner_state)
                    if runner_state is not None
                    else None
                ),
            }
            training_outputs["trainer_metadata"] = dict(runner.trainer_metadata)
            if metrics_time_group is not None:
                training_outputs["metrics_time_group"] = metrics_time_group
            if wandb_run_dir is None and wandb_logger is not None:
                wandb_run_dir = wandb_logger.run_dir
            if wandb_run_dir is not None:
                training_outputs["wandb_run_dir"] = wandb_run_dir
            if resolved_log_dir is not None:
                training_outputs["log_dir"] = str(resolved_log_dir)

            artifact = create_training_artifact(
                artifact_root=artifact_root,
                env_adapter=env,
                experiment_config=exp_cfg,
                training_config=training_cfg_for_artifact,
                training_outputs=training_outputs,
                run_id=run_id,
                env_config_source=env_config_source,
                loaded_experiment=ctx.loaded_experiment,
                extra_metadata=extra_metadata,
                save_train_state=save_train_state,
                save_npz_params=save_npz_params,
                keep_all_checkpoints=run_cfg.keep_all_checkpoints,
                owner_token=artifact_reservation.owner_token,
            )

        if artifact is None:
            metrics_time_env, metrics_time_group = _artifact_metrics(
                train_config,
                metrics_accum,
            )
            training_outputs = {
                "metrics_time_env": metrics_time_env,
                "params_by_type": params_by_type,
                "updates_completed": updates_completed,
                "runner_state": runner_state,
                "train_state_by_type": (
                    _runner_train_states(runner_state)
                    if runner_state is not None
                    else None
                ),
                "checkpoint_state": (
                    _runner_checkpoint_state(runner, runner_state)
                    if runner_state is not None
                    else None
                ),
            }
            training_outputs["trainer_metadata"] = dict(runner.trainer_metadata)
            if metrics_time_group is not None:
                training_outputs["metrics_time_group"] = metrics_time_group
            if wandb_run_dir is None and wandb_logger is not None:
                wandb_run_dir = wandb_logger.run_dir
            if wandb_run_dir is not None:
                training_outputs["wandb_run_dir"] = wandb_run_dir
            if resolved_log_dir is not None:
                training_outputs["log_dir"] = str(resolved_log_dir)
            artifact = create_training_artifact(
                artifact_root=artifact_root,
                env_adapter=env,
                experiment_config=exp_cfg,
                training_config=training_cfg_for_artifact,
                training_outputs=training_outputs,
                run_id=run_id,
                env_config_source=env_config_source,
                loaded_experiment=ctx.loaded_experiment,
                extra_metadata=extra_metadata,
                save_train_state=save_train_state,
                save_npz_params=save_npz_params,
                keep_all_checkpoints=run_cfg.keep_all_checkpoints,
                owner_token=artifact_reservation.owner_token,
            )

        run_elapsed = time.perf_counter() - run_start

        perf_scalars: Dict[str, float] = {}
        total_steps = int(steps)
        executed_steps = total_steps - initial_updates
        if executed_steps > 0 and run_elapsed > 0.0:
            perf_scalars["performance/steps_per_second"] = float(executed_steps / run_elapsed)
            perf_scalars["performance/seconds_per_step"] = float(run_elapsed / executed_steps)
        if perf_scalars:
            if tensorboard_logger is not None:
                tensorboard_logger.log_scalars(total_steps, perf_scalars)
            if direct_wandb_logger is not None:
                direct_wandb_logger.log_scalars(total_steps, perf_scalars)
    finally:
        if log_buffer is not None:
            log_buffer.close()
        if tensorboard_logger is not None:
            tensorboard_logger.close()
        if wandb_logger is not None:
            wandb_logger.close()

    output = {
        "metrics_time_env": _artifact_metrics(train_config, metrics_accum)[0],
        "params_by_type": params_by_type,
        "updates_completed": updates_completed,
        "trainer_metadata": dict(runner.trainer_metadata),
    }
    metrics_time_group = _artifact_metrics(train_config, metrics_accum)[1]
    if metrics_time_group is not None:
        output["metrics_time_group"] = metrics_time_group
    if wandb_run_dir is not None:
        output["wandb_run_dir"] = wandb_run_dir
    if resolved_log_dir is not None:
        output["log_dir"] = str(resolved_log_dir)
    if runner_state is not None:
        output["runner_state"] = runner_state
        output["train_state_by_type"] = _runner_train_states(runner_state)
        output["checkpoint_state"] = _runner_checkpoint_state(runner, runner_state)

    return output, artifact


def _require_requested_compute_backend(compute: ComputeSection) -> None:
    """Reject an explicit GPU request before logging or training can fall back to CPU."""
    requested = str(compute.device or "").strip().lower()
    if requested not in {"gpu", "cuda"}:
        return
    devices = list(jax.devices())
    if any(
        str(getattr(device, "platform", "")).lower() in {"gpu", "cuda"}
        for device in devices
    ):
        return
    observed = [
        f"{getattr(device, 'platform', 'unknown')}:{getattr(device, 'device_kind', type(device).__name__)}"
        for device in devices
    ]
    raise RuntimeError(
        "compute.device=gpu was requested, but JAX exposed no GPU device "
        f"(observed={observed or ['none']}). Refusing CPU fallback."
    )


def run_experiment(cfg: DictConfig) -> Dict[str, Any]:
    """Primary entrypoint for both Hydra CLI and programmatic calls."""
    cfg = _load_resolved_runner_config(cfg)
    ctx = _build_runner_context(cfg)
    _require_requested_compute_backend(ctx.compute)
    seeds = ctx.run.seeds or []
    seeds = [int(s) for s in seeds]

    steps = int(ctx.run.steps)
    training_cfg = build_training_config(ctx)
    resume_artifact = None
    if ctx.run.resume is not None:
        resume_path = Path(ctx.run.resume).expanduser()
        if not resume_path.is_absolute():
            resume_path = _original_cwd() / resume_path
        resume_artifact = load_resume_artifact(
            resume_path, experiment=ctx.experiment, training=training_cfg,
            policy={"kind": ctx.policy.kind, "params": _json_ready(ctx.policy.params)},
            steps=steps, reward_registry=ctx.reward_registry,
            allow_code_change=ctx.run.resume_allow_code_change,
        )
    default_artifact_root = _resolve_artifact_root(ctx.run)
    base_run_id = _select_run_id(ctx.run, ctx.experiment_choice)
    if resume_artifact is not None:
        source_id = resume_artifact.metadata.get("run_id")
        source_seed_id = f"{base_run_id}-seed{seeds[0]}" if len(seeds) == 1 else None
        identity_used = (
            (default_artifact_root / ".run-claims" / base_run_id).exists()
            or (default_artifact_root / base_run_id).exists()
        )
        if base_run_id == source_id or source_seed_id == source_id or identity_used:
            base_run_id = generate_run_id(prefix=f"{base_run_id}-resume")
    # Reserve immutable execution identity before any training or logger side effects.
    # Artifact writers use their own ownership record because W&B may redirect the
    # final artifact root after initialization.
    reserve_training_artifact(
        artifact_root=default_artifact_root / ".run-claims",
        run_id=base_run_id,
    )
    multi_seed_requested = len(seeds) > 1
    checkpoint_interval = ctx.run.checkpoint_interval
    if ctx.run.seed_execution == "auto":
        use_vmapped = multi_seed_requested and ctx.compute.slurm is None
    elif ctx.run.seed_execution == "vmapped":
        use_vmapped = multi_seed_requested
    else:  # "array" (parallel)
        use_vmapped = False

    if multi_seed_requested and not use_vmapped:
        raise ValueError(
            "Multiple seeds were provided via `run.seeds`, but `run.seed_execution` is set to "
            f"'{ctx.run.seed_execution}'. When fan-out is requested (array mode), provide seeds via "
            "`run.seed` through Hydra multirun (e.g. `-m run.seed=0,1,2`) so each task executes a "
            "single seed."
        )
    if checkpoint_interval is not None and use_vmapped:
        raise ValueError(
            "Periodic checkpointing is not supported for vmapped multi-seed runs. "
            "Set run.seed_execution=array or disable run.checkpoint_interval."
        )

    artifacts: List[Dict[str, Any]] = []

    if use_vmapped:
        env, exp_cfg = _prepare_env(ctx, seeds[0])
        rng_keys = jnp.stack([jax.random.PRNGKey(seed) for seed in seeds], axis=0)
        multi_cfg = replace(training_cfg, seed=None)
        if _trainer_kind(multi_cfg) == "grpo":
            multi_outputs = grpo_train_multi_seed(
                env,
                exp_cfg,
                steps=steps,
                config=multi_cfg,
                rng_keys=rng_keys,
            )
        else:
            multi_outputs = mappo_train_multi_seed(
                env,
                exp_cfg,
                steps=steps,
                config=multi_cfg,
                rng_keys=rng_keys,
            )
        total = len(seeds)
        if _trainer_kind(multi_cfg) != "grpo":
            multi_outputs = _tree_device_get(multi_outputs)
        training_cfg_base = replace(multi_cfg, policy_ctor=None, episode_reward_fn=None)
        for idx, seed in enumerate(seeds):
            if _trainer_kind(multi_cfg) == "grpo":
                seed_out = multi_outputs[idx]
            else:
                seed_out = _tree_index_seed(multi_outputs, idx, total)
            if multi_cfg.log_dir:
                seed_out["log_dir"] = multi_cfg.log_dir
            seed_cfg = replace(training_cfg_base, seed=int(seed))
            run_id = f"{base_run_id}-seed{seed}"
            seed_wandb_dir = seed_out.get("wandb_run_dir")
            _ensure_hydra_configs_copied(seed_wandb_dir)
            artifact_root = (
                _resolve_artifact_root(ctx.run, seed_wandb_dir) if seed_wandb_dir else default_artifact_root
            )
            artifact = create_training_artifact(
                artifact_root=artifact_root,
                env_adapter=env,
                experiment_config=exp_cfg,
                training_config=seed_cfg,
                training_outputs=seed_out,
                run_id=run_id,
                env_config_source=ctx.experiment_source,
                loaded_experiment=ctx.loaded_experiment,
                extra_metadata=_collect_extra_metadata(ctx, artifact_root / run_id),
                save_train_state=ctx.run.save_train_state,
                save_npz_params=ctx.run.save_params,
                keep_all_checkpoints=ctx.run.keep_all_checkpoints,
            )
            artifacts.append(
                _build_artifact_record(
                    artifact_dir=str(artifact.path),
                    run_id=run_id,
                    seed=int(seed),
                    wandb_run_dir=seed_wandb_dir,
                )
            )
        result = {
            "artifact_dir": artifacts[0]["artifact_dir"] if artifacts else None,
            "run_id": artifacts[0]["run_id"] if artifacts else base_run_id,
            "artifact_dirs": [item["artifact_dir"] for item in artifacts],
            "artifacts": artifacts,
            "base_run_id": base_run_id,
            "seeds": seeds,
            "steps": steps,
            "seed_execution": ctx.run.seed_execution,
        }
        return _attach_single_artifact_summary_fields(result, artifacts)

    # Fallback to sequential runs (single seed or non-local multi-seed)
    seeds_to_run = seeds if seeds else [None]
    for seed in seeds_to_run:
        env_seed = seed if seed is not None else ctx.run.seed
        env, exp_cfg = _prepare_env(ctx, env_seed)
        rng = jax.random.PRNGKey(seed) if seed is not None else (jax.random.PRNGKey(ctx.run.seed) if ctx.run.seed is not None else None)
        cfg_for_seed = replace(
            training_cfg,
            seed=int(seed) if seed is not None else training_cfg.seed,
        )
        training_cfg_for_artifact = replace(cfg_for_seed, policy_ctor=None, episode_reward_fn=None)
        run_id = f"{base_run_id}-seed{seed}" if seed is not None else base_run_id
        wandb_run_dir: Optional[str] = None
        if checkpoint_interval is not None or resume_artifact is not None:
            resume_kwargs = {"resume_artifact": resume_artifact} if resume_artifact is not None else {}
            training_outputs, artifact = _run_training_with_checkpoints(
                ctx=ctx,
                run_cfg=ctx.run,
                env=env,
                exp_cfg=exp_cfg,
                steps=steps,
                config=cfg_for_seed,
                rng_key=rng,
                checkpoint_interval=checkpoint_interval or steps,
                training_cfg_for_artifact=training_cfg_for_artifact,
                run_id=run_id,
                env_config_source=ctx.experiment_source,
                save_train_state=ctx.run.save_train_state,
                save_npz_params=ctx.run.save_params,
                **resume_kwargs,
            )
            wandb_run_dir = training_outputs.get("wandb_run_dir")
        else:
            training_outputs = _train_once(
                env,
                exp_cfg,
                steps=steps,
                config=cfg_for_seed,
                rng_key=rng,
            )
            wandb_run_dir = training_outputs.get("wandb_run_dir")
            _ensure_hydra_configs_copied(wandb_run_dir)
            artifact_root = (
                _resolve_artifact_root(ctx.run, wandb_run_dir) if wandb_run_dir else default_artifact_root
            )
            artifact = create_training_artifact(
                artifact_root=artifact_root,
                env_adapter=env,
                experiment_config=exp_cfg,
                training_config=training_cfg_for_artifact,
                training_outputs=training_outputs,
                run_id=run_id,
                env_config_source=ctx.experiment_source,
                loaded_experiment=ctx.loaded_experiment,
                extra_metadata=_collect_extra_metadata(ctx, artifact_root / run_id),
                save_train_state=ctx.run.save_train_state,
                save_npz_params=ctx.run.save_params,
                keep_all_checkpoints=ctx.run.keep_all_checkpoints,
            )
        artifacts.append(
            _build_artifact_record(
                artifact_dir=str(artifact.path),
                run_id=run_id,
                seed=int(env_seed) if env_seed is not None else None,
                wandb_run_dir=wandb_run_dir,
            )
        )

    result = {
        "artifact_dir": artifacts[0]["artifact_dir"],
        "run_id": artifacts[0]["run_id"],
        "steps": steps,
        "artifacts": artifacts,
        "seed_execution": ctx.run.seed_execution,
    }
    if seeds:
        result["seeds"] = seeds
        result["artifact_dirs"] = [item["artifact_dir"] for item in artifacts]
    if resume_artifact is not None:
        result["resume"] = resume_metadata(resume_artifact)
    return _attach_single_artifact_summary_fields(result, artifacts)


# ---------------------------------------------------------------------------
# Hydra CLI entrypoint
# ---------------------------------------------------------------------------


@hydra.main(version_base=None, config_path="conf", config_name="runner")
def hydra_main(cfg: DictConfig) -> None:
    result = run_experiment(cfg)
    summary_path = Path.cwd() / "runner_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
    print(f"Saved training artifact to {result['artifact_dir']}")
    print(f"Wrote run summary to {summary_path}")


if __name__ == "__main__":  # pragma: no cover
    hydra_main()
