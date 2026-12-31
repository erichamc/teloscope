# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import types
from pathlib import Path

import jax
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from .test_mappo_training import _small_generic_policy
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train import loggers
from biomarl.train.mappo import MAPPOConfig
from scripts import runner

from ._config_utils import load_experiment_cfg


def test_wandb_config_includes_hydra_overrides():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    overrides = ["logging=wandb", "run.steps=512", "run.seed=123"]
    with initialize_config_dir(config_dir=str(config_dir), job_name="test_wandb_config"):
        cfg = compose(config_name="runner", overrides=overrides, return_hydra_config=True)

    hydra_cfg = HydraConfig.instance()
    hydra_cfg.set_config(cfg)
    try:
        ctx = runner._build_runner_context(cfg)  # type: ignore[attr-defined]
        mappo_cfg = runner.build_mappo_config(ctx)
    finally:
        hydra_cfg.cfg = None

    wandb_cfg = mappo_cfg.wandb_config
    assert wandb_cfg is not None
    assert ctx.experiment_choice == "proliferation"
    assert ctx.loaded_experiment is not None
    assert ctx.loaded_experiment.task_name == "proliferation"
    assert ctx.loaded_experiment.source_uri.endswith(
        "/configs/experiment/proliferation.yaml"
    )

    assert wandb_cfg["run"]["steps"] == 512
    assert wandb_cfg["logging"]["wandb"]["enabled"] is True

    task_overrides = wandb_cfg["hydra"]["overrides"]["task"]
    for override in overrides:
        assert override in task_overrides


def test_runner_default_generic_policy_receptor_gate_is_disabled():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(
        config_dir=str(config_dir),
        job_name="test_policy_defaults",
        version_base=None,
    ):
        cfg = compose(config_name="runner", return_hydra_config=True)

    assert cfg.policy.kind == "generic"
    assert cfg.policy.params.receptor_gate is False


def test_runner_logging_section_disables_wandb_by_default():
    assert runner.LoggingSection().wandb.enabled is False


def test_explicit_experiment_choice_overrides_submitit_default_choice():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(
        config_dir=str(config_dir),
        job_name="test_explicit_experiment_choice",
        version_base=None,
    ):
        cfg = compose(config_name="runner", return_hydra_config=True)
    OmegaConf.set_struct(cfg, False)
    cfg.experiment_choice = "teloscope/example"

    hydra_cfg = HydraConfig.instance()
    hydra_cfg.set_config(cfg)
    try:
        ctx = runner._build_runner_context(cfg)  # type: ignore[attr-defined]
    finally:
        hydra_cfg.cfg = None

    assert ctx.experiment_choice == "teloscope/example"
    assert ctx.loaded_experiment is not None
    assert ctx.loaded_experiment.task_name == "teloscope/example"


def test_resolved_runner_file_replaces_submitit_worker_defaults(tmp_path: Path):
    resolved_path = tmp_path / "resolved_runner.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "experiment_choice": "teloscope/example",
                "run": {"steps": 1, "name": "task-smoke"},
                "training": {"gamma": 0.99, "lam": 0.99},
                "compute": {"device": "gpu", "num_envs": 1},
                "experiment": {"world": {"dim": 2}, "types": {"A": {}, "B": {}, "C": {}}},
            }
        ),
        resolved_path,
    )
    worker_cfg = OmegaConf.create(
        {
            "runner_config_file": str(resolved_path),
            "run": {"steps": 128, "name": "default"},
            "training": {"gamma": 0.95, "lam": 0.95},
            "compute": {"device": "cpu", "num_envs": 16},
            "experiment": {"world": {"dim": 0}, "types": {"A": {}, "B": {}}},
        }
    )
    OmegaConf.set_struct(worker_cfg, True)

    merged = runner._load_resolved_runner_config(worker_cfg)  # type: ignore[attr-defined]

    assert merged.run.steps == 1
    assert merged.run.name == "task-smoke"
    assert merged.training.gamma == 0.99
    assert merged.compute.device == "gpu"
    assert sorted(merged.experiment.types) == ["A", "B", "C"]
    assert "cell_types" not in merged.experiment
    assert merged.experiment_choice == "teloscope/example"
    assert merged.runner_config_file == str(resolved_path)


def test_wandb_logging_preset_disables_tensorboard_by_default():
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(config_dir), job_name="test_wandb_only_defaults"):
        cfg = compose(config_name="runner", overrides=["logging=wandb"], return_hydra_config=True)

    hydra_cfg = HydraConfig.instance()
    hydra_cfg.set_config(cfg)
    try:
        ctx = runner._build_runner_context(cfg)  # type: ignore[attr-defined]
        mappo_cfg = runner.build_mappo_config(ctx)
    finally:
        hydra_cfg.cfg = None

    assert cfg.logging.tensorboard.enabled is False
    assert cfg.logging.wandb.enabled is True
    assert cfg.logging.wandb.sync_tensorboard is False
    assert mappo_cfg.log_to_tensorboard is False
    assert mappo_cfg.log_to_wandb is True
    assert mappo_cfg.wandb_sync_tensorboard is False


def test_checkpointed_runner_logs_cumulative_wandb_steps(monkeypatch, tmp_path):
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)

    logged_calls = []

    class _FakeWandbLogger:
        def __init__(self, **_kwargs):
            self.run_dir = None

        def ensure_series_metrics(self, *_args, **_kwargs):
            return None

        def log_scalars(self, step, scalars):
            logged_calls.append((int(step), dict(scalars)))

        def close(self):
            return None

    monkeypatch.setattr(loggers, "WandbLogger", _FakeWandbLogger)  # type: ignore[attr-defined]
    monkeypatch.setattr(
        runner,
        "create_training_artifact",
        lambda **kwargs: types.SimpleNamespace(path=tmp_path / kwargs["run_id"]),
    )

    run_cfg = runner.RunSection(steps=2, checkpoint_interval=1, artifact_root=str(tmp_path / "artifacts"))
    ctx = runner.RunnerContext(
        run=run_cfg,
        logging=runner.LoggingSection(),
        compute=runner.ComputeSection(),
        policy=runner.PolicySection(),
        training_overrides={},
        experiment=exp_cfg,
        experiment_choice=None,
        experiment_source=None,
        hydra_cfg=OmegaConf.create({"hydra": {"job": {"name": "test_checkpoint_logging"}}}),
    )

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=32,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        log_to_wandb=True,
        wandb_mode="offline",
        wandb_sync_tensorboard=False,
        log_flush_interval=1,
    )

    outputs, _artifact = runner._run_training_with_checkpoints(  # type: ignore[attr-defined]
        ctx=ctx,
        run_cfg=run_cfg,
        env=env,
        exp_cfg=exp_cfg,
        steps=2,
        config=mappo_cfg,
        rng_key=jax.random.PRNGKey(0),
        checkpoint_interval=1,
        training_cfg_for_artifact=mappo_cfg,
        run_id="test-checkpoint-logging",
        env_config_source=None,
        save_train_state=False,
        save_npz_params=False,
    )

    reward_steps = [step for step, scalars in logged_calls if "reward/mean" in scalars]
    assert reward_steps == [1, 2]
    assert outputs["updates_completed"] == 2


def test_checkpointed_runner_passes_keep_all_checkpoints_flag(monkeypatch, tmp_path):
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)

    observed_flags = []

    def _fake_create_training_artifact(**kwargs):
        observed_flags.append(kwargs["keep_all_checkpoints"])
        return types.SimpleNamespace(path=tmp_path / kwargs["run_id"])

    monkeypatch.setattr(runner, "create_training_artifact", _fake_create_training_artifact)

    run_cfg = runner.RunSection(
        steps=2,
        checkpoint_interval=1,
        artifact_root=str(tmp_path / "artifacts"),
        keep_all_checkpoints=True,
    )
    ctx = runner.RunnerContext(
        run=run_cfg,
        logging=runner.LoggingSection(),
        compute=runner.ComputeSection(),
        policy=runner.PolicySection(),
        training_overrides={},
        experiment=exp_cfg,
        experiment_choice=None,
        experiment_source=None,
        hydra_cfg=OmegaConf.create({"hydra": {"job": {"name": "test_checkpoint_retention_flag"}}}),
    )

    mappo_cfg = MAPPOConfig(
        gamma=0.95,
        lam=0.9,
        clip_eps=0.2,
        entropy_coef=0.0,
        value_coef=0.5,
        learning_rate=3e-4,
        max_grad_norm=0.5,
        horizon=4,
        minibatch_size=32,
        epochs=1,
        normalize_advantages=True,
        num_envs=1,
        use_bfloat16=False,
        donate_env_state=False,
        donate_trainstate=False,
        policy_ctor=_small_generic_policy,
        log_to_wandb=False,
    )

    runner._run_training_with_checkpoints(  # type: ignore[attr-defined]
        ctx=ctx,
        run_cfg=run_cfg,
        env=env,
        exp_cfg=exp_cfg,
        steps=2,
        config=mappo_cfg,
        rng_key=jax.random.PRNGKey(0),
        checkpoint_interval=1,
        training_cfg_for_artifact=mappo_cfg,
        run_id="test-keep-all-checkpoints",
        env_config_source=None,
        save_train_state=False,
        save_npz_params=False,
    )

    assert observed_flags == [True, True]


def test_run_experiment_checkpoint_path_uses_helper_contract(monkeypatch, tmp_path):
    exp_cfg = load_experiment_cfg("proliferation.yaml")
    env = BioMAREnv(exp_cfg)
    run_cfg = runner.RunSection(
        steps=1,
        checkpoint_interval=1,
        artifact_root=str(tmp_path / "artifacts"),
        save_train_state=False,
        save_params=False,
    )
    ctx = runner.RunnerContext(
        run=run_cfg,
        logging=runner.LoggingSection(),
        compute=runner.ComputeSection(),
        policy=runner.PolicySection(),
        training_overrides={},
        experiment=exp_cfg,
        experiment_choice="proliferation",
        experiment_source=tmp_path / "proliferation.yaml",
        hydra_cfg=OmegaConf.create({}),
        loaded_experiment=types.SimpleNamespace(task_name="proliferation"),
    )
    mappo_cfg = MAPPOConfig(
        horizon=4,
        minibatch_size=32,
        epochs=1,
        num_envs=1,
        policy_ctor=_small_generic_policy,
    )
    observed = {}

    def _fake_checkpoint_helper(
        *,
        ctx,
        run_cfg,
        env,
        exp_cfg,
        steps,
        config,
        rng_key,
        checkpoint_interval,
        training_cfg_for_artifact,
        run_id,
        env_config_source,
        save_train_state,
        save_npz_params,
    ):
        observed["ctx"] = ctx
        observed["source"] = env_config_source
        return {"updates_completed": 1}, types.SimpleNamespace(path=tmp_path / run_id)

    monkeypatch.setattr(runner, "_build_runner_context", lambda _cfg: ctx)
    monkeypatch.setattr(runner, "build_mappo_config", lambda _ctx: mappo_cfg)
    monkeypatch.setattr(runner, "_resolve_artifact_root", lambda _run, *_args: tmp_path)
    monkeypatch.setattr(runner, "_select_run_id", lambda *_args: "checkpoint-contract")
    monkeypatch.setattr(runner, "reserve_training_artifact", lambda **_kwargs: None)
    monkeypatch.setattr(runner, "_prepare_env", lambda *_args: (env, exp_cfg))
    monkeypatch.setattr(runner, "_run_training_with_checkpoints", _fake_checkpoint_helper)

    result = runner.run_experiment(OmegaConf.create({}))

    assert result["steps"] == 1
    assert observed == {"ctx": ctx, "source": tmp_path / "proliferation.yaml"}


def test_extract_wandb_run_id_handles_files_dir():
    run_dir = "/tmp/wandb/run-20260319_123456-abcdef/files"
    assert runner._extract_wandb_run_id(run_dir) == "run-20260319_123456-abcdef"  # type: ignore[attr-defined]


def test_print_submitter_timestamp_uses_effective_env_value(monkeypatch, capsys):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("HYDRA_SWEEP_TS", "preset_ts")

    runner._print_submitter_timestamp()  # type: ignore[attr-defined]

    captured = capsys.readouterr()
    assert captured.out.strip() == "HYDRA_SWEEP_TS=preset_ts"
    assert runner.os.environ["HYDRA_SWEEP_TS"] == "preset_ts"  # type: ignore[attr-defined]


def test_requested_gpu_rejects_cpu_fallback(monkeypatch):
    cpu = types.SimpleNamespace(platform="cpu", device_kind="cpu")
    monkeypatch.setattr(runner.jax, "devices", lambda: [cpu])

    with pytest.raises(RuntimeError, match="Refusing CPU fallback"):
        runner._require_requested_compute_backend(runner.ComputeSection(device="gpu"))


def test_requested_gpu_accepts_jax_gpu(monkeypatch):
    gpu = types.SimpleNamespace(platform="gpu", device_kind="NVIDIA H100")
    monkeypatch.setattr(runner.jax, "devices", lambda: [gpu])

    runner._require_requested_compute_backend(runner.ComputeSection(device="gpu"))


def test_attach_single_artifact_summary_fields_copies_identity_fields():
    result = {"artifact_dir": "/tmp/art0", "run_id": "artifact-0", "steps": 4}
    artifacts = [
        {
            "artifact_dir": "/tmp/art0",
            "run_id": "artifact-0",
            "seed": 233,
            "wandb_run_dir": "/tmp/wandb/run-20260319_123456-abcdef/files",
            "wandb_run_id": "run-20260319_123456-abcdef",
        }
    ]

    enriched = runner._attach_single_artifact_summary_fields(result, artifacts)  # type: ignore[attr-defined]

    assert enriched["seed"] == 233
    assert enriched["wandb_run_dir"] == "/tmp/wandb/run-20260319_123456-abcdef/files"
    assert enriched["wandb_run_id"] == "run-20260319_123456-abcdef"
