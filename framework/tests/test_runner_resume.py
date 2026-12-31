# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from omegaconf import OmegaConf

from biomarl import runner
from biomarl.config.runner_validation import compose_and_validate_runner_config
from biomarl.rewards.registry import builtin_reward_registry
from biomarl.train import loggers
from biomarl.train.mappo import MAPPOConfig
from biomarl.utils.io import create_training_artifact, load_training_artifact
from biomarl.utils.training_resume import load_resume_artifact, restore_runner

from .test_mappo_training import _build_minimal_env_with_terms, _small_generic_policy


POLICY = {"kind": "generic", "params": {}}


def _assert_close(left, right):
    left_leaves = jax.tree_util.tree_leaves(left)
    right_leaves = jax.tree_util.tree_leaves(right)
    assert len(left_leaves) == len(right_leaves)
    for a, b in zip(left_leaves, right_leaves):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=2e-6, atol=1e-7)


@pytest.fixture(scope="module")
def saved_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("resume-mappo")
    env, experiment = _build_minimal_env_with_terms()
    config = MAPPOConfig(
        num_envs=1, horizon=3, epochs=1, minibatch_size=3,
        global_critic_hidden=(8,), policy_ctor=_small_generic_policy,
        seed=3, donate_env_state=False,
    )
    config.learning_rate_schedule = {"kind": "linear", "end": 1e-5}
    config.entropy_coef_schedule = {"kind": "linear", "end": 0.0}
    compiled = runner.build_mappo_runner(
        env, experiment, steps=3, config=config, rng_key=jax.random.PRNGKey(3),
        log_callback=None, log_seed=None,
    )
    state, metrics, params = compiled.run_steps(compiled.initial_state, 1)
    outputs = {
        "metrics_time_env": metrics, "params_by_type": params,
        "updates_completed": 1, "runner_state": state,
        "train_state_by_type": state[0],
        "checkpoint_state": compiled.checkpoint_state(state),
        "trainer_metadata": dict(compiled.trainer_metadata),
    }
    artifact = create_training_artifact(
        artifact_root=root, env_adapter=env, experiment_config=experiment,
        training_config=replace(config, policy_ctor=None), training_outputs=outputs,
        run_id="interrupted", extra_metadata={"policy": POLICY, "run": {"steps": 3}},
    )
    return SimpleNamespace(
        root=root, env=env, experiment=experiment, config=config, compiled=compiled,
        state=state, metrics=metrics, outputs=outputs, artifact=artifact,
    )


def _load(saved, **overrides):
    args = dict(
        experiment=saved.experiment, training=saved.config, policy=POLICY,
        steps=3, reward_registry=builtin_reward_registry,
    )
    args.update(overrides)
    return load_resume_artifact(saved.artifact.path, **args)


@pytest.mark.parametrize("interval", [None, 1])
def test_runner_resume_matches_uninterrupted_training(saved_run, monkeypatch, tmp_path, interval):
    saved = saved_run
    source_before = {
        path.relative_to(saved.artifact.path): path.read_bytes()
        for path in saved.artifact.path.rglob("*") if path.is_file()
    }
    logged_steps = []

    class FakeWandb:
        run_dir = None

        def __init__(self, **kwargs):
            pass

        def ensure_series_metrics(self, *args, **kwargs):
            pass

        def log_scalars(self, step, scalars):
            if "performance/steps_per_second" not in scalars:
                logged_steps.append(step)

        def close(self):
            pass

    run = runner.RunSection(
        steps=3, seed=3, resume=str(saved.artifact.path), instance_id="interrupted",
        artifact_root=str(tmp_path), checkpoint_interval=interval,
    )
    if interval == 1:
        # Reusing the original launch config after a second interruption can
        # refer to an older ancestor's ID, rather than the direct source ID.
        run.instance_id = "already-used-ancestor"
        runner.reserve_training_artifact(
            artifact_root=tmp_path / ".run-claims", run_id=run.instance_id,
        )
    ctx = runner.RunnerContext(
        run=run, logging=runner.LoggingSection(), compute=runner.ComputeSection(),
        policy=runner.PolicySection(**POLICY), training_overrides={},
        experiment=saved.experiment, experiment_choice=None, experiment_source=None,
        hydra_cfg=OmegaConf.create({}),
    )
    monkeypatch.setattr(runner, "_build_runner_context", lambda cfg: ctx)
    monkeypatch.setattr(runner, "build_training_config", lambda ctx: replace(
        saved.config, log_to_wandb=True, log_flush_interval=1,
    ))
    monkeypatch.setattr(loggers, "WandbLogger", FakeWandb)
    result = runner.run_experiment(OmegaConf.create({}))
    resumed = load_training_artifact(result["artifact_dir"], load_train_state=True)
    full_state, full_metrics, full_params = saved.compiled.run_steps(saved.compiled.initial_state, 3)
    _assert_close(resumed.checkpoint_state, saved.compiled.checkpoint_state(full_state))
    _assert_close(resumed.params_by_type, full_params)
    _assert_close(resumed.metrics["metrics_time_env"], full_metrics)
    _assert_close({k: v[:1] for k, v in resumed.metrics["metrics_time_env"].items()}, saved.metrics)
    assert logged_steps == [2, 3]
    assert resumed.metadata["training"]["num_updates"] == 3
    assert resumed.metadata["checkpoint"]["step"] == 3
    assert resumed.metadata["extra"]["resume"]["rng_restored"] is True
    assert result["resume"]["updates_completed"] == 1
    assert Path(result["artifact_dir"]) != saved.artifact.path
    assert result["run_id"] != "interrupted"
    assert result["run_id"] != "already-used-ancestor"
    assert source_before == {
        path.relative_to(saved.artifact.path): path.read_bytes()
        for path in saved.artifact.path.rglob("*") if path.is_file()
    }


def test_legacy_mappo_resume_restores_optimizer_and_count(saved_run, tmp_path):
    saved = saved_run
    outputs = dict(saved.outputs)
    outputs.pop("checkpoint_state")
    legacy = create_training_artifact(
        artifact_root=tmp_path, env_adapter=saved.env,
        experiment_config=saved.experiment, training_config=replace(saved.config, policy_ctor=None),
        training_outputs=outputs, run_id="legacy",
        extra_metadata={"policy": POLICY, "run": {"steps": 3}},
    )
    loaded = _load(replace_saved(saved, artifact=legacy))
    with pytest.warns(UserWarning, match="no RNG state"):
        state, history = restore_runner(saved.compiled, loaded)
    _assert_close(state[0], saved.state[0])
    _assert_close(state[4], saved.state[4])
    assert int(state[5]) == 1
    _assert_close(history, saved.metrics)
    final, metrics, _ = saved.compiled.run_steps(state, 2)
    assert int(final[5]) == 3
    assert metrics["reward"].shape[0] == 2


def replace_saved(saved, **kwargs):
    return SimpleNamespace(**(vars(saved) | kwargs))


def test_resume_rejects_scientific_and_schedule_changes(saved_run):
    saved = saved_run
    with pytest.raises(ValueError, match="training configuration differs: learning_rate"):
        _load(saved, training=replace(saved.config, learning_rate=0.5))
    with pytest.raises(ValueError, match="original total run.steps"):
        _load(saved, steps=4)
    with pytest.raises(ValueError, match="policy configuration differs"):
        _load(saved, policy={"kind": "generic", "params": {"policy_hidden": [3]}})
    experiment = deepcopy(saved.experiment)
    experiment.types["A"].max_agents += 1
    with pytest.raises(ValueError, match="experiment configuration"):
        _load(saved, experiment=experiment)


def test_resume_accepts_trainer_algorithm_spelling(saved_run, monkeypatch):
    import biomarl.utils.training_resume as module
    saved = saved_run
    config = replace(saved.config, algorithm=f" {saved.config.algorithm.upper()} ")
    artifact = replace(_load(saved), training_config=config)
    monkeypatch.setattr(module, "load_training_artifact", lambda *args, **kwargs: artifact)
    loaded = _load(saved, training=config)
    state, metrics = restore_runner(saved.compiled, loaded)
    _assert_close(saved.compiled.checkpoint_state(state), saved.compiled.checkpoint_state(saved.state))
    _assert_close(metrics, saved.metrics)


def test_resume_rejects_invalid_artifact_evidence(saved_run, monkeypatch):
    import biomarl.utils.training_resume as module
    saved = saved_run
    artifact = _load(saved)
    metadata = deepcopy(artifact.metadata)
    metadata["checkpoint"]["step"] = 3
    monkeypatch.setattr(module, "load_training_artifact", lambda *args, **kwargs: replace(artifact, metadata=metadata))
    with pytest.raises(ValueError, match="already completed"):
        _load(saved)
    metadata["checkpoint"]["step"] = 2
    with pytest.raises(ValueError, match="update counts disagree"):
        _load(saved)
    monkeypatch.setattr(module, "load_training_artifact", lambda *args, **kwargs: replace(artifact, metrics={}))
    with pytest.raises(ValueError, match="missing .* history"):
        _load(saved)


def test_resume_code_change_requires_explicit_override(saved_run, tmp_path):
    import shutil
    saved = saved_run
    copied = tmp_path / "copied"
    shutil.copytree(saved.artifact.path, copied)
    metadata_path = copied / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["provenance"]["framework"]["package_digest"] = "sha256:older-code"
    metadata_path.write_text(json.dumps(metadata))
    moved = replace_saved(saved, artifact=replace(saved.artifact, path=copied))
    with pytest.raises(RuntimeError, match="run.resume_allow_code_change=true"):
        _load(moved)
    with pytest.warns(UserWarning, match="changed BioMARL"):
        artifact = _load(moved, allow_code_change=True)
    artifact.require("resume")


def test_resume_requires_checkpoint(saved_run, tmp_path):
    import shutil
    saved = saved_run
    copied = tmp_path / "no-checkpoint"
    shutil.copytree(saved.artifact.path, copied)
    metadata_path = copied / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.pop("checkpoint")
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(RuntimeError, match="optimizer checkpoint"):
        _load(replace_saved(saved, artifact=replace(saved.artifact, path=copied)))


def test_interrupted_checkpoint_publication_preserves_resume(saved_run, tmp_path, monkeypatch):
    import biomarl.utils.io as io
    saved = saved_run
    kwargs = dict(
        artifact_root=tmp_path, env_adapter=saved.env,
        experiment_config=saved.experiment, training_config=replace(saved.config, policy_ctor=None),
        run_id="interrupted-save", extra_metadata={"policy": POLICY, "run": {"steps": 3}},
    )
    first = create_training_artifact(**kwargs, training_outputs=saved.outputs)
    metadata_before = (first.path / "metadata.json").read_bytes()
    state, second_metrics, params = saved.compiled.run_steps(saved.state, 1)
    accumulated = runner._append_metrics_series(saved.metrics, second_metrics)
    outputs = dict(saved.outputs, updates_completed=2, params_by_type=params,
                   checkpoint_state=saved.compiled.checkpoint_state(state),
                   metrics_time_env=accumulated)
    original_replace = io.os.replace

    def fail_metadata(source, target):
        if Path(target).name == "metadata.json":
            raise OSError("interrupted before metadata publication")
        return original_replace(source, target)

    monkeypatch.setattr(io.os, "replace", fail_metadata)
    with pytest.raises(OSError, match="interrupted before metadata"):
        create_training_artifact(**kwargs, training_outputs=outputs, owner_token=first.owner_token)
    assert (first.path / "metadata.json").read_bytes() == metadata_before
    assert (first.path / "checkpoints" / "step_00000001").is_dir()
    assert (first.path / "checkpoints" / "step_00000002").is_dir()
    artifact = _load(replace_saved(saved, artifact=first))
    restored, history = restore_runner(saved.compiled, artifact)
    _assert_close(saved.compiled.checkpoint_state(restored), saved.compiled.checkpoint_state(saved.state))
    _assert_close(history, saved.metrics)


@pytest.mark.parametrize("tree", ["configs", "biomarl/conf"])
def test_resume_hydra_config_parity(tree):
    root = Path(__file__).resolve().parents[1]
    validated = compose_and_validate_runner_config(
        ["experiment=core_0d_minimal", "logging=off", "run.resume=/tmp/interrupted"],
        config_dir=root / tree,
    )
    assert validated.run.resume == "/tmp/interrupted"
    assert not validated.run.resume_allow_code_change
    assert runner._convert_run_section(validated.cfg.run).resume == "/tmp/interrupted"


@pytest.mark.parametrize("options,match", [
    ({"resume": True}, "artifact directory path"),
    ({"resume": " "}, "artifact directory path"),
    ({"resume_allow_code_change": True}, "requires run.resume"),
    ({"resume": "/tmp/artifact", "seeds": [1, 2]}, "single seed"),
])
def test_resume_invalid_options(options, match):
    from biomarl.config.runner_validation import RunSection
    for schema in (RunSection, runner.RunSection):
        with pytest.raises(ValueError, match=match):
            schema(**options)


def test_resume_override_survives_resolved_runner_file(tmp_path):
    path = tmp_path / "runner.yaml"
    OmegaConf.save(OmegaConf.create({"run": {"steps": 1024, "seed": 7}}), path)
    loaded = runner._load_resolved_runner_config(OmegaConf.create({
        "runner_config_file": str(path),
        "run": {"steps": 128, "seed": 0, "resume": "/tmp/interrupted", "resume_allow_code_change": True},
    }))
    assert loaded.run.steps == 1024
    assert loaded.run.seed == 7
    assert loaded.run.resume == "/tmp/interrupted"
    assert loaded.run.resume_allow_code_change is True


def test_resume_normal_hydra_config_after_interruption(tmp_path, monkeypatch):
    from hydra import compose, initialize_config_module
    with initialize_config_module(config_module="biomarl.conf", version_base=None):
        cfg = compose(config_name="runner", overrides=[
            "experiment=core_0d_minimal", "logging=off", "run.steps=2",
            "run.seed=3", "run.instance_id=hydra-interrupted",
            f"run.artifact_root={tmp_path}", "run.checkpoint_interval=1",
            "compute.num_envs=1", "training.horizon=2", "training.epochs=1",
            "training.minibatch_size=4", "training.global_critic_hidden=[8]",
            "experiment.types.cell.actions.proliferation.enabled=true",
        ])
    real_save = runner.create_training_artifact

    def interrupt_after_checkpoint(**kwargs):
        real_save(**kwargs)
        raise RuntimeError("simulated training interruption")

    monkeypatch.setattr(runner, "create_training_artifact", interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match="simulated training interruption"):
        runner.run_experiment(cfg)
    source = tmp_path / "hydra-interrupted"
    assert json.loads((source / "metadata.json").read_text())["checkpoint"]["step"] == 1
    monkeypatch.setattr(runner, "create_training_artifact", real_save)
    cfg.run.resume = str(source)
    cfg.run.checkpoint_interval = None
    result = runner.run_experiment(cfg)
    artifact = load_training_artifact(result["artifact_dir"], load_train_state=True)
    assert artifact.metadata["checkpoint"]["step"] == 2
    assert artifact.metrics["metrics_time_env"]["reward"].shape[0] == 2
    assert artifact.metadata["extra"]["resume"]["updates_completed"] == 1
