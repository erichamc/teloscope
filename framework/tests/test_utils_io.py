# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import json
import zipfile
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import jax
import jax.numpy as jnp
import optax
import pytest
from flax.core import freeze
from flax.training import train_state as flax_train_state
from flax import serialization as flax_serialization

from biomarl.config.schemas import AgentTypeCfg, ExperimentCfg, RewardsCfg, RewardsTermCfg
from biomarl.envs.adapter.marl_env import PopulationFeatureLayout, PopulationSharedFeatureLayout
from biomarl.train.mappo import MAPPOConfig
import biomarl.utils.io as io_module
from biomarl.utils.io import (
    ARTIFACT_OWNER_FILE,
    RewardSummary,
    compute_reward_summary,
    create_training_artifact,
    generate_run_id,
    load_training_artifact,
    GLOBAL_TRAIN_STATE_KEY,
    reserve_training_artifact,
)
from biomarl.workspace import digest_path, runtime_source_digest


class _DummyEnvAdapter:
    def __init__(self):
        self.types = ("colony",)
        self.population_feature_dim = 8
        self._layout = PopulationFeatureLayout(
            count_index=0,
            mean_block=(1, 3),
            var_block=(3, 5),
            initial_count_index=None,
            features=(("alive", 1, 2), ("sec", 2, 3)),
            feat_len=2,
        )
        self._shared_layout = PopulationSharedFeatureLayout(
            start_index=5,
            stop_index=8,
            features=(
                ("field_mean:chemo", 5, 6),
                ("field_efflux:chemo", 6, 7),
                ("field_decay:chemo", 7, 8),
            ),
        )

    def population_feature_layout(self, type_name: str) -> PopulationFeatureLayout:
        if type_name != "colony":
            raise KeyError(type_name)
        return self._layout

    def population_shared_feature_layout(self) -> PopulationSharedFeatureLayout:
        return self._shared_layout


class _DummyBiophysicalEnvAdapter(_DummyEnvAdapter):
    def biophysical_resolution_metadata(self) -> Dict[str, Any]:
        return {
            "material_unit": 5.0,
            "distance_unit": 2.0,
            "types": {
                "colony": {
                    "production_cap": 3.0,
                    "decay_cap": 4.0,
                "secreted_release_cap": 2.0,
                "endocytosis_cap": 1.0,
                "velocity_cap": 0.5,
                "cell_radius": 1.25,
                }
            },
            "constraints": [
                {
                    "index": 0,
                    "scope": "global",
                    "type": None,
                    "category": "production",
                    "value": 1.0e6,
                    "unit": "molecule/hour",
                    "applied_types": ["colony"],
                    "anchored_unit": "material_unit",
                    "anchor_type": "colony",
                }
            ],
        }


class _DummyOrderedEnvAdapter:
    def __init__(self):
        self.types = ("SC", "A", "B")
        self.population_feature_dim = 0


def _build_train_state(params):
    tx = optax.adam(1e-3)
    return flax_train_state.TrainState.create(
        apply_fn=lambda params, x: x,
        params=params,
        tx=tx,
    )


def test_compute_reward_summary_handles_single_env():
    rewards = np.array([[[1.5]], [[2.0]]], dtype=np.float32)
    summary = compute_reward_summary(rewards)
    assert isinstance(summary, RewardSummary)
    assert summary.mean == pytest.approx(2.0)
    assert summary.ci_lower == pytest.approx(2.0)
    assert summary.ci_upper == pytest.approx(2.0)
    assert summary.num_envs == 1
    assert summary.num_types == 1
    assert summary.num_updates == 2


def test_create_and_load_training_artifact_roundtrip(tmp_path):
    exp_cfg = ExperimentCfg(
        types={"colony": AgentTypeCfg(name="colony", max_agents=4)},
        rewards=RewardsCfg(
            terms={
                "zero_bistable_control": RewardsTermCfg(
                    weight=1.0,
                    threshold={"colony": 1.0},
                    target={"colony": 3.0},
                    scope="global",
                )
            }
        ),
    )
    train_cfg = MAPPOConfig(
        num_envs=2,
        horizon=4,
        global_credit_mode="agent_conditioned",
        agent_global_critic_hidden=(17, 9),
    )

    params = {"colony": freeze({"dense": {"kernel": jnp.ones((2, 2)), "bias": jnp.zeros((2,))}})}
    global_params = freeze({"dense": {"kernel": jnp.full((3, 1), 2.0), "bias": jnp.ones((1,))}})
    train_state = {"colony": _build_train_state(params["colony"])}
    global_train_state = _build_train_state(global_params)

    metrics_time_env = {
        "reward": jnp.array(
            [
                [[1.0], [2.0]],
                [[1.5], [2.5]],
            ],
            dtype=jnp.float32,
        )
    }

    initial_alive_mask = jnp.array(
        [
            [True, False, False, False],
            [True, True, False, False],
        ],
        dtype=jnp.bool_,
    )
    runner_state = (
        None,
        SimpleNamespace(initial_alive={"colony": initial_alive_mask}),
        None,
        None,
        global_train_state,
    )

    training_outputs = {
        "params_by_type": params,
        "train_state_by_type": train_state,
        "metrics_time_env": metrics_time_env,
        "log_dir": "runs/tensorboard/test-run",
        "updates_completed": 2,
        "runner_state": runner_state,
    }

    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs=training_outputs,
        run_id="roundtrip",
    )

    artifact_dir = artifact.path
    assert (artifact_dir / "metadata.json").exists()
    assert (artifact_dir / "configs" / "experiment.json").exists()
    assert (artifact_dir / "configs" / "training.json").exists()
    assert (artifact_dir / "metrics" / "metrics_time_env.npz").exists()
    assert (artifact_dir / "params" / "colony_params.npz").exists()
    assert (artifact_dir / "checkpoints").exists()

    loaded = load_training_artifact(artifact_dir, load_params=True, load_train_state=True)
    assert loaded.experiment_config.types["colony"].max_agents == 4
    assert loaded.training_config.num_envs == 2
    assert loaded.training_config.global_credit_mode == "agent_conditioned"
    assert loaded.training_config.agent_global_critic_hidden == [17, 9]
    assert loaded.training_config.agent_global_critic_input_profile == "existing"
    assert loaded.training_config.individual_critic_input_profile == "existing"
    assert loaded.params_by_type is not None
    assert "colony" in loaded.params_by_type
    assert loaded.metrics["metrics_time_env"]["reward"].shape == (2, 2, 1)

    reward_summary = loaded.reward_summary
    assert reward_summary is not None
    assert reward_summary.mean == pytest.approx(2.0)
    assert reward_summary.ci_lower < reward_summary.ci_upper

    assert loaded.train_state_state_dict is not None
    restored_state = loaded.train_state_state_dict["colony"]
    template = _build_train_state(params["colony"])
    hydrated = flax_serialization.from_state_dict(template, restored_state)
    restored_leaves = jax.tree_util.tree_leaves(hydrated.params)
    expected_leaves = jax.tree_util.tree_leaves(params["colony"])
    for restored, expected in zip(restored_leaves, expected_leaves):
        np.testing.assert_allclose(restored, expected)

    global_state_dict = loaded.train_state_state_dict[GLOBAL_TRAIN_STATE_KEY]
    global_template = _build_train_state(global_params)
    hydrated_global = flax_serialization.from_state_dict(global_template, global_state_dict)
    restored_global = jax.tree_util.tree_leaves(hydrated_global.params)
    expected_global = jax.tree_util.tree_leaves(global_params)
    for restored, expected in zip(restored_global, expected_global):
        np.testing.assert_allclose(restored, expected)

    training_json_path = artifact_dir / "configs" / "training.json"
    training_json = json.loads(training_json_path.read_text())
    training_json["wandb_config"] = None
    training_json_path.write_text(json.dumps(training_json))
    loaded_without_wandb_config = load_training_artifact(
        artifact_dir,
        load_params=False,
        load_train_state=False,
    )
    assert loaded_without_wandb_config.training_config.wandb_config is None

    metadata_path = artifact_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    initial_meta = metadata["environment"]["initial_alive"]
    colony_meta = initial_meta["colony"]
    assert colony_meta["counts"] == [1, 2]
    assert colony_meta["capacity"] == 4
    assert colony_meta["fractions"] == pytest.approx([0.25, 0.5])
    zero_meta = colony_meta["zero_bistable"]
    assert zero_meta["threshold"] == pytest.approx(1.0)
    assert zero_meta["target"] == pytest.approx(3.0)
    assert zero_meta["target_is_zero"] == [True, False]
    assert zero_meta["effective_targets"][0] == pytest.approx(0.0)
    assert zero_meta["effective_targets"][1] == pytest.approx(3.0)
    population_meta = metadata["environment"].get("population_features")
    assert population_meta is not None
    assert population_meta["dimension"] == 8
    layout_meta = population_meta["layout"]["colony"]
    assert layout_meta["mean_block"] == [1, 3]
    assert layout_meta["var_block"] == [3, 5]
    feature_names = {entry["name"] for entry in layout_meta["features"]}
    assert {"alive", "sec"}.issubset(feature_names)
    shared_meta = population_meta["shared_layout"]
    assert shared_meta["start_index"] == 5
    assert shared_meta["stop_index"] == 8
    shared_names = {entry["name"] for entry in shared_meta["features"]}
    assert {"field_mean:chemo", "field_efflux:chemo", "field_decay:chemo"} == shared_names


def test_training_artifact_preserves_environment_type_order(tmp_path):
    exp_cfg = ExperimentCfg(
        types={
            "SC": AgentTypeCfg(name="SC", max_agents=3),
            "A": AgentTypeCfg(name="A", max_agents=4),
            "B": AgentTypeCfg(name="B", max_agents=5),
        },
    )
    train_cfg = MAPPOConfig(num_envs=1, horizon=2)
    params = {
        type_name: freeze({"dense": {"kernel": jnp.ones((1, 1)), "bias": jnp.zeros((1,))}})
        for type_name in ("SC", "A", "B")
    }
    training_outputs = {
        "params_by_type": params,
        "metrics_time_env": {"reward": jnp.zeros((1, 1, 3), dtype=jnp.float32)},
        "updates_completed": 1,
    }

    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyOrderedEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs=training_outputs,
        run_id="ordered",
        save_train_state=False,
    )

    metadata_path = artifact.path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["environment"]["type_order"] == ["SC", "A", "B"]

    # Simulate a legacy or externally rewritten config whose JSON object keys
    # were sorted alphabetically. The explicit metadata order is the source of
    # truth because policy population features depend on this order.
    experiment_path = artifact.path / "configs" / "experiment.json"
    experiment_data = json.loads(experiment_path.read_text())
    experiment_data["types"] = {key: experiment_data["types"][key] for key in sorted(experiment_data["types"])}
    experiment_path.write_text(json.dumps(experiment_data, indent=2), encoding="utf-8")

    loaded = load_training_artifact(artifact.path, load_params=False, load_train_state=False)
    assert list(loaded.experiment_config.types.keys()) == ["SC", "A", "B"]


def test_create_training_artifact_writes_compressed_metrics_npz(tmp_path):
    exp_cfg = ExperimentCfg(types={"colony": AgentTypeCfg(name="colony", max_agents=4)})
    train_cfg = MAPPOConfig(num_envs=2, horizon=4)
    params = {"colony": freeze({"dense": {"kernel": jnp.ones((2, 2)), "bias": jnp.zeros((2,))}})}
    train_state = {"colony": _build_train_state(params["colony"])}
    metrics_time_env = {
        "reward": jnp.zeros((8, 4, 1), dtype=jnp.float32),
        "alive_agents": jnp.ones((8, 4, 1), dtype=jnp.float32),
    }

    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={
            "params_by_type": params,
            "train_state_by_type": train_state,
            "metrics_time_env": metrics_time_env,
            "updates_completed": 8,
        },
        run_id="compressed-metrics",
    )

    metrics_path = artifact.path / "metrics" / "metrics_time_env.npz"
    with zipfile.ZipFile(metrics_path) as archive:
        infos = archive.infolist()
    assert infos
    assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in infos)


def test_create_training_artifact_persists_resolved_biophysics_metadata(tmp_path):
    exp_cfg = ExperimentCfg(types={"colony": AgentTypeCfg(name="colony", max_agents=4)})
    train_cfg = MAPPOConfig(num_envs=1, horizon=2)
    params = {"colony": freeze({"dense": {"kernel": jnp.ones((2, 2)), "bias": jnp.zeros((2,))}})}
    train_state = {"colony": _build_train_state(params["colony"])}

    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyBiophysicalEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={
            "params_by_type": params,
            "train_state_by_type": train_state,
            "metrics_time_env": {"reward": jnp.zeros((2, 1, 1), dtype=jnp.float32)},
            "updates_completed": 2,
        },
        run_id="biophysics",
        extra_metadata={"note": "kept"},
    )

    metadata = json.loads((artifact.path / "metadata.json").read_text())
    extra = metadata["extra"]
    assert extra["note"] == "kept"
    resolved = extra["biophysics"]["resolved"]
    assert resolved["material_unit"] == pytest.approx(5.0)
    assert resolved["distance_unit"] == pytest.approx(2.0)
    assert resolved["types"]["colony"]["production_cap"] == pytest.approx(3.0)
    assert resolved["types"]["colony"]["cell_radius"] == pytest.approx(1.25)
    assert resolved["constraints"][0]["anchored_unit"] == "material_unit"
    units = metadata["environment"]["biophysical_units"]
    assert units["time"]["step_unit"] == "hour"
    assert units["state_quantities"]["material_amount"]["numeric_to_real_multiplier"] == pytest.approx(5.0)
    assert units["state_quantities"]["cell_radius"]["numeric_to_real_multiplier"] == pytest.approx(2.0)
    assert units["action_families"]["production"]["real_unit"] == "molecule/hour"
    assert units["action_families"]["velocity"]["real_unit"] == "micron/hour"


def test_create_training_artifact_keeps_only_latest_checkpoint_by_default(tmp_path):
    exp_cfg = ExperimentCfg(types={"colony": AgentTypeCfg(name="colony", max_agents=4)})
    train_cfg = MAPPOConfig(num_envs=1, horizon=2)
    params = {"colony": freeze({"dense": {"kernel": jnp.ones((2, 2)), "bias": jnp.zeros((2,))}})}
    train_state = {"colony": _build_train_state(params["colony"])}
    common_outputs = {
        "params_by_type": params,
        "train_state_by_type": train_state,
        "metrics_time_env": {"reward": jnp.zeros((2, 1, 1), dtype=jnp.float32)},
    }

    first_artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={**common_outputs, "updates_completed": 1},
        run_id="latest-only",
    )
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={**common_outputs, "updates_completed": 2},
        run_id="latest-only",
        owner_token=first_artifact.owner_token,
    )

    checkpoint_root = artifact.path / "checkpoints"
    checkpoint_dirs = sorted(path.name for path in checkpoint_root.iterdir() if path.is_dir())
    assert checkpoint_dirs == ["step_00000002"]

    loaded = load_training_artifact(artifact.path, load_params=False, load_train_state=True)
    assert loaded.train_state_state_dict is not None
    assert loaded.metadata["checkpoint"]["latest"] == "checkpoints/step_00000002"


def test_create_training_artifact_can_keep_all_checkpoints_when_requested(tmp_path):
    exp_cfg = ExperimentCfg(types={"colony": AgentTypeCfg(name="colony", max_agents=4)})
    train_cfg = MAPPOConfig(num_envs=1, horizon=2)
    params = {"colony": freeze({"dense": {"kernel": jnp.ones((2, 2)), "bias": jnp.zeros((2,))}})}
    train_state = {"colony": _build_train_state(params["colony"])}
    common_outputs = {
        "params_by_type": params,
        "train_state_by_type": train_state,
        "metrics_time_env": {"reward": jnp.zeros((2, 1, 1), dtype=jnp.float32)},
    }

    first_artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={**common_outputs, "updates_completed": 1},
        run_id="keep-all",
        keep_all_checkpoints=True,
    )
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={**common_outputs, "updates_completed": 2},
        run_id="keep-all",
        keep_all_checkpoints=True,
        owner_token=first_artifact.owner_token,
    )

    checkpoint_root = artifact.path / "checkpoints"
    checkpoint_dirs = sorted(path.name for path in checkpoint_root.iterdir() if path.is_dir())
    assert checkpoint_dirs == ["step_00000001", "step_00000002"]


def test_artifact_reservation_is_exclusive_and_owner_authenticated(tmp_path):
    reservation = reserve_training_artifact(artifact_root=tmp_path, run_id="owned-run")

    assert reservation.path == tmp_path / "owned-run"
    assert (reservation.path / ARTIFACT_OWNER_FILE).is_file()
    with pytest.raises(FileExistsError):
        reserve_training_artifact(artifact_root=tmp_path, run_id="owned-run")

    exp_cfg = ExperimentCfg(types={"colony": AgentTypeCfg(name="colony", max_agents=1)})
    outputs = {
        "params_by_type": {"colony": freeze({"value": jnp.ones((1,))})},
        "metrics_time_env": {"reward": jnp.zeros((1, 1, 1))},
    }
    kwargs = {
        "artifact_root": tmp_path,
        "env_adapter": _DummyEnvAdapter(),
        "experiment_config": exp_cfg,
        "training_config": MAPPOConfig(num_envs=1, horizon=1),
        "training_outputs": outputs,
        "run_id": "owned-run",
        "save_train_state": False,
    }
    with pytest.raises(PermissionError):
        create_training_artifact(**kwargs, owner_token="another-writer")

    artifact = create_training_artifact(**kwargs, owner_token=reservation.owner_token)
    assert artifact.owner_token == reservation.owner_token


def test_run_ids_are_safe_and_collision_resistant():
    first = generate_run_id("cell competition")
    second = generate_run_id("cell competition")

    assert first.startswith("cell-competition-")
    assert second.startswith("cell-competition-")
    assert first != second
    assert "/" not in first


def test_runtime_provenance_uses_matching_framework_lock_without_git(monkeypatch, tmp_path):
    framework = tmp_path / "framework"
    (framework / "biomarl").mkdir(parents=True)
    (framework / "biomarl" / "runtime.py").write_text("VALUE = 1\n")
    (framework / "pyproject.toml").write_text(
        '[project]\nname = "biomarl"\nversion = "0.5.0"\n'
    )
    framework_digest = runtime_source_digest(framework)

    task = tmp_path / "task"
    (task / "data").mkdir(parents=True)
    source = task / "config.yaml"
    source.write_text("types: {}\n")
    (task / "task.yaml").write_text(
        """schema_version: 1
task:
  id: teloscope.example
  version: 0.1.0
package:
  distribution: teloscope-example
  import_package: teloscope_example
  providers: []
  hydra_choices: []
framework:
  distribution: biomarl
  requires: '>=0.5,<0.6'
  capabilities: []
data_manifest: data/manifest.yaml
"""
    )
    (task / "data" / "manifest.yaml").write_text(
        "schema_version: 1\ntask: teloscope.example\nassets: {}\n"
    )
    (task / "framework.lock.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "framework": {
                    "distribution": "biomarl",
                    "version": "0.5.0",
                    "repository": "https://example.test/biomarl.git",
                    "base_commit": "abc123",
                    "head_commit": "abc123",
                    "dirty": False,
                    "diff_digest": None,
                    "runtime_source_digest": framework_digest,
                },
                "capabilities": [],
            }
        )
    )
    monkeypatch.setenv("BIOMARL_FRAMEWORK_ROOT", str(framework))
    capsule_manifest = task / "capsule.json"
    capsule_manifest.write_text('{"schema_version": 1}\n', encoding="utf-8")
    resolved_config = task / "resolved_runner.yaml"
    resolved_config.write_text("run:\n  seed: 2\n", encoding="utf-8")
    monkeypatch.setenv("BIOMARL_CAPSULE_ROOT", str(task))
    monkeypatch.setenv("BIOMARL_CAPSULE_MANIFEST", str(capsule_manifest))
    monkeypatch.setenv("BIOMARL_CAPSULE_DIGEST", digest_path(capsule_manifest))
    monkeypatch.setenv("BIOMARL_CAPSULE_BUNDLE_DIGEST", "sha256:" + "a" * 64)
    monkeypatch.setenv("BIOMARL_CONFIG_PATH", str(resolved_config))
    monkeypatch.setenv("BIOMARL_CONFIG_DIGEST", digest_path(resolved_config))
    monkeypatch.setenv("BIOMARL_EXECUTED_CONFIG_DIGEST", "sha256:" + "b" * 64)
    monkeypatch.setenv("BIOMARL_ENVIRONMENT_ID", "env-example")

    provenance = io_module._runtime_source_provenance(  # type: ignore[attr-defined]
        loaded_experiment=SimpleNamespace(source_path=source, base_dir=task),
        framework_version="0.5.0",
    )

    assert provenance["framework"]["identity_source"] == "framework_lock"
    assert provenance["framework"]["head_commit"] == "abc123"
    assert provenance["framework"]["dirty"] is False
    assert provenance["framework"]["runtime_source_digest"] == framework_digest
    assert provenance["task"]["identity_source"] == "capsule_source_digest"
    assert provenance["task"]["dirty"] is None
    assert provenance["execution_capsule"] == {
        "root": str(task),
        "manifest_path": str(capsule_manifest),
        "manifest_digest": digest_path(capsule_manifest),
        "bundle_digest": "sha256:" + "a" * 64,
        "config_path": str(resolved_config),
        "config_digest": digest_path(resolved_config),
        "executed_config_digest": "sha256:" + "b" * 64,
        "environment_id": "env-example",
    }

    (task / "framework.lock.json").unlink()
    dev_provenance = io_module._runtime_source_provenance(  # type: ignore[attr-defined]
        loaded_experiment=SimpleNamespace(source_path=source, base_dir=task),
        framework_version="0.5.0",
    )

    assert dev_provenance["framework_lock"] is None
    assert dev_provenance["framework"]["identity_source"] == "runtime_source_digest"
    assert dev_provenance["framework"]["runtime_source_digest"] == framework_digest
    assert dev_provenance["execution_capsule"] == provenance["execution_capsule"]
