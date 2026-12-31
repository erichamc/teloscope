# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil

import jax
import jax.numpy as jnp
import pytest

from biomarl.rewards import (
    RewardDefinition,
    RewardProvider,
    builtin_reward_registry,
    reward_provider_provenance,
)
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import load_training_artifact
from biomarl.utils.migrations import migrate_experiment_config


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "artifact_v1"


def _tree_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for child in sorted(item for item in path.rglob("*") if item.is_file()):
        digest.update(child.relative_to(path).as_posix().encode("utf-8"))
        digest.update(child.read_bytes())
    return digest.hexdigest()


def test_artifact_v1_fixture_migrates_in_memory_without_disk_changes():
    before = _tree_digest(FIXTURE)
    artifact = load_training_artifact(FIXTURE)
    after = _tree_digest(FIXTURE)

    assert before == after
    assert artifact.metadata["artifact_version"] == "1.0"
    assert artifact.experiment_config.schema_version == 2
    assert tuple(artifact.experiment_config.types) == ("A", "B")
    assert artifact.experiment_config.rewards.terms["proliferation"].scope == "global"
    assert tuple(artifact.experiment_config.rewards.terms) == (
        "survival",
        "count_ratio_historical_label",
        "population_correlation",
        "proliferation",
    )
    assert artifact.training_config.wandb_tags == ("legacy", "fixture")
    assert artifact.training_config.value_norm_algorithm == "raw_moments"
    assert artifact.training_config.global_credit_mode == "env_shared"
    assert artifact.training_config.agent_global_critic_input_profile == "existing"
    assert artifact.training_config.individual_critic_input_profile == "existing"
    assert float(artifact.params_by_type["A"]["params"]["kernel"][0]) == 1.0
    assert float(artifact.params_by_type["B"]["params"]["kernel"][0]) == 2.0
    assert tuple(artifact.metrics["metrics_time_env"]) == (
        "reward",
        "reward_term/survival",
    )
    assert artifact.compatibility.inspect is True
    assert artifact.compatibility.reconstruct is True
    assert artifact.compatibility.replay is True
    assert artifact.compatibility.resume is False
    env = BioMAREnv(artifact.experiment_config)
    _, state = env.reset(jax.random.PRNGKey(0))
    rewards, _terms, global_reward, _global_terms = env._compute_reward_streams(state)
    assert tuple(rewards) == tuple(env.agents)
    assert jnp.isfinite(global_reward)
    with pytest.raises(RuntimeError, match="optimizer checkpoint"):
        artifact.require("resume")


def test_unknown_future_artifact_version_fails_without_mutating_input():
    raw = {"types": {"A": {"name": "A", "max_agents": 1}}}
    snapshot = json.dumps(raw, sort_keys=True)
    with pytest.raises(ValueError, match="Unsupported artifact version"):
        migrate_experiment_config(raw, artifact_version="99.0")
    assert json.dumps(raw, sort_keys=True) == snapshot


@dataclass(frozen=True)
class _Params:
    scale: float


def _handler(term, signals, types):
    del term, signals, types
    return jnp.asarray(0.0)


def test_external_artifact_inspection_does_not_import_or_require_provider(
    tmp_path,
    monkeypatch,
):
    artifact_dir = tmp_path / "external"
    shutil.copytree(FIXTURE, artifact_dir)
    metadata_path = artifact_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["artifact_version"] = "2.0"
    metadata["experiment_schema_version"] = 2
    metadata.pop("checkpoint", None)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    experiment_path = artifact_dir / "configs" / "experiment.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment["schema_version"] = 2
    experiment["rewards"] = {
        "providers": ["outside"],
        "terms": {
            "external_metric": {
                "kind": "outside.metric",
                "scope": "global",
                "params": {"scale": 2.0},
            }
        },
    }
    experiment_path.write_text(json.dumps(experiment), encoding="utf-8")

    monkeypatch.setattr("biomarl.utils.io.available_reward_providers", lambda: ())
    inspected = load_training_artifact(artifact_dir, load_params=False)
    assert inspected.compatibility.inspect is True
    assert inspected.compatibility.reconstruct is False
    with pytest.raises(RuntimeError, match="missing reward provider.*outside"):
        inspected.require("replay")

    definition = RewardDefinition(
        kind="outside.metric",
        provider="outside",
        supported_scopes=frozenset({"global"}),
        global_handler=_handler,
        parameter_type=_Params,
    )
    registry = builtin_reward_registry.extend(
        RewardProvider(name="outside", definitions=(definition,), version="1.0.0")
    )
    unverifiable = load_training_artifact(
        artifact_dir,
        load_params=False,
        reward_registry=registry,
    )
    assert unverifiable.compatibility.reconstruct is False
    assert "no recorded implementation identity" in unverifiable.compatibility.reasons["reconstruct"]

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["providers"] = [reward_provider_provenance(registry.providers["outside"])]
    metadata["reward_definitions"] = [
        {
            "instance": "external_metric",
            "kind": "outside.metric",
            "provider": "outside",
            "provider_api_version": 1,
            "semantic_version": "1",
        }
    ]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    reconstructable = load_training_artifact(
        artifact_dir,
        load_params=False,
        reward_registry=registry,
    )
    assert reconstructable.compatibility.reconstruct is True
    assert reconstructable.compatibility.replay is True

    metadata["providers"][0]["implementation_digest"] = "sha256:different"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    incompatible = load_training_artifact(
        artifact_dir,
        load_params=False,
        reward_registry=registry,
    )
    assert incompatible.compatibility.replay is False
    assert "implementation digest mismatch" in incompatible.compatibility.reasons["replay"]


@pytest.mark.parametrize(("policy", "algorithm", "unsupported"), [
    ("generic", "grpo", "resume"),
    ("biopolicy", "mappo", "replay"),
])
def test_retired_training_paths_remain_identifiable(tmp_path, policy, algorithm, unsupported):
    path = tmp_path / "artifact"
    shutil.copytree(FIXTURE, path)
    metadata_path = path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata.setdefault("extra", {})["policy"] = {"kind": policy}
    metadata_path.write_text(json.dumps(metadata))
    if algorithm == "grpo":
        (path / "configs/training.json").write_text(json.dumps({
            "algorithm": "grpo", "group_size": 4,
        }))

    artifact = load_training_artifact(path)
    artifact.require("inspect")
    assert artifact.training_config.algorithm == algorithm
    assert artifact.params_by_type
    if algorithm == "grpo":
        assert artifact.training_config.group_size == 4
    with pytest.raises(RuntimeError, match="recorded framework revision"):
        artifact.require(unsupported)
