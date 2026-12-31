# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest
import yaml

from biomarl.task_assets import extract_frozen_params, resolve_task_asset
from biomarl.utils.init_params import load_init_params_for_type
from biomarl.workspace import digest_path, load_task_manifest


def test_minimal_frozen_params_load_identically_to_parent_artifact(tmp_path: Path) -> None:
    artifact = tmp_path / "parent"
    params = artifact / "params"
    params.mkdir(parents=True)
    np.savez(params / "A_params.npz", **{"Dense_0/kernel": np.arange(6).reshape(2, 3)})
    (artifact / "metadata.json").write_text(
        json.dumps(
            {
                "artifact_version": "2.0",
                "experiment_schema_version": 2,
                "run_id": "parent-run",
                "paths": {"params": "params"},
                "provenance": {"framework": {"runtime_source_digest": "sha256:abc"}},
            }
        )
    )
    extracted = tmp_path / "task" / "data" / "assets" / "frozen-a"
    record = extract_frozen_params(
        parent_artifact=artifact,
        destination=extracted,
        asset_id="frozen-a",
        parameter_types=["A"],
    )
    parent_params = load_init_params_for_type(
        target_type="A", init_params_path=str(artifact), init_params_type="A"
    )
    extracted_params = load_init_params_for_type(
        target_type="A", init_params_path=str(extracted), init_params_type="A"
    )
    parent_leaves = jax.tree_util.tree_leaves(parent_params)
    extracted_leaves = jax.tree_util.tree_leaves(extracted_params)
    assert len(parent_leaves) == len(extracted_leaves)
    for parent_leaf, extracted_leaf in zip(parent_leaves, extracted_leaves):
        np.testing.assert_array_equal(parent_leaf, extracted_leaf)
    assert record["parent"]["run_id"] == "parent-run"
    assert record["parameters"]["A"]["size"] == (extracted / "A_params.npz").stat().st_size


def test_task_asset_uri_and_legacy_alias_resolve_to_same_asset(tmp_path: Path) -> None:
    task = tmp_path / "task"
    asset = task / "data" / "assets" / "frozen-a"
    asset.mkdir(parents=True)
    (asset / "A_params.npz").write_bytes(b"params")
    asset_digest = digest_path(asset)
    (task / "data" / "manifest.yaml").write_text("schema_version: 1\nassets: {}\n")
    (task / "framework.lock.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "framework": {"distribution": "biomarl", "dirty": False},
                "capabilities": [],
            }
        )
    )
    legacy = "/old/workspace/artifacts/frozen-a"
    (task / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": {"id": "teloscope.asset_task", "version": "0.1.0"},
                "package": {
                    "distribution": "teloscope-asset-task",
                    "import_package": "asset_task",
                    "providers": ["teloscope.asset-task"],
                    "hydra_choices": [],
                },
                "framework": {
                    "distribution": "biomarl",
                    "requires": ">=0.5,<0.6",
                    "capabilities": [],
                },
                "data_manifest": "data/manifest.yaml",
                "assets": {
                    "frozen-a": {
                        "path": "data/assets/frozen-a",
                        "digest": asset_digest,
                        "source": {"artifact_id": "parent-run"},
                    }
                },
                "asset_aliases": {legacy: "frozen-a"},
            },
            sort_keys=False,
        )
    )
    by_uri = resolve_task_asset(
        "teloscope.asset-task://assets/frozen-a", task_root=task
    )
    by_alias = resolve_task_asset(legacy, task_root=task)
    assert by_uri is not None and by_alias is not None
    assert by_uri.path == by_alias.path == asset
    assert by_uri.digest == by_alias.digest == asset_digest


def test_task_manifest_rejects_provider_id_that_cannot_be_a_uri_scheme(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "manifest.yaml").write_text("schema_version: 1\nassets: {}\n")
    (tmp_path / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": {"id": "teloscope.example", "version": "0.1.0"},
                "package": {
                    "distribution": "teloscope-example",
                    "import_package": "example",
                    "providers": ["teloscope.bad_provider"],
                    "hydra_choices": [],
                },
                "framework": {"distribution": "biomarl", "requires": ">=0.5,<0.6"},
                "data_manifest": "data/manifest.yaml",
            }
        )
    )
    with pytest.raises(ValueError, match="URI-safe"):
        load_task_manifest(tmp_path / "task.yaml")
