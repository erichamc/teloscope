# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from flax.core import freeze
import pytest

from biomarl.config.schemas import AgentTypeCfg, ExperimentCfg
from biomarl.train.mappo import MAPPOConfig
from biomarl.utils.init_params import load_init_params_for_type
from biomarl.utils.io import create_training_artifact
from biomarl.utils.network import save_params


class _DummyEnvAdapter:
    def __init__(self, types):
        self.types = tuple(types)


def _leaf_arrays(tree):
    import jax

    return [np.asarray(x) for x in jax.tree_util.tree_leaves(tree)]


def _assert_tree_equal(a, b):
    leaves_a = _leaf_arrays(a)
    leaves_b = _leaf_arrays(b)
    assert len(leaves_a) == len(leaves_b)
    for la, lb in zip(leaves_a, leaves_b):
        np.testing.assert_allclose(la, lb)


def test_load_init_params_for_type_from_params_dir(tmp_path):
    params = {
        "A": freeze({"dense": {"kernel": jnp.ones((2, 2), dtype=jnp.float32)}}),
        "B": freeze({"dense": {"kernel": jnp.full((2, 2), 2.0, dtype=jnp.float32)}}),
    }
    params_dir = tmp_path / "params"
    save_params(params, params_dir)

    loaded = load_init_params_for_type(
        target_type="A",
        init_params_path=str(params_dir),
    )
    _assert_tree_equal(loaded, params["A"])


def test_load_init_params_for_type_supports_source_remap(tmp_path):
    params = {
        "A": freeze({"dense": {"kernel": jnp.ones((1, 1), dtype=jnp.float32)}}),
        "B": freeze({"dense": {"kernel": jnp.full((1, 1), 3.0, dtype=jnp.float32)}}),
    }
    params_dir = tmp_path / "params"
    save_params(params, params_dir)

    loaded = load_init_params_for_type(
        target_type="C",
        init_params_path=str(params_dir),
        init_params_type="B",
    )
    _assert_tree_equal(loaded, params["B"])


def test_load_init_params_for_type_from_artifact_dir(tmp_path):
    params = {"A": freeze({"dense": {"kernel": jnp.ones((1, 1), dtype=jnp.float32)}})}
    exp_cfg = ExperimentCfg(types={"A": AgentTypeCfg(name="A", max_agents=1)})
    train_cfg = MAPPOConfig()
    artifact = create_training_artifact(
        artifact_root=tmp_path,
        env_adapter=_DummyEnvAdapter(types=("A",)),
        experiment_config=exp_cfg,
        training_config=train_cfg,
        training_outputs={
            "params_by_type": params,
            "metrics_time_env": {},
        },
        run_id="artifact_source",
        save_train_state=False,
        save_npz_params=True,
    )

    loaded = load_init_params_for_type(
        target_type="A",
        init_params_path=str(artifact.path),
    )
    _assert_tree_equal(loaded, params["A"])


def test_load_init_params_for_type_resolves_relative_to_base_dir(tmp_path):
    params = {"A": freeze({"dense": {"kernel": jnp.ones((1, 1), dtype=jnp.float32)}})}
    base_dir = tmp_path / "base"
    params_dir = base_dir / "relative_params"
    params_dir.mkdir(parents=True)
    save_params(params, params_dir)

    loaded = load_init_params_for_type(
        target_type="A",
        init_params_path="relative_params",
        base_dir=base_dir,
    )
    _assert_tree_equal(loaded, params["A"])


def test_load_init_params_for_type_rejects_unsupported_directory(tmp_path):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        load_init_params_for_type(target_type="A", init_params_path=str(empty_dir))

