# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Outcome diagnostics survive training/artifacts without changing updates."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train import mappo
from biomarl.utils.io import create_training_artifact
from .test_mappo_training import _build_minimal_env_with_terms, _small_generic_policy


def test_episode_diagnostics_do_not_change_updates_and_are_saved(tmp_path):
    _, experiment = _build_minimal_env_with_terms()
    experiment.rewards.terms.pop("energy")
    env = BioMAREnv(experiment)
    config = mappo.MAPPOConfig(
        horizon=3, num_envs=2, minibatch_size=6, epochs=1,
        policy_ctor=_small_generic_policy, donate_trainstate=False,
        donate_env_state=False, wG=1.,
    )
    metric_file = "metrics_time_env.npz"
    expected = np.array([[[0.25], [0.75]]])

    def diagnostic_only(types, glob, _state):
        return types, glob.replace(episode_diagnostics={"outcome": jnp.array([0.25, 0.75])})

    outputs = []
    for hook in (None, diagnostic_only):
        outputs.append(mappo.train(
            env, experiment, steps=1, config=replace(config, episode_reward_fn=hook),
            rng_key=jax.random.PRNGKey(94),
        ))
    original, measured = outputs
    for left, right in zip(jax.tree.leaves(original["params_by_type"]),
                           jax.tree.leaves(measured["params_by_type"])):
        np.testing.assert_array_equal(left, right)
    for name, values in original["metrics_time_env"].items():
        np.testing.assert_array_equal(values, measured["metrics_time_env"][name])
    artifact = create_training_artifact(
        artifact_root=tmp_path, env_adapter=env, experiment_config=experiment,
        training_config=replace(config, policy_ctor=None), training_outputs=measured,
        run_id="diagnostics", save_train_state=False,
    )
    with np.load(artifact.path / "metrics" / metric_file) as saved:
        np.testing.assert_array_equal(saved["episode_diagnostic/outcome"], expected)
