# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay the policies included with the starter examples.

A policy is only weights; the simulator supplies the behaviour. These checks
fail when a change to the simulator, the policy network or the saved formats
makes an included policy stop doing what its card says it does.
"""

from __future__ import annotations

import json

import jax
import numpy as np
import pytest

from biomarl import example_cli
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.utils.io import load_training_artifact
from biomarl.utils.policy_initialization import initialize_random_policy_params
from biomarl.utils.trajectory import build_frame_spec, run_trajectory
from biomarl.viz.animate import _policy_ctor_from_metadata
from biomarl.viz.population_plot import population_targets
from biomarl.viz.trajectory_summary import compute_alive_counts


class _Replay:
    def __init__(self, name: str):
        self.example = example_cli.get_example(name)
        if not example_cli._has_trained(self.example):
            pytest.skip(f"no trained policy is included with '{name}'")
        self.artifact = load_training_artifact(
            self.example.trained_dir,
            load_params=True,
            load_train_state=False,
            compatibility_level="replay",
        )
        extra = self.artifact.metadata.get("extra", {})
        self.env = BioMAREnv(
            self.artifact.experiment_config,
            policy_params=(extra.get("policy", {}) or {}).get("params") or {},
            resolved_biophysics=extra.get("biophysics", {}).get("resolved"),
        )
        self.policy_ctor = _policy_ctor_from_metadata(self.artifact)

    def untrained_params(self, seed: int):
        return initialize_random_policy_params(
            self.env,
            self.artifact.experiment_config,
            self.policy_ctor,
            rng_key=jax.random.split(jax.random.PRNGKey(seed))[0],
        )

    def rollout(self, seed: int, *, steps: int, params=None):
        rollout = run_trajectory(
            self.env,
            steps=steps,
            policy_ctor=self.policy_ctor,
            policy_params=self.artifact.params_by_type if params is None else params,
            rng=jax.random.PRNGKey(seed),
            deterministic_birth_death=bool(self.artifact.training_config.deterministic_birth_death),
            actor_only_policy_eval=False,
            record_rewards=False,
        )
        return rollout.summary_inputs()


def _living(snapshot, type_name):
    alive = np.asarray(snapshot[type_name]["alive"]).astype(bool)
    return np.asarray(snapshot[type_name]["pos"])[alive]


@pytest.mark.parametrize("name", [example.name for example in example_cli.load_examples()])
def test_included_policy_matches_the_example_task_file(name):
    example = example_cli.get_example(name)
    if not example_cli._has_trained(example):
        pytest.skip(f"no trained policy is included with '{name}'")
    trained = example_cli._validated_experiment(example.task_file, example.train_overrides)
    saved = load_training_artifact(example.trained_dir, load_params=False).experiment_config

    # The policy was trained on the task the card describes, not an older draft.
    assert list(saved.types) == list(trained.types)
    assert list(saved.world.fields) == list(trained.world.fields)
    assert sorted(saved.rewards.terms) == sorted(trained.rewards.terms)
    for type_name, type_cfg in trained.types.items():
        assert saved.types[type_name].observables.features == type_cfg.observables.features
        assert saved.types[type_name].max_agents == type_cfg.max_agents


@pytest.mark.parametrize("name", [example.name for example in example_cli.load_examples()])
def test_included_policy_folder_names_no_machine_paths(name):
    example = example_cli.get_example(name)
    if not example_cli._has_trained(example):
        pytest.skip(f"no trained policy is included with '{name}'")
    for path in sorted(example.trained_dir.rglob("*.json")):
        text = json.dumps(json.loads(path.read_text(encoding="utf-8")))
        for marker in ("/Users/", "/home/", "/private/", "/tmp/", "/Volumes/"):
            assert marker not in text, f"{path.name} records a machine path containing {marker}"


def test_population_size_policy_holds_the_target():
    replay = _Replay("population_size")
    config = replay.artifact.experiment_config
    field_names = build_frame_spec(replay.env, config).field_names
    burn_in = int(config.rewards.burn_in_steps)

    def mean_gap(params, seed):
        populations, _, fields = replay.rollout(seed, steps=300, params=params)
        counts = compute_alive_counts(populations)["A"]
        target = population_targets(config, fields, field_names)[0][1]
        return float(np.mean(np.abs(counts[burn_in:] - target[burn_in:])))

    seeds = (7, 11, 23)
    trained = np.mean([mean_gap(None, seed) for seed in seeds])
    untrained = np.mean([mean_gap(replay.untrained_params(seed), seed) for seed in seeds])

    # Recorded when the policy was packaged: about 1 cell from the target on
    # average (targets range from 4 to 16), against several cells untrained.
    assert trained < 2.0
    assert trained < 0.5 * untrained


def test_find_the_source_policy_moves_toward_the_source():
    replay = _Replay("find_the_source")

    def run(params, seed):
        populations, _, _ = replay.rollout(seed, steps=96, params=params)
        source = _living(populations[0], "source")[0]
        start = _living(populations[0], "cell")
        end = _living(populations[-1], "cell")
        to_source = source - start.mean(axis=0)
        moved = end.mean(axis=0) - start.mean(axis=0)
        cosine = float(
            np.dot(to_source, moved) / (np.linalg.norm(to_source) * np.linalg.norm(moved) + 1e-9)
        )
        distance = lambda cells: float(np.linalg.norm(cells - source, axis=1).mean())
        return distance(start), distance(end), cosine

    seeds = (7, 11, 23, 31)
    trained = np.array([run(None, seed) for seed in seeds])
    untrained = np.array([run(replay.untrained_params(seed), seed) for seed in seeds])

    # The source lies in a different direction for each seed, so a policy that
    # walks one fixed way cannot pass: the group has to head for the source
    # (cosine near 1) in every run and end much closer than it started.
    assert trained[:, 2].min() > 0.7
    assert trained[:, 1].mean() < 0.5 * trained[:, 0].mean()
    assert trained[:, 1].mean() < 0.6 * untrained[:, 1].mean()
