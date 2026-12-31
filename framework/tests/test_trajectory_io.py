# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from biomarl.utils.trajectory import (
    Trajectory,
    TrajectoryRewards,
    TrajectorySnapshot,
    load_trajectory,
    save_trajectory,
)


def _build_sample_snapshot() -> TrajectorySnapshot:
    populations = {
        "alpha": {
            "pos": np.array([[0.0, 1.0], [2.0, 3.0]]),
            "vel": np.array([[0.1, 0.2], [0.3, 0.4]]),
            "alive": np.array([True, False]),
        }
    }
    biochem = {
        "alpha": {
            "surf": np.array([[0.5], [0.6]]),
            "sec": np.array([[0.7, 0.8], [0.9, 1.0]]),
            "rec": np.array([[0.2], [0.3]]),
            "rec_act": np.array([[0.2], [0.4]]),
            "tf": np.array([[0.1, 0.2], [0.3, 0.4]]),
        }
    }
    rewards = TrajectoryRewards(per_type={"alpha": 1.5}, total=1.5, alive_counts={"alpha": 1.0})
    return TrajectorySnapshot(populations=populations, biochem=biochem, fields=None, rewards=rewards)


def _build_sample_trajectory() -> Trajectory:
    snapshot0 = _build_sample_snapshot()
    snapshot1 = _build_sample_snapshot()
    snapshot1.populations = {
        "alpha": {
            "pos": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "vel": np.array([[0.0, 0.1], [0.2, 0.3]]),
            "alive": np.array([True, True]),
        }
    }
    actions = [
        {"alpha": np.array([[0.1, -0.1], [0.2, -0.2]])},
        {"alpha": np.array([[0.0, 0.0], [0.0, 0.0]])},
    ]
    metadata = {"steps": 1, "used_policy": False, "recorded_rewards": True}
    return Trajectory(snapshots=[snapshot0, snapshot1], actions=actions, metadata=metadata)


def test_save_and_load_roundtrip(tmp_path):
    trajectory = _build_sample_trajectory()
    out_path = tmp_path / "test_trajectory.npz"

    save_trajectory(trajectory, out_path)
    loaded = load_trajectory(out_path)

    assert isinstance(loaded, Trajectory)
    assert loaded.metadata == trajectory.metadata
    assert len(loaded.snapshots) == len(trajectory.snapshots)
    assert len(loaded.actions) == len(trajectory.actions)

    for loaded_snap, original_snap in zip(loaded.snapshots, trajectory.snapshots):
        assert loaded_snap.rewards is not None
        assert original_snap.rewards is not None
        assert loaded_snap.rewards.per_type == original_snap.rewards.per_type
        assert loaded_snap.rewards.total == original_snap.rewards.total
        assert loaded_snap.rewards.alive_counts == original_snap.rewards.alive_counts
        for species in original_snap.populations:
            np.testing.assert_array_equal(
                loaded_snap.populations[species]["pos"],
                original_snap.populations[species]["pos"],
            )
            np.testing.assert_array_equal(
                loaded_snap.populations[species]["vel"],
                original_snap.populations[species]["vel"],
            )
            np.testing.assert_array_equal(
                loaded_snap.populations[species]["alive"],
                original_snap.populations[species]["alive"],
            )
        for species in original_snap.biochem:
            for key, value in original_snap.biochem[species].items():
                np.testing.assert_array_equal(loaded_snap.biochem[species][key], value)

    for loaded_action, original_action in zip(loaded.actions, trajectory.actions):
        for species in original_action:
            np.testing.assert_array_equal(loaded_action[species], original_action[species])
