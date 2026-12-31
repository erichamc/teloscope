# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from biomarl.utils.trajectory import Trajectory, TrajectoryRewards, TrajectorySnapshot
from biomarl.viz.trajectory_summary import (
    compute_alive_counts,
    plot_alive_counts,
    plot_birth_death_rates,
    plot_reward_timeseries,
    plot_random_agent_biochem,
    plot_field_mass,
)


def _make_pop_sequence():
    return [
        {
            "A": {"alive": np.array([True, False, True])},
            "B": {"alive": np.array([True, True])},
        },
        {
            "A": {"alive": np.array([True, True, True])},
            "B": {"alive": np.array([False, True])},
        },
        {
            "A": {"alive": np.array([False, True, True])},
            "B": {"alive": np.array([True, True])},
        },
    ]


def test_compute_alive_counts():
    counts = compute_alive_counts(_make_pop_sequence())
    assert set(counts.keys()) == {"A", "B"}
    np.testing.assert_array_equal(counts["A"], np.array([2, 3, 2]))
    np.testing.assert_array_equal(counts["B"], np.array([2, 1, 2]))


def test_plot_alive_counts():
    fig, ax = plot_alive_counts(_make_pop_sequence())
    try:
        assert len(ax.lines) == 2
    finally:
        plt.close(fig)


def test_plot_birth_death_rates():
    fig, ax = plot_birth_death_rates(_make_pop_sequence())
    try:
        labels = {line.get_label() for line in ax.lines}
        assert labels == {
            "A births",
            "A deaths",
            "B births",
            "B deaths",
            "total births",
            "total deaths",
        }
        line_by_label = {line.get_label(): line for line in ax.lines}
        np.testing.assert_allclose(
            line_by_label["A births"].get_ydata(),
            np.array([0.0, 1.0 / 3.0, 0.0]),
        )
        np.testing.assert_allclose(
            line_by_label["A deaths"].get_ydata(),
            np.array([0.0, 0.0, 0.5]),
        )
        np.testing.assert_allclose(
            line_by_label["B births"].get_ydata(),
            np.array([0.0, 0.0, 0.5]),
        )
        np.testing.assert_allclose(
            line_by_label["B deaths"].get_ydata(),
            np.array([0.0, 1.0, 0.0]),
        )
        np.testing.assert_allclose(
            line_by_label["total births"].get_ydata(),
            np.array([0.0, 0.25, 0.25]),
        )
        np.testing.assert_allclose(
            line_by_label["total deaths"].get_ydata(),
            np.array([0.0, 0.25, 0.25]),
        )
    finally:
        plt.close(fig)


def test_plot_reward_timeseries_cumulative():
    rewards = [
        {"A": 1.0, "B": 2.0},
        {"A": 0.0, "B": 2.0},
        {"A": 2.0, "B": 2.0},
    ]
    pop_sequence = [
        {
            "A": {"alive": np.array([True, True, False, False])},
            "B": {"alive": np.array([True, True, True, True])},
        },
        {
            "A": {"alive": np.array([True, True, False, False])},
            "B": {"alive": np.array([True, True, False, False])},
        },
        {
            "A": {"alive": np.array([True, True, True, True])},
            "B": {"alive": np.array([True, True, True, True])},
        },
    ]
    fig, ax = plot_reward_timeseries(rewards, pop_sequence=pop_sequence, cumulative=True)
    try:
        # expected lines: A, B, total
        assert len(ax.lines) == 3
        a_line, b_line, total_line = ax.lines
        np.testing.assert_allclose(a_line.get_ydata(), np.array([0.5, 0.5, 1.0]))
        np.testing.assert_allclose(b_line.get_ydata(), np.array([0.5, 1.5, 2.0]))
        np.testing.assert_allclose(total_line.get_ydata(), np.array([0.5, 1.0, 1.5]))
    finally:
        plt.close(fig)


def test_plot_reward_timeseries_uses_pre_step_alive_counts():
    snap0 = TrajectorySnapshot(
        populations={"A": {"alive": np.array([True, True])}},
        biochem={"A": {}},
        fields=None,
        rewards=None,
    )
    snap1 = TrajectorySnapshot(
        populations={"A": {"alive": np.array([True, False])}},
        biochem={"A": {}},
        fields=None,
        rewards=TrajectoryRewards(
            per_type={"A": -4.0},
            total=-4.0,
            alive_counts={"A": 2.0},
        ),
    )
    traj = Trajectory(snapshots=[snap0, snap1])

    fig, ax = plot_reward_timeseries(traj)
    try:
        ydata = ax.lines[0].get_ydata()
        assert ydata[0] == pytest.approx(-2.0)
    finally:
        plt.close(fig)


def _make_biochem_sequence():
    step0 = {
        "A": {
            "tf": np.array([[0.1, 0.2], [0.3, 0.4]]),
            "surf": np.array([[0.5], [0.6]]),
            "sec": np.array([[0.7, 0.8], [0.9, 1.0]]),
            "rec": np.array([[0.2], [0.3]]),
            "rec_act": np.array([[0.2], [0.4]]),
        }
    }
    step1 = {
        "A": {
            "tf": np.array([[0.2, 0.1], [0.35, 0.45]]),
            "surf": np.array([[0.55], [0.65]]),
            "sec": np.array([[0.6, 0.75], [0.95, 1.1]]),
            "rec": np.array([[0.25], [0.32]]),
            "rec_act": np.array([[0.25], [0.45]]),
        }
    }
    step2 = {
        "A": {
            "tf": np.array([[0.15, 0.25], [0.33, 0.47]]),
            "surf": np.array([[0.52], [0.68]]),
            "sec": np.array([[0.65, 0.82], [0.97, 1.15]]),
            "rec": np.array([[0.27], [0.34]]),
            "rec_act": np.array([[0.28], [0.48]]),
        }
    }
    return [step0, step1, step2]


def test_plot_random_agent_biochem_with_fixed_index():
    biochem_seq = _make_biochem_sequence()
    pop_seq = _make_pop_sequence()
    fig, axes_map = plot_random_agent_biochem(
        biochem_seq,
        "A",
        pop_sequence=pop_seq,
        agent_index=1,
        components=("tf", "surf", "sec", "rec", "rec_act"),
        max_channels=4,
    )
    try:
        assert set(axes_map.keys()) == {"tf", "surf", "sec", "rec", "rec_act"}
        # tf component should have two lines (two TF channels)
        assert len(axes_map["tf"].lines) == 2
        # rec_act component has one entry per receptor channel
        assert len(axes_map["rec_act"].lines) == 1
    finally:
        plt.close(fig)


def test_plot_field_mass():
    fields_seq = [
        np.array([[1.0, 2.0], [0.5, 0.5]]),
        np.array([[0.8, 1.5], [0.4, 0.6]]),
        np.array([[0.6, 1.2], [0.3, 0.7]]),
    ]
    fig, ax = plot_field_mass(fields_seq, field_names=["chemA", "chemB"])
    try:
        assert len(ax.lines) == 2
        # Total mass for chemA at final step should be 1.8
        np.testing.assert_allclose(ax.lines[0].get_ydata()[-1], 1.8)
    finally:
        plt.close(fig)
