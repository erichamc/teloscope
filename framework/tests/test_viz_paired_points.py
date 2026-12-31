# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from biomarl.viz.plotting import plot_paired_category_points


def test_paired_lines_follow_group_identity_and_keep_out_of_view_values():
    fig, ax = plt.subplots()
    ax.set_ylim(0, 1.5)
    groups = {"survey_b": [0.2, 1.1, 0.4], "survey_a": [1.2, -0.3, 2.0]}
    plot_paired_category_points(ax, groups, ["blue", "orange", "green"])
    assert len(ax.lines) == 2
    for line, (group, values) in zip(ax.lines, groups.items()):
        assert line.get_gid() == f"paired-group:{group}"
        np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2])
        np.testing.assert_array_equal(line.get_ydata(), values)
    for i, points in enumerate(ax.collections):
        np.testing.assert_array_equal(points.get_offsets(),
                                      [[i, groups["survey_b"][i]], [i, groups["survey_a"][i]]])
    assert ax.get_ylim() == (0, 1.5)
    plt.close(fig)


def test_paired_points_reject_inconsistent_category_counts():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="one value per category"):
        plot_paired_category_points(ax, {"a": [1, 2], "b": [3]}, ["red", "blue"])
    assert not ax.lines and not ax.collections
    plt.close(fig)
