# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from biomarl.analysis.types import TraceEpisode


def test_trace_episode_tensor_lookup():
    episode = TraceEpisode(
        tensors={
            "alpha/obs": [[1.0, 2.0], [3.0, 4.0]],
            "alpha/reward": [0.5, 1.5],
            "beta/obs": np.ones((2, 3)),
        },
        meta={"episode_index": 0},
    )

    obs = episode.tensor("alpha/obs")
    assert isinstance(obs, np.ndarray)
    np.testing.assert_array_equal(obs, np.array([[1.0, 2.0], [3.0, 4.0]]))

    with pytest.raises(KeyError):
        episode.tensor("missing")


def test_trace_episode_type_tensors():
    episode = TraceEpisode(
        tensors={
            "alpha/obs": np.zeros((2, 3)),
            "alpha/reward": np.ones((2,)),
            "beta/obs": np.full((2, 3), 7.0),
        },
        meta={},
    )

    alpha_tensors = episode.type_tensors("alpha")
    assert set(alpha_tensors.keys()) == {"obs", "reward"}
    np.testing.assert_array_equal(alpha_tensors["reward"], np.ones((2,)))

    with pytest.raises(KeyError):
        episode.type_tensors("gamma")

