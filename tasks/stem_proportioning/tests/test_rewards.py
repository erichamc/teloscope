# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from teloscope_stem_proportioning.rewards import (
    BalancedFateCountParams,
    _components,
    _global_handler,
    reward_provider,
)


PARAMS = BalancedFateCountParams()
TERM = SimpleNamespace(params=PARAMS, weight=1.0)


def _signals(count_a, count_b, count_sc=0):
    masks = {
        "SC": np.zeros((12,), np.float32),
        "A": np.zeros((72,), np.float32),
        "B": np.zeros((72,), np.float32),
    }
    masks["SC"][:count_sc] = 1.0
    masks["A"][:count_a] = 1.0
    masks["B"][:count_b] = 1.0
    return {"alive": {name: jnp.asarray(mask) for name, mask in masks.items()}}


def _score(count_a, count_b, count_sc=0):
    return float(_components(TERM, _signals(count_a, count_b, count_sc))["score"])


def test_exact_48_by_48_is_the_unique_unit_score_under_jit():
    score = jax.jit(lambda: _global_handler(TERM, _signals(48, 48), ("A", "B")))()
    assert np.isclose(float(score), 1.0)
    for counts in ((47, 48), (48, 47), (49, 48), (48, 49), (72, 72)):
        assert _score(*counts) < 1.0


def test_reward_is_symmetric_and_independent_of_stem_count():
    for count_a, count_b in ((0, 0), (12, 31), (48, 24), (60, 55)):
        assert np.isclose(_score(count_a, count_b), _score(count_b, count_a))
    assert np.isclose(_score(48, 48, 0), _score(48, 48, 12))


def test_balanced_growth_improves_monotonically_from_empty_population():
    scores = [_score(count, count) for count in (0, 12, 24, 36, 48)]
    assert np.all(np.diff(scores) > 0.0)


def test_balance_factor_rejects_single_fate_capacity_filling():
    assert _score(24, 24) > _score(48, 0)
    assert _score(48, 48) > _score(72, 24)
    assert _score(48, 48) > _score(72, 72)


def test_provider_is_global_only_and_versioned():
    provider = reward_provider()
    definition = provider.definitions[0]
    assert provider.version == "0.2.0"
    assert definition.semantic_version == "1"
    assert definition.supported_scopes == frozenset({"global"})
    assert definition.individual_handler is None
    assert definition.episode_builder is None
