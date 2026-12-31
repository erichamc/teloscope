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

from teloscope_scale_invariant_morphogen.rewards import (
    CIRCULAR_FIELD_KIND,
    CircularCentralFieldParams,
    FixedCentralSpotParams,
    TASK_KIND,
    _circular_field_components,
    _circular_field_global_handler,
    _components,
    _global_handler,
    reward_provider,
)


PARAMS = FixedCentralSpotParams()
TERM = SimpleNamespace(params=PARAMS, weight=1.0)
FIELD_PARAMS = CircularCentralFieldParams()
FIELD_TERM = SimpleNamespace(params=FIELD_PARAMS, weight=1.0)


def _signals(positions, activity):
    capacity = 64
    pos = np.zeros((capacity, 2), np.float32)
    efflux = np.zeros((capacity, 4), np.float32)
    alive = np.zeros((capacity,), np.float32)
    count = len(positions)
    pos[:count] = positions
    efflux[:count, 0] = 0.5 * np.asarray(activity, np.float32)
    alive[:count] = 1.0
    return {
        "pos": {"A": jnp.asarray(pos)},
        "alive": {"A": jnp.asarray(alive)},
        "field_efflux": {"A": jnp.asarray(efflux)},
        "field_names": ("secA", "secB", "secC", "secD"),
        "world_size": (10.0, 10.0),
    }


def _central_hexagon():
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    return np.vstack(
        [
            [[5.0, 5.0]],
            np.column_stack(
                [5.0 + 0.5 * np.cos(angles), 5.0 + 0.5 * np.sin(angles)]
            ),
        ]
    ).astype(np.float32)


def _field_signals(field):
    fields = np.zeros((4, 64, 64), dtype=np.float32)
    fields[0] = np.asarray(field, dtype=np.float32)
    return {
        "fields": jnp.asarray(fields),
        "field_names": ("secA", "secB", "secC", "secD"),
        "world_size": (10.0, 10.0),
    }


def _central_disk(shift=(0.0, 0.0), concentration=1.0):
    axis = (np.arange(64, dtype=np.float32) + 0.5) * (10.0 / 64.0)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    distance_sq = (yy - 5.0 - shift[0]) ** 2 + (xx - 5.0 - shift[1]) ** 2
    return concentration * (distance_sq <= FIELD_PARAMS.center_radius**2)


def test_central_binary_seven_is_the_unit_score_under_jit():
    signals = _signals(_central_hexagon(), np.ones(7))
    score = jax.jit(lambda: _global_handler(TERM, signals, ("A",)))()
    assert np.isclose(float(score), 1.0)


def test_reward_penalizes_extra_shifted_and_fractional_expression():
    central = _central_hexagon()
    target = float(_components(TERM, _signals(central, np.ones(7)))["score"])
    extra = float(
        _components(
            TERM,
            _signals(
                np.vstack([central, [[5.7, 5.0]]]),
                np.ones(8),
            ),
        )["score"]
    )
    shifted = float(
        _components(TERM, _signals(central + [2.0, 0.0], np.ones(7)))["score"]
    )
    x, y = np.meshgrid(np.linspace(3.0, 7.0, 8), np.linspace(3.0, 7.0, 8))
    diffuse_positions = np.column_stack([x.ravel(), y.ravel()]).astype(np.float32)
    fractional = float(
        _components(
            TERM,
            _signals(diffuse_positions, np.full(64, 7.0 / 64.0)),
        )["score"]
    )
    assert target > extra
    assert target > shifted
    assert target > 5.0 * fractional


def test_target_is_attainable_before_seven_cells_exist():
    four_centered = np.asarray(
        [[5.5, 5.0], [4.5, 5.0], [5.0, 5.5], [5.0, 4.5]],
        dtype=np.float32,
    )
    score = _components(
        TERM,
        _signals(four_centered, np.ones(4)),
    )["score"]
    assert np.isclose(float(score), 1.0)


def test_provider_is_global_only_and_versioned():
    provider = reward_provider()
    definitions = {definition.kind: definition for definition in provider.definitions}
    assert provider.version == "0.3.0"
    assert set(definitions) == {TASK_KIND, CIRCULAR_FIELD_KIND}
    for definition in definitions.values():
        assert definition.semantic_version == "1"
        assert definition.supported_scopes == frozenset({"global"})
        assert definition.individual_handler is None
        assert definition.episode_builder is None


def test_perfect_circular_ambient_field_is_unit_score_under_jit():
    signals = _field_signals(_central_disk())
    score = jax.jit(
        lambda: _circular_field_global_handler(FIELD_TERM, signals, ("A",))
    )()
    assert np.isclose(float(score), 1.0)


def test_circular_field_reward_penalizes_missing_diffuse_shifted_and_excess_fields():
    target = float(
        _circular_field_components(FIELD_TERM, _field_signals(_central_disk()))[
            "score"
        ]
    )
    zero = float(
        _circular_field_components(
            FIELD_TERM, _field_signals(np.zeros((64, 64), np.float32))
        )["score"]
    )
    uniform = float(
        _circular_field_components(
            FIELD_TERM, _field_signals(np.ones((64, 64), np.float32))
        )["score"]
    )
    shifted = float(
        _circular_field_components(
            FIELD_TERM, _field_signals(_central_disk(shift=(1.0, 0.0)))
        )["score"]
    )
    excess = float(
        _circular_field_components(
            FIELD_TERM, _field_signals(_central_disk(concentration=2.0))
        )["score"]
    )
    assert target == 1.0
    assert target > zero
    assert target > uniform
    assert target > shifted
    assert target > excess


def test_circular_field_reward_needs_no_agent_level_signals():
    components = _circular_field_components(
        FIELD_TERM, _field_signals(_central_disk())
    )
    assert set(components) == {
        "inside_error",
        "outside_error",
        "balanced_error",
        "score",
    }
