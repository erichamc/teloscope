# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from teloscope_axis_selection.rewards import (
    SecAPolarityParams,
    _components,
    _global_handler,
)


def _disk() -> np.ndarray:
    points = [(0.0, 0.0)]
    for shell in range(1, 4):
        for q in range(-shell, shell + 1):
            for r in range(-shell, shell + 1):
                if max(abs(q), abs(r), abs(q + r)) == shell:
                    points.append((q + 0.5 * r, np.sqrt(3.0) * 0.5 * r))
    points = np.asarray(points, dtype=np.float32)
    return 5.0 + 1.47 * points / np.linalg.norm(points, axis=1).max()


def _term():
    return SimpleNamespace(params=SecAPolarityParams(), weight=1.0)


def _signals(values: np.ndarray, *, positions: np.ndarray | None = None):
    positions = _disk() if positions is None else np.asarray(positions, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    field_values = np.column_stack((values, np.zeros((len(values), 3), dtype=np.float32)))
    return {
        "field_names": ("secA", "secB", "secC", "secD"),
        "agent_names": {"A": tuple(f"A:{index:05d}" for index in range(len(values)))},
        "pos": {"A": jnp.asarray(positions)},
        "alive": {"A": jnp.ones((len(values),), dtype=jnp.float32)},
        "field_values": {"A": jnp.asarray(field_values)},
        "world_size": (10.0, 10.0),
        "world_boundary": "wrap",
    }


def _patterns():
    positions = _disk()
    centered = positions - 5.0
    radius = np.linalg.norm(centered, axis=1)
    theta = np.arctan2(centered[:, 1], centered[:, 0])
    x = centered[:, 0] / np.max(np.abs(centered[:, 0]))
    return {
        "linear_dipole": 0.5 + 0.5 * x,
        "sharp_dipole": (x > 0.0).astype(np.float32),
        "uniform": np.full(len(x), 0.5, dtype=np.float32),
        "radial": radius / radius.max(),
        "quadrupole": 0.5 + 0.5 * np.cos(2.0 * theta),
        "tripolar": 0.5 + 0.5 * np.cos(3.0 * theta),
        "weak": 0.5 + 1.0e-3 * x,
        "single_cap": (np.cos(theta) > 0.75).astype(np.float32),
    }


def _score(values: np.ndarray, *, positions: np.ndarray | None = None) -> float:
    return float(_components(_term(), _signals(values, positions=positions))["score"])


def test_correct_dipoles_beat_nondipolar_and_weak_patterns():
    scores = {name: _score(values) for name, values in _patterns().items()}
    assert scores["linear_dipole"] >= 0.80
    assert scores["sharp_dipole"] >= 0.65
    for name in ("uniform", "radial", "quadrupole", "tripolar", "weak"):
        assert scores[name] <= 0.05
    assert scores["single_cap"] <= 0.35
    assert scores["linear_dipole"] - max(
        scores[name] for name in ("uniform", "radial", "quadrupole", "tripolar", "single_cap")
    ) >= 0.45


@pytest.mark.parametrize("angle", [0.0, 0.37, 1.13, 2.41])
def test_score_accepts_any_rigidly_rotated_axis(angle: float):
    positions = _disk()
    centered = positions - 5.0
    rotation = np.asarray(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
        dtype=np.float32,
    )
    rotated = centered @ rotation.T + 5.0
    base_values = _patterns()["linear_dipole"]
    assert _score(base_values, positions=rotated) == pytest.approx(
        _score(base_values), abs=2.0e-5
    )


def test_score_is_translation_reflection_and_slot_permutation_invariant():
    positions = _disk()
    values = _patterns()["linear_dipole"]
    base = _score(values, positions=positions)
    translated = np.mod(positions + np.asarray([4.7, -3.8], dtype=np.float32), 10.0)
    reflected = positions.copy()
    reflected[:, 0] = 10.0 - reflected[:, 0]
    permutation = np.random.default_rng(9).permutation(len(values))
    assert _score(values, positions=translated) == pytest.approx(base, abs=2.0e-5)
    assert _score(values, positions=reflected) == pytest.approx(base, abs=2.0e-5)
    assert _score(values[permutation], positions=positions[permutation]) == pytest.approx(base, abs=2.0e-5)


def test_handler_is_finite_and_jittable_at_exact_symmetry():
    signals = _signals(_patterns()["uniform"])
    value = jax.jit(lambda: _global_handler(_term(), signals, ("A",)))()
    assert float(value) == pytest.approx(0.0, abs=1.0e-8)
    assert bool(jnp.isfinite(value))


def test_zero_one_and_two_cell_states_are_safe():
    for count in (1, 2):
        positions = np.full((count, 2), 5.0, dtype=np.float32)
        signals = _signals(np.zeros(count, dtype=np.float32), positions=positions)
        score = _components(_term(), signals)["score"]
        assert float(score) == pytest.approx(0.0)
        assert bool(jnp.isfinite(score))

    signals = _signals(np.zeros(3, dtype=np.float32), positions=np.full((3, 2), 5.0))
    signals["alive"]["A"] = jnp.zeros((3,), dtype=jnp.float32)
    score = _components(_term(), signals)["score"]
    assert float(score) == pytest.approx(0.0)
    assert bool(jnp.isfinite(score))
