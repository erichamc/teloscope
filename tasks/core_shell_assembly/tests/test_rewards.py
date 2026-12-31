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

from biomarl.config.experiments import load_experiment
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards import builtin_reward_registry
from teloscope_core_shell_assembly.rewards import (
    CoreShellParams,
    _components,
    _global_handler,
    _individual_handler,
    reward_provider,
)


CONFIG = (
    __import__("pathlib").Path(__file__).resolve().parents[1]
    / "configs"
    / "core_shell_assembly_basic_environment.yaml"
)


def _term(**params):
    return SimpleNamespace(params=CoreShellParams(**params), weight=1.0)


def _signals(
    a_pos: np.ndarray,
    b_pos: np.ndarray,
    *,
    a_alive: np.ndarray | None = None,
    b_alive: np.ndarray | None = None,
    world_size: tuple[float, float] = (10.0, 10.0),
):
    a_pos = jnp.asarray(a_pos, dtype=jnp.float32)
    b_pos = jnp.asarray(b_pos, dtype=jnp.float32)
    if a_alive is None:
        a_alive = np.ones(a_pos.shape[0], dtype=np.float32)
    if b_alive is None:
        b_alive = np.ones(b_pos.shape[0], dtype=np.float32)
    return {
        "agent_names": {
            "A": tuple(f"A:{index:05d}" for index in range(a_pos.shape[0])),
            "B": tuple(f"B:{index:05d}" for index in range(b_pos.shape[0])),
        },
        "pos": {"A": a_pos, "B": b_pos},
        "alive": {
            "A": jnp.asarray(a_alive, dtype=jnp.float32),
            "B": jnp.asarray(b_alive, dtype=jnp.float32),
        },
        "world_size": world_size,
        "world_boundary": "wrap",
        "cell_radius": {"A": 0.25, "B": 0.25},
    }


def _polar(radii: np.ndarray, angles: np.ndarray, center=(5.0, 5.0)) -> np.ndarray:
    return np.column_stack(
        (
            center[0] + radii * np.cos(angles),
            center[1] + radii * np.sin(angles),
        )
    ).astype(np.float32)


def _smooth_core_shell() -> tuple[np.ndarray, np.ndarray]:
    # Filled core: center, two interleaved rings; continuous contacted shell.
    a_angles_1 = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    a_angles_2 = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False) + 0.15
    a = np.vstack(
        (
            np.asarray([[5.0, 5.0]], dtype=np.float32),
            _polar(np.full(5, 0.55), a_angles_1),
            _polar(np.full(10, 1.05), a_angles_2),
        )
    )
    b_angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    b = _polar(np.full(16, 1.55), b_angles)
    return a, b


def _rough_core_shell() -> tuple[np.ndarray, np.ndarray]:
    a, b = _smooth_core_shell()
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    radii = 1.55 + 0.35 * np.sin(3.0 * angles)
    # Still a contacted, full-turn shell, but strongly corrugated and uneven.
    return a, _polar(radii, angles + 0.90 * np.sin(angles))


def _mixed_blob() -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(
        [(5.0 + 0.48 * (i - 3.5), 5.0 + 0.48 * (j - 1.5)) for j in range(4) for i in range(8)],
        dtype=np.float32,
    )
    return points[::2], points[1::2]


def _inverted_core_shell() -> tuple[np.ndarray, np.ndarray]:
    a, b = _smooth_core_shell()
    return b, a


def _b_cap() -> tuple[np.ndarray, np.ndarray]:
    a, _ = _smooth_core_shell()
    angles = np.linspace(-0.65, 0.65, 16)
    return a, _polar(np.full(16, 1.55), angles)


def _hollow_moat() -> tuple[np.ndarray, np.ndarray]:
    a_angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    b_angles = a_angles + np.pi / 16.0
    return _polar(np.full(16, 0.85), a_angles), _polar(np.full(16, 2.7), b_angles)


def _two_organoids() -> tuple[np.ndarray, np.ndarray]:
    a, b = _smooth_core_shell()
    shift = np.asarray([2.1, 0.0], dtype=np.float32)
    return np.vstack((a[:8] - shift, a[8:] + shift)), np.vstack((b[:8] - shift, b[8:] + shift))


def _separated_clumps() -> tuple[np.ndarray, np.ndarray]:
    a, b = _mixed_blob()
    return a - np.asarray([1.5, 0.0]), b + np.asarray([1.5, 0.0])


def _uniform_ring() -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    return _polar(np.full(16, 1.45), angles), _polar(np.full(16, 1.55), angles + np.pi / 16)


def _diffuse() -> tuple[np.ndarray, np.ndarray]:
    grid = np.asarray([(0.7 + 1.2 * i, 0.7 + 1.8 * j) for j in range(4) for i in range(8)], dtype=np.float32)
    return grid[::2], grid[1::2]


def _score(pair: tuple[np.ndarray, np.ndarray]) -> float:
    return float(_components(_term(), _signals(*pair))["score"])


def _numpy_reference(a: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray | float]:
    """Independent NumPy transcription of task_spec.md Section 8."""

    positions = np.vstack((a, b)).astype(np.float64)
    world = np.asarray([10.0, 10.0])
    angles = 2.0 * np.pi * positions / world
    center = np.mod(np.arctan2(np.sin(angles).mean(0), np.cos(angles).mean(0)), 2.0 * np.pi) * world / (2.0 * np.pi)
    centered = positions - center
    centered -= world * np.round(centered / world)
    radii = np.linalg.norm(centered, axis=1)
    a_r, b_r = radii[: len(a)], radii[len(a) :]
    delta = positions[:, None, :] - positions[None, :, :]
    delta -= world * np.round(delta / world)
    distance = np.linalg.norm(delta, axis=-1)
    ab_distance = distance[: len(a), len(a) :]
    sigmoid = lambda value: 1.0 / (1.0 + np.exp(-value))
    rank = sigmoid((b_r[None, :] - a_r[:, None] - 0.10) / 0.18)
    contact = sigmoid((1.10 - ab_distance) / 0.10)
    radial_order = rank.mean()
    f_a = (1.0 - np.prod(1.0 - contact, axis=1)).mean()
    f_b = (1.0 - np.prod(1.0 - contact, axis=0)).mean()
    interface = np.sqrt((1.0 - np.exp(-f_a / 0.20)) * (1.0 - np.exp(-f_b / 0.20)))
    theta = np.arctan2(centered[len(a) :, 1], centered[len(a) :, 0])
    sector_centers = 2.0 * np.pi * np.arange(16) / 16.0
    logits = 6.0 * np.cos(theta[:, None] - sector_centers[None, :])
    weights = np.exp(logits - logits.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    sector_mass = weights.sum(0)
    coverage = np.exp(-np.mean(np.maximum(0.75 - sector_mass, 0.0) ** 2) / 0.20)
    uniformity = np.exp(-sector_mass.var() / (sector_mass.mean() ** 2 + 0.25))
    adjacency = sigmoid((1.10 - distance) / 0.10)
    reachability = adjacency.copy()
    for _ in range(7):
        reachability = 1.0 - np.exp(-(reachability @ adjacency) / 2.0)
    connectivity = reachability.sum() / len(positions) ** 2
    gyration = np.sqrt(np.mean(radii**2))
    compactness = np.exp(-max(gyration / 3.8, 0.0) ** 2) * np.exp(-max(2.0 - gyration, 0.0) ** 2)
    core_logits = -a_r / 0.08
    core_lse = core_logits.max() + np.log(np.exp(core_logits - core_logits.max()).sum())
    core_hole_radius = -0.08 * core_lse + 0.08 * np.log(len(a))
    core_fill = np.exp(-(core_hole_radius / 0.85) ** 2)
    score = radial_order * interface * coverage * uniformity * connectivity * compactness * core_fill
    a_local = (rank * contact).mean(1)
    sector_mass_without_self = sector_mass[None, :] - weights
    sector_need = np.clip((0.75 - sector_mass_without_self) / 0.75, 0.0, 1.0)
    b_angular = np.sum(weights * sector_need, axis=1)
    b_local = (rank * contact).mean(0) * b_angular
    return {
        "radial_order": radial_order, "f_a": f_a, "f_b": f_b,
        "interface": interface, "coverage": coverage, "uniformity": uniformity,
        "connectivity": connectivity, "gyration": gyration,
        "compactness": compactness, "core_hole_radius": core_hole_radius,
        "core_fill": core_fill, "score": score,
        "a_local_credit": a_local, "b_local_credit": b_local,
    }


def test_components_match_independent_numpy_transcription():
    a, b = _smooth_core_shell()
    observed = _components(_term(), _signals(a, b))
    expected = _numpy_reference(a, b)
    for key, value in expected.items():
        np.testing.assert_allclose(observed[key], value, rtol=2e-5, atol=2e-6)


def test_global_equation_and_individual_credit_match_contract():
    values = _components(_term(), _signals(*_smooth_core_shell()))
    expected_global = (
        values["radial_order"]
        * values["interface"]
        * values["coverage"]
        * values["uniformity"]
        * values["connectivity"]
        * values["compactness"]
        * values["core_fill"]
    )
    np.testing.assert_allclose(values["score"], expected_global, rtol=2e-6)
    np.testing.assert_allclose(
        values["individual_score"],
        values["alive"] * values["score"] * (0.35 + 0.65 * values["local_credit"]),
        rtol=2e-6,
    )
    assert np.all(np.asarray(values["local_credit"]) >= 0.0)
    assert np.all(np.asarray(values["local_credit"]) <= 1.0)


def test_handlers_align_with_components():
    signals = _signals(*_smooth_core_shell())
    values = _components(_term(), signals)
    individual = _individual_handler(_term(), signals, ("A", "B"))
    concatenated = jnp.concatenate([item[1] for item in individual])
    np.testing.assert_allclose(concatenated, values["individual_score"], rtol=2e-6)
    np.testing.assert_allclose(
        _global_handler(_term(), signals, ("A", "B")), values["score"], rtol=2e-6
    )


@pytest.mark.parametrize("transform", ["translation", "rotation", "reflection"])
def test_score_is_rigid_motion_invariant(transform: str):
    a, b = _smooth_core_shell()
    original = _score((a, b))
    if transform == "translation":
        delta = np.asarray([4.7, -3.8], dtype=np.float32)
        a2, b2 = np.mod(a + delta, 10.0), np.mod(b + delta, 10.0)
    elif transform == "rotation":
        angle = 0.73
        matrix = np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        a2, b2 = (a - 5.0) @ matrix.T + 5.0, (b - 5.0) @ matrix.T + 5.0
    else:
        a2, b2 = a.copy(), b.copy()
        a2[:, 0], b2[:, 0] = 10.0 - a2[:, 0], 10.0 - b2[:, 0]
    assert _score((a2, b2)) == pytest.approx(original, abs=2e-5)


def test_score_and_per_cell_credit_are_slot_permutation_invariant():
    a, b = _smooth_core_shell()
    rng = np.random.default_rng(8)
    a_perm, b_perm = rng.permutation(len(a)), rng.permutation(len(b))
    base = _components(_term(), _signals(a, b))
    permuted = _components(_term(), _signals(a[a_perm], b[b_perm]))
    assert float(permuted["score"]) == pytest.approx(float(base["score"]), abs=2e-6)
    np.testing.assert_allclose(
        np.asarray(permuted["a_local_credit"])[np.argsort(a_perm)],
        base["a_local_credit"],
        atol=2e-6,
    )
    np.testing.assert_allclose(
        np.asarray(permuted["b_local_credit"])[np.argsort(b_perm)],
        base["b_local_credit"],
        atol=2e-6,
    )


def test_declared_type_and_reward_swap_is_covariant():
    a, b = _smooth_core_shell()
    base = _components(_term(), _signals(a, b))
    swapped_signals = _signals(b, a)
    swapped = _components(
        _term(core_type="B", shell_type="A"), swapped_signals
    )
    assert float(swapped["score"]) == pytest.approx(float(base["score"]), abs=2e-6)
    np.testing.assert_allclose(swapped["a_local_credit"], base["a_local_credit"], atol=2e-6)
    np.testing.assert_allclose(swapped["b_local_credit"], base["b_local_credit"], atol=2e-6)


@pytest.mark.parametrize(
    ("a_alive", "b_alive"),
    [
        (np.zeros(16), np.zeros(16)),
        (np.ones(16), np.zeros(16)),
        (np.zeros(16), np.ones(16)),
        (np.asarray([1.0] + [0.0] * 15), np.asarray([1.0] + [0.0] * 15)),
    ],
)
def test_zero_single_and_absent_lineages_are_finite(a_alive, b_alive):
    a, b = _smooth_core_shell()
    values = _components(_term(), _signals(a, b, a_alive=a_alive, b_alive=b_alive))
    for value in values.values():
        assert np.all(np.isfinite(np.asarray(value)))
    if not np.any(a_alive) or not np.any(b_alive):
        assert float(values["score"]) == 0.0


def test_jit_and_vmap_execute():
    a, b = _smooth_core_shell()

    @jax.jit
    def compiled(a_pos, b_pos):
        return _components(_term(), _signals(a_pos, b_pos))["score"]

    score = compiled(jnp.asarray(a), jnp.asarray(b))
    assert np.isfinite(float(score))
    translations = jnp.asarray([[0.0, 0.0], [1.2, -0.7], [-2.0, 2.5]])
    scores = jax.vmap(
        lambda delta: compiled(jnp.mod(a + delta, 10.0), jnp.mod(b + delta, 10.0))
    )(translations)
    np.testing.assert_allclose(scores, np.repeat(np.asarray(score), 3), atol=2e-5)


def test_position_gradient_is_finite_and_nonzero():
    a, b = _smooth_core_shell()

    def score_from_shell(shell_positions):
        return _components(_term(), _signals(a, shell_positions))["score"]

    gradient = jax.grad(score_from_shell)(jnp.asarray(b))
    assert np.all(np.isfinite(np.asarray(gradient)))
    assert float(jnp.linalg.norm(gradient)) > 1.0e-6


def test_adversarial_construction_ordering_and_margin():
    scores = {
        "smooth": _score(_smooth_core_shell()),
        "rough": _score(_rough_core_shell()),
        "mixed": _score(_mixed_blob()),
        "inverted": _score(_inverted_core_shell()),
        "cap": _score(_b_cap()),
        "moat": _score(_hollow_moat()),
        "two_organoids": _score(_two_organoids()),
        "separated": _score(_separated_clumps()),
        "uniform_ring": _score(_uniform_ring()),
        "diffuse": _score(_diffuse()),
    }
    assert scores["smooth"] > scores["rough"] > scores["mixed"], scores
    assert scores["smooth"] - max(value for name, value in scores.items() if name != "smooth") >= 0.20, scores
    assert all(scores["mixed"] > scores[name] for name in scores if name not in {"smooth", "rough", "mixed"}), scores


def test_config_resolves_provider_velocity_cost_and_environment_smoke():
    registry = builtin_reward_registry.extend(reward_provider())
    loaded = load_experiment(CONFIG, reward_registry=registry)
    assert loaded.config.world.boundary == "wrap"
    assert loaded.config.world.field_solver.method == "spectral_wrap"
    assert set(loaded.config.rewards.terms) == {
        "core_shell_individual",
        "core_shell_global",
        "active_velocity_cost_individual",
    }
    assert loaded.config.rewards.terms["active_velocity_cost_individual"].weight == pytest.approx(0.004)
    env = BioMAREnv(loaded.config, reward_registry=registry)
    _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    for type_name in ("A", "B"):
        pop = state.pops[type_name]
        alive = np.asarray(pop.alive, dtype=bool)
        surface = np.asarray(pop.biochem.surf)[alive]
        np.testing.assert_allclose(surface, 0.0, atol=2.0e-6)
        assert env.type_static[type_name].action_dims["surf_prod"] == 3
        assert env.type_static[type_name].action_dims["sec_prod"] == 4
    actions = {
        name: jnp.zeros((static.N, sum(static.action_dims.values())), dtype=jnp.float32)
        for name, static in env.type_static.items()
    }
    next_state = jax.jit(env.step_core)(state, actions)
    for leaf in jax.tree_util.tree_leaves(next_state):
        if hasattr(leaf, "dtype") and np.issubdtype(np.asarray(leaf).dtype, np.number):
            array = np.asarray(leaf)
            # Geometry caches deliberately use +inf as diagonal/non-edge sentinels.
            assert not np.any(np.isnan(array))
            assert not np.any(np.isneginf(array))
